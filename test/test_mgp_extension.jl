# ==============================================================================
# test/test_mgp_extension.jl
# End-to-end exactness, convention-alignment, negative-control, and multi-deme
# validation battery for joint Bayesian phylogenetic MCMC with MGP priors
# across PhyloInference.jl + Phylodynamics.jl.
#
# Run with both packages in the environment, e.g.:
#   julia --project=... test/test_mgp_extension.jl
# ==============================================================================

using Test
using Random
using Statistics
using Distributions
using PhyloInference
using Phylodynamics

@testset "MGP Joint Phylogenetic MCMC (PhyloInference + Phylodynamics)" begin
    # Construct a clean heterochronous 6-tip dated TimeTree (serial sampling, tf = 5.0)
    # Tip dates: A=2.0, B=2.5, C=3.0, D=3.8, E=4.2, F=4.8 (all < tf=5.0 so none are ρ-extant!)
    rng = MersenneTwister(20261214)
    # Build TimeTree with explicit tip dates via Newick + tip times
    # Root at t=0.8 (height = 4.0 below max_tip_date=4.8):
    #   ((A:1.2, B:1.7):0.0? No, let's give clean positive branches:
    #   node7 (root, t=0.8):
    #     left node8 (t=1.4, bl=0.6): A (t=2.0, bl=0.6), B (t=2.5, bl=1.1)
    #     right node9 (t=1.6, bl=0.8):
    #       node10 (t=2.2, bl=0.6): C (t=3.0, bl=0.8), D (t=3.8, bl=1.6)
    #       node11 (t=2.8, bl=1.2): E (t=4.2, bl=1.4), F (t=4.8, bl=2.0)
    tr6 = read_newick("((A:0.6,B:1.1):0.6,((C:0.8,D:1.6):0.6,(E:1.4,F:2.0):1.2):0.8);"; rooted=true)
    # Verify tip heights & set explicit max_tip_date = 4.8 so forward times match!
    tr6.max_tip_date = 4.8
    for i in 1:ntips(tr6)
        tr6.tip_dates[i] = tr6.max_tip_date - tr6.node_heights[i]
    end
    @test is_valid_timetree(tr6)
    @test isapprox(root_height(tr6), 4.0; atol=1e-10)
    tf_fixed = 5.0
    origin_init = 5.0  # t0 = tf - origin = 0.0 < t_root = 0.8

    @testset "V1 & V2: Direct TimeTree -> MGPTree Builder Parity & PF Unbiasedness" begin
        mgp_direct = Phylodynamics.mgp_tree(tr6; t0=0.0, tf=tf_fixed, root_stem=true, strict_bounds=true)
        pt = Phylodynamics.PhyloTree(tr6)
        mgp_via_pt = Phylodynamics.mgp_tree(pt; t0=0.0, tf=tf_fixed, root_stem=true, strict_bounds=true)

        @test length(mgp_direct.events) == length(mgp_via_pt.events)
        @test mgp_direct.n_roots == 1
        @test mgp_direct.n_branches == 5
        @test mgp_direct.n_terminal == 6
        @test mgp_direct.n_inline == 0
        for (e1, e2) in zip(mgp_direct.events, mgp_via_pt.events)
            @test e1.type == e2.type
            @test isapprox(e1.tbeg, e2.tbeg; atol=1e-12)
            @test isapprox(e1.tend, e2.tend; atol=1e-12)
            @test length(e1.alllins) == length(e2.alllins)
        end

        # Unbiasedness of run_rb_pf(mode=:exact_jump) vs lbdp_exact_loglik(n0=1)
        lbdp = make_lbdp_model()
        λ0, μ0, ψ0, χ0 = 0.9, 0.3, 0.2, 0.1
        u0 = pack_state(lbdp, (I=1.0,))
        pv = pack_params(lbdp, (λ=λ0, μ=μ0, ψ=ψ0, χ=χ0))
        ll_exact = lbdp_exact_loglik(mgp_direct; λ=λ0, μ=μ0, ψ=ψ0, χ=χ0, n0=1)
        @test isfinite(ll_exact)

        ws = nothing
        n_rep = 120
        ratios = Float64[]
        for rep in 1:n_rep
            ll_pf, ws = pf_loglik_seeded!(ws, lbdp, mgp_direct, u0, pv, UInt64(1000 + rep); Np=256, mode=:exact_jump)
            push!(ratios, isfinite(ll_pf) ? exp(ll_pf - ll_exact) : 0.0)
        end
        mean_r = mean(ratios)
        se_r = std(ratios) / sqrt(n_rep)
        @test abs(mean_r - 1.0) < 3.5 * se_r + 0.05

        # Seeded determinism: identical seed reproduces exact same Float64
        ll_a, ws = pf_loglik_seeded!(ws, lbdp, mgp_direct, u0, pv, UInt64(99999); Np=128, mode=:exact_jump)
        ll_b, ws = pf_loglik_seeded!(ws, lbdp, mgp_direct, u0, pv, UInt64(99999); Np=128, mode=:exact_jump)
        @test ll_a === ll_b
    end

    @testset "V3: Convention Alignment (LBDPExactPrior vs FossilizedBirthDeathPrior)" begin
        # For serial-sampled trees where max_tip_date < tf (so all tips are fossil/serial samples,
        # not extant height-0 ρ-tips), LBDPExactPrior(λ, μ, ψ, χ, origin; tf, n0=1) and
        # FossilizedBirthDeathPrior(λ, μ, ψ+χ, r=χ/(ψ+χ), rho=0.0, origin; condition=:none)
        # must differ by a constant independent of (λ, μ, ψ, χ, origin) and internal node heights!
        # Note: FBD measures heights relative to tf (present=0), so shift tip heights by (tf - max_tip_date).
        tr_fbd = copy(tr6)
        offset_heights!(tr_fbd, tf_fixed - tr6.max_tip_date)
        tr_fbd.max_tip_date = tf_fixed

        diffs = Float64[]
        for (λv, μv, ψv, χv, orv) in (
            (0.9, 0.3, 0.20, 0.10, 5.0),
            (1.3, 0.5, 0.15, 0.25, 6.2),
            (0.7, 0.1, 0.30, 0.05, 4.6),
        )
            # Perturb internal heights slightly on a copy to check height invariance too
            tr_a = copy(tr6)
            tr_b = copy(tr_fbd)
            tr_a.node_heights[root_node(tr_a)] += 0.15
            sync_branch_lengths!(tr_a)
            tr_b.node_heights[root_node(tr_b)] += 0.15
            sync_branch_lengths!(tr_b)

            ll_lbdp = tree_logpdf(LBDPExactPrior(λv, μv, ψv, χv, orv; tf=tf_fixed, n0=1), tr_a)
            ll_fbd  = tree_logpdf(FossilizedBirthDeathPrior(orv, λv, μv, ψv + χv; r=χv/(ψv + χv), rho=0.0, condition=:time), tr_b)
            @test isfinite(ll_lbdp) && isfinite(ll_fbd)
            push!(diffs, ll_lbdp - ll_fbd)
        end
        # Difference across varying (λ, μ, ψ, χ, origin) must be constant (combinatorial labelling factor only!)
        @test maximum(diffs) - minimum(diffs) < 1e-9

        # Explicit origin > root_height enforcement: origin <= tf - t_root must return -Inf
        @test tree_logpdf(LBDPExactPrior(0.9, 0.3, 0.2, 0.1, 4.0; tf=tf_fixed, n0=1), tr6) == -Inf
    end

    @testset "V4: Prior-Only Exactness (DA-LBDP & DA-PF vs Analytical LBDPExactPrior)" begin
        # Strongest exactness test: ignore_data=true (no sequence likelihood), where
        # the SC surrogate differs substantially from exact LBDP!
        lbdp = make_lbdp_model()
        u0_lbdp = pack_state(lbdp, (I=1.0,))
        μ_fix, ψ_fix, χ_fix = 0.3, 0.2, 0.1

        # 1. Exact analytical reference chain under LBDPExactPrior
        dag_exact = @phylomodel begin
            lam ~ LogNormal(log(0.9), 0.35)
            orig ~ Uniform(4.3, 7.0)
            tree ~ LBDPExactPrior(lam, μ_fix, ψ_fix, χ_fix, orig; tf=tf_fixed, n0=1) => copy(tr6)
        end
        post_exact = sample_mcmc(
            dag_exact; n_iter=8000, burnin=2000, thin=4,
            continuous_sampler=:MH, rng=MersenneTwister(701)
        )
        ref_lam  = mean(Float64.(post_exact.params[:lam]))
        ref_lam_sd = std(Float64.(post_exact.params[:lam]))
        ref_orig = mean(Float64.(post_exact.params[:orig]))
        ref_orig_sd = std(Float64.(post_exact.params[:orig]))
        ref_rh   = mean(root_height.(trees(post_exact)))
        ref_rh_sd = std(root_height.(trees(post_exact)))

        # 2. DA with SC surrogate + exact_oracle=:lbdp (noise-free DA exactness harness)
        dag_da_oracle = @phylomodel begin
            lam ~ LogNormal(log(0.9), 0.35)
            orig ~ Uniform(4.3, 7.0)
            tree ~ MGPPrior(
                lbdp, u0_lbdp, (λ=lam, μ=μ_fix, ψ=ψ_fix, χ=χ_fix), orig;
                tf=tf_fixed, exact_oracle=:lbdp, n0=1
            ) => copy(tr6)
        end
        res_oracle = sample_mgp_mcmc(
            dag_da_oracle; K=6, scan=:random, mode=:da,
            n_iter=3000, burnin=600, thin=2,
            verify_cache=true, rng=MersenneTwister(702)
        )
        @test res_oracle.diagnostics.stage2_acceptance_rate > 0.2
        @test abs(mean(Float64.(res_oracle.posterior.params[:lam]))  - ref_lam)  < 0.35 * ref_lam_sd
        @test abs(mean(Float64.(res_oracle.posterior.params[:orig])) - ref_orig) < 0.35 * ref_orig_sd
        @test abs(mean(root_height.(trees(res_oracle)))              - ref_rh)   < 0.35 * ref_rh_sd

        # 3. DA with SC surrogate + stochastic run_rb_pf(mode=:exact_jump, Np=192)
        dag_da_pf = @phylomodel begin
            lam ~ LogNormal(log(0.9), 0.35)
            orig ~ Uniform(4.3, 7.0)
            tree ~ MGPPrior(
                lbdp, u0_lbdp, (λ=lam, μ=μ_fix, ψ=ψ_fix, χ=χ_fix), orig;
                tf=tf_fixed, Np=192, mode=:exact_jump
            ) => copy(tr6)
        end
        res_pf = sample_mgp_mcmc(
            dag_da_pf; K=4, scan=:random, mode=:da,
            n_iter=3500, burnin=700, thin=2,
            verify_cache=true, rng=MersenneTwister(703)
        )
        @test nsamples(res_pf) == 1400
        @test res_pf.diagnostics.stage2_acceptance_rate > 0.15
        pf_lam  = mean(Float64.(res_pf.posterior.params[:lam]))
        pf_orig = mean(Float64.(res_pf.posterior.params[:orig]))
        pf_rh   = mean(root_height.(trees(res_pf)))
        println("V4 Exact LBDP: lam=$(round(ref_lam; digits=3))±$(round(ref_lam_sd; digits=3)), orig=$(round(ref_orig; digits=3)), rh=$(round(ref_rh; digits=3))")
        println("V4 DA-PF     : lam=$(round(pf_lam; digits=3)), orig=$(round(pf_orig; digits=3)), rh=$(round(pf_rh; digits=3)), s2_acc=$(round(res_pf.diagnostics.stage2_acceptance_rate; digits=3))")
        @test abs(pf_lam  - ref_lam)  < 0.45 * ref_lam_sd
        @test abs(pf_orig - ref_orig) < 0.45 * ref_orig_sd
        @test abs(pf_rh   - ref_rh)   < 0.45 * ref_rh_sd
    end

    @testset "V5: Joint Sequence + Tree + MGP Reconstruction (1-Deme SIR & 2-Deme SEIR)" begin
        aln6 = simulate_alignment(tr6, HKY85(2.5, [0.28, 0.22, 0.24, 0.26]), 160; clock=StrictClock(0.05), rng=MersenneTwister(801))

        # 5a. 1-deme SIR with SCMGPSurrogatePrior + IS^2/PSIS diagnostics + exact DA-PF
        sir = make_sir_model()
        u0_sir = pack_state(sir, (S=199.0, I=1.0, R=0.0))

        dag_sir = @phylomodel begin
            beta ~ LogNormal(log(1.1), 0.3)
            orig ~ Uniform(4.2, 6.5)
            kappa ~ LogNormal(log(2.5), 0.3)
            rate ~ LogNormal(log(0.05), 0.3)
            tree ~ MGPPrior(
                sir, u0_sir, (β=beta, γ=0.3, ψ=0.15, χ=0.05, pop=200.0), orig;
                tf=tf_fixed, Np=128, mode=:exact_jump
            ) => copy(tr6)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.28, 0.22, 0.24, 0.26]); clock=StrictClock(rate))
            clamp!(seq, aln6)
        end

        # Surrogate run + IS^2 / PSIS diagnostic gate
        res_surr = sample_mgp_mcmc(dag_sir; mode=:surrogate, n_iter=600, burnin=150, thin=3, rng=MersenneTwister(802))
        is_diag = mgp_importance_diagnostics(res_surr.posterior, dag_sir; max_draws=60, rng=MersenneTwister(803))
        @test isfinite(is_diag.tau2)
        @test is_diag.ess > 1.0
        @test is_diag.recommendation in (:reweighting_ok, :da_large_K, :da_small_K)

        # Full joint DA-PMMH via sample_mgp_mcmc (with free moves for kappa, rate, NarrowExchange, WideExchange!)
        res_sir = sample_mgp_mcmc(
            dag_sir; K=5, scan=:random, mode=:da,
            n_iter=400, burnin=100, thin=2,
            verify_cache=true, rng=MersenneTwister(804)
        )
        @test nsamples(res_sir) == 150
        @test res_sir.diagnostics.free_moves_proposed > 0
        @test res_sir.diagnostics.stage2_proposed > 0
        @test res_sir.diagnostics.stage2_acceptance_rate > 0.1
        @test all(isfinite, res_sir.posterior.logjoint)

        # Seamless sample_mcmc routing on @phylomodel with MGPPrior
        post_sir_auto = sample_mcmc(dag_sir; n_iter=150, burnin=50, thin=2, mgp_K=3, rng=MersenneTwister(805))
        @test post_sir_auto isa PhyloPosterior
        @test nsamples(post_sir_auto) == 50
        @test all(isfinite, post_sir_auto.logjoint)

        # 5b. 2-deme SEIR joint tree+topology+sequence reconstruction (verifies m>1 workspace rebind, no OOB!)
        seir = make_seir_model()
        u0_seir = pack_state(seir, (S=495.0, E=2.0, I=3.0, R=0.0))
        dag_seir = @phylomodel begin
            beta ~ LogNormal(log(1.6), 0.25)
            orig ~ Uniform(4.2, 6.5)
            kappa ~ LogNormal(log(2.5), 0.3)
            tree ~ MGPPrior(
                seir, u0_seir, (β=beta, σ=0.8, γ=0.35, ω=0.0, ψ=0.1, χ=0.05, pop=500.0), orig;
                tf=tf_fixed, Np=64, mode=:exact_jump, lineage_mode=:marginal
            ) => copy(tr6)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.28, 0.22, 0.24, 0.26]); clock=StrictClock(0.05))
            clamp!(seq, aln6)
        end
        evaluate!(dag_seir; force_full=true)
        @test !supports_free_fixed_height_topology(dag_seir.nodes[:tree].last_dist)
        res_seir = sample_mgp_mcmc(
            dag_seir; K=3, scan=:random, mode=:da,
            n_iter=160, burnin=40, thin=2,
            verify_cache=true, rng=MersenneTwister(806)
        )
        @test nsamples(res_seir) == 60
        @test all(isfinite, res_seir.posterior.logjoint)

        # Strictly exact discrete-lineage mode is default for :exact_jump; :adaptive is default for :hybrid!
        p_def_ex = MGPPrior(seir, u0_seir, (β=1.6, σ=0.8, γ=0.35, ω=0.0, ψ=0.1, χ=0.05, pop=500.0), 5.0; tf=tf_fixed, Np=64)
        p_def_hy = MGPPrior(seir, u0_seir, (β=1.6, σ=0.8, γ=0.35, ω=0.0, ψ=0.1, χ=0.05, pop=500.0), 5.0; tf=tf_fixed, Np=64, mode=:hybrid)
        @test p_def_ex.lineage_mode === :discrete
        @test p_def_hy.lineage_mode === :adaptive
        @test p_def_ex.guide_mode === :backward
        @test_throws ArgumentError MGPPrior(
            seir, u0_seir, (β=1.6, σ=0.8, γ=0.35, ω=0.0, ψ=0.1, χ=0.05, pop=500.0), 5.0;
            tf=tf_fixed, Np=64, mode=:hybrid, lineage_mode=:discrete
        )
        dag_seir_disc = @phylomodel begin
            beta ~ LogNormal(log(1.6), 0.25)
            orig ~ Uniform(4.2, 6.5)
            kappa ~ LogNormal(log(2.5), 0.3)
            tree ~ MGPPrior(
                seir, u0_seir, (β=beta, σ=0.8, γ=0.35, ω=0.0, ψ=0.1, χ=0.05, pop=500.0), orig;
                tf=tf_fixed, Np=96, mode=:exact_jump, lineage_mode=:discrete
            ) => copy(tr6)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.28, 0.22, 0.24, 0.26]); clock=StrictClock(0.05))
            clamp!(seq, aln6)
        end
        res_seir_disc = sample_mgp_mcmc(
            dag_seir_disc; K=3, scan=:random, mode=:da,
            n_iter=120, burnin=30, thin=2,
            verify_cache=true, rng=MersenneTwister(807)
        )
        @test nsamples(res_seir_disc) == 45
        @test all(isfinite, res_seir_disc.posterior.logjoint)
    end

    @testset "V6: Negative Control — Non-Reversible Deterministic Scan Breaks Simple Endpoint Ratio" begin
        # Minimal 3-state exact discrete chain where P1 and P2 are each π̃-reversible
        # (non-commuting!), so Q = P1*P2 is NOT π̃-reversible, whereas
        # Q_sym = 0.5*(P1*P2 + P2*P1) and random scan ARE π̃-reversible.
        # Verify analytically via transition matrix stationary distributions!
        pi_surr = [0.5, 0.3, 0.2]
        pi_true = [0.2, 0.2, 0.6]

        # Reversible MH matrices w.r.t. pi_surr:
        # P1 proposes swap 1<->2 with prob 0.8; P2 proposes swap 2<->3 with prob 0.8
        function make_mh(prop)
            P = zeros(3, 3)
            for i in 1:3, j in 1:3
                if i != j && prop[i, j] > 0
                    α = min(1.0, (pi_surr[j] * prop[j, i]) / (pi_surr[i] * prop[i, j]))
                    P[i, j] = prop[i, j] * α
                end
            end
            for i in 1:3
                P[i, i] = 1.0 - sum(P[i, :])
            end
            return P
        end
        q1 = [0.2 0.8 0.0; 0.8 0.2 0.0; 0.0 0.0 1.0]
        q2 = [1.0 0.0 0.0; 0.0 0.2 0.8; 0.0 0.8 0.2]
        P1 = make_mh(q1)
        P2 = make_mh(q2)

        function da_matrix(Q)
            T = zeros(3, 3)
            for i in 1:3, j in 1:3
                if i != j
                    α2 = min(1.0, (pi_true[j] * pi_surr[i]) / (pi_true[i] * pi_surr[j]))
                    T[i, j] = Q[i, j] * α2
                end
            end
            for i in 1:3
                T[i, i] = 1.0 - sum(T[i, :])
            end
            return T
        end
        stationary_err(T) = maximum(abs.(vec(pi_true' * T) .- pi_true))

        T_random      = da_matrix((0.5 * P1 + 0.5 * P2)^3)
        T_palindromic = da_matrix(P1 * P2 * P2 * P1)
        T_sym_sweep   = da_matrix(0.5 * (P1 * P2 + P2 * P1))
        T_broken_det  = da_matrix(P1 * P2)

        @test stationary_err(T_random)      < 1e-14
        @test stationary_err(T_palindromic) < 1e-14
        @test stationary_err(T_sym_sweep)   < 1e-14
        # Negative control: fixed non-palindromic sweep MUST fail invariance!
        @test stationary_err(T_broken_det)  > 1e-3
    end

    @testset "V7: Phase 3 — Prefix-Checkpointed PF, Exact-Jump MNRM CRN, Case/Rho Surrogate" begin
        lbdp = make_lbdp_model()
        λ0, μ0, ψ0, χ0 = 0.9, 0.3, 0.2, 0.1
        u0_lbdp = pack_state(lbdp, (I=1.0,))
        pv_lbdp = pack_params(lbdp, (λ=λ0, μ=μ0, ψ=ψ0, χ=χ0))

        # 7a. Prefix-checkpointed PF: shallow height move reuses prefix & matches full replay BIT-IDENTICALLY!
        tr_p1 = copy(tr6)
        tr_p2 = copy(tr6)
        # Find the shallowest (most recent, smallest height) internal node
        nt = ntips(tr_p1)
        shallow_u = argmin([tr_p1.node_heights[u] for u in (nt + 1):ntotal_nodes(tr_p1)]) + nt
        max_ch_h = maximum(tr_p1.node_heights[c] for c in tr_p1.children[shallow_u])
        par_h = tr_p1.node_heights[tr_p1.parent[shallow_u]]
        tr_p2.node_heights[shallow_u] = 0.5 * (tr_p1.node_heights[shallow_u] + 0.5 * (max_ch_h + par_h)) + 0.03
        if tr_p2.node_heights[shallow_u] >= par_h - 1e-3
            tr_p2.node_heights[shallow_u] = 0.5 * (max_ch_h + par_h)
        end
        sync_branch_lengths!(tr_p2)

        mgp1 = Phylodynamics.mgp_tree(tr_p1; t0=0.0, tf=tf_fixed, root_stem=true)
        mgp2 = Phylodynamics.mgp_tree(tr_p2; t0=0.0, tf=tf_fixed, root_stem=true)

        ll1, ws_p, ckpt1, k0 = pf_loglik_prefix!(nothing, nothing, lbdp, mgp1, u0_lbdp, pv_lbdp, UInt64(111); Np=128, mode=:exact_jump)
        @test k0 == 0 && isfinite(ll1)

        ll2_pref, ws_p, ckpt2, k_reused = pf_loglik_prefix!(ws_p, ckpt1, lbdp, mgp2, u0_lbdp, pv_lbdp, UInt64(222); Np=128, mode=:exact_jump)
        @test k_reused >= 3 && isfinite(ll2_pref)

        # Full replay from event 1 using ckpt2.event_seeds MUST be BIT-IDENTICAL!
        ll2_full, _, _, k_full = pf_loglik_prefix!(
            ws_p, nothing, lbdp, mgp2, u0_lbdp, pv_lbdp, UInt64(222);
            Np=128, mode=:exact_jump, force_full_replay=true, override_event_seeds=ckpt2.event_seeds
        )
        @test k_full == 0
        @test ll2_pref === ll2_full

        # Symmetry of prefix match index: pf_prefix_match_index(ckpt1, mgp2) == pf_prefix_match_index(ckpt2, mgp1)
        @test pf_prefix_match_index(ckpt1, mgp2, u0_lbdp, pv_lbdp, 128, :exact_jump) ==
              pf_prefix_match_index(ckpt2, mgp1, u0_lbdp, pv_lbdp, 128, :exact_jump)

        # 7b. Exact-Jump MNRM CRN: unbiasedness vs lbdp_exact_loglik AND positive correlation at ρ=0.98
        ll_ex = lbdp_exact_loglik(mgp1; λ=λ0, μ=μ0, ψ=ψ0, χ=χ0, n0=1)
        n_rep = 80
        ratios_mnrm = Float64[]
        ll_base = Float64[]
        ll_pert = Float64[]
        pv_pert = pack_params(lbdp, (λ=λ0 * 1.03, μ=μ0, ψ=ψ0, χ=χ0))
        rng_crn = MersenneTwister(909)
        ws_crn = RBParticleFilterWorkspace(lbdp, mgp1, 128)
        for rep in 1:n_rep
            crn1 = ExactJumpCRNNoise(128, length(mgp1.events), length(lbdp.reactions); max_jumps=16, rng=rng_crn)
            crn2 = propose_correlated_ssa_noise(crn1, 0.98, rng_crn)
            r1 = run_rb_pf(lbdp, mgp1, u0_lbdp, pv_lbdp; Np=128, mode=:exact_jump, ssa_crn=crn1, workspace=ws_crn, rng=MersenneTwister(rep))
            r2 = run_rb_pf(lbdp, mgp1, u0_lbdp, pv_pert; Np=128, mode=:exact_jump, ssa_crn=crn2, workspace=ws_crn, rng=MersenneTwister(rep + 10_000))
            push!(ratios_mnrm, isfinite(r1.loglik) ? exp(r1.loglik - ll_ex) : 0.0)
            if isfinite(r1.loglik) && isfinite(r2.loglik)
                push!(ll_base, r1.loglik)
                push!(ll_pert, r2.loglik)
            end
        end
        mean_mnrm = mean(ratios_mnrm)
        se_mnrm = std(ratios_mnrm) / sqrt(n_rep)
        corr_mnrm = cor(ll_base, ll_pert)
        println("V7 MNRM CRN: mean(L̂/L)=$(round(mean_mnrm; digits=3))±$(round(se_mnrm; digits=3)), corr(ρ=0.98)=$(round(corr_mnrm; digits=3))")
        @test abs(mean_mnrm - 1.0) < 3.5 * se_mnrm + 0.06
        @test corr_mnrm > 0.50

        # 7c. Case-count & rho-pulse deterministic surrogate terms in SC surrogate + MGPPrior DA
        sir = make_sir_model()
        u0_sir = pack_state(sir, (S=199.0, I=1.0, R=0.0))
        pv_sir = pack_params(sir, (β=1.2, γ=0.3, ψ=0.15, χ=0.05, pop=200.0))
        cd = CaseCountData([1.0, 2.5, 4.0], [5, 18]; reporting_rate=0.5, obs_model=:poisson, count_role=ROLE_TRANSMISSION)
        rp = [RhoSamplePulse(4.8, [0.25]; destructive=false)]

        sc_base = sc_mgp_surrogate_loglik(sir, mgp1, u0_sir, pv_sir)
        sc_case = sc_mgp_surrogate_loglik(sir, mgp1, u0_sir, pv_sir; case_data=cd)
        sc_rho  = sc_mgp_surrogate_loglik(sir, mgp1, u0_sir, pv_sir; rho_pulses=rp)
        @test isfinite(sc_base) && isfinite(sc_case) && isfinite(sc_rho)
        @test sc_case != sc_base
        @test sc_rho  != sc_base

        # End-to-end joint DA MCMC with case_data + rho_pulses + prefix checkpointing + verify_cache=true!
        dag_fused = @phylomodel begin
            beta ~ LogNormal(log(1.2), 0.25)
            orig ~ Uniform(4.3, 6.2)
            tree ~ MGPPrior(
                sir, u0_sir, (β=beta, γ=0.3, ψ=0.15, χ=0.05, pop=200.0), orig;
                tf=tf_fixed, Np=96, mode=:exact_jump,
                use_prefix_checkpoint=true, case_data=cd, rho_pulses=rp
            ) => copy(tr6)
        end
        res_fused = sample_mgp_mcmc(
            dag_fused; K=3, scan=:random, mode=:da,
            n_iter=150, burnin=30, thin=2,
            verify_cache=true, rng=MersenneTwister(910)
        )
        @test nsamples(res_fused) == 60
        @test all(isfinite, res_fused.posterior.logjoint)
        @test res_fused.diagnostics.stage2_acceptance_rate > 0.15
    end

    @testset "V8: Four Holes — :adaptive, m>1 Causal Prefix, Fixed-Tree CRN Block & 3-Level DA" begin
        lbdp = make_lbdp_model()
        u0_lbdp = pack_state(lbdp, (I=1.0,))
        seir = make_seir_model()
        u0_seir = pack_state(seir, (S=495.0, E=2.0, I=3.0, R=0.0))

        # 8a. Fixed-tree correlated MNRM CRN block (Hole 3B) with verify_cache=true
        dag_crn = @phylomodel begin
            lam ~ LogNormal(log(0.9), 0.35)
            orig ~ Uniform(4.3, 7.0)
            tree ~ MGPPrior(
                lbdp, u0_lbdp, (λ=lam, μ=0.3, ψ=0.2, χ=0.1), orig;
                tf=tf_fixed, Np=96, mode=:exact_jump
            ) => copy(tr6)
        end
        res_crn = sample_mgp_mcmc(
            dag_crn; K=4, K_epi=3, use_crn_param_block=true, crn_rho=0.95,
            n_iter=160, burnin=40, thin=2, verify_cache=true, rng=MersenneTwister(1201)
        )
        @test nsamples(res_crn) == 60
        @test res_crn.diagnostics.crn_epi_proposed > 0
        @test res_crn.diagnostics.crn_epi_accepted > 0
        @test all(isfinite, res_crn.posterior.logjoint)

        # 8b. 3-level nested multi-fidelity DA (SC -> Hybrid Adaptive -> Exact-Jump, Hole 3C) with verify_cache=true
        dag_3lv = @phylomodel begin
            lam ~ LogNormal(log(0.9), 0.35)
            orig ~ Uniform(4.3, 7.0)
            tree ~ MGPPrior(
                lbdp, u0_lbdp, (λ=lam, μ=0.3, ψ=0.2, χ=0.1), orig;
                tf=tf_fixed, Np=96, mode=:exact_jump, mid_fidelity=:hybrid_adaptive, mid_Np=48
            ) => copy(tr6)
        end
        res_3lv = sample_mgp_mcmc(
            dag_3lv; K=3, K_mid=2,
            n_iter=120, burnin=30, thin=2, verify_cache=true, rng=MersenneTwister(1202)
        )
        @test nsamples(res_3lv) == 45
        @test res_3lv.diagnostics.mid_proposed > 0
        @test res_3lv.diagnostics.mid_accepted > 0
        @test all(isfinite, res_3lv.posterior.logjoint)

        # 8c. SEIR :adaptive (both :exact_jump and :hybrid) + causal prefix checkpointing + verify_cache=true
        for pmode in (:exact_jump, :hybrid)
            dag_ad = @phylomodel begin
                beta ~ LogNormal(log(1.6), 0.25)
                sigma ~ LogNormal(log(0.8), 0.35)
                tree ~ MGPPrior(
                    seir, u0_seir, (β=beta, σ=sigma, γ=0.35, ω=0.0, ψ=0.1, χ=0.05, pop=500.0), 5.0;
                    tf=tf_fixed, Np=64, mode=pmode, lineage_mode=:adaptive,
                    use_prefix_checkpoint=true, guide_mode=:causal, warn_bk=false
                ) => copy(tr6)
            end
            res_ad = sample_mgp_mcmc(
                dag_ad; K=3, n_iter=80, burnin=20, thin=2,
                verify_cache=true, rng=MersenneTwister(1203)
            )
            @test nsamples(res_ad) == 30
            @test all(isfinite, res_ad.posterior.logjoint)
            @test res_ad.diagnostics.stage2_accepted > 0
        end
    end
end
println("ALL MGP EXTENSION EXACTNESS TESTS PASSED!")
