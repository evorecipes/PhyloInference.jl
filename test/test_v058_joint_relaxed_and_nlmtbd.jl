using Test
using Random
using Statistics
using LinearAlgebra
using Distributions
using ForwardDiff
using Catalyst
using Phylodynamics
using PhyloInference
const LDP = PhyloInference.LogDensityProblems

@testset "v0.5.8 Joint-Topology Relaxed Clocks (UCLN & ABM) and ReactionNetworkMTBDPrior Adjoint" begin
    function _make_test_tree(nt::Int; seed::Int = 77, rh::Float64 = 3.0, max_date::Float64 = 10.0, hetero::Bool = true)
        rng = MersenneTwister(seed)
        labels = ["T$i" for i in 1:nt]
        D = zeros(nt, nt)
        for i in 1:nt, j in (i + 1):nt
            d = 0.2 + 0.8 * rand(rng)
            D[i, j] = D[j, i] = d
        end
        u_tree = upgma(D, labels)
        h = copy(u_tree.node_heights) .* (rh / maximum(u_tree.node_heights))
        if hetero
            for i in 1:nt
                par = u_tree.parent[i]
                h[i] = max(0.0, rand(rng) * 0.25 * (h[par] - h[i]))
            end
            h .-= minimum(h[1:nt])
        end
        tdates = [max_date - h[i] for i in 1:nt]
        tt = TimeTree(
            nt, u_tree.ninternal, copy(u_tree.tip_labels),
            copy(u_tree.parent), [copy(c) for c in u_tree.children],
            tdates, max_date, h, zeros(length(h)),
            [Dict{String, Any}() for _ in 1:length(h)], trues(length(h))
        )
        sync_branch_lengths!(tt)
        return tt
    end

    # ------------------------------------------------------------------
    # 1. Exact Cache & Rollback Parity Across All Topology + Rate Moves
    #    for BOTH UCLN and AutocorrelatedBMClockPrior
    # ------------------------------------------------------------------
    @testset "Topology + Rate Move Cache Parity (UCLN & ABM)" begin
        rng = MersenneTwister(2026058)
        nt = 10
        tr0 = _make_test_tree(nt; seed = 101, rh = 3.0, max_date = 10.0, hetero = true)
        @assert is_valid_timetree(tr0)

        ntot = ntotal_nodes(tr0)
        r_idx = root_node(tr0)
        sub_true = HKY85(4.0, [0.25, 0.25, 0.25, 0.25])
        br_true = ones(Float64, ntot)
        for u in 1:ntot
            u == r_idx && continue
            br_true[u] = 0.08 * exp(0.25 * randn(rng))
        end
        aln = simulate_alignment(tr0, sub_true, 25; clock = AutocorrelatedBMClock(0.08, br_true, 0.2), rng = rng)

        # Build ABM DAG
        dag_abm = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            root_r ~ LogNormal(log(0.08), 0.5)
            sigma ~ LogNormal(log(0.2), 0.5)
            Ne ~ LogNormal(log(5.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma) => copy(br_true)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = AutocorrelatedBMClock(root_r, br_rates, sigma))
        end
        clamp!(dag_abm, :seq, aln)
        evaluate!(dag_abm; force_full = true)

        # Verify default_operators wires BactrianVectorScaleOperator (NOT Slide) for ABM under :MH
        ops_mh = default_operators(dag_abm; continuous_sampler = :MH, include_topology = true)
        @test any(op -> op isa BactrianVectorScaleOperator && op.name == :br_rates && op.skip_index == r_idx, ops_mh)
        @test !any(op -> op isa BactrianVectorSlideOperator && op.name == :br_rates, ops_mh)

        # Stress test 120 mixed topology & rate moves (including root swaps and internal-node ABM rate scaling!)
        test_ops = AbstractPhyloOperator[
            NarrowExchangeOperator(:tree; weight = 10.0),
            WideExchangeOperator(:tree; weight = 6.0),
            BactrianSubtreeSlideOperator(:tree; sigma = 0.8 * root_height(tr0), weight = 15.0),
            FixedNodeHeightSPROperator(:tree; weight = 8.0),
            BactrianVectorScaleOperator(:br_rates; skip_index = r_idx, delta = 0.25, weight = 15.0, tree_name = :tree),
            BactrianUpDownOperator(:tree, [:br_rates, :root_r], [:Ne]; skip_vector_idx = Dict(:br_rates => r_idx), weight = 6.0),
        ]
        max_lj_err = 0.0
        n_topo_acc = 0
        for step in 1:120
            op = test_ops[mod1(step, length(test_ops))]
            h_before = hash(dag_abm[:tree].parent)
            acc = step_operator!(op, dag_abm, rng)
            if acc && hash(dag_abm[:tree].parent) != h_before
                n_topo_acc += 1
            end
            lj_inc = logjoint(dag_abm)
            dag_chk = deepcopy(dag_abm)
            evaluate!(dag_chk; force_full = true)
            lj_full = logjoint(dag_chk)
            max_lj_err = max(max_lj_err, abs(lj_inc - lj_full))
        end
        @test max_lj_err < 1e-10
        @test n_topo_acc >= 3

        # Build UCLN DAG and run the same topology+rate parity check
        dag_ucln = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            mean_r ~ LogNormal(log(0.08), 0.5)
            sd_r ~ LogNormal(log(0.25), 0.5)
            Ne ~ LogNormal(log(5.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(br_true)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
        end
        clamp!(dag_ucln, :seq, aln)
        evaluate!(dag_ucln; force_full = true)

        test_ops_u = AbstractPhyloOperator[
            NarrowExchangeOperator(:tree; weight = 10.0),
            WideExchangeOperator(:tree; weight = 6.0),
            BactrianSubtreeSlideOperator(:tree; sigma = 0.8 * root_height(tr0), weight = 15.0),
            FixedNodeHeightSPROperator(:tree; weight = 8.0),
            BactrianVectorScaleOperator(:br_rates; skip_index = r_idx, delta = 0.25, weight = 15.0, tree_name = :tree),
        ]
        max_lj_err_u = 0.0
        for step in 1:100
            op = test_ops_u[mod1(step, length(test_ops_u))]
            step_operator!(op, dag_ucln, rng)
            lj_inc = logjoint(dag_ucln)
            dag_chk = deepcopy(dag_ucln)
            evaluate!(dag_chk; force_full = true)
            max_lj_err_u = max(max_lj_err_u, abs(lj_inc - logjoint(dag_chk)))
        end
        @test max_lj_err_u < 1e-10
    end

    # ------------------------------------------------------------------
    # 2. Joint-Topology + Relaxed-Clock NCP NUTS Multi-Chain Sampling
    #    (Both UCLN and AutocorrelatedBMClockPrior)
    # ------------------------------------------------------------------
    @testset "Joint-Topology Relaxed-Clock NCP NUTS Sampling (UCLN & ABM)" begin
        rng = MersenneTwister(2026059)
        nt = 8
        tr0 = _make_test_tree(nt; seed = 202, rh = 3.0, max_date = 10.0, hetero = false)
        ntot = ntotal_nodes(tr0)
        r_idx = root_node(tr0)
        br0 = fill(0.05, ntot); br0[r_idx] = 1.0
        aln = simulate_alignment(tr0, HKY85(4.0, [0.25, 0.25, 0.25, 0.25]), 180;
            clock = StrictClock(0.05), rng = rng)

        # 2a. Joint-topology UCLN NCP NUTS (2 chains)
        dag_u = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            mean_r ~ LogNormal(log(0.05), 0.5)
            sd_r ~ LogNormal(log(0.2), 0.5)
            Ne ~ LogNormal(log(4.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(br0)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
        end
        clamp!(dag_u, :seq, aln)
        evaluate!(dag_u; force_full = true)

        posts_u = sample_mcmc(dag_u; n_iter = 250, burnin = 80, thin = 2,
            continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true,
            n_chains = 2, parallel = true, chain_seeds = [301, 302])
        @test length(posts_u) == 2
        @test all(p -> all(isfinite, p.logjoint), posts_u)
        n_unique_u = length(unique(hash(t.parent) for t in posts_u[1].trees[:tree]))
        @test n_unique_u >= 2

        # 2b. Joint-topology AutocorrelatedBMClockPrior NCP NUTS (2 chains)
        dag_a = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            root_r ~ LogNormal(log(0.05), 0.5)
            sigma ~ LogNormal(log(0.15), 0.5)
            Ne ~ LogNormal(log(4.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma) => copy(br0)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                clock = AutocorrelatedBMClock(root_r, br_rates, sigma))
        end
        clamp!(dag_a, :seq, aln)
        evaluate!(dag_a; force_full = true)

        posts_a = sample_mcmc(dag_a; n_iter = 250, burnin = 80, thin = 2,
            continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true,
            n_chains = 2, parallel = true, chain_seeds = [401, 402])
        @test length(posts_a) == 2
        @test all(p -> all(isfinite, p.logjoint), posts_a)
        n_unique_a = length(unique(hash(t.parent) for t in posts_a[1].trees[:tree]))
        @test n_unique_a >= 2

        # 2c. Prior-only detailed balance test on 4-taxon tree for ABM + Topology + NUTS
        tr4 = _make_test_tree(4; seed = 77, rh = 2.0, max_date = 5.0, hetero = false)
        ntot4 = ntotal_nodes(tr4); r4 = root_node(tr4)
        br4 = fill(0.1, ntot4); br4[r4] = 1.0
        dag_p4 = @phylomodel begin
            root_r ~ LogNormal(log(0.1), 0.25)
            sigma ~ LogNormal(log(0.2), 0.25)
            tree ~ ConstantCoalescentPrior(2.0) => copy(tr4)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma) => copy(br4)
        end
        evaluate!(dag_p4; force_full = true)
        post_p4 = sample_mcmc(dag_p4; n_iter = 1200, burnin = 300, thin = 2,
            continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true,
            rng = MersenneTwister(88))
        # Analytical prior mean of log(root_r) is log(0.1) with sd 0.25; mean of log(sigma) is log(0.2)
        m_lrr = mean(log.(Float64.(post_p4.params[:root_r])))
        m_lsig = mean(log.(Float64.(post_p4.params[:sigma])))
        @test abs(m_lrr - log(0.1)) < 0.08
        @test abs(m_lsig - log(0.2)) < 0.08
        @test length(unique(hash(t.parent) for t in post_p4.trees[:tree])) >= 5
    end

    # ------------------------------------------------------------------
    # 3. Nonlinear ReactionNetworkMTBDPrior Single-Pass Reverse Adjoint
    #    vs. ForwardDiff Ground Truth (< 1e-9!) + NUTS Sampling
    # ------------------------------------------------------------------
    @testset "ReactionNetworkMTBDPrior Single-Pass Adjoint vs ForwardDiff" begin
        # 2-host nonlinear zoonotic spillover Catalyst @reaction_network:
        #   S1, I1 (reservoir), S2, I2 (human), R1, R2 (recovered)
        rn_spill = @reaction_network begin
            beta1 / 1000.0, S1 + I1 --> 2 * I1
            beta12 / 1000.0, S2 + I1 --> I1 + I2
            beta2 / 1000.0, S2 + I2 --> 2 * I2
            q12, I1 --> I2
            gam1, I1 --> R1
            gam2, I2 --> R2
        end
        @unpack S1, I1, S2, I2, R1, R2 = rn_spill
        compiled = compile_reaction_network_ode(rn_spill, [I1, I2])

        rng = MersenneTwister(2026060)
        nt = 12
        tr = _make_test_tree(nt; seed = 303, rh = 4.5, max_date = 12.0, hetero = true)
        @assert is_valid_timetree(tr)
        @assert root_height(tr) < 10.0

        t_states = [i <= 6 ? 1 : 2 for i in 1:nt]
        u0_base = [980.0, 20.0, 995.0, 5.0, 0.0, 0.0]
        # Match compiled.param_names order
        p_map = Dict(:beta1 => 0.55, :beta12 => 0.12, :beta2 => 0.35, :q12 => 0.02, :gam1 => 0.18, :gam2 => 0.22)
        p_nt = NamedTuple{Tuple(compiled.param_names)}(Tuple(p_map[nm] for nm in compiled.param_names))
        psi0 = [0.05, 0.04]
        rho0 = [0.02, 0.03]
        orig0 = root_height(tr) + 1.2

        # Test all combinations: (mu_from_network vs explicit_mu, origin vs crown, survival vs crown_survival vs none, oriented)
        for (use_orig, cond_surv, cond_crown, is_orient, explicit_mu) in [
            (false, false, false, false, false),
            (true,  true,  false, false, false),
            (false, false, true,  false, false),
            (true,  false, false, true,  true),
        ]
            # 1) Parameter + u0 + psi + rho + origin gradient parity vs ForwardDiff
            # Pack x = [beta1, beta12, beta2, q12, gam1, gam2, psi1, psi2, rho1, rho2, I1_0, origin, mu1]
            x0 = [0.55, 0.12, 0.35, 0.02, 0.18, 0.22, 0.05, 0.04, 0.02, 0.03, 20.0, orig0, 0.20]
            function build_prior(x)
                pm = Dict(:beta1 => x[1], :beta12 => x[2], :beta2 => x[3], :q12 => x[4], :gam1 => x[5], :gam2 => x[6])
                pnt = NamedTuple{Tuple(compiled.param_names)}(Tuple(pm[nm] for nm in compiled.param_names))
                u0v = [1000.0 - x[11], x[11], 995.0, 5.0, 0.0, 0.0]
                return ReactionNetworkMTBDPrior(
                    compiled, u0v, pnt, [x[7], x[8]];
                    mu = explicit_mu ? [x[13], 0.22] : nothing,
                    rho = [x[9], x[10]],
                    origin = use_orig ? x[12] : nothing,
                    t0 = 0.0, t1 = 12.0, tip_states = t_states, nsteps = 80,
                    oriented = is_orient,
                    condition_survival = cond_surv,
                    condition_crown_survival = cond_crown
                )
            end

            pr0 = build_prior(x0)
            ll_primal = tree_logpdf(pr0, tr)
            @test isfinite(ll_primal)

            gh = zeros(Float64, ntotal_nodes(tr))
            ll_adj, adj = PhyloInference.tree_logpdf_and_full_adjoint!(gh, pr0, tr)
            @test isfinite(ll_adj)
            @test abs(ll_adj - ll_primal) < 1e-11

            # Compare parameter gradients via tree_prior_adjoint_surrogate vs ForwardDiff
            g_fd = ForwardDiff.gradient(x -> tree_logpdf(build_prior(x), tr), x0)
            g_adj = ForwardDiff.gradient(x -> PhyloInference.tree_prior_adjoint_surrogate(adj, build_prior(x)), x0)
            max_rel = maximum(abs(g_adj[k] - g_fd[k]) / max(1.0, abs(g_fd[k])) for k in eachindex(x0))
            @test max_rel < 1e-8

            # Compare internal-node height gradients vs ForwardDiff
            int_nodes = collect((nt + 1):ntotal_nodes(tr))
            h0_int = Float64[tr.node_heights[u] for u in int_nodes]
            function ll_of_heights(h_int)
                hs = eltype(h_int)[u <= nt ? eltype(h_int)(tr.node_heights[u]) : h_int[u - nt] for u in 1:ntotal_nodes(tr)]
                # Re-use exact grid from primal solve
                u0v = [980.0, 20.0, 995.0, 5.0, 0.0, 0.0]
                # Call nlmtbd_tfgy_loglik_arrays directly with Dual heights
                hg, Fs, Gs, Ys, Ds = Base.get_extension(PhyloInference, :PhyloInferencePhylodynamicsExt)._solve_fgyd_ode_generic(
                    compiled.ode_rhs!, compiled.fgyd_fn, u0v, 0.0, 12.0, p_nt; m = 2, nsteps = 80
                )
                return Phylodynamics.nlmtbd_tfgy_loglik_arrays(
                    tr.parent, tr.children, hs, t_states, hg, Fs, Gs, Ys, psi0;
                    Ds = explicit_mu ? nothing : Ds,
                    mu = explicit_mu ? [0.20, 0.22] : nothing,
                    rho = rho0,
                    origin = use_orig ? orig0 : nothing,
                    oriented = is_orient,
                    condition_survival = cond_surv,
                    condition_crown_survival = cond_crown
                )
            end
            gh_fd = ForwardDiff.gradient(ll_of_heights, h0_int)
            gh_adj = gh[int_nodes]
            max_h_rel = maximum(abs(gh_adj[k] - gh_fd[k]) / max(1.0, abs(gh_fd[k])) for k in eachindex(h0_int))
            @test max_h_rel < 1e-8
        end

        # 2) Full @phylomodel + ContinuousBlockLogDensity gradient parity + NUTS sampling
        aln_nl = simulate_alignment(tr, HKY85(4.0, [0.25, 0.25, 0.25, 0.25]), 200;
            clock = StrictClock(0.06), rng = rng)
        dag_nl = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            rate ~ LogNormal(log(0.06), 0.5)
            beta1 ~ LogNormal(log(0.55), 0.4)
            beta12 ~ LogNormal(log(0.12), 0.5)
            beta2 ~ LogNormal(log(0.35), 0.4)
            gam1 ~ LogNormal(log(0.18), 0.3)
            psi1 ~ LogNormal(log(0.05), 0.4)
            tree ~ ReactionNetworkMTBDPrior(
                rn_spill, [I1, I2], u0_base,
                (beta1 = beta1, beta12 = beta12, beta2 = beta2, q12 = 0.02, gam1 = gam1, gam2 = 0.22),
                [psi1, 0.04];
                t0 = 0.0, t1 = 12.0, tip_states = t_states, nsteps = 80,
                condition_survival = true
            ) => copy(tr)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        clamp!(dag_nl, :seq, aln_nl)
        evaluate!(dag_nl; force_full = true)

        ldp_nl = compile_continuous_block(dag_nl; include_continuous = true, include_trees = true)
        z0 = pack_unconstrained(ldp_nl)
        lp_a, g_a = LDP.logdensity_and_gradient(ldp_nl, z0)
        @test isfinite(lp_a)
        @test all(isfinite, g_a)

        # Verify against central FD of logdensity across ALL dims (params + heights)
        eps_fd = 1e-6
        g_num = zeros(Float64, length(z0))
        z_tmp = copy(z0)
        for k in eachindex(z0)
            z_tmp[k] = z0[k] + eps_fd
            fp = LDP.logdensity(ldp_nl, z_tmp)
            z_tmp[k] = z0[k] - eps_fd
            fm = LDP.logdensity(ldp_nl, z_tmp)
            z_tmp[k] = z0[k]
            g_num[k] = (fp - fm) / (2.0 * eps_fd)
        end
        max_dag_rel = maximum(abs(g_a[k] - g_num[k]) / max(1.0, abs(g_num[k])) for k in eachindex(z0))
        @test max_dag_rel < 1e-5

        # Live NUTS sampling on the nonlinear ReactionNetworkMTBDPrior DAG!
        post_nl = sample_mcmc(dag_nl; n_iter = 120, burnin = 40, thin = 1,
            continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = false,
            rng = MersenneTwister(505))
        @test all(isfinite, post_nl.logjoint)
        @test std(Float64.(post_nl.params[:beta1])) > 0.0
        @test std(Float64.(post_nl.params[:psi1])) > 0.0
    end
end
