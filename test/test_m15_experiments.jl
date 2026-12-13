using Test
using PhyloInference
using Distributions
using ForwardDiff
using LinearAlgebra
using Random
using Statistics

@testset "M1–M5 Experiments" begin
    @testset "M1: Native FP64 TreeLikelihoodCache Lazy Adjoint Buffers & Threading Parity" begin
        rng = MersenneTwister(1201)
        tr = read_newick("(((T1:0.2,T2:0.3):0.4,(T3:0.25,T4:0.35):0.35):0.5,((T5:0.15,T6:0.45):0.3,(T7:0.2,T8:0.3):0.4):0.4);"; rooted=true)
        tr_u = read_newick("(((T1:0.2,T2:0.3):0.4,(T3:0.25,T4:0.35):0.35):0.5,((T5:0.15,T6:0.45):0.3,(T7:0.2,T8:0.3):0.4):0.4);"; rooted=false)

        for (label, mod, rm, ns_sites) in (
            ("DNA4 HKY+G4", HKY85(3.2, [0.28, 0.22, 0.22, 0.28]), DiscreteGamma(0.6, 4), 200),
            ("AA20 LG+G4", LG(), DiscreteGamma(0.8, 4), 120),
            ("Codon61 GY94", GY94(2.5, 0.4, fill(1.0 / 61.0, 61)), UniformRates(), 60),
        )
            aln = simulate_alignment(tr, mod, ns_sites; rate_model=rm, clock=StrictClock(0.3), rng=rng)
            cache = TreeLikelihoodCache(aln, tr, mod, rm)

            # Adjoint buffers must be lazily empty before adjoints are requested
            @test all(isempty, cache.dP_bufs)
            @test all(isempty, cache.msg_bufs)
            @test all(isempty, cache.up_partials)
            @test all(isempty, cache.up_scales)
            @test size(cache.q_buf) == (0, 0, 0)
            @test !cache.adjoint_ready

            ll_full = tree_loglikelihood!(cache, tr, mod, rm, StrictClock(0.3); force_full=true)
            @test isfinite(ll_full)
            @test !cache.adjoint_ready

            # Incremental dirty-path evaluation matches full evaluation
            tr2 = copy(tr)
            tr2.node_heights[9] += 0.03
            sync_branch_lengths!(tr2)
            mark_dirty_to_root!(tr2, 9)
            ll_dirty = tree_loglikelihood!(cache, tr2, mod, rm, StrictClock(0.3); force_full=false)
            ll_ref = tree_loglikelihood!(cache, tr2, mod, rm, StrictClock(0.3); force_full=true)
            @test abs(ll_dirty - ll_ref) < 1e-11

            # Requesting branch gradients lazily materializes adjoint buffers cleanly and matches FD
            g_b = zeros(ntotal_nodes(tr_u))
            cache_u = TreeLikelihoodCache(aln, tr_u, mod, rm)
            ll_g = loglikelihood_and_branch_gradient!(g_b, cache_u, tr_u, mod, rm, NoClock())
            if nstates(mod) == 4
                # DNA4 L2-tiled gradient engine keeps msg_bufs & full up_partials empty and uses thread-private L2 tiles!
                @test all(isempty, cache_u.msg_bufs)
                @test all(isempty, cache_u.up_partials)
                @test !isempty(cache_u.tile_cp_thr)
                @test all(x -> !isempty(x), cache_u.dP_bufs)
            else
                @test cache_u.adjoint_ready
                @test all(x -> !isempty(x), cache_u.msg_bufs)
                @test all(x -> !isempty(x), cache_u.up_partials)
            end
            for u in (1, 9)
                tr_p = copy(tr_u); tr_p.branch_length[u] += 1e-6
                tr_m = copy(tr_u); tr_m.branch_length[u] -= 1e-6
                fd = (tree_loglikelihood(aln, tr_p, mod, rm, NoClock()) - tree_loglikelihood(aln, tr_m, mod, rm, NoClock())) / 2e-6
                @test abs(g_b[u] - fd) < 1e-5
            end
            @test abs(ll_g - tree_loglikelihood(aln, tr_u, mod, rm, NoClock())) < 1e-11
        end
    end

    @testset "M2: StructuredCoalescentBlockOperator & Ancestral Deme States" begin
        tr4 = read_newick("((A:0.5,B:0.5):1.0,(C:0.5,D:0.5):1.0);"; rooted=true)

        # M2b: 2-deme constant Island
        p2 = IslandStructuredCoalescentPrior([1.0, 1.0], [0.0 0.01; 0.01 0.0]; tip_states=[1, 1, 1, 1], demes=["Avian", "Cattle"])
        r2 = structured_coalescent_ancestral_states(p2, tr4)
        @test abs(r2.loglik - tree_logpdf(p2, tr4)) < 1e-12
        @test all(abs.(sum(r2.node_probs; dims=2) .- 1.0) .< 1e-12)
        @test r2.root_probs[1] > 0.99
        @test r2.demes == ["Avian", "Cattle"]

        # M2b: 3-deme constant Island (Boole fast path vs general RK4 parity)
        M3 = [0.0 0.05 0.05; 0.8 0.0 0.05; 0.8 0.05 0.0]
        p3 = IslandStructuredCoalescentPrior([2.0, 0.5, 0.5], M3; tip_states=[1, 2, 3, 1], demes=["Avian", "Cattle", "Other"])
        r3 = structured_coalescent_ancestral_states(p3, tr4)
        @test abs(r3.loglik - tree_logpdf(p3, tr4)) < 1e-12
        @test all(abs.(sum(r3.node_probs; dims=2) .- 1.0) .< 1e-12)
        @test r3.root_probs[1] > 0.85
        traj3 = demographic_trajectory(p3, tr4)
        S3 = zeros(4, 3); for (i, s) in enumerate([1, 2, 3, 1]); S3[i, s] = 1.0; end
        r3_gen = structured_coalescent_ancestral_states(tr4.node_heights, tr4, S3, traj3; likelihood=:PL2, min_substeps=32, enforce_pop_bound=false, use_2deme_fast=false)
        @test abs(r3.loglik - r3_gen.loglik) < 1e-8
        @test maximum(abs.(r3.node_probs .- r3_gen.node_probs)) < 1e-8

        # M2b: 2-deme SIR ODE (:PL2 and :MASCOT)
        for lk in (:PL2, :MASCOT)
            p_sir = TwoDemeSIRStructuredCoalescentPrior(0.45, 0.35, 0.15, 0.15; m12=0.05, m21=0.02, N1=500.0, N2=500.0, I1_0=5.0, I2_0=2.0, t0=-10.0, t1=0.0, tip_states=[1, 1, 2, 2], likelihood=lk)
            r_sir = structured_coalescent_ancestral_states(p_sir, tr4)
            @test abs(r_sir.loglik - tree_logpdf(p_sir, tr4)) < 1e-12
            @test all(abs.(sum(r_sir.node_probs; dims=2) .- 1.0) .< 1e-12)
        end

        # M2a: StructuredCoalescentBlockOperator zero-pruning & exact logjoint invariance
        rng = MersenneTwister(1202)
        tr6 = read_newick("(((T1:0.3,T2:0.3):0.5,T3:0.8):0.7,((T4:0.4,T5:0.4):0.4,T6:0.8):0.7);"; rooted=true)
        aln6 = simulate_alignment(tr6, HKY85(3.0, [0.28, 0.22, 0.22, 0.28]), 200; rate_model=UniformRates(), clock=StrictClock(0.05), rng=rng)
        tip_st6 = [1, 1, 1, 2, 2, 2]
        dag = @phylomodel begin
            Ne ~ product_distribution([LogNormal(0.0, 0.8) for _ in 1:2])
            mig ~ product_distribution([Exponential(0.5) for _ in 1:2])
            M_mat := [0.0 mig[1]; mig[2] 0.0]
            rate ~ LogNormal(-3.0, 0.6)
            Q := HKY85(3.0, [0.28, 0.22, 0.22, 0.28])
            clk := StrictClock(rate)
            tree ~ IslandStructuredCoalescentPrior(Ne, M_mat; tip_states=tip_st6, demes=["D1", "D2"]) => copy(tr6)
            seq ~ PhyloCTMC(tree, Q; rate_model=UniformRates(), clock=clk)
        end
        set_value!(dag, :Ne, [1.0, 1.0]); set_value!(dag, :mig, [0.3, 0.3]); set_value!(dag, :rate, 0.05)
        clamp!(dag, :seq, aln6)
        evaluate!(dag; force_full=true)

        ops = default_operators(dag; continuous_sampler=:MH)
        @test any(op -> op isa StructuredCoalescentBlockOperator, ops)
        op_sc = StructuredCoalescentBlockOperator(dag, :tree; n_inner=5)
        @test op_sc.dim == 4
        @test !(:seq in op_sc.eval_order)
        @test !(:rate in op_sc.param_names)

        seq_lp0 = dag.nodes[:seq].logp
        for _ in 1:30
            step_operator!(op_sc, dag, rng)
            @test dag.nodes[:seq].logp == seq_lp0
            lj_c = logjoint(dag)
            evaluate!(dag; force_full=true)
            @test abs(lj_c - logjoint(dag)) < 1e-11
        end
    end

    @testset "M3: Zero-Pruning UCLN evaluate! Guard & UCLNHyperparameterBlockOperator" begin
        rng = MersenneTwister(1203)
        tr6 = read_newick("(((T1:0.3,T2:0.4):0.5,T3:0.7):0.7,((T4:0.2,T5:0.5):0.4,T6:0.8):0.6);"; rooted=true)
        ntot6 = ntotal_nodes(tr6); r6 = root_node(tr6)
        rates0 = fill(0.05, ntot6); rates0[r6] = 1.0
        aln6 = simulate_alignment(tr6, HKY85(3.0, [0.28, 0.22, 0.22, 0.28]), 250;
            rate_model=UniformRates(), clock=UCLNClock(rates0, 0.05, 0.35), rng=rng)

        dag = @phylomodel begin
            ucld_mean ~ LogNormal(-3.0, 0.8)
            ucld_stdev ~ Exponential(0.5)
            branch_rates ~ BranchRatePrior(LogNormal(log(ucld_mean) - 0.5 * ucld_stdev^2, ucld_stdev), ntot6, r6) => copy(rates0)
            pop_size ~ LogNormal(0.0, 1.0)
            Q := HKY85(3.0, [0.28, 0.22, 0.22, 0.28])
            clk := UCLNClock(branch_rates, ucld_mean, ucld_stdev)
            tree ~ ConstantCoalescentPrior(pop_size) => copy(tr6)
            seq ~ PhyloCTMC(tree, Q; rate_model=UniformRates(), clock=clk)
        end
        set_value!(dag, :ucld_mean, 0.05); set_value!(dag, :ucld_stdev, 0.35); set_value!(dag, :pop_size, 1.0)
        clamp!(dag, :seq, aln6)
        evaluate!(dag; force_full=true)

        ops = default_operators(dag; continuous_sampler=:MH)
        @test any(op -> op isa UCLNHyperparameterBlockOperator, ops)

        # M3a: pure hyperparameter updates preserve exact logjoint via zero-pruning skip
        seq_lp0 = dag.nodes[:seq].logp
        for sym in (:ucld_mean, :ucld_stdev)
            op1 = BactrianScaleOperator(sym; delta=0.25)
            for _ in 1:20
                step_operator!(op1, dag, rng)
                @test dag.nodes[:seq].logp == seq_lp0
                lj_c = logjoint(dag)
                evaluate!(dag; force_full=true)
                @test abs(lj_c - logjoint(dag)) < 1e-11
            end
        end

        # M3b: UCLNHyperparameterBlockOperator centered sufficient-statistic exactness
        op_hb = UCLNHyperparameterBlockOperator(:tree, :branch_rates, :ucld_mean, :ucld_stdev; n_inner=8)
        for _ in 1:30
            step_operator!(op_hb, dag, rng)
            @test dag.nodes[:seq].logp == seq_lp0
            lj_c = logjoint(dag)
            evaluate!(dag; force_full=true)
            @test abs(lj_c - logjoint(dag)) < 1e-11
        end
    end

    @testset "M4: Continuous-Trait Brownian & RRW Phylogeography" begin
        rng = MersenneTwister(1204)
        tr8 = read_newick("(((T1:0.4,T2:0.6):0.5,(T3:0.3,T4:0.7):0.6):0.8,((T5:0.5,T6:0.2):0.7,(T7:0.4,T8:0.8):0.4):0.5);"; rooted=true)
        nt8 = ntips(tr8); ntot8 = ntotal_nodes(tr8); r8 = root_node(tr8)
        mult8 = [u == r8 ? 1.0 : (0.5 + 1.8 * rand(rng)) for u in 1:ntot8]

        function _dense_cov_ll(tr, data, P, mult, mu0, tau0)
            nt = ntips(tr); d = size(P, 1); r = root_node(tr)
            Sig = inv(P)
            v = [u == r ? 0.0 : tr.branch_length[u] * mult[u] for u in 1:ntotal_nodes(tr)]
            paths = [Int[] for _ in 1:nt]
            for i in 1:nt
                u = i
                while u != r; push!(paths[i], u); u = tr.parent[u]; end
            end
            V = fill(1.0 / tau0, nt, nt)
            for i in 1:nt, j in 1:nt
                si = Set(paths[i])
                for u in paths[j]; u in si && (V[i, j] += v[u]); end
            end
            C_full = kron(V, Sig)
            obs_f = Int[]; y_f = Float64[]; m_f = Float64[]
            for i in 1:nt, a in 1:d
                if data.observed[i, a]
                    push!(obs_f, (i - 1) * d + a); push!(y_f, data.values[i, a]); push!(m_f, mu0[a])
                end
            end
            return logpdf(MvNormal(m_f, Matrix(Symmetric(C_full[obs_f, obs_f]))), y_f)
        end

        s1, s2, rho = 1.7, 2.4, 0.65
        P2 = diffusion_precision_2d(s1, s2, rho)
        mu0 = [38.0, -98.0]; tau0 = 0.005
        m_rrw = RRWTraitModel(P2, mult8; root_prior_mean=mu0, root_prior_precision=tau0)
        sim = simulate_continuous_traits(tr8, m_rrw; rng=rng)
        d_full = sim.data

        # Complete observations (Kronecker path)
        @test abs(continuous_trait_loglikelihood(tr8, d_full, m_rrw) - _dense_cov_ll(tr8, d_full, P2, mult8, mu0, tau0)) < 1e-11

        # Completely missing tips (Kronecker path)
        v_cm = copy(d_full.values); v_cm[2, :] .= NaN; v_cm[7, :] .= NaN
        d_cm = ContinuousTraitData(tr8.tip_labels, v_cm)
        @test d_cm.all_complete_or_missing
        @test abs(continuous_trait_loglikelihood(tr8, d_cm, m_rrw) - _dense_cov_ll(tr8, d_cm, P2, mult8, mu0, tau0)) < 1e-11

        # Partially missing tips (General d×d matrix precision pruning path)
        v_pm = copy(d_full.values); v_pm[3, 2] = NaN; v_pm[6, 1] = NaN; v_pm[2, :] .= NaN
        d_pm = ContinuousTraitData(tr8.tip_labels, v_pm)
        @test !d_pm.all_complete_or_missing
        @test abs(continuous_trait_loglikelihood(tr8, d_pm, m_rrw) - _dense_cov_ll(tr8, d_pm, P2, mult8, mu0, tau0)) < 1e-11

        # ForwardDiff AD exactness wrt heights & diffusion parameters
        h_int0 = tr8.node_heights[(nt8 + 1):ntot8]
        f_h(hi) = continuous_trait_loglikelihood(tr8, d_full, m_rrw; heights=vcat(eltype(hi).(tr8.node_heights[1:nt8]), hi))
        gh_ad = ForwardDiff.gradient(f_h, h_int0)
        gh_fd = [(f_h(h_int0 .+ 1e-6 .* (1:length(h_int0) .== k)) - f_h(h_int0 .- 1e-6 .* (1:length(h_int0) .== k))) / 2e-6 for k in 1:length(h_int0)]
        @test maximum(abs.(gh_ad .- gh_fd)) < 1e-6

        # Ancestral trait reconstruction & sampling
        anc = ancestral_continuous_trait_means(tr8, d_cm, m_rrw)
        @test size(anc.means) == (ntot8, 2)
        @test length(anc.covariances) == ntot8
        @test isposdef(Symmetric(anc.root_cov))
        X_draw = sample_ancestral_continuous_traits(tr8, d_pm, m_rrw; rng=rng)
        @test size(X_draw) == (ntot8, 2)
        @test all(isfinite, X_draw)
        @test abs(X_draw[1, 1] - d_pm.values[1, 1]) < 1e-12 # observed tip preserved exactly

        # PhyloContinuousTrait integration inside @phylomodel & MCMC
        dag_c = @phylomodel begin
            sig1 ~ LogNormal(0.5, 0.5)
            sig2 ~ LogNormal(0.5, 0.5)
            r_corr ~ Uniform(-0.9, 0.9)
            rrw_r ~ BranchRatePrior(InverseGamma(0.5, 0.5), ntot8, r8) => ones(ntot8)
            tm := RRWTraitModel(sig1, sig2, r_corr, rrw_r; root_prior_mean=mu0, root_prior_precision=tau0)
            tree ~ ConstantCoalescentPrior(1.0) => copy(tr8)
            coords ~ PhyloContinuousTrait(tree, tm)
        end
        clamp!(dag_c, :coords, d_cm)
        @test isfinite(logjoint(dag_c))
        ch_c = sample_mcmc(dag_c; n_iter=100, burnin=20, thin=5, continuous_sampler=:MH, rng=rng)
        @test length(ch_c.loglikelihood) > 0
        @test all(isfinite, ch_c.loglikelihood)
    end

    @testset "M5: Fast BLAS transition_012!, Eigenspace Z Newton & AA/Codon fit_ml" begin
        rng = MersenneTwister(1205)
        # M5a: transition_012! accuracy across DNA4, AA20, Codon61
        for mod in (HKY85(3.5, [0.28, 0.22, 0.22, 0.28]), LG(), GY94(2.5, 0.4, fill(1.0 / 61.0, 61)))
            ns = nstates(alphabet(mod))
            P = zeros(ns, ns); dP = zeros(ns, ns); d2P = zeros(ns, ns)
            Pp = zeros(ns, ns); Pm = zeros(ns, ns); dPp = zeros(ns, ns); dPm = zeros(ns, ns)
            t = 0.23; h = 1e-5
            transition_012!(P, dP, d2P, mod, t)
            transition_and_derivative!(Pp, dPp, mod, t + h)
            transition_and_derivative!(Pm, dPm, mod, t - h)
            @test maximum(abs.(dP .- (Pp .- Pm) ./ (2 * h))) < 1e-7
            @test maximum(abs.(d2P .- (dPp .- dPm) ./ (2 * h))) < 1e-7
        end

        # M5b: Eigenspace Z_{k,p,c} parity vs direct edge_loglik_and_derivs on AA20 & Codon61
        for (mod, rm) in ((LG(), DiscreteGamma(0.6, 4)), (GY94(2.5, 0.4, fill(1.0 / 61.0, 61)), UniformRates()))
            ns = nstates(alphabet(mod)); np = 30
            models, rates, cw = PhyloInference._expand_rate_components(mod, rm)
            nc = length(models)
            q = rand(rng, ns, np, nc) .+ 0.01
            f = rand(rng, ns, np, nc) .+ 0.01
            sc_q = zeros(np, nc); sc_f = zeros(np, nc)
            pw = rand(rng, 1:4, np)
            es = PhyloInference.EdgeNewtonScratch(ns, np, nc)
            lams = PhyloInference._build_edge_eigenspace!(es, q, f, models)
            ll_d, d1_d, d2_d = edge_loglik_and_derivs(q, sc_q, f, sc_f, pw, models, rates, cw, 0.15; need_derivs=true, scratch=es)
            ll_e, d1_e, d2_e = PhyloInference._edge_loglik_and_derivs_eig(es, lams, sc_q, sc_f, pw, rates, cw, 0.15)
            @test abs(ll_d - ll_e) < 1e-10
            @test abs(d1_d - d1_e) < 1e-9
            @test abs(d2_d - d2_e) < 1e-8
        end

        # M5c: Directional AA fit_ml respects optimize_topology=false and improves logL
        tr_aa = read_newick("(((T1:0.2,T2:0.3):0.25,(T3:0.15,T4:0.25):0.3):0.2,((T5:0.2,T6:0.25):0.3,(T7:0.15,T8:0.2):0.25):0.2);"; rooted=false)
        aln_aa = simulate_alignment(tr_aa, LG(), 120; rate_model=DiscreteGamma(0.8, 4), clock=NoClock(), rng=rng)
        dag_aa = @phylomodel begin
            alpha ~ Exponential(1.0)
            Q := LG()
            rm := DiscreteGamma(alpha, 4)
            tree ~ UniformTreePrior() => copy(tr_aa)
            seq ~ PhyloCTMC(tree, Q; rate_model=rm)
        end
        set_value!(dag_aa, :alpha, 0.5)
        clamp!(dag_aa, :seq, aln_aa)
        ll0 = loglikelihood(dag_aa)
        bips0 = bipartitions(dag_aa[:tree])
        res_nt = fit_ml(dag_aa; optimize_topology=false, use_directional=true, max_rounds=3)
        @test bipartitions(res_nt.trees[:tree]) == bips0
        @test res_nt.loglikelihood >= ll0 - 1e-6
        res_t = fit_ml(dag_aa; optimize_topology=true, use_directional=true, max_rounds=4)
        @test res_t.loglikelihood >= res_nt.loglikelihood - 1e-3
    end

    @testset "Polytomy-Aware ML Search (Scale-Aware NNI, Polytomy Collapse, Parsimony Multi-Start)" begin
        rng = MersenneTwister(202606)
        # 1. parsimony_stepwise_tree across DNA, AA, Codon, and all-constant alignment
        tr12 = read_newick("((((T1:0.002,T2:0.002):0.003,(T3:0.002,T4:0.002):0.003):0.002,((T5:0.002,T6:0.002):0.003,(T7:0.002,T8:0.002):0.003):0.002):0.002,((T9:0.002,T10:0.002):0.003,(T11:0.002,T12:0.002):0.003):0.002);"; rooted=false)
        Q_dna = GTR([1.0, 4.0, 1.0, 1.0, 4.5, 1.0], [0.28, 0.22, 0.22, 0.28])
        aln_dna = simulate_alignment(tr12, Q_dna, 3000; rate_model=DiscreteGamma(0.6, 4), clock=NoClock(), rng=rng)
        pt_dna = parsimony_stepwise_tree(aln_dna; rng=rng)
        @test pt_dna isa UnrootedTree
        @test ntips(pt_dna) == 12
        @test length(bipartitions(pt_dna)) == 9
        @test isfinite(tree_loglikelihood(aln_dna, pt_dna, Q_dna, DiscreteGamma(0.6, 4)))
        # All-constant DNA alignment edge case
        aln_const = SiteAlignment(["A", "B", "C", "D", "E"], fill("ACGTACGT", 5), DNAAlphabet())
        pt_const = parsimony_stepwise_tree(aln_const; rng=rng)
        @test ntips(pt_const) == 5 && length(bipartitions(pt_const)) == 2
        # AA & Codon parsimony_stepwise_tree
        aln_aa6 = simulate_alignment(read_newick("((T1:0.2,T2:0.2):0.2,(T3:0.2,T4:0.2):0.2,(T5:0.2,T6:0.2):0.2);"; rooted=false), LG(), 100; clock=NoClock(), rng=rng)
        pt_aa = parsimony_stepwise_tree(aln_aa6; rng=rng)
        @test ntips(pt_aa) == 6 && length(bipartitions(pt_aa)) == 3
        aln_cod6 = simulate_alignment(read_newick("((T1:0.2,T2:0.2):0.2,(T3:0.2,T4:0.2):0.2,(T5:0.2,T6:0.2):0.2);"; rooted=false), GY94(0.3, 3.0), 80; clock=NoClock(), rng=rng)
        pt_cod = parsimony_stepwise_tree(aln_cod6; rng=rng)
        @test ntips(pt_cod) == 6 && length(bipartitions(pt_cod)) == 3

        # 2. Scale-aware directional NNI & resolve_polytomies_ml! on a low-divergence scrambled polytomy tree
        # Deliberately scramble taxa across a zero-length internal backbone (branch lengths ~1e-6!)
        tr_bad = read_newick("((((T1:0.002,T5:0.002):0.000001,(T9:0.002,T2:0.002):0.000001):0.000001,((T6:0.002,T10:0.002):0.000001,(T3:0.002,T7:0.002):0.000001):0.000001):0.000001,((T11:0.002,T4:0.002):0.000001,(T8:0.002,T12:0.002):0.000001):0.000001);"; rooted=false)
        dag_p = @phylomodel begin
            pi ~ Dirichlet(ones(4)); er ~ Dirichlet(ones(6)); alpha ~ Exponential(1.0)
            Q := GTR(er, pi); rm := DiscreteGamma(alpha, 4)
            tree ~ UniformTreePrior() => copy(tr_bad)
            seq ~ PhyloCTMC(tree, Q; rate_model=rm)
        end
        set_value!(dag_p, :pi, empirical_frequencies(aln_dna))
        set_value!(dag_p, :er, [1.0, 4.0, 1.0, 1.0, 4.5, 1.0] ./ 12.5)
        set_value!(dag_p, :alpha, 0.6)
        clamp!(dag_p, :seq, aln_dna)
        ll_bad = loglikelihood(dag_p)
        changed = resolve_polytomies_ml!(dag_p, :tree; include_prior=false)
        @test changed
        @test loglikelihood(dag_p) > ll_bad + 10.0
        @test length(bipartitions(dag_p[:tree])) == 9

        # 3. End-to-end fit_ml with use_directional=true recovers true topology & matches true logL
        dag_ml = @phylomodel begin
            pi ~ Dirichlet(ones(4)); er ~ Dirichlet(ones(6)); alpha ~ Exponential(1.0)
            Q := GTR(er, pi); rm := DiscreteGamma(alpha, 4)
            tree ~ UniformTreePrior() => copy(tr_bad)
            seq ~ PhyloCTMC(tree, Q; rate_model=rm)
        end
        set_value!(dag_ml, :pi, empirical_frequencies(aln_dna))
        set_value!(dag_ml, :er, fill(1.0 / 6.0, 6))
        set_value!(dag_ml, :alpha, 0.5)
        clamp!(dag_ml, :seq, aln_dna)
        res_ml = fit_ml(dag_ml; use_directional=true, use_spr=true, n_starts=3, rng=MersenneTwister(7))
        ll_true = tree_loglikelihood(aln_dna, tr12, Q_dna, DiscreteGamma(0.6, 4))
        @test res_ml.loglikelihood >= ll_true - 2.0
        @test rf_distance(res_ml.trees[:tree], tr12) == 0
    end
end
