using Test
using Random
using Statistics
using LinearAlgebra
using Distributions
using ForwardDiff
using MCMCDiagnosticTools
using PhyloInference

@testset "L1–L5 Experiments" begin

    @testset "L1: General-D (D>=3) Constant Boole Kernel & Flat-Buffer TwoDemeSIR ODE" begin
        tr = read_newick("(((T1:1.2,T2:0.9):1.5,(T3:0.5,T4:0.4):2.2):1.8,((T5:1.1,T6:0.7):1.4,(T7:0.8,T8:0.3):1.9):1.2);"; rooted = true)

        # L1a: D=3 & D=5 asymmetric constant Island :PL2 primal + param AD + height AD
        for (Ne0, M0, ts) in [
            ([3.0, 1.5, 0.8], [0.0 0.6 0.1; 1.2 0.0 0.4; 0.2 1.5 0.0], [1, 1, 2, 2, 3, 2, 3, 1]),
            ([2.0, 1.5, 1.0, 2.5, 0.9], [0.0 0.4 0.1 0.2 0.0; 0.5 0.0 0.3 0.1 0.2; 0.2 0.6 0.0 0.2 0.1; 0.1 0.2 0.3 0.0 0.4; 0.3 0.1 0.2 0.5 0.0], [1, 2, 3, 4, 5, 1, 2, 3]),
        ]
            m = length(Ne0)
            S = zeros(8, m); for i in 1:8; S[i, ts[i]] = 1.0; end
            p = IslandStructuredCoalescentPrior(Ne0, M0; tip_states = ts, likelihood = :PL2)
            traj = demographic_trajectory(p, tr)
            ll_fast = tree_logpdf(p, tr)
            ll_sc = structured_coalescent_logpdf(tr.node_heights, tr, S, traj; likelihood = :PL2, enforce_pop_bound = false, use_2deme_fast = true)
            ll_ref = structured_coalescent_logpdf(tr.node_heights, tr, S, traj; likelihood = :PL2, min_substeps = 64, enforce_pop_bound = false, use_2deme_fast = false)
            @test abs(ll_fast - ll_ref) < 1e-8
            @test abs(ll_fast - ll_sc) < 1e-13

            offs = [(i, j) for i in 1:m for j in 1:m if i != j]
            x0 = vcat(Ne0, [M0[i, j] for (i, j) in offs])
            function mk_p(x)
                T = eltype(x)
                Mm = zeros(T, m, m)
                for (k, (i, j)) in enumerate(offs); Mm[i, j] = x[m + k]; end
                return IslandStructuredCoalescentPrior(x[1:m], Mm; tip_states = ts, likelihood = :PL2)
            end
            gf = ForwardDiff.gradient(x -> tree_logpdf(mk_p(x), tr), x0)
            gr = ForwardDiff.gradient(x -> begin
                pp = mk_p(x)
                structured_coalescent_logpdf(tr.node_heights, tr, S, demographic_trajectory(pp, tr); likelihood = :PL2, min_substeps = 64, enforce_pop_bound = false, use_2deme_fast = false)
            end, x0)
            @test maximum(abs.(gf .- gr)) < 1e-7

            nt = ntips(tr); hi0 = tr.node_heights[(nt+1):end]
            ghf = ForwardDiff.gradient(hi -> tree_logpdf(p, vcat(tr.node_heights[1:nt], hi), tr), hi0)
            ghr = ForwardDiff.gradient(hi -> structured_coalescent_logpdf(vcat(tr.node_heights[1:nt], hi), tr, S, traj; likelihood = :PL2, min_substeps = 64, enforce_pop_bound = false, use_2deme_fast = false), hi0)
            @test maximum(abs.(ghf .- ghr)) < 1e-7
        end

        # L1b: Flat-buffer TwoDemeSIR (:PL2 & :MASCOT) primal + ForwardDiff AD parity
        ts2 = [1, 1, 2, 2, 1, 2, 2, 1]
        S2 = zeros(8, 2); for i in 1:8; S2[i, ts2[i]] = 1.0; end
        x_sir = [0.45, 0.35, 0.08, 0.04, 0.15, 0.18, 0.05, 0.03]
        for lik in (:PL2, :MASCOT)
            mk_s(x) = TwoDemeSIRStructuredCoalescentPrior(x[1], x[2], x[5], x[6];
                beta12 = x[3], beta21 = x[4], m12 = x[7], m21 = x[8],
                N1 = 500.0, N2 = 400.0, I1_0 = 2.0, I2_0 = 2.0, t0 = 0.0, t1 = 15.0,
                tip_states = ts2, nsteps = 60, likelihood = lik)
            p_s = mk_s(x_sir)
            ll_f = tree_logpdf(p_s, tr)
            ll_r = structured_coalescent_logpdf(tr.node_heights, tr, S2, demographic_trajectory(p_s, tr); likelihood = lik, enforce_pop_bound = true, use_2deme_fast = false)
            @test abs(ll_f - ll_r) < 1e-12
            gf = ForwardDiff.gradient(x -> tree_logpdf(mk_s(x), tr), x_sir)
            gr = ForwardDiff.gradient(x -> begin
                pp = mk_s(x)
                structured_coalescent_logpdf(tr.node_heights, tr, S2, demographic_trajectory(pp, tr); likelihood = lik, enforce_pop_bound = true, use_2deme_fast = false)
            end, x_sir)
            @test maximum(abs.(gf .- gr)) < 1e-12
        end
    end

    @testset "L2: GLMDiscreteTraitModel, DiscreteTrait Simulator & Exact markov_jump_skyline" begin
        rng = MersenneTwister(303)
        tr = read_newick("(((T1:1.2,T2:0.9):1.5,(T3:0.5,T4:0.4):2.2):1.8,(T5:1.1,T6:0.7):3.4);"; rooted = true)
        alpha = DiscreteTraitAlphabet(["Avian", "Cattle", "OtherMammal"])
        aln = discrete_trait_alignment(["T1", "T2", "T3", "T4", "T5", "T6"], ["Avian", "Avian", "Cattle", "OtherMammal", "Cattle", "OtherMammal"], alpha)
        clk = StrictClock(0.45)
        edges = collect(range(0.0, root_height(tr) + 0.01; length = 6))

        # 1. Exact sum rules on symmetric & asymmetric reducible-sink models
        for (sym, rates, inds) in [
            (true,  [1.2, 0.5, 0.8], ones(3)),
            (false, [1.5, 0.0, 0.9, 0.6, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        ]
            tm = DiscreteTraitModel(rates, fill(1/3, 3); alphabet = alpha, symmetric = sym, indicators = inds)
            tot = expected_markov_jumps_and_rewards(tr, aln, tm, clk)
            sky = markov_jump_skyline(tr, aln, tm, clk; bin_edges = edges)
            @test maximum(abs.(dropdims(sum(sky.jumps_bins; dims = 3); dims = 3) .- tot.jumps)) < 1e-12
            @test maximum(abs.(dropdims(sum(sky.rewards_bins; dims = 2); dims = 2) .- tot.rewards_time)) < 1e-12
            @test maximum(abs.(dropdims(sum(sky.rewards_bins; dims = 1); dims = 1) .- sky.branch_length_bins)) < 1e-12
            @test abs(sum(sky.branch_length_bins) - tree_length(tr)) < 1e-12
        end

        # 2. GLMDiscreteTraitModel + multi-character DiscreteTraitAlphabet simulator
        K = 4
        alpha4 = DiscreteTraitAlphabet(["RegionA", "RegionB", "RegionC", "RegionD"])
        X_mats = [randn(rng, K, K) for _ in 1:3]
        X_std = standardize_glm_predictors(glm_design_matrix(X_mats; symmetric = false))
        @test size(X_std) == (K * (K - 1), 3)
        @test all(abs(mean(view(X_std, :, p))) < 1e-12 for p in 1:3)
        tm_glm = GLMDiscreteTraitModel(X_mats, [1.5, -1.0, 0.0], fill(1/K, K); alphabet = alpha4, indicators = [1.0, 1.0, 0.0], symmetric = false)
        @test tm_glm isa DiscreteTraitModel
        @test tm_glm.is_valid
        aln_sim = simulate_alignment(tr, tm_glm, 15; clock = StrictClock(0.5), rng = rng)
        @test nsites(aln_sim) == 15
        @test npatterns(aln_sim) <= 15
        @test isfinite(tree_loglikelihood(aln_sim, tr, tm_glm, UniformRates(), StrictClock(0.5)))
        @test tree_loglikelihood(aln_sim, tr, tm_glm, UniformRates(), StrictClock(0.5)) < -1.0
    end

    @testset "L3: HeteroCoordinatedCrownRateOperator & Epoch-Filtered Skygrid UpDown" begin
        # 1. Exact ForwardDiff Jacobian & zero-pruning subs invariance on 8t heterochronous tree
        tr = read_newick("(((T1:0.4,T2:0.6):0.5,(T3:1.8,T4:0.3):0.4):1.8,((T5:0.5,T6:0.7):0.6,(T7:0.2,T8:0.9):1.5):1.3);"; rooted = true)
        nt = ntips(tr); ntot = ntotal_nodes(tr); r_idx = root_node(tr)
        h_cut = maximum(tr.node_heights[1:nt])
        above_nodes = [v for v in (nt+1):ntot if tr.node_heights[v] > h_cut]
        active_e = [k for k in 1:ntot if k != r_idx]
        n_ab_e = count(k -> tr.node_heights[k] > h_cut, active_e)
        n_cr_e = count(k -> tr.node_heights[k] <= h_cut && tr.node_heights[tr.parent[k]] > h_cut, active_e)
        alpha_s = (n_ab_e + 0.5 * n_cr_e) / (ntot - 1)
        rng = MersenneTwister(404)
        r0 = [0.02 * exp(0.3 * randn(rng)) for _ in 1:ntot]
        u = 0.21
        x0 = vcat([tr.node_heights[v] for v in above_nodes], [r0[k] for k in active_e], [0.02, 3.0])
        function T_l3(x)
            T = eltype(x); c = exp(u); ic = exp(-u)
            na = length(above_nodes); ne_len = length(active_e)
            y = Vector{T}(undef, length(x))
            h_all = Vector{T}(undef, ntot)
            for v in 1:ntot; h_all[v] = T(tr.node_heights[v]); end
            for (i, v) in enumerate(above_nodes); h_all[v] = x[i]; y[i] = h_cut + c * (x[i] - h_cut); end
            for (j, k) in enumerate(active_e)
                p = tr.parent[k]; rk = x[na + j]
                if tr.node_heights[k] > h_cut
                    y[na + j] = rk * ic
                elseif tr.node_heights[p] > h_cut
                    hp_old = h_all[p]; hp_new = h_cut + c * (hp_old - h_cut); hk = h_all[k]
                    y[na + j] = rk * ((hp_old - hk) / (hp_new - hk))
                else
                    y[na + j] = rk
                end
            end
            y[na + ne_len + 1] = x[na + ne_len + 1] * exp(-alpha_s * u)
            y[na + ne_len + 2] = x[na + ne_len + 2] * c
            return y
        end
        fd_ld = log(abs(det(ForwardDiff.jacobian(T_l3, x0))))
        an_ld = length(above_nodes) * u - n_ab_e * u - alpha_s * u + u
        for k in active_e
            p = tr.parent[k]
            if tr.node_heights[k] <= h_cut && tr.node_heights[p] > h_cut
                hp_old = tr.node_heights[p]; hk = tr.node_heights[k]
                an_ld += log((hp_old - hk) / (h_cut + exp(u) * (hp_old - h_cut) - hk))
            end
        end
        @test abs(fd_ld - an_ld) < 1e-12

        # 2. Auto-wiring check on heterochronous UCLN & smoke stepping
        aln = simulate_alignment(tr, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), 150; clock = UCLNClock(r0, 0.02, 0.25), rng = rng)
        dag = ModelDAG()
        add_stochastic!(dag, :kappa, Symbol[], d -> LogNormal(0.5, 1.0); init = 2.0)
        add_stochastic!(dag, :Ne, Symbol[], d -> LogNormal(0.5, 1.0); init = 2.0)
        add_stochastic!(dag, :ucld_mean, Symbol[], d -> LogNormal(-4.0, 1.0); init = 0.02)
        add_stochastic!(dag, :ucld_stdev, Symbol[], d -> Exponential(0.5); init = 0.25)
        add_stochastic!(dag, :branch_rates, [:ucld_mean, :ucld_stdev],
            d -> BranchRatePrior(LogNormal(log(d[:ucld_mean]) - 0.5 * d[:ucld_stdev]^2, d[:ucld_stdev]), ntot, r_idx);
            init = copy(r0))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(tr))
        add_deterministic!(dag, :sm, [:kappa], d -> HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]))
        add_deterministic!(dag, :clk, [:branch_rates, :ucld_mean, :ucld_stdev], d -> UCLNClock(d[:branch_rates], d[:ucld_mean], d[:ucld_stdev]))
        add_stochastic!(dag, :aln, [:tree, :sm, :clk], d -> PhyloCTMC(d[:tree], d[:sm]; clock = d[:clk]); init = aln)
        clamp!(dag, :aln, aln); evaluate!(dag; force_full = true)
        ops = default_operators(dag; continuous_sampler = :MH, include_topology = false)
        crown_ops = filter(o -> o isa HeteroCoordinatedCrownRateOperator, ops)
        @test length(crown_ops) == 1
        ll_before = loglikelihood(dag)
        for _ in 1:20
            step_operator!(crown_ops[1], dag, rng)
        end
        @test isfinite(logjoint(dag))
        # Zero-pruning invariance verified against fresh full evaluation!
        ll_cached = loglikelihood(dag)
        evaluate!(dag; force_full = true)
        @test abs(ll_cached - loglikelihood(dag)) < 1e-10
    end

    @testset "L4 & L5: Float32Backend Full Adjoint Delegation, Zero msg_bufs/Compact-Tip RAM & Threaded Parity" begin
        rng = MersenneTwister(505)
        tr = read_newick("(((T1:0.2,T2:0.3):0.4,(T3:0.1,T4:0.5):0.3):0.4,((T5:0.2,T6:0.2):0.3,(T7:0.4,T8:0.1):0.2):0.5);"; rooted = true)

        for (sm, rm) in [
            (HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), DiscreteGamma(0.7, 4)),
            (LG(), DiscreteGamma(0.8, 4)),
            (GY94(0.3, 3.0, fill(1.0 / 61.0, 61)), UniformRates()),
        ]
            aln = simulate_alignment(tr, sm, 150; rate_model = rm, rng = rng)
            c64 = make_likelihood_cache(NativeBackend(), aln, tr, sm, rm)
            c32_1 = make_likelihood_cache(Float32Backend(threaded = false), aln, tr, sm, rm)
            c32_t = make_likelihood_cache(Float32Backend(threaded = true), aln, tr, sm, rm)

            # L5a & L5c: Zero per-node msg_bufs AND zero tip-partial RAM on compact tips!
            @test all(isempty, c32_t.msg_bufs)
            @test all(c32_t.tip_is_compact)
            @test all(isempty(c32_t.partials[u][1]) for u in 1:ntips(tr))

            # L5b: Exact threaded vs single-threaded & FP64 parity (verifying zero Box race!)
            ll64 = tree_loglikelihood!(c64, tr, sm, rm; force_full = true)
            ll32_1 = tree_loglikelihood!(c32_1, tr, sm, rm; force_full = true)
            ll32_t = tree_loglikelihood!(c32_t, tr, sm, rm; force_full = true)
            @test abs(ll32_t - ll32_1) < 1e-4
            @test abs(ll32_t - ll64) / max(1.0, abs(ll64)) < 1e-5

            # L4: loglikelihood_and_full_adjoint delegation parity vs Native FP64
            adj64 = loglikelihood_and_full_adjoint(c64, tr, sm, rm, NoClock())
            adj32 = loglikelihood_and_full_adjoint(c32_t, tr, sm, rm, NoClock())
            @test abs(adj32.loglik - adj64.loglik) < 1e-10
            @test maximum(abs.(adj32.grad_subs .- adj64.grad_subs)) < 1e-10
        end
    end

end
