using Test
using Random
using Statistics
using Distributions
using LinearAlgebra
using LogDensityProblems
using PhyloInference

@testset "Final 3-Model Review Regressions (All 21 Fixes)" begin
    # Helper: simulate an ultrametric Kingman coalescent TimeTree deterministically
    function _sim_coalescent_tree(nt::Int, Ne::Float64; rng::AbstractRNG)
        active = [(string("T", i), 0.0) for i in 1:nt]
        t = 0.0
        while length(active) > 1
            k = length(active)
            rate = k * (k - 1) / (2.0 * Ne)
            t += randexp(rng) / rate
            i = rand(rng, 1:k)
            j = rand(rng, 1:(k - 1))
            j >= i && (j += 1)
            a, ha = active[i]
            b, hb = active[j]
            da = max(t - ha, 1e-4)
            db = max(t - hb, 1e-4)
            merged = ("($a:$da,$b:$db)", t)
            hi, lo = max(i, j), min(i, j)
            deleteat!(active, hi)
            deleteat!(active, lo)
            push!(active, merged)
        end
        return read_newick(active[1][1] * ";"; rooted = true)
    end

    _to_unrooted(tr::TimeTree) = read_newick(write_newick(tr); rooted = false)

    function _make_small_dna(seed::Int, nt::Int = 8, nsites::Int = 120)
        rng = MersenneTwister(seed)
        tr = _sim_coalescent_tree(nt, 2.0; rng = rng)
        aln = simulate_alignment(tr, HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), nsites;
                                 clock = StrictClock(0.15), rng = rng)
        return tr, aln
    end

    # --------------------------------------------------------------------------
    # #1: NUTS early-exit z_work validity guard (no corrupted -Inf state left in DAG)
    # --------------------------------------------------------------------------
    @testset "#1 NUTS early-exit z_work_valid guard" begin
        tr, aln = _make_small_dna(1001, 6, 80)
        dag = ModelDAG()
        add_stochastic!(dag, :theta, Symbol[], _ -> Normal(0.0, 1.0); init = 0.0)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(0.0, 0.5); init = 2.0)
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_stochastic!(dag, :u_obs, [:theta], d -> Uniform(d[:theta] - 1.0, d[:theta] + 1.0))
        clamp!(dag, :u_obs, 0.0)
        add_stochastic!(dag, :seq, [:tree, :kappa],
                        d -> PhyloCTMC(d[:tree], HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]); clock = StrictClock(0.15)))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        ldp = compile_continuous_block(dag; params = [:theta, :kappa], include_trees = false)
        z_good = pack_unconstrained(ldp)
        lp_good, _ = LogDensityProblems.logdensity_and_gradient(ldp, z_good)
        @test isfinite(lp_good)
        @test ldp.z_work_valid
        @test ldp.z_work == z_good

        # Trigger early -Inf return via out-of-support theta=5.0 (u_obs=0.0 outside [4,6])
        z_bad = copy(z_good)
        z_bad[1] = 5.0
        lp_bad, _ = LogDensityProblems.logdensity_and_gradient(ldp, z_bad)
        @test !isfinite(lp_bad)
        @test !ldp.z_work_valid
        @test ldp.z_work == z_good

        # Run NUTSOperator with large step size that induces divergences mid-trajectory
        unpack_unconstrained!(ldp, z_good)
        evaluate!(dag; force_full = true)
        op = NUTSOperator(; params = [:theta, :kappa], include_trees = false, step_size = 1.5, max_depth = 3)
        op.adapt = false
        rng = MersenneTwister(1002)
        for _ in 1:15
            step_operator!(op, dag, rng)
            lj_cached = logjoint(dag)
            evaluate!(dag; force_full = true)
            lj_fresh = logjoint(dag)
            @test isfinite(lj_cached)
            @test isapprox(lj_cached, lj_fresh; atol = 1e-10)
        end
    end

    # --------------------------------------------------------------------------
    # #2: _eval_ctmc_incremental! & UCLN HMC respect PhyloCTMC rate_multiplier
    # --------------------------------------------------------------------------
    @testset "#2 Incremental & UCLN HMC respect rate_multiplier" begin
        tr, aln = _make_small_dna(1003, 6, 100)
        ntot = ntotal_nodes(tr)
        r_idx = root_node(tr)
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_stochastic!(dag, :ucld_mean, Symbol[], _ -> LogNormal(log(0.1), 0.5); init = 0.1)
        add_stochastic!(dag, :ucld_sd, Symbol[], _ -> Exponential(0.3); init = 0.25)
        add_stochastic!(dag, :rates, [:ucld_mean, :ucld_sd],
                        d -> BranchRatePrior(LogNormal(log(d[:ucld_mean]) - 0.5 * d[:ucld_sd]^2, d[:ucld_sd]), ntot, r_idx);
                        init = fill(0.1, ntot))
        add_deterministic!(dag, :clock, [:rates, :ucld_mean, :ucld_sd],
                           d -> UncorrelatedRelaxedClock(d[:rates], LogNormal(log(d[:ucld_mean]) - 0.5 * d[:ucld_sd]^2, d[:ucld_sd])))
        add_stochastic!(dag, :seq, [:tree, :clock],
                        d -> PhyloCTMC(d[:tree], HKY85(3.0, [0.3, 0.2, 0.2, 0.3]); rate_model = DiscreteGamma(0.8, 4), clock = d[:clock], rate_multiplier = 2.5))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        rng = MersenneTwister(1004)
        ops = AbstractPhyloOperator[
            BactrianVectorScaleOperator(:rates; skip_index = r_idx, delta = 0.4),
            UCLNRateSwapOperator(:tree, :rates; delta = 0.3),
            UCLNNonCenteredHMCOperator(:tree, :rates, :ucld_mean, :ucld_sd; n_leapfrog = 2, step_size = 0.05),
            UCLNJointHeightRateHMCOperator(:tree, :rates, :ucld_mean, :ucld_sd; n_leapfrog = 2, step_size = 0.03),
        ]
        for op in ops
            for _ in 1:6
                step_operator!(op, dag, rng)
                ll_dag = loglikelihood(dag)
                rm_scaled = PhyloInference._scale_rate_model(DiscreteGamma(0.8, 4), 2.5)
                ll_ref = tree_loglikelihood(aln, dag[:tree], HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), rm_scaled, dag[:clock])
                @test isapprox(ll_dag, ll_ref; atol = 1e-8)
            end
        end
    end

    # --------------------------------------------------------------------------
    # #3: Multi-start fit_ml clears inherited cache for permuted tip orders
    # --------------------------------------------------------------------------
    @testset "#3 Multi-start fit_ml cache matches permuted tip labels" begin
        tr, aln = _make_small_dna(1005, 8, 150)
        ut_init = _to_unrooted(tr)
        rev_labels = reverse(copy(ut_init.tip_labels))
        ut_rev = UnrootedTree(
            ut_init.ntips,
            ut_init.ninternal,
            rev_labels,
            copy(ut_init.parent),
            [copy(c) for c in ut_init.children],
            copy(ut_init.branch_length),
            trues(ntotal_nodes(ut_init))
        )
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(Exponential(0.1)); init = ut_rev)
        add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = NoClock()))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        res = fit_ml(dag; n_starts = 3, max_rounds = 2, use_spr = false, rng = MersenneTwister(1006))
        ll_fresh = tree_loglikelihood(aln, res.dag[:tree], JC69(), UniformRates(), NoClock())
        @test isapprox(res.loglikelihood, ll_fresh; atol = 1e-7)
    end

    # --------------------------------------------------------------------------
    # #4: Rejected multi-eval HMC/NUTS on AA20 (non-tiled) invalidates partials
    # --------------------------------------------------------------------------
    @testset "#4 Rejected AA20 NUTS invalidates double-buffered partials" begin
        rng = MersenneTwister(1007)
        tr = _sim_coalescent_tree(6, 1.5; rng = rng)
        aln_aa = simulate_alignment(tr, LG(), 40; clock = StrictClock(0.2), rng = rng)
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(1.5); init = copy(tr))
        add_stochastic!(dag, :seq, [:tree],
                        d -> PhyloCTMC(d[:tree], LG(); clock = StrictClock(0.2), backend = NativeBackend(threaded = false)))
        clamp!(dag, :seq, aln_aa)
        evaluate!(dag; force_full = true)

        op_hmc = NUTSOperator(; params = nothing, include_continuous = false, include_trees = true,
                              use_nuts = false, n_leapfrog = 4, step_size = 5.0)
        op_hmc.adapt = false
        accepted = step_operator!(op_hmc, dag, rng)
        @test !accepted
        @test !dag.nodes[:seq].cache.partials_valid
        op_h = BactrianNodeHeightOperator(:tree; sigma = 0.4)
        for _ in 1:8
            step_operator!(op_h, dag, rng)
            ll_inc = loglikelihood(dag)
            ll_ref = tree_loglikelihood(aln_aa, dag[:tree], LG(), UniformRates(), StrictClock(0.2))
            @test isapprox(ll_inc, ll_ref; atol = 1e-9)
        end
    end

    # --------------------------------------------------------------------------
    # #5: Delegated gradients invalidate SiteRepeat / Float32 / Beagle caches
    # --------------------------------------------------------------------------
    @testset "#5 Delegated gradients invalidate non-native caches" begin
        tr, aln = _make_small_dna(1008, 8, 120)
        sub = HKY85(2.5, [0.3, 0.2, 0.2, 0.3])
        rm = DiscreteGamma(0.8, 4)
        clk = StrictClock(0.15)
        ntot = ntotal_nodes(tr)
        gs = zeros(Float64, ntot)

        caches = AbstractLikelihoodCache[
            SiteRepeatLikelihoodCache(aln, tr, sub, rm; threaded = false),
            Float32TreeLikelihoodCache(aln, tr, sub, rm; threaded = false),
        ]
        if beagle_available()
            push!(caches, BeagleTreeLikelihoodCache(aln, tr, sub, rm; backend = BeagleBackend(precision = :double, threads = 1)))
        end

        for cache in caches
            tr_c = copy(tr)
            ll0 = tree_loglikelihood!(cache, tr_c, sub, rm, clk; force_full = true)
            @test isfinite(ll0)
            @test cache.partials_valid

            r = root_node(tr_c)
            tr_c.node_heights[r] *= 1.35
            sync_branch_lengths!(tr_c)
            mark_all_dirty!(tr_c)
            ll_g = loglikelihood_and_branch_gradient!(gs, cache, tr_c, sub, rm, clk)
            @test !cache.partials_valid
            @test isapprox(cache.last_loglik, ll_g; atol = 1e-10)
            @test !any(tr_c.dirty)

            ll_after = tree_loglikelihood!(cache, tr_c, sub, rm, clk; force_full = false)
            ll_ref = tree_loglikelihood(aln, tr_c, sub, rm, clk)
            tol = cache isa Float32TreeLikelihoodCache ? 1e-2 : 1e-8
            @test cache.partials_valid
            @test isapprox(ll_after, ll_ref; atol = tol)

            tr_c.node_heights[r] *= 0.85
            sync_branch_lengths!(tr_c)
            mark_all_dirty!(tr_c)
            adj = loglikelihood_and_full_adjoint(cache, tr_c, sub, rm, clk)
            @test !cache.partials_valid
            @test isapprox(cache.last_loglik, adj.loglik; atol = 1e-10)
            ll_after2 = tree_loglikelihood!(cache, tr_c, sub, rm, clk; force_full = false)
            ll_ref2 = tree_loglikelihood(aln, tr_c, sub, rm, clk)
            @test isapprox(ll_after2, ll_ref2; atol = tol)
        end
    end

    # --------------------------------------------------------------------------
    # #6: Coordinated height-rate operators with mixed-clock shared tree & dets
    # --------------------------------------------------------------------------
    @testset "#6 CoordinatedHeightRate/Subtree/Crown with shared StrictClock partition" begin
        tr, aln1 = _make_small_dna(1009, 8, 90)
        rng = MersenneTwister(1010)
        aln2 = simulate_alignment(tr, JC69(), 90; clock = StrictClock(0.25), rng = rng)
        ntot = ntotal_nodes(tr)
        r_idx = root_node(tr)

        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_deterministic!(dag, :tree_len, [:tree], d -> tree_length(d[:tree]))
        add_stochastic!(dag, :rates, Symbol[], _ -> BranchRatePrior(LogNormal(log(0.15) - 0.02, 0.2), ntot, r_idx);
                        init = fill(0.15, ntot))
        add_deterministic!(dag, :clock1, [:rates],
                           d -> UncorrelatedRelaxedClock(d[:rates], LogNormal(log(0.15) - 0.02, 0.2)))
        add_stochastic!(dag, :seq1, [:tree, :clock1], d -> PhyloCTMC(d[:tree], HKY85(2.5, [0.3, 0.2, 0.2, 0.3]); clock = d[:clock1]))
        clamp!(dag, :seq1, aln1)
        add_stochastic!(dag, :seq2, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = StrictClock(0.25)))
        clamp!(dag, :seq2, aln2)
        evaluate!(dag; force_full = true)

        ops = AbstractPhyloOperator[
            CoordinatedHeightRateOperator(:tree, :rates; sigma = 0.5),
            CoordinatedSubtreeRateOperator(:tree, :rates; delta = 0.25),
            HeteroCoordinatedCrownRateOperator(:tree, :rates; delta = 0.25),
        ]
        for op in ops
            for _ in 1:12
                step_operator!(op, dag, rng)
                lj_cached = logjoint(dag)
                tl_cached = dag[:tree_len]
                @test isapprox(tl_cached, tree_length(dag[:tree]); atol = 1e-12)
                evaluate!(dag; force_full = true)
                lj_fresh = logjoint(dag)
                @test isapprox(lj_cached, lj_fresh; atol = 1e-9)
            end
        end

        # Pure-UCLN fast path refreshes tree deterministic node :tree_len!
        dag_pure = ModelDAG()
        add_stochastic!(dag_pure, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_deterministic!(dag_pure, :tree_len, [:tree], d -> tree_length(d[:tree]))
        add_stochastic!(dag_pure, :rates, Symbol[], _ -> BranchRatePrior(LogNormal(log(0.15) - 0.02, 0.2), ntot, r_idx);
                        init = fill(0.15, ntot))
        add_deterministic!(dag_pure, :clock1, [:rates],
                           d -> UncorrelatedRelaxedClock(d[:rates], LogNormal(log(0.15) - 0.02, 0.2)))
        add_stochastic!(dag_pure, :seq1, [:tree, :clock1], d -> PhyloCTMC(d[:tree], HKY85(2.5, [0.3, 0.2, 0.2, 0.3]); clock = d[:clock1]))
        clamp!(dag_pure, :seq1, aln1)
        evaluate!(dag_pure; force_full = true)
        op_pure = CoordinatedHeightRateOperator(:tree, :rates; sigma = 0.6)
        n_acc = 0
        for _ in 1:25
            acc = step_operator!(op_pure, dag_pure, rng)
            acc && (n_acc += 1)
            @test isapprox(dag_pure[:tree_len], tree_length(dag_pure[:tree]); atol = 1e-12)
        end
        @test n_acc > 0
    end

    # --------------------------------------------------------------------------
    # #7: likelihood_beta == 0 leaves clamped_ctmcs dirty & NRPT NUTS matches fresh
    # --------------------------------------------------------------------------
    @testset "#7 likelihood_beta == 0 leaves CTMC dirty and NRPT NUTS exact" begin
        tr, aln = _make_small_dna(1011, 6, 80)
        dag = ModelDAG()
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(0.5, 0.5); init = 2.0)
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_stochastic!(dag, :seq, [:tree, :kappa],
                        d -> PhyloCTMC(d[:tree], HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]); clock = StrictClock(0.15)))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)
        dag.likelihood_beta = 0.0

        ldp = compile_continuous_block(dag; params = [:kappa], include_trees = false)
        z_new = [log(5.5)]
        lp, _ = LogDensityProblems.logdensity_and_gradient(ldp, z_new)
        @test isfinite(lp)
        @test dag.nodes[:seq].dirty
        @test !ldp.z_work_valid

        ll_dag = loglikelihood(dag)
        ll_ref = tree_loglikelihood(aln, dag[:tree], HKY85(5.5, [0.3, 0.2, 0.2, 0.3]), UniformRates(), StrictClock(0.15))
        @test isapprox(ll_dag, ll_ref; atol = 1e-9)

        dag.likelihood_beta = 1.0
        evaluate!(dag; force_full = true)
        res = sample_nrpt(dag; n_chains = 3, beta_min = 0.0, n_rounds = 4, burnin_rounds = 1, n_local = 3,
                          continuous_sampler = :NUTS, rng = MersenneTwister(1012))
        @test length(res.betas) == 3
        @test !isempty(res.posterior.logjoint)
        @test isfinite(res.posterior.logjoint[end])
    end

    # --------------------------------------------------------------------------
    # #8: score_narrow_exchange_directional! & compute_path_up_message! after L2-tiled adjoint
    # --------------------------------------------------------------------------
    @testset "#8 Directional local NNI after L2-tiled DNA4 adjoint" begin
        tr, aln = _make_small_dna(1013, 8, 120)
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_stochastic!(dag, :seq, [:tree],
                        d -> PhyloCTMC(d[:tree], HKY85(2.5, [0.3, 0.2, 0.2, 0.3]); clock = StrictClock(0.15), backend = NativeBackend(threaded = false)))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        tr_d = dag[:tree]::TimeTree
        r = root_node(tr_d)
        tr_d.node_heights[r] *= 1.4
        sync_branch_lengths!(tr_d)
        mark_all_dirty!(tr_d)
        cache = dag.nodes[:seq].cache::TreeLikelihoodCache
        gs = zeros(Float64, ntotal_nodes(tr_d))
        loglikelihood_and_branch_gradient!(gs, cache, tr_d, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), UniformRates(), StrictClock(0.15))
        @test !cache.partials_valid

        nt = ntips(tr_d)
        p = 0; g = 0; aunt = 0; c1 = 0; c2 = 0
        for u in (nt + 1):ntotal_nodes(tr_d)
            pu = tr_d.parent[u]
            if pu != 0 && length(tr_d.children[u]) == 2
                sibs = [w for w in tr_d.children[pu] if w != u]
                if !isempty(sibs) && tr_d.node_heights[sibs[1]] < tr_d.node_heights[u]
                    p = u; g = pu; aunt = sibs[1]; c1 = tr_d.children[u][1]; c2 = tr_d.children[u][2]
                    break
                end
            end
        end
        @test p > 0

        sc_ref = Ref{Union{Nothing, PhyloInference.DirectionalScratch}}(nothing)
        ll1_dir, ll2_dir = PhyloInference.score_narrow_exchange_directional!(sc_ref, dag, :tree, p, g, aunt, c1, c2)
        @test cache.partials_valid

        tr1 = copy(tr_d)
        PhyloInference._apply_narrow_swap!(tr1, p, g, c1, aunt)
        ll1_ref = tree_loglikelihood(aln, tr1, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), UniformRates(), StrictClock(0.15))
        tr2 = copy(tr_d)
        PhyloInference._apply_narrow_swap!(tr2, p, g, c2, aunt)
        ll2_ref = tree_loglikelihood(aln, tr2, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), UniformRates(), StrictClock(0.15))
        @test isapprox(ll1_dir, ll1_ref; atol = 1e-8)
        @test isapprox(ll2_dir, ll2_ref; atol = 1e-8)
    end

    # --------------------------------------------------------------------------
    # #9: _model_fingerprint distinguishes PoissonAA frequencies and GTR swaps
    # --------------------------------------------------------------------------
    @testset "#9 _model_fingerprint distinguishes PoissonAA & GTR" begin
        rng = MersenneTwister(1014)
        tr = _sim_coalescent_tree(6, 1.0; rng = rng)
        aln_aa = simulate_alignment(tr, LG(), 40; clock = StrictClock(0.2), rng = rng)
        pi1 = fill(1.0 / 20.0, 20)
        pi2 = [i <= 10 ? 0.08 : 0.02 for i in 1:20]
        m1 = PoissonAA(pi1)
        m2 = PoissonAA(pi2)
        cache_aa = TreeLikelihoodCache(aln_aa, tr, m1, UniformRates(); threaded = false)
        ll1 = tree_loglikelihood!(cache_aa, tr, m1, UniformRates(), StrictClock(0.2))
        ll2_reuse = tree_loglikelihood!(cache_aa, tr, m2, UniformRates(), StrictClock(0.2))
        ll2_fresh = tree_loglikelihood(aln_aa, tr, m2, UniformRates(), StrictClock(0.2))
        @test abs(ll1 - ll2_fresh) > 1e-3
        @test isapprox(ll2_reuse, ll2_fresh; atol = 1e-9)

        tr_dna, aln_dna = _make_small_dna(1015, 6, 100)
        pi_eq = [0.25, 0.25, 0.25, 0.25]
        g1 = GTR([1.0, 2.0, 1.0, 4.0, 1.0, 1.0], pi_eq)
        g2 = GTR([1.0, 4.0, 1.0, 2.0, 1.0, 1.0], pi_eq)
        cache_dna = TreeLikelihoodCache(aln_dna, tr_dna, g1, UniformRates(); threaded = false)
        llg1 = tree_loglikelihood!(cache_dna, tr_dna, g1, UniformRates(), StrictClock(0.2))
        llg2_reuse = tree_loglikelihood!(cache_dna, tr_dna, g2, UniformRates(), StrictClock(0.2))
        llg2_fresh = tree_loglikelihood(aln_dna, tr_dna, g2, UniformRates(), StrictClock(0.2))
        @test abs(llg1 - llg2_fresh) > 1e-4
        @test isapprox(llg2_reuse, llg2_fresh; atol = 1e-9)
    end

    # --------------------------------------------------------------------------
    # #10: Float32TreeLikelihoodCache multi-threaded asymmetric scaling
    # --------------------------------------------------------------------------
    @testset "#10 Float32 multi-worker asymmetric scaling & incremental rollback" begin
        rng = MersenneTwister(1016)
        tr = _sim_coalescent_tree(36, 3.0; rng = rng)
        aln = simulate_alignment(tr, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), 400; clock = StrictClock(0.15), rng = rng)
        sub = HKY85(2.5, [0.3, 0.2, 0.2, 0.3])
        rm = DiscreteGamma(0.5, 4)
        clk = StrictClock(0.15)
        cache_f32 = Float32TreeLikelihoodCache(aln, tr, sub, rm; threaded = true)
        for u in (ntips(tr) + 1):ntotal_nodes(tr)
            fill!(cache_f32.cum_scales[u][1], -999.0f0)
            fill!(cache_f32.cum_scales[u][2], -999.0f0)
        end
        ll0 = tree_loglikelihood!(cache_f32, tr, sub, rm, clk; force_full = true)
        ll0_ref = tree_loglikelihood(aln, tr, sub, rm, clk)
        @test isapprox(ll0, ll0_ref; rtol = 1e-4)

        checkpoint_cache!(cache_f32)
        u_int = ntips(tr) + 3
        p_u = tr.parent[u_int]
        h_lo = maximum(tr.node_heights[c] for c in tr.children[u_int])
        h_hi = p_u == 0 ? tr.node_heights[u_int] * 1.3 : tr.node_heights[p_u]
        h_old = tr.node_heights[u_int]
        tr.node_heights[u_int] = 0.5 * (h_lo + h_hi)
        sync_branch_lengths!(tr)
        mark_dirty_to_root!(tr, u_int)
        ll1 = tree_loglikelihood!(cache_f32, tr, sub, rm, clk; force_full = false)
        ll1_ref = tree_loglikelihood(aln, tr, sub, rm, clk)
        @test isapprox(ll1, ll1_ref; rtol = 1e-4)

        tr.node_heights[u_int] = h_old
        sync_branch_lengths!(tr)
        clear_dirty!(tr)
        rollback_cache!(cache_f32)
        u_int2 = ntips(tr) + 4
        p_u2 = tr.parent[u_int2]
        h_lo2 = maximum(tr.node_heights[c] for c in tr.children[u_int2])
        h_hi2 = p_u2 == 0 ? tr.node_heights[u_int2] * 1.3 : tr.node_heights[p_u2]
        tr.node_heights[u_int2] = 0.5 * (h_lo2 + h_hi2)
        sync_branch_lengths!(tr)
        mark_dirty_to_root!(tr, u_int2)
        ll2 = tree_loglikelihood!(cache_f32, tr, sub, rm, clk; force_full = false)
        ll2_ref = tree_loglikelihood(aln, tr, sub, rm, clk)
        @test isapprox(ll2, ll2_ref; rtol = 1e-4)
    end

    # --------------------------------------------------------------------------
    # #11: resolve_polytomies_ml! with >= 2 disjoint collapsed polytomies
    # --------------------------------------------------------------------------
    @testset "#11 Multi-component resolve_polytomies_ml!" begin
        rng = MersenneTwister(1017)
        tr_true = _sim_coalescent_tree(12, 2.0; rng = rng)
        aln = simulate_alignment(tr_true, JC69(), 400; clock = StrictClock(0.2), rng = rng)
        ut = _to_unrooted(tr_true)
        nt = ntips(ut)
        r = root_node(ut)
        for u in (nt + 1):ntotal_nodes(ut)
            u == r && continue
            ut.branch_length[u] = 1e-7
        end
        for _ in 1:6
            for u in (nt + 2):ntotal_nodes(ut)
                p = ut.parent[u]
                if p != 0 && length(ut.children[u]) == 2
                    sibs = [w for w in ut.children[p] if w != u]
                    if !isempty(sibs)
                        c = ut.children[u][1]
                        s = sibs[1]
                        PhyloInference._replace_child!(ut.children, u, c, s)
                        PhyloInference._replace_child!(ut.children, p, s, c)
                        ut.parent[s] = u; ut.parent[c] = p
                    end
                end
            end
        end
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(); init = ut)
        add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = NoClock()))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)
        ll_before = loglikelihood(dag)
        PhyloInference.resolve_polytomies_ml!(dag, :tree; include_prior = false)
        ll_after = loglikelihood(dag)
        ll_fresh = tree_loglikelihood(aln, dag[:tree], JC69(), UniformRates(), NoClock())
        @test ll_after >= ll_before - 1e-8
        @test isapprox(ll_after, ll_fresh; atol = 1e-8)
    end

    # --------------------------------------------------------------------------
    # #12: Multi-partition UCLNRateSwapOperator fallback preserves tr.dirty
    # --------------------------------------------------------------------------
    @testset "#12 Multi-partition UCLNRateSwapOperator fallback" begin
        tr, aln1 = _make_small_dna(1018, 6, 80)
        rng = MersenneTwister(1019)
        aln2 = simulate_alignment(tr, JC69(), 80; clock = StrictClock(0.2), rng = rng)
        ntot = ntotal_nodes(tr)
        r_idx = root_node(tr)
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_stochastic!(dag, :rates, Symbol[], _ -> BranchRatePrior(LogNormal(log(0.15) - 0.02, 0.2), ntot, r_idx);
                        init = fill(0.15, ntot))
        add_deterministic!(dag, :clock, [:rates],
                           d -> UncorrelatedRelaxedClock(d[:rates], LogNormal(log(0.15) - 0.02, 0.2)))
        add_stochastic!(dag, :rate_obs, [:rates], d -> Normal(mean(d[:rates]), 1.0))
        clamp!(dag, :rate_obs, 0.15)
        add_stochastic!(dag, :seq1, [:tree, :clock], d -> PhyloCTMC(d[:tree], HKY85(2.5, [0.3, 0.2, 0.2, 0.3]); clock = d[:clock]))
        clamp!(dag, :seq1, aln1)
        add_stochastic!(dag, :seq2, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock = d[:clock]))
        clamp!(dag, :seq2, aln2)
        evaluate!(dag; force_full = true)

        op = UCLNRateSwapOperator(:tree, :rates; delta = 0.35)
        for _ in 1:10
            step_operator!(op, dag, rng)
            lj_cached = logjoint(dag)
            evaluate!(dag; force_full = true)
            lj_fresh = logjoint(dag)
            @test isapprox(lj_cached, lj_fresh; atol = 1e-9)
        end
    end

    # --------------------------------------------------------------------------
    # #13: Complex-eigenvalue IslandStructuredCoalescentPrior concurrent calls
    # --------------------------------------------------------------------------
    @testset "#13 Complex-eigenvalue IslandStructuredCoalescentPrior thread safety" begin
        rng = MersenneTwister(1020)
        tr = _sim_coalescent_tree(10, 2.0; rng = rng)
        M = [0.0 0.8 0.05; 0.05 0.0 0.8; 0.8 0.05 0.0]
        Ne = [2.0, 2.0, 2.0]
        tip_states = [mod1(i, 3) for i in 1:10]
        prior = IslandStructuredCoalescentPrior(Ne, M; tip_states = tip_states)
        ref_val = tree_logpdf(prior, tr)
        @test isfinite(ref_val)

        n_tasks = 24
        vals = Vector{Float64}(undef, n_tasks)
        Threads.@threads for k in 1:n_tasks
            vals[k] = tree_logpdf(prior, tr)
        end
        @test all(v -> isapprox(v, ref_val; atol = 1e-11), vals)
    end

    # --------------------------------------------------------------------------
    # #14: Local undo preserves pre-existing tr.dirty bits
    # --------------------------------------------------------------------------
    @testset "#14 Local undo preserves pre-existing dirty bits" begin
        tr, aln = _make_small_dna(1021, 6, 80)
        ut = _to_unrooted(tr)
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(Exponential(0.1)); init = ut)
        add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = NoClock()))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        tr_u = dag[:tree]::UnrootedTree
        other_int = ntips(tr_u) + 2
        op = BranchLengthScaleOperator(:tree; delta = 50.0)
        rng = MersenneTwister(1022)
        rejected = false
        for _ in 1:20
            tr_u.dirty[other_int] = true
            acc = step_operator!(op, dag, rng)
            if !acc
                rejected = true
                @test tr_u.dirty[other_int]
                break
            end
        end
        @test rejected
    end

    # --------------------------------------------------------------------------
    # #15 & #16: directional_branch_and_nni_sweep! MAP safeguard & do_nni=false fallback
    # --------------------------------------------------------------------------
    @testset "#15 & #16 Directional sweep MAP mode & multi-partition do_nni=false" begin
        tr, aln1 = _make_small_dna(1023, 8, 100)
        rng = MersenneTwister(1024)
        aln2 = simulate_alignment(tr, JC69(), 100; clock = StrictClock(0.15), rng = rng)

        dag_mp = ModelDAG()
        add_stochastic!(dag_mp, :tree, Symbol[], _ -> UniformTreePrior(Exponential(0.1)); init = _to_unrooted(tr))
        add_stochastic!(dag_mp, :seq1, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = NoClock()))
        clamp!(dag_mp, :seq1, aln1)
        add_stochastic!(dag_mp, :seq2, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = NoClock()))
        clamp!(dag_mp, :seq2, aln2)
        evaluate!(dag_mp; force_full = true)
        parents_before = copy(dag_mp[:tree].parent)
        ch_before = [copy(c) for c in dag_mp[:tree].children]
        changed = PhyloInference.directional_branch_and_nni_sweep!(dag_mp, :tree; include_prior = false, optimize_branches = true, do_nni = false)
        @test !changed
        @test dag_mp[:tree].parent == parents_before
        @test dag_mp[:tree].children == ch_before

        dag_map = ModelDAG()
        add_stochastic!(dag_map, :tree, Symbol[], _ -> UniformTreePrior(Exponential(0.1)); init = _to_unrooted(tr))
        add_stochastic!(dag_map, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = NoClock()))
        clamp!(dag_map, :seq, aln1)
        evaluate!(dag_map; force_full = true)
        lj0 = logjoint(dag_map)
        PhyloInference.directional_branch_and_nni_sweep!(dag_map, :tree; include_prior = true, optimize_branches = true, do_nni = true)
        lj1 = logjoint(dag_map)
        @test lj1 >= lj0 - 1e-7
    end

    # --------------------------------------------------------------------------
    # #17: pullback_heights! with two differently sized TimeTrees in one block
    # --------------------------------------------------------------------------
    @testset "#17 Multi-tree ContinuousBlockLogDensity pullback_heights! length safety" begin
        tr1, aln1 = _make_small_dna(1025, 5, 60)
        tr2, aln2 = _make_small_dna(1026, 9, 60)
        dag = ModelDAG()
        add_stochastic!(dag, :tree1, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr1))
        add_stochastic!(dag, :tree2, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr2))
        add_stochastic!(dag, :seq1, [:tree1], d -> PhyloCTMC(d[:tree1], JC69(); clock = StrictClock(0.15)))
        clamp!(dag, :seq1, aln1)
        add_stochastic!(dag, :seq2, [:tree2], d -> PhyloCTMC(d[:tree2], JC69(); clock = StrictClock(0.15)))
        clamp!(dag, :seq2, aln2)
        evaluate!(dag; force_full = true)

        ldp = compile_continuous_block(dag; include_continuous = false, include_trees = true)
        z = pack_unconstrained(ldp)
        lp, g = LogDensityProblems.logdensity_and_gradient(ldp, z)
        @test isfinite(lp)
        @test length(g) == LogDensityProblems.dimension(ldp)
        @test all(isfinite, g)
    end

    # --------------------------------------------------------------------------
    # #19: BrownianTraitModel with Float32 precision works cleanly
    # --------------------------------------------------------------------------
    @testset "#19 Float32 BrownianTraitModel loglikelihood" begin
        rng = MersenneTwister(1027)
        tr = _sim_coalescent_tree(6, 1.5; rng = rng)
        vals = randn(rng, 6, 2)
        tdata = ContinuousTraitData(tr.tip_labels, vals)
        P32 = Float32[2.0 0.3; 0.3 1.5]
        m32 = BrownianTraitModel(P32; root_prior_mean = Float32[0.0, 0.0], root_prior_precision = 0.01f0)
        m64 = BrownianTraitModel(Float64.(P32); root_prior_mean = [0.0, 0.0], root_prior_precision = 0.01)
        ll32 = continuous_trait_loglikelihood(tr, tdata, m32)
        ll64 = continuous_trait_loglikelihood(tr, tdata, m64)
        @test isfinite(ll32)
        @test isapprox(ll32, ll64; atol = 1e-5)
    end

    # --------------------------------------------------------------------------
    # #20: BactrianUpDownOperator skip_ctmc catches skipped non-root branch
    # --------------------------------------------------------------------------
    @testset "#20 BactrianUpDownOperator skip_vector_idx on non-root branch" begin
        tr, aln = _make_small_dna(1028, 6, 90)
        ntot = ntotal_nodes(tr)
        r_idx = root_node(tr)
        non_root_skip = r_idx == 2 ? 3 : 2
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr))
        add_stochastic!(dag, :rates, Symbol[], _ -> BranchRatePrior(LogNormal(log(0.15) - 0.02, 0.2), ntot, r_idx);
                        init = fill(0.15, ntot))
        add_deterministic!(dag, :clock, [:rates],
                           d -> UncorrelatedRelaxedClock(d[:rates], LogNormal(log(0.15) - 0.02, 0.2)))
        add_stochastic!(dag, :seq, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock = d[:clock]))
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        op = BactrianUpDownOperator(:tree, [:rates], Symbol[];
                                    skip_vector_idx = Dict(:rates => non_root_skip), delta = 0.3)
        rng = MersenneTwister(1029)
        for _ in 1:10
            step_operator!(op, dag, rng)
            lj_cached = logjoint(dag)
            evaluate!(dag; force_full = true)
            lj_fresh = logjoint(dag)
            @test isapprox(lj_cached, lj_fresh; atol = 1e-9)
        end
    end

    # --------------------------------------------------------------------------
    # #21: JC69 & UniformRates docstrings attached & shared constants protected
    # --------------------------------------------------------------------------
    @testset "#21 JC69 & UniformRates docstrings and constant immutability" begin
        doc_jc = string(@doc JC69)
        doc_ur = string(@doc UniformRates)
        @test occursin("Jukes-Cantor", doc_jc)
        @test occursin("Homogeneous rate", doc_ur)

        f1 = frequencies(JC69())
        f1[1] = 999.0
        @test frequencies(JC69()) == [0.25, 0.25, 0.25, 0.25]
        @test frequencies(K80(2.0)) == [0.25, 0.25, 0.25, 0.25]

        r1 = category_rates(UniformRates())
        w1 = category_weights(UniformRates())
        r1[1] = 42.0
        w1[1] = 42.0
        @test category_rates(UniformRates()) == [1.0]
        @test category_weights(UniformRates()) == [1.0]
    end
end
