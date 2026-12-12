using Test
using PhyloInference
using Distributions
using ForwardDiff
using LinearAlgebra
using Random
using Statistics

@testset "I1-I5 Experiments: Threaded Adjoint, UCLN Swap/HMC, AA/Codon Kernels, Skygrid GMRF & Multi-Partition" begin

    @testset "I1: Single-barrier 8t fused SIMD adjoint & SiteRepeatLikelihoodCache :NUTS" begin
        rng = MersenneTwister(2026)
        nt = 16
        labels = ["T$i" for i in 1:nt]
        D = [i == j ? 0.0 : 0.05 + 0.01 * abs(i - j) / nt for i in 1:nt, j in 1:nt]
        ut = neighbor_joining(D, labels)
        dates = collect(range(2016.0, 2024.0; length = nt))
        tr = date_unrooted_tree(ut, dates)

        # DNA, AA, and Codon 1t vs 8t vs SiteRepeatLikelihoodCache adjoint exactness
        for (sub, rm, nsites_sim) in [
            (HKY85(4.5, [0.28, 0.22, 0.23, 0.27]), DiscreteGamma(0.6, 4; method = :median), 500),
            (LG(), DiscreteGamma(0.7, 4; method = :median), 180),
            (GY94(0.25, 4.0, fill(1.0 / 61.0, 61)), UniformRates(), 120),
        ]
            aln = simulate_alignment(ut, sub, nsites_sim; rate_model = rm, rng = rng)
            c1 = TreeLikelihoodCache(aln, ut, sub, rm; threaded = false)
            c8 = TreeLikelihoodCache(aln, ut, sub, rm; threaded = true)
            cr = SiteRepeatLikelihoodCache(aln, ut, sub, rm; threaded = true)

            g1 = zeros(ntotal_nodes(ut)); g8 = zeros(ntotal_nodes(ut)); gr = zeros(ntotal_nodes(ut))
            loglikelihood_and_branch_gradient!(g1, c1, ut, sub, rm, NoClock())
            loglikelihood_and_branch_gradient!(g8, c8, ut, sub, rm, NoClock())
            loglikelihood_and_branch_gradient!(gr, cr, ut, sub, rm, NoClock())

            a1 = loglikelihood_and_full_adjoint(c1, ut, sub, rm, NoClock())
            a8 = loglikelihood_and_full_adjoint(c8, ut, sub, rm, NoClock())
            ar = loglikelihood_and_full_adjoint(cr, ut, sub, rm, NoClock())

            rel(x, y) = maximum(abs.(x .- y)) / max(1.0, maximum(abs.(x)))
            @test rel(g1, g8) < 1e-11
            @test rel(g1, gr) < 1e-11
            @test rel(a1.grad_subs, a8.grad_subs) < 1e-11
            @test rel(a1.grad_Q, a8.grad_Q) < 1e-11
            @test rel(a1.grad_cat_rates, a8.grad_cat_rates) < 1e-11
            @test rel(a1.grad_subs, ar.grad_subs) < 1e-11
        end

        # AutoBackend + :NUTS must run cleanly without MethodError
        aln_d = simulate_alignment(tr, HKY85(4.0, [0.3, 0.2, 0.2, 0.3]), 200;
            rate_model = DiscreteGamma(0.6, 4; method = :median), clock = StrictClock(0.01), rng = rng)
        d = ModelDAG()
        add_constant!(d, :pi, [0.3, 0.2, 0.2, 0.3])
        add_stochastic!(d, :kappa, Symbol[], _ -> LogNormal(log(4.0), 1.0); init = 4.0)
        add_stochastic!(d, :alpha, Symbol[], _ -> Exponential(1.0); init = 0.6)
        add_stochastic!(d, :rate, Symbol[], _ -> LogNormal(log(0.01), 1.0); init = 0.01)
        add_stochastic!(d, :Ne, Symbol[], _ -> LogNormal(log(5.0), 1.0); init = 5.0)
        add_deterministic!(d, :Q, [:kappa, :pi], x -> HKY85(x[:kappa], x[:pi]))
        add_deterministic!(d, :rhas, [:alpha], x -> DiscreteGamma(x[:alpha], 4; method = :median))
        add_deterministic!(d, :clock, [:rate], x -> StrictClock(x[:rate]))
        add_stochastic!(d, :tree, [:Ne], x -> ConstantCoalescentPrior(x[:Ne]); init = copy(tr))
        add_stochastic!(d, :seq, [:tree, :Q, :rhas, :clock],
            x -> PhyloCTMC(x[:tree], x[:Q]; rate_model = x[:rhas], clock = x[:clock], backend = AutoBackend()))
        clamp!(d, :seq, aln_d)
        evaluate!(d; force_full = true)
        post_n = sample_mcmc(d; n_iter = 15, burnin = 5, thin = 2, continuous_sampler = :NUTS, include_topology = false, rng = MersenneTwister(1))
        @test all(isfinite, post_n.loglikelihood)
    end

    @testset "I2: UCLNRateSwapOperator & UCLNNonCenteredHMCOperator exactness" begin
        rng = MersenneTwister(99)
        td_map = Dict("A" => 2020.0, "B" => 2021.0, "C" => 2020.5, "D" => 2019.5)
        tr0 = read_newick("((A:1.5,B:0.5):2.0,(C:1.0,D:2.0):1.5);"; rooted = true, tip_dates = td_map)
        ntot = ntotal_nodes(tr0); r_idx = root_node(tr0)
        aln = simulate_alignment(tr0, HKY85(4.0, [0.3, 0.2, 0.2, 0.3]), 250;
            rate_model = DiscreteGamma(0.8, 4; method = :median), clock = StrictClock(0.02), rng = rng)

        d = ModelDAG()
        add_constant!(d, :pi, [0.3, 0.2, 0.2, 0.3])
        add_stochastic!(d, :kappa, Symbol[], _ -> LogNormal(log(4.0), 1.0); init = 4.0)
        add_stochastic!(d, :ucld_mean, Symbol[], _ -> LogNormal(log(0.02), 1.0); init = 0.02)
        add_stochastic!(d, :ucld_stdev, Symbol[], _ -> Exponential(0.4); init = 0.35)
        add_stochastic!(d, :Ne, Symbol[], _ -> LogNormal(log(3.0), 1.0); init = 3.0)
        add_deterministic!(d, :Q, [:kappa, :pi], x -> HKY85(x[:kappa], x[:pi]))
        add_deterministic!(d, :rhas, Symbol[], _ -> DiscreteGamma(0.8, 4; method = :median))
        add_stochastic!(d, :tree, [:Ne], x -> ConstantCoalescentPrior(x[:Ne]); init = copy(tr0))
        add_stochastic!(d, :branch_rates, [:ucld_mean, :ucld_stdev],
            x -> BranchRatePrior(LogNormal(log(x[:ucld_mean]) - 0.5 * x[:ucld_stdev]^2, x[:ucld_stdev]), ntot, r_idx);
            init = fill(0.02, ntot))
        add_deterministic!(d, :clock, [:branch_rates, :ucld_mean, :ucld_stdev],
            x -> UncorrelatedRelaxedClock(x[:branch_rates], LogNormal(log(x[:ucld_mean]) - 0.5 * x[:ucld_stdev]^2, x[:ucld_stdev])))
        add_stochastic!(d, :seq, [:tree, :Q, :rhas, :clock],
            x -> PhyloCTMC(x[:tree], x[:Q]; rate_model = x[:rhas], clock = x[:clock], backend = AutoBackend()))
        clamp!(d, :seq, aln)
        evaluate!(d; force_full = true)

        # Default operators include UCLNRateSwapOperator (ucln_swap=true default)
        ops_def = default_operators(d; continuous_sampler = :MH)
        @test any(op -> op isa UCLNRateSwapOperator, ops_def)
        ops_hmc = default_operators(d; continuous_sampler = :MH, ucln_hmc = true)
        @test any(op -> op isa UCLNNonCenteredHMCOperator, ops_hmc)

        # Exact density parity: diff(lp_hmc) == diff(logjoint(dag) + log|det J|)
        tr = d[:tree]::TimeTree
        active = [k for k in 1:ntot if k != r_idx]
        ctmcs = [d.nodes[:seq]]
        md = d.nodes[:ucld_mean].last_dist; sdd = d.nodes[:ucld_stdev].last_dist
        r_buf = copy(d[:branch_rates]); gs_buf = zeros(ntot)

        function eval_both(q)
            g = zeros(length(q))
            lp_h = PhyloInference._ucln_ncp_lp_and_grad!(g, q, active, r_idx, tr, d[:branch_rates], r_buf, gs_buf, md, sdd, ctmcs)
            m = exp(q[1]); s = exp(q[2]); mu = q[1] - 0.5 * s^2
            rv = copy(d[:branch_rates]); sum_lr = 0.0
            for (i, k) in enumerate(active)
                lr = mu + s * q[2 + i]
                rv[k] = exp(lr); sum_lr += lr
            end
            set_value!(d, :ucld_mean, m); set_value!(d, :ucld_stdev, s); set_value!(d, :branch_rates, rv)
            mark_all_dirty!(tr); evaluate!(d; force_full = true)
            return lp_h, logjoint(d) + q[1] + (length(active) + 1) * q[2] + sum_lr, g
        end
        q1 = vcat(log(0.015), log(0.25), [0.3, -0.4, 0.5, -0.2, 0.1, -0.6])
        q2 = vcat(log(0.030), log(0.55), [-0.2, 0.6, -0.3, 0.4, -0.5, 0.2])
        h1, dj1, _ = eval_both(q1)
        h2, dj2, g2 = eval_both(q2)
        @test abs((h2 - h1) - (dj2 - dj1)) < 1e-10

        # Finite-difference gradient check
        h = 1e-6
        max_ge = 0.0
        for i in eachindex(q2)
            qp = copy(q2); qp[i] += h; qm = copy(q2); qm[i] -= h
            lpp = PhyloInference._ucln_ncp_lp_and_grad!(zeros(length(q2)), qp, active, r_idx, tr, d[:branch_rates], r_buf, gs_buf, md, sdd, ctmcs)
            lpm = PhyloInference._ucln_ncp_lp_and_grad!(zeros(length(q2)), qm, active, r_idx, tr, d[:branch_rates], r_buf, gs_buf, md, sdd, ctmcs)
            max_ge = max(max_ge, abs(g2[i] - (lpp - lpm) / (2h)))
        end
        @test max_ge < 1e-5
    end

    @testset "I3: Threaded P_bufs, compact-tip O(ns) & small-nq SIMD for AA & Codon" begin
        rng = MersenneTwister(321)
        nt = 24
        labels = ["T$i" for i in 1:nt]
        D = [i == j ? 0.0 : 0.04 + 0.01 * abs(i - j) / nt for i in 1:nt, j in 1:nt]
        dates = collect(range(2015.0, 2024.0; length = nt))
        tr0 = date_unrooted_tree(neighbor_joining(D, labels), dates)
        clk = StrictClock(0.01)

        for (sub, rm, ns_sim) in [
            (LG(), DiscreteGamma(0.5, 4; method = :median), 180),
            (GY94(0.25, 5.0, fill(1.0 / 61.0, 61)), UniformRates(), 120),
        ]
            aln = simulate_alignment(tr0, sub, ns_sim; rate_model = rm, clock = clk, rng = rng)
            cn = make_likelihood_cache(NativeBackend(threaded = true), aln, tr0, sub, rm)
            cr = make_likelihood_cache(ExactRepeatBackend(threaded = true), aln, tr0, sub, rm)
            ln0 = tree_loglikelihood!(cn, tr0, sub, rm, clk; force_full = true)
            lr0 = tree_loglikelihood!(cr, tr0, sub, rm, clk; force_full = true)
            @test abs(ln0 - lr0) < 1e-9

            tr_n = copy(tr0); tr_r = copy(tr0); ntot = ntotal_nodes(tr0)
            max_d = 0.0
            for step in 1:25
                u = rand(rng, (nt + 1):ntot)
                lo = max(tr_n.node_heights[tr_n.children[u][1]], tr_n.node_heights[tr_n.children[u][2]])
                hi = tr_n.parent[u] == 0 ? tr_n.node_heights[u] * 1.4 : tr_n.node_heights[tr_n.parent[u]]
                nh = lo + (0.2 + 0.6 * rand(rng)) * (hi - lo)
                checkpoint_cache!(cn); checkpoint_cache!(cr)
                sn = copy(tr_n); sr = copy(tr_r)
                for t in (tr_n, tr_r); t.node_heights[u] = nh; sync_branch_lengths!(t); mark_dirty_to_root!(t, u); end
                max_d = max(max_d, abs(tree_loglikelihood!(cn, tr_n, sub, rm, clk; force_full = false) -
                                       tree_loglikelihood!(cr, tr_r, sub, rm, clk; force_full = false)))
                if step % 2 == 0; rollback_cache!(cn); rollback_cache!(cr); tr_n = sn; tr_r = sr; end
            end
            @test max_d < 1e-9
        end
    end

    @testset "I4: SkygridBlockOperator & BactrianVectorSlideOperator exactness" begin
        M = 8; u = 0.31
        function move_b(v)
            tau = v[1]; x = v[2:end]
            xb = mean(x); fac = exp(-0.5 * u)
            return vcat(tau * exp(u), xb .+ fac .* (x .- xb))
        end
        v0 = vcat(2.0, collect(range(-1.0, 1.5; length = M)))
        J = ForwardDiff.jacobian(move_b, v0)
        @test abs(log(abs(det(J))) - (u - 0.5 * (M - 1) * u)) < 1e-12

        labels = ["T$i" for i in 1:16]
        D = [i == j ? 0.0 : 0.04 + 0.01 * abs(i - j) / 16 for i in 1:16, j in 1:16]
        dates = collect(range(2015.0, 2023.0; length = 16))
        tr0 = date_unrooted_tree(neighbor_joining(D, labels), dates)
        rh0 = root_height(tr0)
        gt = collect(range(rh0 / M, rh0 * (M - 1) / M; length = M - 1))

        d = ModelDAG()
        add_stochastic!(d, :log_Ne, Symbol[], _ -> product_distribution(fill(Normal(0.0, 2.0), M)); init = fill(1.0, M))
        add_stochastic!(d, :tau, Symbol[], _ -> Gamma(1.5, 2.0); init = 2.0)
        add_stochastic!(d, :tree, [:log_Ne, :tau], x -> SkygridCoalescentPrior(x[:log_Ne], gt; precision = x[:tau]); init = copy(tr0))
        evaluate!(d; force_full = true)
        ops = default_operators(d; continuous_sampler = :MH, include_topology = false)
        @test any(op -> op isa BactrianVectorSlideOperator, ops)
        @test any(op -> op isa SkygridBlockOperator, ops)

        # Verify BactrianVectorSlideOperator + SkygridBlockOperator cleanly cross zero (negative log_Ne)
        post = sample_mcmc(d; n_iter = 4_000, burnin = 1_000, thin = 10, operators = ops, rng = MersenneTwister(7))
        lne_all = hcat([Float64.(v) for v in post.params[:log_Ne]]...)
        @test minimum(lne_all) < 0.0
        @test all(isfinite, post.logprior)
    end

    @testset "I5: Multi-partition clear_dirty! exactness regression test" begin
        rng = MersenneTwister(55)
        nt = 12
        labels = ["T$i" for i in 1:nt]
        D = [i == j ? 0.0 : 0.04 + 0.01 * abs(i - j) / nt for i in 1:nt, j in 1:nt]
        dates = collect(range(2016.0, 2023.0; length = nt))
        tr0 = date_unrooted_tree(neighbor_joining(D, labels), dates)
        alns = [simulate_alignment(tr0, HKY85(3.0 + p, [0.3, 0.2, 0.2, 0.3]), 150;
                rate_model = DiscreteGamma(0.5 + 0.2 * p, 4; method = :median),
                clock = StrictClock(0.01 * p), rng = rng) for p in 1:3]

        d = ModelDAG()
        add_stochastic!(d, :rate, Symbol[], _ -> LogNormal(log(0.01), 1.0); init = 0.01)
        add_stochastic!(d, :Ne, Symbol[], _ -> LogNormal(log(5.0), 1.0); init = 5.0)
        add_stochastic!(d, :rel_w, Symbol[], _ -> Dirichlet([1.0, 1.0, 1.0]); init = [1 / 3, 1 / 3, 1 / 3])
        add_stochastic!(d, :tree, [:Ne], x -> ConstantCoalescentPrior(x[:Ne]); init = copy(tr0))
        for p in 1:3
            add_constant!(d, Symbol("pi$p"), [0.3, 0.2, 0.2, 0.3])
            add_stochastic!(d, Symbol("kappa$p"), Symbol[], _ -> LogNormal(log(4.0), 1.0); init = 3.0 + p)
            add_deterministic!(d, Symbol("Q$p"), [Symbol("kappa$p"), Symbol("pi$p")], x -> HKY85(x[Symbol("kappa$p")], x[Symbol("pi$p")]))
            add_deterministic!(d, Symbol("rhas$p"), Symbol[], _ -> DiscreteGamma(0.5 + 0.2 * p, 4; method = :median))
            add_deterministic!(d, Symbol("clk$p"), [:rate, :rel_w], x -> StrictClock(x[:rate] * 3.0 * x[:rel_w][p]))
            add_stochastic!(d, Symbol("seq$p"), [:tree, Symbol("Q$p"), Symbol("rhas$p"), Symbol("clk$p")],
                x -> PhyloCTMC(x[:tree], x[Symbol("Q$p")]; rate_model = x[Symbol("rhas$p")], clock = x[Symbol("clk$p")], backend = AutoBackend()))
            clamp!(d, Symbol("seq$p"), alns[p])
        end
        evaluate!(d; force_full = true)

        # Run 200 MCMC steps and verify incremental logL matches force_full logL to < 1e-9!
        sample_mcmc(d; n_iter = 200, burnin = 0, thin = 200, continuous_sampler = :MH, rng = MersenneTwister(12))
        ll_inc = loglikelihood(d)
        evaluate!(d; force_full = true)
        ll_full = loglikelihood(d)
        @test abs(ll_inc - ll_full) < 1e-9
    end

end
