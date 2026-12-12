using Test
using PhyloInference
using Distributions
using Random
using Statistics
using ForwardDiff

@testset "Experiment H1: Lorentz Hyperboloid Primitives & Exact LorentzSPROperator" begin
    @testset "Lorentz Geometry Identities & Exact Wrapped Normal Quadrature" begin
        rng = MersenneTwister(3101)
        for K in (0.5, 1.0, 2.5)
            d = 4
            x = lorentz_lift(randn(rng, d); K = K)
            y = lorentz_lift(randn(rng, d); K = K)
            @test isapprox(lorentz_dot(x, x), -1.0 / K; atol = 1e-12)
            @test isapprox(lorentz_dot(y, y), -1.0 / K; atol = 1e-12)
            @test isapprox(lorentz_dist_exact(x, x; K = K), 0.0; atol = 1e-12)
            @test isapprox(lorentz_dist_exact(x, y; K = K), lorentz_dist_exact(y, x; K = K); atol = 1e-12)

            # Exp(Log(y)) == y and ||Log_x(y)||_L == d_L(x, y)
            v = lorentz_log_map(x, y; K = K)
            @test abs(lorentz_dot(x, v)) < 1e-11
            @test isapprox(sqrt(lorentz_dot(v, v)), lorentz_dist_exact(x, y; K = K); atol = 1e-10)
            y_rec = lorentz_exp_map(x, v; K = K)
            @test isapprox(y_rec, y; atol = 1e-10)

            # Parallel transport preserves Minkowski norm and orthogonality
            w = lorentz_log_map(x, lorentz_lift(randn(rng, d); K = K); K = K)
            w_pt = lorentz_parallel_transport(x, y, w; K = K)
            @test abs(lorentz_dot(y, w_pt)) < 1e-10
            @test isapprox(lorentz_dot(w_pt, w_pt), lorentz_dot(w, w); atol = 1e-10)

            # ForwardDiff gradient check on lorentz_dist & wrapped normal logpdf
            xs = randn(rng, d)
            f_d(u) = lorentz_dist(lorentz_lift(u; K = K), y; K = K)
            g_ad = ForwardDiff.gradient(f_d, xs)
            eps_fd = 1e-6
            g_fd = [(f_d(xs .+ eps_fd .* (1:d .== k)) - f_d(xs .- eps_fd .* (1:d .== k))) / (2 * eps_fd) for k in 1:d]
            @test isapprox(g_ad, g_fd; rtol = 1e-5, atol = 1e-6)

            f_wn(u) = lorentz_wrapped_normal_logpdf(lorentz_lift(u; K = K), y, 0.7; K = K)
            g_wn_ad = ForwardDiff.gradient(f_wn, xs)
            g_wn_fd = [(f_wn(xs .+ eps_fd .* (1:d .== k)) - f_wn(xs .- eps_fd .* (1:d .== k))) / (2 * eps_fd) for k in 1:d]
            @test isapprox(g_wn_ad, g_wn_fd; rtol = 1e-5, atol = 1e-6)
        end

        # Exact 2D polar numerical integration on H^2_K (composite Simpson rule, 400 panels):
        # Vol element on H^2_K is (sinh(sqrt(K)*r) / sqrt(K)) dr dtheta
        for (K, sigma) in ((1.0, 0.6), (2.0, 0.9))
            o = lorentz_origin(2; K = K)
            integrand(r) = begin
                z = [cosh(sqrt(K) * r) / sqrt(K), sinh(sqrt(K) * r) / sqrt(K), 0.0]
                p = exp(lorentz_wrapped_normal_logpdf(z, o, sigma; K = K))
                return 2.0 * pi * (sinh(sqrt(K) * r) / sqrt(K)) * p
            end
            n_pan = 400
            rmax = 12.0
            h_step = rmax / n_pan
            Z_int = integrand(0.0) + integrand(rmax)
            for k in 1:(n_pan - 1)
                Z_int += (isodd(k) ? 4.0 : 2.0) * integrand(k * h_step)
            end
            Z_int *= h_step / 3.0
            @test isapprox(Z_int, 1.0; atol = 1e-6)
        end

        # Tree embedding & Hyperbolic MDS recovery
        tr = read_newick("((A:0.2,B:0.2):0.3,(C:0.25,D:0.25):0.25);"; rooted = true)
        Z = embed_tree_lorentz(tr; dim = 4, K = 1.0)
        for u in 1:ntotal_nodes(tr)
            @test isapprox(lorentz_dot(Z[:, u], Z[:, u]), -1.0; atol = 1e-10)
        end
    end

    @testset "Exact 4-Taxon Ranked-History Detailed Balance & Posterior Parity (LorentzSPROperator)" begin
        rng = MersenneTwister(3102)
        tr_true = read_newick("(((A:0.15,B:0.15):0.15,C:0.30):0.20,D:0.50);"; rooted = true)
        aln = simulate_alignment(tr_true, JC69(), 40; clock = StrictClock(0.25), rng = rng)

        function make_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :tree, Symbol[], _ -> YulePrior(2.0); init = copy(tr_true))
            add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock = StrictClock(0.35)))
            clamp!(dag, :seq, aln)
            return dag
        end

        # Baseline exact MCMC (Standard Narrow + Wide + NodeHeight + RootScale)
        d_base = make_dag()
        ops_base = AbstractPhyloOperator[
            NarrowExchangeOperator(:tree; weight = 20.0),
            WideExchangeOperator(:tree; weight = 10.0),
            NodeHeightOperator(:tree; weight = 20.0),
            RootHeightScaleOperator(:tree; delta = 0.35, weight = 10.0),
        ]
        p_base = sample_mcmc(d_base; n_iter = 40_000, burnin = 5_000, thin = 5, operators = ops_base, rng = MersenneTwister(11))

        # Test MCMC using LorentzSPROperator (including root-extension swaps & beta = 3.0!)
        d_lspr = make_dag()
        op_lspr = LorentzSPROperator(:tree, aln, d_lspr[:tree]; dim = 4, beta = 3.0, weight = 30.0, rng = MersenneTwister(12))
        ops_lspr = AbstractPhyloOperator[
            op_lspr,
            NodeHeightOperator(:tree; weight = 20.0),
            RootHeightScaleOperator(:tree; delta = 0.35, weight = 10.0),
        ]
        p_lspr = sample_mcmc(d_lspr; n_iter = 40_000, burnin = 5_000, thin = 5, operators = ops_lspr, rng = MersenneTwister(13))

        @test op_lspr.stats.accepted > 300
        # Compare clade credibilities across all clades + root height mean/SD!
        cc_base = clade_credibilities(TimeTree[t for t in p_base.trees[:tree]])
        cc_lspr = clade_credibilities(TimeTree[t for t in p_lspr.trees[:tree]])
        all_clades = union(keys(cc_base), keys(cc_lspr))
        max_clade_diff = maximum(abs(get(cc_base, c, 0.0) - get(cc_lspr, c, 0.0)) for c in all_clades)
        @test max_clade_diff < 0.025

        rh_b = root_height.(p_base.trees[:tree])
        rh_l = root_height.(p_lspr.trees[:tree])
        @test abs(mean(rh_b) - mean(rh_l)) / std(rh_b) < 0.12
        @test abs(std(rh_b) - std(rh_l)) / std(rh_b) < 0.12

        # default_operators opt-in wiring check
        d_opt = make_dag()
        ops_def = default_operators(d_opt; continuous_sampler = :MH)
        @test !any(op -> op isa LorentzSPROperator, ops_def)
        ops_lor = default_operators(d_opt; continuous_sampler = :MH, lorentz_spr = true, lorentz_beta = 2.5)
        @test count(op -> op isa LorentzSPROperator, ops_lor) == 1
        lor_op = first(op for op in ops_lor if op isa LorentzSPROperator)
        @test lor_op.beta == 2.5
    end

    @testset "Promoted Extensions: Bit-Plane Fitch Zanella (E3b), UCLN-Coord (E3a), Defensive (E1) & Recenter (E2)" begin
        tr_u = read_newick("((A:0.42,B:0.42):0.38,(C:0.22,D:0.22):0.58);"; rooted = true)
        aln_u = simulate_alignment(tr_u, JC69(), 40; clock = StrictClock(0.35), rng = MersenneTwister(4301))

        # E2 recentering unit check
        op_r = LorentzSPROperator(:tree, aln_u, tr_u; dim = 4, K = 1.5, beta = 2.5, zanella_k = 0)
        Z_before = copy(op_r.Z_tips)
        recenter_lorentz_spr!(op_r, [tr_u, tr_u]; target_diam = 3.0)
        @test op_r.Z_tips != Z_before
        for i in 1:4
            @test isapprox(lorentz_dot(op_r.Z_tips[:, i], op_r.Z_tips[:, i]), -1.0 / 1.5; atol = 1e-11)
        end

        function make_ucln_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :tree, Symbol[], _ -> YulePrior(2.0); init = copy(tr_u))
            add_stochastic!(dag, :rates, Symbol[], _ -> product_distribution(fill(LogNormal(log(0.35) - 0.125, 0.5), 7)); init = fill(0.35, 7))
            add_deterministic!(dag, :clock, [:rates], d -> UCLNClock(d[:rates], 0.35, 0.5))
            add_stochastic!(dag, :seq, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock = d[:clock]))
            clamp!(dag, :seq, aln_u)
            return dag
        end

        # Bit-exact incremental tree+rates evaluation check for E3a
        d_chk = make_ucln_dag()
        evaluate!(d_chk; force_full = true)
        op_chk = LorentzSPROperator(:tree, aln_u, d_chk[:tree]; dim = 4, beta = 2.5, rates_name = :rates, zanella_k = 4, weight = 30.0)
        rng_chk = MersenneTwister(4302)
        n_acc_chk = 0
        for _ in 1:2000
            if step_operator!(op_chk, d_chk, rng_chk)
                n_acc_chk += 1
                lj_inc = logjoint(d_chk)
                evaluate!(d_chk; force_full = true)
                @test isapprox(lj_inc, logjoint(d_chk); atol = 1e-10)
                n_acc_chk >= 10 && break
            end
        end
        @test n_acc_chk >= 5

        # Exact 4-taxon UCLN posterior parity: Base vs E3b (Fitch-Zanella + defensive) vs E3a+E3b + E2 recentering
        function run_u(extra_op, seed; rec = false)
            d = make_ucln_dag()
            ops = AbstractPhyloOperator[
                extra_op(d),
                BactrianNodeHeightOperator(:tree; sigma = 0.6, weight = 20.0),
                BactrianRootHeightScaleOperator(:tree; delta = 0.30, weight = 10.0),
                BactrianVectorScaleOperator(:rates; skip_index = 5, delta = 0.35, weight = 20.0),
            ]
            return sample_mcmc(d; n_iter = 50_000, burnin = 8_000, thin = 5, operators = ops, recenter_lorentz = rec, rng = MersenneTwister(seed))
        end

        p_base = run_u(d -> NarrowExchangeOperator(:tree; weight = 25.0), 4310)
        p_e3b  = run_u(d -> LorentzSPROperator(:tree, aln_u, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = 4, weight = 25.0), 4312)
        p_all  = run_u(d -> LorentzSPROperator(:tree, aln_u, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, rates_name = :rates, zanella_k = 4, weight = 25.0), 4313; rec = true)

        cc_b = clade_credibilities(TimeTree[t for t in p_base.trees[:tree]])
        rh_b = root_height.(p_base.trees[:tree])
        r1_b = [v[1] for v in p_base.params[:rates]]
        for p in (p_e3b, p_all)
            @test p.operator_stats[1][2].accepted > 200
            cc = clade_credibilities(TimeTree[t for t in p.trees[:tree]])
            all_c = union(keys(cc_b), keys(cc))
            @test maximum(abs(get(cc_b, c, 0.0) - get(cc, c, 0.0)) for c in all_c) < 0.03
            rh = root_height.(p.trees[:tree])
            r1 = [v[1] for v in p.params[:rates]]
            @test abs(mean(rh) - mean(rh_b)) / std(rh_b) < 0.12
            @test abs(mean(r1) - mean(r1_b)) / std(r1_b) < 0.12
        end
    end
end
