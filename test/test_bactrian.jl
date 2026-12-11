using Test
using Random
using Statistics
using Distributions
using ForwardDiff
using LinearAlgebra
using PhyloInference

@testset "Mechanism M1: Bactrian & Coordinated Height-Rate Operators" begin
    @testset "Bactrian Kernel Moments & Symmetry" begin
        rng = MersenneTwister(1234)
        zs = [bactrian_draw(rng, 0.95) for _ in 1:100_000]
        @test abs(mean(zs)) < 0.015
        @test abs(var(zs) - 1.0) < 0.02
        # Bimodal: very few samples near zero
        @test mean(abs.(zs) .< 0.1) < 0.015
    end

    @testset "CoordinatedHeightRateOperator Exact Jacobian via ForwardDiff" begin
        # Non-root map: (h_u, r_u, r_c1, r_c2) -> (h_u', r_u', r_c1', r_c2')
        h_hi = 3.0
        h_c1 = 0.2
        h_c2 = 0.5
        h_lo = max(h_c1, h_c2)
        span = h_hi - h_lo
        step_eta = 0.37

        function coord_map(x)
            h, ru, rc1, rc2 = x[1], x[2], x[3], x[4]
            p = (h - h_lo) / span
            eta = log(p / (1.0 - p)) + step_eta
            p2 = 1.0 / (1.0 + exp(-eta))
            h2 = h_lo + p2 * span
            ru2 = ru * ((h_hi - h) / (h_hi - h2))
            rc12 = rc1 * ((h - h_c1) / (h2 - h_c1))
            rc22 = rc2 * ((h - h_c2) / (h2 - h_c2))
            return [h2, ru2, rc12, rc22]
        end

        x0 = [1.4, 0.002, 0.0015, 0.003]
        J = ForwardDiff.jacobian(coord_map, x0)
        log_abs_det_fd = log(abs(det(J)))

        x1 = coord_map(x0)
        p0 = (x0[1] - h_lo) / span
        p1 = (x1[1] - h_lo) / span
        log_hr_analytic = log(p1 * (1.0 - p1)) - log(p0 * (1.0 - p0)) +
                          log((h_hi - x0[1]) / (h_hi - x1[1])) +
                          log((x0[1] - h_c1) / (x1[1] - h_c1)) +
                          log((x0[1] - h_c2) / (x1[1] - h_c2))
        @test isapprox(log_abs_det_fd, log_hr_analytic; atol=1e-11)
    end

    @testset "Stationary Target Invariance: StrictClock + Bactrian UpDown/NodeHeight/SubtreeSlide" begin
        rng = MersenneTwister(42)
        tr_true = read_newick("((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);"; rooted=true)
        aln = simulate_alignment(tr_true, HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), 300; clock=StrictClock(0.25), rng=rng)

        function build_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(log(2.0), 0.5); init=2.0)
            add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.2), 0.5); init=0.2)
            add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(0.5), 0.5); init=0.5)
            add_deterministic!(dag, :Q, [:kappa], d -> HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]))
            add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
            add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=copy(tr_true))
            add_stochastic!(dag, :seq, [:tree, :Q, :clock], d -> PhyloCTMC(d[:tree], d[:Q]; clock=d[:clock]))
            clamp!(dag, :seq, aln)
            return dag
        end

        post_std = sample_mcmc(build_dag(); n_iter=15_000, burnin=3_000, thin=5,
            operators=default_operators(build_dag(); continuous_sampler=:MH, proposal_kernel=:standard), rng=MersenneTwister(11))
        post_bac = sample_mcmc(build_dag(); n_iter=15_000, burnin=3_000, thin=5,
            operators=default_operators(build_dag(); continuous_sampler=:MH, proposal_kernel=:bactrian), rng=MersenneTwister(12))

        r_std = mean(Float64.(post_std.params[:rate]))
        r_bac = mean(Float64.(post_bac.params[:rate]))
        h_std = mean(root_height.(post_std.trees[:tree]))
        h_bac = mean(root_height.(post_bac.trees[:tree]))
        ne_std = mean(Float64.(post_std.params[:Ne]))
        ne_bac = mean(Float64.(post_bac.params[:Ne]))

        @test abs(r_std - r_bac) / max(std(Float64.(post_std.params[:rate])), 1e-3) < 0.25
        @test abs(h_std - h_bac) / max(std(root_height.(post_std.trees[:tree])), 1e-3) < 0.25
        @test abs(ne_std - ne_bac) / max(std(Float64.(post_std.params[:Ne])), 1e-3) < 0.25
    end

    @testset "CoordinatedHeightRateOperator Likelihood Invariance & Exact UCLN Posterior" begin
        rng = MersenneTwister(77)
        tr_true = read_newick("((A:0.4,B:0.4):0.5,(C:0.6,D:0.6):0.3);"; rooted=true)
        ntot = ntotal_nodes(tr_true)
        rates_true = fill(0.25, ntot)
        rates_true[1] = 0.35; rates_true[3] = 0.18
        aln = simulate_alignment(tr_true, JC69(), 250; clock=UCLNClock(rates_true, 0.25, 0.4), rng=rng)

        function build_ucln_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :ucln_mean, Symbol[], _ -> LogNormal(log(0.25), 0.4); init=0.25)
            add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(0.6), 0.4); init=0.6)
            add_stochastic!(dag, :branch_rates, [:ucln_mean],
                d -> begin
                    mu = log(d[:ucln_mean]) - 0.5 * 0.4^2
                    # Independent LogNormal on all ntot slots (root slot ignored by clock; keep 1.0 fixed via skip)
                    product_distribution(fill(LogNormal(mu, 0.4), ntot))
                end; init=fill(0.25, ntot))
            add_deterministic!(dag, :clock, [:branch_rates, :ucln_mean],
                d -> UCLNClock(d[:branch_rates], d[:ucln_mean], 0.4))
            add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=copy(tr_true))
            add_stochastic!(dag, :seq, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock=d[:clock]))
            clamp!(dag, :seq, aln)
            return dag
        end

        # Verify exact zero-drift likelihood invariance across 50 CoordinatedHeightRate moves
        dag = build_ucln_dag()
        evaluate!(dag; force_full=true)
        op_coord = CoordinatedHeightRateOperator(:tree, :branch_rates; sigma=0.8)
        n_acc = 0
        for _ in 1:80
            ll_cached_before = loglikelihood(dag)
            if step_operator!(op_coord, dag, rng)
                n_acc += 1
                ll_cached_after = loglikelihood(dag)
                ll_full = tree_loglikelihood(aln, dag[:tree], JC69(), UniformRates(), dag[:clock])
                @test isapprox(ll_cached_before, ll_full; atol=1e-10)
                @test isapprox(ll_cached_after, ll_full; atol=1e-10)
            end
        end
        @test n_acc > 15

        # Stationary posterior comparison: with vs without CoordinatedHeightRateOperator (fixed topology)
        d1 = build_ucln_dag()
        ops_no_coord = AbstractPhyloOperator[
            NodeHeightOperator(:tree; weight=12.0),
            RootHeightScaleOperator(:tree; weight=4.0),
            TreeScaleOperator(:tree; weight=4.0),
            ScaleOperator(:ucln_mean; weight=4.0),
            ScaleOperator(:Ne; weight=4.0),
            BactrianVectorScaleOperator(:branch_rates; skip_index=root_node(d1[:tree]), m=0.0, weight=20.0)
        ]
        post_base = sample_mcmc(d1; n_iter=45_000, burnin=8_000, thin=10, operators=ops_no_coord, rng=MersenneTwister(21))

        d2 = build_ucln_dag()
        ops_coord = default_operators(d2; continuous_sampler=:MH, include_topology=false, proposal_kernel=:bactrian)
        post_coord = sample_mcmc(d2; n_iter=45_000, burnin=8_000, thin=10, operators=ops_coord, rng=MersenneTwister(22))

        h1 = mean(root_height.(post_base.trees[:tree]))
        h2 = mean(root_height.(post_coord.trees[:tree]))
        m1 = mean(Float64.(post_base.params[:ucln_mean]))
        m2 = mean(Float64.(post_coord.params[:ucln_mean]))
        @test abs(h1 - h2) / max(std(root_height.(post_base.trees[:tree])), 1e-3) < 0.30
        @test abs(m1 - m2) / max(std(Float64.(post_base.params[:ucln_mean])), 1e-3) < 0.30
    end
end
