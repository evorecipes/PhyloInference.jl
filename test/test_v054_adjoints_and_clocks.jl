using Test
using Random
using LinearAlgebra
using Statistics
using Distributions
using ForwardDiff
using LogDensityProblems
using PhyloInference

@testset "v0.5.4: Relaxed-Clock Reverse Adjoints, ODESCAdjoint, Inline Clock Ops & NamedTuple DSL" begin
    function _make_test_tree(nt::Int; seed::Int = 77, rh::Float64 = 1.2, max_date::Float64 = 2.0)
        rng = MersenneTwister(seed)
        labels = ["T$i" for i in 1:nt]
        D = zeros(nt, nt)
        for i in 1:nt, j in (i+1):nt
            d = 0.2 + 0.8 * rand(rng)
            D[i, j] = D[j, i] = d
        end
        u_tree = upgma(D, labels)
        h = copy(u_tree.node_heights) .* (rh / maximum(u_tree.node_heights))
        for i in 1:nt
            par = u_tree.parent[i]
            h[i] = max(0.0, rand(rng) * 0.25 * (h[par] - h[i]))
        end
        h .-= minimum(h[1:nt])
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

    @testset "1. BranchRateBijector & IdentityVectorBijector" begin
        bj = BranchRateBijector(7, 7)
        @test PhyloInference.unconstrained_dim(bj) == 6
        x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
        z = zeros(6)
        PhyloInference.to_unconstrained!(z, 1, bj, x)
        x2 = PhyloInference.to_constrained(bj, z, 1)
        @test isapprox(x2[1:6], x[1:6]; rtol = 1e-12)
        @test x2[7] == 1.0
        lj = PhyloInference.logabsdetjac(bj, z, 1)
        @test isapprox(lj, sum(z); atol = 1e-12)
        @test PhyloInference.default_bijector(BranchRatePrior(LogNormal(0.0, 0.5), 7, 7)) == bj

        ibj = IdentityVectorBijector(4)
        @test PhyloInference.unconstrained_dim(ibj) == 4
        v = [1.0, -2.0, 3.5, 0.0]
        zv = zeros(4)
        PhyloInference.to_unconstrained!(zv, 1, ibj, v)
        @test PhyloInference.to_constrained(ibj, zv, 1) == v
        @test PhyloInference.logabsdetjac(ibj, zv, 1) == 0.0
    end

    @testset "2. Full Reverse-Mode Gradients for UCLN & AutocorrelatedBMClock + Dense-Core Preservation" begin
        tr = _make_test_tree(8; seed = 77)
        aln = simulate_alignment(tr, HKY85(3.5, [0.25, 0.25, 0.25, 0.25]), 200;
                                 clock = StrictClock(0.08), rng = MersenneTwister(77))
        ntot = ntotal_nodes(tr)
        r_idx = root_node(tr)
        init_r = fill(0.08, ntot); init_r[r_idx] = 1.0

        # 2a. UncorrelatedRelaxedClock
        dag_u = @phylomodel begin
            kappa    ~ LogNormal(log(3.5), 0.5)
            mean_r   ~ LogNormal(log(0.08), 0.5)
            sd_r     ~ LogNormal(log(0.25), 0.4)
            Ne       ~ LogNormal(log(2.0), 0.5)
            tree     ~ ConstantCoalescentPrior(Ne) => copy(tr)
            br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(init_r)
            seq      ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                                 clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
        end
        set_value!(dag_u, :kappa, 3.5); set_value!(dag_u, :mean_r, 0.08)
        set_value!(dag_u, :sd_r, 0.25); set_value!(dag_u, :Ne, 2.0)
        clamp!(dag_u, :seq, aln)
        evaluate!(dag_u; force_full = true)

        # 2a. UncorrelatedRelaxedClock: verify BOTH NCP (default) and centered gradients vs central FD
        for use_ncp in (true, false), inc_jac in (true, false)
            ldp_u = compile_continuous_block(dag_u; include_trees = true, include_jacobian = inc_jac, ncp_branch_rates = use_ncp)
            @test any(ldp_u.ncp_br_mask) == use_ncp
            z_u = pack_unconstrained(ldp_u)
            _, g_u = LogDensityProblems.logdensity_and_gradient(ldp_u, z_u)
            g_fd = similar(z_u)
            for i in eachindex(z_u)
                zp = copy(z_u); zp[i] += 1e-6
                zm = copy(z_u); zm[i] -= 1e-6
                g_fd[i] = (LogDensityProblems.logdensity(ldp_u, zp) - LogDensityProblems.logdensity(ldp_u, zm)) / 2e-6
            end
            @test maximum(abs.(g_u .- g_fd) ./ max.(1.0, abs.(g_fd))) < 1e-5
            core_u = PhyloInference._extract_core_indices(ldp_u, 24)
            @test length(core_u) == 5  # kappa, mean_r, sd_r, Ne, root_height (excludes 14 branch rates!)
        end

        # 2b. AutocorrelatedBMClock (mean_r enters BOTH via NCP br_rates AND directly as root_rate)
        dag_ac = @phylomodel begin
            kappa    ~ LogNormal(log(3.5), 0.5)
            mean_r   ~ LogNormal(log(0.08), 0.5)
            sd_r     ~ LogNormal(log(0.25), 0.4)
            Ne       ~ LogNormal(log(2.0), 0.5)
            tree     ~ ConstantCoalescentPrior(Ne) => copy(tr)
            br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(init_r)
            seq      ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                                 clock = AutocorrelatedBMClock(mean_r, br_rates, sd_r))
        end
        set_value!(dag_ac, :kappa, 3.5); set_value!(dag_ac, :mean_r, 0.08)
        set_value!(dag_ac, :sd_r, 0.25); set_value!(dag_ac, :Ne, 2.0)
        clamp!(dag_ac, :seq, aln)
        evaluate!(dag_ac; force_full = true)

        for use_ncp in (true, false)
            ldp_ac = compile_continuous_block(dag_ac; include_trees = true, ncp_branch_rates = use_ncp)
            @test any(ldp_ac.ncp_br_mask) == use_ncp
            z_ac = pack_unconstrained(ldp_ac)
            _, g_ac = LogDensityProblems.logdensity_and_gradient(ldp_ac, z_ac)
            g_ac_fd = similar(z_ac)
            for i in eachindex(z_ac)
                zp = copy(z_ac); zp[i] += 1e-6
                zm = copy(z_ac); zm[i] -= 1e-6
                g_ac_fd[i] = (LogDensityProblems.logdensity(ldp_ac, zp) - LogDensityProblems.logdensity(ldp_ac, zm)) / 2e-6
            end
            @test maximum(abs.(g_ac .- g_ac_fd) ./ max.(1.0, abs.(g_ac_fd))) < 1e-5
        end

        # 2c. DeterministicNode clock wrapping NCP BranchRatePrior
        dag_det = ModelDAG()
        add_stochastic!(dag_det, :kappa, Symbol[], _ -> LogNormal(log(3.5), 0.5); init = 3.5)
        add_stochastic!(dag_det, :mean_r, Symbol[], _ -> LogNormal(log(0.08), 0.5); init = 0.08)
        add_stochastic!(dag_det, :sd_r, Symbol[], _ -> LogNormal(log(0.25), 0.4); init = 0.25)
        add_stochastic!(dag_det, :Ne, Symbol[], _ -> LogNormal(log(2.0), 0.5); init = 2.0)
        add_stochastic!(dag_det, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = copy(tr))
        add_stochastic!(dag_det, :br_rates, [:mean_r, :sd_r],
                        d -> BranchRatePrior(LogNormal(log(d[:mean_r]) - 0.5 * d[:sd_r]^2, d[:sd_r]), ntot, r_idx);
                        init = copy(init_r))
        add_deterministic!(dag_det, :clk, [:br_rates, :mean_r, :sd_r],
                           d -> UncorrelatedRelaxedClock(d[:br_rates], LogNormal(log(d[:mean_r]) - 0.5 * d[:sd_r]^2, d[:sd_r])))
        add_stochastic!(dag_det, :seq, [:tree, :kappa, :clk],
                        d -> PhyloCTMC(d[:tree], HKY85(d[:kappa], [0.25, 0.25, 0.25, 0.25]); clock = d[:clk]))
        clamp!(dag_det, :seq, aln)
        evaluate!(dag_det; force_full = true)
        ldp_det = compile_continuous_block(dag_det; include_trees = true, ncp_branch_rates = true)
        @test any(ldp_det.ncp_br_mask)
        z_det = pack_unconstrained(ldp_det)
        _, g_det = LogDensityProblems.logdensity_and_gradient(ldp_det, z_det)
        g_det_fd = similar(z_det)
        for i in eachindex(z_det)
            zp = copy(z_det); zp[i] += 1e-6
            zm = copy(z_det); zm[i] -= 1e-6
            g_det_fd[i] = (LogDensityProblems.logdensity(ldp_det, zp) - LogDensityProblems.logdensity(ldp_det, zm)) / 2e-6
        end
        @test maximum(abs.(g_det .- g_det_fd) ./ max.(1.0, abs.(g_det_fd))) < 1e-5
    end

    @testset "3. Single-Pass Discrete RK4 ODESCAdjoint & @phylomodel NamedTuple Rewriting" begin
        tr = _make_test_tree(10; seed = 88, rh = 1.2, max_date = 2.0)
        tip_states = Int[isodd(i) ? 1 : 2 for i in 1:10]
        aln = simulate_alignment(tr, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 200;
                                 clock = StrictClock(0.05), rng = MersenneTwister(88))

        # 2-deme nonlinear SIR spillover ODE
        function sir2_rhs!(du, u, p, t)
            S1, I1, S2, I2 = u[1], u[2], u[3], u[4]
            inf1 = p.b1 * S1 * I1
            inf2 = p.b2 * S2 * I2
            sp12 = p.eps * S2 * I1
            du[1] = -inf1
            du[2] = inf1 - p.g1 * I1
            du[3] = -inf2 - sp12
            du[4] = inf2 + sp12 - p.g2 * I2
            return nothing
        end
        function sir2_fgy(u, p, t)
            T = promote_type(eltype(u), typeof(p.b1), typeof(p.b2), typeof(p.eps))
            S1, I1, S2, I2 = T(u[1]), T(u[2]), T(u[3]), T(u[4])
            F = T[max(zero(T), p.b1 * S1 * I1)  max(zero(T), p.eps * S2 * I1);
                  zero(T)                        max(zero(T), p.b2 * S2 * I2)]
            G = zeros(T, 2, 2)
            Y = T[max(zero(T), I1), max(zero(T), I2)]
            return (F, G, Y)
        end
        u0 = [990.0, 10.0, 1000.0, 1.0]

        dag = @phylomodel begin
            kappa ~ LogNormal(log(3.0), 0.5)
            rate  ~ LogNormal(log(0.05), 0.5)
            b1    ~ LogNormal(log(0.004), 0.4)
            b2    ~ LogNormal(log(0.002), 0.4)
            eps   ~ LogNormal(log(0.0004), 0.5)
            g1    ~ LogNormal(log(1.0), 0.3)
            g2    ~ LogNormal(log(1.0), 0.3)
            tree  ~ ODEStructuredCoalescentPrior(
                sir2_rhs!, u0, sir2_fgy,
                (b1 = b1, b2 = b2, eps = eps, g1 = g1, g2 = g2);
                t0 = 0.0, t1 = 2.0, m = 2, demes = ["H1", "H2"],
                tip_states = tip_states, nsteps = 60, likelihood = :PL2, min_substeps = 2
            ) => copy(tr)
            seq   ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag, :kappa, 3.0); set_value!(dag, :rate, 0.05)
        set_value!(dag, :b1, 0.004); set_value!(dag, :b2, 0.002)
        set_value!(dag, :eps, 0.0004); set_value!(dag, :g1, 1.0); set_value!(dag, :g2, 1.0)
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        tp = dag.nodes[:tree].dist_fn(dag)
        @test PhyloInference.supports_tree_prior_adjoint(tp)

        # Surrogate parameter gradient vs exact ForwardDiff
        pv0 = [0.004, 0.002, 0.0004, 1.0, 1.0]
        g_fd_p = ForwardDiff.gradient(pv0) do pv
            pr = ODEStructuredCoalescentPrior(
                sir2_rhs!, u0, sir2_fgy, (b1 = pv[1], b2 = pv[2], eps = pv[3], g1 = pv[4], g2 = pv[5]);
                t0 = 0.0, t1 = 2.0, m = 2, demes = ["H1", "H2"],
                tip_states = tip_states, nsteps = 60, likelihood = :PL2, min_substeps = 2
            )
            tree_logpdf(pr, tr)
        end
        gh = zeros(ntotal_nodes(tr))
        ll_adj, adj = PhyloInference.tree_logpdf_and_full_adjoint!(gh, tp, tr)
        @test isapprox(ll_adj, tree_logpdf(tp, tr); atol = 1e-11)
        g_adj_p = ForwardDiff.gradient(pv0) do pv
            pr = ODEStructuredCoalescentPrior(
                sir2_rhs!, u0, sir2_fgy, (b1 = pv[1], b2 = pv[2], eps = pv[3], g1 = pv[4], g2 = pv[5]);
                t0 = 0.0, t1 = 2.0, m = 2, demes = ["H1", "H2"],
                tip_states = tip_states, nsteps = 60, likelihood = :PL2, min_substeps = 2
            )
            PhyloInference.tree_prior_adjoint_surrogate(adj, pr)
        end
        @test maximum(abs.(g_adj_p .- g_fd_p) ./ max.(1.0, abs.(g_fd_p))) < 1e-10

        # Full DAG gradient vs central FD
        ldp = compile_continuous_block(dag; include_trees = true)
        z0 = pack_unconstrained(ldp)
        _, g_dag = LogDensityProblems.logdensity_and_gradient(ldp, z0)
        g_cfd = similar(z0)
        for i in eachindex(z0)
            zp = copy(z0); zp[i] += 1e-6
            zm = copy(z0); zm[i] -= 1e-6
            g_cfd[i] = (LogDensityProblems.logdensity(ldp, zp) - LogDensityProblems.logdensity(ldp, zm)) / 2e-6
        end
        @test maximum(abs.(g_dag .- g_cfd) ./ max.(1.0, abs.(g_cfd))) < 1e-5

        # Live dense-core NUTS run
        op = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                          max_depth = 3, step_size = 0.02, target_accept = 0.8,
                          adapt_mass = true, dense_core = true, weight = 10.0)
        post = sample_mcmc(dag; operators = [op], n_iter = 15, burnin = 5, thin = 1, rng = MersenneTwister(89))
        @test length(post.params[:b1]) == 10
        @test all(isfinite, post.logjoint)
    end

    @testset "4. Inline StrictClock & IslandStructuredCoalescentPrior Auto-Wiring in default_operators" begin
        tr = _make_test_tree(8; seed = 91)
        ts = Int[isodd(i) ? 1 : 2 for i in 1:8]
        aln = simulate_alignment(tr, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 150;
                                 clock = StrictClock(0.05), rng = MersenneTwister(91))
        dag = @phylomodel begin
            kappa ~ LogNormal(log(3.0), 0.5)
            rate  ~ LogNormal(log(0.05), 0.5)
            Ne1   ~ LogNormal(log(2.0), 0.5)
            Ne2   ~ LogNormal(log(2.0), 0.5)
            m12   ~ LogNormal(log(0.2), 0.5)
            m21   ~ LogNormal(log(0.2), 0.5)
            tree  ~ IslandStructuredCoalescentPrior(
                [Ne1, Ne2], [0.0 m12; m21 0.0]; tip_states = ts, likelihood = :MASCOT
            ) => copy(tr)
            seq   ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag, :kappa, 3.0); set_value!(dag, :rate, 0.05)
        set_value!(dag, :Ne1, 2.0); set_value!(dag, :Ne2, 2.0)
        set_value!(dag, :m12, 0.2); set_value!(dag, :m21, 0.2)
        clamp!(dag, :seq, aln)
        evaluate!(dag; force_full = true)

        ops_hmc = default_operators(dag; include_topology = true)
        @test any(o -> o isa BactrianUpDownOperator || o isa UpDownOperator, ops_hmc)
        # Verify coupled (rate, m12, m21) down vs (Ne1, Ne2) up scaling was wired
        has_coupled_updown = any(ops_hmc) do o
            if o isa BactrianUpDownOperator || o isa UpDownOperator
                :rate in o.down_names && :m12 in o.down_names && :Ne1 in o.up_names
            else
                false
            end
        end
        @test has_coupled_updown

        # Classic MH mode (continuous_sampler = :MH) also auto-wires HeightCutoffUpDownOperator on heterochronous trees
        ops_mh = default_operators(dag; include_topology = true, continuous_sampler = :MH)
        @test any(o -> o isa HeightCutoffUpDownOperator, ops_mh)
    end

    @testset "5. AutocorrelatedBMClockPrior Tree-Structured NCP & Centered O(N) Reverse Gradients" begin
        tr = _make_test_tree(8; seed = 95)
        aln = simulate_alignment(tr, HKY85(3.5, [0.25, 0.25, 0.25, 0.25]), 200;
                                 clock = StrictClock(0.08), rng = MersenneTwister(95))
        ntot = ntotal_nodes(tr)
        r_idx = root_node(tr)
        init_r = fill(0.08, ntot); init_r[r_idx] = 1.0

        for drift in (false, true)
            dag_abm = @phylomodel begin
                kappa    ~ LogNormal(log(3.5), 0.5)
                root_r   ~ LogNormal(log(0.08), 0.5)
                sigma    ~ LogNormal(log(0.25), 0.4)
                Ne       ~ LogNormal(log(2.0), 0.5)
                tree     ~ ConstantCoalescentPrior(Ne) => copy(tr)
                br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma; log_mean_drift = drift) => copy(init_r)
                seq      ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                                     clock = AutocorrelatedBMClock(root_r, br_rates, sigma; log_mean_drift = drift))
            end
            set_value!(dag_abm, :kappa, 3.5); set_value!(dag_abm, :root_r, 0.08)
            set_value!(dag_abm, :sigma, 0.25); set_value!(dag_abm, :Ne, 2.0)
            clamp!(dag_abm, :seq, aln)
            evaluate!(dag_abm; force_full = true)

            for use_ncp in (true, false), inc_jac in (true, false)
                ldp = compile_continuous_block(dag_abm; include_trees = true, include_jacobian = inc_jac, ncp_branch_rates = use_ncp)
                @test any(ldp.ncp_br_mask) == use_ncp
                if use_ncp
                    @test :abm in ldp.ncp_br_kind
                end
                z = pack_unconstrained(ldp)
                _, g = LogDensityProblems.logdensity_and_gradient(ldp, z)
                g_fd = similar(z)
                for i in eachindex(z)
                    zp = copy(z); zp[i] += 1e-6
                    zm = copy(z); zm[i] -= 1e-6
                    g_fd[i] = (LogDensityProblems.logdensity(ldp, zp) - LogDensityProblems.logdensity(ldp, zm)) / 2e-6
                end
                @test maximum(abs.(g .- g_fd) ./ max.(1.0, abs.(g_fd))) < 1e-5
            end
        end

        # Live NCP dense-core NUTS on AutocorrelatedBMClockPrior + parallel multi-chain sample_mcmc
        dag_mc = @phylomodel begin
            kappa    ~ LogNormal(log(3.5), 0.5)
            root_r   ~ LogNormal(log(0.08), 0.5)
            sigma    ~ LogNormal(log(0.25), 0.4)
            Ne       ~ LogNormal(log(2.0), 0.5)
            tree     ~ ConstantCoalescentPrior(Ne) => copy(tr)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma; log_mean_drift = true) => copy(init_r)
            seq      ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                                 clock = AutocorrelatedBMClock(root_r, br_rates, sigma; log_mean_drift = true))
        end
        set_value!(dag_mc, :kappa, 3.5); set_value!(dag_mc, :root_r, 0.08)
        set_value!(dag_mc, :sigma, 0.25); set_value!(dag_mc, :Ne, 2.0)
        clamp!(dag_mc, :seq, aln)
        evaluate!(dag_mc; force_full = true)

        op = NUTSOperator(max_depth = 3, step_size = 0.02, target_accept = 0.8,
                          adapt_mass = true, dense_core = true, ncp_branch_rates = true, weight = 10.0)
        posts = sample_mcmc(
            dag_mc;
            operators = [op],
            n_iter = 40, burnin = 15, thin = 1,
            n_chains = 3, parallel = true,
            chain_seeds = [101, 202, 303],
            init_fn = (d, c, _) -> set_value!(d, :sigma, 0.15 + 0.1 * c)
        )
        @test posts isa Vector{PhyloPosterior}
        @test length(posts) == 3
        @test all(p -> length(p.params[:sigma]) == 25 && all(isfinite, p.logjoint), posts)
        ms = multi_chain_summary(posts)
        @test haskey(ms, :root_r) && haskey(ms, :sigma) && haskey(ms, Symbol("tree.root_height")) && haskey(ms, :logjoint)
        @test isfinite(ms[:sigma].rhat) && ms[:sigma].ess > 0.0

        # Regression test: parallel multi-chain NUTS on large alignment (>2000 patterns)
        # must not trigger Julia 1.13 nested `@threads :static` errors.
        rng_big = MersenneTwister(20260507)
        aln_big = simulate_alignment(tr, HKY85(3.5, [0.25, 0.25, 0.25, 0.25]), 4000; clock = StrictClock(0.08), rng = rng_big)
        @test aln_big.patterns.npatterns > 2000 || aln_big.patterns.nsites == 4000
        dag_big = @phylomodel begin
            kappa ~ LogNormal(log(3.5), 0.5)
            rate  ~ LogNormal(log(0.08), 0.5)
            Ne    ~ LogNormal(log(2.0), 0.5)
            tree  ~ ConstantCoalescentPrior(Ne) => copy(tr)
            seq   ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag_big, :kappa, 3.5); set_value!(dag_big, :rate, 0.08); set_value!(dag_big, :Ne, 2.0)
        clamp!(dag_big, :seq, aln_big)
        evaluate!(dag_big; force_full = true)
        op_big = NUTSOperator(max_depth = 2, step_size = 0.02, target_accept = 0.8,
                              adapt_mass = true, dense_core = true, weight = 10.0)
        posts_big = sample_mcmc(dag_big; operators = [op_big], n_iter = 16, burnin = 6, thin = 1,
                                n_chains = 2, parallel = true, chain_seeds = [11, 22])
        @test length(posts_big) == 2
        @test all(p -> length(p.params[:rate]) == 10 && all(isfinite, p.logjoint), posts_big)
    end
end
