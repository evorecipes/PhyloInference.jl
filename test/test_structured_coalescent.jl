using Test
using Random
using LinearAlgebra
using Distributions
using ForwardDiff
using LogDensityProblems
using PhyloInference

# Helper: build a deterministic heterochronous TimeTree for reproducible tests
function _make_hetero_tree(nt::Int; seed::Int = 42, scale::Float64 = 1.0)
    rng = MersenneTwister(seed)
    labels = ["T$i" for i in 1:nt]
    # Simulate a simple coalescent-like ultrametric then add serial tip heights
    u_tree = upgma(let D = zeros(nt, nt)
        for i in 1:nt, j in (i+1):nt
            d = scale * (0.15 + 0.85 * rand(rng))
            D[i, j] = D[j, i] = d
        end
        D
    end, labels)
    # Perturb tip heights slightly while keeping valid parent > child ordering
    h = copy(u_tree.node_heights)
    for i in 1:nt
        par = u_tree.parent[i]
        max_shift = 0.35 * (h[par] - h[i])
        h[i] = max(0.0, rand(rng) * max_shift)
    end
    # Ensure minimum tip height is 0.0
    min_th = minimum(h[1:nt])
    h .-= min_th
    max_date = 10.0
    tdates = [max_date - h[i] for i in 1:nt]
    tt = TimeTree(
        nt, u_tree.ninternal, copy(u_tree.tip_labels),
        copy(u_tree.parent), [copy(c) for c in u_tree.children],
        tdates, max_date, h, zeros(length(h)),
        [Dict{String, Any}() for _ in 1:length(h)],
        trues(length(h))
    )
    sync_branch_lengths!(tt)
    return tt
end

function _central_fd_heights(tp::AbstractTreePrior, tree::TimeTree; eps::Float64 = 1e-6)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    g = zeros(Float64, ntot)
    tr = deepcopy(tree)
    for u in (nt + 1):ntot
        orig = tr.node_heights[u]
        tr.node_heights[u] = orig + eps; sync_branch_lengths!(tr)
        fp = Float64(tree_logpdf(tp, tr))
        tr.node_heights[u] = orig - eps; sync_branch_lengths!(tr)
        fm = Float64(tree_logpdf(tp, tr))
        tr.node_heights[u] = orig; sync_branch_lengths!(tr)
        g[u] = (fp - fm) / (2.0 * eps)
    end
    return g
end

@testset "Differentiable Structured Coalescent & Tree Prior ODE Gradients" begin
    tree = _make_hetero_tree(10; seed = 101, scale = 1.5)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    tip_states_2 = [isodd(i) ? 1 : 2 for i in 1:nt]

    @testset "1. Built-in Tree Priors: Exact Analytical & ForwardDiff Height Gradients" begin
        priors = [
            ("Yule", YulePrior(1.3)),
            ("ConstantCoalescent", ConstantCoalescentPrior(4.5)),
            ("BirthDeath", BirthDeathPrior(1.8, 0.7; rho = 0.8, sampling_rate = 0.2)),
            ("BDSKY", BirthDeathSkylinePrior([1.8, 1.2], [0.6, 0.5], [0.25, 0.15], [0.35]; rho = 0.9)),
            ("Skyline", SkylineCoalescentPrior([3.0, 6.0, 2.5], [3, 3, 3])),
            ("Skygrid", SkygridCoalescentPrior([log(3.0), log(5.0), log(2.0)], [0.25, 0.6]; precision = 2.0)),
        ]
        for (name, tp) in priors
            g_ad = zeros(Float64, ntot)
            val = tree_logpdf_and_height_gradient!(g_ad, tp, tree)
            @test isfinite(val)
            @test isapprox(val, Float64(tree_logpdf(tp, tree)); atol = 1e-12)
            g_fd = _central_fd_heights(tp, tree; eps = 1e-6)
            @test isapprox(g_ad[(nt+1):ntot], g_fd[(nt+1):ntot]; rtol = 1e-5, atol = 1e-6)
        end
    end

    @testset "2. Single-Deme Structured Coalescent Matches Kingman ConstantCoalescentPrior Exactly" begin
        Ne = 6.25
        kc = ConstantCoalescentPrior(Ne)
        lp_kc = tree_logpdf(kc, tree)
        g_kc = zeros(Float64, ntot)
        tree_logpdf_and_height_gradient!(g_kc, kc, tree)

        for lik in (:PL2, :MASCOT, :QL)
            sc = IslandStructuredCoalescentPrior([Ne], zeros(1, 1); tip_states = ones(Int, nt), likelihood = lik)
            lp_sc = tree_logpdf(sc, tree)
            @test isapprox(lp_sc, lp_kc; rtol = 1e-10, atol = 1e-10)

            g_sc = zeros(Float64, ntot)
            val_sc = tree_logpdf_and_height_gradient!(g_sc, sc, tree)
            @test isapprox(val_sc, lp_kc; rtol = 1e-10, atol = 1e-10)
            @test isapprox(g_sc[(nt+1):ntot], g_kc[(nt+1):ntot]; rtol = 1e-8, atol = 1e-8)
        end
    end

    @testset "3. IslandStructuredCoalescentPrior: Exact AD Gradients w.r.t. Heights, Ne & Migration M" begin
        Ne = [12.0, 20.0]
        M = [0.0 0.45; 0.25 0.0]
        for lik in (:PL2, :MASCOT, :QL)
            sc = IslandStructuredCoalescentPrior(Ne, M; tip_states = tip_states_2, likelihood = lik, min_substeps = 6)
            g_ad = zeros(Float64, ntot)
            val = tree_logpdf_and_height_gradient!(g_ad, sc, tree)
            @test isfinite(val)
            g_fd = _central_fd_heights(sc, tree; eps = 1e-6)
            @test isapprox(g_ad[(nt+1):ntot], g_fd[(nt+1):ntot]; rtol = 1e-5, atol = 1e-5)

            # Differentiate w.r.t. θ = [Ne1, Ne2, m12, m21]
            theta0 = [12.0, 20.0, 0.45, 0.25]
            f_theta = th -> tree_logpdf(
                IslandStructuredCoalescentPrior([th[1], th[2]], [zero(th[1]) th[3]; th[4] zero(th[1])];
                    tip_states = tip_states_2, likelihood = lik, min_substeps = 6),
                tree
            )
            g_th_ad = ForwardDiff.gradient(f_theta, theta0)
            g_th_fd = [begin
                tp = copy(theta0); tp[i] += 1e-6
                tm = copy(theta0); tm[i] -= 1e-6
                (f_theta(tp) - f_theta(tm)) / 2e-6
            end for i in 1:4]
            @test all(isfinite, g_th_ad)
            @test isapprox(g_th_ad, g_th_fd; rtol = 1e-5, atol = 1e-6)
        end
    end

    @testset "4. SIRStructuredCoalescentPrior (1-Deme Epidemic ODE): Exact AD Gradients" begin
        t_end = tree.max_tip_date
        t0 = t_end - 3.0
        sir = SIRStructuredCoalescentPrior(2.2, 0.7; N = 500.0, I0 = 5.0, t0 = t0, t1 = t_end, nsteps = 150)
        g_h = zeros(Float64, ntot)
        val = tree_logpdf_and_height_gradient!(g_h, sir, tree)
        @test isfinite(val)
        g_h_fd = _central_fd_heights(sir, tree; eps = 1e-6)
        @test isapprox(g_h[(nt+1):ntot], g_h_fd[(nt+1):ntot]; rtol = 1e-4, atol = 1e-4)

        # Differentiate through the SIR ODE w.r.t. [beta, gamma, I0]
        th0 = [2.2, 0.7, 5.0]
        f_sir = th -> tree_logpdf(
            SIRStructuredCoalescentPrior(th[1], th[2]; N = 500.0, I0 = th[3], t0 = t0, t1 = t_end, nsteps = 150),
            tree
        )
        g_ad = ForwardDiff.gradient(f_sir, th0)
        g_fd = [begin
            tp = copy(th0); tp[i] += 1e-6
            tm = copy(th0); tm[i] -= 1e-6
            (f_sir(tp) - f_sir(tm)) / 2e-6
        end for i in 1:3]
        @test all(isfinite, g_ad)
        @test isapprox(g_ad, g_fd; rtol = 1e-5, atol = 1e-6)
    end

    @testset "5. TwoDemeSIRStructuredCoalescentPrior (4-State Coupled Epidemic ODE): Exact AD Gradients" begin
        t_end = tree.max_tip_date
        t0 = t_end - 3.0
        for lik in (:PL2, :MASCOT, :QL)
            sir2 = TwoDemeSIRStructuredCoalescentPrior(
                2.0, 1.8, 0.6, 0.5;
                beta12 = 0.15, beta21 = 0.10, m12 = 0.2, m21 = 0.15,
                N1 = 600.0, N2 = 500.0, I1_0 = 8.0, I2_0 = 6.0,
                t0 = t0, t1 = t_end, tip_states = tip_states_2,
                nsteps = 120, likelihood = lik, min_substeps = 4
            )
            g_h = zeros(Float64, ntot)
            val = tree_logpdf_and_height_gradient!(g_h, sir2, tree)
            @test isfinite(val)
            g_h_fd = _central_fd_heights(sir2, tree; eps = 1e-6)
            @test isapprox(g_h[(nt+1):ntot], g_h_fd[(nt+1):ntot]; rtol = 1e-4, atol = 1e-4)
        end

        # Differentiate through 2-deme SIR ODE w.r.t. 6 epidemic parameters!
        th0 = [2.0, 1.8, 0.6, 0.5, 0.2, 0.15]
        f_sir2 = th -> tree_logpdf(
            TwoDemeSIRStructuredCoalescentPrior(
                th[1], th[2], th[3], th[4];
                beta12 = 0.15, beta21 = 0.10, m12 = th[5], m21 = th[6],
                N1 = 600.0, N2 = 500.0, I1_0 = 8.0, I2_0 = 6.0,
                t0 = t0, t1 = t_end, tip_states = tip_states_2,
                nsteps = 120, likelihood = :PL2, min_substeps = 4
            ),
            tree
        )
        g_ad = ForwardDiff.gradient(f_sir2, th0)
        g_fd = [begin
            tp = copy(th0); tp[i] += 1e-6
            tm = copy(th0); tm[i] -= 1e-6
            (f_sir2(tp) - f_sir2(tm)) / 2e-6
        end for i in 1:length(th0)]
        @test all(isfinite, g_ad)
        @test isapprox(g_ad, g_fd; rtol = 1e-5, atol = 1e-6)
    end

    @testset "6. Custom User SEIR ODE via ODEStructuredCoalescentPrior" begin
        t_end = tree.max_tip_date
        t0 = t_end - 3.0
        function seir_rhs!(du, u, p, t)
            S, E, I = u[1], u[2], u[3]
            inf = p.beta * S * I / p.N
            prog = p.sigma * E
            du[1] = -inf
            du[2] = inf - prog
            du[3] = prog - p.gamma * I
            return nothing
        end
        function seir_fgy(u, p, t)
            S, E, I = u[1], u[2], u[3]
            z = zero(S)
            inf = max(z, p.beta * S * I / p.N)
            prog = max(z, p.sigma * E)
            # 2 demes: E (deme 1) and I (deme 2); I produces E (F[2,1]), E migrates to I (G[1,2])
            F = [z z; inf z]
            G = [z prog; z z]
            Y = [max(z, E), max(z, I)]
            return (F, G, Y)
        end
        th0 = [2.5, 1.2, 0.6]
        f_seir = th -> begin
            T = eltype(th)
            u0 = T[480.0, 10.0, 10.0]
            tp = ODEStructuredCoalescentPrior(
                seir_rhs!, u0, seir_fgy, (beta = th[1], sigma = th[2], gamma = th[3], N = T(500.0));
                t0 = t0, t1 = t_end, demes = ["E", "I"],
                tip_states = fill(2, nt), nsteps = 120, likelihood = :PL2
            )
            tree_logpdf(tp, tree)
        end
        g_ad = ForwardDiff.gradient(f_seir, th0)
        g_fd = [begin
            tp = copy(th0); tp[i] += 1e-6
            tm = copy(th0); tm[i] -= 1e-6
            (f_seir(tp) - f_seir(tm)) / 2e-6
        end for i in 1:3]
        @test all(isfinite, g_ad)
        @test isapprox(g_ad, g_fd; rtol = 1e-5, atol = 1e-6)
    end

    @testset "7. Joint @phylomodel + ContinuousBlockLogDensity Exact Gradient & NUTS/MAP Inference" begin
        rng = MersenneTwister(2026)
        true_tree = _make_hetero_tree(8; seed = 77, scale = 1.2)
        nt8 = ntips(true_tree)
        states8 = [i <= 4 ? 1 : 2 for i in 1:nt8]
        true_Q = HKY85(3.0, [0.28, 0.22, 0.23, 0.27])
        true_clock = StrictClock(0.08)
        aln = simulate_alignment(true_tree, true_Q, 300; clock = true_clock, rng = rng)

        t_end = true_tree.max_tip_date
        t0 = t_end - 3.0
        init_tree = deepcopy(true_tree)

        dag = @phylomodel begin
            kappa ~ (LogNormal(log(2.5), 0.5) => 2.5)
            freqs ~ (Dirichlet([2.0, 2.0, 2.0, 2.0]) => [0.25, 0.25, 0.25, 0.25])
            clock_rate ~ (LogNormal(log(0.08), 0.5) => 0.08)
            beta11 ~ (LogNormal(log(2.0), 0.4) => 2.0)
            beta22 ~ (LogNormal(log(1.8), 0.4) => 1.8)
            m12 ~ (Exponential(0.5) => 0.25)
            m21 ~ (Exponential(0.5) => 0.20)
            Q := HKY85(kappa, freqs)
            clk := StrictClock(clock_rate)
            tree ~ (TwoDemeSIRStructuredCoalescentPrior(
                beta11, beta22, 0.6, 0.5;
                m12 = m12, m21 = m21,
                N1 = 500.0, N2 = 500.0, I1_0 = 8.0, I2_0 = 8.0,
                t0 = t0, t1 = t_end, tip_states = states8,
                nsteps = 80, likelihood = :PL2, min_substeps = 3
            ) => init_tree)
            seq ~ PhyloCTMC(tree, Q; clock = clk)
            clamp!(seq, aln)
        end

        # Verify joint LogDensityProblems.logdensity_and_gradient matches central FD across ALL dims!
        block = compile_continuous_block(dag; include_trees = true, include_prior = true, include_jacobian = true)
        z0 = pack_unconstrained(block)
        lp, grad = LogDensityProblems.logdensity_and_gradient(block, z0)
        @test isfinite(lp)
        @test length(grad) == length(z0)
        @test all(isfinite, grad)

        eps = 1e-6
        grad_fd = similar(grad)
        for i in eachindex(z0)
            zp = copy(z0); zp[i] += eps
            zm = copy(z0); zm[i] -= eps
            grad_fd[i] = (LogDensityProblems.logdensity(block, zp) - LogDensityProblems.logdensity(block, zm)) / (2.0 * eps)
        end
        # Restore state cleanly
        LogDensityProblems.logdensity(block, z0)
        @test isapprox(grad, grad_fd; rtol = 1e-4, atol = 1e-4)

        # Run MAP optimization with exact ODE + pruning gradients
        lj_before = logjoint(dag)
        map_res = fit_map(dag; optimize_topology = false, max_lbfgs_iters = 25)
        @test isfinite(map_res.logjoint)
        @test map_res.logjoint >= lj_before - 1e-6

        # Run full joint Bayesian :NUTS sampling (epidemic ODE params + substitution + clock + TimeTree!)
        post = sample_mcmc(
            dag;
            n_iter = 60, burnin = 20, thin = 1,
            continuous_sampler = :NUTS,
            nuts_max_depth = 4,
            rng = MersenneTwister(999)
        )
        @test nsamples(post) == 40
        @test all(isfinite, post.logjoint)
        @test all(>(0.0), Float64.(post.params[:beta11]))
        @test all(>(0.0), Float64.(post.params[:m12]))
        nuts_entries = [st for (nm, st) in post.operator_stats if occursin("NUTS", nm)]
        @test !isempty(nuts_entries)
        @test acceptance_rate(nuts_entries[1]) > 0.3
    end
end
