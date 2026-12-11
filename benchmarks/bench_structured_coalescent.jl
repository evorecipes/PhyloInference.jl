#!/usr/bin/env julia
# ==============================================================================
# benchmarks/bench_structured_coalescent.jl
# Benchmarks differentiable structured coalescent ODEs:
# 1. Gradient speed & accuracy: exact ForwardDiff ODE gradients vs 2*(N-1) FD
# 2. Full Bayesian joint phylodynamic inference (2-deme SIR ODE + HKY85 +
#    StrictClock + heterochronous TimeTree): :NUTS vs :MH ESS/sec!
# ==============================================================================

using Random
using LinearAlgebra
using Statistics
using Printf
using Distributions
using LogDensityProblems
using MCMCDiagnosticTools
using PhyloInference

function make_hetero_tree(nt::Int; seed::Int = 314, scale::Float64 = 1.4)
    rng = MersenneTwister(seed)
    labels = ["T$i" for i in 1:nt]
    D = zeros(nt, nt)
    for i in 1:nt, j in (i+1):nt
        d = scale * (0.15 + 0.85 * rand(rng))
        D[i, j] = D[j, i] = d
    end
    u_tree = upgma(D, labels)
    h = copy(u_tree.node_heights)
    for i in 1:nt
        par = u_tree.parent[i]
        h[i] = max(0.0, rand(rng) * 0.35 * (h[par] - h[i]))
    end
    h .-= minimum(h[1:nt])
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

function build_two_deme_sir_dag(true_tree, aln, states; nsteps::Int = 100)
    t_end = true_tree.max_tip_date
    t0 = t_end - 3.0
    init_tree = deepcopy(true_tree)
    return @phylomodel begin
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
            t0 = t0, t1 = t_end, tip_states = states,
            nsteps = nsteps, likelihood = :PL2, min_substeps = 3
        ) => init_tree)
        seq ~ PhyloCTMC(tree, Q; clock = clk)
        clamp!(seq, aln)
    end
end

function main()
    println("=== Differentiable Structured Coalescent ODE Benchmark ===")
    rng = MersenneTwister(2026)
    nt = 16
    true_tree = make_hetero_tree(nt; seed = 314, scale = 1.4)
    states = [isodd(i) ? 1 : 2 for i in 1:nt]
    true_Q = HKY85(3.0, [0.28, 0.22, 0.23, 0.27])
    aln = simulate_alignment(true_tree, true_Q, 500; clock = StrictClock(0.08), rng = rng)

    # 1. Gradient timing & accuracy (16 taxa, 15 internal heights + 9 continuous params = 24 dims)
    dag = build_two_deme_sir_dag(true_tree, aln, states; nsteps = 100)
    block = compile_continuous_block(dag; include_trees = true, include_prior = true, include_jacobian = true)
    z0 = pack_unconstrained(block)

    # Warmup
    lp0, g_ad = LogDensityProblems.logdensity_and_gradient(block, z0)
    LogDensityProblems.logdensity(block, z0)

    n_rep = 20
    t_eval = @elapsed for _ in 1:n_rep
        LogDensityProblems.logdensity(block, z0)
    end
    t_ad = @elapsed for _ in 1:n_rep
        LogDensityProblems.logdensity_and_gradient(block, z0)
    end
    # Compare against central FD cost (2 * dim logdensity evals)
    g_fd = similar(g_ad)
    t_fd = @elapsed begin
        eps = 1e-6
        for i in eachindex(z0)
            zp = copy(z0); zp[i] += eps
            zm = copy(z0); zm[i] -= eps
            g_fd[i] = (LogDensityProblems.logdensity(block, zp) - LogDensityProblems.logdensity(block, zm)) / (2.0 * eps)
        end
    end
    LogDensityProblems.logdensity(block, z0)
    max_err = maximum(abs.(g_ad .- g_fd))
    rel_err = norm(g_ad .- g_fd) / max(norm(g_fd), 1e-12)

    @printf("\n[1] Gradient Benchmark (2-deme SIR ODE + HKY85 + StrictClock, %d taxa, %d dims):\n", nt, length(z0))
    @printf("    logdensity eval        : %.3f ms\n", 1000.0 * t_eval / n_rep)
    @printf("    AD logdensity_and_grad : %.3f ms  (%.2fx speedup over central FD!)\n", 1000.0 * t_ad / n_rep, t_fd / (t_ad / n_rep))
    @printf("    Central FD (2*D evals) : %.3f ms\n", 1000.0 * t_fd)
    @printf("    Max abs err / Rel err  : %.2e / %.2e\n", max_err, rel_err)

    # 2. Head-to-head Bayesian MCMC ESS/s: :NUTS vs :MH (fixed topology vs full topology)
    for (label, sampler, n_iter, burnin, thin) in [
        ("NUTS (fixed topo)", :NUTS, 350, 100, 1),
        ("MH   (fixed topo)", :MH,  2500, 500, 5),
    ]
        d_run = build_two_deme_sir_dag(true_tree, aln, states; nsteps = 80)
        # Warmup compilation briefly
        sample_mcmc(deepcopy(d_run); n_iter = 10, burnin = 5, thin = 1, continuous_sampler = sampler, include_topology = false, nuts_max_depth = 4, rng = MersenneTwister(1))
        t_mcmc = @elapsed post = sample_mcmc(
            d_run;
            n_iter = n_iter, burnin = burnin, thin = thin,
            continuous_sampler = sampler,
            include_topology = false,
            nuts_max_depth = 4,
            rng = MersenneTwister(2026)
        )
        traces = Dict{String, Vector{Float64}}(
            "logjoint" => post.logjoint,
            "kappa"    => Float64.(post.params[:kappa]),
            "clock"    => Float64.(post.params[:clock_rate]),
            "beta11"   => Float64.(post.params[:beta11]),
            "beta22"   => Float64.(post.params[:beta22]),
            "m12"      => Float64.(post.params[:m12]),
            "m21"      => Float64.(post.params[:m21]),
            "root_h"   => [root_height(tr) for tr in post.trees[:tree]]
        )
        ess_vals = Dict(k => ess(v) for (k, v) in traces)
        min_ess = minimum(values(ess_vals))
        med_ess = median(collect(values(ess_vals)))
        @printf("\n[2] %s (%.2fs, %d samples):\n", label, t_mcmc, nsamples(post))
        @printf("    Min ESS/s = %.2f | Med ESS/s = %.2f\n", min_ess / t_mcmc, med_ess / t_mcmc)
        for k in ("logjoint", "beta11", "beta22", "m12", "m21", "kappa", "clock", "root_h")
            @printf("      %-10s: mean = %7.3f  ESS = %6.1f  ESS/s = %6.2f\n",
                k, mean(traces[k]), ess_vals[k], ess_vals[k] / t_mcmc)
        end
    end
end

main()
