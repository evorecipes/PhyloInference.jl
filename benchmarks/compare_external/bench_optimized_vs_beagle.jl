#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/bench_optimized_vs_beagle.jl
# Run with `julia -t 8 --project=. benchmarks/compare_external/bench_optimized_vs_beagle.jl`
#
# Compares:
#   1. Pure pruning kernel throughput (Full tree evals/sec & Incremental 1-node evals/sec):
#        - PhyloInference Native Julia (1t fused tip-aware)
#        - PhyloInference Native Julia (8t single-barrier Threads.@threads)
#        - PhyloInference + BeagleBackend (CPU SSE 1t)
#        - PhyloInference + BeagleBackend (CPU SSE 8t)
#        - PhyloInference + BeagleBackend (OpenCL GPU)
#   2. Full end-to-end MCMC throughput (States/s & ESS/s) on the EXACT same 3 regimes
#      as bench_beagle.jl, directly alongside BEAST 2.6.7 & BEAST X 10.6.0 + BEAGLE 4.2.0!
# ==============================================================================

using PhyloInference
using Distributions
using MCMCDiagnosticTools
using Random
using Statistics
using Printf

const BASE = @__DIR__
const DATA = joinpath(BASE, "data")

function make_coalescent_hetero_tree(nt::Int; seed::Int = 101)
    rng = MersenneTwister(seed)
    labels = ["t$(lpad(i, 2, '0'))" for i in 1:nt]
    tdates = sort!([2015.0 + 7.0 * (i - 1) / (nt - 1) for i in 1:nt])
    max_d = maximum(tdates)
    tip_h = [max_d - d for d in tdates]
    D = zeros(nt, nt)
    for i in 1:nt, j in (i+1):nt
        d = abs(tdates[i] - tdates[j]) + 0.5 + 8.0 * rand(rng)
        D[i, j] = D[j, i] = d
    end
    u_tree = upgma(D, labels)
    h = copy(u_tree.node_heights)
    h[1:nt] .= tip_h
    function fix_heights!(u::Int)
        for c in u_tree.children[u]
            fix_heights!(c)
        end
        if u > nt
            max_c = maximum(h[c] for c in u_tree.children[u])
            h[u] = max(h[u], max_c + 0.25 + 0.6 * rand(rng))
        end
    end
    fix_heights!(root_node(u_tree))
    tt = TimeTree(
        nt, u_tree.ninternal, copy(u_tree.tip_labels),
        copy(u_tree.parent), [copy(c) for c in u_tree.children],
        tdates, max_d, h, zeros(length(h)),
        [Dict{String, Any}() for _ in 1:length(h)],
        trues(length(h))
    )
    sync_branch_lengths!(tt)
    return tt
end

function bench_kernel(label::String, cache::AbstractLikelihoodCache, tree::TimeTree, Q, rm, clk; n_full::Int = 100, n_inc::Int = 500)
    # Warmup
    ll = tree_loglikelihood!(cache, tree, Q, rm, clk; force_full = true)

    t_full = @elapsed for _ in 1:n_full
        tree_loglikelihood!(cache, tree, Q, rm, clk; force_full = true)
    end

    # Incremental 1-node height move (typical MH step)
    nt = ntips(tree)
    u_mod = nt + div(ninternal(tree), 2)
    h_orig = tree.node_heights[u_mod]
    h_lo = maximum(tree.node_heights[c] for c in tree.children[u_mod])
    h_hi = tree.node_heights[tree.parent[u_mod]]
    h_alt = 0.5 * (h_lo + h_hi)

    t_inc = @elapsed for k in 1:n_inc
        checkpoint_cache!(cache)
        tree.node_heights[u_mod] = isodd(k) ? h_alt : h_orig
        sync_branch_lengths!(tree)
        mark_dirty_to_root!(tree, u_mod)
        tree_loglikelihood!(cache, tree, Q, rm, clk; force_full = false)
        rollback_cache!(cache)
    end
    tree.node_heights[u_mod] = h_orig
    sync_branch_lengths!(tree)
    mark_all_dirty!(tree)

    full_ms = 1000.0 * t_full / n_full
    inc_ms  = 1000.0 * t_inc / n_inc
    @printf("%-36s | %8.3f ms (%7.0f/s) | %8.3f ms (%7.0f/s) | ll=%.2f\n",
            label, full_ms, n_full / t_full, inc_ms, n_inc / t_inc, ll)
end

function calc_ess_summary(param_vecs::Vector{Vector{Float64}}, wall_s::Float64, n_states::Int)
    esses = Float64[]
    for v in param_vecs
        if length(v) >= 20 && std(v) > 0.0
            e = Float64(MCMCDiagnosticTools.ess(reshape(v, :, 1)))
            push!(esses, isfinite(e) ? max(e, 0.0) : 0.0)
        else
            push!(esses, 0.0)
        end
    end
    return (
        wall_s = wall_s,
        states_s = n_states / wall_s,
        min_ess = minimum(esses),
        med_ess = median(esses),
        min_ess_s = minimum(esses) / wall_s,
        med_ess_s = median(esses) / wall_s
    )
end

function main()
    println("Julia Threads.nthreads() = ", Threads.nthreads())
    println("BEAGLE version           = ", beagle_version())

    # --------------------------------------------------------------------------
    # PART A: Pure Pruning Kernel Microbenchmark (64t DNA HKY+G4 & 32t AA WAG+G4)
    # --------------------------------------------------------------------------
    tt64 = make_coalescent_hetero_tree(64; seed = 2026)
    Q64 = HKY85(3.0, [0.30, 0.20, 0.20, 0.30])
    rm4 = DiscreteGamma(0.8, 4)
    clk64 = StrictClock(0.015)
    aln64 = simulate_alignment(tt64, Q64, 4000; rate_model = rm4, clock = clk64, rng = MersenneTwister(2026))

    println("\n" * "="^102)
    println("PART A1: Pure Pruning Speed — 64 taxa × 4,000 bp DNA HKY85+G4 ($(npatterns(aln64)) patterns)")
    println("="^102)
    @printf("%-36s | %-21s | %-21s | %s\n", "Backend", "Full Pruning", "1-Node Dirty Move", "LogLik")
    println("-"^102)
    bench_kernel("Native Julia (fused, 1t)", TreeLikelihoodCache(aln64, tt64, Q64, rm4; threaded = false), deepcopy(tt64), Q64, rm4, clk64; n_full=80, n_inc=400)
    bench_kernel("Native Julia (fused, $(Threads.nthreads())t)", TreeLikelihoodCache(aln64, tt64, Q64, rm4; threaded = true), deepcopy(tt64), Q64, rm4, clk64; n_full=80, n_inc=400)
    bench_kernel("PhyloInf + BEAGLE (CPU SSE 1t)", BeagleTreeLikelihoodCache(aln64, tt64, Q64, rm4; backend=BeagleBackend(resource=:cpu, sse=true, threads=1)), deepcopy(tt64), Q64, rm4, clk64; n_full=80, n_inc=400)
    bench_kernel("PhyloInf + BEAGLE (CPU SSE 8t)", BeagleTreeLikelihoodCache(aln64, tt64, Q64, rm4; backend=BeagleBackend(resource=:cpu, sse=true, threads=8)), deepcopy(tt64), Q64, rm4, clk64; n_full=80, n_inc=400)
    bench_kernel("PhyloInf + BEAGLE (GPU OpenCL)", BeagleTreeLikelihoodCache(aln64, tt64, Q64, rm4; backend=BeagleBackend(resource=:gpu, precision=:single)), deepcopy(tt64), Q64, rm4, clk64; n_full=40, n_inc=100)

    tt32 = make_coalescent_hetero_tree(32; seed = 3030)
    Q32 = WAG()
    clk32 = StrictClock(0.02)
    aln32 = simulate_alignment(tt32, Q32, 2000; rate_model = rm4, clock = clk32, rng = MersenneTwister(3030))

    println("\n" * "="^102)
    println("PART A2: Pure Pruning Speed — 32 taxa × 2,000 aa WAG+G4 ($(npatterns(aln32)) patterns, 20 states)")
    println("="^102)
    @printf("%-36s | %-21s | %-21s | %s\n", "Backend", "Full Pruning", "1-Node Dirty Move", "LogLik")
    println("-"^102)
    bench_kernel("Native Julia (BLAS+tip, 1t)", TreeLikelihoodCache(aln32, tt32, Q32, rm4; threaded = false), deepcopy(tt32), Q32, rm4, clk32; n_full=40, n_inc=200)
    bench_kernel("Native Julia (BLAS+tip, $(Threads.nthreads())t)", TreeLikelihoodCache(aln32, tt32, Q32, rm4; threaded = true), deepcopy(tt32), Q32, rm4, clk32; n_full=40, n_inc=200)
    bench_kernel("PhyloInf + BEAGLE (CPU SSE 1t)", BeagleTreeLikelihoodCache(aln32, tt32, Q32, rm4; backend=BeagleBackend(resource=:cpu, sse=true, threads=1)), deepcopy(tt32), Q32, rm4, clk32; n_full=40, n_inc=200)
    bench_kernel("PhyloInf + BEAGLE (CPU SSE 8t)", BeagleTreeLikelihoodCache(aln32, tt32, Q32, rm4; backend=BeagleBackend(resource=:cpu, sse=true, threads=8)), deepcopy(tt32), Q32, rm4, clk32; n_full=40, n_inc=200)
    bench_kernel("PhyloInf + BEAGLE (GPU OpenCL)", BeagleTreeLikelihoodCache(aln32, tt32, Q32, rm4; backend=BeagleBackend(resource=:gpu, precision=:single)), deepcopy(tt32), Q32, rm4, clk32; n_full=40, n_inc=200)

    # --------------------------------------------------------------------------
    # PART B: End-to-End MCMC Throughput (States/s & ESS/s) on ALL 3 Regimes
    # --------------------------------------------------------------------------
    println("\n" * "="^102)
    println("PART B1: End-to-End MCMC — Benchmark 1: 6 taxa × 1,000 bp Dated DNA (300,000 MH states)")
    println("="^102)
    aln1 = read_fasta(joinpath(DATA, "dated_het.fasta"), DNAAlphabet())
    emp1 = empirical_frequencies(aln1; pseudocount = 0.0)
    td1_map = Dict("s1"=>2018.0, "s2"=>2019.0, "s3"=>2020.0, "s4"=>2021.0, "s5"=>2022.0, "s6"=>2022.0)
    td1 = [td1_map[t] for t in aln1.taxa]
    init1 = upgma(aln1; tip_dates = td1)
    sc1 = 10.0 / max(root_height(init1), 1e-3)
    for u in (ntips(init1)+1):ntotal_nodes(init1)
        init1.node_heights[u] = max(init1.node_heights[u]*sc1, maximum(init1.node_heights[c] for c in init1.children[u]) + 0.5)
    end
    sync_branch_lengths!(init1)

    for (lbl, bk) in [
        ("PhyloInf Native (:MH, 1t)",      NativeBackend(threaded = false)),
        ("PhyloInf + BEAGLE (:MH, SSE 1t)", BeagleBackend(resource = :cpu, sse = true, threads = 1)),
    ]
        m = @phylomodel begin
            pi <- emp1; kappa ~ LogNormal(1.0, 0.75); rate ~ LogNormal(log(0.02), 0.75); Ne ~ LogNormal(log(4.0), 0.75)
            Q := HKY85(kappa, pi); clock := StrictClock(rate)
            tree ~ (ConstantCoalescentPrior(Ne) => deepcopy(init1))
            seq ~ PhyloCTMC(tree, Q; clock = clock, backend = bk); clamp!(seq, aln1)
        end
        fit = fit_map(m; optimize_topology = true, max_rounds = 4, max_lbfgs_iters = 50)
        sample_mcmc(fit.dag; n_iter = 200, burnin = 50, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1)) # JIT warmup
        t0 = time_ns()
        post = sample_mcmc(fit.dag; n_iter = 300_000, burnin = 50_000, thin = 250, continuous_sampler = :MH, rng = MersenneTwister(42))
        wall = (time_ns() - t0) / 1e9
        s = calc_ess_summary(Vector{Float64}[[root_height(tr) for tr in post.trees[:tree]], Float64.(post.params[:rate]), Float64.(post.params[:Ne]), Float64.(post.params[:kappa])], wall, 300_000)
        @printf("%-36s | Wall=%6.2fs | %9.0f states/s | MinESS/s=%6.2f | MedESS/s=%6.2f\n",
                lbl, s.wall_s, s.states_s, s.min_ess_s, s.med_ess_s)
    end

    println("\n" * "="^102)
    println("PART B2: End-to-End MCMC — Benchmark 2: 64 taxa × 4,000 bp DNA HKY85+G4 (30,000 MH states)")
    println("="^102)
    emp64 = empirical_frequencies(aln64; pseudocount = 0.0)
    init64 = upgma(aln64; tip_dates = tt64.tip_dates)
    sc64 = 15.0 / max(root_height(init64), 1e-3)
    for u in (ntips(init64)+1):ntotal_nodes(init64)
        init64.node_heights[u] = max(init64.node_heights[u]*sc64, maximum(init64.node_heights[c] for c in init64.children[u]) + 0.1)
    end
    sync_branch_lengths!(init64)

    for (lbl, bk) in [
        ("PhyloInf Native (:MH, 1t)",       NativeBackend(threaded = false)),
        ("PhyloInf Native (:MH, $(Threads.nthreads())t)", NativeBackend(threaded = true)),
        ("PhyloInf + BEAGLE (:MH, SSE 1t)", BeagleBackend(resource = :cpu, sse = true, threads = 1)),
        ("PhyloInf + BEAGLE (:MH, SSE 8t)", BeagleBackend(resource = :cpu, sse = true, threads = 8)),
    ]
        m = @phylomodel begin
            pi <- emp64; kappa ~ LogNormal(1.0, 0.75); alpha ~ Exponential(1.0); rate ~ LogNormal(log(0.015), 0.75); Ne ~ LogNormal(log(5.0), 0.75)
            Q := HKY85(kappa, pi); rhas := DiscreteGamma(alpha, 4); clock := StrictClock(rate)
            tree ~ (ConstantCoalescentPrior(Ne) => deepcopy(init64))
            seq ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock, backend = bk); clamp!(seq, aln64)
        end
        sample_mcmc(m; n_iter = 50, burnin = 10, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
        t0 = time_ns()
        post = sample_mcmc(m; n_iter = 30_000, burnin = 7_500, thin = 30, continuous_sampler = :MH, rng = MersenneTwister(42))
        wall = (time_ns() - t0) / 1e9
        @printf("%-36s | Wall=%6.2fs | %9.0f states/s\n", lbl, wall, 30_000 / wall)
    end

    println("\n" * "="^102)
    println("PART B3: End-to-End MCMC — Benchmark 3: 32 taxa × 2,000 aa WAG+G4 (10,000 MH states)")
    println("="^102)
    init32 = upgma(aln32; tip_dates = tt32.tip_dates)
    sc32 = 14.0 / max(root_height(init32), 1e-3)
    for u in (ntips(init32)+1):ntotal_nodes(init32)
        init32.node_heights[u] = max(init32.node_heights[u]*sc32, maximum(init32.node_heights[c] for c in init32.children[u]) + 0.1)
    end
    sync_branch_lengths!(init32)

    for (lbl, bk) in [
        ("PhyloInf Native (:MH, 1t)",       NativeBackend(threaded = false)),
        ("PhyloInf Native (:MH, $(Threads.nthreads())t)", NativeBackend(threaded = true)),
        ("PhyloInf + BEAGLE (:MH, SSE 1t)", BeagleBackend(resource = :cpu, sse = true, threads = 1)),
        ("PhyloInf + BEAGLE (:MH, SSE 8t)", BeagleBackend(resource = :cpu, sse = true, threads = 8)),
        ("PhyloInf + BEAGLE (:MH, GPU OCL)", BeagleBackend(resource = :gpu, precision = :single)),
    ]
        m = @phylomodel begin
            alpha ~ Exponential(1.0); rate ~ LogNormal(log(0.02), 0.75); Ne ~ LogNormal(log(5.0), 0.75)
            Q := WAG(); rhas := DiscreteGamma(alpha, 4); clock := StrictClock(rate)
            tree ~ (ConstantCoalescentPrior(Ne) => deepcopy(init32))
            seq ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock, backend = bk); clamp!(seq, aln32)
        end
        sample_mcmc(m; n_iter = 30, burnin = 10, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
        t0 = time_ns()
        post = sample_mcmc(m; n_iter = 10_000, burnin = 2_500, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(42))
        wall = (time_ns() - t0) / 1e9
        @printf("%-36s | Wall=%6.2fs | %9.0f states/s\n", lbl, wall, 10_000 / wall)
    end
    println("="^102)
end

main()
