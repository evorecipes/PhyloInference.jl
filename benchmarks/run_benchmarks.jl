#!/usr/bin/env julia
# ==============================================================================
# benchmarks/run_benchmarks.jl
# Reproducible CPU throughput and allocation benchmarks for PhyloInference.jl:
# - 4-state DNA (GTR+G4) full pruning, incremental dirty-node MCMC update,
#   and linear-time O(N) analytical gradient
# - 20-state AA (LG+G4) pruning and O(N) gradient
# - 61-state Codon (GY94) pruning and O(N) gradient
# ==============================================================================

using PhyloInference
using Random
using Printf
using Statistics

function make_balanced_timetree(n::Int, bl::Float64 = 0.05)
    names = ["t$i" for i in 1:n]
    while length(names) > 1
        nxt = String[]
        for i in 1:2:length(names)
            push!(nxt, "($(names[i]):$bl,$(names[i+1]):$bl)")
        end
        names = nxt
    end
    return read_newick(names[1] * ";"; rooted=true)
end

function bench(f::Function; n_runs::Int = 20)
    # Warmup JIT
    f()
    times = Vector{Float64}(undef, n_runs)
    allocs = @allocated f()
    for i in 1:n_runs
        t0 = time_ns()
        f()
        times[i] = (time_ns() - t0) / 1e6 # ms
    end
    return (median_ms = median(times), min_ms = minimum(times), alloc_bytes = allocs)
end

function main()
    rng = MersenneTwister(42)
    println("="^74)
    println("PhyloInference.jl CPU Performance & Allocation Benchmarks")
    println("Julia $(VERSION), Threads=$(Threads.nthreads())")
    println("="^74)

    # 1. DNA GTR+G4 on 64 taxa, 1000 sites
    tt64 = make_balanced_timetree(64, 0.05)
    sub_dna = GTR([1.0, 3.5, 0.8, 1.1, 4.0, 1.0], [0.3, 0.2, 0.22, 0.28])
    rhas_g4 = DiscreteGamma(0.7, 4)
    clk = StrictClock(1.0)
    aln_dna = simulate_alignment(tt64, sub_dna, 1000; rate_model=rhas_g4, clock=clk, rng=rng)
    cache_dna = TreeLikelihoodCache(aln_dna, tt64, sub_dna, rhas_g4)
    grad_h = zeros(ntotal_nodes(tt64))

    b_dna_full = bench(() -> tree_loglikelihood!(cache_dna, tt64, sub_dna, rhas_g4, clk; force_full=true); n_runs=25)
    node_u = tt64.parent[1]
    b_dna_inc = bench(() -> begin
        mark_dirty_to_root!(tt64, node_u)
        tree_loglikelihood!(cache_dna, tt64, sub_dna, rhas_g4, clk; force_full=false)
    end; n_runs=50)
    b_dna_grad = bench(() -> loglikelihood_and_height_gradient!(grad_h, cache_dna, tt64, sub_dna, rhas_g4, clk); n_runs=20)

    @printf("%-42s | %8.3f ms | %10d bytes\n", "DNA GTR+G4 (64 taxa, 1000 sites) full", b_dna_full.median_ms, b_dna_full.alloc_bytes)
    @printf("%-42s | %8.3f ms | %10d bytes\n", "DNA GTR+G4 (64 taxa, 1000 sites) dirty", b_dna_inc.median_ms, b_dna_inc.alloc_bytes)
    @printf("%-42s | %8.3f ms | %10d bytes\n", "DNA GTR+G4 (64 taxa, 1000 sites) O(N) grad", b_dna_grad.median_ms, b_dna_grad.alloc_bytes)
    @printf("  -> Incremental dirty speedup over full: %.2fx\n", b_dna_full.median_ms / b_dna_inc.median_ms)

    # 2. Amino Acid LG+G4 on 32 taxa, 400 sites
    tt32 = make_balanced_timetree(32, 0.08)
    sub_aa = LG()
    aln_aa = simulate_alignment(tt32, sub_aa, 400; rate_model=rhas_g4, clock=clk, rng=rng)
    cache_aa = TreeLikelihoodCache(aln_aa, tt32, sub_aa, rhas_g4)
    grad_aa = zeros(ntotal_nodes(tt32))

    b_aa_full = bench(() -> tree_loglikelihood!(cache_aa, tt32, sub_aa, rhas_g4, clk; force_full=true); n_runs=15)
    b_aa_grad = bench(() -> loglikelihood_and_height_gradient!(grad_aa, cache_aa, tt32, sub_aa, rhas_g4, clk); n_runs=15)
    @printf("%-42s | %8.3f ms | %10d bytes\n", "AA LG+G4 (32 taxa, 400 sites) full", b_aa_full.median_ms, b_aa_full.alloc_bytes)
    @printf("%-42s | %8.3f ms | %10d bytes\n", "AA LG+G4 (32 taxa, 400 sites) O(N) grad", b_aa_grad.median_ms, b_aa_grad.alloc_bytes)

    # 3. Codon GY94 on 16 taxa, 200 codon sites (600 nt)
    tt16 = make_balanced_timetree(16, 0.1)
    sub_cod = GY94(0.3, 2.5)
    aln_cod = simulate_alignment(tt16, sub_cod, 200; clock=clk, rng=rng)
    cache_cod = TreeLikelihoodCache(aln_cod, tt16, sub_cod, UniformRates())
    grad_cod = zeros(ntotal_nodes(tt16))

    b_cod_full = bench(() -> tree_loglikelihood!(cache_cod, tt16, sub_cod, UniformRates(), clk; force_full=true); n_runs=10)
    b_cod_grad = bench(() -> loglikelihood_and_height_gradient!(grad_cod, cache_cod, tt16, sub_cod, UniformRates(), clk); n_runs=10)
    @printf("%-42s | %8.3f ms | %10d bytes\n", "Codon GY94 (16 taxa, 200 codons) full", b_cod_full.median_ms, b_cod_full.alloc_bytes)
    @printf("%-42s | %8.3f ms | %10d bytes\n", "Codon GY94 (16 taxa, 200 codons) O(N) grad", b_cod_grad.median_ms, b_cod_grad.alloc_bytes)
    println("="^74)
end

main()
