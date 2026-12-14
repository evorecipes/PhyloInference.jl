#!/usr/bin/env julia
# ==============================================================================
# benchmarks/revbayes_mirror/bench_beast_guard.jl
#
# Mandatory BEAST-parity performance regression guard across PhyloInference.jl's
# core hot paths (Native FP64, ExactRepeat, Float32, DNA/AA/Codon, UCLN, Skygrid,
# Unrooted MCMC). Run before and after every engine optimization to guarantee
# >= 1.00x throughput (zero regression vs BEAST X / BEAST 2).
# ==============================================================================

using PhyloInference
using Distributions
using Random
using Statistics
using Printf

function bench_fn(f::Function; warmup::Int = 3, reps::Int = 15)
    for _ in 1:warmup
        f()
    end
    times = Vector{Float64}(undef, reps)
    allocs = Vector{Int}(undef, reps)
    for r in 1:reps
        t0 = time_ns()
        a = @allocated f()
        times[r] = (time_ns() - t0) / 1e6 # ms
        allocs[r] = a
    end
    return (median_ms = median(times), min_ms = minimum(times), alloc_bytes = Int(median(allocs)))
end

function run_guard()
    println("=" ^ 78)
    println("PhyloInference.jl BEAST-Parity Performance Guard (threads = $(Threads.nthreads()))")
    println("=" ^ 78)

    # 1. Synthetic 100-taxon DNA HKY+G4 (10000 bp) — Native & ExactRepeat pruning + MCMC
    rng = MersenneTwister(2026)
    n100 = 100
    labels100 = ["T$i" for i in 1:n100]
    dates100 = sort(rand(rng, n100) .* 2.0)
    # Build coalescent-like ultrametric/heterochronous tree via UPGMA on random distances
    tr_init = upgma(rand(rng, n100, n100) |> M -> (M + M') ./ 2 |> M -> (for i in 1:n100; M[i,i]=0.0; end; M), labels100)
    # Shift tip heights cleanly in place
    tr100 = deepcopy(tr_init)
    for u in 1:n100
        tr100.node_heights[u] = dates100[u]
        tr100.tip_dates[u] = tr100.max_tip_date - dates100[u]
    end
    for u in postorder_internal_nodes(tr100)
        c1, c2 = tr100.children[u]
        tr100.node_heights[u] = max(tr100.node_heights[u], max(tr100.node_heights[c1], tr100.node_heights[c2]) + 0.05)
    end
    sync_branch_lengths!(tr100)

    sub_hky = HKY85(4.0, [0.30, 0.20, 0.20, 0.30])
    rhas4 = DiscreteGamma(0.5, 4)
    clk = StrictClock(0.002)
    aln100 = simulate_alignment(tr100, sub_hky, 10_000; rate_model = rhas4, clock = clk, rng = MersenneTwister(101))

    c_nat = make_likelihood_cache(NativeBackend(), aln100, tr100, sub_hky, rhas4)
    c_rep = make_likelihood_cache(ExactRepeatBackend(), aln100, tr100, sub_hky, rhas4)

    r_nat = bench_fn() do
        mark_all_dirty!(tr100)
        tree_loglikelihood!(c_nat, tr100, sub_hky, rhas4, clk)
    end
    r_rep = bench_fn() do
        mark_all_dirty!(tr100)
        tree_loglikelihood!(c_rep, tr100, sub_hky, rhas4, clk)
    end
    @printf("1a. DNA4 100t x 10kb (%d pat) Native full:      %7.3f ms (alloc: %d B)\n",
            npatterns(aln100), r_nat.median_ms, r_nat.alloc_bytes)
    @printf("1b. DNA4 100t x 10kb (%d pat) ExactRepeat full: %7.3f ms (alloc: %d B)\n",
            npatterns(aln100), r_rep.median_ms, r_rep.alloc_bytes)

    # 2. DNA4 100t local MCMC throughput (5000 steps)
    dag100 = @phylomodel begin
        kappa ~ LogNormal(1.0, 0.5) => 4.0
        alpha ~ Exponential(1.0) => 0.5
        rate  ~ Exponential(0.01) => 0.002
        theta ~ LogNormal(0.0, 1.0) => 1.0
        tree  ~ ConstantCoalescentPrior(theta) => deepcopy(tr100)
        seq   ~ PhyloCTMC(tree, HKY85(kappa, [0.3, 0.2, 0.2, 0.3]); rate_model = DiscreteGamma(alpha, 4), clock = StrictClock(rate))
        clamp!(seq, aln100)
    end
    evaluate!(dag100)
    ops100 = default_operators(dag100; continuous_sampler = :MH)
    # warmup
    sample_mcmc(dag100; operators = ops100, n_iter = 200, burnin = 0, thin = 200, rng = MersenneTwister(1))
    t0 = time_ns()
    sample_mcmc(dag100; operators = ops100, n_iter = 5000, burnin = 0, thin = 50, rng = MersenneTwister(2))
    el_100 = (time_ns() - t0) / 1e9
    @printf("2.  DNA4 100t HKY+G4+Coal MCMC (5000 st):       %7.3f s  (%8.1f st/s)\n", el_100, 5000 / el_100)

    # 3. AA 64t x 1000 sites LG+G4 (FP64 & FP32) + MCMC
    n64 = 64
    labels64 = ["A$i" for i in 1:n64]
    tr64 = upgma(rand(MersenneTwister(33), n64, n64) |> M -> (M + M') ./ 2 |> M -> (for i in 1:n64; M[i,i]=0.0; end; M), labels64)
    sub_aa = LG()
    aln_aa = simulate_alignment(tr64, sub_aa, 1000; rate_model = DiscreteGamma(0.7, 4), clock = StrictClock(0.2), rng = MersenneTwister(34))
    c_aa64 = make_likelihood_cache(NativeBackend(), aln_aa, tr64, sub_aa, DiscreteGamma(0.7, 4))
    c_aa32 = make_likelihood_cache(Float32Backend(), aln_aa, tr64, sub_aa, DiscreteGamma(0.7, 4))
    r_aa64 = bench_fn(; reps = 10) do
        mark_all_dirty!(tr64)
        tree_loglikelihood!(c_aa64, tr64, sub_aa, DiscreteGamma(0.7, 4), StrictClock(0.2))
    end
    r_aa32 = bench_fn(; reps = 10) do
        mark_all_dirty!(tr64)
        tree_loglikelihood!(c_aa32, tr64, sub_aa, DiscreteGamma(0.7, 4), StrictClock(0.2))
    end
    @printf("3a. AA20 64t x 1000 (%d pat) FP64 full:         %7.3f ms (alloc: %d B)\n",
            npatterns(aln_aa), r_aa64.median_ms, r_aa64.alloc_bytes)
    @printf("3b. AA20 64t x 1000 (%d pat) FP32 full:         %7.3f ms (alloc: %d B)\n",
            npatterns(aln_aa), r_aa32.median_ms, r_aa32.alloc_bytes)

    # AA 64t MCMC (1000 steps — tests P_bufs double-buffering impact!)
    dag_aa = @phylomodel begin
        alpha ~ Exponential(1.0) => 0.7
        rate  ~ Exponential(1.0) => 0.2
        theta ~ LogNormal(0.0, 1.0) => 1.0
        tree  ~ ConstantCoalescentPrior(theta) => deepcopy(tr64)
        seq   ~ PhyloCTMC(tree, LG(); rate_model = DiscreteGamma(alpha, 4), clock = StrictClock(rate))
        clamp!(seq, aln_aa)
    end
    evaluate!(dag_aa)
    ops_aa = default_operators(dag_aa; continuous_sampler = :MH)
    sample_mcmc(dag_aa; operators = ops_aa, n_iter = 100, burnin = 0, thin = 100, rng = MersenneTwister(11))
    t0 = time_ns()
    sample_mcmc(dag_aa; operators = ops_aa, n_iter = 1000, burnin = 0, thin = 20, rng = MersenneTwister(12))
    el_aa = (time_ns() - t0) / 1e9
    @printf("3c. AA20 64t LG+G4 MCMC (1000 st):              %7.3f s  (%8.1f st/s)\n", el_aa, 1000 / el_aa)

    # 4. Codon 32t x 400 codons GY94 (FP64 & FP32) + MCMC
    n32 = 32
    labels32 = ["C$i" for i in 1:n32]
    tr32 = upgma(rand(MersenneTwister(44), n32, n32) |> M -> (M + M') ./ 2 |> M -> (for i in 1:n32; M[i,i]=0.0; end; M), labels32)
    sub_cod = GY94(2.5, 0.3)
    aln_cod = simulate_alignment(tr32, sub_cod, 400; rate_model = UniformRates(), clock = StrictClock(0.3), rng = MersenneTwister(45))
    c_cod64 = make_likelihood_cache(NativeBackend(), aln_cod, tr32, sub_cod, UniformRates())
    c_cod32 = make_likelihood_cache(Float32Backend(), aln_cod, tr32, sub_cod, UniformRates())
    r_cod64 = bench_fn(; reps = 10) do
        mark_all_dirty!(tr32)
        tree_loglikelihood!(c_cod64, tr32, sub_cod, UniformRates(), StrictClock(0.3))
    end
    r_cod32 = bench_fn(; reps = 10) do
        mark_all_dirty!(tr32)
        tree_loglikelihood!(c_cod32, tr32, sub_cod, UniformRates(), StrictClock(0.3))
    end
    @printf("4a. Codon61 32t x 400 (%d pat) FP64 full:       %7.3f ms (alloc: %d B)\n",
            npatterns(aln_cod), r_cod64.median_ms, r_cod64.alloc_bytes)
    @printf("4b. Codon61 32t x 400 (%d pat) FP32 full:       %7.3f ms (alloc: %d B)\n",
            npatterns(aln_cod), r_cod32.median_ms, r_cod32.alloc_bytes)

    dag_cod = @phylomodel begin
        kappa ~ LogNormal(0.5, 0.5) => 2.5
        omega ~ LogNormal(-1.0, 0.5) => 0.3
        rate  ~ Exponential(1.0) => 0.3
        theta ~ LogNormal(0.0, 1.0) => 1.0
        tree  ~ ConstantCoalescentPrior(theta) => deepcopy(tr32)
        seq   ~ PhyloCTMC(tree, GY94(kappa, omega); rate_model = UniformRates(), clock = StrictClock(rate))
        clamp!(seq, aln_cod)
    end
    evaluate!(dag_cod)
    ops_cod = default_operators(dag_cod; continuous_sampler = :MH)
    sample_mcmc(dag_cod; operators = ops_cod, n_iter = 100, burnin = 0, thin = 100, rng = MersenneTwister(21))
    t0 = time_ns()
    sample_mcmc(dag_cod; operators = ops_cod, n_iter = 1000, burnin = 0, thin = 20, rng = MersenneTwister(22))
    el_cod = (time_ns() - t0) / 1e9
    @printf("4c. Codon61 32t GY94 MCMC (1000 st):            %7.3f s  (%8.1f st/s)\n", el_cod, 1000 / el_cod)

    # 5. Deep 300-taxon tree scaling path (tests underflow rescaling!)
    n300 = 300
    labels300 = ["D$i" for i in 1:n300]
    tr300 = upgma(rand(MersenneTwister(55), n300, n300) |> M -> (M + M') ./ 2 |> M -> (for i in 1:n300; M[i,i]=0.0; end; M), labels300)
    aln300 = simulate_alignment(tr300, sub_hky, 1500; rate_model = rhas4, clock = StrictClock(0.3), rng = MersenneTwister(56))
    c300 = make_likelihood_cache(NativeBackend(), aln300, tr300, sub_hky, rhas4)
    r_300 = bench_fn(; reps = 10) do
        mark_all_dirty!(tr300)
        tree_loglikelihood!(c300, tr300, sub_hky, rhas4, StrictClock(0.3))
    end
    ll300 = tree_loglikelihood!(c300, tr300, sub_hky, rhas4, StrictClock(0.3))
    @printf("5.  Deep DNA4 300t x 1500 (%d pat, scaled):     %7.3f ms (alloc: %d B, ll=%.4f)\n",
            npatterns(aln300), r_300.median_ms, r_300.alloc_bytes, ll300)

    # 6. RevBayes bench-unrooted.Rev mirror (primates_and_galeopterus_cytb.nex, 23t x 1141bp, JC69, 100k steps)
    prim_path = joinpath(@__DIR__, "..", "..", "lab", "code", "revbayes", "tests", "data", "primates_and_galeopterus_cytb.nex")
    if isfile(prim_path)
        aln_prim = read_nexus_alignment(prim_path; alphabet = DNAAlphabet())
        tr_prim = neighbor_joining(aln_prim)
        dag_prim = @phylomodel begin
            tree ~ UniformTreePrior(Exponential(1.0)) => deepcopy(tr_prim)
            seq  ~ PhyloCTMC(tree, JC69(); rate_model = UniformRates(), clock = NoClock())
            clamp!(seq, aln_prim)
        end
        evaluate!(dag_prim)
        ops_prim = [
            UnrootedNNIOperator(:tree; weight = 1.0),
            UnrootedLorentzFitchSPROperator(:tree, aln_prim, dag_prim[:tree]; weight = 3.0),
            BranchLengthScaleOperator(:tree; weight = 4.3),
        ]
        sample_mcmc(dag_prim; operators = ops_prim, n_iter = 1000, burnin = 0, thin = 1000, rng = MersenneTwister(12345))
        t0 = time_ns()
        sample_mcmc(dag_prim; operators = ops_prim, n_iter = 100_000, burnin = 0, thin = 100, rng = MersenneTwister(12345))
        el_prim = (time_ns() - t0) / 1e9
        @printf("6.  RevBayes bench-unrooted (23t JC69 100k st): %7.3f s  (%8.1f st/s)\n", el_prim, 100_000 / el_prim)
    end
    println("=" ^ 78)
end

run_guard()
