#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/bench_ml_and_scaling.jl
# 1. Head-to-head ML runtime & accuracy benchmark: PhyloInference.jl vs IQ-TREE 3.1.4
#    across 32-taxon DNA GTR+G4, 16-taxon AA LG+G4, 12-taxon Codon GY+FQ, and
#    16-taxon Mixed DNA(HKY)+AA(LG).
# 2. Pruning & O(N) gradient scaling benchmark from 16 to 256 taxa.
# ==============================================================================

using PhyloInference
using Distributions
using Random
using Statistics
using Printf

const TOOLS = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/tools"
const IQ    = joinpath(TOOLS, "iqtree-3.1.4-macOS-arm", "bin", "iqtree3")
const BDIR  = joinpath(@__DIR__, "bench_out")
mkpath(BDIR)

function make_random_unrooted(n::Int, rng::AbstractRNG; bl_mean::Float64 = 0.08)
    # Build random binary tree by iterative pairing
    nodes = ["t$i" for i in 1:n]
    while length(nodes) > 3
        i = rand(rng, 1:length(nodes))
        a = splice!(nodes, i)
        j = rand(rng, 1:length(nodes))
        b = splice!(nodes, j)
        ba = round(rand(rng, Exponential(bl_mean)) + 0.01; digits=5)
        bb = round(rand(rng, Exponential(bl_mean)) + 0.01; digits=5)
        push!(nodes, "($a:$ba,$b:$bb)")
    end
    b1 = round(rand(rng, Exponential(bl_mean)) + 0.01; digits=5)
    b2 = round(rand(rng, Exponential(bl_mean)) + 0.01; digits=5)
    b3 = round(rand(rng, Exponential(bl_mean)) + 0.01; digits=5)
    nwk = "($(nodes[1]):$b1,$(nodes[2]):$b2,$(nodes[3]):$b3);"
    return read_newick(nwk; rooted=false)
end

function make_balanced_timetree(n::Int, bl::Float64 = 0.04)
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

function parse_iq_ll(path::String)
    m = match(r"Log-likelihood of the tree:\s+([-0-9.]+)", read(path, String))
    return parse(Float64, m.captures[1])
end

function time_cmd(cmd::Cmd)
    t0 = time_ns()
    run(pipeline(cmd, stdout=devnull, stderr=devnull))
    return (time_ns() - t0) / 1e9
end

function main()
    println("="^96)
    println("PART 1: HEAD-TO-HEAD ML SPEED & ACCURACY BENCHMARK (PhyloInference.jl vs IQ-TREE 3.1.4, 1 thread)")
    println("="^96)

    # Warmup Julia JIT on a tiny dummy problem so warm-session timings exclude compilation
    let
        tr0 = read_newick("((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);"; rooted=false)
        a0 = simulate_alignment(tr0, GTR(ones(6), fill(0.25, 4)), 50; rate_model=DiscreteGamma(1.0, 4), rng=MersenneTwister(1))
        m0 = @phylomodel begin
            pi ~ Dirichlet(ones(4)); er ~ Dirichlet(ones(6)); alpha ~ Exponential(1.0)
            Q := GTR(er, pi); rhas := DiscreteGamma(alpha, 4)
            tree ~ (UniformTreePrior(branch_prior=nothing) => copy(tr0))
            seq ~ PhyloCTMC(tree, Q; rate_model=rhas); clamp!(seq, a0)
        end
        fit_ml(m0; max_rounds=1, max_lbfgs_iters=5)
        a0_aa = simulate_alignment(tr0, LG(), 30; rate_model=DiscreteGamma(1.0, 4), rng=MersenneTwister(2))
        m0_aa = @phylomodel begin
            alpha ~ Exponential(1.0); Q := LG(); rhas := DiscreteGamma(alpha, 4)
            tree ~ (UniformTreePrior(branch_prior=nothing) => copy(tr0))
            seq ~ PhyloCTMC(tree, Q; rate_model=rhas); clamp!(seq, a0_aa)
        end
        fit_ml(m0_aa; max_rounds=1, max_lbfgs_iters=5)
        a0_c = simulate_alignment(tr0, GY94(0.3, 2.5), 20; rng=MersenneTwister(3))
        m0_c = @phylomodel begin
            omega ~ LogNormal(0.0, 1.0); kappa ~ LogNormal(1.0, 1.0); Q := GY94(omega, kappa)
            tree ~ (UniformTreePrior(branch_prior=nothing) => copy(tr0))
            seq ~ PhyloCTMC(tree, Q); clamp!(seq, a0_c)
        end
        fit_ml(m0_c; max_rounds=1, max_lbfgs_iters=5)
    end

    @printf("%-34s | %9s | %9s | %11s | %11s | %4s\n",
            "Benchmark", "PI.jl (s)", "IQ3 (s)", "PI.jl logL", "IQ3 logL", "RF")
    println("-"^96)

    # 1. DNA GTR+G4 (32 taxa, 1000 bp)
    rng1 = MersenneTwister(9001)
    tr32 = make_random_unrooted(32, rng1; bl_mean=0.06)
    aln32 = simulate_alignment(tr32, GTR([1.0, 4.0, 0.8, 1.2, 3.5, 1.0], [0.3, 0.2, 0.22, 0.28]), 1000; rate_model=DiscreteGamma(0.8, 4), rng=rng1)
    fp1 = joinpath(BDIR, "ml_dna32.fasta")
    write_fasta(fp1, aln32)
    t_iq1 = time_cmd(`$IQ -s $fp1 -m GTR+FO+G4 -nt 1 -redo -pre $(joinpath(BDIR, "iq_dna32")) -quiet`)
    iq1_ll = parse_iq_ll(joinpath(BDIR, "iq_dna32.iqtree"))
    iq1_tr = read_newick(read(joinpath(BDIR, "iq_dna32.treefile"), String); rooted=false)

    t0 = time_ns()
    nj1 = neighbor_joining(aln32)
    m1 = @phylomodel begin
        pi ~ Dirichlet(ones(4)); er ~ Dirichlet(ones(6)); alpha ~ Exponential(1.0)
        Q := GTR(er, pi); rhas := DiscreteGamma(alpha, 4)
        tree ~ (UniformTreePrior(branch_prior=nothing) => nj1)
        seq ~ PhyloCTMC(tree, Q; rate_model=rhas); clamp!(seq, aln32)
    end
    f1 = fit_ml(m1; optimize_topology=true, max_rounds=6, max_lbfgs_iters=80)
    t_pi1 = (time_ns() - t0) / 1e9
    @printf("%-34s | %9.3f | %9.3f | %11.3f | %11.3f | %4d\n",
            "DNA GTR+FO+G4 (32t × 1000 bp)", t_pi1, t_iq1, f1.loglikelihood, iq1_ll, rf_distance(f1.trees[:tree], iq1_tr))

    # 2. AA LG+G4 (16 taxa, 400 aa)
    rng2 = MersenneTwister(9002)
    tr16 = make_random_unrooted(16, rng2; bl_mean=0.08)
    aln16_aa = simulate_alignment(tr16, LG(), 400; rate_model=DiscreteGamma(1.0, 4), rng=rng2)
    fp2 = joinpath(BDIR, "ml_aa16.fasta")
    write_fasta(fp2, aln16_aa)
    t_iq2 = time_cmd(`$IQ -s $fp2 -st AA -m LG+G4 -nt 1 -redo -pre $(joinpath(BDIR, "iq_aa16")) -quiet`)
    iq2_ll = parse_iq_ll(joinpath(BDIR, "iq_aa16.iqtree"))
    iq2_tr = read_newick(read(joinpath(BDIR, "iq_aa16.treefile"), String); rooted=false)

    t0 = time_ns()
    nj2 = neighbor_joining(aln16_aa)
    m2 = @phylomodel begin
        alpha ~ Exponential(1.0); Q := LG(); rhas := DiscreteGamma(alpha, 4)
        tree ~ (UniformTreePrior(branch_prior=nothing) => nj2)
        seq ~ PhyloCTMC(tree, Q; rate_model=rhas); clamp!(seq, aln16_aa)
    end
    f2 = fit_ml(m2; optimize_topology=true, max_rounds=6, max_lbfgs_iters=80)
    t_pi2 = (time_ns() - t0) / 1e9
    @printf("%-34s | %9.3f | %9.3f | %11.3f | %11.3f | %4d\n",
            "AA LG+G4 (16t × 400 aa)", t_pi2, t_iq2, f2.loglikelihood, iq2_ll, rf_distance(f2.trees[:tree], iq2_tr))

    # 3. Codon GY+FQ (12 taxa, 200 codons = 600 bp)
    rng3 = MersenneTwister(9003)
    tr12 = make_random_unrooted(12, rng3; bl_mean=0.10)
    aln12_c = simulate_alignment(tr12, GY94(0.25, 3.2), 200; rng=rng3)
    fp3 = joinpath(BDIR, "ml_cod12.fasta")
    write_fasta(fp3, aln12_c)
    t_iq3 = time_cmd(`$IQ -s $fp3 -st CODON1 -m GY+FQ -nt 1 -redo -pre $(joinpath(BDIR, "iq_cod12")) -quiet`)
    iq3_ll = parse_iq_ll(joinpath(BDIR, "iq_cod12.iqtree"))
    iq3_tr = read_newick(read(joinpath(BDIR, "iq_cod12.treefile"), String); rooted=false)

    t0 = time_ns()
    nj3 = neighbor_joining(aln12_c)
    m3 = @phylomodel begin
        omega ~ LogNormal(0.0, 1.0); kappa ~ LogNormal(1.0, 1.0); Q := GY94(omega, kappa)
        tree ~ (UniformTreePrior(branch_prior=nothing) => nj3)
        seq ~ PhyloCTMC(tree, Q); clamp!(seq, aln12_c)
    end
    f3 = fit_ml(m3; optimize_topology=true, max_rounds=6, max_lbfgs_iters=80)
    t_pi3 = (time_ns() - t0) / 1e9
    @printf("%-34s | %9.3f | %9.3f | %11.3f | %11.3f | %4d\n",
            "Codon GY+FQ (12t × 200 codons)", t_pi3, t_iq3, f3.loglikelihood, iq3_ll, rf_distance(f3.trees[:tree], iq3_tr))

    # 4. Mixed DNA(HKY) + AA(LG) (16 taxa, 600 bp + 300 aa)
    rng4 = MersenneTwister(9004)
    aln16_d = simulate_alignment(tr16, HKY85(3.5, [0.3, 0.2, 0.22, 0.28]), 600; rng=rng4)
    aln16_p = simulate_alignment(tr16, LG(), 300; rng=rng4)
    fp4d = joinpath(BDIR, "ml_mix16_d.fasta"); write_fasta(fp4d, aln16_d)
    fp4p = joinpath(BDIR, "ml_mix16_p.fasta"); write_fasta(fp4p, aln16_p)
    fp4n = joinpath(BDIR, "ml_mix16.nex")
    write(fp4n, "#nexus\nbegin sets;\n  charset d = $fp4d: 1-600;\n  charset p = $fp4p: 1-300;\n  charpartition m = HKY:d, LG:p;\nend;\n")
    t_iq4 = time_cmd(`$IQ -q $fp4n -nt 1 -redo -pre $(joinpath(BDIR, "iq_mix16")) -quiet`)
    iq4_ll = parse_iq_ll(joinpath(BDIR, "iq_mix16.iqtree"))
    iq4_tr = read_newick(read(joinpath(BDIR, "iq_mix16.treefile"), String); rooted=false)

    t0 = time_ns()
    nj4 = neighbor_joining(aln16_d)
    emp4 = empirical_frequencies(aln16_d; pseudocount=0.0)
    m4 = @phylomodel begin
        pi_d <- emp4; kappa ~ LogNormal(1.0, 1.0)
        Q_d := HKY85(kappa, pi_d); Q_p := LG()
        tree ~ (UniformTreePrior(branch_prior=nothing) => nj4)
        s_d ~ PhyloCTMC(tree, Q_d); s_p ~ PhyloCTMC(tree, Q_p)
        clamp!(s_d, aln16_d); clamp!(s_p, aln16_p)
    end
    f4 = fit_ml(m4; optimize_topology=true, max_rounds=6, max_lbfgs_iters=80)
    t_pi4 = (time_ns() - t0) / 1e9
    @printf("%-34s | %9.3f | %9.3f | %11.3f | %11.3f | %4d\n",
            "Mixed DNA+AA (16t × 600bp+300aa)", t_pi4, t_iq4, f4.loglikelihood, iq4_ll, rf_distance(f4.trees[:tree], iq4_tr))

    # ==========================================================================
    # PART 2: PRUNING & O(N) ANALYTICAL GRADIENT SCALING (16 -> 256 TAXA)
    # ==========================================================================
    println("\n" * "="^96)
    println("PART 2: PhyloInference.jl SCALING (DNA GTR+G4, 1000 sites, 1 thread)")
    println("="^96)
    @printf("%-8s | %10s | %11s | %12s | %10s | %11s | %12s\n",
            "Taxa (N)", "Patterns", "Full (ms)", "Dirty (ms)", "Speedup", "O(N) Grad", "Grad/Full")
    println("-"^96)

    sub = GTR([1.0, 3.5, 0.8, 1.1, 4.0, 1.0], [0.3, 0.2, 0.22, 0.28])
    rhas = DiscreteGamma(0.7, 4)
    clk = StrictClock(1.0)
    for N in (16, 32, 64, 128, 256)
        tt = make_balanced_timetree(N, 0.04)
        aln = simulate_alignment(tt, sub, 1000; rate_model=rhas, clock=clk, rng=MersenneTwister(N))
        cache = TreeLikelihoodCache(aln, tt, sub, rhas)
        gh = zeros(ntotal_nodes(tt))
        u_leaf_parent = tt.parent[1]

        # Warmup
        tree_loglikelihood!(cache, tt, sub, rhas, clk; force_full=true)
        mark_dirty_to_root!(tt, u_leaf_parent)
        tree_loglikelihood!(cache, tt, sub, rhas, clk; force_full=false)
        loglikelihood_and_height_gradient!(gh, cache, tt, sub, rhas, clk)

        nrep = N <= 64 ? 20 : 10
        t_full = median([let t0 = time_ns(); tree_loglikelihood!(cache, tt, sub, rhas, clk; force_full=true); (time_ns()-t0)/1e6 end for _ in 1:nrep])
        t_dirty = median([let t0 = time_ns(); mark_dirty_to_root!(tt, u_leaf_parent); tree_loglikelihood!(cache, tt, sub, rhas, clk; force_full=false); (time_ns()-t0)/1e6 end for _ in 1:(2*nrep)])
        t_grad = median([let t0 = time_ns(); loglikelihood_and_height_gradient!(gh, cache, tt, sub, rhas, clk); (time_ns()-t0)/1e6 end for _ in 1:nrep])
        @printf("%-8d | %10d | %11.3f | %12.3f | %9.2fx | %8.3f ms | %11.2fx\n",
                N, npatterns(aln), t_full, t_dirty, t_full / t_dirty, t_grad, t_grad / t_full)
    end
    println("="^96)
end

main()
