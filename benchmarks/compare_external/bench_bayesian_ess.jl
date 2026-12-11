#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/bench_bayesian_ess.jl
# Apples-to-apples Bayesian Sampling Efficiency Benchmark (Wall-Clock Time,
# Min ESS, Median ESS, Min ESS/sec, Median ESS/sec via MCMCDiagnosticTools.ess)
# comparing:
#   - Benchmark A (Unrooted DNA GTR+G4):
#       PhyloInference.jl (:NUTS), PhyloInference.jl (:MH), MrBayes 3.2.10, RevBayes 1.4.2
#   - Benchmark B (Heterochronous Dated HKY85 + StrictClock + ConstantCoalescent):
#       PhyloInference.jl (:NUTS), PhyloInference.jl (:MH), BEAST 2.6.7 (-java), RevBayes 1.4.2
# ==============================================================================

using PhyloInference
using Distributions
using MCMCDiagnosticTools
using Random
using Statistics
using Printf

const TOOLS = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/tools"
const BASE  = @__DIR__
const DATA  = joinpath(BASE, "data")
const JAVA_HOME = joinpath(TOOLS, "jdk-21.0.13.1+2", "Contents", "Home")

function read_tsv_log(path::String; burnin_frac::Float64 = 0.25)
    lines = readlines(path)
    data_lines = [strip(l) for l in lines if !isempty(strip(l)) && !startswith(strip(l), "#") && !startswith(strip(l), "[")]
    headers = String.(split(data_lines[1], '\t'))
    rows = data_lines[2:end]
    start_idx = max(1, floor(Int, burnin_frac * length(rows)) + 1)
    kept = rows[start_idx:end]
    cols = Dict{String, Vector{Float64}}(h => Float64[] for h in headers)
    for r in kept
        parts = split(r, '\t')
        length(parts) == length(headers) || continue
        for (h, v) in zip(headers, parts)
            fv = tryparse(Float64, v)
            push!(cols[h], fv === nothing ? NaN : fv)
        end
    end
    return cols
end

function calc_ess_summary(param_vecs::Vector{Vector{Float64}}, wall_s::Float64)
    esses = Float64[]
    for v in param_vecs
        if length(v) >= 20 && std(v) > 0.0
            e = Float64(MCMCDiagnosticTools.ess(reshape(v, :, 1)))
            push!(esses, isfinite(e) ? max(e, 0.0) : 0.0)
        else
            push!(esses, 0.0)
        end
    end
    min_e = minimum(esses)
    med_e = median(esses)
    return (
        nsamp = length(param_vecs[1]),
        wall_s = wall_s,
        min_ess = min_e,
        med_ess = med_e,
        min_ess_s = min_e / wall_s,
        med_ess_s = med_e / wall_s,
        all_ess = esses
    )
end

function time_cmd(cmd::Cmd)
    t0 = time_ns()
    run(pipeline(cmd, stdout=devnull, stderr=devnull))
    return (time_ns() - t0) / 1e9
end

function main()
    # Warmup JIT for PhyloInference NUTS and MH
    let
        tr0 = read_newick("((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);"; rooted=false)
        a0 = simulate_alignment(tr0, GTR(ones(6), fill(0.25, 4)), 40; rate_model=DiscreteGamma(1.0, 4), rng=MersenneTwister(1))
        m0 = @phylomodel begin
            pi ~ Dirichlet(ones(4)); er ~ Dirichlet(ones(6)); alpha ~ Exponential(1.0)
            Q := GTR(er, pi); rhas := DiscreteGamma(alpha, 4)
            tree ~ (UniformTreePrior(branch_prior=Exponential(0.1)) => copy(tr0))
            seq ~ PhyloCTMC(tree, Q; rate_model=rhas); clamp!(seq, a0)
        end
        sample_mcmc(m0; n_iter=15, burnin=5, thin=1, continuous_sampler=:NUTS, nuts_max_depth=3, rng=MersenneTwister(1))
        sample_mcmc(m0; n_iter=15, burnin=5, thin=1, continuous_sampler=:NUTS_TREE, nuts_max_depth=3, rng=MersenneTwister(1))
        sample_mcmc(m0; n_iter=30, burnin=5, thin=1, continuous_sampler=:MH, rng=MersenneTwister(1))

        tt0 = read_newick("((a:0.5,b:0.5):0.5,(c:0.5,d:0.5):0.5);"; rooted=true)
        ad0 = simulate_alignment(tt0, HKY85(2.0, fill(0.25, 4)), 40; clock=StrictClock(0.1), rng=MersenneTwister(2))
        md0 = @phylomodel begin
            pi <- fill(0.25, 4); kappa ~ LogNormal(1.0, 0.75); rate ~ LogNormal(-2.0, 0.75); Ne ~ LogNormal(0.0, 0.75)
            Q := HKY85(kappa, pi); clock := StrictClock(rate)
            tree ~ (ConstantCoalescentPrior(Ne) => copy(tt0))
            seq ~ PhyloCTMC(tree, Q; clock=clock); clamp!(seq, ad0)
        end
        sample_mcmc(md0; n_iter=15, burnin=5, thin=1, continuous_sampler=:NUTS, nuts_max_depth=3, rng=MersenneTwister(2))
        sample_mcmc(md0; n_iter=15, burnin=5, thin=1, continuous_sampler=:NUTS_TREE, nuts_max_depth=3, rng=MersenneTwister(2))
        sample_mcmc(md0; n_iter=30, burnin=5, thin=1, continuous_sampler=:MH, rng=MersenneTwister(2))
    end

    # ==========================================================================
    # BAYES BENCHMARK A: Unrooted DNA GTR+G4 (8 taxa, 1200 bp)
    # Parameters evaluated: TL, alpha, pi[1..4], er[1..6] (12 parameters)
    # ==========================================================================
    println("="^96)
    println("BAYESIAN EFFICIENCY BENCHMARK A: Unrooted DNA GTR+G4 (8 taxa, 1200 bp, 12 continuous params)")
    println("="^96)

    aln_dna = read_fasta(joinpath(DATA, "dna_gtr_g4.fasta"), DNAAlphabet())
    nj_dna  = neighbor_joining(aln_dna)
    model_a = @phylomodel begin
        pi    ~ Dirichlet(ones(4))
        er    ~ Dirichlet(ones(6))
        alpha ~ Exponential(1.0)
        Q     := GTR(er, pi)
        rhas  := DiscreteGamma(alpha, 4)
        tree  ~ (UniformTreePrior(branch_prior=Exponential(0.1)) => nj_dna)
        seq   ~ PhyloCTMC(tree, Q; rate_model=rhas)
        clamp!(seq, aln_dna)
    end
    fit_a = fit_map(model_a; optimize_topology=true, max_rounds=4, max_lbfgs_iters=50)

    # A1. PhyloInference.jl (:NUTS)
    t0 = time_ns()
    post_a_nuts = sample_mcmc(fit_a.dag; n_iter=1000, burnin=250, thin=1, continuous_sampler=:NUTS, nuts_max_depth=4, rng=MersenneTwister(42))
    t_a_nuts = (time_ns() - t0) / 1e9
    vecs_a_nuts = Vector{Float64}[
        [tree_length(tr) for tr in post_a_nuts.trees[:tree]],
        Float64.(post_a_nuts.params[:alpha]),
        [Float64(v[1]) for v in post_a_nuts.params[:pi]],
        [Float64(v[2]) for v in post_a_nuts.params[:pi]],
        [Float64(v[3]) for v in post_a_nuts.params[:pi]],
        [Float64(v[4]) for v in post_a_nuts.params[:pi]],
        [Float64(v[1]) for v in post_a_nuts.params[:er]],
        [Float64(v[2]) for v in post_a_nuts.params[:er]],
        [Float64(v[3]) for v in post_a_nuts.params[:er]],
        [Float64(v[4]) for v in post_a_nuts.params[:er]],
        [Float64(v[5]) for v in post_a_nuts.params[:er]],
        [Float64(v[6]) for v in post_a_nuts.params[:er]],
    ]
    s_a_nuts = calc_ess_summary(vecs_a_nuts, t_a_nuts)

    # A1b. PhyloInference.jl (:NUTS_TREE: NUTS on branch lengths + auto-tuned MH on Q/RHAS)
    t0 = time_ns()
    post_a_nt = sample_mcmc(fit_a.dag; n_iter=5000, burnin=1000, thin=4, continuous_sampler=:NUTS_TREE, nuts_max_depth=4, rng=MersenneTwister(42))
    t_a_nt = (time_ns() - t0) / 1e9
    vecs_a_nt = Vector{Float64}[
        [tree_length(tr) for tr in post_a_nt.trees[:tree]],
        Float64.(post_a_nt.params[:alpha]),
        [Float64(v[1]) for v in post_a_nt.params[:pi]],
        [Float64(v[2]) for v in post_a_nt.params[:pi]],
        [Float64(v[3]) for v in post_a_nt.params[:pi]],
        [Float64(v[4]) for v in post_a_nt.params[:pi]],
        [Float64(v[1]) for v in post_a_nt.params[:er]],
        [Float64(v[2]) for v in post_a_nt.params[:er]],
        [Float64(v[3]) for v in post_a_nt.params[:er]],
        [Float64(v[4]) for v in post_a_nt.params[:er]],
        [Float64(v[5]) for v in post_a_nt.params[:er]],
        [Float64(v[6]) for v in post_a_nt.params[:er]],
    ]
    s_a_nt = calc_ess_summary(vecs_a_nt, t_a_nt)

    # A2. PhyloInference.jl (:MH)
    t0 = time_ns()
    post_a_mh = sample_mcmc(fit_a.dag; n_iter=25_000, burnin=5_000, thin=20, continuous_sampler=:MH, rng=MersenneTwister(42))
    t_a_mh = (time_ns() - t0) / 1e9
    vecs_a_mh = Vector{Float64}[
        [tree_length(tr) for tr in post_a_mh.trees[:tree]],
        Float64.(post_a_mh.params[:alpha]),
        [Float64(v[1]) for v in post_a_mh.params[:pi]],
        [Float64(v[2]) for v in post_a_mh.params[:pi]],
        [Float64(v[3]) for v in post_a_mh.params[:pi]],
        [Float64(v[4]) for v in post_a_mh.params[:pi]],
        [Float64(v[1]) for v in post_a_mh.params[:er]],
        [Float64(v[2]) for v in post_a_mh.params[:er]],
        [Float64(v[3]) for v in post_a_mh.params[:er]],
        [Float64(v[4]) for v in post_a_mh.params[:er]],
        [Float64(v[5]) for v in post_a_mh.params[:er]],
        [Float64(v[6]) for v in post_a_mh.params[:er]],
    ]
    s_a_mh = calc_ess_summary(vecs_a_mh, t_a_mh)

    # A3. MrBayes 3.2.10 (fresh timed run)
    t_a_mb = time_cmd(`$(joinpath(TOOLS, "mb")) $(joinpath(BASE, "out_mrbayes", "run_mb.nex"))`)
    mb1 = read_tsv_log(joinpath(BASE, "out_mrbayes", "gtr_g4.run1.p"))
    vecs_a_mb = Vector{Float64}[
        mb1["TL"], mb1["alpha"],
        mb1["pi(A)"], mb1["pi(C)"], mb1["pi(G)"], mb1["pi(T)"],
        mb1["r(A<->C)"], mb1["r(A<->G)"], mb1["r(A<->T)"], mb1["r(C<->G)"], mb1["r(C<->T)"], mb1["r(G<->T)"]
    ]
    # Note: MrBayes runs 2 independent runs × 4 MC3 chains (= 8 chains); divide wall time by 2 for single-run ESS/s fairness? No, report exact wall time of 2 runs & sum ESS of both runs!
    mb2 = read_tsv_log(joinpath(BASE, "out_mrbayes", "gtr_g4.run2.p"))
    mb_esses = [Float64(MCMCDiagnosticTools.ess(hcat(mb1[k], mb2[k]))) for k in ("TL","alpha","pi(A)","pi(C)","pi(G)","pi(T)","r(A<->C)","r(A<->G)","r(A<->T)","r(C<->G)","r(C<->T)","r(G<->T)")]
    s_a_mb = (nsamp=length(mb1["TL"])*2, wall_s=t_a_mb, min_ess=minimum(mb_esses), med_ess=median(mb_esses), min_ess_s=minimum(mb_esses)/t_a_mb, med_ess_s=median(mb_esses)/t_a_mb)

    # A4. RevBayes 1.4.2 (fresh timed run)
    t_a_rb = time_cmd(`$(joinpath(TOOLS, "revbayes-v1.4.2", "bin", "rb")) $(joinpath(BASE, "out_revbayes", "run_gtr_g4.Rev"))`)
    rb_a = read_tsv_log(joinpath(BASE, "out_revbayes", "gtr_g4.log"); burnin_frac=0.0) # RevBayes already ran separate burnin(2000)!
    vecs_a_rb = Vector{Float64}[
        rb_a["TL"], rb_a["alpha"],
        rb_a["pi[1]"], rb_a["pi[2]"], rb_a["pi[3]"], rb_a["pi[4]"],
        rb_a["er[1]"], rb_a["er[2]"], rb_a["er[3]"], rb_a["er[4]"], rb_a["er[5]"], rb_a["er[6]"]
    ]
    s_a_rb = calc_ess_summary(vecs_a_rb, t_a_rb)

    @printf("%-26s | %8s | %7s | %8s | %8s | %10s | %10s\n",
            "Engine", "Wall (s)", "Samples", "Min ESS", "Med ESS", "Min ESS/s", "Med ESS/s")
    println("-"^96)
    for (lbl, s) in (
        ("PhyloInference (:NUTS)",     s_a_nuts),
        ("PhyloInference (:NUTS_TREE)", s_a_nt),
        ("PhyloInference (:MH)",       s_a_mh),
        ("MrBayes 3.2.10 (2×4 MC3)",   s_a_mb),
        ("RevBayes 1.4.2",             s_a_rb),
    )
        @printf("%-26s | %8.2f | %7d | %8.1f | %8.1f | %10.2f | %10.2f\n",
                lbl, s.wall_s, s.nsamp, s.min_ess, s.med_ess, s.min_ess_s, s.med_ess_s)
    end

    # ==========================================================================
    # BAYES BENCHMARK B: Heterochronous Dated HKY85 + StrictClock + ConstantCoalescent
    # Parameters evaluated: root_height, clock_rate, Ne, kappa (4 core params)
    # ==========================================================================
    println("\n" * "="^96)
    println("BAYESIAN EFFICIENCY BENCHMARK B: Heterochronous Dated HKY+StrictClock+Coalescent (6t × 1000bp)")
    println("="^96)

    aln_dated = read_fasta(joinpath(DATA, "dated_het.fasta"), DNAAlphabet())
    emp_dated = empirical_frequencies(aln_dated; pseudocount=0.0)
    tip_dates_map = Dict("s1"=>2018.0, "s2"=>2019.0, "s3"=>2020.0, "s4"=>2021.0, "s5"=>2022.0, "s6"=>2022.0)
    tip_dates_vec = [tip_dates_map[t] for t in aln_dated.taxa]
    init_tt = upgma(aln_dated; tip_dates=tip_dates_vec)
    scale_init = 10.0 / max(root_height(init_tt), 1e-3)
    for u in (ntips(init_tt) + 1):ntotal_nodes(init_tt)
        init_tt.node_heights[u] = max(init_tt.node_heights[u] * scale_init,
            maximum(init_tt.node_heights[c] for c in init_tt.children[u]) + 0.5)
    end
    sync_branch_lengths!(init_tt)

    model_b = @phylomodel begin
        pi    <- emp_dated
        kappa ~ LogNormal(1.0, 0.75)
        rate  ~ LogNormal(log(0.02), 0.75)
        Ne    ~ LogNormal(log(4.0), 0.75)
        Q     := HKY85(kappa, pi)
        clock := StrictClock(rate)
        tree  ~ (ConstantCoalescentPrior(Ne) => init_tt)
        seq   ~ PhyloCTMC(tree, Q; clock=clock)
        clamp!(seq, aln_dated)
    end
    fit_b = fit_map(model_b; optimize_topology=true, max_rounds=5, max_lbfgs_iters=60)

    # B1. PhyloInference.jl (:NUTS)
    t0 = time_ns()
    post_b_nuts = sample_mcmc(fit_b.dag; n_iter=2000, burnin=400, thin=2, continuous_sampler=:NUTS, nuts_max_depth=4, rng=MersenneTwister(42))
    t_b_nuts = (time_ns() - t0) / 1e9
    vecs_b_nuts = Vector{Float64}[
        [root_height(tr) for tr in post_b_nuts.trees[:tree]],
        Float64.(post_b_nuts.params[:rate]),
        Float64.(post_b_nuts.params[:Ne]),
        Float64.(post_b_nuts.params[:kappa]),
    ]
    s_b_nuts = calc_ess_summary(vecs_b_nuts, t_b_nuts)

    # B1b. PhyloInference.jl (:NUTS_TREE: NUTS on TimeTree heights + auto-tuned MH on scalars)
    t0 = time_ns()
    post_b_nt = sample_mcmc(fit_b.dag; n_iter=6000, burnin=1000, thin=5, continuous_sampler=:NUTS_TREE, nuts_max_depth=4, rng=MersenneTwister(42))
    t_b_nt = (time_ns() - t0) / 1e9
    vecs_b_nt = Vector{Float64}[
        [root_height(tr) for tr in post_b_nt.trees[:tree]],
        Float64.(post_b_nt.params[:rate]),
        Float64.(post_b_nt.params[:Ne]),
        Float64.(post_b_nt.params[:kappa]),
    ]
    s_b_nt = calc_ess_summary(vecs_b_nt, t_b_nt)

    # B2. PhyloInference.jl (:MH)
    t0 = time_ns()
    post_b_mh = sample_mcmc(fit_b.dag; n_iter=60_000, burnin=10_000, thin=50, continuous_sampler=:MH, rng=MersenneTwister(42))
    t_b_mh = (time_ns() - t0) / 1e9
    vecs_b_mh = Vector{Float64}[
        [root_height(tr) for tr in post_b_mh.trees[:tree]],
        Float64.(post_b_mh.params[:rate]),
        Float64.(post_b_mh.params[:Ne]),
        Float64.(post_b_mh.params[:kappa]),
    ]
    s_b_mh = calc_ess_summary(vecs_b_mh, t_b_mh)

    # B3. BEAST 2.6.7 (-java)
    java_bin = joinpath(JAVA_HOME, "bin", "java")
    b2_jar = joinpath(TOOLS, "beast267", "lib", "beast.jar")
    t_b_b2 = time_cmd(`$java_bin -Xmx1g -cp $b2_jar beast.app.beastapp.BeastMain -java -seed 42 -overwrite $(joinpath(BASE, "out_beast2", "dated_het_26.xml"))`)
    b2 = read_tsv_log(joinpath(BASE, "out_beast2", "dated_het.log"))
    vecs_b_b2 = Vector{Float64}[b2["TreeHeight"], b2["clockRate"], b2["popSize"], b2["kappa"]]
    s_b_b2 = calc_ess_summary(vecs_b_b2, t_b_b2)

    # B4. RevBayes 1.4.2
    t_b_rb = time_cmd(`$(joinpath(TOOLS, "revbayes-v1.4.2", "bin", "rb")) $(joinpath(BASE, "out_revbayes", "run_dated_het.Rev"))`)
    rb_b = read_tsv_log(joinpath(BASE, "out_revbayes", "dated_het.log"); burnin_frac=0.0)
    vecs_b_rb = Vector{Float64}[rb_b["root_age"], rb_b["clock_rate"], rb_b["Ne"], rb_b["kappa"]]
    s_b_rb = calc_ess_summary(vecs_b_rb, t_b_rb)

    @printf("%-26s | %8s | %7s | %8s | %8s | %10s | %10s\n",
            "Engine", "Wall (s)", "Samples", "Min ESS", "Med ESS", "Min ESS/s", "Med ESS/s")
    println("-"^96)
    for (lbl, s) in (
        ("PhyloInference (:NUTS)",     s_b_nuts),
        ("PhyloInference (:NUTS_TREE)", s_b_nt),
        ("PhyloInference (:MH)",       s_b_mh),
        ("BEAST 2.6.7 (-java)",        s_b_b2),
        ("RevBayes 1.4.2",             s_b_rb),
    )
        @printf("%-26s | %8.2f | %7d | %8.1f | %8.1f | %10.2f | %10.2f\n",
                lbl, s.wall_s, s.nsamp, s.min_ess, s.med_ess, s.min_ess_s, s.med_ess_s)
    end
    println("="^96)
end

main()
