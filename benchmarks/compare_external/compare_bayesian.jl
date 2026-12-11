#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/compare_bayesian.jl
# Head-to-head Bayesian posterior comparison of PhyloInference.jl (MCMC+NUTS
# hybrid) against:
#   - Benchmark A (Unrooted DNA GTR+G4): MrBayes 3.2.10 & RevBayes 1.4.2
#   - Benchmark B (Heterochronous Dated HKY+StrictClock+ConstantCoalescent):
#     BEAST 2.6.7 & RevBayes 1.4.2
# ==============================================================================

using PhyloInference
using Distributions
using Random
using Statistics
using Printf

const BASE = @__DIR__
const DATA = joinpath(BASE, "data")

function read_tsv_log(path::String; burnin_frac::Float64 = 0.25, comment_prefix::String = "#")
    lines = readlines(path)
    data_lines = [strip(l) for l in lines if !isempty(strip(l)) && !startswith(strip(l), comment_prefix) && !startswith(strip(l), "[")]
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

function fmt_stat(xs::Vector{Float64})
    m = mean(xs)
    lo, hi = hpd_interval(xs; prob=0.95)
    return @sprintf("%.4f [%.4f, %.4f]", m, lo, hi)
end

function main()
    # ==========================================================================
    # BENCHMARK A: Unrooted DNA GTR+G4
    # PhyloInference.jl (NUTS+NNI) vs MrBayes 3.2.10 vs RevBayes 1.4.2
    # ==========================================================================
    println("="^96)
    println("BENCHMARK A: Unrooted Bayesian DNA GTR+G4 (8 taxa, 1200 bp)")
    println("Matched priors: pi ~ Dir(1,1,1,1), er ~ Dir(1..1), alpha ~ Exp(1), bl ~ Exp(mean=0.1)")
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

    # Quick MAP warmup followed by hybrid MCMC+NUTS sampling
    t0 = time()
    fit_a = fit_map(model_a; optimize_topology=true, max_rounds=4, max_lbfgs_iters=60)
    post_a = sample_mcmc(fit_a.dag; n_iter=1200, burnin=300, thin=2, continuous_sampler=:NUTS, nuts_max_depth=4, rng=MersenneTwister(42))
    dt_a = time() - t0
    @printf("PhyloInference.jl (MAP init + 1200 NUTS+NNI steps) finished in %.2fs (%d posterior samples)\n", dt_a, nsamples(post_a))

    # Load MrBayes run1 + run2 .p files
    mb1 = read_tsv_log(joinpath(BASE, "out_mrbayes", "gtr_g4.run1.p"))
    mb2 = read_tsv_log(joinpath(BASE, "out_mrbayes", "gtr_g4.run2.p"))
    mb = Dict(k => vcat(mb1[k], mb2[k]) for k in keys(mb1))

    # Load RevBayes gtr_g4.log
    rb_a = read_tsv_log(joinpath(BASE, "out_revbayes", "gtr_g4.log"))

    pi_tl    = [tree_length(tr) for tr in post_a.trees[:tree]]
    pi_alpha = Float64.(post_a.params[:alpha])
    pi_ll    = post_a.loglikelihood
    pi_piA   = [Float64(v[1]) for v in post_a.params[:pi]]
    pi_piC   = [Float64(v[2]) for v in post_a.params[:pi]]
    pi_piG   = [Float64(v[3]) for v in post_a.params[:pi]]
    pi_piT   = [Float64(v[4]) for v in post_a.params[:pi]]
    pi_erAG  = [Float64(v[2]) for v in post_a.params[:er]]
    pi_erCT  = [Float64(v[5]) for v in post_a.params[:er]]

    @printf("\n%-14s | %-26s | %-26s | %-26s\n", "Parameter", "PhyloInference.jl (NUTS)", "MrBayes 3.2.10", "RevBayes 1.4.2")
    println("-"^96)
    @printf("%-14s | %-26s | %-26s | %-26s\n", "Tree Length", fmt_stat(pi_tl), fmt_stat(mb["TL"]), fmt_stat(rb_a["TL"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "Gamma alpha", fmt_stat(pi_alpha), fmt_stat(mb["alpha"]), fmt_stat(rb_a["alpha"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "pi(A)", fmt_stat(pi_piA), fmt_stat(mb["pi(A)"]), fmt_stat(rb_a["pi[1]"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "pi(C)", fmt_stat(pi_piC), fmt_stat(mb["pi(C)"]), fmt_stat(rb_a["pi[2]"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "pi(G)", fmt_stat(pi_piG), fmt_stat(mb["pi(G)"]), fmt_stat(rb_a["pi[3]"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "pi(T)", fmt_stat(pi_piT), fmt_stat(mb["pi(T)"]), fmt_stat(rb_a["pi[4]"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "er(A<->G)", fmt_stat(pi_erAG), fmt_stat(mb["r(A<->G)"]), fmt_stat(rb_a["er[2]"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "er(C<->T)", fmt_stat(pi_erCT), fmt_stat(mb["r(C<->T)"]), fmt_stat(rb_a["er[5]"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "logLik", fmt_stat(pi_ll), fmt_stat(mb["lnLike"]), fmt_stat(rb_a["Likelihood"]))

    # Check topology agreement with true tree
    true_dna_tree = read_newick(read(joinpath(DATA, "dna_gtr_g4.true.nwk"), String); rooted=false)
    rf_post = [rf_distance(tr, true_dna_tree) for tr in post_a.trees[:tree]]
    @printf("\nPhyloInference.jl posterior P(RF == 0 vs true tree) = %.3f\n", mean(==(0), rf_post))

    # ==========================================================================
    # BENCHMARK B: Heterochronous Dated DNA (HKY85 + StrictClock + ConstantCoalescent)
    # PhyloInference.jl (NUTS+TreeMoves) vs BEAST 2.6.7 vs RevBayes 1.4.2
    # ==========================================================================
    println("\n" * "="^96)
    println("BENCHMARK B: Heterochronous Dated Bayesian HKY85 + StrictClock + ConstantCoalescent (6 taxa)")
    println("Matched priors: kappa ~ LN(1.0, 0.75), rate ~ LN(ln(0.02), 0.75), Ne ~ LN(ln(4.0), 0.75)")
    println("="^96)

    aln_dated = read_fasta(joinpath(DATA, "dated_het.fasta"), DNAAlphabet())
    emp_dated = empirical_frequencies(aln_dated; pseudocount=0.0)
    tip_dates_map = Dict("s1"=>2018.0, "s2"=>2019.0, "s3"=>2020.0, "s4"=>2021.0, "s5"=>2022.0, "s6"=>2022.0)
    tip_dates_vec = [tip_dates_map[t] for t in aln_dated.taxa]
    init_tt = upgma(aln_dated; tip_dates=tip_dates_vec)
    # Scale initial heights into rough calendar-year scale (~10 yr root)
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

    t0 = time()
    fit_b = fit_map(model_b; optimize_topology=true, max_rounds=6, max_lbfgs_iters=80)
    post_b = sample_mcmc(fit_b.dag; n_iter=2000, burnin=400, thin=2, continuous_sampler=:NUTS, nuts_max_depth=4, rng=MersenneTwister(42))
    dt_b = time() - t0
    @printf("PhyloInference.jl (MAP init + 2000 NUTS+TreeMoves) finished in %.2fs (%d posterior samples)\n", dt_b, nsamples(post_b))

    # Load BEAST 2.6.7 log & RevBayes dated_het.log
    b2 = read_tsv_log(joinpath(BASE, "out_beast2", "dated_het.log"))
    rb_b = read_tsv_log(joinpath(BASE, "out_revbayes", "dated_het.log"))

    pi_rh    = [root_height(tr) for tr in post_b.trees[:tree]]
    pi_rate  = Float64.(post_b.params[:rate])
    pi_ne    = Float64.(post_b.params[:Ne])
    pi_kap   = Float64.(post_b.params[:kappa])
    pi_llb   = post_b.loglikelihood

    @printf("\n%-14s | %-26s | %-26s | %-26s\n", "Parameter", "PhyloInference.jl (NUTS)", "BEAST 2.6.7", "RevBayes 1.4.2")
    println("-"^96)
    @printf("%-14s | %-26s | %-26s | %-26s\n", "Root Height", fmt_stat(pi_rh), fmt_stat(b2["TreeHeight"]), fmt_stat(rb_b["root_age"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "Clock Rate", fmt_stat(pi_rate), fmt_stat(b2["clockRate"]), fmt_stat(rb_b["clock_rate"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "Pop Size Ne", fmt_stat(pi_ne), fmt_stat(b2["popSize"]), fmt_stat(rb_b["Ne"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "HKY kappa", fmt_stat(pi_kap), fmt_stat(b2["kappa"]), fmt_stat(rb_b["kappa"]))
    @printf("%-14s | %-26s | %-26s | %-26s\n", "logLik", fmt_stat(pi_llb), fmt_stat(b2["likelihood"]), fmt_stat(rb_b["Likelihood"]))

    # MCC tree check against true dated tree
    true_dated_tree = read_newick(read(joinpath(DATA, "dated_het.true.nwk"), String); rooted=true)
    mcc_b = mcc_tree(TimeTree[tr for tr in post_b.trees[:tree]])
    @printf("\nPhyloInference.jl MCC RF distance vs true dated tree = %d | MCC root height = %.3f (true = 10.000)\n",
            rf_distance(mcc_b, true_dated_tree), root_height(mcc_b))
    println("="^96)
end

main()
