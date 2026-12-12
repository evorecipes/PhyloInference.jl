#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ablation/run_lorentz_f14_ablation.jl
# Controlled Ablation Study for F1–F4:
#   - F1: Critical Control — Hyperbolic Top-K + Bit-Plane Fitch (E3b) vs
#         Full-Tree Bit-Plane Fitch (beta=0, no hyperbolic math) vs
#         Full-Tree Lorentz+Fitch (beta=2.5) across n = 12, 20, 100, 120, 1610
#   - F2: Height-Focused Truncated-Normal Regrafting (`height_sigma_frac > 0`)
#   - F3: UnrootedLorentzFitchSPROperator (MCMC) & `fit_ml(use_spr=true)` Escape
#   - F4: 20-State AA (`GeneralBitPlaneFitchCache`) & 11-Gene Partitioned Dengue
#         (`MultiPartitionFitchCache`)
#
# Run with: julia -t 8 --project=.worktrees/f14-combo benchmarks/ablation/run_lorentz_f14_ablation.jl
# ==============================================================================

include(joinpath(@__DIR__, "suites.jl"))
using LinearAlgebra

const SEEDS = [101, 202, 303]
const BEAGLE_BENCH_REPO = joinpath(SCRATCH, "BeagleBeastBenchmark")
const DENV1_XML = joinpath(BEAGLE_BENCH_REPO, "Datasets", "RealData", "Dataset1", "ds1_complete.xml")
const DENV11_XML = joinpath(BEAGLE_BENCH_REPO, "Datasets", "RealData", "Dataset1", "linked_trees_partitioned_ds1.xml")
const EBOV1610_FASTA = joinpath(EBOV_DIR, "Makona_1610.fasta")

extract_vecs_mm12(p) = [Float64[root_height(t) for t in p.trees[:tree]], Float64.(p.params[:rate]), Float64.(p.params[:kappa]), Float64.(p.params[:Ne])]
extract_vecs_ucln20(p) = [Float64[root_height(t) for t in p.trees[:tree]], Float64.(p.params[:ucln_mean]), Float64.(p.params[:kappa]), Float64.(p.params[:Ne])]
extract_vecs_ebov(p, md) = [Float64[md - root_height(t) for t in p.trees[:tree]], Float64.(p.params[:rate]), Float64.(p.params[:kappa]), Float64.(p.params[:alpha]), Float64.(p.params[:Ne])]
extract_vecs_denv(p) = [Float64[root_height(t) for t in p.trees[:tree]], Float64.(p.params[:ucln_mean]), Float64.(p.params[:kappa]), Float64.(p.params[:Ne])]

function summarize_reps(reps, ref_means::Vector{Float64}, ref_sds::Vector{Float64})
    k = length(ref_means)
    z_rmses = [sqrt(mean(((r.means[i] - ref_means[i]) / ref_sds[i])^2 for r in reps)) for i in 1:k]
    return (
        z_rmse     = mean(z_rmses),
        sd_rel     = 100.0 * mean(sqrt(mean(((r.sds[i] - ref_sds[i]) / ref_sds[i])^2 for r in reps)) for i in 1:k),
        min_ess_s  = mean(r.min_ess_s for r in reps),
        med_ess_s  = mean(r.med_ess_s for r in reps),
        clade_rms  = mean(r.clade_rms for r in reps),
        topo_ess_s = mean(r.topo_ess_s for r in reps),
        steps_s    = mean(r.steps_s for r in reps),
        tmrca_d    = 365.25 * sqrt(mean((r.means[1] - ref_means[1])^2 for r in reps)),
        clk_err    = 100.0 * sqrt(mean(((r.means[2] - ref_means[2]) / ref_means[2])^2 for r in reps)),
    )
end

function parse_beast_xml_all(xml_path::String)
    taxa_order = String[]; date_map = Dict{String, Float64}()
    alns = SiteAlignment{DNAAlphabet}[]
    in_taxa = false; cur_taxon = ""
    in_aln = false; aln_taxa = String[]; aln_seqs = String[]; seq_t = ""; buf = IOBuffer()
    for raw in eachline(xml_path)
        s = strip(raw)
        if !in_taxa && occursin("<taxa id=\"taxa\"", s)
            in_taxa = true
        elseif in_taxa
            if occursin("</taxa>", s)
                in_taxa = false
            elseif occursin("<taxon id=", s)
                m = match(r"id=\"([^\"]+)\"", s)
                if m !== nothing
                    cur_taxon = String(m.captures[1]); push!(taxa_order, cur_taxon); date_map[cur_taxon] = 0.0
                end
            elseif occursin("<date ", s) && !isempty(cur_taxon)
                m = match(r"value=\"([^\"]+)\"", s)
                m !== nothing && (date_map[cur_taxon] = parse(Float64, m.captures[1]))
            end
        elseif !in_aln && occursin("<alignment ", s)
            in_aln = true; empty!(aln_taxa); empty!(aln_seqs)
        elseif in_aln
            if occursin("</alignment>", s)
                in_aln = false
                push!(alns, SiteAlignment(copy(aln_taxa), copy(aln_seqs), DNAAlphabet()))
            elseif occursin("<sequence>", s)
                seq_t = ""; truncate(buf, 0)
            elseif occursin("idref=", s)
                m = match(r"idref=\"([^\"]+)\"", s)
                m !== nothing && (seq_t = String(m.captures[1]))
            elseif occursin("</sequence>", s)
                push!(aln_taxa, seq_t); push!(aln_seqs, uppercase(String(take!(buf))))
            elseif !startswith(s, "<")
                write(buf, s)
            end
        end
    end
    dates = Float64[date_map[t] for t in alns[1].taxa]
    return alns, dates
end

function make_f12_op(mode::Symbol, aln, tr, w::Float64, K_top::Int, sd::Int)
    if mode == :e3b
        return LorentzSPROperator(:tree, aln, tr; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = K_top, zanella_prob = 0.7, zanella_gamma = 0.5, weight = w, rng = MersenneTwister(sd))
    elseif mode == :f1a
        return LorentzSPROperator(:tree, aln, tr; dim = 4, beta = 0.0, eps_uniform = 0.15, full_fitch = true, zanella_gamma = 0.5, weight = w, rng = MersenneTwister(sd))
    elseif mode == :f1b
        return LorentzSPROperator(:tree, aln, tr; dim = 4, beta = 2.5, eps_uniform = 0.15, full_fitch = true, zanella_gamma = 0.5, weight = w, rng = MersenneTwister(sd))
    elseif mode == :f2_e3b
        return LorentzSPROperator(:tree, aln, tr; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = K_top, zanella_prob = 0.7, zanella_gamma = 0.5, height_sigma_frac = 0.15, height_eps = 0.20, weight = w, rng = MersenneTwister(sd))
    elseif mode == :f2_f1a
        return LorentzSPROperator(:tree, aln, tr; dim = 4, beta = 0.0, eps_uniform = 0.15, full_fitch = true, zanella_gamma = 0.5, height_sigma_frac = 0.15, height_eps = 0.20, weight = w, rng = MersenneTwister(sd))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# SUITE 1: F1 & F2 on multimodal12 (4.0 s × 3 seeds)
# ------------------------------------------------------------------------------
function run_suite_f12_mm12()
    println("\n" * "="^118)
    println("SUITE 1 (F1/F2): Multimodal 12-Taxon Chimeric DNA (`multimodal12`, Equal 4.0 s × 3 seeds)")
    println("="^118)
    suite = load_suite_multimodal12()
    ref = deserialize(joinpath(ABL_DIR, "ref_multimodal12.jls"))
    let
        d = build_multimodal12_dag(suite, MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, make_f12_op(:f2_f1a, suite.aln, d[:tree], 14.0, 6, 1))
        run_timed_mcmc(d, ops; budget_s = 0.25, sample_every = 20, rng = MersenneTwister(1))
    end
    @printf("%-42s | %7s | %8s | %9s | %7s | %12s | %8s | %s\n",
            "Configuration (multimodal12, 4.0 s)", "z-RMSE", "CladeRMS", "TopoESS/s", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)
    for (lbl, mode) in [
        ("Base (M1 Bactrian :MH)",                    :base),
        ("E3b (Lorentz K=6 + Fitch, unif-h)",         :e3b),
        ("F1a (Full-Tree Fitch, beta=0, unif-h)",     :f1a),
        ("F1b (Full-Tree Lorentz+Fitch, beta=2.5)",   :f1b),
        ("F2  (E3b + Focused-Height sigma=0.15)",     :f2_e3b),
        ("Combo F1a + F2 (Full-Fitch + Focused-H)",   :f2_f1a),
    ]
        reps = Any[]; acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd); t0 = time_ns()
            d = build_multimodal12_dag(suite, rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op = make_f12_op(mode, suite.aln, d[:tree], 14.0, 6, sd)
            op !== nothing && push!(ops, op)
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = 4.0, burnin_frac = 0.25, sample_every = 40, rng = rng, start_time_ns = t0)
            vecs = extract_vecs_mm12(post); es = safe_ess.(vecs)
            cm = compute_clade_metrics(TimeTree[t for t in post.trees[:tree]], ref.ref_cc, w)
            push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                         clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = n_st / w))
            op !== nothing && (acc_note = @sprintf("SPR=%.2f%%", 100.0 * acceptance_rate(op.stats)))
        end
        s = summarize_reps(reps, ref.ref_means, ref.ref_sds)
        @printf("%-42s | %7.3f | %8.4f | %9.1f | %6.1f%% | %5.0f / %5.0f | %8.0f | %s\n",
                lbl, s.z_rmse, s.clade_rms, s.topo_ess_s, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

# ------------------------------------------------------------------------------
# SUITE 2: F1 & F2 on ucln20 (5.0 s × 3 seeds)
# ------------------------------------------------------------------------------
function run_suite_f12_ucln20()
    println("\n" * "="^118)
    println("SUITE 2 (F1/F2): 20-Taxon Relaxed Clock (`ucln20`, Equal 5.0 s × 3 seeds)")
    println("="^118)
    suite = load_suite_ucln20()
    ref = deserialize(joinpath(ABL_DIR, "ref_ucln20.jls"))
    @printf("%-42s | %7s | %8s | %9s | %7s | %12s | %8s | %s\n",
            "Configuration (ucln20, 5.0 s)", "z-RMSE", "CladeRMS", "TopoESS/s", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)
    for (lbl, mode) in [
        ("Base (M1 + Coord)",                         :base),
        ("E3b (Lorentz K=6 + Fitch, unif-h)",         :e3b),
        ("F1a (Full-Tree Fitch, beta=0, unif-h)",     :f1a),
        ("F1b (Full-Tree Lorentz+Fitch, beta=2.5)",   :f1b),
        ("F2  (E3b + Focused-Height sigma=0.15)",     :f2_e3b),
        ("Combo F1a + F2 (Full-Fitch + Focused-H)",   :f2_f1a),
    ]
        reps = Any[]; acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd); t0 = time_ns()
            d = build_ucln20_dag(suite, rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op = make_f12_op(mode, suite.aln, d[:tree], 14.0, 6, sd)
            op !== nothing && push!(ops, op)
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = 5.0, burnin_frac = 0.25, sample_every = 40, rng = rng, start_time_ns = t0)
            vecs = extract_vecs_ucln20(post); es = safe_ess.(vecs)
            cm = compute_clade_metrics(TimeTree[t for t in post.trees[:tree]], ref.ref_cc, w)
            push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                         clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = n_st / w))
            op !== nothing && (acc_note = @sprintf("SPR=%.2f%%", 100.0 * acceptance_rate(op.stats)))
        end
        s = summarize_reps(reps, ref.ref_means, ref.ref_sds)
        @printf("%-42s | %7.3f | %8.4f | %9.1f | %6.1f%% | %5.1f / %5.1f | %8.0f | %s\n",
                lbl, s.z_rmse, s.clade_rms, s.topo_ess_s, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

# ------------------------------------------------------------------------------
# SUITE 3: F1 & F2 on ebov100 (8.0 s × 3 seeds, 8t)
# ------------------------------------------------------------------------------
function run_suite_f12_ebov100()
    println("\n" * "="^118)
    println("SUITE 3 (F1/F2): 100 Real Ebola Genomes (`ebov100`, Equal 8.0 s × 3 seeds, 8t)")
    println("="^118)
    suite = load_suite_ebov100()
    aln100 = suite.aln; dates100 = suite.dates; max_d = suite.max_date; emp100 = suite.emp_pi
    ut_init = adaptive_placement_tree(aln100; rng = MersenneTwister(2026))
    tr_init = date_unrooted_tree(ut_init, dates100)

    function make_ebov_dag(rng::AbstractRNG)
        k0 = clamp(10.0 * exp(0.25 * randn(rng)), 2.0, 40.0)
        a0 = clamp(0.5 * exp(0.25 * randn(rng)), 0.1, 3.0)
        r0 = clamp(0.0012 * exp(0.25 * randn(rng)), 3e-4, 4e-3)
        n0 = clamp(1.5 * exp(0.25 * randn(rng)), 0.2, 8.0)
        tr0 = deepcopy(tr_init)
        sc = clamp(exp(0.10 * randn(rng)), 0.85, 1.15)
        for u in postorder_nodes(tr0)
            is_tip(tr0, u) && continue
            tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
                maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.005)
        end
        sync_branch_lengths!(tr0)
        dag = ModelDAG()
        add_constant!(dag, :pi, emp100)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init = k0)
        add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init = a0)
        add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.0012), 0.75); init = r0)
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(1.5), 1.0); init = n0)
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = tr0)
        add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
            d -> PhyloCTMC(d[:tree], d[:Q]; rate_model = d[:rhas], clock = d[:clock], backend = NativeBackend(threaded = true)))
        clamp!(dag, :seq, aln100)
        return dag
    end

    let
        d = make_ebov_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, make_f12_op(:f2_f1a, aln100, d[:tree], 15.0, 8, 1))
        run_timed_mcmc(d, ops; budget_s = 0.4, sample_every = 50, rng = MersenneTwister(1))
    end

    @printf("%-42s | %7s | %8s | %7s | %7s | %12s | %8s | %s\n",
            "Configuration (ebov100, 8.0 s)", "z-RMSE", "tMRCA", "ClkErr", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)
    for (lbl, mode) in [
        ("Base (M1 + Native 8t)",                     :base),
        ("E3b (Lorentz K=8 + Fitch, unif-h)",         :e3b),
        ("F1a (Full-Tree Fitch, beta=0, unif-h)",     :f1a),
        ("F1b (Full-Tree Lorentz+Fitch, beta=2.5)",   :f1b),
        ("F2  (E3b + Focused-Height sigma=0.15)",     :f2_e3b),
        ("Combo F1a + F2 (Full-Fitch + Focused-H)",   :f2_f1a),
    ]
        reps = Any[]; acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd); t0 = time_ns()
            d = make_ebov_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op = make_f12_op(mode, aln100, d[:tree], 15.0, 8, sd)
            op !== nothing && push!(ops, op)
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = 8.0, burnin_frac = 0.30, sample_every = 150, rng = rng, start_time_ns = t0)
            vecs = extract_vecs_ebov(post, max_d); es = safe_ess.(vecs)
            push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                         clade_rms = 0.0, topo_ess_s = 0.0, steps_s = n_st / w))
            op !== nothing && (acc_note = @sprintf("SPR=%.1f%%", 100.0 * acceptance_rate(op.stats)))
        end
        s = summarize_reps(reps, suite.ref_means, suite.ref_sds)
        @printf("%-42s | %7.3f | %6.1f d | %6.2f%% | %6.1f%% | %5.2f / %5.2f | %8.0f | %s\n",
                lbl, s.z_rmse, s.tmrca_d, s.clk_err, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

# ------------------------------------------------------------------------------
# SUITE 4: F1 & F2 on denv120 (120 real Dengue-1 genomes, 6.0 s × 3 seeds)
# ------------------------------------------------------------------------------
function run_suite_f12_denv120()
    println("\n" * "="^118)
    println("SUITE 4 (F1/F2): 120 Real Dengue-1 Genomes (`denv120`, HKY+UCLN, ExactRepeat, Equal 6.0 s × 3 seeds)")
    println("="^118)
    alns, dates = parse_beast_xml_all(DENV1_XML)
    aln = alns[1]; emp_pi = empirical_frequencies(aln; pseudocount = 0.0)
    ut_init = adaptive_placement_tree(aln; rng = MersenneTwister(2026))
    tr_init = date_unrooted_tree(ut_init, dates)
    ntot = ntotal_nodes(tr_init); sd_fixed = 0.35

    function make_denv_dag(rng::AbstractRNG)
        k0 = clamp(10.0 * exp(0.2 * randn(rng)), 2.0, 40.0)
        m0 = clamp(0.0008 * exp(0.2 * randn(rng)), 1e-4, 5e-3)
        n0 = clamp(25.0 * exp(0.2 * randn(rng)), 2.0, 200.0)
        dag = ModelDAG()
        add_constant!(dag, :pi, emp_pi)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init = k0)
        add_stochastic!(dag, :ucln_mean, Symbol[], _ -> LogNormal(log(0.0008), 1.0); init = m0)
        add_stochastic!(dag, :branch_rates, [:ucln_mean],
            d -> product_distribution(fill(LogNormal(log(d[:ucln_mean]) - 0.5 * sd_fixed^2, sd_fixed), ntot)); init = fill(m0, ntot))
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(25.0), 1.2); init = n0)
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :clock, [:branch_rates, :ucln_mean], d -> UCLNClock(d[:branch_rates], d[:ucln_mean], sd_fixed))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(tr_init))
        add_stochastic!(dag, :seq, [:tree, :Q, :clock],
            d -> PhyloCTMC(d[:tree], d[:Q]; clock = d[:clock], backend = ExactRepeatBackend(threaded = true)))
        clamp!(dag, :seq, aln)
        return dag
    end

    let
        d = make_denv_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, make_f12_op(:f2_f1a, aln, d[:tree], 18.0, 8, 1))
        run_timed_mcmc(d, ops; budget_s = 0.4, sample_every = 50, rng = MersenneTwister(1))
    end

    @printf("%-42s | %12s | %8s | %12s | %10s | %s\n",
            "Configuration (denv120, 6.0 s)", "Min/Med ESS/s", "Steps/s", "Mean logL", "Mean tMRCA", "Op Acc%")
    println("-"^118)
    for (lbl, mode) in [
        ("Base (M1 + ExactRepeat 8t)",                :base),
        ("E3b (Lorentz K=8 + Fitch, unif-h)",         :e3b),
        ("F1a (Full-Tree Fitch, beta=0, unif-h)",     :f1a),
        ("F1b (Full-Tree Lorentz+Fitch, beta=2.5)",   :f1b),
        ("F2  (E3b + Focused-Height sigma=0.15)",     :f2_e3b),
        ("Combo F1a + F2 (Full-Fitch + Focused-H)",   :f2_f1a),
    ]
        min_es = Float64[]; med_es = Float64[]; st_s = Float64[]; m_ll = Float64[]; m_rh = Float64[]; accs = Float64[]
        for sd in SEEDS
            rng = MersenneTwister(sd); t0 = time_ns()
            d = make_denv_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op = make_f12_op(mode, aln, d[:tree], 18.0, 8, sd)
            op !== nothing && push!(ops, op)
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = 6.0, burnin_frac = 0.30, sample_every = 80, rng = rng, start_time_ns = t0)
            vecs = extract_vecs_denv(post); es = safe_ess.(vecs)
            push!(min_es, minimum(es) / w); push!(med_es, median(es) / w); push!(st_s, n_st / w)
            push!(m_ll, mean(post.loglikelihood)); push!(m_rh, mean(vecs[1]))
            op !== nothing && push!(accs, 100.0 * acceptance_rate(op.stats))
        end
        acc_note = isempty(accs) ? "-" : @sprintf("SPR=%.2f%%", mean(accs))
        @printf("%-42s | %5.2f / %5.2f | %8.0f | %12.1f | %10.2f | %s\n",
                lbl, mean(min_es), mean(med_es), mean(st_s), mean(m_ll), mean(m_rh), acc_note)
    end
end

# ------------------------------------------------------------------------------
# SUITE 5: F1 Scaling Crossover on 1,610 Real Ebola Genomes (`ebov1610`, ExactRepeat)
# ------------------------------------------------------------------------------
function run_suite_f1_ebov1610()
    println("\n" * "="^118)
    println("SUITE 5 (F1 Scaling): 1,610 Real Ebola Genomes (`ebov1610`, 7,930 patterns, ExactRepeat 8t, 6.0 s MCMC)")
    println("="^118)
    aln = read_fasta(EBOV1610_FASTA, DNAAlphabet())
    dates = [parse_ebov_date(t) for t in aln.taxa]
    emp_pi = empirical_frequencies(aln; pseudocount = 0.0)
    ut = adaptive_placement_tree(aln; rng = MersenneTwister(2026))
    tr0 = date_unrooted_tree(ut, dates)

    function make_1610_dag()
        dag = ModelDAG()
        add_constant!(dag, :pi, emp_pi)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init = 10.0)
        add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.0012), 0.75); init = 0.0012)
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(1.5), 1.0); init = 1.5)
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(tr0))
        add_stochastic!(dag, :seq, [:tree, :Q, :clock],
            d -> PhyloCTMC(d[:tree], d[:Q]; clock = d[:clock], backend = ExactRepeatBackend(threaded = true)))
        clamp!(dag, :seq, aln)
        return dag
    end

    @printf("%-42s | %10s | %10s | %10s | %12s\n",
            "Configuration (ebov1610, 6.0 s)", "Init (s)", "Steps/s", "SPR Acc%", "Final logL")
    println("-"^100)
    for (lbl, mode) in [
        ("Base (M1 + ExactRepeat 8t)",                :base),
        ("E3b (Lorentz K=8 + BitPlane Fitch)",        :e3b),
        ("F1a (Full-Tree BitPlane Fitch, beta=0)",    :f1a),
        ("F2  (E3b + Focused-Height sigma=0.15)",     :f2_e3b),
    ]
        d = make_1610_dag()
        evaluate!(d; force_full = true)
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        t_init0 = time_ns()
        op = make_f12_op(mode, aln, d[:tree], 80.0, 8, 101)
        init_s = (time_ns() - t_init0) / 1e9
        op !== nothing && push!(ops, op)
        # Warmup 10 steps
        rng_w = MersenneTwister(1)
        for _ in 1:10
            op !== nothing && step_operator!(op, d, rng_w)
        end
        d2 = make_1610_dag(); evaluate!(d2; force_full = true)
        ops2 = default_operators(d2; continuous_sampler = :MH, proposal_kernel = :bactrian)
        op2 = make_f12_op(mode, aln, d2[:tree], 80.0, 8, 101)
        op2 !== nothing && push!(ops2, op2)
        post, n_st, w = run_timed_mcmc(d2, ops2; budget_s = 6.0, burnin_frac = 0.25, sample_every = 50, rng = MersenneTwister(101))
        acc_s = op2 === nothing ? "-" : @sprintf("%.1f%% (%d/%d)", 100.0 * acceptance_rate(op2.stats), op2.stats.accepted, op2.stats.proposed)
        ll_end = isempty(post.loglikelihood) ? NaN : post.loglikelihood[end]
        @printf("%-42s | %9.3fs | %10.1f | %10s | %12.1f\n", lbl, init_s, n_st / w, acc_s, ll_end)
    end
end

# ------------------------------------------------------------------------------
# SUITE 6: F3a (Unrooted 20t GTR+G4 MCMC) & F3b (`fit_ml(use_spr=true)` Escape)
# ------------------------------------------------------------------------------
function run_suite_f3_unrooted_ml()
    println("\n" * "="^118)
    println("SUITE 6A (F3a): Unrooted 20-Taxon GTR+G4 Bayesian MCMC (Equal 4.0 s × 3 seeds)")
    println("="^118)
    rng20 = MersenneTwister(20263)
    tr20_t = read_newick(write_newick(upgma(simulate_alignment(
        read_newick("((A1:0.2,A2:0.2):0.2,(A3:0.2,A4:0.2):0.2);"; rooted=true), JC69(), 20; clock=StrictClock(0.3), rng=rng20))); rooted=true)
    # Build a clean 20-taxon unrooted coalescent tree
    tr20_coal = upgma(begin
        # Simulate 20-taxon tree via random coalescent heights
        labs = [@sprintf("U%02d", i) for i in 1:20]
        # Construct valid TimeTree then convert via NJ on true patristic distances
        D = zeros(20, 20)
        coords = randn(rng20, 3, 20)
        for j in 1:20, i in (j+1):20
            d = 0.05 + 0.08 * norm(coords[:, i] - coords[:, j])
            D[i, j] = d; D[j, i] = d
        end
        SiteAlignment(labs, fill("ACGT", 20), DNAAlphabet())
    end)
    # Actually build clean 20-taxon unrooted tree via neighbor_joining on random symmetric matrix!
    labs20 = [@sprintf("U%02d", i) for i in 1:20]
    D20 = zeros(20, 20)
    c20 = randn(rng20, 4, 20)
    for j in 1:20, i in (j+1):20
        d = 0.04 + 0.06 * norm(c20[:, i] - c20[:, j])
        D20[i, j] = d; D20[j, i] = d
    end
    tr20_u = neighbor_joining(D20, labs20)
    Q20 = GTR([1.0, 4.0, 1.5, 0.8, 5.0, 1.0], [0.28, 0.22, 0.22, 0.28])
    aln20 = simulate_alignment(tr20_u, Q20, 400; rate_model = DiscreteGamma(0.7, 4), clock = NoClock(), rng = rng20)
    emp20 = empirical_frequencies(aln20; pseudocount = 0.0)
    # Deliberately start from a perturbed UPGMA/NJ tree
    tr20_init = neighbor_joining(aln20)

    function make_u20_dag(rng)
        tr = deepcopy(tr20_init)
        for u in 1:ntotal_nodes(tr)
            u == root_node(tr) && continue
            tr.branch_length[u] = clamp(tr.branch_length[u] * exp(0.2 * randn(rng)), 1e-3, 1.0)
        end
        dag = ModelDAG()
        add_constant!(dag, :pi, emp20)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(log(3.5), 0.7); init = clamp(3.5 * exp(0.2 * randn(rng)), 0.8, 12.0))
        add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init = clamp(0.7 * exp(0.2 * randn(rng)), 0.15, 3.0))
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(; branch_prior = Exponential(0.15)); init = tr)
        add_stochastic!(dag, :seq, [:tree, :Q, :rhas], d -> PhyloCTMC(d[:tree], d[:Q]; rate_model = d[:rhas], clock = NoClock()))
        clamp!(dag, :seq, aln20)
        return dag
    end

    let
        d = make_u20_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, UnrootedLorentzFitchSPROperator(:tree, aln20, d[:tree]; dim = 4, beta = 2.5, zanella_k = 6, weight = 12.0))
        run_timed_mcmc(d, ops; budget_s = 0.3, sample_every = 20, rng = MersenneTwister(1))
    end

    @printf("%-42s | %12s | %9s | %8s | %10s | %s\n",
            "Configuration (unrooted20 HKY+G4, 4.0 s)", "Min/Med ESS/s", "RF-ESS/s", "Steps/s", "Mean RF", "Op Acc%")
    println("-"^118)
    for (lbl, mode) in [
        ("Base (UnrootedNNI + BranchScale)",          :base),
        ("F3a (Unrooted Lorentz K=6 + Fitch SPR)",    :f3a_k6),
        ("F3a-full (Unrooted Full-Tree Fitch SPR)",   :f3a_full),
    ]
        min_es = Float64[]; med_es = Float64[]; rf_es = Float64[]; st_s = Float64[]; m_rf = Float64[]; accs = Float64[]
        for sd in SEEDS
            rng = MersenneTwister(sd); t0 = time_ns()
            d = make_u20_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op = if mode == :f3a_k6
                UnrootedLorentzFitchSPROperator(:tree, aln20, d[:tree]; dim = 4, beta = 2.5, zanella_k = 6, weight = 12.0, rng = MersenneTwister(sd))
            elseif mode == :f3a_full
                UnrootedLorentzFitchSPROperator(:tree, aln20, d[:tree]; dim = 4, beta = 0.0, full_fitch = true, eps_uniform = 0.15, weight = 12.0, rng = MersenneTwister(sd))
            else
                nothing
            end
            op !== nothing && push!(ops, op)
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = 4.0, burnin_frac = 0.25, sample_every = 30, rng = rng, start_time_ns = t0)
            tl = Float64[tree_length(t) for t in post.trees[:tree]]
            vecs = [tl, Float64.(post.params[:kappa]), Float64.(post.params[:alpha])]
            es = safe_ess.(vecs)
            rfs = Float64[rf_distance(t, tr20_u) for t in post.trees[:tree]]
            push!(min_es, minimum(es) / w); push!(med_es, median(es) / w); push!(rf_es, safe_ess(rfs) / w)
            push!(st_s, n_st / w); push!(m_rf, mean(rfs))
            op !== nothing && push!(accs, 100.0 * acceptance_rate(op.stats))
        end
        acc_note = isempty(accs) ? "-" : @sprintf("SPR=%.2f%%", mean(accs))
        @printf("%-42s | %5.1f / %5.1f | %9.1f | %8.0f | %10.2f | %s\n",
                lbl, mean(min_es), mean(med_es), mean(rf_es), mean(st_s), mean(m_rf), acc_note)
    end

    # F3b: fit_ml(use_spr = false) vs fit_ml(use_spr = true) on sim32, ebov100, and denv120!
    println("\n" * "="^118)
    println("SUITE 6B (F3b): `fit_ml(use_spr=false)` vs `fit_ml(use_spr=true)` (Parsimony-Guided SPR Escape)")
    println("="^118)
    @printf("%-22s | %-28s | %8s | %12s | %8s | %6s\n", "Dataset", "ML Method", "Wall (s)", "Final logL", "ΔlogL", "RF")
    println("-"^100)

    function bench_ml(name, aln, Q, rm; tr_true = nothing, dir = nothing)
        tr_start = neighbor_joining(aln)
        function make_ml_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(; branch_prior = nothing); init = deepcopy(tr_start))
            add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], Q; rate_model = rm, clock = NoClock()))
            clamp!(dag, :seq, aln)
            return dag
        end
        t0 = time_ns(); r0 = fit_ml(make_ml_dag(); optimize_topology = true, use_directional = dir, use_spr = false, max_rounds = 12, max_lbfgs_iters = 60); w0 = (time_ns() - t0) / 1e9
        t1 = time_ns(); r1 = fit_ml(make_ml_dag(); optimize_topology = true, use_directional = dir, use_spr = true,  max_rounds = 12, max_lbfgs_iters = 60); w1 = (time_ns() - t1) / 1e9
        rf0 = tr_true === nothing ? "-" : string(rf_distance(r0.dag[:tree], tr_true))
        rf1 = tr_true === nothing ? "-" : string(rf_distance(r1.dag[:tree], tr_true))
        @printf("%-22s | %-28s | %7.3fs | %12.3f | %8s | %6s\n", name, "fit_ml (NNI only)", w0, r0.loglikelihood, "0.000", rf0)
        @printf("%-22s | %-28s | %7.3fs | %12.3f | %+8.3f | %6s\n", name, "F3b: fit_ml (NNI + SPR)", w1, r1.loglikelihood, r1.loglikelihood - r0.loglikelihood, rf1)
    end

    # 1. sim32 GTR+G4 (short 600 bp so NJ makes topology errors that SPR can escape!)
    rng32 = MersenneTwister(3233)
    labs32 = [@sprintf("S%02d", i) for i in 1:32]
    D32 = zeros(32, 32); c32 = randn(rng32, 4, 32)
    for j in 1:32, i in (j+1):32; d = 0.03 + 0.05 * norm(c32[:, i] - c32[:, j]); D32[i, j] = d; D32[j, i] = d; end
    tr32 = neighbor_joining(D32, labs32)
    Q32 = GTR([1.0, 4.0, 1.5, 0.8, 5.0, 1.0], [0.3, 0.2, 0.2, 0.3])
    rm32 = DiscreteGamma(0.6, 4)
    aln32 = simulate_alignment(tr32, Q32, 600; rate_model = rm32, clock = NoClock(), rng = rng32)
    bench_ml("sim32 (GTR+G4, 600bp)", aln32, Q32, rm32; tr_true = tr32)

    # 2. ebov100 HKY+G4
    s_eb = load_suite_ebov100()
    bench_ml("ebov100 (HKY+G4)", s_eb.aln, HKY85(10.0, s_eb.emp_pi), DiscreteGamma(0.5, 4); dir = true)

    # 3. denv120 HKY
    alns_d, _ = parse_beast_xml_all(DENV1_XML)
    bench_ml("denv120 (HKY)", alns_d[1], HKY85(10.0, empirical_frequencies(alns_d[1]; pseudocount = 0.0)), UniformRates(); dir = true)
end

# ------------------------------------------------------------------------------
# SUITE 7: F4a (32t Amino Acid WAG+G4) & F4b (11-Gene Partitioned Dengue-1)
# ------------------------------------------------------------------------------
function run_suite_f4_aa_and_part()
    println("\n" * "="^118)
    println("SUITE 7A (F4a): 32-Taxon Amino Acid (`WAG+G4`, Equal 5.0 s × 3 seeds, 8t)")
    println("="^118)
    rng_aa = MersenneTwister(54321)
    labs32 = [@sprintf("AA%02d", i) for i in 1:32]
    D32 = zeros(32, 32); c32 = randn(rng_aa, 4, 32)
    for j in 1:32, i in (j+1):32; d = 0.05 + 0.08 * norm(c32[:, i] - c32[:, j]); D32[i, j] = d; D32[j, i] = d; end
    tr_aa_true = upgma(D32, labs32)
    aln_aa = simulate_alignment(tr_aa_true, WAG(), 250; rate_model = DiscreteGamma(0.8, 4), clock = StrictClock(0.35), rng = rng_aa)
    tr_aa_init = upgma(aln_aa)

    function make_aa32_dag(rng)
        dag = ModelDAG()
        add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init = clamp(0.8 * exp(0.2 * randn(rng)), 0.15, 3.0))
        add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.35), 0.7); init = clamp(0.35 * exp(0.2 * randn(rng)), 0.05, 1.5))
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(0.5), 1.0); init = clamp(0.5 * exp(0.2 * randn(rng)), 0.05, 4.0))
        add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(tr_aa_init))
        add_stochastic!(dag, :seq, [:tree, :rhas, :clock],
            d -> PhyloCTMC(d[:tree], WAG(); rate_model = d[:rhas], clock = d[:clock], backend = NativeBackend(threaded = true)))
        clamp!(dag, :seq, aln_aa)
        return dag
    end

    let
        d = make_aa32_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, aln_aa, d[:tree]; dim = 4, beta = 2.5, zanella_k = 8, weight = 12.0))
        run_timed_mcmc(d, ops; budget_s = 0.4, sample_every = 20, rng = MersenneTwister(1))
    end

    @printf("%-42s | %12s | %9s | %8s | %10s | %s\n",
            "Configuration (aa32 WAG+G4, 5.0 s)", "Min/Med ESS/s", "RF-ESS/s", "Steps/s", "Mean RF", "Op Acc%")
    println("-"^118)
    for (lbl, mode) in [
        ("Base (M1 + Native 8t)",                     :base),
        ("H1 (Lorentz only, no AA Fitch)",            :h1),
        ("F4a (AA Lorentz K=8 + BitPlane Fitch)",     :f4_k8),
        ("F4a-full (AA Full-Tree BitPlane Fitch)",    :f4_full),
    ]
        min_es = Float64[]; med_es = Float64[]; rf_es = Float64[]; st_s = Float64[]; m_rf = Float64[]; accs = Float64[]
        for sd in SEEDS
            rng = MersenneTwister(sd); t0 = time_ns()
            d = make_aa32_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op = if mode == :h1
                LorentzSPROperator(:tree, aln_aa, d[:tree]; dim = 4, beta = 2.5, zanella_k = 0, weight = 12.0, rng = MersenneTwister(sd))
            elseif mode == :f4_k8
                LorentzSPROperator(:tree, aln_aa, d[:tree]; dim = 4, beta = 2.5, zanella_k = 8, weight = 12.0, rng = MersenneTwister(sd))
            elseif mode == :f4_full
                LorentzSPROperator(:tree, aln_aa, d[:tree]; dim = 4, beta = 0.0, full_fitch = true, eps_uniform = 0.15, weight = 12.0, rng = MersenneTwister(sd))
            else
                nothing
            end
            op !== nothing && push!(ops, op)
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = 5.0, burnin_frac = 0.25, sample_every = 30, rng = rng, start_time_ns = t0)
            vecs = [Float64[root_height(t) for t in post.trees[:tree]], Float64.(post.params[:rate]), Float64.(post.params[:alpha]), Float64.(post.params[:Ne])]
            es = safe_ess.(vecs)
            rfs = Float64[rf_distance(t, tr_aa_true) for t in post.trees[:tree]]
            push!(min_es, minimum(es) / w); push!(med_es, median(es) / w); push!(rf_es, safe_ess(rfs) / w)
            push!(st_s, n_st / w); push!(m_rf, mean(rfs))
            op !== nothing && push!(accs, 100.0 * acceptance_rate(op.stats))
        end
        acc_note = isempty(accs) ? "-" : @sprintf("SPR=%.2f%%", mean(accs))
        @printf("%-42s | %5.1f / %5.1f | %9.1f | %8.0f | %10.2f | %s\n",
                lbl, mean(min_es), mean(med_es), mean(rf_es), mean(st_s), mean(m_rf), acc_note)
    end

    # F4b: 11-gene partitioned Dengue-1 (linked_trees_partitioned_ds1.xml, 120 taxa × 11 partitions!)
    println("\n" * "="^118)
    println("SUITE 7B (F4b): 11-Gene Linked-Tree Dengue-1 (`denv120_11part`, ExactRepeat, Equal 6.0 s × 3 seeds)")
    println("="^118)
    palns, dates11 = parse_beast_xml_all(DENV11_XML)
    # Build starting tree from concatenated alignment
    full_seqs = [join([p.sequences[findfirst(==(t), p.taxa)] for p in palns]) for t in palns[1].taxa]
    full_aln = SiteAlignment(palns[1].taxa, full_seqs, DNAAlphabet())
    ut11 = adaptive_placement_tree(full_aln; rng = MersenneTwister(2026))
    tr11_init = date_unrooted_tree(ut11, dates11)
    n_p = length(palns)
    emp_pis = [empirical_frequencies(p; pseudocount = 0.0) for p in palns]

    function make_denv11_dag(rng)
        dag = ModelDAG()
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(25.0), 1.2); init = clamp(25.0 * exp(0.2 * randn(rng)), 2.0, 200.0))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(tr11_init))
        for i in 1:n_p
            pi_sym = Symbol("pi_$i"); k_sym = Symbol("kappa_$i"); r_sym = Symbol("rate_$i")
            q_sym = Symbol("Q_$i"); c_sym = Symbol("clock_$i"); s_sym = Symbol("seq_$i")
            add_constant!(dag, pi_sym, emp_pis[i])
            add_stochastic!(dag, k_sym, Symbol[], _ -> LogNormal(2.0, 1.0); init = clamp(10.0 * exp(0.2 * randn(rng)), 2.0, 40.0))
            add_stochastic!(dag, r_sym, Symbol[], _ -> LogNormal(log(0.0008), 1.0); init = clamp(0.0008 * exp(0.2 * randn(rng)), 1e-4, 5e-3))
            add_deterministic!(dag, q_sym, [k_sym, pi_sym], d -> HKY85(d[k_sym], d[pi_sym]))
            add_deterministic!(dag, c_sym, [r_sym], d -> StrictClock(d[r_sym]))
            add_stochastic!(dag, s_sym, [:tree, q_sym, c_sym],
                d -> PhyloCTMC(d[:tree], d[q_sym]; clock = d[c_sym], backend = ExactRepeatBackend(threaded = false)))
            clamp!(dag, s_sym, palns[i])
        end
        return dag
    end

    let
        d = make_denv11_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, palns, d[:tree]; dim = 4, beta = 2.5, zanella_k = 8, weight = 18.0))
        run_timed_mcmc(d, ops; budget_s = 0.4, sample_every = 30, rng = MersenneTwister(1))
    end

    @printf("%-42s | %12s | %8s | %12s | %10s | %s\n",
            "Configuration (denv120 11-part, 6.0 s)", "Min/Med ESS/s", "Steps/s", "Mean logL", "Mean tMRCA", "Op Acc%")
    println("-"^118)
    for (lbl, mode) in [
        ("Base (M1 + ExactRepeat 11-part)",           :base),
        ("H1 (1-part Lorentz only)",                  :h1_1p),
        ("F4b (11-Part Lorentz K=8 + Fitch)",         :f4_k8),
        ("F4b-full (11-Part Full-Tree Fitch)",        :f4_full),
    ]
        min_es = Float64[]; med_es = Float64[]; st_s = Float64[]; m_ll = Float64[]; m_rh = Float64[]; accs = Float64[]
        for sd in SEEDS
            rng = MersenneTwister(sd); t0 = time_ns()
            d = make_denv11_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op = if mode == :h1_1p
                LorentzSPROperator(:tree, palns[1], d[:tree]; dim = 4, beta = 2.5, zanella_k = 0, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :f4_k8
                LorentzSPROperator(:tree, palns, d[:tree]; dim = 4, beta = 2.5, zanella_k = 8, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :f4_full
                LorentzSPROperator(:tree, palns, d[:tree]; dim = 4, beta = 0.0, full_fitch = true, eps_uniform = 0.15, weight = 18.0, rng = MersenneTwister(sd))
            else
                nothing
            end
            op !== nothing && push!(ops, op)
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = 6.0, burnin_frac = 0.30, sample_every = 80, rng = rng, start_time_ns = t0)
            vecs = [Float64[root_height(t) for t in post.trees[:tree]], Float64.(post.params[:rate_1]), Float64.(post.params[:kappa_1]), Float64.(post.params[:Ne])]
            es = safe_ess.(vecs)
            push!(min_es, minimum(es) / w); push!(med_es, median(es) / w); push!(st_s, n_st / w)
            push!(m_ll, mean(post.loglikelihood)); push!(m_rh, mean(vecs[1]))
            op !== nothing && push!(accs, 100.0 * acceptance_rate(op.stats))
        end
        acc_note = isempty(accs) ? "-" : @sprintf("SPR=%.2f%%", mean(accs))
        @printf("%-42s | %5.2f / %5.2f | %8.0f | %12.1f | %10.2f | %s\n",
                lbl, mean(min_es), mean(med_es), mean(st_s), mean(m_ll), mean(m_rh), acc_note)
    end
end

function main()
    only = Set(ARGS)
    println("="^118)
    println("F1–F4 ABLATION STUDY (F1: Full-Fitch vs Lorentz Top-K | F2: Focused Height | F3: Unrooted/ML SPR | F4: AA & 11-Part)")
    println("Julia Threads = $(Threads.nthreads()) | 3 Independent Seeds per MCMC Configuration")
    println("="^118)
    (isempty(only) || "mm12" in only)     && run_suite_f12_mm12()
    (isempty(only) || "ucln20" in only)   && run_suite_f12_ucln20()
    (isempty(only) || "ebov100" in only)  && run_suite_f12_ebov100()
    (isempty(only) || "denv120" in only)  && run_suite_f12_denv120()
    (isempty(only) || "ebov1610" in only) && run_suite_f1_ebov1610()
    (isempty(only) || "f3" in only)       && run_suite_f3_unrooted_ml()
    (isempty(only) || "f4" in only)       && run_suite_f4_aa_and_part()
end

main()
