#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ablation/run_lorentz_e14_ablation.jl
# Controlled Ablation Study for Lorentz SPR Follow-Up Mechanisms (E1–E4):
#   - E1: Defensive-Mixture Lorentz SPR (`eps_uniform = 0.20`) & Tempered NRPT
#   - E2: Burn-In Posterior Patristic-Recentered Hyperbolic Embedding
#   - E3a: Exact UCLN Rate-Coordinated Lorentz SPR (3×3 Jacobian)
#   - E3b: Closed Top-K Bit-Plane Fitch Zanella Lorentz SPR
#   - E4: Multi-Embedding / Window-Mixture Lorentz SPR
#
# Suites (equal wall-clock budgets × 3 seeds, Julia -t 8):
#   1. multimodal12 (12t chimeric bimodal DNA, 4.0 s)
#   2. ucln20       (20t relaxed clock UCLN, 5.0 s)
#   3. ebov100      (100 real Ebola genomes, 8.0 s)
#   4. denv120      (120 real Dengue-1 genomes, HKY+UCLN, ExactRepeatBackend, 6.0 s)
#
# Run with: julia -t 8 --project=.worktrees/e14-combo benchmarks/ablation/run_lorentz_e14_ablation.jl
# ==============================================================================

include(joinpath(@__DIR__, "suites.jl"))

const SEEDS = [101, 202, 303]
const BEAGLE_BENCH_REPO = joinpath(SCRATCH, "BeagleBeastBenchmark")

function extract_vecs_mm12(post::PhyloPosterior)
    return [
        Float64[root_height(t) for t in post.trees[:tree]],
        Float64.(post.params[:rate]),
        Float64.(post.params[:kappa]),
        Float64.(post.params[:Ne]),
    ]
end

function extract_vecs_ucln20(post::PhyloPosterior)
    return [
        Float64[root_height(t) for t in post.trees[:tree]],
        Float64.(post.params[:ucln_mean]),
        Float64.(post.params[:kappa]),
        Float64.(post.params[:Ne]),
    ]
end

function extract_vecs_ebov(post::PhyloPosterior, max_d::Float64)
    return [
        Float64[max_d - root_height(t) for t in post.trees[:tree]],
        Float64.(post.params[:rate]),
        Float64.(post.params[:kappa]),
        Float64.(post.params[:alpha]),
        Float64.(post.params[:Ne]),
    ]
end

function extract_vecs_denv(post::PhyloPosterior)
    return [
        Float64[root_height(t) for t in post.trees[:tree]],
        Float64.(post.params[:ucln_mean]),
        Float64.(post.params[:kappa]),
        Float64.(post.params[:Ne]),
    ]
end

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

# Time-boxed MCMC driver supporting optional E2 burn-in patristic recentering (charged inside budget_s!)
function run_timed_mcmc_e14(
    dag::ModelDAG,
    ops::Vector{AbstractPhyloOperator};
    budget_s::Float64,
    burnin_frac::Float64 = 0.25,
    sample_every::Int = 25,
    tune_every::Int = 100,
    recenter_e2::Bool = false,
    rng::AbstractRNG = Random.default_rng(),
    start_time_ns::UInt64 = time_ns()
)
    d = deepcopy(dag)
    evaluate!(d; force_full=true)
    w = [operator_weight(op) for op in ops]
    cw = cumsum(w) ./ sum(w)
    cw[end] = 1.0
    nops = length(ops)
    last_prop = zeros(Int, nops)
    last_acc = zeros(Int, nops)

    c_names = continuous_nodes(d)
    t_names = tree_nodes(d)
    iters = Int[]; lp_tr = Float64[]; ll_tr = Float64[]; lj_tr = Float64[]
    p_traces = Dict{Symbol, Vector{Any}}(cn => Any[] for cn in c_names)
    t_traces = Dict{Symbol, Vector{AbstractPhyloTree}}(tn => AbstractPhyloTree[] for tn in t_names)

    lor_ops = recenter_e2 ? [op for op in ops if op isa LorentzSPROperator] : LorentzSPROperator[]
    burnin_snaps = TimeTree[]
    snap_start = start_time_ns + UInt64(round(0.5 * burnin_frac * budget_s * 1e9))
    snap_interval_ns = UInt64(round(0.5 * burnin_frac * budget_s * 1e9 / 20))
    next_snap = snap_start

    burnin_deadline = start_time_ns + UInt64(round(burnin_frac * budget_s * 1e9))
    end_deadline = start_time_ns + UInt64(round(budget_s * 1e9))

    step_i = 0
    in_burnin = true
    while true
        if (step_i & 15) == 0
            now = time_ns()
            now >= end_deadline && break
            if in_burnin
                if !isempty(lor_ops) && now >= next_snap && length(burnin_snaps) < 20
                    push!(burnin_snaps, copy(d[lor_ops[1].tree_name]::TimeTree))
                    next_snap = now + snap_interval_ns
                end
                if now >= burnin_deadline
                    in_burnin = false
                    if !isempty(lor_ops) && !isempty(burnin_snaps)
                        for op in lor_ops
                            recenter_lorentz_spr!(op, burnin_snaps)
                        end
                        empty!(burnin_snaps)
                    end
                end
            end
        end
        step_i += 1
        if in_burnin && (step_i % tune_every == 0)
            for (k, op) in enumerate(ops)
                dp = op.stats.proposed - last_prop[k]
                da = op.stats.accepted - last_acc[k]
                if dp >= 10
                    PhyloInference.tune_operator!(op, da / dp)
                    last_prop[k] = op.stats.proposed
                    last_acc[k] = op.stats.accepted
                end
            end
        end
        u = rand(rng)
        idx = min(searchsortedfirst(cw, u), nops)
        step_operator!(ops[idx], d, rng)

        if !in_burnin && (step_i % sample_every == 0)
            push!(iters, step_i)
            push!(lp_tr, logprior(d)); push!(ll_tr, loglikelihood(d)); push!(lj_tr, logjoint(d))
            for cn in c_names; push!(p_traces[cn], deepcopy(d[cn])); end
            for tn in t_names; push!(t_traces[tn], copy(d[tn])); end
        end
    end
    wall_s = (time_ns() - start_time_ns) / 1e9
    op_stats = [(operator_name(op), op.stats) for op in ops]
    return PhyloPosterior(iters, lp_tr, ll_tr, lj_tr, p_traces, t_traces, op_stats), step_i, wall_s
end

# Minimal BEAST XML parser for ds1_complete.xml (120 real Dengue-1 genomes)
function load_denv120_alignment()
    xml_path = joinpath(BEAGLE_BENCH_REPO, "Datasets", "RealData", "Dataset1", "ds1_complete.xml")
    taxa_order = String[]; date_map = Dict{String, Float64}()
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
            in_aln = true
        elseif in_aln
            if occursin("</alignment>", s)
                break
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
    aln = SiteAlignment(aln_taxa, aln_seqs, DNAAlphabet())
    dates = Float64[date_map[t] for t in aln.taxa]
    return aln, dates
end

# ------------------------------------------------------------------------------
# SUITE 1: multimodal12 (4.0 s × 3 seeds)
# ------------------------------------------------------------------------------
function run_suite_mm12()
    println("\n" * "="^118)
    println("SUITE 1: Multimodal 12-Taxon Chimeric DNA (`multimodal12`, Equal 4.0 s × 3 seeds)")
    println("="^118)
    suite = load_suite_multimodal12()
    ref = deserialize(joinpath(ABL_DIR, "ref_multimodal12.jls"))

    # Warmup
    let
        d = build_multimodal12_dag(suite, MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.2, n_windows = 2, zanella_k = 6, weight = 14.0))
        run_timed_mcmc_e14(d, ops; budget_s = 0.25, sample_every = 10, recenter_e2 = true, rng = MersenneTwister(1))
        sample_nrpt(d; n_chains = 4, n_rounds = 4, n_local = 10, burnin_rounds = 1, beta_min = 0.1, parallel = true, rng = MersenneTwister(1))
    end

    @printf("%-40s | %7s | %8s | %9s | %7s | %12s | %8s | %s\n",
            "Configuration (multimodal12, 4.0 s)", "z-RMSE", "CladeRMS", "TopoESS/s", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)

    configs = [
        ("Base (M1 Bactrian :MH)",              :base),
        ("H1 (LorentzSPR, beta=2.5, eps=0)",    :h1),
        ("H1-ctrl (Uniform SPR, beta=0.0)",     :h1_b0),
        ("E1 (Defensive SPR, beta=2.5, eps=0.2)", :e1_20),
        ("E1 (Defensive SPR, beta=2.5, eps=0.4)", :e1_40),
        ("E2 (Patristic Recenter, beta=2.5)",   :e2),
        ("E3b (BitPlane Fitch K=6, beta=2.5)",  :e3b),
        ("E4 (2-Window Mixture, beta=2.5)",     :e4_w2),
        ("Combo E1(0.2) + E4(2-Win)",           :e1_e4),
        ("M5 NRPT (4 chains)",                  :nrpt),
        ("Combo E1(0.2) + Tempered NRPT (4c)",  :e1_nrpt),
    ]

    budget = 4.0
    for (lbl, mode) in configs
        reps = Any[]; acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0_ns = time_ns()
            d = build_multimodal12_dag(suite, rng)
            if mode == :nrpt || mode == :e1_nrpt
                ops_fn = dg -> begin
                    os = default_operators(dg; continuous_sampler = :MH, proposal_kernel = :bactrian)
                    if mode == :e1_nrpt
                        push!(os, LorentzSPROperator(:tree, suite.aln, dg[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, weight = 14.0, rng = MersenneTwister(sd)))
                    end
                    return os
                end
                t_p0 = time_ns()
                sample_nrpt(d; n_chains = 4, n_rounds = 20, n_local = 25, burnin_rounds = 4, beta_min = 0.10,
                            operators_fn = ops_fn, temper_lorentz = true, parallel = true, rng = MersenneTwister(sd + 1000))
                p_s = (time_ns() - t_p0) / 1e9
                n_r = clamp(round(Int, 20 * budget / max(p_s, 1e-3)), 80, 4000)
                t_r0 = time_ns()
                res = sample_nrpt(d; n_chains = 4, n_rounds = n_r, n_local = 25, burnin_rounds = div(n_r, 4),
                                  thin_rounds = 1, beta_min = 0.10, operators_fn = ops_fn, temper_lorentz = true,
                                  parallel = true, rng = rng)
                w = (time_ns() - t_r0) / 1e9
                vecs = extract_vecs_mm12(res.posterior)
                es = safe_ess.(vecs)
                cm = compute_clade_metrics(TimeTree[t for t in res.posterior.trees[:tree]], ref.ref_cc, w)
                push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                             clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = (n_r * 25) / w))
                acc_note = @sprintf("RT=%d", res.round_trips)
            else
                ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
                op_tr = nothing
                rec = false
                if mode == :h1
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 14.0, rng = MersenneTwister(sd))
                elseif mode == :h1_b0
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 0.0, eps_uniform = 0.0, weight = 14.0, rng = MersenneTwister(sd))
                elseif mode == :e1_20
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, weight = 14.0, rng = MersenneTwister(sd))
                elseif mode == :e1_40
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.40, weight = 14.0, rng = MersenneTwister(sd))
                elseif mode == :e2
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 14.0, rng = MersenneTwister(sd))
                    rec = true
                elseif mode == :e3b
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = 6, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 14.0, rng = MersenneTwister(sd))
                elseif mode == :e4_w2
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, n_windows = 2, weight = 14.0, rng = MersenneTwister(sd))
                elseif mode == :e1_e4
                    op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, n_windows = 2, weight = 14.0, rng = MersenneTwister(sd))
                end
                op_tr !== nothing && push!(ops, op_tr)
                post, n_st, w = run_timed_mcmc_e14(d, ops; budget_s = budget, burnin_frac = 0.25, sample_every = 40, recenter_e2 = rec, rng = rng, start_time_ns = t0_ns)
                vecs = extract_vecs_mm12(post)
                es = safe_ess.(vecs)
                cm = compute_clade_metrics(TimeTree[t for t in post.trees[:tree]], ref.ref_cc, w)
                push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                             clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = n_st / w))
                op_tr !== nothing && (acc_note = @sprintf("SPR=%.1f%%", 100.0 * acceptance_rate(op_tr.stats)))
            end
        end
        s = summarize_reps(reps, ref.ref_means, ref.ref_sds)
        @printf("%-40s | %7.3f | %8.4f | %9.1f | %6.1f%% | %5.0f / %5.0f | %8.0f | %s\n",
                lbl, s.z_rmse, s.clade_rms, s.topo_ess_s, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

# ------------------------------------------------------------------------------
# SUITE 2: ucln20 (5.0 s × 3 seeds)
# ------------------------------------------------------------------------------
function run_suite_ucln20()
    println("\n" * "="^118)
    println("SUITE 2: 20-Taxon Relaxed Clock (`ucln20`, Equal 5.0 s × 3 seeds)")
    println("="^118)
    suite = load_suite_ucln20()
    ref = deserialize(joinpath(ABL_DIR, "ref_ucln20.jls"))

    # Warmup
    let
        d = build_ucln20_dag(suite, MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.2, rates_name = :branch_rates, zanella_k = 6, weight = 14.0))
        run_timed_mcmc_e14(d, ops; budget_s = 0.25, sample_every = 20, recenter_e2 = true, rng = MersenneTwister(1))
    end

    @printf("%-40s | %7s | %8s | %9s | %7s | %12s | %8s | %s\n",
            "Configuration (ucln20, 5.0 s)", "z-RMSE", "CladeRMS", "TopoESS/s", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)

    configs = [
        ("Base (M1 + Coord)",                   :base),
        ("H1 (LorentzSPR, beta=2.5, eps=0)",    :h1),
        ("E1 (Defensive SPR, beta=2.5, eps=0.2)", :e1),
        ("E2 (Patristic Recenter, beta=2.5)",   :e2),
        ("E3a (UCLN-Coord SPR, beta=2.5)",      :e3a),
        ("E3b (BitPlane Fitch K=6, beta=2.5)",  :e3b),
        ("E3ab (UCLN-Coord + Fitch K=6)",       :e3ab),
        ("Combo E1(0.2) + E2 + E3a",            :e1_e2_e3a),
    ]

    budget = 5.0
    for (lbl, mode) in configs
        reps = Any[]; acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0_ns = time_ns()
            d = build_ucln20_dag(suite, rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op_tr = nothing; rec = false
            if mode == :h1
                op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 14.0, rng = MersenneTwister(sd))
            elseif mode == :e1
                op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, weight = 14.0, rng = MersenneTwister(sd))
            elseif mode == :e2
                op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 14.0, rng = MersenneTwister(sd))
                rec = true
            elseif mode == :e3a
                op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, rates_name = :branch_rates, weight = 14.0, rng = MersenneTwister(sd))
            elseif mode == :e3b
                op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = 6, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 14.0, rng = MersenneTwister(sd))
            elseif mode == :e3ab
                op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, rates_name = :branch_rates, zanella_k = 6, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 14.0, rng = MersenneTwister(sd))
            elseif mode == :e1_e2_e3a
                op_tr = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, rates_name = :branch_rates, weight = 14.0, rng = MersenneTwister(sd))
                rec = true
            end
            op_tr !== nothing && push!(ops, op_tr)
            post, n_st, w = run_timed_mcmc_e14(d, ops; budget_s = budget, burnin_frac = 0.25, sample_every = 40, recenter_e2 = rec, rng = rng, start_time_ns = t0_ns)
            vecs = extract_vecs_ucln20(post)
            es = safe_ess.(vecs)
            cm = compute_clade_metrics(TimeTree[t for t in post.trees[:tree]], ref.ref_cc, w)
            push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                         clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = n_st / w))
            op_tr !== nothing && (acc_note = @sprintf("SPR=%.2f%%", 100.0 * acceptance_rate(op_tr.stats)))
        end
        s = summarize_reps(reps, ref.ref_means, ref.ref_sds)
        @printf("%-40s | %7.3f | %8.4f | %9.1f | %6.1f%% | %5.1f / %5.1f | %8.0f | %s\n",
                lbl, s.z_rmse, s.clade_rms, s.topo_ess_s, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

# ------------------------------------------------------------------------------
# SUITE 3: ebov100 (8.0 s × 3 seeds, 8t)
# ------------------------------------------------------------------------------
function run_suite_ebov100()
    println("\n" * "="^118)
    println("SUITE 3: 100 Real West African Ebola Genomes (`ebov100`, Equal 8.0 s × 3 seeds, 8t)")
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

    # Warmup
    let
        d = make_ebov_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.2, zanella_k = 8, weight = 15.0))
        run_timed_mcmc_e14(d, ops; budget_s = 0.4, sample_every = 50, recenter_e2 = true, rng = MersenneTwister(1))
    end

    @printf("%-40s | %7s | %8s | %7s | %7s | %12s | %8s | %s\n",
            "Configuration (ebov100, 8.0 s)", "z-RMSE", "tMRCA", "ClkErr", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)

    configs = [
        ("Base (M1 + Native 8t)",               :base),
        ("H1 (LorentzSPR, beta=2.5, eps=0)",    :h1),
        ("E1 (Defensive SPR, beta=2.5, eps=0.2)", :e1),
        ("E2 (Patristic Recenter, beta=2.5)",   :e2),
        ("E3b (BitPlane Fitch K=8, beta=2.5)",  :e3b),
        ("E4 (4-Window Mixture, beta=2.5)",     :e4_w4),
        ("Combo E1(0.2) + E2",                  :e1_e2),
        ("Combo E1(0.2) + E2 + E3b(K=8)",       :e1_e2_e3b),
    ]

    budget = 8.0
    for (lbl, mode) in configs
        reps = Any[]; acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0_ns = time_ns()
            d = make_ebov_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op_tr = nothing; rec = false
            if mode == :h1
                op_tr = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 15.0, rng = MersenneTwister(sd))
            elseif mode == :e1
                op_tr = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, weight = 15.0, rng = MersenneTwister(sd))
            elseif mode == :e2
                op_tr = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 15.0, rng = MersenneTwister(sd))
                rec = true
            elseif mode == :e3b
                op_tr = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = 8, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 15.0, rng = MersenneTwister(sd))
            elseif mode == :e4_w4
                op_tr = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, n_windows = 4, weight = 15.0, rng = MersenneTwister(sd))
            elseif mode == :e1_e2
                op_tr = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, weight = 15.0, rng = MersenneTwister(sd))
                rec = true
            elseif mode == :e1_e2_e3b
                op_tr = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = 8, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 15.0, rng = MersenneTwister(sd))
                rec = true
            end
            op_tr !== nothing && push!(ops, op_tr)
            post, n_st, w = run_timed_mcmc_e14(d, ops; budget_s = budget, burnin_frac = 0.30, sample_every = 150, recenter_e2 = rec, rng = rng, start_time_ns = t0_ns)
            vecs = extract_vecs_ebov(post, max_d)
            es = safe_ess.(vecs)
            push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                         clade_rms = 0.0, topo_ess_s = 0.0, steps_s = n_st / w))
            op_tr !== nothing && (acc_note = @sprintf("SPR=%.1f%%", 100.0 * acceptance_rate(op_tr.stats)))
        end
        s = summarize_reps(reps, suite.ref_means, suite.ref_sds)
        @printf("%-40s | %7.3f | %6.1f d | %6.2f%% | %6.1f%% | %5.2f / %5.2f | %8.0f | %s\n",
                lbl, s.z_rmse, s.tmrca_d, s.clk_err, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

# ------------------------------------------------------------------------------
# SUITE 4: denv120 (120 real Dengue-1 genomes, HKY+UCLN, ExactRepeatBackend, 6.0 s × 3 seeds)
# ------------------------------------------------------------------------------
function run_suite_denv120()
    println("\n" * "="^118)
    println("SUITE 4: 120 Real Dengue-1 Genomes (`denv120`, HKY+UCLN, ExactRepeatBackend, Equal 6.0 s × 3 seeds)")
    println("="^118)
    aln, dates = load_denv120_alignment()
    emp_pi = empirical_frequencies(aln; pseudocount = 0.0)
    ut_init = adaptive_placement_tree(aln; rng = MersenneTwister(2026))
    tr_init = date_unrooted_tree(ut_init, dates)
    ntot = ntotal_nodes(tr_init)
    sd_fixed = 0.35

    function make_denv_dag(rng::AbstractRNG)
        k0 = clamp(10.0 * exp(0.2 * randn(rng)), 2.0, 40.0)
        m0 = clamp(0.0008 * exp(0.2 * randn(rng)), 1e-4, 5e-3)
        n0 = clamp(25.0 * exp(0.2 * randn(rng)), 2.0, 200.0)
        tr0 = deepcopy(tr_init)
        dag = ModelDAG()
        add_constant!(dag, :pi, emp_pi)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init = k0)
        add_stochastic!(dag, :ucln_mean, Symbol[], _ -> LogNormal(log(0.0008), 1.0); init = m0)
        add_stochastic!(dag, :branch_rates, [:ucln_mean],
            d -> begin
                mu = log(d[:ucln_mean]) - 0.5 * sd_fixed^2
                product_distribution(fill(LogNormal(mu, sd_fixed), ntot))
            end; init = fill(m0, ntot))
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(25.0), 1.2); init = n0)
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :clock, [:branch_rates, :ucln_mean], d -> UCLNClock(d[:branch_rates], d[:ucln_mean], sd_fixed))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = tr0)
        add_stochastic!(dag, :seq, [:tree, :Q, :clock],
            d -> PhyloCTMC(d[:tree], d[:Q]; clock = d[:clock], backend = ExactRepeatBackend(threaded = true)))
        clamp!(dag, :seq, aln)
        return dag
    end

    # Warmup
    let
        d = make_denv_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.2, rates_name = :branch_rates, zanella_k = 8, weight = 18.0))
        run_timed_mcmc_e14(d, ops; budget_s = 0.4, sample_every = 50, recenter_e2 = true, rng = MersenneTwister(1))
    end

    @printf("%-40s | %12s | %8s | %12s | %10s | %s\n",
            "Configuration (denv120, 6.0 s)", "Min/Med ESS/s", "Steps/s", "Mean logL", "Mean tMRCA", "Op Acc%")
    println("-"^118)

    configs = [
        ("Base (M1 + ExactRepeat 8t)",          :base),
        ("H1 (LorentzSPR, beta=2.5, eps=0)",    :h1),
        ("E1 (Defensive SPR, beta=2.5, eps=0.2)", :e1),
        ("E2 (Patristic Recenter, beta=2.5)",   :e2),
        ("E3a (UCLN-Coord SPR, beta=2.5)",      :e3a),
        ("E3b (BitPlane Fitch K=8, beta=2.5)",  :e3b),
        ("E3ab (UCLN-Coord + Fitch K=8)",       :e3ab),
        ("E4 (4-Window Mixture, beta=2.5)",     :e4_w4),
        ("Combo E1(0.2) + E2 + E3a",            :e1_e2_e3a),
        ("Combo E1(0.2) + E2 + E3ab",           :e1_e2_e3ab),
    ]

    budget = 6.0
    for (lbl, mode) in configs
        min_es = Float64[]; med_es = Float64[]; st_s = Float64[]; m_ll = Float64[]; m_rh = Float64[]
        acc_rates = Float64[]
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0_ns = time_ns()
            d = make_denv_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op_tr = nothing; rec = false
            if mode == :h1
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :e1
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :e2
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, weight = 18.0, rng = MersenneTwister(sd))
                rec = true
            elseif mode == :e3a
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.0, rates_name = :branch_rates, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :e3b
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, zanella_k = 8, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :e3ab
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, rates_name = :branch_rates, zanella_k = 8, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :e4_w4
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, n_windows = 4, weight = 18.0, rng = MersenneTwister(sd))
            elseif mode == :e1_e2_e3a
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, rates_name = :branch_rates, weight = 18.0, rng = MersenneTwister(sd))
                rec = true
            elseif mode == :e1_e2_e3ab
                op_tr = LorentzSPROperator(:tree, aln, d[:tree]; dim = 4, beta = 2.5, eps_uniform = 0.20, rates_name = :branch_rates, zanella_k = 8, zanella_prob = 0.7, zanella_gamma = 0.5, weight = 18.0, rng = MersenneTwister(sd))
                rec = true
            end
            op_tr !== nothing && push!(ops, op_tr)
            post, n_st, w = run_timed_mcmc_e14(d, ops; budget_s = budget, burnin_frac = 0.30, sample_every = 80, recenter_e2 = rec, rng = rng, start_time_ns = t0_ns)
            vecs = extract_vecs_denv(post)
            es = safe_ess.(vecs)
            push!(min_es, minimum(es) / w); push!(med_es, median(es) / w); push!(st_s, n_st / w)
            push!(m_ll, mean(post.loglikelihood)); push!(m_rh, mean(vecs[1]))
            op_tr !== nothing && push!(acc_rates, 100.0 * acceptance_rate(op_tr.stats))
        end
        acc_note = isempty(acc_rates) ? "-" : @sprintf("SPR=%.2f%%", mean(acc_rates))
        @printf("%-40s | %5.2f / %5.2f | %8.0f | %12.1f | %10.2f | %s\n",
                lbl, mean(min_es), mean(med_es), mean(st_s), mean(m_ll), mean(m_rh), acc_note)
    end
end

function main()
    only = Set(ARGS)
    println("="^118)
    println("LORENTZ SPR FOLLOW-UP ABLATION STUDY (E1: Defensive | E2: Patristic Recenter | E3a: UCLN-Coord | E3b: Fitch-Zanella | E4: Multi-Window)")
    println("Julia Threads = $(Threads.nthreads()) | 3 Independent Seeds per Configuration")
    println("="^118)
    (isempty(only) || "mm12" in only)    && run_suite_mm12()
    (isempty(only) || "ucln20" in only)  && run_suite_ucln20()
    (isempty(only) || "ebov100" in only) && run_suite_ebov100()
    (isempty(only) || "denv120" in only) && run_suite_denv120()
end

main()
