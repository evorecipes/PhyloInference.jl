# ==============================================================================
# benchmarks/ablation/suites.jl
# Shared Three-Suite Ablation Benchmark Definitions, Reference Posteriors,
# and Exact Wall-Clock Evaluation Metrics (z-RMSE, Clade RMSE, Topology ESS/s).
#
# Suites:
#   A ("ebov100"):     100 stratified West African Ebola genomes × 18,996 bp
#                      (HKY85 + G4 + StrictClock + ConstantCoalescent)
#   B ("ucln20"):      20-taxon heterochronous relaxed clock × 2,000 bp
#                      (HKY85 + UCLNClock + ConstantCoalescent, Ne ~ InvGamma)
#   C ("multimodal12"): 12-taxon conflicting-signal / short-branch rooted DNA × 500 bp
#                      (HKY85 + StrictClock + ConstantCoalescent, Ne ~ InvGamma)
# ==============================================================================

using PhyloInference
using Dates
using Distributions
using MCMCDiagnosticTools
using Random
using Serialization
using Statistics
using Printf

const SCRATCH      = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch"
const EBOV_DIR     = joinpath(SCRATCH, "ebov")
const EBOV_ERR_DIR = joinpath(EBOV_DIR, "err_bench")
const ABL_DIR      = joinpath(SCRATCH, "ablation")
mkpath(ABL_DIR)

# ------------------------------------------------------------------------------
# Common Diagnostics Helpers
# ------------------------------------------------------------------------------

function safe_ess(v::AbstractVector{Float64})::Float64
    (length(v) >= 20 && std(v) > 1e-15) || return 0.0
    e = Float64(MCMCDiagnosticTools.ess(reshape(collect(v), :, 1)))
    return isfinite(e) ? max(e, 0.0) : 0.0
end

function parse_ebov_date(lbl::String)::Float64
    ds = String(split(lbl, "|")[end])
    parts = split(ds, "-")
    y = parse(Int, parts[1])
    m = length(parts) >= 2 ? parse(Int, parts[2]) : 7
    d = length(parts) >= 3 ? parse(Int, parts[3]) : 1
    dt = Date(y, m, d)
    return y + (dayofyear(dt) - 1) / daysinyear(y)
end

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

"""Canonical sorted-tip BitSet clades for a rooted TimeTree."""
function tree_clade_set(tr::TimeTree, sorted_taxa::Vector{String})::Set{BitSet}
    cc = clade_credibilities([tr])
    # Exclude trivial full root clade
    nt = ntips(tr)
    return Set{BitSet}(c for c in keys(cc) if 2 <= length(c) < nt)
end

function compute_clade_metrics(trees::AbstractVector{<:TimeTree}, ref_cc::Dict{BitSet, Float64}, wall_s::Float64)
    isempty(trees) && return (clade_rmse = NaN, clade_max_err = NaN, clade_tv = NaN, topo_ess_s = 0.0, n_unique_topos = 0)
    nt = ntips(trees[1])
    est_raw = clade_credibilities(TimeTree[t for t in trees])
    est_cc = Dict{BitSet, Float64}(c => p for (c, p) in est_raw if 2 <= length(c) < nt)
    ref_nontriv = Dict{BitSet, Float64}(c => p for (c, p) in ref_cc if 2 <= length(c) < nt)
    all_c = union(keys(ref_nontriv), keys(est_cc))
    if isempty(all_c)
        return (clade_rmse = 0.0, clade_max_err = 0.0, clade_tv = 0.0, topo_ess_s = 0.0, n_unique_topos = 1)
    end
    errs = [abs(get(est_cc, c, 0.0) - get(ref_nontriv, c, 0.0)) for c in all_c]
    rmse = sqrt(mean(e * e for e in errs))
    max_err = maximum(errs)
    tv = 0.5 * sum(errs)

    # Topology ESS: median ESS across uncertain reference clades (0.10 <= p* <= 0.90)
    # plus RF-like symmetric-difference trace against first high-credibility reference clade set
    sorted_taxa = sort(trees[1].tip_labels)
    uncertain = [c for (c, p) in ref_nontriv if 0.10 <= p <= 0.90]
    top_clades = Set{BitSet}(c for (c, p) in ref_nontriv if p >= 0.5)
    # Precompute clade sets per sampled tree
    tree_csets = [tree_clade_set(t, sorted_taxa) for t in trees]
    n_uniq = length(unique(tree_csets))

    # Symmetric difference distance trace to majority-rule reference clades
    rf_trace = Float64[length(symdiff(cs, top_clades)) for cs in tree_csets]
    ess_vals = Float64[]
    e_rf = safe_ess(rf_trace)
    e_rf > 0.0 && push!(ess_vals, e_rf)
    for c in uncertain
        ind = Float64[(c in cs) ? 1.0 : 0.0 for cs in tree_csets]
        ec = safe_ess(ind)
        ec > 0.0 && push!(ess_vals, ec)
    end
    topo_ess = isempty(ess_vals) ? 0.0 : median(ess_vals)
    return (
        clade_rmse = rmse,
        clade_max_err = max_err,
        clade_tv = tv,
        topo_ess_s = topo_ess / max(wall_s, 1e-6),
        n_unique_topos = n_uniq
    )
end

# ------------------------------------------------------------------------------
# Exact Time-Boxed MCMC Driver (identical across all single-chain worktrees!)
# ------------------------------------------------------------------------------

"""
    run_timed_mcmc(dag, ops; budget_s, burnin_frac = 0.25, sample_every = 25,
                   tune_every = 100, rng)

Run exact Metropolis-within-Gibbs MCMC with a strict wall-clock deadline `budget_s`,
tuning MH operators during the first `burnin_frac * budget_s` seconds and freezing
all tuning before recording production samples.
"""
function run_timed_mcmc(
    dag::ModelDAG,
    ops::Vector{AbstractPhyloOperator};
    budget_s::Float64,
    burnin_frac::Float64 = 0.25,
    sample_every::Int = 25,
    tune_every::Int = 100,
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
    iters = Int[]
    lp_tr = Float64[]
    ll_tr = Float64[]
    lj_tr = Float64[]
    p_traces = Dict{Symbol, Vector{Any}}(cn => Any[] for cn in c_names)
    t_traces = Dict{Symbol, Vector{AbstractPhyloTree}}(tn => AbstractPhyloTree[] for tn in t_names)

    burnin_deadline = start_time_ns + UInt64(round(burnin_frac * budget_s * 1e9))
    end_deadline = start_time_ns + UInt64(round(budget_s * 1e9))

    step_i = 0
    in_burnin = true
    while true
        # Check clock every 20 steps to keep overhead negligible
        if (step_i & 15) == 0
            now = time_ns()
            now >= end_deadline && break
            if in_burnin && now >= burnin_deadline
                in_burnin = false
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
            push!(lp_tr, logprior(d))
            push!(ll_tr, loglikelihood(d))
            push!(lj_tr, logjoint(d))
            for cn in c_names
                push!(p_traces[cn], deepcopy(d[cn]))
            end
            for tn in t_names
                push!(t_traces[tn], copy(d[tn]))
            end
        end
    end

    wall_s = (time_ns() - start_time_ns) / 1e9
    op_stats = [(operator_name(op), op.stats) for op in ops]
    post = PhyloPosterior(iters, lp_tr, ll_tr, lj_tr, p_traces, t_traces, op_stats)
    return post, step_i, wall_s
end

# ------------------------------------------------------------------------------
# Suite A: 100 Stratified West African Ebola Genomes × 18,996 bp
# ------------------------------------------------------------------------------

function load_suite_ebov100()
    aln = read_fasta(joinpath(EBOV_DIR, "Makona_1610.fasta"), DNAAlphabet())
    dates_aln = [parse_ebov_date(l) for l in aln.taxa]
    good = [i for i in 1:ntaxa(aln) if count(c -> !(c in ('A','C','G','T','a','c','g','t')), aln.sequences[i]) < 0.01 * length(aln.sequences[i])]
    sort!(good; by = i -> dates_aln[i])
    sub = good[unique(round.(Int, range(1, length(good); length = 100)))]
    aln100 = SiteAlignment(aln.taxa[sub], aln.sequences[sub], DNAAlphabet())
    dates100 = dates_aln[sub]
    max_d = maximum(dates100)
    emp100 = empirical_frequencies(aln100; pseudocount = 0.0)

    init_tt = upgma(aln100; tip_dates = dates100)
    sc0 = 1.8 / max(root_height(init_tt), 1e-4)
    for u in (ntips(init_tt)+1):ntotal_nodes(init_tt)
        init_tt.node_heights[u] = max(init_tt.node_heights[u] * sc0,
            maximum(init_tt.node_heights[c] for c in init_tt.children[u]) + 0.01)
    end
    sync_branch_lengths!(init_tt)

    # Load cached 600k BEAST X reference posterior
    ref_bx_log = joinpath(EBOV_ERR_DIR, "ref_bx.log")
    isfile(ref_bx_log) || error("Missing cached BEAST X reference log at $ref_bx_log")
    d_ref = read_tsv_log(ref_bx_log; burnin_frac = 0.30)
    ref_vecs = [
        max_d .- d_ref["treeModel.rootHeight"],
        d_ref["clock.rate"],
        d_ref["kappa"],
        d_ref["alpha"],
        d_ref["constant.popSize"]
    ]
    ref_means = [mean(v) for v in ref_vecs]
    ref_sds   = [std(v) for v in ref_vecs]

    return (
        name = "ebov100",
        aln = aln100,
        dates = dates100,
        max_date = max_d,
        emp_pi = emp100,
        init_tree = init_tt,
        param_names = ["tMRCA", "clock_rate", "kappa", "alpha", "Ne"],
        ref_means = ref_means,
        ref_sds = ref_sds
    )
end

function build_ebov100_dag(suite, rng::AbstractRNG; ne_prior::Symbol = :lognormal, ig_alpha::Float64 = 2.0, ig_beta::Float64 = 3.0, threaded::Bool = true)
    k0 = clamp(exp(2.0 + 0.3 * randn(rng)), 2.0, 30.0)
    a0 = clamp(0.5 * exp(0.3 * randn(rng)), 0.05, 2.0)
    r0 = clamp(0.0012 * exp(0.3 * randn(rng)), 3e-4, 4e-3)
    n0 = clamp(1.5 * exp(0.3 * randn(rng)), 0.3, 10.0)
    tr0 = deepcopy(suite.init_tree)
    sc = clamp(exp(0.15 * randn(rng)), 0.8, 1.3)
    for u in (ntips(tr0)+1):ntotal_nodes(tr0)
        tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
            maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.005)
    end
    sync_branch_lengths!(tr0)

    dag = ModelDAG()
    add_constant!(dag, :pi, suite.emp_pi)
    add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init=k0)
    add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init=a0)
    add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.0012), 0.75); init=r0)
    add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
    add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
    add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
    if ne_prior == :lognormal
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(1.5), 1.0); init=n0)
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=tr0)
    elseif ne_prior == :invgamma
        add_stochastic!(dag, :Ne, Symbol[], _ -> InverseGamma(ig_alpha, ig_beta); init=n0)
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=tr0)
    elseif ne_prior == :collapsed
        add_stochastic!(dag, :tree, Symbol[], _ -> CollapsedConstantCoalescentPrior(ig_alpha, ig_beta); init=tr0)
    else
        error("Unknown ne_prior: $ne_prior")
    end
    add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
        d -> PhyloCTMC(d[:tree], d[:Q]; rate_model=d[:rhas], clock=d[:clock], backend=NativeBackend(threaded=threaded)))
    clamp!(dag, :seq, suite.aln)
    return dag
end

# ------------------------------------------------------------------------------
# Suite B: 20-Taxon Heterochronous Relaxed Clock (HKY85 + UCLN + Coalescent)
# ------------------------------------------------------------------------------

function _simulate_coalescent_tree(n::Int, tip_dates::Vector{Float64}, Ne::Float64, rng::AbstractRNG)
    # Simple backward heterochronous coalescent simulator producing a valid binary TimeTree
    max_d = maximum(tip_dates)
    tip_heights = max_d .- tip_dates
    taxa = [@sprintf("T%02d", i) for i in 1:n]
    ntot = 2 * n - 1
    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    heights = zeros(Float64, ntot)
    for i in 1:n
        heights[i] = tip_heights[i]
    end
    # Sort tips by ascending height (sampling times going backward)
    pending = sort(collect(1:n); by = i -> tip_heights[i])
    active = Int[]
    next_idx = 1
    t = 0.0
    # Internal node slots: allocate bottom-up then remap root to slot n+1!
    int_slots = collect((n + 1):ntot)
    int_ptr = length(int_slots) # fill from ntot down to n+1 so last created (root) is n+1!

    while next_idx <= n || length(active) > 1
        next_tip_h = next_idx <= n ? tip_heights[pending[next_idx]] : Inf
        k = length(active)
        if k < 2
            t = next_tip_h
            while next_idx <= n && tip_heights[pending[next_idx]] <= t + 1e-12
                push!(active, pending[next_idx])
                next_idx += 1
            end
        else
            rate = (0.5 * k * (k - 1)) / Ne
            dt = randexp(rng) / rate
            if t + dt < next_tip_h
                t += dt
                # Coalesce 2 random active lineages
                i1 = rand(rng, 1:length(active))
                u1 = splice!(active, i1)
                i2 = rand(rng, 1:length(active))
                u2 = splice!(active, i2)
                slot = int_slots[int_ptr]; int_ptr -= 1
                heights[slot] = max(t, max(heights[u1], heights[u2]) + 1e-4)
                parent[u1] = slot; parent[u2] = slot
                children[slot] = [u1, u2]
                push!(active, slot)
            else
                t = next_tip_h
                while next_idx <= n && tip_heights[pending[next_idx]] <= t + 1e-12
                    push!(active, pending[next_idx])
                    next_idx += 1
                end
            end
        end
    end
    bl = zeros(Float64, ntot)
    r = n + 1
    for u in 1:ntot
        u == r && continue
        bl[u] = heights[parent[u]] - heights[u]
    end
    tr = TimeTree(n, n - 1, taxa, parent, children, heights, max_d, bl, zeros(Float64, ntot), [Dict{String, Any}() for _ in 1:ntot], trues(ntot))
    sync_branch_lengths!(tr)
    return tr
end

function load_suite_ucln20()
    data_path = joinpath(ABL_DIR, "suite_ucln20_data.jls")
    if isfile(data_path)
        return deserialize(data_path)
    end
    rng = MersenneTwister(202601)
    n = 20
    tip_dates = collect(range(2020.0, 2024.0; length=n))
    tr_true = _simulate_coalescent_tree(n, tip_dates, 2.5, rng)
    ntot = ntotal_nodes(tr_true)
    ucln_mean_true = 0.025
    ucln_sd_true = 0.45
    mu_true = log(ucln_mean_true) - 0.5 * ucln_sd_true^2
    rates_true = rand(rng, LogNormal(mu_true, ucln_sd_true), ntot)
    rates_true[root_node(tr_true)] = ucln_mean_true
    Q_true = HKY85(4.0, [0.30, 0.20, 0.20, 0.30])
    aln = simulate_alignment(tr_true, Q_true, 2000; clock=UCLNClock(rates_true, ucln_mean_true, ucln_sd_true), rng=rng)
    emp_pi = empirical_frequencies(aln; pseudocount=0.0)
    init_tt = upgma(aln; tip_dates=tip_dates)
    sc = 4.0 / max(root_height(init_tt), 1e-4)
    for u in (ntips(init_tt)+1):ntotal_nodes(init_tt)
        init_tt.node_heights[u] = max(init_tt.node_heights[u] * sc,
            maximum(init_tt.node_heights[c] for c in init_tt.children[u]) + 0.02)
    end
    sync_branch_lengths!(init_tt)

    suite = (
        name = "ucln20",
        aln = aln,
        tip_dates = tip_dates,
        emp_pi = emp_pi,
        true_tree = tr_true,
        init_tree = init_tt,
        ig_alpha = 3.0,
        ig_beta = 5.0,
        ucln_sd = ucln_sd_true,
        param_names = ["root_height", "ucln_mean", "kappa", "Ne"]
    )
    serialize(data_path, suite)
    return suite
end

function build_ucln20_dag(suite, rng::AbstractRNG; collapsed::Bool = false, threaded::Bool = false)
    k0 = clamp(4.0 * exp(0.25 * randn(rng)), 1.0, 15.0)
    m0 = clamp(0.025 * exp(0.25 * randn(rng)), 0.005, 0.1)
    n0 = clamp(2.5 * exp(0.25 * randn(rng)), 0.5, 10.0)
    tr0 = deepcopy(suite.init_tree)
    sc = clamp(exp(0.12 * randn(rng)), 0.85, 1.2)
    for u in (ntips(tr0)+1):ntotal_nodes(tr0)
        tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
            maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.01)
    end
    sync_branch_lengths!(tr0)
    ntot = ntotal_nodes(tr0)
    sd_fixed = suite.ucln_sd
    r0 = fill(m0, ntot)

    dag = ModelDAG()
    add_constant!(dag, :pi, suite.emp_pi)
    add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(log(4.0), 0.7); init=k0)
    add_stochastic!(dag, :ucln_mean, Symbol[], _ -> LogNormal(log(0.025), 0.7); init=m0)
    add_stochastic!(dag, :branch_rates, [:ucln_mean],
        d -> begin
            mu = log(d[:ucln_mean]) - 0.5 * sd_fixed^2
            product_distribution(fill(LogNormal(mu, sd_fixed), ntot))
        end; init=r0)
    add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
    add_deterministic!(dag, :clock, [:branch_rates, :ucln_mean], d -> UCLNClock(d[:branch_rates], d[:ucln_mean], sd_fixed))
    if collapsed
        add_stochastic!(dag, :tree, Symbol[], _ -> CollapsedConstantCoalescentPrior(suite.ig_alpha, suite.ig_beta); init=tr0)
    else
        add_stochastic!(dag, :Ne, Symbol[], _ -> InverseGamma(suite.ig_alpha, suite.ig_beta); init=n0)
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=tr0)
    end
    add_stochastic!(dag, :seq, [:tree, :Q, :clock],
        d -> PhyloCTMC(d[:tree], d[:Q]; clock=d[:clock], backend=NativeBackend(threaded=threaded)))
    clamp!(dag, :seq, suite.aln)
    return dag
end

# ------------------------------------------------------------------------------
# Suite C: 12-Taxon Conflicting-Signal / Multimodal Rooted DNA Alignment
# ------------------------------------------------------------------------------

function load_suite_multimodal12()
    data_path = joinpath(ABL_DIR, "suite_multimodal12_data.jls")
    if isfile(data_path)
        return deserialize(data_path)
    end
    rng = MersenneTwister(202602)
    # Construct TWO competing rooted topologies (a classic bimodal chimeric alignment!)
    # Half the sites evolve on Topology 1, half on Topology 2 (rearranged deeper clades)
    # creating genuine multimodal topology posterior with competing clades!
    t1 = read_newick(
        "((((T01:0.12,T02:0.12):0.06,(T03:0.12,T04:0.12):0.06):0.10,(T05:0.18,T06:0.18):0.10):0.15," *
        "(((T07:0.12,T08:0.12):0.06,(T09:0.12,T10:0.12):0.06):0.10,(T11:0.18,T12:0.18):0.10):0.15);";
        rooted=true
    )
    # Topology 2 swaps (T03,T04) with (T09,T10) and re-pairs T05 with T11 -> strong bimodal barrier!
    t2 = read_newick(
        "((((T01:0.12,T02:0.12):0.06,(T09:0.12,T10:0.12):0.06):0.10,(T05:0.18,T11:0.18):0.10):0.15," *
        "(((T07:0.12,T08:0.12):0.06,(T03:0.12,T04:0.12):0.06):0.10,(T06:0.18,T12:0.18):0.10):0.15);";
        rooted=true
    )
    Q = HKY85(3.0, [0.28, 0.22, 0.22, 0.28])
    aln1 = simulate_alignment(t1, Q, 260; clock=StrictClock(0.35), rng=rng)
    aln2 = simulate_alignment(t2, Q, 240; clock=StrictClock(0.35), rng=rng)
    # Concatenate aligned sequences in canonical T01..T12 order
    taxa = [@sprintf("T%02d", i) for i in 1:12]
    m1 = Dict(t => s for (t, s) in zip(aln1.taxa, aln1.sequences))
    m2 = Dict(t => s for (t, s) in zip(aln2.taxa, aln2.sequences))
    seqs = [m1[t] * m2[t] for t in taxa]
    aln = SiteAlignment(taxa, seqs, DNAAlphabet())
    emp_pi = empirical_frequencies(aln; pseudocount=0.0)
    init_tt = upgma(aln)
    sc = 0.45 / max(root_height(init_tt), 1e-4)
    for u in (ntips(init_tt)+1):ntotal_nodes(init_tt)
        init_tt.node_heights[u] = max(init_tt.node_heights[u] * sc,
            maximum(init_tt.node_heights[c] for c in init_tt.children[u]) + 0.005)
    end
    sync_branch_lengths!(init_tt)

    suite = (
        name = "multimodal12",
        aln = aln,
        emp_pi = emp_pi,
        tree1 = t1,
        tree2 = t2,
        init_tree = init_tt,
        ig_alpha = 3.0,
        ig_beta = 1.5,
        param_names = ["root_height", "rate", "kappa", "Ne"]
    )
    serialize(data_path, suite)
    return suite
end

function build_multimodal12_dag(suite, rng::AbstractRNG; collapsed::Bool = false, threaded::Bool = false)
    k0 = clamp(3.0 * exp(0.25 * randn(rng)), 1.0, 12.0)
    r0 = clamp(0.35 * exp(0.25 * randn(rng)), 0.08, 1.5)
    n0 = clamp(0.6 * exp(0.25 * randn(rng)), 0.1, 4.0)
    tr0 = deepcopy(suite.init_tree)
    sc = clamp(exp(0.15 * randn(rng)), 0.8, 1.25)
    for u in (ntips(tr0)+1):ntotal_nodes(tr0)
        tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
            maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.003)
    end
    sync_branch_lengths!(tr0)

    dag = ModelDAG()
    add_constant!(dag, :pi, suite.emp_pi)
    add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(log(3.0), 0.7); init=k0)
    add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.35), 0.7); init=r0)
    add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
    add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
    if collapsed
        add_stochastic!(dag, :tree, Symbol[], _ -> CollapsedConstantCoalescentPrior(suite.ig_alpha, suite.ig_beta); init=tr0)
    else
        add_stochastic!(dag, :Ne, Symbol[], _ -> InverseGamma(suite.ig_alpha, suite.ig_beta); init=n0)
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=tr0)
    end
    add_stochastic!(dag, :seq, [:tree, :Q, :clock],
        d -> PhyloCTMC(d[:tree], d[:Q]; clock=d[:clock], backend=NativeBackend(threaded=threaded)))
    clamp!(dag, :seq, suite.aln)
    return dag
end
