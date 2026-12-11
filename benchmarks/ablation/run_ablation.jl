#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ablation/run_ablation.jl
# Controlled Isolated & Combined Algorithmic Mechanism Ablation Runner
#
# Evaluates Baseline, Mechanisms M1–M6 individually, and structured combinations
# under strict equal wall-clock budgets (including pilot/surrogate/adaptation time)
# across 3 independent random seeds on three benchmark suites:
#   - Suite A (ebov100):     100 stratified West African Ebola genomes × 18,996 bp (8.0 s, 8t)
#   - Suite B (ucln20):      20-taxon heterochronous UCLN relaxed clock × 2,000 bp (5.0 s, 4t)
#   - Suite C (multimodal12): 12-taxon conflicting-signal bimodal rooted DNA × 500 bp (4.0 s, 4t)
#
# Run with:
#   julia -t 8 --project=.worktrees/combined benchmarks/ablation/run_ablation.jl [all|ebov100|ucln20|multimodal12]
# ==============================================================================

include(joinpath(@__DIR__, "suites.jl"))

const SEEDS = [101, 202, 303]

# ------------------------------------------------------------------------------
# Timed Multi-Chain Parallel Controls & Timed NRPT / CCD Drivers
# ------------------------------------------------------------------------------

"""Run `K` independent baseline chains in parallel across Julia threads for `budget_s` wall seconds (compute-matched control for NRPT)."""
function run_timed_parallel_independent(
    dag_fn::Function,
    ops_fn::Function,
    K::Int;
    budget_s::Float64,
    burnin_frac::Float64 = 0.25,
    sample_every::Int = 25,
    rng::AbstractRNG
)
    t0 = time_ns()
    seeds_k = [rand(rng, UInt64) for _ in 1:K]
    posts = Vector{PhyloPosterior}(undef, K)
    steps = zeros(Int, K)
    Threads.@threads :static for k in 1:K
        rk = MersenneTwister(seeds_k[k])
        dk = dag_fn(rk)
        # Disable inner pruning threading so K chains run cleanly on K threads
        for nm in dk.order
            nd = dk.nodes[nm]
            if nd isa StochasticNode && nd.cache isa TreeLikelihoodCache
                nd.cache.threaded = false
            end
        end
        opsk = ops_fn(dk)
        pk, sk, _ = run_timed_mcmc(dk, opsk; budget_s=budget_s, burnin_frac=burnin_frac, sample_every=sample_every, rng=rk, start_time_ns=t0)
        posts[k] = pk
        steps[k] = sk
    end
    wall_s = (time_ns() - t0) / 1e9
    return posts, sum(steps), wall_s
end

"""Run time-boxed Non-Reversible Parallel Tempering (M5) strictly within `budget_s` wall seconds."""
function run_timed_nrpt(
    dag::ModelDAG,
    K::Int;
    budget_s::Float64,
    burnin_frac::Float64 = 0.25,
    n_local::Int = 20,
    beta_min::Float64 = 0.05,
    operators_fn::Union{Nothing, Function} = nothing,
    rng::AbstractRNG
)
    t0 = time_ns()
    ladder = default_temperature_ladder(K; beta_min=beta_min)
    dags = Vector{ModelDAG}(undef, K)
    ops_list = Vector{Vector{AbstractPhyloOperator}}(undef, K)
    cw_list = Vector{Vector{Float64}}(undef, K)
    lp_list = Vector{Vector{Int}}(undef, K)
    la_list = Vector{Vector{Int}}(undef, K)
    rngs = Vector{MersenneTwister}(undef, K)
    rt_state = fill(:none, K)
    rt_state[K] = :cold_start

    for k in 1:K
        dk = deepcopy(dag)
        dk.likelihood_beta = ladder[k]
        for nm in dk.order
            nd = dk.nodes[nm]
            if nd isa StochasticNode && nd.cache isa TreeLikelihoodCache
                nd.cache.threaded = false
            end
        end
        evaluate!(dk; force_full=true)
        dags[k] = dk
        opsk = operators_fn === nothing ? default_operators(dk; continuous_sampler=:MH) : AbstractPhyloOperator[op for op in operators_fn(dk)]
        ops_list[k] = opsk
        w = [operator_weight(op) for op in opsk]
        cw = cumsum(w) ./ sum(w); cw[end] = 1.0
        cw_list[k] = cw
        lp_list[k] = zeros(Int, length(opsk))
        la_list[k] = zeros(Int, length(opsk))
        rngs[k] = MersenneTwister(rand(rng, UInt64))
    end

    c_names = continuous_nodes(dag)
    t_names = tree_nodes(dag)
    iters = Int[]; lp_tr = Float64[]; ll_tr = Float64[]; lj_tr = Float64[]
    p_traces = Dict{Symbol, Vector{Any}}(cn => Any[] for cn in c_names)
    t_traces = Dict{Symbol, Vector{AbstractPhyloTree}}(tn => AbstractPhyloTree[] for tn in t_names)

    adapt_prop = zeros(Int, K - 1); adapt_acc = zeros(Int, K - 1)
    prod_prop = zeros(Int, K - 1); prod_acc = zeros(Int, K - 1)
    round_trips = 0

    burnin_deadline = t0 + UInt64(round(burnin_frac * budget_s * 1e9))
    end_deadline = t0 + UInt64(round(budget_s * 1e9))

    r = 0
    in_burnin = true
    while time_ns() < end_deadline
        r += 1
        if in_burnin && time_ns() >= burnin_deadline
            in_burnin = false
        end

        Threads.@threads :static for k in 1:K
            dk = dags[k]; opsk = ops_list[k]; cwk = cw_list[k]; rk = rngs[k]
            @inbounds for _ in 1:n_local
                idx = min(searchsortedfirst(cwk, rand(rk)), length(opsk))
                step_operator!(opsk[idx], dk, rk)
            end
            if in_burnin && (r % 5 == 0)
                for (j, op) in enumerate(opsk)
                    dp = op.stats.proposed - lp_list[k][j]
                    da = op.stats.accepted - la_list[k][j]
                    if dp >= 10
                        PhyloInference.tune_operator!(op, da / dp)
                        lp_list[k][j] = op.stats.proposed
                        la_list[k][j] = op.stats.accepted
                    end
                end
            end
        end

        start_idx = isodd(r) ? 1 : 2
        for k in start_idx:2:(K - 1)
            ll_lo = loglikelihood(dags[k])
            ll_hi = loglikelihood(dags[k + 1])
            log_alpha = (ladder[k + 1] - ladder[k]) * (ll_lo - ll_hi)
            if in_burnin; adapt_prop[k] += 1; else; prod_prop[k] += 1; end
            if isfinite(log_alpha) && (log_alpha >= 0.0 || log(rand(rng)) < log_alpha)
                dags[k], dags[k + 1] = dags[k + 1], dags[k]
                dags[k].likelihood_beta = ladder[k]
                dags[k + 1].likelihood_beta = ladder[k + 1]
                rt_state[k], rt_state[k + 1] = rt_state[k + 1], rt_state[k]
                if in_burnin; adapt_acc[k] += 1; else; prod_acc[k] += 1; end
            end
        end
        if rt_state[1] == :cold_start; rt_state[1] = :hit_hot; end
        if rt_state[K] == :hit_hot
            !in_burnin && (round_trips += 1)
            rt_state[K] = :cold_start
        elseif rt_state[K] == :none
            rt_state[K] = :cold_start
        end

        if in_burnin && K > 2 && (r % 25 == 0) && all(>=(5), adapt_prop)
            rej = [1.0 - adapt_acc[k] / adapt_prop[k] for k in 1:(K - 1)]
            PhyloInference._adapt_ladder!(ladder, rej)
            for k in 1:K; dags[k].likelihood_beta = ladder[k]; end
            fill!(adapt_prop, 0); fill!(adapt_acc, 0)
        end

        if !in_burnin
            dcold = dags[K]
            push!(iters, r * n_local)
            push!(lp_tr, logprior(dcold)); push!(ll_tr, loglikelihood(dcold)); push!(lj_tr, logjoint(dcold))
            for cn in c_names; push!(p_traces[cn], deepcopy(dcold[cn])); end
            for tn in t_names; push!(t_traces[tn], copy(dcold[tn])); end
        end
    end
    wall_s = (time_ns() - t0) / 1e9
    op_stats = [(operator_name(op), op.stats) for op in ops_list[K]]
    post = PhyloPosterior(iters, lp_tr, ll_tr, lj_tr, p_traces, t_traces, op_stats)
    return post, r * n_local * K, wall_s, round_trips
end

"""Run time-boxed CCD/SBN (M6): spends the burn-in phase collecting pilot trees, fits fixed CCD, then runs production with CCD + local moves strictly inside `budget_s`!"""
function run_timed_ccd(
    dag::ModelDAG,
    base_ops_fn::Function;
    budget_s::Float64,
    burnin_frac::Float64 = 0.25,
    sample_every::Int = 25,
    ccd_weight::Float64 = 8.0,
    rng::AbstractRNG
)
    t0 = time_ns()
    # Phase 1: Burn-in + pilot tree collection (within burnin_frac * budget_s)
    pilot_budget = burnin_frac * budget_s
    ops_pilot = base_ops_fn(dag)
    p_pilot, st_pilot, _ = run_timed_mcmc(
        dag, ops_pilot;
        budget_s = pilot_budget,
        burnin_frac = 0.40, # discard first 40% of pilot as warmup, keep last 60% to fit CCD
        sample_every = max(5, div(sample_every, 2)),
        rng = rng,
        start_time_ns = t0
    )
    pilot_trees = TimeTree[t for t in p_pilot.trees[:tree]]
    # Continue from the last pilot state for production!
    dag_prod = deepcopy(dag)
    if !isempty(pilot_trees)
        copy_into!(dag_prod[:tree], pilot_trees[end])
        for cn in continuous_nodes(dag_prod)
            if haskey(p_pilot.params, cn) && !isempty(p_pilot.params[cn])
                set_value!(dag_prod, cn, deepcopy(p_pilot.params[cn][end]))
            end
        end
        evaluate!(dag_prod; force_full=true)
    end

    # Fit fixed CCD (overhead strictly inside budget_s!) and REUSE tuned pilot operators!
    for op in ops_pilot
        op.stats.proposed = 0
        op.stats.accepted = 0
    end
    ops_prod = ops_pilot
    ccd_acc = 0.0
    if length(pilot_trees) >= 10
        ccd = fit_ccd(pilot_trees; height_scale=1.25, min_sigma=0.25)
        ccd_op = CCDTopologyOperator(:tree, ccd; weight=ccd_weight)
        push!(ops_prod, ccd_op)
    end
    # Phase 2: Production until exact end_deadline (burnin_frac = 0.0 since burn-in already completed!)
    post, st_prod, wall_s = run_timed_mcmc(
        dag_prod, ops_prod;
        budget_s = budget_s,
        burnin_frac = 0.0,
        sample_every = sample_every,
        rng = rng,
        start_time_ns = t0
    )
    for (nm, st) in post.operator_stats
        if occursin("CCD", nm)
            ccd_acc = acceptance_rate(st)
        end
    end
    return post, st_pilot + st_prod, wall_s, ccd_acc
end

# ------------------------------------------------------------------------------
# Metric Evaluation Helpers
# ------------------------------------------------------------------------------

function summarize_scalar_metrics(vecs::Vector{Vector{Float64}}, ref_means::Vector{Float64}, ref_sds::Vector{Float64}, wall_s::Float64)
    z_errs = [(mean(v) - m) / s for (v, m, s) in zip(vecs, ref_means, ref_sds)]
    sd_errs = [abs(std(v) - s) / s for (v, s) in zip(vecs, ref_sds)]
    ess_s = [safe_ess(v) / max(wall_s, 1e-6) for v in vecs]
    return (
        z_rmse = sqrt(mean(z * z for z in z_errs)),
        z_errs = z_errs,
        sd_rel = mean(sd_errs),
        min_ess_s = minimum(ess_s),
        med_ess_s = median(ess_s),
        ess_s = ess_s
    )
end

function extract_ebov_vecs(post::PhyloPosterior, suite; collapsed_prior = nothing)
    trees = TimeTree[t for t in post.trees[:tree]]
    tmrca = suite.max_date .- root_height.(trees)
    rate = Float64.(post.params[:rate])
    kappa = Float64.(post.params[:kappa])
    alpha = Float64.(post.params[:alpha])
    ne = if collapsed_prior !== nothing
        rb = rao_blackwell_Ne_summary(collapsed_prior, trees; rng=MersenneTwister(999))
        rb.draws
    else
        Float64.(post.params[:Ne])
    end
    return [tmrca, rate, kappa, alpha, ne]
end

function extract_ucln_vecs(post::PhyloPosterior, suite; collapsed_prior = nothing)
    trees = TimeTree[t for t in post.trees[:tree]]
    rh = root_height.(trees)
    um = Float64.(post.params[:ucln_mean])
    kap = Float64.(post.params[:kappa])
    ne = if collapsed_prior !== nothing
        rb = rao_blackwell_Ne_summary(collapsed_prior, trees; rng=MersenneTwister(999))
        rb.draws
    else
        Float64.(post.params[:Ne])
    end
    return [rh, um, kap, ne], trees
end

function extract_multi_vecs(post::PhyloPosterior, suite; collapsed_prior = nothing)
    trees = TimeTree[t for t in post.trees[:tree]]
    rh = root_height.(trees)
    rt = Float64.(post.params[:rate])
    kap = Float64.(post.params[:kappa])
    ne = if collapsed_prior !== nothing
        rb = rao_blackwell_Ne_summary(collapsed_prior, trees; rng=MersenneTwister(999))
        rb.draws
    else
        Float64.(post.params[:Ne])
    end
    return [rh, rt, kap, ne], trees
end

function pool_parallel_posts(posts::Vector{PhyloPosterior}, extract_fn::Function, suite; collapsed_prior = nothing)
    all_vecs = [Float64[] for _ in 1:length(suite.param_names)]
    all_trees = TimeTree[]
    per_chain_ess = [Float64[] for _ in 1:length(suite.param_names)]
    for p in posts
        res = extract_fn(p, suite; collapsed_prior=collapsed_prior)
        vecs, trs = res isa Tuple ? res : (res, TimeTree[t for t in p.trees[:tree]])
        for j in eachindex(vecs)
            append!(all_vecs[j], vecs[j])
            push!(per_chain_ess[j], safe_ess(vecs[j]))
        end
        append!(all_trees, trs)
    end
    # Sum independent chain ESSs (exact for independent parallel chains!)
    sum_ess = [sum(e) for e in per_chain_ess]
    return all_vecs, all_trees, sum_ess
end

# ------------------------------------------------------------------------------
# Reference Posterior Builders (Cached in SCRATCH/ablation/)
# ------------------------------------------------------------------------------

function get_or_build_ucln20_ref(suite)
    ref_path = joinpath(ABL_DIR, "ref_ucln20.jls")
    if isfile(ref_path)
        return deserialize(ref_path)
    end
    println("  [Building converged 4-chain reference posterior for Suite B (ucln20)...]")
    K = 4
    posts = Vector{PhyloPosterior}(undef, K)
    Threads.@threads :static for k in 1:K
        rk = MersenneTwister(7000 + k)
        dk = build_ucln20_dag(suite, rk; collapsed=false, threaded=false)
        ops = default_operators(dk; continuous_sampler=:MH, proposal_kernel=:bactrian)
        posts[k] = sample_mcmc(dk; n_iter=100_000, burnin=25_000, thin=50, operators=ops, rng=rk)
    end
    all_vecs, all_trees, sum_ess = pool_parallel_posts(posts, extract_ucln_vecs, suite)
    # Check split Rhat across 4 chains
    rhats = Float64[]
    for j in 1:length(suite.param_names)
        mat = hcat([extract_ucln_vecs(p, suite)[1][j] for p in posts]...)
        push!(rhats, Float64(MCMCDiagnosticTools.rhat(mat)))
    end
    ref = (
        ref_means = [mean(v) for v in all_vecs],
        ref_sds = [std(v) for v in all_vecs],
        ref_cc = clade_credibilities(all_trees),
        rhats = rhats,
        total_ess = sum_ess
    )
    println("  [ucln20 ref converged: max Rhat=$(round(maximum(rhats),digits=4)), min ESS=$(round(minimum(sum_ess),digits=1))]")
    serialize(ref_path, ref)
    return ref
end

function get_or_build_multimodal12_ref(suite)
    ref_path = joinpath(ABL_DIR, "ref_multimodal12.jls")
    if isfile(ref_path)
        return deserialize(ref_path)
    end
    println("  [Building converged tempered reference posterior for Suite C (multimodal12)...]")
    # Run 2 independent 6-chain NRPT replicates and verify clade agreement!
    res1 = sample_nrpt(
        build_multimodal12_dag(suite, MersenneTwister(8001); collapsed=false, threaded=false);
        n_chains=6, n_rounds=5000, n_local=20, burnin_rounds=1000, thin_rounds=2,
        beta_min=0.05, adapt_ladder=true, parallel=true,
        operators_fn = d -> default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian),
        rng=MersenneTwister(8001)
    )
    res2 = sample_nrpt(
        build_multimodal12_dag(suite, MersenneTwister(8002); collapsed=false, threaded=false);
        n_chains=6, n_rounds=5000, n_local=20, burnin_rounds=1000, thin_rounds=2,
        beta_min=0.05, adapt_ladder=true, parallel=true,
        operators_fn = d -> default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian),
        rng=MersenneTwister(8002)
    )
    cc1 = clade_credibilities(TimeTree[t for t in res1.posterior.trees[:tree]])
    cc2 = clade_credibilities(TimeTree[t for t in res2.posterior.trees[:tree]])
    all_c = union(keys(cc1), keys(cc2))
    cc_diff = maximum(abs(get(cc1, c, 0.0) - get(cc2, c, 0.0)) for c in all_c)

    all_vecs, all_trees, sum_ess = pool_parallel_posts([res1.posterior, res2.posterior], extract_multi_vecs, suite)
    n_unc = count(p -> 0.10 <= p <= 0.90, values(clade_credibilities(all_trees)))
    ref = (
        ref_means = [mean(v) for v in all_vecs],
        ref_sds = [std(v) for v in all_vecs],
        ref_cc = clade_credibilities(all_trees),
        cc_rep_max_diff = cc_diff,
        round_trips = res1.round_trips + res2.round_trips,
        n_uncertain_clades = n_unc
    )
    println("  [multimodal12 ref converged: RT=$(ref.round_trips), rep max clade diff=$(round(cc_diff,digits=4)), uncertain clades=$n_unc]")
    serialize(ref_path, ref)
    return ref
end

function get_or_build_ebov_ig_ref(suite)
    ref_path = joinpath(ABL_DIR, "ref_ebov100_ig.jls")
    if isfile(ref_path)
        return deserialize(ref_path)
    end
    println("  [Building InverseGamma(2,3) reference posterior for Suite A exact M2 parity (180k states)...]")
    d = build_ebov100_dag(suite, MersenneTwister(9001); ne_prior=:collapsed, ig_alpha=2.0, ig_beta=3.0)
    ops = default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian)
    post = sample_mcmc(d; n_iter=180_000, burnin=45_000, thin=90, operators=ops, rng=MersenneTwister(9001))
    cp = CollapsedConstantCoalescentPrior(2.0, 3.0)
    vecs = extract_ebov_vecs(post, suite; collapsed_prior=cp)
    ref = (ref_means = [mean(v) for v in vecs], ref_sds = [std(v) for v in vecs])
    serialize(ref_path, ref)
    return ref
end

# ------------------------------------------------------------------------------
# Suite Runners
# ------------------------------------------------------------------------------

function run_suite_ebov100(; budget_s::Float64 = 8.0)
    println("\n" * "="^116)
    println("SUITE A: 100 Stratified West African Ebola Genomes × 18,996 bp (463 patterns) | Budget = $(budget_s)s × $(length(SEEDS)) seeds | Threads = $(Threads.nthreads())")
    println("="^116)
    suite = load_suite_ebov100()
    ref_ig = get_or_build_ebov_ig_ref(suite)
    @printf("  Ref (LogNormal BEAST X 600k): tMRCA=%.3f±%.3f  clock=%.5f±%.5f  kappa=%.2f±%.2f  alpha=%.3f±%.3f  Ne=%.2f±%.2f\n",
        suite.ref_means[1], suite.ref_sds[1], suite.ref_means[2], suite.ref_sds[2],
        suite.ref_means[3], suite.ref_sds[3], suite.ref_means[4], suite.ref_sds[4], suite.ref_means[5], suite.ref_sds[5])
    @printf("  Ref (InvGamma(2,3) 180k)    : tMRCA=%.3f±%.3f  clock=%.5f±%.5f  kappa=%.2f±%.2f  alpha=%.3f±%.3f  Ne=%.2f±%.2f\n",
        ref_ig.ref_means[1], ref_ig.ref_sds[1], ref_ig.ref_means[2], ref_ig.ref_sds[2],
        ref_ig.ref_means[3], ref_ig.ref_sds[3], ref_ig.ref_means[4], ref_ig.ref_sds[4], ref_ig.ref_means[5], ref_ig.ref_sds[5])

    # JIT Warmup (all code paths)
    let
        d = build_ebov100_dag(suite, MersenneTwister(1))
        run_timed_mcmc(d, default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard); budget_s=0.3, rng=MersenneTwister(1))
        run_timed_mcmc(d, default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian); budget_s=0.3, rng=MersenneTwister(1))
        run_timed_mcmc(d, default_operators(d; continuous_sampler=:MH, locally_balanced=true, lb_surrogate=:parsimony); budget_s=0.3, rng=MersenneTwister(1))
        run_timed_mcmc(d, default_operators(d; continuous_sampler=:MH, locally_balanced=true, lb_surrogate=:exact_local); budget_s=0.3, rng=MersenneTwister(1))
        ops_da, _ = wrap_delayed_acceptance(default_operators(d; continuous_sampler=:MH), d; pattern_fraction=0.25)
        run_timed_mcmc(d, ops_da; budget_s=0.3, rng=MersenneTwister(1))
        dc = build_ebov100_dag(suite, MersenneTwister(1); ne_prior=:collapsed)
        run_timed_mcmc(dc, default_operators(dc; continuous_sampler=:MH); budget_s=0.3, rng=MersenneTwister(1))
    end

    configs = [
        ("Base (Standard MH, 8t)",       :base,       :lognormal),
        ("M1: Bactrian + JointUpDown",   :m1,         :lognormal),
        ("M2: Collapsed Coal (vs IG)",   :m2,         :collapsed),
        ("Base-IG (Control for M2)",     :base_ig,    :invgamma),
        ("M3a: LocallyBal (:parsimony)", :m3a,        :lognormal),
        ("M3b: LocallyBal (:exact_loc)", :m3b,        :lognormal),
        ("M4: DelayedAccept (25% pat)",  :m4,         :lognormal),
        ("M5: NRPT (4 chains × 1t)",     :m5,         :lognormal),
        ("Base-4Par (4 ind chains)",     :base_4par,  :lognormal),
        ("M6: CCD/SBN Defensive MH",     :m6,         :lognormal),
        ("Combo M1+M2 (Bac+Collapsed)",  :c_m1_m2,    :collapsed),
        ("Combo M1+M2+M4 (Bac+Col+DA)",  :c_m1_m2_m4, :collapsed),
        ("Combo M1+M3b (Bac+LB_exact)",  :c_m1_m3b,   :lognormal),
    ]

    println()
    @printf("%-30s | %6s | %7s | %8s | %7s | %7s | %8s | %8s | %8s | %s\n",
        "Configuration", "Wall", "z-RMSE", "tMRCA(d)", "ClkErr%", "SD Rel%", "MinESS/s", "MedESS/s", "Steps/s", "Notes")
    println("-"^116)

    cp = CollapsedConstantCoalescentPrior(2.0, 3.0)
    results = []
    for (label, tag, prior_mode) in configs
        rm = prior_mode == :lognormal ? suite.ref_means : ref_ig.ref_means
        rs = prior_mode == :lognormal ? suite.ref_sds   : ref_ig.ref_sds
        z_list = Float64[]; tm_list = Float64[]; ck_list = Float64[]; sd_list = Float64[]
        min_e = Float64[]; med_e = Float64[]; sps_list = Float64[]; wall_list = Float64[]
        notes = ""

        for seed in SEEDS
            rng = MersenneTwister(seed)
            if tag == :m5
                d = build_ebov100_dag(suite, rng; ne_prior=:lognormal)
                post, st, ws, rt = run_timed_nrpt(d, 4; budget_s=budget_s, n_local=25, beta_min=0.10, rng=rng)
                vecs = extract_ebov_vecs(post, suite)
                sm = summarize_scalar_metrics(vecs, rm, rs, ws)
                notes = "RT=$rt"
            elseif tag == :base_4par
                posts, st, ws = run_timed_parallel_independent(
                    rk -> build_ebov100_dag(suite, rk; ne_prior=:lognormal, threaded=false),
                    dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard),
                    4; budget_s=budget_s, sample_every=40, rng=rng
                )
                all_vecs, _, sum_ess = pool_parallel_posts(posts, extract_ebov_vecs, suite)
                sm_raw = summarize_scalar_metrics(all_vecs, rm, rs, ws)
                sm = (z_rmse=sm_raw.z_rmse, z_errs=sm_raw.z_errs, sd_rel=sm_raw.sd_rel,
                      min_ess_s=minimum(sum_ess)/ws, med_ess_s=median(sum_ess)/ws, ess_s=sum_ess./ws)
                vecs = all_vecs
                notes = "4×1t ind"
            elseif tag == :m6
                d = build_ebov100_dag(suite, rng; ne_prior=:lognormal)
                post, st, ws, ccd_ar = run_timed_ccd(d, dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard); budget_s=budget_s, sample_every=40, ccd_weight=6.0, rng=rng)
                vecs = extract_ebov_vecs(post, suite)
                sm = summarize_scalar_metrics(vecs, rm, rs, ws)
                notes = @sprintf("CCD acc=%.1f%%", 100*ccd_ar)
            else
                d = build_ebov100_dag(suite, rng; ne_prior=prior_mode)
                ops = if tag == :base || tag == :base_ig || tag == :m2
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard)
                elseif tag == :m1 || tag == :c_m1_m2
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian)
                elseif tag == :m3a
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard, locally_balanced=true, lb_surrogate=:parsimony)
                elseif tag == :m3b
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard, locally_balanced=true, lb_surrogate=:exact_local)
                elseif tag == :m4
                    wops, ctx = wrap_delayed_acceptance(default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard), d; pattern_fraction=0.25)
                    wops
                elseif tag == :c_m1_m2_m4
                    wops, ctx = wrap_delayed_acceptance(default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian), d; pattern_fraction=0.25)
                    wops
                elseif tag == :c_m1_m3b
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local)
                end
                post, st, ws = run_timed_mcmc(d, ops; budget_s=budget_s, sample_every=40, rng=rng)
                vecs = extract_ebov_vecs(post, suite; collapsed_prior=(prior_mode == :collapsed ? cp : nothing))
                sm = summarize_scalar_metrics(vecs, rm, rs, ws)
                if tag == :m4 || tag == :c_m1_m2_m4
                    tp = sum(op.da_stats.proposed for op in ops if op isa DelayedAcceptanceOperator)
                    ts1 = sum(op.da_stats.stage1_passed for op in ops if op isa DelayedAcceptanceOperator)
                    notes = @sprintf("S1filt=%.0f%%", 100 * (1 - ts1 / max(tp, 1)))
                end
            end
            push!(z_list, sm.z_rmse)
            push!(tm_list, abs(mean(vecs[1]) - rm[1]) * 365.25)
            push!(ck_list, 100.0 * abs(mean(vecs[2]) - rm[2]) / rm[2])
            push!(sd_list, 100.0 * sm.sd_rel)
            push!(min_e, sm.min_ess_s)
            push!(med_e, sm.med_ess_s)
            push!(sps_list, st / ws)
            push!(wall_list, ws)
        end
        @printf("%-30s | %5.2fs | %7.3f | %6.1f d | %6.2f%% | %6.1f%% | %8.2f | %8.2f | %8.0f | %s\n",
            label, mean(wall_list), mean(z_list), mean(tm_list), mean(ck_list), mean(sd_list),
            mean(min_e), mean(med_e), mean(sps_list), notes)
        push!(results, (label=label, z_rmse=mean(z_list), z_sd=std(z_list), tmrca_d=mean(tm_list),
            clk_pct=mean(ck_list), sd_rel=mean(sd_list), min_ess_s=mean(min_e), med_ess_s=mean(med_e), sps=mean(sps_list), notes=notes))
    end
    return results
end

function run_suite_ucln20(; budget_s::Float64 = 5.0)
    println("\n" * "="^122)
    println("SUITE B: 20-Taxon Heterochronous UCLN Relaxed Clock × 2,000 bp | Budget = $(budget_s)s × $(length(SEEDS)) seeds | Threads = $(Threads.nthreads())")
    println("="^122)
    suite = load_suite_ucln20()
    ref = get_or_build_ucln20_ref(suite)
    @printf("  Ref (4×100k converged): root_h=%.3f±%.3f  ucln_mean=%.4f±%.4f  kappa=%.2f±%.2f  Ne=%.2f±%.2f  (max Rhat=%.3f)\n",
        ref.ref_means[1], ref.ref_sds[1], ref.ref_means[2], ref.ref_sds[2],
        ref.ref_means[3], ref.ref_sds[3], ref.ref_means[4], ref.ref_sds[4], maximum(ref.rhats))

    # JIT warmup
    let
        d = build_ucln20_dag(suite, MersenneTwister(1))
        run_timed_mcmc(d, default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard); budget_s=0.25, rng=MersenneTwister(1))
        run_timed_mcmc(d, default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian); budget_s=0.25, rng=MersenneTwister(1))
    end

    configs = [
        ("Base (Standard MH, 1 chain)",   :base,       false),
        ("M1a: Bactrian ONLY (noCoord)",  :m1_nocoord, false),
        ("M1: Bactrian + CoordHR + UD",   :m1,         false),
        ("M2: Collapsed Coalescent",      :m2,         true),
        ("M3a: LocallyBal (:parsimony)",  :m3a,        false),
        ("M3b: LocallyBal (:exact_loc)",  :m3b,        false),
        ("M4: DelayedAccept (25% pat)",   :m4,         false),
        ("Base-4Par (4 ind chains)",      :base_4par,  false),
        ("M5: NRPT (4 chains parallel)",  :m5,         false),
        ("M6: CCD/SBN Defensive MH",      :m6,         false),
        ("Combo M1+M2 (Bac+Coord+Col)",   :c_m1_m2,    true),
        ("Combo M1+M2+M3b",               :c_m1_m2_m3, true),
        ("Combo M1+M2+M5 (Bac+Col+NRPT)", :c_m1_m2_m5, true),
    ]

    println()
    @printf("%-30s | %6s | %7s | %7s | %8s | %8s | %8s | %8s | %8s | %s\n",
        "Configuration", "Wall", "z-RMSE", "SD Rel%", "CladeRMS", "TopoESSs", "MinESS/s", "MedESS/s", "Steps/s", "Notes")
    println("-"^122)

    cp = CollapsedConstantCoalescentPrior(suite.ig_alpha, suite.ig_beta)
    results = []
    for (label, tag, is_col) in configs
        z_l = Float64[]; sd_l = Float64[]; cr_l = Float64[]; te_l = Float64[]
        mine_l = Float64[]; mede_l = Float64[]; sps_l = Float64[]; w_l = Float64[]
        notes = ""
        for seed in SEEDS
            rng = MersenneTwister(seed)
            if tag == :m5 || tag == :c_m1_m2_m5
                d = build_ucln20_dag(suite, rng; collapsed=is_col, threaded=false)
                ofn = tag == :c_m1_m2_m5 ?
                    (dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:bactrian)) :
                    (dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard))
                post, st, ws, rt = run_timed_nrpt(d, 4; budget_s=budget_s, n_local=20, beta_min=0.10, operators_fn=ofn, rng=rng)
                vecs, trs = extract_ucln_vecs(post, suite; collapsed_prior=(is_col ? cp : nothing))
                sm = summarize_scalar_metrics(vecs, ref.ref_means, ref.ref_sds, ws)
                cm = compute_clade_metrics(trs, ref.ref_cc, ws)
                notes = "RT=$rt"
            elseif tag == :base_4par
                posts, st, ws = run_timed_parallel_independent(
                    rk -> build_ucln20_dag(suite, rk; collapsed=false, threaded=false),
                    dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard),
                    4; budget_s=budget_s, sample_every=30, rng=rng
                )
                all_vecs, all_trs, sum_ess = pool_parallel_posts(posts, extract_ucln_vecs, suite)
                sm_raw = summarize_scalar_metrics(all_vecs, ref.ref_means, ref.ref_sds, ws)
                sm = (z_rmse=sm_raw.z_rmse, sd_rel=sm_raw.sd_rel, min_ess_s=minimum(sum_ess)/ws, med_ess_s=median(sum_ess)/ws)
                cm = compute_clade_metrics(all_trs, ref.ref_cc, ws)
                notes = "4×1t ind"
            elseif tag == :m6
                d = build_ucln20_dag(suite, rng; collapsed=false, threaded=false)
                post, st, ws, ccd_ar = run_timed_ccd(d, dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard); budget_s=budget_s, sample_every=30, ccd_weight=6.0, rng=rng)
                vecs, trs = extract_ucln_vecs(post, suite)
                sm = summarize_scalar_metrics(vecs, ref.ref_means, ref.ref_sds, ws)
                cm = compute_clade_metrics(trs, ref.ref_cc, ws)
                notes = @sprintf("CCD=%.1f%%", 100*ccd_ar)
            else
                d = build_ucln20_dag(suite, rng; collapsed=is_col, threaded=false)
                ops = if tag == :base || tag == :m2
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard)
                elseif tag == :m1_nocoord
                    filter(op -> !(op isa CoordinatedHeightRateOperator), default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian))
                elseif tag == :m1 || tag == :c_m1_m2
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian)
                elseif tag == :m3a
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard, locally_balanced=true, lb_surrogate=:parsimony)
                elseif tag == :m3b
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard, locally_balanced=true, lb_surrogate=:exact_local)
                elseif tag == :m4
                    wops, _ = wrap_delayed_acceptance(default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard), d; pattern_fraction=0.25)
                    wops
                elseif tag == :c_m1_m2_m3
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local)
                end
                post, st, ws = run_timed_mcmc(d, ops; budget_s=budget_s, sample_every=30, rng=rng)
                vecs, trs = extract_ucln_vecs(post, suite; collapsed_prior=(is_col ? cp : nothing))
                sm = summarize_scalar_metrics(vecs, ref.ref_means, ref.ref_sds, ws)
                cm = compute_clade_metrics(trs, ref.ref_cc, ws)
                if tag == :m4
                    tp = sum(op.da_stats.proposed for op in ops if op isa DelayedAcceptanceOperator)
                    ts1 = sum(op.da_stats.stage1_passed for op in ops if op isa DelayedAcceptanceOperator)
                    notes = @sprintf("S1filt=%.0f%%", 100 * (1 - ts1 / max(tp, 1)))
                end
            end
            push!(z_l, sm.z_rmse); push!(sd_l, 100.0 * sm.sd_rel)
            push!(cr_l, cm.clade_rmse); push!(te_l, cm.topo_ess_s)
            push!(mine_l, sm.min_ess_s); push!(mede_l, sm.med_ess_s)
            push!(sps_l, st / ws); push!(w_l, ws)
        end
        @printf("%-30s | %5.2fs | %7.3f | %6.1f%% | %8.4f | %8.2f | %8.2f | %8.2f | %8.0f | %s\n",
            label, mean(w_l), mean(z_l), mean(sd_l), mean(cr_l), mean(te_l),
            mean(mine_l), mean(mede_l), mean(sps_l), notes)
        push!(results, (label=label, z_rmse=mean(z_l), sd_rel=mean(sd_l), clade_rmse=mean(cr_l),
            topo_ess_s=mean(te_l), min_ess_s=mean(mine_l), med_ess_s=mean(mede_l), sps=mean(sps_l), notes=notes))
    end
    return results
end

function run_suite_multimodal12(; budget_s::Float64 = 4.0)
    println("\n" * "="^122)
    println("SUITE C: 12-Taxon Conflicting-Signal Bimodal Rooted DNA × 500 bp | Budget = $(budget_s)s × $(length(SEEDS)) seeds | Threads = $(Threads.nthreads())")
    println("="^122)
    suite = load_suite_multimodal12()
    ref = get_or_build_multimodal12_ref(suite)
    @printf("  Ref (2×6-chain NRPT): root_h=%.3f±%.3f  rate=%.3f±%.3f  kappa=%.2f±%.2f  Ne=%.2f±%.2f | uncertain clades=%d | rep clade diff=%.4f\n",
        ref.ref_means[1], ref.ref_sds[1], ref.ref_means[2], ref.ref_sds[2],
        ref.ref_means[3], ref.ref_sds[3], ref.ref_means[4], ref.ref_sds[4], ref.n_uncertain_clades, ref.cc_rep_max_diff)

    configs = [
        ("Base (Standard MH, 1 chain)",   :base,         false),
        ("Base-4Par (4 ind chains)",      :base_4par,    false),
        ("M1: Bactrian + JointUpDown",    :m1,           false),
        ("M2: Collapsed Coalescent",      :m2,           true),
        ("M3a: LocallyBal (:parsimony)",  :m3a,          false),
        ("M3b: LocallyBal (:exact_loc)",  :m3b,          false),
        ("M4: DelayedAccept (25% pat)",   :m4,           false),
        ("M5: NRPT (4 chains DEO)",       :m5,           false),
        ("M6: CCD/SBN Defensive MH",      :m6,           false),
        ("Combo M1+M3b+M6 (Bac+LB+CCD)",  :c_m1_m3_m6,   false),
        ("Combo M1+M3b+M5 (Bac+LB+NRPT)", :c_m1_m3_m5,   false),
        ("Combo M1+M2+M3b+M5 (AllTop)",   :c_all,        true),
    ]

    println()
    @printf("%-30s | %6s | %8s | %8s | %8s | %7s | %8s | %8s | %8s | %s\n",
        "Configuration", "Wall", "CladeRMS", "MaxClErr", "TopoESSs", "z-RMSE", "MinESS/s", "MedESS/s", "Steps/s", "Notes")
    println("-"^122)

    cp = CollapsedConstantCoalescentPrior(suite.ig_alpha, suite.ig_beta)
    results = []
    for (label, tag, is_col) in configs
        z_l = Float64[]; cr_l = Float64[]; cmx_l = Float64[]; te_l = Float64[]
        mine_l = Float64[]; mede_l = Float64[]; sps_l = Float64[]; w_l = Float64[]
        notes = ""
        for seed in SEEDS
            rng = MersenneTwister(seed)
            if tag == :m5 || tag == :c_m1_m3_m5 || tag == :c_all
                d = build_multimodal12_dag(suite, rng; collapsed=is_col, threaded=false)
                ofn = if tag == :m5
                    dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard)
                else
                    dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local)
                end
                post, st, ws, rt = run_timed_nrpt(d, 4; budget_s=budget_s, n_local=15, beta_min=0.05, operators_fn=ofn, rng=rng)
                vecs, trs = extract_multi_vecs(post, suite; collapsed_prior=(is_col ? cp : nothing))
                sm = summarize_scalar_metrics(vecs, ref.ref_means, ref.ref_sds, ws)
                cm = compute_clade_metrics(trs, ref.ref_cc, ws)
                notes = "RT=$rt, uniq=$(cm.n_unique_topos)"
            elseif tag == :base_4par
                posts, st, ws = run_timed_parallel_independent(
                    rk -> build_multimodal12_dag(suite, rk; collapsed=false, threaded=false),
                    dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard),
                    4; budget_s=budget_s, sample_every=20, rng=rng
                )
                all_vecs, all_trs, sum_ess = pool_parallel_posts(posts, extract_multi_vecs, suite)
                sm_raw = summarize_scalar_metrics(all_vecs, ref.ref_means, ref.ref_sds, ws)
                sm = (z_rmse=sm_raw.z_rmse, min_ess_s=minimum(sum_ess)/ws, med_ess_s=median(sum_ess)/ws)
                cm = compute_clade_metrics(all_trs, ref.ref_cc, ws)
                notes = "4×1t, uniq=$(cm.n_unique_topos)"
            elseif tag == :m6 || tag == :c_m1_m3_m6
                d = build_multimodal12_dag(suite, rng; collapsed=false, threaded=false)
                ofn = tag == :m6 ?
                    (dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard)) :
                    (dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local))
                post, st, ws, ccd_ar = run_timed_ccd(d, ofn; budget_s=budget_s, sample_every=20, ccd_weight=10.0, rng=rng)
                vecs, trs = extract_multi_vecs(post, suite)
                sm = summarize_scalar_metrics(vecs, ref.ref_means, ref.ref_sds, ws)
                cm = compute_clade_metrics(trs, ref.ref_cc, ws)
                notes = @sprintf("CCD=%.1f%%, u=%d", 100*ccd_ar, cm.n_unique_topos)
            else
                d = build_multimodal12_dag(suite, rng; collapsed=is_col, threaded=false)
                ops = if tag == :base || tag == :m2
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard)
                elseif tag == :m1
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian)
                elseif tag == :m3a
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard, locally_balanced=true, lb_surrogate=:parsimony)
                elseif tag == :m3b
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard, locally_balanced=true, lb_surrogate=:exact_local)
                elseif tag == :m4
                    wops, _ = wrap_delayed_acceptance(default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard), d; pattern_fraction=0.25)
                    wops
                end
                post, st, ws = run_timed_mcmc(d, ops; budget_s=budget_s, sample_every=20, rng=rng)
                vecs, trs = extract_multi_vecs(post, suite; collapsed_prior=(is_col ? cp : nothing))
                sm = summarize_scalar_metrics(vecs, ref.ref_means, ref.ref_sds, ws)
                cm = compute_clade_metrics(trs, ref.ref_cc, ws)
                notes = "uniq=$(cm.n_unique_topos)"
            end
            push!(z_l, sm.z_rmse); push!(cr_l, cm.clade_rmse); push!(cmx_l, cm.clade_max_err); push!(te_l, cm.topo_ess_s)
            push!(mine_l, sm.min_ess_s); push!(mede_l, sm.med_ess_s)
            push!(sps_l, st / ws); push!(w_l, ws)
        end
        @printf("%-30s | %5.2fs | %8.4f | %8.4f | %8.2f | %7.3f | %8.2f | %8.2f | %8.0f | %s\n",
            label, mean(w_l), mean(cr_l), mean(cmx_l), mean(te_l), mean(z_l),
            mean(mine_l), mean(mede_l), mean(sps_l), notes)
        push!(results, (label=label, clade_rmse=mean(cr_l), clade_max=mean(cmx_l), topo_ess_s=mean(te_l),
            z_rmse=mean(z_l), min_ess_s=mean(mine_l), med_ess_s=mean(mede_l), sps=mean(sps_l), notes=notes))
    end
    return results
end

function main()
    target = isempty(ARGS) ? "all" : ARGS[1]
    if target in ("all", "ebov100")
        run_suite_ebov100(; budget_s = 8.0)
    elseif target == "ebov100_rest"
        run_suite_ebov100_rest(; budget_s = 8.0)
    end
    if target in ("all", "ucln20")
        run_suite_ucln20(; budget_s = 5.0)
    end
    if target in ("all", "multimodal12")
        run_suite_multimodal12(; budget_s = 4.0)
    elseif target == "multimodal12_ccd"
        run_suite_multimodal12_ccd(; budget_s = 4.0)
    end
end

function run_suite_ebov100_rest(; budget_s::Float64 = 8.0)
    println("\n" * "="^116)
    println("SUITE A (Remaining Configs + 16s Burned-In Check): 100 Ebola Genomes × 18,996 bp | Threads = $(Threads.nthreads())")
    println("="^116)
    suite = load_suite_ebov100()
    ref_ig = get_or_build_ebov_ig_ref(suite)
    cp = CollapsedConstantCoalescentPrior(2.0, 3.0)

    # JIT warmup
    let
        d = build_ebov100_dag(suite, MersenneTwister(1))
        run_timed_mcmc(d, default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian); budget_s=0.3, rng=MersenneTwister(1))
    end

    @printf("%-30s | %6s | %7s | %8s | %7s | %7s | %8s | %8s | %8s | %s\n",
        "Configuration", "Wall", "z-RMSE", "tMRCA(d)", "ClkErr%", "SD Rel%", "MinESS/s", "MedESS/s", "Steps/s", "Notes")
    println("-"^116)

    rest_configs = [
        ("Base-4Par (4 ind chains)",     :base_4par,  :lognormal, budget_s),
        ("M6: CCD/SBN Defensive MH",     :m6,         :lognormal, budget_s),
        ("Combo M1+M2 (Bac+Collapsed)",  :c_m1_m2,    :collapsed, budget_s),
        ("Combo M1+M2+M4 (Bac+Col+DA)",  :c_m1_m2_m4, :collapsed, budget_s),
        ("Combo M1+M3b (Bac+LB_exact)",  :c_m1_m3b,   :lognormal, budget_s),
        ("Base (16s budget, 8t)",        :base,       :lognormal, 16.0),
        ("M1: Bactrian (16s, 8t)",       :m1,         :lognormal, 16.0),
        ("Combo M1+M2 (16s, vs IG)",     :c_m1_m2,    :collapsed, 16.0),
    ]
    for (label, tag, prior_mode, b_s) in rest_configs
        rm = prior_mode == :lognormal ? suite.ref_means : ref_ig.ref_means
        rs = prior_mode == :lognormal ? suite.ref_sds   : ref_ig.ref_sds
        z_list = Float64[]; tm_list = Float64[]; ck_list = Float64[]; sd_list = Float64[]
        min_e = Float64[]; med_e = Float64[]; sps_list = Float64[]; wall_list = Float64[]
        notes = ""
        for seed in SEEDS
            rng = MersenneTwister(seed)
            if tag == :base_4par
                posts, st, ws = run_timed_parallel_independent(
                    rk -> build_ebov100_dag(suite, rk; ne_prior=:lognormal, threaded=false),
                    dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard),
                    4; budget_s=b_s, sample_every=40, rng=rng
                )
                all_vecs, _, sum_ess = pool_parallel_posts(posts, extract_ebov_vecs, suite)
                sm_raw = summarize_scalar_metrics(all_vecs, rm, rs, ws)
                sm = (z_rmse=sm_raw.z_rmse, sd_rel=sm_raw.sd_rel, min_ess_s=minimum(sum_ess)/ws, med_ess_s=median(sum_ess)/ws)
                vecs = all_vecs
                notes = "4×1t ind"
            elseif tag == :m6
                d = build_ebov100_dag(suite, rng; ne_prior=:lognormal)
                post, st, ws, ccd_ar = run_timed_ccd(d, dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard); budget_s=b_s, sample_every=40, ccd_weight=6.0, rng=rng)
                vecs = extract_ebov_vecs(post, suite)
                sm = summarize_scalar_metrics(vecs, rm, rs, ws)
                notes = @sprintf("CCD acc=%.1f%%", 100*ccd_ar)
            else
                d = build_ebov100_dag(suite, rng; ne_prior=prior_mode)
                ops = if tag == :base
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:standard)
                elseif tag == :m1 || tag == :c_m1_m2
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian)
                elseif tag == :c_m1_m2_m4
                    wops, _ = wrap_delayed_acceptance(default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian), d; pattern_fraction=0.25)
                    wops
                elseif tag == :c_m1_m3b
                    default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local)
                end
                post, st, ws = run_timed_mcmc(d, ops; budget_s=b_s, sample_every=40, rng=rng)
                vecs = extract_ebov_vecs(post, suite; collapsed_prior=(prior_mode == :collapsed ? cp : nothing))
                sm = summarize_scalar_metrics(vecs, rm, rs, ws)
                if tag == :c_m1_m2_m4
                    tp = sum(op.da_stats.proposed for op in ops if op isa DelayedAcceptanceOperator)
                    ts1 = sum(op.da_stats.stage1_passed for op in ops if op isa DelayedAcceptanceOperator)
                    notes = @sprintf("S1filt=%.0f%%", 100 * (1 - ts1 / max(tp, 1)))
                end
            end
            push!(z_list, sm.z_rmse); push!(tm_list, abs(mean(vecs[1]) - rm[1]) * 365.25)
            push!(ck_list, 100.0 * abs(mean(vecs[2]) - rm[2]) / rm[2]); push!(sd_list, 100.0 * sm.sd_rel)
            push!(min_e, sm.min_ess_s); push!(med_e, sm.med_ess_s); push!(sps_list, st / ws); push!(wall_list, ws)
        end
        @printf("%-30s | %5.2fs | %7.3f | %6.1f d | %6.2f%% | %6.1f%% | %8.2f | %8.2f | %8.0f | %s\n",
            label, mean(wall_list), mean(z_list), mean(tm_list), mean(ck_list), mean(sd_list),
            mean(min_e), mean(med_e), mean(sps_list), notes)
    end
end

function run_suite_multimodal12_ccd(; budget_s::Float64 = 4.0)
    println("\n" * "="^122)
    println("SUITE C (M6 Re-Check with Fixed Pilot-Operator Reuse): 12-Taxon Bimodal DNA | Budget = $(budget_s)s × 3 seeds")
    println("="^122)
    suite = load_suite_multimodal12()
    ref = get_or_build_multimodal12_ref(suite)
    @printf("%-30s | %6s | %8s | %8s | %8s | %7s | %8s | %8s | %8s | %s\n",
        "Configuration", "Wall", "CladeRMS", "MaxClErr", "TopoESSs", "z-RMSE", "MinESS/s", "MedESS/s", "Steps/s", "Notes")
    println("-"^122)
    for (label, tag) in [
        ("M6: CCD/SBN (tuned reuse)",     :m6),
        ("Combo M1+M3b+M6 (tuned reuse)", :c_m1_m3_m6),
    ]
        z_l = Float64[]; cr_l = Float64[]; cmx_l = Float64[]; te_l = Float64[]
        mine_l = Float64[]; mede_l = Float64[]; sps_l = Float64[]; w_l = Float64[]
        notes = ""
        for seed in SEEDS
            rng = MersenneTwister(seed)
            d = build_multimodal12_dag(suite, rng; collapsed=false, threaded=false)
            ofn = tag == :m6 ?
                (dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:standard)) :
                (dk -> default_operators(dk; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local))
            post, st, ws, ccd_ar = run_timed_ccd(d, ofn; budget_s=budget_s, sample_every=20, ccd_weight=10.0, rng=rng)
            vecs, trs = extract_multi_vecs(post, suite)
            sm = summarize_scalar_metrics(vecs, ref.ref_means, ref.ref_sds, ws)
            cm = compute_clade_metrics(trs, ref.ref_cc, ws)
            notes = @sprintf("CCD=%.1f%%, u=%d", 100*ccd_ar, cm.n_unique_topos)
            push!(z_l, sm.z_rmse); push!(cr_l, cm.clade_rmse); push!(cmx_l, cm.clade_max_err); push!(te_l, cm.topo_ess_s)
            push!(mine_l, sm.min_ess_s); push!(mede_l, sm.med_ess_s); push!(sps_l, st / ws); push!(w_l, ws)
        end
        @printf("%-30s | %5.2fs | %8.4f | %8.4f | %8.2f | %7.3f | %8.2f | %8.2f | %8.0f | %s\n",
            label, mean(w_l), mean(cr_l), mean(cmx_l), mean(te_l), mean(z_l),
            mean(mine_l), mean(mede_l), mean(sps_l), notes)
    end
end

main()
