# ==============================================================================
# src/inference/nrpt.jl
# Mechanism M5 (Spec §6.1):
# Non-Reversible Parallel Tempering (Syed et al. 2022, JRSS-B).
#
# Runs K tempered chains targeting π_β(x) ∝ p(x) L(x)^β on 0 <= β_1 < ... < β_K = 1
# with independent per-chain ModelDAGs and RNG streams in parallel across Julia
# threads, coupled via deterministic alternating even-odd O(1) pointer swaps.
# Includes burn-in temperature ladder adaptation (frozen before production) and
# exact cold->hot->cold round-trip diagnostics.
# ==============================================================================

"""
    NRPTResult

Output container from [`sample_nrpt`](@ref), wrapping the cold-chain
[`PhyloPosterior`](@ref) (exact target `β = 1.0`) together with tempering
diagnostics (temperature ladder, adjacent swap rates, round trips, communication barrier).
"""
struct NRPTResult
    posterior::PhyloPosterior
    betas::Vector{Float64}
    swap_rates::Vector{Float64}
    round_trips::Int
    communication_barrier::Float64
    n_rounds::Int
    n_local_steps::Int
end

"""
    default_temperature_ladder(K::Int; beta_min::Float64 = 0.05, power::Float64 = 3.0)

Construct a geometric/power-spaced inverse temperature ladder of length `K` from
`beta_min` (hottest, index 1) to `1.0` (cold target, index `K`).
"""
function default_temperature_ladder(K::Int; beta_min::Float64 = 0.05, power::Float64 = 3.0)::Vector{Float64}
    K >= 2 || error("NRPT requires at least K >= 2 chains")
    (0.0 <= beta_min < 1.0) || error("beta_min must satisfy 0 <= beta_min < 1")
    u = range(0.0, 1.0; length=K)
    betas = beta_min .+ (1.0 - beta_min) .* (collect(u) .^ power)
    betas[1] = beta_min
    betas[end] = 1.0
    return betas
end

"""Adapt intermediate inverse temperatures β_2..β_{K-1} to equalize adjacent rejection rates (Syed et al. 2022)."""
function _adapt_ladder!(betas::Vector{Float64}, rej_rates::Vector{Float64})
    K = length(betas)
    K <= 2 && return betas
    # Cumulative barrier Λ(β_k) = sum_{j=1}^{k-1} r_j (monotone piecewise linear)
    eps_r = 1e-3
    r = clamp.(rej_rates, eps_r, 1.0 - eps_r)
    cum_lam = zeros(Float64, K)
    for k in 2:K
        cum_lam[k] = cum_lam[k - 1] + r[k - 1]
    end
    total_lam = cum_lam[end]
    total_lam <= 1e-9 && return betas

    new_betas = copy(betas)
    for k in 2:(K - 1)
        target_lam = total_lam * (k - 1) / (K - 1)
        # Invert piecewise-linear cum_lam(beta)
        j = searchsortedfirst(cum_lam, target_lam)
        j = clamp(j, 2, K)
        lam_lo, lam_hi = cum_lam[j - 1], cum_lam[j]
        frac = lam_hi > lam_lo ? (target_lam - lam_lo) / (lam_hi - lam_lo) : 0.5
        new_betas[k] = betas[j - 1] + frac * (betas[j] - betas[j - 1])
    end
    # Ensure strict monotonicity and endpoints
    new_betas[1] = betas[1]
    new_betas[end] = 1.0
    for k in 2:(K - 1)
        new_betas[k] = clamp(new_betas[k], new_betas[k - 1] + 1e-5, 1.0 - 1e-5 * (K - k))
    end
    copyto!(betas, new_betas)
    return betas
end

function _set_dag_threaded!(dag::ModelDAG, threaded::Bool)
    for name in dag.order
        nd = dag.nodes[name]
        if nd isa StochasticNode && (nd.cache isa TreeLikelihoodCache || nd.cache isa SiteRepeatLikelihoodCache || nd.cache isa Float32TreeLikelihoodCache)
            nd.cache.threaded = threaded
        end
    end
end

"""
    sample_nrpt(dag::ModelDAG;
                n_chains::Int = 4,
                n_rounds::Int = 1000,
                n_local::Int = 20,
                burnin_rounds::Int = 250,
                thin_rounds::Int = 1,
                betas::Union{Nothing, Vector{Float64}} = nothing,
                beta_min::Float64 = 0.05,
                adapt_ladder::Bool = true,
                continuous_sampler::Symbol = :MH,
                include_topology::Bool = true,
                operators_fn = nothing,
                parallel::Bool = true,
                rng::AbstractRNG = Random.default_rng()) -> NRPTResult

Run Non-Reversible Parallel Tempering (DEO schedule, Syed et al. 2022) on `dag`.
Returns an [`NRPTResult`](@ref) whose `.posterior` contains exact cold-chain
(`β = 1.0`) samples.
"""
function sample_nrpt(
    dag::ModelDAG;
    n_chains::Int = 4,
    n_rounds::Int = 1000,
    n_local::Int = 20,
    burnin_rounds::Int = 250,
    thin_rounds::Int = 1,
    betas::Union{Nothing, Vector{Float64}} = nothing,
    beta_min::Float64 = 0.05,
    adapt_ladder::Bool = true,
    continuous_sampler::Symbol = :MH,
    include_topology::Bool = true,
    operators_fn::Union{Nothing, Function} = nothing,
    temper_lorentz::Bool = true,
    parallel::Bool = true,
    rng::AbstractRNG = Random.default_rng()
)
    K = betas === nothing ? n_chains : length(betas)
    K >= 2 || error("NRPT requires at least 2 chains")
    ladder = betas === nothing ? default_temperature_ladder(K; beta_min=beta_min) : copy(betas)
    ladder[end] == 1.0 || error("Cold chain (last beta) must equal 1.0")
    issorted(ladder) || error("Temperature ladder must be sorted ascending")

    # Build K completely isolated chains (independent ModelDAG, operators, and RNG streams)
    dags = Vector{ModelDAG}(undef, K)
    ops_list = Vector{Vector{AbstractPhyloOperator}}(undef, K)
    cum_w_list = Vector{Vector{Float64}}(undef, K)
    last_prop_list = Vector{Vector{Int}}(undef, K)
    last_acc_list = Vector{Vector{Int}}(undef, K)
    rngs = Vector{MersenneTwister}(undef, K)
    # Round-trip index tracking: :cold_start = started at K moving down, :hit_hot = reached 1 moving back up
    rt_state = fill(:none, K)
    rt_state[K] = :cold_start

    for k in 1:K
        dk = deepcopy(dag)
        dk.likelihood_beta = ladder[k]
        # Avoid nested thread contention when parallelizing across chains!
        if parallel && Threads.nthreads() > 1
            _set_dag_threaded!(dk, false)
        end
        evaluate!(dk; force_full=true)
        dags[k] = dk
        ops_k = operators_fn === nothing ?
            default_operators(dk; continuous_sampler=continuous_sampler, include_topology=include_topology) :
            AbstractPhyloOperator[op for op in operators_fn(dk)]
        if temper_lorentz
            for op in ops_k
                if op isa LorentzSPROperator
                    op.beta *= ladder[k]
                end
            end
        end
        ops_list[k] = ops_k
        w = [operator_weight(op) for op in ops_k]
        cw = cumsum(w) ./ sum(w)
        cw[end] = 1.0
        cum_w_list[k] = cw
        last_prop_list[k] = zeros(Int, length(ops_k))
        last_acc_list[k] = zeros(Int, length(ops_k))
        rngs[k] = MersenneTwister(rand(rng, UInt64))
    end

    # Swap telemetry (production & burn-in adaptation windows)
    prod_swap_prop = zeros(Int, K - 1)
    prod_swap_acc = zeros(Int, K - 1)
    adapt_swap_prop = zeros(Int, K - 1)
    adapt_swap_acc = zeros(Int, K - 1)
    round_trips = 0

    c_names = continuous_nodes(dag)
    t_names = tree_nodes(dag)
    iters = Int[]
    lp_tr = Float64[]
    ll_tr = Float64[]
    lj_tr = Float64[]
    p_traces = Dict{Symbol, Vector{Any}}(cn => Any[] for cn in c_names)
    t_traces = Dict{Symbol, Vector{AbstractPhyloTree}}(tn => AbstractPhyloTree[] for tn in t_names)

    adapt_interval = max(20, div(burnin_rounds, 5))

    for r in 1:n_rounds
        in_burnin = (r <= burnin_rounds)

        # 1. Local exploration on all K chains (parallel across threads!)
        if parallel && Threads.nthreads() > 1
            Threads.@threads :static for k in 1:K
                dk = dags[k]
                opsk = ops_list[k]
                cwk = cum_w_list[k]
                rngk = rngs[k]
                @inbounds for _ in 1:n_local
                    u = rand(rngk)
                    idx = min(searchsortedfirst(cwk, u), length(opsk))
                    step_operator!(opsk[idx], dk, rngk)
                end
                if in_burnin && (r % 5 == 0)
                    lp_k = last_prop_list[k]
                    la_k = last_acc_list[k]
                    for (j, op) in enumerate(opsk)
                        dp = op.stats.proposed - lp_k[j]
                        da = op.stats.accepted - la_k[j]
                        if dp >= 10
                            tune_operator!(op, da / dp)
                            lp_k[j] = op.stats.proposed
                            la_k[j] = op.stats.accepted
                        end
                    end
                end
            end
        else
            for k in 1:K
                dk = dags[k]
                opsk = ops_list[k]
                cwk = cum_w_list[k]
                rngk = rngs[k]
                @inbounds for _ in 1:n_local
                    u = rand(rngk)
                    idx = min(searchsortedfirst(cwk, u), length(opsk))
                    step_operator!(opsk[idx], dk, rngk)
                end
                if in_burnin && (r % 5 == 0)
                    lp_k = last_prop_list[k]
                    la_k = last_acc_list[k]
                    for (j, op) in enumerate(opsk)
                        dp = op.stats.proposed - lp_k[j]
                        da = op.stats.accepted - la_k[j]
                        if dp >= 10
                            tune_operator!(op, da / dp)
                            lp_k[j] = op.stats.proposed
                            la_k[j] = op.stats.accepted
                        end
                    end
                end
            end
        end

        # 2. Deterministic Even-Odd (DEO) Non-Reversible Swap Sweep
        start_idx = isodd(r) ? 1 : 2
        for k in start_idx:2:(K - 1)
            ll_lo = loglikelihood(dags[k])
            ll_hi = loglikelihood(dags[k + 1])
            log_alpha = (ladder[k + 1] - ladder[k]) * (ll_lo - ll_hi)
            if in_burnin
                adapt_swap_prop[k] += 1
            else
                prod_swap_prop[k] += 1
            end
            if isfinite(log_alpha) && (log_alpha >= 0.0 || log(rand(rng)) < log_alpha)
                # O(1) state swap between temperature slots k and k+1
                dags[k], dags[k + 1] = dags[k + 1], dags[k]
                dags[k].likelihood_beta = ladder[k]
                dags[k + 1].likelihood_beta = ladder[k + 1]
                rt_state[k], rt_state[k + 1] = rt_state[k + 1], rt_state[k]
                if in_burnin
                    adapt_swap_acc[k] += 1
                else
                    prod_swap_acc[k] += 1
                end
            end
        end

        # Track round trips (cold K -> hot 1 -> cold K)
        if rt_state[1] == :cold_start
            rt_state[1] = :hit_hot
        end
        if rt_state[K] == :hit_hot
            if !in_burnin
                round_trips += 1
            end
            rt_state[K] = :cold_start
        elseif rt_state[K] == :none
            rt_state[K] = :cold_start
        end

        # 3. Burn-in temperature ladder adaptation (frozen strictly at burnin_rounds!)
        if in_burnin && adapt_ladder && K > 2 && (r % adapt_interval == 0) && r < burnin_rounds
            if all(>=(5), adapt_swap_prop)
                rej = [1.0 - adapt_swap_acc[k] / adapt_swap_prop[k] for k in 1:(K - 1)]
                _adapt_ladder!(ladder, rej)
                for k in 1:K
                    dags[k].likelihood_beta = ladder[k]
                end
                fill!(adapt_swap_prop, 0)
                fill!(adapt_swap_acc, 0)
            end
        end

        # 4. Record cold-chain (β = 1.0) sample after burn-in
        if !in_burnin && ((r - burnin_rounds) % thin_rounds == 0)
            dcold = dags[K]
            push!(iters, r * n_local)
            push!(lp_tr, logprior(dcold))
            push!(ll_tr, loglikelihood(dcold))
            push!(lj_tr, logjoint(dcold))
            for cn in c_names
                push!(p_traces[cn], deepcopy(dcold[cn]))
            end
            for tn in t_names
                push!(t_traces[tn], copy(dcold[tn]))
            end
        end
    end

    swap_rates = [prod_swap_prop[k] > 0 ? prod_swap_acc[k] / prod_swap_prop[k] : 0.0 for k in 1:(K - 1)]
    barrier = sum(1.0 - sr for sr in swap_rates)
    op_stats = [(operator_name(op), op.stats) for op in ops_list[K]]
    post = PhyloPosterior(iters, lp_tr, ll_tr, lj_tr, p_traces, t_traces, op_stats)
    return NRPTResult(post, ladder, swap_rates, round_trips, barrier, n_rounds, n_local)
end
