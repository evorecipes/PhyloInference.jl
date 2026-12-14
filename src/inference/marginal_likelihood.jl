# ==============================================================================
# src/inference/marginal_likelihood.jl
# Marginal likelihood estimation matching RevBayes `powerPosterior`,
# `steppingStoneSampler`, and `pathSampler` (Xie et al. 2011; Lartillot &
# Philippe 2006), plus stationary block-bootstrap standard errors and free
# TI/SS extraction from `NRPTResult`.
# ==============================================================================

"""
    PowerPosteriorResult

Output of [`power_posterior`](@ref) storing the inverse-temperature schedule
`betas` (sorted ascending `0 = β_1 < ... < β_K = 1`), per-stone sampled
untempered log-likelihoods `stone_logliks[k]`, and elapsed wall-clock seconds.
"""
struct PowerPosteriorResult
    betas::Vector{Float64}
    stone_logliks::Vector{Vector{Float64}}
    elapsed_sec::Float64
end

"""
    beta_power_schedule(n_stones::Int; alpha::Float64 = 0.3) -> Vector{Float64}

Standard Xie et al. (2011) / RevBayes Beta(α, 1) quantile power-posterior schedule
`β_k = ((k - 1) / (n_stones - 1))^(1 / alpha)` from `0.0` to `1.0`.
"""
function beta_power_schedule(n_stones::Int; alpha::Float64 = 0.3)::Vector{Float64}
    n_stones >= 2 || error("beta_power_schedule requires n_stones >= 2")
    alpha > 0 || error("alpha must be > 0")
    inv_a = 1.0 / alpha
    return Float64[((k - 1) / (n_stones - 1))^inv_a for k in 1:n_stones]
end

"""
    read_power_posterior_file(path::AbstractString) -> (betas, stone_logliks)

Read a RevBayes `powerPosterior` tab-delimited output file (columns `beta` and
`likelihood`, e.g. `plesio_plio.out`) into sorted `(betas, stone_logliks)`.
"""
function read_power_posterior_file(path::AbstractString)
    lines = readlines(path)
    isempty(lines) && error("Empty power posterior file: $path")
    hdr = lowercase.(strip.(split(lines[1], '\t')))
    b_col = findfirst(x -> x == "beta" || x == "power", hdr)
    l_col = findfirst(==("likelihood"), hdr)
    (b_col !== nothing && l_col !== nothing) ||
        error("Expected 'power'/'beta' and 'likelihood' columns in $path, got $hdr")

    buckets = Dict{Float64, Vector{Float64}}()
    for line in lines[2:end]
        s = strip(line)
        isempty(s) && continue
        parts = split(s, '\t')
        length(parts) >= max(b_col, l_col) || continue
        b = parse(Float64, parts[b_col])
        ll = parse(Float64, parts[l_col])
        if !haskey(buckets, b)
            buckets[b] = Float64[]
        end
        push!(buckets[b], ll)
    end
    betas = sort!(collect(keys(buckets)))
    stone_lls = Vector{Float64}[buckets[b] for b in betas]
    return (betas = betas, stone_logliks = stone_lls)
end

# Stationary block bootstrap (Politis & Romano 1994) matching RevBayes bootstrapped SE
function _stationary_block_bootstrap(x::Vector{Float64}, rng::AbstractRNG; block_len::Float64 = 0.0)::Vector{Float64}
    n = length(x)
    n <= 1 && return copy(x)
    L = block_len > 0.0 ? block_len : max(1.0, cbrt(Float64(n)))
    p_restart = 1.0 / L
    out = Vector{Float64}(undef, n)
    idx = rand(rng, 1:n)
    @inbounds for i in 1:n
        out[i] = x[idx]
        if rand(rng) < p_restart
            idx = rand(rng, 1:n)
        else
            idx = (idx == n) ? 1 : (idx + 1)
        end
    end
    return out
end

function _ss_point_estimate(betas::Vector{Float64}, stone_lls::Vector{Vector{Float64}})::Float64
    K = length(betas)
    K >= 2 || error("Need at least 2 stones for stepping-stone estimation")
    log_z = 0.0
    @inbounds for k in 1:(K - 1)
        db = betas[k + 1] - betas[k]
        lls = stone_lls[k]
        isempty(lls) && error("Empty sample vector at stone $k")
        m = maximum(lls)
        acc = 0.0
        for v in lls
            acc += exp(db * (v - m))
        end
        log_z += db * m + log(acc / length(lls))
    end
    return log_z
end

function _ps_point_estimate(betas::Vector{Float64}, stone_lls::Vector{Vector{Float64}})::Float64
    K = length(betas)
    K >= 2 || error("Need at least 2 stones for path-sampling estimation")
    means = Float64[mean(stone_lls[k]) for k in 1:K]
    log_z = 0.0
    @inbounds for k in 1:(K - 1)
        log_z += 0.5 * (betas[k + 1] - betas[k]) * (means[k] + means[k + 1])
    end
    return log_z
end

"""
    stepping_stone_marginal_likelihood(betas, stone_logliks; n_boot = 200, rng = Random.default_rng())
    stepping_stone_marginal_likelihood(res::PowerPosteriorResult; ...)

Compute the Xie et al. (2011) Stepping-Stone (SS) log marginal likelihood estimate
and stationary block-bootstrap standard error (`(log_marginal, se)`).
Matches RevBayes `steppingStoneSampler`.
"""
function stepping_stone_marginal_likelihood(
    betas::AbstractVector{<:Real},
    stone_logliks::AbstractVector{<:AbstractVector{<:Real}};
    n_boot::Int = 200,
    rng::AbstractRNG = Random.default_rng()
)
    ord = sortperm(Float64.(betas))
    bs = Float64[betas[i] for i in ord]
    slls = Vector{Float64}[Float64.(stone_logliks[i]) for i in ord]
    est = _ss_point_estimate(bs, slls)
    se = if n_boot > 1
        boot_vals = Vector{Float64}(undef, n_boot)
        for b in 1:n_boot
            b_slls = Vector{Float64}[_stationary_block_bootstrap(slls[k], rng) for k in eachindex(slls)]
            boot_vals[b] = _ss_point_estimate(bs, b_slls)
        end
        std(boot_vals)
    else
        0.0
    end
    return (log_marginal = est, se = se)
end

stepping_stone_marginal_likelihood(res::PowerPosteriorResult; kwargs...) =
    stepping_stone_marginal_likelihood(res.betas, res.stone_logliks; kwargs...)

"""
    path_sampling_marginal_likelihood(betas, stone_logliks; n_boot = 200, rng = Random.default_rng())
    path_sampling_marginal_likelihood(res::PowerPosteriorResult; ...)

Compute the Lartillot & Philippe (2006) Path-Sampling / Thermodynamic Integration
(PS/TI) log marginal likelihood estimate and stationary block-bootstrap SE
(`(log_marginal, se)`). Matches RevBayes `pathSampler`.
"""
function path_sampling_marginal_likelihood(
    betas::AbstractVector{<:Real},
    stone_logliks::AbstractVector{<:AbstractVector{<:Real}};
    n_boot::Int = 200,
    rng::AbstractRNG = Random.default_rng()
)
    ord = sortperm(Float64.(betas))
    bs = Float64[betas[i] for i in ord]
    slls = Vector{Float64}[Float64.(stone_logliks[i]) for i in ord]
    est = _ps_point_estimate(bs, slls)
    se = if n_boot > 1
        boot_vals = Vector{Float64}(undef, n_boot)
        for b in 1:n_boot
            b_slls = Vector{Float64}[_stationary_block_bootstrap(slls[k], rng) for k in eachindex(slls)]
            boot_vals[b] = _ps_point_estimate(bs, b_slls)
        end
        std(boot_vals)
    else
        0.0
    end
    return (log_marginal = est, se = se)
end

path_sampling_marginal_likelihood(res::PowerPosteriorResult; kwargs...) =
    path_sampling_marginal_likelihood(res.betas, res.stone_logliks; kwargs...)

"""
    power_posterior(dag::ModelDAG; n_stones = 16, alpha = 0.3, betas = nothing,
                    burnin_global = 200, burnin_stone = 100, n_iter_stone = 300,
                    thin = 2, continuous_sampler = :MH, operators = nothing,
                    rng = Random.default_rng()) -> PowerPosteriorResult

Run a sequential power-posterior MCMC sweep across inverse temperatures `β ∈ [0, 1]`
(warm-starting from `β = 1` down to `β = 0`, matching RevBayes `powerPosterior`).
For `β = 0`, evaluates the untempered log-likelihood only at thinned sample points
so MCMC steps under the prior remain fast!
"""
function power_posterior(
    dag::ModelDAG;
    n_stones::Int = 16,
    alpha::Float64 = 0.3,
    betas::Union{Nothing, AbstractVector{<:Real}} = nothing,
    burnin_global::Int = 200,
    burnin_stone::Int = 100,
    n_iter_stone::Int = 300,
    thin::Int = 2,
    continuous_sampler::Symbol = :MH,
    include_topology::Bool = true,
    operators::Union{Nothing, AbstractVector{<:AbstractPhyloOperator}} = nothing,
    rng::AbstractRNG = Random.default_rng()
)::PowerPosteriorResult
    t0 = time_ns()
    bs = betas === nothing ? beta_power_schedule(n_stones; alpha = alpha) : sort!(Float64.(betas))
    K = length(bs)
    stone_lls = [Float64[] for _ in 1:K]

    work_dag = deepcopy(dag)
    old_beta = work_dag.likelihood_beta
    ops = operators === nothing ?
        default_operators(work_dag; continuous_sampler = continuous_sampler, include_topology = include_topology) :
        AbstractPhyloOperator[deepcopy(op) for op in operators]

    # Global burnin at posterior (beta = 1.0)
    work_dag.likelihood_beta = 1.0
    evaluate!(work_dag; force_full = true)
    if burnin_global > 0
        sample_mcmc(work_dag; operators = ops, n_iter = burnin_global, burnin = burnin_global, thin = 1, rng = rng)
    end

    # Sweep stones from beta = 1 down to beta = 0 (warm-starting each stone from the previous!)
    for k in K:-1:1
        b = bs[k]
        work_dag.likelihood_beta = b
        evaluate!(work_dag; force_full = true)
        post_k = sample_mcmc(
            work_dag;
            operators = ops,
            n_iter = burnin_stone + n_iter_stone,
            burnin = burnin_stone,
            thin = thin,
            rng = rng
        )
        if b > 0.0
            stone_lls[k] = copy(post_k.loglikelihood)
        else
            lls_0 = Vector{Float64}(undef, length(post_k.iterations))
            c_names = continuous_nodes(work_dag)
            t_names = tree_nodes(work_dag)
            work_dag.likelihood_beta = 1.0
            for s in eachindex(post_k.iterations)
                for cn in c_names
                    set_value!(work_dag, cn, deepcopy(post_k.params[cn][s]))
                end
                for tn in t_names
                    set_value!(work_dag, tn, copy(post_k.trees[tn][s]))
                end
                evaluate!(work_dag; force_full = true)
                lls_0[s] = loglikelihood(work_dag)
            end
            stone_lls[k] = lls_0
        end
    end

    work_dag.likelihood_beta = old_beta
    return PowerPosteriorResult(bs, stone_lls, (time_ns() - t0) / 1e9)
end

"""
    nrpt_marginal_likelihood(res::NRPTResult; n_boot = 200, rng = Random.default_rng())

Extract both Stepping-Stone and Path-Sampling log marginal likelihoods directly
from a completed [`NRPTResult`](@ref) (when `res.betas` spans `[0, 1]`).
"""
function nrpt_marginal_likelihood(res::NRPTResult; n_boot::Int = 200, rng::AbstractRNG = Random.default_rng())
    ss = stepping_stone_marginal_likelihood(res.betas, res.chain_logliks; n_boot = n_boot, rng = rng)
    ps = path_sampling_marginal_likelihood(res.betas, res.chain_logliks; n_boot = n_boot, rng = rng)
    return (ss = ss, ps = ps)
end
