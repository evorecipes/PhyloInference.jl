# ==============================================================================
# src/inference/checkpoint_and_sbc.jl
# 1. Atomic MCMC Checkpointing & Resume (RevBayes `checkpointFile` / `initializeFromCheckpoint`)
# 2. Pluggable Convergence Stopping Rules (`MinESSRule`, `RhatRule`, `MaxTimeRule`,
#    RevBayes `stoppingRule/*`)
# 3. Simulation-Based Calibration (`run_sbc`, Talts et al. 2018 / Cook et al. 2006 /
#    RevBayes `validationAnalysis`)
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Atomic Checkpointing & Resume
# ------------------------------------------------------------------------------

"""Serializable snapshot of an in-progress MCMC chain (state, operator stats, traces, and RNG) for atomic checkpointing and resume."""
struct MCMCCheckpoint
    step::Int
    param_values::Dict{Symbol, Any}
    tree_values::Dict{Symbol, AbstractPhyloTree}
    operator_stats::Vector{OperatorStats}
    iters::Vector{Int}
    lp_tr::Vector{Float64}
    ll_tr::Vector{Float64}
    lj_tr::Vector{Float64}
    p_traces::Dict{Symbol, Vector{Any}}
    t_traces::Dict{Symbol, Vector{AbstractPhyloTree}}
    rng_state::Any
end

"""
    save_checkpoint(path::AbstractString, ckpt::MCMCCheckpoint)

Atomically serialize an [`MCMCCheckpoint`](@ref) to `path` via temporary file + `mv`.
"""
function save_checkpoint(path::AbstractString, ckpt::MCMCCheckpoint)
    tmp = string(path, ".tmp.", getpid())
    mkpath(dirname(abspath(path)))
    open(tmp, "w") do io
        Serialization.serialize(io, ckpt)
    end
    mv(tmp, path; force = true)
    return path
end

"""Load a previously saved [`MCMCCheckpoint`](@ref) from `path`."""
function load_checkpoint(path::AbstractString)::MCMCCheckpoint
    return open(Serialization.deserialize, path, "r")::MCMCCheckpoint
end

# ------------------------------------------------------------------------------
# 2. Convergence Stopping Rules
# ------------------------------------------------------------------------------

abstract type AbstractStoppingRule end

"""Stop MCMC once the minimum bulk ESS across monitored scalar parameters reaches `min_ess`."""
struct MinESSRule <: AbstractStoppingRule
    min_ess::Float64
    check_every::Int
    min_samples::Int
    MinESSRule(min_ess::Real; check_every::Int = 200, min_samples::Int = 40) =
        new(Float64(min_ess), check_every, min_samples)
end

"""Stop MCMC once wall-clock elapsed time reaches `max_seconds`."""
struct MaxTimeRule <: AbstractStoppingRule
    max_seconds::Float64
    check_every::Int
    MaxTimeRule(max_seconds::Real; check_every::Int = 50) =
        new(Float64(max_seconds), check_every)
end

"""Stop MCMC once split-R̂ (first half vs second half) across all scalar parameters is `<= max_rhat`."""
struct RhatRule <: AbstractStoppingRule
    max_rhat::Float64
    check_every::Int
    min_samples::Int
    RhatRule(max_rhat::Real = 1.05; check_every::Int = 200, min_samples::Int = 60) =
        new(Float64(max_rhat), check_every, min_samples)
end

function _check_stopping_rule(
    rule::MaxTimeRule,
    step_i::Int,
    t0_ns::UInt64,
    p_traces::Dict{Symbol, Vector{Any}},
    lj_tr::Vector{Float64}
)::Bool
    (step_i % rule.check_every == 0) || return false
    return ((time_ns() - t0_ns) / 1e9) >= rule.max_seconds
end

function _scalar_trace_vectors(p_traces::Dict{Symbol, Vector{Any}}, lj_tr::Vector{Float64})
    vecs = Vector{Float64}[]
    !isempty(lj_tr) && push!(vecs, lj_tr)
    for (_, vals) in p_traces
        if !isempty(vals) && vals[1] isa Real
            push!(vecs, Float64[Float64(v) for v in vals])
        end
    end
    return vecs
end

function _check_stopping_rule(
    rule::MinESSRule,
    step_i::Int,
    t0_ns::UInt64,
    p_traces::Dict{Symbol, Vector{Any}},
    lj_tr::Vector{Float64}
)::Bool
    (step_i % rule.check_every == 0 && length(lj_tr) >= rule.min_samples) || return false
    vecs = _scalar_trace_vectors(p_traces, lj_tr)
    isempty(vecs) && return false
    for v in vecs
        e = try
            MCMCDiagnosticTools.ess(v)
        catch
            0.0
        end
        (!isfinite(e) || e < rule.min_ess) && return false
    end
    return true
end

function _check_stopping_rule(
    rule::RhatRule,
    step_i::Int,
    t0_ns::UInt64,
    p_traces::Dict{Symbol, Vector{Any}},
    lj_tr::Vector{Float64}
)::Bool
    (step_i % rule.check_every == 0 && length(lj_tr) >= rule.min_samples) || return false
    vecs = _scalar_trace_vectors(p_traces, lj_tr)
    isempty(vecs) && return false
    for v in vecs
        n = length(v)
        h = n ÷ 2
        h >= 10 || return false
        mat = hcat(v[1:h], v[(n - h + 1):n])
        rh = try
            MCMCDiagnosticTools.rhat(mat)
        catch
            Inf
        end
        (!isfinite(rh) || rh > rule.max_rhat) && return false
    end
    return true
end

# ------------------------------------------------------------------------------
# 3. Simulation-Based Calibration (`run_sbc`, RevBayes `validationAnalysis`)
# ------------------------------------------------------------------------------

"""
    SBCResult

Summary of Simulation-Based Calibration (Talts et al. 2018; Cook et al. 2006;
RevBayes `validationAnalysis`):
- `n_replicates`: number of prior-draw → simulate → infer replicates
- `param_names`: calibrated scalar parameter symbols
- `ranks`: `Dict{Symbol, Vector{Int}}` rank of true value within posterior draws (`0:n_draws`)
- `coverage_50`, `coverage_90`: empirical 50% and 90% central credible-interval coverage
- `ci_bounds_50`, `ci_bounds_90`: exact 95% binomial acceptance intervals for calibrated coverage
- `passed`: `true` if all parameters' 50% and 90% coverages fall within binomial bounds
"""
struct SBCResult
    n_replicates::Int
    n_draws::Int
    param_names::Vector{Symbol}
    ranks::Dict{Symbol, Vector{Int}}
    coverage_50::Dict{Symbol, Float64}
    coverage_90::Dict{Symbol, Float64}
    ci_bounds_50::Tuple{Float64, Float64}
    ci_bounds_90::Tuple{Float64, Float64}
    passed::Bool
end

"""
    run_sbc(build_replicate::Function; n_replicates = 50, n_iter = 1000,
            burnin = 250, thin = 5, continuous_sampler = :MH,
            include_topology = true, alpha_binom = 0.01,
            rng = MersenneTwister(42)) -> SBCResult

Run Simulation-Based Calibration (mirroring RevBayes `validationAnalysis`).
`build_replicate(rng)` must return a `NamedTuple` with fields:
- `dag::ModelDAG`: model with simulated data already clamped
- `truth::Dict{Symbol, Float64}`: true prior-drawn scalar parameter values
- (optional) `operators`: custom operator vector (defaults to `default_operators`).
"""
function run_sbc(
    build_replicate::Function;
    n_replicates::Int = 50,
    n_iter::Int = 1000,
    burnin::Int = 250,
    thin::Int = 5,
    continuous_sampler::Symbol = :MH,
    include_topology::Bool = true,
    alpha_binom::Float64 = 0.01,
    rng::AbstractRNG = MersenneTwister(42)
)::SBCResult
    n_replicates >= 5 || error("run_sbc requires n_replicates >= 5")
    ranks = Dict{Symbol, Vector{Int}}()
    in_50 = Dict{Symbol, Int}()
    in_90 = Dict{Symbol, Int}()
    pnames = Symbol[]
    n_draws_ref = 0

    for rep in 1:n_replicates
        rep_rng = MersenneTwister(rand(rng, UInt64))
        spec = build_replicate(rep_rng)
        dag = spec.dag::ModelDAG
        truth = spec.truth::Dict{Symbol, Float64}
        ops = haskey(spec, :operators) ? spec.operators : nothing

        if rep == 1
            pnames = sort!(collect(keys(truth)))
            for p in pnames
                ranks[p] = Int[]
                in_50[p] = 0
                in_90[p] = 0
            end
        end

        post = sample_mcmc(
            dag;
            n_iter = n_iter,
            burnin = burnin,
            thin = thin,
            continuous_sampler = continuous_sampler,
            include_topology = include_topology,
            operators = ops,
            rng = rep_rng
        )
        n_draws_ref = nsamples(post)

        for p in pnames
            t_val = truth[p]
            draws = Float64[Float64(v) for v in post.params[p]]
            rk = count(x -> x < t_val, draws)
            push!(ranks[p], rk)
            q25, q75 = quantile(draws, (0.25, 0.75))
            q05, q95 = quantile(draws, (0.05, 0.95))
            if q25 <= t_val <= q75
                in_50[p] += 1
            end
            if q05 <= t_val <= q95
                in_90[p] += 1
            end
        end
    end

    cov_50 = Dict{Symbol, Float64}(p => in_50[p] / n_replicates for p in pnames)
    cov_90 = Dict{Symbol, Float64}(p => in_90[p] / n_replicates for p in pnames)

    # Exact binomial calibration bounds at (1 - alpha_binom) level
    b50 = Binomial(n_replicates, 0.50)
    b90 = Binomial(n_replicates, 0.90)
    lo50 = quantile(b50, alpha_binom / 2) / n_replicates
    hi50 = quantile(b50, 1.0 - alpha_binom / 2) / n_replicates
    lo90 = quantile(b90, alpha_binom / 2) / n_replicates
    hi90 = quantile(b90, 1.0 - alpha_binom / 2) / n_replicates

    all_ok = true
    for p in pnames
        if !(lo50 <= cov_50[p] <= hi50) || !(lo90 <= cov_90[p] <= hi90)
            all_ok = false
        end
    end

    return SBCResult(
        n_replicates, n_draws_ref, pnames, ranks,
        cov_50, cov_90, (lo50, hi50), (lo90, hi90), all_ok
    )
end
