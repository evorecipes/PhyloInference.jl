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
        n_tot = length(lls)
        n_tot >= 1 || error("Empty sample vector at stone $k")
        # Preserve -Inf entries (legitimate zero-likelihood W = 0 draws) as weight 0 in numerator
        # while retaining full denominator n_tot to avoid upward -log Pr(W > 0) bias.
        m = -Inf
        for v in lls
            if isnan(v)
                return NaN
            elseif isfinite(v) && v > m
                m = v
            end
        end
        isfinite(m) || return -Inf
        acc = 0.0
        for v in lls
            if isfinite(v)
                acc += exp(db * (v - m))
            end
        end
        acc > 0.0 || return -Inf
        log_z += db * m + log(acc / n_tot)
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
        sample_mcmc(work_dag; operators = ops, n_iter = burnin_global, burnin = burnin_global, thin = 1, rng = rng, _force_deterministic = true)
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
            rng = rng,
            _force_deterministic = true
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

# ------------------------------------------------------------------------------
# Multi-Fidelity Thermodynamic Marginal Likelihoods (Surrogate SS + PF Bridge)
# ------------------------------------------------------------------------------

"""
    MultiFidelityMarginalLikelihoodResult

Result container from [`multifidelity_marginal_likelihood`](@ref), decomposing the
exact marginal likelihood of a dual-fidelity model (`AbstractDualFidelityTreePrior`,
e.g. `MGPPrior`) into:
- `log_z_exact = log_z_surr + log_bridge`
- `se_exact = sqrt(se_surr^2 + se_bridge^2)`
- `bridge_method`: `:is2_psis` (single-stage IS²/PSIS when Pareto `k̂ < 0.7`) or
  `:annealed_pf` (multi-stone tempered DA-PMMH bridge along `γ ∈ [0, 1]`).
"""
struct MultiFidelityMarginalLikelihoodResult
    log_z_exact::Float64
    se_exact::Float64
    log_z_surr::Float64
    se_surr::Float64
    log_bridge::Float64
    se_bridge::Float64
    bridge_method::Symbol
    pareto_k::Float64
    tau2::Float64
    ess_is::Float64
    bridge_gammas::Vector{Float64}
    surrogate_power_posterior::PowerPosteriorResult
    elapsed_sec::Float64
end

# Tempered reference-tree prior for generalized stepping-stone Stage A:
#   log p_β(T | θ) = (1 - β) * log q(T) + β * log s(T | θ),
# ensuring β = 0 targets normalized a(θ) q(T) (log Z(0) = log ∫ q(T) dT = 0) even when
# s(T | θ) is unnormalized (e.g., `:flat` surrogate, sampling-inclusive MGP, or case_data).
struct _TemperedRefTreePrior{P<:AbstractTreePrior, Q<:AbstractTreePrior} <: AbstractTreePrior
    target::P
    ref::Q
    beta_ref::Base.RefValue{Float64}
end

supports_ad_params(::_TemperedRefTreePrior) = false
supports_tree_hmc(::_TemperedRefTreePrior) = false

function tree_logpdf(p::_TemperedRefTreePrior, tree::TimeTree)
    b = p.beta_ref[]
    lq = tree_logpdf(p.ref, tree)
    isfinite(lq) || return -Inf
    b == 0.0 && return lq
    ls = tree_logpdf(p.target, tree)
    isfinite(ls) || return -Inf
    return (1.0 - b) * lq + b * ls
end

function _power_posterior_with_ref_tree(
    dag::ModelDAG,
    tn::Symbol,
    ref_prior::AbstractTreePrior;
    n_stones::Int,
    alpha::Float64,
    burnin_global::Int,
    burnin_stone::Int,
    n_iter_stone::Int,
    thin::Int,
    include_topology::Bool,
    rng::AbstractRNG
)::PowerPosteriorResult
    t0 = time_ns()
    bs = beta_power_schedule(n_stones; alpha = alpha)
    K = length(bs)
    stone_lls = [Float64[] for _ in 1:K]

    work_dag = deepcopy(dag)
    beta_ref = Ref(1.0)
    tnd = work_dag.nodes[tn]::StochasticNode
    orig_dist_fn = tnd.dist_fn
    tnd.dist_fn = dst -> _TemperedRefTreePrior(orig_dist_fn(dst), ref_prior, beta_ref)
    tnd.dirty = true
    work_dag.likelihood_beta = 1.0
    evaluate!(work_dag; force_full = true)

    ops = default_operators(work_dag; continuous_sampler = :MH, include_topology = include_topology)
    if burnin_global > 0
        sample_mcmc(work_dag; operators = ops, n_iter = burnin_global, burnin = burnin_global, thin = 1, rng = rng, _force_deterministic = true)
    end

    for k in K:-1:1
        b = bs[k]
        beta_ref[] = b
        work_dag.likelihood_beta = b
        tnd.dirty = true
        evaluate!(work_dag; force_full = true)
        if burnin_stone > 0
            sample_mcmc(work_dag; operators = ops, n_iter = burnin_stone, burnin = burnin_stone, thin = 1, rng = rng, _force_deterministic = true)
        end
        n_ops = length(ops)
        cw = cumsum(Float64[op.weight for op in ops])
        cw ./= cw[end]
        lls_k = stone_lls[k]
        sizehint!(lls_k, cld(n_iter_stone, thin))
        for step in 1:n_iter_stone
            u = rand(rng)
            idx = min(searchsortedfirst(cw, u), n_ops)
            step_operator!(ops[idx], work_dag, rng)
            if step % thin == 0
                ll_d = 0.0
                if !isempty(work_dag.clamped_nodes)
                    if b == 0.0
                        evaluate!(work_dag; force_full = true)
                    end
                    ll_d = loglikelihood(work_dag)
                end
                tr = work_dag[tn]
                tp_cur = tnd.last_dist::_TemperedRefTreePrior
                ls = tree_logpdf(tp_cur.target, tr)
                lq = tree_logpdf(tp_cur.ref, tr)
                phi = (isfinite(ll_d) && isfinite(ls) && isfinite(lq)) ? (ll_d + ls - lq) : -Inf
                push!(lls_k, phi)
            end
        end
    end
    return PowerPosteriorResult(bs, stone_lls, (time_ns() - t0) / 1e9)
end

"""
    multifidelity_marginal_likelihood(dag::ModelDAG;
                                      n_stones::Int = 10,
                                      alpha::Float64 = 0.3,
                                      burnin_global::Int = 200,
                                      burnin_stone::Int = 100,
                                      n_iter_stone::Int = 250,
                                      thin::Int = 2,
                                      bridge_method::Symbol = :auto,
                                      n_bridge_stones::Int = 4,
                                      n_iter_bridge::Int = 200,
                                      burnin_bridge::Int = 60,
                                      K_da::Int = 6,
                                      max_is_draws::Int = 150,
                                      reference_tree_prior::Union{Nothing,AbstractTreePrior} = nothing,
                                      include_topology::Bool = true,
                                      n_boot::Int = 200,
                                      rng::AbstractRNG = Random.default_rng()) -> MultiFidelityMarginalLikelihoodResult

Compute the exact marginal likelihood of a dual-fidelity phylogenetic model
(`AbstractDualFidelityTreePrior`, e.g. `MGPPrior`) via the two-stage factorization:
```math
\\log \\mathcal{Z}_{\\text{exact}} = \\log \\mathcal{Z}_{\\text{surr}} +
\\log \\mathbb{E}_{\\pi_{\\text{surr}}}\\!\\left[\\frac{\\hat{L}_{\\text{PF}}(\\theta, \\mathcal{T}, u)}{\\tilde{p}_{\\text{SC}}(\\theta, \\mathcal{T})}\\right].
```
1. **Stage A (Surrogate Power Posterior)**: Estimates `log_z_surr` cheaply across
   `n_stones` power-posterior stones on the deterministic SC surrogate via Xie et al.
   stepping-stone sampling (using generalized stepping-stone tempering against a
   normalized `reference_tree_prior` when provided).
2. **Stage B (Exact PF Bridge)**:
   - Evaluates IS²/PSIS diagnostics along cold-chain (`β = 1`) surrogate draws.
   - When `bridge_method === :is2_psis` (or `:auto` with `pareto_k < 0.7` and zero failed
     draws), uses the direct IS² bridge estimator with bootstrap SE.
   - Otherwise (or when `bridge_method === :annealed_pf`), runs `n_bridge_stones`
     tempered DA-PMMH bridge stones along `0 = γ_1 < ... < γ_M = 1` targeting
     `π_γ ∝ π_surr ⋅ (L̂_PF / p̃_SC)^γ` and combines them via stepping-stone sampling.
"""
function multifidelity_marginal_likelihood(
    dag::ModelDAG;
    n_stones::Int = 10,
    alpha::Float64 = 0.3,
    burnin_global::Int = 200,
    burnin_stone::Int = 100,
    n_iter_stone::Int = 250,
    thin::Int = 2,
    bridge_method::Symbol = :auto,
    n_bridge_stones::Int = 4,
    n_iter_bridge::Int = 200,
    burnin_bridge::Int = 60,
    K_da::Int = 6,
    max_is_draws::Int = 150,
    include_topology::Bool = true,
    reference_tree_prior::Union{Nothing, AbstractTreePrior} = nothing,
    n_boot::Int = 200,
    rng::AbstractRNG = Random.default_rng()
)::MultiFidelityMarginalLikelihoodResult
    t_start = time_ns()
    bridge_method in (:auto, :is2_psis, :annealed_pf) ||
        throw(ArgumentError("bridge_method must be :auto, :is2_psis, or :annealed_pf, got :$bridge_method"))
    work = deepcopy(dag)
    evaluate!(work; force_full = true)
    tn = _find_dual_fidelity_tree_node(work)
    tn !== nothing || throw(ArgumentError("multifidelity_marginal_likelihood requires an AbstractDualFidelityTreePrior tree node in dag"))

    # Stage A: Fast deterministic surrogate stepping-stone marginal likelihood.
    # Supplying a normalized `reference_tree_prior` q(T) tempers p_β(T) ∝ q(T)^(1-β) s(T)^β
    # alongside D(x)^β so log Z(0) = log ∫ q(T) dT = 0 even for unnormalized surrogates
    # (`:flat`, sampling-inclusive MGP, or case_data inside MGPPrior).
    pp_surr = if reference_tree_prior !== nothing
        _power_posterior_with_ref_tree(
            work, tn, reference_tree_prior;
            n_stones = n_stones, alpha = alpha,
            burnin_global = burnin_global, burnin_stone = burnin_stone,
            n_iter_stone = n_iter_stone, thin = thin,
            include_topology = include_topology, rng = rng
        )
    else
        power_posterior(
            work;
            n_stones = n_stones,
            alpha = alpha,
            burnin_global = burnin_global,
            burnin_stone = burnin_stone,
            n_iter_stone = n_iter_stone,
            thin = thin,
            continuous_sampler = :MH,
            include_topology = include_topology,
            rng = rng
        )
    end
    ss_surr = stepping_stone_marginal_likelihood(pp_surr; n_boot = n_boot, rng = rng)
    log_z_surr = ss_surr.log_marginal
    se_surr = ss_surr.se

    # Draw cold-chain (β = 1) surrogate posterior samples for Stage-B bridge
    cold_dag = deepcopy(work)
    cold_dag.likelihood_beta = 1.0
    evaluate!(cold_dag; force_full = true)
    post_cold = sample_mcmc(
        cold_dag;
        n_iter = burnin_stone + n_iter_stone,
        burnin = burnin_stone,
        thin = thin,
        continuous_sampler = :MH,
        include_topology = include_topology,
        rng = rng,
        _force_deterministic = true
    )

    # Stage B1: IS² / PSIS bridge diagnostics (preserving -Inf zero-likelihood draws!)
    diag_is = mgp_importance_diagnostics(post_cold, cold_dag; tree_name = tn, max_draws = max_is_draws, rng = rng)
    all_deltas = Float64[isnan(d) ? -Inf : d for d in diag_is.deltas]
    fin_deltas = Float64[d for d in all_deltas if isfinite(d)]
    use_is2 = (bridge_method === :is2_psis) ||
              (bridge_method === :auto && diag_is.n_failed == 0 && !isempty(fin_deltas) &&
               (isnan(diag_is.pareto_k) || diag_is.pareto_k < 0.7))

    if use_is2
        if isempty(fin_deltas)
            log_bridge = -Inf
            se_bridge = NaN
        else
            m_d = maximum(fin_deltas)
            n_tot_d = length(all_deltas)
            log_bridge = m_d + log(sum(exp(d - m_d) for d in fin_deltas) / n_tot_d)
            boot_b = Float64[]
            for _ in 1:n_boot
                samp = _stationary_block_bootstrap(all_deltas, rng)
                fs = Float64[d for d in samp if isfinite(d)]
                if isempty(fs)
                    push!(boot_b, -Inf)
                else
                    mb = maximum(fs)
                    push!(boot_b, mb + log(sum(exp(d - mb) for d in fs) / length(samp)))
                end
            end
            fin_boot = Float64[v for v in boot_b if isfinite(v)]
            se_bridge = length(fin_boot) >= 2 ? std(fin_boot) : NaN
        end
        return MultiFidelityMarginalLikelihoodResult(
            log_z_surr + log_bridge,
            hypot(se_surr, isfinite(se_bridge) ? se_bridge : 0.0),
            log_z_surr,
            se_surr,
            log_bridge,
            se_bridge,
            :is2_psis,
            diag_is.pareto_k,
            diag_is.tau2,
            diag_is.ess,
            Float64[0.0, 1.0],
            pp_surr,
            (time_ns() - t_start) / 1e9
        )
    end

    # Stage B2: Multi-stone annealed PF bridge along 0 = γ_1 < γ_2 < ... < γ_M = 1.
    # Preserves legitimate -Inf (W = 0) draws in bridge_deltas[1] with full denominator,
    # and warm-starts sequentially from post_cold equilibrium through each stone.
    M = max(2, n_bridge_stones)
    gammas = collect(range(0.0, 1.0; length = M))
    bridge_deltas = Vector{Vector{Float64}}(undef, M)
    bridge_deltas[1] = isempty(all_deltas) ? Float64[-Inf] : all_deltas
    bridge_dag = deepcopy(cold_dag)
    c_names_br = continuous_nodes(bridge_dag)
    t_names_br = tree_nodes(bridge_dag)
    function _set_last_state!(d::ModelDAG, p::PhyloPosterior)
        ns = nsamples(p)
        ns >= 1 || return nothing
        for cn in c_names_br
            if haskey(p.params, cn) && !isempty(p.params[cn])
                set_value!(d, cn, _copy_param_val(p.params[cn][end]))
            end
        end
        for tnm in t_names_br
            if haskey(p.trees, tnm) && !isempty(p.trees[tnm])
                set_value!(d, tnm, copy(p.trees[tnm][end]))
            end
        end
        evaluate!(d; force_full = true)
        return nothing
    end
    _set_last_state!(bridge_dag, post_cold)
    for k in 2:M
        g_k = gammas[k]
        res_k = sample_mgp_mcmc(
            bridge_dag;
            K = K_da,
            mode = :da,
            bridge_gamma = g_k,
            n_iter = burnin_bridge + n_iter_bridge,
            burnin = burnin_bridge,
            thin = thin,
            include_topology = include_topology,
            rng = rng
        )
        dk = Float64[isnan(d) ? -Inf : d for d in res_k.diagnostics.delta_trace]
        bridge_deltas[k] = isempty(dk) ? Float64[-Inf] : dk
        _set_last_state!(bridge_dag, res_k.posterior)
    end
    ss_br = stepping_stone_marginal_likelihood(gammas, bridge_deltas; n_boot = n_boot, rng = rng)
    log_bridge = ss_br.log_marginal
    se_bridge = ss_br.se

    return MultiFidelityMarginalLikelihoodResult(
        log_z_surr + log_bridge,
        hypot(se_surr, se_bridge),
        log_z_surr,
        se_surr,
        log_bridge,
        se_bridge,
        :annealed_pf,
        diag_is.pareto_k,
        diag_is.tau2,
        diag_is.ess,
        gammas,
        pp_surr,
        (time_ns() - t_start) / 1e9
    )
end

log_bayes_factor(m1::MultiFidelityMarginalLikelihoodResult, m2::MultiFidelityMarginalLikelihoodResult) =
    m1.log_z_exact - m2.log_z_exact
