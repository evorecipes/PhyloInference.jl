# ==============================================================================
# src/inference/avmvn_operator.jl
# Adaptive Variance Multivariate Normal (`AVMVNOperator`, Baele et al. 2017;
# Roberts & Rosenthal 2009) over correlated continuous parameters + optional
# joint `TimeTree` internal-height scaling.
#
# During burn-in (`adapt == true`), learns the empirical posterior covariance
# in unconstrained transformed coordinates (log for positive parameters, logit
# for bounded intervals, identity for ℝ, multiplicative log-scale for `TimeTree`)
# via online Welford updates and Cholesky factorization. At the end of burn-in,
# `_mcmc_advance!` freezes `adapt = false` so production MCMC satisfies 100%
# exact detailed balance with a strictly symmetric Gaussian proposal kernel.
# ==============================================================================

const _AVMVN_LOG = Int8(1)
const _AVMVN_LOGIT = Int8(2)
const _AVMVN_ID = Int8(3)

"""
    AVMVNOperator(param_names, transforms, lowers, uppers;
                  tree_name = nothing, weight = 12.0,
                  init_scale = 1.0, init_std = 0.08, beta_mix = 0.05,
                  warmup_n = 0, update_every = 10, adapt = true)

    AVMVNOperator(dag::ModelDAG; include_tree::Bool = true,
                  param_names = nothing, weight::Float64 = 12.0, ...)

Adaptive Variance Multivariate Normal (AVMVN) block proposal operator over scalar
continuous parameters and an optional joint `TimeTree` multiplicative scale
coordinate. Automatically adapts its Cholesky proposal covariance during burn-in
and freezes it before production sampling to preserve exact detailed balance.
"""
mutable struct AVMVNOperator <: AbstractPhyloOperator
    param_names::Vector{Symbol}
    transforms::Vector{Int8}
    lowers::Vector{Float64}
    uppers::Vector{Float64}
    tree_name::Union{Nothing, Symbol}
    dim::Int
    weight::Float64
    scale::Float64
    beta_mix::Float64
    warmup_n::Int
    update_every::Int
    adapt::Bool
    n_obs::Int
    mu::Vector{Float64}
    M2::Matrix{Float64}
    L::Matrix{Float64}
    # Scratch buffers (zero allocation per step)
    z_curr::Vector{Float64}
    z_prop::Vector{Float64}
    dz::Vector{Float64}
    eps_buf::Vector{Float64}
    cov_buf::Matrix{Float64}
    stats::OperatorStats
end

function AVMVNOperator(
    param_names::Vector{Symbol},
    transforms::Vector{Int8},
    lowers::Vector{Float64},
    uppers::Vector{Float64};
    tree_name::Union{Nothing, Symbol} = nothing,
    weight::Float64 = 12.0,
    init_scale::Float64 = 1.0,
    init_std::Float64 = 0.08,
    beta_mix::Float64 = 0.05,
    warmup_n::Int = 0,
    update_every::Int = 10,
    adapt::Bool = true
)
    np = length(param_names)
    d = np + (tree_name === nothing ? 0 : 1)
    d >= 1 || error("AVMVNOperator requires at least 1 parameter or a tree_name")
    length(transforms) == np || error("transforms length mismatch")
    length(lowers) == np || error("lowers length mismatch")
    length(uppers) == np || error("uppers length mismatch")
    wn = warmup_n > 0 ? warmup_n : max(25, 6 * d)
    L0 = Matrix{Float64}(I, d, d) .* (init_std / sqrt(Float64(d)))
    return AVMVNOperator(
        copy(param_names), copy(transforms), copy(lowers), copy(uppers),
        tree_name, d, weight, init_scale, beta_mix, wn, max(1, update_every), adapt,
        0, zeros(Float64, d), zeros(Float64, d, d), L0,
        zeros(Float64, d), zeros(Float64, d), zeros(Float64, d), zeros(Float64, d),
        zeros(Float64, d, d), OperatorStats()
    )
end

function AVMVNOperator(
    dag::ModelDAG;
    include_tree::Bool = true,
    param_names::Union{Nothing, AbstractVector{Symbol}} = nothing,
    tree_name::Union{Nothing, Symbol} = nothing,
    weight::Float64 = 12.0,
    init_scale::Float64 = 1.0,
    init_std::Float64 = 0.08,
    beta_mix::Float64 = 0.05,
    warmup_n::Int = 0,
    update_every::Int = 10,
    adapt::Bool = true
)
    evaluate!(dag)
    cands = param_names === nothing ? continuous_nodes(dag) : Symbol[p for p in param_names]
    pnames = Symbol[]
    trf = Int8[]
    los = Float64[]
    his = Float64[]
    for cn in cands
        nd = dag.nodes[cn]
        nd isa StochasticNode || continue
        nd.value isa Real || continue
        dist = nd.last_dist
        dist isa UnivariateDistribution || continue
        lo = Float64(minimum(dist))
        hi = Float64(maximum(dist))
        push!(pnames, cn)
        if lo == 0.0 && isinf(hi)
            push!(trf, _AVMVN_LOG)
            push!(los, 0.0)
            push!(his, Inf)
        elseif isfinite(lo) && isfinite(hi) && hi > lo
            push!(trf, _AVMVN_LOGIT)
            push!(los, lo)
            push!(his, hi)
        else
            push!(trf, _AVMVN_ID)
            push!(los, lo)
            push!(his, hi)
        end
    end

    tn_sel = tree_name
    if tn_sel === nothing && include_tree
        for tn in tree_nodes(dag)
            if dag[tn] isa TimeTree
                tn_sel = tn
                break
            end
        end
    end

    return AVMVNOperator(
        pnames, trf, los, his;
        tree_name = tn_sel, weight = weight,
        init_scale = init_scale, init_std = init_std, beta_mix = beta_mix,
        warmup_n = warmup_n, update_every = update_every, adapt = adapt
    )
end

function tune_operator!(op::AVMVNOperator, acc_rate::Float64)
    op.adapt || return nothing
    op.scale = _adapt_scale(op.scale, acc_rate; target = 0.234, lo = 0.05, hi = 10.0)
    return nothing
end

function _avmvn_read_z!(z::Vector{Float64}, op::AVMVNOperator, dag::ModelDAG)::Bool
    np = length(op.param_names)
    @inbounds for k in 1:np
        x = Float64(dag[op.param_names[k]])
        t = op.transforms[k]
        if t == _AVMVN_LOG
            (x > 0.0 && isfinite(x)) || return false
            z[k] = log(x)
        elseif t == _AVMVN_LOGIT
            lo = op.lowers[k]; hi = op.uppers[k]
            u = (x - lo) / (hi - lo)
            (u > 1e-14 && u < 1.0 - 1e-14) || return false
            z[k] = _logit_safe(u)
        else
            isfinite(x) || return false
            z[k] = x
        end
    end
    if op.tree_name !== nothing
        tr = dag[op.tree_name]::TimeTree
        rh = root_height(tr)
        (rh > 0.0 && isfinite(rh)) || return false
        z[op.dim] = log(rh)
    end
    return true
end

function _avmvn_welford_update!(op::AVMVNOperator, z::Vector{Float64})
    d = op.dim
    n = op.n_obs + 1
    op.n_obs = n
    mu = op.mu
    M2 = op.M2
    dz = op.eps_buf
    inv_n = 1.0 / Float64(n)
    @inbounds for i in 1:d
        delta = z[i] - mu[i]
        dz[i] = delta
        mu[i] += delta * inv_n
    end
    if n > 1
        @inbounds for j in 1:d
            delta2_j = z[j] - mu[j]
            for i in 1:d
                M2[i, j] += dz[i] * delta2_j
            end
        end
    end
    if n >= op.warmup_n && (n == op.warmup_n || (n % op.update_every == 0))
        _avmvn_rebuild_cholesky!(op)
    end
    return nothing
end

function _avmvn_rebuild_cholesky!(op::AVMVNOperator)
    d = op.dim
    n = op.n_obs
    n >= 2 || return nothing
    inv_nm1 = 1.0 / Float64(n - 1)
    s_opt = (1.0 - op.beta_mix) * (2.38^2 / Float64(d)) * inv_nm1
    s_iso = op.beta_mix * (0.1^2 / Float64(d)) + 1e-8
    C = op.cov_buf
    M2 = op.M2
    @inbounds for j in 1:d, i in 1:d
        C[i, j] = 0.5 * (M2[i, j] + M2[j, i]) * s_opt
    end
    @inbounds for i in 1:d
        C[i, i] += s_iso
    end
    F = cholesky(Symmetric(C); check = false)
    if issuccess(F)
        copyto!(op.L, F.L)
    else
        # Safe diagonal fallback if numerical degeneracy occurs
        fill!(op.L, 0.0)
        @inbounds for i in 1:d
            op.L[i, i] = sqrt(max(C[i, i], 1e-8))
        end
    end
    return nothing
end

function step_operator!(op::AVMVNOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    d = op.dim
    z_curr = op.z_curr
    _avmvn_read_z!(z_curr, op, dag) || return false

    # Symmetric Gaussian proposal dz = scale * L * eps in unconstrained coordinates
    eps = op.eps_buf
    dz = op.dz
    L = op.L
    sc = op.scale
    @inbounds for i in 1:d
        eps[i] = randn(rng)
    end
    @inbounds for i in 1:d
        s = 0.0
        for j in 1:i
            s += L[i, j] * eps[j]
        end
        dz[i] = sc * s
        op.z_prop[i] = z_curr[i] + dz[i]
    end

    lj_old = logjoint(dag)
    checkpoint!(dag)

    np = length(op.param_names)
    log_hr = 0.0
    @inbounds for k in 1:np
        t = op.transforms[k]
        zp = op.z_prop[k]
        if t == _AVMVN_LOG
            x_new = exp(zp)
            (isfinite(x_new) && x_new > 0.0) || (rollback!(dag); op.adapt && _avmvn_welford_update!(op, z_curr); return false)
            set_value!(dag, op.param_names[k], x_new)
            log_hr += dz[k]
        elseif t == _AVMVN_LOGIT
            lo = op.lowers[k]; hi = op.uppers[k]
            u_old = _logistic_safe(z_curr[k])
            u_new = _logistic_safe(zp)
            (u_new > 1e-14 && u_new < 1.0 - 1e-14) || (rollback!(dag); op.adapt && _avmvn_welford_update!(op, z_curr); return false)
            x_new = lo + (hi - lo) * u_new
            set_value!(dag, op.param_names[k], x_new)
            log_hr += log(u_new * (1.0 - u_new)) - log(u_old * (1.0 - u_old))
        else
            isfinite(zp) || (rollback!(dag); op.adapt && _avmvn_welford_update!(op, z_curr); return false)
            set_value!(dag, op.param_names[k], zp)
        end
    end

    if op.tree_name !== nothing
        tn = op.tree_name
        tr = dag[tn]::TimeTree
        u_tr = dz[d]
        mult = exp(u_tr)
        if !isfinite(mult) || mult <= 0.0
            rollback!(dag)
            op.adapt && _avmvn_welford_update!(op, z_curr)
            return false
        end
        nt = ntips(tr)
        ni = ninternal(tr)
        @inbounds for node in (nt + 1):ntotal_nodes(tr)
            tr.node_heights[node] *= mult
        end
        if !is_valid_timetree(tr)
            rollback!(dag)
            op.adapt && _avmvn_welford_update!(op, z_curr)
            return false
        end
        sync_branch_lengths!(tr)
        mark_all_dirty!(tr)
        mark_node_dirty!(dag, tn)
        log_hr += ni * u_tr
    end

    acc = _mh_accept_general!(dag, lj_old, log_hr, rng)
    if acc
        op.stats.accepted += 1
        op.adapt && _avmvn_welford_update!(op, op.z_prop)
    else
        op.adapt && _avmvn_welford_update!(op, z_curr)
    end
    return acc
end
