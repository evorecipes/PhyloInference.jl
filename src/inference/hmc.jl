# ==============================================================================
# src/inference/hmc.jl
# Native Hamiltonian Monte Carlo (HMC) & No-U-Turn Sampler (NUTS, Hoffman &
# Gelman 2014 / Betancourt 2017 multinomial sampling) continuous block operator
# operating on `ContinuousBlockLogDensity` with dual-averaging step-size
# adaptation and diagonal mass-matrix adaptation!
# ==============================================================================

mutable struct DualAveragingState
    log_eps::Float64
    log_eps_bar::Float64
    H_bar::Float64
    mu::Float64
    m::Int
    target_accept::Float64
    gamma::Float64
    t0::Float64
    kappa::Float64
end

function DualAveragingState(eps0::Float64; target_accept::Float64 = 0.8)
    le = log(max(eps0, 1e-6))
    return DualAveragingState(le, le, 0.0, log(10.0 * max(eps0, 1e-6)), 0, target_accept, 0.05, 10.0, 0.75)
end

function update_dual_averaging!(da::DualAveragingState, accept_prob::Float64)
    da.m += 1
    m = da.m
    w = 1.0 / (m + da.t0)
    da.H_bar = (1.0 - w) * da.H_bar + w * (da.target_accept - accept_prob)
    da.log_eps = da.mu - (sqrt(m) / da.gamma) * da.H_bar
    eta = m^(-da.kappa)
    da.log_eps_bar = eta * da.log_eps + (1.0 - eta) * da.log_eps_bar
    return exp(da.log_eps)
end

"""
    NUTSOperator <: AbstractPhyloOperator

Adaptive No-U-Turn Sampler (or fixed-trajectory HMC when `use_nuts=false`)
operating jointly on all unconstrained continuous parameters + branch lengths
or internal node heights of a [`ModelDAG`](@ref) via `LogDensityProblems` and
our \$O(N)\$ analytical pruning gradient engine.
"""
mutable struct NUTSOperator <: AbstractPhyloOperator
    params::Union{Nothing, Vector{Symbol}}
    include_continuous::Bool
    include_trees::Bool
    use_nuts::Bool
    n_leapfrog::Int     # used when use_nuts == false
    max_depth::Int      # used when use_nuts == true
    step_size::Float64
    inv_mass::Vector{Float64}
    welford_n::Int
    welford_mean::Vector{Float64}
    welford_m2::Vector{Float64}
    adapt_mass::Bool
    da::DualAveragingState
    adapt::Bool
    weight::Float64
    stats::OperatorStats
end

function NUTSOperator(;
    params::Union{Nothing, AbstractVector{Symbol}} = nothing,
    include_continuous::Bool = true,
    include_trees::Bool = true,
    use_nuts::Bool = true,
    n_leapfrog::Int = 5,
    max_depth::Int = 5,
    step_size::Float64 = 0.05,
    target_accept::Float64 = 0.8,
    adapt_mass::Bool = true,
    weight::Float64 = 20.0
)
    pvec = params === nothing ? nothing : collect(Symbol, params)
    return NUTSOperator(
        pvec, include_continuous, include_trees, use_nuts, n_leapfrog, max_depth,
        step_size, Float64[], 0, Float64[], Float64[], adapt_mass,
        DualAveragingState(step_size; target_accept=target_accept),
        true, weight, OperatorStats()
    )
end

function _leapfrog_step(
    ldp::ContinuousBlockLogDensity,
    q::Vector{Float64},
    p::Vector{Float64},
    grad::Vector{Float64},
    eps::Float64,
    inv_mass::Vector{Float64}
)
    D = length(q)
    half_eps = 0.5 * eps
    p_half = Vector{Float64}(undef, D)
    q_new = Vector{Float64}(undef, D)
    @inbounds @simd for i in 1:D
        ph = muladd(half_eps, grad[i], p[i])
        p_half[i] = ph
        q_new[i] = muladd(eps * inv_mass[i], ph, q[i])
    end
    lp_new, grad_new = LogDensityProblems.logdensity_and_gradient(ldp, q_new)
    if !isfinite(lp_new) || any(!isfinite, grad_new)
        fill!(grad_new, 0.0)
        return q_new, p_half, -Inf, grad_new
    end
    @inbounds @simd for i in 1:D
        p_half[i] = muladd(half_eps, grad_new[i], p_half[i])
    end
    return q_new, p_half, lp_new, grad_new
end

@inline function _all_native_ctmc_caches(ldp::ContinuousBlockLogDensity)::Bool
    @inbounds for nd in ldp.clamped_ctmcs
        nd.cache isa TreeLikelihoodCache || return false
    end
    return true
end

@inline function _kinetic(p::Vector{Float64}, inv_mass::Vector{Float64})
    k = 0.0
    @inbounds @simd for i in eachindex(p)
        k += p[i] * p[i] * inv_mass[i]
    end
    return 0.5 * k
end

@inline function _check_uturn(q_minus::Vector{Float64}, q_plus::Vector{Float64}, p_minus::Vector{Float64}, p_plus::Vector{Float64}, inv_mass::Vector{Float64})
    d1 = 0.0
    d2 = 0.0
    @inbounds @simd for i in eachindex(q_minus)
        dq = q_plus[i] - q_minus[i]
        d1 += dq * (inv_mass[i] * p_minus[i])
        d2 += dq * (inv_mass[i] * p_plus[i])
    end
    return (d1 >= 0.0) && (d2 >= 0.0)
end

function _build_nuts_tree(
    ldp::ContinuousBlockLogDensity,
    q::Vector{Float64},
    p::Vector{Float64},
    grad::Vector{Float64},
    dir::Int,
    depth::Int,
    eps::Float64,
    H0::Float64,
    inv_mass::Vector{Float64},
    rng::AbstractRNG
)
    if depth == 0
        q1, p1, lp1, g1 = _leapfrog_step(ldp, q, p, grad, dir * eps, inv_mass)
        H1 = isfinite(lp1) ? (-lp1 + _kinetic(p1, inv_mass)) : Inf
        dH = H1 - H0
        divergent = !(isfinite(H1)) || (dH > 1000.0)
        log_w = divergent ? -Inf : -dH
        alpha = divergent ? 0.0 : min(1.0, exp(-dH))
        return (q1, p1, g1, q1, p1, g1, q1, lp1, log_w, !divergent, alpha, 1)
    end

    # First half-subtree
    qm, pm, gm, qp, pp, gp, q_prop, lp_prop, lw1, valid1, alpha1, n1 =
        _build_nuts_tree(ldp, q, p, grad, dir, depth - 1, eps, H0, inv_mass, rng)

    if !valid1
        return (qm, pm, gm, qp, pp, gp, q_prop, lp_prop, lw1, false, alpha1, n1)
    end

    # Second half-subtree
    if dir == -1
        qm, pm, gm, _, _, _, q_prop2, lp_prop2, lw2, valid2, alpha2, n2 =
            _build_nuts_tree(ldp, qm, pm, gm, dir, depth - 1, eps, H0, inv_mass, rng)
    else
        _, _, _, qp, pp, gp, q_prop2, lp_prop2, lw2, valid2, alpha2, n2 =
            _build_nuts_tree(ldp, qp, pp, gp, dir, depth - 1, eps, H0, inv_mass, rng)
    end

    lw_tot = logaddexp(lw1, lw2)
    if isfinite(lw2) && log(rand(rng)) < (lw2 - lw_tot)
        q_prop = q_prop2
        lp_prop = lp_prop2
    end

    no_uturn = valid2 && _check_uturn(qm, qp, pm, pp, inv_mass)
    return (qm, pm, gm, qp, pp, gp, q_prop, lp_prop, lw_tot, no_uturn, alpha1 + alpha2, n1 + n2)
end

function step_operator!(op::NUTSOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    # Recompile block against current tree topology (fast O(N) TimeTreeHeightBijector!)
    ldp = compile_continuous_block(
        dag;
        params = op.params,
        include_continuous = op.include_continuous,
        include_trees = op.include_trees,
        include_prior = true,
        include_jacobian = true
    )
    D = LogDensityProblems.dimension(ldp)
    D == 0 && return false

    if length(op.inv_mass) != D
        op.inv_mass = ones(Float64, D)
        op.welford_n = 0
        op.welford_mean = zeros(Float64, D)
        op.welford_m2 = zeros(Float64, D)
    end

    checkpoint!(dag)
    q0 = pack_unconstrained(ldp)
    lp0, g0 = LogDensityProblems.logdensity_and_gradient(ldp, q0)
    if !isfinite(lp0) || any(!isfinite, g0)
        rollback!(dag)
        _invalidate_ctmc_partials!(dag)
        return false
    end

    # Sample momentum p ~ N(0, M) where inv_mass = diag(M^{-1})
    p0 = randn(rng, D) ./ sqrt.(op.inv_mass)
    H0 = -lp0 + _kinetic(p0, op.inv_mass)
    eps = op.adapt ? exp(op.da.log_eps) : exp(op.da.log_eps_bar)

    accepted = false
    accept_stat = 0.0
    q_final = q0

    if !op.use_nuts
        # Fixed-trajectory HMC
        q, p, lp, g = copy(q0), copy(p0), lp0, copy(g0)
        ok = true
        for _ in 1:op.n_leapfrog
            q, p, lp, g = _leapfrog_step(ldp, q, p, g, eps, op.inv_mass)
            if !isfinite(lp)
                ok = false
                break
            end
        end
        if ok
            H1 = -lp + _kinetic(p, op.inv_mass)
            dH = H1 - H0
            accept_stat = isfinite(dH) ? min(1.0, exp(-dH)) : 0.0
            if rand(rng) < accept_stat
                # Reuse DAG state only when logdensity_and_gradient completed cleanly with up-to-date native caches
                if !(ldp.z_work_valid && _all_native_ctmc_caches(ldp))
                    evaluate!(dag; force_full=true)
                end
                accepted = true
                q_final = q
            end
        end
    else
        # Multinomial NUTS trajectory doubling
        qm, pm, gm = copy(q0), copy(p0), copy(g0)
        qp, pp, gp = copy(q0), copy(p0), copy(g0)
        q_cur = copy(q0)
        lw_cur = 0.0 # log weight of initial state (H0 - H0 = 0)
        alpha_sum = 0.0
        n_alpha = 0

        for depth in 0:(op.max_depth - 1)
            dir = rand(rng, Bool) ? 1 : -1
            if dir == -1
                qm, pm, gm, _, _, _, q_cand, _, lw_sub, valid, a_sub, n_sub =
                    _build_nuts_tree(ldp, qm, pm, gm, dir, depth, eps, H0, op.inv_mass, rng)
            else
                _, _, _, qp, pp, gp, q_cand, _, lw_sub, valid, a_sub, n_sub =
                    _build_nuts_tree(ldp, qp, pp, gp, dir, depth, eps, H0, op.inv_mass, rng)
            end
            alpha_sum += a_sub
            n_alpha += n_sub

            if valid && isfinite(lw_sub)
                # Biased progressive sampling (Betancourt 2017): move with prob min(1, exp(lw_sub - lw_cur))
                if log(rand(rng)) < min(0.0, lw_sub - lw_cur)
                    q_cur = q_cand
                    accepted = true
                end
            end
            lw_cur = logaddexp(lw_cur, lw_sub)
            if !valid || !_check_uturn(qm, qp, pm, pp, op.inv_mass)
                break
            end
        end

        accept_stat = n_alpha > 0 ? clamp(alpha_sum / n_alpha, 0.0, 1.0) : 0.0
        if accepted
            q_final = q_cur
            if !(ldp.z_work_valid && q_cur == ldp.z_work && _all_native_ctmc_caches(ldp))
                unpack_unconstrained!(ldp, q_cur)
                evaluate!(dag; force_full=true)
            end
        end
    end

    if !accepted
        rollback!(dag)
        _invalidate_ctmc_partials!(dag)
    else
        op.stats.accepted += 1
    end

    if op.adapt
        op.step_size = clamp(update_dual_averaging!(op.da, accept_stat), 1e-4, 2.0)
        # Welford online diagonal mass-matrix adaptation (only for non-TimeTree coordinates
        # unless adapt_mass is explicitly enabled, preventing topology swaps from mixing height indices)
        if op.adapt_mass
            q_now = accepted ? q_final : q0
            op.welford_n += 1
            n = op.welford_n
            @inbounds for i in 1:D
                delta = q_now[i] - op.welford_mean[i]
                op.welford_mean[i] += delta / n
                delta2 = q_now[i] - op.welford_mean[i]
                op.welford_m2[i] += delta * delta2
            end
            if n == 30
                updated = false
                @inbounds for sp in ldp.specs
                    sp.kind == :timetree_heights && continue
                    for j in 0:(sp.dim - 1)
                        i = sp.offset + j
                        sample_var = op.welford_m2[i] / (n - 1)
                        reg_var = (n / (n + 5.0)) * sample_var + (5.0 / (n + 5.0)) * 0.1
                        op.inv_mass[i] = clamp(reg_var, 0.005, 5.0)
                        updated = true
                    end
                end
                if updated
                    op.da = DualAveragingState(0.05; target_accept=op.da.target_accept)
                end
            end
        end
    end
    return accepted
end
