# ==============================================================================
# src/inference/hmc.jl
# Native Hamiltonian Monte Carlo (HMC) & No-U-Turn Sampler (NUTS, Hoffman &
# Gelman 2014 / Betancourt 2017 multinomial sampling) continuous block operator
# operating on `ContinuousBlockLogDensity` with:
#   - dual-averaging step-size adaptation + reasonable-epsilon re-centering,
#   - Stan-style windowed metric adaptation, and
#   - structured block-dense + diagonal Euclidean metric:
#       M⁻¹ = blockdiag(Σ_core, diag(v_diag))
#     where `core_idx` couples all continuous parameters (rate, kappa, λ, μ,
#     origin, ...) together with every TimeTree root height (`z[sp.offset]`),
#     directly preconditioning the tight (rate, root_height, birth_rate) ridge
#     while remaining invariant to non-root topology moves!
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
    _BlockMetric

Structured symmetric positive-definite inverse mass matrix
`M⁻¹ = blockdiag(L_core * L_core', diag(inv_mass_diag))` over `1:D`:
- `core_idx`: continuous parameters + `TimeTree` root-height indices (`length <= 24`).
- `L_core`: lower-triangular Cholesky factor of `Σ_core = M⁻¹_{core,core}` (empty if diagonal-only).
- `inv_mass`: full length-`D` diagonal entries (used for all indices outside `core_idx`,
  and for all indices when `isempty(L_core)`).
"""
struct _BlockMetric
    inv_mass::Vector{Float64}
    core_idx::Vector{Int}
    is_core::BitVector
    L_core::Matrix{Float64}   # c × c lower-triangular, or 0 × 0 if diagonal-only
    Sigma_core::Matrix{Float64} # c × c SPD = L_core * L_core', or 0 × 0
end

@inline _has_dense_core(m::_BlockMetric)::Bool = !isempty(m.L_core)

function _sample_momentum(rng::AbstractRNG, m::_BlockMetric)::Vector{Float64}
    D = length(m.inv_mass)
    z = randn(rng, D)
    p = Vector{Float64}(undef, D)
    @inbounds @simd for i in 1:D
        p[i] = z[i] / sqrt(m.inv_mass[i])
    end
    if _has_dense_core(m)
        # Need p_core ~ N(0, Σ_core⁻¹) = N(0, L⁻ᵀ L⁻¹); solve L' * p_core = z_core
        c = length(m.core_idx)
        zc = Vector{Float64}(undef, c)
        @inbounds for a in 1:c
            zc[a] = z[m.core_idx[a]]
        end
        ldiv!(UpperTriangular(transpose(m.L_core)), zc)
        @inbounds for a in 1:c
            p[m.core_idx[a]] = zc[a]
        end
    end
    return p
end

@inline function _velocity!(v::Vector{Float64}, p::Vector{Float64}, m::_BlockMetric)
    D = length(p)
    @inbounds @simd for i in 1:D
        v[i] = m.inv_mass[i] * p[i]
    end
    if _has_dense_core(m)
        c = length(m.core_idx)
        S = m.Sigma_core
        @inbounds for a in 1:c
            s = 0.0
            for b in 1:c
                s += S[a, b] * p[m.core_idx[b]]
            end
            v[m.core_idx[a]] = s
        end
    end
    return v
end

@inline function _kinetic(p::Vector{Float64}, m::_BlockMetric)::Float64
    k = 0.0
    if !_has_dense_core(m)
        @inbounds @simd for i in eachindex(p)
            k += p[i] * p[i] * m.inv_mass[i]
        end
        return 0.5 * k
    end
    @inbounds for i in eachindex(p)
        m.is_core[i] || (k += p[i] * p[i] * m.inv_mass[i])
    end
    c = length(m.core_idx)
    S = m.Sigma_core
    @inbounds for a in 1:c
        pa = p[m.core_idx[a]]
        s = 0.0
        for b in 1:c
            s += S[a, b] * p[m.core_idx[b]]
        end
        k += pa * s
    end
    return 0.5 * k
end

@inline function _check_uturn(
    q_minus::Vector{Float64},
    q_plus::Vector{Float64},
    p_minus::Vector{Float64},
    p_plus::Vector{Float64},
    m::_BlockMetric
)::Bool
    D = length(q_minus)
    if !_has_dense_core(m)
        d1 = 0.0
        d2 = 0.0
        @inbounds @simd for i in 1:D
            dq = q_plus[i] - q_minus[i]
            d1 += dq * (m.inv_mass[i] * p_minus[i])
            d2 += dq * (m.inv_mass[i] * p_plus[i])
        end
        return (d1 >= 0.0) && (d2 >= 0.0)
    end
    vm = Vector{Float64}(undef, D)
    vp = Vector{Float64}(undef, D)
    _velocity!(vm, p_minus, m)
    _velocity!(vp, p_plus, m)
    d1 = 0.0
    d2 = 0.0
    @inbounds @simd for i in 1:D
        dq = q_plus[i] - q_minus[i]
        d1 += dq * vm[i]
        d2 += dq * vp[i]
    end
    return (d1 >= 0.0) && (d2 >= 0.0)
end

function _extract_core_indices(ldp::ContinuousBlockLogDensity, max_core::Int)::Vector{Int}
    core = Int[]
    @inbounds for sp in ldp.specs
        if sp.kind == :timetree_heights
            # Root height coordinate is always sp.offset (invariant to non-root topology moves)
            push!(core, sp.offset)
        elseif sp.kind == :continuous && !(sp.bijector isa BranchRateBijector) && sp.dim <= max_core
            # Keep scalar/low-dim hyperparameters (mean_rate, clock_sd, kappa, epidemic params) in dense core,
            # while high-dim per-branch relaxed-clock rate vectors stay diagonal!
            if length(core) + sp.dim <= max_core
                for j in 0:(sp.dim - 1)
                    push!(core, sp.offset + j)
                end
            end
        end
    end
    return length(core) <= max_core ? core : Int[]
end

function _topology_fingerprint(dag::ModelDAG, ldp::ContinuousBlockLogDensity)::UInt64
    h = UInt64(0x9e3779b97f4a7c15)
    @inbounds for sp in ldp.specs
        if sp.kind == :timetree_heights
            tr = dag[sp.name]::TimeTree
            h = hash(tr.parent, h)
        end
    end
    return h
end

"""
    NUTSOperator <: AbstractPhyloOperator

Adaptive No-U-Turn Sampler (or fixed-trajectory HMC when `use_nuts=false`)
operating jointly on all unconstrained continuous parameters + branch lengths
or internal node heights of a [`ModelDAG`](@ref) via `LogDensityProblems` and
our \$O(N)\$ analytical pruning gradient engine.

During burn-in (`adapt = true`), learns a structured block-dense + diagonal
Euclidean inverse mass matrix over expanding Stan-style adaptation windows:
- Continuous parameters and `TimeTree` root height(s) share a shrunk dense
  covariance block (`dense_core = true`, up to `max_core_dim = 24`), rotating
  directly onto the `(clock_rate, root_height, birth_rate)` correlation ridge.
- Remaining internal `TimeTree` height ratios use regularized diagonal variances
  whenever the tree topology is fixed across the adaptation window.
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
    dense_core::Bool
    max_core_dim::Int
    ncp_branch_rates::Bool
    core_idx::Vector{Int}
    core_L::Matrix{Float64}
    core_Sigma::Matrix{Float64}
    core_m2::Matrix{Float64}
    next_adapt_n::Int
    topo_hash::UInt64
    topo_changed_in_window::Bool
    topo_changed_ever::Bool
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
    dense_core::Bool = true,
    max_core_dim::Int = 24,
    ncp_branch_rates::Bool = true,
    weight::Float64 = 20.0
)
    pvec = params === nothing ? nothing : collect(Symbol, params)
    return NUTSOperator(
        pvec, include_continuous, include_trees, use_nuts, n_leapfrog, max_depth,
        step_size, Float64[], 0, Float64[], Float64[], adapt_mass,
        dense_core, max_core_dim, ncp_branch_rates,
        Int[], Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0),
        25, UInt64(0), false, false,
        DualAveragingState(step_size; target_accept=target_accept),
        true, weight, OperatorStats()
    )
end

function _current_metric(op::NUTSOperator, D::Int)::_BlockMetric
    is_core = falses(D)
    @inbounds for idx in op.core_idx
        if 1 <= idx <= D
            is_core[idx] = true
        end
    end
    return _BlockMetric(op.inv_mass, op.core_idx, is_core, op.core_L, op.core_Sigma)
end

function _leapfrog_step(
    ldp::ContinuousBlockLogDensity,
    q::Vector{Float64},
    p::Vector{Float64},
    grad::Vector{Float64},
    eps::Float64,
    metric::_BlockMetric
)
    D = length(q)
    half_eps = 0.5 * eps
    p_half = Vector{Float64}(undef, D)
    @inbounds @simd for i in 1:D
        p_half[i] = muladd(half_eps, grad[i], p[i])
    end
    vel = Vector{Float64}(undef, D)
    _velocity!(vel, p_half, metric)
    q_new = Vector{Float64}(undef, D)
    @inbounds @simd for i in 1:D
        q_new[i] = muladd(eps, vel[i], q[i])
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

function _find_reasonable_epsilon(
    ldp::ContinuousBlockLogDensity,
    q0::Vector{Float64},
    lp0::Float64,
    g0::Vector{Float64},
    metric::_BlockMetric,
    eps_init::Float64,
    rng::AbstractRNG
)::Float64
    eps = clamp(eps_init, 1e-4, 1.0)
    p0 = _sample_momentum(rng, metric)
    H0 = -lp0 + _kinetic(p0, metric)
    _, p1, lp1, _ = _leapfrog_step(ldp, q0, p0, g0, eps, metric)
    H1 = isfinite(lp1) ? (-lp1 + _kinetic(p1, metric)) : Inf
    log_r = H0 - H1
    a = (isfinite(log_r) && log_r > log(0.5)) ? 1.0 : -1.0
    for _ in 1:8
        eps_next = a > 0.0 ? 2.0 * eps : 0.5 * eps
        if eps_next < 1e-4 || eps_next > 2.0
            break
        end
        _, p_t, lp_t, _ = _leapfrog_step(ldp, q0, p0, g0, eps_next, metric)
        H_t = isfinite(lp_t) ? (-lp_t + _kinetic(p_t, metric)) : Inf
        lr_t = H0 - H_t
        if a > 0.0
            if !(isfinite(lr_t) && lr_t > log(0.5))
                break
            end
            eps = eps_next
        else
            eps = eps_next
            if isfinite(lr_t) && lr_t > log(0.5)
                break
            end
        end
    end
    return clamp(eps, 1e-4, 1.5)
end

@inline function _all_native_ctmc_caches(ldp::ContinuousBlockLogDensity)::Bool
    @inbounds for nd in ldp.clamped_ctmcs
        nd.cache isa TreeLikelihoodCache || return false
    end
    return true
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
    metric::_BlockMetric,
    rng::AbstractRNG
)
    if depth == 0
        q1, p1, lp1, g1 = _leapfrog_step(ldp, q, p, grad, dir * eps, metric)
        H1 = isfinite(lp1) ? (-lp1 + _kinetic(p1, metric)) : Inf
        dH = H1 - H0
        divergent = !(isfinite(H1)) || (dH > 1000.0)
        log_w = divergent ? -Inf : -dH
        alpha = divergent ? 0.0 : min(1.0, exp(-dH))
        return (q1, p1, g1, q1, p1, g1, q1, lp1, log_w, !divergent, alpha, 1)
    end

    # First half-subtree
    qm, pm, gm, qp, pp, gp, q_prop, lp_prop, lw1, valid1, alpha1, n1 =
        _build_nuts_tree(ldp, q, p, grad, dir, depth - 1, eps, H0, metric, rng)

    if !valid1
        return (qm, pm, gm, qp, pp, gp, q_prop, lp_prop, lw1, false, alpha1, n1)
    end

    # Second half-subtree
    if dir == -1
        qm, pm, gm, _, _, _, q_prop2, lp_prop2, lw2, valid2, alpha2, n2 =
            _build_nuts_tree(ldp, qm, pm, gm, dir, depth - 1, eps, H0, metric, rng)
    else
        _, _, _, qp, pp, gp, q_prop2, lp_prop2, lw2, valid2, alpha2, n2 =
            _build_nuts_tree(ldp, qp, pp, gp, dir, depth - 1, eps, H0, metric, rng)
    end

    lw_tot = logaddexp(lw1, lw2)
    if isfinite(lw2) && log(rand(rng)) < (lw2 - lw_tot)
        q_prop = q_prop2
        lp_prop = lp_prop2
    end

    no_uturn = valid2 && _check_uturn(qm, qp, pm, pp, metric)
    return (qm, pm, gm, qp, pp, gp, q_prop, lp_prop, lw_tot, no_uturn, alpha1 + alpha2, n1 + n2)
end

function _update_block_metric!(op::NUTSOperator, ldp::ContinuousBlockLogDensity)::Bool
    n = op.welford_n
    n >= 10 || return false
    D = length(op.inv_mass)
    updated = false
    adapt_internal_heights = !op.topo_changed_in_window

    # 1. Regularized diagonal variances
    @inbounds for (si, sp) in enumerate(ldp.specs)
        is_ncp_br = ldp.ncp_br_mask[si]
        nt_br = 0
        r_br = 0
        if is_ncp_br && sp.bijector isa BranchRateBijector
            bj_br = sp.bijector::BranchRateBijector
            r_br = bj_br.root_idx
            nt_br = r_br - 1 # APE convention: tips 1:ntips, root = ntips + 1, internals > ntips + 1
        end
        for j in 0:(sp.dim - 1)
            i = sp.offset + j
            if sp.kind == :timetree_heights && j > 0 && !adapt_internal_heights
                continue
            end
            if is_ncp_br && !adapt_internal_heights
                # Under topology moves, internal branch-rate slots can swap clades or root slots;
                # keep internal NCP slots at unit prior variance while gently adapting tip slots.
                u_slot = (j + 1) < r_br ? (j + 1) : (j + 2)
                if u_slot > nt_br
                    op.inv_mass[i] = 1.0
                    continue
                end
                sample_var = op.welford_m2[i] / (n - 1)
                reg_var = (n / (n + 10.0)) * sample_var + (10.0 / (n + 10.0)) * 1.0
                op.inv_mass[i] = clamp(reg_var, 1e-2, 4.0)
                updated = true
                continue
            end
            sample_var = op.welford_m2[i] / (n - 1)
            prior_var = is_ncp_br ? 1.0 : 0.1
            reg_var = (n / (n + 5.0)) * sample_var + (5.0 / (n + 5.0)) * prior_var
            op.inv_mass[i] = clamp(reg_var, 1e-4, 25.0)
            updated = true
        end
    end

    # 2. Regularized dense covariance over core_idx (continuous params + root heights)
    #    Only enable off-diagonal correlations once the window has enough post-transient draws (n >= 40)
    c = length(op.core_idx)
    if op.dense_core && c >= 2 && n >= 40 && size(op.core_m2) == (c, c)
        shrink_diag = 5.0 / (n + 5.0)
        shrink_off = 15.0 / (n + 15.0)
        Sigma = Matrix{Float64}(undef, c, c)
        @inbounds for a in 1:c
            ia = op.core_idx[a]
            for b in 1:c
                s_ab = op.core_m2[a, b] / (n - 1)
                if a == b
                    Sigma[a, a] = clamp((1.0 - shrink_diag) * s_ab + shrink_diag * op.inv_mass[ia], 1e-4, 25.0)
                else
                    Sigma[a, b] = (1.0 - shrink_off) * s_ab
                end
            end
        end
        # Ensure strict positive-definiteness via symmetric eigendecomposition floor
        eig = eigen(Symmetric(Sigma))
        vals = clamp.(eig.values, 1e-4, 25.0)
        Sigma_spd = eig.vectors * Diagonal(vals) * transpose(eig.vectors)
        Sigma_spd = 0.5 .* (Sigma_spd .+ transpose(Sigma_spd))
        chol = cholesky(Symmetric(Sigma_spd); check = false)
        if issuccess(chol)
            op.core_L = Matrix{Float64}(chol.L)
            op.core_Sigma = Sigma_spd
            @inbounds for a in 1:c
                op.inv_mass[op.core_idx[a]] = Sigma_spd[a, a]
            end
            updated = true
        end
    end
    return updated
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
        include_jacobian = true,
        ncp_branch_rates = op.ncp_branch_rates
    )
    D = LogDensityProblems.dimension(ldp)
    D == 0 && return false

    th = _topology_fingerprint(dag, ldp)
    if length(op.inv_mass) != D
        op.inv_mass = ones(Float64, D)
        op.welford_n = 0
        op.welford_mean = zeros(Float64, D)
        op.welford_m2 = zeros(Float64, D)
        op.core_idx = op.dense_core ? _extract_core_indices(ldp, op.max_core_dim) : Int[]
        c = length(op.core_idx)
        op.core_L = Matrix{Float64}(undef, 0, 0)
        op.core_Sigma = Matrix{Float64}(undef, 0, 0)
        op.core_m2 = c >= 2 ? zeros(Float64, c, c) : Matrix{Float64}(undef, 0, 0)
        op.next_adapt_n = 25
        op.topo_hash = th
        op.topo_changed_in_window = false
    elseif th != op.topo_hash
        op.topo_changed_ever = true
        op.adapt && (op.topo_changed_in_window = true)
        op.topo_hash = th
    end

    metric = _current_metric(op, D)

    checkpoint!(dag)
    q0 = pack_unconstrained(ldp)
    lp0, g0 = LogDensityProblems.logdensity_and_gradient(ldp, q0)
    if !isfinite(lp0) || any(!isfinite, g0)
        rollback!(dag)
        _invalidate_ctmc_partials!(dag)
        return false
    end

    # Sample momentum p ~ N(0, M)
    p0 = _sample_momentum(rng, metric)
    H0 = -lp0 + _kinetic(p0, metric)
    eps = op.adapt ? exp(op.da.log_eps) : exp(op.da.log_eps_bar)
    # Reversible multi-scale mixture for joint-topology NUTS after burn-in:
    # 0.85 * K(eps) + 0.15 * K(0.25*eps) preserves exact detailed balance while
    # preventing stalls if a topology move transiently creates a tight branch!
    if !op.adapt && op.topo_changed_ever && rand(rng) < 0.15
        eps *= 0.25
    end

    accepted = false
    accept_stat = 0.0
    q_final = q0

    if !op.use_nuts
        # Fixed-trajectory HMC
        q, p, lp, g = copy(q0), copy(p0), lp0, copy(g0)
        ok = true
        for _ in 1:op.n_leapfrog
            q, p, lp, g = _leapfrog_step(ldp, q, p, g, eps, metric)
            if !isfinite(lp)
                ok = false
                break
            end
        end
        if ok
            H1 = -lp + _kinetic(p, metric)
            dH = H1 - H0
            accept_stat = isfinite(dH) ? min(1.0, exp(-dH)) : 0.0
            if rand(rng) < accept_stat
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
        lw_cur = 0.0
        alpha_sum = 0.0
        n_alpha = 0

        for depth in 0:(op.max_depth - 1)
            dir = rand(rng, Bool) ? 1 : -1
            if dir == -1
                qm, pm, gm, _, _, _, q_cand, _, lw_sub, valid, a_sub, n_sub =
                    _build_nuts_tree(ldp, qm, pm, gm, dir, depth, eps, H0, metric, rng)
            else
                _, _, _, qp, pp, gp, q_cand, _, lw_sub, valid, a_sub, n_sub =
                    _build_nuts_tree(ldp, qp, pp, gp, dir, depth, eps, H0, metric, rng)
            end
            alpha_sum += a_sub
            n_alpha += n_sub

            if valid && isfinite(lw_sub)
                if log(rand(rng)) < min(0.0, lw_sub - lw_cur)
                    q_cur = q_cand
                    accepted = true
                end
            end
            lw_cur = logaddexp(lw_cur, lw_sub)
            if !valid || !_check_uturn(qm, qp, pm, pp, metric)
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
        if op.adapt_mass
            q_now = accepted ? q_final : q0
            op.welford_n += 1
            n = op.welford_n
            c = length(op.core_idx)
            # Save core deltas before updating welford_mean for exact Welford covariance update
            if c >= 2 && size(op.core_m2) == (c, c)
                d1_core = Vector{Float64}(undef, c)
                @inbounds for a in 1:c
                    ia = op.core_idx[a]
                    d1_core[a] = q_now[ia] - op.welford_mean[ia]
                end
                @inbounds for i in 1:D
                    delta = q_now[i] - op.welford_mean[i]
                    op.welford_mean[i] += delta / n
                    delta2 = q_now[i] - op.welford_mean[i]
                    op.welford_m2[i] += delta * delta2
                end
                @inbounds for a in 1:c
                    ia = op.core_idx[a]
                    d2_a = q_now[ia] - op.welford_mean[ia]
                    for b in 1:c
                        op.core_m2[a, b] += d2_a * d1_core[b]
                    end
                end
            else
                @inbounds for i in 1:D
                    delta = q_now[i] - op.welford_mean[i]
                    op.welford_mean[i] += delta / n
                    delta2 = q_now[i] - op.welford_mean[i]
                    op.welford_m2[i] += delta * delta2
                end
            end

            if n >= op.next_adapt_n
                updated = _update_block_metric!(op, ldp)
                if updated
                    # Re-center step size cleanly for the newly preconditioned metric
                    metric_new = _current_metric(op, D)
                    checkpoint!(dag)
                    q_cur_eval = pack_unconstrained(ldp)
                    lp_cur_eval, g_cur_eval = LogDensityProblems.logdensity_and_gradient(ldp, q_cur_eval)
                    eps_new = if isfinite(lp_cur_eval) && !any(!isfinite, g_cur_eval)
                        _find_reasonable_epsilon(ldp, q_cur_eval, lp_cur_eval, g_cur_eval, metric_new, exp(op.da.log_eps_bar), rng)
                    else
                        0.05
                    end
                    rollback!(dag)
                    _invalidate_ctmc_partials!(dag)
                    op.da = DualAveragingState(eps_new; target_accept=op.da.target_accept)
                    op.step_size = eps_new
                end
                # Start next expanding Stan-style window cleanly (discarding early pre-convergence drift)
                op.next_adapt_n = max(n + 35, round(Int, 1.8 * n))
                op.welford_n = 0
                fill!(op.welford_mean, 0.0)
                fill!(op.welford_m2, 0.0)
                !isempty(op.core_m2) && fill!(op.core_m2, 0.0)
                op.topo_changed_in_window = false
            end
        end
    end
    return accepted
end
