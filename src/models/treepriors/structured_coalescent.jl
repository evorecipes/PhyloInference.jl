# ==============================================================================
# src/models/treepriors/structured_coalescent.jl
# Smooth, ForwardDiff-differentiable multi-deme structured coalescent ODE engine:
# - DemographicTrajectory{T} with smooth linear interpolation in backward height
# - Pure-Julia type-generic RK4 forward demographic ODE solver (compatible with
#   ForwardDiff.Dual in epidemiological parameters & initial conditions)
# - Smooth RK4 backward structured coalescent ODE integrators supporting:
#     * :PL2    (Volz 2012 / phydynR dPikL1 / Phylodynamics.jl default)
#     * :MASCOT (Müller, Rasmussen & Stadler 2017 marginal approximation)
#     * :QL     (Volz 2012 fast aggregate Q-A-L approximation)
# - First-class differentiable priors usable directly in @phylomodel:
#     * IslandStructuredCoalescentPrior (equilibrium multi-deme island model)
#     * ODEStructuredCoalescentPrior    (arbitrary compartmental epidemic ODE)
#     * StructuredCoalescentTrajectoryPrior (precomputed / Phylodynamics TFGY)
#     * SIRStructuredCoalescentPrior / TwoDemeSISStructuredCoalescentPrior helpers
# ==============================================================================

"""
    DemographicTrajectory{T<:Real}

Time-varying (or constant) multi-deme epidemiological demographic history stored
in **backward time** (height `h = t_max - t >= 0`), ready for smooth linear
interpolation and `ForwardDiff`-differentiable structured coalescent integration.

Fields:
- `heights::Vector{Float64}`: ascending backward-time grid `0.0 = h[1] <= ... <= h[K]`
- `Fs::Vector{Matrix{T}}`: `m × m` birth/transmission rate matrices `F[k, l]`
  (forward-in-time transmission flux from deme `k` to deme `l`)
- `Gs::Vector{Matrix{T}}`: `m × m` migration flux matrices `G[k, l]`
  (forward-in-time migration flux from deme `k` to deme `l`)
- `Ys::Vector{Vector{T}}`: length-`m` deme population size vectors `Y[k] > 0`
- `demes::Vector{String}`: deme names (length `m`)
- `constant::Bool`: `true` if `K == 1` (time-homogeneous equilibrium trajectory)
"""
struct DemographicTrajectory{T<:Real} <: AbstractDemographicTrajectory
    heights::Vector{Float64}
    Fs::Vector{Matrix{T}}
    Gs::Vector{Matrix{T}}
    Ys::Vector{Vector{T}}
    demes::Vector{String}
    constant::Bool
end

function DemographicTrajectory(
    heights::AbstractVector{<:Real},
    Fs::AbstractVector{<:AbstractMatrix{T}},
    Gs::AbstractVector{<:AbstractMatrix{T}},
    Ys::AbstractVector{<:AbstractVector{T}};
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing
) where {T<:Real}
    K = length(heights)
    K >= 1 || error("DemographicTrajectory requires at least 1 time point")
    length(Fs) == K && length(Gs) == K && length(Ys) == K ||
        error("heights, Fs, Gs, Ys must have equal length")
    m = length(Ys[1])
    dnames = demes === nothing ? ["D$k" for k in 1:m] : String.(demes)
    length(dnames) == m || error("demes length ($(length(dnames))) != number of demes ($m)")
    hs = Float64.(heights)
    issorted(hs) || error("DemographicTrajectory heights must be sorted ascending")
    Tf = typeof(float(zero(T)))
    Fs_c = [Matrix{Tf}(F) for F in Fs]
    Gs_c = [Matrix{Tf}(G) for G in Gs]
    Ys_c = [Vector{Tf}(Y) for Y in Ys]
    return DemographicTrajectory{Tf}(hs, Fs_c, Gs_c, Ys_c, dnames, K == 1)
end

"""Constant (equilibrium) `DemographicTrajectory` with zero interpolation overhead."""
function constant_trajectory(
    F::AbstractMatrix{<:Real},
    G::AbstractMatrix{<:Real},
    Y::AbstractVector{<:Real};
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing
)
    m = length(Y)
    size(F) == (m, m) && size(G) == (m, m) || error("F and G must be $m × $m")
    T = promote_type(typeof(float(zero(eltype(F)))), typeof(float(zero(eltype(G)))), typeof(float(zero(eltype(Y)))))
    dnames = demes === nothing ? ["D$k" for k in 1:m] : String.(demes)
    return DemographicTrajectory{T}(
        [0.0],
        [Matrix{T}(F)],
        [Matrix{T}(G)],
        [Vector{T}(Y)],
        dnames,
        true
    )
end

demes(traj::DemographicTrajectory) = traj.demes
ndemes(traj::DemographicTrajectory) = length(traj.demes)
trajectory_heights(traj::DemographicTrajectory) = traj.heights
trajectory_times(traj::DemographicTrajectory; t_max::Float64 = traj.heights[end]) = t_max .- traj.heights
birth_matrices(traj::DemographicTrajectory) = traj.Fs
migration_matrices(traj::DemographicTrajectory) = traj.Gs
population_vectors(traj::DemographicTrajectory) = traj.Ys

# Smooth linear interpolation of (F(h), G(h), Y(h)) into preallocated buffers
@inline function _interp_fgy!(
    F_out::Matrix{R},
    G_out::Matrix{R},
    Y_out::Vector{R},
    traj::DemographicTrajectory{T},
    h::S
) where {R<:Real, T<:Real, S<:Real}
    m = length(Y_out)
    if traj.constant || length(traj.heights) == 1
        F1 = traj.Fs[1]; G1 = traj.Gs[1]; Y1 = traj.Ys[1]
        @inbounds for j in 1:m
            Y_out[j] = Y1[j]
            for i in 1:m
                F_out[i, j] = F1[i, j]
                G_out[i, j] = G1[i, j]
            end
        end
        return nothing
    end

    hs = traj.heights
    K = length(hs)
    hv = ForwardDiff.value(h)
    if hv <= hs[1]
        F1 = traj.Fs[1]; G1 = traj.Gs[1]; Y1 = traj.Ys[1]
        @inbounds for j in 1:m
            Y_out[j] = Y1[j]
            for i in 1:m
                F_out[i, j] = F1[i, j]
                G_out[i, j] = G1[i, j]
            end
        end
        return nothing
    elseif hv >= hs[K]
        FK = traj.Fs[K]; GK = traj.Gs[K]; YK = traj.Ys[K]
        @inbounds for j in 1:m
            Y_out[j] = YK[j]
            for i in 1:m
                F_out[i, j] = FK[i, j]
                G_out[i, j] = GK[i, j]
            end
        end
        return nothing
    end

    idx = clamp(searchsortedlast(hs, hv), 1, K - 1)
    h_lo = hs[idx]
    h_hi = hs[idx + 1]
    inv_dh = 1.0 / max(h_hi - h_lo, 1e-15)
    w = (h - h_lo) * inv_dh
    omw = one(w) - w

    F0 = traj.Fs[idx]; F1 = traj.Fs[idx + 1]
    G0 = traj.Gs[idx]; G1 = traj.Gs[idx + 1]
    Y0 = traj.Ys[idx]; Y1 = traj.Ys[idx + 1]

    @inbounds for j in 1:m
        Y_out[j] = omw * Y0[j] + w * Y1[j]
        for i in 1:m
            F_out[i, j] = omw * F0[i, j] + w * F1[i, j]
            G_out[i, j] = omw * G0[i, j] + w * G1[i, j]
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Type-Generic Pure-Julia RK4 Forward Demographic ODE Solver
# ------------------------------------------------------------------------------

# Infer scalar element type from params (NamedTuple, Tuple, Vector, Dict, Number)
_param_eltype(x::Real) = typeof(float(x))
_param_eltype(x::AbstractArray{<:Real}) = typeof(float(zero(eltype(x))))
_param_eltype(x::Tuple) = isempty(x) ? Float64 : mapreduce(_param_eltype, promote_type, x)
_param_eltype(x::NamedTuple) = isempty(x) ? Float64 : mapreduce(_param_eltype, promote_type, values(x))
_param_eltype(x::AbstractDict) = isempty(x) ? Float64 : mapreduce(_param_eltype, promote_type, values(x))
_param_eltype(::Any) = Float64

"""
    solve_demographic_ode(ode_rhs!, u0, tspan, fgy_fn, params;
                          m::Int, demes = nothing, nsteps::Int = 200) -> DemographicTrajectory

Solve a compartmental epidemic ODE `du/dt = ode_rhs!(du, u, params, t)` forward
from `t0` to `t1` using fixed-step 4th-order Runge-Kutta (RK4), then evaluate
`(F, G, Y) = fgy_fn(u, params, t)` at every grid point and return a backward-time
[`DemographicTrajectory`](@ref) (`heights = [0.0, ..., t1 - t0]`).

Because the solver is 100% type-generic pure Julia with a fixed integration grid,
`ForwardDiff.Dual` numbers propagate smoothly and with zero step-size
discontinuities from `params` and `u0` through the ODE solution into `(F, G, Y)`.
"""
function solve_demographic_ode(
    ode_rhs!::F1,
    u0_spec,
    tspan::Tuple{Real, Real},
    fgy_fn::F2,
    params;
    m::Int,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    nsteps::Int = 200
) where {F1, F2}
    t0 = Float64(tspan[1])
    t1 = Float64(tspan[2])
    t1 > t0 || error("ODE tspan must satisfy t1 > t0 (got ($t0, $t1))")
    nsteps >= 2 || error("ODE nsteps must be >= 2")

    u0_raw = u0_spec isa Function ? u0_spec(params) : u0_spec
    T = promote_type(_param_eltype(params), _param_eltype(u0_raw))

    d = length(u0_raw)
    u = Vector{T}(undef, d)
    @inbounds for i in 1:d
        u[i] = T(u0_raw[i])
    end

    dt = (t1 - t0) / nsteps
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    k1 = Vector{T}(undef, d)
    k2 = Vector{T}(undef, d)
    k3 = Vector{T}(undef, d)
    k4 = Vector{T}(undef, d)
    utmp = Vector{T}(undef, d)

    K = nsteps + 1
    heights = Vector{Float64}(undef, K)
    Fs = Vector{Matrix{T}}(undef, K)
    Gs = Vector{Matrix{T}}(undef, K)
    Ys = Vector{Vector{T}}(undef, K)

    # Record at forward index j (1 -> t0, K -> t1), stored in backward order (K - j + 1)
    @inline function _record_state!(fwd_idx::Int, u_cur, t_cur::Float64)
        bwd_idx = K - fwd_idx + 1
        heights[bwd_idx] = max(0.0, t1 - t_cur)
        F_raw, G_raw, Y_raw = fgy_fn(u_cur, params, t_cur)
        F_mat = Matrix{T}(undef, m, m)
        G_mat = Matrix{T}(undef, m, m)
        Y_vec = Vector{T}(undef, m)
        @inbounds for j in 1:m
            Y_vec[j] = T(Y_raw[j])
            for i in 1:m
                F_mat[i, j] = T(F_raw[i, j])
                G_mat[i, j] = T(G_raw[i, j])
            end
        end
        Fs[bwd_idx] = F_mat
        Gs[bwd_idx] = G_mat
        Ys[bwd_idx] = Y_vec
        return nothing
    end

    _record_state!(1, u, t0)

    for step in 1:nsteps
        t_cur = t0 + (step - 1) * dt
        t_mid = t_cur + half_dt
        t_nxt = t0 + step * dt

        ode_rhs!(k1, u, params, t_cur)
        @inbounds for i in 1:d
            utmp[i] = u[i] + half_dt * k1[i]
        end
        ode_rhs!(k2, utmp, params, t_mid)
        @inbounds for i in 1:d
            utmp[i] = u[i] + half_dt * k2[i]
        end
        ode_rhs!(k3, utmp, params, t_mid)
        @inbounds for i in 1:d
            utmp[i] = u[i] + dt * k3[i]
        end
        ode_rhs!(k4, utmp, params, t_nxt)

        @inbounds for i in 1:d
            u[i] = u[i] + sixth_dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
        end

        _record_state!(step + 1, u, t_nxt)
    end

    # Ensure exact 0.0 at heights[1]
    heights[1] = 0.0
    dnames = demes === nothing ? ["D$k" for k in 1:m] : String.(demes)
    return DemographicTrajectory{T}(heights, Fs, Gs, Ys, dnames, false)
end

# ------------------------------------------------------------------------------
# Tip Sample-State Normalization Helper
# ------------------------------------------------------------------------------

function _normalize_sample_states(
    nt::Int,
    m::Int;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    tree::Union{Nothing, TimeTree} = nothing
)::Matrix{Float64}
    if sample_states !== nothing
        size(sample_states) == (nt, m) ||
            error("sample_states must have size ($nt, $m), got $(size(sample_states))")
        S = Float64.(sample_states)
        for i in 1:nt
            s = sum(view(S, i, :))
            s > 0.0 || error("sample_states row $i sums to 0")
            S[i, :] ./= s
        end
        return S
    end

    S = zeros(Float64, nt, m)
    if tip_states !== nothing
        length(tip_states) == nt || error("tip_states length ($(length(tip_states))) != ntips ($nt)")
        for i in 1:nt
            st = tip_states[i]
            (1 <= st <= m) || error("tip_states[$i] = $st out of range 1:$m")
            S[i, st] = 1.0
        end
        return S
    elseif tree !== nothing
        for i in 1:nt
            raw = get(tree.node_metadata[i], "type", 1)
            st = raw isa Integer ? Int(raw) : something(tryparse(Int, string(raw)), 1)
            st = clamp(st, 1, m)
            S[i, st] = 1.0
        end
        return S
    else
        # Uniform over demes if unspecified
        fill!(S, 1.0 / m)
        return S
    end
end

# ------------------------------------------------------------------------------
# Smooth Differentiable Backward Structured Coalescent ODE Integrators
# ------------------------------------------------------------------------------

# Compute RHS (dP, dL) at height h for :PL2 or :MASCOT
@inline function _sc_pl_rhs!(
    dP::Matrix{R},
    Rmat::Matrix{R},
    phi::Matrix{R},
    A::Vector{R},
    Yeff::Vector{R},
    uvec::Vector{R},
    F::Matrix{R},
    G::Matrix{R},
    Y::Vector{R},
    P::Matrix{R},
    n_ext::Int,
    m::Int,
    min_y::Float64,
    is_mascot::Bool,
    enforce_pop_bound::Bool,
    finite_sample_F::Bool = false
)::R where {R<:Real}
    # 1. Aggregate extant counts A[k] = sum_z P[k, z]
    @inbounds for k in 1:m
        s = zero(R)
        for z in 1:n_ext
            s += P[k, z]
        end
        A[k] = s
    end

    # 2. Effective population sizes Yeff[k] & unsampled fraction u_k
    @inbounds for k in 1:m
        yk = Y[k]
        ak = A[k]
        if enforce_pop_bound
            ye = yk > ak ? yk : ak
            ye = ye > min_y ? ye : R(min_y)
            Yeff[k] = ye
            if yk > ak
                diff_ya = yk - ak
                denom = ye > one(R) ? ye : one(R)
                uv = diff_ya / denom
                uvec[k] = uv > one(R) ? one(R) : uv
            else
                uvec[k] = zero(R)
            end
        else
            ye = yk > min_y ? yk : R(min_y)
            Yeff[k] = ye
            if finite_sample_F
                uk_raw = (ye - ak) / ye
                uk_p = ForwardDiff.value(uk_raw)
                uvec[k] = uk_p <= 0.0 ? zero(R) : (uk_p >= 1.0 ? one(R) : uk_raw)
            else
                uvec[k] = one(R)
            end
        end
    end

    # 3. Coalescence rate matrix phi[k, l] = F[k, l] / (Yeff[k] * Yeff[l]) and transition matrix Rmat
    @inbounds for l in 1:m
        inv_Yl = one(R) / Yeff[l]
        for k in 1:m
            phi[k, l] = F[k, l] * inv_Yl / Yeff[k]
            if k == l
                Rmat[k, l] = zero(R)
            else
                Rmat[k, l] = (F[k, l] * uvec[k] + G[k, l]) * inv_Yl
            end
        end
    end
    @inbounds for k in 1:m
        s = zero(R)
        for l in 1:m
            l != k && (s += Rmat[l, k])
        end
        Rmat[k, k] = -s
    end

    # 4. Lineage migration/transmission derivative dP = Rmat * P
    @inbounds for z in 1:n_ext
        for k in 1:m
            acc = zero(R)
            for l in 1:m
                acc += Rmat[k, l] * P[l, z]
            end
            dP[k, z] = acc
        end
    end

    # 5. Pairwise coalescent hazard dL (and optional MASCOT non-coalescence conditioning in dP)
    dL = zero(R)
    if !is_mascot
        # Algebraic identity: sum_z p[k,z]*(A[l] - p[l,z]) = A[k]*A[l] - sum_z p[k,z]*p[l,z]
        @inbounds for k in 1:m
            Ak = A[k]
            for l in 1:m
                phi_sym = phi[k, l] + phi[l, k]
                s_kl = zero(R)
                for z in 1:n_ext
                    s_kl += P[k, z] * P[l, z]
                end
                pair_kl = Ak * A[l] - s_kl
                if ForwardDiff.value(pair_kl) > 0.0
                    dL += (0.5 * phi_sym) * pair_kl
                end
            end
        end
    else
        # MASCOT (Müller et al. 2017 Eq. 2): lineage-specific non-coalescence conditioning
        # dp_{k,z}/dh += -p_{k,z} * h_{k,z} + p_{k,z} * (sum_a p_{a,z} * h_{a,z})
        # preserves sum_k p_{k,z} == 1 identically!
        @inbounds for z in 1:n_ext
            lam_z = zero(R)
            for k in 1:m
                hkz = zero(R)
                for l in 1:m
                    rem_l = A[l] - P[l, z]
                    if ForwardDiff.value(rem_l) > 0.0
                        hkz += (phi[k, l] + phi[l, k]) * rem_l
                    end
                end
                pkz = P[k, z]
                lam_z += pkz * hkz
                dP[k, z] -= pkz * hkz
            end
            dL += 0.5 * lam_z
            for k in 1:m
                dP[k, z] += P[k, z] * lam_z
            end
        end
    end

    return dL
end

# Choose smooth primal-only substep count guaranteeing RK4 stability & accuracy
function _choose_nsubsteps(
    traj::DemographicTrajectory,
    h0_val::Float64,
    h1_val::Float64,
    min_substeps::Int,
    step_size_res::Float64,
    min_y::Float64
)::Int
    span = h1_val - h0_val
    span <= 0.0 && return 0

    n_grid = min_substeps
    if !traj.constant && length(traj.heights) > 1
        dt_grid = (traj.heights[end] - traj.heights[1]) / (length(traj.heights) - 1)
        if dt_grid > 0.0
            n_grid = max(n_grid, ceil(Int, span / (dt_grid / max(1.0, step_size_res))))
        end
    end

    # Estimate maximum exit rate max_l sum_{k != l} (F[k,l] + G[k,l]) / max(Y[l], min_y)
    # at interval midpoint to keep dh * max_rate <= 0.35 (well inside RK4 stability radius 2.78)
    m = ndemes(traj)
    idx = if traj.constant || length(traj.heights) == 1
        1
    else
        hmid = 0.5 * (h0_val + h1_val)
        clamp(searchsortedlast(traj.heights, hmid), 1, length(traj.heights))
    end
    F_ref = traj.Fs[idx]
    G_ref = traj.Gs[idx]
    Y_ref = traj.Ys[idx]
    max_rate = 0.0
    @inbounds for l in 1:m
        yl = max(ForwardDiff.value(Y_ref[l]), min_y)
        rsum = 0.0
        for k in 1:m
            k == l && continue
            rsum += (ForwardDiff.value(F_ref[k, l]) + ForwardDiff.value(G_ref[k, l])) / yl
        end
        max_rate = max(max_rate, rsum)
    end
    n_stab = max_rate > 0.0 ? ceil(Int, span * max_rate / 0.35) : 1
    return clamp(max(n_grid, n_stab), min_substeps, 4096)
end

# Smooth coupled RK4 integration of (P, L) over [h0, h1] for :PL2 or :MASCOT
function _integrate_pl_rk4!(
    P::Matrix{R},
    traj::DemographicTrajectory{T},
    h0::S,
    h1::S,
    n_ext::Int,
    m::Int,
    min_substeps::Int,
    step_size_res::Float64,
    min_y::Float64,
    is_mascot::Bool,
    enforce_pop_bound::Bool,
    # Preallocated scratch buffers
    K1::Matrix{R}, K2::Matrix{R}, K3::Matrix{R}, K4::Matrix{R}, Ptmp::Matrix{R},
    Rmat::Matrix{R}, phi::Matrix{R}, A::Vector{R}, Yeff::Vector{R}, uvec::Vector{R},
    Fbuf::Matrix{R}, Gbuf::Matrix{R}, Ybuf::Vector{R};
    finite_sample_F::Bool = false
)::R where {R<:Real, T<:Real, S<:Real}
    h0_v = ForwardDiff.value(h0)
    h1_v = ForwardDiff.value(h1)
    (h1_v <= h0_v || n_ext == 0) && return zero(R)

    nsub = _choose_nsubsteps(traj, h0_v, h1_v, min_substeps, step_size_res, min_y)
    dh = (h1 - h0) / nsub
    half_dh = 0.5 * dh
    sixth_dh = dh / 6.0

    L = zero(R)
    for step in 1:nsub
        ha = h0 + (step - 1) * dh
        hm = ha + half_dh
        hb = h0 + step * dh

        # Stage 1 at ha
        _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, ha)
        l1 = _sc_pl_rhs!(K1, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, P, n_ext, m, min_y, is_mascot, enforce_pop_bound, finite_sample_F)

        # Stage 2 at hm
        @inbounds for z in 1:n_ext, k in 1:m
            Ptmp[k, z] = P[k, z] + half_dh * K1[k, z]
        end
        _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hm)
        l2 = _sc_pl_rhs!(K2, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, Ptmp, n_ext, m, min_y, is_mascot, enforce_pop_bound, finite_sample_F)

        # Stage 3 at hm (reuses interpolated Fbuf, Gbuf, Ybuf at hm!)
        @inbounds for z in 1:n_ext, k in 1:m
            Ptmp[k, z] = P[k, z] + half_dh * K2[k, z]
        end
        l3 = _sc_pl_rhs!(K3, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, Ptmp, n_ext, m, min_y, is_mascot, enforce_pop_bound, finite_sample_F)

        # Stage 4 at hb
        @inbounds for z in 1:n_ext, k in 1:m
            Ptmp[k, z] = P[k, z] + dh * K3[k, z]
        end
        _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hb)
        l4 = _sc_pl_rhs!(K4, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, Ptmp, n_ext, m, min_y, is_mascot, enforce_pop_bound, finite_sample_F)

        # RK4 update (analytically preserves column sums == 1!)
        @inbounds for z in 1:n_ext
            for k in 1:m
                P[k, z] = P[k, z] + sixth_dh * (K1[k, z] + 2 * K2[k, z] + 2 * K3[k, z] + K4[k, z])
            end
        end
        L += sixth_dh * (l1 + 2 * l2 + 2 * l3 + l4)
    end
    return L
end

# Smooth coupled RK4 integration of (Q, A, L) over [h0, h1] for :QL
@inline function _sc_ql_rhs!(
    dQ::Matrix{R},
    dA::Vector{R},
    F::Matrix{R},
    G::Matrix{R},
    Y::Vector{R},
    Q::Matrix{R},
    A::Vector{R},
    Atotal::Float64,
    pair_factor::Float64,
    m::Int,
    min_y::Float64,
    enforce_pop_bound::Bool
)::R where {R<:Real}
    sumA = zero(R)
    @inbounds for k in 1:m
        sumA += A[k]
    end
    r = ForwardDiff.value(sumA) > 1e-12 ? (Atotal / sumA) : one(R)

    @inbounds for k in 1:m
        dA[k] = zero(R)
        for z in 1:m
            dQ[k, z] = zero(R)
        end
    end

    dL = zero(R)
    @inbounds for k in 1:m
        Yk = Y[k] > min_y ? Y[k] : R(min_y)
        ak_raw = r * A[k] / Yk
        ak = enforce_pop_bound ? (ForwardDiff.value(ak_raw) > 1.0 ? one(R) : (ForwardDiff.value(ak_raw) < 0.0 ? zero(R) : ak_raw)) : ak_raw
        om_ak = enforce_pop_bound ? (one(R) - ak) : one(R)
        for l in 1:m
            Yl = Y[l] > min_y ? Y[l] : R(min_y)
            al_raw = r * A[l] / Yl
            al = enforce_pop_bound ? (ForwardDiff.value(al_raw) > 1.0 ? one(R) : (ForwardDiff.value(al_raw) < 0.0 ? zero(R) : al_raw)) : al_raw
            om_al = enforce_pop_bound ? (one(R) - al) : one(R)
            if l != k
                rate_kl = om_ak * F[k, l] + G[k, l]
                rate_lk = om_al * F[l, k] + G[l, k]
                dA[k] += rate_kl * al - rate_lk * ak
                inv_Yl = one(R) / Yl
                inv_Yk = one(R) / Yk
                for z in 1:m
                    dQ[k, z] += rate_kl * (Q[l, z] * inv_Yl) - rate_lk * (Q[k, z] * inv_Yk)
                end
                term = ak * al * F[k, l]
                if ForwardDiff.value(term) > 0.0
                    dL += term
                end
            else
                rk_yk = (r * A[k]) / Yk
                term = pair_factor * rk_yk * rk_yk * F[k, k]
                if ForwardDiff.value(term) > 0.0
                    dL += term
                end
            end
        end
    end
    return dL
end

function _integrate_ql_rk4!(
    P::Matrix{R},
    traj::DemographicTrajectory{T},
    h0::S,
    h1::S,
    n_ext::Int,
    m::Int,
    min_substeps::Int,
    step_size_res::Float64,
    min_y::Float64,
    enforce_pop_bound::Bool,
    Fbuf::Matrix{R}, Gbuf::Matrix{R}, Ybuf::Vector{R},
    Q::Matrix{R}, K1Q::Matrix{R}, K2Q::Matrix{R}, K3Q::Matrix{R}, K4Q::Matrix{R}, Qtmp::Matrix{R},
    A::Vector{R}, K1A::Vector{R}, K2A::Vector{R}, K3A::Vector{R}, K4A::Vector{R}, Atmp::Vector{R},
    col_buf::Vector{R}
)::R where {R<:Real, T<:Real, S<:Real}
    h0_v = ForwardDiff.value(h0)
    h1_v = ForwardDiff.value(h1)
    (h1_v <= h0_v || n_ext == 0) && return zero(R)

    @inbounds for k in 1:m
        s = zero(R)
        for z in 1:n_ext
            s += P[k, z]
        end
        A[k] = s
    end
    Atotal = Float64(n_ext)
    pair_factor = Atotal > 1.0 ? ((Atotal - 1.0) / Atotal) : 0.0

    @inbounds for j in 1:m, i in 1:m
        Q[i, j] = (i == j) ? one(R) : zero(R)
    end

    nsub = _choose_nsubsteps(traj, h0_v, h1_v, min_substeps, step_size_res, min_y)
    dh = (h1 - h0) / nsub
    half_dh = 0.5 * dh
    sixth_dh = dh / 6.0

    L = zero(R)
    _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, h0)
    for step in 1:nsub
        ha = h0 + (step - 1) * dh
        hm = ha + half_dh
        hb = h0 + step * dh

        l1 = _sc_ql_rhs!(K1Q, K1A, Fbuf, Gbuf, Ybuf, Q, A, Atotal, pair_factor, m, min_y, enforce_pop_bound)

        @inbounds for j in 1:m
            Atmp[j] = A[j] + half_dh * K1A[j]
            for i in 1:m
                Qtmp[i, j] = Q[i, j] + half_dh * K1Q[i, j]
            end
        end
        _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hm)
        l2 = _sc_ql_rhs!(K2Q, K2A, Fbuf, Gbuf, Ybuf, Qtmp, Atmp, Atotal, pair_factor, m, min_y, enforce_pop_bound)

        @inbounds for j in 1:m
            Atmp[j] = A[j] + half_dh * K2A[j]
            for i in 1:m
                Qtmp[i, j] = Q[i, j] + half_dh * K2Q[i, j]
            end
        end
        l3 = _sc_ql_rhs!(K3Q, K3A, Fbuf, Gbuf, Ybuf, Qtmp, Atmp, Atotal, pair_factor, m, min_y, enforce_pop_bound)

        @inbounds for j in 1:m
            Atmp[j] = A[j] + dh * K3A[j]
            for i in 1:m
                Qtmp[i, j] = Q[i, j] + dh * K3Q[i, j]
            end
        end
        # Stage 4 FGY at hb is reused directly as Stage 1 FGY for step + 1!
        _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hb)
        l4 = _sc_ql_rhs!(K4Q, K4A, Fbuf, Gbuf, Ybuf, Qtmp, Atmp, Atotal, pair_factor, m, min_y, enforce_pop_bound)

        @inbounds for j in 1:m
            A[j] = A[j] + sixth_dh * (K1A[j] + 2 * K2A[j] + 2 * K3A[j] + K4A[j])
            for i in 1:m
                Q[i, j] = Q[i, j] + sixth_dh * (K1Q[i, j] + 2 * K2Q[i, j] + 2 * K3Q[i, j] + K4Q[i, j])
            end
        end
        L += sixth_dh * (l1 + 2 * l2 + 2 * l3 + l4)
    end

    # Normalize Q columns and apply P[:, 1:n_ext] = Q * P[:, 1:n_ext]
    @inbounds for z in 1:m
        cs = zero(R)
        for k in 1:m
            cs += Q[k, z]
        end
        if ForwardDiff.value(cs) > 0.0
            inv_cs = one(R) / cs
            for k in 1:m
                Q[k, z] *= inv_cs
            end
        end
    end

    @inbounds for z in 1:n_ext
        s = zero(R)
        for k in 1:m
            acc = zero(R)
            for l in 1:m
                acc += Q[k, l] * P[l, z]
            end
            col_buf[k] = acc
            s += acc
        end
        if ForwardDiff.value(s) > 0.0
            inv_s = one(R) / s
            for k in 1:m
                P[k, z] = col_buf[k] * inv_s
            end
        end
    end
    return L
end

# ------------------------------------------------------------------------------
# K5: Specialized Zero-Allocation 2-Deme (m == 2) Structured Coalescent Kernels
# - Exact closed-form analytical zero-substep integrator for constant :PL2
#   (e.g. IslandStructuredCoalescentPrior with D = 2)
# - Scalar-p1 @simd RK4 integrator for general time-varying / :MASCOT D = 2
#   (e.g. TwoDemeSIRStructuredCoalescentPrior), preserving full ForwardDiff AD
# ------------------------------------------------------------------------------

struct _Flat2DemeTrajectory{T<:Real}
    heights::Vector{Float64}
    F11::Vector{T}; F12::Vector{T}; F21::Vector{T}; F22::Vector{T}
    G12::Vector{T}; G21::Vector{T}
    Y1::Vector{T}; Y2::Vector{T}
    constant::Bool
end

@inline _tip_p1_val(S::AbstractMatrix{Float64}, u::Int)::Float64 = @inbounds S[u, 1]
@inline _tip_p1_val(ts::AbstractVector{Int}, u::Int)::Float64 = @inbounds (ts[u] == 1 ? 1.0 : 0.0)

@inline function _interp_fgy_2deme(
    ::Type{R},
    traj::DemographicTrajectory{T},
    h::S
) where {R<:Real, T<:Real, S<:Real}
    if traj.constant || length(traj.heights) == 1
        F1 = traj.Fs[1]; G1 = traj.Gs[1]; Y1 = traj.Ys[1]
        @inbounds return (
            R(F1[1, 1]), R(F1[1, 2]), R(F1[2, 1]), R(F1[2, 2]),
            R(G1[1, 2]), R(G1[2, 1]), R(Y1[1]), R(Y1[2])
        )
    end
    hs = traj.heights
    K = length(hs)
    hv = ForwardDiff.value(h)
    if hv <= hs[1]
        F1 = traj.Fs[1]; G1 = traj.Gs[1]; Y1 = traj.Ys[1]
        @inbounds return (
            R(F1[1, 1]), R(F1[1, 2]), R(F1[2, 1]), R(F1[2, 2]),
            R(G1[1, 2]), R(G1[2, 1]), R(Y1[1]), R(Y1[2])
        )
    elseif hv >= hs[K]
        FK = traj.Fs[K]; GK = traj.Gs[K]; YK = traj.Ys[K]
        @inbounds return (
            R(FK[1, 1]), R(FK[1, 2]), R(FK[2, 1]), R(FK[2, 2]),
            R(GK[1, 2]), R(GK[2, 1]), R(YK[1]), R(YK[2])
        )
    end
    idx = clamp(searchsortedlast(hs, hv), 1, K - 1)
    h_lo = hs[idx]
    h_hi = hs[idx + 1]
    inv_dh = 1.0 / max(h_hi - h_lo, 1e-15)
    w = R((h - h_lo) * inv_dh)
    omw = one(R) - w
    F0 = traj.Fs[idx]; F1 = traj.Fs[idx + 1]
    G0 = traj.Gs[idx]; G1 = traj.Gs[idx + 1]
    Y0 = traj.Ys[idx]; Y1 = traj.Ys[idx + 1]
    @inbounds return (
        omw * F0[1, 1] + w * F1[1, 1],
        omw * F0[1, 2] + w * F1[1, 2],
        omw * F0[2, 1] + w * F1[2, 1],
        omw * F0[2, 2] + w * F1[2, 2],
        omw * G0[1, 2] + w * G1[1, 2],
        omw * G0[2, 1] + w * G1[2, 1],
        omw * Y0[1] + w * Y1[1],
        omw * Y0[2] + w * Y1[2]
    )
end

@inline function _sc_pl_rhs_2deme!(
    dp1::Vector{R},
    p1::Vector{R},
    n_ext::Int,
    F11::R, F12::R, F21::R, F22::R,
    G12::R, G21::R,
    Y1::R, Y2::R,
    min_y::Float64,
    is_mascot::Bool,
    enforce_pop_bound::Bool
)::R where {R<:Real}
    A1 = zero(R)
    if R === Float64
        @inbounds @simd for z in 1:n_ext
            A1 += p1[z]
        end
    else
        @inbounds for z in 1:n_ext
            A1 += p1[z]
        end
    end
    A2 = R(n_ext) - A1

    if enforce_pop_bound
        ye1 = Y1 > A1 ? Y1 : A1
        ye1 = ye1 > min_y ? ye1 : R(min_y)
        if Y1 > A1
            uv1 = (Y1 - A1) / (ye1 > one(R) ? ye1 : one(R))
            u1 = uv1 > one(R) ? one(R) : uv1
        else
            u1 = zero(R)
        end
        ye2 = Y2 > A2 ? Y2 : A2
        ye2 = ye2 > min_y ? ye2 : R(min_y)
        if Y2 > A2
            uv2 = (Y2 - A2) / (ye2 > one(R) ? ye2 : one(R))
            u2 = uv2 > one(R) ? one(R) : uv2
        else
            u2 = zero(R)
        end
    else
        ye1 = Y1 > min_y ? Y1 : R(min_y)
        ye2 = Y2 > min_y ? Y2 : R(min_y)
        u1 = one(R)
        u2 = one(R)
    end

    invY1 = one(R) / ye1
    invY2 = one(R) / ye2
    phi11 = F11 * invY1 * invY1
    phi22 = F22 * invY2 * invY2
    phi12_sym = (F12 + F21) * invY1 * invY2
    r12 = (F12 * u1 + G12) * invY2
    r21 = (F21 * u2 + G21) * invY1
    lam = r12 + r21

    if !is_mascot
        q11 = zero(R)
        if R === Float64
            @inbounds @simd for z in 1:n_ext
                pz = p1[z]
                dp1[z] = r12 - lam * pz
                q11 += pz * pz
            end
        else
            @inbounds for z in 1:n_ext
                pz = p1[z]
                dp1[z] = r12 - lam * pz
                q11 += pz * pz
            end
        end
        pair11 = A1 * A1 - q11
        pair22 = A2 * A2 - (R(n_ext) - R(2) * A1 + q11)
        pair12 = A1 * A2 - (A1 - q11)
        dL = zero(R)
        if ForwardDiff.value(pair11) > 0.0
            dL += phi11 * pair11
        end
        if ForwardDiff.value(pair22) > 0.0
            dL += phi22 * pair22
        end
        if ForwardDiff.value(pair12) > 0.0
            dL += phi12_sym * pair12
        end
        return dL
    else
        phi11_2 = R(2) * phi11
        phi22_2 = R(2) * phi22
        dL = zero(R)
        @inbounds for z in 1:n_ext
            p1z = p1[z]
            p2z = one(R) - p1z
            rem1 = A1 - p1z
            rem2 = A2 - p2z
            r1p = ForwardDiff.value(rem1) > 0.0 ? rem1 : zero(R)
            r2p = ForwardDiff.value(rem2) > 0.0 ? rem2 : zero(R)
            h1 = phi11_2 * r1p + phi12_sym * r2p
            h2 = phi12_sym * r1p + phi22_2 * r2p
            lam_z = p1z * h1 + p2z * h2
            dL += R(0.5) * lam_z
            dp1[z] = (r12 - lam * p1z) + p1z * p2z * (h2 - h1)
        end
        return dL
    end
end

# Exact closed-form analytical zero-substep integral for constant D=2 :PL2 (enforce_pop_bound=false)
@inline function _integrate_pl2_const_2deme!(
    p1::Vector{R},
    n_ext::Int,
    dt::R,
    F11::R, F12::R, F21::R, F22::R,
    G12::R, G21::R,
    Y1::R, Y2::R,
    min_y::Float64
)::R where {R<:Real}
    ye1 = Y1 > min_y ? Y1 : R(min_y)
    ye2 = Y2 > min_y ? Y2 : R(min_y)
    invY1 = one(R) / ye1
    invY2 = one(R) / ye2
    phi11 = F11 * invY1 * invY1
    phi22 = F22 * invY2 * invY2
    phi12_sym = (F12 + F21) * invY1 * invY2
    r12 = (F12 + G12) * invY2
    r21 = (F21 + G21) * invY1
    lam = r12 + r21

    if ForwardDiff.value(lam) > 1e-12
        pi1 = r12 / lam
        pi2 = one(R) - pi1
        S1 = zero(R)
        S2 = zero(R)
        if R === Float64
            @inbounds @simd for z in 1:n_ext
                d = p1[z] - pi1
                S1 += d
                S2 += d * d
            end
        else
            @inbounds for z in 1:n_ext
                d = p1[z] - pi1
                S1 += d
                S2 += d * d
            end
        end
        em1 = expm1(-lam * dt)
        e1 = one(R) + em1
        I1 = -em1 / lam
        I2 = (R(0.5) * I1) * (one(R) + e1)
        @inbounds @simd for z in 1:n_ext
            p1[z] = pi1 + (p1[z] - pi1) * e1
        end
        n_ext <= 1 && return zero(R)
        nn1 = R(n_ext * (n_ext - 1))
        nm1 = R(n_ext - 1)
        S12 = S1 * S1 - S2
        C0 = nn1 * (phi11 * pi1 * pi1 + phi22 * pi2 * pi2 + phi12_sym * pi1 * pi2)
        C1 = nm1 * S1 * (R(2) * phi11 * pi1 - R(2) * phi22 * pi2 + phi12_sym * (pi2 - pi1))
        C2 = S12 * (phi11 + phi22 - phi12_sym)
        return C0 * dt + C1 * I1 + C2 * I2
    else
        # Zero-migration limit (lam <= 1e-12): exact 1st-order Dual-safe Taylor update + Simpson hazard
        A1_0 = zero(R); Q11_0 = zero(R)
        A1_1 = zero(R); Q11_1 = zero(R)
        A1_m = zero(R); Q11_m = zero(R)
        half_dt = R(0.5) * dt
        @inbounds for z in 1:n_ext
            p0 = p1[z]
            dp = r12 - lam * p0
            pm = p0 + half_dt * dp
            p_end = p0 + dt * dp
            p1[z] = p_end
            A1_0 += p0;    Q11_0 += p0 * p0
            A1_m += pm;    Q11_m += pm * pm
            A1_1 += p_end; Q11_1 += p_end * p_end
        end
        n_ext <= 1 && return zero(R)
        nf = R(n_ext)
        A2_0 = nf - A1_0; A2_m = nf - A1_m; A2_1 = nf - A1_1
        h0 = begin
            p11 = A1_0 * A1_0 - Q11_0; p22 = A2_0 * A2_0 - (nf - R(2) * A1_0 + Q11_0); p12 = A1_0 * A2_0 - (A1_0 - Q11_0)
            s = zero(R)
            ForwardDiff.value(p11) > 0.0 && (s += phi11 * p11)
            ForwardDiff.value(p22) > 0.0 && (s += phi22 * p22)
            ForwardDiff.value(p12) > 0.0 && (s += phi12_sym * p12)
            s
        end
        hm = begin
            p11 = A1_m * A1_m - Q11_m; p22 = A2_m * A2_m - (nf - R(2) * A1_m + Q11_m); p12 = A1_m * A2_m - (A1_m - Q11_m)
            s = zero(R)
            ForwardDiff.value(p11) > 0.0 && (s += phi11 * p11)
            ForwardDiff.value(p22) > 0.0 && (s += phi22 * p22)
            ForwardDiff.value(p12) > 0.0 && (s += phi12_sym * p12)
            s
        end
        h1 = begin
            p11 = A1_1 * A1_1 - Q11_1; p22 = A2_1 * A2_1 - (nf - R(2) * A1_1 + Q11_1); p12 = A1_1 * A2_1 - (A1_1 - Q11_1)
            s = zero(R)
            ForwardDiff.value(p11) > 0.0 && (s += phi11 * p11)
            ForwardDiff.value(p22) > 0.0 && (s += phi22 * p22)
            ForwardDiff.value(p12) > 0.0 && (s += phi12_sym * p12)
            s
        end
        return (dt / R(6)) * (h0 + R(4) * hm + h1)
    end
end

# Exact 2-scalar affine RHS for D=2 :PL2 (algebraically identical to all-lineage RK4 even with enforce_pop_bound=true!)
@inline function _sc_pl2_affine_rhs_2deme(
    alpha::R, beta::R, S1::R, S2::R, nf::R,
    F11::R, F12::R, F21::R, F22::R, G12::R, G21::R, Y1::R, Y2::R,
    min_y::Float64, enforce_pop_bound::Bool
) where {R<:Real}
    A1 = alpha * S1 + nf * beta
    A2 = nf - A1
    if enforce_pop_bound
        ye1 = Y1 > A1 ? Y1 : A1
        ye1 = ye1 > min_y ? ye1 : R(min_y)
        if ForwardDiff.value(Y1 - A1) > 0.0
            uv1 = (Y1 - A1) / (ye1 > one(R) ? ye1 : one(R))
            u1 = uv1 > one(R) ? one(R) : uv1
        else
            u1 = zero(R)
        end
        ye2 = Y2 > A2 ? Y2 : A2
        ye2 = ye2 > min_y ? ye2 : R(min_y)
        if ForwardDiff.value(Y2 - A2) > 0.0
            uv2 = (Y2 - A2) / (ye2 > one(R) ? ye2 : one(R))
            u2 = uv2 > one(R) ? one(R) : uv2
        else
            u2 = zero(R)
        end
    else
        ye1 = Y1 > min_y ? Y1 : R(min_y)
        ye2 = Y2 > min_y ? Y2 : R(min_y)
        u1 = one(R)
        u2 = one(R)
    end
    invY1 = one(R) / ye1
    invY2 = one(R) / ye2
    phi11 = F11 * invY1 * invY1
    phi22 = F22 * invY2 * invY2
    phi12_sym = (F12 + F21) * invY1 * invY2
    r12 = (F12 * u1 + G12) * invY2
    r21 = (F21 * u2 + G21) * invY1
    lam = r12 + r21

    d_alpha = -lam * alpha
    d_beta = r12 - lam * beta

    q11 = alpha * alpha * S2 + R(2) * alpha * beta * S1 + nf * beta * beta
    pair11 = A1 * A1 - q11
    pair22 = A2 * A2 - (nf - R(2) * A1 + q11)
    pair12 = A1 * A2 - (A1 - q11)
    dL = zero(R)
    ForwardDiff.value(pair11) > 0.0 && (dL += phi11 * pair11)
    ForwardDiff.value(pair22) > 0.0 && (dL += phi22 * pair22)
    ForwardDiff.value(pair12) > 0.0 && (dL += phi12_sym * pair12)
    return (d_alpha, d_beta, dL)
end

function _integrate_pl_rk4_2deme!(
    p1::Vector{R},
    traj::Union{DemographicTrajectory, _Flat2DemeTrajectory},
    h0::R,
    h1::R,
    n_ext::Int,
    min_substeps::Int,
    step_size_res::Float64,
    min_y::Float64,
    is_mascot::Bool,
    enforce_pop_bound::Bool,
    k1::Vector{R}, k2::Vector{R}, k3::Vector{R}, k4::Vector{R}, ptmp::Vector{R}
)::R where {R<:Real}
    h0_v = ForwardDiff.value(h0)
    h1_v = ForwardDiff.value(h1)
    (h1_v <= h0_v || n_ext == 0) && return zero(R)

    nsub = _choose_nsubsteps(traj, h0_v, h1_v, min_substeps, step_size_res, min_y)
    dh = (h1 - h0) / nsub
    half_dh = R(0.5) * dh
    sixth_dh = dh / R(6)

    if !is_mascot
        # Exact 2-scalar affine collapse: p1[z](h) = alpha(h) * p1[z](h0) + beta(h)
        # Reduces O(n_ext * nsub) RK4 inner loop to O(nsub) + one O(n_ext) pass!
        S1 = zero(R)
        S2 = zero(R)
        if R === Float64
            @inbounds @simd for z in 1:n_ext
                pz = p1[z]
                S1 += pz
                S2 += pz * pz
            end
        else
            @inbounds for z in 1:n_ext
                pz = p1[z]
                S1 += pz
                S2 += pz * pz
            end
        end
        nf = R(n_ext)
        alpha = one(R)
        beta = zero(R)
        L = zero(R)
        F11a, F12a, F21a, F22a, G12a, G21a, Y1a, Y2a = _interp_fgy_2deme(R, traj, h0)
        for step in 1:nsub
            ha = h0 + (step - 1) * dh
            hm = ha + half_dh
            hb = h0 + step * dh

            k1a, k1b, l1 = _sc_pl2_affine_rhs_2deme(alpha, beta, S1, S2, nf, F11a, F12a, F21a, F22a, G12a, G21a, Y1a, Y2a, min_y, enforce_pop_bound)

            F11m, F12m, F21m, F22m, G12m, G21m, Y1m, Y2m = _interp_fgy_2deme(R, traj, hm)
            k2a, k2b, l2 = _sc_pl2_affine_rhs_2deme(alpha + half_dh * k1a, beta + half_dh * k1b, S1, S2, nf, F11m, F12m, F21m, F22m, G12m, G21m, Y1m, Y2m, min_y, enforce_pop_bound)
            k3a, k3b, l3 = _sc_pl2_affine_rhs_2deme(alpha + half_dh * k2a, beta + half_dh * k2b, S1, S2, nf, F11m, F12m, F21m, F22m, G12m, G21m, Y1m, Y2m, min_y, enforce_pop_bound)

            F11b, F12b, F21b, F22b, G12b, G21b, Y1b, Y2b = _interp_fgy_2deme(R, traj, hb)
            k4a, k4b, l4 = _sc_pl2_affine_rhs_2deme(alpha + dh * k3a, beta + dh * k3b, S1, S2, nf, F11b, F12b, F21b, F22b, G12b, G21b, Y1b, Y2b, min_y, enforce_pop_bound)

            alpha += sixth_dh * (k1a + R(2) * k2a + R(2) * k3a + k4a)
            beta  += sixth_dh * (k1b + R(2) * k2b + R(2) * k3b + k4b)
            L     += sixth_dh * (l1 + R(2) * l2 + R(2) * l3 + l4)

            # Reuse Stage 4 FGY at hb as Stage 1 FGY for step + 1
            F11a, F12a, F21a, F22a, G12a, G21a, Y1a, Y2a = F11b, F12b, F21b, F22b, G12b, G21b, Y1b, Y2b
        end
        @inbounds @simd for z in 1:n_ext
            p1[z] = alpha * p1[z] + beta
        end
        return L
    end

    L = zero(R)
    F11a, F12a, F21a, F22a, G12a, G21a, Y1a, Y2a = _interp_fgy_2deme(R, traj, h0)
    for step in 1:nsub
        ha = h0 + (step - 1) * dh
        hm = ha + half_dh
        hb = h0 + step * dh

        l1 = _sc_pl_rhs_2deme!(k1, p1, n_ext, F11a, F12a, F21a, F22a, G12a, G21a, Y1a, Y2a, min_y, true, enforce_pop_bound)

        @inbounds @simd for z in 1:n_ext
            ptmp[z] = p1[z] + half_dh * k1[z]
        end
        F11m, F12m, F21m, F22m, G12m, G21m, Y1m, Y2m = _interp_fgy_2deme(R, traj, hm)
        l2 = _sc_pl_rhs_2deme!(k2, ptmp, n_ext, F11m, F12m, F21m, F22m, G12m, G21m, Y1m, Y2m, min_y, true, enforce_pop_bound)

        @inbounds @simd for z in 1:n_ext
            ptmp[z] = p1[z] + half_dh * k2[z]
        end
        l3 = _sc_pl_rhs_2deme!(k3, ptmp, n_ext, F11m, F12m, F21m, F22m, G12m, G21m, Y1m, Y2m, min_y, true, enforce_pop_bound)

        @inbounds @simd for z in 1:n_ext
            ptmp[z] = p1[z] + dh * k3[z]
        end
        F11b, F12b, F21b, F22b, G12b, G21b, Y1b, Y2b = _interp_fgy_2deme(R, traj, hb)
        l4 = _sc_pl_rhs_2deme!(k4, ptmp, n_ext, F11b, F12b, F21b, F22b, G12b, G21b, Y1b, Y2b, min_y, true, enforce_pop_bound)

        @inbounds @simd for z in 1:n_ext
            p1[z] = p1[z] + sixth_dh * (k1[z] + R(2) * k2[z] + R(2) * k3[z] + k4[z])
        end
        L += sixth_dh * (l1 + R(2) * l2 + R(2) * l3 + l4)

        F11a, F12a, F21a, F22a, G12a, G21a, Y1a, Y2a = F11b, F12b, F21b, F22b, G12b, G21b, Y1b, Y2b
    end
    return L
end

mutable struct _SC2DemeScratchF64
    order::Vector{Int}
    node_to_col::Vector{Int}
    col_to_node::Vector{Int}
    p1::Vector{Float64}
    k1::Vector{Float64}
    k2::Vector{Float64}
    k3::Vector{Float64}
    k4::Vector{Float64}
    ptmp::Vector{Float64}
end
_SC2DemeScratchF64() = _SC2DemeScratchF64(Int[], Int[], Int[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[])

const _SC2DEME_TLS_SCRATCH = [_SC2DemeScratchF64() for _ in 1:64]

@inline function _get_sc2deme_scratch_f64(nt::Int, ntot::Int, need_rk4::Bool)::_SC2DemeScratchF64
    tid = Threads.threadid()
    sc = tid <= length(_SC2DEME_TLS_SCRATCH) ? _SC2DEME_TLS_SCRATCH[tid] : _SC2DemeScratchF64()
    length(sc.order) < ntot && resize!(sc.order, ntot)
    length(sc.node_to_col) < ntot && resize!(sc.node_to_col, ntot)
    length(sc.col_to_node) < nt && resize!(sc.col_to_node, nt)
    length(sc.p1) < nt && resize!(sc.p1, nt)
    if need_rk4 && length(sc.k1) < nt
        resize!(sc.k1, nt); resize!(sc.k2, nt); resize!(sc.k3, nt); resize!(sc.k4, nt); resize!(sc.ptmp, nt)
    end
    return sc
end

function _structured_coalescent_logpdf_2deme(
    ::Type{R},
    heights::AbstractVector{S},
    tree::TimeTree,
    tip_src,
    traj::Union{Nothing, DemographicTrajectory, _Flat2DemeTrajectory},
    const_fgy::Union{Nothing, NTuple{8, R}},
    is_mascot::Bool,
    min_substeps::Int,
    step_size_res::Float64,
    min_y::Float64,
    enforce_pop_bound::Bool;
    node_probs_out::Union{Nothing, Matrix{Float64}} = nothing
)::R where {R<:Real, S<:Real}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    use_const_exact = (const_fgy !== nothing) || ((traj !== nothing && (traj.constant || length(traj.heights) == 1)) && !is_mascot && !enforce_pop_bound)

    if R === Float64
        sc = _get_sc2deme_scratch_f64(nt, ntot, !use_const_exact)
        order = sc.order
        node_to_col = sc.node_to_col
        col_to_node = sc.col_to_node
        p1 = sc.p1
        k1 = sc.k1; k2 = sc.k2; k3 = sc.k3; k4 = sc.k4; ptmp = sc.ptmp
        @inbounds for i in 1:ntot
            order[i] = i
            node_to_col[i] = 0
        end
        @inbounds for i in 1:nt
            col_to_node[i] = 0
        end
        ord_view = view(order, 1:ntot)
        sort!(ord_view; by = u -> (ForwardDiff.value(heights[u]), u > nt))
    else
        order = collect(1:ntot)
        sort!(order; by = u -> (ForwardDiff.value(heights[u]), u > nt))
        node_to_col = zeros(Int, ntot)
        col_to_node = zeros(Int, nt)
        p1 = Vector{R}(undef, nt)
        if !use_const_exact
            k1 = Vector{R}(undef, nt); k2 = Vector{R}(undef, nt)
            k3 = Vector{R}(undef, nt); k4 = Vector{R}(undef, nt)
            ptmp = Vector{R}(undef, nt)
        else
            k1 = p1; k2 = p1; k3 = p1; k4 = p1; ptmp = p1
        end
    end

    if use_const_exact
        F11c, F12c, F21c, F22c, G12c, G21c, Y1c, Y2c = const_fgy !== nothing ? const_fgy : _interp_fgy_2deme(R, traj, zero(R))
    end

    n_ext = 0
    loglik = zero(R)
    L_accum = zero(R)
    h_prev = R(heights[order[1]])

    for idx_e in 1:ntot
        @inbounds u = order[idx_e]
        @inbounds h_cur = R(heights[u])

        if n_ext > 0 && ForwardDiff.value(h_cur) > ForwardDiff.value(h_prev)
            dL = if use_const_exact
                _integrate_pl2_const_2deme!(
                    p1, n_ext, h_cur - h_prev,
                    F11c, F12c, F21c, F22c, G12c, G21c, Y1c, Y2c, min_y
                )
            else
                _integrate_pl_rk4_2deme!(
                    p1, traj, h_prev, h_cur, n_ext,
                    min_substeps, step_size_res, min_y, is_mascot, enforce_pop_bound,
                    k1, k2, k3, k4, ptmp
                )
            end
            L_accum += dL
        end

        if u <= nt
            n_ext += 1
            @inbounds node_to_col[u] = n_ext
            @inbounds col_to_node[n_ext] = u
            p1_tip = R(_tip_p1_val(tip_src, u))
            @inbounds p1[n_ext] = p1_tip
            if node_probs_out !== nothing
                p1v = Float64(ForwardDiff.value(p1_tip))
                @inbounds node_probs_out[u, 1] = p1v
                @inbounds node_probs_out[u, 2] = 1.0 - p1v
            end
        else
            @inbounds chs = tree.children[u]
            length(chs) == 2 || error("Structured coalescent requires binary TimeTree")
            @inbounds c1 = chs[1]; c2 = chs[2]
            @inbounds col1 = node_to_col[c1]
            @inbounds col2 = node_to_col[c2]
            (col1 > 0 && col2 > 0) || return R(-Inf)

            F11, F12, F21, F22, _, _, Y1, Y2 = if use_const_exact
                (F11c, F12c, F21c, F22c, G12c, G21c, Y1c, Y2c)
            else
                _interp_fgy_2deme(R, traj, h_cur)
            end

            if enforce_pop_bound
                A1 = zero(R)
                @inbounds @simd for z in 1:n_ext
                    A1 += p1[z]
                end
                A2 = R(n_ext) - A1
                ye1 = Y1 > A1 ? Y1 : A1
                ye1 = ye1 > min_y ? ye1 : R(min_y)
                ye2 = Y2 > A2 ? Y2 : A2
                ye2 = ye2 > min_y ? ye2 : R(min_y)
            else
                ye1 = Y1 > min_y ? Y1 : R(min_y)
                ye2 = Y2 > min_y ? Y2 : R(min_y)
            end

            @inbounds p1_u = p1[col1]
            @inbounds p1_v = p1[col2]
            pu1 = p1_u / ye1
            pu2 = (one(R) - p1_u) / ye2
            pv1 = p1_v / ye1
            pv2 = (one(R) - p1_v) / ye2

            pa1 = R(2) * F11 * pu1 * pv1 + F12 * (pu1 * pv2 + pv1 * pu2)
            pa2 = R(2) * F22 * pu2 * pv2 + F21 * (pu2 * pv1 + pv2 * pu1)
            corate = pa1 + pa2

            cr_v = ForwardDiff.value(corate)
            (cr_v > 0.0 && isfinite(cr_v) && isfinite(ForwardDiff.value(L_accum))) || return R(-Inf)

            loglik += log(corate) - L_accum
            L_accum = zero(R)

            p1_par = pa1 / corate
            @inbounds p1[col1] = p1_par
            if node_probs_out !== nothing
                p1v = Float64(ForwardDiff.value(p1_par))
                @inbounds node_probs_out[u, 1] = p1v
                @inbounds node_probs_out[u, 2] = 1.0 - p1v
            end
            @inbounds node_to_col[c1] = 0
            @inbounds node_to_col[u] = col1
            @inbounds col_to_node[col1] = u

            if col2 != n_ext
                @inbounds last_node = col_to_node[n_ext]
                @inbounds p1[col2] = p1[n_ext]
                @inbounds col_to_node[col2] = last_node
                @inbounds node_to_col[last_node] = col2
            end
            @inbounds node_to_col[c2] = 0
            @inbounds col_to_node[n_ext] = 0
            n_ext -= 1
        end

        h_prev = h_cur
    end

    return loglik
end

# ------------------------------------------------------------------------------
# L1a: Zero-Allocation M0-Collapsed Matrix-Exponential Boole Kernel for
#      Constant D >= 3 Structured Coalescent (:PL2, enforce_pop_bound = false)
#      - Collapses all n_ext lineages into a single D×D pair matrix M0 = a*a' - P*P'
#      - Integrates dL(t) = tr(Phi_sym * E(t) * M0 * E(t)') via 5-pt Boole quadrature
#        with pure-Julia Dual-safe Horner-Taylor scaling-and-squaring expm!
#      - Applies P[:, 1:n_ext] <- E(dt) * P[:, 1:n_ext] in ONE pass per interval!
# ------------------------------------------------------------------------------

@inline function _matmul_small!(C::Matrix{R}, A::Matrix{R}, B::Matrix{R}, m::Int) where {R<:Real}
    @inbounds for j in 1:m
        for i in 1:m
            s = zero(R)
            for k in 1:m
                s += A[i, k] * B[k, j]
            end
            C[i, j] = s
        end
    end
    return nothing
end

@inline function _matmul_small_t!(C::Matrix{R}, A::Matrix{R}, B::Matrix{R}, m::Int) where {R<:Real}
    @inbounds for j in 1:m
        for i in 1:m
            s = zero(R)
            for k in 1:m
                s += A[i, k] * B[j, k]
            end
            C[i, j] = s
        end
    end
    return nothing
end

# Pure-Julia Dual-safe zero-allocation exp(scale * A) for small m×m matrices
function _small_expm!(
    E_out::Matrix{R},
    A::Matrix{R},
    scale::R,
    m::Int,
    As::Matrix{R},
    W1::Matrix{R},
    W2::Matrix{R}
) where {R<:Real}
    sv = abs(ForwardDiff.value(scale))
    norm1 = 0.0
    @inbounds for j in 1:m
        cs = 0.0
        for i in 1:m
            cs += abs(ForwardDiff.value(A[i, j]))
        end
        cs > norm1 && (norm1 = cs)
    end
    norm1 *= sv
    s = norm1 > 0.10 ? ceil(Int, log2(norm1 / 0.10)) : 0
    s = clamp(s, 0, 24)
    fac = scale / R(1 << s)
    @inbounds for j in 1:m, i in 1:m
        As[i, j] = A[i, j] * fac
    end

    # Order-8 Horner Taylor polynomial: truncation error for ||As||_1 <= 0.10 is <= 2.7e-15
    @inbounds for j in 1:m, i in 1:m
        W1[i, j] = As[i, j] * R(1.0 / 8.0)
    end
    @inbounds for i in 1:m
        W1[i, i] += one(R)
    end
    for k in 7:-1:1
        invk = R(1.0 / k)
        _matmul_small!(W2, As, W1, m)
        @inbounds for j in 1:m, i in 1:m
            W1[i, j] = W2[i, j] * invk
        end
        @inbounds for i in 1:m
            W1[i, i] += one(R)
        end
    end

    for _ in 1:s
        _matmul_small!(W2, W1, W1, m)
        @inbounds copyto!(W1, W2)
    end
    @inbounds copyto!(E_out, W1)
    return nothing
end

function _small_matpow!(E_out::Matrix{R}, BaseM::Matrix{R}, n::Int, m::Int, W1::Matrix{R}, W2::Matrix{R}) where {R<:Real}
    @inbounds for j in 1:m, i in 1:m
        E_out[i, j] = (i == j) ? one(R) : zero(R)
        W1[i, j] = BaseM[i, j]
    end
    k = n
    while k > 0
        if (k & 1) == 1
            _matmul_small!(W2, E_out, W1, m)
            @inbounds copyto!(E_out, W2)
        end
        k >>= 1
        if k > 0
            _matmul_small!(W2, W1, W1, m)
            @inbounds copyto!(W1, W2)
        end
    end
    return nothing
end

@inline function _const_d_hazard(M::Matrix{R}, Phi_sym::Matrix{R}, m::Int)::R where {R<:Real}
    s = zero(R)
    @inbounds for l in 1:m, k in 1:m
        s += Phi_sym[k, l] * M[k, l]
    end
    return s
end

mutable struct _SCConstDScratchF64
    m::Int
    order::Vector{Int}
    node_to_col::Vector{Int}
    col_to_node::Vector{Int}
    P::Matrix{Float64}
    Rmat::Matrix{Float64}
    Phi_sym::Matrix{Float64}
    M::Matrix{Float64}
    Mtmp::Matrix{Float64}
    Eq::Matrix{Float64}
    Estep::Matrix{Float64}
    Etot::Matrix{Float64}
    W1::Matrix{Float64}
    W2::Matrix{Float64}
    W3::Matrix{Float64}
    avec::Vector{Float64}
    pcol::Vector{Float64}
    pu_Y::Vector{Float64}
    pv_Y::Vector{Float64}
    pa::Vector{Float64}
    Yeff::Vector{Float64}
    Fmat::Matrix{Float64}
end

function _SCConstDScratchF64(m::Int, nt::Int, ntot::Int)
    return _SCConstDScratchF64(
        m,
        Vector{Int}(undef, ntot), Vector{Int}(undef, ntot), Vector{Int}(undef, nt),
        Matrix{Float64}(undef, m, nt),
        Matrix{Float64}(undef, m, m), Matrix{Float64}(undef, m, m),
        Matrix{Float64}(undef, m, m), Matrix{Float64}(undef, m, m),
        Matrix{Float64}(undef, m, m), Matrix{Float64}(undef, m, m), Matrix{Float64}(undef, m, m),
        Matrix{Float64}(undef, m, m), Matrix{Float64}(undef, m, m), Matrix{Float64}(undef, m, m),
        Vector{Float64}(undef, m), Vector{Float64}(undef, m),
        Vector{Float64}(undef, m), Vector{Float64}(undef, m), Vector{Float64}(undef, m),
        Vector{Float64}(undef, m), Matrix{Float64}(undef, m, m)
    )
end

const _SCCONSTD_TLS_SCRATCH = Vector{Union{Nothing, _SCConstDScratchF64}}(fill(nothing, 64))

@inline function _get_scconstd_scratch_f64(m::Int, nt::Int, ntot::Int)::_SCConstDScratchF64
    tid = Threads.threadid()
    if tid <= length(_SCCONSTD_TLS_SCRATCH)
        sc = _SCCONSTD_TLS_SCRATCH[tid]
        if sc === nothing || sc.m != m || size(sc.P, 2) < nt || length(sc.order) < ntot
            sc = _SCConstDScratchF64(m, max(nt, sc === nothing ? nt : size(sc.P, 2)), max(ntot, sc === nothing ? ntot : length(sc.order)))
            _SCCONSTD_TLS_SCRATCH[tid] = sc
        end
        return sc
    end
    return _SCConstDScratchF64(m, nt, ntot)
end

@inline function _sc_psi_int_real(mu::Float64, dt::Float64)::Float64
    z = mu * dt
    if abs(z) < 1e-4
        return dt * (1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0))))
    end
    return expm1(z) / mu
end

@inline function _sc_psi_int_cx(mu::ComplexF64, dt::Float64)::ComplexF64
    z = mu * dt
    if abs(z) < 1e-4
        return dt * (1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0))))
    end
    return (exp(z) - 1.0) / mu
end

# Try exact eigendecomposition of constant D×D migration generator Rmat (Float64 only)
function _try_spectral_rmat(Rmat::Matrix{Float64}, m::Int, max_rate::Float64)
    max_rate > 0.0 || return (:none, nothing, nothing, nothing)
    F = try
        eigen(Rmat)
    catch
        return (:none, nothing, nothing, nothing)
    end
    vals = F.values; vecs = F.vectors
    (all(isfinite, vals) && all(isfinite, vecs)) || return (:none, nothing, nothing, nothing)
    tol = 1e-10 * (1.0 + max_rate)
    if eltype(vals) <: Real
        V = Matrix{Float64}(vecs)
        lam = Vector{Float64}(vals)
        luV = lu(V; check = false)
        issuccess(luV) || return (:none, nothing, nothing, nothing)
        Vinv = try inv(luV) catch; return (:none, nothing, nothing, nothing) end
        (all(isfinite, Vinv) && maximum(abs, Vinv) < 1e6) || return (:none, nothing, nothing, nothing)
        max_err = 0.0
        @inbounds for j in 1:m, i in 1:m
            s = 0.0
            for k in 1:m; s += V[i, k] * lam[k] * Vinv[k, j]; end
            e = abs(s - Rmat[i, j]); e > max_err && (max_err = e)
        end
        max_err <= tol || return (:none, nothing, nothing, nothing)
        return (:real, V, Vinv, lam)
    else
        V = Matrix{ComplexF64}(vecs)
        lam = Vector{ComplexF64}(vals)
        luV = lu(V; check = false)
        issuccess(luV) || return (:none, nothing, nothing, nothing)
        Vinv = try inv(luV) catch; return (:none, nothing, nothing, nothing) end
        (all(isfinite, Vinv) && maximum(abs, Vinv) < 1e6) || return (:none, nothing, nothing, nothing)
        max_err = 0.0
        @inbounds for j in 1:m, i in 1:m
            s = zero(ComplexF64)
            for k in 1:m; s += V[i, k] * lam[k] * Vinv[k, j]; end
            e = abs(s - Rmat[i, j]); e > max_err && (max_err = e)
        end
        max_err <= tol || return (:none, nothing, nothing, nothing)
        return (:complex, V, Vinv, lam)
    end
end

function _structured_coalescent_logpdf_const_general_d(
    ::Type{R},
    heights::AbstractVector{S},
    tree::TimeTree,
    tip_src,
    m::Int,
    F_in,
    G_in,
    Y_in::AbstractVector,
    min_y::Float64;
    island_M = nothing,
    spec_cache_ref::Union{Nothing, Base.RefValue{Any}} = nothing,
    node_probs_out::Union{Nothing, Matrix{Float64}} = nothing
)::R where {R<:Real, S<:Real}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)

    if R === Float64
        sc = _get_scconstd_scratch_f64(m, nt, ntot)
        order = sc.order; node_to_col = sc.node_to_col; col_to_node = sc.col_to_node
        P = sc.P; Rmat = sc.Rmat; Phi_sym = sc.Phi_sym
        M = sc.M; Mtmp = sc.Mtmp; Eq = sc.Eq; Estep = sc.Estep; Etot = sc.Etot
        W1 = sc.W1; W2 = sc.W2; W3 = sc.W3
        avec = sc.avec; pcol = sc.pcol; pu_Y = sc.pu_Y; pv_Y = sc.pv_Y; pa = sc.pa
        Yeff = sc.Yeff; Fmat = sc.Fmat
        @inbounds for i in 1:ntot
            order[i] = i
            node_to_col[i] = 0
        end
        @inbounds for i in 1:nt
            col_to_node[i] = 0
        end
        sort!(view(order, 1:ntot); by = u -> (ForwardDiff.value(heights[u]), u > nt))
    else
        order = collect(1:ntot)
        sort!(order; by = u -> (ForwardDiff.value(heights[u]), u > nt))
        node_to_col = zeros(Int, ntot)
        col_to_node = zeros(Int, nt)
        P = Matrix{R}(undef, m, nt)
        Rmat = Matrix{R}(undef, m, m); Phi_sym = Matrix{R}(undef, m, m)
        M = Matrix{R}(undef, m, m); Mtmp = Matrix{R}(undef, m, m)
        Eq = Matrix{R}(undef, m, m); Estep = Matrix{R}(undef, m, m); Etot = Matrix{R}(undef, m, m)
        W1 = Matrix{R}(undef, m, m); W2 = Matrix{R}(undef, m, m); W3 = Matrix{R}(undef, m, m)
        avec = Vector{R}(undef, m); pcol = Vector{R}(undef, m)
        pu_Y = Vector{R}(undef, m); pv_Y = Vector{R}(undef, m); pa = Vector{R}(undef, m)
        Yeff = Vector{R}(undef, m); Fmat = Matrix{R}(undef, m, m)
    end

    @inbounds for k in 1:m
        yk = R(Y_in[k])
        Yeff[k] = yk > min_y ? yk : R(min_y)
    end
    if island_M !== nothing
        @inbounds for l in 1:m
            inv_Yl = one(R) / Yeff[l]
            yl_raw = R(Y_in[l])
            for k in 1:m
                if k == l
                    Fmat[k, k] = R(0.5) * yl_raw
                    Rmat[k, k] = zero(R)
                else
                    Fmat[k, l] = zero(R)
                    Rmat[k, l] = (yl_raw * R(island_M[l, k])) * inv_Yl
                end
            end
        end
    else
        @inbounds for l in 1:m
            inv_Yl = one(R) / Yeff[l]
            for k in 1:m
                fkl = R(F_in[k, l])
                Fmat[k, l] = fkl
                if k == l
                    Rmat[k, l] = zero(R)
                else
                    Rmat[k, l] = (fkl + R(G_in[k, l])) * inv_Yl
                end
            end
        end
    end
    max_rate = 0.0
    @inbounds for k in 1:m
        s = zero(R)
        for l in 1:m
            l != k && (s += Rmat[l, k])
        end
        Rmat[k, k] = -s
        sv = ForwardDiff.value(s)
        sv > max_rate && (max_rate = sv)
    end
    @inbounds for l in 1:m, k in 1:m
        inv_Ykl = one(R) / (Yeff[k] * Yeff[l])
        Phi_sym[k, l] = R(0.5) * (Fmat[k, l] + Fmat[l, k]) * inv_Ykl
    end

    # Exact spectral closed-form integral for Float64 constant D >= 3 (ZERO Boole panels, ZERO _small_expm!)
    spec_kind = :none
    V_re = nothing; Vinv_re = nothing; lam_re = nothing; Phi_t_re = nothing
    V_cx = nothing; Vinv_cx = nothing; lam_cx = nothing; Phi_t_cx = nothing; M_cx = nothing; Mtmp_cx = nothing
    if R === Float64 && max_rate > 0.0
        cached_sp = spec_cache_ref === nothing ? nothing : spec_cache_ref[]
        if cached_sp !== nothing
            spec_kind = cached_sp[1]
            if spec_kind === :real
                V_re, Vinv_re, lam_re, Phi_t_re = cached_sp[2], cached_sp[3], cached_sp[4], cached_sp[5]
            elseif spec_kind === :complex
                V_cx, Vinv_cx, lam_cx, Phi_t_cx = cached_sp[2], cached_sp[3], cached_sp[4], cached_sp[5]
                M_cx = Matrix{ComplexF64}(undef, m, m)
                Mtmp_cx = Matrix{ComplexF64}(undef, m, m)
            end
        else
            sk, Vs, Vinvs, lams = _try_spectral_rmat(Rmat::Matrix{Float64}, m, max_rate)
            spec_kind = sk
            if sk === :real
                V_re = Vs::Matrix{Float64}; Vinv_re = Vinvs::Matrix{Float64}; lam_re = lams::Vector{Float64}
                Phi_t_re = transpose(V_re) * (Phi_sym::Matrix{Float64}) * V_re
                spec_cache_ref !== nothing && (spec_cache_ref[] = (:real, V_re, Vinv_re, lam_re, Phi_t_re))
            elseif sk === :complex
                V_cx = Vs::Matrix{ComplexF64}; Vinv_cx = Vinvs::Matrix{ComplexF64}; lam_cx = lams::Vector{ComplexF64}
                Phi_t_cx = transpose(V_cx) * (Phi_sym::Matrix{Float64}) * V_cx
                M_cx = Matrix{ComplexF64}(undef, m, m)
                Mtmp_cx = Matrix{ComplexF64}(undef, m, m)
                spec_cache_ref !== nothing && (spec_cache_ref[] = (:complex, V_cx, Vinv_cx, lam_cx, Phi_t_cx))
            else
                spec_cache_ref !== nothing && (spec_cache_ref[] = (:none,))
            end
        end
    end

    n_ext = 0
    loglik = zero(R)
    L_accum = zero(R)
    h_prev = R(heights[order[1]])

    for idx_e in 1:ntot
        @inbounds u = order[idx_e]
        @inbounds h_cur = R(heights[u])

        if n_ext > 0 && ForwardDiff.value(h_cur) > ForwardDiff.value(h_prev)
            dt = h_cur - h_prev
            dt_v = ForwardDiff.value(dt)
            if spec_kind === :real
                V = V_re::Matrix{Float64}; Vinv = Vinv_re::Matrix{Float64}; lam = lam_re::Vector{Float64}
                Phi_t = Phi_t_re::Matrix{Float64}
                dtf = Float64(dt)
                if n_ext >= 2
                    @inbounds for k in 1:m
                        avec[k] = 0.0
                        for l in 1:m; M[k, l] = 0.0; end
                    end
                    @inbounds for z in 1:n_ext
                        for k in 1:m
                            pkz = P[k, z]
                            avec[k] += pkz
                            for l in 1:m
                                M[k, l] -= pkz * P[l, z]
                            end
                        end
                    end
                    @inbounds for l in 1:m, k in 1:m
                        M[k, l] += avec[k] * avec[l]
                    end
                    # M_tilde = Vinv * M * Vinv'
                    _matmul_small!(Mtmp, Vinv, M, m)
                    _matmul_small_t!(W1, Mtmp, Vinv, m)
                    dL = 0.0
                    @inbounds for b in 1:m
                        lb = lam[b]
                        for a in 1:m
                            dL += Phi_t[b, a] * W1[a, b] * _sc_psi_int_real(lam[a] + lb, dtf)
                        end
                    end
                    L_accum += dL
                end
                # Etot = V * diag(exp(lam * dt)) * Vinv
                @inbounds for j in 1:m, i in 1:m; Etot[i, j] = 0.0; end
                @inbounds for k in 1:m
                    ek = exp(lam[k] * dtf)
                    for j in 1:m
                        vkj = ek * Vinv[k, j]
                        for i in 1:m
                            Etot[i, j] += V[i, k] * vkj
                        end
                    end
                end
                @inbounds for z in 1:n_ext
                    for k in 1:m
                        s = 0.0
                        for l in 1:m; s += Etot[k, l] * P[l, z]; end
                        pcol[k] = s
                    end
                    for k in 1:m; P[k, z] = pcol[k]; end
                end
            elseif spec_kind === :complex
                V = V_cx::Matrix{ComplexF64}; Vinv = Vinv_cx::Matrix{ComplexF64}; lam = lam_cx::Vector{ComplexF64}
                Phi_t = Phi_t_cx::Matrix{ComplexF64}; Mc = M_cx::Matrix{ComplexF64}; Mtc = Mtmp_cx::Matrix{ComplexF64}
                dtf = Float64(dt)
                if n_ext >= 2
                    @inbounds for k in 1:m
                        avec[k] = 0.0
                        for l in 1:m; M[k, l] = 0.0; end
                    end
                    @inbounds for z in 1:n_ext
                        for k in 1:m
                            pkz = P[k, z]
                            avec[k] += pkz
                            for l in 1:m
                                M[k, l] -= pkz * P[l, z]
                            end
                        end
                    end
                    @inbounds for l in 1:m, k in 1:m
                        M[k, l] += avec[k] * avec[l]
                    end
                    @inbounds for j in 1:m, i in 1:m
                        s = zero(ComplexF64)
                        for k in 1:m; s += Vinv[i, k] * M[k, j]; end
                        Mtc[i, j] = s
                    end
                    @inbounds for j in 1:m, i in 1:m
                        s = zero(ComplexF64)
                        for k in 1:m; s += Mtc[i, k] * Vinv[j, k]; end
                        Mc[i, j] = s
                    end
                    dLc = zero(ComplexF64)
                    @inbounds for b in 1:m
                        lb = lam[b]
                        for a in 1:m
                            dLc += Phi_t[b, a] * Mc[a, b] * _sc_psi_int_cx(lam[a] + lb, dtf)
                        end
                    end
                    L_accum += real(dLc)
                end
                @inbounds for j in 1:m, i in 1:m; Etot[i, j] = 0.0; end
                @inbounds for k in 1:m
                    ek = exp(lam[k] * dtf)
                    for j in 1:m
                        vkj = ek * Vinv[k, j]
                        for i in 1:m
                            Etot[i, j] += real(V[i, k] * vkj)
                        end
                    end
                end
                @inbounds for z in 1:n_ext
                    for k in 1:m
                        s = 0.0
                        for l in 1:m; s += Etot[k, l] * P[l, z]; end
                        pcol[k] = s
                    end
                    for k in 1:m; P[k, z] = pcol[k]; end
                end
            elseif n_ext == 1
                _small_expm!(Etot, Rmat, dt, m, W3, W1, W2)
                @inbounds for k in 1:m
                    s = zero(R)
                    for l in 1:m
                        s += Etot[k, l] * P[l, 1]
                    end
                    pcol[k] = s
                end
                @inbounds for k in 1:m
                    P[k, 1] = pcol[k]
                end
            else
                @inbounds for k in 1:m
                    avec[k] = zero(R)
                    for l in 1:m
                        M[k, l] = zero(R)
                    end
                end
                @inbounds for z in 1:n_ext
                    for k in 1:m
                        pkz = P[k, z]
                        avec[k] += pkz
                        for l in 1:m
                            M[k, l] -= pkz * P[l, z]
                        end
                    end
                end
                @inbounds for l in 1:m, k in 1:m
                    M[k, l] += avec[k] * avec[l]
                end

                n_pan = max_rate > 0.0 ? clamp(ceil(Int, dt_v * max_rate / 0.20), 1, 2048) : 1
                h_step = dt / n_pan
                h_q = R(0.25) * h_step
                _small_expm!(Eq, Rmat, h_q, m, W3, W1, W2)

                dL = zero(R)
                w_boole = h_step / R(90)
                f0 = _const_d_hazard(M, Phi_sym, m)
                for _ in 1:n_pan
                    _matmul_small!(Mtmp, Eq, M, m); _matmul_small_t!(M, Mtmp, Eq, m); f1 = _const_d_hazard(M, Phi_sym, m)
                    _matmul_small!(Mtmp, Eq, M, m); _matmul_small_t!(M, Mtmp, Eq, m); f2 = _const_d_hazard(M, Phi_sym, m)
                    _matmul_small!(Mtmp, Eq, M, m); _matmul_small_t!(M, Mtmp, Eq, m); f3 = _const_d_hazard(M, Phi_sym, m)
                    _matmul_small!(Mtmp, Eq, M, m); _matmul_small_t!(M, Mtmp, Eq, m); f4 = _const_d_hazard(M, Phi_sym, m)
                    dL += w_boole * (R(7) * f0 + R(32) * f1 + R(12) * f2 + R(32) * f3 + R(7) * f4)
                    f0 = f4
                end
                L_accum += dL

                _matmul_small!(Mtmp, Eq, Eq, m)
                _matmul_small!(Estep, Mtmp, Mtmp, m)
                if n_pan == 1
                    @inbounds copyto!(Etot, Estep)
                else
                    _small_matpow!(Etot, Estep, n_pan, m, W1, W2)
                end
                @inbounds for z in 1:n_ext
                    for k in 1:m
                        s = zero(R)
                        for l in 1:m
                            s += Etot[k, l] * P[l, z]
                        end
                        pcol[k] = s
                    end
                    for k in 1:m
                        P[k, z] = pcol[k]
                    end
                end
            end
        end

        if u <= nt
            n_ext += 1
            @inbounds node_to_col[u] = n_ext
            @inbounds col_to_node[n_ext] = u
            if tip_src isa AbstractVector{Int}
                @inbounds st = tip_src[u]
                @inbounds for k in 1:m
                    pk = (k == st) ? one(R) : zero(R)
                    P[k, n_ext] = pk
                    if node_probs_out !== nothing
                        node_probs_out[u, k] = (k == st) ? 1.0 : 0.0
                    end
                end
            else
                @inbounds for k in 1:m
                    pk = Float64(tip_src[u, k])
                    P[k, n_ext] = R(pk)
                    if node_probs_out !== nothing
                        node_probs_out[u, k] = pk
                    end
                end
            end
        else
            @inbounds chs = tree.children[u]
            length(chs) == 2 || error("Structured coalescent requires binary TimeTree")
            @inbounds c1 = chs[1]; c2 = chs[2]
            @inbounds col1 = node_to_col[c1]
            @inbounds col2 = node_to_col[c2]
            (col1 > 0 && col2 > 0) || return R(-Inf)

            @inbounds for k in 1:m
                inv_Yk = one(R) / Yeff[k]
                pu_Y[k] = P[k, col1] * inv_Yk
                pv_Y[k] = P[k, col2] * inv_Yk
            end
            corate = zero(R)
            @inbounds for k in 1:m
                f_pv = zero(R); f_pu = zero(R)
                for l in 1:m
                    fkl = Fmat[k, l]
                    f_pv += fkl * pv_Y[l]
                    f_pu += fkl * pu_Y[l]
                end
                pak = pu_Y[k] * f_pv + pv_Y[k] * f_pu
                pa[k] = pak
                corate += pak
            end

            cr_v = ForwardDiff.value(corate)
            (cr_v > 0.0 && isfinite(cr_v) && isfinite(ForwardDiff.value(L_accum))) || return R(-Inf)
            loglik += log(corate) - L_accum
            L_accum = zero(R)

            inv_cr = one(R) / corate
            @inbounds for k in 1:m
                pk = pa[k] * inv_cr
                P[k, col1] = pk
                if node_probs_out !== nothing
                    node_probs_out[u, k] = Float64(ForwardDiff.value(pk))
                end
            end
            @inbounds node_to_col[c1] = 0
            @inbounds node_to_col[u] = col1
            @inbounds col_to_node[col1] = u

            if col2 != n_ext
                @inbounds last_node = col_to_node[n_ext]
                @inbounds for k in 1:m
                    P[k, col2] = P[k, n_ext]
                end
                @inbounds col_to_node[col2] = last_node
                @inbounds node_to_col[last_node] = col2
            end
            @inbounds node_to_col[c2] = 0
            @inbounds col_to_node[n_ext] = 0
            n_ext -= 1
        end

        h_prev = h_cur
    end

    return loglik
end

# ------------------------------------------------------------------------------
# L1b: Zero-Allocation Flat-Buffer Forward ODE Solver for TwoDemeSIR
# ------------------------------------------------------------------------------

const _FLAT2DEME_TLS_F64 = Vector{Union{Nothing, _Flat2DemeTrajectory{Float64}}}(fill(nothing, 64))

@inline function _get_flat2deme_traj_f64(K::Int)::_Flat2DemeTrajectory{Float64}
    tid = Threads.threadid()
    if tid <= length(_FLAT2DEME_TLS_F64)
        trj = _FLAT2DEME_TLS_F64[tid]
        if trj === nothing || length(trj.heights) != K
            trj = _Flat2DemeTrajectory{Float64}(
                Vector{Float64}(undef, K),
                Vector{Float64}(undef, K), Vector{Float64}(undef, K), Vector{Float64}(undef, K), Vector{Float64}(undef, K),
                Vector{Float64}(undef, K), Vector{Float64}(undef, K),
                Vector{Float64}(undef, K), Vector{Float64}(undef, K), false
            )
            _FLAT2DEME_TLS_F64[tid] = trj
        end
        return trj
    end
    return _Flat2DemeTrajectory{Float64}(
        Vector{Float64}(undef, K),
        Vector{Float64}(undef, K), Vector{Float64}(undef, K), Vector{Float64}(undef, K), Vector{Float64}(undef, K),
        Vector{Float64}(undef, K), Vector{Float64}(undef, K),
        Vector{Float64}(undef, K), Vector{Float64}(undef, K), false
    )
end

@inline function _interp_fgy_2deme(::Type{R}, traj::_Flat2DemeTrajectory, h::S) where {R<:Real, S<:Real}
    hs = traj.heights
    K = length(hs)
    hv = ForwardDiff.value(h)
    @inbounds begin
        h0 = hs[1]
        hmax = hs[K]
        if hv <= h0
            return (
                R(traj.F11[1]), R(traj.F12[1]), R(traj.F21[1]), R(traj.F22[1]),
                R(traj.G12[1]), R(traj.G21[1]), R(traj.Y1[1]), R(traj.Y2[1])
            )
        elseif hv >= hmax
            return (
                R(traj.F11[K]), R(traj.F12[K]), R(traj.F21[K]), R(traj.F22[K]),
                R(traj.G12[K]), R(traj.G21[K]), R(traj.Y1[K]), R(traj.Y2[K])
            )
        end
        # O(1) direct uniform-grid index with 1-ulp guard
        span = hmax - h0
        idx = span > 0.0 ? clamp(unsafe_trunc(Int, (hv - h0) * ((K - 1) / span)) + 1, 1, K - 1) : 1
        while idx < K - 1 && hs[idx + 1] <= hv
            idx += 1
        end
        while idx > 1 && hs[idx] > hv
            idx -= 1
        end
        h_lo = hs[idx]; h_hi = hs[idx + 1]
        w = R((h - h_lo) / max(h_hi - h_lo, 1e-15))
        omw = one(R) - w
        return (
            omw * traj.F11[idx] + w * traj.F11[idx + 1],
            omw * traj.F12[idx] + w * traj.F12[idx + 1],
            omw * traj.F21[idx] + w * traj.F21[idx + 1],
            omw * traj.F22[idx] + w * traj.F22[idx + 1],
            omw * traj.G12[idx] + w * traj.G12[idx + 1],
            omw * traj.G21[idx] + w * traj.G21[idx + 1],
            omw * traj.Y1[idx] + w * traj.Y1[idx + 1],
            omw * traj.Y2[idx] + w * traj.Y2[idx + 1]
        )
    end
end

function _choose_nsubsteps(
    traj::_Flat2DemeTrajectory,
    h0_val::Float64,
    h1_val::Float64,
    min_substeps::Int,
    step_size_res::Float64,
    min_y::Float64
)::Int
    span = h1_val - h0_val
    span <= 0.0 && return 0
    n_grid = min_substeps
    hs = traj.heights
    K = length(hs)
    hmin = @inbounds hs[1]
    hmax = @inbounds hs[K]
    hspan = hmax - hmin
    if K > 1 && hspan > 0.0
        dt_grid = hspan / (K - 1)
        n_grid = max(n_grid, ceil(Int, span / (dt_grid / max(1.0, step_size_res))))
    end
    hmid = 0.5 * (h0_val + h1_val)
    idx = (K > 1 && hspan > 0.0) ? clamp(unsafe_trunc(Int, (hmid - hmin) * ((K - 1) / hspan)) + 1, 1, K) : 1
    @inbounds y1 = max(ForwardDiff.value(traj.Y1[idx]), min_y)
    @inbounds y2 = max(ForwardDiff.value(traj.Y2[idx]), min_y)
    @inbounds r1 = (ForwardDiff.value(traj.F21[idx]) + ForwardDiff.value(traj.G21[idx])) / y1
    @inbounds r2 = (ForwardDiff.value(traj.F12[idx]) + ForwardDiff.value(traj.G12[idx])) / y2
    max_rate = max(r1, r2)
    n_stab = max_rate > 0.0 ? ceil(Int, span * max_rate / 0.35) : 1
    return clamp(max(n_grid, n_stab), min_substeps, 4096)
end

function _solve_two_deme_sir_flat(u0, params, t0::Float64, t1::Float64, nsteps::Int; owned::Bool = false)
    T = promote_type(_param_eltype(params), _param_eltype(u0))
    K = nsteps + 1
    traj = if T === Float64 && !owned
        _get_flat2deme_traj_f64(K)
    else
        _Flat2DemeTrajectory{T}(
            Vector{Float64}(undef, K),
            Vector{T}(undef, K), Vector{T}(undef, K), Vector{T}(undef, K), Vector{T}(undef, K),
            Vector{T}(undef, K), Vector{T}(undef, K),
            Vector{T}(undef, K), Vector{T}(undef, K), false
        )
    end
    b11 = T(params.beta11); b22 = T(params.beta22)
    b12 = T(params.beta12); b21 = T(params.beta21)
    g1 = T(params.gamma1); g2 = T(params.gamma2)
    m12 = T(params.m12); m21 = T(params.m21)
    invN1 = one(T) / T(params.N1); invN2 = one(T) / T(params.N2)

    S1 = T(u0[1]); I1 = T(u0[2]); S2 = T(u0[3]); I2 = T(u0[4])
    dt = (t1 - t0) / nsteps
    hdt = 0.5 * dt
    sdt = dt / 6.0
    z = zero(T)

    @inline function _rec!(fwd_idx::Int, s1, i1, s2, i2, t_cur::Float64)
        bi = K - fwd_idx + 1
        @inbounds begin
            traj.heights[bi] = max(0.0, t1 - t_cur)
            traj.F11[bi] = max(z, b11 * s1 * i1 * invN1)
            traj.F21[bi] = max(z, b21 * s1 * i2 * invN1)
            traj.F22[bi] = max(z, b22 * s2 * i2 * invN2)
            traj.F12[bi] = max(z, b12 * s2 * i1 * invN2)
            traj.G12[bi] = max(z, m12 * i1)
            traj.G21[bi] = max(z, m21 * i2)
            traj.Y1[bi] = max(z, i1)
            traj.Y2[bi] = max(z, i2)
        end
        return nothing
    end

    @inline function _rhs(s1, i1, s2, i2)
        inf11 = b11 * s1 * i1 * invN1
        inf21 = b21 * s1 * i2 * invN1
        inf22 = b22 * s2 * i2 * invN2
        inf12 = b12 * s2 * i1 * invN2
        mg12 = m12 * i1
        mg21 = m21 * i2
        return (-(inf11 + inf21), (inf11 + inf21) - g1 * i1 - mg12 + mg21, -(inf22 + inf12), (inf22 + inf12) - g2 * i2 + mg12 - mg21)
    end

    _rec!(1, S1, I1, S2, I2, t0)
    for step in 1:nsteps
        k1s1, k1i1, k1s2, k1i2 = _rhs(S1, I1, S2, I2)
        k2s1, k2i1, k2s2, k2i2 = _rhs(S1 + hdt*k1s1, I1 + hdt*k1i1, S2 + hdt*k1s2, I2 + hdt*k1i2)
        k3s1, k3i1, k3s2, k3i2 = _rhs(S1 + hdt*k2s1, I1 + hdt*k2i1, S2 + hdt*k2s2, I2 + hdt*k2i2)
        k4s1, k4i1, k4s2, k4i2 = _rhs(S1 + dt*k3s1, I1 + dt*k3i1, S2 + dt*k3s2, I2 + dt*k3i2)
        S1 += sdt * (k1s1 + 2*k2s1 + 2*k3s1 + k4s1)
        I1 += sdt * (k1i1 + 2*k2i1 + 2*k3i1 + k4i1)
        S2 += sdt * (k1s2 + 2*k2s2 + 2*k3s2 + k4s2)
        I2 += sdt * (k1i2 + 2*k2i2 + 2*k3i2 + k4i2)
        _rec!(step + 1, S1, I1, S2, I2, t0 + step * dt)
    end
    @inbounds traj.heights[1] = 0.0
    return traj
end

"""
    structured_coalescent_logpdf(heights, tree, sample_states, traj;
                                 likelihood = :PL2, min_substeps = 4,
                                 step_size_res = 2.0, min_y = 1e-6,
                                 time_of_origin_boundary_condition = false)

Compute the smooth, `ForwardDiff`-differentiable structured coalescent
log-density for a [`TimeTree`](@ref) with node heights `heights` (accepting
`ForwardDiff.Dual` in BOTH `heights` and `traj`!).

Supported approximations:
- `:PL2` (default): Volz (2012) / `phydynR` `dPikL1` / `Phylodynamics.jl` default
- `:MASCOT`: Müller, Rasmussen & Stadler (2017) marginal approximation with
  lineage-specific non-coalescence conditioning in `dp/dh`
- `:QL`: Volz (2012) aggregate `(Q, A, L)` approximation
"""
function structured_coalescent_logpdf(
    heights::AbstractVector{S},
    tree::TimeTree,
    sample_states::AbstractMatrix{SS},
    traj::DemographicTrajectory{T};
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Float64 = 2.0,
    min_y::Float64 = 1e-6,
    time_of_origin_boundary_condition::Bool = false,
    enforce_pop_bound::Union{Nothing, Bool} = nothing,
    finite_sample_F::Bool = false,
    use_2deme_fast::Bool = true,
    node_probs_out::Union{Nothing, Matrix{Float64}} = nothing
) where {S<:Real, SS<:Real, T<:Real}
    likelihood in (:PL2, :PL1, :MASCOT, :SC, :QL) ||
        throw(ArgumentError("Unsupported structured coalescent likelihood :$likelihood; expected :PL2, :PL1, :MASCOT, :SC, or :QL"))
    R = promote_type(typeof(float(zero(S))), typeof(float(zero(SS))), typeof(float(zero(T))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    m = ndemes(traj)
    size(sample_states) == (nt, m) || error("sample_states size mismatch: expected ($nt, $m)")

    # Validate tree height ordering using primal values
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        isfinite(hu_v) || return R(-Inf)
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
        end
    end

    if time_of_origin_boundary_condition && !traj.constant
        h_root_v = ForwardDiff.value(heights[root_node(tree)])
        h_root_v > traj.heights[end] && return R(-Inf)
    end

    is_ql = (likelihood === :QL)
    is_mascot = (likelihood === :MASCOT || likelihood === :PL1 || likelihood === :SC)
    # :SC matches Phylodynamics.solvePikSC (non-coalescence conditioning, no A[k] clamping on Y[k]);
    # :PL1 matches Phylodynamics.solvePikL0 (no A[k] clamping in ODE R/phi, clamped Y_eff at coalescent).
    ode_epb = enforce_pop_bound === nothing ? !(likelihood === :SC || likelihood === :PL1) : enforce_pop_bound
    coal_epb = enforce_pop_bound === nothing ? (likelihood !== :SC) : enforce_pop_bound

    # K5 specialized zero-allocation D = 2 kernel (exact closed-form for constant :PL2; scalar @simd RK4 otherwise)
    if use_2deme_fast && m == 2 && !is_ql && !finite_sample_F && (ode_epb == coal_epb)
        all_sum1 = true
        @inbounds for i in 1:nt
            if abs(Float64(ForwardDiff.value(sample_states[i, 1])) + Float64(ForwardDiff.value(sample_states[i, 2])) - 1.0) > 1e-12
                all_sum1 = false
                break
            end
        end
        if all_sum1
            return _structured_coalescent_logpdf_2deme(
                R, heights, tree, sample_states, traj, nothing,
                is_mascot, min_substeps, step_size_res, min_y, ode_epb;
                node_probs_out = node_probs_out
            )
        end
    end

    # L1a specialized M0-collapsed matrix-exponential Boole kernel for constant D >= 3 :PL2
    if use_2deme_fast && m >= 3 && (traj.constant || length(traj.heights) == 1) && !is_ql && !is_mascot && !ode_epb && !coal_epb && !finite_sample_F
        return _structured_coalescent_logpdf_const_general_d(
            R, heights, tree, sample_states, m, traj.Fs[1], traj.Gs[1], traj.Ys[1], min_y;
            node_probs_out = node_probs_out
        )
    end

    # Sort all nodes ascending by primal height; tips (false) before internal coals (true)
    order = collect(1:ntot)
    sort!(order; by = u -> (ForwardDiff.value(heights[u]), u > nt))

    # Active extant lineages packed into columns 1:n_ext of P (m × nt max)
    P = zeros(R, m, nt)
    node_to_col = zeros(Int, ntot)
    col_to_node = zeros(Int, nt)
    n_ext = 0

    # Preallocate RK4 scratch buffers once for the entire tree sweep
    Fbuf = Matrix{R}(undef, m, m)
    Gbuf = Matrix{R}(undef, m, m)
    Ybuf = Vector{R}(undef, m)

    if !is_ql
        K1 = Matrix{R}(undef, m, nt)
        K2 = Matrix{R}(undef, m, nt)
        K3 = Matrix{R}(undef, m, nt)
        K4 = Matrix{R}(undef, m, nt)
        Ptmp = Matrix{R}(undef, m, nt)
        Rmat = Matrix{R}(undef, m, m)
        phi = Matrix{R}(undef, m, m)
        A = Vector{R}(undef, m)
        Yeff = Vector{R}(undef, m)
        uvec = Vector{R}(undef, m)
    else
        A = Vector{R}(undef, m)
        Yeff = Vector{R}(undef, m)
        Q_ql = Matrix{R}(undef, m, m)
        K1Q = Matrix{R}(undef, m, m); K2Q = Matrix{R}(undef, m, m)
        K3Q = Matrix{R}(undef, m, m); K4Q = Matrix{R}(undef, m, m)
        Qtmp = Matrix{R}(undef, m, m)
        K1A = Vector{R}(undef, m); K2A = Vector{R}(undef, m)
        K3A = Vector{R}(undef, m); K4A = Vector{R}(undef, m)
        Atmp = Vector{R}(undef, m)
        col_buf = Vector{R}(undef, m)
    end

    pu_Y = Vector{R}(undef, m)
    pv_Y = Vector{R}(undef, m)
    pa = Vector{R}(undef, m)

    loglik = zero(R)
    L_accum = zero(R)
    h_prev = R(heights[order[1]])

    for idx_e in 1:ntot
        u = order[idx_e]
        h_cur = R(heights[u])

        # Integrate backward ODE over [h_prev, h_cur] if time elapsed & lineages are extant
        if n_ext > 0 && ForwardDiff.value(h_cur) > ForwardDiff.value(h_prev)
            dL = if is_ql
                _integrate_ql_rk4!(
                    P, traj, h_prev, h_cur, n_ext, m,
                    min_substeps, step_size_res, min_y, ode_epb, Fbuf, Gbuf, Ybuf,
                    Q_ql, K1Q, K2Q, K3Q, K4Q, Qtmp, A, K1A, K2A, K3A, K4A, Atmp, col_buf
                )
            else
                _integrate_pl_rk4!(
                    P, traj, h_prev, h_cur, n_ext, m,
                    min_substeps, step_size_res, min_y, is_mascot, ode_epb,
                    K1, K2, K3, K4, Ptmp, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf;
                    finite_sample_F = finite_sample_F
                )
            end
            L_accum += dL
        end

        if u <= nt
            # Tip sampling event: add lineage u with its sample state distribution
            n_ext += 1
            node_to_col[u] = n_ext
            col_to_node[n_ext] = u
            @inbounds for k in 1:m
                pk = sample_states[u, k]
                P[k, n_ext] = R(pk)
                if node_probs_out !== nothing
                    node_probs_out[u, k] = Float64(ForwardDiff.value(pk))
                end
            end
        else
            # Internal coalescent event u with daughters c1, c2
            chs = tree.children[u]
            length(chs) == 2 || error("Structured coalescent requires binary TimeTree")
            c1, c2 = chs[1], chs[2]
            col1 = node_to_col[c1]
            col2 = node_to_col[c2]
            (col1 > 0 && col2 > 0) || return R(-Inf)

            _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, h_cur)
            @inbounds for k in 1:m
                s = zero(R)
                for z in 1:n_ext
                    s += P[k, z]
                end
                A[k] = s
                yk = Ybuf[k]
                ye = coal_epb ? (yk > s ? yk : s) : yk
                Yeff[k] = ye > min_y ? ye : R(min_y)
                pu_Y[k] = P[k, col1] / Yeff[k]
                pv_Y[k] = P[k, col2] / Yeff[k]
            end

            # Volz (2012) update_alpha0: pa_k = pu_Y[k]*(F*pv_Y)[k] + pv_Y[k]*(F*pu_Y)[k]
            corate = zero(R)
            @inbounds for k in 1:m
                f_pv = zero(R)
                f_pu = zero(R)
                for l in 1:m
                    fkl = Fbuf[k, l]
                    f_pv += fkl * pv_Y[l]
                    f_pu += fkl * pu_Y[l]
                end
                pak = pu_Y[k] * f_pv + pv_Y[k] * f_pu
                pa[k] = pak
                corate += pak
            end

            cr_v = ForwardDiff.value(corate)
            (cr_v > 0.0 && isfinite(cr_v) && isfinite(ForwardDiff.value(L_accum))) || return R(-Inf)

            loglik += log(corate) - L_accum
            L_accum = zero(R)

            # Replace col1 with parent node u (state pa / corate) and swap-remove col2
            inv_cr = one(R) / corate
            @inbounds for k in 1:m
                pk = pa[k] * inv_cr
                P[k, col1] = pk
                if node_probs_out !== nothing
                    node_probs_out[u, k] = Float64(ForwardDiff.value(pk))
                end
            end
            node_to_col[c1] = 0
            node_to_col[u] = col1
            col_to_node[col1] = u

            # Swap-remove col2 with last active column n_ext
            if col2 != n_ext
                last_node = col_to_node[n_ext]
                @inbounds for k in 1:m
                    P[k, col2] = P[k, n_ext]
                end
                col_to_node[col2] = last_node
                node_to_col[last_node] = col2
            end
            node_to_col[c2] = 0
            col_to_node[n_ext] = 0
            n_ext -= 1
        end

        h_prev = h_cur
    end

    return loglik
end

# ------------------------------------------------------------------------------
# Concrete Differentiable Structured Coalescent Tree Priors
# ------------------------------------------------------------------------------

"""
    IslandStructuredCoalescentPrior(Ne, M; tip_states = nothing, sample_states = nothing,
                                    demes = nothing, likelihood = :PL2,
                                    min_substeps = 4, min_y = 1e-6)

Differentiable equilibrium multi-deme structured coalescent prior (Volz 2012 /
Müller et al. 2017 MASCOT) parameterized by:
- `Ne`: length-`m` vector of deme effective population sizes (`Ne[k] > 0`, giving
  within-deme pairwise coalescent rate `1 / Ne[k]`, i.e. `Y[k] = Ne[k]`, `F[k, k] = Ne[k] / 2`)
- `M`: `m × m` **backward-in-time** migration rate matrix where `M[l, k] >= 0` (`l != k`)
  is the backward rate at which a lineage in deme `l` migrates to deme `k`
  (equivalent to forward migration flux `G[k, l] = Ne[l] * M[l, k]`).

Fully `ForwardDiff`-differentiable with respect to `Ne`, `M`, AND all `TimeTree`
internal node heights!
"""
struct IslandStructuredCoalescentPrior{T<:Real} <: AbstractStructuredCoalescentPrior
    Ne::Vector{T}
    M::Matrix{T}
    demes::Vector{String}
    tip_states::Union{Nothing, Vector{Int}}
    sample_states::Union{Nothing, Matrix{Float64}}
    likelihood::Symbol
    min_substeps::Int
    min_y::Float64
    spec_cache::Base.RefValue{Any}
end

function IslandStructuredCoalescentPrior(
    Ne::AbstractVector{<:Real},
    M::AbstractMatrix{<:Real};
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    min_y::Float64 = 1e-6
)
    m = length(Ne)
    m >= 1 || error("IslandStructuredCoalescentPrior requires at least 1 deme")
    size(M) == (m, m) || error("Migration matrix M must be $m × $m")
    all(x -> ForwardDiff.value(x) > 0.0, Ne) || error("IslandStructuredCoalescentPrior Ne must be > 0")
    T = promote_type(typeof(float(zero(eltype(Ne)))), typeof(float(zero(eltype(M)))))
    dnames = demes === nothing ? ["D$k" for k in 1:m] : String.(demes)
    ts = tip_states === nothing ? nothing : Int.(tip_states)
    ss = sample_states === nothing ? nothing : Float64.(sample_states)
    return IslandStructuredCoalescentPrior{T}(
        Vector{T}(Ne), Matrix{T}(M), dnames, ts, ss, likelihood, min_substeps, Float64(min_y),
        Ref{Any}(nothing)
    )
end

function demographic_trajectory(p::IslandStructuredCoalescentPrior{T}, ::TimeTree) where {T<:Real}
    m = length(p.Ne)
    F = zeros(T, m, m)
    G = zeros(T, m, m)
    Y = copy(p.Ne)
    @inbounds for k in 1:m
        F[k, k] = T(0.5) * p.Ne[k]
        for l in 1:m
            k == l && continue
            # M[l, k] = backward rate from l -> k  <=>  forward flux G[k, l] = Y[l] * M[l, k]
            G[k, l] = p.Ne[l] * p.M[l, k]
        end
    end
    return DemographicTrajectory{T}([0.0], [F], [G], [Y], p.demes, true)
end

"""
    ODEStructuredCoalescentPrior(ode_rhs!, u0, fgy_fn, params;
                                 t0 = 0.0, t1 = nothing, m = nothing, demes = nothing,
                                 tip_states = nothing, sample_states = nothing,
                                 nsteps = 200, likelihood = :PL2, min_substeps = 4,
                                 step_size_res = 2.0, min_y = 1e-6,
                                 time_of_origin_boundary_condition = false)

General differentiable compartmental-ODE structured coalescent tree prior.
Solves the forward epidemic ODE `ode_rhs!(du, u, params, t)` over `(t0, t1)`
using a smooth type-generic RK4 integrator, extracts `(F, G, Y) = fgy_fn(u, params, t)`,
and integrates the backward structured coalescent ODE along the [`TimeTree`](@ref).

Fully `ForwardDiff`-differentiable with respect to ALL epidemiological parameters
in `params` (and `u0`), AND with respect to ALL `TimeTree` internal node heights!
"""
struct ODEStructuredCoalescentPrior{F1, F2, U0, P} <: AbstractStructuredCoalescentPrior
    ode_rhs!::F1
    u0::U0
    fgy_fn::F2
    params::P
    t0::Float64
    t1::Union{Nothing, Float64}
    m::Int
    demes::Vector{String}
    tip_states::Union{Nothing, Vector{Int}}
    sample_states::Union{Nothing, Matrix{Float64}}
    nsteps::Int
    likelihood::Symbol
    min_substeps::Int
    step_size_res::Float64
    min_y::Float64
    time_of_origin_boundary_condition::Bool
    traj_cache::Base.RefValue{Any}
end

function ODEStructuredCoalescentPrior(
    ode_rhs!::F1,
    u0,
    fgy_fn::F2,
    params;
    t0::Real = 0.0,
    t1::Union{Nothing, Real} = nothing,
    m::Union{Nothing, Int} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    nsteps::Int = 200,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Real = 2.0,
    min_y::Real = 1e-6,
    time_of_origin_boundary_condition::Bool = false
) where {F1, F2}
    m_val = if m !== nothing
        m
    elseif demes !== nothing
        length(demes)
    elseif sample_states !== nothing
        size(sample_states, 2)
    else
        error("Specify `m`, `demes`, or `sample_states` for ODEStructuredCoalescentPrior")
    end
    dnames = demes === nothing ? ["D$k" for k in 1:m_val] : String.(demes)
    ts = tip_states === nothing ? nothing : Int.(tip_states)
    ss = sample_states === nothing ? nothing : Float64.(sample_states)
    return ODEStructuredCoalescentPrior(
        ode_rhs!, u0, fgy_fn, params,
        Float64(t0), t1 === nothing ? nothing : Float64(t1),
        m_val, dnames, ts, ss, nsteps, likelihood,
        min_substeps, Float64(step_size_res), Float64(min_y),
        time_of_origin_boundary_condition,
        Ref{Any}(nothing)
    )
end

function demographic_trajectory(p::ODEStructuredCoalescentPrior, tree::TimeTree)
    t_end = Float64(p.t1 === nothing ? tree.max_tip_date : p.t1)
    t_start = Float64(p.t0 < t_end ? p.t0 : (t_end - max(root_height(tree) * 1.25, 1.0)))
    is_f64 = (_param_eltype(p.params) === Float64 && _param_eltype(p.u0) === Float64)
    if is_f64
        c = p.traj_cache[]
        if c !== nothing && c isa Tuple{Float64, Float64, DemographicTrajectory{Float64}} && c[1] == t_start && c[2] == t_end
            return c[3]
        end
    end
    traj = solve_demographic_ode(
        p.ode_rhs!, p.u0, (t_start, t_end), p.fgy_fn, p.params;
        m = p.m, demes = p.demes, nsteps = p.nsteps
    )
    if is_f64 && traj isa DemographicTrajectory{Float64}
        p.traj_cache[] = (t_start, t_end, traj)
    end
    return traj
end

function _get_two_deme_sir_flat_cached(p::ODEStructuredCoalescentPrior, t_start::Float64, t_end::Float64)
    is_f64 = (_param_eltype(p.params) === Float64 && _param_eltype(p.u0) === Float64)
    if is_f64
        c = p.traj_cache[]
        if c !== nothing && c isa Tuple{Float64, Float64, _Flat2DemeTrajectory{Float64}} && c[1] == t_start && c[2] == t_end
            return c[3]
        end
        traj_f = _solve_two_deme_sir_flat(p.u0, p.params, t_start, t_end, p.nsteps; owned = true)
        p.traj_cache[] = (t_start, t_end, traj_f)
        return traj_f
    end
    return _solve_two_deme_sir_flat(p.u0, p.params, t_start, t_end, p.nsteps; owned = false)
end

"""
    StructuredCoalescentTrajectoryPrior(traj::DemographicTrajectory;
                                        tip_states = nothing, sample_states = nothing,
                                        likelihood = :PL2, min_substeps = 4,
                                        step_size_res = 2.0, min_y = 1e-6,
                                        time_of_origin_boundary_condition = false)

Differentiable structured coalescent prior over an explicit [`DemographicTrajectory`](@ref)
(including trajectories bridged from `Phylodynamics.TFGY`). Differentiable with
respect to all `TimeTree` internal node heights via `ForwardDiff` without
re-solving the forward demographic ODE!
"""
struct StructuredCoalescentTrajectoryPrior{T<:Real} <: AbstractStructuredCoalescentPrior
    trajectory::DemographicTrajectory{T}
    tip_states::Union{Nothing, Vector{Int}}
    sample_states::Union{Nothing, Matrix{Float64}}
    likelihood::Symbol
    min_substeps::Int
    step_size_res::Float64
    min_y::Float64
    time_of_origin_boundary_condition::Bool
end

function StructuredCoalescentTrajectoryPrior(
    traj::DemographicTrajectory{T};
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Real = 2.0,
    min_y::Real = 1e-6,
    time_of_origin_boundary_condition::Bool = false
) where {T<:Real}
    ts = tip_states === nothing ? nothing : Int.(tip_states)
    ss = sample_states === nothing ? nothing : Float64.(sample_states)
    return StructuredCoalescentTrajectoryPrior{T}(
        traj, ts, ss, likelihood, min_substeps, Float64(step_size_res),
        Float64(min_y), time_of_origin_boundary_condition
    )
end

demographic_trajectory(p::StructuredCoalescentTrajectoryPrior, ::TimeTree) = p.trajectory

# ------------------------------------------------------------------------------
# Convenience Epidemic ODE Constructors (SIR & Two-Deme SIS/SIR)
# ------------------------------------------------------------------------------

function _sir_rhs!(du, u, p, t)
    S, I = u[1], u[2]
    inf = p.beta * S * I / p.N
    du[1] = -inf
    du[2] = inf - p.gamma * I
    return nothing
end

function _sir_fgy(u, p, t)
    S, I = u[1], u[2]
    F_val = max(zero(S), p.beta * S * I / p.N)
    Y_val = max(zero(I), I)
    return (reshape([F_val], 1, 1), zeros(typeof(F_val), 1, 1), [Y_val])
end

"""
    SIRStructuredCoalescentPrior(beta, gamma; N = 1000.0, I0 = 1.0, S0 = N - I0,
                                 t0 = 0.0, t1 = nothing, nsteps = 200, ...)

Differentiable 1-deme deterministic SIR epidemic ODE coalescent prior (Volz et al. 2009):
`dS/dt = -β S I / N`, `dI/dt = β S I / N - γ I`, `F(t) = β S(t) I(t) / N`, `Y(t) = I(t)`.
"""
function SIRStructuredCoalescentPrior(
    beta::Real,
    gamma::Real;
    N::Real = 1000.0,
    I0::Real = 1.0,
    S0::Union{Nothing, Real} = nothing,
    t0::Real = 0.0,
    t1::Union{Nothing, Real} = nothing,
    nsteps::Int = 200,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Real = 2.0,
    min_y::Real = 1e-6,
    time_of_origin_boundary_condition::Bool = false
)
    T = promote_type(typeof(float(beta)), typeof(float(gamma)), typeof(float(N)), typeof(float(I0)))
    s0_val = S0 === nothing ? (T(N) - T(I0)) : T(S0)
    u0 = T[s0_val, T(I0)]
    params = (beta = T(beta), gamma = T(gamma), N = T(N))
    return ODEStructuredCoalescentPrior(
        _sir_rhs!, u0, _sir_fgy, params;
        t0 = t0, t1 = t1, m = 1, demes = ["I"],
        nsteps = nsteps, likelihood = likelihood, min_substeps = min_substeps,
        step_size_res = step_size_res, min_y = min_y,
        time_of_origin_boundary_condition = time_of_origin_boundary_condition
    )
end

function _two_deme_sir_rhs!(du, u, p, t)
    S1, I1, S2, I2 = u[1], u[2], u[3], u[4]
    inf11 = p.beta11 * S1 * I1 / p.N1
    inf21 = p.beta21 * S1 * I2 / p.N1
    inf22 = p.beta22 * S2 * I2 / p.N2
    inf12 = p.beta12 * S2 * I1 / p.N2
    mig12 = p.m12 * I1
    mig21 = p.m21 * I2
    du[1] = -(inf11 + inf21)
    du[2] = (inf11 + inf21) - p.gamma1 * I1 - mig12 + mig21
    du[3] = -(inf22 + inf12)
    du[4] = (inf22 + inf12) - p.gamma2 * I2 + mig12 - mig21
    return nothing
end

function _two_deme_sir_fgy(u, p, t)
    S1, I1, S2, I2 = u[1], u[2], u[3], u[4]
    z = zero(S1)
    inf11 = max(z, p.beta11 * S1 * I1 / p.N1)
    inf21 = max(z, p.beta21 * S1 * I2 / p.N1)
    inf22 = max(z, p.beta22 * S2 * I2 / p.N2)
    inf12 = max(z, p.beta12 * S2 * I1 / p.N2)
    mig12 = max(z, p.m12 * I1)
    mig21 = max(z, p.m21 * I2)
    # F[source, recipient], G[source, recipient]
    F = [inf11 inf12; inf21 inf22]
    G = [z mig12; mig21 z]
    Y = [max(z, I1), max(z, I2)]
    return (F, G, Y)
end

"""
    TwoDemeSIRStructuredCoalescentPrior(beta11, beta22, gamma1, gamma2;
        beta12 = 0.0, beta21 = 0.0, m12 = 0.0, m21 = 0.0,
        N1 = 1000.0, N2 = 1000.0, I1_0 = 1.0, I2_0 = 1.0,
        t0 = 0.0, t1 = nothing, tip_states = nothing, sample_states = nothing,
        demes = ["D1", "D2"], nsteps = 200, likelihood = :PL2, ...)

Differentiable 2-deme compartmental SIR epidemic ODE structured coalescent prior
with within-deme transmission (`beta11`, `beta22`), cross-deme transmission
(`beta12`, `beta21`), forward migration (`m12`, `m21`), and recovery (`gamma1`, `gamma2`).
"""
function TwoDemeSIRStructuredCoalescentPrior(
    beta11::Real,
    beta22::Real,
    gamma1::Real,
    gamma2::Real;
    beta12::Real = 0.0,
    beta21::Real = 0.0,
    m12::Real = 0.0,
    m21::Real = 0.0,
    N1::Real = 1000.0,
    N2::Real = 1000.0,
    I1_0::Real = 1.0,
    I2_0::Real = 1.0,
    t0::Real = 0.0,
    t1::Union{Nothing, Real} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::AbstractVector{<:AbstractString} = ["D1", "D2"],
    nsteps::Int = 200,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Real = 2.0,
    min_y::Real = 1e-6,
    time_of_origin_boundary_condition::Bool = false
)
    T = promote_type(
        typeof(float(beta11)), typeof(float(beta22)), typeof(float(gamma1)), typeof(float(gamma2)),
        typeof(float(beta12)), typeof(float(beta21)), typeof(float(m12)), typeof(float(m21)),
        typeof(float(N1)), typeof(float(N2)), typeof(float(I1_0)), typeof(float(I2_0))
    )
    u0 = T[T(N1) - T(I1_0), T(I1_0), T(N2) - T(I2_0), T(I2_0)]
    params = (
        beta11 = T(beta11), beta22 = T(beta22),
        beta12 = T(beta12), beta21 = T(beta21),
        gamma1 = T(gamma1), gamma2 = T(gamma2),
        m12 = T(m12), m21 = T(m21),
        N1 = T(N1), N2 = T(N2)
    )
    return ODEStructuredCoalescentPrior(
        _two_deme_sir_rhs!, u0, _two_deme_sir_fgy, params;
        t0 = t0, t1 = t1, m = 2, demes = demes,
        tip_states = tip_states, sample_states = sample_states,
        nsteps = nsteps, likelihood = likelihood, min_substeps = min_substeps,
        step_size_res = step_size_res, min_y = min_y,
        time_of_origin_boundary_condition = time_of_origin_boundary_condition
    )
end

# ------------------------------------------------------------------------------
# Unified tree_logpdf & Exact ForwardDiff Height-Gradient Protocol
# ------------------------------------------------------------------------------

@inline _sc_likelihood(p::IslandStructuredCoalescentPrior) = p.likelihood
@inline _sc_likelihood(p::ODEStructuredCoalescentPrior) = p.likelihood
@inline _sc_likelihood(p::StructuredCoalescentTrajectoryPrior) = p.likelihood

@inline _sc_min_substeps(p::IslandStructuredCoalescentPrior) = p.min_substeps
@inline _sc_min_substeps(p::ODEStructuredCoalescentPrior) = p.min_substeps
@inline _sc_min_substeps(p::StructuredCoalescentTrajectoryPrior) = p.min_substeps

@inline _sc_step_size_res(::IslandStructuredCoalescentPrior) = 2.0
@inline _sc_step_size_res(p::ODEStructuredCoalescentPrior) = p.step_size_res
@inline _sc_step_size_res(p::StructuredCoalescentTrajectoryPrior) = p.step_size_res

@inline _sc_min_y(p::IslandStructuredCoalescentPrior) = p.min_y
@inline _sc_min_y(p::ODEStructuredCoalescentPrior) = p.min_y
@inline _sc_min_y(p::StructuredCoalescentTrajectoryPrior) = p.min_y

@inline _sc_origin_bc(::IslandStructuredCoalescentPrior) = false
@inline _sc_origin_bc(p::ODEStructuredCoalescentPrior) = p.time_of_origin_boundary_condition
@inline _sc_origin_bc(p::StructuredCoalescentTrajectoryPrior) = p.time_of_origin_boundary_condition

@inline _sc_enforce_pop_bound(::IslandStructuredCoalescentPrior) = false
@inline _sc_enforce_pop_bound(p::ODEStructuredCoalescentPrior) = (p.likelihood === :SC || p.likelihood === :PL1) ? nothing : true
@inline _sc_enforce_pop_bound(p::StructuredCoalescentTrajectoryPrior) = (p.likelihood === :SC || p.likelihood === :PL1) ? nothing : true

@inline _sc_sample_states(p::Union{IslandStructuredCoalescentPrior, ODEStructuredCoalescentPrior, StructuredCoalescentTrajectoryPrior}, tree::TimeTree, m::Int) =
    _normalize_sample_states(ntips(tree), m; tip_states = p.tip_states, sample_states = p.sample_states, tree = tree)

const _NativeStructuredCoalescentPrior = Union{
    IslandStructuredCoalescentPrior,
    ODEStructuredCoalescentPrior,
    StructuredCoalescentTrajectoryPrior
}

function tree_logpdf(p::_NativeStructuredCoalescentPrior, tree::TimeTree)
    if p isa IslandStructuredCoalescentPrior && p.likelihood === :PL2 && p.tip_states !== nothing && p.sample_states === nothing
        m = length(p.Ne)
        T = eltype(p.Ne)
        R = typeof(float(zero(T)))
        is_valid_timetree(tree) || return R(-Inf)
        if m == 2
            Ne1 = R(p.Ne[1]); Ne2 = R(p.Ne[2])
            const_fgy = (R(0.5) * Ne1, zero(R), zero(R), R(0.5) * Ne2, Ne2 * R(p.M[2, 1]), Ne1 * R(p.M[1, 2]), Ne1, Ne2)
            return _structured_coalescent_logpdf_2deme(
                R, tree.node_heights, tree, p.tip_states, nothing, const_fgy,
                false, p.min_substeps, 2.0, p.min_y, false
            )
        elseif m >= 3
            return _structured_coalescent_logpdf_const_general_d(
                R, tree.node_heights, tree, p.tip_states, m, nothing, nothing, p.Ne, p.min_y;
                island_M = p.M, spec_cache_ref = (R === Float64 ? p.spec_cache : nothing)
            )
        end
    elseif p isa ODEStructuredCoalescentPrior && p.ode_rhs! === _two_deme_sir_rhs! && p.fgy_fn === _two_deme_sir_fgy && p.likelihood !== :QL && p.likelihood !== :PL1 && p.tip_states !== nothing && p.sample_states === nothing
        R = promote_type(_param_eltype(p.params), _param_eltype(p.u0))
        is_valid_timetree(tree) || return R(-Inf)
        t_end = Float64(p.t1 === nothing ? tree.max_tip_date : p.t1)
        t_start = Float64(p.t0 < t_end ? p.t0 : (t_end - max(root_height(tree) * 1.25, 1.0)))
        traj_f = _get_two_deme_sir_flat_cached(p, t_start, t_end)
        if p.time_of_origin_boundary_condition && root_height(tree) > traj_f.heights[end]
            return R(-Inf)
        end
        return _structured_coalescent_logpdf_2deme(
            R, tree.node_heights, tree, p.tip_states, traj_f, nothing,
            (p.likelihood === :MASCOT || p.likelihood === :SC),
            p.min_substeps, p.step_size_res, p.min_y, (p.likelihood !== :SC)
        )
    end
    is_valid_timetree(tree) || return -Inf
    traj = demographic_trajectory(p, tree)
    S = _sc_sample_states(p, tree, ndemes(traj))
    return structured_coalescent_logpdf(
        tree.node_heights, tree, S, traj;
        likelihood = _sc_likelihood(p),
        min_substeps = _sc_min_substeps(p),
        step_size_res = _sc_step_size_res(p),
        min_y = _sc_min_y(p),
        time_of_origin_boundary_condition = _sc_origin_bc(p),
        enforce_pop_bound = _sc_enforce_pop_bound(p)
    )
end

function tree_logpdf(p::_NativeStructuredCoalescentPrior, heights::AbstractVector{<:Real}, tree::TimeTree)
    if p isa IslandStructuredCoalescentPrior && p.likelihood === :PL2 && p.tip_states !== nothing && p.sample_states === nothing
        m = length(p.Ne)
        R = promote_type(typeof(float(zero(eltype(heights)))), typeof(float(zero(eltype(p.Ne)))))
        nt = ntips(tree); ntot = ntotal_nodes(tree)
        @inbounds for u in (nt + 1):ntot
            hu_v = ForwardDiff.value(heights[u])
            isfinite(hu_v) || return R(-Inf)
            for c in tree.children[u]
                ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
            end
        end
        if m == 2
            Ne1 = R(p.Ne[1]); Ne2 = R(p.Ne[2])
            const_fgy = (R(0.5) * Ne1, zero(R), zero(R), R(0.5) * Ne2, Ne2 * R(p.M[2, 1]), Ne1 * R(p.M[1, 2]), Ne1, Ne2)
            return _structured_coalescent_logpdf_2deme(
                R, heights, tree, p.tip_states, nothing, const_fgy,
                false, p.min_substeps, 2.0, p.min_y, false
            )
        elseif m >= 3
            return _structured_coalescent_logpdf_const_general_d(
                R, heights, tree, p.tip_states, m, nothing, nothing, p.Ne, p.min_y;
                island_M = p.M
            )
        end
    end
    traj = demographic_trajectory(p, tree)
    S = _sc_sample_states(p, tree, ndemes(traj))
    return structured_coalescent_logpdf(
        heights, tree, S, traj;
        likelihood = _sc_likelihood(p),
        min_substeps = _sc_min_substeps(p),
        step_size_res = _sc_step_size_res(p),
        min_y = _sc_min_y(p),
        time_of_origin_boundary_condition = _sc_origin_bc(p),
        enforce_pop_bound = _sc_enforce_pop_bound(p)
    )
end

"""
    tree_logpdf_and_height_gradient!(grad_h, p::AbstractStructuredCoalescentPrior, tree::TimeTree) -> Float64

Accumulate exact `∂ log p(T) / ∂ h_u` for all internal nodes `u ∈ (ntips+1):ntotal`
into `grad_h` by solving the forward demographic ODE ONCE in `Float64` and
differentiating the backward structured coalescent ODE via chunked `ForwardDiff.gradient`.
"""
function tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_NativeStructuredCoalescentPrior,
    tree::TimeTree
)::Float64
    is_valid_timetree(tree) || return -Inf
    # Fast specialized height-gradient paths for Island :PL2 and TwoDemeSIR (avoids generic structured_coalescent_logpdf)
    if p isa IslandStructuredCoalescentPrior && p.likelihood === :PL2 && p.tip_states !== nothing && p.sample_states === nothing && length(p.Ne) >= 2
        nt = ntips(tree); ni = ninternal(tree); ntot = ntotal_nodes(tree)
        h_tips = tree.node_heights[1:nt]
        h_int = Float64[tree.node_heights[nt + i] for i in 1:ni]
        f_fast = let p = p, tree = tree, h_tips = h_tips, nt = nt, ntot = ntot
            function (hi::AbstractVector{D}) where {D<:Real}
                h_full = Vector{D}(undef, ntot)
                @inbounds for i in 1:nt; h_full[i] = D(h_tips[i]); end
                @inbounds for i in 1:length(hi); h_full[nt + i] = hi[i]; end
                return tree_logpdf(p, h_full, tree)
            end
        end
        res = ForwardDiff.DiffResults.GradientResult(h_int)
        ForwardDiff.gradient!(res, f_fast, h_int)
        val = Float64(ForwardDiff.DiffResults.value(res))
        g_int = ForwardDiff.DiffResults.gradient(res)
        if isfinite(val)
            @inbounds for i in 1:ni
                gi = g_int[i]
                isfinite(gi) && (grad_h[nt + i] += gi)
            end
        end
        return val
    elseif p isa ODEStructuredCoalescentPrior && p.ode_rhs! === _two_deme_sir_rhs! && p.fgy_fn === _two_deme_sir_fgy && p.likelihood !== :QL && p.likelihood !== :PL1 && p.tip_states !== nothing && p.sample_states === nothing
        t_end = Float64(p.t1 === nothing ? tree.max_tip_date : p.t1)
        t_start = Float64(p.t0 < t_end ? p.t0 : (t_end - max(root_height(tree) * 1.25, 1.0)))
        traj_f = _get_two_deme_sir_flat_cached(p, t_start, t_end)
        nt = ntips(tree); ni = ninternal(tree); ntot = ntotal_nodes(tree)
        h_tips = tree.node_heights[1:nt]
        h_int = Float64[tree.node_heights[nt + i] for i in 1:ni]
        is_m = (p.likelihood === :MASCOT || p.likelihood === :SC)
        epb_2d = (p.likelihood !== :SC)
        f_fast2 = let p = p, tree = tree, traj_f = traj_f, h_tips = h_tips, nt = nt, ntot = ntot, is_m = is_m, epb_2d = epb_2d
            function (hi::AbstractVector{D}) where {D<:Real}
                h_full = Vector{D}(undef, ntot)
                @inbounds for i in 1:nt; h_full[i] = D(h_tips[i]); end
                @inbounds for i in 1:length(hi); h_full[nt + i] = hi[i]; end
                if p.time_of_origin_boundary_condition && ForwardDiff.value(h_full[root_node(tree)]) > traj_f.heights[end]
                    return D(-Inf)
                end
                return _structured_coalescent_logpdf_2deme(
                    D, h_full, tree, p.tip_states, traj_f, nothing,
                    is_m, p.min_substeps, p.step_size_res, p.min_y, epb_2d
                )
            end
        end
        res = ForwardDiff.DiffResults.GradientResult(h_int)
        ForwardDiff.gradient!(res, f_fast2, h_int)
        val = Float64(ForwardDiff.DiffResults.value(res))
        g_int = ForwardDiff.DiffResults.gradient(res)
        if isfinite(val)
            @inbounds for i in 1:ni
                gi = g_int[i]
                isfinite(gi) && (grad_h[nt + i] += gi)
            end
        end
        return val
    end
    traj = demographic_trajectory(p, tree)
    S = _sc_sample_states(p, tree, ndemes(traj))
    return _structured_coalescent_height_grad!(
        grad_h, tree, S, traj;
        likelihood = _sc_likelihood(p),
        min_substeps = _sc_min_substeps(p),
        step_size_res = _sc_step_size_res(p),
        min_y = _sc_min_y(p),
        time_of_origin_boundary_condition = _sc_origin_bc(p),
        enforce_pop_bound = _sc_enforce_pop_bound(p)
    )
end

function _structured_coalescent_height_grad!(
    grad_h::AbstractVector{Float64},
    tree::TimeTree,
    S::AbstractMatrix{<:Real},
    traj::DemographicTrajectory;
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Float64 = 2.0,
    min_y::Float64 = 1e-6,
    time_of_origin_boundary_condition::Bool = false,
    enforce_pop_bound::Union{Nothing, Bool} = nothing,
    finite_sample_F::Bool = false
)::Float64
    # Match exact integration backend: constant unbounded :PL2 uses analytical exponential
    # propagation in structured_coalescent_logpdf, so differentiate that exact path via ForwardDiff;
    # all RK4 trajectories (:PL2 bounded/time-varying, :MASCOT, :SC, :PL1) use exact discrete RK4 adjoint.
    uses_const_exp = (traj.constant || length(traj.heights) == 1) && (likelihood === :PL2) &&
                     (enforce_pop_bound === false) && !finite_sample_F
    if !uses_const_exp && likelihood !== :QL && traj isa DemographicTrajectory{Float64}
        return structured_coalescent_reverse_adjoint!(
            grad_h, tree, S, traj;
            likelihood = likelihood,
            min_substeps = min_substeps,
            step_size_res = step_size_res,
            min_y = min_y,
            time_of_origin_boundary_condition = time_of_origin_boundary_condition,
            enforce_pop_bound = enforce_pop_bound,
            finite_sample_F = finite_sample_F
        )
    end
    nt = ntips(tree)
    ni = ninternal(tree)
    ntot = ntotal_nodes(tree)
    h_tips = tree.node_heights[1:nt]
    h_int = Float64[tree.node_heights[nt + i] for i in 1:ni]

    f_int = let tree = tree, S = S, traj = traj, h_tips = h_tips, nt = nt, ntot = ntot,
                likelihood = likelihood, min_substeps = min_substeps,
                step_size_res = step_size_res, min_y = min_y,
                bc = time_of_origin_boundary_condition, epb = enforce_pop_bound, fsf = finite_sample_F
        function (hi::AbstractVector{D}) where {D<:Real}
            h_full = Vector{D}(undef, ntot)
            @inbounds for i in 1:nt
                h_full[i] = D(h_tips[i])
            end
            @inbounds for i in 1:length(hi)
                h_full[nt + i] = hi[i]
            end
            return structured_coalescent_logpdf(
                h_full, tree, S, traj;
                likelihood = likelihood,
                min_substeps = min_substeps,
                step_size_res = step_size_res,
                min_y = min_y,
                time_of_origin_boundary_condition = bc,
                enforce_pop_bound = epb,
                finite_sample_F = fsf
            )
        end
    end

    res = ForwardDiff.DiffResults.GradientResult(h_int)
    ForwardDiff.gradient!(res, f_int, h_int)
    val = Float64(ForwardDiff.DiffResults.value(res))
    g_int = ForwardDiff.DiffResults.gradient(res)
    if isfinite(val)
        @inbounds for i in 1:ni
            gi = g_int[i]
            if isfinite(gi)
                grad_h[nt + i] += gi
            end
        end
    end
    return val
end

"""
    structured_coalescent_ancestral_states(p::AbstractStructuredCoalescentPrior, tree::TimeTree)
    structured_coalescent_ancestral_states(heights, tree, sample_states, traj; ...)

Compute the structured coalescent log-likelihood and exact internal-node / root
deme posterior probability distributions (`pa / corate` at every coalescent node)
in a single backward ODE sweep.

Supports all native structured coalescent priors (`IslandStructuredCoalescentPrior`,
`ODEStructuredCoalescentPrior`, `StructuredCoalescentTrajectoryPrior`) across the
exact 2-deme kernel, constant `D >= 3` Boole kernel, and general time-varying
`:PL2` / `:MASCOT` / `:QL` RK4 kernels.

Returns a `NamedTuple`:
- `loglik::Float64`: structured coalescent log-likelihood (identical to `tree_logpdf`)
- `node_probs::Matrix{Float64}`: `ntotal_nodes(tree) × m` matrix where row `u` is
  the deme probability vector at node `u` (tips `1:ntips` hold sample states; internal
  nodes `(ntips+1):ntotal` hold coalescent parent deme probabilities)
- `root_probs::Vector{Float64}`: length-`m` inferred root deme probability vector
- `demes::Vector{String}`: deme names
"""
function structured_coalescent_ancestral_states(
    heights::AbstractVector{<:Real},
    tree::TimeTree,
    sample_states::AbstractMatrix{<:Real},
    traj::DemographicTrajectory;
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Float64 = 2.0,
    min_y::Float64 = 1e-6,
    time_of_origin_boundary_condition::Bool = false,
    enforce_pop_bound::Union{Nothing, Bool} = nothing,
    finite_sample_F::Bool = false,
    use_2deme_fast::Bool = true
)
    ntot = ntotal_nodes(tree)
    m = ndemes(traj)
    node_probs = fill(NaN, ntot, m)
    ll = Float64(ForwardDiff.value(structured_coalescent_logpdf(
        heights, tree, sample_states, traj;
        likelihood = likelihood,
        min_substeps = min_substeps,
        step_size_res = step_size_res,
        min_y = min_y,
        time_of_origin_boundary_condition = time_of_origin_boundary_condition,
        enforce_pop_bound = enforce_pop_bound,
        finite_sample_F = finite_sample_F,
        use_2deme_fast = use_2deme_fast,
        node_probs_out = node_probs
    )))
    if !isfinite(ll)
        fill!(node_probs, NaN)
    end
    r = root_node(tree)
    return (
        loglik = ll,
        node_probs = node_probs,
        root_probs = Float64[node_probs[r, k] for k in 1:m],
        demes = copy(traj.demes)
    )
end

function structured_coalescent_ancestral_states(
    p::_NativeStructuredCoalescentPrior,
    tree::TimeTree
)
    ntot = ntotal_nodes(tree)
    if p isa IslandStructuredCoalescentPrior && p.likelihood === :PL2 && p.tip_states !== nothing && p.sample_states === nothing
        m = length(p.Ne)
        node_probs = fill(NaN, ntot, m)
        if !is_valid_timetree(tree)
            return (loglik = -Inf, node_probs = node_probs, root_probs = fill(NaN, m), demes = copy(p.demes))
        end
        ll = if m == 2
            Ne1 = Float64(ForwardDiff.value(p.Ne[1])); Ne2 = Float64(ForwardDiff.value(p.Ne[2]))
            M21 = Float64(ForwardDiff.value(p.M[2, 1])); M12 = Float64(ForwardDiff.value(p.M[1, 2]))
            const_fgy = (0.5 * Ne1, 0.0, 0.0, 0.5 * Ne2, Ne2 * M21, Ne1 * M12, Ne1, Ne2)
            _structured_coalescent_logpdf_2deme(
                Float64, tree.node_heights, tree, p.tip_states, nothing, const_fgy,
                false, p.min_substeps, 2.0, p.min_y, false;
                node_probs_out = node_probs
            )
        elseif m >= 3
            Ne_f = Float64[Float64(ForwardDiff.value(x)) for x in p.Ne]
            M_f = Float64[Float64(ForwardDiff.value(p.M[i, j])) for i in 1:m, j in 1:m]
            _structured_coalescent_logpdf_const_general_d(
                Float64, tree.node_heights, tree, p.tip_states, m, nothing, nothing, Ne_f, p.min_y;
                island_M = M_f, node_probs_out = node_probs
            )
        else
            traj = demographic_trajectory(p, tree)
            S = _sc_sample_states(p, tree, m)
            structured_coalescent_logpdf(
                tree.node_heights, tree, S, traj;
                likelihood = :PL2, min_substeps = p.min_substeps, step_size_res = 2.0,
                min_y = p.min_y, enforce_pop_bound = false, node_probs_out = node_probs
            )
        end
        if !isfinite(ll)
            fill!(node_probs, NaN)
        end
        r = root_node(tree)
        return (
            loglik = Float64(ll),
            node_probs = node_probs,
            root_probs = Float64[node_probs[r, k] for k in 1:m],
            demes = copy(p.demes)
        )
    elseif p isa ODEStructuredCoalescentPrior && p.ode_rhs! === _two_deme_sir_rhs! && p.fgy_fn === _two_deme_sir_fgy && p.likelihood !== :QL && p.likelihood !== :PL1 && p.tip_states !== nothing && p.sample_states === nothing
        node_probs = fill(NaN, ntot, 2)
        if !is_valid_timetree(tree)
            return (loglik = -Inf, node_probs = node_probs, root_probs = fill(NaN, 2), demes = copy(p.demes))
        end
        t_end = p.t1 === nothing ? tree.max_tip_date : p.t1
        t_start = p.t0 < t_end ? p.t0 : (t_end - max(root_height(tree) * 1.25, 1.0))
        traj_f = _solve_two_deme_sir_flat(p.u0, p.params, Float64(t_start), Float64(t_end), p.nsteps)
        if p.time_of_origin_boundary_condition && root_height(tree) > traj_f.heights[end]
            return (loglik = -Inf, node_probs = node_probs, root_probs = fill(NaN, 2), demes = copy(p.demes))
        end
        R = eltype(traj_f.Y1)
        ll = Float64(ForwardDiff.value(_structured_coalescent_logpdf_2deme(
            R, tree.node_heights, tree, p.tip_states, traj_f, nothing,
            (p.likelihood === :MASCOT || p.likelihood === :SC),
            p.min_substeps, p.step_size_res, p.min_y, (p.likelihood !== :SC);
            node_probs_out = node_probs
        )))
        if !isfinite(ll)
            fill!(node_probs, NaN)
        end
        r = root_node(tree)
        return (
            loglik = ll,
            node_probs = node_probs,
            root_probs = Float64[node_probs[r, 1], node_probs[r, 2]],
            demes = copy(p.demes)
        )
    end
    traj = demographic_trajectory(p, tree)
    S = _sc_sample_states(p, tree, ndemes(traj))
    if !is_valid_timetree(tree)
        m = ndemes(traj)
        return (loglik = -Inf, node_probs = fill(NaN, ntot, m), root_probs = fill(NaN, m), demes = copy(traj.demes))
    end
    return structured_coalescent_ancestral_states(
        tree.node_heights, tree, S, traj;
        likelihood = _sc_likelihood(p),
        min_substeps = _sc_min_substeps(p),
        step_size_res = _sc_step_size_res(p),
        min_y = _sc_min_y(p),
        time_of_origin_boundary_condition = _sc_origin_bc(p),
        enforce_pop_bound = _sc_enforce_pop_bound(p)
    )
end

supports_ad_params(::_NativeStructuredCoalescentPrior) = true
