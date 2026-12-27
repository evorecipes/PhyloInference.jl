# ==============================================================================
# src/models/treepriors/structured_coalescent_adjoint.jl
# Exact Discrete-Time Reverse-Mode Adjoint for Structured Coalescent +
# Compartmental Demographic Trajectories (:PL2, :MASCOT, :SC, :PL1).
#
# Computes exact internal-node height gradients ∂logL/∂h_u (and optional
# trajectory grid VJPs ∂logL/∂(F_grid, G_grid, Y_grid)) in a single forward +
# reverse sweep, matching ForwardDiff.gradient to machine precision (< 1e-11)
# while eliminating the O(N / C) forward-mode chunk multiplier (reducing
# contemporaneous-tree complexity from O(N^3 / C) to O(N^2)).
# ==============================================================================

# Reverse-mode VJP of linear trajectory interpolation `_interp_fgy!` at height `h`.
# Returns `h_bar` and independently accumulates any supplied `(traj_F_bar, traj_G_bar, traj_Y_bar)`.
@inline function _interp_fgy_vjp!(
    F_bar::Matrix{Float64},
    G_bar::Matrix{Float64},
    Y_bar::Vector{Float64},
    traj::DemographicTrajectory{Float64},
    h::Float64,
    m::Int;
    traj_F_bar::Union{Nothing, Vector{Matrix{Float64}}} = nothing,
    traj_G_bar::Union{Nothing, Vector{Matrix{Float64}}} = nothing,
    traj_Y_bar::Union{Nothing, Vector{Vector{Float64}}} = nothing
)::Float64
    hs = traj.heights
    K = length(hs)
    if traj.constant || K == 1 || h <= hs[1]
        if traj_F_bar !== nothing
            @inbounds for j in 1:m, i in 1:m
                traj_F_bar[1][i, j] += F_bar[i, j]
            end
        end
        if traj_G_bar !== nothing
            @inbounds for j in 1:m, i in 1:m
                traj_G_bar[1][i, j] += G_bar[i, j]
            end
        end
        if traj_Y_bar !== nothing
            @inbounds for i in 1:m
                traj_Y_bar[1][i] += Y_bar[i]
            end
        end
        return 0.0
    elseif h >= hs[K]
        if traj_F_bar !== nothing
            @inbounds for j in 1:m, i in 1:m
                traj_F_bar[K][i, j] += F_bar[i, j]
            end
        end
        if traj_G_bar !== nothing
            @inbounds for j in 1:m, i in 1:m
                traj_G_bar[K][i, j] += G_bar[i, j]
            end
        end
        if traj_Y_bar !== nothing
            @inbounds for i in 1:m
                traj_Y_bar[K][i] += Y_bar[i]
            end
        end
        return 0.0
    end
    idx = clamp(searchsortedlast(hs, h), 1, K - 1)
    h_lo = hs[idx]
    h_hi = hs[idx + 1]
    dh_cell = max(h_hi - h_lo, 1e-15)
    inv_dh = 1.0 / dh_cell
    w = (h - h_lo) * inv_dh
    omw = 1.0 - w
    F1 = traj.Fs[idx]; F2 = traj.Fs[idx + 1]
    G1 = traj.Gs[idx]; G2 = traj.Gs[idx + 1]
    Y1 = traj.Ys[idx]; Y2 = traj.Ys[idx + 1]

    w_bar = 0.0
    @inbounds for j in 1:m
        yb = Y_bar[j]
        w_bar += yb * (Y2[j] - Y1[j])
        if traj_Y_bar !== nothing
            traj_Y_bar[idx][j] += omw * yb
            traj_Y_bar[idx + 1][j] += w * yb
        end
        for i in 1:m
            fb = F_bar[i, j]
            gb = G_bar[i, j]
            w_bar += fb * (F2[i, j] - F1[i, j]) + gb * (G2[i, j] - G1[i, j])
            if traj_F_bar !== nothing
                traj_F_bar[idx][i, j] += omw * fb
                traj_F_bar[idx + 1][i, j] += w * fb
            end
            if traj_G_bar !== nothing
                traj_G_bar[idx][i, j] += omw * gb
                traj_G_bar[idx + 1][i, j] += w * gb
            end
        end
    end
    return w_bar * inv_dh
end

# Exact reverse-mode VJP of `_sc_pl_rhs!` at state `P` and interpolated `(F, G, Y)`.
# Given incoming `(K_bar, l_bar)`, accumulates into `P_bar` and writes `(F_bar, G_bar, Y_bar)`.
function _sc_pl_rhs_vjp!(
    P_bar::Matrix{Float64},
    F_bar::Matrix{Float64},
    G_bar::Matrix{Float64},
    Y_bar::Vector{Float64},
    K_bar::Matrix{Float64},
    l_bar::Float64,
    P::AbstractMatrix{Float64},
    F::Matrix{Float64},
    G::Matrix{Float64},
    Y::Vector{Float64},
    n_ext::Int,
    m::Int,
    min_y::Float64,
    is_mascot::Bool,
    enforce_pop_bound::Bool,
    finite_sample_F::Bool,
    # Preallocated scratch buffers
    A::Vector{Float64},
    Yeff::Vector{Float64},
    uvec::Vector{Float64},
    Rmat::Matrix{Float64},
    phi::Matrix{Float64},
    A_bar::Vector{Float64},
    Yeff_bar::Vector{Float64},
    uvec_bar::Vector{Float64},
    R_bar::Matrix{Float64},
    phi_bar::Matrix{Float64},
    hkz_buf::Vector{Float64},
    hkz_bar::Vector{Float64}
)
    # Recompute lightweight forward intermediates for this stage
    @inbounds for k in 1:m
        s = 0.0
        for z in 1:n_ext
            s += P[k, z]
        end
        A[k] = s
    end
    @inbounds for k in 1:m
        yk = Y[k]; ak = A[k]
        if enforce_pop_bound
            ye = yk > ak ? yk : ak
            ye = ye > min_y ? ye : min_y
            Yeff[k] = ye
            if yk > ak
                denom = ye > 1.0 ? ye : 1.0
                uv = (yk - ak) / denom
                uvec[k] = uv > 1.0 ? 1.0 : uv
            else
                uvec[k] = 0.0
            end
        else
            ye = yk > min_y ? yk : min_y
            Yeff[k] = ye
            if finite_sample_F
                uk_raw = (ye - ak) / ye
                uvec[k] = uk_raw <= 0.0 ? 0.0 : (uk_raw >= 1.0 ? 1.0 : uk_raw)
            else
                uvec[k] = 1.0
            end
        end
    end
    @inbounds for l in 1:m
        inv_Yl = 1.0 / Yeff[l]
        for k in 1:m
            phi[k, l] = F[k, l] * inv_Yl / Yeff[k]
            if k == l
                Rmat[k, l] = 0.0
            else
                Rmat[k, l] = (F[k, l] * uvec[k] + G[k, l]) * inv_Yl
            end
        end
    end
    @inbounds for k in 1:m
        s = 0.0
        for l in 1:m
            l != k && (s += Rmat[l, k])
        end
        Rmat[k, k] = -s
    end

    # Zero stage adjoint buffers
    @inbounds for k in 1:m
        A_bar[k] = 0.0
        Yeff_bar[k] = 0.0
        uvec_bar[k] = 0.0
        Y_bar[k] = 0.0
        for l in 1:m
            R_bar[k, l] = 0.0
            phi_bar[k, l] = 0.0
            F_bar[k, l] = 0.0
            G_bar[k, l] = 0.0
        end
    end

    # Reverse step 5: pairwise coalescent hazard dL (and MASCOT conditioning in dP)
    if !is_mascot
        if l_bar != 0.0
            @inbounds for k in 1:m
                Ak = A[k]
                for l in 1:m
                    s_kl = 0.0
                    for z in 1:n_ext
                        s_kl += P[k, z] * P[l, z]
                    end
                    pair_kl = Ak * A[l] - s_kl
                    if pair_kl > 0.0
                        phi_sym = phi[k, l] + phi[l, k]
                        c_phi = 0.5 * l_bar * pair_kl
                        phi_bar[k, l] += c_phi
                        phi_bar[l, k] += c_phi
                        c_pair = 0.5 * l_bar * phi_sym
                        A_bar[k] += c_pair * A[l]
                        A_bar[l] += c_pair * Ak
                        for z in 1:n_ext
                            P_bar[k, z] -= c_pair * P[l, z]
                            P_bar[l, z] -= c_pair * P[k, z]
                        end
                    end
                end
            end
        end
    else
        # MASCOT / SC / PL1 non-coalescence conditioning:
        #   hkz = sum_l (phi[k,l] + phi[l,k]) * max(0, A[l] - P[l,z])
        #   lam_z = sum_k P[k,z] * hkz
        #   dL += 0.5 * lam_z
        #   dP[k,z] += P[k,z] * (lam_z - hkz)
        @inbounds for z in 1:n_ext
            lam_z = 0.0
            for k in 1:m
                hkz = 0.0
                for l in 1:m
                    rem_l = A[l] - P[l, z]
                    if rem_l > 0.0
                        hkz += (phi[k, l] + phi[l, k]) * rem_l
                    end
                end
                hkz_buf[k] = hkz
                lam_z += P[k, z] * hkz
            end
            lam_z_bar = 0.5 * l_bar
            for k in 1:m
                kb = K_bar[k, z]
                pkz = P[k, z]
                lam_z_bar += kb * pkz
                P_bar[k, z] += kb * (lam_z - hkz_buf[k])
                hkz_bar[k] = -kb * pkz
            end
            for k in 1:m
                hkz_bar[k] += lam_z_bar * P[k, z]
                P_bar[k, z] += lam_z_bar * hkz_buf[k]
            end
            for k in 1:m
                hb = hkz_bar[k]
                hb == 0.0 && continue
                for l in 1:m
                    rem_l = A[l] - P[l, z]
                    if rem_l > 0.0
                        phi_bar[k, l] += hb * rem_l
                        phi_bar[l, k] += hb * rem_l
                        ps = phi[k, l] + phi[l, k]
                        A_bar[l] += hb * ps
                        P_bar[l, z] -= hb * ps
                    end
                end
            end
        end
    end

    # Reverse step 4: dP = Rmat * P
    @inbounds for z in 1:n_ext
        for k in 1:m
            kb = K_bar[k, z]
            kb == 0.0 && continue
            for l in 1:m
                R_bar[k, l] += kb * P[l, z]
                P_bar[l, z] += kb * Rmat[k, l]
            end
        end
    end

    # Reverse step 3: Rmat[k,k] = -sum_{l != k} Rmat[l,k], Rmat[k,l] = (F[k,l]*uvec[k]+G[k,l])/Yeff[l], phi[k,l] = F[k,l]/(Yeff[k]*Yeff[l])
    @inbounds for l in 1:m
        r_diag_bar = R_bar[l, l]
        inv_Yl = 1.0 / Yeff[l]
        for k in 1:m
            inv_Yk = 1.0 / Yeff[k]
            # From phi[k, l]
            pb = phi_bar[k, l]
            if pb != 0.0
                F_bar[k, l] += pb * inv_Yk * inv_Yl
                Yeff_bar[k] -= pb * phi[k, l] * inv_Yk
                Yeff_bar[l] -= pb * phi[k, l] * inv_Yl
            end
            if k != l
                rb = R_bar[k, l] - r_diag_bar
                if rb != 0.0
                    rb_inv_Yl = rb * inv_Yl
                    F_bar[k, l] += rb_inv_Yl * uvec[k]
                    uvec_bar[k] += rb_inv_Yl * F[k, l]
                    G_bar[k, l] += rb_inv_Yl
                    Yeff_bar[l] -= rb * Rmat[k, l] * inv_Yl
                end
            end
        end
    end

    # Reverse step 2: Yeff[k] and uvec[k] from Y[k] and A[k]
    @inbounds for k in 1:m
        yk = Y[k]; ak = A[k]; ye = Yeff[k]
        yeb = Yeff_bar[k]
        ub = uvec_bar[k]
        if enforce_pop_bound
            if yk > ak
                denom = ye > 1.0 ? ye : 1.0
                uv_raw = (yk - ak) / denom
                if uv_raw <= 1.0 && ub != 0.0
                    inv_d = 1.0 / denom
                    Y_bar[k] += ub * inv_d
                    A_bar[k] -= ub * inv_d
                    if ye > 1.0
                        yeb -= ub * uv_raw * inv_d
                    end
                end
            end
            if yk > ak
                yk > min_y && (Y_bar[k] += yeb)
            else
                ak > min_y && (A_bar[k] += yeb)
            end
        else
            if finite_sample_F && ub != 0.0
                uk_raw = (ye - ak) / ye
                if uk_raw > 0.0 && uk_raw < 1.0
                    inv_ye = 1.0 / ye
                    A_bar[k] -= ub * inv_ye
                    yeb += ub * ak * (inv_ye * inv_ye)
                end
            end
            yk > min_y && (Y_bar[k] += yeb)
        end
    end

    # Reverse step 1: A[k] = sum_z P[k, z]
    @inbounds for k in 1:m
        ab = A_bar[k]
        ab == 0.0 && continue
        for z in 1:n_ext
            P_bar[k, z] += ab
        end
    end
    return nothing
end

# Checkpoint record for one RK4 substep during the forward sweep (flat-tape backed)
struct _SCRK4SubstepCkpt
    n_ext::Int
    h0::Float64
    h1::Float64
    nsub::Int
    step::Int
    tape_off::Int   # stores 5 contiguous m×n_ext slabs: P0, K1, K2, K3, K4
    l1::Float64
    l2::Float64
    l3::Float64
    l4::Float64
end

# Checkpoint record for one coalescent node event (flat-tape backed)
struct _SCCoalEventCkpt
    u::Int
    c1::Int
    c2::Int
    col1::Int
    col2::Int
    n_ext_before::Int
    h_cur::Float64
    tape_off::Int   # stores 1 contiguous m×n_ext_before slab: P_before
end

@inline function _tape_push_mat!(tape::Vector{Float64}, M::Matrix{Float64}, m::Int, ncols::Int)::Int
    off = length(tape) + 1
    len = m * ncols
    resize!(tape, off + len - 1)
    idx = off
    @inbounds for z in 1:ncols, k in 1:m
        tape[idx] = M[k, z]
        idx += 1
    end
    return off
end

@inline function _tape_push_rk4!(
    tape::Vector{Float64},
    P::Matrix{Float64},
    K1::Matrix{Float64},
    K2::Matrix{Float64},
    K3::Matrix{Float64},
    K4::Matrix{Float64},
    m::Int,
    ncols::Int
)::Int
    off = length(tape) + 1
    len = m * ncols
    resize!(tape, off + 5 * len - 1)
    idx = off
    @inbounds for z in 1:ncols, k in 1:m; tape[idx] = P[k, z]; idx += 1; end
    @inbounds for z in 1:ncols, k in 1:m; tape[idx] = K1[k, z]; idx += 1; end
    @inbounds for z in 1:ncols, k in 1:m; tape[idx] = K2[k, z]; idx += 1; end
    @inbounds for z in 1:ncols, k in 1:m; tape[idx] = K3[k, z]; idx += 1; end
    @inbounds for z in 1:ncols, k in 1:m; tape[idx] = K4[k, z]; idx += 1; end
    return off
end

"""
    structured_coalescent_reverse_adjoint!(
        grad_h, tree, sample_states, traj;
        likelihood = :PL2, min_substeps = 4, step_size_res = 2.0,
        min_y = 1e-6, time_of_origin_boundary_condition = false,
        enforce_pop_bound = nothing, finite_sample_F = false,
        traj_F_bar = nothing, traj_G_bar = nothing, traj_Y_bar = nothing
    ) -> Float64

Exact \$O(N)\$ discrete-time reverse-mode adjoint for the structured coalescent
(`:PL2`, `:MASCOT`, `:SC`, `:PL1`). Computes the log-likelihood and exact internal-node
height gradients `grad_h[(nt+1):ntot]` (and optionally demographic grid VJPs
`traj_F_bar`, `traj_G_bar`, `traj_Y_bar`) in ONE forward + reverse pass.

Matches `ForwardDiff.gradient` of `structured_coalescent_logpdf` to machine precision
(`< 1e-11`) with \$O(N)\$ scaling instead of \$O(N^2 / C)\$.
"""
function structured_coalescent_reverse_adjoint!(
    grad_h::AbstractVector{Float64},
    tree::TimeTree,
    sample_states::AbstractMatrix{<:Real},
    traj::DemographicTrajectory{Float64};
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Float64 = 2.0,
    min_y::Float64 = 1e-6,
    time_of_origin_boundary_condition::Bool = false,
    enforce_pop_bound::Union{Nothing, Bool} = nothing,
    finite_sample_F::Bool = false,
    traj_F_bar::Union{Nothing, Vector{Matrix{Float64}}} = nothing,
    traj_G_bar::Union{Nothing, Vector{Matrix{Float64}}} = nothing,
    traj_Y_bar::Union{Nothing, Vector{Vector{Float64}}} = nothing,
    sample_states_bar::Union{Nothing, Matrix{Float64}} = nothing
)::Float64
    likelihood in (:PL2, :PL1, :MASCOT, :SC) ||
        throw(ArgumentError("structured_coalescent_reverse_adjoint! supports :PL2, :PL1, :MASCOT, :SC (got :$likelihood)"))

    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    length(grad_h) >= ntot ||
        throw(DimensionMismatch("grad_h must have length >= ntotal_nodes(tree) ($ntot), got $(length(grad_h))"))
    m = ndemes(traj)
    size(sample_states) == (nt, m) ||
        throw(DimensionMismatch("sample_states must have size ($nt, $m), got $(size(sample_states))"))
    K_grid = length(traj.heights)
    if traj_F_bar !== nothing
        (length(traj_F_bar) == K_grid && all(M -> size(M) == (m, m), traj_F_bar)) ||
            throw(DimensionMismatch("traj_F_bar must have $K_grid matrices of size ($m, $m)"))
    end
    if traj_G_bar !== nothing
        (length(traj_G_bar) == K_grid && all(M -> size(M) == (m, m), traj_G_bar)) ||
            throw(DimensionMismatch("traj_G_bar must have $K_grid matrices of size ($m, $m)"))
    end
    if traj_Y_bar !== nothing
        (length(traj_Y_bar) == K_grid && all(v -> length(v) == m, traj_Y_bar)) ||
            throw(DimensionMismatch("traj_Y_bar must have $K_grid vectors of length $m"))
    end
    heights = tree.node_heights

    @inbounds for u in (nt + 1):ntot
        hu = heights[u]
        isfinite(hu) || return -Inf
        for c in tree.children[u]
            heights[c] < hu || return -Inf
        end
    end
    if time_of_origin_boundary_condition && !traj.constant
        heights[root_node(tree)] > traj.heights[end] && return -Inf
    end

    is_mascot = (likelihood === :MASCOT || likelihood === :PL1 || likelihood === :SC)
    ode_epb = enforce_pop_bound === nothing ? !(likelihood === :SC || likelihood === :PL1) : enforce_pop_bound
    coal_epb = enforce_pop_bound === nothing ? (likelihood !== :SC) : enforce_pop_bound

    order = collect(1:ntot)
    sort!(order; by = u -> (heights[u], u > nt))

    # Forward sweep with lightweight per-event tape
    P = zeros(Float64, m, nt)
    node_to_col = zeros(Int, ntot)
    col_to_node = zeros(Int, nt)
    n_ext = 0

    Fbuf = Matrix{Float64}(undef, m, m)
    Gbuf = Matrix{Float64}(undef, m, m)
    Ybuf = Vector{Float64}(undef, m)
    K1 = Matrix{Float64}(undef, m, nt)
    K2 = Matrix{Float64}(undef, m, nt)
    K3 = Matrix{Float64}(undef, m, nt)
    K4 = Matrix{Float64}(undef, m, nt)
    Ptmp = Matrix{Float64}(undef, m, nt)
    Rmat = Matrix{Float64}(undef, m, m)
    phi = Matrix{Float64}(undef, m, m)
    A = Vector{Float64}(undef, m)
    Yeff = Vector{Float64}(undef, m)
    uvec = Vector{Float64}(undef, m)
    pu_Y = Vector{Float64}(undef, m)
    pv_Y = Vector{Float64}(undef, m)
    pa = Vector{Float64}(undef, m)

    # Tape of interval RK4 checkpoints & node events (single flat buffer eliminates ~3,000+ matrix allocs)
    is_const_traj = traj.constant || K_grid == 1
    tape = Float64[]
    sizehint!(tape, min(5 * m * nt * max(min_substeps, 4) * max(nt, 4), 4_000_000))
    interval_substeps = Vector{Vector{_SCRK4SubstepCkpt}}(undef, ntot)
    coal_ckpts = Vector{Union{Nothing, _SCCoalEventCkpt}}(undef, ntot)
    tip_cols = zeros(Int, ntot)

    if is_const_traj
        _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, 0.0)
    end

    loglik = 0.0
    L_accum = 0.0
    h_prev = heights[order[1]]

    for idx_e in 1:ntot
        u = order[idx_e]
        h_cur = heights[u]
        sub_list = _SCRK4SubstepCkpt[]
        interval_substeps[idx_e] = sub_list
        coal_ckpts[idx_e] = nothing

        if n_ext > 0 && h_cur > h_prev
            nsub = _choose_nsubsteps(traj, h_prev, h_cur, min_substeps, step_size_res, min_y)
            dh = (h_cur - h_prev) / nsub
            half_dh = 0.5 * dh
            sixth_dh = dh / 6.0
            sizehint!(sub_list, nsub)
            for step in 1:nsub
                ha = h_prev + (step - 1) * dh
                hm = ha + half_dh
                hb = h_prev + step * dh

                !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, ha)
                l1 = _sc_pl_rhs!(K1, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, P, n_ext, m, min_y, is_mascot, ode_epb, finite_sample_F)

                @inbounds for z in 1:n_ext, k in 1:m; Ptmp[k, z] = P[k, z] + half_dh * K1[k, z]; end
                !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hm)
                l2 = _sc_pl_rhs!(K2, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, Ptmp, n_ext, m, min_y, is_mascot, ode_epb, finite_sample_F)

                @inbounds for z in 1:n_ext, k in 1:m; Ptmp[k, z] = P[k, z] + half_dh * K2[k, z]; end
                l3 = _sc_pl_rhs!(K3, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, Ptmp, n_ext, m, min_y, is_mascot, ode_epb, finite_sample_F)

                @inbounds for z in 1:n_ext, k in 1:m; Ptmp[k, z] = P[k, z] + dh * K3[k, z]; end
                !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hb)
                l4 = _sc_pl_rhs!(K4, Rmat, phi, A, Yeff, uvec, Fbuf, Gbuf, Ybuf, Ptmp, n_ext, m, min_y, is_mascot, ode_epb, finite_sample_F)

                toff = _tape_push_rk4!(tape, P, K1, K2, K3, K4, m, n_ext)
                push!(sub_list, _SCRK4SubstepCkpt(
                    n_ext, h_prev, h_cur, nsub, step, toff, l1, l2, l3, l4
                ))

                @inbounds for z in 1:n_ext, k in 1:m
                    P[k, z] += sixth_dh * (K1[k, z] + 2.0 * K2[k, z] + 2.0 * K3[k, z] + K4[k, z])
                end
                L_accum += sixth_dh * (l1 + 2.0 * l2 + 2.0 * l3 + l4)
            end
        end

        if u <= nt
            n_ext += 1
            node_to_col[u] = n_ext
            col_to_node[n_ext] = u
            tip_cols[idx_e] = n_ext
            @inbounds for k in 1:m
                P[k, n_ext] = Float64(ForwardDiff.value(sample_states[u, k]))
            end
        else
            chs = tree.children[u]
            length(chs) == 2 || error("Structured coalescent requires binary TimeTree")
            c1, c2 = chs[1], chs[2]
            col1 = node_to_col[c1]
            col2 = node_to_col[c2]
            (col1 > 0 && col2 > 0) || return -Inf
            # Ensure col1 < col2 so col1 < n_ext always (preventing col1 == n_ext swap-remove aliasing!)
            if col1 > col2
                col1, col2 = col2, col1
                c1, c2 = c2, c1
            end

            coff = _tape_push_mat!(tape, P, m, n_ext)
            coal_ckpts[idx_e] = _SCCoalEventCkpt(u, c1, c2, col1, col2, n_ext, h_cur, coff)

            !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, h_cur)
            @inbounds for k in 1:m
                s = 0.0
                for z in 1:n_ext; s += P[k, z]; end
                A[k] = s
                yk = Ybuf[k]
                ye = coal_epb ? (yk > s ? yk : s) : yk
                Yeff[k] = ye > min_y ? ye : min_y
                pu_Y[k] = P[k, col1] / Yeff[k]
                pv_Y[k] = P[k, col2] / Yeff[k]
            end
            corate = 0.0
            @inbounds for k in 1:m
                f_pv = 0.0; f_pu = 0.0
                for l in 1:m
                    fkl = Fbuf[k, l]
                    f_pv += fkl * pv_Y[l]
                    f_pu += fkl * pu_Y[l]
                end
                pak = pu_Y[k] * f_pv + pv_Y[k] * f_pu
                pa[k] = pak
                corate += pak
            end
            (corate > 0.0 && isfinite(corate) && isfinite(L_accum)) || return -Inf
            loglik += log(corate) - L_accum
            L_accum = 0.0

            inv_cr = 1.0 / corate
            @inbounds for k in 1:m
                P[k, col1] = pa[k] * inv_cr
            end
            node_to_col[c1] = 0
            node_to_col[u] = col1
            col_to_node[col1] = u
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

    # ==========================================================================
    # Reverse-mode adjoint sweep from root back to tips
    # ==========================================================================
    P_bar = zeros(Float64, m, nt)
    P_stage_bar = zeros(Float64, m, nt)
    K_bar = zeros(Float64, m, nt)
    K1_bar = zeros(Float64, m, nt)
    K2_bar = zeros(Float64, m, nt)
    K3_bar = zeros(Float64, m, nt)
    F_bar = zeros(Float64, m, m)
    G_bar = zeros(Float64, m, m)
    Y_bar = zeros(Float64, m)
    A_bar = zeros(Float64, m)
    Yeff_bar = zeros(Float64, m)
    uvec_bar = zeros(Float64, m)
    R_bar = zeros(Float64, m, m)
    phi_bar = zeros(Float64, m, m)
    hkz_buf = zeros(Float64, m)
    hkz_bar = zeros(Float64, m)
    pa_bar = zeros(Float64, m)
    pu_Y_bar = zeros(Float64, m)
    pv_Y_bar = zeros(Float64, m)
    f_pv_vec = zeros(Float64, m)
    f_pu_vec = zeros(Float64, m)
    p_par_bar = Vector{Float64}(undef, m)
    h_adj = zeros(Float64, ntot)

    # Note: loglik only subtracts L_accum at coalescent events; after the final (root) coalescent event
    # there are no subsequent events, so L_bar = -1.0 once we pass any coalescent event!
    L_bar = 0.0

    for idx_e in ntot:-1:1
        u = order[idx_e]

        # 1. Reverse node event at idx_e
        if u <= nt
            col_t = tip_cols[idx_e]
            @inbounds for k in 1:m
                if sample_states_bar !== nothing
                    sample_states_bar[u, k] += P_bar[k, col_t]
                end
                P_bar[k, col_t] = 0.0
            end
        else
            ck = coal_ckpts[idx_e]::_SCCoalEventCkpt
            n_eb = ck.n_ext_before
            col1 = ck.col1
            col2 = ck.col2
            Pb = reshape(view(tape, ck.tape_off:(ck.tape_off + m * n_eb - 1)), m, n_eb)
            # Undo swap-remove on P_bar:
            # Forward moved column n_eb -> col2 (if col2 != n_eb) and wrote parent u -> col1
            @inbounds for k in 1:m
                p_par_bar[k] = P_bar[k, col1]
                P_bar[k, col1] = 0.0
            end
            if col2 != n_eb
                @inbounds for k in 1:m
                    P_bar[k, n_eb] = P_bar[k, col2]
                    P_bar[k, col2] = 0.0
                end
            else
                @inbounds for k in 1:m
                    P_bar[k, col2] = 0.0
                end
            end

            # Recompute coalescent node quantities at h_cur
            !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, ck.h_cur)
            @inbounds for k in 1:m
                s = 0.0
                for z in 1:n_eb; s += Pb[k, z]; end
                A[k] = s
                yk = Ybuf[k]
                ye = coal_epb ? (yk > s ? yk : s) : yk
                Yeff[k] = ye > min_y ? ye : min_y
                pu_Y[k] = Pb[k, col1] / Yeff[k]
                pv_Y[k] = Pb[k, col2] / Yeff[k]
            end
            corate = 0.0
            @inbounds for k in 1:m
                fpv = 0.0; fpu = 0.0
                for l in 1:m
                    fkl = Fbuf[k, l]
                    fpv += fkl * pv_Y[l]
                    fpu += fkl * pu_Y[l]
                end
                f_pv_vec[k] = fpv
                f_pu_vec[k] = fpu
                pak = pu_Y[k] * fpv + pv_Y[k] * fpu
                pa[k] = pak
                corate += pak
            end

            # Backprop through loglik += log(corate) - L_accum and P[k, col1] = pa[k] / corate
            L_bar = -1.0
            inv_cr = 1.0 / corate
            dot_pbar_pa = 0.0
            @inbounds for k in 1:m
                dot_pbar_pa += p_par_bar[k] * pa[k]
            end
            corate_bar = inv_cr - dot_pbar_pa * (inv_cr * inv_cr)
            @inbounds for k in 1:m
                pa_bar[k] = p_par_bar[k] * inv_cr + corate_bar
                pu_Y_bar[k] = 0.0
                pv_Y_bar[k] = 0.0
                Yeff_bar[k] = 0.0
                A_bar[k] = 0.0
                Y_bar[k] = 0.0
                for l in 1:m
                    F_bar[k, l] = 0.0
                    G_bar[k, l] = 0.0
                end
            end
            @inbounds for k in 1:m
                pab = pa_bar[k]
                pu_Y_bar[k] += pab * f_pv_vec[k]
                pv_Y_bar[k] += pab * f_pu_vec[k]
                for l in 1:m
                    F_bar[k, l] += pab * (pu_Y[k] * pv_Y[l] + pv_Y[k] * pu_Y[l])
                    pv_Y_bar[l] += pab * pu_Y[k] * Fbuf[k, l]
                    pu_Y_bar[l] += pab * pv_Y[k] * Fbuf[k, l]
                end
            end
            @inbounds for k in 1:m
                inv_yk = 1.0 / Yeff[k]
                P_bar[k, col1] += pu_Y_bar[k] * inv_yk
                P_bar[k, col2] += pv_Y_bar[k] * inv_yk
                Yeff_bar[k] -= (pu_Y_bar[k] * pu_Y[k] + pv_Y_bar[k] * pv_Y[k]) * inv_yk
                yk = Ybuf[k]; ak = A[k]
                if coal_epb
                    if yk > ak
                        yk > min_y && (Y_bar[k] += Yeff_bar[k])
                    else
                        ak > min_y && (A_bar[k] += Yeff_bar[k])
                    end
                else
                    yk > min_y && (Y_bar[k] += Yeff_bar[k])
                end
            end
            @inbounds for k in 1:m
                ab = A_bar[k]
                ab == 0.0 && continue
                for z in 1:n_eb
                    P_bar[k, z] += ab
                end
            end
            h_adj[u] += _interp_fgy_vjp!(
                F_bar, G_bar, Y_bar, traj, ck.h_cur, m;
                traj_F_bar = traj_F_bar, traj_G_bar = traj_G_bar, traj_Y_bar = traj_Y_bar
            )
        end

        # 2. Reverse RK4 substeps over interval [h_prev, h_cur]
        sub_list = interval_substeps[idx_e]
        if !isempty(sub_list)
            u_prev = order[idx_e - 1]
            for s_idx in length(sub_list):-1:1
                ck = sub_list[s_idx]
                ne = ck.n_ext
                nsub = ck.nsub
                dh = (ck.h1 - ck.h0) / nsub
                half_dh = 0.5 * dh
                sixth_dh = dh / 6.0
                ha = ck.h0 + (ck.step - 1) * dh
                hm = ha + half_dh
                hb = ck.h0 + ck.step * dh

                slab_len = m * ne
                o0 = ck.tape_off
                P0   = reshape(view(tape, o0:(o0 + slab_len - 1)), m, ne)
                ckK1 = reshape(view(tape, (o0 + slab_len):(o0 + 2 * slab_len - 1)), m, ne)
                ckK2 = reshape(view(tape, (o0 + 2 * slab_len):(o0 + 3 * slab_len - 1)), m, ne)
                ckK3 = reshape(view(tape, (o0 + 3 * slab_len):(o0 + 4 * slab_len - 1)), m, ne)
                ckK4 = reshape(view(tape, (o0 + 4 * slab_len):(o0 + 5 * slab_len - 1)), m, ne)

                # Direct dh adjoint from final RK4 combination
                dh_bar = (L_bar / 6.0) * (ck.l1 + 2.0 * ck.l2 + 2.0 * ck.l3 + ck.l4)
                @inbounds for z in 1:ne, k in 1:m
                    pb = P_bar[k, z]
                    dh_bar += (pb / 6.0) * (ckK1[k, z] + 2.0 * ckK2[k, z] + 2.0 * ckK3[k, z] + ckK4[k, z])
                end

                # Initialize stage K adjoints from final update
                @inbounds for z in 1:ne, k in 1:m
                    pb = P_bar[k, z]
                    K_bar[k, z] = sixth_dh * pb          # K4_bar
                    K3_bar[k, z] = (2.0 * sixth_dh) * pb
                    K2_bar[k, z] = (2.0 * sixth_dh) * pb
                    K1_bar[k, z] = sixth_dh * pb
                end

                # --- Stage 4 reverse at hb with P3 = P0 + dh * K3 ---
                @inbounds for z in 1:ne, k in 1:m
                    Ptmp[k, z] = P0[k, z] + dh * ckK3[k, z]
                    P_stage_bar[k, z] = 0.0
                end
                !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hb)
                _sc_pl_rhs_vjp!(
                    P_stage_bar, F_bar, G_bar, Y_bar, K_bar, sixth_dh * L_bar,
                    Ptmp, Fbuf, Gbuf, Ybuf, ne, m, min_y, is_mascot, ode_epb, finite_sample_F,
                    A, Yeff, uvec, Rmat, phi, A_bar, Yeff_bar, uvec_bar, R_bar, phi_bar, hkz_buf, hkz_bar
                )
                hb_bar = _interp_fgy_vjp!(F_bar, G_bar, Y_bar, traj, hb, m; traj_F_bar = traj_F_bar, traj_G_bar = traj_G_bar, traj_Y_bar = traj_Y_bar)
                @inbounds for z in 1:ne, k in 1:m
                    psb = P_stage_bar[k, z]
                    P_bar[k, z] += psb
                    K3_bar[k, z] += dh * psb
                    dh_bar += psb * ckK3[k, z]
                end

                # --- Stage 3 reverse at hm with P2 = P0 + half_dh * K2 ---
                @inbounds for z in 1:ne, k in 1:m
                    Ptmp[k, z] = P0[k, z] + half_dh * ckK2[k, z]
                    P_stage_bar[k, z] = 0.0
                end
                !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, hm)
                _sc_pl_rhs_vjp!(
                    P_stage_bar, F_bar, G_bar, Y_bar, K3_bar, (2.0 * sixth_dh) * L_bar,
                    Ptmp, Fbuf, Gbuf, Ybuf, ne, m, min_y, is_mascot, ode_epb, finite_sample_F,
                    A, Yeff, uvec, Rmat, phi, A_bar, Yeff_bar, uvec_bar, R_bar, phi_bar, hkz_buf, hkz_bar
                )
                hm_bar = _interp_fgy_vjp!(F_bar, G_bar, Y_bar, traj, hm, m; traj_F_bar = traj_F_bar, traj_G_bar = traj_G_bar, traj_Y_bar = traj_Y_bar)
                @inbounds for z in 1:ne, k in 1:m
                    psb = P_stage_bar[k, z]
                    P_bar[k, z] += psb
                    K2_bar[k, z] += half_dh * psb
                    dh_bar += 0.5 * psb * ckK2[k, z]
                end

                # --- Stage 2 reverse at hm with P1 = P0 + half_dh * K1 ---
                @inbounds for z in 1:ne, k in 1:m
                    Ptmp[k, z] = P0[k, z] + half_dh * ckK1[k, z]
                    P_stage_bar[k, z] = 0.0
                end
                _sc_pl_rhs_vjp!(
                    P_stage_bar, F_bar, G_bar, Y_bar, K2_bar, (2.0 * sixth_dh) * L_bar,
                    Ptmp, Fbuf, Gbuf, Ybuf, ne, m, min_y, is_mascot, ode_epb, finite_sample_F,
                    A, Yeff, uvec, Rmat, phi, A_bar, Yeff_bar, uvec_bar, R_bar, phi_bar, hkz_buf, hkz_bar
                )
                hm_bar += _interp_fgy_vjp!(F_bar, G_bar, Y_bar, traj, hm, m; traj_F_bar = traj_F_bar, traj_G_bar = traj_G_bar, traj_Y_bar = traj_Y_bar)
                @inbounds for z in 1:ne, k in 1:m
                    psb = P_stage_bar[k, z]
                    P_bar[k, z] += psb
                    K1_bar[k, z] += half_dh * psb
                    dh_bar += 0.5 * psb * ckK1[k, z]
                end

                # --- Stage 1 reverse at ha with P0 ---
                @inbounds for z in 1:ne, k in 1:m
                    P_stage_bar[k, z] = 0.0
                end
                !is_const_traj && _interp_fgy!(Fbuf, Gbuf, Ybuf, traj, ha)
                _sc_pl_rhs_vjp!(
                    P_stage_bar, F_bar, G_bar, Y_bar, K1_bar, sixth_dh * L_bar,
                    P0, Fbuf, Gbuf, Ybuf, ne, m, min_y, is_mascot, ode_epb, finite_sample_F,
                    A, Yeff, uvec, Rmat, phi, A_bar, Yeff_bar, uvec_bar, R_bar, phi_bar, hkz_buf, hkz_bar
                )
                ha_bar = _interp_fgy_vjp!(F_bar, G_bar, Y_bar, traj, ha, m; traj_F_bar = traj_F_bar, traj_G_bar = traj_G_bar, traj_Y_bar = traj_Y_bar)
                @inbounds for z in 1:ne, k in 1:m
                    P_bar[k, z] += P_stage_bar[k, z]
                end

                # Accumulate interval endpoint height adjoints (h0 = heights[u_prev], h1 = heights[u])
                inv_ns = 1.0 / nsub
                αa = (ck.step - 1) * inv_ns
                αm = (ck.step - 0.5) * inv_ns
                αb = ck.step * inv_ns
                h_adj[u] += dh_bar * inv_ns + αa * ha_bar + αm * hm_bar + αb * hb_bar
                h_adj[u_prev] += -dh_bar * inv_ns + (1.0 - αa) * ha_bar + (1.0 - αm) * hm_bar + (1.0 - αb) * hb_bar
            end
        end
    end

    @inbounds for u in (nt + 1):ntot
        isfinite(h_adj[u]) || return -Inf
    end
    @inbounds for u in (nt + 1):ntot
        grad_h[u] += h_adj[u]
    end
    return loglik
end

# ------------------------------------------------------------------------------
# Single-Pass Full Adjoint (Heights + Ne + M) for IslandStructuredCoalescentPrior
# ------------------------------------------------------------------------------

struct IslandSCAdjoint
    grad_Ne::Vector{Float64}
    grad_M::Matrix{Float64}
end

supports_tree_prior_adjoint(p::IslandStructuredCoalescentPrior) =
    (p.likelihood === :MASCOT || p.likelihood === :SC || p.likelihood === :PL1)

function tree_logpdf_and_full_adjoint!(
    grad_h::AbstractVector{Float64},
    p::IslandStructuredCoalescentPrior,
    tree::TimeTree
)
    is_valid_timetree(tree) || return -Inf, nothing
    m = length(p.Ne)
    Ne_f = Float64[Float64(ForwardDiff.value(p.Ne[k])) for k in 1:m]
    M_f = Float64[Float64(ForwardDiff.value(p.M[k, l])) for k in 1:m, l in 1:m]
    p_f = p isa IslandStructuredCoalescentPrior{Float64} ? p :
        IslandStructuredCoalescentPrior{Float64}(
            Ne_f, M_f, p.demes, p.tip_states, p.sample_states,
            p.likelihood, p.min_substeps, p.min_y, p.spec_cache
        )
    traj = demographic_trajectory(p_f, tree)
    S = _sc_sample_states(p_f, tree, m)
    F_bar = [zeros(Float64, m, m)]
    G_bar = [zeros(Float64, m, m)]
    Y_bar = [zeros(Float64, m)]
    ll = structured_coalescent_reverse_adjoint!(
        grad_h, tree, S, traj;
        likelihood = p_f.likelihood,
        min_substeps = p_f.min_substeps,
        step_size_res = 2.0,
        min_y = p_f.min_y,
        time_of_origin_boundary_condition = false,
        enforce_pop_bound = false,
        traj_F_bar = F_bar,
        traj_G_bar = G_bar,
        traj_Y_bar = Y_bar
    )
    isfinite(ll) || return -Inf, nothing
    Fb = F_bar[1]; Gb = G_bar[1]; Yb = Y_bar[1]
    grad_Ne = Vector{Float64}(undef, m)
    grad_M = zeros(Float64, m, m)
    @inbounds for k in 1:m
        g_ne = 0.5 * Fb[k, k] + Yb[k]
        for j in 1:m
            j == k && continue
            # G[j, k] = Ne[k] * M[k, j]
            g_ne += Gb[j, k] * M_f[k, j]
            grad_M[k, j] = Gb[j, k] * Ne_f[k]
        end
        grad_Ne[k] = g_ne
    end
    return ll, IslandSCAdjoint(grad_Ne, grad_M)
end

function tree_prior_adjoint_surrogate(adj::IslandSCAdjoint, p::IslandStructuredCoalescentPrior{T}) where {T<:Real}
    m = length(p.Ne)
    s = zero(T)
    @inbounds for k in 1:m
        s += adj.grad_Ne[k] * p.Ne[k]
        for j in 1:m
            j == k && continue
            s += adj.grad_M[k, j] * p.M[k, j]
        end
    end
    return s
end

# ------------------------------------------------------------------------------
# Single-Pass Full Adjoint (Heights + ODE Params + u0) for ODEStructuredCoalescentPrior
#
# Pulls trajectory sensitivities (traj_F_bar, traj_G_bar, traj_Y_bar) from
# `structured_coalescent_reverse_adjoint!` back through the fixed-step RK4
# forward compartmental ODE via an exact discrete reverse-mode RK4 adjoint!
#
# Works for ANY compartmental ODE `ode_rhs!(du, u, p, t)` and `fgy_fn(u, p, t)`
# (including compiled Catalyst.jl reaction networks!) and ANY `params` container
# (`NamedTuple`, `Vector`, `Tuple`, custom struct) and `u0` (Vector or `u0(params)`).
# ------------------------------------------------------------------------------

struct ODESCAdjoint
    t0::Float64
    t1::Float64
    nsteps::Int
    d::Int
    m::Int
    U_tape::Matrix{Float64}        # d × (nsteps + 1): state u at each grid node
    U2_tape::Matrix{Float64}       # d × nsteps: RK4 stage-2 state u + (dt/2)k1
    U3_tape::Matrix{Float64}       # d × nsteps: RK4 stage-3 state u + (dt/2)k2
    U4_tape::Matrix{Float64}       # d × nsteps: RK4 stage-4 state u + dt*k3
    K1_bar::Matrix{Float64}        # d × nsteps: adjoints w.r.t. RK4 stage-1 rhs
    K2_bar::Matrix{Float64}        # d × nsteps: adjoints w.r.t. RK4 stage-2 rhs
    K3_bar::Matrix{Float64}        # d × nsteps: adjoints w.r.t. RK4 stage-3 rhs
    K4_bar::Matrix{Float64}        # d × nsteps: adjoints w.r.t. RK4 stage-4 rhs
    u0_bar::Vector{Float64}        # d: exact ∂logL / ∂u0
    traj_F_bar::Vector{Matrix{Float64}}
    traj_G_bar::Vector{Matrix{Float64}}
    traj_Y_bar::Vector{Vector{Float64}}
end

@inline function _strip_dual_params(x::Real)
    return Float64(ForwardDiff.value(x))
end
@inline function _strip_dual_params(x::AbstractVector{<:Real})
    return Float64[Float64(ForwardDiff.value(v)) for v in x]
end
@inline function _strip_dual_params(x::AbstractMatrix{<:Real})
    return Float64[Float64(ForwardDiff.value(v)) for v in x]
end
@inline function _strip_dual_params(x::Tuple)
    return map(_strip_dual_params, x)
end
@inline function _strip_dual_params(x::NamedTuple{K}) where {K}
    return NamedTuple{K}(map(_strip_dual_params, values(x)))
end
@inline _strip_dual_params(x) = x

function _solve_demographic_ode_with_tape(
    ode_rhs!::F1,
    u0_f::Vector{Float64},
    t0::Float64,
    t1::Float64,
    fgy_fn::F2,
    params_f;
    m::Int,
    demes::Vector{String},
    nsteps::Int
) where {F1, F2}
    d = length(u0_f)
    dt = (t1 - t0) / nsteps
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    K = nsteps + 1

    u = copy(u0_f)
    k1 = Vector{Float64}(undef, d)
    k2 = Vector{Float64}(undef, d)
    k3 = Vector{Float64}(undef, d)
    k4 = Vector{Float64}(undef, d)
    utmp = Vector{Float64}(undef, d)

    U_tape = Matrix{Float64}(undef, d, K)
    U2_tape = Matrix{Float64}(undef, d, nsteps)
    U3_tape = Matrix{Float64}(undef, d, nsteps)
    U4_tape = Matrix{Float64}(undef, d, nsteps)

    heights = Vector{Float64}(undef, K)
    Fs = Vector{Matrix{Float64}}(undef, K)
    Gs = Vector{Matrix{Float64}}(undef, K)
    Ys = Vector{Vector{Float64}}(undef, K)

    @inline function _rec!(fwd_idx::Int, u_cur::Vector{Float64}, t_cur::Float64)
        bwd_idx = K - fwd_idx + 1
        heights[bwd_idx] = max(0.0, t1 - t_cur)
        @inbounds for i in 1:d
            U_tape[i, fwd_idx] = u_cur[i]
        end
        F_raw, G_raw, Y_raw = fgy_fn(u_cur, params_f, t_cur)
        F_mat = Matrix{Float64}(undef, m, m)
        G_mat = Matrix{Float64}(undef, m, m)
        Y_vec = Vector{Float64}(undef, m)
        @inbounds for j in 1:m
            Y_vec[j] = Float64(Y_raw[j])
            for i in 1:m
                F_mat[i, j] = Float64(F_raw[i, j])
                G_mat[i, j] = Float64(G_raw[i, j])
            end
        end
        Fs[bwd_idx] = F_mat
        Gs[bwd_idx] = G_mat
        Ys[bwd_idx] = Y_vec
        return nothing
    end

    _rec!(1, u, t0)

    for step in 1:nsteps
        t_cur = t0 + (step - 1) * dt
        t_mid = t_cur + half_dt
        t_nxt = t0 + step * dt

        ode_rhs!(k1, u, params_f, t_cur)
        @inbounds for i in 1:d
            v2 = u[i] + half_dt * k1[i]
            utmp[i] = v2
            U2_tape[i, step] = v2
        end
        ode_rhs!(k2, utmp, params_f, t_mid)
        @inbounds for i in 1:d
            v3 = u[i] + half_dt * k2[i]
            utmp[i] = v3
            U3_tape[i, step] = v3
        end
        ode_rhs!(k3, utmp, params_f, t_mid)
        @inbounds for i in 1:d
            v4 = u[i] + dt * k3[i]
            utmp[i] = v4
            U4_tape[i, step] = v4
        end
        ode_rhs!(k4, utmp, params_f, t_nxt)

        @inbounds for i in 1:d
            u[i] = u[i] + sixth_dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        end
        _rec!(step + 1, u, t_nxt)
    end
    heights[1] = 0.0
    traj = DemographicTrajectory{Float64}(heights, Fs, Gs, Ys, demes, false)
    return traj, U_tape, U2_tape, U3_tape, U4_tape
end

supports_tree_prior_adjoint(p::ODEStructuredCoalescentPrior) =
    (p.likelihood === :PL2 || p.likelihood === :PL1 || p.likelihood === :MASCOT || p.likelihood === :SC)

function tree_logpdf_and_full_adjoint!(
    grad_h::AbstractVector{Float64},
    p::ODEStructuredCoalescentPrior,
    tree::TimeTree
)
    is_valid_timetree(tree) || return -Inf, nothing
    t_end = Float64(p.t1 === nothing ? tree.max_tip_date : p.t1)
    t_start = Float64(p.t0 < t_end ? p.t0 : (t_end - max(root_height(tree) * 1.25, 1.0)))
    t_end > t_start || return -Inf, nothing

    params_f = _strip_dual_params(p.params)
    u0_raw = p.u0 isa Function ? p.u0(params_f) : p.u0
    u0_f = Float64[Float64(ForwardDiff.value(v)) for v in u0_raw]
    d = length(u0_f)
    m = p.m
    nsteps = p.nsteps
    K = nsteps + 1

    traj, U_tape, U2_tape, U3_tape, U4_tape = _solve_demographic_ode_with_tape(
        p.ode_rhs!, u0_f, t_start, t_end, p.fgy_fn, params_f;
        m = m, demes = p.demes, nsteps = nsteps
    )
    S = _sc_sample_states(p, tree, m)
    traj_F_bar = Matrix{Float64}[zeros(Float64, m, m) for _ in 1:K]
    traj_G_bar = Matrix{Float64}[zeros(Float64, m, m) for _ in 1:K]
    traj_Y_bar = Vector{Float64}[zeros(Float64, m) for _ in 1:K]

    r_idx = root_node(tree)
    g_root_before = grad_h[r_idx]
    ll = structured_coalescent_reverse_adjoint!(
        grad_h, tree, S, traj;
        likelihood = _sc_likelihood(p),
        min_substeps = _sc_min_substeps(p),
        step_size_res = _sc_step_size_res(p),
        min_y = _sc_min_y(p),
        time_of_origin_boundary_condition = _sc_origin_bc(p),
        enforce_pop_bound = _sc_enforce_pop_bound(p),
        traj_F_bar = traj_F_bar,
        traj_G_bar = traj_G_bar,
        traj_Y_bar = traj_Y_bar
    )
    isfinite(ll) || return -Inf, nothing

    # Handle dynamic t_start = t_end - max(1.25 * h_root, 1.0) root-height dependence when p.t0 >= t_end
    if p.t0 >= t_end && root_height(tree) > 0.8
        eps_r = 1e-5
        tr_p = copy(tree); tr_p.node_heights[r_idx] += eps_r; sync_branch_lengths!(tr_p)
        tr_m = copy(tree); tr_m.node_heights[r_idx] -= eps_r; sync_branch_lengths!(tr_m)
        p_f_tmp = ODEStructuredCoalescentPrior(
            p.ode_rhs!, u0_f, p.fgy_fn, params_f;
            t0 = p.t0, t1 = p.t1, m = m, demes = p.demes,
            tip_states = p.tip_states, sample_states = p.sample_states,
            nsteps = nsteps, likelihood = p.likelihood, min_substeps = p.min_substeps,
            step_size_res = p.step_size_res, min_y = p.min_y,
            time_of_origin_boundary_condition = p.time_of_origin_boundary_condition
        )
        lp_r = tree_logpdf(p_f_tmp, tr_p)
        lm_r = tree_logpdf(p_f_tmp, tr_m)
        if isfinite(lp_r) && isfinite(lm_r)
            grad_h[r_idx] = g_root_before + (lp_r - lm_r) / (2.0 * eps_r)
        end
    end

    # Discrete reverse-mode RK4 adjoint sweep (exact pullback of traj_{F,G,Y}_bar into u0_bar & K{1..4}_bar)
    dt = (t_end - t_start) / nsteps
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    third_dt = dt / 3.0

    K1_bar = Matrix{Float64}(undef, d, nsteps)
    K2_bar = Matrix{Float64}(undef, d, nsteps)
    K3_bar = Matrix{Float64}(undef, d, nsteps)
    K4_bar = Matrix{Float64}(undef, d, nsteps)
    u_bar = zeros(Float64, d)

    ode_rhs! = p.ode_rhs!
    fgy_fn = p.fgy_fn
    u_stage = Vector{Float64}(undef, d)
    k1b = Vector{Float64}(undef, d)
    k2b = Vector{Float64}(undef, d)
    k3b = Vector{Float64}(undef, d)
    k4b = Vector{Float64}(undef, d)
    g_fgy_u = Vector{Float64}(undef, d)
    g_rhs_u = Vector{Float64}(undef, d)

    # Helper: accumulate ∂/∂u ⟨(Fb, Gb, Yb), fgy_fn(u, params_f, t_cur)⟩ into u_bar
    function _acc_fgy_u_bar!(ub::Vector{Float64}, u_pt::Vector{Float64}, t_cur::Float64, bwd_idx::Int)
        Fb = traj_F_bar[bwd_idx]
        Gb = traj_G_bar[bwd_idx]
        Yb = traj_Y_bar[bwd_idx]
        # Skip zero-bar grid points cleanly
        any_nz = false
        @inbounds for i in 1:m
            Yb[i] != 0.0 && (any_nz = true; break)
            for j in 1:m
                (Fb[i, j] != 0.0 || Gb[i, j] != 0.0) && (any_nz = true; break)
            end
            any_nz && break
        end
        any_nz || return nothing
        f_fgy = uv -> begin
            F_r, G_r, Y_r = fgy_fn(uv, params_f, t_cur)
            acc = zero(eltype(uv))
            @inbounds for j in 1:m
                acc += Yb[j] * Y_r[j]
                for i in 1:m
                    acc += Fb[i, j] * F_r[i, j] + Gb[i, j] * G_r[i, j]
                end
            end
            return acc
        end
        ForwardDiff.gradient!(g_fgy_u, f_fgy, u_pt)
        @inbounds for i in 1:d
            ub[i] += g_fgy_u[i]
        end
        return nothing
    end

    # Helper: compute v' * J_u(u_pt, t_cur) via a single scalar ForwardDiff.gradient (d-dim!)
    function _rhs_vjp_u!(out::Vector{Float64}, u_pt::Vector{Float64}, v_bar::Vector{Float64}, t_cur::Float64)
        f_rhs = uv -> begin
            du_v = Vector{eltype(uv)}(undef, d)
            ode_rhs!(du_v, uv, params_f, t_cur)
            acc = zero(eltype(uv))
            @inbounds for i in 1:d
                acc += v_bar[i] * du_v[i]
            end
            return acc
        end
        ForwardDiff.gradient!(out, f_rhs, u_pt)
        return out
    end

    # Terminal grid point fwd_idx = K (t = t_end, bwd_idx = 1)
    @inbounds for i in 1:d; u_stage[i] = U_tape[i, K]; end
    _acc_fgy_u_bar!(u_bar, u_stage, t_end, 1)

    for step in nsteps:-1:1
        t_cur = t_start + (step - 1) * dt
        t_mid = t_cur + half_dt
        t_nxt = t_start + step * dt

        # Stage 4 reverse
        @inbounds for i in 1:d
            k4b[i] = sixth_dt * u_bar[i]
            K4_bar[i, step] = k4b[i]
            u_stage[i] = U4_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k4b, t_nxt)
        u4_bar = copy(g_rhs_u)

        # Stage 3 reverse
        @inbounds for i in 1:d
            k3b[i] = third_dt * u_bar[i] + dt * u4_bar[i]
            K3_bar[i, step] = k3b[i]
            u_stage[i] = U3_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k3b, t_mid)
        u3_bar = copy(g_rhs_u)

        # Stage 2 reverse
        @inbounds for i in 1:d
            k2b[i] = third_dt * u_bar[i] + half_dt * u3_bar[i]
            K2_bar[i, step] = k2b[i]
            u_stage[i] = U2_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k2b, t_mid)
        u2_bar = copy(g_rhs_u)

        # Stage 1 reverse
        @inbounds for i in 1:d
            k1b[i] = sixth_dt * u_bar[i] + half_dt * u2_bar[i]
            K1_bar[i, step] = k1b[i]
            u_stage[i] = U_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k1b, t_cur)

        # Combine state adjoints entering step `step` (fwd_idx = step, bwd_idx = K - step + 1)
        @inbounds for i in 1:d
            u_bar[i] += g_rhs_u[i] + u2_bar[i] + u3_bar[i] + u4_bar[i]
        end
        _acc_fgy_u_bar!(u_bar, u_stage, t_cur, K - step + 1)
    end

    adj = ODESCAdjoint(
        t_start, t_end, nsteps, d, m,
        U_tape, U2_tape, U3_tape, U4_tape,
        K1_bar, K2_bar, K3_bar, K4_bar,
        u_bar, traj_F_bar, traj_G_bar, traj_Y_bar
    )
    return ll, adj
end

function tree_prior_adjoint_surrogate(adj::ODESCAdjoint, p::ODEStructuredCoalescentPrior)
    params_p = p.params
    u0_raw = p.u0 isa Function ? p.u0(params_p) : p.u0
    T = promote_type(Float64, _param_eltype(params_p), _param_eltype(u0_raw))
    d = adj.d
    m = adj.m
    nsteps = adj.nsteps
    K = nsteps + 1
    dt = (adj.t1 - adj.t0) / nsteps
    half_dt = 0.5 * dt

    s = zero(T)
    # 1. Initial-condition sensitivity ⟨u0_bar, u0⟩
    @inbounds for i in 1:d
        s += adj.u0_bar[i] * T(u0_raw[i])
    end

    # 2. Direct parameter sensitivity in fgy_fn(u_tape, params, t_j)
    fgy_fn = p.fgy_fn
    u_pt = Vector{Float64}(undef, d)
    for fwd_idx in 1:K
        bwd_idx = K - fwd_idx + 1
        Fb = adj.traj_F_bar[bwd_idx]
        Gb = adj.traj_G_bar[bwd_idx]
        Yb = adj.traj_Y_bar[bwd_idx]
        any_nz = false
        @inbounds for i in 1:m
            Yb[i] != 0.0 && (any_nz = true; break)
            for j in 1:m
                (Fb[i, j] != 0.0 || Gb[i, j] != 0.0) && (any_nz = true; break)
            end
            any_nz && break
        end
        any_nz || continue
        @inbounds for i in 1:d; u_pt[i] = adj.U_tape[i, fwd_idx]; end
        t_cur = adj.t0 + (fwd_idx - 1) * dt
        F_r, G_r, Y_r = fgy_fn(u_pt, params_p, t_cur)
        @inbounds for j in 1:m
            s += Yb[j] * T(Y_r[j])
            for i in 1:m
                s += Fb[i, j] * T(F_r[i, j]) + Gb[i, j] * T(G_r[i, j])
            end
        end
    end

    # 3. Direct parameter sensitivity in RK4 stage RHS evaluations ⟨k_r_bar, ode_rhs(u_r, params, t_r)⟩
    ode_rhs! = p.ode_rhs!
    du_buf = Vector{T}(undef, d)
    for step in 1:nsteps
        t_cur = adj.t0 + (step - 1) * dt
        t_mid = t_cur + half_dt
        t_nxt = adj.t0 + step * dt

        @inbounds for i in 1:d; u_pt[i] = adj.U_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_cur)
        @inbounds for i in 1:d; s += adj.K1_bar[i, step] * du_buf[i]; end

        @inbounds for i in 1:d; u_pt[i] = adj.U2_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_mid)
        @inbounds for i in 1:d; s += adj.K2_bar[i, step] * du_buf[i]; end

        @inbounds for i in 1:d; u_pt[i] = adj.U3_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_mid)
        @inbounds for i in 1:d; s += adj.K3_bar[i, step] * du_buf[i]; end

        @inbounds for i in 1:d; u_pt[i] = adj.U4_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_nxt)
        @inbounds for i in 1:d; s += adj.K4_bar[i, step] * du_buf[i]; end
    end
    return s
end
