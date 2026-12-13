# ==============================================================================
# src/models/substitution/reversible.jl
# AbstractSubstitutionModel interface and numerically stable ReversibleCTMC
# eigendecomposition cache via symmetric similarity transform Π^{1/2} Q Π^{-1/2}.
# ==============================================================================

"""
    AbstractSubstitutionModel

Abstract supertype for continuous-time Markov chain (CTMC) molecular
substitution models over an [`AbstractAlphabet`](@ref).

Required interface for subtypes:
- `alphabet(m) -> AbstractAlphabet`
- `frequencies(m) -> Vector{Float64}`
- `rate_matrix(m) -> Matrix{Float64}`
- `transition_matrix!(P, m, t) -> P`
- `transition_and_derivative!(P, dP, m, t) -> (P, dP)`
"""
abstract type AbstractSubstitutionModel end

nstates(m::AbstractSubstitutionModel) = nstates(alphabet(m))

function transition_matrix(m::AbstractSubstitutionModel, t::Real)
    ns = nstates(m)
    P = Matrix{Float64}(undef, ns, ns)
    return transition_matrix!(P, m, t)
end

function transition_derivative!(dP::AbstractMatrix{Float64}, m::AbstractSubstitutionModel, t::Real)
    ns = nstates(m)
    P = Matrix{Float64}(undef, ns, ns)
    transition_and_derivative!(P, dP, m, t)
    return dP
end

function transition_derivative(m::AbstractSubstitutionModel, t::Real)
    ns = nstates(m)
    dP = Matrix{Float64}(undef, ns, ns)
    return transition_derivative!(dP, m, t)
end

"""
    ReversibleEigenCache

Precomputed symmetric eigendecomposition for any time-reversible CTMC rate
matrix `Q` satisfying detailed balance `π[i] * Q[i,j] == π[j] * Q[j,i]`,
normalized so `-sum(π[i] * Q[i,i]) == 1.0`.

Uses the similarity transformation `A = Π^{1/2} Q Π^{-1/2} = V Λ Vᵀ`,
guaranteeing real eigenvalues `λ <= 0` and orthogonal eigenvectors `V`,
yielding `Q = U Λ Uinv` with `U = Π^{-1/2} V` and `Uinv = Vᵀ Π^{1/2}`.
"""
struct ReversibleEigenCache
    ns::Int
    pi::Vector{Float64}
    Q::Matrix{Float64}
    lambda::Vector{Float64}
    U::Matrix{Float64}
    Uinv::Matrix{Float64}
end

"""
    build_reversible_cache(S::AbstractMatrix{<:Real}, pi_in::AbstractVector{<:Real};
                           normalize::Bool = true) -> ReversibleEigenCache

Construct a normalized [`ReversibleEigenCache`](@ref) from a symmetric
exchangeability matrix `S` (`S[i,j] == S[j,i] >= 0` for `i != j`) and
stationary frequencies `pi_in` (`> 0`, normalized to sum to 1).
"""
function build_reversible_cache(S::AbstractMatrix{<:Real}, pi_in::AbstractVector{<:Real}; normalize::Bool = true)
    ns = length(pi_in)
    size(S) == (ns, ns) || error("Exchangeability matrix size $(size(S)) != ($ns, $ns)")
    pi = Float64.(pi_in)
    all(>(0.0), pi) || error("Equilibrium frequencies must be strictly positive")
    pi ./= sum(pi)

    Q = zeros(Float64, ns, ns)
    @inbounds for i in 1:ns
        row_s = 0.0
        for j in 1:ns
            if i != j
                val = Float64(S[i, j]) * pi[j]
                Q[i, j] = val
                row_s += val
            end
        end
        Q[i, i] = -row_s
    end

    mu = 0.0
    @inbounds for i in 1:ns
        mu -= pi[i] * Q[i, i]
    end
    if normalize && mu > 0.0
        Q ./= mu
    end

    sqrt_pi = sqrt.(pi)
    inv_sqrt_pi = 1.0 ./ sqrt_pi

    A = Matrix{Float64}(undef, ns, ns)
    @inbounds for j in 1:ns, i in 1:ns
        A[i, j] = sqrt_pi[i] * Q[i, j] * inv_sqrt_pi[j]
    end
    F = eigen(Symmetric(A))
    lambda = Float64.(F.values)
    # Clamp numerical noise around zero for the stationary eigenvalue
    @inbounds for k in 1:ns
        if lambda[k] > 0.0 && lambda[k] < 1e-12
            lambda[k] = 0.0
        end
    end
    V = F.vectors
    U = Matrix{Float64}(undef, ns, ns)
    Uinv = Matrix{Float64}(undef, ns, ns)
    @inbounds for j in 1:ns, i in 1:ns
        U[i, j] = inv_sqrt_pi[i] * V[i, j]
        Uinv[i, j] = V[j, i] * sqrt_pi[j]
    end

    return ReversibleEigenCache(ns, pi, Q, lambda, U, Uinv)
end

function transition_matrix!(P::AbstractMatrix{Float64}, c::ReversibleEigenCache, t::Real)
    ns = c.ns
    tf = Float64(t)
    if tf <= 0.0
        fill!(P, 0.0)
        @inbounds for i in 1:ns
            P[i, i] = 1.0
        end
        return P
    end
    U = c.U
    Uinv = c.Uinv
    lam = c.lambda

    if ns == 4
        # Unrolled stack-friendly path for 4-state DNA
        e1 = exp(lam[1] * tf)
        e2 = exp(lam[2] * tf)
        e3 = exp(lam[3] * tf)
        e4 = exp(lam[4] * tf)
        @inbounds for j in 1:4, i in 1:4
            val = U[i, 1] * e1 * Uinv[1, j] +
                  U[i, 2] * e2 * Uinv[2, j] +
                  U[i, 3] * e3 * Uinv[3, j] +
                  U[i, 4] * e4 * Uinv[4, j]
            P[i, j] = val > 0.0 ? val : 0.0
        end
        return P
    end

    # General S-state path (20 AA / 61 Codon): compute P = (U * diag(exp(λ t))) * Uinv
    # Hoist exp(lam[1] * tf) outside j loop; zero-alloc fallback when no scratch W is passed.
    @inbounds begin
        e1_val = exp(lam[1] * tf)
        for j in 1:ns
            e1 = e1_val * Uinv[1, j]
            @simd for i in 1:ns
                P[i, j] = U[i, 1] * e1
            end
        end
        for k in 2:ns
            ek = exp(lam[k] * tf)
            for j in 1:ns
                ukj = ek * Uinv[k, j]
                @simd for i in 1:ns
                    P[i, j] = muladd(U[i, k], ukj, P[i, j])
                end
            end
        end
        for idx in eachindex(P)
            if P[idx] < 0.0
                P[idx] = 0.0
            end
        end
    end
    return P
end

"""BLAS-accelerated `transition_matrix!` using preallocated `ns × ns` scratch `W`."""
function transition_matrix!(
    P::AbstractMatrix{Float64},
    W::Matrix{Float64},
    c::ReversibleEigenCache,
    t::Real
)
    ns = c.ns
    ns == 4 && return transition_matrix!(P, c, t)
    tf = Float64(t)
    if tf <= 0.0
        fill!(P, 0.0)
        @inbounds for i in 1:ns
            P[i, i] = 1.0
        end
        return P
    end
    U = c.U
    Uinv = c.Uinv
    lam = c.lambda
    @inbounds for k in 1:ns
        ek = exp(lam[k] * tf)
        @simd for i in 1:ns
            W[i, k] = U[i, k] * ek
        end
    end
    mul!(P, W, Uinv)
    @inbounds for idx in eachindex(P)
        if P[idx] < 0.0
            P[idx] = 0.0
        end
    end
    return P
end

function transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, c::ReversibleEigenCache, t::Real)
    ns = c.ns
    tf = Float64(t)
    U = c.U
    Uinv = c.Uinv
    lam = c.lambda

    if tf <= 0.0
        fill!(P, 0.0)
        @inbounds for i in 1:ns
            P[i, i] = 1.0
        end
        copyto!(dP, c.Q)
        return P, dP
    end

    if ns == 4
        @inbounds begin
            l1 = lam[1]; l2 = lam[2]; l3 = lam[3]; l4 = lam[4]
            e1 = exp(l1 * tf); e2 = exp(l2 * tf); e3 = exp(l3 * tf); e4 = exp(l4 * tf)
            de1 = l1 * e1; de2 = l2 * e2; de3 = l3 * e3; de4 = l4 * e4
            for j in 1:4
                v1 = Uinv[1, j]; v2 = Uinv[2, j]; v3 = Uinv[3, j]; v4 = Uinv[4, j]
                ev1 = e1 * v1; ev2 = e2 * v2; ev3 = e3 * v3; ev4 = e4 * v4
                dv1 = de1 * v1; dv2 = de2 * v2; dv3 = de3 * v3; dv4 = de4 * v4
                for i in 1:4
                    u1 = U[i, 1]; u2 = U[i, 2]; u3 = U[i, 3]; u4 = U[i, 4]
                    pv = muladd(u1, ev1, muladd(u2, ev2, muladd(u3, ev3, u4 * ev4)))
                    P[i, j] = pv > 0.0 ? pv : 0.0
                    dP[i, j] = muladd(u1, dv1, muladd(u2, dv2, muladd(u3, dv3, u4 * dv4)))
                end
            end
        end
        return P, dP
    end

    @inbounds begin
        l1 = lam[1]
        e1_val = exp(l1 * tf)
        de1_val = l1 * e1_val
        for j in 1:ns
            v1 = Uinv[1, j]
            ev1 = e1_val * v1
            dv1 = de1_val * v1
            @simd for i in 1:ns
                u1 = U[i, 1]
                P[i, j] = u1 * ev1
                dP[i, j] = u1 * dv1
            end
        end
        for k in 2:ns
            lk = lam[k]
            ek = exp(lk * tf)
            dek = lk * ek
            for j in 1:ns
                vkj = Uinv[k, j]
                ukj = ek * vkj
                dukj = dek * vkj
                @simd for i in 1:ns
                    uik = U[i, k]
                    P[i, j] = muladd(uik, ukj, P[i, j])
                    dP[i, j] = muladd(uik, dukj, dP[i, j])
                end
            end
        end
        for idx in eachindex(P)
            if P[idx] < 0.0
                P[idx] = 0.0
            end
        end
    end
    return P, dP
end

"""BLAS-accelerated `transition_and_derivative!` using preallocated `ns × ns` scratch `W`."""
function transition_and_derivative!(
    P::AbstractMatrix{Float64},
    dP::AbstractMatrix{Float64},
    W::Matrix{Float64},
    c::ReversibleEigenCache,
    t::Real
)
    ns = c.ns
    ns == 4 && return transition_and_derivative!(P, dP, c, t)
    tf = Float64(t)
    if tf <= 0.0
        fill!(P, 0.0)
        @inbounds for i in 1:ns
            P[i, i] = 1.0
        end
        copyto!(dP, c.Q)
        return P, dP
    end
    U = c.U
    Uinv = c.Uinv
    lam = c.lambda
    @inbounds for k in 1:ns
        ek = exp(lam[k] * tf)
        @simd for i in 1:ns
            W[i, k] = U[i, k] * ek
        end
    end
    mul!(P, W, Uinv)
    @inbounds for k in 1:ns
        lk = lam[k]
        @simd for i in 1:ns
            W[i, k] *= lk
        end
    end
    mul!(dP, W, Uinv)
    @inbounds for idx in eachindex(P)
        if P[idx] < 0.0
            P[idx] = 0.0
        end
    end
    return P, dP
end

"""
    eigen_cache(m::AbstractSubstitutionModel) -> ReversibleEigenCache

Return the [`ReversibleEigenCache`](@ref) for any reversible substitution model.
Models backed by a `ReversibleEigenCache` return it in \$O(1)\$; closed-form models
(`JC69`, `K80`, `F81`, `HKY85`, `TN93`, `PoissonAA`) construct one from `rate_matrix(m)`
and `frequencies(m)` for exact Daleckii-Krein Frechet matrix-exponential derivatives.
"""
function eigen_cache(m::AbstractSubstitutionModel)
    if hasfield(typeof(m), :cache)
        return getfield(m, :cache)::ReversibleEigenCache
    end
    Q = rate_matrix(m)
    pi = frequencies(m)
    ns = length(pi)
    S = zeros(Float64, ns, ns)
    @inbounds for i in 1:ns, j in 1:ns
        if i != j
            S[i, j] = Q[i, j] / pi[j]
        end
    end
    return build_reversible_cache(S, pi; normalize=false)
end

"""
    accumulate_frechet_adjoint!(M_acc, H, cache, t, tmp1, tmp2, exp_buf)

Accumulate `(Uᵀ * H * Uinvᵀ) ⊙ E(t)` into `M_acc` using the exact Daleckii-Krein
divided-difference matrix `E[a, b](t) = (exp(λ_a t) - exp(λ_b t)) / (λ_a - λ_b)`
(with exact limit `t * exp(λ_a t)` when `|λ_a - λ_b| < 1e-10`).

After summing across all branches and rate categories, the exact reverse-mode
adjoint with respect to the rate matrix `Q` is `∂logL/∂Q = Uinvᵀ * M_acc * Uᵀ`.
"""
function accumulate_frechet_adjoint!(
    M_acc::AbstractMatrix{Float64},
    H::AbstractMatrix{Float64},
    cache::ReversibleEigenCache,
    t::Float64,
    tmp1::AbstractMatrix{Float64},
    tmp2::AbstractMatrix{Float64},
    exp_buf::AbstractVector{Float64}
)
    t <= 0.0 && return M_acc
    ns = cache.ns
    lam = cache.lambda
    if ns == 4
        U = cache.U
        Uinv = cache.Uinv
        @inbounds begin
            e1 = exp(lam[1] * t); e2 = exp(lam[2] * t)
            e3 = exp(lam[3] * t); e4 = exp(lam[4] * t)
            exp_buf[1] = e1; exp_buf[2] = e2; exp_buf[3] = e3; exp_buf[4] = e4
            # tmp1 = Uᵀ * H (4x4, zero BLAS call overhead)
            for j in 1:4
                h1 = H[1, j]; h2 = H[2, j]; h3 = H[3, j]; h4 = H[4, j]
                for a in 1:4
                    tmp1[a, j] = muladd(U[1, a], h1, muladd(U[2, a], h2, muladd(U[3, a], h3, U[4, a] * h4)))
                end
            end
            # M_acc[a, b] += (tmp1 * Uinvᵀ)[a, b] * E[a, b](t)
            for b in 1:4
                lb = lam[b]
                eb = exp_buf[b]
                v1 = Uinv[b, 1]; v2 = Uinv[b, 2]; v3 = Uinv[b, 3]; v4 = Uinv[b, 4]
                for a in 1:4
                    t2ab = muladd(tmp1[a, 1], v1, muladd(tmp1[a, 2], v2, muladd(tmp1[a, 3], v3, tmp1[a, 4] * v4)))
                    la = lam[a]
                    ea = exp_buf[a]
                    diff = la - lb
                    eab = abs(diff) < 1e-9 ? (t * 0.5 * (ea + eb)) : ((ea - eb) / diff)
                    M_acc[a, b] += t2ab * eab
                end
            end
        end
        return M_acc
    end
    @inbounds for a in 1:ns
        exp_buf[a] = exp(lam[a] * t)
    end
    # tmp1 = Uᵀ * H, tmp2 = tmp1 * Uinvᵀ
    mul!(tmp1, transpose(cache.U), H)
    mul!(tmp2, tmp1, transpose(cache.Uinv))

    @inbounds for b in 1:ns
        lb = lam[b]
        eb = exp_buf[b]
        for a in 1:ns
            la = lam[a]
            ea = exp_buf[a]
            diff = la - lb
            eab = abs(diff) < 1e-9 ? (t * 0.5 * (ea + eb)) : ((ea - eb) / diff)
            M_acc[a, b] += tmp2[a, b] * eab
        end
    end
    return M_acc
end

"""Finish reverse-mode Frechet adjoint: `G_Q = Uinvᵀ * M_acc * Uᵀ`."""
function finalize_frechet_adjoint!(
    G_Q::AbstractMatrix{Float64},
    M_acc::AbstractMatrix{Float64},
    cache::ReversibleEigenCache,
    tmp::AbstractMatrix{Float64}
)
    mul!(tmp, transpose(cache.Uinv), M_acc)
    mul!(G_Q, tmp, transpose(cache.U))
    return G_Q
end
