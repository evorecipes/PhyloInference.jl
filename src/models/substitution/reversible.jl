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

    if ns <= 4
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
    # Column-major j-outermost keeps P[:, j] hot in L1/registers with zero allocations and full thread safety!
    @inbounds begin
        for j in 1:ns
            e1 = exp(lam[1] * tf) * Uinv[1, j]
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

    fill!(P, 0.0)
    fill!(dP, 0.0)
    @inbounds for k in 1:ns
        lk = lam[k]
        ek = exp(lk * tf)
        dek = lk * ek
        for j in 1:ns
            ukj = ek * Uinv[k, j]
            dukj = dek * Uinv[k, j]
            @simd for i in 1:ns
                uik = U[i, k]
                P[i, j] += uik * ukj
                dP[i, j] += uik * dukj
            end
        end
    end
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
