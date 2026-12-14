# ==============================================================================
# src/models/substitution/revbayes_models.jl
# RevBayes-parity substitution models:
# - Mk(k): symmetric k-state Jukes-Cantor morphology/discrete CTMC (closed-form P, dP)
# - FreeBinary(rates; rescaled=true): asymmetric 2-state CTMC (closed-form P, dP)
# - OrderedRateMatrix(k; lambda, mu, allow_zero_state, rescaled): stepping-stone CTMC
# - FreeK(rates; alphabet, rescaled): arbitrary non-reversible k-state CTMC
# - UNREST(rates; rescaled): 12-parameter non-reversible 4-state DNA CTMC
# ==============================================================================

"""
    Mk(k::Int; alphabet = nothing) <: AbstractSubstitutionModel

Symmetric `k`-state Jukes-Cantor (`Mk`, Lewis 2001) substitution model for
morphological or discrete characters with uniform stationary distribution
`π_i = 1/k` and unit expected substitution rate (`Q_{ij} = 1/(k-1)` for `i ≠ j`).
"""
struct Mk <: AbstractSubstitutionModel
    k::Int
    alpha::DiscreteTraitAlphabet
    pi::Vector{Float64}
    function Mk(k::Int; alphabet::Union{Nothing, DiscreteTraitAlphabet} = nothing)
        k >= 2 || error("Mk requires k >= 2 states, got $k")
        a = alphabet === nothing ? DiscreteTraitAlphabet([string(i) for i in 0:(k - 1)]) : alphabet
        nstates(a) == k || error("Mk alphabet has $(nstates(a)) states, expected $k")
        return new(k, a, fill(1.0 / k, k))
    end
end

alphabet(m::Mk) = m.alpha
frequencies(m::Mk) = m.pi

function rate_matrix(m::Mk)
    k = m.k
    r = 1.0 / (k - 1)
    Q = fill(r, k, k)
    @inbounds for i in 1:k
        Q[i, i] = -1.0
    end
    return Q
end

function transition_matrix!(P::AbstractMatrix, m::Mk, t::Real)
    k = m.k
    invk = 1.0 / k
    e = exp(-(k / (k - 1)) * t)
    p_same = invk + (1.0 - invk) * e
    p_diff = invk * (1.0 - e)
    @inbounds for j in 1:k, i in 1:k
        P[i, j] = (i == j) ? p_same : p_diff
    end
    return P
end

function transition_derivative!(dP::AbstractMatrix, m::Mk, t::Real)
    k = m.k
    e = exp(-(k / (k - 1)) * t)
    d_same = -e
    d_diff = e / (k - 1)
    @inbounds for j in 1:k, i in 1:k
        dP[i, j] = (i == j) ? d_same : d_diff
    end
    return dP
end

@inline function _model_fingerprint(m::Mk, rates::Vector{Float64})::UInt64
    h = hash(m.k, objectid(Mk))
    @inbounds for r in rates; h = hash(r, h); end
    return h
end

# ------------------------------------------------------------------------------
# FreeBinary (exact match to RevBayes fnFreeBinary)
# ------------------------------------------------------------------------------

"""
    FreeBinary(rates::AbstractVector{<:Real}; rescaled::Bool = true, alphabet = nothing)

Asymmetric 2-state CTMC matching RevBayes `fnFreeBinary(v(r01, r10), rescaled=...)`.
`rates = [r01, r10]` gives transition rates `0 -> 1` and `1 -> 0` with stationary
distribution `π = [r10 / (r01 + r10), r01 / (r01 + r10)]`. When `rescaled=true`,
the rate matrix is normalized to unit expected substitution rate `2 r01 r10 / (r01 + r10)`.
"""
struct FreeBinary{T<:Real} <: AbstractSubstitutionModel
    r01::T
    r10::T
    rescaled::Bool
    alpha::DiscreteTraitAlphabet
    pi::Vector{T}
    q01::T
    q10::T
    function FreeBinary(
        rates::AbstractVector{T};
        rescaled::Bool = true,
        alphabet::Union{Nothing, DiscreteTraitAlphabet} = nothing
    ) where {T<:Real}
        length(rates) == 2 || error("FreeBinary requires 2 rates [r01, r10], got $(length(rates))")
        r01, r10 = rates[1], rates[2]
        (r01 > zero(T) && r10 > zero(T)) || error("FreeBinary rates must be strictly positive")
        FT = float(T)
        a01 = FT(r01); a10 = FT(r10)
        s = a01 + a10
        pi0 = a10 / s
        pi1 = a01 / s
        scale = rescaled ? (2 * a01 * a10 / s) : one(FT)
        q01 = a01 / scale
        q10 = a10 / scale
        alp = alphabet === nothing ? DiscreteTraitAlphabet(["0", "1"]) : alphabet
        nstates(alp) == 2 || error("FreeBinary alphabet must have 2 states")
        return new{FT}(a01, a10, rescaled, alp, FT[pi0, pi1], q01, q10)
    end
end

alphabet(m::FreeBinary) = m.alpha
frequencies(m::FreeBinary) = m.pi

function rate_matrix(m::FreeBinary{T}) where {T}
    return T[-m.q01 m.q01; m.q10 -m.q10]
end

function transition_matrix!(P::AbstractMatrix, m::FreeBinary, t::Real)
    lam = m.q01 + m.q10
    e = exp(-lam * t)
    pi0 = m.pi[1]
    pi1 = m.pi[2]
    @inbounds begin
        P[1, 1] = pi0 + pi1 * e
        P[1, 2] = pi1 - pi1 * e
        P[2, 1] = pi0 - pi0 * e
        P[2, 2] = pi1 + pi0 * e
    end
    return P
end

function transition_derivative!(dP::AbstractMatrix, m::FreeBinary, t::Real)
    lam = m.q01 + m.q10
    e = lam * exp(-lam * t)
    pi0 = m.pi[1]
    pi1 = m.pi[2]
    @inbounds begin
        dP[1, 1] = -pi1 * e
        dP[1, 2] =  pi1 * e
        dP[2, 1] =  pi0 * e
        dP[2, 2] = -pi0 * e
    end
    return dP
end

@inline function _model_fingerprint(m::FreeBinary, rates::Vector{Float64})::UInt64
    h = hash(m.q01, hash(m.q10, hash(m.rescaled, objectid(FreeBinary))))
    @inbounds for r in rates; h = hash(r, h); end
    return h
end

# ------------------------------------------------------------------------------
# General Non-Reversible FreeK & UNREST (4-state DNA) & OrderedRateMatrix
# ------------------------------------------------------------------------------

function _stationary_from_Q(Q::Matrix{Float64})::Vector{Float64}
    k = size(Q, 1)
    # Solve Q' * pi = 0 subject to sum(pi) = 1 via augmented linear system
    A = Matrix{Float64}(undef, k, k)
    @inbounds for j in 1:k, i in 1:k
        A[i, j] = Q[j, i]
    end
    @inbounds for j in 1:k
        A[k, j] = 1.0
    end
    rhs = zeros(Float64, k)
    rhs[k] = 1.0
    pi = try
        A \ rhs
    catch
        fill(1.0 / k, k)
    end
    @inbounds for i in 1:k
        if !isfinite(pi[i]) || pi[i] < 0.0
            pi[i] = 0.0
        end
    end
    s = sum(pi)
    if !(s > 0.0 && isfinite(s))
        fill!(pi, 1.0 / k)
    else
        pi ./= s
    end
    return pi
end

"""
    FreeK(Q_or_rates; alphabet = nothing, rescaled::Bool = true)

General (potentially non-reversible) `K`-state CTMC matching RevBayes `fnFreeK`.
Accepts either a `K × K` off-diagonal rate matrix or a flat length-`K*(K-1)`
row-major off-diagonal rate vector `(q_{1,2}, ..., q_{1,K}, q_{2,1}, ...)`.
Stationary frequencies `π` are computed from the left nullspace `π' Q = 0`.
"""
struct FreeK{A<:AbstractAlphabet} <: AbstractSubstitutionModel
    alpha::A
    Q::Matrix{Float64}
    pi::Vector{Float64}
    rescaled::Bool
    ecache::Union{Nothing, ReversibleEigenCache}
    evals::Vector{ComplexF64}
    evecs::Matrix{ComplexF64}
    evecs_inv::Matrix{ComplexF64}
    use_eig::Bool
end

function _build_freek(alpha::A, Q_raw::Matrix{Float64}, rescaled::Bool) where {A<:AbstractAlphabet}
    k = size(Q_raw, 1)
    Q = copy(Q_raw)
    @inbounds for i in 1:k
        row_sum = 0.0
        for j in 1:k
            if i != j
                v = Q[i, j]
                v >= 0.0 || error("FreeK off-diagonal rates must be >= 0, got $v")
                row_sum += v
            end
        end
        Q[i, i] = -row_sum
    end
    pi = _stationary_from_Q(Q)
    if rescaled
        avg = 0.0
        @inbounds for i in 1:k
            avg -= pi[i] * Q[i, i]
        end
        if avg > 0.0 && isfinite(avg)
            Q ./= avg
        end
    end
    # Check if numerically detailed-balanced (reversible) -> fast real eigen cache
    is_rev = true
    @inbounds for i in 1:k, j in (i + 1):k
        if abs(pi[i] * Q[i, j] - pi[j] * Q[j, i]) > 1e-10 * max(1.0, abs(pi[i] * Q[i, j]))
            is_rev = false
            break
        end
    end
    ec = is_rev && all(>(0.0), pi) ? build_reversible_cache(Q, pi) : nothing
    if ec !== nothing
        return FreeK{A}(alpha, Q, pi, rescaled, ec, ComplexF64[], Matrix{ComplexF64}(undef, 0, 0), Matrix{ComplexF64}(undef, 0, 0), false)
    end
    # General complex eigendecomposition with condition guard (falls back to exp(Q*t) if defective)
    use_eig = false
    evals = ComplexF64[]
    evecs = Matrix{ComplexF64}(undef, 0, 0)
    evecs_inv = Matrix{ComplexF64}(undef, 0, 0)
    try
        F = eigen(Q)
        V = ComplexF64.(F.vectors)
        Vinv = inv(V)
        if all(isfinite, Vinv) && opnorm(V, Inf) * opnorm(Vinv, Inf) < 1e10
            evals = ComplexF64.(F.values)
            evecs = V
            evecs_inv = Vinv
            use_eig = true
        end
    catch
        use_eig = false
    end
    return FreeK{A}(alpha, Q, pi, rescaled, nothing, evals, evecs, evecs_inv, use_eig)
end

function FreeK(
    rates::AbstractVector{<:Real};
    alphabet::Union{Nothing, AbstractAlphabet} = nothing,
    rescaled::Bool = true
)
    m = length(rates)
    # Solve k*(k-1) = m
    k = round(Int, (1 + sqrt(1 + 4 * m)) / 2)
    k >= 2 && k * (k - 1) == m || error("FreeK flat rates length ($m) must equal k*(k-1) for integer k >= 2")
    Q = zeros(Float64, k, k)
    idx = 0
    @inbounds for i in 1:k, j in 1:k
        if i != j
            idx += 1
            Q[i, j] = Float64(rates[idx])
        end
    end
    alp = alphabet === nothing ? DiscreteTraitAlphabet([string(i) for i in 0:(k - 1)]) : alphabet
    nstates(alp) == k || error("FreeK alphabet states ($(nstates(alp))) != $k")
    return _build_freek(alp, Q, rescaled)
end

function FreeK(
    Q_mat::AbstractMatrix{<:Real};
    alphabet::Union{Nothing, AbstractAlphabet} = nothing,
    rescaled::Bool = true
)
    k = size(Q_mat, 1)
    size(Q_mat, 2) == k && k >= 2 || error("FreeK matrix must be square with k >= 2")
    alp = alphabet === nothing ? DiscreteTraitAlphabet([string(i) for i in 0:(k - 1)]) : alphabet
    nstates(alp) == k || error("FreeK alphabet states ($(nstates(alp))) != $k")
    return _build_freek(alp, Matrix{Float64}(Q_mat), rescaled)
end

"""
    UNREST(rates::AbstractVector{<:Real}; rescaled::Bool = true)

12-parameter unrestricted non-reversible DNA substitution model (Yang 1994)
with off-diagonal rates `[r_AC, r_AG, r_AT, r_CA, r_CG, r_CT, r_GA, r_GC, r_GT, r_TA, r_TC, r_TG]`.
"""
function UNREST(rates::AbstractVector{<:Real}; rescaled::Bool = true)
    length(rates) == 12 || error("UNREST requires 12 off-diagonal DNA rates, got $(length(rates))")
    return FreeK(rates; alphabet = DNAAlphabet(), rescaled = rescaled)
end

"""
    OrderedRateMatrix(k::Int; lambda::Real = 1.0, mu::Real = 1.0,
                      allow_zero_state::Bool = true, rescaled::Bool = true,
                      alphabet = nothing)

Ordered stepping-stone discrete-character CTMC matching RevBayes
`fnOrderedRateMatrix(maxState=k-1, lambda=..., mu=..., allowZeroState=...)`.
Transitions occur only between adjacent states: `i -> i+1` at rate `lambda`
and `i -> i-1` at rate `mu`.
"""
function OrderedRateMatrix(
    k::Int;
    lambda::Real = 1.0,
    mu::Real = 1.0,
    allow_zero_state::Bool = true,
    rescaled::Bool = true,
    alphabet::Union{Nothing, DiscreteTraitAlphabet} = nothing
)
    k >= 2 || error("OrderedRateMatrix requires k >= 2 states, got $k")
    Q = zeros(Float64, k, k)
    l = Float64(lambda); m = Float64(mu)
    @inbounds for i in 1:k, j in 1:k
        if allow_zero_state || (i != 1 && j != 1)
            if j == i + 1
                Q[i, j] = l
            elseif j == i - 1
                Q[i, j] = m
            end
        end
    end
    alp = alphabet === nothing ? DiscreteTraitAlphabet([string(i) for i in 0:(k - 1)]) : alphabet
    return _build_freek(alp, Q, rescaled)
end

alphabet(m::FreeK) = m.alpha
frequencies(m::FreeK) = m.pi
rate_matrix(m::FreeK) = m.Q

function transition_matrix!(P::AbstractMatrix, m::FreeK, t::Real)
    k = size(m.Q, 1)
    if t == 0
        @inbounds for j in 1:k, i in 1:k
            P[i, j] = (i == j) ? 1.0 : 0.0
        end
        return P
    end
    if m.ecache !== nothing
        return transition_matrix!(P, m.ecache, t)
    elseif m.use_eig && t isa Float64
        evals = m.evals; V = m.evecs; Vinv = m.evecs_inv
        @inbounds for j in 1:k, i in 1:k
            acc = 0.0 + 0.0im
            for l in 1:k
                acc += V[i, l] * exp(evals[l] * t) * Vinv[l, j]
            end
            v = real(acc)
            P[i, j] = v > 0.0 ? v : 0.0
        end
        return P
    else
        E = exp(m.Q * t)
        @inbounds for j in 1:k, i in 1:k
            v = E[i, j]
            P[i, j] = v > 0.0 ? v : 0.0
        end
        return P
    end
end

function transition_derivative!(dP::AbstractMatrix, m::FreeK, t::Real)
    P = similar(dP)
    transition_matrix!(P, m, t)
    mul!(dP, m.Q, P)
    return dP
end

@inline function _model_fingerprint(m::FreeK, rates::Vector{Float64})::UInt64
    h = hash(m.rescaled, objectid(FreeK))
    @inbounds for x in m.Q; h = hash(x, h); end
    @inbounds for r in rates; h = hash(r, h); end
    return h
end
