# ==============================================================================
# src/models/substitution/nucleotide.jl
# 4-state nucleotide substitution models with closed-form fast paths:
# JC69, K80, F81, HKY85, TN93, and general GTR.
# ==============================================================================

# ------------------------------------------------------------------------------
# JC69 (Jukes & Cantor, 1969)
# ------------------------------------------------------------------------------

const _EQ_DNA4 = Float64[0.25, 0.25, 0.25, 0.25]

"""
    JC69(alphabet = DNAAlphabet())

Jukes-Cantor (1969) equal-rate, equal-frequency nucleotide model with exact
closed-form transition probabilities and analytical derivatives.
"""
struct JC69{A<:Union{DNAAlphabet, RNAAlphabet}} <: AbstractSubstitutionModel
    alphabet::A
end
JC69() = JC69(DNAAlphabet())

alphabet(m::JC69) = m.alphabet
frequencies(::JC69) = copy(_EQ_DNA4)

function rate_matrix(::JC69)
    Q = fill(1.0 / 3.0, 4, 4)
    for i in 1:4
        Q[i, i] = -1.0
    end
    return Q
end

function transition_matrix!(P::AbstractMatrix{Float64}, ::JC69, t::Real)
    tf = max(Float64(t), 0.0)
    e = exp(-4.0 * tf / 3.0)
    p_same = 0.25 + 0.75 * e
    p_diff = 0.25 - 0.25 * e
    @inbounds for j in 1:4, i in 1:4
        P[i, j] = (i == j) ? p_same : p_diff
    end
    return P
end

function transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, ::JC69, t::Real)
    tf = max(Float64(t), 0.0)
    e = exp(-4.0 * tf / 3.0)
    p_same = 0.25 + 0.75 * e
    p_diff = 0.25 - 0.25 * e
    dp_same = -e
    dp_diff = e / 3.0
    @inbounds for j in 1:4, i in 1:4
        P[i, j] = (i == j) ? p_same : p_diff
        dP[i, j] = (i == j) ? dp_same : dp_diff
    end
    return P, dP
end

# ------------------------------------------------------------------------------
# K80 (Kimura, 1980)
# ------------------------------------------------------------------------------

"""
    K80(kappa::Real; alphabet = DNAAlphabet())

Kimura 2-parameter (1980) model with transition/transversion rate ratio `kappa > 0`
and equal base frequencies `[0.25, 0.25, 0.25, 0.25]`.
"""
struct K80{A<:Union{DNAAlphabet, RNAAlphabet}} <: AbstractSubstitutionModel
    kappa::Float64
    alphabet::A
    function K80(kappa::Real, alphabet::A) where {A<:Union{DNAAlphabet, RNAAlphabet}}
        kappa > 0 || error("K80 kappa must be > 0")
        return new{A}(Float64(kappa), alphabet)
    end
end
K80(kappa::Real; alphabet::Union{DNAAlphabet, RNAAlphabet} = DNAAlphabet()) = K80(kappa, alphabet)

alphabet(m::K80) = m.alphabet
frequencies(::K80) = copy(_EQ_DNA4)

function rate_matrix(m::K80)
    k = m.kappa
    beta = 1.0 / (k + 2.0) # normalized so -sum(pi_i Q_ii) = 1
    Q = zeros(Float64, 4, 4)
    for i in 1:4, j in 1:4
        i == j && continue
        Q[i, j] = is_transition(i, j) ? k * beta : beta
    end
    for i in 1:4
        Q[i, i] = -sum(Q[i, :])
    end
    return Q
end

function transition_matrix!(P::AbstractMatrix{Float64}, m::K80, t::Real)
    tf = max(Float64(t), 0.0)
    k = m.kappa
    beta = 1.0 / (k + 2.0)
    l1 = -4.0 * beta
    l2 = -2.0 * (k + 1.0) * beta
    e1 = exp(l1 * tf)
    e2 = exp(l2 * tf)
    p_same = 0.25 + 0.25 * e1 + 0.5 * e2
    p_ts   = 0.25 + 0.25 * e1 - 0.5 * e2
    p_tv   = 0.25 - 0.25 * e1
    @inbounds for j in 1:4, i in 1:4
        P[i, j] = (i == j) ? p_same : (is_transition(i, j) ? p_ts : p_tv)
    end
    return P
end

function transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::K80, t::Real)
    tf = max(Float64(t), 0.0)
    k = m.kappa
    beta = 1.0 / (k + 2.0)
    l1 = -4.0 * beta
    l2 = -2.0 * (k + 1.0) * beta
    e1 = exp(l1 * tf)
    e2 = exp(l2 * tf)
    de1 = l1 * e1
    de2 = l2 * e2
    p_same  = 0.25 + 0.25 * e1 + 0.5 * e2
    p_ts    = 0.25 + 0.25 * e1 - 0.5 * e2
    p_tv    = 0.25 - 0.25 * e1
    dp_same = 0.25 * de1 + 0.5 * de2
    dp_ts   = 0.25 * de1 - 0.5 * de2
    dp_tv   = -0.25 * de1
    @inbounds for j in 1:4, i in 1:4
        if i == j
            P[i, j] = p_same; dP[i, j] = dp_same
        elseif is_transition(i, j)
            P[i, j] = p_ts; dP[i, j] = dp_ts
        else
            P[i, j] = p_tv; dP[i, j] = dp_tv
        end
    end
    return P, dP
end

# ------------------------------------------------------------------------------
# F81 (Felsenstein, 1981)
# ------------------------------------------------------------------------------

"""
    F81(pi::AbstractVector{<:Real}; alphabet = DNAAlphabet())

Felsenstein (1981) equal-exchangeability nucleotide model with arbitrary
equilibrium base frequencies `pi` (`[πA, πC, πG, πT]`).
"""
struct F81{A<:Union{DNAAlphabet, RNAAlphabet}} <: AbstractSubstitutionModel
    pi::Vector{Float64}
    beta::Float64
    alphabet::A
    function F81(pi_in::AbstractVector{<:Real}, alphabet::A) where {A<:Union{DNAAlphabet, RNAAlphabet}}
        length(pi_in) == 4 || error("F81 requires 4 base frequencies")
        pi = Float64.(pi_in)
        all(>(0.0), pi) || error("Base frequencies must be strictly positive")
        pi ./= sum(pi)
        beta = 1.0 / (1.0 - sum(abs2, pi))
        return new{A}(pi, beta, alphabet)
    end
end
F81(pi::AbstractVector{<:Real}; alphabet::Union{DNAAlphabet, RNAAlphabet} = DNAAlphabet()) = F81(pi, alphabet)

alphabet(m::F81) = m.alphabet
frequencies(m::F81) = m.pi

function rate_matrix(m::F81)
    pi = m.pi
    b = m.beta
    Q = Matrix{Float64}(undef, 4, 4)
    for i in 1:4, j in 1:4
        Q[i, j] = (i == j) ? -b * (1.0 - pi[i]) : b * pi[j]
    end
    return Q
end

function transition_matrix!(P::AbstractMatrix{Float64}, m::F81, t::Real)
    tf = max(Float64(t), 0.0)
    e = exp(-m.beta * tf)
    pi = m.pi
    @inbounds for j in 1:4
        pj = pi[j]
        for i in 1:4
            P[i, j] = (i == j) ? (pj + (1.0 - pj) * e) : (pj * (1.0 - e))
        end
    end
    return P
end

function transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::F81, t::Real)
    tf = max(Float64(t), 0.0)
    e = exp(-m.beta * tf)
    de = -m.beta * e
    pi = m.pi
    @inbounds for j in 1:4
        pj = pi[j]
        for i in 1:4
            if i == j
                P[i, j] = pj + (1.0 - pj) * e
                dP[i, j] = (1.0 - pj) * de
            else
                P[i, j] = pj * (1.0 - e)
                dP[i, j] = -pj * de
            end
        end
    end
    return P, dP
end

# ------------------------------------------------------------------------------
# TN93 (Tamura & Nei, 1993) & HKY85 (Hasegawa, Kishino & Yano, 1985)
# Exact closed-form formulas for both! (HKY85 is TN93 with kappa1 == kappa2)
# ------------------------------------------------------------------------------

"""
    TN93(kappa1::Real, kappa2::Real, pi::AbstractVector{<:Real}; alphabet = DNAAlphabet())

Tamura-Nei (1993) nucleotide model with purine transition ratio `kappa1` (`A<->G`),
pyrimidine transition ratio `kappa2` (`C<->T`), and equilibrium frequencies `pi`,
using exact closed-form transition probabilities and analytical derivatives.
"""
struct TN93{A<:Union{DNAAlphabet, RNAAlphabet}} <: AbstractSubstitutionModel
    kappa1::Float64 # A <-> G (indices 1 <-> 3)
    kappa2::Float64 # C <-> T (indices 2 <-> 4)
    pi::Vector{Float64}
    pi_R::Float64   # πA + πG
    pi_Y::Float64   # πC + πT
    beta::Float64   # normalization scale
    alphabet::A
    function TN93(k1::Real, k2::Real, pi_in::AbstractVector{<:Real}, alphabet::A) where {A<:Union{DNAAlphabet, RNAAlphabet}}
        (k1 > 0 && k2 > 0) || error("TN93 kappa1 and kappa2 must be > 0")
        length(pi_in) == 4 || error("TN93 requires 4 base frequencies")
        pi = Float64.(pi_in)
        all(>(0.0), pi) || error("Base frequencies must be strictly positive")
        pi ./= sum(pi)
        pi_R = pi[1] + pi[3]
        pi_Y = pi[2] + pi[4]
        mu = 2.0 * (k1 * pi[1] * pi[3] + k2 * pi[2] * pi[4] + pi_R * pi_Y)
        beta = 1.0 / mu
        return new{A}(Float64(k1), Float64(k2), pi, pi_R, pi_Y, beta, alphabet)
    end
end
TN93(k1::Real, k2::Real, pi::AbstractVector{<:Real}; alphabet::Union{DNAAlphabet, RNAAlphabet} = DNAAlphabet()) =
    TN93(k1, k2, pi, alphabet)

"""
    HKY85(kappa::Real, pi::AbstractVector{<:Real}; alphabet = DNAAlphabet())

Hasegawa-Kishino-Yano (1985) model with transition/transversion rate ratio `kappa`
and equilibrium base frequencies `pi` (`[πA, πC, πG, πT]`).
"""
struct HKY85{A<:Union{DNAAlphabet, RNAAlphabet}} <: AbstractSubstitutionModel
    kappa::Float64
    tn::TN93{A}
end
HKY85(kappa::Real, pi::AbstractVector{<:Real}; alphabet::Union{DNAAlphabet, RNAAlphabet} = DNAAlphabet()) =
    HKY85(Float64(kappa), TN93(kappa, kappa, pi, alphabet))

alphabet(m::TN93) = m.alphabet
frequencies(m::TN93) = m.pi
alphabet(m::HKY85) = m.tn.alphabet
frequencies(m::HKY85) = m.tn.pi

function rate_matrix(m::TN93)
    pi = m.pi
    b = m.beta
    k1 = m.kappa1
    k2 = m.kappa2
    Q = zeros(Float64, 4, 4)
    for i in 1:4, j in 1:4
        i == j && continue
        if (i == 1 && j == 3) || (i == 3 && j == 1)
            Q[i, j] = k1 * b * pi[j]
        elseif (i == 2 && j == 4) || (i == 4 && j == 2)
            Q[i, j] = k2 * b * pi[j]
        else
            Q[i, j] = b * pi[j]
        end
    end
    for i in 1:4
        Q[i, i] = -sum(Q[i, :])
    end
    return Q
end
rate_matrix(m::HKY85) = rate_matrix(m.tn)

function transition_matrix!(P::AbstractMatrix{Float64}, m::TN93, t::Real)
    tf = max(Float64(t), 0.0)
    pi = m.pi
    piR = m.pi_R
    piY = m.pi_Y
    b = m.beta
    l_tv = -b
    l_R  = -b * (m.kappa1 * piR + piY)
    l_Y  = -b * (piR + m.kappa2 * piY)
    e_tv = exp(l_tv * tf)
    e_R  = exp(l_R * tf)
    e_Y  = exp(l_Y * tf)
    c_R  = 1.0 + (piY / piR) * e_tv
    c_Y  = 1.0 + (piR / piY) * e_tv
    c_tv = 1.0 - e_tv

    @inbounds begin
        # Purine rows (A=1, G=3)
        P[1, 1] = pi[1] * c_R + (pi[3] / piR) * e_R
        P[1, 3] = pi[3] * c_R - (pi[3] / piR) * e_R
        P[1, 2] = pi[2] * c_tv
        P[1, 4] = pi[4] * c_tv

        P[3, 1] = pi[1] * c_R - (pi[1] / piR) * e_R
        P[3, 3] = pi[3] * c_R + (pi[1] / piR) * e_R
        P[3, 2] = pi[2] * c_tv
        P[3, 4] = pi[4] * c_tv

        # Pyrimidine rows (C=2, T=4)
        P[2, 2] = pi[2] * c_Y + (pi[4] / piY) * e_Y
        P[2, 4] = pi[4] * c_Y - (pi[4] / piY) * e_Y
        P[2, 1] = pi[1] * c_tv
        P[2, 3] = pi[3] * c_tv

        P[4, 2] = pi[2] * c_Y - (pi[2] / piY) * e_Y
        P[4, 4] = pi[4] * c_Y + (pi[2] / piY) * e_Y
        P[4, 1] = pi[1] * c_tv
        P[4, 3] = pi[3] * c_tv
    end
    return P
end

function transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::TN93, t::Real)
    tf = max(Float64(t), 0.0)
    pi = m.pi
    piR = m.pi_R
    piY = m.pi_Y
    b = m.beta
    l_tv = -b
    l_R  = -b * (m.kappa1 * piR + piY)
    l_Y  = -b * (piR + m.kappa2 * piY)
    e_tv = exp(l_tv * tf); de_tv = l_tv * e_tv
    e_R  = exp(l_R * tf);  de_R  = l_R * e_R
    e_Y  = exp(l_Y * tf);  de_Y  = l_Y * e_Y

    c_R  = 1.0 + (piY / piR) * e_tv;  dc_R  = (piY / piR) * de_tv
    c_Y  = 1.0 + (piR / piY) * e_tv;  dc_Y  = (piR / piY) * de_tv
    c_tv = 1.0 - e_tv;                dc_tv = -de_tv

    @inbounds begin
        # Purine rows (A=1, G=3)
        P[1, 1] = pi[1] * c_R + (pi[3] / piR) * e_R
        P[1, 3] = pi[3] * c_R - (pi[3] / piR) * e_R
        P[1, 2] = pi[2] * c_tv
        P[1, 4] = pi[4] * c_tv
        dP[1, 1] = pi[1] * dc_R + (pi[3] / piR) * de_R
        dP[1, 3] = pi[3] * dc_R - (pi[3] / piR) * de_R
        dP[1, 2] = pi[2] * dc_tv
        dP[1, 4] = pi[4] * dc_tv

        P[3, 1] = pi[1] * c_R - (pi[1] / piR) * e_R
        P[3, 3] = pi[3] * c_R + (pi[1] / piR) * e_R
        P[3, 2] = pi[2] * c_tv
        P[3, 4] = pi[4] * c_tv
        dP[3, 1] = pi[1] * dc_R - (pi[1] / piR) * de_R
        dP[3, 3] = pi[3] * dc_R + (pi[1] / piR) * de_R
        dP[3, 2] = pi[2] * dc_tv
        dP[3, 4] = pi[4] * dc_tv

        # Pyrimidine rows (C=2, T=4)
        P[2, 2] = pi[2] * c_Y + (pi[4] / piY) * e_Y
        P[2, 4] = pi[4] * c_Y - (pi[4] / piY) * e_Y
        P[2, 1] = pi[1] * c_tv
        P[2, 3] = pi[3] * c_tv
        dP[2, 2] = pi[2] * dc_Y + (pi[4] / piY) * de_Y
        dP[2, 4] = pi[4] * dc_Y - (pi[4] / piY) * de_Y
        dP[2, 1] = pi[1] * dc_tv
        dP[2, 3] = pi[3] * dc_tv

        P[4, 2] = pi[2] * c_Y - (pi[2] / piY) * e_Y
        P[4, 4] = pi[4] * c_Y + (pi[2] / piY) * e_Y
        P[4, 1] = pi[1] * c_tv
        P[4, 3] = pi[3] * c_tv
        dP[4, 2] = pi[2] * dc_Y - (pi[2] / piY) * de_Y
        dP[4, 4] = pi[4] * dc_Y + (pi[2] / piY) * de_Y
        dP[4, 1] = pi[1] * dc_tv
        dP[4, 3] = pi[3] * dc_tv
    end
    return P, dP
end

transition_matrix!(P::AbstractMatrix{Float64}, m::HKY85, t::Real) = transition_matrix!(P, m.tn, t)
transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::HKY85, t::Real) =
    transition_and_derivative!(P, dP, m.tn, t)

# ------------------------------------------------------------------------------
# GTR (Tavare, 1986)
# ------------------------------------------------------------------------------

"""
    GTR(exchangeabilities::AbstractVector{<:Real}, pi::AbstractVector{<:Real};
        alphabet = DNAAlphabet())

General Time-Reversible 4-state nucleotide model parameterized by 6 symmetric
exchangeabilities `[rAC, rAG, rAT, rCG, rCT, rGT]` (`> 0`) and 4 equilibrium
frequencies `[πA, πC, πG, πT]`.
"""
struct GTR{A<:Union{DNAAlphabet, RNAAlphabet}} <: AbstractSubstitutionModel
    exchangeabilities::Vector{Float64}
    cache::ReversibleEigenCache
    alphabet::A
end

function GTR(er_in::AbstractVector{<:Real}, pi_in::AbstractVector{<:Real}; alphabet::Union{DNAAlphabet, RNAAlphabet} = DNAAlphabet())
    length(er_in) == 6 || error("GTR requires 6 exchangeabilities [AC, AG, AT, CG, CT, GT]")
    er = Float64.(er_in)
    all(>(0.0), er) || error("GTR exchangeabilities must be strictly positive")
    S = zeros(Float64, 4, 4)
    # Order: (1,2)=AC, (1,3)=AG, (1,4)=AT, (2,3)=CG, (2,4)=CT, (3,4)=GT
    pairs = ((1,2), (1,3), (1,4), (2,3), (2,4), (3,4))
    for (k, (i, j)) in enumerate(pairs)
        S[i, j] = er[k]
        S[j, i] = er[k]
    end
    cache = build_reversible_cache(S, pi_in)
    return GTR(er, cache, alphabet)
end

alphabet(m::GTR) = m.alphabet
frequencies(m::GTR) = m.cache.pi
rate_matrix(m::GTR) = m.cache.Q
transition_matrix!(P::AbstractMatrix{Float64}, m::GTR, t::Real) = transition_matrix!(P, m.cache, t)
transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::GTR, t::Real) =
    transition_and_derivative!(P, dP, m.cache, t)
