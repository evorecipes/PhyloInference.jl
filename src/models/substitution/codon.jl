# ==============================================================================
# src/models/substitution/codon.jl
# Mechanistic and empirical codon substitution models over CodonAlphabet:
# MG94 (Muse & Gaut 1994), GY94 (Goldman & Yang 1994), and EmpiricalCodonModel.
# ==============================================================================

"""
    MG94(omega::Real, kappa::Real, nuc_freqs::AbstractVector{<:Real};
         alphabet::CodonAlphabet = CodonAlphabet())

Muse-Gaut (1994) codon substitution model (HKY85 nucleotide backbone) with
nonsynonymous/synonymous rate ratio `omega = dN/dS > 0`, transition/transversion
ratio `kappa > 0`, and 4 nucleotide frequencies `nuc_freqs` (or 3×4 position-specific
nucleotide frequencies `F3x4` when passed as a `3×4` matrix).

Stationary codon frequencies satisfy `π_c ∝ π_{1,b1} * π_{2,b2} * π_{3,b3}`
normalized over sense codons, and `Q` is normalized to 1.0 expected substitution
per codon site.
"""
struct MG94 <: AbstractSubstitutionModel
    omega::Float64
    kappa::Float64
    nuc_freqs::Matrix{Float64} # 3 × 4
    alphabet::CodonAlphabet
    cache::ReversibleEigenCache
end

function MG94(
    omega::Real,
    kappa::Real,
    nuc_freqs_in::AbstractVecOrMat{<:Real} = fill(0.25, 4);
    alphabet::CodonAlphabet = CodonAlphabet()
)
    omega > 0 || error("MG94 omega must be > 0")
    kappa > 0 || error("MG94 kappa must be > 0")
    nf = Matrix{Float64}(undef, 3, 4)
    if nuc_freqs_in isa AbstractVector
        length(nuc_freqs_in) == 4 || error("MG94 nucleotide frequencies vector must have length 4")
        v = Float64.(nuc_freqs_in)
        v ./= sum(v)
        for pos in 1:3
            nf[pos, :] .= v
        end
    else
        size(nuc_freqs_in) == (3, 4) || error("MG94 position-specific frequencies must be 3×4")
        for pos in 1:3
            v = Float64.(nuc_freqs_in[pos, :])
            v ./= sum(v)
            nf[pos, :] .= v
        end
    end

    ns = nstates(alphabet)
    # Stationary codon frequencies π_c ∝ ∏_p nf[p, b_p]
    pi_c = Vector{Float64}(undef, ns)
    @inbounds for i in 1:ns
        pi_c[i] = nf[1, alphabet.codon_nuc[1, i]] *
                  nf[2, alphabet.codon_nuc[2, i]] *
                  nf[3, alphabet.codon_nuc[3, i]]
    end
    pi_c ./= sum(pi_c)

    # For MG94, Q_{ij} = (kappa if ts else 1) * (omega if nonsyn else 1) * nf[pos, b_j]
    # Therefore symmetric exchangeability S_{ij} = Q_{ij} / π_j = rate * nf[pos, b_j] / π_j
    # Note: nf[pos, b_j] / π_j = (1 / (nf[p2, b2]*nf[p3, b3])) * Z which is symmetric in (i,j)
    # since codons i and j agree at the other two positions!
    S = zeros(Float64, ns, ns)
    Z = 1.0 / sum(
        nf[1, alphabet.codon_nuc[1, k]] * nf[2, alphabet.codon_nuc[2, k]] * nf[3, alphabet.codon_nuc[3, k]]
        for k in 1:ns
    )
    @inbounds for i in 1:(ns - 1)
        a1, a2, a3 = alphabet.codon_nuc[1, i], alphabet.codon_nuc[2, i], alphabet.codon_nuc[3, i]
        aa_i = alphabet.codon_to_aa[i]
        for j in (i + 1):ns
            b1, b2, b3 = alphabet.codon_nuc[1, j], alphabet.codon_nuc[2, j], alphabet.codon_nuc[3, j]
            diff_pos = 0
            ndiff = 0
            if a1 != b1; ndiff += 1; diff_pos = 1; end
            if a2 != b2; ndiff += 1; diff_pos = 2; end
            if a3 != b3; ndiff += 1; diff_pos = 3; end
            ndiff == 1 || continue

            n_i = alphabet.codon_nuc[diff_pos, i]
            n_j = alphabet.codon_nuc[diff_pos, j]
            rate = is_transition(n_i, n_j) ? Float64(kappa) : 1.0
            if aa_i != alphabet.codon_to_aa[j]
                rate *= Float64(omega)
            end
            # Q_{ij} = rate * nf[diff_pos, n_j] => S_{ij} = Q_{ij} / pi_c[j]
            s_val = rate * nf[diff_pos, n_j] / pi_c[j]
            S[i, j] = s_val
            S[j, i] = s_val
        end
    end

    cache = build_reversible_cache(S, pi_c)
    return MG94(Float64(omega), Float64(kappa), nf, alphabet, cache)
end

alphabet(m::MG94) = m.alphabet
frequencies(m::MG94) = m.cache.pi
rate_matrix(m::MG94) = m.cache.Q
transition_matrix!(P::AbstractMatrix{Float64}, m::MG94, t::Real) = transition_matrix!(P, m.cache, t)
transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::MG94, t::Real) =
    transition_and_derivative!(P, dP, m.cache, t)

# ------------------------------------------------------------------------------
# GY94 (Goldman & Yang, 1994)
# ------------------------------------------------------------------------------

"""
    GY94(omega::Real, kappa::Real, codon_freqs::AbstractVector{<:Real} = fill(1/61, 61);
         alphabet::CodonAlphabet = CodonAlphabet())

Goldman-Yang (1994) codon substitution model (`M0`) with `omega = dN/dS > 0`,
transition/transversion ratio `kappa > 0`, and sense-codon equilibrium frequencies
`codon_freqs` (e.g. uniform, `F1x4`, `F3x4`, or `F61` empirical frequencies).
"""
struct GY94 <: AbstractSubstitutionModel
    omega::Float64
    kappa::Float64
    alphabet::CodonAlphabet
    cache::ReversibleEigenCache
end

function GY94(
    omega::Real,
    kappa::Real,
    codon_freqs_in::Union{Nothing, AbstractVector{<:Real}} = nothing;
    alphabet::CodonAlphabet = CodonAlphabet()
)
    omega > 0 || error("GY94 omega must be > 0")
    kappa > 0 || error("GY94 kappa must be > 0")
    ns = nstates(alphabet)
    pi_c = codon_freqs_in === nothing ? fill(1.0 / ns, ns) : Float64.(codon_freqs_in)
    length(pi_c) == ns || error("GY94 codon_freqs length ($(length(pi_c))) != nstates ($ns)")

    S = zeros(Float64, ns, ns)
    @inbounds for i in 1:(ns - 1)
        a1, a2, a3 = alphabet.codon_nuc[1, i], alphabet.codon_nuc[2, i], alphabet.codon_nuc[3, i]
        aa_i = alphabet.codon_to_aa[i]
        for j in (i + 1):ns
            b1, b2, b3 = alphabet.codon_nuc[1, j], alphabet.codon_nuc[2, j], alphabet.codon_nuc[3, j]
            diff_pos = 0
            ndiff = 0
            if a1 != b1; ndiff += 1; diff_pos = 1; end
            if a2 != b2; ndiff += 1; diff_pos = 2; end
            if a3 != b3; ndiff += 1; diff_pos = 3; end
            ndiff == 1 || continue

            n_i = alphabet.codon_nuc[diff_pos, i]
            n_j = alphabet.codon_nuc[diff_pos, j]
            s_val = is_transition(n_i, n_j) ? Float64(kappa) : 1.0
            if aa_i != alphabet.codon_to_aa[j]
                s_val *= Float64(omega)
            end
            S[i, j] = s_val
            S[j, i] = s_val
        end
    end

    cache = build_reversible_cache(S, pi_c)
    return GY94(Float64(omega), Float64(kappa), alphabet, cache)
end

alphabet(m::GY94) = m.alphabet
frequencies(m::GY94) = m.cache.pi
rate_matrix(m::GY94) = m.cache.Q
transition_matrix!(P::AbstractMatrix{Float64}, m::GY94, t::Real) = transition_matrix!(P, m.cache, t)
transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::GY94, t::Real) =
    transition_and_derivative!(P, dP, m.cache, t)

# ------------------------------------------------------------------------------
# EmpiricalCodonModel (ECM-style multi-nucleotide + omega scaling)
# ------------------------------------------------------------------------------

"""
    EmpiricalCodonModel(S::AbstractMatrix{<:Real}, codon_freqs::AbstractVector{<:Real};
                        omega::Real = 1.0, alphabet::CodonAlphabet = CodonAlphabet())

Empirical / multi-nucleotide codon substitution model (Kosiol et al. 2007 ECM
paradigm) constructed from a symmetric exchangeability matrix `S` and codon
frequencies `codon_freqs`, with optional `omega` scaling of nonsynonymous pairs.
"""
struct EmpiricalCodonModel <: AbstractSubstitutionModel
    omega::Float64
    alphabet::CodonAlphabet
    cache::ReversibleEigenCache
end

function EmpiricalCodonModel(
    S_in::AbstractMatrix{<:Real},
    codon_freqs_in::AbstractVector{<:Real};
    omega::Real = 1.0,
    alphabet::CodonAlphabet = CodonAlphabet()
)
    omega > 0 || error("EmpiricalCodonModel omega must be > 0")
    ns = nstates(alphabet)
    size(S_in) == (ns, ns) || error("Exchangeability matrix must be $ns × $ns")
    S = Matrix{Float64}(S_in)
    if omega != 1.0
        @inbounds for i in 1:ns, j in 1:ns
            if i != j && alphabet.codon_to_aa[i] != alphabet.codon_to_aa[j]
                S[i, j] *= Float64(omega)
            end
        end
    end
    cache = build_reversible_cache(S, codon_freqs_in)
    return EmpiricalCodonModel(Float64(omega), alphabet, cache)
end

"""
    ECM_default(; omega::Real = 1.0, kappa::Real = 2.0, double_rate::Real = 0.05,
                triple_rate::Real = 0.005, codon_freqs = nothing,
                alphabet::CodonAlphabet = CodonAlphabet()) -> EmpiricalCodonModel

Convenience multi-nucleotide codon model allowing simultaneous double and triple
nucleotide substitutions (Kosiol et al. / Muse-Gaut multi-hit extension).
"""
function ECM_default(;
    omega::Real = 1.0,
    kappa::Real = 2.0,
    double_rate::Real = 0.05,
    triple_rate::Real = 0.005,
    codon_freqs::Union{Nothing, AbstractVector{<:Real}} = nothing,
    alphabet::CodonAlphabet = CodonAlphabet()
)
    ns = nstates(alphabet)
    pi_c = codon_freqs === nothing ? fill(1.0 / ns, ns) : Float64.(codon_freqs)
    S = zeros(Float64, ns, ns)
    @inbounds for i in 1:(ns - 1), j in (i + 1):ns
        ndiff = 0
        nts = 0
        for p in 1:3
            ni = alphabet.codon_nuc[p, i]
            nj = alphabet.codon_nuc[p, j]
            if ni != nj
                ndiff += 1
                is_transition(ni, nj) && (nts += 1)
            end
        end
        base = ndiff == 1 ? 1.0 : (ndiff == 2 ? Float64(double_rate) : Float64(triple_rate))
        s_val = base * (Float64(kappa)^nts)
        S[i, j] = s_val
        S[j, i] = s_val
    end
    return EmpiricalCodonModel(S, pi_c; omega=omega, alphabet=alphabet)
end

alphabet(m::EmpiricalCodonModel) = m.alphabet
frequencies(m::EmpiricalCodonModel) = m.cache.pi
rate_matrix(m::EmpiricalCodonModel) = m.cache.Q
transition_matrix!(P::AbstractMatrix{Float64}, m::EmpiricalCodonModel, t::Real) = transition_matrix!(P, m.cache, t)
transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::EmpiricalCodonModel, t::Real) =
    transition_and_derivative!(P, dP, m.cache, t)

"""
    f3x4_codon_frequencies(aln::SiteAlignment{CodonAlphabet}; pseudocount=1e-6) -> Vector{Float64}

Compute F3x4 sense-codon equilibrium frequencies from position-specific
nucleotide frequencies at codon positions 1, 2, and 3 in `aln`.
"""
function f3x4_codon_frequencies(aln::SiteAlignment{CodonAlphabet}; pseudocount::Float64 = 1e-6)
    a = aln.alphabet
    nf = fill(pseudocount, 3, 4)
    pats = aln.patterns
    for p in 1:pats.npatterns
        w = pats.weights[p]
        for t in 1:length(pats.taxa)
            s = pats.tip_states[p, t]
            if s > 0
                nf[1, a.codon_nuc[1, s]] += w
                nf[2, a.codon_nuc[2, s]] += w
                nf[3, a.codon_nuc[3, s]] += w
            end
        end
    end
    for pos in 1:3
        nf[pos, :] ./= sum(nf[pos, :])
    end
    ns = nstates(a)
    pi_c = [nf[1, a.codon_nuc[1, i]] * nf[2, a.codon_nuc[2, i]] * nf[3, a.codon_nuc[3, i]] for i in 1:ns]
    pi_c ./= sum(pi_c)
    return pi_c
end
