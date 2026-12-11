# ==============================================================================
# src/models/substitution/mixture.jl
# Finite mixture substitution models (profile mixtures, codon M2a/M3 site
# classes, heterogeneous substitution matrices).
# ==============================================================================

"""
    MixtureSubstitutionModel

Finite mixture of `K` substitution models sharing the same alphabet, with
mixture weights `weights` (`sum(weights) == 1`) and optional per-component rate
multipliers `rates` (defaults to `ones(K)`).

Enables profile mixture models (e.g. CAT/C10-style heterogeneous stationary
frequencies) and codon site-selection mixtures (e.g. M2a/M3 heterogeneous `ω`
classes).
"""
struct MixtureSubstitutionModel{A<:AbstractAlphabet} <: AbstractSubstitutionModel
    alphabet::A
    components::Vector{AbstractSubstitutionModel}
    weights::Vector{Float64}
    rates::Vector{Float64}
end

function MixtureSubstitutionModel(
    components::AbstractVector{<:AbstractSubstitutionModel},
    weights_in::AbstractVector{<:Real};
    rates_in::Union{Nothing, AbstractVector{<:Real}} = nothing
)
    isempty(components) && error("MixtureSubstitutionModel requires at least one component")
    length(components) == length(weights_in) || error("Number of components must match length(weights)")
    w = Float64.(weights_in)
    all(>(0.0), w) || error("Mixture weights must be strictly positive")
    w ./= sum(w)

    a0 = alphabet(components[1])
    for c in components[2:end]
        alphabet(c) == a0 || error("All mixture components must share the same alphabet")
    end

    r = rates_in === nothing ? ones(Float64, length(components)) : Float64.(rates_in)
    length(r) == length(components) || error("rates length must match components")
    comps = AbstractSubstitutionModel[c for c in components]
    return MixtureSubstitutionModel{typeof(a0)}(a0, comps, w, r)
end

alphabet(m::MixtureSubstitutionModel) = m.alphabet
Distributions.ncomponents(m::MixtureSubstitutionModel) = length(m.components)
frequencies(m::MixtureSubstitutionModel) = sum(m.weights[k] .* frequencies(m.components[k]) for k in 1:ncomponents(m))
rate_matrix(m::MixtureSubstitutionModel) = sum(m.weights[k] * m.rates[k] .* rate_matrix(m.components[k]) for k in 1:ncomponents(m))
