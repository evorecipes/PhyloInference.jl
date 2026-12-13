# ==============================================================================
# src/models/rhas/rhas.jl
# Rate Heterogeneity Across Sites (RHAS):
# UniformRates, DiscreteGamma (+G, Yang 1994), InvariantSites (+I),
# GammaInvariant (+I+G), and FreeRate (+R, Soubrier et al. 2012).
# ==============================================================================

"""
    AbstractRateModel

Abstract supertype for across-site rate heterogeneity (RHAS) models.
Provides `ncategories(r)`, `category_rates(r)`, and `category_weights(r)`.
"""
abstract type AbstractRateModel end

const _UNIFORM_ONE = Float64[1.0]

"""
    UniformRates()

Homogeneous rate across all sites (1 category with rate 1.0 and weight 1.0).
"""
struct UniformRates <: AbstractRateModel end

Distributions.ncategories(::UniformRates) = 1
category_rates(::UniformRates) = copy(_UNIFORM_ONE)
category_weights(::UniformRates) = copy(_UNIFORM_ONE)

"""
    DiscreteGamma(alpha::Real, ncat::Int = 4; method::Symbol = :mean)

Yang (1994) discretized Gamma (`+G`) rate heterogeneity model with shape = rate
= `alpha > 0` and `ncat` equal-probability categories whose mean rate is 1.0.
`method = :mean` uses exact category conditional means via the incomplete gamma
function; `method = :median` uses category medians normalized to mean 1.0.
"""
struct DiscreteGamma <: AbstractRateModel
    alpha::Float64
    ncat::Int
    rates::Vector{Float64}
    weights::Vector{Float64}
end

function DiscreteGamma(alpha_in::Real, ncat::Int = 4; method::Symbol = :mean)
    alpha = Float64(alpha_in)
    alpha > 0 || error("DiscreteGamma alpha must be > 0")
    ncat >= 1 || error("DiscreteGamma ncat must be >= 1")
    if ncat == 1
        return DiscreteGamma(alpha, 1, [1.0], [1.0])
    end

    g = Gamma(alpha, 1.0 / alpha) # mean = 1.0, var = 1/alpha
    w = fill(1.0 / ncat, ncat)
    rates = Vector{Float64}(undef, ncat)

    if method == :median
        for k in 1:ncat
            q = (k - 0.5) / ncat
            rates[k] = quantile(g, q)
        end
        rates ./= mean(rates)
    elseif method == :mean
        # Yang (1994) Eq. (10): conditional mean in quantile bin [a_{k-1}, a_k]
        # E[X | a < X < b] = (P(alpha+1, alpha*b) - P(alpha+1, alpha*a)) / (1/ncat)
        cutpoints = Vector{Float64}(undef, ncat + 1)
        cutpoints[1] = 0.0
        for k in 1:(ncat - 1)
            cutpoints[k + 1] = quantile(g, k / ncat)
        end
        cutpoints[ncat + 1] = Inf

        g_plus = Gamma(alpha + 1.0, 1.0 / alpha)
        cdfs = Vector{Float64}(undef, ncat + 1)
        cdfs[1] = 0.0
        for k in 2:ncat
            cdfs[k] = cdf(g_plus, cutpoints[k])
        end
        cdfs[ncat + 1] = 1.0
        for k in 1:ncat
            rates[k] = ncat * (cdfs[k + 1] - cdfs[k])
        end
        # Guard against extreme numerical alpha
        s = sum(rates)
        if s > 0.0
            rates .*= (ncat / s)
        end
    else
        error("DiscreteGamma method must be :mean or :median, got :$method")
    end

    return DiscreteGamma(alpha, ncat, rates, w)
end

Distributions.ncategories(r::DiscreteGamma) = r.ncat
category_rates(r::DiscreteGamma) = r.rates
category_weights(r::DiscreteGamma) = r.weights

"""
    InvariantSites(pinv::Real; normalize_mean::Bool = true)

Proportion of invariant sites (`+I`) with `0 <= pinv < 1`. Category 1 has rate
`0.0` (weight `pinv`) and category 2 has rate `1/(1 - pinv)` (if `normalize_mean=true`)
or `1.0` (weight `1 - pinv`).
"""
struct InvariantSites <: AbstractRateModel
    pinv::Float64
    rates::Vector{Float64}
    weights::Vector{Float64}
    function InvariantSites(pinv_in::Real; normalize_mean::Bool = true)
        p = Float64(pinv_in)
        (0.0 <= p < 1.0) || error("InvariantSites pinv must satisfy 0 <= pinv < 1")
        r_var = normalize_mean ? 1.0 / (1.0 - p) : 1.0
        return new(p, [0.0, r_var], [p, 1.0 - p])
    end
end

Distributions.ncategories(::InvariantSites) = 2
category_rates(r::InvariantSites) = r.rates
category_weights(r::InvariantSites) = r.weights

"""
    GammaInvariant(alpha::Real, pinv::Real, ncat::Int = 4; normalize_mean::Bool = true)

Combined discrete Gamma + invariant sites (`+I+G`) model with `ncat + 1` rate
categories (category 1 is invariant with rate 0 and weight `pinv`; categories
`2:(ncat+1)` are Gamma categories with total weight `1 - pinv`).
"""
struct GammaInvariant <: AbstractRateModel
    alpha::Float64
    pinv::Float64
    ncat_gamma::Int
    rates::Vector{Float64}
    weights::Vector{Float64}
end

function GammaInvariant(alpha::Real, pinv_in::Real, ncat::Int = 4; normalize_mean::Bool = true, method::Symbol = :mean)
    p = Float64(pinv_in)
    (0.0 <= p < 1.0) || error("GammaInvariant pinv must satisfy 0 <= pinv < 1")
    dg = DiscreteGamma(alpha, ncat; method=method)
    scale = normalize_mean ? 1.0 / (1.0 - p) : 1.0
    rates = vcat(0.0, dg.rates .* scale)
    weights = vcat(p, dg.weights .* (1.0 - p))
    return GammaInvariant(Float64(alpha), p, ncat, rates, weights)
end

Distributions.ncategories(r::GammaInvariant) = r.ncat_gamma + 1
category_rates(r::GammaInvariant) = r.rates
category_weights(r::GammaInvariant) = r.weights

"""
    FreeRate(rates::AbstractVector{<:Real}, weights::AbstractVector{<:Real};
             normalize_mean::Bool = true)

Soubrier et al. (2012) FreeRate (`+R`) model with `K` arbitrary non-negative
category rates and positive mixture weights (normalized so `sum(weights) == 1`
and `sum(weights .* rates) == 1` when `normalize_mean=true`).
"""
struct FreeRate <: AbstractRateModel
    rates::Vector{Float64}
    weights::Vector{Float64}
    function FreeRate(rates_in::AbstractVector{<:Real}, weights_in::AbstractVector{<:Real}; normalize_mean::Bool = true)
        length(rates_in) == length(weights_in) || error("FreeRate rates and weights must have equal length")
        !isempty(rates_in) || error("FreeRate requires at least one category")
        r = Float64.(rates_in)
        w = Float64.(weights_in)
        all(>=(0.0), r) || error("FreeRate rates must be >= 0")
        all(>(0.0), w) || error("FreeRate weights must be > 0")
        w ./= sum(w)
        if normalize_mean
            m = dot(w, r)
            m > 0.0 || error("FreeRate mean rate must be > 0")
            r ./= m
        end
        return new(r, w)
    end
end

Distributions.ncategories(r::FreeRate) = length(r.rates)
category_rates(r::FreeRate) = r.rates
category_weights(r::FreeRate) = r.weights
