# ==============================================================================
# src/models/clocks/clocks.jl
# Molecular clock models mapping time-tree branch lengths to expected
# substitutions per site: NoClock, StrictClock, UncorrelatedRelaxedClock
# (UCLN / UCED), and LocalClock.
# ==============================================================================

"""
    AbstractClockModel

Abstract supertype for molecular clock models that convert branch time lengths
into expected substitutions per site `subs[u] = r_u * branch_length[u]`.
"""
abstract type AbstractClockModel end

"""
    NoClock()

Identity clock for `UnrootedTree` where branch lengths are already measured in
expected substitutions per site.
"""
struct NoClock <: AbstractClockModel end

function branch_substitutions!(subs::AbstractVector{Float64}, ::NoClock, tree::AbstractPhyloTree)
    copyto!(subs, tree.branch_length)
    subs[root_node(tree)] = 0.0
    return subs
end

function branch_rate(::NoClock, ::Int)
    return 1.0
end

"""
    StrictClock(rate::Real)

Strict molecular clock with uniform substitution rate `rate > 0` across all
branches of a [`TimeTree`](@ref).
"""
struct StrictClock <: AbstractClockModel
    rate::Float64
    function StrictClock(rate::Real)
        rate > 0 || error("StrictClock rate must be > 0")
        return new(Float64(rate))
    end
end

@inline branch_rate(c::StrictClock, ::Int) = c.rate

function branch_substitutions!(subs::AbstractVector{Float64}, c::StrictClock, tree::AbstractPhyloTree)
    r = root_node(tree)
    rate = c.rate
    @inbounds for u in 1:ntotal_nodes(tree)
        subs[u] = (u == r) ? 0.0 : rate * tree.branch_length[u]
    end
    return subs
end

"""
    UncorrelatedRelaxedClock(branch_rates::Vector{Float64}, dist::UnivariateDistribution)

Uncorrelated relaxed molecular clock (Drummond et al. 2006) assigning an
independent rate `branch_rates[u] > 0` to each non-root branch `u`, drawn from
`dist` (e.g., `LogNormal` for UCLN or `Exponential` for UCED).
"""
struct UncorrelatedRelaxedClock{D<:UnivariateDistribution} <: AbstractClockModel
    branch_rates::Vector{Float64}
    dist::D
    function UncorrelatedRelaxedClock(rates::AbstractVector{<:Real}, dist::D) where {D<:UnivariateDistribution}
        r = Float64.(rates)
        all(>=(0.0), r) || error("Branch rates must be non-negative")
        return new{D}(r, dist)
    end
end

"""Construct an Uncorrelated LogNormal (UCLN) relaxed clock parameterized by mean rate `mean_rate` and log-std `sigma`."""
function UCLNClock(branch_rates::AbstractVector{<:Real}, mean_rate::Real, sigma::Real)
    mean_rate > 0 && sigma > 0 || error("UCLN mean_rate and sigma must be > 0")
    mu = log(Float64(mean_rate)) - 0.5 * Float64(sigma)^2
    return UncorrelatedRelaxedClock(branch_rates, LogNormal(mu, Float64(sigma)))
end

"""Construct an Uncorrelated Exponential (UCED) relaxed clock with mean rate `mean_rate`."""
function UCEDClock(branch_rates::AbstractVector{<:Real}, mean_rate::Real)
    mean_rate > 0 || error("UCED mean_rate must be > 0")
    return UncorrelatedRelaxedClock(branch_rates, Exponential(Float64(mean_rate)))
end

@inline branch_rate(c::UncorrelatedRelaxedClock, u::Int) = @inbounds c.branch_rates[u]

function branch_substitutions!(subs::AbstractVector{Float64}, c::UncorrelatedRelaxedClock, tree::AbstractPhyloTree)
    r = root_node(tree)
    @inbounds for u in 1:ntotal_nodes(tree)
        subs[u] = (u == r) ? 0.0 : c.branch_rates[u] * tree.branch_length[u]
    end
    return subs
end

"""
    BranchRatePrior(dist::UnivariateDistribution, ntot::Int, root_idx::Int)

Exact `2n - 2` independent branch-rate prior distribution over a `ntot`-length
`branch_rates` vector that skips the unused `root_idx` slot (matching BEAST's
relaxed-clock branch-rate prior without ghost-slot bias on hyperparameters).
"""
struct BranchRatePrior{D<:UnivariateDistribution} <: ContinuousMultivariateDistribution
    dist::D
    ntot::Int
    root_idx::Int
end
Base.length(p::BranchRatePrior) = p.ntot
function Distributions._logpdf(p::BranchRatePrior, x::AbstractVector{<:Real})
    s = 0.0
    @inbounds for u in 1:p.ntot
        u == p.root_idx && continue
        xu = x[u]
        xu > 0.0 || return -Inf
        s += logpdf(p.dist, xu)
    end
    return s
end

"""Log-prior density of all non-root branch rates under `c.dist`."""
function clock_logprior(c::UncorrelatedRelaxedClock, tree::AbstractPhyloTree)
    r = root_node(tree)
    lp = 0.0
    @inbounds for u in 1:ntotal_nodes(tree)
        u == r && continue
        ru = c.branch_rates[u]
        ru > 0.0 || return -Inf
        lp += logpdf(c.dist, ru)
    end
    return lp
end
clock_logprior(::AbstractClockModel, ::AbstractPhyloTree) = 0.0

"""
    LocalClock(base_rate::Real, clade_multipliers::Dict{Int, Float64})

Local molecular clock assigning `base_rate` at the root and multiplying rates
by `clade_multipliers[u]` on the branch leading to node `u` and its entire
descendant subtree.
"""
struct LocalClock <: AbstractClockModel
    base_rate::Float64
    clade_multipliers::Dict{Int, Float64}
    function LocalClock(base_rate::Real, clade_multipliers::Dict{Int, Float64} = Dict{Int, Float64}())
        base_rate > 0 || error("LocalClock base_rate must be > 0")
        all(>(0.0), values(clade_multipliers)) || error("LocalClock multipliers must be > 0")
        return new(Float64(base_rate), copy(clade_multipliers))
    end
end

function effective_branch_rates(c::LocalClock, tree::AbstractPhyloTree)
    ntot = ntotal_nodes(tree)
    rates = fill(c.base_rate, ntot)
    for u in preorder_nodes(tree)
        p = tree.parent[u]
        base = p == 0 ? c.base_rate : rates[p]
        mult = get(c.clade_multipliers, u, 1.0)
        rates[u] = base * mult
    end
    return rates
end

function branch_substitutions!(subs::AbstractVector{Float64}, c::LocalClock, tree::AbstractPhyloTree)
    r = root_node(tree)
    ntot = ntotal_nodes(tree)
    if isempty(c.clade_multipliers)
        br = c.base_rate
        @inbounds for u in 1:ntot
            subs[u] = (u == r) ? 0.0 : br * tree.branch_length[u]
        end
        return subs
    end
    # Zero-Dict-when-absent iterative preorder propagation into subs (storing effective rate temporarily)
    # Using a tiny local stack of size <= ntot; wait: avoid allocations by storing rates directly in subs then scaling by branch_length!
    stack = Int[r]
    @inbounds subs[r] = c.base_rate * get(c.clade_multipliers, r, 1.0)
    @inbounds while !isempty(stack)
        u = pop!(stack)
        ru = subs[u]
        for ch in tree.children[u]
            subs[ch] = ru * get(c.clade_multipliers, ch, 1.0)
            push!(stack, ch)
        end
    end
    @inbounds for u in 1:ntot
        subs[u] = (u == r) ? 0.0 : subs[u] * tree.branch_length[u]
    end
    return subs
end

function branch_substitutions(clock::AbstractClockModel, tree::AbstractPhyloTree)
    subs = Vector{Float64}(undef, ntotal_nodes(tree))
    return branch_substitutions!(subs, clock, tree)
end
