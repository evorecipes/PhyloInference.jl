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
    T = promote_type(Float64, eltype(x), typeof(first(params(p.dist))))
    s = zero(T)
    @inbounds for u in 1:p.ntot
        u == p.root_idx && continue
        xu = x[u]
        ForwardDiff.value(xu) > 0.0 || return T(-Inf)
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

"""
    AutocorrelatedBMClock(root_rate, branch_rates, sigma; log_mean_drift = false) <: AbstractClockModel

Thorne-Kishino geometric Brownian motion autocorrelated relaxed molecular clock.
Each node `u` carries an instantaneous rate `r_u = branch_rates[u] > 0` (`r_root = root_rate`),
evolving along each branch `(p -> u)` of duration `t_u` as:
`log(r_u) | log(r_p) ~ Normal(log(r_p) - drift, sigma^2 * t_u)`, where `drift = 0.5 * sigma^2 * t_u`
if `log_mean_drift = true` (martingale mean-preserving) or `0` otherwise.
The effective rate on branch `(p -> u)` is the arithmetic midpoint `0.5 * (r_p + r_u)`.
"""
struct AutocorrelatedBMClock{T<:Real} <: AbstractClockModel
    root_rate::T
    branch_rates::Vector{T}
    sigma::T
    log_mean_drift::Bool
    function AutocorrelatedBMClock(
        root_rate::Real,
        branch_rates::AbstractVector{<:Real},
        sigma::Real;
        log_mean_drift::Bool = false
    )
        root_rate > 0 || error("AutocorrelatedBMClock root_rate must be > 0")
        sigma > 0 || error("AutocorrelatedBMClock sigma must be > 0")
        T = promote_type(typeof(float(root_rate)), eltype(float.(branch_rates)), typeof(float(sigma)))
        br = T.(branch_rates)
        all(>(zero(T)), br) || error("AutocorrelatedBMClock branch_rates must be > 0")
        return new{T}(T(root_rate), br, T(sigma), log_mean_drift)
    end
end

@inline function branch_rate(c::AutocorrelatedBMClock, u::Int, tree::AbstractPhyloTree)
    p = tree.parent[u]
    p == 0 && return c.root_rate
    rp = (p == root_node(tree)) ? c.root_rate : c.branch_rates[p]
    return 0.5 * (rp + c.branch_rates[u])
end

function branch_substitutions!(subs::AbstractVector{Float64}, c::AutocorrelatedBMClock, tree::AbstractPhyloTree)
    r = root_node(tree)
    ntot = ntotal_nodes(tree)
    rr = Float64(c.root_rate)
    br = c.branch_rates
    @inbounds for u in 1:ntot
        if u == r
            subs[u] = 0.0
        else
            p = tree.parent[u]
            rp = (p == r) ? rr : Float64(br[p])
            ru = Float64(br[u])
            subs[u] = 0.5 * (rp + ru) * tree.branch_length[u]
        end
    end
    return subs
end

function clock_logprior(c::AutocorrelatedBMClock{T}, tree::AbstractPhyloTree) where {T}
    r = root_node(tree)
    ntot = ntotal_nodes(tree)
    sig2 = c.sigma * c.sigma
    log2pi = T(log(2.0 * pi))
    lp = zero(T)
    @inbounds for u in 1:ntot
        u == r && continue
        dt = T(tree.branch_length[u])
        dt > zero(T) || return T(-Inf)
        p = tree.parent[u]
        rp = (p == r) ? c.root_rate : c.branch_rates[p]
        ru = c.branch_rates[u]
        (rp > zero(T) && ru > zero(T)) || return T(-Inf)
        v = sig2 * dt
        drift = c.log_mean_drift ? (T(0.5) * v) : zero(T)
        diff = log(ru) - (log(rp) - drift)
        # Log-normal density on r_u: -log(r_u) - 0.5*log(2*pi*v) - diff^2/(2*v)
        lp += -log(ru) - T(0.5) * (log2pi + log(v)) - (diff * diff) / (2 * v)
    end
    return lp
end

"""
    AutocorrelatedBMClockPrior(tree, root_rate, sigma; log_mean_drift = false)

Thorne–Kishino geometric Brownian motion multivariate prior over the `ntotal_nodes(tree)`
node-rate vector `branch_rates` (skipping the unused `root_node(tree)` slot, where `root_rate`
anchors the diffusion):
`log(r_u) | log(r_p) ~ Normal(log(r_p) - drift, sigma^2 * t_u)`.

Supports automatic tree-structured non-centered parameterization (NCP) and exact \$O(N)\$
reverse-mode gradients w.r.t. branch increments, `(root_rate, sigma)`, and all internal
node heights inside `ContinuousBlockLogDensity` and `NUTSOperator`.
"""
struct AutocorrelatedBMClockPrior{TR<:AbstractPhyloTree, T<:Real} <: ContinuousMultivariateDistribution
    tree::TR
    root_rate::T
    sigma::T
    log_mean_drift::Bool
    function AutocorrelatedBMClockPrior(
        tree::TR,
        root_rate::Real,
        sigma::Real;
        log_mean_drift::Bool = false
    ) where {TR<:AbstractPhyloTree}
        T = promote_type(Float64, typeof(root_rate), typeof(sigma))
        return new{TR, T}(tree, T(root_rate), T(sigma), log_mean_drift)
    end
end

Base.length(p::AutocorrelatedBMClockPrior) = ntotal_nodes(p.tree)

function Distributions._logpdf(p::AutocorrelatedBMClockPrior{TR, T}, x::AbstractVector{<:Real}) where {TR, T}
    tr = p.tree
    r = root_node(tr)
    ntot = ntotal_nodes(tr)
    length(x) == ntot || return float(promote_type(T, eltype(x)))(-Inf)
    ForwardDiff.value(p.root_rate) > 0.0 && ForwardDiff.value(p.sigma) > 0.0 ||
        return float(promote_type(T, eltype(x)))(-Inf)
    RT = promote_type(Float64, T, eltype(x))
    sig2 = RT(p.sigma) * RT(p.sigma)
    log2pi = RT(log(2.0 * pi))
    lp = zero(RT)
    @inbounds for u in 1:ntot
        u == r && continue
        dt = RT(tr.branch_length[u])
        ForwardDiff.value(dt) > 0.0 || return RT(-Inf)
        par = tr.parent[u]
        rp = (par == r) ? RT(p.root_rate) : RT(x[par])
        ru = RT(x[u])
        (ForwardDiff.value(rp) > 0.0 && ForwardDiff.value(ru) > 0.0) || return RT(-Inf)
        v = sig2 * dt
        drift = p.log_mean_drift ? (RT(0.5) * v) : zero(RT)
        diff = log(ru) - (log(rp) - drift)
        lp += -log(ru) - RT(0.5) * (log2pi + log(v)) - (diff * diff) / (2 * v)
    end
    return lp
end

function Distributions._rand!(rng::AbstractRNG, p::AutocorrelatedBMClockPrior, x::AbstractVector{Float64})
    tr = p.tree
    r = root_node(tr)
    rr = Float64(ForwardDiff.value(p.root_rate))
    sig = Float64(ForwardDiff.value(p.sigma))
    x[r] = 1.0
    stack = Int[]
    for ch in tr.children[r]
        push!(stack, ch)
    end
    while !isempty(stack)
        u = pop!(stack)
        par = tr.parent[u]
        rp = (par == r) ? rr : x[par]
        dt = max(Float64(tr.branch_length[u]), 1e-12)
        drift = p.log_mean_drift ? (0.5 * sig * sig * dt) : 0.0
        x[u] = exp(clamp(log(max(rp, 1e-300)) - drift + sig * sqrt(dt) * randn(rng), -30.0, 15.0))
        for ch in tr.children[u]
            push!(stack, ch)
        end
    end
    return x
end
