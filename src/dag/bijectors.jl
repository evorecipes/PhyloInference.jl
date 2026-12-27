# ==============================================================================
# src/dag/bijectors.jl
# Smooth unconstrained bijectors with exact log-abs-det-Jacobians and O(N)
# reverse-mode gradient pullbacks for HMC/NUTS and L-BFGS optimization:
# - IdentityBijector (R <-> R)
# - LogBijector ((0, Inf) <-> R)
# - LogitBijector ((a, b) <-> R)
# - SimplexBijector (K-simplex <-> R^{K-1}, Stan stick-breaking)
# - PositiveVectorBijector ((0, Inf)^K <-> R^K)
# - TimeTreeHeightBijector (ordered internal node heights <-> R^{ninternal})
# ==============================================================================

abstract type AbstractBijector end

"""Unconstrained dimension of a bijector."""
function unconstrained_dim end

# ------------------------------------------------------------------------------
# Scalar Bijectors
# ------------------------------------------------------------------------------

struct IdentityBijector <: AbstractBijector end
unconstrained_dim(::IdentityBijector) = 1
to_constrained(::IdentityBijector, z::AbstractVector{<:Real}, off::Int) = z[off]
to_unconstrained!(z::AbstractVector{Float64}, off::Int, ::IdentityBijector, x::Real) = (z[off] = Float64(x); off + 1)
logabsdetjac(::IdentityBijector, z::AbstractVector{T}, ::Int) where {T<:Real} = zero(float(zero(T)))

struct LogBijector <: AbstractBijector end
unconstrained_dim(::LogBijector) = 1
to_constrained(::LogBijector, z::AbstractVector{<:Real}, off::Int) = exp(clamp(z[off], -30.0, 30.0))
to_unconstrained!(z::AbstractVector{Float64}, off::Int, ::LogBijector, x::Real) = (z[off] = log(max(Float64(x), 1e-14)); off + 1)
logabsdetjac(::LogBijector, z::AbstractVector{<:Real}, off::Int) = clamp(z[off], -30.0, 30.0)

struct LogitBijector <: AbstractBijector
    a::Float64
    b::Float64
end
unconstrained_dim(::LogitBijector) = 1
@inline _sigmoid(u::T) where {T<:Real} = ForwardDiff.value(u) >= 0.0 ? one(u) / (one(u) + exp(-u)) : (e = exp(u); e / (one(u) + e))
@inline _log_sigmoid(u::T) where {T<:Real} = -log1pexp(-u)

function to_constrained(bj::LogitBijector, z::AbstractVector{<:Real}, off::Int)
    s = _sigmoid(clamp(z[off], -25.0, 25.0))
    return bj.a + (bj.b - bj.a) * s
end

function to_unconstrained!(z::AbstractVector{Float64}, off::Int, bj::LogitBijector, x::Real)
    p = clamp((Float64(x) - bj.a) / (bj.b - bj.a), 1e-12, 1.0 - 1e-12)
    z[off] = log(p / (1.0 - p))
    return off + 1
end

function logabsdetjac(bj::LogitBijector, z::AbstractVector{<:Real}, off::Int)
    u = clamp(z[off], -25.0, 25.0)
    return log(bj.b - bj.a) + _log_sigmoid(u) + _log_sigmoid(-u)
end

# ------------------------------------------------------------------------------
# Positive Vector Bijector
# ------------------------------------------------------------------------------

struct PositiveVectorBijector <: AbstractBijector
    k::Int
end
unconstrained_dim(bj::PositiveVectorBijector) = bj.k

function to_constrained(bj::PositiveVectorBijector, z::AbstractVector{T}, off::Int) where {T<:Real}
    Tf = typeof(float(zero(T)))
    x = Vector{Tf}(undef, bj.k)
    @inbounds for i in 1:bj.k
        x[i] = exp(clamp(z[off + i - 1], -30.0, 30.0))
    end
    return x
end

function to_unconstrained!(z::AbstractVector{Float64}, off::Int, bj::PositiveVectorBijector, x::AbstractVector{<:Real})
    @inbounds for i in 1:bj.k
        z[off + i - 1] = log(max(Float64(x[i]), 1e-14))
    end
    return off + bj.k
end

function logabsdetjac(bj::PositiveVectorBijector, z::AbstractVector{T}, off::Int) where {T<:Real}
    s = zero(float(zero(T)))
    @inbounds for i in 1:bj.k
        s += clamp(z[off + i - 1], -30.0, 30.0)
    end
    return s
end

# ------------------------------------------------------------------------------
# Identity Vector Bijector & Relaxed-Clock BranchRateBijector (skips root_idx)
# ------------------------------------------------------------------------------

struct IdentityVectorBijector <: AbstractBijector
    k::Int
end
unconstrained_dim(bj::IdentityVectorBijector) = bj.k
function to_constrained(bj::IdentityVectorBijector, z::AbstractVector{T}, off::Int) where {T<:Real}
    Tf = typeof(float(zero(T)))
    x = Vector{Tf}(undef, bj.k)
    @inbounds for i in 1:bj.k
        x[i] = Tf(z[off + i - 1])
    end
    return x
end
function to_unconstrained!(z::AbstractVector{Float64}, off::Int, bj::IdentityVectorBijector, x::AbstractVector{<:Real})
    @inbounds for i in 1:bj.k
        z[off + i - 1] = Float64(x[i])
    end
    return off + bj.k
end
logabsdetjac(::IdentityVectorBijector, ::AbstractVector{T}, ::Int) where {T<:Real} = zero(float(zero(T)))

"""
    BranchRateBijector(ntot::Int, root_idx::Int)

Smooth positive log-bijector mapping `R^{ntot - 1} <-> (0, ∞)^{ntot}` that skips
the unused `root_idx` slot (fixing `x[root_idx] = 1.0`), eliminating ghost
zero-gradient dimensions for relaxed-clock HMC/NUTS (`BranchRatePrior`).
"""
struct BranchRateBijector <: AbstractBijector
    ntot::Int
    root_idx::Int
end
unconstrained_dim(bj::BranchRateBijector) = bj.ntot - 1

function to_constrained(bj::BranchRateBijector, z::AbstractVector{T}, off::Int) where {T<:Real}
    Tf = typeof(float(zero(T)))
    x = Vector{Tf}(undef, bj.ntot)
    k = 0
    @inbounds for u in 1:bj.ntot
        if u == bj.root_idx
            x[u] = one(Tf)
        else
            x[u] = exp(clamp(z[off + k], -30.0, 30.0))
            k += 1
        end
    end
    return x
end

function to_unconstrained!(z::AbstractVector{Float64}, off::Int, bj::BranchRateBijector, x::AbstractVector{<:Real})
    k = 0
    @inbounds for u in 1:bj.ntot
        u == bj.root_idx && continue
        z[off + k] = log(max(Float64(x[u]), 1e-14))
        k += 1
    end
    return off + bj.ntot - 1
end

function logabsdetjac(bj::BranchRateBijector, z::AbstractVector{T}, off::Int) where {T<:Real}
    s = zero(float(zero(T)))
    n = bj.ntot - 1
    @inbounds for i in 0:(n - 1)
        s += clamp(z[off + i], -30.0, 30.0)
    end
    return s
end

# ------------------------------------------------------------------------------
# Simplex Bijector (Stan Stick-Breaking Transform: R^{K-1} <-> Δ^{K-1})
# ------------------------------------------------------------------------------

struct SimplexBijector <: AbstractBijector
    k::Int # simplex dimension (unconstrained dim = k - 1)
end
unconstrained_dim(bj::SimplexBijector) = bj.k - 1

function to_constrained(bj::SimplexBijector, z::AbstractVector{T}, off::Int) where {T<:Real}
    K = bj.k
    Tf = typeof(float(zero(T)))
    x = Vector{Tf}(undef, K)
    rem = one(Tf)
    @inbounds for i in 1:(K - 1)
        u = clamp(z[off + i - 1], -20.0, 20.0) - log(K - i)
        pk = _sigmoid(u)
        xi = rem * pk
        x[i] = xi
        rem -= xi
    end
    x[K] = ForwardDiff.value(rem) > 1e-15 ? rem : Tf(1e-15)
    # Normalize cleanly for numerical safety
    s = sum(x)
    x ./= s
    return x
end

function to_unconstrained!(z::AbstractVector{Float64}, off::Int, bj::SimplexBijector, x::AbstractVector{<:Real})
    K = bj.k
    rem = 1.0
    @inbounds for i in 1:(K - 1)
        xi = clamp(Float64(x[i]), 1e-12, rem - 1e-12)
        pk = clamp(xi / rem, 1e-12, 1.0 - 1e-12)
        z[off + i - 1] = log(pk / (1.0 - pk)) + log(K - i)
        rem -= xi
    end
    return off + K - 1
end

function logabsdetjac(bj::SimplexBijector, z::AbstractVector{T}, off::Int) where {T<:Real}
    K = bj.k
    Tf = typeof(float(zero(T)))
    rem = one(Tf)
    lj = zero(Tf)
    @inbounds for i in 1:(K - 1)
        u = clamp(z[off + i - 1], -20.0, 20.0) - log(K - i)
        ls1 = _log_sigmoid(u)
        ls0 = _log_sigmoid(-u)
        lj += log(ForwardDiff.value(rem) > 1e-300 ? rem : Tf(1e-300)) + ls1 + ls0
        rem *= exp(ls0)
    end
    return lj
end

# ------------------------------------------------------------------------------
# TimeTree Internal Node-Height Bijector (Global C^∞ Diffeomorphism)
# Maps R^{ninternal} <-> valid ordered internal heights for fixed topology
# (handles both homochronous and heterochronous tip dates!)
# ------------------------------------------------------------------------------

"""
    TimeTreeHeightBijector

Global smooth diffeomorphism mapping unconstrained `z ∈ R^{ninternal}` to valid
strictly-ordered internal node heights on a fixed [`TimeTree`](@ref) topology:
- Root height: `h_r = lb[r] + exp(z_r)`
- Non-root internal node `u` with parent `p`: `h_u = lb[u] + (h_p - lb[u]) * σ(z_u)`
where `lb[u]` is the maximum descendant tip height of node `u`.

Provides exact log-abs-det-Jacobian and \$O(N)\$ reverse-mode gradient pullback.
"""
struct TimeTreeHeightBijector <: AbstractBijector
    ntips::Int
    ninternal::Int
    preorder_internals::Vector{Int}  # root first
    lower_bounds::Vector{Float64}    # lb[u] for all nodes 1:ntotal
    bar_h::Vector{Float64}           # reusable pullback scratch buffer (length ntotal)
    min_gap::Float64
end

function TimeTreeHeightBijector(tree::TimeTree; min_gap::Float64 = 1e-7)
    nt = ntips(tree)
    ni = ninternal(tree)
    ntot = ntotal_nodes(tree)
    # Compute descendant max tip height for every node in postorder
    lb = zeros(Float64, ntot)
    @inbounds for u in postorder_nodes(tree)
        if u <= nt
            lb[u] = tree.node_heights[u]
        else
            m = -Inf
            for c in tree.children[u]
                lc = lb[c]
                if lc > m; m = lc; end
            end
            lb[u] = m + min_gap
        end
    end
    pre_int = Vector{Int}(undef, ni)
    k = 0
    @inbounds for u in preorder_nodes(tree)
        if u > nt
            k += 1
            pre_int[k] = u
        end
    end
    return TimeTreeHeightBijector(nt, ni, pre_int, lb, Vector{Float64}(undef, ntot), min_gap)
end

unconstrained_dim(bj::TimeTreeHeightBijector) = bj.ninternal

"""Decode unconstrained `z` directly into `tree.node_heights` (synchronizing branch lengths) and return `log|det J|`."""
function decode_heights!(tree::TimeTree, bj::TimeTreeHeightBijector, z::AbstractVector{Float64}, off::Int = 1)
    r = bj.preorder_internals[1]
    zr = clamp(z[off], -25.0, 25.0)
    tree.node_heights[r] = bj.lower_bounds[r] + exp(zr)
    lj = zr

    @inbounds for idx in 2:bj.ninternal
        u = bj.preorder_internals[idx]
        p = tree.parent[u]
        zu = clamp(z[off + idx - 1], -20.0, 20.0)
        s = _sigmoid(zu)
        span = tree.node_heights[p] - bj.lower_bounds[u]
        tree.node_heights[u] = bj.lower_bounds[u] + span * s
        lj += log(max(span, 1e-300)) + _log_sigmoid(zu) + _log_sigmoid(-zu)
    end
    sync_branch_lengths!(tree)
    mark_all_dirty!(tree)
    return lj
end

"""Encode current `tree.node_heights` into unconstrained vector `z` starting at `off`."""
function encode_heights!(z::AbstractVector{Float64}, off::Int, bj::TimeTreeHeightBijector, tree::TimeTree)
    r = bj.preorder_internals[1]
    z[off] = log(max(tree.node_heights[r] - bj.lower_bounds[r], 1e-12))
    @inbounds for idx in 2:bj.ninternal
        u = bj.preorder_internals[idx]
        p = tree.parent[u]
        span = max(tree.node_heights[p] - bj.lower_bounds[u], 1e-12)
        s = clamp((tree.node_heights[u] - bj.lower_bounds[u]) / span, 1e-10, 1.0 - 1e-10)
        z[off + idx - 1] = log(s / (1.0 - s))
    end
    return off + bj.ninternal
end

"""
    pullback_heights!(grad_z, off, bj, tree, grad_h, z; include_jacobian::Bool = true)

Exact \$O(N)\$ reverse-mode pullback mapping `grad_h[u] = ∂logp/∂h_u` (plus
optional `∂log|det J|/∂z` when `include_jacobian=true`) into `grad_z[off : off+ninternal-1]`.
"""
function pullback_heights!(
    grad_z::AbstractVector{Float64},
    off::Int,
    bj::TimeTreeHeightBijector,
    tree::TimeTree,
    grad_h::AbstractVector{Float64},
    z::AbstractVector{Float64};
    include_jacobian::Bool = true
)
    bar_h = bj.bar_h
    copyto!(bar_h, 1, grad_h, 1, ntotal_nodes(tree))
    r = bj.preorder_internals[1]

    # Reverse of preorder is a valid postorder (children always visited before parents) — zero Dict!
    @inbounds for idx in bj.ninternal:-1:2
        u = bj.preorder_internals[idx]
        p = tree.parent[u]
        zu = clamp(z[off + idx - 1], -20.0, 20.0)
        s = _sigmoid(zu)
        span = max(tree.node_heights[p] - bj.lower_bounds[u], 1e-300)
        gz = bar_h[u] * span * s * (1.0 - s)
        if include_jacobian
            gz += (1.0 - 2.0 * s)
        end
        grad_z[off + idx - 1] = gz

        # Accumulate sensitivity into parent height h_p
        bar_h[p] += bar_h[u] * s
        if include_jacobian
            bar_h[p] += 1.0 / span
        end
    end

    # Root height: h_r = lb[r] + exp(z_r), log|J_r| = z_r
    hr_gap = tree.node_heights[r] - bj.lower_bounds[r]
    grad_z[off] = bar_h[r] * hr_gap + (include_jacobian ? 1.0 : 0.0)
    return grad_z
end

"""Infer default unconstrained bijector from a `Distributions.Distribution`."""
function default_bijector(d::Distribution)
    if d isa Dirichlet
        return SimplexBijector(length(d))
    elseif d isa BranchRatePrior
        return BranchRateBijector(d.ntot, d.root_idx)
    elseif d isa AutocorrelatedBMClockPrior
        return BranchRateBijector(ntotal_nodes(d.tree), root_node(d.tree))
    elseif d isa Distributions.Product
        if all(di -> minimum(di) == 0.0 && isinf(maximum(di)), d.v)
            return PositiveVectorBijector(length(d))
        else
            return IdentityVectorBijector(length(d))
        end
    elseif d isa Beta
        return LogitBijector(0.0, 1.0)
    elseif d isa Uniform
        return LogitBijector(minimum(d), maximum(d))
    elseif d isa UnivariateDistribution
        lo, hi = minimum(d), maximum(d)
        if lo == 0.0 && isinf(hi)
            return LogBijector()
        elseif isfinite(lo) && isfinite(hi)
            return LogitBijector(lo, hi)
        else
            return IdentityBijector()
        end
    else
        error("No automatic bijector for distribution $(typeof(d))")
    end
end
