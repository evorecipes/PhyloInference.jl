# ==============================================================================
# src/trees/constraints.jl
# RevBayes-parity topology & node-age constraints:
# - CladeConstraint(taxa; negative = false) (positive monophyly & negative non-monophyly)
# - BackboneConstraint(backbone_tree) (binary or multifurcating backbone compatibility)
# - SoftBoundUniform(lower, upper; tail_prob = 0.025) (Yang & Rannala 2006 / RevBayes)
# - MRCAPrior(taxa, dist; stem = false) (clade MRCA / stem height calibration prior)
# - satisfies_constraints(tree, constraints)
# - ConstrainedTreePrior(base_prior, constraints) (<: AbstractTreePrior, zero overhead when unused)
# ==============================================================================

"""Abstract supertype for phylogenetic topology and node-age calibration constraints."""
abstract type AbstractTreeConstraint end

"""
    CladeConstraint(taxa::AbstractVector{<:AbstractString}; negative::Bool = false)

Topology constraint requiring `taxa` to form a monophyletic clade (`negative = false`)
or strictly forbidding `taxa` from forming a monophyletic clade (`negative = true`,
matching RevBayes `clade(..., negative = TRUE)`).
"""
struct CladeConstraint <: AbstractTreeConstraint
    taxa::Vector{String}
    taxa_set::Set{String}
    negative::Bool
    function CladeConstraint(taxa::AbstractVector{<:AbstractString}; negative::Bool = false)
        tv = unique(String.(taxa))
        length(tv) >= 2 || error("CladeConstraint requires at least 2 distinct taxa, got $(length(tv))")
        return new(tv, Set{String}(tv), negative)
    end
end

"""
    BackboneConstraint(backbone::AbstractPhyloTree)

Topology constraint requiring every bipartition/clade present in `backbone`
(which may be incomplete and/or multifurcating) to be compatible with the
induced subtree on `tip_labels(backbone)` (matching RevBayes backbone constraints).
"""
struct BackboneConstraint <: AbstractTreeConstraint
    backbone_taxa::Vector{String}
    backbone_taxa_set::Set{String}
    required_splits::Vector{BitVector} # canonical splits on sorted backbone_taxa
    function BackboneConstraint(backbone::AbstractPhyloTree)
        bt = sort(copy(tip_labels(backbone)))
        nb = length(bt)
        nb >= 4 || return new(bt, Set{String}(bt), BitVector[])
        idx = Dict{String, Int}(t => i for (i, t) in enumerate(bt))
        nt = ntips(backbone)
        ntot = ntotal_nodes(backbone)
        r = root_node(backbone)
        bits = [falses(nb) for _ in 1:ntot]
        for i in 1:nt
            bits[i][idx[backbone.tip_labels[i]]] = true
        end
        for u in postorder_internal_nodes(backbone)
            for c in backbone.children[u]
                bits[u] .|= bits[c]
            end
        end
        splits = BitVector[]
        seen = Set{BitVector}()
        for u in (nt + 1):ntot
            u == r && continue
            b = copy(bits[u])
            c1 = count(b)
            (c1 <= 1 || c1 >= nb - 1) && continue
            b[1] && (b .= .!b)
            if !(b in seen)
                push!(seen, b)
                push!(splits, b)
            end
        end
        return new(bt, Set{String}(bt), splits)
    end
end

"""
    SoftBoundUniform(lower::Real, upper::Real; p::Real = 0.025) <: ContinuousUnivariateDistribution

Yang & Rannala (2006) / RevBayes `dnSoftBoundUniformNormal`-style continuous
soft-bounded uniform fossil calibration prior with flat density on `[lower, upper]`
and matching-height Gaussian tails holding probability `p` below `lower` and `p`
above `upper` (continuous density across both boundaries).
"""
struct SoftBoundUniform{T<:Real} <: ContinuousUnivariateDistribution
    lower::T
    upper::T
    p::T
    sd::T
    function SoftBoundUniform(lower::Real, upper::Real; p::Real = 0.025)
        upper > lower || error("SoftBoundUniform requires upper > lower")
        (0.0 < p < 0.5) || error("SoftBoundUniform tail prob p must be in (0, 0.5)")
        T = promote_type(typeof(float(lower)), typeof(float(upper)), typeof(float(p)))
        lo = T(lower); hi = T(upper); pt = T(p)
        # Continuity at boundary: (1 - 2p) / (hi - lo) == (2p) / (sqrt(2*pi) * sd)
        # => sd = (2p / (1 - 2p)) * (hi - lo) / sqrt(2*pi)
        sd = (2 * pt / (one(T) - 2 * pt)) * (hi - lo) / sqrt(T(2 * pi))
        return new{T}(lo, hi, pt, sd)
    end
end

function Distributions.logpdf(d::SoftBoundUniform{T}, x::Real) where {T}
    R = promote_type(T, typeof(float(x)))
    lo = R(d.lower); hi = R(d.upper); pt = R(d.p); sd = R(d.sd)
    xR = R(x)
    log_plateau = log(one(R) - 2 * pt) - log(hi - lo)
    if xR < lo
        z = (xR - lo) / sd
        return log_plateau - R(0.5) * z * z
    elseif xR > hi
        z = (xR - hi) / sd
        return log_plateau - R(0.5) * z * z
    else
        return log_plateau
    end
end

function Distributions.rand(rng::AbstractRNG, d::SoftBoundUniform)
    u = rand(rng)
    if u < d.p
        return d.lower - abs(randn(rng)) * d.sd
    elseif u > 1.0 - d.p
        return d.upper + abs(randn(rng)) * d.sd
    else
        return d.lower + rand(rng) * (d.upper - d.lower)
    end
end

"""
    MRCAPrior(taxa::AbstractVector{<:AbstractString}, dist::UnivariateDistribution;
              stem::Bool = false, monophyletic::Bool = false)

Node-age calibration prior placing `dist` on the height of the MRCA of `taxa`
(or its parent stem node when `stem = true`). When `monophyletic = true`, also
enforces monophyly of `taxa`.
"""
struct MRCAPrior{D<:UnivariateDistribution} <: AbstractTreeConstraint
    taxa::Vector{String}
    taxa_set::Set{String}
    dist::D
    stem::Bool
    monophyletic::Bool
    function MRCAPrior(
        taxa::AbstractVector{<:AbstractString},
        dist::D;
        stem::Bool = false,
        monophyletic::Bool = false
    ) where {D<:UnivariateDistribution}
        tv = unique(String.(taxa))
        length(tv) >= 2 || error("MRCAPrior requires at least 2 taxa")
        return new{D}(tv, Set{String}(tv), dist, stem, monophyletic)
    end
end

# Helper: find MRCA node & check exact monophyly of `taxa_set` on `tree` in O(N)
function _clade_mrca_and_monophyly(tree::AbstractPhyloTree, taxa_set::Set{String})
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    target = length(taxa_set)
    in_cnt = zeros(Int, ntot)
    tot_cnt = zeros(Int, ntot)
    mrca = 0
    @inbounds for i in 1:nt
        tot_cnt[i] = 1
        in_cnt[i] = (tree.tip_labels[i] in taxa_set) ? 1 : 0
    end
    for u in postorder_internal_nodes(tree)
        ic = 0
        tc = 0
        @inbounds for c in tree.children[u]
            ic += in_cnt[c]
            tc += tot_cnt[c]
        end
        in_cnt[u] = ic
        tot_cnt[u] = tc
        if mrca == 0 && ic == target
            mrca = u
        end
    end
    if tree isa UnrootedTree
        # For unrooted trees, a set is a valid clade if either it OR its complement is a clade under the arbitrary root
        is_mono = (mrca != 0 && tot_cnt[mrca] == target)
        if !is_mono
            comp_target = nt - target
            for u in (nt + 1):ntot
                if in_cnt[u] == 0 && tot_cnt[u] == comp_target
                    is_mono = true
                    break
                end
            end
        end
        return (mrca, is_mono)
    else
        return (mrca, mrca != 0 && tot_cnt[mrca] == target)
    end
end

"""Check whether `tree` satisfies a single [`AbstractTreeConstraint`](@ref)."""
function satisfies_constraint(tree::AbstractPhyloTree, c::CladeConstraint)::Bool
    _, is_mono = _clade_mrca_and_monophyly(tree, c.taxa_set)
    return c.negative ? !is_mono : is_mono
end

function satisfies_constraint(tree::AbstractPhyloTree, c::BackboneConstraint)::Bool
    isempty(c.required_splits) && return true
    nb = length(c.backbone_taxa)
    b_idx = Dict{String, Int}(t => i for (i, t) in enumerate(c.backbone_taxa))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    bits = [falses(nb) for _ in 1:ntot]
    for i in 1:nt
        j = get(b_idx, tree.tip_labels[i], 0)
        j != 0 && (bits[i][j] = true)
    end
    for u in postorder_internal_nodes(tree)
        for ch in tree.children[u]
            bits[u] .|= bits[ch]
        end
    end
    induced = Set{BitVector}()
    for u in (nt + 1):ntot
        u == r && continue
        b = copy(bits[u])
        cnt = count(b)
        (cnt <= 1 || cnt >= nb - 1) && continue
        b[1] && (b .= .!b)
        push!(induced, b)
    end
    for req in c.required_splits
        (req in induced) || return false
    end
    return true
end

function satisfies_constraint(tree::AbstractPhyloTree, c::MRCAPrior)::Bool
    !c.monophyletic && return true
    _, is_mono = _clade_mrca_and_monophyly(tree, c.taxa_set)
    return is_mono
end

"""Return `true` iff `tree` satisfies all topology constraints in `constraints`."""
function satisfies_constraints(tree::AbstractPhyloTree, constraints::AbstractVector{<:AbstractTreeConstraint})::Bool
    for c in constraints
        satisfies_constraint(tree, c) || return false
    end
    return true
end

"""
    ConstrainedTreePrior(base_prior::AbstractTreePrior, constraints::Vector{<:AbstractTreeConstraint})

Wraps any `AbstractTreePrior` with topology (`CladeConstraint`,
`BackboneConstraint`) and/or node-age calibration (`MRCAPrior`) constraints.
Returns `-Inf` immediately whenever any topology constraint is violated, and adds
the log-densities of all `MRCAPrior` calibrations when satisfied.
"""
struct ConstrainedTreePrior{P<:AbstractTreePrior} <: AbstractTreePrior
    base_prior::P
    constraints::Vector{AbstractTreeConstraint}
    function ConstrainedTreePrior(
        base_prior::P,
        constraints::AbstractVector{<:AbstractTreeConstraint}
    ) where {P<:AbstractTreePrior}
        return new{P}(base_prior, AbstractTreeConstraint[c for c in constraints])
    end
end

ConstrainedTreePrior(base_prior::AbstractTreePrior, c::AbstractTreeConstraint) =
    ConstrainedTreePrior(base_prior, AbstractTreeConstraint[c])

function tree_logpdf(p::ConstrainedTreePrior, heights::AbstractVector{S}, tree::TimeTree) where {S<:Real}
    satisfies_constraints(tree, p.constraints) || return float(S)(-Inf)
    lp = tree_logpdf(p.base_prior, heights, tree)
    isfinite(ForwardDiff.value(lp)) || return lp
    R = typeof(lp)
    for c in p.constraints
        if c isa MRCAPrior
            mrca, _ = _clade_mrca_and_monophyly(tree, c.taxa_set)
            mrca == 0 && return R(-Inf)
            node_u = c.stem ? tree.parent[mrca] : mrca
            node_u == 0 && return R(-Inf)
            lp += R(logpdf(c.dist, heights[node_u]))
        end
    end
    return lp
end

function tree_logpdf(p::ConstrainedTreePrior, tree::TimeTree)
    return tree_logpdf(p, tree.node_heights, tree)
end

function tree_logpdf(p::ConstrainedTreePrior, tree::AbstractPhyloTree)
    satisfies_constraints(tree, p.constraints) || return -Inf
    return tree_logpdf(p.base_prior, tree)
end

function tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::ConstrainedTreePrior,
    tree::TimeTree
)::Float64
    return _ad_tree_height_gradient!(grad_h, p, tree)
end
