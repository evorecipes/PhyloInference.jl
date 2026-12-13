# ==============================================================================
# src/trees/trees.jl
# Core phylogenetic tree types (`UnrootedTree`, `TimeTree`) using APE-compatible
# node indexing (1:ntips tips, ntips+1 root, ntips+2:ntotal internals) for zero-
# friction Phylodynamics.jl interoperability, with O(1) parent/children access
# and per-node dirty flags for BEAGLE-style incremental likelihood caching.
# ==============================================================================

"""
    UnrootedTree <: AbstractUnrootedTree

Unrooted phylogenetic tree stored as a rooted traversal structure around a
designated pseudo-root (`ntips + 1`, typically trifurcating for `ntips >= 3`).
`branch_length[v]` stores the length of the edge `(parent[v], v)`.
"""
mutable struct UnrootedTree <: AbstractUnrootedTree
    ntips::Int
    ninternal::Int
    tip_labels::Vector{String}
    parent::Vector{Int}           # 0 for root
    children::Vector{Vector{Int}} # empty for tips
    branch_length::Vector{Float64}
    dirty::BitVector
end

"""
    TimeTree <: AbstractTimeTree

Strictly bifurcating rooted time-calibrated phylogeny supporting both
homochronous and heterochronous tip sampling dates.

- `tip_dates[i]` is the forward sampling time of tip `i` (`1:ntips`).
- `max_tip_date = maximum(tip_dates)`.
- `node_heights[u]` is backward time before `max_tip_date` (`>= 0`, with
  `node_heights[parent[u]] > node_heights[u]` for every non-root node `u`).
- `branch_length[u] = node_heights[parent[u]] - node_heights[u]` is kept
  synchronized with `node_heights`.
- `node_metadata[u]` stores optional extended Newick / BEAST / ReMASTER annotations.
"""
mutable struct TimeTree <: AbstractTimeTree
    ntips::Int
    ninternal::Int
    tip_labels::Vector{String}
    parent::Vector{Int}
    children::Vector{Vector{Int}}
    tip_dates::Vector{Float64}
    max_tip_date::Float64
    node_heights::Vector{Float64}
    branch_length::Vector{Float64}
    node_metadata::Vector{Dict{String, Any}}
    dirty::BitVector
end

const _NativePhyloTree = Union{UnrootedTree, TimeTree}

# ------------------------------------------------------------------------------
# Common Tree Accessors & Traversal (PhyloInterfaces contract)
# ------------------------------------------------------------------------------

ntips(t::_NativePhyloTree) = t.ntips
ninternal(t::_NativePhyloTree) = t.ninternal
ntotal_nodes(t::_NativePhyloTree) = t.ntips + t.ninternal
root_node(t::_NativePhyloTree) = t.ntips + 1
is_tip(t::_NativePhyloTree, u::Int) = u <= t.ntips
is_root(t::_NativePhyloTree, u::Int) = u == root_node(t)
tip_labels(t::_NativePhyloTree) = t.tip_labels
branch_lengths(t::_NativePhyloTree) = t.branch_length
tip_dates(t::TimeTree) = t.tip_dates
node_heights(t::TimeTree) = t.node_heights
root_distances(t::TimeTree) = root_height(t) .- t.node_heights

function tip_states(t::TimeTree)
    nt = t.ntips
    st = Vector{Int}(undef, nt)
    for i in 1:nt
        v = get(t.node_metadata[i], "type", nothing)
        v === nothing && return nothing
        if v isa Integer
            st[i] = Int(v)
        else
            p = tryparse(Int, string(v))
            p === nothing && return nothing
            st[i] = p
        end
    end
    return st
end

"""Return the total sum of all branch lengths in the tree."""
function tree_length(t::_NativePhyloTree)
    s = 0.0
    r = root_node(t)
    @inbounds for u in 1:ntotal_nodes(t)
        u == r && continue
        s += t.branch_length[u]
    end
    return s
end

"""Return APE-style `nedges × 2` parent-child edge matrix and corresponding length vector."""
function edge_matrix(t::_NativePhyloTree)
    ntot = ntotal_nodes(t)
    r = root_node(t)
    nedges = ntot - 1
    edges = Matrix{Int}(undef, nedges, 2)
    lens = Vector{Float64}(undef, nedges)
    k = 1
    for u in 1:ntot
        u == r && continue
        edges[k, 1] = t.parent[u]
        edges[k, 2] = u
        lens[k] = t.branch_length[u]
        k += 1
    end
    return edges, lens
end

"""Return all node indices in postorder (children before parents, root last)."""
function postorder_nodes(t::AbstractPhyloTree)
    ntot = ntotal_nodes(t)
    order = Vector{Int}(undef, ntot)
    stack = Int[root_node(t)]
    sizehint!(stack, ntot)
    pos = ntot
    @inbounds while !isempty(stack)
        u = pop!(stack)
        order[pos] = u
        pos -= 1
        for c in t.children[u]
            push!(stack, c)
        end
    end
    return order
end

"""Return all internal node indices in postorder (root last)."""
function postorder_internal_nodes(t::AbstractPhyloTree)
    nt = t.ntips
    ni = t.ninternal
    order = Vector{Int}(undef, ni)
    stack = Int[root_node(t)]
    sizehint!(stack, ni)
    pos = ni
    @inbounds while !isempty(stack)
        u = pop!(stack)
        order[pos] = u
        pos -= 1
        for c in t.children[u]
            c > nt && push!(stack, c)
        end
    end
    return order
end

"""Return all node indices in preorder (parents before children, root first)."""
function preorder_nodes(t::AbstractPhyloTree)
    ntot = ntotal_nodes(t)
    order = Vector{Int}(undef, ntot)
    stack = Int[root_node(t)]
    sizehint!(stack, ntot)
    pos = 0
    @inbounds while !isempty(stack)
        u = pop!(stack)
        pos += 1
        order[pos] = u
        ch = t.children[u]
        for idx in length(ch):-1:1
            push!(stack, ch[idx])
        end
    end
    return order
end

"""Return forward calendar times for every node in a `TimeTree`."""
node_times(t::TimeTree) = t.max_tip_date .- t.node_heights

"""Return root height (tMRCA measured backward from `max_tip_date`)."""
root_height(t::TimeTree) = t.node_heights[root_node(t)]

"""Synchronize `branch_length` from `node_heights` on a `TimeTree`."""
function sync_branch_lengths!(t::TimeTree)
    r = root_node(t)
    @inbounds for u in 1:ntotal_nodes(t)
        if u == r
            t.branch_length[u] = 0.0
        else
            p = t.parent[u]
            t.branch_length[u] = t.node_heights[p] - t.node_heights[u]
        end
    end
    return t
end

"""Check that a `TimeTree` has strictly positive branch lengths and valid parent-child structure."""
function is_valid_timetree(t::TimeTree; tol::Float64 = 0.0)::Bool
    r = root_node(t)
    t.parent[r] == 0 || return false
    for u in 1:ntotal_nodes(t)
        if u != r
            p = t.parent[u]
            (1 <= p <= ntotal_nodes(t)) || return false
            (t.node_heights[p] > t.node_heights[u] + tol) || return false
        end
        if u > t.ntips
            length(t.children[u]) == 2 || return false
        else
            isempty(t.children[u]) || return false
        end
    end
    return true
end

# ------------------------------------------------------------------------------
# Dirty-Flag Propagation & Zero-Alloc Copy / Rollback
# ------------------------------------------------------------------------------

"""Mark node `u` and all of its ancestors up to the root as dirty."""
function mark_dirty_to_root!(t::AbstractPhyloTree, u::Int)
    curr = u
    while curr != 0
        @inbounds t.dirty[curr] = true
        @inbounds curr = t.parent[curr]
    end
    return t
end

"""Mark all nodes dirty (forcing a full postorder likelihood recomputation)."""
function mark_all_dirty!(t::AbstractPhyloTree)
    fill!(t.dirty, true)
    return t
end

"""Clear all dirty flags after likelihood evaluation."""
function clear_dirty!(t::AbstractPhyloTree)
    fill!(t.dirty, false)
    return t
end

function Base.copy(t::UnrootedTree)
    return UnrootedTree(
        t.ntips,
        t.ninternal,
        copy(t.tip_labels),
        copy(t.parent),
        [copy(c) for c in t.children],
        copy(t.branch_length),
        copy(t.dirty)
    )
end

function Base.copy(t::TimeTree)
    return TimeTree(
        t.ntips,
        t.ninternal,
        copy(t.tip_labels),
        copy(t.parent),
        [copy(c) for c in t.children],
        copy(t.tip_dates),
        t.max_tip_date,
        copy(t.node_heights),
        copy(t.branch_length),
        [copy(m) for m in t.node_metadata],
        copy(t.dirty)
    )
end

"""In-place copy from `src` into `dst` (same `ntips` and `ninternal`) for MCMC rollback."""
function copy_into!(dst::UnrootedTree, src::UnrootedTree)
    copyto!(dst.parent, src.parent)
    for i in eachindex(dst.children)
        resize!(dst.children[i], length(src.children[i]))
        copyto!(dst.children[i], src.children[i])
    end
    copyto!(dst.branch_length, src.branch_length)
    copyto!(dst.dirty, src.dirty)
    return dst
end

function copy_into!(dst::TimeTree, src::TimeTree)
    copyto!(dst.parent, src.parent)
    dch = dst.children
    sch = src.children
    @inbounds for i in eachindex(dch)
        dc = dch[i]
        sc = sch[i]
        n = length(sc)
        if length(dc) == n
            if n == 2
                dc[1] = sc[1]
                dc[2] = sc[2]
            elseif n == 1
                dc[1] = sc[1]
            elseif n > 2
                copyto!(dc, sc)
            end
        else
            resize!(dc, n)
            copyto!(dc, sc)
        end
    end
    copyto!(dst.node_heights, src.node_heights)
    copyto!(dst.branch_length, src.branch_length)
    copyto!(dst.dirty, src.dirty)
    return dst
end

"""Helper: detach child `c` from parent `p`."""
@inline function _remove_child!(children::Vector{Vector{Int}}, p::Int, c::Int)
    ch = children[p]
    idx = findfirst(==(c), ch)
    idx === nothing && error("Node $c is not a child of $p")
    deleteat!(ch, idx)
    return ch
end

"""Helper: replace child `old_c` with `new_c` under parent `p`."""
@inline function _replace_child!(children::Vector{Vector{Int}}, p::Int, old_c::Int, new_c::Int)
    ch = children[p]
    idx = findfirst(==(old_c), ch)
    idx === nothing && error("Node $old_c is not a child of $p")
    ch[idx] = new_c
    return ch
end

"""Return sibling of node `u` in a strictly bifurcating tree."""
@inline function sibling(t::TimeTree, u::Int)::Int
    p = t.parent[u]
    p == 0 && error("Root node has no sibling")
    ch = t.children[p]
    return ch[1] == u ? ch[2] : ch[1]
end

function Base.show(io::IO, t::UnrootedTree)
    print(io, "UnrootedTree($(t.ntips) tips, $(t.ninternal) internal nodes, length=$(round(tree_length(t), digits=4)))")
end

function Base.show(io::IO, t::TimeTree)
    print(io, "TimeTree($(t.ntips) tips, root_height=$(round(root_height(t), digits=4)), max_tip_date=$(round(t.max_tip_date, digits=3)))")
end
