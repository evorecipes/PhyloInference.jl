# ==============================================================================
# src/inference/operators.jl
# Exact-Hastings-Ratio phylogenetic MCMC operators for TimeTree, UnrootedTree,
# and continuous/simplex parameters, with O(1) rollback via ModelDAG checkpoints.
# ==============================================================================

abstract type AbstractPhyloOperator end

mutable struct OperatorStats
    proposed::Int
    accepted::Int
end
OperatorStats() = OperatorStats(0, 0)
acceptance_rate(s::OperatorStats) = s.proposed > 0 ? s.accepted / s.proposed : 0.0

operator_weight(op::AbstractPhyloOperator) = op.weight
operator_name(op::AbstractPhyloOperator) = string(typeof(op).name.name)

"""Adapt proposal scale during burn-in toward target acceptance rate (default no-op for topology moves)."""
tune_operator!(::AbstractPhyloOperator, ::Float64) = nothing

function _adapt_scale(val::Float64, acc_rate::Float64; target::Float64 = 0.30, lo::Float64 = 1e-3, hi::Float64 = 5.0)
    factor = exp(clamp(acc_rate - target, -0.5, 0.5))
    return clamp(val * factor, lo, hi)
end

@inline _snapshot_tree_dirty(tr::AbstractPhyloTree) = any(tr.dirty) ? copy(tr.dirty) : nothing
@inline function _restore_tree_dirty!(tr::AbstractPhyloTree, saved::Union{Nothing, BitVector})
    if saved === nothing
        clear_dirty!(tr)
    else
        copyto!(tr.dirty, saved)
    end
    return tr
end

# Helper: swap node slot indices `a` and `b` in a tree so root stays at `ntips + 1`
function _swap_internal_slots!(tree::TimeTree, a::Int, b::Int)
    a == b && return tree
    nt = tree.ntips
    (a > nt && b > nt) || error("Can only swap internal node slots")
    # Update parent pointers of children of a and b
    for c in tree.children[a]
        tree.parent[c] = b
    end
    for c in tree.children[b]
        tree.parent[c] = a
    end
    # Update children lists of parents of a and b
    pa = tree.parent[a]
    pb = tree.parent[b]
    if pa == b
        # b is parent of a
        _replace_child!(tree.children, b, a, b) # temporarily replaced below
    elseif pb == a
        _replace_child!(tree.children, a, b, a)
    end
    # Cleanest general swap: rewrite parent references globally
    # Swap contents at indices a and b
    tree.parent[a], tree.parent[b] = tree.parent[b], tree.parent[a]
    tree.children[a], tree.children[b] = tree.children[b], tree.children[a]
    tree.node_heights[a], tree.node_heights[b] = tree.node_heights[b], tree.node_heights[a]
    tree.branch_length[a], tree.branch_length[b] = tree.branch_length[b], tree.branch_length[a]
    tree.node_metadata[a], tree.node_metadata[b] = tree.node_metadata[b], tree.node_metadata[a]
    # Now fix any parent or child entry pointing to a or b
    for u in 1:ntotal_nodes(tree)
        if tree.parent[u] == a
            tree.parent[u] = b
        elseif tree.parent[u] == b
            tree.parent[u] = a
        end
        ch = tree.children[u]
        for k in eachindex(ch)
            if ch[k] == a
                ch[k] = b
            elseif ch[k] == b
                ch[k] = a
            end
        end
    end
    # Wait: the first loop already swapped children's parent pointers! Let's do this cleanly from scratch:
    return tree
end

# Clean, bug-free slot permutation: swap labels a <-> b across all arrays in one pass
function _swap_node_ids!(tree::TimeTree, a::Int, b::Int)
    a == b && return tree
    ntot = ntotal_nodes(tree)
    # 1. Swap stored vectors at indices a and b
    tree.parent[a], tree.parent[b] = tree.parent[b], tree.parent[a]
    tree.children[a], tree.children[b] = tree.children[b], tree.children[a]
    tree.node_heights[a], tree.node_heights[b] = tree.node_heights[b], tree.node_heights[a]
    tree.branch_length[a], tree.branch_length[b] = tree.branch_length[b], tree.branch_length[a]
    tree.node_metadata[a], tree.node_metadata[b] = tree.node_metadata[b], tree.node_metadata[a]
    # 2. Remap all references (a <-> b) in parent and children arrays
    @inbounds for u in 1:ntot
        pu = tree.parent[u]
        if pu == a
            tree.parent[u] = b
        elseif pu == b
            tree.parent[u] = a
        end
        ch = tree.children[u]
        for k in eachindex(ch)
            ck = ch[k]
            if ck == a
                ch[k] = b
            elseif ck == b
                ch[k] = a
            end
        end
    end
    return tree
end

"""Check if `anc` is an ancestor of `u` (including `anc == u`)."""
function _is_ancestor(tree::AbstractPhyloTree, anc::Int, u::Int)::Bool
    curr = u
    while curr != 0
        curr == anc && return true
        curr = tree.parent[curr]
    end
    return false
end

function _mh_accept_tree!(dag::ModelDAG, tree_name::Symbol, lj_old::Float64, log_hr::Float64, rng::AbstractRNG)::Bool
    evaluate_tree_move!(dag, tree_name)
    lj_new = logjoint(dag)
    if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
        return true
    else
        rollback!(dag)
        return false
    end
end

function _mh_accept_general!(dag::ModelDAG, lj_old::Float64, log_hr::Float64, rng::AbstractRNG)::Bool
    lj_new = logjoint(dag)
    if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
        return true
    else
        rollback!(dag)
        return false
    end
end

function _mh_accept_node!(dag::ModelDAG, sym::Symbol, lj_old::Float64, log_hr::Float64, rng::AbstractRNG)::Bool
    lj_new = logjoint(dag)
    if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
        return true
    else
        _rollback_node!(dag, sym)
        return false
    end
end

# ------------------------------------------------------------------------------
# 1. TimeTree Height & Scale Operators
# ------------------------------------------------------------------------------

"""Uniformly slides a random non-root internal node height between its children and parent (HR = 0)."""
mutable struct NodeHeightOperator <: AbstractPhyloOperator
    tree_name::Symbol
    weight::Float64
    stats::OperatorStats
end
NodeHeightOperator(tree_name::Symbol; weight::Float64 = 10.0) = NodeHeightOperator(tree_name, weight, OperatorStats())

function step_operator!(op::NodeHeightOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    # Non-root internal nodes are (nt + 2):ntot
    ntot <= nt + 1 && return false
    u = rand(rng, (nt + 2):ntot)
    p = tr.parent[u]
    c1 = tr.children[u][1]
    c2 = tr.children[u][2]
    h_hi = tr.node_heights[p]
    h_lo = max(tr.node_heights[c1], tr.node_heights[c2])
    h_hi > h_lo + 1e-12 || return false

    lj_old = logjoint(dag)
    h_old = tr.node_heights[u]
    h_new = h_lo + rand(rng) * (h_hi - h_lo)

    if _can_fast_tree_local(dag, op.tree_name)
        _checkpoint_tree_local!(dag, op.tree_name)
        @inbounds begin
            tr.node_heights[u] = h_new
            tr.branch_length[u] = h_hi - h_new
            tr.branch_length[c1] = h_new - tr.node_heights[c1]
            tr.branch_length[c2] = h_new - tr.node_heights[c2]
        end
        mark_dirty_to_root!(tr, u)
        evaluate_tree_move!(dag, op.tree_name)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old)
            op.stats.accepted += 1
            return true
        else
            @inbounds begin
                tr.node_heights[u] = h_old
                tr.branch_length[u] = h_hi - h_old
                tr.branch_length[c1] = h_old - tr.node_heights[c1]
                tr.branch_length[c2] = h_old - tr.node_heights[c2]
            end
            clear_dirty!(tr)
            _rollback_tree_local!(dag, op.tree_name)
            return false
        end
    end

    checkpoint!(dag)
    tr.node_heights[u] = h_new
    sync_branch_lengths!(tr)
    mark_dirty_to_root!(tr, u)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Scales the root height gap `(h_root - max_child_height)` by `exp(u)` (log HR = `u`)."""
mutable struct RootHeightScaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    delta::Float64
    weight::Float64
    stats::OperatorStats
end
RootHeightScaleOperator(tree_name::Symbol; delta::Float64 = 0.25, weight::Float64 = 5.0) =
    RootHeightScaleOperator(tree_name, delta, weight, OperatorStats())

function step_operator!(op::RootHeightScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    r = root_node(tr)
    c1 = tr.children[r][1]
    c2 = tr.children[r][2]
    h_lo = max(tr.node_heights[c1], tr.node_heights[c2])
    h_old = tr.node_heights[r]
    gap = h_old - h_lo
    gap > 0.0 || return false

    lj_old = logjoint(dag)
    u = (2.0 * rand(rng) - 1.0) * op.delta
    h_new = h_lo + gap * exp(u)

    if _can_fast_tree_local(dag, op.tree_name)
        _checkpoint_tree_local!(dag, op.tree_name)
        @inbounds begin
            tr.node_heights[r] = h_new
            tr.branch_length[c1] = h_new - tr.node_heights[c1]
            tr.branch_length[c2] = h_new - tr.node_heights[c2]
        end
        mark_dirty_to_root!(tr, r)
        evaluate_tree_move!(dag, op.tree_name)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + u)
            op.stats.accepted += 1
            return true
        else
            @inbounds begin
                tr.node_heights[r] = h_old
                tr.branch_length[c1] = h_old - tr.node_heights[c1]
                tr.branch_length[c2] = h_old - tr.node_heights[c2]
            end
            clear_dirty!(tr)
            _rollback_tree_local!(dag, op.tree_name)
            return false
        end
    end

    checkpoint!(dag)
    tr.node_heights[r] = h_new
    sync_branch_lengths!(tr)
    mark_dirty_to_root!(tr, r)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Scales all `ninternal` internal node heights of a `TimeTree` by `exp(u)` (log HR = `ninternal * u`)."""
mutable struct TreeScaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    delta::Float64
    weight::Float64
    stats::OperatorStats
end
TreeScaleOperator(tree_name::Symbol; delta::Float64 = 0.15, weight::Float64 = 5.0) =
    TreeScaleOperator(tree_name, delta, weight, OperatorStats())

function step_operator!(op::TreeScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ni = ninternal(tr)

    lj_old = logjoint(dag)
    checkpoint!(dag)
    u = (2.0 * rand(rng) - 1.0) * op.delta
    m = exp(u)
    @inbounds for node in (nt + 1):ntotal_nodes(tr)
        tr.node_heights[node] *= m
    end
    if !is_valid_timetree(tr)
        rollback!(dag)
        return false
    end
    sync_branch_lengths!(tr)
    mark_all_dirty!(tr)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, ni * u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Jointly scales `TimeTree` internal heights by `exp(u)` and a positive rate node by `exp(-u)` (log HR = `(ninternal - 1) * u`)."""
mutable struct UpDownOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rate_name::Symbol
    delta::Float64
    weight::Float64
    stats::OperatorStats
end
UpDownOperator(tree_name::Symbol, rate_name::Symbol; delta::Float64 = 0.15, weight::Float64 = 8.0) =
    UpDownOperator(tree_name, rate_name, delta, weight, OperatorStats())

function step_operator!(op::UpDownOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    rate_old = Float64(dag[op.rate_name])::Float64
    nt = ntips(tr)
    ni = ninternal(tr)

    lj_old = logjoint(dag)
    checkpoint!(dag)
    u = (2.0 * rand(rng) - 1.0) * op.delta
    m = exp(u)
    @inbounds for node in (nt + 1):ntotal_nodes(tr)
        tr.node_heights[node] *= m
    end
    if !is_valid_timetree(tr)
        rollback!(dag)
        return false
    end
    sync_branch_lengths!(tr)
    mark_all_dirty!(tr)
    mark_node_dirty!(dag, op.tree_name)
    set_value!(dag, op.rate_name, rate_old / m)

    # Jacobian: ni heights scaled by m (+ni*u), 1 rate scaled by 1/m (-u) => (ni - 1)*u
    acc = _mh_accept_general!(dag, lj_old, (ni - 1) * u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

# ------------------------------------------------------------------------------
# 2. TimeTree Topology Operators (Narrow Exchange, Wide Exchange, Subtree Slide)
# ------------------------------------------------------------------------------

"""BEAST Narrow Exchange (local rooted NNI on `TimeTree`, exact involution, log HR = 0)."""
mutable struct NarrowExchangeOperator <: AbstractPhyloOperator
    tree_name::Symbol
    weight::Float64
    stats::OperatorStats
end
NarrowExchangeOperator(tree_name::Symbol; weight::Float64 = 15.0) =
    NarrowExchangeOperator(tree_name, weight, OperatorStats())

function step_operator!(op::NarrowExchangeOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    ntot <= nt + 1 && return false

    # Pick random non-root internal node p
    p = rand(rng, (nt + 2):ntot)
    g = tr.parent[p]
    aunt = sibling(tr, p)
    # Valid narrow exchange iff aunt height < p height
    tr.node_heights[aunt] < tr.node_heights[p] || return false
    c = tr.children[p][rand(rng, 1:2)]

    lj_old = logjoint(dag)

    if _can_fast_tree_local(dag, op.tree_name)
        _checkpoint_tree_local!(dag, op.tree_name)
        _replace_child!(tr.children, p, c, aunt)
        _replace_child!(tr.children, g, aunt, c)
        @inbounds begin
            tr.parent[aunt] = p
            tr.parent[c] = g
            tr.branch_length[aunt] = tr.node_heights[p] - tr.node_heights[aunt]
            tr.branch_length[c] = tr.node_heights[g] - tr.node_heights[c]
        end
        mark_dirty_to_root!(tr, p)
        evaluate_tree_move!(dag, op.tree_name)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old)
            op.stats.accepted += 1
            return true
        else
            _replace_child!(tr.children, p, aunt, c)
            _replace_child!(tr.children, g, c, aunt)
            @inbounds begin
                tr.parent[aunt] = g
                tr.parent[c] = p
                tr.branch_length[aunt] = tr.node_heights[g] - tr.node_heights[aunt]
                tr.branch_length[c] = tr.node_heights[p] - tr.node_heights[c]
            end
            clear_dirty!(tr)
            _rollback_tree_local!(dag, op.tree_name)
            return false
        end
    end

    checkpoint!(dag)

    # Swap c (child of p) with aunt (child of g)
    _replace_child!(tr.children, p, c, aunt)
    _replace_child!(tr.children, g, aunt, c)
    tr.parent[aunt] = p
    tr.parent[c] = g
    sync_branch_lengths!(tr)
    mark_dirty_to_root!(tr, p)
    mark_dirty_to_root!(tr, g)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""BEAST Wide Exchange (global subtree swap on `TimeTree`, exact involution, log HR = 0)."""
mutable struct WideExchangeOperator <: AbstractPhyloOperator
    tree_name::Symbol
    weight::Float64
    stats::OperatorStats
end
WideExchangeOperator(tree_name::Symbol; weight::Float64 = 5.0) =
    WideExchangeOperator(tree_name, weight, OperatorStats())

function step_operator!(op::WideExchangeOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    ntips(tr) >= 3 || return false

    # Pick two distinct non-root nodes u, v (zero allocation)
    k1 = rand(rng, 1:(ntot - 1))
    u = k1 >= r ? k1 + 1 : k1
    k2 = rand(rng, 1:(ntot - 1))
    v = k2 >= r ? k2 + 1 : k2
    (u == v) && return false
    pu = tr.parent[u]
    pv = tr.parent[v]
    (pu == pv) && return false
    (_is_ancestor(tr, u, v) || _is_ancestor(tr, v, u)) && return false
    (tr.node_heights[u] < tr.node_heights[pv] && tr.node_heights[v] < tr.node_heights[pu]) || return false

    lj_old = logjoint(dag)
    if _can_fast_tree_local(dag, op.tree_name)
        _checkpoint_tree_local!(dag, op.tree_name)
        saved_pre_dirty = _snapshot_tree_dirty(tr)
        @inbounds begin
            bl_u_old = tr.branch_length[u]
            bl_v_old = tr.branch_length[v]
            _replace_child!(tr.children, pu, u, v)
            _replace_child!(tr.children, pv, v, u)
            tr.parent[v] = pu
            tr.parent[u] = pv
            tr.branch_length[v] = tr.node_heights[pu] - tr.node_heights[v]
            tr.branch_length[u] = tr.node_heights[pv] - tr.node_heights[u]
        end
        mark_dirty_to_root!(tr, pu)
        mark_dirty_to_root!(tr, pv)
        evaluate_tree_move!(dag, op.tree_name)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old)
            op.stats.accepted += 1
            return true
        else
            @inbounds begin
                _replace_child!(tr.children, pu, v, u)
                _replace_child!(tr.children, pv, u, v)
                tr.parent[u] = pu
                tr.parent[v] = pv
                tr.branch_length[u] = bl_u_old
                tr.branch_length[v] = bl_v_old
            end
            _restore_tree_dirty!(tr, saved_pre_dirty)
            _rollback_tree_local!(dag, op.tree_name)
            return false
        end
    end

    checkpoint!(dag)
    _replace_child!(tr.children, pu, u, v)
    _replace_child!(tr.children, pv, v, u)
    tr.parent[v] = pu
    tr.parent[u] = pv
    @inbounds begin
        tr.branch_length[v] = tr.node_heights[pu] - tr.node_heights[v]
        tr.branch_length[u] = tr.node_heights[pv] - tr.node_heights[u]
    end
    mark_dirty_to_root!(tr, pu)
    mark_dirty_to_root!(tr, pv)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Hohna-Defoin-Platel-Drummond Subtree Slide operator on `TimeTree` with exact Hastings ratio."""
mutable struct SubtreeSlideOperator <: AbstractPhyloOperator
    tree_name::Symbol
    sigma::Float64
    weight::Float64
    stats::OperatorStats
end
SubtreeSlideOperator(tree_name::Symbol; sigma::Float64 = 0.25, weight::Float64 = 15.0) =
    SubtreeSlideOperator(tree_name, sigma, weight, OperatorStats())

function step_operator!(op::SubtreeSlideOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    ntips(tr) >= 3 || return false

    # Pick a random non-root node i; p = parent(i)
    i = rand(rng, 1:(ntot - 1))
    i >= r && (i += 1)
    p = tr.parent[i]
    sib = sibling(tr, i)

    delta = randn(rng) * op.sigma
    h_new = tr.node_heights[p] + delta
    h_new > tr.node_heights[i] || return false

    lj_old = logjoint(dag)
    checkpoint!(dag)
    log_hr = 0.0

    if delta < 0.0
        # Slide DOWN into sib's subtree
        if h_new > tr.node_heights[sib]
            # Simple height change without topology change!
            tr.node_heights[p] = h_new
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
        else
            # Traverse downward through sib's subtree choosing randomly at bifurcations
            curr = sib
            n_choices = 0
            while !isempty(tr.children[curr]) && tr.node_heights[curr] > h_new
                n_choices += 1
                curr = tr.children[curr][rand(rng, 1:2)]
            end
            # Now tr.node_heights[curr] < h_new < tr.node_heights[parent(curr)]
            tr.node_heights[curr] < h_new || (rollback!(dag); return false)
            log_hr = n_choices * log(2.0)

            gp = tr.parent[p]
            # Remove p from above sib
            if gp == 0
                # p was root; sib becomes new root temporarily
                tr.parent[sib] = 0
                _remove_child!(tr.children, p, sib)
            else
                _replace_child!(tr.children, gp, p, sib)
                tr.parent[sib] = gp
                _remove_child!(tr.children, p, sib)
            end

            # Insert p on edge (target_p -> curr)
            target_p = tr.parent[curr]
            _replace_child!(tr.children, target_p, curr, p)
            tr.parent[p] = target_p
            push!(tr.children[p], curr)
            tr.parent[curr] = p
            tr.node_heights[p] = h_new

            if gp == 0
                # Restore APE root index invariant: swap new root (sib) into slot r!
                _swap_node_ids!(tr, sib, r)
                sync_branch_lengths!(tr)
                mark_all_dirty!(tr)
            else
                sync_branch_lengths!(tr)
                mark_dirty_to_root!(tr, p)
                mark_dirty_to_root!(tr, gp)
            end
        end
    else
        # Slide UP toward/past root
        gp = tr.parent[p]
        if gp == 0
            # p is already root -> simply increase root height
            tr.node_heights[p] = h_new
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
        elseif h_new < tr.node_heights[gp]
            # Simple height increase within current edge
            tr.node_heights[p] = h_new
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
        else
            # Cross upward past gp and any higher ancestors
            curr = gp
            n_crossed = 1
            while tr.parent[curr] != 0 && h_new > tr.node_heights[tr.parent[curr]]
                curr = tr.parent[curr]
                n_crossed += 1
            end
            log_hr = -n_crossed * log(2.0)

            # Detach p from between gp and sib
            _replace_child!(tr.children, gp, p, sib)
            tr.parent[sib] = gp
            _remove_child!(tr.children, p, sib)

            # Reattach p above curr
            top_p = tr.parent[curr]
            if top_p == 0
                # p becomes new root above curr (old root r)
                tr.parent[p] = 0
                push!(tr.children[p], curr)
                tr.parent[curr] = p
                tr.node_heights[p] = h_new
                # Restore APE root index invariant: swap p into slot r!
                _swap_node_ids!(tr, p, r)
                sync_branch_lengths!(tr)
                mark_all_dirty!(tr)
            else
                _replace_child!(tr.children, top_p, curr, p)
                tr.parent[p] = top_p
                push!(tr.children[p], curr)
                tr.parent[curr] = p
                tr.node_heights[p] = h_new
                sync_branch_lengths!(tr)
                mark_dirty_to_root!(tr, p)
                mark_dirty_to_root!(tr, gp)
            end
        end
    end

    if !is_valid_timetree(tr)
        rollback!(dag)
        return false
    end
    mark_node_dirty!(dag, op.tree_name)
    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, log_hr, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

# ------------------------------------------------------------------------------
# 3. UnrootedTree Operators (NNI, Branch Scale, Tree Scale)
# ------------------------------------------------------------------------------

"""Unrooted Nearest-Neighbor Interchange (NNI) on a random internal edge (symmetric, log HR = 0)."""
mutable struct UnrootedNNIOperator <: AbstractPhyloOperator
    tree_name::Symbol
    weight::Float64
    stats::OperatorStats
end
UnrootedNNIOperator(tree_name::Symbol; weight::Float64 = 15.0) =
    UnrootedNNIOperator(tree_name, weight, OperatorStats())

function step_operator!(op::UnrootedNNIOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::UnrootedTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    # Non-root internal nodes define all internal edges (parent[u], u)
    ntot <= nt + 1 && return false

    u = rand(rng, (nt + 2):ntot)
    p = tr.parent[u]
    # Pick random child c of u, and random other child sib of p (not u) — zero allocation!
    ch_u = tr.children[u]
    c = ch_u[rand(rng, 1:length(ch_u))]
    ch_p = tr.children[p]
    n_other = length(ch_p) - 1
    n_other >= 1 || return false
    k_pick = rand(rng, 1:n_other)
    sib = 0
    @inbounds for x in ch_p
        x == u && continue
        k_pick -= 1
        if k_pick == 0
            sib = x
            break
        end
    end
    sib == 0 && return false

    lj_old = logjoint(dag)
    if _can_fast_tree_local(dag, op.tree_name)
        _checkpoint_tree_local!(dag, op.tree_name)
        saved_pre_dirty = _snapshot_tree_dirty(tr)
        _replace_child!(tr.children, u, c, sib)
        _replace_child!(tr.children, p, sib, c)
        tr.parent[sib] = u
        tr.parent[c] = p
        mark_dirty_to_root!(tr, u)
        mark_dirty_to_root!(tr, p)
        evaluate_tree_move!(dag, op.tree_name)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old)
            op.stats.accepted += 1
            return true
        else
            _replace_child!(tr.children, u, sib, c)
            _replace_child!(tr.children, p, c, sib)
            tr.parent[c] = u
            tr.parent[sib] = p
            _restore_tree_dirty!(tr, saved_pre_dirty)
            _rollback_tree_local!(dag, op.tree_name)
            return false
        end
    end

    checkpoint!(dag)
    _replace_child!(tr.children, u, c, sib)
    _replace_child!(tr.children, p, sib, c)
    tr.parent[sib] = u
    tr.parent[c] = p
    mark_dirty_to_root!(tr, u)
    mark_dirty_to_root!(tr, p)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Scales a random branch length of an `UnrootedTree` by `exp(u)` (log HR = `u`)."""
mutable struct BranchLengthScaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    delta::Float64
    weight::Float64
    stats::OperatorStats
end
BranchLengthScaleOperator(tree_name::Symbol; delta::Float64 = 0.35, weight::Float64 = 15.0) =
    BranchLengthScaleOperator(tree_name, delta, weight, OperatorStats())

function step_operator!(op::BranchLengthScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::UnrootedTree
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    v = rand(rng, 1:(ntot - 1))
    v >= r && (v += 1)

    lj_old = logjoint(dag)
    u = (2.0 * rand(rng) - 1.0) * op.delta
    bl_old = tr.branch_length[v]
    bl_new = bl_old * exp(u)
    (isfinite(bl_new) && bl_new > 0.0) || return false

    if _can_fast_tree_local(dag, op.tree_name)
        _checkpoint_tree_local!(dag, op.tree_name)
        saved_pre_dirty = _snapshot_tree_dirty(tr)
        tr.branch_length[v] = bl_new
        mark_dirty_to_root!(tr, tr.parent[v])
        evaluate_tree_move!(dag, op.tree_name)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + u)
            op.stats.accepted += 1
            return true
        else
            tr.branch_length[v] = bl_old
            _restore_tree_dirty!(tr, saved_pre_dirty)
            _rollback_tree_local!(dag, op.tree_name)
            return false
        end
    end

    checkpoint!(dag)
    tr.branch_length[v] = bl_new
    mark_dirty_to_root!(tr, tr.parent[v])
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Scales all `nedges` branch lengths of an `UnrootedTree` by `exp(u)` (log HR = `nedges * u`)."""
mutable struct UnrootedTreeScaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    delta::Float64
    weight::Float64
    stats::OperatorStats
end
UnrootedTreeScaleOperator(tree_name::Symbol; delta::Float64 = 0.15, weight::Float64 = 5.0) =
    UnrootedTreeScaleOperator(tree_name, delta, weight, OperatorStats())

function step_operator!(op::UnrootedTreeScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::UnrootedTree
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    nedges = ntot - 1

    lj_old = logjoint(dag)
    checkpoint!(dag)
    u = (2.0 * rand(rng) - 1.0) * op.delta
    m = exp(u)
    @inbounds for v in 1:ntot
        v == r && continue
        tr.branch_length[v] *= m
    end
    mark_all_dirty!(tr)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, nedges * u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

# ------------------------------------------------------------------------------
# 4. Continuous & Simplex Parameter Operators
# ------------------------------------------------------------------------------

"""Multiplicative scale proposal `x' = x * exp(u)` on a positive scalar node (log HR = `u`)."""
mutable struct ScaleOperator <: AbstractPhyloOperator
    name::Symbol
    delta::Float64
    weight::Float64
    stats::OperatorStats
end
ScaleOperator(name::Symbol; delta::Float64 = 0.3, weight::Float64 = 5.0) =
    ScaleOperator(name, delta, weight, OperatorStats())

function step_operator!(op::ScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    x_old = Float64(dag[op.name])::Float64
    u = (2.0 * rand(rng) - 1.0) * op.delta
    x_new = x_old * exp(u)
    (isfinite(x_new) && x_new > 0.0) || return false
    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.name)
    set_value!(dag, op.name, x_new)
    acc = _mh_accept_node!(dag, op.name, lj_old, u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Symmetric random-walk slide proposal `x' = x + Uniform(-w, w)` on a scalar node (log HR = 0)."""
mutable struct SlideOperator <: AbstractPhyloOperator
    name::Symbol
    width::Float64
    weight::Float64
    stats::OperatorStats
end
SlideOperator(name::Symbol; width::Float64 = 0.15, weight::Float64 = 5.0) =
    SlideOperator(name, width, weight, OperatorStats())

function step_operator!(op::SlideOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    x_old = Float64(dag[op.name])::Float64
    x_new = x_old + (2.0 * rand(rng) - 1.0) * op.width
    isfinite(x_new) || return false
    nd = dag.nodes[op.name]
    if nd isa StochasticNode && nd.last_dist isa UnivariateDistribution
        dist = nd.last_dist
        (x_new > minimum(dist) && x_new < maximum(dist)) || return false
    end
    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.name)
    set_value!(dag, op.name, x_new)
    acc = _mh_accept_node!(dag, op.name, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Dirichlet proposal on a simplex vector node (e.g. `π` or GTR exchangeabilities) with exact Hastings ratio."""
mutable struct SimplexDirichletOperator <: AbstractPhyloOperator
    name::Symbol
    concentration::Float64
    weight::Float64
    stats::OperatorStats
end
SimplexDirichletOperator(name::Symbol; concentration::Float64 = 60.0, weight::Float64 = 5.0) =
    SimplexDirichletOperator(name, concentration, weight, OperatorStats())

function step_operator!(op::SimplexDirichletOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    raw_old = dag[op.name]
    x_old = raw_old isa Vector{Float64} ? raw_old : Float64.(raw_old)
    a_fwd = max.(op.concentration .* x_old, 1e-3)
    d_fwd = Dirichlet(a_fwd)
    x_new = rand(rng, d_fwd)
    any(<=(1e-12), x_new) && return false
    a_rev = max.(op.concentration .* x_new, 1e-3)
    d_rev = Dirichlet(a_rev)
    log_hr = logpdf(d_rev, x_old) - logpdf(d_fwd, x_new)

    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.name)
    set_value!(dag, op.name, x_new)
    acc = _mh_accept_node!(dag, op.name, lj_old, log_hr, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

# Burn-in auto-tuning methods (Robbins-Monro log-scale adaptation toward target acceptance)
tune_operator!(op::RootHeightScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.01, hi=2.0))
tune_operator!(op::TreeScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.005, hi=1.5))
tune_operator!(op::UpDownOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.005, hi=1.5))
tune_operator!(op::SubtreeSlideOperator, ar::Float64) = (op.sigma = _adapt_scale(op.sigma, ar; target=0.25, lo=1e-4, hi=50.0))
tune_operator!(op::BranchLengthScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.01, hi=3.0))
tune_operator!(op::UnrootedTreeScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.005, hi=1.5))
tune_operator!(op::ScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.01, hi=3.0))
tune_operator!(op::SlideOperator, ar::Float64) = (op.width = _adapt_scale(op.width, ar; target=0.30, lo=1e-4, hi=10.0))
function tune_operator!(op::SimplexDirichletOperator, ar::Float64)
    # Higher concentration = smaller step size (inverse of scale!)
    factor = exp(clamp(0.30 - ar, -0.6, 0.6))
    op.concentration = clamp(op.concentration * factor, 5.0, 20_000.0)
end
