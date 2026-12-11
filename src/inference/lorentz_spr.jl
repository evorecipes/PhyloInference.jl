# ==============================================================================
# src/inference/lorentz_spr.jl
# Experiment H1: Exact Hyperbolic-Guided Non-Local SPR (`LorentzSPROperator`).
#
# Uses fixed tip coordinates Z_tips ∈ (H^d_K)^n (from Hyperbolic MDS on the
# alignment) and deterministic O(N * d) Lorentz Einstein clade midpoints on the
# pruned tree T \ u to propose non-local, height-compatible SPR regraft moves
# weighted by hyperbolic proximity w_v = exp(-beta * d_L(z_u, z_v)).
#
# Because T \ u, its candidate edge set E(T \ u), and every clade midpoint z_v
# are IDENTICAL forward (T -> T') and backward (T' -> T) for the same pruned
# subtree u, the Hastings ratio is 100% EXACT (including root-extension moves!).
# ==============================================================================

"""
    LorentzSPROperator(tree_name::Symbol, aln::SiteAlignment;
                       dim::Int = 4, K::Float64 = 1.0, beta::Float64 = 2.0,
                       weight::Float64 = 12.0, rng = MersenneTwister(42))

Exact-Hastings-ratio non-local SPR operator on `TimeTree` guided by Lorentz
hyperboloid proximity `w_v = exp(-beta * d_L(z_u, z_v))` of clade Einstein midpoints.
"""
mutable struct LorentzSPROperator <: AbstractPhyloOperator
    tree_name::Symbol
    Z_tips::Matrix{Float64}    # (dim + 1) × ntips, columns on H^dim_K (ordered by tree.tip_labels)
    K::Float64
    beta::Float64
    weight::Float64
    stats::OperatorStats
    # Zero-alloc reusable scratch buffers for O(N*d) clade midpoints & candidate edges
    clade_sum::Matrix{Float64} # (dim + 1) × ntot
    z_node::Matrix{Float64}    # (dim + 1) × ntot
    in_pruned::Vector{Bool}    # length ntot: true for nodes inside subtree(u) or p
    cand_nodes::Vector{Int}
    cand_logw::Vector{Float64}
    cand_dh::Vector{Float64}
    cand_is_root::Vector{Bool}
    dfs_stack::Vector{Int}
    dfs_vis::Vector{Bool}
end

function LorentzSPROperator(
    tree_name::Symbol,
    Z_tips::Matrix{Float64};
    K::Float64 = 1.0,
    beta::Float64 = 2.0,
    weight::Float64 = 12.0
)
    d1, nt = size(Z_tips)
    ntot = 2 * nt - 1
    return LorentzSPROperator(
        tree_name,
        copy(Z_tips),
        K,
        beta,
        weight,
        OperatorStats(),
        zeros(Float64, d1, ntot),
        zeros(Float64, d1, ntot),
        falses(ntot),
        Int[],
        Float64[],
        Float64[],
        Bool[],
        Int[],
        falses(ntot)
    )
end

function LorentzSPROperator(
    tree_name::Symbol,
    aln::SiteAlignment,
    tree::TimeTree;
    dim::Int = 4,
    K::Float64 = 1.0,
    beta::Float64 = 2.0,
    weight::Float64 = 12.0,
    rng::AbstractRNG = MersenneTwister(42)
)
    Z_aln = hyperbolic_mds(aln; dim = dim, K = K, rng = rng)
    idx_map = Dict(t => i for (i, t) in enumerate(aln.taxa))
    nt = ntips(tree)
    Z_tips = Matrix{Float64}(undef, dim + 1, nt)
    for i in 1:nt
        Z_tips[:, i] .= view(Z_aln, :, idx_map[tree.tip_labels[i]])
    end
    return LorentzSPROperator(tree_name, Z_tips; K = K, beta = beta, weight = weight)
end

# Compute Lorentz Einstein midpoint of subtree rooted at `u` (zero alloc)
function _subtree_lorentz_midpoint!(
    out::AbstractVector{Float64},
    tr::TimeTree,
    u::Int,
    Z_tips::Matrix{Float64},
    in_pruned::Vector{Bool},
    stack::Vector{Int},
    K::Float64
)
    d1 = size(Z_tips, 1)
    nt = ntips(tr)
    fill!(out, 0.0)
    empty!(stack)
    push!(stack, u)
    @inbounds while !isempty(stack)
        v = pop!(stack)
        in_pruned[v] = true
        if v <= nt
            for k in 1:d1
                out[k] += Z_tips[k, v]
            end
        else
            for c in tr.children[v]
                push!(stack, c)
            end
        end
    end
    lorentz_einstein_midpoint!(out, out; K = K)
    return out
end

# Compute Einstein midpoints for all nodes in the pruned tree T \ u (skipping u and p; treating s as direct child of g)
function _pruned_tree_midpoints!(
    op::LorentzSPROperator,
    tr::TimeTree,
    r_pruned::Int,
    p::Int,
    s::Int
)
    d1 = size(op.Z_tips, 1)
    nt = ntips(tr)
    cs = op.clade_sum
    zn = op.z_node
    stack = op.dfs_stack
    vis = op.dfs_vis
    empty!(stack)
    push!(stack, r_pruned)
    vis[r_pruned] = false

    @inbounds while !isempty(stack)
        v = stack[end]
        if vis[v]
            pop!(stack)
            if v <= nt
                for k in 1:d1
                    val = op.Z_tips[k, v]
                    cs[k, v] = val
                    zn[k, v] = val
                end
            else
                for k in 1:d1
                    cs[k, v] = 0.0
                end
                for c in tr.children[v]
                    # If child is detached parent p, descend through surviving sibling s!
                    c_eff = (c == p) ? s : c
                    for k in 1:d1
                        cs[k, v] += cs[k, c_eff]
                    end
                end
                lorentz_einstein_midpoint!(view(zn, :, v), view(cs, :, v); K = op.K)
            end
        else
            vis[v] = true
            if v > nt
                for c in tr.children[v]
                    c_eff = (c == p) ? s : c
                    push!(stack, c_eff)
                    vis[c_eff] = false
                end
            end
        end
    end
end

function step_operator!(op::LorentzSPROperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    nt >= 3 || return false
    r = root_node(tr)

    # 1. Pick a random non-root node u uniformly
    k_pick = rand(rng, 1:(ntot - 1))
    u = k_pick >= r ? k_pick + 1 : k_pick
    p = tr.parent[u]
    g = tr.parent[p] # 0 iff p == r
    s = sibling(tr, u)
    h_u = tr.node_heights[u]
    h_p = tr.node_heights[p]

    # Root of the pruned tree T \ u
    r_pruned = (p == r) ? s : r
    h_r_pruned = tr.node_heights[r_pruned]

    # 2. Mark subtree(u) and p as pruned, and compute z_u (Einstein midpoint of clade u)
    fill!(op.in_pruned, false)
    op.in_pruned[p] = true
    z_u = view(op.z_node, :, p) # reuse slot p for z_u!
    _subtree_lorentz_midpoint!(z_u, tr, u, op.Z_tips, op.in_pruned, op.dfs_stack, op.K)

    # 3. Compute exact clade Einstein midpoints for all nodes in T \ u
    _pruned_tree_midpoints!(op, tr, r_pruned, p, s)

    # 4. Collect all valid regraft target edges in T \ u (including root extension r_pruned)
    empty!(op.cand_nodes)
    empty!(op.cand_logw)
    empty!(op.cand_dh)
    empty!(op.cand_is_root)

    # Exponential rate for root-extension moves (depends ONLY on T \ u -> exact symmetry!)
    h_root_base = max(h_u, h_r_pruned)
    lam_root = 1.0 / max(h_r_pruned, 0.1)

    orig_idx = 0
    @inbounds for v in 1:ntot
        op.in_pruned[v] && continue
        if v == r_pruned
            # Root-extension edge above r_pruned (always valid!)
            d_uv = lorentz_dist_exact(z_u, view(op.z_node, :, v); K = op.K)
            push!(op.cand_nodes, v)
            push!(op.cand_logw, -op.beta * d_uv)
            push!(op.cand_dh, 0.0) # sentinel for root extension
            push!(op.cand_is_root, true)
            if p == r
                orig_idx = length(op.cand_nodes)
            end
        else
            # Non-root edge (v, pv_eff) in T \ u
            pv = tr.parent[v]
            pv_eff = (pv == p) ? g : pv
            h_hi = tr.node_heights[pv_eff]
            h_lo = max(h_u, tr.node_heights[v])
            dh = h_hi - h_lo
            if dh > 1e-12
                d_uv = lorentz_dist_exact(z_u, view(op.z_node, :, v); K = op.K)
                push!(op.cand_nodes, v)
                push!(op.cand_logw, -op.beta * d_uv)
                push!(op.cand_dh, dh)
                push!(op.cand_is_root, false)
                if p != r && v == s
                    orig_idx = length(op.cand_nodes)
                end
            end
        end
    end

    ncand = length(op.cand_nodes)
    (ncand >= 2 && orig_idx != 0) || return false

    # 5. Sample target edge j != orig_idx proportional to exp(cand_logw[j])
    max_lw = -Inf
    @inbounds for j in 1:ncand
        j == orig_idx && continue
        lw = op.cand_logw[j]
        lw > max_lw && (max_lw = lw)
    end
    sum_fwd = 0.0
    @inbounds for j in 1:ncand
        j == orig_idx && continue
        sum_fwd += exp(op.cand_logw[j] - max_lw)
    end
    u_draw = rand(rng) * sum_fwd
    acc_w = 0.0
    pick_idx = 0
    @inbounds for j in 1:ncand
        j == orig_idx && continue
        acc_w += exp(op.cand_logw[j] - max_lw)
        if acc_w >= u_draw
            pick_idx = j
            break
        end
    end
    if pick_idx == 0
        # Numerical fallback to last non-orig candidate
        pick_idx = (orig_idx == ncand) ? (ncand - 1) : ncand
    end

    v_new = op.cand_nodes[pick_idx]
    is_new_root = op.cand_is_root[pick_idx]
    is_orig_root = op.cand_is_root[orig_idx]

    # Compute exact reverse normalizing constant Z_rev = sum_{j != pick_idx} exp(lw_j)
    # Using shared max_all for full Float64 precision!
    max_all = max(max_lw, op.cand_logw[orig_idx])
    Z_all = 0.0
    @inbounds for j in 1:ncand
        Z_all += exp(op.cand_logw[j] - max_all)
    end
    w_orig = exp(op.cand_logw[orig_idx] - max_all)
    w_pick = exp(op.cand_logw[pick_idx] - max_all)
    Z_fwd = Z_all - w_orig
    Z_rev = Z_all - w_pick
    (Z_fwd > 0.0 && Z_rev > 0.0) || return false

    log_q_edge_fwd = log(w_pick) - log(Z_fwd)
    log_q_edge_rev = log(w_orig) - log(Z_rev)

    # Sample new attachment height h_new & compute exact height-density ratio
    h_new = 0.0
    log_q_h_fwd = 0.0
    if is_new_root
        ext = -log(max(rand(rng), 1e-300)) / lam_root
        h_new = h_root_base + ext
        log_q_h_fwd = log(lam_root) - lam_root * ext
    else
        h_lo_new = max(h_u, tr.node_heights[v_new])
        dh_new = op.cand_dh[pick_idx]
        h_new = h_lo_new + rand(rng) * dh_new
        log_q_h_fwd = -log(dh_new)
    end

    log_q_h_rev = if is_orig_root
        ext_old = h_p - h_root_base
        ext_old > 0.0 || return false
        log(lam_root) - lam_root * ext_old
    else
        -log(op.cand_dh[orig_idx])
    end

    log_hr = (log_q_edge_rev + log_q_h_rev) - (log_q_edge_fwd + log_q_h_fwd)

    # 6. Apply SPR edit to TimeTree
    lj_old = logjoint(dag)
    checkpoint!(dag)

    # Detach p from its old location
    if g == 0
        # p was root: s becomes root of T \ u
        tr.parent[s] = 0
        _remove_child!(tr.children, p, s)
    else
        _replace_child!(tr.children, g, p, s)
        tr.parent[s] = g
        _remove_child!(tr.children, p, s)
    end

    # Attach p (carrying u) at target v_new
    if is_new_root
        # p becomes the new root above r_pruned (= v_new)
        tr.parent[p] = 0
        push!(tr.children[p], v_new)
        tr.parent[v_new] = p
        tr.node_heights[p] = h_new
        if p != r
            _swap_node_ids!(tr, p, r)
        end
        sync_branch_lengths!(tr)
        mark_all_dirty!(tr)
    else
        # Regraft p onto non-root edge (v_new, pv_new)
        pv_new = tr.parent[v_new]
        _replace_child!(tr.children, pv_new, v_new, p)
        tr.parent[p] = pv_new
        push!(tr.children[p], v_new)
        tr.parent[v_new] = p
        tr.node_heights[p] = h_new
        if g == 0
            # s is now the root; maintain APE invariant root_node == nt + 1
            _swap_node_ids!(tr, s, r)
            sync_branch_lengths!(tr)
            mark_all_dirty!(tr)
        else
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
            mark_dirty_to_root!(tr, g)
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
