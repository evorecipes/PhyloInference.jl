# ==============================================================================
# src/trees/tree_utils.jl
# RevBayes-parity tree manipulation, topology combinatorics & summarization:
# - offset_heights!(tree::TimeTree, delta)
# - prune_tree(tree, drop_taxa)
# - reroot_tree(tree, outgroup; bifurcating = true)
# - unrooted_topology_logpdf(ntips), rooted_topology_logpdf(ntips)
# - mr_consensus_tree(trees; cutoff = 0.5)
# - map_tree(trees) (canonicalized tip-order-invariant MAP tree)
# ==============================================================================

"""
    unrooted_topology_logpdf(n::Int) -> Float64

Exact log-probability `-log((2n - 5)!!)` of a uniform labeled binary unrooted
topology on `n >= 3` taxa (matching RevBayes `dnUniformTopology`).
"""
function unrooted_topology_logpdf(n::Int)::Float64
    n >= 3 || error("unrooted_topology_logpdf requires n >= 3 taxa, got $n")
    lp = 0.0
    for k in 3:2:(2 * n - 5)
        lp -= log(Float64(k))
    end
    return lp
end

"""
    rooted_topology_logpdf(n::Int) -> Float64

Exact log-probability `-log((2n - 3)!!)` of a uniform labeled binary rooted
topology on `n >= 2` taxa.
"""
function rooted_topology_logpdf(n::Int)::Float64
    n >= 2 || error("rooted_topology_logpdf requires n >= 2 taxa, got $n")
    lp = 0.0
    for k in 3:2:(2 * n - 3)
        lp -= log(Float64(k))
    end
    return lp
end

"""
    offset_heights!(tree::TimeTree, delta::Real) -> TimeTree

Shift all node heights on a `TimeTree` by `delta` (preserving all branch lengths
and `tree_length(tree)`, matching RevBayes `tree.offset(delta)`).
"""
function offset_heights!(tree::TimeTree, delta::Real)
    d = Float64(delta)
    tree.node_heights .+= d
    tree.max_tip_date += d
    sync_branch_lengths!(tree)
    return tree
end

"""
    prune_tree(tree::AbstractPhyloTree, drop_taxa::AbstractVector{<:AbstractString}) -> AbstractPhyloTree

Remove all tips whose labels appear in `drop_taxa`, suppressing resulting degree-2
internal nodes while summing their incident branch lengths (preserving all pairwise
patristic distances and, on `TimeTree`, remaining node heights/dates).
Matches RevBayes `fnPruneTree`.
"""
function prune_tree(tree::T, drop_taxa::AbstractVector{<:AbstractString}) where {T<:AbstractPhyloTree}
    drop_set = Set{String}(String.(drop_taxa))
    nt = ntips(tree)
    keep_tips = [i for i in 1:nt if !(tree.tip_labels[i] in drop_set)]
    length(keep_tips) >= 2 || error("prune_tree must leave at least 2 taxa, left $(length(keep_tips))")
    length(keep_tips) == nt && return copy(tree)

    ntot = ntotal_nodes(tree)
    r = root_node(tree)

    # Recursively build pruned subtrees: returns (new_node_children_tree_or_tip_idx, extra_bl) or nothing
    function _prune_rec(u::Int)
        if u <= nt
            return (tree.tip_labels[u] in drop_set) ? nothing : (u, 0.0, Any[])
        end
        kept = Any[]
        for c in tree.children[u]
            res = _prune_rec(c)
            if res !== nothing
                push!(kept, (res[1], res[2] + tree.branch_length[c], res[3]))
            end
        end
        isempty(kept) && return nothing
        if length(kept) == 1
            # Suppress degree-2 node by summing branch lengths
            return kept[1]
        end
        return (u, 0.0, kept)
    end

    root_res = _prune_rec(r)
    root_res === nothing && error("All tips were pruned")

    # Flatten AST back into Newick string and reconstruct matching tree type cleanly
    function _fmt_pruned(node_tuple, is_r::Bool)::String
        u, bl, ch = node_tuple
        if isempty(ch)
            lbl = tree.tip_labels[u]
            q_lbl = occursin(r"[\s(),:;\[\]']", lbl) ? ("'" * replace(lbl, "'" => "''") * "'") : lbl
            return is_r ? (q_lbl * ";") : (q_lbl * ":" * string(bl))
        else
            inner = "(" * join([_fmt_pruned(c, false) for c in ch], ",") * ")"
            return is_r ? (inner * ";") : (inner * ":" * string(bl))
        end
    end

    nwk = _fmt_pruned(root_res, true)
    if tree isa TimeTree
        # Preserve exact tip dates of kept tips
        td = Dict{String, Float64}(tree.tip_labels[i] => tree.tip_dates[i] for i in keep_tips)
        return read_newick(TimeTree, nwk; tip_dates = td)
    else
        return read_newick(UnrootedTree, nwk)
    end
end

"""
    reroot_tree(tree::AbstractPhyloTree, outgroup; bifurcating::Bool = true) -> UnrootedTree

Reroot `tree` on a single outgroup taxon (`AbstractString`) or monophyletic outgroup
clade (`AbstractVector{<:AbstractString}`). When `bifurcating = true`, the new root
has degree 2 (splitting the outgroup branch in half); when `bifurcating = false`,
the root is placed at the adjacent internal node (degree 3 for binary unrooted trees).
Matches RevBayes `tree.reroot(outgroup, makeBifurcating=...)`.
"""
function reroot_tree(
    tree::AbstractPhyloTree,
    outgroup::Union{AbstractString, AbstractVector{<:AbstractString}};
    bifurcating::Bool = true
)::UnrootedTree
    og_set = outgroup isa AbstractString ? Set{String}([String(outgroup)]) : Set{String}(String.(outgroup))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r_old = root_node(tree)

    all_tips = Set{String}(tree.tip_labels)
    for t in og_set
        (t in all_tips) || error("Outgroup taxon '$t' not found in tree")
    end
    length(og_set) < nt || error("Outgroup cannot contain all taxa")

    # Build undirected adjacency list with branch lengths
    adj = [Tuple{Int, Float64}[] for _ in 1:ntot]
    for u in 1:ntot
        p = tree.parent[u]
        if p != 0
            bl = tree.branch_length[u]
            push!(adj[u], (p, bl))
            push!(adj[p], (u, bl))
        end
    end
    # If old root had degree 2, suppress it in the undirected graph
    active = trues(ntot)
    if length(adj[r_old]) == 2
        (a, bla), (b, blb) = adj[r_old][1], adj[r_old][2]
        filter!(x -> x[1] != r_old, adj[a])
        filter!(x -> x[1] != r_old, adj[b])
        push!(adj[a], (b, bla + blb))
        push!(adj[b], (a, bla + blb))
        empty!(adj[r_old])
        active[r_old] = false
    end

    # Find the undirected edge (u_og, v_in) that separates og_set from all_tips \ og_set
    # Root DFS temporarily at any tip NOT in og_set
    anchor = findfirst(i -> !(tree.tip_labels[i] in og_set), 1:nt)
    n_og_sub = zeros(Int, ntot)
    n_tot_sub = zeros(Int, ntot)
    dfs_parent = zeros(Int, ntot)
    dfs_order = Int[]
    stack = [anchor]
    visited = falses(ntot)
    visited[anchor] = true
    while !isempty(stack)
        u = pop!(stack)
        push!(dfs_order, u)
        for (v, _) in adj[u]
            if !visited[v]
                visited[v] = true
                dfs_parent[v] = u
                push!(stack, v)
            end
        end
    end
    target_n = length(og_set)
    u_og = 0
    v_in = 0
    edge_bl = 0.0
    for idx in length(dfs_order):-1:1
        u = dfs_order[idx]
        if u <= nt
            n_tot_sub[u] = 1
            n_og_sub[u] = (tree.tip_labels[u] in og_set) ? 1 : 0
        else
            for (v, _) in adj[u]
                v == dfs_parent[u] && continue
                n_tot_sub[u] += n_tot_sub[v]
                n_og_sub[u] += n_og_sub[v]
            end
        end
        if u != anchor && n_og_sub[u] == target_n && n_tot_sub[u] == target_n
            u_og = u
            v_in = dfs_parent[u]
            for (w, bl) in adj[u]
                if w == v_in
                    edge_bl = bl
                    break
                end
            end
            break
        end
    end
    u_og != 0 || error("Specified outgroup clade is not monophyletic in the unrooted tree")

    function _fmt_dir(u::Int, par::Int)::String
        if u <= nt
            lbl = tree.tip_labels[u]
            return occursin(r"[\s(),:;\[\]']", lbl) ? ("'" * replace(lbl, "'" => "''") * "'") : lbl
        end
        local sub_kids = String[]
        for (v, bl) in adj[u]
            v == par && continue
            push!(sub_kids, _fmt_dir(v, u) * ":" * string(bl))
        end
        return "(" * join(sub_kids, ",") * ")"
    end

    nwk = if bifurcating
        half = 0.5 * edge_bl
        "(" * _fmt_dir(u_og, v_in) * ":" * string(half) * "," * _fmt_dir(v_in, u_og) * ":" * string(half) * ");"
    else
        # Root at v_in (degree >= 3)
        root_kids = String[_fmt_dir(v, v_in) * ":" * string(bl) for (v, bl) in adj[v_in]]
        "(" * join(root_kids, ",") * ");"
    end
    return read_newick(UnrootedTree, nwk)
end

# ------------------------------------------------------------------------------
# Tree Trace Summarization: Canonical Unrooted MAP & Majority-Rule Consensus
# ------------------------------------------------------------------------------

function _canonical_topology_key(tree::AbstractPhyloTree)
    return bipartitions(tree)
end

"""
    map_tree(trees::AbstractVector{<:AbstractPhyloTree}) -> (tree, posterior_prob, count)

Return the Maximum A Posteriori (MAP) topology tree from a posterior tree sample,
using canonicalized bipartition sets invariant to tip ordering (matching RevBayes
`mapTree` / `test_summarizeTreeTrace/Test_unrootedMAP.Rev`).
"""
function map_tree(trees::AbstractVector{<:AbstractPhyloTree})
    isempty(trees) && error("map_tree requires at least one tree")
    counts = Dict{Set{BitSet}, Int}()
    first_idx = Dict{Set{BitSet}, Int}()
    for (i, tr) in enumerate(trees)
        k = _canonical_topology_key(tr)
        if haskey(counts, k)
            counts[k] += 1
        else
            counts[k] = 1
            first_idx[k] = i
        end
    end
    best_key = first(keys(counts))
    best_cnt = -1
    for (k, c) in counts
        if c > best_cnt
            best_cnt = c
            best_key = k
        end
    end
    rep = copy(trees[first_idx[best_key]])
    return (tree = rep, posterior_prob = best_cnt / length(trees), count = best_cnt)
end

"""
    mr_consensus_tree(trees::AbstractVector{<:AbstractPhyloTree}; cutoff::Float64 = 0.5)

Compute the majority-rule consensus splits (all bipartitions / clades occurring with
frequency `> cutoff`, default `0.5`) across a posterior tree sample, along with
their posterior probabilities and mean branch lengths.
Returns `(splits, probabilities, mean_lengths, taxa)`.
"""
function mr_consensus_tree(trees::AbstractVector{<:AbstractPhyloTree}; cutoff::Float64 = 0.5)
    isempty(trees) && error("mr_consensus_tree requires at least one tree")
    n_trees = length(trees)
    taxa = sort(copy(trees[1].tip_labels))
    nt = length(taxa)
    taxon_idx = Dict{String, Int}(t => i for (i, t) in enumerate(taxa))

    split_counts = Dict{BitVector, Int}()
    split_bl_sum = Dict{BitVector, Float64}()

    for tr in trees
        ntot = ntotal_nodes(tr)
        r = root_node(tr)
        # Postorder clade bitsets in canonical sorted-taxa order
        bits = [falses(nt) for _ in 1:ntot]
        for i in 1:nt
            bits[i][taxon_idx[tr.tip_labels[i]]] = true
        end
        for u in postorder_internal_nodes(tr)
            for c in tr.children[u]
                bits[u] .|= bits[c]
            end
        end
        seen = Set{BitVector}()
        for u in (nt + 1):ntot
            u == r && continue
            b = copy(bits[u])
            cnt_ones = count(b)
            (cnt_ones <= 1 || cnt_ones >= nt - 1) && continue
            # Canonicalize unrooted split so taxon 1 is always false
            if b[1]
                b .= .!b
            end
            if !(b in seen)
                push!(seen, b)
                split_counts[b] = get(split_counts, b, 0) + 1
                split_bl_sum[b] = get(split_bl_sum, b, 0.0) + tr.branch_length[u]
            end
        end
    end

    kept_splits = BitVector[]
    kept_probs = Float64[]
    kept_bls = Float64[]
    for (sp, cnt) in split_counts
        p = cnt / n_trees
        if p > cutoff
            push!(kept_splits, sp)
            push!(kept_probs, p)
            push!(kept_bls, split_bl_sum[sp] / cnt)
        end
    end
    ord = sortperm(kept_probs; rev = true)
    return (
        splits = kept_splits[ord],
        probabilities = kept_probs[ord],
        mean_lengths = kept_bls[ord],
        taxa = taxa
    )
end
