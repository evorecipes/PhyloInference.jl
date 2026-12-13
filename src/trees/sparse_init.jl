# ==============================================================================
# src/trees/sparse_init.jl
# Mechanism R3 (Adaptive Tree Spec §3, §4, §13.6):
# - BitPackedDNA: 4-bitplane UInt64 sequence packing with hardware XOR/AND/popcnt
#   pairwise distance evaluation (64 sites per CPU instruction!)
# - SparseDistanceOracle: On-demand cached corrected distances (:jc69, :k80, :pdist)
#   with variance proxy, status flags (:ok, :saturated, :insufficient_sites),
#   and exact query telemetry; plus exact tree-metric oracle for testing.
# - adaptive_placement_tree: Farthest-first landmarks + NJ backbone + balanced
#   centroid separator placement with ambiguity secondary-anchor checks + exact
#   2-variable constrained weighted least squares branch placement.
# - landmark_spectral_tree: Nyström landmark exponential affinity C = exp(-α D_{:,J})
#   spectral bisection with rank-1 discrepancy validation (Spec §4.1–4.2).
# - date_unrooted_tree: Root-to-tip regression + constrained dating converting any
#   UnrootedTree into a valid heterochronous TimeTree for Bayesian MCMC init.
# ==============================================================================

"""
    DistanceEstimate

Estimated evolutionary distance between two taxa with uncertainty and validity metadata.
`status` is `:ok`, `:saturated`, or `:insufficient_sites`.
"""
struct DistanceEstimate
    value::Float64
    variance::Float64
    effective_sites::Int
    status::Symbol
end

"""
    BitPackedDNA

Bit-packed representation of an aligned DNA `SiteAlignment` using 4 `UInt64`
bitplanes (`A, C, G, T`) + `valid` mask (`nwords × ntaxa`, column-major per taxon)
for hardware-accelerated `popcnt` pairwise distance evaluation (64 sites/word).
"""
struct BitPackedDNA
    taxa::Vector{String}
    ntaxa::Int
    nsites::Int
    nwords::Int
    A::Matrix{UInt64}
    C::Matrix{UInt64}
    G::Matrix{UInt64}
    T::Matrix{UInt64}
    valid::Matrix{UInt64}
end

function BitPackedDNA(aln::SiteAlignment{DNAAlphabet})
    n = ntaxa(aln)
    L = nsites(aln)
    nw = cld(L, 64)
    A = zeros(UInt64, nw, n)
    C = zeros(UInt64, nw, n)
    G = zeros(UInt64, nw, n)
    T = zeros(UInt64, nw, n)
    V = zeros(UInt64, nw, n)

    @inbounds for i in 1:n
        seq = aln.sequences[i]
        for s in 1:L
            ch = UInt8(codeunit(seq, s))
            w = ((s - 1) >> 6) + 1
            bit = UInt64(1) << ((s - 1) & 63)
            # Case-insensitive A/C/G/T
            if ch == UInt8('A') || ch == UInt8('a')
                A[w, i] |= bit; V[w, i] |= bit
            elseif ch == UInt8('C') || ch == UInt8('c')
                C[w, i] |= bit; V[w, i] |= bit
            elseif ch == UInt8('G') || ch == UInt8('g')
                G[w, i] |= bit; V[w, i] |= bit
            elseif ch == UInt8('T') || ch == UInt8('t') || ch == UInt8('U') || ch == UInt8('u')
                T[w, i] |= bit; V[w, i] |= bit
            end
        end
    end
    return BitPackedDNA(copy(aln.taxa), n, L, nw, A, C, G, T, V)
end

"""Hardware popcnt comparison of bit-packed taxa `i` and `j`, returning `(L_eff, n_diff, n_ti)`."""
@inline function bitpacked_pair_counts(bp::BitPackedDNA, i::Int, j::Int)
    nw = bp.nwords
    A = bp.A; C = bp.C; G = bp.G; T = bp.T; V = bp.valid
    l_eff = 0
    n_diff = 0
    n_ti = 0
    @inbounds for w in 1:nw
        vi = V[w, i]; vj = V[w, j]
        both = vi & vj
        both == UInt64(0) && continue
        ai = A[w, i]; aj = A[w, j]
        ci = C[w, i]; cj = C[w, j]
        gi = G[w, i]; gj = G[w, j]
        ti = T[w, i]; tj = T[w, j]
        same = (ai & aj) | (ci & cj) | (gi & gj) | (ti & tj)
        diff = both & ~same
        trans = (ai & gj) | (gi & aj) | (ci & tj) | (ti & cj)
        l_eff += count_ones(both)
        n_diff += count_ones(diff)
        n_ti += count_ones(trans)
    end
    return (l_eff, n_diff, n_ti)
end

function bitpacked_distance(bp::BitPackedDNA, i::Int, j::Int; model::Symbol = :jc69)::DistanceEstimate
    i == j && return DistanceEstimate(0.0, 0.0, bp.nsites, :ok)
    l_eff, n_diff, n_ti = bitpacked_pair_counts(bp, i, j)
    l_eff < 5 && return DistanceEstimate(2.0, 1.0, l_eff, :insufficient_sites)
    p = n_diff / l_eff

    if model == :pdist
        v = max(p * (1.0 - p) / l_eff, 1.0 / (l_eff * l_eff))
        return DistanceEstimate(p, v, l_eff, :ok)
    elseif model == :jc69
        arg = 1.0 - (4.0 / 3.0) * p
        if arg <= 1e-4
            return DistanceEstimate(3.0, 1.0, l_eff, :saturated)
        end
        d = -0.75 * log(arg)
        v = max(p * (1.0 - p) / (l_eff * arg * arg), 1.0 / (l_eff * l_eff))
        return DistanceEstimate(d, v, l_eff, :ok)
    elseif model == :k80
        P = n_ti / l_eff
        Q = (n_diff - n_ti) / l_eff
        a1 = 1.0 - 2.0 * P - Q
        a2 = 1.0 - 2.0 * Q
        if a1 <= 1e-4 || a2 <= 1e-4
            return DistanceEstimate(3.0, 1.0, l_eff, :saturated)
        end
        d = -0.5 * log(a1) - 0.25 * log(a2)
        c1 = 1.0 / a1
        c2 = 0.5 * (1.0 / a1 + 1.0 / a2)
        v = max((c1*c1*P + c2*c2*Q - (c1*P + c2*Q)^2) / l_eff, 1.0 / (l_eff * l_eff))
        return DistanceEstimate(max(d, 0.0), v, l_eff, :ok)
    else
        error("Unsupported distance model :$model (use :jc69, :k80, or :pdist)")
    end
end

"""Threaded bit-packed dense pairwise distance matrix (for fast NJ / ablation baseline)."""
function bitpacked_distance_matrix(aln::SiteAlignment{DNAAlphabet}; model::Symbol = :jc69)::Matrix{Float64}
    bp = BitPackedDNA(aln)
    n = bp.ntaxa
    D = zeros(Float64, n, n)
    if Threads.nthreads() > 1 && n >= 32
        Threads.@threads :static for i in 1:n
            @inbounds for j in (i + 1):n
                d = bitpacked_distance(bp, i, j; model=model).value
                D[i, j] = d
                D[j, i] = d
            end
        end
    else
        @inbounds for i in 1:n, j in (i + 1):n
            d = bitpacked_distance(bp, i, j; model=model).value
            D[i, j] = d
            D[j, i] = d
        end
    end
    return D
end

# ------------------------------------------------------------------------------
# SparseDistanceOracle (On-Demand Cached Queries + Exact Tree Oracle for Testing)
# ------------------------------------------------------------------------------

mutable struct SparseDistanceOracle
    taxa::Vector{String}
    ntaxa::Int
    model::Symbol
    bp::Union{Nothing, BitPackedDNA}
    exact_D::Union{Nothing, Matrix{Float64}}
    cache::Dict{UInt64, DistanceEstimate}
    unique_pairs::Int
    cache_hits::Int
    total_queries::Int
end

function SparseDistanceOracle(aln::SiteAlignment{DNAAlphabet}; model::Symbol = :jc69)
    bp = BitPackedDNA(aln)
    return SparseDistanceOracle(bp.taxa, bp.ntaxa, model, bp, nothing, Dict{UInt64, DistanceEstimate}(), 0, 0, 0)
end

"""Construct an exact noiseless additive distance oracle from an existing tree (for exact-recovery unit tests)."""
function SparseDistanceOracle(tree::AbstractPhyloTree)
    n = ntips(tree)
    D = patristic_distance_matrix(tree)
    return SparseDistanceOracle(copy(tree.tip_labels), n, :exact, nothing, D, Dict{UInt64, DistanceEstimate}(), 0, 0, 0)
end

"""Compute exact all-pairs patristic distance matrix between tips of `tree`."""
function patristic_distance_matrix(tree::AbstractPhyloTree)::Matrix{Float64}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    # Build undirected adjacency list
    adj = [Tuple{Int, Float64}[] for _ in 1:ntot]
    r = root_node(tree)
    for u in 1:ntot
        u == r && continue
        p = tree.parent[u]
        w = tree.branch_length[u]
        push!(adj[u], (p, w))
        push!(adj[p], (u, w))
    end
    D = zeros(Float64, nt, nt)
    dist = Vector{Float64}(undef, ntot)
    stack = Int[]
    for i in 1:nt
        fill!(dist, -1.0)
        dist[i] = 0.0
        empty!(stack); push!(stack, i)
        while !isempty(stack)
            u = pop!(stack)
            du = dist[u]
            for (v, w) in adj[u]
                if dist[v] < 0.0
                    dist[v] = du + w
                    push!(stack, v)
                end
            end
        end
        for j in 1:nt
            D[i, j] = dist[j]
        end
    end
    return D
end

@inline function _pair_key(i::Int, j::Int)::UInt64
    a = i < j ? i : j
    b = i < j ? j : i
    return (UInt64(UInt32(a)) << 32) | UInt64(UInt32(b))
end

function query_distance!(oracle::SparseDistanceOracle, i::Int, j::Int)::DistanceEstimate
    oracle.total_queries += 1
    i == j && return DistanceEstimate(0.0, 0.0, 1, :ok)
    k = _pair_key(i, j)
    est = get(oracle.cache, k, nothing)
    if est !== nothing
        oracle.cache_hits += 1
        return est
    end
    oracle.unique_pairs += 1
    est = if oracle.bp !== nothing
        bitpacked_distance(oracle.bp::BitPackedDNA, i, j; model=oracle.model)
    else
        d = (oracle.exact_D::Matrix{Float64})[i, j]
        DistanceEstimate(d, 0.0, 1000, :ok)
    end
    oracle.cache[k] = est
    return est
end

# ------------------------------------------------------------------------------
# Mutable Unrooted Tree Adjacency Representation for O(log n) Centroid Placement
# ------------------------------------------------------------------------------

mutable struct _MutableUnrootedTree
    ntips_max::Int
    next_internal::Int
    adj::Vector{Vector{Tuple{Int, Float64}}} # 1..ntips_max = tips (taxon index i), >ntips_max = internals
    active_nodes::Vector{Int}
    # Scratch buffers for centroid / BFS queries
    comp_mark::Vector{Int}
    comp_epoch::Int
    sub_size::Vector{Int}
    bfs_par::Vector{Int}
    bfs_dist::Vector{Float64}
    bfs_order::Vector{Int}
    leaf_stack::Vector{Tuple{Int, Int, Float64}}
    mark_stack::Vector{Int}
end

function _MutableUnrootedTree(n_total_taxa::Int)
    cap = 2 * n_total_taxa + 4
    return _MutableUnrootedTree(
        n_total_taxa, n_total_taxa + 1,
        [Tuple{Int, Float64}[] for _ in 1:cap],
        Int[],
        zeros(Int, cap), 0,
        zeros(Int, cap), zeros(Int, cap), zeros(Float64, cap), Int[],
        Tuple{Int, Int, Float64}[], Int[]
    )
end

function _add_edge!(mt::_MutableUnrootedTree, u::Int, v::Int, w::Float64)
    w_cl = max(w, 1e-6)
    push!(mt.adj[u], (v, w_cl))
    push!(mt.adj[v], (u, w_cl))
end

function _init_from_backbone!(mt::_MutableUnrootedTree, backbone::UnrootedTree, landmark_ids::Vector{Int})
    m = ntips(backbone)
    ntot = ntotal_nodes(backbone)
    r = root_node(backbone)
    # Map backbone node index -> mt node index (tips -> landmark_ids[i], internals -> fresh IDs)
    node_map = Dict{Int, Int}()
    for i in 1:m
        tid = landmark_ids[i]
        node_map[i] = tid
        push!(mt.active_nodes, tid)
    end
    for u in (m + 1):ntot
        nid = mt.next_internal; mt.next_internal += 1
        node_map[u] = nid
        push!(mt.active_nodes, nid)
    end
    for u in 1:ntot
        u == r && continue
        p = backbone.parent[u]
        _add_edge!(mt, node_map[u], node_map[p], backbone.branch_length[u])
    end
    return mt
end

"""Find closest leaf (and optional 2nd closest leaf) to `start_node` inside component avoiding `blocked_node`."""
function _closest_leaves_in_branch(mt::_MutableUnrootedTree, start_node::Int, blocked_node::Int, w_first::Float64)
    # Exact branch-and-bound DFS (positive edge lengths => any subtree with du >= best2_d cannot improve top-2!)
    best1_tip = 0; best1_d = Inf
    best2_tip = 0; best2_d = Inf
    stack = mt.leaf_stack
    empty!(stack)
    push!(stack, (start_node, blocked_node, w_first))
    nt_max = mt.ntips_max
    @inbounds while !isempty(stack)
        u, par, du = pop!(stack)
        du >= best2_d && continue
        if u <= nt_max
            if du < best1_d
                best2_tip, best2_d = best1_tip, best1_d
                best1_tip, best1_d = u, du
            elseif du < best2_d
                best2_tip, best2_d = u, du
            end
        else
            for (v, w) in mt.adj[u]
                v == par && continue
                dv = du + w
                dv < best2_d && push!(stack, (v, u, dv))
            end
        end
    end
    return (best1_tip, best1_d, best2_tip, best2_d)
end

"""Find balanced centroid internal node inside current active subtree (marked by `epoch`)."""
function _find_centroid(mt::_MutableUnrootedTree, seed_node::Int, epoch::Int)
    order = mt.bfs_order; empty!(order)
    par = mt.bfs_par
    mark = mt.comp_mark
    sub = mt.sub_size

    push!(order, seed_node)
    par[seed_node] = 0
    head = 1
    @inbounds while head <= length(order)
        u = order[head]; head += 1
        for (v, _) in mt.adj[u]
            if v != par[u] && mark[v] == epoch
                par[v] = u
                push!(order, v)
            end
        end
    end
    total = length(order)
    # Bottom-up subtree sizes
    @inbounds for idx in total:-1:1
        u = order[idx]
        s = 1
        for (v, _) in mt.adj[u]
            if v != par[u] && mark[v] == epoch
                s += sub[v]
            end
        end
        sub[u] = s
    end
    # Pick internal node (degree 3 in full tree, u > ntips_max) minimizing max component size
    best_c = 0
    best_max = typemax(Int)
    nt_max = mt.ntips_max
    @inbounds for u in order
        u <= nt_max && continue
        mx = total - sub[u]
        for (v, _) in mt.adj[u]
            if v != par[u] && mark[v] == epoch
                if sub[v] > mx; mx = sub[v]; end
            end
        end
        if mx < best_max
            best_max = mx
            best_c = u
        end
    end
    return best_c, total
end

"""Mark all nodes reachable from `start_node` inside `old_epoch` without crossing `blocked` with `new_epoch`."""
function _mark_subcomponent!(mt::_MutableUnrootedTree, start_node::Int, blocked::Int, old_epoch::Int, new_epoch::Int)
    mark = mt.comp_mark
    stack = mt.mark_stack
    empty!(stack)
    push!(stack, start_node)
    mark[start_node] = new_epoch
    cnt = 0
    @inbounds while !isempty(stack)
        u = pop!(stack)
        cnt += 1
        for (v, _) in mt.adj[u]
            if v != blocked && mark[v] == old_epoch
                mark[v] = new_epoch
                push!(stack, v)
            end
        end
    end
    return cnt
end

"""Split edge `(u, v)` at distance `x` from `u` and attach tip `z` with pendant length `h`."""
function _insert_tip_on_edge!(mt::_MutableUnrootedTree, u::Int, v::Int, w_edge::Float64, z::Int, x::Float64, h::Float64)
    w_node = mt.next_internal; mt.next_internal += 1
    push!(mt.active_nodes, w_node)
    push!(mt.active_nodes, z)
    x_cl = clamp(x, 1e-6, max(w_edge - 1e-6, 1e-6))
    y_cl = max(w_edge - x_cl, 1e-6)
    h_cl = max(h, 1e-6)

    # Replace edge (u, v) with (u, w_node) and (w_node, v)
    filter!(e -> e[1] != v, mt.adj[u])
    filter!(e -> e[1] != u, mt.adj[v])
    _add_edge!(mt, u, w_node, x_cl)
    _add_edge!(mt, w_node, v, y_cl)
    _add_edge!(mt, w_node, z, h_cl)
    return w_node
end

"""Place taxon `z` into `mt` via O(log n) balanced centroid quartet search + exact 2-var constrained WLS."""
function _place_taxon_centroid!(mt::_MutableUnrootedTree, oracle::SparseDistanceOracle, z::Int)
    # Mark entire current tree with fresh epoch
    mt.comp_epoch += 1
    ep = mt.comp_epoch
    @inbounds for u in mt.active_nodes
        mt.comp_mark[u] = ep
    end

    seed = mt.active_nodes[1]
    last_edge_u = 0
    last_edge_v = 0
    last_edge_w = 0.0

    while true
        c, comp_sz = _find_centroid(mt, seed, ep)
        if c == 0
            # No internal node left in component -> we narrowed down to a single boundary edge!
            break
        end
        # Collect the 3 incident edges of centroid c in the full tree
        nbrs = mt.adj[c]
        length(nbrs) == 3 || break

        # Closest leaf representative (and 2nd backup leaf) in each of the 3 full-tree branches (zero-alloc)
        @inbounds begin
            v1, w1 = nbrs[1]; t1_1, d1_1, t2_1, d2_1 = _closest_leaves_in_branch(mt, v1, c, w1)
            e1 = query_distance!(oracle, z, t1_1)
            r1 = e1.value - d1_1; se1 = sqrt(max(e1.variance, 0.0))

            v2, w2 = nbrs[2]; t1_2, d1_2, t2_2, d2_2 = _closest_leaves_in_branch(mt, v2, c, w2)
            e2 = query_distance!(oracle, z, t1_2)
            r2 = e2.value - d1_2; se2 = sqrt(max(e2.variance, 0.0))

            v3, w3 = nbrs[3]; t1_3, d1_3, t2_3, d2_3 = _closest_leaves_in_branch(mt, v3, c, w3)
            e3 = query_distance!(oracle, z, t1_3)
            r3 = e3.value - d1_3; se3 = sqrt(max(e3.variance, 0.0))
        end

        # Find smallest (k1) and second smallest (k2) among (r1, r2, r3) without sortperm allocation
        k1, k2 = if r1 <= r2
            if r3 < r1
                (3, 1)
            elseif r3 < r2
                (1, 3)
            else
                (1, 2)
            end
        else
            if r3 < r2
                (3, 2)
            elseif r3 < r1
                (2, 3)
            else
                (2, 1)
            end
        end
        rk1 = k1 == 1 ? r1 : (k1 == 2 ? r2 : r3)
        rk2 = k2 == 1 ? r1 : (k2 == 2 ? r2 : r3)
        sek1 = k1 == 1 ? se1 : (k1 == 2 ? se2 : se3)
        sek2 = k2 == 1 ? se1 : (k2 == 2 ? se2 : se3)

        # Ambiguity check (Spec §3.2 #6): if top-2 branches are within 1.5*SE, query 2nd representative!
        se_comb = sek1 + sek2
        if se_comb > 0.0 && (rk2 - rk1) < 1.5 * se_comb
            for k in (k1, k2)
                if k == 1 && t2_1 != 0
                    est2 = query_distance!(oracle, z, t2_1)
                    r1 = 0.5 * (r1 + (est2.value - d2_1))
                elseif k == 2 && t2_2 != 0
                    est2 = query_distance!(oracle, z, t2_2)
                    r2 = 0.5 * (r2 + (est2.value - d2_2))
                elseif k == 3 && t2_3 != 0
                    est2 = query_distance!(oracle, z, t2_3)
                    r3 = 0.5 * (r3 + (est2.value - d2_3))
                end
            end
            k1 = (r1 <= r2) ? (r1 <= r3 ? 1 : 3) : (r2 <= r3 ? 2 : 3)
        end

        vk, wk = nbrs[k1]
        last_edge_u = c
        last_edge_v = vk
        last_edge_w = wk

        # If vk is NOT in current active component (we walked back onto the boundary edge!), stop on (c, vk)!
        if mt.comp_mark[vk] != ep
            break
        end
        # Restrict active component to vk's side (excluding c); only stop early if vk is a tip!
        if vk <= mt.ntips_max
            break
        end
        mt.comp_epoch += 1
        new_ep = mt.comp_epoch
        _mark_subcomponent!(mt, vk, c, ep, new_ep)
        ep = new_ep
        seed = vk
    end

    # Exact 2-variable constrained WLS placement on edge (u, v) of length w:
    # Gather anchors on u-side (at distance L_a from u) and v-side (at distance L_b from v):
    #   d(z, a) ≈ h + x + L_a   (u-side)
    #   d(z, b) ≈ h + (w - x) + L_b  (v-side)
    # Closed-form solution for exact/weighted pairs:
    #   r_u = weighted mean of (d(z, a) - L_a) ≈ h + x
    #   r_v = weighted mean of (d(z, b) - L_b) ≈ h + w - x
    # => x = 0.5 * (w + r_u - r_v),   h = 0.5 * (r_u + r_v - w)!
    u = last_edge_u; v = last_edge_v; w = last_edge_w
    a1, da1, a2, da2 = _closest_leaves_in_branch(mt, u, v, 0.0)
    b1, db1, b2, db2 = _closest_leaves_in_branch(mt, v, u, 0.0)

    sum_wu = 0.0; sum_ru = 0.0
    for (a, da) in ((a1, da1), (a2, da2))
        a == 0 && continue
        est = query_distance!(oracle, z, a)
        wt = 1.0 / max(est.variance, 1e-6)
        sum_wu += wt
        sum_ru += wt * (est.value - da)
    end
    sum_wv = 0.0; sum_rv = 0.0
    for (b, db) in ((b1, db1), (b2, db2))
        b == 0 && continue
        est = query_distance!(oracle, z, b)
        wt = 1.0 / max(est.variance, 1e-6)
        sum_wv += wt
        sum_rv += wt * (est.value - db)
    end
    ru = sum_wu > 0.0 ? sum_ru / sum_wu : 0.0
    rv = sum_wv > 0.0 ? sum_rv / sum_wv : 0.0
    x = 0.5 * (w + ru - rv)
    h = 0.5 * (ru + rv - w)

    _insert_tip_on_edge!(mt, u, v, w, z, x, h)
    return mt
end

"""Convert `_MutableUnrootedTree` into a canonical APE-indexed `PhyloInference.UnrootedTree`."""
function _to_unrooted_tree(mt::_MutableUnrootedTree, taxa::Vector{String})::UnrootedTree
    nt = length(taxa)
    ntot = 2 * nt - 2
    # Pick an internal node as the trifurcating root (slot nt + 1)
    internals = [u for u in mt.active_nodes if u > mt.ntips_max]
    root_old = internals[1]

    # Map old node IDs -> APE slots: tips 1..nt stay 1..nt, root_old -> nt+1, other internals -> nt+2..ntot
    id_map = Dict{Int, Int}()
    for i in 1:nt
        id_map[i] = i
    end
    id_map[root_old] = nt + 1
    nxt = nt + 2
    for u in internals
        u == root_old && continue
        id_map[u] = nxt
        nxt += 1
    end

    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    bl = zeros(Float64, ntot)
    stack = Tuple{Int, Int}[(root_old, 0)]
    while !isempty(stack)
        u_old, par_old = pop!(stack)
        u_new = id_map[u_old]
        for (v_old, w) in mt.adj[u_old]
            v_old == par_old && continue
            v_new = id_map[v_old]
            parent[v_new] = u_new
            push!(children[u_new], v_new)
            bl[v_new] = max(w, 1e-6)
            push!(stack, (v_old, u_old))
        end
    end
    return UnrootedTree(
        nt, nt - 2, copy(taxa), parent, children, bl, trues(ntot)
    )
end

"""
    adaptive_placement_tree(oracle::SparseDistanceOracle;
                            n_landmarks = nothing,
                            rng::AbstractRNG = Random.default_rng()) -> UnrootedTree

Construct an unrooted phylogeny using O(n log n) sparse distance queries:
1. Select `m` diverse landmarks via farthest-first traversal (`O(n m)` queries).
2. Build an exact Neighbor-Joining backbone on the `m` landmarks.
3. Insert the remaining `n - m` taxa via balanced centroid separator quartet
   search with secondary-anchor ambiguity checks and exact 2-variable WLS edge placement.
"""
function adaptive_placement_tree(
    oracle::SparseDistanceOracle;
    n_landmarks::Union{Nothing, Int} = nothing,
    rng::AbstractRNG = Random.default_rng()
)::UnrootedTree
    n = oracle.ntaxa
    n >= 4 || error("adaptive_placement_tree requires at least 4 taxa")
    m = n_landmarks === nothing ? min(n, max(16, round(Int, 3.0 * log2(n)))) : min(n, max(4, n_landmarks))

    if m == n
        D = zeros(Float64, n, n)
        for i in 1:n, j in (i + 1):n
            d = query_distance!(oracle, i, j).value
            D[i, j] = d; D[j, i] = d
        end
        return neighbor_joining(D, oracle.taxa)
    end

    # 1. Farthest-first landmark selection (O(n * m) queries)
    landmarks = Int[rand(rng, 1:n)]
    in_land = falses(n)
    in_land[landmarks[1]] = true
    min_d = fill(Inf, n)
    for step in 1:(m - 1)
        last_l = landmarks[end]
        best_i = 0
        best_dist = -1.0
        for i in 1:n
            in_land[i] && continue
            d = query_distance!(oracle, last_l, i).value
            if d < min_d[i]; min_d[i] = d; end
            if min_d[i] > best_dist
                best_dist = min_d[i]
                best_i = i
            end
        end
        best_i == 0 && break
        push!(landmarks, best_i)
        in_land[best_i] = true
    end
    m_act = length(landmarks)

    # 2. Exact NJ backbone on the m landmarks
    D_land = zeros(Float64, m_act, m_act)
    for a in 1:m_act, b in (a + 1):m_act
        d = query_distance!(oracle, landmarks[a], landmarks[b]).value
        D_land[a, b] = d; D_land[b, a] = d
    end
    backbone = neighbor_joining(D_land, oracle.taxa[landmarks])

    # 3. Insert remaining taxa via balanced centroid separator placement (random order avoids worst-case skew)
    mt = _MutableUnrootedTree(n)
    _init_from_backbone!(mt, backbone, landmarks)
    rem = [i for i in 1:n if !in_land[i]]
    shuffle!(rng, rem)
    for z in rem
        _place_taxon_centroid!(mt, oracle, z)
    end
    return _to_unrooted_tree(mt, oracle.taxa)
end

adaptive_placement_tree(aln::SiteAlignment{DNAAlphabet}; model::Symbol = :jc69, n_landmarks = nothing, rng::AbstractRNG = Random.default_rng()) =
    adaptive_placement_tree(SparseDistanceOracle(aln; model=model); n_landmarks=n_landmarks, rng=rng)

# ------------------------------------------------------------------------------
# Landmark Spectral Multiresolution Reconstruction (Spec §4.1–4.2)
# ------------------------------------------------------------------------------

"""
    landmark_spectral_tree(oracle::SparseDistanceOracle;
                           n_landmarks = nothing,
                           leaf_threshold::Int = 16,
                           alpha::Union{Nothing, Float64} = nothing,
                           rng::AbstractRNG = Random.default_rng()) -> UnrootedTree

Construct an unrooted phylogeny via Nyström landmark exponential affinity
`C_{i,j} = exp(-α d(i, j))` (`O(n m)` distance queries, no dense `n × n` matrix!):
recursively bisects clades along the leading spectral Fiedler embedding of `C_V`
until clade size `<= leaf_threshold`, solves leaf clades with exact NJ, and joins
sibling subtrees at their minimum-distance / best-anchor boundary edge.
"""
function landmark_spectral_tree(
    oracle::SparseDistanceOracle;
    n_landmarks::Union{Nothing, Int} = nothing,
    leaf_threshold::Int = 16,
    alpha::Union{Nothing, Float64} = nothing,
    rng::AbstractRNG = Random.default_rng()
)::UnrootedTree
    n = oracle.ntaxa
    n >= 4 || error("landmark_spectral_tree requires at least 4 taxa")
    if n <= leaf_threshold
        D = zeros(Float64, n, n)
        for i in 1:n, j in (i + 1):n
            d = query_distance!(oracle, i, j).value
            D[i, j] = d; D[j, i] = d
        end
        return neighbor_joining(D, oracle.taxa)
    end

    m = n_landmarks === nothing ? min(n, max(20, round(Int, 4.0 * log2(n)))) : min(n, max(8, n_landmarks))
    # 1. Farthest-first landmarks + O(n * m) landmark distance block D_block
    landmarks = Int[rand(rng, 1:n)]
    in_land = falses(n); in_land[landmarks[1]] = true
    min_d = fill(Inf, n)
    D_block = Matrix{Float64}(undef, n, m)
    for col in 1:m
        l_idx = landmarks[col]
        best_i = 0; best_d = -1.0
        for i in 1:n
            d = query_distance!(oracle, i, l_idx).value
            D_block[i, col] = d
            if !in_land[i]
                if d < min_d[i]; min_d[i] = d; end
                if min_d[i] > best_d; best_d = min_d[i]; best_i = i; end
            end
        end
        if col < m && best_i != 0
            push!(landmarks, best_i)
            in_land[best_i] = true
        end
    end
    m_act = length(landmarks)
    D_block = D_block[:, 1:m_act]

    # Auto-scale α so typical exp(-α d) sits in the informative dynamic range [0.1, 0.8]
    pos_d = [d for d in D_block if d > 1e-8]
    med_d = isempty(pos_d) ? 0.1 : median(pos_d)
    α = alpha === nothing ? (1.0 / max(med_d, 1e-4)) : alpha
    C_full = exp.(-α .* D_block) # n × m_act exponential affinity block!

    # 2. Recursive spectral bisection down to leaf clades <= leaf_threshold, then merge via anchor attachment
    mt = _MutableUnrootedTree(n)

    # Helper: build exact NJ on a small subset `subset` and return a subtree in `mt`
    # Returns `(root_node_in_mt, member_tips)`
    function build_recursive(subset::Vector{Int})::Tuple{Int, Vector{Int}}
        k = length(subset)
        if k == 1
            t = subset[1]
            push!(mt.active_nodes, t)
            return (t, subset)
        elseif k == 2
            a, b = subset[1], subset[2]
            push!(mt.active_nodes, a); push!(mt.active_nodes, b)
            d = max(query_distance!(oracle, a, b).value, 2e-6)
            mid = mt.next_internal; mt.next_internal += 1
            push!(mt.active_nodes, mid)
            _add_edge!(mt, a, mid, 0.5 * d)
            _add_edge!(mt, b, mid, 0.5 * d)
            return (mid, subset)
        elseif k <= leaf_threshold
            D_sub = zeros(Float64, k, k)
            for i in 1:k, j in (i + 1):k
                d = query_distance!(oracle, subset[i], subset[j]).value
                D_sub[i, j] = d; D_sub[j, i] = d
            end
            tr_sub = neighbor_joining(D_sub, oracle.taxa[subset])
            # Insert tr_sub into mt and pick an internal node to expose
            r_sub = root_node(tr_sub)
            nmap = Dict{Int, Int}()
            for i in 1:k
                nmap[i] = subset[i]
                push!(mt.active_nodes, subset[i])
            end
            for u in (k + 1):ntotal_nodes(tr_sub)
                nid = mt.next_internal; mt.next_internal += 1
                nmap[u] = nid
                push!(mt.active_nodes, nid)
            end
            for u in 1:ntotal_nodes(tr_sub)
                u == r_sub && continue
                p = tr_sub.parent[u]
                _add_edge!(mt, nmap[u], nmap[p], tr_sub.branch_length[u])
            end
            return (nmap[r_sub], subset)
        end

        # Spectral bisection via 2nd left singular vector of row-normalized C_sub (O(k * m^2)!)
        C_sub = C_full[subset, :]
        # Center columns so leading non-trivial singular vector captures the primary tree split
        col_means = mean(C_sub; dims=1)
        C_cent = C_sub .- col_means
        F = svd(C_cent)
        # Use 1st singular vector of centered affinity (corresponds to Fiedler split!)
        v1 = F.U[:, 1]
        ord = sortperm(v1)
        # Pick cut maximizing gap near balanced range [20%, 80%]
        lo = max(2, floor(Int, 0.2 * k))
        hi = min(k - 2, ceil(Int, 0.8 * k))
        best_cut = div(k, 2)
        best_gap = -1.0
        for c_idx in lo:hi
            gap = v1[ord[c_idx + 1]] - v1[ord[c_idx]]
            if gap > best_gap
                best_gap = gap
                best_cut = c_idx
            end
        end
        left = subset[ord[1:best_cut]]
        right = subset[ord[(best_cut + 1):k]]

        # Recursively build left & right subtrees
        rL, tipsL = build_recursive(left)
        rR, tipsR = build_recursive(right)

        # Reconcile/merge the two subtrees:
        # Find closest pair of anchor tips (a in tipsL, b in tipsR) using landmark distances as proxy,
        # then attach the two subtrees at the edges incident to a and b!
        # Proxy: pick up to 4 tips in left/right closest to the spectral cut boundary!
        candL = subset[ord[max(1, best_cut - 3):best_cut]]
        candR = subset[ord[(best_cut + 1):min(k, best_cut + 4)]]
        best_a = candL[1]; best_b = candR[1]; best_dab = Inf
        for a in candL, b in candR
            d = query_distance!(oracle, a, b).value
            if d < best_dab
                best_dab = d; best_a = a; best_b = b
            end
        end
        # Split the pendant edge of best_a in left and best_b in right and bridge them!
        function _split_pendant_or_node!(tip::Int)
            if length(mt.adj[tip]) == 1
                nbr, w = mt.adj[tip][1]
                mid = mt.next_internal; mt.next_internal += 1
                push!(mt.active_nodes, mid)
                filter!(e -> e[1] != nbr, mt.adj[tip])
                filter!(e -> e[1] != tip, mt.adj[nbr])
                _add_edge!(mt, tip, mid, 0.5 * w)
                _add_edge!(mt, mid, nbr, 0.5 * w)
                return mid, 0.5 * w
            else
                return tip, 0.0
            end
        end
        attL, wL = _split_pendant_or_node!(best_a)
        attR, wR = _split_pendant_or_node!(best_b)
        bridge_w = max(best_dab - wL - wR, 1e-4)
        _add_edge!(mt, attL, attR, bridge_w)
        return (attL, subset)
    end

    build_recursive(collect(1:n))

    # Clean up any degree-2 nodes introduced by k==2 base cases (contract smoothly!)
    for u in copy(mt.active_nodes)
        if u > mt.ntips_max && length(mt.adj[u]) == 2
            (v1, w1), (v2, w2) = mt.adj[u][1], mt.adj[u][2]
            filter!(e -> e[1] != u, mt.adj[v1])
            filter!(e -> e[1] != u, mt.adj[v2])
            empty!(mt.adj[u])
            _add_edge!(mt, v1, v2, w1 + w2)
        end
    end
    filter!(u -> !isempty(mt.adj[u]), mt.active_nodes)

    return _to_unrooted_tree(mt, oracle.taxa)
end

landmark_spectral_tree(aln::SiteAlignment{DNAAlphabet}; model::Symbol = :jc69, n_landmarks = nothing, leaf_threshold::Int = 16, alpha = nothing, rng::AbstractRNG = Random.default_rng()) =
    landmark_spectral_tree(SparseDistanceOracle(aln; model=model); n_landmarks=n_landmarks, leaf_threshold=leaf_threshold, alpha=alpha, rng=rng)

# ------------------------------------------------------------------------------
# Root-to-Tip Dating: Convert Any UnrootedTree -> Valid Heterochronous TimeTree
# ------------------------------------------------------------------------------

"""
    date_unrooted_tree(tr::UnrootedTree, tip_dates::AbstractVector{<:Real};
                       min_gap::Float64 = 1e-3) -> TimeTree

Convert an `UnrootedTree` (e.g., from `adaptive_placement_tree` or `neighbor_joining`)
into a valid heterochronous binary `TimeTree` by:
1. Choosing the root edge via root-to-tip date vs divergence regression (maximizing
   correlation between tip sampling date and root-to-tip genetic distance).
2. Estimating initial clock rate and assigning strictly valid internal node heights
   from genetic distances (`h_u = max(h_u_est, max(h_children) + min_gap)`).
"""
function date_unrooted_tree(
    tr::UnrootedTree,
    tip_dates::AbstractVector{<:Real};
    min_gap::Float64 = 1e-3
)::TimeTree
    nt = ntips(tr)
    length(tip_dates) == nt || error("tip_dates length ($(length(tip_dates))) != ntips ($nt)")
    dates = Float64.(tip_dates)
    max_d = maximum(dates)
    tip_heights = max_d .- dates
    ntot_u = ntotal_nodes(tr)

    # Build undirected adjacency of tr
    adj = [Tuple{Int, Float64}[] for _ in 1:ntot_u]
    r_u = root_node(tr)
    for u in 1:ntot_u
        u == r_u && continue
        p = tr.parent[u]
        w = max(tr.branch_length[u], 1e-6)
        push!(adj[u], (p, w)); push!(adj[p], (u, w))
    end

    # Find best root node via quick root-to-tip correlation across internal nodes (sample up to 40 candidates)
    int_nodes = collect((nt + 1):ntot_u)
    cand_nodes = length(int_nodes) <= 40 ? int_nodes : int_nodes[round.(Int, range(1, length(int_nodes); length=40))]
    dist = Vector{Float64}(undef, ntot_u)
    stack = Int[]
    best_root = cand_nodes[1]
    best_corr = -Inf
    best_rate = 1e-3
    best_d_tips = zeros(Float64, nt)

    d_mean = mean(dates)
    d_centered = dates .- d_mean
    d_ss = sum(x * x for x in d_centered)

    for cand in cand_nodes
        fill!(dist, -1.0); dist[cand] = 0.0
        empty!(stack); push!(stack, cand)
        while !isempty(stack)
            u = pop!(stack); du = dist[u]
            for (v, w) in adj[u]
                if dist[v] < 0.0
                    dist[v] = du + w
                    push!(stack, v)
                end
            end
        end
        dt = dist[1:nt]
        if d_ss > 1e-12
            dt_c = dt .- mean(dt)
            dt_ss = sum(x * x for x in dt_c)
            cov = sum(d_centered[i] * dt_c[i] for i in 1:nt)
            corr = dt_ss > 1e-12 ? cov / sqrt(d_ss * dt_ss) : 0.0
            if corr > best_corr
                best_corr = corr
                best_root = cand
                best_rate = max(cov / d_ss, 1e-5)
                copyto!(best_d_tips, dt)
            end
        else
            # Homochronous fallback: midpoint root (minimize max tip distance)
            mx = maximum(dt)
            if -mx > best_corr
                best_corr = -mx
                best_root = cand
                best_rate = 1.0
                copyto!(best_d_tips, dt)
            end
        end
    end

    # Split one incident edge of `best_root` (the longest incident edge) to insert a binary root!
    nbrs = adj[best_root]
    split_idx = argmax([w for (_, w) in nbrs])
    nbr_v, split_w = nbrs[split_idx]
    # Build rooted binary tree with new root at slot nt + 1
    ntot_t = 2 * nt - 1
    # Map old nodes -> new APE slots (tips 1..nt stay 1..nt; new binary root = nt+1; old internals -> nt+2..ntot_t)
    id_map = Dict{Int, Int}()
    for i in 1:nt; id_map[i] = i; end
    nxt = nt + 2
    for u in (nt + 1):ntot_u
        id_map[u] = nxt
        nxt += 1
    end
    r_new = nt + 1
    parent = zeros(Int, ntot_t)
    children = [Int[] for _ in 1:ntot_t]
    gen_bl = zeros(Float64, ntot_t)

    # Root connects to `best_root` and `nbr_v`
    u_a = id_map[best_root]
    u_b = id_map[nbr_v]
    parent[u_a] = r_new; parent[u_b] = r_new
    push!(children[r_new], u_a, u_b)
    gen_bl[u_a] = 0.5 * split_w
    gen_bl[u_b] = 0.5 * split_w

    # DFS from best_root (excluding edge to nbr_v) and from nbr_v (excluding edge to best_root)
    function dfs_orient(u_old::Int, blocked::Int)
        u_n = id_map[u_old]
        for (v_old, w) in adj[u_old]
            v_old == blocked && continue
            v_n = id_map[v_old]
            parent[v_n] = u_n
            push!(children[u_n], v_n)
            gen_bl[v_n] = w
            dfs_orient(v_old, u_old)
        end
    end
    dfs_orient(best_root, nbr_v)
    dfs_orient(nbr_v, best_root)

    # Assign valid bottom-up node heights from genetic branch lengths / best_rate
    heights = zeros(Float64, ntot_t)
    for i in 1:nt; heights[i] = tip_heights[i]; end

    # Postorder traversal from r_new
    post = Int[]
    function dfs_post(u::Int)
        for c in children[u]; dfs_post(c); end
        push!(post, u)
    end
    dfs_post(r_new)

    inv_rate = 1.0 / max(best_rate, 1e-5)
    for u in post
        u <= nt && continue
        c1, c2 = children[u][1], children[u][2]
        h_est = 0.5 * ((heights[c1] + gen_bl[c1] * inv_rate) + (heights[c2] + gen_bl[c2] * inv_rate))
        h_min = max(heights[c1], heights[c2]) + min_gap
        heights[u] = max(h_est, h_min)
    end

    bl = zeros(Float64, ntot_t)
    tr_out = TimeTree(
        nt, nt - 1, copy(tr.tip_labels), parent, children, dates, max_d,
        heights, bl, [Dict{String, Any}() for _ in 1:ntot_t], trues(ntot_t)
    )
    sync_branch_lengths!(tr_out)
    return tr_out
end

# ==============================================================================
# H4: Root-to-Tip Clock-Signal & Outlier QC Diagnostic (`clock_signal_check`)
# ==============================================================================

"""
    ClockSignalReport

Result of [`clock_signal_check`](@ref) — TempEst-style root-to-tip regression
and robust MAD-based clock-outlier quality control for heterochronous datasets.

Fields:
- `slope`: OLS evolutionary rate estimate (substitutions / site / time-unit)
- `intercept`: OLS regression intercept
- `correlation`: Pearson correlation `r` between tip sampling dates and root-to-tip divergence
- `r2`: coefficient of determination `r^2`
- `tmrca_est`: estimated root date (`-intercept / slope` when `slope > 0`, else `NaN`)
- `root_to_tip`: per-tip root-to-tip genetic distances (aligned with `tr.tip_labels`)
- `residuals`: OLS regression residuals `d_i - (intercept + slope * t_i)`
- `z_scores`: robust MAD-based standardized residuals (falls back to classical SD if `MAD == 0`)
- `outlier_indices`: tip indices with `|z_scores[i]| > z_thresh`
- `outlier_taxa`: taxon labels of flagged clock outliers
- `best_root`: selected root node index (`UnrootedTree` optimal node or fixed `root_node(tr)`)
- `signal_quality`: `:strong` (`r2 >= 0.25`, `slope > 0`), `:moderate` (`r2 >= 0.05`, `slope > 0`), `:weak` (`slope > 0`), or `:none`
- `n_tips`: number of tips
- `date_span`: `maximum(tip_dates) - minimum(tip_dates)`
"""
struct ClockSignalReport
    slope::Float64
    intercept::Float64
    correlation::Float64
    r2::Float64
    tmrca_est::Float64
    root_to_tip::Vector{Float64}
    residuals::Vector{Float64}
    z_scores::Vector{Float64}
    outlier_indices::Vector{Int}
    outlier_taxa::Vector{String}
    best_root::Int
    signal_quality::Symbol
    n_tips::Int
    date_span::Float64
end

function Base.show(io::IO, r::ClockSignalReport)
    print(io, "ClockSignalReport(signal=:$(r.signal_quality), r=$(round(r.correlation, digits=4)), R2=$(round(r.r2, digits=4)), slope=$(round(r.slope, sigdigits=4)), tmrca=$(isfinite(r.tmrca_est) ? round(r.tmrca_est, digits=2) : NaN), outliers=$(length(r.outlier_indices))/$(r.n_tips))")
end

function _root_to_tip_regression(
    dt::Vector{Float64},
    dates::Vector{Float64},
    tip_labels::Vector{String},
    best_root::Int,
    z_thresh::Float64
)::ClockSignalReport
    nt = length(dates)
    date_span = maximum(dates) - minimum(dates)
    d_mean = mean(dates)
    dt_mean = mean(dt)
    d_ss = 0.0
    dt_ss = 0.0
    cov = 0.0
    @inbounds for i in 1:nt
        dx = dates[i] - d_mean
        dy = dt[i] - dt_mean
        d_ss += dx * dx
        dt_ss += dy * dy
        cov += dx * dy
    end

    if d_ss > 1e-12 && dt_ss > 1e-12
        slope = cov / d_ss
        intercept = dt_mean - slope * d_mean
        corr = clamp(cov / sqrt(d_ss * dt_ss), -1.0, 1.0)
        r2 = corr * corr
    else
        slope = 0.0
        intercept = dt_mean
        corr = 0.0
        r2 = 0.0
    end

    tmrca_est = slope > 1e-12 ? (-intercept / slope) : NaN
    residuals = Vector{Float64}(undef, nt)
    @inbounds for i in 1:nt
        residuals[i] = dt[i] - (intercept + slope * dates[i])
    end

    # Robust MAD-based standardized residuals (0.67448975 = Phi^{-1}(0.75)).
    # Floor the scale at `scale_floor` so exact-clock NJ rounding noise never
    # triggers false positives while single extreme outliers cannot mask themselves
    # by inflating classical SD.
    scale_floor = max(1e-6, 1e-3 * dt_mean)
    med_res = median(residuals)
    abs_dev = [abs(r - med_res) for r in residuals]
    mad_val = median(abs_dev)
    robust_sd = max(mad_val / 0.6744897501960817, scale_floor)
    z_scores = Vector{Float64}(undef, nt)
    inv_scale = 1.0 / robust_sd
    @inbounds for i in 1:nt
        z_scores[i] = (residuals[i] - med_res) * inv_scale
    end

    outlier_indices = findall(z -> abs(z) > z_thresh, z_scores)
    outlier_taxa = tip_labels[outlier_indices]
    signal_quality = if slope > 0.0 && r2 >= 0.25
        :strong
    elseif slope > 0.0 && r2 >= 0.05
        :moderate
    elseif slope > 0.0 && r2 > 0.0
        :weak
    else
        :none
    end

    return ClockSignalReport(
        slope, intercept, corr, r2, tmrca_est,
        dt, residuals, z_scores, outlier_indices, outlier_taxa,
        best_root, signal_quality, nt, date_span
    )
end

"""
    clock_signal_check(tr::UnrootedTree, tip_dates::AbstractVector{<:Real};
                       z_thresh::Float64 = 3.0, max_candidates::Int = 250) -> ClockSignalReport
    clock_signal_check(tr::AbstractPhyloTree, tip_dates::AbstractVector{<:Real};
                       branch_rates::Union{Nothing, AbstractVector{<:Real}} = nothing,
                       z_thresh::Float64 = 3.0) -> ClockSignalReport
    clock_signal_check(aln::SiteAlignment, tip_dates::AbstractVector{<:Real};
                       rng::AbstractRNG = MersenneTwister(42),
                       z_thresh::Float64 = 3.0) -> ClockSignalReport

Evaluate TempEst-style temporal clock signal and detect molecular-clock outlier taxa
via OLS root-to-tip divergence vs sampling-date regression and robust MAD z-scores.

For an `UnrootedTree`, sweeps internal nodes (up to `max_candidates`) to locate the
best-fitting root maximizing Pearson correlation `r` between tip date and root-to-tip
genetic distance. For a `RootedTree` or `TimeTree`, measures root-to-tip distances from
`root_node(tr)` (optionally weighted by `branch_rates`).
"""
function clock_signal_check(
    tr::UnrootedTree,
    tip_dates::AbstractVector{<:Real};
    z_thresh::Float64 = 3.0,
    max_candidates::Int = 350
)::ClockSignalReport
    nt = ntips(tr)
    length(tip_dates) == nt || error("tip_dates length ($(length(tip_dates))) != ntips ($nt)")
    dates = Float64.(tip_dates)
    ntot = ntotal_nodes(tr)

    adj = [Tuple{Int, Float64}[] for _ in 1:ntot]
    int_edges = Tuple{Int, Int, Float64}[]
    all_edges = Tuple{Int, Int, Float64}[]
    r_u = root_node(tr)
    for u in 1:ntot
        u == r_u && continue
        p = tr.parent[u]
        w = max(tr.branch_length[u], 0.0)
        push!(adj[u], (p, w)); push!(adj[p], (u, w))
        push!(all_edges, (p, u, w))
        if p > nt && u > nt
            push!(int_edges, (p, u, w))
        end
    end
    edges = isempty(int_edges) ? all_edges : int_edges

    cand_edges = length(edges) <= max_candidates ? edges :
                 edges[round.(Int, range(1, length(edges); length=max_candidates))]
    dist = Vector{Float64}(undef, ntot)
    side = Vector{Int8}(undef, ntot)
    stack = Int[]
    best_root = r_u
    best_corr = -Inf
    best_dt = zeros(Float64, nt)

    d_mean = mean(dates)
    d_centered = dates .- d_mean
    d_ss = sum(x * x for x in d_centered)

    for (u_ep, v_ep, w) in cand_edges
        # Single BFS from u_ep tracking which nodes are behind v_ep (side = -1) vs u_ep (side = +1)
        fill!(dist, -1.0)
        dist[u_ep] = 0.0
        side[u_ep] = Int8(1)
        empty!(stack); push!(stack, u_ep)
        while !isempty(stack)
            curr = pop!(stack)
            dc = dist[curr]
            sc = side[curr]
            @inbounds for (nb, len) in adj[curr]
                if dist[nb] < 0.0
                    dist[nb] = dc + len
                    side[nb] = (curr == u_ep && nb == v_ep) ? Int8(-1) : sc
                    push!(stack, nb)
                end
            end
        end

        if d_ss > 1e-12
            # d_i(x) = a_i + b_i * x for x in [0, 1], where a_i = dist[i], b_i = side[i] * w
            a_mean = 0.0
            b_mean = 0.0
            @inbounds for i in 1:nt
                a_mean += dist[i]
                b_mean += Float64(side[i]) * w
            end
            a_mean /= nt
            b_mean /= nt

            C0 = 0.0; C1 = 0.0
            V0 = 0.0; V1 = 0.0; V2 = 0.0
            @inbounds for i in 1:nt
                ac = dist[i] - a_mean
                bc = Float64(side[i]) * w - b_mean
                dc = d_centered[i]
                C0 += dc * ac
                C1 += dc * bc
                V0 += ac * ac
                V1 += ac * bc
                V2 += bc * bc
            end

            # Exact analytical stationary point of r(x) = (C0 + C1*x) / sqrt(d_ss*(V0 + 2*V1*x + V2*x^2))
            denom = C1 * V1 - C0 * V2
            x_star = abs(denom) > 1e-30 ? clamp((C0 * V1 - C1 * V0) / denom, 0.0, 1.0) : 0.5
            for x in (0.0, x_star, 1.0)
                vx = V0 + 2.0 * V1 * x + V2 * x * x
                corr = vx > 1e-24 ? (C0 + C1 * x) / sqrt(d_ss * vx) : 0.0
                if corr > best_corr
                    best_corr = corr
                    best_root = x <= 0.5 ? u_ep : v_ep
                    @inbounds for i in 1:nt
                        best_dt[i] = dist[i] + Float64(side[i]) * w * x
                    end
                end
            end
        else
            # Homochronous fallback: midpoint along edge minimizing max tip distance
            for x in (0.0, 0.5, 1.0)
                mx = -Inf
                @inbounds for i in 1:nt
                    val = dist[i] + Float64(side[i]) * w * x
                    if val > mx; mx = val; end
                end
                if -mx > best_corr
                    best_corr = -mx
                    best_root = x <= 0.5 ? u_ep : v_ep
                    @inbounds for i in 1:nt
                        best_dt[i] = dist[i] + Float64(side[i]) * w * x
                    end
                end
            end
        end
    end

    return _root_to_tip_regression(best_dt, dates, tr.tip_labels, best_root, z_thresh)
end

function clock_signal_check(
    tr::AbstractPhyloTree,
    tip_dates::AbstractVector{<:Real};
    branch_rates::Union{Nothing, AbstractVector{<:Real}} = nothing,
    z_thresh::Float64 = 3.0
)::ClockSignalReport
    nt = ntips(tr)
    length(tip_dates) == nt || error("tip_dates length ($(length(tip_dates))) != ntips ($nt)")
    dates = Float64.(tip_dates)
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    dist = zeros(Float64, ntot)
    stack = [r]
    while !isempty(stack)
        u = pop!(stack)
        du = dist[u]
        for c in tr.children[u]
            w = max(tr.branch_length[c], 0.0)
            if branch_rates !== nothing
                w *= Float64(branch_rates[c])
            end
            dist[c] = du + w
            push!(stack, c)
        end
    end
    return _root_to_tip_regression(dist[1:nt], dates, tr.tip_labels, r, z_thresh)
end

function clock_signal_check(
    aln::SiteAlignment,
    tip_dates::AbstractVector{<:Real};
    rng::AbstractRNG = MersenneTwister(42),
    z_thresh::Float64 = 3.0,
    max_candidates::Int = 350
)::ClockSignalReport
    ut = aln.alphabet isa DNAAlphabet ?
         adaptive_placement_tree(aln; rng = rng) :
         neighbor_joining(pairwise_distances(aln), aln.taxa)
    return clock_signal_check(ut, tip_dates; z_thresh = z_thresh, max_candidates = max_candidates)
end
