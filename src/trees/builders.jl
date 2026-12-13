# ==============================================================================
# src/trees/builders.jl
# Distance matrices, Neighbor-Joining (NJ), UPGMA, midpoint rooting, and
# Robinson-Foulds (RF) topological distance.
# ==============================================================================

"""
    pairwise_distances(aln::SiteAlignment; correction::Symbol = :JC) -> Matrix{Float64}

Compute a symmetric `ntaxa × ntaxa` pairwise evolutionary distance matrix from
an alignment. `correction` may be `:p` (uncorrected Hamming distance) or `:JC`
(Jukes-Cantor / Poisson generalized to `nstates`).
"""
function pairwise_distances(aln::SiteAlignment; correction::Symbol = :JC)
    nt = ntaxa(aln)
    ns = nstates(aln)
    pats = aln.patterns
    D = zeros(Float64, nt, nt)
    max_p = (ns - 1) / ns

    for i in 1:nt
        for j in (i + 1):nt
            diffs = 0
            valid = 0
            @inbounds for p in 1:pats.npatterns
                si = pats.tip_states[p, i]
                sj = pats.tip_states[p, j]
                if si > 0 && sj > 0
                    w = pats.weights[p]
                    valid += w
                    if si != sj
                        diffs += w
                    end
                end
            end
            p_dist = valid > 0 ? diffs / valid : 0.5
            d = if correction == :p
                p_dist
            else
                # Generalized Jukes-Cantor / Poisson correction
                p_clamped = min(p_dist, max_p - 1e-4)
                -max_p * log(1.0 - p_clamped / max_p)
            end
            D[i, j] = d
            D[j, i] = d
        end
    end
    return D
end

function pairwise_distances(pa::PartitionedAlignment; correction::Symbol = :JC)
    nt = ntaxa(pa)
    D = zeros(Float64, nt, nt)
    total_sites = 0
    for part in pa.partitions
        w = nsites(part)
        D .+= w .* pairwise_distances(part; correction=correction)
        total_sites += w
    end
    D ./= max(total_sites, 1)
    return D
end

"""
    neighbor_joining(D::AbstractMatrix{<:Real}, taxa::Vector{String};
                     min_branch_length::Float64 = 1e-6) -> UnrootedTree

Construct an [`UnrootedTree`](@ref) via Saitou & Nei (1987) Neighbor-Joining.
"""
function neighbor_joining(D_in::AbstractMatrix{<:Real}, taxa::Vector{String}; min_branch_length::Float64 = 1e-6)
    nt = length(taxa)
    nt >= 3 || error("Neighbor-Joining requires at least 3 taxa (got $nt)")
    size(D_in) == (nt, nt) || error("Distance matrix dimensions must match length(taxa)")

    # Standard unrooted binary tree has nt tips and nt - 2 internal nodes (trifurcating root at nt + 1)
    ni = nt - 2
    ntot = nt + ni
    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    bl = zeros(Float64, ntot)

    # Active nodes and working distance matrix (updated in-place: O(N^2) memory, zero per-step matrix allocs!)
    active = collect(1:nt)
    D = Matrix{Float64}(D_in)
    row_sum = Vector{Float64}(undef, nt)
    @inbounds for i in 1:nt
        s = 0.0
        for j in 1:nt
            s += D[j, i]
        end
        row_sum[i] = s
    end
    # Allocate internal nodes from ntot down to nt + 2, leaving nt + 1 as the final trifurcating root!
    next_internal = ntot
    k = nt

    @inbounds while k > 3
        km2 = Float64(k - 2)
        best_q = Inf
        bi, bj = 1, 2
        # Traverse column-major for L1-friendly contiguous loads of D[i, j]
        for j in 2:k
            rj = row_sum[j]
            for i in 1:(j - 1)
                q = km2 * D[i, j] - row_sum[i] - rj
                if q < best_q
                    best_q = q
                    bi, bj = i, j
                end
            end
        end

        u = next_internal
        next_internal -= 1
        ni_node = active[bi]
        nj_node = active[bj]

        dij = D[bi, bj]
        di = 0.5 * dij + (row_sum[bi] - row_sum[bj]) / (2.0 * km2)
        dj = dij - di

        parent[ni_node] = u
        parent[nj_node] = u
        push!(children[u], ni_node, nj_node)
        bl[ni_node] = max(di, min_branch_length)
        bl[nj_node] = max(dj, min_branch_length)

        # Overwrite slot bi with new node u and swap slot bj with last active slot k (O(k) update!)
        active[bi] = u
        new_rs_u = 0.0
        for m in 1:k
            if m == bi || m == bj
                continue
            end
            dm_i = D[m, bi]
            dm_j = D[m, bj]
            du = 0.5 * (dm_i + dm_j - dij)
            D[m, bi] = du
            D[bi, m] = du
            row_sum[m] = row_sum[m] - dm_i - dm_j + du
            new_rs_u += du
        end
        D[bi, bi] = 0.0
        row_sum[bi] = new_rs_u

        if bj != k
            active[bj] = active[k]
            row_sum[bj] = row_sum[k]
            for m in 1:(k - 1)
                if m == bj
                    D[bj, bj] = 0.0
                else
                    v = D[m, k]
                    D[m, bj] = v
                    D[bj, m] = v
                end
            end
        end
        k -= 1
    end

    # Final 3 active nodes join at root = nt + 1
    root = nt + 1
    n1, n2, n3 = active[1], active[2], active[3]
    d12, d13, d23 = D[1, 2], D[1, 3], D[2, 3]
    b1 = max(0.5 * (d12 + d13 - d23), min_branch_length)
    b2 = max(0.5 * (d12 + d23 - d13), min_branch_length)
    b3 = max(0.5 * (d13 + d23 - d12), min_branch_length)

    for (c, b) in ((n1, b1), (n2, b2), (n3, b3))
        parent[c] = root
        push!(children[root], c)
        bl[c] = b
    end

    return UnrootedTree(nt, ni, copy(taxa), parent, children, bl, trues(ntot))
end

neighbor_joining(aln::Union{SiteAlignment, PartitionedAlignment}; correction::Symbol = :JC) =
    neighbor_joining(pairwise_distances(aln; correction=correction), taxa_names(aln))

"""
    upgma(D::AbstractMatrix{<:Real}, taxa::Vector{String};
          tip_dates::Union{Nothing, AbstractVector{<:Real}} = nothing,
          min_branch_length::Float64 = 1e-6) -> TimeTree

Construct a strictly bifurcating [`TimeTree`](@ref) via UPGMA clustering.
When `tip_dates` are heterochronous, internal node heights are enforced to be
strictly greater than their children's heights (`max(height_upgma, max_child + min_branch_length)`).
"""
function upgma(
    D_in::AbstractMatrix{<:Real},
    taxa::Vector{String};
    tip_dates::Union{Nothing, AbstractVector{<:Real}} = nothing,
    min_branch_length::Float64 = 1e-6
)
    nt = length(taxa)
    nt >= 2 || error("UPGMA requires at least 2 taxa")
    ni = nt - 1
    ntot = nt + ni

    tdates = tip_dates === nothing ? zeros(Float64, nt) : Float64.(tip_dates)
    length(tdates) == nt || error("tip_dates length must match ntips")
    max_td = maximum(tdates)

    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    heights = zeros(Float64, ntot)
    for i in 1:nt
        heights[i] = max_td - tdates[i]
    end

    active = collect(1:nt)
    sizes = ones(Int, nt)
    D = Matrix{Float64}(D_in)
    # Assign internals from ntot down to nt + 1 so root ends up at nt + 1!
    next_internal = ntot
    k = nt

    @inbounds while k > 1
        best_d = Inf
        bi, bj = 1, 2
        for j in 2:k
            for i in 1:(j - 1)
                dij = D[i, j]
                if dij < best_d
                    best_d = dij
                    bi, bj = i, j
                end
            end
        end

        u = next_internal
        next_internal -= 1
        ci = active[bi]
        cj = active[bj]

        parent[ci] = u
        parent[cj] = u
        push!(children[u], ci, cj)

        h_prop = 0.5 * best_d
        h_min = max(heights[ci], heights[cj]) + min_branch_length
        heights[u] = max(h_prop, h_min)

        si = sizes[bi]; sj = sizes[bj]
        inv_s = 1.0 / (si + sj)
        active[bi] = u
        sizes[bi] = si + sj
        for m in 1:k
            if m == bi || m == bj
                continue
            end
            du = (si * D[m, bi] + sj * D[m, bj]) * inv_s
            D[m, bi] = du
            D[bi, m] = du
        end
        D[bi, bi] = 0.0

        if bj != k
            active[bj] = active[k]
            sizes[bj] = sizes[k]
            for m in 1:(k - 1)
                if m == bj
                    D[bj, bj] = 0.0
                else
                    v = D[m, k]
                    D[m, bj] = v
                    D[bj, m] = v
                end
            end
        end
        k -= 1
    end

    bl = zeros(Float64, ntot)
    meta = [Dict{String, Any}() for _ in 1:ntot]
    tt = TimeTree(nt, ni, copy(taxa), parent, children, tdates, max_td, heights, bl, meta, trues(ntot))
    sync_branch_lengths!(tt)
    return tt
end

upgma(aln::Union{SiteAlignment, PartitionedAlignment}; tip_dates = nothing, correction::Symbol = :JC) =
    upgma(pairwise_distances(aln; correction=correction), taxa_names(aln); tip_dates=tip_dates)

# ------------------------------------------------------------------------------
# Randomized Stepwise-Addition Fitch Parsimony Tree Builder (DNA / AA / Codon)
# ------------------------------------------------------------------------------

"""
    parsimony_stepwise_tree(aln::SiteAlignment; rng::AbstractRNG = Random.default_rng(),
                            init_branch_length::Float64 = 1e-3) -> UnrootedTree

Construct a fast randomized stepwise-addition maximum-parsimony [`UnrootedTree`](@ref)
for any `SiteAlignment` with `<= 64` states (DNA, RNA, amino acid, or codon) using exact
bitmask Fitch scoring across all variable site patterns. Useful as a diverse multi-start
initializer for `fit_ml` on polytomy-heavy viral alignments.
"""
function parsimony_stepwise_tree(
    aln::SiteAlignment;
    rng::AbstractRNG = Random.default_rng(),
    init_branch_length::Float64 = 1e-3
)::UnrootedTree
    nt = ntaxa(aln)
    ns = nstates(aln)
    (nt <= 3 || ns > 64) && return neighbor_joining(pairwise_distances(aln), aln.taxa)

    pats = aln.patterns
    full_mask = ns == 64 ? typemax(UInt64) : ((UInt64(1) << ns) - UInt64(1))
    var_pats = Int[]
    var_w = Int[]
    @inbounds for p in 1:pats.npatterns
        first_s = UInt64(0)
        is_var = false
        for i in 1:nt
            tp = pats.tip_partials[i]
            m = UInt64(0)
            for s in 1:ns
                if tp[s, p] > 0.0
                    m |= (UInt64(1) << (s - 1))
                end
            end
            if m != full_mask && m != UInt64(0)
                if first_s == UInt64(0)
                    first_s = m
                elseif m != first_s
                    is_var = true
                    break
                end
            end
        end
        if is_var
            push!(var_pats, p)
            push!(var_w, pats.weights[p])
        end
    end

    n_var = length(var_pats)
    tip_mask = Matrix{UInt64}(undef, n_var, nt)
    @inbounds for i in 1:nt
        tp = pats.tip_partials[i]
        for (j, p) in enumerate(var_pats)
            m = UInt64(0)
            for s in 1:ns
                if tp[s, p] > 0.0
                    m |= (UInt64(1) << (s - 1))
                end
            end
            tip_mask[j, i] = m == UInt64(0) ? full_mask : m
        end
    end

    order = randperm(rng, nt)
    ntot = 2 * nt - 2
    r = nt + 1
    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    bl = fill(init_branch_length, ntot)
    bl[r] = 0.0

    t1, t2, t3 = order[1], order[2], order[3]
    children[r] = Int[t1, t2, t3]
    parent[t1] = r; parent[t2] = r; parent[t3] = r

    down_m = fill(full_mask, n_var, ntot)
    up_m   = fill(full_mask, n_var, ntot)
    @inbounds for i in 1:nt, j in 1:n_var
        down_m[j, i] = tip_mask[j, i]
    end

    active_edges = Int[t1, t2, t3]
    next_int = nt + 2
    preorder = sizehint!(Int[], ntot)
    stack = sizehint!(Int[], ntot)

    @inbounds for step in 4:nt
        tip_new = order[step]
        best_e = active_edges[1]
        if n_var == 0
            best_e = active_edges[rand(rng, 1:length(active_edges))]
        else
            empty!(preorder); empty!(stack)
            push!(stack, r)
            while !isempty(stack)
                u = pop!(stack)
                push!(preorder, u)
                for c in children[u]
                    c > nt && push!(stack, c)
                end
            end
            # Downward Fitch pass (reverse preorder)
            for k in length(preorder):-1:1
                u = preorder[k]
                ch = children[u]
                if length(ch) == 2
                    c1, c2 = ch[1], ch[2]
                    for j in 1:n_var
                        a = down_m[j, c1]; b = down_m[j, c2]
                        inter = a & b
                        down_m[j, u] = inter != UInt64(0) ? inter : (a | b)
                    end
                elseif length(ch) == 3
                    c1, c2, c3 = ch[1], ch[2], ch[3]
                    for j in 1:n_var
                        a = down_m[j, c1]; b = down_m[j, c2]; d = down_m[j, c3]
                        ab = a & b; t = ab != UInt64(0) ? ab : (a | b)
                        td = t & d
                        down_m[j, u] = td != UInt64(0) ? td : (t | d)
                    end
                end
            end
            # Upward Fitch pass (preorder from root)
            for u in preorder
                ch = children[u]
                nch = length(ch)
                for idx in 1:nch
                    c = ch[idx]
                    if u == r
                        s1 = ch[idx == 1 ? 2 : 1]
                        s2 = ch[idx == 3 ? 2 : 3]
                        for j in 1:n_var
                            a = down_m[j, s1]; b = down_m[j, s2]
                            inter = a & b
                            up_m[j, c] = inter != UInt64(0) ? inter : (a | b)
                        end
                    else
                        sib = ch[idx == 1 ? 2 : 1]
                        for j in 1:n_var
                            a = up_m[j, u]; b = down_m[j, sib]
                            inter = a & b
                            up_m[j, c] = inter != UInt64(0) ? inter : (a | b)
                        end
                    end
                end
            end

            best_cost = typemax(Int)
            n_ties = 0
            for e in active_edges
                cost = 0
                for j in 1:n_var
                    a = down_m[j, e]; b = up_m[j, e]; x = tip_mask[j, tip_new]
                    ab = a & b
                    m_e = ab != UInt64(0) ? ab : (a | b)
                    if (m_e & x) == UInt64(0)
                        cost += var_w[j]
                        cost > best_cost && break
                    end
                end
                if cost < best_cost
                    best_cost = cost
                    best_e = e
                    n_ties = 1
                elseif cost == best_cost
                    n_ties += 1
                    if rand(rng) * n_ties < 1.0
                        best_e = e
                    end
                end
            end
        end

        w = next_int; next_int += 1
        pe = parent[best_e]
        for idx in eachindex(children[pe])
            if children[pe][idx] == best_e
                children[pe][idx] = w
                break
            end
        end
        parent[w] = pe
        children[w] = Int[best_e, tip_new]
        parent[best_e] = w
        parent[tip_new] = w
        push!(active_edges, w)
        push!(active_edges, tip_new)
    end

    return UnrootedTree(nt, nt - 2, copy(aln.taxa), parent, children, bl, trues(ntot))
end

# ------------------------------------------------------------------------------
# Bipartitions & Robinson-Foulds (RF) Distance
# ------------------------------------------------------------------------------

"""
    bipartitions(tree::AbstractPhyloTree) -> Set{BitSet}

Return the set of nontrivial unrooted splits (canonicalized so taxon 1 is never
in the represented half of the split, indexed by taxon name order).
"""
function bipartitions(tree::AbstractPhyloTree, taxon_order::Vector{String} = sort(tree.tip_labels))
    name_to_id = Dict(name => i for (i, name) in enumerate(taxon_order))
    nt = length(taxon_order)
    all_bits = BitSet(1:nt)
    subtrees = [BitSet() for _ in 1:ntotal_nodes(tree)]

    for u in postorder_nodes(tree)
        if u <= tree.ntips
            push!(subtrees[u], name_to_id[tree.tip_labels[u]])
        else
            bs = subtrees[u]
            for c in tree.children[u]
                union!(bs, subtrees[c])
            end
        end
    end

    splits = Set{BitSet}()
    r = root_node(tree)
    for u in 1:ntotal_nodes(tree)
        u == r && continue
        bs = subtrees[u]
        sz = length(bs)
        (sz <= 1 || sz >= nt - 1) && continue
        canon = (1 in bs) ? setdiff(all_bits, bs) : bs
        push!(splits, canon)
    end
    return splits
end

"""
    rf_distance(t1::AbstractPhyloTree, t2::AbstractPhyloTree; normalized::Bool = false)

Compute the unrooted Robinson-Foulds symmetric difference between two trees on the same taxa.
"""
function rf_distance(t1::AbstractPhyloTree, t2::AbstractPhyloTree; normalized::Bool = false)
    taxa = sort(t1.tip_labels)
    sort(t2.tip_labels) == taxa || error("Trees must share the exact same taxon set for RF distance")
    s1 = bipartitions(t1, taxa)
    s2 = bipartitions(t2, taxa)
    dist = length(symdiff(s1, s2))
    if normalized
        max_splits = 2 * max(length(taxa) - 3, 1)
        return dist / max_splits
    end
    return dist
end
