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

    # Active nodes and working distance matrix
    active = collect(1:nt)
    D = Matrix{Float64}(D_in)
    # Allocate internal nodes from ntot down to nt + 2, leaving nt + 1 as the final trifurcating root!
    next_internal = ntot

    while length(active) > 3
        k = length(active)
        row_sum = vec(sum(D; dims=2))
        best_q = Inf
        bi, bj = 1, 2
        for i in 1:(k - 1)
            for j in (i + 1):k
                q = (k - 2) * D[i, j] - row_sum[i] - row_sum[j]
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
        di = 0.5 * dij + (row_sum[bi] - row_sum[bj]) / (2.0 * (k - 2))
        dj = dij - di

        parent[ni_node] = u
        parent[nj_node] = u
        push!(children[u], ni_node, nj_node)
        bl[ni_node] = max(di, min_branch_length)
        bl[nj_node] = max(dj, min_branch_length)

        # Build updated distance matrix of size (k - 1)
        keep = [idx for idx in 1:k if idx != bi && idx != bj]
        new_active = [active[keep]; u]
        new_k = k - 1
        new_D = zeros(Float64, new_k, new_k)
        for a in 1:(new_k - 1)
            for b in (a + 1):(new_k - 1)
                val = D[keep[a], keep[b]]
                new_D[a, b] = val
                new_D[b, a] = val
            end
            du = 0.5 * (D[keep[a], bi] + D[keep[a], bj] - dij)
            new_D[a, new_k] = du
            new_D[new_k, a] = du
        end
        active = new_active
        D = new_D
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

    while length(active) > 1
        k = length(active)
        best_d = Inf
        bi, bj = 1, 2
        for i in 1:(k - 1), j in (i + 1):k
            if D[i, j] < best_d
                best_d = D[i, j]
                bi, bj = i, j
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

        keep = [idx for idx in 1:k if idx != bi && idx != bj]
        new_k = k - 1
        new_active = [active[keep]; u]
        new_sizes = [sizes[keep]; sizes[bi] + sizes[bj]]
        new_D = zeros(Float64, new_k, new_k)
        si, sj = sizes[bi], sizes[bj]
        for a in 1:(new_k - 1)
            for b in (a + 1):(new_k - 1)
                val = D[keep[a], keep[b]]
                new_D[a, b] = val
                new_D[b, a] = val
            end
            du = (si * D[keep[a], bi] + sj * D[keep[a], bj]) / (si + sj)
            new_D[a, new_k] = du
            new_D[new_k, a] = du
        end
        active = new_active
        sizes = new_sizes
        D = new_D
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
