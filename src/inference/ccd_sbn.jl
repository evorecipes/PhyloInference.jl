# ==============================================================================
# src/inference/ccd_sbn.jl
# Mechanism M6 (Spec §7.1 & §7.4):
# Exact Rooted Conditional Clade Distribution (CCD1 / Rooted SBN, Larget 2013;
# Zhang & Matsen 2018) with per-clade conditional node-height distribution and
# exact-target Independence Metropolis-Hastings operator (mixed defensively with
# ergodic local phylogenetic MCMC operators).
# ==============================================================================

const CladeSplit = Tuple{BitSet, BitSet}

@inline function _canonical_split(c1::BitSet, c2::BitSet)::CladeSplit
    return first(c1) < first(c2) ? (c1, c2) : (c2, c1)
end

"""
    ConditionalCladeDistribution

Exact normalized Rooted Conditional Clade Distribution (`CCD1` / Rooted SBN)
over binary rooted `TimeTree`s on a fixed canonical sorted taxon set `taxa`,
augmented with per-clade conditional node-height distributions:
- Root gap `h_root - lb_root ~ LogNormal(root_mu, root_sigma)`
- Non-root internal clade relative height
  `logit((h_C - lb_C) / (h_parent - lb_C)) ~ Normal(clade_mu[C], clade_sigma[C])`

Provides exact `ccd_topology_logpdf`, exact joint `ccd_logpdf`, and exact
ancestral sampling `sample_ccd_tree`.
"""
struct ConditionalCladeDistribution
    taxa::Vector{String}                                   # canonical sorted tip labels
    root_clade::BitSet                                     # BitSet(1:n)
    split_probs::Dict{BitSet, Vector{Tuple{CladeSplit, Float64}}}  # clade => [(split, prob), ...]
    split_logp::Dict{BitSet, Dict{CladeSplit, Float64}}    # clade => (split => log prob)
    root_mu::Float64
    root_sigma::Float64
    clade_mu::Dict{BitSet, Float64}
    clade_sigma::Dict{BitSet, Float64}
    default_sigma::Float64
    min_gap::Float64
end

"""
    fit_ccd(trees::AbstractVector{<:TimeTree};
            pseudocount::Float64 = 0.0,
            height_scale::Float64 = 1.25,
            min_sigma::Float64 = 0.25,
            min_gap::Float64 = 1e-7) -> ConditionalCladeDistribution

Fit an exact normalized `ConditionalCladeDistribution` (`CCD1`) and per-clade
conditional node-height model from a pilot collection of rooted `TimeTree`s.
`height_scale > 1.0` inflates proposal standard deviations defensively so
importance tails cover the true posterior.
"""
function fit_ccd(
    trees::AbstractVector{<:TimeTree};
    pseudocount::Float64 = 0.0,
    height_scale::Float64 = 1.25,
    min_sigma::Float64 = 0.25,
    min_gap::Float64 = 1e-7
)
    isempty(trees) && error("Cannot fit CCD from empty tree collection")
    taxa = sort(trees[1].tip_labels)
    nt = length(taxa)
    root_clade = BitSet(1:nt)

    split_counts = Dict{BitSet, Dict{CladeSplit, Float64}}()
    root_log_gaps = Float64[]
    clade_logits = Dict{BitSet, Vector{Float64}}()

    for tr in trees
        clades = _rooted_clades(tr, taxa)
        # Compute descendant max tip height (lb) per node
        ntot = ntotal_nodes(tr)
        lb = zeros(Float64, ntot)
        for u in postorder_nodes(tr)
            if u <= nt
                lb[u] = tr.node_heights[u]
            else
                lb[u] = maximum(lb[c] for c in tr.children[u]) + min_gap
            end
        end

        r = root_node(tr)
        rgap = tr.node_heights[r] - lb[r]
        if rgap > 1e-12
            push!(root_log_gaps, log(rgap))
        end

        for u in (nt + 1):ntot
            cu = clades[u]
            ch = tr.children[u]
            length(ch) == 2 || continue
            sp = _canonical_split(clades[ch[1]], clades[ch[2]])
            d = get!(split_counts, cu, Dict{CladeSplit, Float64}())
            d[sp] = get(d, sp, 0.0) + 1.0

            if u != r
                p = tr.parent[u]
                span = tr.node_heights[p] - lb[u]
                if span > 1e-12
                    frac = clamp((tr.node_heights[u] - lb[u]) / span, 1e-6, 1.0 - 1e-6)
                    eta = log(frac / (1.0 - frac))
                    push!(get!(clade_logits, cu, Float64[]), eta)
                end
            end
        end
    end

    # Normalize exact conditional split probabilities for every observed non-singleton clade
    split_probs = Dict{BitSet, Vector{Tuple{CladeSplit, Float64}}}()
    split_logp = Dict{BitSet, Dict{CladeSplit, Float64}}()
    for (clade, counts_dict) in split_counts
        tot = sum(values(counts_dict)) + pseudocount * length(counts_dict)
        vec = Tuple{CladeSplit, Float64}[]
        lpd = Dict{CladeSplit, Float64}()
        for (sp, cnt) in counts_dict
            pr = (cnt + pseudocount) / tot
            push!(vec, (sp, pr))
            lpd[sp] = log(pr)
        end
        # Sort descending by probability for faster sampling
        sort!(vec; by = x -> -x[2])
        split_probs[clade] = vec
        split_logp[clade] = lpd
    end

    root_mu = isempty(root_log_gaps) ? 0.0 : mean(root_log_gaps)
    root_sd_raw = length(root_log_gaps) >= 2 ? std(root_log_gaps) : 0.5
    root_sigma = max(min_sigma, height_scale * root_sd_raw)

    clade_mu = Dict{BitSet, Float64}()
    clade_sigma = Dict{BitSet, Float64}()
    for (clade, etas) in clade_logits
        clade_mu[clade] = mean(etas)
        sd_raw = length(etas) >= 2 ? std(etas) : 1.0
        clade_sigma[clade] = max(min_sigma, height_scale * sd_raw)
    end

    return ConditionalCladeDistribution(
        taxa, root_clade, split_probs, split_logp,
        root_mu, root_sigma, clade_mu, clade_sigma, 1.5, min_gap
    )
end

"""Exact topology log-probability `log q_CCD(τ)` (returns `-Inf` if any split is outside support)."""
function ccd_topology_logpdf(ccd::ConditionalCladeDistribution, tree::TimeTree)::Float64
    clades = _rooted_clades(tree, ccd.taxa)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    lp = 0.0
    for u in (nt + 1):ntot
        cu = clades[u]
        ch = tree.children[u]
        length(ch) == 2 || return -Inf
        lpd = get(ccd.split_logp, cu, nothing)
        lpd === nothing && return -Inf
        sp = _canonical_split(clades[ch[1]], clades[ch[2]])
        lsp = get(lpd, sp, -Inf)
        isfinite(lsp) || return -Inf
        lp += lsp
    end
    return lp
end

"""Exact joint log-density `log q_CCD(τ, h) = log q_CCD(τ) + log q(h | τ)` in node-height coordinates."""
function ccd_logpdf(ccd::ConditionalCladeDistribution, tree::TimeTree)::Float64
    is_valid_timetree(tree) || return -Inf
    clades = _rooted_clades(tree, ccd.taxa)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)

    # Descendant tip lower bounds lb[u]
    lb = zeros(Float64, ntot)
    for u in postorder_nodes(tree)
        if u <= nt
            lb[u] = tree.node_heights[u]
        else
            lb[u] = maximum(lb[c] for c in tree.children[u]) + ccd.min_gap
        end
    end

    lp = 0.0
    # Root gap density: gap ~ LogNormal(root_mu, root_sigma)
    rgap = tree.node_heights[r] - lb[r]
    rgap > 0.0 || return -Inf
    lp += logpdf(LogNormal(ccd.root_mu, ccd.root_sigma), rgap)

    for u in (nt + 1):ntot
        cu = clades[u]
        ch = tree.children[u]
        length(ch) == 2 || return -Inf
        lpd = get(ccd.split_logp, cu, nothing)
        lpd === nothing && return -Inf
        sp = _canonical_split(clades[ch[1]], clades[ch[2]])
        lsp = get(lpd, sp, -Inf)
        isfinite(lsp) || return -Inf
        lp += lsp

        if u != r
            p = tree.parent[u]
            span = tree.node_heights[p] - lb[u]
            span > 1e-14 || return -Inf
            frac = (tree.node_heights[u] - lb[u]) / span
            (frac > 1e-12 && frac < 1.0 - 1e-12) || return -Inf
            eta = log(frac / (1.0 - frac))
            mu_c = get(ccd.clade_mu, cu, 0.0)
            sd_c = get(ccd.clade_sigma, cu, ccd.default_sigma)
            # Change of variables: d(eta)/d(h_u) = 1 / (span * frac * (1 - frac))
            lp += logpdf(Normal(mu_c, sd_c), eta) - log(span) - log(frac) - log(1.0 - frac)
        end
    end
    return lp
end

"""
    sample_ccd_tree(ccd::ConditionalCladeDistribution, template::TimeTree,
                    rng::AbstractRNG = Random.default_rng()) -> (TimeTree, Float64)

Draw an independent rooted `TimeTree` `(τ, h) ~ q_CCD` matching `template`'s
exact tip labels and tip heights, returning `(tree, ccd_logpdf(ccd, tree))`.
"""
function sample_ccd_tree(
    ccd::ConditionalCladeDistribution,
    template::TimeTree,
    rng::AbstractRNG = Random.default_rng()
)
    nt = ntips(template)
    ntot = 2 * nt - 1
    r = nt + 1

    # Map canonical sorted taxon index -> template tip slot (1..nt)
    name_to_slot = Dict{String, Int}(lbl => i for (i, lbl) in enumerate(template.tip_labels))
    canon_to_slot = Int[name_to_slot[nm] for nm in ccd.taxa]

    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    heights = zeros(Float64, ntot)
    @inbounds for i in 1:nt
        heights[i] = template.node_heights[i]
    end
    node_clades = Vector{BitSet}(undef, ntot)
    for (ci, slot) in enumerate(canon_to_slot)
        node_clades[slot] = BitSet((ci,))
    end

    # 1. Sample topology top-down from root_clade (assigning internal slot IDs nt+1 .. 2nt-1)
    next_int = Ref(r + 1)
    log_q_topo = Ref(0.0)

    function build_node!(slot::Int, clade::BitSet)
        node_clades[slot] = clade
        if length(clade) == 1
            return slot
        end
        sp_vec = ccd.split_probs[clade]
        u = rand(rng)
        acc = 0.0
        chosen_sp = sp_vec[end][1]
        chosen_p = sp_vec[end][2]
        for (sp, pr) in sp_vec
            acc += pr
            if u <= acc
                chosen_sp = sp
                chosen_p = pr
                break
            end
        end
        log_q_topo[] += log(chosen_p)
        c1_set, c2_set = chosen_sp

        c1_slot = if length(c1_set) == 1
            canon_to_slot[first(c1_set)]
        else
            s = next_int[]; next_int[] += 1; s
        end
        c2_slot = if length(c2_set) == 1
            canon_to_slot[first(c2_set)]
        else
            s = next_int[]; next_int[] += 1; s
        end
        parent[c1_slot] = slot
        parent[c2_slot] = slot
        push!(children[slot], c1_slot, c2_slot)
        build_node!(c1_slot, c1_set)
        build_node!(c2_slot, c2_set)
        return slot
    end

    build_node!(r, ccd.root_clade)

    # 2. Compute descendant lower bounds bottom-up
    lb = zeros(Float64, ntot)
    # Build postorder via simple recursion from r
    order_post = Int[]
    function dfs_post(u::Int)
        for c in children[u]
            dfs_post(c)
        end
        push!(order_post, u)
    end
    dfs_post(r)
    for u in order_post
        if u <= nt
            lb[u] = heights[u]
        else
            lb[u] = maximum(lb[c] for c in children[u]) + ccd.min_gap
        end
    end

    # 3. Sample node heights top-down (preorder) and accumulate exact log q(h | τ)
    log_q_h = 0.0
    rgap = rand(rng, LogNormal(ccd.root_mu, ccd.root_sigma))
    heights[r] = lb[r] + rgap
    log_q_h += logpdf(LogNormal(ccd.root_mu, ccd.root_sigma), rgap)

    for u in reverse(order_post)
        (u <= nt || u == r) && continue
        p = parent[u]
        span = heights[p] - lb[u]
        cu = node_clades[u]
        mu_c = get(ccd.clade_mu, cu, 0.0)
        sd_c = get(ccd.clade_sigma, cu, ccd.default_sigma)
        eta = clamp(mu_c + sd_c * randn(rng), -20.0, 20.0)
        frac = eta >= 0.0 ? 1.0 / (1.0 + exp(-eta)) : (ex = exp(eta); ex / (1.0 + ex))
        heights[u] = lb[u] + span * frac
        log_q_h += logpdf(Normal(mu_c, sd_c), eta) - log(span) - log(frac) - log(1.0 - frac)
    end

    tr = copy(template)
    copyto!(tr.parent, parent)
    for u in 1:ntot
        tr.children[u] = children[u]
    end
    copyto!(tr.node_heights, heights)
    sync_branch_lengths!(tr)
    mark_all_dirty!(tr)
    return tr, log_q_topo[] + log_q_h
end

"""
    CCDTopologyOperator(tree_name, ccd; weight = 6.0)

Exact-target Independence Metropolis-Hastings operator proposing full rooted
`TimeTree`s `(τ, h) ~ q_CCD` from a fixed, pre-fitted [`ConditionalCladeDistribution`](@ref).

To guarantee full support and ergodicity, ALWAYS combine with ergodic local moves
(`NarrowExchangeOperator`, `SubtreeSlideOperator`, `NodeHeightOperator`)!
When the current state `x` lies outside `ccd`'s finite split support, `ccd_logpdf(ccd, x) == -Inf`,
so the operator immediately rejects (preserving exact detailed balance for the true posterior!).
"""
mutable struct CCDTopologyOperator <: AbstractPhyloOperator
    tree_name::Symbol
    ccd::ConditionalCladeDistribution
    weight::Float64
    stats::OperatorStats
    out_of_support_skips::Int
end
CCDTopologyOperator(tree_name::Symbol, ccd::ConditionalCladeDistribution; weight::Float64 = 6.0) =
    CCDTopologyOperator(tree_name, ccd, Float64(weight), OperatorStats(), 0)

function step_operator!(op::CCDTopologyOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    lq_x = ccd_logpdf(op.ccd, tr)
    if !isfinite(lq_x)
        # Current state is outside CCD support -> reverse density is 0 -> exact MH rejects!
        op.out_of_support_skips += 1
        return false
    end

    tr_new, lq_y = sample_ccd_tree(op.ccd, tr, rng)
    (isfinite(lq_y) && is_valid_timetree(tr_new)) || return false

    log_hr = lq_x - lq_y
    lj_old = logjoint(dag)
    checkpoint!(dag)
    copy_into!(tr, tr_new)
    mark_all_dirty!(tr)
    mark_node_dirty!(dag, op.tree_name)

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, log_hr, rng)
    acc && (op.stats.accepted += 1)
    return acc
end
