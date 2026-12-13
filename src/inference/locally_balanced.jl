# ==============================================================================
# src/inference/locally_balanced.jl
# Mechanism M3 (Spec §5.2):
# Exact-target Zanella (2020) locally balanced phylogenetic topology operators:
# - InformedNarrowExchangeOperator (TimeTree rooted NNI)
# - InformedUnrootedNNIOperator (UnrootedTree NNI)
#
# Supports two exact-target scoring modes:
# 1. `surrogate = :parsimony`: Ultra-fast bitwise Fitch parsimony surrogate over
#    the closed 3-tree local NNI equivalence class {x, y1, y2} with Zanella's
#    sqrt balancing function g(t) = sqrt(t) and exact forward/reverse Z(x), Z(y).
# 2. `surrogate = :exact_local`: Exact local posterior scoring over {x, y1, y2}
#    (Zanella g(t) = sqrt(t) or Barker/Metropolized-Gibbs), reusing the already-
#    evaluated exact log-joint of the chosen candidate with zero redundant evals.
# ==============================================================================

# ------------------------------------------------------------------------------
# Fast Bitwise Fitch Parsimony Evaluator (supports up to 64 states via UInt64)
# ------------------------------------------------------------------------------

struct FitchParsimonyCache
    tip_masks::Matrix{UInt64}  # (npatterns, ntips)
    weights::Vector{Float64}   # (npatterns,)
    node_masks::Matrix{UInt64} # (npatterns, ntotal_nodes)
    npatterns::Int
end

function build_fitch_cache(aln::SiteAlignment, tree::AbstractPhyloTree)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    ns = nstates(aln.alphabet)
    ns <= 64 || error("FitchParsimonyCache supports at most 64 states")
    np = npatterns(aln)
    tip_masks = zeros(UInt64, np, nt)
    full_mask = ns == 64 ? typemax(UInt64) : ((UInt64(1) << ns) - UInt64(1))

    # Map tree tip labels to alignment row indices
    name_to_row = Dict{String, Int}(nm => i for (i, nm) in enumerate(aln.taxa))
    for u in 1:nt
        row = name_to_row[tree.tip_labels[u]]
        tp_row = aln.patterns.tip_partials[row]
        for p in 1:np
            m = UInt64(0)
            for s in 1:ns
                if tp_row[s, p] > 0.0
                    m |= (UInt64(1) << (s - 1))
                end
            end
            tip_masks[p, u] = m == 0 ? full_mask : m
        end
    end
    node_masks = zeros(UInt64, np, ntot)
    @inbounds for u in 1:nt, p in 1:np
        node_masks[p, u] = tip_masks[p, u]
    end
    return FitchParsimonyCache(tip_masks, copy(aln.patterns.weights), node_masks, np)
end

"""Compute exact weighted Fitch parsimony length of `tree` using bitwise set intersection/union."""
function fitch_parsimony_score!(fc::FitchParsimonyCache, tree::AbstractPhyloTree)::Float64
    nt = ntips(tree)
    np = fc.npatterns
    nm = fc.node_masks
    w = fc.weights
    score = 0.0
    for u in postorder_internal_nodes(tree)
        ch = tree.children[u]
        nch = length(ch)
        if nch == 2
            c1, c2 = ch[1], ch[2]
            @inbounds for p in 1:np
                m1 = nm[p, c1]
                m2 = nm[p, c2]
                inter = m1 & m2
                if inter != UInt64(0)
                    nm[p, u] = inter
                else
                    nm[p, u] = m1 | m2
                    score += w[p]
                end
            end
        elseif nch == 3
            c1, c2, c3 = ch[1], ch[2], ch[3]
            @inbounds for p in 1:np
                m1, m2, m3 = nm[p, c1], nm[p, c2], nm[p, c3]
                inter12 = m1 & m2
                if inter12 != UInt64(0)
                    inter123 = inter12 & m3
                    if inter123 != UInt64(0)
                        nm[p, u] = inter123
                    else
                        nm[p, u] = inter12 | m3
                        score += w[p]
                    end
                else
                    u12 = m1 | m2
                    inter3 = u12 & m3
                    if inter3 != UInt64(0)
                        nm[p, u] = inter3
                        score += w[p]
                    else
                        nm[p, u] = u12 | m3
                        score += 2.0 * w[p]
                    end
                end
            end
        end
    end
    return score
end

function _find_primary_alignment(dag::ModelDAG, tree_name::Symbol)
    for dname in dag.descendants[tree_name]
        nd = dag.nodes[dname]
        if nd isa StochasticNode && nd.clamped && nd.value isa SiteAlignment
            return nd.value::SiteAlignment
        end
    end
    return nothing
end

@inline function _count_eligible_narrow(tr::TimeTree)::Int
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    cnt = 0
    @inbounds for p in (nt + 2):ntot
        aunt = sibling(tr, p)
        if tr.node_heights[aunt] < tr.node_heights[p]
            cnt += 1
        end
    end
    return cnt
end

@inline function _pick_eligible_narrow(tr::TimeTree, rng::AbstractRNG)
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    cnt = _count_eligible_narrow(tr)
    cnt == 0 && return (0, 0)
    target = rand(rng, 1:cnt)
    seen = 0
    @inbounds for p in (nt + 2):ntot
        aunt = sibling(tr, p)
        if tr.node_heights[aunt] < tr.node_heights[p]
            seen += 1
            seen == target && return (p, cnt)
        end
    end
    return (0, cnt)
end

@inline function _apply_narrow_swap!(tr::TimeTree, p::Int, g::Int, c::Int, aunt::Int; update_bl::Bool = true, mark_dirty::Bool = true)
    _replace_child!(tr.children, p, c, aunt)
    _replace_child!(tr.children, g, aunt, c)
    @inbounds begin
        tr.parent[aunt] = p
        tr.parent[c] = g
        if update_bl
            tr.branch_length[aunt] = tr.node_heights[p] - tr.node_heights[aunt]
            tr.branch_length[c] = tr.node_heights[g] - tr.node_heights[c]
        end
    end
    if mark_dirty
        mark_dirty_to_root!(tr, p)
        mark_dirty_to_root!(tr, g)
    end
    return tr
end

# Log-weight under Zanella (2020) balancing function g(t) = sqrt(t):
# log g(exp(beta * (s_y - s_x))) = 0.5 * beta * (s_y - s_x)
@inline _lb_log_weight(sy::Float64, sx::Float64, beta::Float64) = 0.5 * beta * (sy - sx)

# ------------------------------------------------------------------------------
# 1. InformedNarrowExchangeOperator (TimeTree)
# ------------------------------------------------------------------------------

"""
    InformedNarrowExchangeOperator(tree_name; surrogate = :parsimony,
                                   beta = 1.0, weight = 15.0)

Exact-target Zanella (2020) locally balanced Narrow-Exchange operator on `TimeTree`.

Selects an eligible non-root internal node `p` uniformly from the `E(x)` eligible
nodes (`h[aunt] < h[p]`), forming the exact closed 3-topology local class
`{x, y1, y2}` at `p`. Samples `y ∈ {y1, y2}` with probability proportional to
`g(exp(beta * (s(y) - s(x))))` (`g(t) = sqrt(t)`), and corrects with the exact
Metropolis-Hastings ratio accounting for BOTH `E(x) / E(y)` and the forward/reverse
normalizing constants `Z_p(x) / Z_p(y)`.

`surrogate` options:
- `:parsimony`: bitwise Fitch parsimony `s(y) = -fitch(y)` (1 full likelihood eval per step).
- `:exact_local`: exact target log-joint `s(y) = logjoint(y)` (2 incremental likelihood evals,
  zero extra eval at accept/reject, exact locally balanced MH).
"""
mutable struct InformedNarrowExchangeOperator <: AbstractPhyloOperator
    tree_name::Symbol
    surrogate::Symbol
    beta::Float64
    weight::Float64
    stats::OperatorStats
    fitch_cache::Union{Nothing, FitchParsimonyCache}
end

function InformedNarrowExchangeOperator(
    tree_name::Symbol;
    surrogate::Symbol = :parsimony,
    beta::Float64 = 1.0,
    weight::Float64 = 15.0
)
    surrogate in (:parsimony, :exact_local) || error("surrogate must be :parsimony or :exact_local")
    return InformedNarrowExchangeOperator(tree_name, surrogate, Float64(beta), Float64(weight), OperatorStats(), nothing)
end

function step_operator!(op::InformedNarrowExchangeOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    ntips(tr) >= 3 || return false

    p, E_x = _pick_eligible_narrow(tr, rng)
    p == 0 && return false
    g = tr.parent[p]
    aunt = sibling(tr, p)
    c1, c2 = tr.children[p][1], tr.children[p][2]

    lj_x = logjoint(dag)

    if op.surrogate == :parsimony
        if op.fitch_cache === nothing
            aln = _find_primary_alignment(dag, op.tree_name)
            if aln !== nothing && nstates(aln.alphabet) <= 64
                op.fitch_cache = build_fitch_cache(aln, tr)
            end
        end
        fc = op.fitch_cache
        # If no alignment (e.g., prior-only model), fall back to uniform scores (s = 0)
        sx = fc === nothing ? 0.0 : -fitch_parsimony_score!(fc, tr)

        # Evaluate y1 (swap c1 <-> aunt; Fitch ignores branch lengths and dirty flags)
        _apply_narrow_swap!(tr, p, g, c1, aunt; update_bl=false, mark_dirty=false)
        s1 = fc === nothing ? 0.0 : -fitch_parsimony_score!(fc, tr)
        E_1 = _count_eligible_narrow(tr)
        # Undo y1 -> x
        _apply_narrow_swap!(tr, p, g, aunt, c1; update_bl=false, mark_dirty=false)

        # Evaluate y2 (swap c2 <-> aunt)
        _apply_narrow_swap!(tr, p, g, c2, aunt; update_bl=false, mark_dirty=false)
        s2 = fc === nothing ? 0.0 : -fitch_parsimony_score!(fc, tr)
        E_2 = _count_eligible_narrow(tr)
        # Undo y2 -> x
        _apply_narrow_swap!(tr, p, g, aunt, c2; update_bl=false, mark_dirty=false)

        # Forward probabilities q_p(y1|x), q_p(y2|x) using g(t) = sqrt(t)
        lw1_x = _lb_log_weight(s1, sx, op.beta)
        lw2_x = _lb_log_weight(s2, sx, op.beta)
        lZ_x = logaddexp(lw1_x, lw2_x)
        prob1 = exp(lw1_x - lZ_x)

        choose_1 = rand(rng) < prob1
        c_chosen = choose_1 ? c1 : c2
        s_y = choose_1 ? s1 : s2
        s_other = choose_1 ? s2 : s1
        E_y = choose_1 ? E_1 : E_2
        log_q_fwd = -log(E_x) + ((choose_1 ? lw1_x : lw2_x) - lZ_x)

        # Reverse probability from y back to x (neighbors of y at p are {x, y_other})
        lwx_y = _lb_log_weight(sx, s_y, op.beta)
        lwo_y = _lb_log_weight(s_other, s_y, op.beta)
        lZ_y = logaddexp(lwx_y, lwo_y)
        log_q_rev = -log(E_y) + (lwx_y - lZ_y)
        log_hr = log_q_rev - log_q_fwd

        checkpoint!(dag)
        _apply_narrow_swap!(tr, p, g, c_chosen, aunt)
        mark_node_dirty!(dag, op.tree_name)
        acc = _mh_accept_tree!(dag, op.tree_name, lj_x, log_hr, rng)
        acc && (op.stats.accepted += 1)
        return acc
    else
        # :exact_local — evaluate exact logjoint of y1 and y2 using incremental cache
        checkpoint!(dag)
        _apply_narrow_swap!(tr, p, g, c1, aunt)
        mark_node_dirty!(dag, op.tree_name)
        evaluate_tree_move!(dag, op.tree_name)
        lj_1 = logjoint(dag)
        E_1 = _count_eligible_narrow(tr)
        rollback!(dag)

        checkpoint!(dag)
        _apply_narrow_swap!(tr, p, g, c2, aunt)
        mark_node_dirty!(dag, op.tree_name)
        evaluate_tree_move!(dag, op.tree_name)
        lj_2 = logjoint(dag)
        E_2 = _count_eligible_narrow(tr)

        (isfinite(lj_1) || isfinite(lj_2)) || (rollback!(dag); return false)

        lw1_x = isfinite(lj_1) ? _lb_log_weight(lj_1, lj_x, op.beta) : -Inf
        lw2_x = isfinite(lj_2) ? _lb_log_weight(lj_2, lj_x, op.beta) : -Inf
        lZ_x = logaddexp(lw1_x, lw2_x)
        prob1 = exp(lw1_x - lZ_x)

        choose_1 = rand(rng) < prob1
        lj_y = choose_1 ? lj_1 : lj_2
        lj_other = choose_1 ? lj_2 : lj_1
        E_y = choose_1 ? E_1 : E_2
        log_q_fwd = -log(E_x) + ((choose_1 ? lw1_x : lw2_x) - lZ_x)

        lwx_y = _lb_log_weight(lj_x, lj_y, op.beta)
        lwo_y = isfinite(lj_other) ? _lb_log_weight(lj_other, lj_y, op.beta) : -Inf
        lZ_y = logaddexp(lwx_y, lwo_y)
        log_q_rev = -log(E_y) + (lwx_y - lZ_y)
        log_hr = log_q_rev - log_q_fwd

        if isfinite(lj_y) && log(rand(rng)) < (lj_y - lj_x + log_hr)
            if choose_1
                # Currently DAG holds y2; roll back to x and apply y1
                rollback!(dag)
                _apply_narrow_swap!(tr, p, g, c1, aunt)
                mark_node_dirty!(dag, op.tree_name)
                evaluate_tree_move!(dag, op.tree_name)
            end
            # If !choose_1, DAG ALREADY holds exact evaluated y2!
            op.stats.accepted += 1
            return true
        else
            rollback!(dag)
            return false
        end
    end
end

# ------------------------------------------------------------------------------
# 2. InformedUnrootedNNIOperator (UnrootedTree)
# ------------------------------------------------------------------------------

"""
    InformedUnrootedNNIOperator(tree_name; surrogate = :parsimony,
                                beta = 1.0, weight = 15.0)

Exact-target Zanella (2020) locally balanced NNI operator on `UnrootedTree`.
At a uniformly random internal edge `(parent[u], u)`, evaluates the two NNI
neighbors `{y1, y2}` (exact closed 3-tree equivalence class with constant
neighborhood size `n - 3`), proposes with `g(t) = sqrt(t)`, and applies the
exact MH acceptance correction.
"""
mutable struct InformedUnrootedNNIOperator <: AbstractPhyloOperator
    tree_name::Symbol
    surrogate::Symbol
    beta::Float64
    weight::Float64
    stats::OperatorStats
    fitch_cache::Union{Nothing, FitchParsimonyCache}
end

function InformedUnrootedNNIOperator(
    tree_name::Symbol;
    surrogate::Symbol = :parsimony,
    beta::Float64 = 1.0,
    weight::Float64 = 15.0
)
    surrogate in (:parsimony, :exact_local) || error("surrogate must be :parsimony or :exact_local")
    return InformedUnrootedNNIOperator(tree_name, surrogate, Float64(beta), Float64(weight), OperatorStats(), nothing)
end

@inline function _apply_unrooted_nni!(tr::UnrootedTree, u::Int, p::Int, c::Int, sib::Int; mark_dirty::Bool = true)
    _replace_child!(tr.children, u, c, sib)
    _replace_child!(tr.children, p, sib, c)
    @inbounds begin
        tr.parent[sib] = u
        tr.parent[c] = p
    end
    if mark_dirty
        mark_dirty_to_root!(tr, u)
        mark_dirty_to_root!(tr, p)
    end
    return tr
end

function step_operator!(op::InformedUnrootedNNIOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::UnrootedTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    ntot <= nt + 1 && return false

    u = rand(rng, (nt + 2):ntot)
    p = tr.parent[u]
    length(tr.children[u]) == 2 || return false
    c1, c2 = tr.children[u][1], tr.children[u][2]
    # Pick a canonical other child `sib` of `p` (zero-alloc)
    ch_p = tr.children[p]
    n_other = 0
    @inbounds for x in ch_p
        x != u && (n_other += 1)
    end
    n_other == 0 && return false
    k_pick = n_other == 1 ? 1 : rand(rng, 1:n_other)
    sib = 0
    seen_o = 0
    @inbounds for x in ch_p
        if x != u
            seen_o += 1
            if seen_o == k_pick
                sib = x
                break
            end
        end
    end

    lj_x = logjoint(dag)

    if op.surrogate == :parsimony
        if op.fitch_cache === nothing
            aln = _find_primary_alignment(dag, op.tree_name)
            if aln !== nothing && nstates(aln.alphabet) <= 64
                op.fitch_cache = build_fitch_cache(aln, tr)
            end
        end
        fc = op.fitch_cache
        sx = fc === nothing ? 0.0 : -fitch_parsimony_score!(fc, tr)

        _apply_unrooted_nni!(tr, u, p, c1, sib; mark_dirty=false)
        s1 = fc === nothing ? 0.0 : -fitch_parsimony_score!(fc, tr)
        _apply_unrooted_nni!(tr, u, p, sib, c1; mark_dirty=false)

        _apply_unrooted_nni!(tr, u, p, c2, sib; mark_dirty=false)
        s2 = fc === nothing ? 0.0 : -fitch_parsimony_score!(fc, tr)
        _apply_unrooted_nni!(tr, u, p, sib, c2; mark_dirty=false)

        lw1_x = _lb_log_weight(s1, sx, op.beta)
        lw2_x = _lb_log_weight(s2, sx, op.beta)
        lZ_x = logaddexp(lw1_x, lw2_x)
        choose_1 = rand(rng) < exp(lw1_x - lZ_x)

        c_chosen = choose_1 ? c1 : c2
        s_y = choose_1 ? s1 : s2
        s_other = choose_1 ? s2 : s1
        log_q_fwd = (choose_1 ? lw1_x : lw2_x) - lZ_x
        lwx_y = _lb_log_weight(sx, s_y, op.beta)
        lwo_y = _lb_log_weight(s_other, s_y, op.beta)
        log_q_rev = lwx_y - logaddexp(lwx_y, lwo_y)
        log_hr = log_q_rev - log_q_fwd

        checkpoint!(dag)
        _apply_unrooted_nni!(tr, u, p, c_chosen, sib)
        mark_node_dirty!(dag, op.tree_name)
        acc = _mh_accept_tree!(dag, op.tree_name, lj_x, log_hr, rng)
        acc && (op.stats.accepted += 1)
        return acc
    else
        checkpoint!(dag)
        _apply_unrooted_nni!(tr, u, p, c1, sib)
        mark_node_dirty!(dag, op.tree_name)
        evaluate_tree_move!(dag, op.tree_name)
        lj_1 = logjoint(dag)
        rollback!(dag)

        checkpoint!(dag)
        _apply_unrooted_nni!(tr, u, p, c2, sib)
        mark_node_dirty!(dag, op.tree_name)
        evaluate_tree_move!(dag, op.tree_name)
        lj_2 = logjoint(dag)

        (isfinite(lj_1) || isfinite(lj_2)) || (rollback!(dag); return false)

        lw1_x = isfinite(lj_1) ? _lb_log_weight(lj_1, lj_x, op.beta) : -Inf
        lw2_x = isfinite(lj_2) ? _lb_log_weight(lj_2, lj_x, op.beta) : -Inf
        lZ_x = logaddexp(lw1_x, lw2_x)
        choose_1 = rand(rng) < exp(lw1_x - lZ_x)

        lj_y = choose_1 ? lj_1 : lj_2
        lj_other = choose_1 ? lj_2 : lj_1
        log_q_fwd = (choose_1 ? lw1_x : lw2_x) - lZ_x
        lwx_y = _lb_log_weight(lj_x, lj_y, op.beta)
        lwo_y = isfinite(lj_other) ? _lb_log_weight(lj_other, lj_y, op.beta) : -Inf
        log_q_rev = lwx_y - logaddexp(lwx_y, lwo_y)
        log_hr = log_q_rev - log_q_fwd

        if isfinite(lj_y) && log(rand(rng)) < (lj_y - lj_x + log_hr)
            if choose_1
                rollback!(dag)
                _apply_unrooted_nni!(tr, u, p, c1, sib)
                mark_node_dirty!(dag, op.tree_name)
                evaluate_tree_move!(dag, op.tree_name)
            end
            op.stats.accepted += 1
            return true
        else
            rollback!(dag)
            return false
        end
    end
end
