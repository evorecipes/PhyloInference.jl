# ==============================================================================
# src/inference/bactrian_operators.jl
# Mechanism M1 (Spec §3 & §5.1):
# - Bimodal Bactrian proposal kernels (Yang & Rodriguez 2013; Thawornwattana 2018)
# - Logit-interval Bactrian node-height moves
# - Joint Tree + Clock + Population-Size UpDown operator
# - Coordinated Height-Rate operator for UncorrelatedRelaxedClock (UCLN/UCED)
#   preserving expected branch substitutions t_k * r_k with exact Jacobian.
# ==============================================================================

"""
    bactrian_draw(rng::AbstractRNG, m::Float64 = 0.95) -> Float64

Draw from the zero-mean, unit-variance symmetric bimodal Bactrian distribution:
`0.5 * Normal(-m, sqrt(1 - m^2)) + 0.5 * Normal(+m, sqrt(1 - m^2))` for `0 <= m < 1`.
"""
@inline function bactrian_draw(rng::AbstractRNG, m::Float64 = 0.95)::Float64
    s = sqrt(1.0 - m * m)
    sign_val = rand(rng, Bool) ? 1.0 : -1.0
    return sign_val * m + s * randn(rng)
end

@inline _logit_safe(p::Float64) = log(p / (1.0 - p))
@inline _logistic_safe(x::Float64) = x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : (ex = exp(x); ex / (1.0 + ex))

# ------------------------------------------------------------------------------
# 1. Bactrian Scalar & Positive-Vector Operators
# ------------------------------------------------------------------------------

"""Bactrian multiplicative scale proposal `x' = x * exp(delta * z)` (log HR = `delta * z`)."""
mutable struct BactrianScaleOperator <: AbstractPhyloOperator
    name::Symbol
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianScaleOperator(name::Symbol; delta::Float64 = 0.30, m::Float64 = 0.95, weight::Float64 = 5.0) =
    BactrianScaleOperator(name, delta, m, weight, OperatorStats())

function step_operator!(op::BactrianScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    x_old = Float64(dag[op.name])
    lj_old = logjoint(dag)
    checkpoint!(dag)
    u = op.delta * bactrian_draw(rng, op.m)
    x_new = x_old * exp(u)
    (isfinite(x_new) && x_new > 0.0) || (rollback!(dag); return false)
    set_value!(dag, op.name, x_new)
    acc = _mh_accept_general!(dag, lj_old, u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Bactrian symmetric slide proposal `x' = x + width * z` (log HR = 0)."""
mutable struct BactrianSlideOperator <: AbstractPhyloOperator
    name::Symbol
    width::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianSlideOperator(name::Symbol; width::Float64 = 0.15, m::Float64 = 0.95, weight::Float64 = 5.0) =
    BactrianSlideOperator(name, width, m, weight, OperatorStats())

function step_operator!(op::BactrianSlideOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    x_old = Float64(dag[op.name])
    x_new = x_old + op.width * bactrian_draw(rng, op.m)
    isfinite(x_new) || return false
    nd = dag.nodes[op.name]
    if nd isa StochasticNode && nd.last_dist isa UnivariateDistribution
        dist = nd.last_dist
        (x_new > minimum(dist) && x_new < maximum(dist)) || return false
    end
    lj_old = logjoint(dag)
    checkpoint!(dag)
    set_value!(dag, op.name, x_new)
    acc = _mh_accept_general!(dag, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Bactrian element-wise scale operator on a positive vector node (e.g. `branch_rates`)."""
mutable struct BactrianVectorScaleOperator <: AbstractPhyloOperator
    name::Symbol
    skip_index::Int # e.g. root node index (0 = none)
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianVectorScaleOperator(name::Symbol; skip_index::Int = 0, delta::Float64 = 0.35, m::Float64 = 0.95, weight::Float64 = 15.0) =
    BactrianVectorScaleOperator(name, skip_index, delta, m, weight, OperatorStats())

function step_operator!(op::BactrianVectorScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    vec_old = dag[op.name]::Vector{Float64}
    n = length(vec_old)
    n == 0 && return false
    idx = if op.skip_index >= 1 && op.skip_index <= n && n > 1
        k = rand(rng, 1:(n - 1))
        k >= op.skip_index ? k + 1 : k
    else
        rand(rng, 1:n)
    end
    lj_old = logjoint(dag)
    checkpoint!(dag)
    u = op.delta * bactrian_draw(rng, op.m)
    new_v = vec_old[idx] * exp(u)
    (isfinite(new_v) && new_v > 0.0) || (rollback!(dag); return false)
    vec_new = copy(vec_old)
    vec_new[idx] = new_v
    set_value!(dag, op.name, vec_new)
    acc = _mh_accept_general!(dag, lj_old, u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

# ------------------------------------------------------------------------------
# 2. Bactrian TimeTree Height, Scale, SubtreeSlide, & Joint UpDown Operators
# ------------------------------------------------------------------------------

"""
    BactrianNodeHeightOperator(tree_name; sigma = 0.6, m = 0.95, weight = 12.0)

Logit-transformed bimodal Bactrian proposal on a random non-root internal node
height `h_u ∈ (h_lo, h_hi)`. Exact Hastings ratio:
`log HR = log(p'(1 - p')) - log(p(1 - p))`, where `p = (h_u - h_lo) / (h_hi - h_lo)`.
"""
mutable struct BactrianNodeHeightOperator <: AbstractPhyloOperator
    tree_name::Symbol
    sigma::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianNodeHeightOperator(tree_name::Symbol; sigma::Float64 = 0.60, m::Float64 = 0.95, weight::Float64 = 12.0) =
    BactrianNodeHeightOperator(tree_name, sigma, m, weight, OperatorStats())

function step_operator!(op::BactrianNodeHeightOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    ntot <= nt + 1 && return false

    u = rand(rng, (nt + 2):ntot)
    p_node = tr.parent[u]
    c1 = tr.children[u][1]
    c2 = tr.children[u][2]
    h_hi = tr.node_heights[p_node]
    h_lo = max(tr.node_heights[c1], tr.node_heights[c2])
    span = h_hi - h_lo
    span > 1e-12 || return false

    h_old = tr.node_heights[u]
    p_old = (h_old - h_lo) / span
    (p_old > 1e-12 && p_old < 1.0 - 1e-12) || return false
    eta_old = _logit_safe(p_old)
    eta_new = eta_old + op.sigma * bactrian_draw(rng, op.m)
    p_new = _logistic_safe(eta_new)
    (p_new > 1e-12 && p_new < 1.0 - 1e-12) || return false
    h_new = h_lo + p_new * span

    log_hr = log(p_new * (1.0 - p_new)) - log(p_old * (1.0 - p_old))

    lj_old = logjoint(dag)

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
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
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

    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, log_hr, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Bactrian root height gap scaler (log HR = `u`)."""
mutable struct BactrianRootHeightScaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianRootHeightScaleOperator(tree_name::Symbol; delta::Float64 = 0.25, m::Float64 = 0.95, weight::Float64 = 5.0) =
    BactrianRootHeightScaleOperator(tree_name, delta, m, weight, OperatorStats())

function step_operator!(op::BactrianRootHeightScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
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
    u = op.delta * bactrian_draw(rng, op.m)
    h_new = h_lo + gap * exp(u)
    isfinite(h_new) || return false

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

"""Bactrian global tree height scaler (log HR = `ninternal * u`)."""
mutable struct BactrianTreeScaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianTreeScaleOperator(tree_name::Symbol; delta::Float64 = 0.12, m::Float64 = 0.95, weight::Float64 = 5.0) =
    BactrianTreeScaleOperator(tree_name, delta, m, weight, OperatorStats())

function step_operator!(op::BactrianTreeScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ni = ninternal(tr)

    lj_old = logjoint(dag)
    checkpoint!(dag)
    u = op.delta * bactrian_draw(rng, op.m)
    mult = exp(u)
    isfinite(mult) || (rollback!(dag); return false)
    @inbounds for node in (nt + 1):ntotal_nodes(tr)
        tr.node_heights[node] *= mult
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

"""
    BactrianUpDownOperator(tree_name, down_names, up_names; delta = 0.12, m = 0.95, weight = 8.0)

Joint Bactrian UpDown operator scaling `TimeTree` internal heights and all scalar/vector
nodes in `up_names` (e.g. `:Ne`) by `exp(u)` while scaling all scalar/vector nodes in
`down_names` (e.g. `:clock_rate`, `:ucln_mean`, `:branch_rates`) by `exp(-u)`.
Exact log Hastings ratio accounts for every scaled dimension:
`log HR = (ninternal + dim_up - dim_down) * u`.
"""
mutable struct BactrianUpDownOperator <: AbstractPhyloOperator
    tree_name::Symbol
    down_names::Vector{Symbol}
    up_names::Vector{Symbol}
    skip_vector_idx::Dict{Symbol, Int}
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
function BactrianUpDownOperator(
    tree_name::Symbol,
    down_names::Vector{Symbol},
    up_names::Vector{Symbol} = Symbol[];
    skip_vector_idx::Dict{Symbol, Int} = Dict{Symbol, Int}(),
    delta::Float64 = 0.12,
    m::Float64 = 0.95,
    weight::Float64 = 8.0
)
    return BactrianUpDownOperator(tree_name, down_names, up_names, skip_vector_idx, delta, m, weight, OperatorStats())
end
BactrianUpDownOperator(tree_name::Symbol, rate_name::Symbol; pop_name::Union{Nothing, Symbol} = nothing, delta::Float64 = 0.12, m::Float64 = 0.95, weight::Float64 = 8.0) =
    BactrianUpDownOperator(tree_name, [rate_name], pop_name === nothing ? Symbol[] : [pop_name]; delta=delta, m=m, weight=weight)

function step_operator!(op::BactrianUpDownOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ni = ninternal(tr)

    lj_old = logjoint(dag)
    checkpoint!(dag)
    u = op.delta * bactrian_draw(rng, op.m)
    mult = exp(u)
    inv_mult = exp(-u)
    (isfinite(mult) && isfinite(inv_mult)) || (rollback!(dag); return false)

    @inbounds for node in (nt + 1):ntotal_nodes(tr)
        tr.node_heights[node] *= mult
    end
    if !is_valid_timetree(tr)
        rollback!(dag)
        return false
    end
    sync_branch_lengths!(tr)
    mark_all_dirty!(tr)
    mark_node_dirty!(dag, op.tree_name)

    dim_net = ni
    for nm in op.up_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            skip = get(op.skip_vector_idx, nm, 0)
            vnew = copy(Float64.(val))
            for i in eachindex(vnew)
                i == skip && continue
                vnew[i] *= mult
                dim_net += 1
            end
            set_value!(dag, nm, vnew)
        else
            set_value!(dag, nm, Float64(val) * mult)
            dim_net += 1
        end
    end
    for nm in op.down_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            skip = get(op.skip_vector_idx, nm, 0)
            vnew = copy(Float64.(val))
            for i in eachindex(vnew)
                i == skip && continue
                vnew[i] *= inv_mult
                dim_net -= 1
            end
            set_value!(dag, nm, vnew)
        else
            set_value!(dag, nm, Float64(val) * inv_mult)
            dim_net -= 1
        end
    end

    acc = _mh_accept_general!(dag, lj_old, dim_net * u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""Bactrian Subtree Slide operator on `TimeTree` (exact symmetric Bactrian jump, incremental dirtying)."""
mutable struct BactrianSubtreeSlideOperator <: AbstractPhyloOperator
    tree_name::Symbol
    sigma::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianSubtreeSlideOperator(tree_name::Symbol; sigma::Float64 = 0.25, m::Float64 = 0.95, weight::Float64 = 15.0) =
    BactrianSubtreeSlideOperator(tree_name, sigma, m, weight, OperatorStats())

function step_operator!(op::BactrianSubtreeSlideOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    ntips(tr) >= 3 || return false

    i = rand(rng, 1:(ntot - 1))
    i >= r && (i += 1)
    p = tr.parent[i]
    sib = sibling(tr, i)

    delta = op.sigma * bactrian_draw(rng, op.m)
    h_new = tr.node_heights[p] + delta
    (isfinite(h_new) && h_new > tr.node_heights[i]) || return false

    lj_old = logjoint(dag)
    gp = tr.parent[p]

    # Fast O(1) local undo when slide stays within the same branch (no topology change)
    same_branch = (delta < 0.0 && h_new > tr.node_heights[sib]) ||
                  (delta >= 0.0 && (gp == 0 || h_new < tr.node_heights[gp]))
    if same_branch && _can_fast_tree_local(dag, op.tree_name)
        h_old = tr.node_heights[p]
        c1 = tr.children[p][1]
        c2 = tr.children[p][2]
        _checkpoint_tree_local!(dag, op.tree_name)
        @inbounds begin
            tr.node_heights[p] = h_new
            if gp != 0
                tr.branch_length[p] = tr.node_heights[gp] - h_new
            end
            tr.branch_length[c1] = h_new - tr.node_heights[c1]
            tr.branch_length[c2] = h_new - tr.node_heights[c2]
        end
        mark_dirty_to_root!(tr, p)
        evaluate_tree_move!(dag, op.tree_name)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old)
            op.stats.accepted += 1
            return true
        else
            @inbounds begin
                tr.node_heights[p] = h_old
                if gp != 0
                    tr.branch_length[p] = tr.node_heights[gp] - h_old
                end
                tr.branch_length[c1] = h_old - tr.node_heights[c1]
                tr.branch_length[c2] = h_old - tr.node_heights[c2]
            end
            clear_dirty!(tr)
            _rollback_tree_local!(dag, op.tree_name)
            return false
        end
    end

    # Pre-check downward slide feasibility BEFORE full checkpoint!
    down_curr = 0
    down_n_choices = 0
    if delta < 0.0 && h_new <= tr.node_heights[sib]
        curr = sib
        while !isempty(tr.children[curr]) && tr.node_heights[curr] > h_new
            down_n_choices += 1
            curr = tr.children[curr][rand(rng, 1:2)]
        end
        tr.node_heights[curr] < h_new || return false
        down_curr = curr
    end

    checkpoint!(dag)
    log_hr = 0.0

    if delta < 0.0
        if h_new > tr.node_heights[sib]
            tr.node_heights[p] = h_new
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
        else
            curr = down_curr
            log_hr = down_n_choices * log(2.0)

            if gp == 0
                tr.parent[sib] = 0
                _remove_child!(tr.children, p, sib)
            else
                _replace_child!(tr.children, gp, p, sib)
                tr.parent[sib] = gp
                _remove_child!(tr.children, p, sib)
            end

            target_p = tr.parent[curr]
            _replace_child!(tr.children, target_p, curr, p)
            tr.parent[p] = target_p
            push!(tr.children[p], curr)
            tr.parent[curr] = p
            tr.node_heights[p] = h_new

            if gp == 0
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
        if gp == 0
            tr.node_heights[p] = h_new
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
        elseif h_new < tr.node_heights[gp]
            tr.node_heights[p] = h_new
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
        else
            curr = gp
            n_crossed = 1
            while tr.parent[curr] != 0 && h_new > tr.node_heights[tr.parent[curr]]
                curr = tr.parent[curr]
                n_crossed += 1
            end
            log_hr = -n_crossed * log(2.0)

            _replace_child!(tr.children, gp, p, sib)
            tr.parent[sib] = gp
            _remove_child!(tr.children, p, sib)

            top_p = tr.parent[curr]
            if top_p == 0
                tr.parent[p] = 0
                push!(tr.children[p], curr)
                tr.parent[curr] = p
                tr.node_heights[p] = h_new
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
# 3. Coordinated Height-Rate Operator for Relaxed Clocks (Spec §5.1)
# ------------------------------------------------------------------------------

"""
    CoordinatedHeightRateOperator(tree_name, rates_name; sigma = 0.60, m = 0.95, weight = 15.0)

Jointly updates an internal node height `h_u` (both non-root and root) and its
incident branch rates `(r_u, r_{c1}, r_{c2})` (or `(r_{c1}, r_{c2})` at the root)
so that the expected substitution lengths `t_k * r_k` on all incident branches remain
**strictly invariant**!

Because `t_k * r_k` is unchanged, the sequence log-likelihood is invariant (avoiding
expensive full pruning on accepted moves and gliding smoothly along the relaxed-clock
height-rate ridge), while the exact Jacobian determinant of the triangular map is:
- Non-root internal node `u`:
  `log HR = log(p'(1 - p') / (p(1 - p))) + log(t_u / t_u') + log(t_{c1} / t_{c1}') + log(t_{c2} / t_{c2}')`
- Root node `r` (gap scaled by `exp(w)`):
  `log HR = w + log(t_{c1} / t_{c1}') + log(t_{c2} / t_{c2}')`
"""
mutable struct CoordinatedHeightRateOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    sigma::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
CoordinatedHeightRateOperator(tree_name::Symbol, rates_name::Symbol; sigma::Float64 = 0.60, m::Float64 = 0.95, weight::Float64 = 15.0) =
    CoordinatedHeightRateOperator(tree_name, rates_name, sigma, m, weight, OperatorStats())

function step_operator!(op::CoordinatedHeightRateOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    rates_old = dag[op.rates_name]::Vector{Float64}
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    ntot > nt || return false

    u = rand(rng, (nt + 1):ntot)
    c1, c2 = tr.children[u][1], tr.children[u][2]
    h_c1 = tr.node_heights[c1]
    h_c2 = tr.node_heights[c2]
    h_lo = max(h_c1, h_c2)
    h_old = tr.node_heights[u]

    t_c1_old = h_old - h_c1
    t_c2_old = h_old - h_c2
    (t_c1_old > 1e-12 && t_c2_old > 1e-12) || return false

    rates_new = copy(rates_old)
    log_hr = 0.0
    h_new = h_old

    if u == r
        gap_old = h_old - h_lo
        gap_old > 1e-12 || return false
        w = 0.5 * op.sigma * bactrian_draw(rng, op.m)
        gap_new = gap_old * exp(w)
        (isfinite(gap_new) && gap_new > 1e-12) || return false
        h_new = h_lo + gap_new
        t_c1_new = h_new - h_c1
        t_c2_new = h_new - h_c2
        rates_new[c1] = rates_old[c1] * (t_c1_old / t_c1_new)
        rates_new[c2] = rates_old[c2] * (t_c2_old / t_c2_new)
        log_hr = w + log(t_c1_old / t_c1_new) + log(t_c2_old / t_c2_new)
    else
        p_node = tr.parent[u]
        h_hi = tr.node_heights[p_node]
        span = h_hi - h_lo
        span > 1e-12 || return false
        t_u_old = h_hi - h_old
        t_u_old > 1e-12 || return false

        p_old = (h_old - h_lo) / span
        (p_old > 1e-12 && p_old < 1.0 - 1e-12) || return false
        eta_new = _logit_safe(p_old) + op.sigma * bactrian_draw(rng, op.m)
        p_new = _logistic_safe(eta_new)
        (p_new > 1e-12 && p_new < 1.0 - 1e-12) || return false
        h_new = h_lo + p_new * span

        t_u_new = h_hi - h_new
        t_c1_new = h_new - h_c1
        t_c2_new = h_new - h_c2
        (t_u_new > 1e-12 && t_c1_new > 1e-12 && t_c2_new > 1e-12) || return false

        rates_new[u] = rates_old[u] * (t_u_old / t_u_new)
        rates_new[c1] = rates_old[c1] * (t_c1_old / t_c1_new)
        rates_new[c2] = rates_old[c2] * (t_c2_old / t_c2_new)
        log_hr = log(p_new * (1.0 - p_new)) - log(p_old * (1.0 - p_old)) +
                 log(t_u_old / t_u_new) + log(t_c1_old / t_c1_new) + log(t_c2_old / t_c2_new)
    end

    # Fast exact likelihood-invariant evaluation:
    # Since t_k' * r_k' == t_k * r_k to machine precision on all branches, ONLY the
    # tree prior and branch-rate prior (and deterministic clock object) change!
    # We update tree & rates, re-evaluate ONLY non-CTMC dirty nodes (prior terms),
    # and keep the PhyloCTMC cache clean (verifying invariance in tests!).
    lj_old = logjoint(dag)
    checkpoint!(dag)
    tr.node_heights[u] = h_new
    sync_branch_lengths!(tr)
    # Note: do NOT mark tree dirty for CTMC pruning since branch_substitutions are identical!
    tnd = dag.nodes[op.tree_name]::StochasticNode
    tnd.dirty = true
    rnd = dag.nodes[op.rates_name]::StochasticNode
    rnd.value = rates_new
    rnd.dirty = true
    # Update deterministic clock descendants, but skip PhyloCTMC re-pruning because
    # expected branch substitutions r_k * t_k are strictly invariant!
    for dname in dag.descendants[op.rates_name]
        dnd = dag.nodes[dname]
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag)
            dnd.dirty = false
        elseif dnd isa StochasticNode
            if dnd.last_dist isa PhyloCTMC
                # Refresh PhyloCTMC wrapper to point to updated clock without re-pruning
                dnd.last_dist = dnd.dist_fn(dag)
            else
                dnd.dirty = true
            end
        end
    end
    for dname in dag.descendants[op.tree_name]
        dnd = dag.nodes[dname]
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag)
            dnd.dirty = false
        elseif dnd isa StochasticNode
            if dnd.last_dist isa PhyloCTMC
                # Refresh PhyloCTMC wrapper to point to updated clock without re-pruning
                dnd.last_dist = dnd.dist_fn(dag)
            else
                dnd.dirty = true
            end
        end
    end
    # Recompute dirty non-CTMC stochastic nodes (tree prior & branch_rates prior)
    tnd.logp = _eval_stochastic_logp(tnd, dag)
    tnd.dirty = false
    rnd.logp = _eval_stochastic_logp(rnd, dag)
    rnd.dirty = false
    for name in dag.order
        nd = dag.nodes[name]
        if nd isa StochasticNode && nd.dirty && !(nd.last_dist isa PhyloCTMC)
            nd.logp = _eval_stochastic_logp(nd, dag)
            nd.dirty = false
        end
    end

    lj_new = logjoint(dag)
    if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
        op.stats.accepted += 1
        return true
    else
        rollback!(dag)
        return false
    end
end

"""
    UCLNStdevRescaleOperator(tree_name, rates_name, mean_name, stdev_name;
                             skip_index = -1, delta = 0.25, m = 0.95, weight = 6.0)

Exact non-centered (z-score-preserving) funnel-breaking operator for `UCLNClock`.
Jointly proposes `sd' = sd * exp(u)` and rescales every branch rate
`log r'_k = μ' + (sd'/sd) * (log r_k - μ)` (where `μ = log(mean_rate) - 0.5 * sd^2`),
keeping every standardized normal deviate `z_k = (log r_k - μ) / sd` strictly constant.

Exact log-Hastings ratio for the lower-triangular bijection `(sd, r) -> (sd', r')`:
`log |det J| = (m_active + 1) * u + sum_{k active} (log r'_k - log r_k)`,
which analytically cancels ALL `m_active` branch-rate LogNormal prior ratios to 0,
eliminating Neal's funnel (`sd -> 0`) regardless of tree size `N`.
"""
mutable struct UCLNStdevRescaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    mean_name::Symbol
    stdev_name::Symbol
    skip_index::Int # -1 = auto (0 if ProductDistribution over all ntot, else root_node(tr))
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
UCLNStdevRescaleOperator(
    tree_name::Symbol, rates_name::Symbol, mean_name::Symbol, stdev_name::Symbol;
    skip_index::Int = -1, delta::Float64 = 0.25, m::Float64 = 0.95, weight::Float64 = 6.0
) = UCLNStdevRescaleOperator(tree_name, rates_name, mean_name, stdev_name, skip_index, delta, m, weight, OperatorStats())

function step_operator!(op::UCLNStdevRescaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    sd_old = Float64(dag[op.stdev_name])
    mean_r = Float64(dag[op.mean_name])
    (sd_old > 0.0 && mean_r > 0.0) || return false
    rates_old = dag[op.rates_name]::Vector{Float64}
    n = length(rates_old)
    n >= 1 || return false

    u = op.delta * bactrian_draw(rng, op.m)
    ratio = exp(u)
    sd_new = sd_old * ratio
    (isfinite(sd_new) && sd_new > 1e-8 && sd_new < 50.0) || return false

    # Check open-support bounds on stdev prior before mutating
    snd = dag.nodes[op.stdev_name]
    if snd isa StochasticNode && snd.last_dist isa UnivariateDistribution
        dist = snd.last_dist
        (sd_new > minimum(dist) && sd_new < maximum(dist)) || return false
    end

    # Always skip the unused root slot by default (matching BactrianVectorScaleOperator & BactrianUpDownOperator)
    skip = op.skip_index < 0 ? root_node(dag[op.tree_name]::TimeTree) : op.skip_index

    mu_old = log(mean_r) - 0.5 * sd_old * sd_old
    mu_new = log(mean_r) - 0.5 * sd_new * sd_new

    rates_new = Vector{Float64}(undef, n)
    sum_dlogr = 0.0
    m_active = 0
    @inbounds for k in 1:n
        rk = rates_old[k]
        if k == skip
            rates_new[k] = rk
            continue
        end
        (rk > 0.0 && isfinite(rk)) || return false
        lr_old = log(rk)
        lr_new = mu_new + ratio * (lr_old - mu_old)
        (isfinite(lr_new) && lr_new > -50.0 && lr_new < 50.0) || return false
        r_new = exp(lr_new)
        (r_new > 0.0 && isfinite(r_new)) || return false
        rates_new[k] = r_new
        sum_dlogr += (lr_new - lr_old)
        m_active += 1
    end
    m_active >= 1 || return false

    log_hr = (m_active + 1) * u + sum_dlogr
    lj_old = logjoint(dag)
    checkpoint!(dag)
    set_value!(dag, op.stdev_name, sd_new)
    set_value!(dag, op.rates_name, rates_new)
    tr = dag[op.tree_name]::TimeTree
    mark_all_dirty!(tr)
    acc = _mh_accept_general!(dag, lj_old, log_hr, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""
    UCLNRateSwapOperator(tree_name, rates_name; delta = 0.25, m = 0.95, weight = 10.0)

Fast O(depth) dirty-path-only paired branch-rate operator for `UncorrelatedRelaxedClock`.
On each step, chooses two distinct active (non-root) branches `i, j`:
- 50% **Rate Swap**: `(r_i, r_j) -> (r_j, r_i)` (`log_hr = 0.0`, zero branch-rate prior change!).
- 50% **Geometric-Mean-Preserving Pair Scale**: `r'_i = r_i * exp(u), r'_j = r_j * exp(-u)`
  with Bactrian `u` (`log_hr = 0.0`, Jacobian `exp(u) * exp(-u) = 1.0`).
Only marks paths from `i` and `j` to the root dirty, avoiding full-tree pruning.
"""
mutable struct UCLNRateSwapOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
UCLNRateSwapOperator(
    tree_name::Symbol, rates_name::Symbol;
    delta::Float64 = 0.25, m::Float64 = 0.95, weight::Float64 = 10.0
) = UCLNRateSwapOperator(tree_name, rates_name, delta, m, weight, OperatorStats())

function step_operator!(op::UCLNRateSwapOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    r_idx = root_node(tr)
    rates_old = dag[op.rates_name]::Vector{Float64}
    n = length(rates_old)
    n >= 3 || return false

    # Pick two distinct non-root branch indices
    i = rand(rng, 1:n)
    while i == r_idx; i = rand(rng, 1:n); end
    j = rand(rng, 1:n)
    while j == r_idx || j == i; j = rand(rng, 1:n); end

    ri = rates_old[i]; rj = rates_old[j]
    (ri > 0.0 && rj > 0.0) || return false

    rates_new = copy(rates_old)
    if rand(rng) < 0.5
        # Symmetric swap: zero Hastings ratio & zero branch-rate prior change
        rates_new[i] = rj
        rates_new[j] = ri
    else
        # Constant-product Bactrian pair scale: det J = exp(u)*exp(-u) = 1 => log_hr = 0
        u = op.delta * bactrian_draw(rng, op.m)
        s = exp(u)
        ri_new = ri * s
        rj_new = rj / s
        (isfinite(ri_new) && isfinite(rj_new) && ri_new > 1e-12 && rj_new > 1e-12 && ri_new < 1e4 && rj_new < 1e4) || return false
        rates_new[i] = ri_new
        rates_new[j] = rj_new
    end

    lj_old = logjoint(dag)
    checkpoint!(dag)
    set_value!(dag, op.rates_name, rates_new)
    mark_dirty_to_root!(tr, i)
    mark_dirty_to_root!(tr, j)
    # Mark tree dirty only along i and j paths without forcing full-tree recomputation!
    for dname in dag.descendants[op.rates_name]
        dnd = dag.nodes[dname]
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag)
            dnd.dirty = false
        elseif dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC
            dnd.last_dist = dnd.dist_fn(dag)
            dnd.logp = _eval_ctmc_incremental!(dnd, dag)
            dnd.dirty = false
        elseif dnd isa StochasticNode
            dnd.dirty = true
        end
    end
    rnd = dag.nodes[op.rates_name]::StochasticNode
    rnd.logp = _eval_stochastic_logp(rnd, dag)
    rnd.dirty = false
    for name in dag.order
        nd = dag.nodes[name]
        if nd isa StochasticNode && nd.dirty
            nd.logp = _eval_stochastic_logp(nd, dag)
            nd.dirty = false
        end
    end

    lj_new = logjoint(dag)
    if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old)
        op.stats.accepted += 1
        return true
    else
        rollback!(dag)
        return false
    end
end

function _eval_ctmc_incremental!(dnd::StochasticNode, dag::ModelDAG)::Float64
    dist = dnd.last_dist::PhyloCTMC
    if dnd.cache === nothing
        dnd.cache = make_likelihood_cache(dist.backend, dnd.value, dist.tree, dist.sub_model, dist.rate_model)
        return tree_loglikelihood!(dnd.cache, dist.tree, dist.sub_model, dist.rate_model, dist.clock; force_full=true)
    end
    return tree_loglikelihood!(dnd.cache, dist.tree, dist.sub_model, dist.rate_model, dist.clock; force_full=false)
end

"""
    UCLNNonCenteredHMCOperator(tree_name, rates_name, mean_name, stdev_name;
                               n_leapfrog = 4, step_size = 0.15, weight = 4.0)

Exact symplectic Hamiltonian Monte Carlo block operator in **non-centered isotropic
coordinates** `(η = log(ucld_mean), τ = log(ucld_stdev), z_1, ..., z_m)` where
`log r_k = η - 0.5 * exp(2τ) + exp(τ) * z_k`.

In `(η, τ, z)` coordinates, the LogNormal branch-rate prior and Jacobian cancel
analytically to an exact isotropic standard normal `-0.5 * sum(z_k^2)` (completely
eliminating Neal's funnel), and each leapfrog step updates ALL `2n - 2` branch rates
plus `(ucld_mean, ucld_stdev)` simultaneously in ONE \$O(N)\$ analytical gradient pass.
"""
mutable struct UCLNNonCenteredHMCOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    mean_name::Symbol
    stdev_name::Symbol
    n_leapfrog::Int
    step_size::Float64
    weight::Float64
    stats::OperatorStats
end
UCLNNonCenteredHMCOperator(
    tree_name::Symbol, rates_name::Symbol, mean_name::Symbol, stdev_name::Symbol;
    n_leapfrog::Int = 4, step_size::Float64 = 0.15, weight::Float64 = 4.0
) = UCLNNonCenteredHMCOperator(tree_name, rates_name, mean_name, stdev_name, n_leapfrog, step_size, weight, OperatorStats())

function _ucln_ncp_lp_and_grad!(
    grad_q::Vector{Float64},
    q::Vector{Float64},
    active::Vector{Int},
    r_idx::Int,
    tr::TimeTree,
    r_base::Vector{Float64},
    r_buf::Vector{Float64},
    grad_subs_buf::Vector{Float64},
    mean_dist::UnivariateDistribution,
    sd_dist::UnivariateDistribution,
    ctmc_nodes::Vector{StochasticNode}
)::Float64
    eta = q[1]
    tau = q[2]
    (isfinite(eta) && isfinite(tau) && eta > -25.0 && eta < 8.0 && tau > -12.0 && tau < 3.0) || return -Inf
    m_val = exp(eta)
    s_val = exp(tau)
    (m_val > minimum(mean_dist) && m_val < maximum(mean_dist)) || return -Inf
    (s_val > minimum(sd_dist) && s_val < maximum(sd_dist)) || return -Inf

    mu = eta - 0.5 * s_val * s_val
    copyto!(r_buf, r_base)
    m_act = length(active)
    lp_z = 0.0
    @inbounds for i in 1:m_act
        zi = q[2 + i]
        (isfinite(zi) && abs(zi) < 40.0) || return -Inf
        lr = mu + s_val * zi
        (lr > -40.0 && lr < 20.0) || return -Inf
        r_buf[active[i]] = exp(lr)
        lp_z -= 0.5 * zi * zi
    end

    clk = UncorrelatedRelaxedClock(r_buf, LogNormal(mu, s_val))
    ll_tot = 0.0
    fill!(grad_subs_buf, 0.0)
    tmp_gs = length(ctmc_nodes) > 1 ? similar(grad_subs_buf) : grad_subs_buf
    for lnd in ctmc_nodes
        dist = lnd.last_dist::PhyloCTMC
        if lnd.cache === nothing
            lnd.cache = make_likelihood_cache(dist.backend, lnd.value, tr, dist.sub_model, dist.rate_model)
        end
        ll_i = loglikelihood_and_branch_gradient!(tmp_gs, lnd.cache, tr, dist.sub_model, dist.rate_model, clk)
        isfinite(ll_i) || return -Inf
        ll_tot += ll_i
        if tmp_gs !== grad_subs_buf
            @inbounds for k in eachindex(grad_subs_buf)
                grad_subs_buf[k] += tmp_gs[k]
            end
        end
    end

    lp_eta = logpdf(mean_dist, m_val) + eta
    lp_tau = logpdf(sd_dist, s_val) + tau
    (isfinite(lp_eta) && isfinite(lp_tau)) || return -Inf

    g_eta_prior = ForwardDiff.derivative(e -> logpdf(mean_dist, exp(e)) + e, eta)
    g_tau_prior = ForwardDiff.derivative(t -> logpdf(sd_dist, exp(t)) + t, tau)
    (isfinite(g_eta_prior) && isfinite(g_tau_prior)) || return -Inf

    sum_glogr = 0.0
    sum_glogr_zms = 0.0
    @inbounds for i in 1:m_act
        k = active[i]
        zi = q[2 + i]
        g_logr = (k == r_idx) ? 0.0 : (grad_subs_buf[k] * tr.branch_length[k] * r_buf[k])
        sum_glogr += g_logr
        sum_glogr_zms += g_logr * (zi - s_val)
        grad_q[2 + i] = s_val * g_logr - zi
    end
    @inbounds grad_q[1] = g_eta_prior + sum_glogr
    @inbounds grad_q[2] = g_tau_prior + s_val * sum_glogr_zms

    return ll_tot + lp_eta + lp_tau + lp_z
end

function step_operator!(op::UCLNNonCenteredHMCOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    r_idx = root_node(tr)
    m_old = Float64(dag[op.mean_name])
    s_old = Float64(dag[op.stdev_name])
    (m_old > 0.0 && s_old > 0.0) || return false
    r_old = dag[op.rates_name]::Vector{Float64}
    n = length(r_old)

    mnd = dag.nodes[op.mean_name]::StochasticNode
    snd = dag.nodes[op.stdev_name]::StochasticNode
    rnd = dag.nodes[op.rates_name]::StochasticNode
    (mnd.last_dist isa UnivariateDistribution && snd.last_dist isa UnivariateDistribution) || return false
    mean_dist = mnd.last_dist::UnivariateDistribution
    sd_dist = snd.last_dist::UnivariateDistribution

    # Active branches matching the exact prior support of branch_rates
    skip_root = rnd.last_dist isa BranchRatePrior
    active = skip_root ? [k for k in 1:n if k != r_idx] : collect(1:n)
    m_act = length(active)
    dim = 2 + m_act

    # Collect clamped PhyloCTMC descendants of rates_name
    ctmc_nodes = StochasticNode[]
    for dname in dag.descendants[op.rates_name]
        dnd = dag.nodes[dname]
        if dnd isa StochasticNode && dnd.clamped && dnd.last_dist isa PhyloCTMC
            push!(ctmc_nodes, dnd)
        end
    end
    isempty(ctmc_nodes) && return false

    eta0 = log(m_old)
    tau0 = log(s_old)
    mu0 = eta0 - 0.5 * s_old * s_old
    q0 = Vector{Float64}(undef, dim)
    q0[1] = eta0
    q0[2] = tau0
    @inbounds for i in 1:m_act
        rk = r_old[active[i]]
        (rk > 0.0 && isfinite(rk)) || return false
        q0[2 + i] = (log(rk) - mu0) / s_old
    end

    # Fixed state-independent diagonal inverse-mass preconditioner matching Fisher scale:
    # global mean (eta) couples to all m_act branches; stdev (tau) couples to O(m_act); each z_k is O(1).
    inv_m_eta = 1.0 / max(10.0, 4.0 * m_act)
    inv_m_tau = 1.0 / max(4.0, 0.5 * m_act)
    sqrt_m_eta = 1.0 / sqrt(inv_m_eta)
    sqrt_m_tau = 1.0 / sqrt(inv_m_tau)

    r_buf = copy(r_old)
    grad_subs_buf = zeros(Float64, n)
    g0 = zeros(Float64, dim)
    lp0 = _ucln_ncp_lp_and_grad!(g0, q0, active, r_idx, tr, r_old, r_buf, grad_subs_buf, mean_dist, sd_dist, ctmc_nodes)
    isfinite(lp0) || return false

    # Sample momentum p ~ N(0, M)
    p0 = Vector{Float64}(undef, dim)
    p0[1] = sqrt_m_eta * randn(rng)
    p0[2] = sqrt_m_tau * randn(rng)
    @inbounds for i in 3:dim
        p0[i] = randn(rng)
    end
    K0 = 0.5 * (inv_m_eta * p0[1]^2 + inv_m_tau * p0[2]^2)
    @inbounds for i in 3:dim
        K0 += 0.5 * p0[i]^2
    end
    H0 = -lp0 + K0

    # Symplectic leapfrog integration with slight step-size jitter (exact reversible)
    eps = op.step_size * (0.85 + 0.30 * rand(rng))
    q = copy(q0)
    p = copy(p0)
    g = copy(g0)

    # Half momentum step
    @inbounds for i in 1:dim
        p[i] += 0.5 * eps * g[i]
    end
    lp_cur = lp0
    for lf in 1:op.n_leapfrog
        # Full position step using M^{-1} p
        q[1] += eps * inv_m_eta * p[1]
        q[2] += eps * inv_m_tau * p[2]
        @inbounds for i in 3:dim
            q[i] += eps * p[i]
        end
        lp_cur = _ucln_ncp_lp_and_grad!(g, q, active, r_idx, tr, r_old, r_buf, grad_subs_buf, mean_dist, sd_dist, ctmc_nodes)
        if !isfinite(lp_cur)
            return false
        end
        if lf < op.n_leapfrog
            @inbounds for i in 1:dim
                p[i] += eps * g[i]
            end
        end
    end
    # Final half momentum step
    @inbounds for i in 1:dim
        p[i] += 0.5 * eps * g[i]
    end

    K1 = 0.5 * (inv_m_eta * p[1]^2 + inv_m_tau * p[2]^2)
    @inbounds for i in 3:dim
        K1 += 0.5 * p[i]^2
    end
    H1 = -lp_cur + K1

    if isfinite(H1) && log(rand(rng)) < (H0 - H1)
        m_new = exp(q[1])
        s_new = exp(q[2])
        mu_new = q[1] - 0.5 * s_new * s_new
        r_new = copy(r_old)
        @inbounds for i in 1:m_act
            r_new[active[i]] = exp(mu_new + s_new * q[2 + i])
        end
        checkpoint!(dag)
        set_value!(dag, op.mean_name, m_new)
        set_value!(dag, op.stdev_name, s_new)
        set_value!(dag, op.rates_name, r_new)
        mark_all_dirty!(tr)
        evaluate!(dag; force_full = true)
        op.stats.accepted += 1
        return true
    else
        return false
    end
end

# Burn-in auto-tuning for Bactrian operators
tune_operator!(op::BactrianScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=3.0))
tune_operator!(op::BactrianSlideOperator, ar::Float64) = (op.width = _adapt_scale(op.width, ar; target=0.35, lo=1e-4, hi=10.0))
tune_operator!(op::BactrianVectorScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=3.0))
tune_operator!(op::BactrianNodeHeightOperator, ar::Float64) = (op.sigma = _adapt_scale(op.sigma, ar; target=0.35, lo=0.02, hi=6.0))
tune_operator!(op::BactrianRootHeightScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=2.0))
tune_operator!(op::BactrianTreeScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.005, hi=1.5))
tune_operator!(op::UCLNStdevRescaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.01, hi=2.0))
tune_operator!(op::UCLNRateSwapOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=2.0))
tune_operator!(op::UCLNNonCenteredHMCOperator, ar::Float64) = (op.step_size = _adapt_scale(op.step_size, ar; target=0.65, lo=0.005, hi=1.5))
tune_operator!(op::BactrianUpDownOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.005, hi=1.5))
tune_operator!(op::BactrianSubtreeSlideOperator, ar::Float64) = (op.sigma = _adapt_scale(op.sigma, ar; target=0.25, lo=1e-4, hi=50.0))
tune_operator!(op::CoordinatedHeightRateOperator, ar::Float64) = (op.sigma = _adapt_scale(op.sigma, ar; target=0.35, lo=0.02, hi=6.0))
