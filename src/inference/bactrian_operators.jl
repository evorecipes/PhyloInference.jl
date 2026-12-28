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

@inline _dag_f64(dag::ModelDAG, sym::Symbol)::Float64 = Float64(dag[sym])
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

function _scale_copy_vec(val::AbstractVector{<:Real}, mult::Float64, skip::Int)::Tuple{Vector{Float64}, Int}
    vnew = val isa Vector{Float64} ? copy(val) : Vector{Float64}(val)
    n_scaled = 0
    @inbounds for i in eachindex(vnew)
        i == skip && continue
        vnew[i] *= mult
        n_scaled += 1
    end
    return vnew, n_scaled
end

function _shift_copy_vec(val::AbstractVector{<:Real}, u::Float64, idxs::Union{Nothing, Vector{Int}})::Vector{Float64}
    vnew = val isa Vector{Float64} ? copy(val) : Vector{Float64}(val)
    if idxs === nothing
        @inbounds for i in eachindex(vnew)
            vnew[i] += u
        end
    else
        n = length(vnew)
        @inbounds for i in idxs
            1 <= i <= n && (vnew[i] += u)
        end
    end
    return vnew
end

function step_operator!(op::BactrianScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    x_old = _dag_f64(dag, op.name)
    u = op.delta * bactrian_draw(rng, op.m)
    x_new = x_old * exp(u)
    (isfinite(x_new) && x_new > 0.0) || return false
    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.name)
    set_value!(dag, op.name, x_new)
    acc = _mh_accept_node!(dag, op.name, lj_old, u, rng)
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
    x_old = _dag_f64(dag, op.name)
    x_new = x_old + op.width * bactrian_draw(rng, op.m)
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

"""Bactrian element-wise scale operator on a positive vector node (e.g. `branch_rates`)."""
mutable struct BactrianVectorScaleOperator <: AbstractPhyloOperator
    name::Symbol
    skip_index::Int # e.g. root node index (0 = none)
    delta::Float64
    m::Float64
    weight::Float64
    tree_name::Union{Nothing, Symbol} # optional TimeTree for O(depth) incremental branch-rate pruning!
    stats::OperatorStats
end
BactrianVectorScaleOperator(
    name::Symbol;
    skip_index::Int = 0,
    delta::Float64 = 0.35,
    m::Float64 = 0.95,
    weight::Float64 = 15.0,
    tree_name::Union{Nothing, Symbol} = nothing
) = BactrianVectorScaleOperator(name, skip_index, delta, m, weight, tree_name, OperatorStats())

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
    u = op.delta * bactrian_draw(rng, op.m)
    old_v = vec_old[idx]
    new_v = old_v * exp(u)
    (isfinite(new_v) && new_v > 0.0) || return false

    # Fast O(depth) incremental path pruning + O(1) rollback for relaxed-clock branch rates!
    if op.tree_name !== nothing && haskey(dag.nodes, op.tree_name)
        tr_val = dag.nodes[op.tree_name].value
        if tr_val isa TimeTree
            tr = tr_val::TimeTree
            p_idx = idx <= ntotal_nodes(tr) ? tr.parent[idx] : 0
            dnds = dag.descendant_nodes[op.name]
            can_incr = (p_idx != 0)
            n_ctmc = 0
            has_abm_clock = false
            if can_incr
                @inbounds for dnd in dnds
                    if dnd isa DeterministicNode
                        continue
                    elseif dnd isa StochasticNode && dnd.clamped && dnd.last_dist isa PhyloCTMC &&
                           dnd.last_dist.tree === tr && dnd.cache !== nothing
                        n_ctmc += 1
                        if dnd.last_dist.clock isa AutocorrelatedBMClock
                            has_abm_clock = true
                        end
                    else
                        can_incr = false
                        break
                    end
                end
            end
            if can_incr && n_ctmc >= 1
                rnd = dag.nodes[op.name]::StochasticNode
                old_lp_r = rnd.logp
                dist_r = rnd.last_dist
                new_lp_r = if dist_r isa BranchRatePrior && isfinite(old_lp_r) && idx != dist_r.root_idx
                    old_lp_r + Float64(logpdf(dist_r.dist, new_v)) - Float64(logpdf(dist_r.dist, old_v))
                else
                    vec_old[idx] = new_v
                    lp_tmp = _eval_stochastic_logp(rnd, dag)
                    vec_old[idx] = old_v
                    lp_tmp
                end
                isfinite(new_lp_r) || return false

                @inbounds for dnd in dnds
                    if dnd isa DeterministicNode
                        dnd.saved_value = dnd.value
                    elseif dnd isa StochasticNode
                        dnd.saved_logp = dnd.logp
                        dnd.saved_last_dist = dnd.last_dist
                        checkpoint_cache!(dnd.cache)
                    end
                end

                vec_old[idx] = new_v
                rnd.logp = new_lp_r
                rnd.dirty = false

                saved_pre_dirty = _snapshot_tree_dirty(tr)
                # Under AutocorrelatedBMClock, mutating internal node idx's rate also modifies
                # its two child branch effective rates 0.5*(r_idx + r_c), so mark from idx upward!
                dirty_start = (has_abm_clock && idx > ntips(tr)) ? idx : p_idx
                mark_dirty_to_root!(tr, dirty_start)
                saved_dirty = n_ctmc >= 2 ? copy(tr.dirty) : nothing
                delta_ll = 0.0
                ll_ok = true
                @inbounds for dnd in dnds
                    if dnd isa DeterministicNode
                        dnd.value = dnd.fn(dag)
                        dnd.dirty = false
                    elseif dnd isa StochasticNode
                        saved_dirty !== nothing && copyto!(tr.dirty, saved_dirty)
                        dnd.last_dist = dnd.dist_fn(dag)
                        ll_new = _eval_ctmc_incremental!(dnd, dag)
                        dnd.logp = ll_new
                        dnd.dirty = false
                        if !isfinite(ll_new)
                            ll_ok = false
                            break
                        end
                        delta_ll += ll_new - dnd.saved_logp
                    end
                end

                delta_lj = (new_lp_r - old_lp_r) + dag.likelihood_beta * delta_ll
                if ll_ok && isfinite(delta_lj) && log(rand(rng)) < (delta_lj + u)
                    op.stats.accepted += 1
                    return true
                else
                    vec_old[idx] = old_v
                    rnd.logp = old_lp_r
                    rnd.dirty = false
                    @inbounds for dnd in dnds
                        if dnd isa DeterministicNode
                            dnd.value = dnd.saved_value
                            dnd.dirty = false
                        elseif dnd isa StochasticNode
                            dnd.logp = dnd.saved_logp
                            dnd.last_dist = dnd.saved_last_dist
                            dnd.dirty = false
                            rollback_cache!(dnd.cache)
                        end
                    end
                    _restore_tree_dirty!(tr, saved_pre_dirty)
                    return false
                end
            end
        end
    end

    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.name)
    vec_old[idx] = new_v
    mark_node_dirty!(dag, op.name)
    acc = _mh_accept_node!(dag, op.name, lj_old, u, rng)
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
    log_up_names::Vector{Symbol}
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
    log_up_names::Vector{Symbol} = Symbol[],
    skip_vector_idx::Dict{Symbol, Int} = Dict{Symbol, Int}(),
    delta::Float64 = 0.12,
    m::Float64 = 0.95,
    weight::Float64 = 8.0
)
    return BactrianUpDownOperator(tree_name, down_names, up_names, log_up_names, skip_vector_idx, delta, m, weight, OperatorStats())
end
BactrianUpDownOperator(tree_name::Symbol, rate_name::Symbol; pop_name::Union{Nothing, Symbol} = nothing, log_pop_name::Union{Nothing, Symbol} = nothing, delta::Float64 = 0.12, m::Float64 = 0.95, weight::Float64 = 8.0) =
    BactrianUpDownOperator(tree_name, [rate_name], pop_name === nothing ? Symbol[] : [pop_name]; log_up_names = log_pop_name === nothing ? Symbol[] : [log_pop_name], delta=delta, m=m, weight=weight)

function step_operator!(op::BactrianUpDownOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ni = ninternal(tr)

    is_homo = true
    @inbounds for i in 1:nt
        if tr.node_heights[i] != 0.0
            is_homo = false
            break
        end
    end
    v_test = nt >= 1 ? 1 : 0
    old_bl_test = v_test > 0 ? tr.branch_length[v_test] : 0.0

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

    dim_net = ni
    for nm in op.up_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            skip = get(op.skip_vector_idx, nm, 0)
            vnew, ns_v = _scale_copy_vec(val, mult, skip)
            dim_net += ns_v
            set_value!(dag, nm, vnew)
        else
            set_value!(dag, nm, Float64(val)::Float64 * mult)
            dim_net += 1
        end
    end
    for nm in op.down_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            skip = get(op.skip_vector_idx, nm, 0)
            vnew, ns_v = _scale_copy_vec(val, inv_mult, skip)
            dim_net -= ns_v
            set_value!(dag, nm, vnew)
        else
            set_value!(dag, nm, Float64(val)::Float64 * inv_mult)
            dim_net -= 1
        end
    end

    for nm in op.log_up_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            set_value!(dag, nm, _shift_copy_vec(val, u, nothing))
        else
            set_value!(dag, nm, Float64(val)::Float64 + u)
        end
    end

    skip_ctmc = false
    if is_homo && !isempty(op.down_names) && v_test > 0 && old_bl_test > 0.0
        mark_node_dirty!(dag, op.tree_name)
        for nd in dag.ordered_nodes
            if nd isa DeterministicNode && nd.dirty
                nd.value = nd.fn(dag)
                nd.dirty = false
            end
        end
        all_inv = true
        for cnd in dag.clamped_nodes
            cnd.dirty || continue
            old_d = cnd.saved_last_dist
            if !(old_d isa PhyloCTMC)
                all_inv = false
                break
            end
            new_d = cnd.dist_fn(dag)
            if !(new_d isa PhyloCTMC) || new_d.tree !== tr ||
               new_d.sub_model !== old_d.sub_model || new_d.rate_model !== old_d.rate_model ||
               new_d.rate_multiplier != old_d.rate_multiplier ||
               !(new_d.clock isa StrictClock || new_d.clock isa UncorrelatedRelaxedClock) ||
               !(old_d.clock isa StrictClock || old_d.clock isa UncorrelatedRelaxedClock)
                all_inv = false
                break
            end
            if new_d.clock isa UncorrelatedRelaxedClock || old_d.clock isa UncorrelatedRelaxedClock
                r_tr = root_node(tr)
                for v in 1:ntotal_nodes(tr)
                    v == r_tr && continue
                    r_old_v = branch_rate(old_d.clock, v)
                    r_new_v = branch_rate(new_d.clock, v)
                    if abs(r_new_v * mult - r_old_v) > 1e-11 * max(r_old_v, 1e-12)
                        all_inv = false
                        break
                    end
                end
                all_inv || break
            else
                s_old = branch_rate(old_d.clock, v_test) * old_bl_test
                s_new = branch_rate(new_d.clock, v_test) * tr.branch_length[v_test]
                if abs(s_new - s_old) > 1e-11 * max(s_old, 1e-12)
                    all_inv = false
                    break
                end
            end
            cnd.last_dist = new_d
        end
        if all_inv
            for nd in dag.prior_nodes
                if nd.dirty
                    nd.logp = _eval_stochastic_logp(nd, dag)
                    nd.dirty = false
                end
            end
            for cnd in dag.clamped_nodes
                cnd.dirty = false
            end
            skip_ctmc = true
        end
    end

    if !skip_ctmc
        mark_all_dirty!(tr)
        mark_node_dirty!(dag, op.tree_name)
    end

    acc = _mh_accept_general!(dag, lj_old, dim_net * u, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""
    HeightCutoffUpDownOperator(tree_name, down_names, up_names;
                               log_up_names = Symbol[], skip_vector_idx = Dict(),
                               delta = 0.15, m = 0.95, weight = 8.0)

Tip-pinning-free heterochronous Bactrian Up-Down operator. Scales ONLY internal
node heights strictly above `h_cut = maximum(tip_heights)` via
`h'_v = h_cut + exp(u) * (h_v - h_cut)` (keeping the set `U_above = {v > nt : h_v > h_cut}`
strictly invariant and NEVER violating any heterochronous tip bound!), while jointly
scaling `up_names` by `exp(u)`, `down_names` by `exp(-u)`, and shifting `log_up_names`
(e.g. Skygrid `log_Ne`) additively by `+u`.
Exact log Hastings ratio: `log HR = (|U_above| + dim_up - dim_down) * u`.
"""
mutable struct HeightCutoffUpDownOperator <: AbstractPhyloOperator
    tree_name::Symbol
    down_names::Vector{Symbol}
    up_names::Vector{Symbol}
    log_up_names::Vector{Symbol}
    log_up_indices::Dict{Symbol, Vector{Int}}
    skip_vector_idx::Dict{Symbol, Int}
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
function HeightCutoffUpDownOperator(
    tree_name::Symbol,
    down_names::Vector{Symbol},
    up_names::Vector{Symbol} = Symbol[];
    log_up_names::Vector{Symbol} = Symbol[],
    log_up_indices::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}(),
    skip_vector_idx::Dict{Symbol, Int} = Dict{Symbol, Int}(),
    delta::Float64 = 0.15,
    m::Float64 = 0.95,
    weight::Float64 = 8.0
)
    return HeightCutoffUpDownOperator(tree_name, down_names, up_names, log_up_names, log_up_indices, skip_vector_idx, delta, m, weight, OperatorStats())
end

function step_operator!(op::HeightCutoffUpDownOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    h_cut = 0.0
    @inbounds for i in 1:nt
        hi = tr.node_heights[i]
        hi > h_cut && (h_cut = hi)
    end

    u = op.delta * bactrian_draw(rng, op.m)
    mult = exp(u)
    inv_mult = exp(-u)
    (isfinite(mult) && isfinite(inv_mult)) || return false

    n_above = 0
    @inbounds for node in (nt + 1):ntot
        if tr.node_heights[node] > h_cut
            n_above += 1
        end
    end
    n_above >= 1 || return false

    lj_old = logjoint(dag)
    checkpoint!(dag)
    @inbounds for node in (nt + 1):ntot
        hn = tr.node_heights[node]
        if hn > h_cut
            h_new = h_cut + mult * (hn - h_cut)
            if !isfinite(h_new) || h_new <= h_cut
                rollback!(dag)
                return false
            end
            tr.node_heights[node] = h_new
        end
    end
    if !is_valid_timetree(tr)
        rollback!(dag)
        return false
    end
    sync_branch_lengths!(tr)
    mark_all_dirty!(tr)
    mark_node_dirty!(dag, op.tree_name)

    dim_net = n_above
    for nm in op.up_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            skip = get(op.skip_vector_idx, nm, 0)
            vnew, ns_v = _scale_copy_vec(val, mult, skip)
            dim_net += ns_v
            set_value!(dag, nm, vnew)
        else
            set_value!(dag, nm, Float64(val)::Float64 * mult)
            dim_net += 1
        end
    end
    for nm in op.down_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            skip = get(op.skip_vector_idx, nm, 0)
            vnew, ns_v = _scale_copy_vec(val, inv_mult, skip)
            dim_net -= ns_v
            set_value!(dag, nm, vnew)
        else
            set_value!(dag, nm, Float64(val)::Float64 * inv_mult)
            dim_net -= 1
        end
    end
    for nm in op.log_up_names
        val = dag[nm]
        if val isa AbstractVector{<:Real}
            idxs = get(op.log_up_indices, nm, nothing)
            set_value!(dag, nm, _shift_copy_vec(val, u, idxs))
        else
            set_value!(dag, nm, Float64(val)::Float64 + u)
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

@inline function _is_ctmc_invariant_under_rates(
    dnd::StochasticNode,
    r_dnds::Vector{AbstractDAGNode},
    rates_vec::Vector{Float64}
)::Bool
    dist = dnd.last_dist
    dist isa PhyloCTMC || return false
    clk = dist.clock
    (clk isa UncorrelatedRelaxedClock && clk.branch_rates === rates_vec) || return false
    @inbounds for x in r_dnds
        x === dnd && return true
    end
    return false
end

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

    log_hr = 0.0
    h_new = h_old
    r_c1_old = rates_old[c1]; r_c2_old = rates_old[c2]; r_u_old = rates_old[u]
    r_c1_new = r_c1_old; r_c2_new = r_c2_old; r_u_new = r_u_old
    t_c1_new = t_c1_old; t_c2_new = t_c2_old; t_u_old = 0.0; t_u_new = 0.0

    if u == r
        gap_old = h_old - h_lo
        gap_old > 1e-12 || return false
        w = 0.5 * op.sigma * bactrian_draw(rng, op.m)
        gap_new = gap_old * exp(w)
        (isfinite(gap_new) && gap_new > 1e-12) || return false
        h_new = h_lo + gap_new
        t_c1_new = h_new - h_c1
        t_c2_new = h_new - h_c2
        r_c1_new = r_c1_old * (t_c1_old / t_c1_new)
        r_c2_new = r_c2_old * (t_c2_old / t_c2_new)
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

        r_u_new = r_u_old * (t_u_old / t_u_new)
        r_c1_new = r_c1_old * (t_c1_old / t_c1_new)
        r_c2_new = r_c2_old * (t_c2_old / t_c2_new)
        log_hr = log(p_new * (1.0 - p_new)) - log(p_old * (1.0 - p_old)) +
                 log(t_u_old / t_u_new) + log(t_c1_old / t_c1_new) + log(t_c2_old / t_c2_new)
    end

    tnd = dag.nodes[op.tree_name]::StochasticNode
    rnd = dag.nodes[op.rates_name]::StochasticNode
    old_lp_t = tnd.logp
    old_lp_r = rnd.logp

    dist_r = rnd.last_dist
    new_lp_r = if dist_r isa BranchRatePrior && isfinite(old_lp_r)
        d_uni = dist_r.dist
        dl = Float64(logpdf(d_uni, r_c1_new)) - Float64(logpdf(d_uni, r_c1_old)) +
             Float64(logpdf(d_uni, r_c2_new)) - Float64(logpdf(d_uni, r_c2_old))
        if u != r
            dl += Float64(logpdf(d_uni, r_u_new)) - Float64(logpdf(d_uni, r_u_old))
        end
        old_lp_r + dl
    else
        rates_old[c1] = r_c1_new; rates_old[c2] = r_c2_new
        u != r && (rates_old[u] = r_u_new)
        lp_tmp = _eval_stochastic_logp(rnd, dag)
        rates_old[c1] = r_c1_old; rates_old[c2] = r_c2_old
        u != r && (rates_old[u] = r_u_old)
        lp_tmp
    end
    isfinite(new_lp_r) || return false

    @inbounds begin
        tr.node_heights[u] = h_new
        tr.branch_length[c1] = t_c1_new
        tr.branch_length[c2] = t_c2_new
        rates_old[c1] = r_c1_new
        rates_old[c2] = r_c2_new
        if u != r
            tr.branch_length[u] = t_u_new
            rates_old[u] = r_u_new
        end
    end

    t_dnds = dag.descendant_nodes[op.tree_name]
    r_dnds = dag.descendant_nodes[op.rates_name]
    has_other_stoch = false
    @inbounds for dnd in t_dnds
        if dnd isa StochasticNode && !_is_ctmc_invariant_under_rates(dnd, r_dnds, rates_old)
            has_other_stoch = true; break
        end
    end
    if !has_other_stoch
        @inbounds for dnd in r_dnds
            if dnd isa StochasticNode && !_is_ctmc_invariant_under_rates(dnd, r_dnds, rates_old)
                has_other_stoch = true; break
            end
        end
    end

    if !has_other_stoch
        new_lp_t = tree_logpdf(tnd.last_dist, tr)
        delta_lj = (new_lp_t - old_lp_t) + (new_lp_r - old_lp_r)
        if isfinite(new_lp_t) && log(rand(rng)) < (delta_lj + log_hr)
            tnd.logp = new_lp_t; tnd.dirty = false
            rnd.logp = new_lp_r; rnd.dirty = false
            @inbounds for dnd in r_dnds
                if dnd isa DeterministicNode
                    dnd.value = dnd.fn(dag); dnd.dirty = false
                elseif dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC
                    dnd.last_dist = dnd.dist_fn(dag)
                end
            end
            @inbounds for dnd in t_dnds
                if dnd isa DeterministicNode
                    dnd.value = dnd.fn(dag); dnd.dirty = false
                end
            end
            op.stats.accepted += 1
            return true
        else
            @inbounds begin
                tr.node_heights[u] = h_old
                tr.branch_length[c1] = t_c1_old
                tr.branch_length[c2] = t_c2_old
                rates_old[c1] = r_c1_old
                rates_old[c2] = r_c2_old
                if u != r
                    tr.branch_length[u] = t_u_old
                    rates_old[u] = r_u_old
                end
            end
            return false
        end
    end

    @inbounds begin
        tr.node_heights[u] = h_old
        tr.branch_length[c1] = t_c1_old; tr.branch_length[c2] = t_c2_old
        rates_old[c1] = r_c1_old; rates_old[c2] = r_c2_old
        if u != r; tr.branch_length[u] = t_u_old; rates_old[u] = r_u_old; end
    end
    lj_old = logjoint(dag)
    checkpoint!(dag)
    @inbounds begin
        tr.node_heights[u] = h_new
        tr.branch_length[c1] = t_c1_new; tr.branch_length[c2] = t_c2_new
        rates_old[c1] = r_c1_new; rates_old[c2] = r_c2_new
        if u != r; tr.branch_length[u] = t_u_new; rates_old[u] = r_u_new; end
    end
    tnd.logp = _eval_stochastic_logp(tnd, dag); tnd.dirty = false
    rnd.logp = new_lp_r; rnd.dirty = false
    n_noninv_ctmc = 0
    for dnd in r_dnds
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag); dnd.dirty = false
        elseif dnd isa StochasticNode
            if _is_ctmc_invariant_under_rates(dnd, r_dnds, rates_old)
                dnd.last_dist = dnd.dist_fn(dag)
                dnd.dirty = false
            else
                dnd.dirty = true
                (dnd.last_dist isa PhyloCTMC) && (n_noninv_ctmc += 1)
            end
        end
    end
    for dnd in t_dnds
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag); dnd.dirty = false
        elseif dnd isa StochasticNode && !_is_ctmc_invariant_under_rates(dnd, r_dnds, rates_old)
            dnd.dirty = true
            (dnd.last_dist isa PhyloCTMC) && (n_noninv_ctmc += 1)
        end
    end
    if n_noninv_ctmc > 0
        mark_dirty_to_root!(tr, u)
    end
    saved_dirty_fb = n_noninv_ctmc >= 2 ? copy(tr.dirty) : nothing
    seen_noninv = 0
    for nd in dag.ordered_nodes
        if nd isa StochasticNode && nd.dirty
            if saved_dirty_fb !== nothing && nd.last_dist isa PhyloCTMC && seen_noninv > 0
                copyto!(tr.dirty, saved_dirty_fb)
            end
            nd.logp = _eval_stochastic_logp(nd, dag)
            nd.dirty = false
            (nd.last_dist isa PhyloCTMC) && (seen_noninv += 1)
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
    sd_old = _dag_f64(dag, op.stdev_name)
    mean_r = _dag_f64(dag, op.mean_name)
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

const _HALF_LOG_2PI = 0.5 * log(2.0 * pi)

@inline function _ucln_ss_logp(m_act::Int, S1::Float64, mean_lr::Float64, ss_cent::Float64, mr::Float64, sd::Float64)::Float64
    mu = log(mr) - 0.5 * sd * sd
    dmu = mean_lr - mu
    inv_s2 = 1.0 / (sd * sd)
    return -S1 - m_act * (log(sd) + _HALF_LOG_2PI) - 0.5 * inv_s2 * (ss_cent + m_act * dmu * dmu)
end

"""
    UCLNHyperparameterBlockOperator(tree_name, rates_name, mean_name, stdev_name;
                                    n_inner = 8, delta = 0.20, m = 0.95, weight = 10.0)

Zero-pruning `O(1)` sufficient-statistic centered hyperparameter block for
`UCLNClock` (`(ucld_mean, ucld_stdev) | branch_rates`).

Precomputes `(m_active, S1 = sum(log r_k), S2 = sum((log r_k)^2))` once in `O(N)`
and executes `n_inner` exact `O(1)` micro-MH steps combining:
1. Exact `μ`-preserving ridge moves (`sd' = sd * exp(u)`, `mean' = mean * exp(0.5*(sd'^2 - sd^2))`,
   `log|det J| = u + 0.5*(sd'^2 - sd^2)`),
2. Pure `ucld_stdev` Bactrian scale moves, and
3. Pure `ucld_mean` Bactrian scale moves.

Together with `UCLNStdevRescaleOperator` (non-centered), forms an ASIS
(Ancillarity-Sufficiency Interweaving Strategy) pair with zero sequence pruning.
"""
mutable struct UCLNHyperparameterBlockOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    mean_name::Symbol
    stdev_name::Symbol
    n_inner::Int
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
UCLNHyperparameterBlockOperator(
    tree_name::Symbol, rates_name::Symbol, mean_name::Symbol, stdev_name::Symbol;
    n_inner::Int = 8, delta::Float64 = 0.20, m::Float64 = 0.95, weight::Float64 = 10.0
) = UCLNHyperparameterBlockOperator(tree_name, rates_name, mean_name, stdev_name, max(1, n_inner), delta, m, weight, OperatorStats())

function _ucln_hyper_fast_eligible(dag::ModelDAG, op::UCLNHyperparameterBlockOperator)::Bool
    for nm in (op.mean_name, op.stdev_name)
        for dnd in dag.descendant_nodes[nm]
            if dnd isa StochasticNode
                if dnd.name == op.rates_name
                    continue
                elseif dnd.last_dist isa PhyloCTMC && dnd.last_dist.clock isa UncorrelatedRelaxedClock
                    continue
                else
                    return false
                end
            end
        end
    end
    return true
end

function step_operator!(op::UCLNHyperparameterBlockOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    _any_dirty(dag) && evaluate!(dag)
    mnd = dag.nodes[op.mean_name]::StochasticNode
    snd = dag.nodes[op.stdev_name]::StochasticNode
    rnd = dag.nodes[op.rates_name]::StochasticNode

    mr = Float64(mnd.value)
    sd = Float64(snd.value)
    (mr > 0.0 && sd > 0.0 && isfinite(mr) && isfinite(sd)) || return false

    dist_m = mnd.last_dist
    dist_s = snd.last_dist
    dist_r = rnd.last_dist
    if !(dist_m isa UnivariateDistribution && dist_s isa UnivariateDistribution &&
         dist_r isa BranchRatePrior && dist_r.dist isa LogNormal &&
         _ucln_hyper_fast_eligible(dag, op))
        return false
    end

    # Verify exact BEAST/PhyloInference UCLN parameterization μ = log(mean) - 0.5*sd^2, σ = sd
    mu0 = log(mr) - 0.5 * sd * sd
    if abs(dist_r.dist.μ - mu0) > 1e-9 || abs(dist_r.dist.σ - sd) > 1e-9
        return false
    end

    rates = rnd.value::Vector{Float64}
    skip = dist_r.root_idx
    m_act = 0
    S1 = 0.0
    @inbounds for k in eachindex(rates)
        k == skip && continue
        rk = rates[k]
        (rk > 0.0 && isfinite(rk)) || return false
        S1 += log(rk)
        m_act += 1
    end
    m_act >= 1 || return false
    mean_lr = S1 / m_act
    ss_cent = 0.0
    @inbounds for k in eachindex(rates)
        k == skip && continue
        d = log(rates[k]) - mean_lr
        ss_cent += d * d
    end

    lo_m = Float64(minimum(dist_m)); hi_m = Float64(maximum(dist_m))
    lo_s = Float64(minimum(dist_s)); hi_s = Float64(maximum(dist_s))

    lp_m = Float64(logpdf(dist_m, mr))
    lp_s = Float64(logpdf(dist_s, sd))
    lp_r = _ucln_ss_logp(m_act, S1, mean_lr, ss_cent, mr, sd)
    lp_curr = lp_m + lp_s + lp_r

    any_acc = false
    for _ in 1:op.n_inner
        op.stats.proposed += 1
        u_sel = rand(rng)
        u = op.delta * bactrian_draw(rng, op.m)
        if u_sel < 0.40
            # Exact μ-preserving ridge move: log(mr') - 0.5*sd'^2 == log(mr) - 0.5*sd^2
            sd_new = sd * exp(u)
            d_shift = 0.5 * (sd_new * sd_new - sd * sd)
            (isfinite(d_shift) && abs(d_shift) < 50.0) || continue
            mr_new = mr * exp(d_shift)
            log_hr = u + d_shift
        elseif u_sel < 0.70
            # Pure stdev Bactrian scale move
            sd_new = sd * exp(u)
            mr_new = mr
            log_hr = u
        else
            # Pure mean Bactrian scale move
            mr_new = mr * exp(u)
            sd_new = sd
            log_hr = u
        end

        if !(isfinite(mr_new) && isfinite(sd_new) &&
             mr_new > lo_m && mr_new < hi_m &&
             sd_new > max(lo_s, 1e-8) && sd_new < min(hi_s, 50.0))
            continue
        end

        lp_m_new = Float64(logpdf(dist_m, mr_new))
        lp_s_new = Float64(logpdf(dist_s, sd_new))
        lp_r_new = _ucln_ss_logp(m_act, S1, mean_lr, ss_cent, mr_new, sd_new)
        lp_prop = lp_m_new + lp_s_new + lp_r_new

        if isfinite(lp_prop) && log(rand(rng)) < (lp_prop - lp_curr + log_hr)
            mr = mr_new; sd = sd_new
            lp_m = lp_m_new; lp_s = lp_s_new; lp_r = lp_r_new
            lp_curr = lp_prop
            op.stats.accepted += 1
            any_acc = true
        end
    end

    if any_acc
        mnd.value = mr; mnd.logp = lp_m; mnd.dirty = false
        snd.value = sd; snd.logp = lp_s; snd.dirty = false
        rnd.last_dist = rnd.dist_fn(dag)
        rnd.logp = lp_r
        rnd.dirty = false
        # Sync deterministic clock nodes & PhyloCTMC.last_dist without sequence pruning!
        for nm in (op.mean_name, op.stdev_name)
            for dnd in dag.descendant_nodes[nm]
                if dnd isa DeterministicNode
                    dnd.value = dnd.fn(dag)
                    dnd.dirty = false
                end
            end
        end
        for nm in (op.mean_name, op.stdev_name)
            for dnd in dag.descendant_nodes[nm]
                if dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC
                    dnd.last_dist = dnd.dist_fn(dag)
                    dnd.dirty = false
                end
            end
        end
    end
    return any_acc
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

    ri_new = rj; rj_new = ri
    is_swap = rand(rng) < 0.5
    if !is_swap
        u = op.delta * bactrian_draw(rng, op.m)
        s = exp(u)
        ri_new = ri * s
        rj_new = rj / s
        (isfinite(ri_new) && isfinite(rj_new) && ri_new > 1e-12 && rj_new > 1e-12 && ri_new < 1e4 && rj_new < 1e4) || return false
    end

    rnd = dag.nodes[op.rates_name]::StochasticNode
    old_lp_r = rnd.logp
    dist_r = rnd.last_dist
    new_lp_r = if is_swap && dist_r isa BranchRatePrior && isfinite(old_lp_r)
        old_lp_r
    elseif dist_r isa BranchRatePrior && isfinite(old_lp_r)
        d_uni = dist_r.dist
        old_lp_r + Float64(logpdf(d_uni, ri_new)) + Float64(logpdf(d_uni, rj_new)) -
                   Float64(logpdf(d_uni, ri)) - Float64(logpdf(d_uni, rj))
    else
        rates_old[i] = ri_new; rates_old[j] = rj_new
        lp_tmp = _eval_stochastic_logp(rnd, dag)
        rates_old[i] = ri; rates_old[j] = rj
        lp_tmp
    end
    isfinite(new_lp_r) || return false

    dnds = dag.descendant_nodes[op.rates_name]
    n_ctmc = 0
    all_simple = true
    @inbounds for dnd in dnds
        if dnd isa DeterministicNode
            dnd.saved_value = dnd.value
        elseif dnd isa StochasticNode && dnd.clamped && dnd.last_dist isa PhyloCTMC && dnd.cache !== nothing
            dnd.saved_logp = dnd.logp
            dnd.saved_last_dist = dnd.last_dist
            checkpoint_cache!(dnd.cache)
            n_ctmc += 1
        else
            all_simple = false
        end
    end

    if all_simple && n_ctmc >= 1
        rates_old[i] = ri_new
        rates_old[j] = rj_new
        rnd.logp = new_lp_r
        rnd.dirty = false
        saved_pre_dirty = _snapshot_tree_dirty(tr)
        pi_p = tr.parent[i]; pj_p = tr.parent[j]
        pi_p != 0 && mark_dirty_to_root!(tr, pi_p)
        pj_p != 0 && mark_dirty_to_root!(tr, pj_p)
        saved_dirty = n_ctmc >= 2 ? copy(tr.dirty) : nothing
        delta_ll = 0.0
        ll_ok = true
        @inbounds for dnd in dnds
            if dnd isa DeterministicNode
                dnd.value = dnd.fn(dag); dnd.dirty = false
            elseif dnd isa StochasticNode
                saved_dirty !== nothing && copyto!(tr.dirty, saved_dirty)
                dnd.last_dist = dnd.dist_fn(dag)
                ll_new = _eval_ctmc_incremental!(dnd, dag)
                dnd.logp = ll_new
                dnd.dirty = false
                if !isfinite(ll_new)
                    ll_ok = false; break
                end
                delta_ll += ll_new - dnd.saved_logp
            end
        end
        delta_lj = (new_lp_r - old_lp_r) + dag.likelihood_beta * delta_ll
        if ll_ok && isfinite(delta_lj) && log(rand(rng)) < delta_lj
            op.stats.accepted += 1
            return true
        else
            rates_old[i] = ri; rates_old[j] = rj
            rnd.logp = old_lp_r; rnd.dirty = false
            @inbounds for dnd in dnds
                if dnd isa DeterministicNode
                    dnd.value = dnd.saved_value; dnd.dirty = false
                elseif dnd isa StochasticNode
                    dnd.logp = dnd.saved_logp
                    dnd.last_dist = dnd.saved_last_dist
                    dnd.dirty = false
                    rollback_cache!(dnd.cache)
                end
            end
            _restore_tree_dirty!(tr, saved_pre_dirty)
            return false
        end
    end

    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.rates_name)
    saved_pre_dirty = _snapshot_tree_dirty(tr)
    rates_old[i] = ri_new; rates_old[j] = rj_new
    mark_node_dirty!(dag, op.rates_name)
    pi_p = tr.parent[i]; pj_p = tr.parent[j]
    pi_p != 0 && mark_dirty_to_root!(tr, pi_p)
    pj_p != 0 && mark_dirty_to_root!(tr, pj_p)
    n_ctmc_fb = count(dnd -> (dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC), dnds)
    saved_dirty_fb = n_ctmc_fb >= 2 ? copy(tr.dirty) : nothing
    seen_fb = 0
    for dnd in dnds
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag); dnd.dirty = false
        elseif dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC
            saved_dirty_fb !== nothing && seen_fb > 0 && copyto!(tr.dirty, saved_dirty_fb)
            dnd.last_dist = dnd.dist_fn(dag)
            dnd.logp = _eval_ctmc_incremental!(dnd, dag)
            dnd.dirty = false
            seen_fb += 1
        elseif dnd isa StochasticNode
            dnd.dirty = true
        end
    end
    rnd.logp = new_lp_r; rnd.dirty = false
    for nd in dag.ordered_nodes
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
        _rollback_node!(dag, op.rates_name)
        _restore_tree_dirty!(tr, saved_pre_dirty)
        return false
    end
end

function _eval_ctmc_incremental!(dnd::StochasticNode, dag::ModelDAG)::Float64
    dist = dnd.last_dist::PhyloCTMC
    rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
    if dnd.cache === nothing
        dnd.cache = make_likelihood_cache(dist.backend, dnd.value, dist.tree, dist.sub_model, rm)
        return tree_loglikelihood!(dnd.cache, dist.tree, dist.sub_model, rm, dist.clock; force_full=true)
    end
    return tree_loglikelihood!(dnd.cache, dist.tree, dist.sub_model, rm, dist.clock; force_full=false)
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
        rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
        if lnd.cache === nothing
            lnd.cache = make_likelihood_cache(dist.backend, lnd.value, tr, dist.sub_model, rm)
        end
        ll_i = loglikelihood_and_branch_gradient!(tmp_gs, lnd.cache, tr, dist.sub_model, rm, clk)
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
    m_old = _dag_f64(dag, op.mean_name)
    s_old = _dag_f64(dag, op.stdev_name)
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
    if !isfinite(lp0)
        mark_all_dirty!(tr)
        return false
    end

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
            mark_all_dirty!(tr)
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
        set_value!(dag, op.mean_name, m_new)
        set_value!(dag, op.stdev_name, s_new)
        set_value!(dag, op.rates_name, r_new)
        mark_all_dirty!(tr)
        evaluate!(dag; force_full = true)
        op.stats.accepted += 1
        return true
    else
        mark_all_dirty!(tr)
        return false
    end
end

# ==============================================================================
# J2a: Zero-Pruning Coordinated Subtree-Height + Branch-Rate Scale Operator
# ==============================================================================

"""
    CoordinatedSubtreeRateOperator(tree_name, rates_name; delta = 0.20, m = 0.95, weight = 8.0)

Zero-pruning multi-node coordinated height/rate operator for `UncorrelatedRelaxedClock`.
Picks a random internal node `u` (including the root) and scales ALL internal node
heights in `u`'s subtree by `c = exp(w)` (`h'_v = c * h_v`), while compensating EVERY
affected branch rate (`r'_k = r_k * (bl_k / bl'_k)`) so that expected branch
substitutions `bl'_k * r'_k == bl_k * r_k` remain strictly invariant across the entire
tree (requiring ZERO sequence pruning).

Exact log-Hastings ratio (lower-triangular Jacobian):
`log_hr = |S_int| * log(c) + sum_{k in E_changed} log(bl_k / bl'_k)`.
"""
mutable struct CoordinatedSubtreeRateOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
CoordinatedSubtreeRateOperator(
    tree_name::Symbol, rates_name::Symbol;
    delta::Float64 = 0.20, m::Float64 = 0.95, weight::Float64 = 8.0
) = CoordinatedSubtreeRateOperator(tree_name, rates_name, delta, m, weight, OperatorStats())

function step_operator!(op::CoordinatedSubtreeRateOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    ntot > nt || return false
    r = root_node(tr)
    rates_old = dag[op.rates_name]::Vector{Float64}
    length(rates_old) == ntot || return false

    u = rand(rng, (nt + 1):ntot)
    w_draw = op.delta * bactrian_draw(rng, op.m)
    c = exp(w_draw)
    (isfinite(c) && c > 1e-6 && c < 1e6) || return false

    # Collect internal nodes in u's subtree
    sub_int = Int[u]
    idx = 1
    @inbounds while idx <= length(sub_int)
        v = sub_int[idx]
        idx += 1
        for ch in tr.children[v]
            if ch > nt
                push!(sub_int, ch)
            end
        end
    end

    # Check parent bound if u is non-root
    if u != r
        p_u = tr.parent[u]
        h_pu = tr.node_heights[p_u]
        h_u_new = c * tr.node_heights[u]
        (h_u_new > 1e-12 && h_pu - h_u_new > 1e-12) || return false
    end

    # Validate tip-child bounds and prepare rate compensations
    rates_new = copy(rates_old)
    log_hr = length(sub_int) * w_draw

    if u != r
        p_u = tr.parent[u]
        h_pu = tr.node_heights[p_u]
        bl_u_old = h_pu - tr.node_heights[u]
        bl_u_new = h_pu - c * tr.node_heights[u]
        (bl_u_old > 1e-12 && bl_u_new > 1e-12) || return false
        ratio_u = bl_u_old / bl_u_new
        ru_new = rates_old[u] * ratio_u
        (isfinite(ru_new) && ru_new > 1e-12 && ru_new < 1e4) || return false
        rates_new[u] = ru_new
        log_hr += log(ratio_u)
    end

    @inbounds for v in sub_int
        hv_old = tr.node_heights[v]
        hv_new = c * hv_old
        for ch in tr.children[v]
            if ch > nt
                # Internal-to-internal edge: bl'_ch = c * bl_ch => r'_ch = r_ch / c
                rch_new = rates_old[ch] / c
                (isfinite(rch_new) && rch_new > 1e-12 && rch_new < 1e4) || return false
                rates_new[ch] = rch_new
                log_hr -= w_draw
            else
                # Tip-child boundary edge: bl'_ch = hv_new - h_ch
                h_ch = tr.node_heights[ch]
                bl_old = hv_old - h_ch
                bl_new = hv_new - h_ch
                (bl_old > 1e-12 && bl_new > 1e-12) || return false
                ratio_ch = bl_old / bl_new
                rch_new = rates_old[ch] * ratio_ch
                (isfinite(rch_new) && rch_new > 1e-12 && rch_new < 1e4) || return false
                rates_new[ch] = rch_new
                log_hr += log(ratio_ch)
            end
        end
    end

    # Zero-pruning evaluation (expected substitutions bl_k * r_k invariant on all branches)
    lj_old = logjoint(dag)
    checkpoint!(dag)
    @inbounds for v in sub_int
        tr.node_heights[v] *= c
    end
    sync_branch_lengths!(tr)

    tnd = dag.nodes[op.tree_name]::StochasticNode
    tnd.dirty = true
    rnd = dag.nodes[op.rates_name]::StochasticNode
    rnd.value = rates_new
    rnd.dirty = true

    r_dnds = dag.descendant_nodes[op.rates_name]
    t_dnds = dag.descendant_nodes[op.tree_name]
    inv_ctmcs = StochasticNode[]
    for dnd in t_dnds
        if dnd isa StochasticNode && _is_ctmc_invariant_under_rates(dnd, r_dnds, rates_old)
            push!(inv_ctmcs, dnd)
        end
    end
    n_noninv_ctmc = 0
    for dnd in r_dnds
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag)
            dnd.dirty = false
        elseif dnd isa StochasticNode
            if dnd in inv_ctmcs
                dnd.last_dist = dnd.dist_fn(dag)
                dnd.dirty = false
            else
                dnd.dirty = true
                (dnd.last_dist isa PhyloCTMC) && (n_noninv_ctmc += 1)
            end
        end
    end
    for dnd in t_dnds
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag)
            dnd.dirty = false
        elseif dnd isa StochasticNode
            if dnd in inv_ctmcs
                dnd.last_dist = dnd.dist_fn(dag)
                dnd.dirty = false
            else
                dnd.dirty = true
                (dnd.last_dist isa PhyloCTMC) && (n_noninv_ctmc += 1)
            end
        end
    end
    if n_noninv_ctmc > 0
        mark_all_dirty!(tr)
    end
    tnd.logp = _eval_stochastic_logp(tnd, dag)
    tnd.dirty = false
    rnd.logp = _eval_stochastic_logp(rnd, dag)
    rnd.dirty = false
    saved_dirty_fb = n_noninv_ctmc >= 2 ? copy(tr.dirty) : nothing
    seen_noninv = 0
    for name in dag.order
        nd = dag.nodes[name]
        if nd isa StochasticNode && nd.dirty
            if saved_dirty_fb !== nothing && nd.last_dist isa PhyloCTMC && seen_noninv > 0
                copyto!(tr.dirty, saved_dirty_fb)
            end
            nd.logp = _eval_stochastic_logp(nd, dag)
            nd.dirty = false
            (nd.last_dist isa PhyloCTMC) && (seen_noninv += 1)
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
    HeteroCoordinatedCrownRateOperator(tree_name, rates_name;
        mean_name = nothing, pop_name = nothing, delta = 0.20, m = 0.95, weight = 10.0)

Zero-pruning exact heterochronous crown-height + relaxed-clock rate operator.
Fixes `h_cut = maximum(tip_heights)` and scales:
- every internal node `v` with `h_v > h_cut`: `h'_v = h_cut + c * (h_v - h_cut)` (`c = exp(u)`),
- every branch `k` entirely above `h_cut`: `r'_k = r_k / c`,
- every branch `k` crossing `h_cut` (`h_k <= h_cut < h_p`): `r'_k = r_k * (bl_k / bl'_k)`,
- every branch `k` below `h_cut`: untouched,
- optional `mean_name`: `m' = m * exp(-alpha * u)` (where `alpha` depends only on the
  sign of `h_v - h_cut`, which is invariant under the map for all `u`),
- optional `pop_name`: `Ne' = Ne * c`.

Expected substitutions `bl'_k * r'_k == bl_k * r_k` remain **identically invariant**
across 100% of branches, requiring **zero sequence pruning** with an exact triangular Jacobian.
"""
mutable struct HeteroCoordinatedCrownRateOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    mean_name::Union{Nothing, Symbol}
    pop_name::Union{Nothing, Symbol}
    delta::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
HeteroCoordinatedCrownRateOperator(
    tree_name::Symbol, rates_name::Symbol;
    mean_name::Union{Nothing, Symbol} = nothing,
    pop_name::Union{Nothing, Symbol} = nothing,
    delta::Float64 = 0.20, m::Float64 = 0.95, weight::Float64 = 10.0
) = HeteroCoordinatedCrownRateOperator(tree_name, rates_name, mean_name, pop_name, delta, m, weight, OperatorStats())

function step_operator!(op::HeteroCoordinatedCrownRateOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    r_idx = root_node(tr)
    rates_old = dag[op.rates_name]::Vector{Float64}
    length(rates_old) == ntot || return false

    h_cut = 0.0
    @inbounds for i in 1:nt
        hi = tr.node_heights[i]
        hi > h_cut && (h_cut = hi)
    end
    h_cut > 0.0 || return false

    n_above = 0
    @inbounds for v in (nt + 1):ntot
        tr.node_heights[v] > h_cut && (n_above += 1)
    end
    n_above >= 1 || return false

    u = op.delta * bactrian_draw(rng, op.m)
    c = exp(u)
    inv_c = exp(-u)
    (isfinite(c) && isfinite(inv_c)) || return false

    rates_new = copy(rates_old)
    log_hr = n_above * u
    n_above_edges = 0
    n_cross_edges = 0

    @inbounds for k in 1:ntot
        k == r_idx && continue
        p = tr.parent[k]
        hp = tr.node_heights[p]
        hk = tr.node_heights[k]
        if hk > h_cut
            rk_new = rates_old[k] * inv_c
            (isfinite(rk_new) && rk_new > 1e-12 && rk_new < 1e4) || return false
            rates_new[k] = rk_new
            log_hr -= u
            n_above_edges += 1
        elseif hp > h_cut
            hp_new = h_cut + c * (hp - h_cut)
            bl_old = hp - hk
            bl_new = hp_new - hk
            (bl_old > 1e-12 && bl_new > 1e-12 && isfinite(bl_new)) || return false
            ratio_k = bl_old / bl_new
            rk_new = rates_old[k] * ratio_k
            (isfinite(rk_new) && rk_new > 1e-12 && rk_new < 1e4) || return false
            rates_new[k] = rk_new
            log_hr += log(ratio_k)
            n_cross_edges += 1
        end
    end

    m_new = 0.0
    if op.mean_name !== nothing
        m_old = _dag_f64(dag, op.mean_name)
        (m_old > 0.0 && isfinite(m_old)) || return false
        alpha_s = (n_above_edges + 0.5 * n_cross_edges) / max(1, ntot - 1)
        m_new = m_old * exp(-alpha_s * u)
        (isfinite(m_new) && m_new > 1e-12 && m_new < 1e4) || return false
        mnd = dag.nodes[op.mean_name]
        if mnd isa StochasticNode && mnd.last_dist isa UnivariateDistribution
            (m_new > minimum(mnd.last_dist) && m_new < maximum(mnd.last_dist)) || return false
        end
        log_hr -= alpha_s * u
    end

    pop_new = 0.0
    if op.pop_name !== nothing
        p_old = _dag_f64(dag, op.pop_name)
        (p_old > 0.0 && isfinite(p_old)) || return false
        pop_new = p_old * c
        (isfinite(pop_new) && pop_new > 1e-12 && pop_new < 1e12) || return false
        pnd = dag.nodes[op.pop_name]
        if pnd isa StochasticNode && pnd.last_dist isa UnivariateDistribution
            (pop_new > minimum(pnd.last_dist) && pop_new < maximum(pnd.last_dist)) || return false
        end
        log_hr += u
    end

    # Zero-pruning evaluation (expected substitutions bl_k * r_k invariant on ALL branches!)
    lj_old = logjoint(dag)
    checkpoint!(dag)
    @inbounds for v in (nt + 1):ntot
        hv = tr.node_heights[v]
        if hv > h_cut
            tr.node_heights[v] = h_cut + c * (hv - h_cut)
        end
    end
    sync_branch_lengths!(tr)

    tnd = dag.nodes[op.tree_name]::StochasticNode
    tnd.dirty = true
    rnd = dag.nodes[op.rates_name]::StochasticNode
    rnd.value = rates_new
    rnd.dirty = true
    if op.mean_name !== nothing
        mnd = dag.nodes[op.mean_name]::StochasticNode
        mnd.value = m_new
        mnd.dirty = true
    end
    if op.pop_name !== nothing
        pnd = dag.nodes[op.pop_name]::StochasticNode
        pnd.value = pop_new
        pnd.dirty = true
    end

    r_dnds = dag.descendant_nodes[op.rates_name]
    inv_ctmcs = StochasticNode[]
    for dnd in dag.descendant_nodes[op.tree_name]
        if dnd isa StochasticNode && _is_ctmc_invariant_under_rates(dnd, r_dnds, rates_old)
            push!(inv_ctmcs, dnd)
        end
    end
    changed_syms = Symbol[op.tree_name, op.rates_name]
    op.mean_name !== nothing && push!(changed_syms, op.mean_name)
    op.pop_name !== nothing && push!(changed_syms, op.pop_name)
    n_noninv_ctmc = 0
    for sym in changed_syms
        for dname in dag.descendants[sym]
            dnd = dag.nodes[dname]
            if dnd isa DeterministicNode
                dnd.value = dnd.fn(dag)
                dnd.dirty = false
            elseif dnd isa StochasticNode
                if dnd in inv_ctmcs
                    dnd.last_dist = dnd.dist_fn(dag)
                    dnd.dirty = false
                else
                    dnd.dirty = true
                    (dnd.last_dist isa PhyloCTMC) && (n_noninv_ctmc += 1)
                end
            end
        end
    end
    if n_noninv_ctmc > 0
        mark_all_dirty!(tr)
    end
    saved_dirty_fb = n_noninv_ctmc >= 2 ? copy(tr.dirty) : nothing
    seen_noninv = 0
    for name in dag.order
        nd = dag.nodes[name]
        if nd isa StochasticNode && nd.dirty
            if saved_dirty_fb !== nothing && nd.last_dist isa PhyloCTMC && seen_noninv > 0
                copyto!(tr.dirty, saved_dirty_fb)
            end
            nd.logp = _eval_stochastic_logp(nd, dag)
            nd.dirty = false
            (nd.last_dist isa PhyloCTMC) && (seen_noninv += 1)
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

# ==============================================================================
# J2b: Joint Symplectic HMC over (Tree Heights, UCLN Mean/Stdev, Branch Rates)
# ==============================================================================

"""
    UCLNJointHeightRateHMCOperator(tree_name, rates_name, mean_name, stdev_name;
                                   n_leapfrog = 4, step_size = 0.12, weight = 4.0)

Exact symplectic Hamiltonian Monte Carlo operator updating ALL internal node heights
(`TimeTreeHeightBijector`) AND ALL non-centered relaxed-clock coordinates
`(η = log(ucld_mean), τ = log(ucld_stdev), z_1, ..., z_m)` simultaneously using ONE
single \$O(N)\$ fused SIMD sequence-likelihood adjoint pass plus analytical coalescent /
birth-death tree-prior height gradients per leapfrog step.
"""
mutable struct UCLNJointHeightRateHMCOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rates_name::Symbol
    mean_name::Symbol
    stdev_name::Symbol
    n_leapfrog::Int
    step_size::Float64
    weight::Float64
    stats::OperatorStats
end
UCLNJointHeightRateHMCOperator(
    tree_name::Symbol, rates_name::Symbol, mean_name::Symbol, stdev_name::Symbol;
    n_leapfrog::Int = 4, step_size::Float64 = 0.12, weight::Float64 = 4.0
) = UCLNJointHeightRateHMCOperator(tree_name, rates_name, mean_name, stdev_name, n_leapfrog, step_size, weight, OperatorStats())

function _ucln_joint_hr_lp_and_grad!(
    grad_q::Vector{Float64},
    q::Vector{Float64},
    bj::TimeTreeHeightBijector,
    active::Vector{Int},
    r_idx::Int,
    tr_work::TimeTree,
    tree_prior::AbstractTreePrior,
    r_base::Vector{Float64},
    r_buf::Vector{Float64},
    grad_subs_buf::Vector{Float64},
    grad_h_buf::Vector{Float64},
    mean_dist::UnivariateDistribution,
    sd_dist::UnivariateDistribution,
    ctmc_nodes::Vector{StochasticNode}
)::Float64
    ni = bj.ninternal
    nt = ntips(tr_work)
    ntot = ntotal_nodes(tr_work)
    eta = q[ni + 1]
    tau = q[ni + 2]
    (isfinite(eta) && isfinite(tau) && eta > -25.0 && eta < 8.0 && tau > -12.0 && tau < 3.0) || return -Inf
    m_val = exp(eta)
    s_val = exp(tau)
    (m_val > minimum(mean_dist) && m_val < maximum(mean_dist)) || return -Inf
    (s_val > minimum(sd_dist) && s_val < maximum(sd_dist)) || return -Inf

    # Bounds check on unconstrained heights to avoid clamping flat plateaus
    @inbounds for idx in 1:ni
        zi = q[idx]
        (isfinite(zi) && abs(zi) < 19.5) || return -Inf
    end
    lj_h = decode_heights!(tr_work, bj, q, 1)
    isfinite(lj_h) || return -Inf

    fill!(grad_h_buf, 0.0)
    lp_tree = tree_logpdf_and_height_gradient!(grad_h_buf, tree_prior, tr_work)
    isfinite(lp_tree) || return -Inf

    mu = eta - 0.5 * s_val * s_val
    copyto!(r_buf, r_base)
    m_act = length(active)
    lp_z = 0.0
    @inbounds for i in 1:m_act
        zi = q[ni + 2 + i]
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
        rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
        if lnd.cache === nothing
            lnd.cache = make_likelihood_cache(dist.backend, lnd.value, tr_work, dist.sub_model, rm)
        end
        ll_i = loglikelihood_and_branch_gradient!(tmp_gs, lnd.cache, tr_work, dist.sub_model, rm, clk)
        isfinite(ll_i) || return -Inf
        ll_tot += ll_i
        if tmp_gs !== grad_subs_buf
            @inbounds for k in eachindex(grad_subs_buf)
                grad_subs_buf[k] += tmp_gs[k]
            end
        end
    end

    # Accumulate sequence-likelihood height gradients: ∂ll/∂h_p += g_s[k]*r[k], ∂ll/∂h_k -= g_s[k]*r[k]
    @inbounds for k in 1:ntot
        k == r_idx && continue
        p = tr_work.parent[k]
        g_bl = grad_subs_buf[k] * r_buf[k]
        grad_h_buf[p] += g_bl
        if k > nt
            grad_h_buf[k] -= g_bl
        end
    end
    pullback_heights!(grad_q, 1, bj, tr_work, grad_h_buf, q; include_jacobian = true)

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
        zi = q[ni + 2 + i]
        g_logr = (k == r_idx) ? 0.0 : (grad_subs_buf[k] * tr_work.branch_length[k] * r_buf[k])
        sum_glogr += g_logr
        sum_glogr_zms += g_logr * (zi - s_val)
        grad_q[ni + 2 + i] = s_val * g_logr - zi
    end
    @inbounds grad_q[ni + 1] = g_eta_prior + sum_glogr
    @inbounds grad_q[ni + 2] = g_tau_prior + s_val * sum_glogr_zms

    return ll_tot + lp_tree + lj_h + lp_eta + lp_tau + lp_z
end

function step_operator!(op::UCLNJointHeightRateHMCOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    r_idx = root_node(tr)
    m_old = _dag_f64(dag, op.mean_name)
    s_old = _dag_f64(dag, op.stdev_name)
    (m_old > 0.0 && s_old > 0.0) || return false
    r_old = dag[op.rates_name]::Vector{Float64}
    n = length(r_old)

    tnd = dag.nodes[op.tree_name]::StochasticNode
    mnd = dag.nodes[op.mean_name]::StochasticNode
    snd = dag.nodes[op.stdev_name]::StochasticNode
    rnd = dag.nodes[op.rates_name]::StochasticNode
    (tnd.last_dist isa AbstractTreePrior && mnd.last_dist isa UnivariateDistribution && snd.last_dist isa UnivariateDistribution) || return false
    tree_prior = tnd.last_dist::AbstractTreePrior
    mean_dist = mnd.last_dist::UnivariateDistribution
    sd_dist = snd.last_dist::UnivariateDistribution

    # Verify tree has no other non-CTMC stochastic descendants
    ctmc_nodes = StochasticNode[]
    for dname in dag.descendants[op.rates_name]
        dnd = dag.nodes[dname]
        if dnd isa StochasticNode && dnd.clamped && dnd.last_dist isa PhyloCTMC
            push!(ctmc_nodes, dnd)
        end
    end
    isempty(ctmc_nodes) && return false

    bj = TimeTreeHeightBijector(tr)
    ni = bj.ninternal
    skip_root = rnd.last_dist isa BranchRatePrior
    active = skip_root ? [k for k in 1:n if k != r_idx] : collect(1:n)
    m_act = length(active)
    dim = ni + 2 + m_act

    eta0 = log(m_old)
    tau0 = log(s_old)
    mu0 = eta0 - 0.5 * s_old * s_old
    q0 = Vector{Float64}(undef, dim)
    encode_heights!(q0, 1, bj, tr)
    q0[ni + 1] = eta0
    q0[ni + 2] = tau0
    @inbounds for i in 1:m_act
        rk = r_old[active[i]]
        (rk > 0.0 && isfinite(rk)) || return false
        q0[ni + 2 + i] = (log(rk) - mu0) / s_old
    end

    # Fixed state-independent diagonal inverse-mass preconditioner matching Fisher scale:
    # global root height (idx 1) and global clock mean (ni+1) couple to all branches;
    # stdev (ni+2) couples to O(m_act); local heights & non-centered z_r are O(1).
    inv_m = ones(Float64, dim)
    inv_m[1] = 1.0 / max(10.0, 2.0 * ni)
    inv_m[ni + 1] = 1.0 / max(10.0, 4.0 * m_act)
    inv_m[ni + 2] = 1.0 / max(4.0, 0.5 * m_act)

    tr_work = copy(tr)
    r_buf = copy(r_old)
    grad_subs_buf = zeros(Float64, n)
    grad_h_buf = zeros(Float64, n)
    g0 = zeros(Float64, dim)

    lp0 = _ucln_joint_hr_lp_and_grad!(
        g0, q0, bj, active, r_idx, tr_work, tree_prior, r_old, r_buf,
        grad_subs_buf, grad_h_buf, mean_dist, sd_dist, ctmc_nodes
    )
    if !isfinite(lp0)
        mark_all_dirty!(tr)
        return false
    end

    p0 = Vector{Float64}(undef, dim)
    K0 = 0.0
    @inbounds for i in 1:dim
        pi = randn(rng) / sqrt(inv_m[i])
        p0[i] = pi
        K0 += 0.5 * inv_m[i] * pi * pi
    end
    H0 = -lp0 + K0

    eps = op.step_size * (0.85 + 0.30 * rand(rng))
    q = copy(q0)
    p = copy(p0)
    g = copy(g0)

    @inbounds for i in 1:dim
        p[i] += 0.5 * eps * g[i]
    end
    lp_cur = lp0
    for lf in 1:op.n_leapfrog
        @inbounds for i in 1:dim
            q[i] += eps * inv_m[i] * p[i]
        end
        lp_cur = _ucln_joint_hr_lp_and_grad!(
            g, q, bj, active, r_idx, tr_work, tree_prior, r_old, r_buf,
            grad_subs_buf, grad_h_buf, mean_dist, sd_dist, ctmc_nodes
        )
        if !isfinite(lp_cur)
            mark_all_dirty!(tr)
            return false
        end
        if lf < op.n_leapfrog
            @inbounds for i in 1:dim
                p[i] += eps * g[i]
            end
        end
    end
    @inbounds for i in 1:dim
        p[i] += 0.5 * eps * g[i]
    end

    K1 = 0.0
    @inbounds for i in 1:dim
        K1 += 0.5 * inv_m[i] * p[i] * p[i]
    end
    H1 = -lp_cur + K1

    if isfinite(H1) && log(rand(rng)) < (H0 - H1)
        m_new = exp(q[ni + 1])
        s_new = exp(q[ni + 2])
        mu_new = q[ni + 1] - 0.5 * s_new * s_new
        r_new = copy(r_old)
        @inbounds for i in 1:m_act
            r_new[active[i]] = exp(mu_new + s_new * q[ni + 2 + i])
        end
        copyto!(tr.node_heights, tr_work.node_heights)
        sync_branch_lengths!(tr)
        set_value!(dag, op.mean_name, m_new)
        set_value!(dag, op.stdev_name, s_new)
        set_value!(dag, op.rates_name, r_new)
        mark_all_dirty!(tr)
        evaluate!(dag; force_full = true)
        op.stats.accepted += 1
        return true
    else
        mark_all_dirty!(tr)
        return false
    end
end

# ==============================================================================
# I4: Exact GMRF Block & Non-Centered Precision Funnel Operator for Skygrid
# ==============================================================================

function _skygrid_epoch_suffstats(tree::TimeTree, grid_times::Vector{Float64}, M::Int)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    ni = ntot - nt
    heights = tree.node_heights
    sc = _get_coal_scratch(nt, ni, M)
    homo = _prepare_sorted_events!(sc, heights, nt, ni)
    tip_h = sc.tip_h
    int_idx = sc.int_idx
    c_cnt = zeros(Float64, M)
    A_int = zeros(Float64, M)

    ep = 1
    if homo
        k = nt
        prev_h = 0.0
        @inbounds for j in 1:ni
            h = heights[int_idx[j]]
            while ep < M && grid_times[ep] <= prev_h
                ep += 1
            end
            if h > prev_h && k >= 2
                rate_k = 0.5 * k * (k - 1)
                t_cur = prev_h
                while t_cur < h
                    t_next = (ep < M && grid_times[ep] < h) ? grid_times[ep] : h
                    dt = t_next - t_cur
                    dt > 0.0 && (A_int[ep] += rate_k * dt)
                    t_cur = t_next
                    (t_cur < h && ep < M) && (ep += 1)
                end
            end
            while ep < M && grid_times[ep] <= h
                ep += 1
            end
            c_cnt[ep] += 1.0
            k -= 1
            prev_h = h
        end
        return c_cnt, A_int
    end

    k = 0
    i = 1
    j = 1
    prev_h = @inbounds (tip_h[1] <= heights[int_idx[1]] ? tip_h[1] : heights[int_idx[1]])
    @inbounds while i <= nt && j <= ni
        ti = tip_h[i]
        hj = heights[int_idx[j]]
        is_coal = hj < ti
        h = is_coal ? hj : ti
        while ep < M && grid_times[ep] <= prev_h
            ep += 1
        end
        if h > prev_h && k >= 2
            rate_k = 0.5 * k * (k - 1)
            t_cur = prev_h
            while t_cur < h
                t_next = (ep < M && grid_times[ep] < h) ? grid_times[ep] : h
                dt = t_next - t_cur
                dt > 0.0 && (A_int[ep] += rate_k * dt)
                t_cur = t_next
                (t_cur < h && ep < M) && (ep += 1)
            end
        end
        if is_coal
            while ep < M && grid_times[ep] <= h
                ep += 1
            end
            c_cnt[ep] += 1.0
            k -= 1
            j += 1
        else
            k += 1
            i += 1
        end
        prev_h = h
    end
    @inbounds while i <= nt
        h = tip_h[i]
        while ep < M && grid_times[ep] <= prev_h
            ep += 1
        end
        if h > prev_h && k >= 2
            rate_k = 0.5 * k * (k - 1)
            t_cur = prev_h
            while t_cur < h
                t_next = (ep < M && grid_times[ep] < h) ? grid_times[ep] : h
                dt = t_next - t_cur
                dt > 0.0 && (A_int[ep] += rate_k * dt)
                t_cur = t_next
                (t_cur < h && ep < M) && (ep += 1)
            end
        end
        k += 1
        prev_h = h
        i += 1
    end
    @inbounds while j <= ni
        h = heights[int_idx[j]]
        while ep < M && grid_times[ep] <= prev_h
            ep += 1
        end
        if h > prev_h && k >= 2
            rate_k = 0.5 * k * (k - 1)
            t_cur = prev_h
            while t_cur < h
                t_next = (ep < M && grid_times[ep] < h) ? grid_times[ep] : h
                dt = t_next - t_cur
                dt > 0.0 && (A_int[ep] += rate_k * dt)
                t_cur = t_next
                (t_cur < h && ep < M) && (ep += 1)
            end
        end
        while ep < M && grid_times[ep] <= h
            ep += 1
        end
        c_cnt[ep] += 1.0
        k -= 1
        prev_h = h
        j += 1
    end
    return c_cnt, A_int
end

"""
    SkygridBlockOperator(tree_name, log_ne_name, tau_name = nothing;
                         delta = 0.35, m = 0.95, scale = 1.1, weight = 12.0)

Zero-pruning exact block MCMC operator for Gill et al. (2013) `SkygridCoalescentPrior`
combining three exact moves:
1. **Exact Conjugate Gamma Gibbs Update** on `tau | log_Ne` (when `tau_name` has a `Gamma`
   or `Exponential` prior and enters only the `SkygridCoalescentPrior` GMRF precision):
   draws `tau' ~ Gamma(alpha + (M - 1)/2, 1 / (beta + 0.5 * sum((x_{m+1} - x_m)^2)))`
   with 100% exact acceptance, paired symmetrically with the Laplace GMRF block.
2. **Exact Newton-Laplace GMRF Independence Block** on `log_Ne` given `(tree, tau)`:
   solves the strictly log-concave tridiagonal conditional mode `x*` (independent of
   current `log_Ne`) and proposes `x' ~ MvNormal(x*, scale^2 * H(x*)^{-1})`, achieving
   near-independent draws across all `M` epochs in ~5 µs with zero sequence pruning.
3. **Exact Non-Centered GMRF Precision Rescale** on `(tau, log_Ne)` (when `tau_name !== nothing`):
   proposes `tau' = tau * exp(u)` and `x'_m = x_bar + exp(-u/2) * (x_m - x_bar)`, with
   exact log-Hastings ratio `u - 0.5 * (M - 1) * u` analytically cancelling the entire
   `(M - 1)`-dimensional GMRF precision funnel for large `M`.
"""
mutable struct SkygridBlockOperator <: AbstractPhyloOperator
    tree_name::Symbol
    log_ne_name::Symbol
    tau_name::Union{Nothing, Symbol}
    delta::Float64
    m::Float64
    scale::Float64
    weight::Float64
    stats::OperatorStats
    ncp_proposed::Int
    ncp_accepted::Int
end
SkygridBlockOperator(
    tree_name::Symbol, log_ne_name::Symbol, tau_name::Union{Nothing, Symbol} = nothing;
    delta::Float64 = 0.35, m::Float64 = 0.95, scale::Float64 = 1.1, weight::Float64 = 12.0
) = SkygridBlockOperator(tree_name, log_ne_name, tau_name, delta, m, scale, weight, OperatorStats(), 0, 0)

function _skygrid_update_nonctmc!(dag::ModelDAG, changed_nodes::Tuple)
    for nm in changed_nodes
        nd = dag.nodes[nm]::StochasticNode
        nd.logp = _eval_stochastic_logp(nd, dag)
        nd.dirty = false
        for dnd in dag.descendant_nodes[nm]
            if dnd isa DeterministicNode
                dnd.value = dnd.fn(dag)
                dnd.dirty = false
            elseif dnd isa StochasticNode && !(dnd.last_dist isa PhyloCTMC)
                dnd.dirty = true
            end
        end
    end
    for nd in dag.ordered_nodes
        if nd isa StochasticNode && nd.dirty && !(nd.last_dist isa PhyloCTMC)
            nd.logp = _eval_stochastic_logp(nd, dag)
            nd.dirty = false
        end
    end
end

function _skygrid_laplace_proposal!(op::SkygridBlockOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tr = dag[op.tree_name]::TimeTree
    tnd = dag.nodes[op.tree_name]::StochasticNode
    sg = tnd.last_dist
    sg isa SkygridCoalescentPrior || return false

    x_old = dag[op.log_ne_name]::Vector{Float64}
    M = length(x_old)
    M >= 1 || return false
    tau = Float64(sg.precision)
    use_gmrf = sg.include_gmrf_prior && (M > 1)

    c_cnt, A_int = _skygrid_epoch_suffstats(tr, sg.grid_times, M)
    lnd = dag.nodes[op.log_ne_name]::StochasticNode
    pdist = lnd.last_dist

    # Deterministic, x_old-independent initial point for Newton solver!
    tot_A = sum(A_int)
    tot_c = max(sum(c_cnt), 1.0)
    x_init_val = clamp(log(max(tot_A / tot_c, 1e-4)), -15.0, 15.0)
    x_star = fill(x_init_val, M)

    # Detect isotropic or diagonal MvNormal (IsoNormal, ZeroMeanIsoNormal, DiagNormal, ZeroMeanDiagNormal)
    # or Distributions.Product for O(M) zero-matrix tridiagonal Cholesky!
    is_iso_norm = (pdist isa IsoNormal || pdist isa ZeroMeanIsoNormal) && length(pdist) == M
    is_diag_norm = (pdist isa DiagNormal || pdist isa ZeroMeanDiagNormal) && length(pdist) == M
    has_prod_prior = pdist isa Distributions.Product && length(pdist.v) == M
    is_tridiag = is_iso_norm || is_diag_norm || has_prod_prior || !(pdist isa AbstractMvNormal)

    if is_tridiag
        # O(M) zero-matrix tridiagonal Newton + bidiagonal Cholesky fast path
        dn_mu = (is_iso_norm || is_diag_norm) ? mean(pdist) : nothing
        iso_inv_var = is_iso_norm ? (1.0 / Float64(var(pdist)[1])) : 0.0
        dn_inv_var = is_diag_norm ? (1.0 ./ var(pdist)) : nothing
        g = Vector{Float64}(undef, M)
        hd = Vector{Float64}(undef, M)
        ld = Vector{Float64}(undef, M)
        le = Vector{Float64}(undef, max(M - 1, 0))
        y = Vector{Float64}(undef, M)
        step = Vector{Float64}(undef, M)
        he_val = use_gmrf ? -tau : 0.0

        @inline function _fill_tridiag_gh!(compute_g::Bool)
            @inbounds for m in 1:M
                xm = x_star[m]
                em = exp(-xm)
                gm = -c_cnt[m] + A_int[m] * em
                hm = A_int[m] * em + 1e-4
                if is_iso_norm
                    hm += iso_inv_var
                    compute_g && (gm -= (xm - dn_mu[m]) * iso_inv_var)
                elseif is_diag_norm
                    iv = dn_inv_var[m]
                    hm += iv
                    compute_g && (gm -= (xm - dn_mu[m]) * iv)
                elseif has_prod_prior
                    dm = pdist.v[m]
                    if dm isa Normal
                        inv_v = 1.0 / (dm.σ * dm.σ)
                        hm += inv_v
                        compute_g && (gm -= (xm - dm.μ) * inv_v)
                    elseif xm > minimum(dm) && xm < maximum(dm)
                        f1(v) = logpdf(dm, v)
                        if compute_g
                            g1 = ForwardDiff.derivative(f1, xm)
                            isfinite(g1) && (gm += g1)
                        end
                        h1 = -ForwardDiff.derivative(v -> ForwardDiff.derivative(f1, v), xm)
                        (isfinite(h1) && h1 > 0.0) && (hm += h1)
                    end
                end
                if use_gmrf
                    if m > 1
                        hm += tau
                        compute_g && (gm -= tau * (xm - x_star[m - 1]))
                    end
                    if m < M
                        hm += tau
                        compute_g && (gm += tau * (x_star[m + 1] - xm))
                    end
                end
                hd[m] = hm
                compute_g && (g[m] = gm)
            end
        end

        @inline function _factor_tridiag!()::Bool
            @inbounds begin
                hd[1] > 0.0 || return false
                ld[1] = sqrt(hd[1])
                for m in 1:(M - 1)
                    lem = he_val / ld[m]
                    le[m] = lem
                    rem = hd[m + 1] - lem * lem
                    rem > 0.0 || return false
                    ld[m + 1] = sqrt(rem)
                end
            end
            return true
        end

        for _ in 1:10
            _fill_tridiag_gh!(true)
            max_g = 0.0
            @inbounds for m in 1:M
                ag = abs(g[m])
                ag > max_g && (max_g = ag)
            end
            max_g < 1e-9 && break
            _factor_tridiag!() || return false
            # Forward solve L * y = g
            @inbounds begin
                y[1] = g[1] / ld[1]
                for m in 2:M
                    y[m] = (g[m] - le[m - 1] * y[m - 1]) / ld[m]
                end
                # Backward solve L' * step = y
                step[M] = y[M] / ld[M]
                max_s = abs(step[M])
                for m in (M - 1):-1:1
                    sm = (y[m] - le[m] * step[m + 1]) / ld[m]
                    step[m] = sm
                    asm = abs(sm)
                    asm > max_s && (max_s = asm)
                end
                alpha_s = max_s > 2.0 ? (2.0 / max_s) : 1.0
                for m in 1:M
                    x_star[m] = clamp(x_star[m] + alpha_s * step[m], -25.0, 25.0)
                end
            end
        end

        # Final exact Hessian factorization at x_star
        _fill_tridiag_gh!(false)
        _factor_tridiag!() || return false

        # Sample x_new = x_star + scale * (L' \ z) and compute exact quadratic forms in O(M)
        sc = op.scale
        inv_sc2 = 1.0 / (sc * sc)
        dx_new = Vector{Float64}(undef, M)
        x_new = Vector{Float64}(undef, M)
        q_new_quad = 0.0
        @inbounds begin
            zM = randn(rng)
            q_new_quad += zM * zM
            dx_new[M] = sc * zM / ld[M]
            for m in (M - 1):-1:1
                zm = randn(rng)
                q_new_quad += zm * zm
                dx_new[m] = (sc * zm - le[m] * dx_new[m + 1]) / ld[m]
            end
            for m in 1:M
                xn = x_star[m] + dx_new[m]
                (isfinite(xn) && abs(xn) < 30.0) || return false
                x_new[m] = xn
            end
            # q_old_quad = inv_sc2 * ||L' * (x_old - x_star)||^2
            q_old_s = 0.0
            for m in 1:(M - 1)
                v = ld[m] * (x_old[m] - x_star[m]) + le[m] * (x_old[m + 1] - x_star[m + 1])
                q_old_s += v * v
            end
            vM = ld[M] * (x_old[M] - x_star[M])
            q_old_s += vM * vM
            q_old_quad = inv_sc2 * q_old_s
        end
        log_hr = -0.5 * (q_old_quad - q_new_quad)
    else
        # Dense fallback for general correlated AbstractMvNormal priors
        mv_mu = Vector{Float64}(mean(pdist))
        mv_prec = Matrix{Float64}(inv(cov(pdist)))
        g = zeros(Float64, M)
        H = zeros(Float64, M, M)

        for _ in 1:10
            fill!(g, 0.0)
            fill!(H, 0.0)
            @inbounds for m in 1:M
                xm = x_star[m]
                em = exp(-xm)
                g[m] = -c_cnt[m] + A_int[m] * em
                H[m, m] = A_int[m] * em + 1e-4
            end
            @inbounds for j in 1:M, i in 1:M
                pij = mv_prec[i, j]
                H[i, j] += pij
                g[i] -= pij * (x_star[j] - mv_mu[j])
            end
            if use_gmrf
                @inbounds for m in 1:(M - 1)
                    diff = x_star[m + 1] - x_star[m]
                    g[m] += tau * diff
                    g[m + 1] -= tau * diff
                    H[m, m] += tau
                    H[m + 1, m + 1] += tau
                    H[m, m + 1] -= tau
                    H[m + 1, m] -= tau
                end
            end
            maximum(abs, g) < 1e-9 && break
            F = cholesky(Symmetric(H); check = false)
            issuccess(F) || return false
            step = F \ g
            max_s = maximum(abs, step)
            alpha_s = max_s > 2.0 ? (2.0 / max_s) : 1.0
            @inbounds for m in 1:M
                x_star[m] = clamp(x_star[m] + alpha_s * step[m], -25.0, 25.0)
            end
        end

        fill!(H, 0.0)
        @inbounds for m in 1:M
            H[m, m] = A_int[m] * exp(-x_star[m]) + 1e-4
        end
        @inbounds for j in 1:M, i in 1:M
            H[i, j] += mv_prec[i, j]
        end
        if use_gmrf
            @inbounds for m in 1:(M - 1)
                H[m, m] += tau
                H[m + 1, m + 1] += tau
                H[m, m + 1] -= tau
                H[m + 1, m] -= tau
            end
        end

        inv_sc2 = 1.0 / (op.scale * op.scale)
        F_H = cholesky(Symmetric(H); check = false)
        issuccess(F_H) || return false

        z = randn(rng, M)
        dx_new = op.scale .* (F_H.U \ z)
        x_new = x_star .+ dx_new
        all(v -> isfinite(v) && abs(v) < 30.0, x_new) || return false

        dx_old = x_old .- x_star
        q_new_quad = dot(z, z)
        U_dx_old = F_H.U * dx_old
        q_old_quad = inv_sc2 * dot(U_dx_old, U_dx_old)
        log_hr = -0.5 * (q_old_quad - q_new_quad)
    end

    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.log_ne_name)
    set_value!(dag, op.log_ne_name, x_new)
    _skygrid_update_nonctmc!(dag, (op.log_ne_name,))
    lj_new = logjoint(dag)
    if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
        return true
    else
        _rollback_node!(dag, op.log_ne_name)
        return false
    end
end

function _skygrid_can_gibbs_tau(op::SkygridBlockOperator, dag::ModelDAG)::Tuple{Bool, Float64, Float64}
    tau_nm = op.tau_name
    tau_nm === nothing && return (false, 0.0, 0.0)
    tnd_tau = dag.nodes[tau_nm]
    tnd_tau isa StochasticNode || return (false, 0.0, 0.0)
    d_tau = tnd_tau.last_dist
    alpha_0 = 0.0
    beta_0 = 0.0
    if d_tau isa Gamma
        alpha_0 = Float64(shape(d_tau))
        beta_0 = 1.0 / Float64(scale(d_tau))
    elseif d_tau isa Exponential
        alpha_0 = 1.0
        beta_0 = 1.0 / Float64(scale(d_tau))
    else
        return (false, 0.0, 0.0)
    end
    tnd = dag.nodes[op.tree_name]
    tnd isa StochasticNode || return (false, 0.0, 0.0)
    sg = tnd.last_dist
    (sg isa SkygridCoalescentPrior && sg.include_gmrf_prior) || return (false, 0.0, 0.0)
    # Verify tau enters SkygridCoalescentPrior directly (no nonlinear reparameterization)
    # and affects no other StochasticNode besides op.tree_name.
    tau_val = _dag_f64(dag, tau_nm)
    abs(Float64(sg.precision) - tau_val) <= 1e-12 * max(1.0, abs(tau_val)) || return (false, 0.0, 0.0)
    for dname in dag.descendants[tau_nm]
        dnd = dag.nodes[dname]
        if dnd isa StochasticNode && dname != op.tree_name
            return (false, 0.0, 0.0)
        end
    end
    return (true, alpha_0, beta_0)
end

function _skygrid_gibbs_tau!(op::SkygridBlockOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    ok, alpha_0, beta_0 = _skygrid_can_gibbs_tau(op, dag)
    ok || return false
    tau_nm = op.tau_name::Symbol
    x = dag[op.log_ne_name]::Vector{Float64}
    M = length(x)
    M >= 2 || return false

    quad = 0.0
    @inbounds for m in 1:(M - 1)
        d = x[m + 1] - x[m]
        quad += d * d
    end
    alpha_post = alpha_0 + 0.5 * (M - 1)
    beta_post = beta_0 + 0.5 * quad
    (isfinite(alpha_post) && isfinite(beta_post) && alpha_post > 0.0 && beta_post > 0.0) || return false

    tau_new = rand(rng, Gamma(alpha_post, 1.0 / beta_post))
    (isfinite(tau_new) && tau_new > 1e-12 && tau_new < 1e9) || return false

    set_value!(dag, tau_nm, tau_new)
    _skygrid_update_nonctmc!(dag, (tau_nm,))
    return true
end

function _skygrid_ncp_precision!(op::SkygridBlockOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tau_nm = op.tau_name
    tau_nm === nothing && return false
    tau_old = _dag_f64(dag, tau_nm)
    tau_old > 0.0 || return false
    x_old = dag[op.log_ne_name]::Vector{Float64}
    M = length(x_old)
    M >= 2 || return false

    op.ncp_proposed += 1
    u = op.delta * bactrian_draw(rng, op.m)
    tau_new = tau_old * exp(u)
    (isfinite(tau_new) && tau_new > 1e-8 && tau_new < 1e6) || return false
    tnd_tau = dag.nodes[tau_nm]
    if tnd_tau isa StochasticNode && tnd_tau.last_dist isa UnivariateDistribution
        d_tau = tnd_tau.last_dist
        (tau_new > minimum(d_tau) && tau_new < maximum(d_tau)) || return false
    end

    # Rescale centered trajectory keeping mean x_bar fixed and sqrt(tau)*(x - x_bar) invariant!
    x_bar = mean(x_old)
    fac = exp(-0.5 * u)
    x_new = Vector{Float64}(undef, M)
    @inbounds for m in 1:M
        xm = x_bar + fac * (x_old[m] - x_bar)
        (isfinite(xm) && abs(xm) < 30.0) || return false
        x_new[m] = xm
    end

    # Exact Jacobian: log |det J| = u - 0.5 * (M - 1) * u
    log_hr = u - 0.5 * (M - 1) * u

    lj_old = logjoint(dag)
    _checkpoint_node!(dag, tau_nm)
    _checkpoint_node!(dag, op.log_ne_name)
    set_value!(dag, tau_nm, tau_new)
    set_value!(dag, op.log_ne_name, x_new)
    _skygrid_update_nonctmc!(dag, (tau_nm, op.log_ne_name))
    lj_new = logjoint(dag)
    if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
        op.ncp_accepted += 1
        return true
    else
        _rollback_node!(dag, op.log_ne_name)
        _rollback_node!(dag, tau_nm)
        return false
    end
end

function step_operator!(op::SkygridBlockOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    acc = false
    if op.tau_name !== nothing
        u = rand(rng)
        if u < 0.45
            # Symmetric random-order exact Conjugate Gibbs tau + Laplace block log_Ne cycle!
            if rand(rng) < 0.5
                a1 = _skygrid_gibbs_tau!(op, dag, rng)
                a2 = _skygrid_laplace_proposal!(op, dag, rng)
                acc = a1 || a2
            else
                a1 = _skygrid_laplace_proposal!(op, dag, rng)
                a2 = _skygrid_gibbs_tau!(op, dag, rng)
                acc = a1 || a2
            end
        elseif u < 0.75
            # Non-centered precision funnel rescale (breaks large-M / flat-Ne Gibbs slowdown)
            acc = _skygrid_ncp_precision!(op, dag, rng)
        else
            acc = _skygrid_laplace_proposal!(op, dag, rng)
        end
    else
        acc = _skygrid_laplace_proposal!(op, dag, rng)
    end
    acc && (op.stats.accepted += 1)
    return acc
end

"""
    BactrianVectorSlideOperator(node_name; skip_index = 0, width = 0.5, m = 0.95, weight = 10.0)

Additive Bactrian sliding-window operator for a single randomly chosen coordinate
of an unconstrained real-valued vector stochastic node (e.g. Skygrid `log_Ne`).
Symmetric proposal (`log_hr = 0.0`) with full support across `(-Inf, +Inf)`.
"""
mutable struct BactrianVectorSlideOperator <: AbstractPhyloOperator
    node_name::Symbol
    skip_index::Int
    width::Float64
    m::Float64
    weight::Float64
    stats::OperatorStats
end
BactrianVectorSlideOperator(
    node_name::Symbol; skip_index::Int = 0, width::Float64 = 0.5, m::Float64 = 0.95, weight::Float64 = 10.0
) = BactrianVectorSlideOperator(node_name, skip_index, width, m, weight, OperatorStats())

function step_operator!(op::BactrianVectorSlideOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    vec_old = dag[op.node_name]::Vector{Float64}
    n = length(vec_old)
    n >= 1 || return false
    idx = rand(rng, 1:n)
    if idx == op.skip_index
        n == 1 && return false
        while idx == op.skip_index; idx = rand(rng, 1:n); end
    end
    x_new = vec_old[idx] + op.width * bactrian_draw(rng, op.m)
    isfinite(x_new) || return false
    nd = dag.nodes[op.node_name]
    if nd isa StochasticNode && nd.last_dist isa Distributions.Product && idx <= length(nd.last_dist.v)
        d = nd.last_dist.v[idx]
        (x_new > minimum(d) && x_new < maximum(d)) || return false
    end
    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.node_name)
    vec_old[idx] = x_new
    mark_node_dirty!(dag, op.node_name)
    acc = _mh_accept_node!(dag, op.node_name, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

"""
    BitFlipOperator(node_name::Symbol; min_active::Int = 1, weight::Float64 = 10.0)

Symmetric single-bit flip Metropolis-Hastings operator for binary indicator
vectors `δ ∈ {0, 1}^R` (e.g., Lemey et al. 2009 BSSVS `BSSVSIndicatorPrior`).
Picks a random coordinate `idx ∈ 1:R` uniformly and toggles `0 <-> 1` (`log_hr = 0.0`).
"""
mutable struct BitFlipOperator <: AbstractPhyloOperator
    node_name::Symbol
    min_active::Int
    weight::Float64
    stats::OperatorStats
end
BitFlipOperator(node_name::Symbol; min_active::Int = 1, weight::Float64 = 10.0) =
    BitFlipOperator(node_name, min_active, weight, OperatorStats())

function step_operator!(op::BitFlipOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    vec_old = dag[op.node_name]::AbstractVector{<:Real}
    n = length(vec_old)
    n >= 1 || return false
    idx = rand(rng, 1:n)
    vec_new = copy(vec_old)
    vec_new[idx] = vec_old[idx] > 0.5 ? zero(eltype(vec_old)) : one(eltype(vec_old))
    if op.min_active > 0
        n_on = 0
        @inbounds for v in vec_new
            v > 0.5 && (n_on += 1)
        end
        n_on >= op.min_active || return false
    end
    lj_old = logjoint(dag)
    _checkpoint_node!(dag, op.node_name)
    set_value!(dag, op.node_name, vec_new)
    acc = _mh_accept_node!(dag, op.node_name, lj_old, 0.0, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

# Burn-in auto-tuning for Bactrian operators
tune_operator!(op::BactrianScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=3.0))
tune_operator!(op::BactrianSlideOperator, ar::Float64) = (op.width = _adapt_scale(op.width, ar; target=0.35, lo=1e-4, hi=10.0))
tune_operator!(op::BactrianVectorScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=3.0))
tune_operator!(op::BactrianVectorSlideOperator, ar::Float64) = (op.width = _adapt_scale(op.width, ar; target=0.35, lo=1e-3, hi=10.0))
tune_operator!(op::BactrianNodeHeightOperator, ar::Float64) = (op.sigma = _adapt_scale(op.sigma, ar; target=0.35, lo=0.02, hi=6.0))
tune_operator!(op::BactrianRootHeightScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=2.0))
tune_operator!(op::BactrianTreeScaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.005, hi=1.5))
tune_operator!(op::UCLNStdevRescaleOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.30, lo=0.01, hi=2.0))
tune_operator!(op::UCLNHyperparameterBlockOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=2.0))
tune_operator!(op::UCLNRateSwapOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=2.0))
tune_operator!(op::UCLNNonCenteredHMCOperator, ar::Float64) = (op.step_size = _adapt_scale(op.step_size, ar; target=0.65, lo=0.005, hi=1.5))
tune_operator!(op::CoordinatedSubtreeRateOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=2.0))
tune_operator!(op::HeteroCoordinatedCrownRateOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.01, hi=2.0))
tune_operator!(op::UCLNJointHeightRateHMCOperator, ar::Float64) = (op.step_size = _adapt_scale(op.step_size, ar; target=0.65, lo=0.002, hi=1.5))
function tune_operator!(op::SkygridBlockOperator, ar::Float64)
    if op.ncp_proposed >= 10
        ncp_ar = op.ncp_accepted / op.ncp_proposed
        op.delta = _adapt_scale(op.delta, ncp_ar; target=0.35, lo=0.02, hi=2.5)
        op.ncp_proposed = 0
        op.ncp_accepted = 0
    elseif op.tau_name !== nothing
        op.delta = _adapt_scale(op.delta, ar; target=0.55, lo=0.02, hi=2.5)
    end
end
tune_operator!(op::BactrianUpDownOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.005, hi=1.5))
tune_operator!(op::HeightCutoffUpDownOperator, ar::Float64) = (op.delta = _adapt_scale(op.delta, ar; target=0.35, lo=0.005, hi=1.5))
tune_operator!(op::BactrianSubtreeSlideOperator, ar::Float64) = (op.sigma = _adapt_scale(op.sigma, ar; target=0.25, lo=1e-4, hi=50.0))
tune_operator!(op::CoordinatedHeightRateOperator, ar::Float64) = (op.sigma = _adapt_scale(op.sigma, ar; target=0.35, lo=0.02, hi=6.0))
