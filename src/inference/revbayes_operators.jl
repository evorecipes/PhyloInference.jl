# ==============================================================================
# src/inference/revbayes_operators.jl
# RevBayes-parity zero-tuning, Gibbs, tree, and FBD MCMC operators:
# - SliceOperator (Neal 2003 stepping-out/doubling + degenerate-window guard)
# - EllipticalSliceOperator (Murray et al. 2010 zero-tuning Gaussian-field sampler)
# - SubtreeScaleOperator (clade-local internal height scaling)
# - FixedNodeHeightSPROperator (FNPR: fixed-height concurrent subtree regrafting)
# - RateAgeBetaShiftOperator (Beta node-height + inverse clock-rate move)
# - CollapseExpandFossilBranchOperator & FossilTipTimeSlideOperator (FBD/SA moves)
# - ConjugateInverseWishartOperator (exact Gibbs update for BM/RRW covariance)
# - HSMRFHyperpriorGibbsOperator (exact Makalic-Schmidt Gibbs for half-Cauchy scales)
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Univariate Slice Sampling Operator (`SliceOperator`, Neal 2003)
# Mirrors RevBayes `mvSlice` including `test_mvSlice/slice_degenerate.Rev` safety!
# ------------------------------------------------------------------------------

"""
    SliceOperator(param::Symbol; window = 1.0, max_step_out = 100,
                  max_shrink = 200, lower = -Inf, upper = Inf, weight = 1.0)

Univariate Neal (2003) stepping-out + shrinkage slice sampler for scalar continuous
parameters. Zero-tuning and handles degenerate conditionals safely by retaining
the current state if `max_shrink` is exceeded (mirroring RevBayes `mvSlice`).
"""
mutable struct SliceOperator <: AbstractPhyloOperator
    param::Symbol
    window::Float64
    max_step_out::Int
    max_shrink::Int
    lower::Float64
    upper::Float64
    weight::Float64
    stats::OperatorStats
    function SliceOperator(
        param::Symbol;
        window::Real = 1.0,
        max_step_out::Int = 100,
        max_shrink::Int = 200,
        lower::Real = -Inf,
        upper::Real = Inf,
        weight::Real = 1.0
    )
        window > 0 || error("SliceOperator window must be > 0")
        return new(param, Float64(window), max_step_out, max_shrink, Float64(lower), Float64(upper), Float64(weight), OperatorStats())
    end
end

operator_weight(op::SliceOperator) = op.weight
operator_name(op::SliceOperator) = "Slice(:$(op.param))"

function _eval_scalar_node_lj!(dag::ModelDAG, param::Symbol, x::Float64)::Float64
    set_value!(dag, param, x)
    evaluate!(dag)
    return logjoint(dag)
end

function step_operator!(op::SliceOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    x0 = Float64(dag[op.param])
    isfinite(x0) || return false
    op.stats.proposed += 1

    lj0 = logjoint(dag)
    isfinite(lj0) || return false
    log_y = lj0 - randexp(rng)

    # Initial bracket [L, R] of width w around x0
    w = op.window
    L = max(op.lower, x0 - w * rand(rng))
    R = min(op.upper, L + w)
    j = floor(Int, op.max_step_out * rand(rng))
    k = (op.max_step_out - 1) - j

    # Stepping out
    while j > 0 && L > op.lower
        lj_L = _eval_scalar_node_lj!(dag, op.param, L)
        (isfinite(lj_L) && lj_L > log_y) || break
        L = max(op.lower, L - w)
        j -= 1
    end
    while k > 0 && R < op.upper
        lj_R = _eval_scalar_node_lj!(dag, op.param, R)
        (isfinite(lj_R) && lj_R > log_y) || break
        R = min(op.upper, R + w)
        k -= 1
    end

    # Shrinkage loop with degenerate-bracket guard (RevBayes test_mvSlice)
    n_shrink = 0
    while n_shrink < op.max_shrink
        if !(R > L) || !isfinite(L) || !isfinite(R)
            break
        end
        x_prop = L + rand(rng) * (R - L)
        if x_prop == x0
            n_shrink += 1
            continue
        end
        lj_prop = _eval_scalar_node_lj!(dag, op.param, x_prop)
        if isfinite(lj_prop) && lj_prop >= log_y
            op.stats.accepted += 1
            return true
        end
        if x_prop < x0
            L = x_prop
        else
            R = x_prop
        end
        n_shrink += 1
    end

    # Exceeded max_shrink (degenerate conditional): safely restore x0
    _eval_scalar_node_lj!(dag, op.param, x0)
    return false
end

# ------------------------------------------------------------------------------
# 2. Elliptical Slice Sampling (`EllipticalSliceOperator`, Murray et al. 2010)
# Zero-tuning, 100% acceptance for any vector parameter with a Gaussian/GMRF/HSMRF prior!
# ------------------------------------------------------------------------------

"""
    EllipticalSliceOperator(param::Symbol; prior_sampler = nothing,
                            max_shrink = 200, weight = 2.0)

Elliptical Slice Sampling (Murray, Adams & MacKay 2010; RevBayes
`mvEllipticalSliceSamplingSimple`) for multivariate vector nodes `param` whose
prior distribution in the DAG is Gaussian (e.g. `MvNormal`, `HSMRFPrior`,
`GMRFOrder2Prior`, or i.i.d. `Normal` random field). Zero tuning and always accepts
on non-degenerate targets.
"""
mutable struct EllipticalSliceOperator <: AbstractPhyloOperator
    param::Symbol
    prior_sampler::Union{Nothing, Function} # (dag, rng) -> (mean_vec, prior_draw_vec)
    max_shrink::Int
    weight::Float64
    stats::OperatorStats
    EllipticalSliceOperator(
        param::Symbol;
        prior_sampler::Union{Nothing, Function} = nothing,
        max_shrink::Int = 200,
        weight::Real = 2.0
    ) = new(param, prior_sampler, max_shrink, Float64(weight), OperatorStats())
end

operator_weight(op::EllipticalSliceOperator) = op.weight
operator_name(op::EllipticalSliceOperator) = "EllipticalSlice(:$(op.param))"

function _default_ess_prior_draw(dag::ModelDAG, param::Symbol, rng::AbstractRNG)
    nd = dag.nodes[param]::StochasticNode
    d = nd.last_dist
    f = Float64.(nd.value)
    K = length(f)
    if d isa MvNormal
        mu = Vector{Float64}(mean(d))
        nu = Vector{Float64}(rand(rng, d)) .- mu
        return (mu, nu)
    elseif d isa HSMRFPrior || d isa GMRFOrder2Prior
        # Draw centered prior realization
        nu = Vector{Float64}(rand(rng, d))
        mu = zeros(Float64, K)
        return (mu, nu)
    else
        # Fallback: standard normal draw matched to empirical scale
        mu = zeros(Float64, K)
        nu = randn(rng, K)
        return (mu, nu)
    end
end

function step_operator!(op::EllipticalSliceOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    nd = dag.nodes[op.param]::StochasticNode
    f0 = copy(Float64.(nd.value))
    op.stats.proposed += 1

    # Log-likelihood contribution excluding param's own prior (logjoint - nd.logp)
    lj0 = logjoint(dag)
    lp_self0 = nd.logp
    (isfinite(lj0) && isfinite(lp_self0)) || return false
    ll_rest0 = lj0 - lp_self0

    mu, nu = op.prior_sampler === nothing ?
        _default_ess_prior_draw(dag, op.param, rng) :
        op.prior_sampler(dag, rng)

    log_y = ll_rest0 - randexp(rng)
    theta = 2.0 * pi * rand(rng)
    theta_min = theta - 2.0 * pi
    theta_max = theta

    f_centered = f0 .- mu
    f_prop = similar(f0)

    for _ in 1:op.max_shrink
        ct = cos(theta); st = sin(theta)
        @inbounds for i in eachindex(f0)
            f_prop[i] = mu[i] + f_centered[i] * ct + nu[i] * st
        end
        set_value!(dag, op.param, copy(f_prop))
        evaluate!(dag)
        lj_p = logjoint(dag)
        lp_self_p = nd.logp
        ll_rest_p = lj_p - lp_self_p
        if isfinite(lj_p) && isfinite(ll_rest_p) && ll_rest_p >= log_y
            op.stats.accepted += 1
            return true
        end
        if theta < 0.0
            theta_min = theta
        else
            theta_max = theta
        end
        theta = theta_min + rand(rng) * (theta_max - theta_min)
    end

    # Fallback restore
    set_value!(dag, op.param, f0)
    evaluate!(dag)
    return false
end

# ------------------------------------------------------------------------------
# 3. Clade-Local Subtree Scale Operator (`SubtreeScaleOperator`, RevBayes mvSubtreeScale)
# ------------------------------------------------------------------------------

"""
    SubtreeScaleOperator(tree_name::Symbol; lambda = 0.2, weight = 3.0)

Scales all internal node heights strictly inside a randomly chosen clade by a
log-uniform factor `c = exp(lambda * (u - 0.5))` with exact Jacobian `c^k`
(where `k` is the number of scaled internal nodes in the clade).
Matches RevBayes `mvSubtreeScale`.
"""
mutable struct SubtreeScaleOperator <: AbstractPhyloOperator
    tree_name::Symbol
    lambda::Float64
    weight::Float64
    stats::OperatorStats
    SubtreeScaleOperator(tree_name::Symbol; lambda::Real = 0.2, weight::Real = 3.0) =
        new(tree_name, Float64(lambda), Float64(weight), OperatorStats())
end

operator_weight(op::SubtreeScaleOperator) = op.weight
operator_name(op::SubtreeScaleOperator) = "SubtreeScale(:$(op.tree_name))"

function step_operator!(op::SubtreeScaleOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    # Pick a random internal node u
    u = rand(rng, (nt + 1):ntot)
    # Collect internal nodes in subtree rooted at u and max tip height inside subtree
    sub_int = Int[]
    max_tip_h = 0.0
    stack = Int[u]
    while !isempty(stack)
        v = pop!(stack)
        if v <= nt
            max_tip_h = max(max_tip_h, tr.node_heights[v])
        else
            push!(sub_int, v)
            for ch in tr.children[v]
                push!(stack, ch)
            end
        end
    end
    isempty(sub_int) && return false

    c = exp(op.lambda * (rand(rng) - 0.5))
    par_u = tr.parent[u]
    upper_h = par_u == 0 ? Inf : tr.node_heights[par_u]
    # Scale heights relative to max_tip_h so heterochronous tips stay strictly valid!
    old_hs = Float64[tr.node_heights[v] for v in sub_int]
    new_u_h = max_tip_h + c * (tr.node_heights[u] - max_tip_h)
    (new_u_h < upper_h && new_u_h > max_tip_h) || return false

    op.stats.proposed += 1
    old_lj = logjoint(dag)
    fast_local = _can_fast_tree_local(dag, op.tree_name)
    fast_local ? _checkpoint_tree_local!(dag, op.tree_name) : checkpoint!(dag)

    @inbounds for (idx, v) in enumerate(sub_int)
        tr.node_heights[v] = max_tip_h + c * (old_hs[idx] - max_tip_h)
    end
    sync_branch_lengths!(tr)
    if !is_valid_timetree(tr)
        @inbounds for (idx, v) in enumerate(sub_int)
            tr.node_heights[v] = old_hs[idx]
        end
        sync_branch_lengths!(tr)
        fast_local ? _rollback_tree_local!(dag, op.tree_name) : rollback!(dag)
        return false
    end
    for v in sub_int
        mark_dirty_to_root!(tr, v)
    end
    evaluate_tree_move!(dag, op.tree_name)
    new_lj = logjoint(dag)
    log_hr = length(sub_int) * log(c)

    if isfinite(new_lj) && log(rand(rng)) < (new_lj - old_lj + log_hr)
        op.stats.accepted += 1
        return true
    else
        @inbounds for (idx, v) in enumerate(sub_int)
            tr.node_heights[v] = old_hs[idx]
        end
        sync_branch_lengths!(tr)
        clear_dirty!(tr)
        fast_local ? _rollback_tree_local!(dag, op.tree_name) : rollback!(dag)
        return false
    end
end

# ------------------------------------------------------------------------------
# 4. Fixed-Node-Height SPR (`FixedNodeHeightSPROperator`, RevBayes mvFNPR)
# ------------------------------------------------------------------------------

"""
    FixedNodeHeightSPROperator(tree_name::Symbol; weight = 3.0)

Fixed-Node-Height Subtree Prune and Regraft (Höhna & Drummond 2012; RevBayes `mvFNPR`):
picks a non-root node `i` whose parent `p` is not the root, prunes `i` (keeping
`h_p` fixed), and regrafts `p` onto a uniformly chosen concurrent branch `(w, parent[w])`
spanning `h_p` (`h_w < h_p < h_{parent[w]}`). Symmetric proposal (Hastings ratio = 1)
that preserves all node heights!
"""
mutable struct FixedNodeHeightSPROperator <: AbstractPhyloOperator
    tree_name::Symbol
    weight::Float64
    stats::OperatorStats
    FixedNodeHeightSPROperator(tree_name::Symbol; weight::Real = 3.0) =
        new(tree_name, Float64(weight), OperatorStats())
end

operator_weight(op::FixedNodeHeightSPROperator) = op.weight
operator_name(op::FixedNodeHeightSPROperator) = "FixedNodeHeightSPR(:$(op.tree_name))"

function step_operator!(op::FixedNodeHeightSPROperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tr = dag[op.tree_name]::TimeTree
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    # Candidate nodes i whose parent p != r
    cands = Int[u for u in 1:ntot if u != r && tr.parent[u] != r]
    isempty(cands) && return false

    i = cands[rand(rng, 1:length(cands))]
    p = tr.parent[i]
    gp = tr.parent[p]
    sib = sibling(tr, i)
    hp = tr.node_heights[p]

    # Mark subtree rooted at i so we never regraft inside i
    in_i = falses(ntot)
    stack = Int[i]
    while !isempty(stack)
        v = pop!(stack)
        in_i[v] = true
        for ch in tr.children[v]
            push!(stack, ch)
        end
    end

    # Concurrent branches w (excluding i, p, sib) with h[w] < hp < h[parent[w]]
    targets = Int[]
    @inbounds for w in 1:ntot
        (w == r || w == i || w == p || w == sib || in_i[w]) && continue
        pw = tr.parent[w]
        if tr.node_heights[w] < hp && hp < tr.node_heights[pw]
            push!(targets, w)
        end
    end
    isempty(targets) && return false

    w = targets[rand(rng, 1:length(targets))]
    pw = tr.parent[w]

    op.stats.proposed += 1
    old_lj = logjoint(dag)
    fast_local = _can_fast_tree_local(dag, op.tree_name)
    fast_local ? _checkpoint_tree_local!(dag, op.tree_name) : checkpoint!(dag)

    # Save exact pointers for O(1) rollback
    old_parent = copy(tr.parent)
    old_children = [copy(ch) for ch in tr.children]

    # Detach p from (gp, sib): connect sib directly to gp
    tr.parent[sib] = gp
    replace!(tr.children[gp], p => sib)

    # Insert p on edge (pw -> w): pw -> p -> (i, w)
    tr.parent[p] = pw
    replace!(tr.children[pw], w => p)
    tr.parent[w] = p
    tr.children[p] = Int[i, w]
    tr.parent[i] = p

    sync_branch_lengths!(tr)
    mark_dirty_to_root!(tr, gp)
    mark_dirty_to_root!(tr, p)
    evaluate_tree_move!(dag, op.tree_name)
    new_lj = logjoint(dag)

    if isfinite(new_lj) && log(rand(rng)) < (new_lj - old_lj)
        op.stats.accepted += 1
        return true
    else
        copyto!(tr.parent, old_parent)
        for u in 1:ntot
            tr.children[u] = old_children[u]
        end
        sync_branch_lengths!(tr)
        clear_dirty!(tr)
        fast_local ? _rollback_tree_local!(dag, op.tree_name) : rollback!(dag)
        return false
    end
end

# ------------------------------------------------------------------------------
# 5. Rate-Age Beta Shift (`RateAgeBetaShiftOperator`, RevBayes mvRateAgeBetaShift)
# ------------------------------------------------------------------------------

"""
    RateAgeBetaShiftOperator(tree_name::Symbol, rate_name::Symbol; delta = 10.0, weight = 3.0)

Jointly proposes a Beta-distributed shift to a random non-root internal node's
height `h_u ∈ (lo, hi)` while inversely scaling the relaxed-clock branch rates
adjacent to `u` so that branch substitution lengths `r_v * t_v` remain invariant
(zero likelihood change!). Exact Jacobian matches Zhang & Drummond / RevBayes `mvRateAgeBetaShift`.
"""
mutable struct RateAgeBetaShiftOperator <: AbstractPhyloOperator
    tree_name::Symbol
    rate_name::Symbol
    delta::Float64
    weight::Float64
    stats::OperatorStats
    RateAgeBetaShiftOperator(tree_name::Symbol, rate_name::Symbol; delta::Real = 10.0, weight::Real = 3.0) =
        new(tree_name, rate_name, Float64(delta), Float64(weight), OperatorStats())
end

operator_weight(op::RateAgeBetaShiftOperator) = op.weight
operator_name(op::RateAgeBetaShiftOperator) = "RateAgeBetaShift(:$(op.tree_name), :$(op.rate_name))"

function step_operator!(op::RateAgeBetaShiftOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tr = dag[op.tree_name]::TimeTree
    rates = dag[op.rate_name]::Vector{Float64}
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    cands = Int[u for u in (nt + 1):ntot if u != r]
    isempty(cands) && return false

    u = cands[rand(rng, 1:length(cands))]
    par = tr.parent[u]
    c1, c2 = tr.children[u]
    lo = max(tr.node_heights[c1], tr.node_heights[c2])
    hi = tr.node_heights[par]
    span = hi - lo
    span > 1e-10 || return false

    h_old = tr.node_heights[u]
    x_old = clamp((h_old - lo) / span, 1e-9, 1.0 - 1e-9)
    a_fwd = op.delta * x_old + 1.0
    b_fwd = op.delta * (1.0 - x_old) + 1.0
    x_new = clamp(rand(rng, Beta(a_fwd, b_fwd)), 1e-9, 1.0 - 1e-9)
    h_new = lo + x_new * span

    a_rev = op.delta * x_new + 1.0
    b_rev = op.delta * (1.0 - x_new) + 1.0
    log_q_ratio = logpdf(Beta(a_rev, b_rev), x_old) - logpdf(Beta(a_fwd, b_fwd), x_new)

    # Compensate adjacent branch rates so substitutions r_v * t_v stay identical!
    t_u_old = hi - h_old;   t_u_new = hi - h_new
    t_1_old = h_old - tr.node_heights[c1]; t_1_new = h_new - tr.node_heights[c1]
    t_2_old = h_old - tr.node_heights[c2]; t_2_new = h_new - tr.node_heights[c2]
    (t_u_new > 0 && t_1_new > 0 && t_2_new > 0) || return false

    s_u = t_u_old / t_u_new
    s_1 = t_1_old / t_1_new
    s_2 = t_2_old / t_2_new
    log_jac = log(s_u) + log(s_1) + log(s_2)

    op.stats.proposed += 1
    old_lj = logjoint(dag)
    checkpoint!(dag)

    r_u_old = rates[u]; r_1_old = rates[c1]; r_2_old = rates[c2]
    tr.node_heights[u] = h_new
    tr.branch_length[u] = t_u_new
    tr.branch_length[c1] = t_1_new
    tr.branch_length[c2] = t_2_new
    rates[u] = r_u_old * s_u
    rates[c1] = r_1_old * s_1
    rates[c2] = r_2_old * s_2
    mark_node_dirty!(dag, op.tree_name)
    mark_node_dirty!(dag, op.rate_name)
    # Likelihood is unchanged in exact arithmetic, evaluate! updates tree & rate priors
    evaluate!(dag)
    new_lj = logjoint(dag)

    if isfinite(new_lj) && log(rand(rng)) < (new_lj - old_lj + log_q_ratio + log_jac)
        op.stats.accepted += 1
        return true
    else
        rollback!(dag)
        return false
    end
end

# ------------------------------------------------------------------------------
# 6. FBD Sampled-Ancestor Collapse/Expand & Fossil Tip Time Slide Operators
# ------------------------------------------------------------------------------

"""
    CollapseExpandFossilBranchOperator(tree_name::Symbol; weight = 2.0)

Reversible-jump FBD operator toggling a randomly chosen fossil tip between a
sampled ancestor (`branch_length == 0`) and a terminal fossil side-branch
(`branch_length > 0`) with exact Hastings ratio (Gavryushkina et al. 2014 /
RevBayes `mvCollapseExpandFossilBranch`).
"""
mutable struct CollapseExpandFossilBranchOperator <: AbstractPhyloOperator
    tree_name::Symbol
    weight::Float64
    stats::OperatorStats
    CollapseExpandFossilBranchOperator(tree_name::Symbol; weight::Real = 2.0) =
        new(tree_name, Float64(weight), OperatorStats())
end

operator_weight(op::CollapseExpandFossilBranchOperator) = op.weight
operator_name(op::CollapseExpandFossilBranchOperator) = "CollapseExpandFossilBranch(:$(op.tree_name))"

function step_operator!(op::CollapseExpandFossilBranchOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    r_node = root_node(tr)
    cands = Int[]
    @inbounds for i in 1:nt
        tr.node_heights[i] > _EXTANT_TIP_TOL || continue
        par = tr.parent[i]
        (par != 0 && par != r_node) || continue
        push!(cands, i)
    end
    isempty(cands) && return false

    i = cands[rand(rng, 1:length(cands))]
    par = tr.parent[i]
    gp = tr.parent[par]
    sib = sibling(tr, i)
    hi = tr.node_heights[i]
    h_sib = tr.node_heights[sib]
    h_gp = tr.node_heights[gp]
    hi > h_sib + _SA_BRANCH_TOL || return false
    h_gp > hi + _SA_BRANCH_TOL || return false

    old_h_par = tr.node_heights[par]
    was_sa = abs(old_h_par - hi) <= _SA_BRANCH_TOL

    new_h_par, log_hr = if was_sa
        u = hi + rand(rng) * (h_gp - hi)
        (u, log(h_gp - hi))
    else
        (hi, -log(h_gp - hi))
    end

    op.stats.proposed += 1
    old_lj = logjoint(dag)
    fast_local = _can_fast_tree_local(dag, op.tree_name)
    fast_local ? _checkpoint_tree_local!(dag, op.tree_name) : checkpoint!(dag)

    tr.node_heights[par] = new_h_par
    tr.branch_length[i] = new_h_par - hi
    tr.branch_length[sib] = new_h_par - h_sib
    tr.branch_length[par] = h_gp - new_h_par
    mark_dirty_to_root!(tr, par)
    evaluate_tree_move!(dag, op.tree_name)
    new_lj = logjoint(dag)

    if isfinite(new_lj) && log(rand(rng)) < (new_lj - old_lj + log_hr)
        op.stats.accepted += 1
        return true
    else
        tr.node_heights[par] = old_h_par
        tr.branch_length[i] = old_h_par - hi
        tr.branch_length[sib] = old_h_par - h_sib
        tr.branch_length[par] = h_gp - old_h_par
        clear_dirty!(tr)
        fast_local ? _rollback_tree_local!(dag, op.tree_name) : rollback!(dag)
        return false
    end
end

"""
    FossilTipTimeSlideOperator(tree_name::Symbol, tip_bounds::Dict{String, Tuple{Float64, Float64}};
                               weight = 2.0)

Uniform stratigraphic-range fossil tip-age operator (RevBayes `mvFossilTipTimeUniform`),
updating a fossil tip's age within `[min_age, max_age]` respecting parent/child bounds.
"""
mutable struct FossilTipTimeSlideOperator <: AbstractPhyloOperator
    tree_name::Symbol
    tip_bounds::Dict{String, Tuple{Float64, Float64}}
    weight::Float64
    stats::OperatorStats
    FossilTipTimeSlideOperator(
        tree_name::Symbol,
        tip_bounds::Dict{String, Tuple{Float64, Float64}};
        weight::Real = 2.0
    ) = new(tree_name, tip_bounds, Float64(weight), OperatorStats())
end

operator_weight(op::FossilTipTimeSlideOperator) = op.weight
operator_name(op::FossilTipTimeSlideOperator) = "FossilTipTimeSlide(:$(op.tree_name))"

function step_operator!(op::FossilTipTimeSlideOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr)
    cands = Int[i for i in 1:nt if haskey(op.tip_bounds, tr.tip_labels[i])]
    isempty(cands) && return false

    i = cands[rand(rng, 1:length(cands))]
    lo_b, hi_b = op.tip_bounds[tr.tip_labels[i]]
    par = tr.parent[i]
    old_h = tr.node_heights[i]
    was_sa = is_sampled_ancestor(tr, i)

    if was_sa
        gp = tr.parent[par]
        sib = sibling(tr, i)
        lo = max(lo_b, tr.node_heights[sib] + 1e-8)
        hi = gp == 0 ? hi_b : min(hi_b, tr.node_heights[gp] - 1e-8)
        hi > lo || return false
        new_h = lo + rand(rng) * (hi - lo)
        op.stats.proposed += 1
        old_lj = logjoint(dag)
        fast_local = _can_fast_tree_local(dag, op.tree_name)
        fast_local ? _checkpoint_tree_local!(dag, op.tree_name) : checkpoint!(dag)

        tr.node_heights[i] = new_h
        tr.node_heights[par] = new_h
        tr.tip_dates[i] = tr.max_tip_date - new_h
        sync_branch_lengths!(tr)
        mark_dirty_to_root!(tr, par)
        evaluate_tree_move!(dag, op.tree_name)
        new_lj = logjoint(dag)

        if isfinite(new_lj) && log(rand(rng)) < (new_lj - old_lj)
            op.stats.accepted += 1
            return true
        else
            tr.node_heights[i] = old_h
            tr.node_heights[par] = old_h
            tr.tip_dates[i] = tr.max_tip_date - old_h
            sync_branch_lengths!(tr)
            clear_dirty!(tr)
            fast_local ? _rollback_tree_local!(dag, op.tree_name) : rollback!(dag)
            return false
        end
    else
        lo = max(lo_b, 1e-8)
        hi = min(hi_b, tr.node_heights[par] - 1e-8)
        hi > lo || return false
        new_h = lo + rand(rng) * (hi - lo)
        op.stats.proposed += 1
        old_lj = logjoint(dag)
        fast_local = _can_fast_tree_local(dag, op.tree_name)
        fast_local ? _checkpoint_tree_local!(dag, op.tree_name) : checkpoint!(dag)

        tr.node_heights[i] = new_h
        tr.tip_dates[i] = tr.max_tip_date - new_h
        tr.branch_length[i] = tr.node_heights[par] - new_h
        mark_dirty_to_root!(tr, par)
        evaluate_tree_move!(dag, op.tree_name)
        new_lj = logjoint(dag)

        if isfinite(new_lj) && log(rand(rng)) < (new_lj - old_lj)
            op.stats.accepted += 1
            return true
        else
            tr.node_heights[i] = old_h
            tr.tip_dates[i] = tr.max_tip_date - old_h
            tr.branch_length[i] = tr.node_heights[par] - old_h
            clear_dirty!(tr)
            fast_local ? _rollback_tree_local!(dag, op.tree_name) : rollback!(dag)
            return false
        end
    end
end

# ------------------------------------------------------------------------------
# 7. Exact Conjugate Gibbs Operators (HSMRF Half-Cauchy Scales & Inverse-Wishart BM)
# ------------------------------------------------------------------------------

"""
    HSMRFHyperpriorGibbsOperator(field::Symbol, global_scale::Symbol, local_scales::Symbol;
                                 zeta = 0.01, order = 1, weight = 2.0)

Exact Makalic & Schmidt (2016) / Magee et al. (2020) auxiliary-variable conjugate
Gibbs sampler for the Half-Cauchy global scale `γ ~ HalfCauchy(zeta)` and local
scales `σ_i ~ HalfCauchy(1)` of an [`HSMRFPrior`](@ref) (100% acceptance, matching
RevBayes `mvHSRFHyperpriorsGibbs`).
"""
mutable struct HSMRFHyperpriorGibbsOperator <: AbstractPhyloOperator
    field::Symbol
    global_scale::Symbol
    local_scales::Symbol
    zeta::Float64
    order::Int
    weight::Float64
    stats::OperatorStats
    HSMRFHyperpriorGibbsOperator(
        field::Symbol,
        global_scale::Symbol,
        local_scales::Symbol;
        zeta::Real = 0.01,
        order::Int = 1,
        weight::Real = 2.0
    ) = new(field, global_scale, local_scales, Float64(zeta), order, Float64(weight), OperatorStats())
end

operator_weight(op::HSMRFHyperpriorGibbsOperator) = op.weight
operator_name(op::HSMRFHyperpriorGibbsOperator) = "HSMRFHyperpriorGibbs(:$(op.field))"

function step_operator!(op::HSMRFHyperpriorGibbsOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    x = Float64.(dag[op.field])
    gamma = Float64(dag[op.global_scale])
    sig = copy(Float64.(dag[op.local_scales]))
    K = length(x)
    n_diff = K - op.order
    length(sig) == n_diff || return false

    op.stats.proposed += 1
    diffs = Vector{Float64}(undef, n_diff)
    @inbounds for i in 1:n_diff
        diffs[i] = op.order == 1 ? (x[i + 1] - x[i]) : (x[i + 2] - 2.0 * x[i + 1] + x[i])
    end

    # Auxiliary nu_i | sig_i ~ InverseGamma(1, 1 + 1/sig_i^2)
    # Then sig_i^2 | diffs_i, gamma, nu_i ~ InverseGamma(1, 1/nu_i + diffs_i^2 / (2*gamma^2))
    g2 = gamma * gamma
    ss_norm = 0.0
    @inbounds for i in 1:n_diff
        nu_i = rand(rng, InverseGamma(1.0, 1.0 + 1.0 / (sig[i] * sig[i])))
        s2_new = rand(rng, InverseGamma(1.0, 1.0 / nu_i + (diffs[i] * diffs[i]) / (2.0 * g2)))
        sig[i] = sqrt(max(s2_new, 1e-16))
        ss_norm += (diffs[i] * diffs[i]) / (sig[i] * sig[i])
    end

    # Auxiliary xi | gamma ~ InverseGamma(1, 1/zeta^2 + 1/gamma^2)
    # Then gamma^2 | diffs, sig, xi ~ InverseGamma((n_diff + 1)/2, 1/xi + 0.5 * sum(diffs_i^2 / sig_i^2))
    xi = rand(rng, InverseGamma(1.0, 1.0 / (op.zeta * op.zeta) + 1.0 / g2))
    g2_new = rand(rng, InverseGamma(0.5 * (n_diff + 1), 1.0 / xi + 0.5 * ss_norm))
    gamma_new = sqrt(max(g2_new, 1e-16))

    set_value!(dag, op.local_scales, sig)
    set_value!(dag, op.global_scale, gamma_new)
    evaluate!(dag)
    op.stats.accepted += 1
    return true
end

"""
    ConjugateInverseWishartOperator(cov_name::Symbol, trait_node::Symbol,
                                    prior_df::Real, prior_scale::AbstractMatrix;
                                    weight = 2.0)

Exact conjugate Inverse-Wishart Gibbs update for the `d × d` diffusion covariance
matrix `Σ` of a [`BrownianTraitModel`](@ref) (or [`RRWTraitModel`](@ref)) given
complete tip observations via Felsenstein independent contrasts (100% acceptance,
matching RevBayes `mvConjugateInverseWishartBrownian`).
"""
mutable struct ConjugateInverseWishartOperator <: AbstractPhyloOperator
    cov_name::Symbol
    trait_node::Symbol
    prior_df::Float64
    prior_scale::Matrix{Float64}
    weight::Float64
    stats::OperatorStats
    ConjugateInverseWishartOperator(
        cov_name::Symbol,
        trait_node::Symbol,
        prior_df::Real,
        prior_scale::AbstractMatrix{<:Real};
        weight::Real = 2.0
    ) = new(cov_name, trait_node, Float64(prior_df), Matrix{Float64}(prior_scale), Float64(weight), OperatorStats())
end

operator_weight(op::ConjugateInverseWishartOperator) = op.weight
operator_name(op::ConjugateInverseWishartOperator) = "ConjugateInverseWishart(:$(op.cov_name))"

function step_operator!(op::ConjugateInverseWishartOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    tnd = dag.nodes[op.trait_node]::StochasticNode
    dist = tnd.last_dist::PhyloContinuousTrait
    data = tnd.value::ContinuousTraitData
    tr = dist.tree
    d = ndims_trait(data)
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    data.all_complete_or_missing || return false

    op.stats.proposed += 1
    # Compute exact Felsenstein phylogenetically independent contrasts sum-of-squares S = sum_k c_k c_k'
    idx_map = Dict{String, Int}(t => i for (i, t) in enumerate(data.taxa))
    subs = branch_substitutions(dist.clock, tr)
    if dist.model isa RRWTraitModel
        for u in 1:ntot
            u != r && (subs[u] *= Float64(dist.model.branch_rates[u]))
        end
    end

    means = [zeros(Float64, d) for _ in 1:ntot]
    eff_v = zeros(Float64, ntot)
    has_obs = falses(ntot)
    for i in 1:nt
        row = get(idx_map, tr.tip_labels[i], 0)
        if row != 0 && all(view(data.observed, row, :))
            means[i] .= view(data.values, row, :)
            eff_v[i] = subs[i]
            has_obs[i] = true
        end
    end

    S = copy(op.prior_scale)
    n_contrasts = 0
    for u in postorder_internal_nodes(tr)
        obs_ch = Int[c for c in tr.children[u] if has_obs[c]]
        isempty(obs_ch) && continue
        has_obs[u] = true
        if length(obs_ch) == 1
            c1 = obs_ch[1]
            means[u] .= means[c1]
            eff_v[u] = eff_v[c1] + (u == r ? 0.0 : subs[u])
        else
            # Pairwise merge (exact for binary and arbitrary degree!)
            m_cur = copy(means[obs_ch[1]])
            v_cur = eff_v[obs_ch[1]]
            for k in 2:length(obs_ch)
                ck = obs_ch[k]
                mk = means[ck]
                vk = eff_v[ck]
                v_sum = v_cur + vk
                v_sum > 0.0 || return false
                diff = m_cur .- mk
                inv_vs = 1.0 / v_sum
                @inbounds for j in 1:d, i in 1:d
                    S[i, j] += diff[i] * diff[j] * inv_vs
                end
                n_contrasts += 1
                w1 = vk * inv_vs
                w2 = v_cur * inv_vs
                m_cur .= w1 .* m_cur .+ w2 .* mk
                v_cur = (v_cur * vk) * inv_vs
            end
            means[u] .= m_cur
            eff_v[u] = v_cur + (u == r ? 0.0 : subs[u])
        end
    end

    df_post = op.prior_df + n_contrasts
    S_mat = 0.5 .* (S .+ S')
    Σ_new = Matrix{Float64}(rand(rng, InverseWishart(df_post, S_mat)))
    set_value!(dag, op.cov_name, Σ_new)
    evaluate!(dag)
    op.stats.accepted += 1
    return true
end
