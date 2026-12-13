# ==============================================================================
# src/inference/avmvn_operator.jl
# Adaptive Variance Multivariate Normal (`AVMVNOperator`, Baele et al. 2017;
# Roberts & Rosenthal 2009) over correlated continuous parameters + optional
# joint `TimeTree` internal-height scaling.
#
# During burn-in (`adapt == true`), learns the empirical posterior covariance
# in unconstrained transformed coordinates (log for positive parameters, logit
# for bounded intervals, identity for ℝ, multiplicative log-scale for `TimeTree`)
# via online Welford updates and Cholesky factorization. At the end of burn-in,
# `_mcmc_advance!` freezes `adapt = false` so production MCMC satisfies 100%
# exact detailed balance with a strictly symmetric Gaussian proposal kernel.
# ==============================================================================

const _AVMVN_LOG = Int8(1)
const _AVMVN_LOGIT = Int8(2)
const _AVMVN_ID = Int8(3)

"""
    AVMVNOperator(param_names, transforms, lowers, uppers;
                  tree_name = nothing, weight = 12.0,
                  init_scale = 1.0, init_std = 0.08, beta_mix = 0.05,
                  warmup_n = 0, update_every = 10, adapt = true)

    AVMVNOperator(dag::ModelDAG; include_tree::Bool = true,
                  param_names = nothing, weight::Float64 = 12.0, ...)

Adaptive Variance Multivariate Normal (AVMVN) block proposal operator over scalar
continuous parameters and an optional joint `TimeTree` multiplicative scale
coordinate. Automatically adapts its Cholesky proposal covariance during burn-in
and freezes it before production sampling to preserve exact detailed balance.
"""
mutable struct AVMVNOperator <: AbstractPhyloOperator
    param_names::Vector{Symbol}
    transforms::Vector{Int8}
    lowers::Vector{Float64}
    uppers::Vector{Float64}
    tree_name::Union{Nothing, Symbol}
    dim::Int
    weight::Float64
    scale::Float64
    beta_mix::Float64
    warmup_n::Int
    update_every::Int
    adapt::Bool
    n_obs::Int
    mu::Vector{Float64}
    M2::Matrix{Float64}
    L::Matrix{Float64}
    # Scratch buffers (zero allocation per step)
    z_curr::Vector{Float64}
    z_prop::Vector{Float64}
    dz::Vector{Float64}
    eps_buf::Vector{Float64}
    cov_buf::Matrix{Float64}
    stats::OperatorStats
end

function AVMVNOperator(
    param_names::Vector{Symbol},
    transforms::Vector{Int8},
    lowers::Vector{Float64},
    uppers::Vector{Float64};
    tree_name::Union{Nothing, Symbol} = nothing,
    weight::Float64 = 12.0,
    init_scale::Float64 = 1.0,
    init_std::Float64 = 0.08,
    beta_mix::Float64 = 0.05,
    warmup_n::Int = 0,
    update_every::Int = 10,
    adapt::Bool = true
)
    np = length(param_names)
    d = np + (tree_name === nothing ? 0 : 1)
    d >= 1 || error("AVMVNOperator requires at least 1 parameter or a tree_name")
    length(transforms) == np || error("transforms length mismatch")
    length(lowers) == np || error("lowers length mismatch")
    length(uppers) == np || error("uppers length mismatch")
    wn = warmup_n > 0 ? warmup_n : max(25, 6 * d)
    L0 = Matrix{Float64}(I, d, d) .* (init_std / sqrt(Float64(d)))
    return AVMVNOperator(
        copy(param_names), copy(transforms), copy(lowers), copy(uppers),
        tree_name, d, weight, init_scale, beta_mix, wn, max(1, update_every), adapt,
        0, zeros(Float64, d), zeros(Float64, d, d), L0,
        zeros(Float64, d), zeros(Float64, d), zeros(Float64, d), zeros(Float64, d),
        zeros(Float64, d, d), OperatorStats()
    )
end

function AVMVNOperator(
    dag::ModelDAG;
    include_tree::Bool = true,
    param_names::Union{Nothing, AbstractVector{Symbol}} = nothing,
    tree_name::Union{Nothing, Symbol} = nothing,
    weight::Float64 = 12.0,
    init_scale::Float64 = 1.0,
    init_std::Float64 = 0.08,
    beta_mix::Float64 = 0.05,
    warmup_n::Int = 0,
    update_every::Int = 10,
    adapt::Bool = true
)
    evaluate!(dag)
    cands = param_names === nothing ? continuous_nodes(dag) : Symbol[p for p in param_names]
    pnames = Symbol[]
    trf = Int8[]
    los = Float64[]
    his = Float64[]
    for cn in cands
        nd = dag.nodes[cn]
        nd isa StochasticNode || continue
        nd.value isa Real || continue
        dist = nd.last_dist
        dist isa UnivariateDistribution || continue
        lo = Float64(minimum(dist))
        hi = Float64(maximum(dist))
        push!(pnames, cn)
        if lo == 0.0 && isinf(hi)
            push!(trf, _AVMVN_LOG)
            push!(los, 0.0)
            push!(his, Inf)
        elseif isfinite(lo) && isfinite(hi) && hi > lo
            push!(trf, _AVMVN_LOGIT)
            push!(los, lo)
            push!(his, hi)
        else
            push!(trf, _AVMVN_ID)
            push!(los, lo)
            push!(his, hi)
        end
    end

    tn_sel = tree_name
    if tn_sel === nothing && include_tree
        for tn in tree_nodes(dag)
            if dag[tn] isa TimeTree
                tn_sel = tn
                break
            end
        end
    end

    return AVMVNOperator(
        pnames, trf, los, his;
        tree_name = tn_sel, weight = weight,
        init_scale = init_scale, init_std = init_std, beta_mix = beta_mix,
        warmup_n = warmup_n, update_every = update_every, adapt = adapt
    )
end

function tune_operator!(op::AVMVNOperator, acc_rate::Float64)
    op.adapt || return nothing
    op.scale = _adapt_scale(op.scale, acc_rate; target = 0.234, lo = 0.05, hi = 10.0)
    return nothing
end

function _avmvn_read_z!(z::Vector{Float64}, op::AVMVNOperator, dag::ModelDAG)::Bool
    np = length(op.param_names)
    @inbounds for k in 1:np
        x = Float64(dag[op.param_names[k]])::Float64
        t = op.transforms[k]
        if t == _AVMVN_LOG
            (x > 0.0 && isfinite(x)) || return false
            z[k] = log(x)
        elseif t == _AVMVN_LOGIT
            lo = op.lowers[k]; hi = op.uppers[k]
            u = (x - lo) / (hi - lo)
            (u > 1e-14 && u < 1.0 - 1e-14) || return false
            z[k] = _logit_safe(u)
        else
            isfinite(x) || return false
            z[k] = x
        end
    end
    if op.tree_name !== nothing
        tr = dag[op.tree_name]::TimeTree
        rh = root_height(tr)
        (rh > 0.0 && isfinite(rh)) || return false
        z[op.dim] = log(rh)
    end
    return true
end

function _avmvn_welford_update!(op::AVMVNOperator, z::Vector{Float64})
    d = op.dim
    n = op.n_obs + 1
    op.n_obs = n
    mu = op.mu
    M2 = op.M2
    dz = op.eps_buf
    inv_n = 1.0 / Float64(n)
    @inbounds for i in 1:d
        delta = z[i] - mu[i]
        dz[i] = delta
        mu[i] += delta * inv_n
    end
    if n > 1
        @inbounds for j in 1:d
            delta2_j = z[j] - mu[j]
            for i in 1:d
                M2[i, j] += dz[i] * delta2_j
            end
        end
    end
    if n >= op.warmup_n && (n == op.warmup_n || (n % op.update_every == 0))
        _avmvn_rebuild_cholesky!(op)
    end
    return nothing
end

function _avmvn_rebuild_cholesky!(op::AVMVNOperator)
    d = op.dim
    n = op.n_obs
    n >= 2 || return nothing
    inv_nm1 = 1.0 / Float64(n - 1)
    s_opt = (1.0 - op.beta_mix) * (2.38^2 / Float64(d)) * inv_nm1
    s_iso = op.beta_mix * (0.1^2 / Float64(d)) + 1e-8
    C = op.cov_buf
    M2 = op.M2
    @inbounds for j in 1:d, i in 1:d
        C[i, j] = 0.5 * (M2[i, j] + M2[j, i]) * s_opt
    end
    @inbounds for i in 1:d
        C[i, i] += s_iso
    end
    F = cholesky(Symmetric(C); check = false)
    if issuccess(F)
        copyto!(op.L, F.L)
    else
        # Safe diagonal fallback if numerical degeneracy occurs
        fill!(op.L, 0.0)
        @inbounds for i in 1:d
            op.L[i, i] = sqrt(max(C[i, i], 1e-8))
        end
    end
    return nothing
end

function step_operator!(op::AVMVNOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    d = op.dim
    z_curr = op.z_curr
    _avmvn_read_z!(z_curr, op, dag) || return false

    # Symmetric Gaussian proposal dz = scale * L * eps in unconstrained coordinates
    eps = op.eps_buf
    dz = op.dz
    L = op.L
    sc = op.scale
    @inbounds for i in 1:d
        eps[i] = randn(rng)
    end
    @inbounds for i in 1:d
        s = 0.0
        for j in 1:i
            s += L[i, j] * eps[j]
        end
        dz[i] = sc * s
        op.z_prop[i] = z_curr[i] + dz[i]
    end

    lj_old = logjoint(dag)
    checkpoint!(dag)

    np = length(op.param_names)
    log_hr = 0.0
    @inbounds for k in 1:np
        t = op.transforms[k]
        zp = op.z_prop[k]
        if t == _AVMVN_LOG
            x_new = exp(zp)
            (isfinite(x_new) && x_new > 0.0) || (rollback!(dag); op.adapt && _avmvn_welford_update!(op, z_curr); return false)
            set_value!(dag, op.param_names[k], x_new)
            log_hr += dz[k]
        elseif t == _AVMVN_LOGIT
            lo = op.lowers[k]; hi = op.uppers[k]
            u_old = _logistic_safe(z_curr[k])
            u_new = _logistic_safe(zp)
            (u_new > 1e-14 && u_new < 1.0 - 1e-14) || (rollback!(dag); op.adapt && _avmvn_welford_update!(op, z_curr); return false)
            x_new = lo + (hi - lo) * u_new
            set_value!(dag, op.param_names[k], x_new)
            log_hr += log(u_new * (1.0 - u_new)) - log(u_old * (1.0 - u_old))
        else
            isfinite(zp) || (rollback!(dag); op.adapt && _avmvn_welford_update!(op, z_curr); return false)
            set_value!(dag, op.param_names[k], zp)
        end
    end

    if op.tree_name !== nothing
        tn = op.tree_name
        tr = dag[tn]::TimeTree
        u_tr = dz[d]
        mult = exp(u_tr)
        if !isfinite(mult) || mult <= 0.0
            rollback!(dag)
            op.adapt && _avmvn_welford_update!(op, z_curr)
            return false
        end
        nt = ntips(tr)
        ni = ninternal(tr)
        @inbounds for node in (nt + 1):ntotal_nodes(tr)
            tr.node_heights[node] *= mult
        end
        if !is_valid_timetree(tr)
            rollback!(dag)
            op.adapt && _avmvn_welford_update!(op, z_curr)
            return false
        end
        sync_branch_lengths!(tr)
        mark_all_dirty!(tr)
        mark_node_dirty!(dag, tn)
        log_hr += ni * u_tr
    end

    acc = _mh_accept_general!(dag, lj_old, log_hr, rng)
    if acc
        op.stats.accepted += 1
        op.adapt && _avmvn_welford_update!(op, op.z_prop)
    else
        op.adapt && _avmvn_welford_update!(op, z_curr)
    end
    return acc
end

# ==============================================================================
# M2a: Zero-Pruning StructuredCoalescentBlockOperator
# Joint correlated Adaptive Variance Multivariate Normal block over ALL non-tree
# continuous parents (scalars AND vectors, traversing through DeterministicNodes)
# of any `AbstractStructuredCoalescentPrior`, executing `n_inner` fast inner MH
# steps per outer step with ZERO sequence pruning and ZERO full-DAG checkpointing.
# ==============================================================================

"""
    StructuredCoalescentBlockOperator(dag::ModelDAG, tree_name::Symbol;
                                      param_names = nothing, weight = 12.0,
                                      n_inner = 5, init_scale = 1.0,
                                      init_std = 0.12, beta_mix = 0.05,
                                      warmup_n = 0, update_every = 10,
                                      adapt = true)

Zero-pruning correlated AVMVN block operator over all non-tree continuous
parameters (both scalar `Real` and vector `AbstractVector{<:Real}` stochastic
nodes) feeding into an `AbstractStructuredCoalescentPrior` on `tree_name`.

Because none of these parameters have `PhyloCTMC` or clamped descendants, each
inner MH step re-evaluates only the local demographic/structured-coalescent
subgraph (`O(1)` local rollback, zero sequence pruning, zero `TimeTree` copies).
Covariance adaptation freezes automatically at the end of burn-in to preserve
exact detailed balance.
"""
mutable struct StructuredCoalescentBlockOperator <: AbstractPhyloOperator
    tree_name::Symbol
    param_names::Vector{Symbol}
    is_vector::Vector{Bool}
    offsets::Vector{Int}
    lengths::Vector{Int}
    transforms::Vector{Int8}
    lowers::Vector{Float64}
    uppers::Vector{Float64}
    eval_order::Vector{Symbol}
    det_eval_syms::Vector{Symbol}
    stoch_eval_syms::Vector{Symbol}
    dim::Int
    n_inner::Int
    weight::Float64
    scale::Float64
    beta_mix::Float64
    warmup_n::Int
    update_every::Int
    adapt::Bool
    n_obs::Int
    mu::Vector{Float64}
    M2::Matrix{Float64}
    L::Matrix{Float64}
    # Scratch buffers
    z_curr::Vector{Float64}
    z_prop::Vector{Float64}
    dz::Vector{Float64}
    eps_buf::Vector{Float64}
    cov_buf::Matrix{Float64}
    stats::OperatorStats
end

function _sc_classify_univariate(d::UnivariateDistribution)::Tuple{Bool, Int8, Float64, Float64}
    d isa ContinuousUnivariateDistribution || return (false, Int8(0), 0.0, 0.0)
    lo = Float64(minimum(d))
    hi = Float64(maximum(d))
    if lo == 0.0 && isinf(hi)
        return (true, _AVMVN_LOG, 0.0, Inf)
    elseif isfinite(lo) && isfinite(hi) && hi > lo
        return (true, _AVMVN_LOGIT, lo, hi)
    else
        return (true, _AVMVN_ID, lo, hi)
    end
end

function _discover_sc_block_params(
    dag::ModelDAG,
    tree_name::Symbol;
    param_names::Union{Nothing, AbstractVector{Symbol}} = nothing
)
    evaluate!(dag)
    haskey(dag.nodes, tree_name) || error("Tree node :$tree_name not found in ModelDAG")
    tnd = dag.nodes[tree_name]
    tnd isa StochasticNode || error("Node :$tree_name is not a StochasticNode")

    order_pos = Dict(n => i for (i, n) in enumerate(dag.order))

    cands = if param_names !== nothing
        Symbol[p for p in param_names]
    else
        # Walk backwards from tree_name.parents through DeterministicNodes to collect
        # all ancestor StochasticNodes feeding into the structured coalescent prior.
        found = Set{Symbol}()
        visited = Set{Symbol}()
        stack = copy(tnd.parents)
        while !isempty(stack)
            u = pop!(stack)
            u in visited && continue
            push!(visited, u)
            nd = dag.nodes[u]
            if nd isa DeterministicNode
                for p in nd.parents
                    push!(stack, p)
                end
            elseif nd isa StochasticNode
                if !nd.clamped && !nd.fixed
                    push!(found, u)
                end
            end
        end
        res = collect(found)
        sort!(res; by = s -> order_pos[s])
        res
    end

    pnames = Symbol[]
    is_vec = Bool[]
    offsets = Int[]
    lengths = Int[]
    trf = Int8[]
    los = Float64[]
    his = Float64[]

    cur_off = 1
    for cn in cands
        nd = dag.nodes[cn]
        nd isa StochasticNode || continue
        (nd.clamped || nd.fixed) && continue
        # Strict zero-pruning safety check: no clamped or PhyloCTMC descendant allowed
        has_ctmc_or_clamped = false
        for dnd in dag.descendant_nodes[cn]
            if dnd isa StochasticNode && (dnd.clamped || dnd.last_dist isa PhyloCTMC)
                has_ctmc_or_clamped = true
                break
            end
        end
        has_ctmc_or_clamped && continue

        dist = nd.last_dist
        val = nd.value
        if val isa Real && dist isa UnivariateDistribution
            ok, t, lo, hi = _sc_classify_univariate(dist)
            ok || continue
            push!(pnames, cn)
            push!(is_vec, false)
            push!(offsets, cur_off)
            push!(lengths, 1)
            push!(trf, t)
            push!(los, lo)
            push!(his, hi)
            cur_off += 1
        elseif val isa AbstractVector{<:Real} && length(val) >= 1
            nv = length(val)
            if dist isa Distributions.Product && length(dist.v) == nv
                ok_all = true
                ts_loc = Int8[]; los_loc = Float64[]; his_loc = Float64[]
                for j in 1:nv
                    ok, t, lo, hi = _sc_classify_univariate(dist.v[j])
                    if !ok
                        ok_all = false
                        break
                    end
                    push!(ts_loc, t); push!(los_loc, lo); push!(his_loc, hi)
                end
                ok_all || continue
                push!(pnames, cn)
                push!(is_vec, true)
                push!(offsets, cur_off)
                push!(lengths, nv)
                append!(trf, ts_loc); append!(los, los_loc); append!(his, his_loc)
                cur_off += nv
            elseif dist isa ContinuousMultivariateDistribution && !(dist isa Dirichlet)
                push!(pnames, cn)
                push!(is_vec, true)
                push!(offsets, cur_off)
                push!(lengths, nv)
                for _ in 1:nv
                    push!(trf, _AVMVN_ID); push!(los, -Inf); push!(his, Inf)
                end
                cur_off += nv
            end
        end
    end

    # Build topological evaluation subgraph for the selected parameter nodes
    eval_set = Set{Symbol}()
    for cn in pnames
        push!(eval_set, cn)
        for dsym in dag.descendants[cn]
            push!(eval_set, dsym)
        end
    end
    eval_order = collect(eval_set)
    sort!(eval_order; by = s -> order_pos[s])
    det_syms = Symbol[s for s in eval_order if dag.nodes[s] isa DeterministicNode]
    stoch_syms = Symbol[s for s in eval_order if dag.nodes[s] isa StochasticNode]
    return (pnames, is_vec, offsets, lengths, trf, los, his, eval_order, det_syms, stoch_syms, cur_off - 1)
end

function StructuredCoalescentBlockOperator(
    dag::ModelDAG,
    tree_name::Symbol;
    param_names::Union{Nothing, AbstractVector{Symbol}} = nothing,
    weight::Float64 = 12.0,
    n_inner::Int = 5,
    init_scale::Float64 = 1.0,
    init_std::Float64 = 0.12,
    beta_mix::Float64 = 0.05,
    warmup_n::Int = 0,
    update_every::Int = 10,
    adapt::Bool = true
)
    pnames, is_vec, offsets, lengths, trf, los, his, eval_order, det_syms, stoch_syms, d =
        _discover_sc_block_params(dag, tree_name; param_names = param_names)
    d >= 1 || error("StructuredCoalescentBlockOperator found no eligible continuous non-CTMC parents for :$tree_name")
    wn = warmup_n > 0 ? warmup_n : max(25, 6 * d)
    L0 = Matrix{Float64}(I, d, d) .* (init_std / sqrt(Float64(d)))
    return StructuredCoalescentBlockOperator(
        tree_name, pnames, is_vec, offsets, lengths, trf, los, his,
        eval_order, det_syms, stoch_syms,
        d, max(1, n_inner), weight, init_scale, beta_mix, wn, max(1, update_every), adapt,
        0, zeros(Float64, d), zeros(Float64, d, d), L0,
        zeros(Float64, d), zeros(Float64, d), zeros(Float64, d), zeros(Float64, d),
        zeros(Float64, d, d), OperatorStats()
    )
end

function tune_operator!(op::StructuredCoalescentBlockOperator, acc_rate::Float64)
    op.adapt || return nothing
    op.scale = _adapt_scale(op.scale, acc_rate; target = 0.234, lo = 0.05, hi = 10.0)
    return nothing
end

function _scblock_read_z!(z::Vector{Float64}, op::StructuredCoalescentBlockOperator, dag::ModelDAG)::Bool
    @inbounds for p_i in eachindex(op.param_names)
        nm = op.param_names[p_i]
        off = op.offsets[p_i]
        len = op.lengths[p_i]
        if op.is_vector[p_i]
            v = dag[nm]::AbstractVector{<:Real}
            for j in 1:len
                k = off + j - 1
                x = Float64(v[j])
                t = op.transforms[k]
                if t == _AVMVN_LOG
                    (x > 0.0 && isfinite(x)) || return false
                    z[k] = log(x)
                elseif t == _AVMVN_LOGIT
                    lo = op.lowers[k]; hi = op.uppers[k]
                    u = (x - lo) / (hi - lo)
                    (u > 1e-14 && u < 1.0 - 1e-14) || return false
                    z[k] = _logit_safe(u)
                else
                    isfinite(x) || return false
                    z[k] = x
                end
            end
        else
            k = off
            x = Float64(dag[nm])::Float64
            t = op.transforms[k]
            if t == _AVMVN_LOG
                (x > 0.0 && isfinite(x)) || return false
                z[k] = log(x)
            elseif t == _AVMVN_LOGIT
                lo = op.lowers[k]; hi = op.uppers[k]
                u = (x - lo) / (hi - lo)
                (u > 1e-14 && u < 1.0 - 1e-14) || return false
                z[k] = _logit_safe(u)
            else
                isfinite(x) || return false
                z[k] = x
            end
        end
    end
    return true
end

function _scblock_welford_update!(op::StructuredCoalescentBlockOperator, z::Vector{Float64})
    d = op.dim
    n = op.n_obs + 1
    op.n_obs = n
    mu = op.mu
    M2 = op.M2
    dz = op.eps_buf
    inv_n = 1.0 / Float64(n)
    @inbounds for i in 1:d
        delta = z[i] - mu[i]
        dz[i] = delta
        mu[i] += delta * inv_n
    end
    if n > 1
        @inbounds for j in 1:d
            delta2_j = z[j] - mu[j]
            for i in 1:d
                M2[i, j] += dz[i] * delta2_j
            end
        end
    end
    if n >= op.warmup_n && (n == op.warmup_n || (n % op.update_every == 0))
        inv_nm1 = 1.0 / Float64(n - 1)
        s_opt = (1.0 - op.beta_mix) * (2.38^2 / Float64(d)) * inv_nm1
        s_iso = op.beta_mix * (0.1^2 / Float64(d)) + 1e-8
        C = op.cov_buf
        @inbounds for j in 1:d, i in 1:d
            C[i, j] = 0.5 * (M2[i, j] + M2[j, i]) * s_opt
        end
        @inbounds for i in 1:d
            C[i, i] += s_iso
        end
        F = cholesky(Symmetric(C); check = false)
        if issuccess(F)
            copyto!(op.L, F.L)
        else
            fill!(op.L, 0.0)
            @inbounds for i in 1:d
                op.L[i, i] = sqrt(max(C[i, i], 1e-8))
            end
        end
    end
    return nothing
end

function step_operator!(op::StructuredCoalescentBlockOperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    _any_dirty(dag) && evaluate!(dag)
    d = op.dim
    z_curr = op.z_curr
    z_prop = op.z_prop
    dz = op.dz
    eps = op.eps_buf

    _scblock_read_z!(z_curr, op, dag) || return false

    n_p = length(op.param_names)
    n_det = length(op.det_eval_syms)
    n_st = length(op.stoch_eval_syms)
    n_ev = length(op.eval_order)

    # Hoist DAG node lookups outside the 1:op.n_inner loop (zero Dict lookups per inner step!)
    p_nodes = Vector{StochasticNode}(undef, n_p)
    @inbounds for i in 1:n_p
        p_nodes[i] = dag.nodes[op.param_names[i]]::StochasticNode
    end
    det_nodes = Vector{DeterministicNode}(undef, n_det)
    @inbounds for i in 1:n_det
        det_nodes[i] = dag.nodes[op.det_eval_syms[i]]::DeterministicNode
    end
    st_nodes = Vector{StochasticNode}(undef, n_st)
    lp_curr = 0.0
    @inbounds for i in 1:n_st
        snd = dag.nodes[op.stoch_eval_syms[i]]::StochasticNode
        st_nodes[i] = snd
        lp_curr += snd.logp
    end
    eval_nodes = Vector{AbstractDAGNode}(undef, n_ev)
    @inbounds for i in 1:n_ev
        eval_nodes[i] = dag.nodes[op.eval_order[i]]
    end

    # Local O(1) rollback slots (no TimeTree copy, no TreeLikelihoodCache checkpoint!)
    saved_pvals = Vector{Any}(undef, n_p)
    saved_dvals = Vector{Any}(undef, n_det)
    saved_lps = Vector{Float64}(undef, n_st)
    saved_dists = Vector{Any}(undef, n_st)
    # Reusable proposal vector buffers (allocated once, refreshed only on accept -> alias-safe!)
    prop_vecs = Vector{Union{Nothing, Vector{Float64}}}(undef, n_p)
    @inbounds for p_i in 1:n_p
        prop_vecs[p_i] = op.is_vector[p_i] ? Vector{Float64}(undef, op.lengths[p_i]) : nothing
    end

    any_acc = false
    for _ in 1:op.n_inner
        op.stats.proposed += 1
        L = op.L
        sc = op.scale
        @inbounds for i in 1:d
            eps[i] = randn(rng)
        end
        @inbounds for i in 1:d
            s = 0.0
            for j in 1:i
                s += L[i, j] * eps[j]
            end
            dz[i] = sc * s
            z_prop[i] = z_curr[i] + dz[i]
        end

        # Validate & compute Jacobian before mutating DAG
        valid = true
        log_hr = 0.0
        @inbounds for k in 1:d
            t = op.transforms[k]
            zp = z_prop[k]
            if t == _AVMVN_LOG
                x_new = exp(zp)
                if !(isfinite(x_new) && x_new > 0.0)
                    valid = false; break
                end
                log_hr += dz[k]
            elseif t == _AVMVN_LOGIT
                u_old = _logistic_safe(z_curr[k])
                u_new = _logistic_safe(zp)
                if !(u_new > 1e-14 && u_new < 1.0 - 1e-14)
                    valid = false; break
                end
                log_hr += log(u_new * (1.0 - u_new)) - log(u_old * (1.0 - u_old))
            else
                if !isfinite(zp)
                    valid = false; break
                end
            end
        end
        if !valid
            op.adapt && _scblock_welford_update!(op, z_curr)
            continue
        end

        # Save local subgraph state
        @inbounds for i in 1:n_p
            saved_pvals[i] = p_nodes[i].value
        end
        @inbounds for i in 1:n_det
            saved_dvals[i] = det_nodes[i].value
        end
        @inbounds for i in 1:n_st
            snd = st_nodes[i]
            saved_lps[i] = snd.logp
            saved_dists[i] = snd.last_dist
        end

        # Write proposed parameter values
        @inbounds for p_i in 1:n_p
            off = op.offsets[p_i]
            len = op.lengths[p_i]
            nd = p_nodes[p_i]
            if op.is_vector[p_i]
                v_new = prop_vecs[p_i]::Vector{Float64}
                for j in 1:len
                    k = off + j - 1
                    t = op.transforms[k]
                    zp = z_prop[k]
                    if t == _AVMVN_LOG
                        v_new[j] = exp(zp)
                    elseif t == _AVMVN_LOGIT
                        v_new[j] = op.lowers[k] + (op.uppers[k] - op.lowers[k]) * _logistic_safe(zp)
                    else
                        v_new[j] = zp
                    end
                end
                nd.value = v_new
            else
                k = off
                t = op.transforms[k]
                zp = z_prop[k]
                nd.value = if t == _AVMVN_LOG
                    exp(zp)
                elseif t == _AVMVN_LOGIT
                    op.lowers[k] + (op.uppers[k] - op.lowers[k]) * _logistic_safe(zp)
                else
                    zp
                end
            end
        end

        # Evaluate ONLY local demographic/structured-coalescent subgraph (ZERO pruning!)
        lp_prop = 0.0
        ok_eval = true
        @inbounds for i in 1:n_ev
            nd = eval_nodes[i]
            if nd isa DeterministicNode
                nd.value = nd.fn(dag)
                nd.dirty = false
            elseif nd isa StochasticNode
                lp_i = _eval_stochastic_logp(nd, dag; force_full = false)
                nd.logp = lp_i
                nd.dirty = false
                if !isfinite(lp_i)
                    ok_eval = false
                    break
                end
                lp_prop += lp_i
            end
        end

        if ok_eval && isfinite(lp_prop) && log(rand(rng)) < (lp_prop - lp_curr + log_hr)
            op.stats.accepted += 1
            any_acc = true
            lp_curr = lp_prop
            copyto!(z_curr, z_prop)
            # Allocate fresh proposal vector only on accept so accepted value is never aliased
            @inbounds for p_i in 1:n_p
                if op.is_vector[p_i]
                    prop_vecs[p_i] = Vector{Float64}(undef, op.lengths[p_i])
                end
            end
            op.adapt && _scblock_welford_update!(op, z_curr)
        else
            # Local O(1) rollback
            @inbounds for i in 1:n_p
                pnd = p_nodes[i]
                pnd.value = saved_pvals[i]
                pnd.dirty = false
            end
            @inbounds for i in 1:n_det
                dnd = det_nodes[i]
                dnd.value = saved_dvals[i]
                dnd.dirty = false
            end
            @inbounds for i in 1:n_st
                snd = st_nodes[i]
                snd.logp = saved_lps[i]
                snd.last_dist = saved_dists[i]
                snd.dirty = false
            end
            op.adapt && _scblock_welford_update!(op, z_curr)
        end
    end

    return any_acc
end
