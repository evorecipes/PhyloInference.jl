# ==============================================================================
# src/inference/ml_map.jl
# Unified Maximum Likelihood (`fit_ml`) and Maximum A Posteriori (`fit_map`)
# estimation engines operating directly on `ModelDAG`:
# - Analytical-gradient L-BFGS continuous & branch/height optimization
# - Greedy NNI (UnrootedTree) and Narrow Exchange (TimeTree) topology search
# - Alternating topology + continuous refinement until convergence
# ==============================================================================

"""
    PhyloFitResult

Result of [`fit_ml`](@ref) or [`fit_map`](@ref) optimization on a [`ModelDAG`](@ref).
"""
struct PhyloFitResult
    mode::Symbol               # :ML or :MAP
    loglikelihood::Float64
    logprior::Float64
    logjoint::Float64
    dag::ModelDAG
    trees::Dict{Symbol, AbstractPhyloTree}
    params::Dict{Symbol, Any}
    n_rounds::Int
    converged::Bool
end

function Base.show(io::IO, r::PhyloFitResult)
    print(io, "PhyloFitResult(:$(r.mode), loglik=$(round(r.loglikelihood, digits=4)), logjoint=$(round(r.logjoint, digits=4)), rounds=$(r.n_rounds), converged=$(r.converged))")
end

function _optimize_continuous_lbfgs!(
    dag::ModelDAG;
    include_prior::Bool,
    include_trees::Bool = true,
    max_iters::Int = 80,
    g_tol::Float64 = 1e-4
)
    ldp = compile_continuous_block(
        dag;
        include_trees = include_trees,
        include_prior = include_prior,
        include_jacobian = false
    )
    D = LogDensityProblems.dimension(ldp)
    D == 0 && return (include_prior ? logjoint(dag) : loglikelihood(dag))

    z0 = pack_unconstrained(ldp)
    best_z = copy(z0)
    best_val = LogDensityProblems.logdensity(ldp, z0)

    last_z = fill(NaN, D)
    last_val = -Inf
    last_grad = zeros(Float64, D)

    function eval_cached!(z)
        if z != last_z
            val, grad = LogDensityProblems.logdensity_and_gradient(ldp, z)
            copyto!(last_z, z)
            if isfinite(val) && all(isfinite, grad)
                last_val = val
                copyto!(last_grad, grad)
                if val > best_val
                    best_val = val
                    copyto!(best_z, z)
                end
            else
                last_val = -1e12
                fill!(last_grad, 0.0)
            end
        end
        return last_val, last_grad
    end

    f(z) = -first(eval_cached!(z))
    function g!(G, z)
        _, gr = eval_cached!(z)
        @. G = -gr
        return G
    end

    optimize(
        f, g!, z0,
        LBFGS(),
        Optim.Options(iterations = max_iters, g_tol = g_tol, allow_f_increases = true)
    )

    unpack_unconstrained!(ldp, best_z)
    evaluate!(dag; force_full=true)
    return include_prior ? logjoint(dag) : loglikelihood(dag)
end

function _nni_sweep_unrooted!(dag::ModelDAG, tree_name::Symbol; include_prior::Bool)
    tr = dag[tree_name]::UnrootedTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    ntot <= nt + 1 && return false

    improved_any = false
    score_fn() = include_prior ? logjoint(dag) : loglikelihood(dag)
    best_score = score_fn()

    # Sweep all internal edges (parent[u], u) for u in (nt + 2):ntot
    for u in (nt + 2):ntot
        p = tr.parent[u]
        p == 0 && continue
        ch_u = copy(tr.children[u])
        length(ch_u) >= 2 || continue
        other_p = [x for x in tr.children[p] if x != u]
        isempty(other_p) && continue

        # Two distinct NNI rearrangements around internal edge (p, u):
        # Swap ch_u[1] with other_p[1], OR swap ch_u[2] with other_p[1]
        sib = other_p[1]
        best_swap = 0
        for swap_idx in 1:2
            c = ch_u[swap_idx]
            checkpoint!(dag)
            _replace_child!(tr.children, u, c, sib)
            _replace_child!(tr.children, p, sib, c)
            tr.parent[sib] = u
            tr.parent[c] = p
            # Avoid evaluating a newly created split with a squashed near-zero branch length
            if tr.branch_length[u] < 0.02
                tr.branch_length[u] = 0.05
            end
            mark_dirty_to_root!(tr, u)
            mark_dirty_to_root!(tr, p)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
            sc = score_fn()
            if sc > best_score + 1e-6
                best_score = sc
                best_swap = swap_idx
            end
            rollback!(dag)
        end

        if best_swap > 0
            c = ch_u[best_swap]
            _replace_child!(tr.children, u, c, sib)
            _replace_child!(tr.children, p, sib, c)
            tr.parent[sib] = u
            tr.parent[c] = p
            if tr.branch_length[u] < 0.02
                tr.branch_length[u] = 0.05
            end
            mark_dirty_to_root!(tr, u)
            mark_dirty_to_root!(tr, p)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
            improved_any = true
        end
    end
    return improved_any
end

function _narrow_exchange_sweep_timetree!(dag::ModelDAG, tree_name::Symbol; include_prior::Bool)
    tr = dag[tree_name]::TimeTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    ntot <= nt + 1 && return false

    improved_any = false
    score_fn() = include_prior ? logjoint(dag) : loglikelihood(dag)
    best_score = score_fn()

    for p in (nt + 2):ntot
        g = tr.parent[p]
        g == 0 && continue
        aunt = sibling(tr, p)
        tr.node_heights[aunt] < tr.node_heights[p] || continue
        ch_p = copy(tr.children[p])

        best_swap = 0
        for swap_idx in 1:2
            c = ch_p[swap_idx]
            checkpoint!(dag)
            _replace_child!(tr.children, p, c, aunt)
            _replace_child!(tr.children, g, aunt, c)
            tr.parent[aunt] = p
            tr.parent[c] = g
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
            mark_dirty_to_root!(tr, g)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
            sc = score_fn()
            if sc > best_score + 1e-6
                best_score = sc
                best_swap = swap_idx
            end
            rollback!(dag)
        end

        if best_swap > 0
            c = ch_p[best_swap]
            _replace_child!(tr.children, p, c, aunt)
            _replace_child!(tr.children, g, aunt, c)
            tr.parent[aunt] = p
            tr.parent[c] = g
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, p)
            mark_dirty_to_root!(tr, g)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
            improved_any = true
        end
    end
    return improved_any
end

function _fit_point_estimate(
    dag_in::ModelDAG;
    mode::Symbol,
    optimize_topology::Bool = true,
    use_directional::Union{Nothing, Bool} = nothing,
    use_spr::Bool = false,
    max_rounds::Int = 10,
    max_lbfgs_iters::Int = 80,
    tol::Float64 = 1e-4
)
    include_prior = (mode == :MAP)
    dag = deepcopy(dag_in)
    evaluate!(dag; force_full=true)
    t_names = tree_nodes(dag)
    has_unrooted_only = !isempty(t_names) && all(tn -> dag[tn] isa UnrootedTree, t_names)
    max_nt = isempty(t_names) ? 0 : maximum(ntips(dag[tn]) for tn in t_names)
    # Empirical crossover from R2 ablation: analytical-adjoint L-BFGS is faster for
    # small/medium well-conditioned trees (<= 64t), while O(1) directional Newton +
    # 4-subtree NNI is ~58x faster on large / low-divergence unrooted trees (>= 80t)!
    run_dir = use_directional === nothing ? (has_unrooted_only && max_nt >= 80) : (use_directional && has_unrooted_only)

    prev_obj = -Inf
    converged = false
    n_rounds = 0

    for round in 1:max_rounds
        n_rounds = round
        if run_dir
            # Fast O(N) directional Newton branch optimization + parameter-only L-BFGS!
            for tn in t_names
                directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false)
            end
            obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35))
            topo_changed = false
            if optimize_topology
                for tn in t_names
                    topo_changed |= directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=false, optimize_nni_branch=true)
                end
                if topo_changed
                    for tn in t_names
                        directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false)
                    end
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35))
                end
            end
        else
            obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=max_lbfgs_iters)
            topo_changed = false
            if optimize_topology
                for tn in t_names
                    tr = dag[tn]
                    if tr isa UnrootedTree
                        topo_changed |= _nni_sweep_unrooted!(dag, tn; include_prior=include_prior)
                    elseif tr isa TimeTree
                        topo_changed |= _narrow_exchange_sweep_timetree!(dag, tn; include_prior=include_prior)
                    end
                end
                if topo_changed
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=max_lbfgs_iters)
                end
            end
        end

        if !topo_changed && use_spr && optimize_topology
            for tn in t_names
                if dag[tn] isa UnrootedTree
                    topo_changed |= spr_escape_unrooted!(dag, tn; include_prior = include_prior)
                end
            end
            if topo_changed
                if run_dir
                    for tn in t_names
                        directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false)
                    end
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35))
                else
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=max_lbfgs_iters)
                end
            end
        end

        if !topo_changed && abs(obj - prev_obj) < tol
            converged = true
            break
        end
        prev_obj = obj
    end

    # Final joint polish when directional mode was used
    if run_dir
        for tn in t_names
            directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false)
        end
    end

    evaluate!(dag; force_full=true)
    trees = Dict{Symbol, AbstractPhyloTree}(tn => copy(dag[tn]) for tn in t_names)
    params = Dict{Symbol, Any}(cn => deepcopy(dag[cn]) for cn in continuous_nodes(dag))

    return PhyloFitResult(
        mode,
        loglikelihood(dag),
        logprior(dag),
        logjoint(dag),
        dag,
        trees,
        params,
        n_rounds,
        converged
    )
end

"""
    fit_ml(dag::ModelDAG; optimize_topology = true, max_rounds = 10,
           max_lbfgs_iters = 80, tol = 1e-4) -> PhyloFitResult

Find the Maximum Likelihood (ML) phylogeny and substitution/rate/clock
parameters for a [`ModelDAG`](@ref) by alternating analytical-gradient L-BFGS
optimization with NNI / Narrow-Exchange topology search.
"""
fit_ml(dag::ModelDAG; kwargs...) = _fit_point_estimate(dag; mode=:ML, kwargs...)

"""
    fit_map(dag::ModelDAG; optimize_topology = true, max_rounds = 10,
            max_lbfgs_iters = 80, tol = 1e-4) -> PhyloFitResult

Find the Maximum A Posteriori (MAP) phylogeny and parameters maximizing
`loglikelihood(dag) + logprior(dag)` by alternating analytical-gradient L-BFGS
optimization with NNI / Narrow-Exchange topology search.
"""
fit_map(dag::ModelDAG; kwargs...) = _fit_point_estimate(dag; mode=:MAP, kwargs...)
