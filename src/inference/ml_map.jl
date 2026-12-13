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

function _find_alpha_z_indices(dag::ModelDAG, ldp)::Vector{Int}
    idxs = Int[]
    for sp in ldp.specs
        if sp.kind == :continuous && sp.dim == 1 && sp.bijector isa LogBijector
            is_alpha = false
            for dname in dag.descendants[sp.name]
                dnd = dag.nodes[dname]
                if dnd isa DeterministicNode && (dnd.value isa DiscreteGamma || dnd.value isa GammaInvariant)
                    is_alpha = true
                    break
                end
            end
            is_alpha && push!(idxs, sp.offset)
        end
    end
    return idxs
end

function _optimize_continuous_lbfgs!(
    dag::ModelDAG;
    include_prior::Bool,
    include_trees::Bool = true,
    max_iters::Int = 80,
    g_tol::Float64 = 1e-4,
    min_alpha::Float64 = 0.0
)
    ldp = compile_continuous_block(
        dag;
        include_trees = include_trees,
        include_prior = include_prior,
        include_jacobian = false
    )
    D = LogDensityProblems.dimension(ldp)
    D == 0 && return (include_prior ? logjoint(dag) : loglikelihood(dag))

    alpha_idxs = min_alpha > 0.0 ? _find_alpha_z_indices(dag, ldp) : Int[]
    z_alpha_lo = min_alpha > 0.0 ? log(min_alpha) : -Inf

    z0 = pack_unconstrained(ldp)
    for ai in alpha_idxs
        z0[ai] < z_alpha_lo && (z0[ai] = z_alpha_lo)
    end
    best_z = copy(z0)
    best_val = -Inf

    last_z = fill(NaN, D)
    last_val = -Inf
    last_grad = zeros(Float64, D)

    function eval_cached!(z)
        if z != last_z
            val, grad = LogDensityProblems.logdensity_and_gradient(ldp, z)
            copyto!(last_z, z)
            if isfinite(val) && all(isfinite, grad)
                pen = 0.0
                for ai in alpha_idxs
                    if z[ai] < z_alpha_lo
                        diff = z_alpha_lo - z[ai]
                        pen += 1e4 * diff * diff
                        grad[ai] += 2e4 * diff
                    end
                end
                eff_val = val - pen
                last_val = eff_val
                copyto!(last_grad, grad)
                if eff_val > best_val
                    best_val = eff_val
                    copyto!(best_z, z)
                end
            else
                last_val = -1e12
                fill!(last_grad, 0.0)
            end
        end
        return last_val, last_grad
    end

    # Single initial evaluation seeds best_val, last_z, last_val, and last_grad (reused by L-BFGS at z0!)
    eval_cached!(z0)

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

    clamped_alpha = false
    for ai in alpha_idxs
        if best_z[ai] < z_alpha_lo
            best_z[ai] = z_alpha_lo
            clamped_alpha = true
        end
    end
    if clamped_alpha || best_z != last_z || !_all_native_ctmc_caches(ldp)
        unpack_unconstrained!(ldp, best_z)
        evaluate!(dag; force_full=true)
    end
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

function _random_nni_perturb!(tr::UnrootedTree, k::Int, rng::AbstractRNG)
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    cands = Int[]
    for u in (nt + 2):ntot
        p = tr.parent[u]
        p == 0 && continue
        length(tr.children[u]) >= 2 || continue
        any(x -> x != u, tr.children[p]) && push!(cands, u)
    end
    isempty(cands) && return false
    applied = 0
    for _ in 1:k
        u = cands[rand(rng, 1:length(cands))]
        p = tr.parent[u]
        p == 0 && continue
        ch_u = tr.children[u]
        length(ch_u) >= 2 || continue
        other_p = [x for x in tr.children[p] if x != u]
        isempty(other_p) && continue
        c = ch_u[rand(rng, 1:2)]
        sib = other_p[rand(rng, 1:length(other_p))]
        _replace_child!(tr.children, u, c, sib)
        _replace_child!(tr.children, p, sib, c)
        tr.parent[sib] = u
        tr.parent[c] = p
        if tr.branch_length[u] < 0.01
            tr.branch_length[u] = 0.02
        end
        applied += 1
    end
    mark_all_dirty!(tr)
    return applied > 0
end

function _fit_point_estimate(
    dag_in::ModelDAG;
    mode::Symbol,
    optimize_topology::Bool = true,
    use_directional::Union{Nothing, Bool} = nothing,
    use_spr::Bool = false,
    resolve_polytomies::Bool = true,
    n_starts::Int = 1,
    max_rounds::Int = 10,
    max_lbfgs_iters::Int = 80,
    tol::Float64 = 1e-4,
    perturbation_rounds::Int = 0,
    perturbation_strength::Union{Nothing, Int} = nothing,
    perturbation_frac::Float64 = 0.35,
    candidate_pool::Int = 4,
    min_alpha::Float64 = 0.02,
    rng::AbstractRNG = MersenneTwister(42)
)
    include_prior = (mode == :MAP)
    eff_min_alpha = (mode == :ML && min_alpha > 0.0) ? min_alpha : 0.0
    dag = deepcopy(dag_in)
    evaluate!(dag; force_full=true)
    t_names = tree_nodes(dag)
    c_names = continuous_nodes(dag)
    has_unrooted_only = !isempty(t_names) && all(tn -> dag[tn] isa UnrootedTree, t_names)
    max_nt = isempty(t_names) ? 0 : maximum(ntips(dag[tn]) for tn in t_names)
    max_ns = 0
    primary_aln = nothing
    for nd in dag.clamped_nodes
        if nd.last_dist isa PhyloCTMC
            max_ns = max(max_ns, nstates(alphabet(nd.last_dist.sub_model)))
            if primary_aln === nothing && nd.value isa SiteAlignment
                primary_aln = nd.value::SiteAlignment
            end
        end
    end
    # Empirical crossover from R2 + M5 + polytomy ablation: eigenspace directional Newton +
    # 4-subtree NNI is faster and higher-logL on DNA trees (>= 32t) and AA/Codon trees (>= 16t)!
    run_dir = use_directional === nothing ? (has_unrooted_only && (max_nt >= 32 || (max_ns >= 20 && max_nt >= 16))) : (use_directional && has_unrooted_only)

    # Optional multi-start parsimony screening (e.g., n_starts = 6 on extreme polytomy-heavy outbreaks)
    if n_starts > 1 && optimize_topology && has_unrooted_only && length(t_names) == 1 &&
       primary_aln !== nothing && max_nt >= 5 && nstates(primary_aln) <= 64
        tn0 = t_names[1]
        best_init_dag = dag
        # Screen current starting tree + (n_starts - 1) randomized stepwise-addition parsimony trees
        cand_trees = UnrootedTree[copy(dag[tn0]::UnrootedTree)]
        for _ in 2:n_starts
            push!(cand_trees, parsimony_stepwise_tree(primary_aln; rng=rng))
        end
        best_screen = -Inf
        for tr_c in cand_trees
            dc = deepcopy(dag_in)
            set_value!(dc, tn0, tr_c)
            # Clear inherited likelihood caches so tip-label mappings match tr_c
            for dnd in dc.clamped_nodes
                if dnd.last_dist isa PhyloCTMC
                    dnd.cache = nothing
                end
            end
            mark_all_dirty!(dc[tn0])
            evaluate!(dc; force_full=true)
            directional_branch_and_nni_sweep!(dc, tn0; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
            for _ in 1:3
                tc = directional_branch_and_nni_sweep!(dc, tn0; include_prior=include_prior, optimize_branches=false, optimize_nni_branch=true, do_nni=true)
                !tc && break
            end
            directional_branch_and_nni_sweep!(dc, tn0; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
            sc = include_prior ? logjoint(dc) : loglikelihood(dc)
            if isfinite(sc) && sc > best_screen
                best_screen = sc
                best_init_dag = dc
            end
        end
        dag = best_init_dag
    end

    score_fn() = include_prior ? logjoint(dag) : loglikelihood(dag)
    prev_obj = -Inf
    converged = false
    n_rounds = 0

    # Initial continuous / branch optimization ONCE before topology rounds (avoids back-to-back duplicate passes!)
    if run_dir
        for tn in t_names
            directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
        end
        obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35), min_alpha=eff_min_alpha)
        prev_obj = obj
    else
        obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=max_lbfgs_iters, min_alpha=eff_min_alpha)
        prev_obj = obj
    end

    for round in 1:max_rounds
        n_rounds = round
        topo_changed = false
        if run_dir
            if optimize_topology
                for tn in t_names
                    # Inner directional NNI hill-climbing to convergence (prevents premature max_rounds cutoff!)
                    for sw in 1:25
                        tc = directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=false, optimize_nni_branch=true, do_nni=true)
                        if tc
                            topo_changed = true
                            if sw % 3 == 0
                                directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
                            end
                        else
                            break
                        end
                    end
                end
                if topo_changed
                    for tn in t_names
                        directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
                    end
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35), min_alpha=eff_min_alpha)
                else
                    # Refine branches + continuous params to match optimize_topology=false convergence
                    for tn in t_names
                        directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
                    end
                    cur_s = score_fn()
                    if abs(cur_s - prev_obj) >= tol
                        obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35), min_alpha=eff_min_alpha)
                    else
                        obj = cur_s
                    end
                end
                # Exact ML zero-branch polytomy collapse & greedy re-resolution once NNI plateaus
                if resolve_polytomies
                    poly_changed = false
                    for tn in t_names
                        poly_changed |= resolve_polytomies_ml!(dag, tn; include_prior=include_prior)
                    end
                    if poly_changed
                        topo_changed = true
                        for tn in t_names
                            directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
                        end
                        obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35), min_alpha=eff_min_alpha)
                    end
                end
            else
                # Topology fixed: refine branches + continuous params until converged
                for tn in t_names
                    directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
                end
                obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35), min_alpha=eff_min_alpha)
            end
        else
            if optimize_topology
                for tn in t_names
                    tr = dag[tn]
                    if tr isa UnrootedTree
                        if perturbation_rounds > 0
                            topo_changed |= directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=false, optimize_nni_branch=true)
                        else
                            topo_changed |= _nni_sweep_unrooted!(dag, tn; include_prior=include_prior)
                        end
                    elseif tr isa TimeTree
                        topo_changed |= _narrow_exchange_sweep_timetree!(dag, tn; include_prior=include_prior)
                    end
                end
                if topo_changed
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=max_lbfgs_iters, min_alpha=eff_min_alpha)
                end
            elseif round > 1
                obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=max_lbfgs_iters, min_alpha=eff_min_alpha)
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
                        directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
                    end
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35), min_alpha=eff_min_alpha)
                else
                    obj = _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=max_lbfgs_iters, min_alpha=eff_min_alpha)
                end
            end
        end

        if !topo_changed && abs(obj - prev_obj) < tol
            converged = true
            break
        end
        prev_obj = obj
    end

    # Final branch polish only if directional mode ran L-BFGS after the last branch sweep
    if run_dir
        for tn in t_names
            directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
        end
    end

    # J3: Opt-in IQ-TREE-style stochastic NNI perturbation + top-K candidate tree pool
    if perturbation_rounds > 0 && optimize_topology && has_unrooted_only && length(t_names) == 1 && max_nt >= 5
        tn = t_names[1]
        evaluate!(dag; force_full=true)
        cur_score = score_fn()
        cur_tree = copy(dag[tn]::UnrootedTree)
        cur_params = Dict{Symbol, Any}(cn => deepcopy(dag[cn]) for cn in c_names)

        pool_k = max(1, candidate_pool)
        pool = [(score = cur_score, bips = bipartitions(cur_tree), tree = cur_tree, params = cur_params)]
        best_score = cur_score
        best_tree = copy(cur_tree)
        best_params = deepcopy(cur_params)

        n_int_edges = max(1, ninternal(cur_tree) - 1)
        k_pert = perturbation_strength === nothing ?
            clamp(max(4, round(Int, perturbation_frac * n_int_edges)), 1, n_int_edges) :
            clamp(perturbation_strength, 1, n_int_edges)

        for pr in 1:perturbation_rounds
            # Select a candidate from the top-K pool (alternating top and pool exploration)
            pick_idx = ((pr - 1) % length(pool)) + 1
            base_cand = pool[pick_idx]

            # Restore base candidate into DAG and apply stochastic NNI perturbation
            tr_pert = copy(base_cand.tree)
            _random_nni_perturb!(tr_pert, k_pert, rng)
            set_value!(dag, tn, tr_pert)
            for cn in c_names
                set_value!(dag, cn, deepcopy(base_cand.params[cn]))
            end
            mark_all_dirty!(dag[tn])
            evaluate!(dag; force_full=true)

            # Fast fused directional NNI + branch Newton hill-climbing to local optimum
            for _ in 1:15
                tc = directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=true, do_nni=true)
                !tc && break
            end
            _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 20), min_alpha=eff_min_alpha)
            directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)

            cand_score = score_fn()
            cand_tree = copy(dag[tn]::UnrootedTree)
            cand_params = Dict{Symbol, Any}(cn => deepcopy(dag[cn]) for cn in c_names)
            cand_bips = bipartitions(cand_tree)

            # Update global best (guarantees monotonic improvement!)
            if isfinite(cand_score) && cand_score > best_score + 1e-6
                best_score = cand_score
                best_tree = copy(cand_tree)
                best_params = deepcopy(cand_params)
            end

            # Deduplicate and maintain top-K candidate pool
            if isfinite(cand_score)
                dup_idx = findfirst(e -> e.bips == cand_bips, pool)
                if dup_idx === nothing
                    push!(pool, (score = cand_score, bips = cand_bips, tree = cand_tree, params = cand_params))
                elseif cand_score > pool[dup_idx].score
                    pool[dup_idx] = (score = cand_score, bips = cand_bips, tree = cand_tree, params = cand_params)
                end
                sort!(pool; by = e -> e.score, rev = true)
                length(pool) > pool_k && resize!(pool, pool_k)
            end
        end

        # Restore global best and run one final clean polish
        set_value!(dag, tn, best_tree)
        for cn in c_names
            set_value!(dag, cn, deepcopy(best_params[cn]))
        end
        mark_all_dirty!(dag[tn])
        evaluate!(dag; force_full=true)
        if run_dir
            directional_branch_and_nni_sweep!(dag, tn; include_prior=include_prior, optimize_branches=true, optimize_nni_branch=false, do_nni=false)
            _optimize_continuous_lbfgs!(dag; include_prior=include_prior, include_trees=false, max_iters=min(max_lbfgs_iters, 35), min_alpha=eff_min_alpha)
        else
            _optimize_continuous_lbfgs!(dag; include_prior=include_prior, max_iters=min(max_lbfgs_iters, 40), min_alpha=eff_min_alpha)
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

# ==============================================================================
# H3: Sub-Second ML + Dated Warm-Start (`warmstart_timetree`)
# ==============================================================================

"""
    WarmStartResult

Result of [`warmstart_timetree`](@ref): a dated `TimeTree` and near-mode parameter
estimates (`rate`, `Ne`, `kappa`, `alpha`, `freqs`) for initializing heterochronous
Bayesian MCMC without lengthy burn-in drift.
"""
struct WarmStartResult
    tree::TimeTree
    unrooted_tree::UnrootedTree
    rate::Float64
    Ne::Float64
    kappa::Float64
    alpha::Float64
    freqs::Vector{Float64}
    ml_loglik::Float64
    dated_loglik::Float64
    elapsed_sec::Float64
end

function Base.show(io::IO, r::WarmStartResult)
    print(io, "WarmStartResult(rate=$(round(r.rate, sigdigits=4)), Ne=$(round(r.Ne, sigdigits=4)), kappa=$(round(r.kappa, digits=3)), alpha=$(round(r.alpha, digits=3)), dated_ll=$(round(r.dated_loglik, digits=2)), elapsed=$(round(r.elapsed_sec, digits=3))s)")
end

"""
    warmstart_timetree(aln::SiteAlignment, tip_dates::AbstractVector{<:Real};
                       ncat::Int = 4, gamma_method::Symbol = :median,
                       use_spr::Bool = false, max_rounds::Int = 3,
                       max_lbfgs_iters::Int = 30, polish_timetree::Bool = true,
                       polish_iters::Int = 25, min_gap::Float64 = 1e-3,
                       min_rate::Float64 = 1e-6, max_rate::Float64 = 0.05,
                       backend::AbstractLikelihoodBackend = AutoBackend(),
                       rng::AbstractRNG = MersenneTwister(42)) -> WarmStartResult

Construct a high-likelihood dated initial state for Bayesian phylodynamic MCMC in
sub-second wall-clock time by combining:
1. O(N log N) `adaptive_placement_tree` topology construction,
2. Fast unrooted ML (`fit_ml` with directional Newton on `nt >= 40`) to optimize
   topology, branch lengths, and substitution/rate parameters,
3. Root-to-tip dating (`date_unrooted_tree`) + exact constant-coalescent MLE `Ne`,
4. Optional analytical-gradient L-BFGS polish of `TimeTree` internal heights, clock
   rate, and substitution parameters.
"""
function warmstart_timetree(
    aln::SiteAlignment,
    tip_dates::AbstractVector{<:Real};
    ncat::Int = 4,
    gamma_method::Symbol = :median,
    optimize_topology::Bool = false,
    use_spr::Bool = false,
    max_rounds::Int = 1,
    max_lbfgs_iters::Int = 15,
    polish_timetree::Bool = true,
    polish_iters::Int = 15,
    min_gap::Float64 = 1e-3,
    min_rate::Float64 = 1e-6,
    max_rate::Float64 = 0.05,
    backend::AbstractLikelihoodBackend = AutoBackend(),
    rng::AbstractRNG = MersenneTwister(42)
)::WarmStartResult
    t0 = time()
    nt = ntaxa(aln)
    length(tip_dates) == nt || error("tip_dates length ($(length(tip_dates))) != ntips ($nt)")

    ut0 = aln.alphabet isa DNAAlphabet ?
          adaptive_placement_tree(aln; rng = rng) :
          neighbor_joining(pairwise_distances(aln), aln.taxa)
    emp_pi = clamp.(empirical_frequencies(aln), 1e-3, 1.0)
    emp_pi ./= sum(emp_pi)

    # Analytical-adjoint L-BFGS (`fit_ml` / `_optimize_continuous_lbfgs!`) requires
    # `TreeLikelihoodCache` (`NativeBackend`) or `BeagleTreeLikelihoodCache`.
    grad_backend = (backend isa ExactRepeatBackend || backend isa AutoBackend) ? NativeBackend() : backend

    # 1. Fast unrooted ML for topology, branch lengths, kappa, alpha
    dag_u = ModelDAG()
    add_constant!(dag_u, :pi, emp_pi)
    add_stochastic!(dag_u, :tree, Symbol[], _ -> UniformTreePrior(); init = copy(ut0))
    if aln.alphabet isa Union{DNAAlphabet, RNAAlphabet}
        add_stochastic!(dag_u, :kappa, Symbol[], _ -> LogNormal(log(2.0), 1.5); init = 2.0)
        add_deterministic!(dag_u, :sub, [:kappa, :pi], x -> HKY85(x[:kappa], x[:pi]))
    elseif aln.alphabet isa AAAlphabet
        add_deterministic!(dag_u, :sub, Symbol[], _ -> LG())
    else
        add_stochastic!(dag_u, :kappa, Symbol[], _ -> LogNormal(log(2.0), 1.5); init = 2.0)
        add_stochastic!(dag_u, :omega, Symbol[], _ -> LogNormal(log(0.3), 1.5); init = 0.3)
        add_deterministic!(dag_u, :sub, [:omega, :kappa, :pi], x -> GY94(x[:omega], x[:kappa], x[:pi]))
    end

    use_gamma = (ncat > 1) && !(aln.alphabet isa CodonAlphabet)
    if use_gamma
        add_stochastic!(dag_u, :alpha, Symbol[], _ -> LogNormal(log(0.5), 1.5); init = 0.5)
        add_deterministic!(dag_u, :rates, [:alpha], x -> DiscreteGamma(x[:alpha], ncat; method = gamma_method))
    else
        add_deterministic!(dag_u, :rates, Symbol[], _ -> UniformRates())
    end
    add_stochastic!(dag_u, :lik, [:tree, :sub, :rates],
        x -> PhyloCTMC(x[:tree], x[:sub]; rate_model = x[:rates], backend = grad_backend))
    clamp!(dag_u, :lik, aln)
    evaluate!(dag_u; force_full = true)

    res_ml = fit_ml(
        dag_u;
        optimize_topology = optimize_topology,
        use_directional = (nt >= 200),
        use_spr = use_spr,
        max_rounds = max_rounds,
        max_lbfgs_iters = max_lbfgs_iters,
        tol = 1e-2
    )

    ut_ml = res_ml.trees[:tree]::UnrootedTree
    kappa_hat = haskey(res_ml.params, :kappa) ? Float64(res_ml.params[:kappa]) : 2.0
    alpha_hat = haskey(res_ml.params, :alpha) ? Float64(res_ml.params[:alpha]) : 0.5
    omega_hat = haskey(res_ml.params, :omega) ? Float64(res_ml.params[:omega]) : 0.3
    ml_ll = res_ml.loglikelihood

    # 2. Root & date unrooted ML tree; scale-consistent initial rate & exact MLE Ne
    tr_dated = date_unrooted_tree(ut_ml, tip_dates; min_gap = min_gap)
    tot_gen = 0.0
    r_u = root_node(ut_ml)
    for u in 1:ntotal_nodes(ut_ml)
        u == r_u && continue
        tot_gen += max(ut_ml.branch_length[u], 0.0)
    end
    tot_time = 0.0
    r_t = root_node(tr_dated)
    for u in 1:ntotal_nodes(tr_dated)
        u == r_t && continue
        tot_time += max(tr_dated.branch_length[u], 0.0)
    end
    rate_hat = clamp(tot_gen / max(tot_time, 1e-6), min_rate, max_rate)
    Ne_hat = clamp(coalescent_intensity(tr_dated) / max(nt - 1, 1), 1e-3, 1e6)

    # 3. Optional fast analytical-gradient TimeTree polish (heights + rate + kappa/alpha)
    dated_ll = -Inf
    if polish_timetree
        dag_t = ModelDAG()
        add_constant!(dag_t, :pi, emp_pi)
        add_stochastic!(dag_t, :Ne, Symbol[], _ -> LogNormal(log(Ne_hat), 2.0); init = Ne_hat)
        add_stochastic!(dag_t, :tree, [:Ne], x -> ConstantCoalescentPrior(x[:Ne]); init = copy(tr_dated))
        add_stochastic!(dag_t, :rate, Symbol[], _ -> LogNormal(log(rate_hat), 2.0); init = rate_hat)
        add_deterministic!(dag_t, :clock, [:rate], x -> StrictClock(x[:rate]))

        if aln.alphabet isa Union{DNAAlphabet, RNAAlphabet}
            k0 = clamp(kappa_hat, 0.05, 200.0)
            add_stochastic!(dag_t, :kappa, Symbol[], _ -> LogNormal(log(k0), 2.0); init = k0)
            add_deterministic!(dag_t, :sub, [:kappa, :pi], x -> HKY85(x[:kappa], x[:pi]))
        elseif aln.alphabet isa AAAlphabet
            add_deterministic!(dag_t, :sub, Symbol[], _ -> LG())
        else
            k0 = clamp(kappa_hat, 0.05, 200.0)
            w0 = clamp(omega_hat, 0.01, 20.0)
            add_stochastic!(dag_t, :kappa, Symbol[], _ -> LogNormal(log(k0), 2.0); init = k0)
            add_stochastic!(dag_t, :omega, Symbol[], _ -> LogNormal(log(w0), 2.0); init = w0)
            add_deterministic!(dag_t, :sub, [:omega, :kappa, :pi], x -> GY94(x[:omega], x[:kappa], x[:pi]))
        end

        if use_gamma
            a0 = clamp(alpha_hat, 0.02, 50.0)
            add_stochastic!(dag_t, :alpha, Symbol[], _ -> LogNormal(log(a0), 2.0); init = a0)
            add_deterministic!(dag_t, :rates, [:alpha], x -> DiscreteGamma(x[:alpha], ncat; method = gamma_method))
        else
            add_deterministic!(dag_t, :rates, Symbol[], _ -> UniformRates())
        end
        add_stochastic!(dag_t, :lik, [:tree, :sub, :rates, :clock],
            x -> PhyloCTMC(x[:tree], x[:sub]; rate_model = x[:rates], clock = x[:clock], backend = grad_backend))
        clamp!(dag_t, :lik, aln)

        evaluate!(dag_t; force_full = true)
        _optimize_continuous_lbfgs!(dag_t; include_prior = true, include_trees = true, max_iters = polish_iters, g_tol = 1e-2)
        tr_dated = copy(dag_t[:tree]::TimeTree)
        rate_hat = clamp(Float64(dag_t[:rate]), min_rate, max_rate)
        Ne_hat = clamp(coalescent_intensity(tr_dated) / max(nt - 1, 1), 1e-3, 1e6)
        if haskey(dag_t.nodes, :kappa); kappa_hat = Float64(dag_t[:kappa]); end
        if haskey(dag_t.nodes, :alpha); alpha_hat = Float64(dag_t[:alpha]); end
        dated_ll = loglikelihood(dag_t)
    end

    kappa_hat = clamp(kappa_hat, 0.1, 50.0)
    alpha_hat = clamp(alpha_hat, 0.05, 20.0)

    return WarmStartResult(
        tr_dated, ut_ml, rate_hat, Ne_hat, kappa_hat, alpha_hat, emp_pi,
        ml_ll, dated_ll, time() - t0
    )
end
