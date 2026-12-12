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
