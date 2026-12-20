# ==============================================================================
# src/inference/delayed_acceptance.jl
# Dual-DAG exact multi-step Delayed-Acceptance Pseudo-Marginal MCMC (DA-PMMH)
# and IS^2 / PSIS importance diagnostics for dual-fidelity tree priors
# (e.g., Marginal Genealogy Process priors backed by Phylodynamics.jl).
#
# Architecture ("Best of Both Worlds"):
# - `ModelDAG` remains 100% deterministic at all times: `tree_logpdf` on an
#   `AbstractDualFidelityTreePrior` evaluates the fast deterministic surrogate.
# - The outer sampler maintains two independent `ModelDAG` instances
#   (`current_dag` and `working_dag`) plus the retained exact stochastic
#   log-likelihood estimate `curr_exact_ll` and input fingerprint `curr_fp`.
# - Pure sequence/clock moves (and m=1 fixed-height topology moves) run in an
#   outer PF-free exact conditional block so they never pay particle-filter cost
#   and are never discarded on Stage-2 rejection.
# - Stage 1 executes K strictly reversible transitions on `working_dag`
#   (fixed-weight random scan, palindromic sweep, or 50/50 forward/reverse sweep
#   with adaptation strictly frozen after burn-in).
# - Stage 2 applies the exact Christen–Fox endpoint correction using a seeded
#   unbiased estimator, skipping symmetrically whenever `mgp_input_fingerprint`
#   is unchanged.
# ==============================================================================

"""
    AbstractDualFidelityTreePrior <: AbstractTreePrior

Abstract supertype for tree priors with both:
1. A fast deterministic surrogate density (`tree_logpdf(prior, tree)`), used
   inside `ModelDAG` during Stage-1 MCMC transitions, and
2. An exact (possibly unbiased stochastic pseudo-marginal) evaluator
   (`exact_tree_logpdf!(prior, tree, cache, seed)`), used in Stage-2
   delayed-acceptance corrections and IS²/PSIS diagnostics.
"""
abstract type AbstractDualFidelityTreePrior <: AbstractTreePrior end

"""Whether a tree prior uses a stochastic (pseudo-marginal) exact likelihood."""
is_pseudo_marginal(::AbstractTreePrior) = false
is_pseudo_marginal(::AbstractDualFidelityTreePrior) = true

"""Whether a tree prior supports HMC/NUTS height gradients inside `default_operators`."""
supports_tree_hmc(::AbstractTreePrior) = true
supports_tree_hmc(::AbstractDualFidelityTreePrior) = false

"""
    supports_free_fixed_height_topology(prior::AbstractTreePrior) -> Bool

Whether fixed-height topology moves (`NarrowExchangeOperator`, `WideExchangeOperator`,
`FixedNodeHeightSPROperator`) leave the exact tree prior strictly invariant (true for
single-deme untyped MGP priors, where the density depends on the tree only through its
lineages-through-time event times and types).
"""
supports_free_fixed_height_topology(::AbstractTreePrior) = false

"""Allocate reusable workspace/cache for Stage-2 exact evaluation of `prior`."""
function make_exact_eval_cache(p::AbstractDualFidelityTreePrior, tree::AbstractPhyloTree)
    return nothing
end

"""Evaluate the Stage-2 exact (or seeded unbiased PF) log-density of `tree` under `prior`."""
function exact_tree_logpdf!(
    p::AbstractDualFidelityTreePrior,
    tree::AbstractPhyloTree,
    eval_cache,
    seed::UInt64
)::Float64
    error("exact_tree_logpdf! not implemented for $(typeof(p))")
end

"""Promote proposed exact evaluator state (e.g. prefix PF checkpoint or CRN noise) after Stage-2 acceptance."""
accept_exact_proposal!(eval_cache) = nothing

"""Discard proposed exact evaluator state after Stage-2 rejection."""
reject_exact_proposal!(eval_cache) = nothing

"""Whether a dual-fidelity prior supports a fixed-tree correlated MNRM CRN parameter block."""
supports_crn_param_block(::AbstractDualFidelityTreePrior) = false

"""Evaluate the exact PF log-density with correlated (`refresh = false`) or fresh (`refresh = true`) MNRM CRN noise."""
function exact_tree_logpdf_crn!(
    p::AbstractDualFidelityTreePrior,
    tree::AbstractPhyloTree,
    eval_cache,
    crn_rho::Float64,
    refresh::Bool,
    seed::UInt64,
    rng::AbstractRNG
)::Float64
    return exact_tree_logpdf!(p, tree, eval_cache, seed)
end

"""Whether a dual-fidelity prior provides a mid-fidelity Stage-1 evaluator for 3-level nested DA."""
has_mid_fidelity(::AbstractDualFidelityTreePrior) = false

"""Evaluate the deterministic-for-fixed-seed mid-fidelity tree log-density (e.g. hybrid adaptive PF)."""
function mid_tree_logpdf!(
    p::AbstractDualFidelityTreePrior,
    tree::AbstractPhyloTree,
    eval_cache,
    seed::UInt64
)::Float64
    error("mid_tree_logpdf! not implemented for $(typeof(p))")
end

"""Deterministic full replay of the current accepted Stage-2 evaluation for `verify_cache`."""
function verify_exact_determinism(
    p::AbstractDualFidelityTreePrior,
    tree::AbstractPhyloTree,
    eval_cache,
    seed::UInt64
)::Float64
    return exact_tree_logpdf!(p, tree, eval_cache, seed)
end

"""
    mgp_input_fingerprint(p::AbstractDualFidelityTreePrior, tree)

Return an equatable fingerprint of all inputs that affect `exact_tree_logpdf!`.
When the fingerprint is unchanged between Stage-1 endpoints, Stage 2 can be
skipped symmetrically while retaining the current exact estimate.
"""
function mgp_input_fingerprint(p::AbstractDualFidelityTreePrior, tree::AbstractPhyloTree)
    error("mgp_input_fingerprint not implemented for $(typeof(p))")
end

# Guard against accidental 2(n-1) finite-difference gradient calls on dual-fidelity priors
function tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::AbstractDualFidelityTreePrior,
    tree::TimeTree;
    eps_fd::Float64 = 1e-6
)::Float64
    throw(ArgumentError(
        "tree_logpdf_and_height_gradient! is disabled for dual-fidelity / pseudo-marginal tree prior $(typeof(p)). " *
        "Use MH/delayed-acceptance operators instead of HMC/NUTS."
    ))
end

# ------------------------------------------------------------------------------
# Reversibility Trait & Free-Move Classifier
# ------------------------------------------------------------------------------

"""
    is_reversible(op::AbstractPhyloOperator) -> Bool

Return `true` if `op` defines a strictly reversible transition kernel with respect
to its target distribution (required for Stage-1 transitions inside multi-step
delayed acceptance). Actively adapting operators (`adapt == true`) are NOT reversible.
"""
is_reversible(op::AbstractPhyloOperator)::Bool = true
is_reversible(op::NUTSOperator)::Bool = !op.adapt
is_reversible(op::AVMVNOperator)::Bool = !op.adapt
is_reversible(op::StructuredCoalescentBlockOperator)::Bool = !op.adapt

"""Return the set of all strict ancestor node names of `target` in `dag`."""
function _dag_ancestors(dag::ModelDAG, target::Symbol)::Set{Symbol}
    anc = Set{Symbol}()
    stack = Symbol[target]
    while !isempty(stack)
        u = pop!(stack)
        nd = dag.nodes[u]
        if nd isa StochasticNode || nd isa DeterministicNode
            for p in nd.parents
                if !(p in anc)
                    push!(anc, p)
                    push!(stack, p)
                end
            end
        end
    end
    return anc
end

@inline function _single_param_target(op::AbstractPhyloOperator)::Union{Nothing, Symbol}
    if op isa ScaleOperator || op isa SlideOperator ||
       op isa BactrianScaleOperator || op isa BactrianSlideOperator ||
       op isa BactrianVectorScaleOperator || op isa SimplexDirichletOperator
        return op.name
    elseif op isa SliceOperator || op isa EllipticalSliceOperator
        return op.param
    elseif hasproperty(op, :node_name)
        nm = getproperty(op, :node_name)
        return nm isa Symbol ? nm : nothing
    end
    return nothing
end

"""
Classify whether `op` is guaranteed not to alter `mgp_input_fingerprint` for `tree_name`.
Such operators can run outside the DA block directly on `current_dag` with zero PF calls.
"""
function _is_free_mgp_operator(
    op::AbstractPhyloOperator,
    dag::ModelDAG,
    tree_name::Symbol,
    tree_ancestors::Set{Symbol},
    free_fixed_height_topo::Bool
)::Bool
    # Fixed-height topology moves on m=1 untyped MGP preserve LTT event times & types
    if free_fixed_height_topo &&
       (op isa NarrowExchangeOperator || op isa WideExchangeOperator || op isa FixedNodeHeightSPROperator) &&
       op.tree_name == tree_name
        return true
    end
    if op isa AVMVNOperator
        return op.tree_name === nothing && !isempty(op.param_names) && all(p -> p != tree_name && !(p in tree_ancestors), op.param_names)
    end
    nm = _single_param_target(op)
    if nm !== nothing
        return nm != tree_name && !(nm in tree_ancestors)
    end
    return false
end

"""
Classify whether a Stage-1 operator modifies only non-tree (epidemiological) parameters,
leaving `tree_name` strictly unchanged (eligible for the fixed-tree correlated MNRM CRN block).
"""
function _is_fixed_tree_epi_operator(op::AbstractPhyloOperator, tree_name::Symbol)::Bool
    if op isa AVMVNOperator
        return op.tree_name === nothing && !isempty(op.param_names) && all(p -> p != tree_name, op.param_names)
    elseif op isa NUTSOperator
        return !op.include_trees
    end
    nm = _single_param_target(op)
    if nm !== nothing
        return nm != tree_name
    end
    return false
end

# ------------------------------------------------------------------------------
# Dual-DAG Synchronization (Zero Aliasing, Sound Pruning Caches)
# ------------------------------------------------------------------------------

"""
Synchronize `dst::ModelDAG` to match `src::ModelDAG` without sharing any mutable
trees, parameter arrays, or pruning caches. Preserves cached deterministic `logp`
values and refreshes `PhyloCTMC` partial-likelihood caches on `dst`.
"""
function _sync_dag!(dst::ModelDAG, src::ModelDAG)
    dst.likelihood_beta = src.likelihood_beta
    @inbounds for i in eachindex(src.ordered_nodes)
        snd = src.ordered_nodes[i]
        dnd = dst.ordered_nodes[i]
        if snd isa StochasticNode
            sd = snd::StochasticNode
            dd = dnd::StochasticNode
            if !sd.clamped
                sv = sd.value
                if sv isa AbstractPhyloTree && dd.value isa AbstractPhyloTree
                    copy_into!(dd.value, sv)
                elseif sv isa AbstractArray && dd.value isa AbstractArray && size(sv) == size(dd.value) && eltype(sv) == eltype(dd.value)
                    copyto!(dd.value, sv)
                elseif isbitstype(typeof(sv))
                    dd.value = sv
                else
                    dd.value = deepcopy(sv)
                end
            end
            dd.dirty = false
        elseif snd isa DeterministicNode
            dd = dnd::DeterministicNode
            dd.value = dd.fn(dst)
            dd.dirty = false
        end
    end
    # Refresh last_dist bindings on dst (never alias src's tree/parent references!)
    # and sync logp + PhyloCTMC pruning caches cleanly.
    @inbounds for i in eachindex(src.ordered_nodes)
        snd = src.ordered_nodes[i]
        dnd = dst.ordered_nodes[i]
        if snd isa StochasticNode
            sd = snd::StochasticNode
            dd = dnd::StochasticNode
            dd.last_dist = dd.dist_fn(dst)
            dd.logp = sd.logp
            dd.dirty = false
            if dd.clamped && dd.last_dist isa PhyloCTMC && dd.cache !== nothing
                if dst.likelihood_beta == 0.0
                    _invalidate_cache_partials!(dd.cache)
                    dd.dirty = true
                else
                    tr_d = dd.last_dist.tree
                    mark_all_dirty!(tr_d)
                    dd.logp = _eval_cached_ctmc!(dd.cache, dd.last_dist; force_full = true)
                end
            end
        end
    end
    return dst
end

# ------------------------------------------------------------------------------
# Diagnostics & Result Containers
# ------------------------------------------------------------------------------

"""
    MGPDADiagnostics

Diagnostic summary from [`sample_mgp_mcmc`](@ref):
- `K`: Stage-1 transitions per outer DA iteration
- `scan`: Stage-1 reversibility scan mode (`:random`, `:palindromic`, `:symmetric_sweep`)
- `mode`: sampler mode (`:da`, `:surrogate`, `:pm`)
- `stage2_proposed`, `stage2_accepted`, `stage2_skipped`: post-burn-in Stage-2 counts
- `stage2_acceptance_rate`: conditional Stage-2 acceptance rate (`stage2_accepted / stage2_proposed`)
- `free_moves_proposed`, `free_moves_accepted`: outer PF-free move counts
- `exact_ll_trace`, `surr_ll_trace`, `delta_trace`: post-burn-in thinned traces of
  `log L̂₂(x, u)`, `log p̃(x)`, and `Δ = log L̂₂ - log p̃`
"""
struct MGPDADiagnostics
    K::Int
    scan::Symbol
    mode::Symbol
    stage2_proposed::Int
    stage2_accepted::Int
    stage2_skipped::Int
    stage2_acceptance_rate::Float64
    free_moves_proposed::Int
    free_moves_accepted::Int
    exact_ll_trace::Vector{Float64}
    surr_ll_trace::Vector{Float64}
    delta_trace::Vector{Float64}
    mid_proposed::Int
    mid_accepted::Int
    crn_epi_proposed::Int
    crn_epi_accepted::Int
end

function MGPDADiagnostics(
    K::Int, scan::Symbol, mode::Symbol,
    stage2_proposed::Int, stage2_accepted::Int, stage2_skipped::Int, stage2_acceptance_rate::Float64,
    free_moves_proposed::Int, free_moves_accepted::Int,
    exact_ll_trace::Vector{Float64}, surr_ll_trace::Vector{Float64}, delta_trace::Vector{Float64}
)
    return MGPDADiagnostics(
        K, scan, mode, stage2_proposed, stage2_accepted, stage2_skipped, stage2_acceptance_rate,
        free_moves_proposed, free_moves_accepted, exact_ll_trace, surr_ll_trace, delta_trace,
        0, 0, 0, 0
    )
end

function Base.show(io::IO, d::MGPDADiagnostics)
    extra = ""
    if d.mid_proposed > 0
        extra *= ", mid_acc=$(round(100 * d.mid_accepted / d.mid_proposed; digits=1))% ($(d.mid_accepted)/$(d.mid_proposed))"
    end
    if d.crn_epi_proposed > 0
        extra *= ", crn_epi_acc=$(round(100 * d.crn_epi_accepted / d.crn_epi_proposed; digits=1))% ($(d.crn_epi_accepted)/$(d.crn_epi_proposed))"
    end
    print(io, "MGPDADiagnostics(mode=:$(d.mode), K=$(d.K), scan=:$(d.scan), " *
              "stage2_acc=$(round(100 * d.stage2_acceptance_rate; digits=1))% " *
              "($(d.stage2_accepted)/$(d.stage2_proposed), skipped=$(d.stage2_skipped))$(extra))")
end

"""
    MGPResult

Return container from [`sample_mgp_mcmc`](@ref) pairing the standard
[`PhyloPosterior`](@ref) (compatible with `MCMCChains`, `summarize_posterior`,
`mcc_tree`, `write_beast_log`, etc.) with [`MGPDADiagnostics`](@ref).
"""
struct MGPResult
    posterior::PhyloPosterior
    diagnostics::MGPDADiagnostics
end

Distributions.nsamples(r::MGPResult) = nsamples(r.posterior)
trees(r::MGPResult; kwargs...) = trees(r.posterior; kwargs...)

function Base.show(io::IO, r::MGPResult)
    print(io, "MGPResult($(r.posterior), $(r.diagnostics))")
end

# ------------------------------------------------------------------------------
# Stage-1 Reversible Block Execution
# ------------------------------------------------------------------------------

@inline function _step_stage1_block!(
    rng::AbstractRNG,
    dag::ModelDAG,
    stage1_ops::Vector{AbstractPhyloOperator},
    cum_weights::Vector{Float64},
    K::Int,
    scan::Symbol
)
    nops = length(stage1_ops)
    if scan === :random
        @inbounds for _ in 1:K
            u = rand(rng)
            idx = min(searchsortedfirst(cum_weights, u), nops)
            step_operator!(stage1_ops[idx], dag, rng)
        end
    elseif scan === :palindromic
        # K palindromic sweeps: (P_1 ... P_m P_m ... P_1)^K is strictly reversible
        @inbounds for _ in 1:K
            for j in 1:nops
                step_operator!(stage1_ops[j], dag, rng)
            end
            for j in nops:-1:1
                step_operator!(stage1_ops[j], dag, rng)
            end
        end
    elseif scan === :symmetric_sweep
        # Random direction 1/2 (P_1...P_m) + 1/2 (P_m...P_1), repeated K times
        @inbounds for _ in 1:K
            if rand(rng) < 0.5
                for j in 1:nops
                    step_operator!(stage1_ops[j], dag, rng)
                end
            else
                for j in nops:-1:1
                    step_operator!(stage1_ops[j], dag, rng)
                end
            end
        end
    else
        throw(ArgumentError("Unsupported Stage-1 scan :$scan (expected :random, :palindromic, or :symmetric_sweep)"))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Exact Dual-DAG Delayed-Acceptance Sampler (`sample_mgp_mcmc`)
# ------------------------------------------------------------------------------

function _find_dual_fidelity_tree_node(dag::ModelDAG)::Union{Nothing, Symbol}
    found = Symbol[]
    for tn in tree_nodes(dag)
        tnd = dag.nodes[tn]::StochasticNode
        if tnd.last_dist isa AbstractDualFidelityTreePrior
            push!(found, tn)
        end
    end
    isempty(found) && return nothing
    length(found) == 1 || error("sample_mgp_mcmc currently supports a single AbstractDualFidelityTreePrior node (found $(found))")
    return found[1]
end

"""
    sample_mgp_mcmc(dag::ModelDAG;
                    K::Int = 8,
                    scan::Symbol = :random,
                    mode::Symbol = :da,
                    separate_free_moves::Bool = true,
                    n_free_per_iter::Int = 2,
                    n_iter::Int = 2000,
                    burnin::Int = 500,
                    thin::Int = 5,
                    operators = nothing,
                    include_topology::Bool = true,
                    ignore_data::Bool = false,
                    adapt_K::Bool = false,
                    verify_cache::Bool = false,
                    verify_tol::Float64 = 1e-6,
                    max_init_retries::Int = 20,
                    rng::AbstractRNG = Random.default_rng()) -> MGPResult

Run exact joint Bayesian phylogenetic MCMC on a `ModelDAG` containing an
[`AbstractDualFidelityTreePrior`](@ref) (such as `MGPPrior`) using a dual-DAG
multi-step Delayed-Acceptance Pseudo-Marginal Metropolis–Hastings (DA-PMMH) engine.

Modes:
- `mode = :da` (default): Exact K-step delayed acceptance targeting the exact MGP
  posterior while amortizing Stage-2 particle-filter evaluations over K cheap,
  reversible surrogate moves.
- `mode = :surrogate`: Fast deterministic MCMC targeting the Stage-1 surrogate only.
- `mode = :pm`: Exact single-step (`K = 1`) delayed acceptance / pseudo-marginal reference.
"""
function sample_mgp_mcmc(
    dag::ModelDAG;
    K::Int = 8,
    K_mid::Int = 3,
    K_epi::Int = 3,
    scan::Symbol = :random,
    mode::Symbol = :da,
    separate_free_moves::Bool = true,
    n_free_per_iter::Int = 2,
    use_avmvn::Bool = true,
    stage1_hmc::Bool = false,
    hmc_n_leapfrog::Int = 5,
    hmc_step_size::Float64 = 0.05,
    hmc_weight::Float64 = 8.0,
    use_crn_param_block::Bool = false,
    crn_rho::Float64 = 0.95,
    bridge_gamma::Float64 = 1.0,
    n_iter::Int = 2000,
    burnin::Int = 500,
    thin::Int = 5,
    operators::Union{Nothing, AbstractVector{<:AbstractPhyloOperator}} = nothing,
    include_topology::Bool = true,
    ignore_data::Bool = false,
    adapt_K::Bool = false,
    verify_cache::Bool = false,
    verify_tol::Float64 = 1e-6,
    max_init_retries::Int = 20,
    rng::AbstractRNG = Random.default_rng()
)::MGPResult
    K >= 1 || throw(ArgumentError("K must be >= 1, got $K"))
    K_mid >= 1 || throw(ArgumentError("K_mid must be >= 1, got $K_mid"))
    K_epi >= 1 || throw(ArgumentError("K_epi must be >= 1, got $K_epi"))
    0.0 <= crn_rho < 1.0 || throw(ArgumentError("crn_rho must lie in [0, 1), got $crn_rho"))
    0.0 <= bridge_gamma <= 1.0 || throw(ArgumentError("bridge_gamma must lie in [0, 1], got $bridge_gamma"))
    mode in (:da, :surrogate, :pm) || throw(ArgumentError("mode must be :da, :surrogate, or :pm, got :$mode"))
    scan in (:random, :palindromic, :symmetric_sweep) ||
        throw(ArgumentError("scan must be :random, :palindromic, or :symmetric_sweep, got :$scan"))

    # Fast path: surrogate-only deterministic inference
    if mode === :surrogate
        post = sample_mcmc(
            dag;
            n_iter = n_iter,
            burnin = burnin,
            thin = thin,
            continuous_sampler = :MH,
            include_topology = include_topology,
            operators = operators,
            ignore_data = ignore_data,
            verify_cache = verify_cache,
            verify_tol = verify_tol,
            rng = rng,
            _force_deterministic = true
        )
        diag = MGPDADiagnostics(1, scan, :surrogate, 0, 0, 0, 1.0, 0, 0, Float64[], Float64[], Float64[])
        return MGPResult(post, diag)
    end

    K_eff = mode === :pm ? 1 : K

    old_beta = dag.likelihood_beta
    if ignore_data
        dag.likelihood_beta = 0.0
    end

    try
        # Build two completely independent deterministic DAGs (zero aliasing!)
        current_dag = deepcopy(dag)
        evaluate!(current_dag; force_full = true)
        tn = _find_dual_fidelity_tree_node(current_dag)
        tn !== nothing || throw(ArgumentError("sample_mgp_mcmc requires a tree node with an AbstractDualFidelityTreePrior"))

        curr_tnd = current_dag.nodes[tn]::StochasticNode
        curr_prior = curr_tnd.last_dist::AbstractDualFidelityTreePrior
        free_topo = supports_free_fixed_height_topology(curr_prior)
        tree_anc = _dag_ancestors(current_dag, tn)

        all_ops = if operators !== nothing
            AbstractPhyloOperator[op for op in operators]
        else
            ops_def = default_operators(current_dag; continuous_sampler = :MH, include_topology = include_topology)
            # Identify continuous scalar epidemiological ancestors of the MGP tree node
            epi_scalars = Symbol[
                cn for cn in continuous_nodes(current_dag)
                if (cn in tree_anc) && (current_dag[cn] isa Real)
            ]
            if use_avmvn && length(epi_scalars) >= 2 && !any(op -> op isa AVMVNOperator, ops_def)
                push!(ops_def, AVMVNOperator(current_dag; include_tree = false, param_names = epi_scalars, weight = 6.0))
            end
            if stage1_hmc && !isempty(epi_scalars) && supports_ad_params(curr_prior)
                push!(ops_def, NUTSOperator(;
                    params = epi_scalars,
                    include_continuous = true,
                    include_trees = false,
                    use_nuts = false,
                    n_leapfrog = hmc_n_leapfrog,
                    step_size = hmc_step_size,
                    weight = hmc_weight,
                ))
            end
            ops_def
        end
        isempty(all_ops) && error("No MCMC operators available for ModelDAG")

        # Validate HMC/NUTS operators: fixed-leapfrog parameter HMC (use_nuts=false, include_trees=false)
        # is strictly reversible once adaptation freezes at burn-in; reject tree-HMC on non-differentiable trees
        # and adaptive NUTS unless explicitly fixed-leapfrog.
        for op in all_ops
            if op isa NUTSOperator
                if op.include_trees && !supports_tree_hmc(curr_prior)
                    throw(ArgumentError("NUTSOperator(include_trees=true) is not supported for dual-fidelity tree prior $(typeof(curr_prior)); set include_trees=false."))
                end
                if op.use_nuts
                    throw(ArgumentError("Adaptive NUTS (use_nuts=true) is disabled inside sample_mgp_mcmc; use fixed-leapfrog reversible HMC (`NUTSOperator(use_nuts=false, include_trees=false)`) or MH/AVMVN operators."))
                end
                if !supports_ad_params(curr_prior)
                    throw(ArgumentError("Stage-1 HMC requires a differentiable surrogate (`supports_ad_params(prior) == true`)."))
                end
            end
        end

        free_ops = AbstractPhyloOperator[]
        stage1_ops = AbstractPhyloOperator[]
        for op in all_ops
            if separate_free_moves && _is_free_mgp_operator(op, current_dag, tn, tree_anc, free_topo)
                push!(free_ops, op)
            else
                push!(stage1_ops, op)
            end
        end
        # If every operator was classified as free (e.g., fixed tree & fixed epi params), keep them in free_ops
        has_stage1 = !isempty(stage1_ops)
        has_free = !isempty(free_ops)

        # Fixed-tree epi-parameter operators for optional correlated MNRM CRN block (Hole 3B)
        use_crn = use_crn_param_block && supports_crn_param_block(curr_prior)
        epi_ops = AbstractPhyloOperator[]
        if use_crn && has_stage1
            for op in stage1_ops
                if _is_fixed_tree_epi_operator(op, tn)
                    push!(epi_ops, op)
                end
            end
        end
        has_epi = !isempty(epi_ops)

        cw_stage1 = if has_stage1
            w = Float64[operator_weight(op) for op in stage1_ops]
            cw = cumsum(w) ./ sum(w)
            cw[end] = 1.0
            cw
        else
            Float64[]
        end
        cw_epi = if has_epi
            w = Float64[operator_weight(op) for op in epi_ops]
            cw = cumsum(w) ./ sum(w)
            cw[end] = 1.0
            cw
        else
            Float64[]
        end
        cw_free = if has_free
            w = Float64[operator_weight(op) for op in free_ops]
            cw = cumsum(w) ./ sum(w)
            cw[end] = 1.0
            cw
        else
            Float64[]
        end

        working_dag = deepcopy(current_dag)
        evaluate!(working_dag; force_full = true)

        # Optional 3-level multi-fidelity mid-stage DAG (Hole 3C)
        use_mid = (mode === :da) && has_mid_fidelity(curr_prior)
        mid_dag = use_mid ? deepcopy(current_dag) : nothing
        if mid_dag !== nothing
            evaluate!(mid_dag; force_full = true)
        end

        # Initialize Stage-2 exact evaluator outside ModelDAG
        eval_cache = make_exact_eval_cache(curr_prior, current_dag[tn])
        curr_surr_ll = curr_tnd.logp
        isfinite(curr_surr_ll) || error("Initial surrogate tree log-density is non-finite ($curr_surr_ll); check origin > root_height and initial parameters.")
        curr_fp = mgp_input_fingerprint(curr_prior, current_dag[tn])

        curr_seed = rand(rng, UInt64)
        curr_exact_ll = use_crn ?
            exact_tree_logpdf_crn!(curr_prior, current_dag[tn], eval_cache, crn_rho, true, curr_seed, rng) :
            exact_tree_logpdf!(curr_prior, current_dag[tn], eval_cache, curr_seed)
        init_tries = 1
        while bridge_gamma > 0.0 && !isfinite(curr_exact_ll) && init_tries < max_init_retries
            curr_seed = rand(rng, UInt64)
            curr_exact_ll = use_crn ?
                exact_tree_logpdf_crn!(curr_prior, current_dag[tn], eval_cache, crn_rho, true, curr_seed, rng) :
                exact_tree_logpdf!(curr_prior, current_dag[tn], eval_cache, curr_seed)
            init_tries += 1
        end
        (bridge_gamma == 0.0 || isfinite(curr_exact_ll)) || error("Initial exact MGP log-likelihood is non-finite after $max_init_retries attempts; increase Np or check initial tree/u0/origin.")
        accept_exact_proposal!(eval_cache)

        c_names = continuous_nodes(current_dag)
        t_names = tree_nodes(current_dag)
        iters = Int[]
        lp_tr = Float64[]
        ll_tr = Float64[]
        lj_tr = Float64[]
        p_traces = Dict{Symbol, Vector{Any}}(cn => Any[] for cn in c_names)
        t_traces = Dict{Symbol, Vector{AbstractPhyloTree}}(tnm => AbstractPhyloTree[] for tnm in t_names)

        exact_ll_trace = Float64[]
        surr_ll_trace = Float64[]
        delta_trace = Float64[]

        # Track burn-in operator tuning counts
        last_prop_s1 = zeros(Int, length(stage1_ops))
        last_acc_s1 = zeros(Int, length(stage1_ops))
        last_prop_fr = zeros(Int, length(free_ops))
        last_acc_fr = zeros(Int, length(free_ops))

        da_proposed_post = 0
        da_accepted_post = 0
        da_skipped_post = 0
        burnin_da_prop = 0
        burnin_da_acc = 0
        free_prop_post = 0
        free_acc_post = 0
        mid_prop_post = 0
        mid_acc_post = 0
        crn_epi_prop_post = 0
        crn_epi_acc_post = 0

        working_needs_sync = false

        for step_i in 1:n_iter
            in_burnin = (step_i <= burnin)

            # Burn-in tuning (every 50 outer iterations; strictly frozen at burnin + 1!)
            if in_burnin && (step_i % 50 == 0)
                @inbounds for j in eachindex(stage1_ops)
                    op = stage1_ops[j]
                    dp = op.stats.proposed - last_prop_s1[j]
                    da = op.stats.accepted - last_acc_s1[j]
                    if dp >= 10
                        tune_operator!(op, da / dp)
                        last_prop_s1[j] = op.stats.proposed
                        last_acc_s1[j] = op.stats.accepted
                    end
                end
                @inbounds for j in eachindex(free_ops)
                    op = free_ops[j]
                    dp = op.stats.proposed - last_prop_fr[j]
                    da = op.stats.accepted - last_acc_fr[j]
                    if dp >= 10
                        tune_operator!(op, da / dp)
                        last_prop_fr[j] = op.stats.proposed
                        last_acc_fr[j] = op.stats.accepted
                    end
                end
                if adapt_K && mode === :da && burnin_da_prop >= 15
                    acc_r = burnin_da_acc / burnin_da_prop
                    if acc_r > 0.55 && K_eff < 64
                        K_eff = min(64, max(K_eff + 1, round(Int, K_eff * 1.25)))
                    elseif acc_r < 0.25 && K_eff > 1
                        K_eff = max(1, min(K_eff - 1, round(Int, K_eff * 0.75)))
                    end
                    burnin_da_prop = 0
                    burnin_da_acc = 0
                end
            end

            # Freeze all adaptive operators strictly before production starts!
            if step_i == burnin + 1
                for op in all_ops
                    if op isa AVMVNOperator || op isa StructuredCoalescentBlockOperator || op isa NUTSOperator
                        op.adapt = false
                    end
                    is_reversible(op) || throw(ArgumentError(
                        "Stage-1 operator $(operator_name(op)) is non-reversible in production! " *
                        "Ensure adaptation is frozen before burn-in ends."
                    ))
                end
            end

            # 1. Outer PF-free exact conditional moves directly on `current_dag`
            if has_free && n_free_per_iter > 0
                n_fr = length(free_ops)
                @inbounds for _ in 1:n_free_per_iter
                    u = rand(rng)
                    idx = min(searchsortedfirst(cw_free, u), n_fr)
                    op = free_ops[idx]
                    p_before = op.stats.proposed
                    a_before = op.stats.accepted
                    step_operator!(op, current_dag, rng)
                    if !in_burnin
                        free_prop_post += (op.stats.proposed - p_before)
                        free_acc_post += (op.stats.accepted - a_before)
                    end
                end
                working_needs_sync = true
            end

            # 1b. Optional fixed-tree correlated MNRM CRN block on epi parameters (Hole 3B)
            if use_crn && has_epi && K_epi > 0
                if working_needs_sync
                    _sync_dag!(working_dag, current_dag)
                    working_needs_sync = false
                end

                _step_stage1_block!(rng, working_dag, epi_ops, cw_epi, K_epi, scan)

                work_tnd = working_dag.nodes[tn]::StochasticNode
                work_prior = work_tnd.last_dist::AbstractDualFidelityTreePrior
                prop_fp = mgp_input_fingerprint(work_prior, working_dag[tn])

                if prop_fp == curr_fp
                    current_dag, working_dag = working_dag, current_dag
                    working_needs_sync = true
                else
                    prop_surr_ll = work_tnd.logp
                    prop_seed = rand(rng, UInt64)
                    prop_exact_ll = exact_tree_logpdf_crn!(
                        work_prior, working_dag[tn], eval_cache, crn_rho, false, prop_seed, rng
                    )
                    if !in_burnin
                        crn_epi_prop_post += 1
                    end
                    logα_crn = if bridge_gamma == 0.0
                        0.0
                    elseif isfinite(prop_exact_ll) && isfinite(prop_surr_ll)
                        bridge_gamma * ((prop_exact_ll - curr_exact_ll) - (prop_surr_ll - curr_surr_ll))
                    else
                        -Inf
                    end
                    if isfinite(logα_crn) && (logα_crn >= 0.0 || log(rand(rng)) < logα_crn)
                        current_dag, working_dag = working_dag, current_dag
                        curr_exact_ll = prop_exact_ll
                        curr_surr_ll = prop_surr_ll
                        curr_fp = prop_fp
                        curr_seed = prop_seed
                        accept_exact_proposal!(eval_cache)
                        working_needs_sync = true
                        if !in_burnin
                            crn_epi_acc_post += 1
                        end
                    else
                        reject_exact_proposal!(eval_cache)
                        working_needs_sync = true
                    end
                end
            end

            # 2. Delayed-Acceptance block (2-level or 3-level multi-fidelity)
            if has_stage1
                if use_mid
                    # 3-level nested DA (Hole 3C):
                    # Gibbs-refresh mid-fidelity seed u1; run K_mid reversible inner DA steps
                    # targeting π₁(· | u₁); apply exact Christen–Fox Stage-2 correction against π₁(· | u₁).
                    u_mid = rand(rng, UInt64)
                    c_tnd_m = current_dag.nodes[tn]::StochasticNode
                    c_pr_m = c_tnd_m.last_dist::AbstractDualFidelityTreePrior
                    curr_mid_ll = mid_tree_logpdf!(c_pr_m, current_dag[tn], eval_cache, u_mid)

                    if !isfinite(curr_mid_ll)
                        # Identity proposal on {x : L̂₁(x; u₁) = 0} preserves exact detailed balance!
                        if !in_burnin
                            da_skipped_post += 1
                        end
                    else
                        _sync_dag!(mid_dag, current_dag)
                        mid_ll = curr_mid_ll
                        mid_surr_ll = curr_surr_ll
                        mid_fp = curr_fp

                        for _ in 1:K_mid
                            _sync_dag!(working_dag, mid_dag)
                            _step_stage1_block!(rng, working_dag, stage1_ops, cw_stage1, K_eff, scan)
                            w_tnd = working_dag.nodes[tn]::StochasticNode
                            w_pr = w_tnd.last_dist::AbstractDualFidelityTreePrior
                            z_fp = mgp_input_fingerprint(w_pr, working_dag[tn])

                            if z_fp == mid_fp
                                mid_dag, working_dag = working_dag, mid_dag
                            else
                                z_surr_ll = w_tnd.logp
                                z_mid_ll = mid_tree_logpdf!(w_pr, working_dag[tn], eval_cache, u_mid)
                                if !in_burnin
                                    mid_prop_post += 1
                                end
                                logα1 = if isfinite(z_mid_ll) && isfinite(z_surr_ll)
                                    (z_mid_ll - mid_ll) - (z_surr_ll - mid_surr_ll)
                                else
                                    -Inf
                                end
                                if isfinite(logα1) && (logα1 >= 0.0 || log(rand(rng)) < logα1)
                                    mid_dag, working_dag = working_dag, mid_dag
                                    mid_ll = z_mid_ll
                                    mid_surr_ll = z_surr_ll
                                    mid_fp = z_fp
                                    if !in_burnin
                                        mid_acc_post += 1
                                    end
                                end
                            end
                        end
                        working_needs_sync = true

                        if mid_fp == curr_fp
                            current_dag, mid_dag = mid_dag, current_dag
                            if !in_burnin
                                da_skipped_post += 1
                            end
                        else
                            m_tnd = mid_dag.nodes[tn]::StochasticNode
                            m_pr = m_tnd.last_dist::AbstractDualFidelityTreePrior
                            prop_seed = rand(rng, UInt64)
                            prop_exact_ll = use_crn ?
                                exact_tree_logpdf_crn!(m_pr, mid_dag[tn], eval_cache, crn_rho, true, prop_seed, rng) :
                                exact_tree_logpdf!(m_pr, mid_dag[tn], eval_cache, prop_seed)

                            if in_burnin
                                burnin_da_prop += 1
                            else
                                da_proposed_post += 1
                            end

                            # Exact outer Christen–Fox ratio against π₁(· | u₁) (tempered by bridge_gamma):
                            logα2 = if bridge_gamma == 0.0
                                -((mid_ll - curr_mid_ll) - (mid_surr_ll - curr_surr_ll))
                            elseif isfinite(prop_exact_ll)
                                bridge_gamma * ((prop_exact_ll - curr_exact_ll) - (mid_surr_ll - curr_surr_ll)) - ((mid_ll - curr_mid_ll) - (mid_surr_ll - curr_surr_ll))
                            else
                                -Inf
                            end

                            if isfinite(logα2) && (logα2 >= 0.0 || log(rand(rng)) < logα2)
                                current_dag, mid_dag = mid_dag, current_dag
                                curr_exact_ll = prop_exact_ll
                                curr_surr_ll = mid_surr_ll
                                curr_fp = mid_fp
                                curr_seed = prop_seed
                                accept_exact_proposal!(eval_cache)
                                if in_burnin
                                    burnin_da_acc += 1
                                else
                                    da_accepted_post += 1
                                end
                            else
                                reject_exact_proposal!(eval_cache)
                            end
                        end
                    end
                else
                    if working_needs_sync
                        _sync_dag!(working_dag, current_dag)
                        working_needs_sync = false
                    end

                    _step_stage1_block!(rng, working_dag, stage1_ops, cw_stage1, K_eff, scan)

                    work_tnd = working_dag.nodes[tn]::StochasticNode
                    work_prior = work_tnd.last_dist::AbstractDualFidelityTreePrior
                    prop_fp = mgp_input_fingerprint(work_prior, working_dag[tn])

                    if prop_fp == curr_fp
                        # Symmetric skip: MGP inputs unchanged => keep curr_exact_ll and accept working_dag
                        current_dag, working_dag = working_dag, current_dag
                        working_needs_sync = true
                        if !in_burnin
                            da_skipped_post += 1
                        end
                    else
                        prop_surr_ll = work_tnd.logp
                        prop_seed = rand(rng, UInt64)
                        prop_exact_ll = use_crn ?
                            exact_tree_logpdf_crn!(work_prior, working_dag[tn], eval_cache, crn_rho, true, prop_seed, rng) :
                            exact_tree_logpdf!(work_prior, working_dag[tn], eval_cache, prop_seed)

                        if in_burnin
                            burnin_da_prop += 1
                        else
                            da_proposed_post += 1
                        end

                        # Exact Christen–Fox endpoint ratio (tempered by bridge_gamma ∈ [0, 1]):
                        # log α₂ = bridge_gamma * [(log L̂₂(y, u*) - log L̂₂(x, u)) - (log p̃(y) - log p̃(x))]
                        logα2 = if bridge_gamma == 0.0
                            0.0
                        elseif isfinite(prop_exact_ll) && isfinite(prop_surr_ll)
                            bridge_gamma * ((prop_exact_ll - curr_exact_ll) - (prop_surr_ll - curr_surr_ll))
                        else
                            -Inf
                        end

                        if isfinite(logα2) && (logα2 >= 0.0 || log(rand(rng)) < logα2)
                            # ACCEPT: swap DAG pointers (O(1)) and update retained exact state
                            current_dag, working_dag = working_dag, current_dag
                            curr_exact_ll = prop_exact_ll
                            curr_surr_ll = prop_surr_ll
                            curr_fp = prop_fp
                            curr_seed = prop_seed
                            accept_exact_proposal!(eval_cache)
                            working_needs_sync = true
                            if in_burnin
                                burnin_da_acc += 1
                            else
                                da_accepted_post += 1
                            end
                        else
                            # REJECT: keep current_dag and retained exact state untouched
                            reject_exact_proposal!(eval_cache)
                            working_needs_sync = true
                        end
                    end
                end
            end

            # Optional cache determinism check
            if verify_cache
                # 1. Verify deterministic DAG cache matches fresh evaluation
                lj_inc = logjoint(current_dag)
                evaluate!(current_dag; force_full = true)
                lj_ref = logjoint(current_dag)
                if isfinite(lj_inc) && isfinite(lj_ref) && abs(lj_inc - lj_ref) > verify_tol * max(1.0, abs(lj_ref))
                    error("verify_cache DAG mismatch at iter $step_i: cached=$lj_inc vs fresh=$lj_ref")
                end
                # 2. Verify seeded PF / prefix-checkpoint / CRN determinism: full replay must match curr_exact_ll
                c_tnd = current_dag.nodes[tn]::StochasticNode
                c_pr = c_tnd.last_dist::AbstractDualFidelityTreePrior
                ll_re = verify_exact_determinism(c_pr, current_dag[tn], eval_cache, curr_seed)
                if abs(ll_re - curr_exact_ll) > verify_tol * max(1.0, abs(curr_exact_ll))
                    error("verify_cache PF determinism mismatch at iter $step_i: cached=$curr_exact_ll vs replayed=$ll_re")
                end
            end

            # 3. Record thinned post-burn-in sample (recording tempered target logp at bridge_gamma)
            if !in_burnin && ((step_i - burnin) % thin == 0)
                lp_surr = logprior(current_dag)
                ll_seq = current_dag.likelihood_beta == 0.0 ? 0.0 : loglikelihood(current_dag)
                tree_lp_targ = bridge_gamma == 0.0 ? curr_surr_ll :
                               ((1.0 - bridge_gamma) * curr_surr_ll + bridge_gamma * curr_exact_ll)
                lp_targ = lp_surr - curr_surr_ll + tree_lp_targ
                lj_targ = lp_targ + current_dag.likelihood_beta * ll_seq

                push!(iters, step_i)
                push!(lp_tr, lp_targ)
                push!(ll_tr, ll_seq)
                push!(lj_tr, lj_targ)
                for cn in c_names
                    push!(p_traces[cn], _copy_param_val(current_dag[cn]))
                end
                for tnm in t_names
                    push!(t_traces[tnm], copy(current_dag[tnm]))
                end
                push!(exact_ll_trace, curr_exact_ll)
                push!(surr_ll_trace, curr_surr_ll)
                push!(delta_trace, curr_exact_ll - curr_surr_ll)
            end
        end

        op_stats = Tuple{String, OperatorStats}[(operator_name(op), op.stats) for op in all_ops]
        if use_crn && has_epi
            push!(op_stats, ("CRNEpiBlock(K_epi=$K_epi,rho=$crn_rho)", OperatorStats(crn_epi_prop_post, crn_epi_acc_post)))
        end
        if use_mid
            push!(op_stats, ("DelayedAcceptanceMid(K_mid=$K_mid)", OperatorStats(mid_prop_post, mid_acc_post)))
        end
        push!(op_stats, ("DelayedAcceptanceStage2(K=$K_eff,$scan)", OperatorStats(da_proposed_post, da_accepted_post)))
        post = PhyloPosterior(iters, lp_tr, ll_tr, lj_tr, p_traces, t_traces, op_stats)

        s2_rate = da_proposed_post > 0 ? da_accepted_post / da_proposed_post : 1.0
        diag = MGPDADiagnostics(
            K_eff, scan, mode,
            da_proposed_post, da_accepted_post, da_skipped_post, s2_rate,
            free_prop_post, free_acc_post,
            exact_ll_trace, surr_ll_trace, delta_trace,
            mid_prop_post, mid_acc_post, crn_epi_prop_post, crn_epi_acc_post
        )
        return MGPResult(post, diag)
    finally
        if ignore_data
            dag.likelihood_beta = old_beta
        end
    end
end

# ------------------------------------------------------------------------------
# Architecture D: IS^2 / PSIS Surrogate Diagnostics & Gating
# ------------------------------------------------------------------------------

"""
    mgp_importance_diagnostics(post::PhyloPosterior, dag::ModelDAG;
                               tree_name=nothing, max_draws::Int=200,
                               rng::AbstractRNG=Random.default_rng()) -> NamedTuple

Evaluate exact vs. surrogate MGP log-likelihood discrepancies
`Δ_i = log L̂₂(x_i, u_i) - log p̃(x_i)` along thinned draws of a surrogate
`PhyloPosterior` (using `dag` with an [`AbstractDualFidelityTreePrior`](@ref)).

Returns a `NamedTuple` with:
- `deltas`: vector of finite `Δ_i`
- `exact_logliks`, `surrogate_logliks`: evaluated log-densities
- `tau2`: sample variance `Var(Δ)` (key DA efficiency statistic)
- `weights`: self-normalized importance weights
- `ess`: Kish effective sample size `1 / sum(w^2)`
- `pareto_k`: PSIS tail shape parameter `k̂` (via `_fit_gpd_k`)
- `n_failed`: count of draws where exact PF returned `-Inf`
- `recommendation`: `:reweighting_ok` (`k̂ < 0.7 && tau2 <= 1`),
  `:da_large_K` (`tau2 <= 5`), or `:da_small_K` (`tau2 > 5`)
"""
function mgp_importance_diagnostics(
    post::PhyloPosterior,
    dag::ModelDAG;
    tree_name::Union{Nothing, Symbol} = nothing,
    max_draws::Int = 200,
    rng::AbstractRNG = Random.default_rng()
)
    work = deepcopy(dag)
    evaluate!(work; force_full = true)
    tn = tree_name === nothing ? _find_dual_fidelity_tree_node(work) : tree_name
    tn !== nothing || throw(ArgumentError("No AbstractDualFidelityTreePrior tree node found in dag"))
    tnd = work.nodes[tn]::StochasticNode
    tnd.last_dist isa AbstractDualFidelityTreePrior ||
        throw(ArgumentError("Node :$tn does not have an AbstractDualFidelityTreePrior"))

    S_tot = nsamples(post)
    S_tot >= 5 || throw(ArgumentError("Need at least 5 posterior draws for importance diagnostics"))
    stride = max(1, cld(S_tot, max_draws))
    draw_idxs = collect(1:stride:S_tot)
    S = length(draw_idxs)

    c_names = [cn for cn in continuous_nodes(work) if haskey(post.params, cn)]
    eval_cache = make_exact_eval_cache(tnd.last_dist::AbstractDualFidelityTreePrior, work[tn])

    exact_lls = Vector{Float64}(undef, S)
    surr_lls = Vector{Float64}(undef, S)
    deltas = Vector{Float64}(undef, S)

    for (k, si) in enumerate(draw_idxs)
        for cn in c_names
            set_value!(work, cn, _copy_param_val(post.params[cn][si]))
        end
        if haskey(post.trees, tn)
            set_value!(work, tn, copy(post.trees[tn][si]))
        end
        evaluate!(work; skip_clamped = true)
        pr = (work.nodes[tn]::StochasticNode).last_dist::AbstractDualFidelityTreePrior
        tr = work[tn]
        s_ll = (work.nodes[tn]::StochasticNode).logp
        e_ll = exact_tree_logpdf!(pr, tr, eval_cache, rand(rng, UInt64))
        surr_lls[k] = s_ll
        exact_lls[k] = e_ll
        deltas[k] = (isfinite(e_ll) && isfinite(s_ll)) ? (e_ll - s_ll) : -Inf
    end

    finite_mask = isfinite.(deltas)
    n_failed = count(!, finite_mask)
    fin_deltas = deltas[finite_mask]
    if isempty(fin_deltas)
        return (
            deltas = deltas,
            exact_logliks = exact_lls,
            surrogate_logliks = surr_lls,
            tau2 = Inf,
            weights = zeros(Float64, S),
            ess = 0.0,
            pareto_k = Inf,
            n_failed = n_failed,
            recommendation = :da_small_K
        )
    end

    d_max = maximum(fin_deltas)
    w_raw = Float64[isfinite(d) ? exp(d - d_max) : 0.0 for d in deltas]
    w_sum = sum(w_raw)
    weights = w_sum > 0.0 ? (w_raw ./ w_sum) : zeros(Float64, S)
    ess = w_sum > 0.0 ? 1.0 / sum(abs2, weights) : 0.0
    tau2 = length(fin_deltas) >= 2 ? var(fin_deltas) : 0.0

    # PSIS Pareto k̂ on upper tail of log-weights (Vehtari et al. 2017)
    pareto_k = if length(fin_deltas) >= 10
        lw = fin_deltas .- d_max
        S_fin = length(lw)
        M = max(5, min(floor(Int, S_fin / 5), ceil(Int, 3.0 * sqrt(S_fin))))
        ord = sortperm(lw)
        cutoff = S_fin - M
        u = lw[ord[cutoff]]
        tail_vals = Float64[exp(lw[ord[cutoff + t]]) - exp(u) for t in 1:M]
        maximum(tail_vals) <= 0.0 ? 0.0 : _fit_gpd_k(tail_vals)[1]
    else
        NaN
    end

    rec = if n_failed == 0 && (isnan(pareto_k) || pareto_k < 0.7) && tau2 <= 1.0
        :reweighting_ok
    elseif tau2 <= 5.0
        :da_large_K
    else
        :da_small_K
    end

    return (
        deltas = deltas,
        exact_logliks = exact_lls,
        surrogate_logliks = surr_lls,
        tau2 = tau2,
        weights = weights,
        ess = ess,
        pareto_k = pareto_k,
        n_failed = n_failed,
        recommendation = rec
    )
end
