# ==============================================================================
# src/dag/dag.jl
# RevBayes-inspired Graphical Model DAG:
# - ConstantNode, DeterministicNode, StochasticNode, PhyloCTMC
# - ModelDAG with topological ordering, dirty propagation, O(1) rollback
# - Compiled ContinuousBlockLogDensity implementing LogDensityProblems.jl
# ==============================================================================

"""
    PhyloCTMC(tree, sub_model; rate_model = UniformRates(), clock = NoClock(),
              rate_multiplier = 1.0)

Phylogenetic continuous-time Markov chain distribution node over alignments.
Clamped to a [`SiteAlignment`](@ref) via `clamp!(dag, :seq, aln)` to evaluate
exact Felsenstein pruning log-likelihoods inside a [`ModelDAG`](@ref).
"""
struct PhyloCTMC{
    T<:AbstractPhyloTree,
    S<:AbstractSubstitutionModel,
    R<:AbstractRateModel,
    C<:AbstractClockModel,
    B<:AbstractLikelihoodBackend
}
    tree::T
    sub_model::S
    rate_model::R
    clock::C
    rate_multiplier::Float64
    backend::B
    coding::UInt8
    root_frequencies::Union{Nothing, Vector{Float64}}
    observation_error_prob::Float64
    observation_error_freqs::Union{Nothing, Vector{Float64}}
end

function PhyloCTMC(
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel;
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = (tree isa TimeTree ? StrictClock(1.0) : NoClock()),
    rate_multiplier::Real = 1.0,
    backend::AbstractLikelihoodBackend = NativeBackend(),
    coding = UInt8(0x00),
    root_frequencies::Union{Nothing, AbstractVector{<:Real}} = nothing,
    observation_error_prob::Real = 0.0,
    observation_error_freqs::Union{Nothing, AbstractVector{<:Real}} = nothing
)
    rate_multiplier > 0 || error("PhyloCTMC rate_multiplier must be > 0")
    c_mask = parse_coding(coding)
    rf = root_frequencies === nothing ? nothing : Float64.(root_frequencies)
    ef = observation_error_freqs === nothing ? nothing : Float64.(observation_error_freqs)
    return PhyloCTMC(tree, sub_model, rate_model, clock, Float64(rate_multiplier), backend,
                     c_mask, rf, Float64(observation_error_prob), ef)
end

@inline _is_standard_ctmc(d::PhyloCTMC)::Bool =
    d.coding == UInt8(0x00) && d.root_frequencies === nothing && d.observation_error_prob == 0.0

# ------------------------------------------------------------------------------
# DAG Nodes
# ------------------------------------------------------------------------------

abstract type AbstractDAGNode end

mutable struct ConstantNode <: AbstractDAGNode
    name::Symbol
    value::Any
    children::Vector{Symbol}
end

mutable struct DeterministicNode <: AbstractDAGNode
    name::Symbol
    fn::Function # dag -> new_value
    parents::Vector{Symbol}
    children::Vector{Symbol}
    value::Any
    saved_value::Any
    dirty::Bool
end

mutable struct StochasticNode <: AbstractDAGNode
    name::Symbol
    dist_fn::Function # dag -> Distribution | AbstractTreePrior | PhyloCTMC
    parents::Vector{Symbol}
    children::Vector{Symbol}
    value::Any
    saved_value::Any
    clamped::Bool
    fixed::Bool
    logp::Float64
    saved_logp::Float64
    dirty::Bool
    cache::Union{Nothing, AbstractLikelihoodCache}
    last_dist::Any
    saved_last_dist::Any
end

# Never share a raw BEAGLE C instance handle across deepcopy(dag) (e.g. inside sample_mcmc):
# clear the BEAGLE cache slot on copied StochasticNodes so each chain allocates its own BEAGLE instance!
function Base.deepcopy_internal(nd::StochasticNode, stackdict::IdDict)
    if haskey(stackdict, nd)
        return stackdict[nd]
    end
    new_cache = nd.cache isa BeagleTreeLikelihoodCache ? nothing : Base.deepcopy_internal(nd.cache, stackdict)
    cp_dist = Base.deepcopy_internal(nd.last_dist, stackdict)
    cp = StochasticNode(
        nd.name,
        nd.dist_fn,
        Base.deepcopy_internal(nd.parents, stackdict),
        Base.deepcopy_internal(nd.children, stackdict),
        Base.deepcopy_internal(nd.value, stackdict),
        Base.deepcopy_internal(nd.saved_value, stackdict),
        nd.clamped,
        nd.fixed,
        nd.logp,
        nd.saved_logp,
        nd.dirty || (nd.cache isa BeagleTreeLikelihoodCache),
        new_cache,
        cp_dist,
        cp_dist
    )
    stackdict[nd] = cp
    return cp
end

# ------------------------------------------------------------------------------
# ModelDAG
# ------------------------------------------------------------------------------

"""
    ModelDAG

Directed acyclic graphical model representing a complete phylogenetic analysis
(parameters, deterministic transformations, tree priors, clocks, and one or more
clamped `PhyloCTMC` sequence partitions).

Supports dirty-set propagation, `checkpoint!` / `rollback!` for zero-overhead
MCMC accept/reject, and compilation to `LogDensityProblems.jl` continuous blocks.
"""
mutable struct ModelDAG
    nodes::Dict{Symbol, AbstractDAGNode}
    order::Vector{Symbol}
    descendants::Dict{Symbol, Vector{Symbol}}
    dirty_log::Vector{Symbol} # nodes touched since last checkpoint
    likelihood_beta::Float64  # inverse temperature β ∈ [0, 1] (1.0 = exact posterior)
    # Cached concrete node references (eliminates Dict lookups on MCMC hot path)
    ordered_nodes::Vector{AbstractDAGNode}
    prior_nodes::Vector{StochasticNode}
    clamped_nodes::Vector{StochasticNode}
    descendant_nodes::Dict{Symbol, Vector{AbstractDAGNode}}
    has_det_desc::Dict{Symbol, Bool}
    parent_idxs::Vector{Vector{Int}}
    recomputed_buf::BitVector
end

ModelDAG() = ModelDAG(
    Dict{Symbol, AbstractDAGNode}(),
    Symbol[],
    Dict{Symbol, Vector{Symbol}}(),
    Symbol[],
    1.0,
    AbstractDAGNode[],
    StochasticNode[],
    StochasticNode[],
    Dict{Symbol, Vector{AbstractDAGNode}}(),
    Dict{Symbol, Bool}(),
    Vector{Int}[],
    BitVector()
)

Base.getindex(dag::ModelDAG, name::Symbol) = dag.nodes[name].value
Base.haskey(dag::ModelDAG, name::Symbol) = haskey(dag.nodes, name)

function _register_children!(dag::ModelDAG, child::Symbol, parents::Vector{Symbol})
    for p in parents
        haskey(dag.nodes, p) || error("Parent node :$p must be defined before child :$child")
        if !(child in dag.nodes[p].children)
            push!(dag.nodes[p].children, child)
        end
    end
end

function add_constant!(dag::ModelDAG, name::Symbol, val)
    haskey(dag.nodes, name) && error("Node :$name already exists in ModelDAG")
    dag.nodes[name] = ConstantNode(name, val, Symbol[])
    push!(dag.order, name)
    _rebuild_descendants!(dag)
    return dag
end

function add_deterministic!(dag::ModelDAG, name::Symbol, parents::Vector{Symbol}, fn::Function)
    haskey(dag.nodes, name) && error("Node :$name already exists in ModelDAG")
    val = fn(dag)
    node = DeterministicNode(name, fn, copy(parents), Symbol[], val, val, false)
    dag.nodes[name] = node
    push!(dag.order, name)
    _register_children!(dag, name, parents)
    _rebuild_descendants!(dag)
    return dag
end

function add_stochastic!(
    dag::ModelDAG,
    name::Symbol,
    parents::Vector{Symbol},
    dist_fn::Function;
    init = nothing,
    fixed::Bool = false
)
    haskey(dag.nodes, name) && error("Node :$name already exists in ModelDAG")
    dist = dist_fn(dag)
    val = if init !== nothing
        init isa AbstractPhyloTree ? copy(init) : deepcopy(init)
    elseif dist isa PhyloCTMC || dist isa PhyloContinuousTrait
        nothing
    elseif dist isa Distribution
        _default_init(dist)
    else
        error("Stochastic node :$name with distribution $(typeof(dist)) requires an `init` value")
    end
    saved = val isa AbstractPhyloTree ? copy(val) : deepcopy(val)
    node = StochasticNode(name, dist_fn, copy(parents), Symbol[], val, saved, false, fixed, 0.0, 0.0, true, nothing, dist, dist)
    dag.nodes[name] = node
    push!(dag.order, name)
    _register_children!(dag, name, parents)
    _rebuild_descendants!(dag)
    return dag
end

function _default_init(d::Distribution)
    if d isa Dirichlet
        a = d.alpha
        return a ./ sum(a)
    elseif d isa UnivariateDistribution
        m = try
            mean(d)
        catch
            median(d)
        end
        return isfinite(m) ? Float64(m) : 1.0
    else
        return rand(d)
    end
end

function _rebuild_cached_lists!(dag::ModelDAG)
    empty!(dag.ordered_nodes)
    empty!(dag.prior_nodes)
    empty!(dag.clamped_nodes)
    for name in dag.order
        nd = dag.nodes[name]
        push!(dag.ordered_nodes, nd)
        if nd isa StochasticNode
            if nd.clamped
                push!(dag.clamped_nodes, nd)
            else
                push!(dag.prior_nodes, nd)
            end
        end
    end
    empty!(dag.descendant_nodes)
    empty!(dag.has_det_desc)
    for (name, dsyms) in dag.descendants
        dnds = AbstractDAGNode[dag.nodes[d] for d in dsyms]
        dag.descendant_nodes[name] = dnds
        dag.has_det_desc[name] = any(x -> x isa DeterministicNode, dnds)
    end
    pos_map = Dict{Symbol, Int}(name => i for (i, name) in enumerate(dag.order))
    empty!(dag.parent_idxs)
    for nd in dag.ordered_nodes
        if nd isa DeterministicNode || nd isa StochasticNode
            push!(dag.parent_idxs, Int[pos_map[p] for p in nd.parents])
        else
            push!(dag.parent_idxs, Int[])
        end
    end
    resize!(dag.recomputed_buf, length(dag.ordered_nodes))
    fill!(dag.recomputed_buf, false)
    return dag
end

function _rebuild_descendants!(dag::ModelDAG)
    empty!(dag.descendants)
    order_pos = Dict(n => i for (i, n) in enumerate(dag.order))
    for name in dag.order
        # Markov-blanket value-propagation descendants:
        # Changing `name`'s value affects its direct children; traverse further ONLY
        # through DeterministicNodes (a downstream StochasticNode's logp changes,
        # NOT its sampled value, so its own children are unaffected!).
        visited = Set{Symbol}()
        stack = copy(dag.nodes[name].children)
        while !isempty(stack)
            u = pop!(stack)
            if !(u in visited)
                push!(visited, u)
                if dag.nodes[u] isa DeterministicNode
                    for c in dag.nodes[u].children
                        push!(stack, c)
                    end
                end
            end
        end
        desc = collect(visited)
        sort!(desc; by = s -> order_pos[s])
        dag.descendants[name] = desc
    end
    _rebuild_cached_lists!(dag)
    return dag
end

"""
    clamp!(dag::ModelDAG, name::Symbol, data)

Bind observed data (such as a [`SiteAlignment`](@ref)) to stochastic node `name`.
For `PhyloCTMC` nodes, pre-allocates the [`TreeLikelihoodCache`](@ref).
"""
function Base.clamp!(dag::ModelDAG, name::Symbol, data)
    haskey(dag.nodes, name) || error("Node :$name not found in ModelDAG")
    node = dag.nodes[name]
    node isa StochasticNode || error("Only StochasticNode can be clamped (got $(typeof(node)))")
    node.value = data
    node.saved_value = data
    node.clamped = true
    node.dirty = true
    dist = node.dist_fn(dag)
    node.last_dist = dist
    if dist isa PhyloCTMC && data isa SiteAlignment
        # Clear any stale cache so evaluate! allocates with scaled rate_model and forces initial full pruning
        node.cache = nothing
    end
    _rebuild_cached_lists!(dag)
    evaluate!(dag)
    return dag
end

"""Mark `name` and all of its topological descendants dirty."""
function mark_node_dirty!(dag::ModelDAG, name::Symbol)
    nd = dag.nodes[name]
    if !(nd isa ConstantNode)
        nd.dirty = true
    end
    @inbounds for dnd in dag.descendant_nodes[name]
        if !(dnd isa ConstantNode)
            dnd.dirty = true
        end
    end
    return dag
end

"""Set the value of stochastic node `name` and mark all dependent nodes dirty."""
function set_value!(dag::ModelDAG, name::Symbol, val)
    nd = dag.nodes[name]
    nd isa StochasticNode || error("Cannot set_value! on non-stochastic node :$name")
    nd.clamped && error("Cannot modify clamped observed node :$name")
    nd.value = val
    mark_node_dirty!(dag, name)
    return dag
end

function _eval_stochastic_logp(
    nd::StochasticNode,
    dag::ModelDAG;
    force_full::Bool = false,
    allow_unchanged_skip::Bool = false
)::Float64
    old_dist = nd.last_dist
    dist = nd.dist_fn(dag)
    nd.last_dist = dist
    val = nd.value
    if dist isa PhyloCTMC
        val === nothing && return 0.0
        val isa SiteAlignment || error("PhyloCTMC node :$(nd.name) must be clamped to a SiteAlignment")
        # M3a: Zero-pruning invariance check for pure UncorrelatedRelaxedClock hyperparameter
        # updates (e.g., ucld_mean / ucld_stdev). When tree, sub_model, rate_model,
        # rate_multiplier, and clock.branch_rates are all strictly unchanged, sequence logL is invariant.
        if allow_unchanged_skip && nd.cache !== nothing && old_dist isa PhyloCTMC &&
           dist.tree === old_dist.tree && !any(dist.tree.dirty) &&
           dist.sub_model === old_dist.sub_model &&
           dist.rate_model === old_dist.rate_model &&
           dist.rate_multiplier == old_dist.rate_multiplier &&
           dist.clock isa UncorrelatedRelaxedClock && old_dist.clock isa UncorrelatedRelaxedClock &&
           dist.clock.branch_rates == old_dist.clock.branch_rates &&
           isfinite(nd.logp)
            return nd.logp
        end
        rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
        if !_is_standard_ctmc(dist)
            return ascertainment_loglikelihood(
                val, dist.tree, dist.sub_model, rm, dist.clock;
                coding = dist.coding,
                root_frequencies = dist.root_frequencies,
                observation_error_prob = dist.observation_error_prob,
                observation_error_freqs = dist.observation_error_freqs
            )
        end
        nc_needed = effective_ncategories(dist.sub_model, rm)
        if nd.cache === nothing || nd.cache.ncats != nc_needed
            nd.cache = make_likelihood_cache(dist.backend, val, dist.tree, dist.sub_model, rm)
            force_full = true
        elseif force_full && allow_unchanged_skip && old_dist isa PhyloCTMC &&
               dist.tree === old_dist.tree && !any(dist.tree.dirty) &&
               dist.sub_model isa MixtureSubstitutionModel && old_dist.sub_model isa MixtureSubstitutionModel &&
               dist.rate_model == old_dist.rate_model &&
               dist.rate_multiplier == old_dist.rate_multiplier &&
               dist.clock == old_dist.clock &&
               nd.cache.partials_valid
            # Root-only invalidation: when ONLY MixtureSubstitutionModel weights changed,
            # _model_fingerprint(sub_model, rates) is unchanged so tree_loglikelihood! skips
            # internal node pruning and runs only the O(npatterns) root contraction!
            force_full = false
        end
        # Check if any non-tree parent (Q, site_rates, clock) changed -> force full pruning
        return tree_loglikelihood!(nd.cache, dist.tree, dist.sub_model, rm, dist.clock; force_full=force_full)
    elseif dist isa PhyloContinuousTrait
        val === nothing && return 0.0
        val isa ContinuousTraitData || error("PhyloContinuousTrait node :$(nd.name) must be clamped to a ContinuousTraitData")
        return Float64(continuous_trait_loglikelihood(dist.tree, val, dist.model; clock = dist.clock))
    elseif dist isa AbstractTreePrior
        return tree_logpdf(dist, val)
    elseif dist isa Distribution
        return Float64(logpdf(dist, val))
    else
        error("Unsupported distribution type $(typeof(dist)) on node :$(nd.name)")
    end
end

"""
    evaluate!(dag::ModelDAG; force_full::Bool = false)

Recompute only dirty deterministic nodes and dirty stochastic log-densities in
topological order.
"""
function evaluate!(dag::ModelDAG; force_full::Bool = false, skip_clamped::Bool = false)
    # Multi-partition guard: if multiple dirty PhyloCTMC nodes share a tree, preserve
    # `tree.dirty` across all of them so partition 1 clearing `tree.dirty` does not skip partitions 2..K.
    saved_tree_dirty = nothing
    ordered = dag.ordered_nodes
    pidxs = dag.parent_idxs
    recomp = dag.recomputed_buf
    n_ord = length(ordered)
    length(recomp) == n_ord || resize!(recomp, n_ord)
    fill!(recomp, false)

    @inbounds for i in 1:n_ord
        nd = ordered[i]
        if nd isa DeterministicNode
            if force_full || nd.dirty
                nd.value = nd.fn(dag)
                nd.dirty = false
                recomp[i] = true
            end
        elseif nd isa StochasticNode
            if force_full || nd.dirty
                if skip_clamped && nd.clamped && (nd.last_dist isa PhyloCTMC || nd.last_dist isa PhyloContinuousTrait)
                    nd.dirty = true
                    nd.cache !== nothing && _invalidate_cache_partials!(nd.cache)
                    continue
                end
                ctmc_force = force_full
                if nd.last_dist isa PhyloCTMC
                    tr_p = nd.last_dist.tree
                    if saved_tree_dirty === nothing
                        saved_tree_dirty = Dict{UInt, BitVector}(objectid(tr_p) => copy(tr_p.dirty))
                    elseif haskey(saved_tree_dirty, objectid(tr_p))
                        copyto!(tr_p.dirty, saved_tree_dirty[objectid(tr_p)])
                    else
                        saved_tree_dirty[objectid(tr_p)] = copy(tr_p.dirty)
                    end
                    if !ctmc_force
                        for pi in pidxs[i]
                            if recomp[pi] && !(ordered[pi].value isa AbstractPhyloTree)
                                ctmc_force = true
                                break
                            end
                        end
                    end
                end
                nd.logp = _eval_stochastic_logp(nd, dag; force_full=ctmc_force, allow_unchanged_skip=!force_full)
                nd.dirty = false
                recomp[i] = true
            end
        end
    end
    return dag
end

# Concrete function barrier for cached PhyloCTMC tree-move evaluation (0 allocations!)
@inline function _eval_cached_ctmc!(
    cache::C,
    dist::PhyloCTMC{T, S, R, K, B};
    force_full::Bool = false
)::Float64 where {C<:AbstractLikelihoodCache, T, S, R, K, B}
    rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
    return tree_loglikelihood!(cache, dist.tree, dist.sub_model, rm, dist.clock; force_full = force_full)
end

"""Fast incremental evaluation when ONLY a tree node mutated in-place (zero allocations, preserves pruning cache!)."""
function evaluate_tree_move!(dag::ModelDAG, tree_name::Symbol)
    tnd = dag.nodes[tree_name]::StochasticNode
    tr = tnd.value
    # Recompute tree prior without calling dist_fn(dag) when parents didn't change
    t_dist = tnd.last_dist
    if t_dist isa AbstractTreePrior
        tnd.logp = tree_logpdf(t_dist, tr)
    else
        tnd.logp = _eval_stochastic_logp(tnd, dag; force_full = false)
    end
    tnd.dirty = false

    has_det = dag.has_det_desc[tree_name]
    dnds = dag.descendant_nodes[tree_name]
    # Multi-partition guard: each `tree_loglikelihood!` clears `tr.dirty` at the end.
    # When >= 2 PhyloCTMC partitions share `tr`, preserve `tr.dirty` across all partitions
    # so partitions 2..K prune the exact same dirty nodes instead of returning stale logL!
    n_ctmc = 0
    @inbounds for dnd in dnds
        if dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC && dnd.last_dist.tree === tr
            n_ctmc += 1
        end
    end
    saved_dirty = (n_ctmc >= 2 && tr isa AbstractPhyloTree) ? copy(tr.dirty) : nothing
    seen_ctmc = 0

    @inbounds for dnd in dnds
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag)
            dnd.dirty = false
        elseif dnd isa StochasticNode
            if dnd.clamped && dag.likelihood_beta == 0.0 && (dnd.last_dist isa PhyloCTMC || dnd.last_dist isa PhyloContinuousTrait)
                dnd.dirty = true
                dnd.cache !== nothing && _invalidate_cache_partials!(dnd.cache)
            elseif !has_det && dnd.cache !== nothing && dnd.last_dist isa PhyloCTMC && dnd.last_dist.tree === tr
                if saved_dirty !== nothing && seen_ctmc > 0
                    copyto!(tr.dirty, saved_dirty)
                end
                dnd.logp = _eval_cached_ctmc!(dnd.cache, dnd.last_dist; force_full = false)
                seen_ctmc += 1
                dnd.dirty = false
            else
                if saved_dirty !== nothing && dnd.last_dist isa PhyloCTMC && dnd.last_dist.tree === tr && seen_ctmc > 0
                    copyto!(tr.dirty, saved_dirty)
                end
                dnd.logp = _eval_stochastic_logp(dnd, dag; force_full = false)
                if dnd.last_dist isa PhyloCTMC && dnd.last_dist.tree === tr
                    seen_ctmc += 1
                end
                dnd.dirty = false
            end
        end
    end
    return dag
end

"""Fast check whether a tree-only operator can use O(1) local checkpoint/rollback."""
@inline function _can_fast_tree_local(dag::ModelDAG, tree_name::Symbol)::Bool
    return !dag.has_det_desc[tree_name]
end

"""O(1) local checkpoint for tree-only moves (saves logps + pruning cache slots, skips full-tree copy!)."""
@inline function _checkpoint_tree_local!(dag::ModelDAG, tree_name::Symbol)
    tnd = dag.nodes[tree_name]::StochasticNode
    tnd.saved_logp = tnd.logp
    tnd.saved_last_dist = tnd.last_dist
    dnds = dag.descendant_nodes[tree_name]
    @inbounds for dnd in dnds
        if dnd isa StochasticNode
            dnd.saved_logp = dnd.logp
            dnd.saved_last_dist = dnd.last_dist
            if dnd.cache !== nothing
                checkpoint_cache!(dnd.cache)
            end
        end
    end
    return nothing
end

"""O(1) local rollback for tree-only moves (restores logps + pruning cache slots; caller restores tree edits!)."""
@inline function _rollback_tree_local!(dag::ModelDAG, tree_name::Symbol)
    tnd = dag.nodes[tree_name]::StochasticNode
    tnd.logp = tnd.saved_logp
    tnd.last_dist = tnd.saved_last_dist
    tnd.dirty = false
    dnds = dag.descendant_nodes[tree_name]
    @inbounds for dnd in dnds
        if dnd isa StochasticNode
            dnd.logp = dnd.saved_logp
            dnd.last_dist = dnd.saved_last_dist
            dnd.dirty = false
            if dnd.cache !== nothing
                rollback_cache!(dnd.cache)
            end
        end
    end
    return nothing
end

@inline function _any_dirty(dag::ModelDAG)::Bool
    @inbounds for nd in dag.ordered_nodes
        if nd isa StochasticNode
            nd.dirty && return true
        elseif nd isa DeterministicNode
            nd.dirty && return true
        end
    end
    return false
end

"""Sum of log-prior densities across all unclamped stochastic nodes."""
function logprior(dag::ModelDAG)::Float64
    _any_dirty(dag) && evaluate!(dag)
    lp = 0.0
    @inbounds for nd in dag.prior_nodes
        lp += nd.logp
        isfinite(lp) || return -Inf
    end
    return lp
end

"""Sum of log-likelihoods across all clamped observed nodes."""
function Distributions.loglikelihood(dag::ModelDAG)::Float64
    _any_dirty(dag) && evaluate!(dag)
    ll = 0.0
    @inbounds for nd in dag.clamped_nodes
        ll += nd.logp
        isfinite(ll) || return -Inf
    end
    return ll
end

"""Total tempered log joint density `logprior(dag) + likelihood_beta * loglikelihood(dag)`."""
function logjoint(dag::ModelDAG)::Float64
    beta = dag.likelihood_beta
    if beta == 0.0
        _any_dirty(dag) && evaluate!(dag; skip_clamped = true)
        lp = 0.0
        @inbounds for nd in dag.prior_nodes
            lp += nd.logp
            isfinite(lp) || return -Inf
        end
        return lp
    end
    _any_dirty(dag) && evaluate!(dag)
    lp = 0.0
    @inbounds for nd in dag.prior_nodes
        lp += nd.logp
        isfinite(lp) || return -Inf
    end
    ll = 0.0
    @inbounds for nd in dag.clamped_nodes
        ll += nd.logp
        isfinite(ll) || return -Inf
    end
    return lp + beta * ll
end

"""Scoped checkpoint for a single non-tree stochastic node and its Markov-blanket descendants (zero TimeTree copy!)."""
function _checkpoint_node!(dag::ModelDAG, sym::Symbol)
    nd = dag.nodes[sym]::StochasticNode
    nd.saved_logp = nd.logp
    nd.saved_last_dist = nd.last_dist
    if !nd.clamped
        if nd.value isa AbstractArray
            if nd.saved_value isa AbstractArray && size(nd.saved_value) == size(nd.value)
                copyto!(nd.saved_value, nd.value)
            else
                nd.saved_value = copy(nd.value)
            end
        else
            nd.saved_value = nd.value
        end
    end
    @inbounds for dnd in dag.descendant_nodes[sym]
        if dnd isa DeterministicNode
            dnd.saved_value = dnd.value
        elseif dnd isa StochasticNode
            dnd.saved_logp = dnd.logp
            dnd.saved_last_dist = dnd.last_dist
            if dnd.cache !== nothing
                checkpoint_cache!(dnd.cache)
            end
        end
    end
    return dag
end

"""Scoped rollback matching `_checkpoint_node!(dag, sym)` (zero TimeTree copy!)."""
function _rollback_node!(dag::ModelDAG, sym::Symbol)
    nd = dag.nodes[sym]::StochasticNode
    nd.logp = nd.saved_logp
    nd.last_dist = nd.saved_last_dist
    nd.dirty = false
    if !nd.clamped
        if nd.value isa AbstractArray && nd.saved_value isa AbstractArray && size(nd.value) == size(nd.saved_value)
            copyto!(nd.value, nd.saved_value)
        else
            nd.value = nd.saved_value
        end
    end
    @inbounds for dnd in dag.descendant_nodes[sym]
        if dnd isa DeterministicNode
            dnd.value = dnd.saved_value
            dnd.dirty = false
        elseif dnd isa StochasticNode
            dnd.logp = dnd.saved_logp
            dnd.last_dist = dnd.saved_last_dist
            dnd.dirty = false
            if dnd.cache !== nothing
                rollback_cache!(dnd.cache)
            end
        end
    end
    return dag
end

"""Save current DAG state (values, logps, trees, and pruning cache slots) for MCMC rollback."""
function checkpoint!(dag::ModelDAG)
    @inbounds for nd in dag.ordered_nodes
        if nd isa DeterministicNode
            nd.saved_value = nd.value
        elseif nd isa StochasticNode
            nd.saved_logp = nd.logp
            nd.saved_last_dist = nd.last_dist
            if !nd.clamped
                if nd.value isa AbstractPhyloTree
                    copy_into!(nd.saved_value, nd.value)
                elseif nd.value isa AbstractArray
                    if nd.saved_value isa AbstractArray && size(nd.saved_value) == size(nd.value)
                        copyto!(nd.saved_value, nd.value)
                    else
                        nd.saved_value = copy(nd.value)
                    end
                else
                    nd.saved_value = nd.value
                end
            end
            if nd.cache !== nothing
                checkpoint_cache!(nd.cache)
            end
        end
    end
    return dag
end

"""Restore DAG state saved by [`checkpoint!`](@ref) in O(1) for rejected MCMC proposals."""
function rollback!(dag::ModelDAG)
    @inbounds for nd in dag.ordered_nodes
        if nd isa DeterministicNode
            nd.value = nd.saved_value
            nd.dirty = false
        elseif nd isa StochasticNode
            nd.logp = nd.saved_logp
            nd.last_dist = nd.saved_last_dist
            nd.dirty = false
            if !nd.clamped
                if nd.value isa AbstractPhyloTree
                    copy_into!(nd.value, nd.saved_value)
                elseif nd.value isa AbstractArray && nd.saved_value isa AbstractArray && size(nd.value) == size(nd.saved_value)
                    copyto!(nd.value, nd.saved_value)
                else
                    nd.value = nd.saved_value
                end
            end
            if nd.cache !== nothing
                rollback_cache!(nd.cache)
            end
        end
    end
    return dag
end

"""Invalidate cached partials on all clamped `PhyloCTMC` nodes after multi-evaluation rollback."""
function _invalidate_ctmc_partials!(dag::ModelDAG)
    @inbounds for nd in dag.clamped_nodes
        if nd.cache !== nothing
            _invalidate_cache_partials!(nd.cache)
        end
    end
    return dag
end

function tree_nodes(dag::ModelDAG)
    return [n for n in dag.order if dag.nodes[n] isa StochasticNode && !dag.nodes[n].clamped && !dag.nodes[n].fixed && dag.nodes[n].value isa AbstractPhyloTree]
end

function continuous_nodes(dag::ModelDAG)
    return [n for n in dag.order if dag.nodes[n] isa StochasticNode && !dag.nodes[n].clamped && !dag.nodes[n].fixed && !(dag.nodes[n].value isa AbstractPhyloTree)]
end

function observed_nodes(dag::ModelDAG)
    return [n for n in dag.order if dag.nodes[n] isa StochasticNode && dag.nodes[n].clamped]
end

# ------------------------------------------------------------------------------
# Compiled Continuous Block implementing LogDensityProblems.jl
# ------------------------------------------------------------------------------

struct _BlockParamSpec
    name::Symbol
    kind::Symbol # :continuous | :unrooted_branches | :timetree_heights
    bijector::AbstractBijector
    offset::Int
    dim::Int
end

"""
    ContinuousBlockLogDensity

Compiled `LogDensityProblems.jl`-compatible target wrapping a subset of
unconstrained continuous parameters (scalars, simplexes, positive vectors,
`UnrootedTree` branch lengths, and/or `TimeTree` ordered internal heights) of a
[`ModelDAG`](@ref).

Supports both Bayesian posterior mode (`include_prior=true, include_jacobian=true`
for HMC/NUTS) and ML/MAP optimization (`include_jacobian=false`). Uses \$O(N)\$
analytical pruning gradients for tree branches/heights combined with central
finite-difference gradients for low-dimensional substitution/prior parameters.
"""
mutable struct ContinuousBlockLogDensity
    dag::ModelDAG
    specs::Vector{_BlockParamSpec}
    dim::Int
    include_prior::Bool
    include_jacobian::Bool
    fd_eps::Float64
    # Precomputed static dependency tables (zero per-eval discovery/allocations!)
    has_continuous::Bool
    clamped_ctmcs::Vector{StochasticNode}
    clamped_ctmc_is_mix::BitVector
    clamped_other::Vector{StochasticNode}
    ad_prior_specs::Vector{_BlockParamSpec}
    ad_prior_mask::BitVector
    ad_prior_touched_dets::Vector{DeterministicNode}
    ad_prior_touched_stochs::Vector{StochasticNode}
    ad_prior_local_offs::Vector{Int}
    ad_prior_z_buf::Vector{Float64}
    ad_prior_g_buf::Vector{Float64}
    spec_nodes::Vector{StochasticNode}
    spec_dep_ctmc_idxs::Vector{Vector{Int}}
    spec_dep_mix::BitVector
    spec_dep_priors::Vector{Vector{StochasticNode}}
    spec_dep_dets::Vector{Vector{DeterministicNode}}
    # Reusable scratch buffers
    z_work::Vector{Float64}
    z_work_valid::Bool
    ctmc_adjoints::Vector{Union{Nothing, FullLikelihoodAdjoint}}
    ctmc_branch_grads::Vector{Vector{Float64}}
    tree_prior_nodes::Vector{StochasticNode}
    tree_prior_node_to_idx::Dict{Symbol, Int}
    tree_prior_adjoints::Vector{Any}
    tree_prior_grad_h::Vector{Vector{Float64}}
    tree_grad_buf::Vector{Float64}
    subs_buf::Vector{Float64}
    # Non-centered parameterization (NCP) for hierarchical LogNormal BranchRatePrior
    # and tree-structured Thorne-Kishino AutocorrelatedBMClockPrior nodes
    ncp_br_mask::BitVector
    ncp_br_kind::Vector{Symbol}   # :none, :ucln, or :abm
    ncp_br_node_to_spec_idx::Dict{Symbol, Int}
    ncp_anc_dets::Vector{Vector{DeterministicNode}}
    ncp_r_bufs::Vector{Vector{Float64}}
    spec_dep_ncp_idxs::Vector{Vector{Int}}
end

# Fast stack-based preorder traversal of non-root nodes for ABMClock NCP
function _abm_preorder_nonroot(tr::AbstractPhyloTree)::Vector{Int}
    r = root_node(tr)
    ntot = ntotal_nodes(tr)
    order = Vector{Int}(undef, ntot - 1)
    stack = Int[]
    sizehint!(stack, ntot)
    for ch in tr.children[r]
        push!(stack, ch)
    end
    idx = 0
    while !isempty(stack)
        u = pop!(stack)
        idx += 1
        order[idx] = u
        for ch in tr.children[u]
            push!(stack, ch)
        end
    end
    return order
end

# Exact preorder decode of ABMClock NCP increments z -> r_buf, returning (lj_br, clamped)
function _abm_ncp_decode!(
    r_buf::Vector{Float64},
    abm::AutocorrelatedBMClockPrior,
    bj::BranchRateBijector,
    z_vec::AbstractVector{Float64},
    offset::Int
)::Tuple{Float64, Bool}
    tr = abm.tree
    r = root_node(tr)
    ntot = bj.ntot
    rr = Float64(ForwardDiff.value(abm.root_rate))
    σ = Float64(ForwardDiff.value(abm.sigma))
    (isfinite(rr) && rr > 0.0 && isfinite(σ) && σ > 0.0) || return -Inf, false
    r_buf[r] = 1.0
    log_rr = log(rr)
    log_σ = log(σ)
    c_drift = abm.log_mean_drift ? (0.5 * σ * σ) : 0.0
    log_r_arr = Vector{Float64}(undef, ntot)
    log_r_arr[r] = log_rr
    lj_br = 0.0
    clamped = false
    for u in _abm_preorder_nonroot(tr)
        dt = Float64(tr.branch_length[u])
        dt > 0.0 || return -Inf, false
        par = tr.parent[u]
        slot = u < r ? (u - 1) : (u - 2)
        zu = z_vec[offset + slot]
        raw = log_r_arr[par] - c_drift * dt + σ * sqrt(dt) * zu
        if raw < -40.0 || raw > 20.0
            clamped = true
            log_ru = clamp(raw, -40.0, 20.0)
        else
            log_ru = raw
        end
        log_r_arr[u] = log_ru
        r_buf[u] = exp(log_ru)
        lj_br += log_ru + log_σ + 0.5 * log(dt)
    end
    return lj_br, clamped
end

# Concrete function barriers eliminating dynamic dispatch inside O(N) gradient loops
function _accumulate_unrooted_branch_prior_grad!(
    total_gb::Vector{Float64},
    bp::D,
    tr::UnrootedTree,
    r::Int
) where {D<:UnivariateDistribution}
    ntot = ntotal_nodes(tr)
    @inbounds for u in 1:ntot
        u == r && continue
        b = tr.branch_length[u]
        total_gb[u] += ForwardDiff.derivative(x -> logpdf(bp, x), b)
    end
    return total_gb
end

function _accumulate_height_grad_from_clock!(
    total_gh::Vector{Float64},
    gs::Vector{Float64},
    clock::C,
    tr::TimeTree,
    beta::Float64
) where {C<:AbstractClockModel}
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    rates = clock isa LocalClock ? effective_branch_rates(clock, tr) : nothing
    is_abm = clock isa AutocorrelatedBMClock
    @inbounds for u in (tr.ntips + 1):ntot
        g = 0.0
        for c in tr.children[u]
            rc = rates !== nothing ? rates[c] : (is_abm ? Float64(branch_rate(clock, c, tr)) : branch_rate(clock, c))
            g += rc * gs[c]
        end
        if u != r
            ru = rates !== nothing ? rates[u] : (is_abm ? Float64(branch_rate(clock, u, tr)) : branch_rate(clock, u))
            g -= ru * gs[u]
        end
        total_gh[u] += beta * g
    end
    return total_gh
end

# Exact O(N) analytical gradient for BranchRatePrior feeding UncorrelatedRelaxedClock / AutocorrelatedBMClock
# Supports both centered (z_u = log r_u) and non-centered (z_u = (log r_u - μ) / σ) coordinates!
function _try_branch_rate_analytical_grad!(
    grad::Vector{Float64},
    p::ContinuousBlockLogDensity,
    si::Int,
    sp::_BlockParamSpec,
    sp_nd::StochasticNode,
    z_work::Vector{Float64},
    dep_cidxs::Vector{Int},
    dep_priors::Vector{StochasticNode},
    beta::Float64
)::Bool
    (sp.bijector isa BranchRateBijector && isempty(dep_priors)) || return false
    br_prior = sp_nd.last_dist
    (br_prior isa BranchRatePrior || br_prior isa AutocorrelatedBMClockPrior) || return false
    r_vec = sp_nd.value::Vector{Float64}
    bj = sp.bijector::BranchRateBijector
    ntot = bj.ntot
    r_idx = bj.root_idx
    length(r_vec) == ntot || return false

    # Verify every dependent CTMC uses r_vec directly in an UncorrelatedRelaxedClock or AutocorrelatedBMClock
    for ci in dep_cidxs
        cnd = p.clamped_ctmcs[ci]
        clk = (cnd.last_dist::PhyloCTMC).clock
        if clk isa UncorrelatedRelaxedClock
            (length(clk.branch_rates) == ntot && clk.branch_rates == r_vec) || return false
        elseif clk isa AutocorrelatedBMClock
            (length(clk.branch_rates) == ntot && clk.branch_rates == r_vec) || return false
        else
            return false
        end
    end

    # Accumulate exact ∂logL / ∂r_u across all dependent CTMC nodes in O(N)
    g_r = p.tree_grad_buf
    length(g_r) < ntot && resize!(g_r, ntot)
    @inbounds for u in 1:ntot; g_r[u] = 0.0; end

    if beta != 0.0
        for ci in dep_cidxs
            cnd = p.clamped_ctmcs[ci]
            dist = cnd.last_dist::PhyloCTMC
            tr = dist.tree
            gs = p.ctmc_branch_grads[ci]
            clk = dist.clock
            if clk isa UncorrelatedRelaxedClock
                @inbounds for u in 1:ntot
                    u == r_idx && continue
                    g_r[u] += beta * tr.branch_length[u] * gs[u]
                end
            elseif clk isa AutocorrelatedBMClock
                # subs[u] = 0.5 * (r_p + r_u) * branch_length[u]
                r_tr = root_node(tr)
                @inbounds for u in 1:ntot
                    u == r_tr && continue
                    contrib = 0.5 * beta * tr.branch_length[u] * gs[u]
                    g_r[u] += contrib
                    par = tr.parent[u]
                    (par != 0 && par != r_tr) && (g_r[par] += contrib)
                end
            end
        end
    end

    inc_p = p.include_prior
    inc_j = p.include_jacobian
    if br_prior isa AutocorrelatedBMClockPrior
        tr = br_prior.tree
        r_tr = root_node(tr)
        σ = Float64(ForwardDiff.value(br_prior.sigma))
        rr = Float64(ForwardDiff.value(br_prior.root_rate))
        c_drift = br_prior.log_mean_drift ? (0.5 * σ * σ) : 0.0
        if p.ncp_br_mask[si]
            # Exact O(N) tree-structured postorder reverse pass over ABMClock NCP increments
            pre = _abm_preorder_nonroot(tr)
            acc_logr = zeros(Float64, ntot)
            bias = (inc_j ? 1.0 : 0.0) - (inc_p ? 1.0 : 0.0)
            @inbounds for u in 1:ntot
                u == r_tr && continue
                acc_logr[u] = r_vec[u] * g_r[u] + bias
            end
            @inbounds for idx in length(pre):-1:1
                u = pre[idx]
                par = tr.parent[u]
                par != r_tr && (acc_logr[par] += acc_logr[u])
            end
            k = 0
            @inbounds for u in 1:ntot
                u == r_idx && continue
                dt = Float64(tr.branch_length[u])
                zu = z_work[sp.offset + k]
                gz = σ * sqrt(dt) * acc_logr[u] - (inc_p ? zu : 0.0)
                grad[sp.offset + k] = isfinite(gz) ? gz : 0.0
                k += 1
            end
            return true
        else
            # Exact O(N) centered Thorne-Kishino gradient w.r.t. z_u = log r_u
            inv_sig2 = 1.0 / (σ * σ)
            g_prior_logr = zeros(Float64, ntot)
            if inc_p
                @inbounds for u in 1:ntot
                    u == r_tr && continue
                    par = tr.parent[u]
                    rp = (par == r_tr) ? rr : r_vec[par]
                    dt = Float64(tr.branch_length[u])
                    diff_u = log(r_vec[u]) - (log(rp) - c_drift * dt)
                    w = diff_u * inv_sig2 / dt
                    g_prior_logr[u] += -1.0 - w
                    par != r_tr && (g_prior_logr[par] += w)
                end
            end
            k = 0
            @inbounds for u in 1:ntot
                u == r_idx && continue
                gz = r_vec[u] * g_r[u] + g_prior_logr[u] + (inc_j ? 1.0 : 0.0)
                grad[sp.offset + k] = isfinite(gz) ? gz : 0.0
                k += 1
            end
            return true
        end
    end

    if p.ncp_br_mask[si]
        d_ln = (br_prior::BranchRatePrior).dist::LogNormal
        σ = Float64(d_ln.σ)
        k = 0
        @inbounds for u in 1:ntot
            u == r_idx && continue
            ru = r_vec[u]
            zu = z_work[sp.offset + k]
            # r_u = exp(μ + σ z_u): ∂r_u/∂z_u = σ r_u;
            # ∂log p(r_u)/∂z_u = -(σ + z_u); ∂log|J|/∂z_u = +σ (exact cancellation to -z_u when both true!)
            gz = σ * ru * g_r[u] + (inc_p ? -(σ + zu) : 0.0) + (inc_j ? σ : 0.0)
            grad[sp.offset + k] = isfinite(gz) ? gz : 0.0
            k += 1
        end
        return true
    end

    # Centered branch-rate parameterization: z_u = log r_u
    d_uni = (br_prior::BranchRatePrior).dist
    k = 0
    @inbounds for u in 1:ntot
        u == r_idx && continue
        ru = r_vec[u]
        gp = inc_p ? ForwardDiff.derivative(x -> logpdf(d_uni, x), ru) : 0.0
        gz = ru * (g_r[u] + gp) + (inc_j ? 1.0 : 0.0)
        grad[sp.offset + k] = isfinite(gz) ? gz : 0.0
        k += 1
    end
    return true
end

"""
    compile_continuous_block(dag::ModelDAG;
                             params = nothing,
                             include_trees::Bool = true,
                             include_prior::Bool = true,
                             include_jacobian::Bool = true) -> ContinuousBlockLogDensity

Compile continuous stochastic nodes (and optionally branch lengths / internal
node heights of tree nodes) into an unconstrained `LogDensityProblems` target.
"""
function compile_continuous_block(
    dag::ModelDAG;
    params::Union{Nothing, AbstractVector{Symbol}} = nothing,
    include_continuous::Bool = true,
    include_trees::Bool = true,
    include_prior::Bool = true,
    include_jacobian::Bool = true,
    fd_eps::Float64 = 1e-6,
    ncp_branch_rates::Bool = true
)
    need_eval = _any_dirty(dag) ||
                any(nd -> nd.last_dist === nothing, dag.clamped_nodes) ||
                any(nd -> nd.last_dist === nothing, dag.prior_nodes)
    need_eval && evaluate!(dag)
    specs = _BlockParamSpec[]
    off = 1

    if include_continuous
        c_names = params === nothing ? continuous_nodes(dag) : Symbol[p for p in params if !(dag.nodes[p].value isa AbstractPhyloTree)]
        for name in c_names
            nd = dag.nodes[name]::StochasticNode
            dist = nd.last_dist
            bj = default_bijector(dist)
            d = unconstrained_dim(bj)
            push!(specs, _BlockParamSpec(name, :continuous, bj, off, d))
            off += d
        end
    end

    max_ntot = 0
    if include_trees
        t_names = params === nothing ? tree_nodes(dag) : Symbol[p for p in params if dag.nodes[p].value isa AbstractPhyloTree]
        for tname in t_names
            tr = dag.nodes[tname].value
            if tr isa TimeTree
                bj = TimeTreeHeightBijector(tr)
                d = unconstrained_dim(bj)
                push!(specs, _BlockParamSpec(tname, :timetree_heights, bj, off, d))
                off += d
                max_ntot = max(max_ntot, ntotal_nodes(tr))
            elseif tr isa UnrootedTree
                nedges = ntotal_nodes(tr) - 1
                bj = PositiveVectorBijector(nedges)
                push!(specs, _BlockParamSpec(tname, :unrooted_branches, bj, off, nedges))
                off += nedges
                max_ntot = max(max_ntot, ntotal_nodes(tr))
            end
        end
    end

    dim = off - 1
    has_continuous = any(sp -> sp.kind == :continuous, specs)

    # Pre-resolve clamped PhyloCTMC vs other clamped nodes
    clamped_ctmcs = StochasticNode[]
    clamped_ctmc_is_mix_vec = Bool[]
    clamped_other = StochasticNode[]
    ctmc_name_to_idx = Dict{Symbol, Int}()
    for dnd in dag.clamped_nodes
        if dnd.last_dist isa PhyloCTMC
            push!(clamped_ctmcs, dnd)
            push!(clamped_ctmc_is_mix_vec, dnd.last_dist.sub_model isa MixtureSubstitutionModel)
            ctmc_name_to_idx[dnd.name] = length(clamped_ctmcs)
        else
            push!(clamped_other, dnd)
        end
    end
    clamped_ctmc_is_mix = BitVector(clamped_ctmc_is_mix_vec)
    n_ctmcs = length(clamped_ctmcs)

    # Pre-resolve per-spec node handles & static dependency lists
    nspecs = length(specs)
    spec_nodes = Vector{StochasticNode}(undef, nspecs)
    spec_dep_ctmc_idxs = Vector{Vector{Int}}(undef, nspecs)
    spec_dep_mix = falses(nspecs)
    spec_dep_priors = Vector{Vector{StochasticNode}}(undef, nspecs)
    spec_dep_dets = Vector{Vector{DeterministicNode}}(undef, nspecs)

    # Detect hierarchical LogNormal BranchRatePrior & AutocorrelatedBMClockPrior nodes eligible for NCP
    block_name_set = Set{Symbol}(sp.name for sp in specs)
    ncp_br_mask = falses(nspecs)
    ncp_br_kind = fill(:none, nspecs)
    ncp_br_node_to_spec_idx = Dict{Symbol, Int}()
    ncp_anc_dets = [DeterministicNode[] for _ in 1:nspecs]
    ncp_r_bufs = [Float64[] for _ in 1:nspecs]
    if ncp_branch_rates
        for (si, sp) in enumerate(specs)
            sp.kind == :continuous || continue
            sp.bijector isa BranchRateBijector || continue
            nd = dag.nodes[sp.name]::StochasticNode
            is_ucln = nd.last_dist isa BranchRatePrior{<:LogNormal}
            is_abm  = nd.last_dist isa AutocorrelatedBMClockPrior
            (is_ucln || is_abm) || continue
            # Walk ancestors upward through deterministic nodes to check if any hyperparameter/tree is in block
            anc_set = Set{Symbol}()
            stack = copy(nd.parents)
            while !isempty(stack)
                pn = pop!(stack)
                pn in anc_set && continue
                push!(anc_set, pn)
                pnode = dag.nodes[pn]
                if pnode isa DeterministicNode
                    for gp in pnode.parents
                        push!(stack, gp)
                    end
                end
            end
            if is_abm || any(a -> a in block_name_set, anc_set)
                ncp_br_mask[si] = true
                ncp_br_kind[si] = is_abm ? :abm : :ucln
                ncp_br_node_to_spec_idx[sp.name] = si
                ncp_anc_dets[si] = DeterministicNode[dag.nodes[n]::DeterministicNode for n in dag.order if n in anc_set && dag.nodes[n] isa DeterministicNode]
                ncp_r_bufs[si] = Vector{Float64}(undef, (sp.bijector::BranchRateBijector).ntot)
            end
        end
    end

    spec_dep_ncp_idxs = [Int[] for _ in 1:nspecs]
    ad_prior_specs = _BlockParamSpec[]
    ad_prior_mask = falses(nspecs)

    for (si, sp) in enumerate(specs)
        spec_nodes[si] = dag.nodes[sp.name]::StochasticNode
        desc = dag.descendants[sp.name]
        cidxs = Int[]
        priors = StochasticNode[]
        dets = DeterministicNode[]
        ncp_didxs = Int[]
        has_mix = false
        for d in desc
            cidx = get(ctmc_name_to_idx, d, 0)
            if cidx != 0
                push!(cidxs, cidx)
                if clamped_ctmc_is_mix[cidx]
                    has_mix = true
                end
            else
                dnd = dag.nodes[d]
                if dnd isa DeterministicNode
                    push!(dets, dnd)
                elseif dnd isa StochasticNode && !dnd.clamped
                    push!(priors, dnd)
                    nsi = get(ncp_br_node_to_spec_idx, d, 0)
                    nsi != 0 && push!(ncp_didxs, nsi)
                end
            end
        end
        spec_dep_ctmc_idxs[si] = cidxs
        spec_dep_mix[si] = has_mix
        spec_dep_priors[si] = priors
        spec_dep_dets[si] = dets
        spec_dep_ncp_idxs[si] = ncp_didxs

        if sp.kind == :continuous && isempty(cidxs) && !ncp_br_mask[si] && isempty(ncp_didxs)
            all_ad = all(priors) do pnd
                ld = pnd.last_dist
                !(ld isa AbstractTreePrior) || supports_ad_params(ld)
            end
            if all_ad
                push!(ad_prior_specs, sp)
                ad_prior_mask[si] = true
            end
        end
    end

    # Precompute deduplicated topological AD prior subgraphs
    ad_prior_touched_dets = DeterministicNode[]
    ad_prior_touched_stochs = StochasticNode[]
    ad_prior_local_offs = Int[]
    total_ad_dim = 0
    if !isempty(ad_prior_specs)
        td_set = Set{Symbol}()
        ts_set = Set{Symbol}()
        for sp in ad_prior_specs
            push!(ts_set, sp.name)
            for d in dag.descendants[sp.name]
                nd = dag.nodes[d]
                if nd isa DeterministicNode
                    push!(td_set, d)
                elseif nd isa StochasticNode && !nd.clamped
                    push!(ts_set, d)
                end
            end
        end
        for n in dag.order
            if n in td_set
                push!(ad_prior_touched_dets, dag.nodes[n]::DeterministicNode)
            elseif n in ts_set
                push!(ad_prior_touched_stochs, dag.nodes[n]::StochasticNode)
            end
        end
        pos = 1
        for sp in ad_prior_specs
            push!(ad_prior_local_offs, pos)
            pos += sp.dim
        end
        total_ad_dim = pos - 1
    end

    ctmc_branch_grads = Vector{Vector{Float64}}(undef, n_ctmcs)
    for ci in 1:n_ctmcs
        tr_c = clamped_ctmcs[ci].last_dist.tree
        ctmc_branch_grads[ci] = zeros(Float64, ntotal_nodes(tr_c))
    end

    # Collect non-clamped TimeTree prior nodes for single-pass full-adjoint caching
    tree_prior_nodes = StochasticNode[]
    tree_prior_node_to_idx = Dict{Symbol, Int}()
    for pnd in dag.prior_nodes
        if pnd.value isa TimeTree && pnd.last_dist isa AbstractTreePrior
            push!(tree_prior_nodes, pnd)
            tree_prior_node_to_idx[pnd.name] = length(tree_prior_nodes)
        end
    end
    n_tp = length(tree_prior_nodes)
    tree_prior_adjoints = Vector{Any}(nothing, n_tp)
    tree_prior_grad_h = Vector{Vector{Float64}}(undef, n_tp)
    for ti in 1:n_tp
        tree_prior_grad_h[ti] = zeros(Float64, ntotal_nodes(tree_prior_nodes[ti].value::TimeTree))
    end

    return ContinuousBlockLogDensity(
        dag, specs, dim, include_prior, include_jacobian, fd_eps,
        has_continuous, clamped_ctmcs, clamped_ctmc_is_mix, clamped_other,
        ad_prior_specs, ad_prior_mask, ad_prior_touched_dets, ad_prior_touched_stochs,
        ad_prior_local_offs, Vector{Float64}(undef, total_ad_dim), zeros(Float64, total_ad_dim),
        spec_nodes, spec_dep_ctmc_idxs, spec_dep_mix, spec_dep_priors, spec_dep_dets,
        Vector{Float64}(undef, dim),
        false,
        Vector{Union{Nothing, FullLikelihoodAdjoint}}(nothing, n_ctmcs),
        ctmc_branch_grads,
        tree_prior_nodes,
        tree_prior_node_to_idx,
        tree_prior_adjoints,
        tree_prior_grad_h,
        zeros(Float64, max_ntot),
        zeros(Float64, max_ntot),
        ncp_br_mask,
        ncp_br_kind,
        ncp_br_node_to_spec_idx,
        ncp_anc_dets,
        ncp_r_bufs,
        spec_dep_ncp_idxs
    )
end

LogDensityProblems.dimension(p::ContinuousBlockLogDensity) = p.dim
LogDensityProblems.capabilities(::Type{ContinuousBlockLogDensity}) = LogDensityProblems.LogDensityOrder{1}()

"""Pack current constrained DAG parameter values into unconstrained vector `z`."""
function pack_unconstrained(p::ContinuousBlockLogDensity)::Vector{Float64}
    z = Vector{Float64}(undef, p.dim)
    for (si, sp) in enumerate(p.specs)
        nd = p.spec_nodes[si]
        val = nd.value
        if sp.kind == :continuous
            if p.ncp_br_mask[si]
                bj = sp.bijector::BranchRateBijector
                r_vec = val::Vector{Float64}
                if p.ncp_br_kind[si] === :abm
                    abm = nd.last_dist::AutocorrelatedBMClockPrior
                    tr = abm.tree
                    r_tr = root_node(tr)
                    rr = Float64(ForwardDiff.value(abm.root_rate))
                    σ = Float64(ForwardDiff.value(abm.sigma))
                    c_drift = abm.log_mean_drift ? (0.5 * σ * σ) : 0.0
                    k = 0
                    @inbounds for u in 1:bj.ntot
                        u == bj.root_idx && continue
                        par = tr.parent[u]
                        rp = (par == r_tr) ? rr : r_vec[par]
                        dt = max(Float64(tr.branch_length[u]), 1e-12)
                        z[sp.offset + k] = (log(max(r_vec[u], 1e-300)) - (log(max(rp, 1e-300)) - c_drift * dt)) / (σ * sqrt(dt))
                        k += 1
                    end
                else
                    br_prior = nd.last_dist::BranchRatePrior{<:LogNormal}
                    d_ln = br_prior.dist
                    μ = Float64(d_ln.μ)
                    σ = Float64(d_ln.σ)
                    k = 0
                    @inbounds for u in 1:bj.ntot
                        u == bj.root_idx && continue
                        z[sp.offset + k] = (log(max(r_vec[u], 1e-300)) - μ) / σ
                        k += 1
                    end
                end
            else
                to_unconstrained!(z, sp.offset, sp.bijector, val)
            end
        elseif sp.kind == :timetree_heights
            encode_heights!(z, sp.offset, sp.bijector::TimeTreeHeightBijector, val::TimeTree)
        elseif sp.kind == :unrooted_branches
            tr = val::UnrootedTree
            r = root_node(tr)
            k = 0
            @inbounds for u in 1:ntotal_nodes(tr)
                u == r && continue
                z[sp.offset + k] = log(max(tr.branch_length[u], 1e-12))
                k += 1
            end
        end
    end
    return z
end

"""Unpack unconstrained vector `z` into the DAG, returning `log|det J|`."""
function unpack_unconstrained!(p::ContinuousBlockLogDensity, z::AbstractVector{Float64})::Float64
    p.z_work_valid = false
    lj = 0.0
    has_ncp = false
    # Pass 1: unpack all trees and non-NCP continuous parameters first so both hyperparameters
    # and tree branch lengths are fresh before decoding any NCP branch-rate nodes.
    for (si, sp) in enumerate(p.specs)
        nd = p.spec_nodes[si]
        if sp.kind == :continuous
            if p.ncp_br_mask[si]
                has_ncp = true
                continue
            end
            val = to_constrained(sp.bijector, z, sp.offset)
            set_value!(p.dag, sp.name, val)
            if p.include_jacobian
                lj += logabsdetjac(sp.bijector, z, sp.offset)
            end
        elseif sp.kind == :timetree_heights
            tr = nd.value::TimeTree
            lj_h = decode_heights!(tr, sp.bijector::TimeTreeHeightBijector, z, sp.offset)
            mark_node_dirty!(p.dag, sp.name)
            if p.include_jacobian
                lj += lj_h
            end
        elseif sp.kind == :unrooted_branches
            tr = nd.value::UnrootedTree
            r = root_node(tr)
            k = 0
            @inbounds for u in 1:ntotal_nodes(tr)
                u == r && continue
                zu = clamp(z[sp.offset + k], -20.0, 10.0)
                tr.branch_length[u] = exp(zu)
                if p.include_jacobian
                    lj += zu
                end
                k += 1
            end
            mark_all_dirty!(tr)
            mark_node_dirty!(p.dag, sp.name)
        end
    end
    # Pass 2: decode NCP branch-rate specs in topological order
    if has_ncp
        for (si, sp) in enumerate(p.specs)
            p.ncp_br_mask[si] || continue
            nd = p.spec_nodes[si]
            for dnd in p.ncp_anc_dets[si]
                dnd.value = dnd.fn(p.dag)
                dnd.dirty = false
            end
            bj = sp.bijector::BranchRateBijector
            if p.ncp_br_kind[si] === :abm
                abm_prior = nd.dist_fn(p.dag)
                abm_prior isa AutocorrelatedBMClockPrior || return -Inf
                r_vec = Vector{Float64}(undef, bj.ntot)
                lj_br, _ = _abm_ncp_decode!(r_vec, abm_prior, bj, z, sp.offset)
                isfinite(lj_br) || return -Inf
                p.include_jacobian && (lj += lj_br)
                set_value!(p.dag, sp.name, r_vec)
                nd.last_dist = abm_prior
            else
                br_prior = nd.dist_fn(p.dag)
                (br_prior isa BranchRatePrior{<:LogNormal}) || return -Inf
                d_ln = br_prior.dist
                μ = Float64(d_ln.μ)
                σ = Float64(d_ln.σ)
                (isfinite(μ) && isfinite(σ) && σ > 0.0) || return -Inf
                r_vec = Vector{Float64}(undef, bj.ntot)
                r_vec[bj.root_idx] = 1.0
                log_σ = log(σ)
                k = 0
                @inbounds for u in 1:bj.ntot
                    u == bj.root_idx && continue
                    zu = z[sp.offset + k]
                    log_ru = clamp(μ + σ * zu, -40.0, 20.0)
                    r_vec[u] = exp(log_ru)
                    if p.include_jacobian
                        lj += log_σ + log_ru
                    end
                    k += 1
                end
                set_value!(p.dag, sp.name, r_vec)
                nd.last_dist = br_prior
            end
        end
    end
    return lj
end

function LogDensityProblems.logdensity(p::ContinuousBlockLogDensity, z::AbstractVector{Float64})::Float64
    lj_jac = unpack_unconstrained!(p, z)
    isfinite(lj_jac) || return -Inf
    val = p.include_prior ? logjoint(p.dag) : loglikelihood(p.dag)
    return isfinite(val) ? (val + lj_jac) : -Inf
end

@inline function _eval_stochastic_logp_ad(nd::StochasticNode, dag::ModelDAG)
    dist = nd.dist_fn(dag)
    val = nd.value
    if dist isa AbstractTreePrior
        return tree_logpdf(dist, val)
    elseif dist isa Distribution
        return logpdf(dist, val)
    else
        error("Unsupported AD distribution $(typeof(dist)) on node :$(nd.name)")
    end
end

function LogDensityProblems.logdensity_and_gradient(p::ContinuousBlockLogDensity, z::AbstractVector{Float64})
    lj_jac = unpack_unconstrained!(p, z)
    grad = zeros(Float64, p.dim)
    isfinite(lj_jac) || return -Inf, grad
    dag = p.dag

    # Step 0: Evaluate dirty deterministic nodes, prior stochastic nodes, and non-CTMC clamped nodes
    #         WITHOUT running full tree pruning on PhyloCTMC nodes or duplicate passes on
    #         full-adjoint tree priors (eliminates 100% double pruning & Dual ODE solves!).
    for nd in dag.ordered_nodes
        if nd isa DeterministicNode
            if nd.dirty
                nd.value = nd.fn(dag)
                nd.dirty = false
            end
        elseif nd isa StochasticNode
            if nd.dirty
                if nd.clamped && nd.last_dist isa PhyloCTMC
                    # Refresh distribution object only; adjoint pass below computes both logp and grad in ONE pass!
                    nd.last_dist = nd.dist_fn(dag)
                elseif p.include_prior && !nd.clamped && haskey(p.tree_prior_node_to_idx, nd.name)
                    nd.last_dist = nd.dist_fn(dag)
                    if !(nd.last_dist isa AbstractTreePrior && supports_tree_prior_adjoint(nd.last_dist))
                        nd.logp = _eval_stochastic_logp(nd, dag; force_full=false, allow_unchanged_skip=true)
                        nd.dirty = false
                    end
                else
                    nd.logp = _eval_stochastic_logp(nd, dag; force_full=false, allow_unchanged_skip=true)
                    nd.dirty = false
                end
            end
        end
    end

    # Step 0b: Single-pass Float64 full adjoint (logp + height grad + parameter adjoint surrogate)
    #          for any supported AbstractTreePrior (IslandStructuredCoalescentPrior, MTBDPrior, SkylineMTBDPrior).
    n_tp = length(p.tree_prior_nodes)
    if p.include_prior
        @inbounds for ti in 1:n_tp
            tnd = p.tree_prior_nodes[ti]
            tnd.last_dist === nothing && (tnd.last_dist = tnd.dist_fn(dag))
            tdist = tnd.last_dist
            if tdist isa AbstractTreePrior && supports_tree_prior_adjoint(tdist)
                tr_t = tnd.value::TimeTree
                gh_t = p.tree_prior_grad_h[ti]
                ntot_t = ntotal_nodes(tr_t)
                length(gh_t) < ntot_t && resize!(gh_t, ntot_t)
                fill!(gh_t, 0.0)
                ll_t, adj_t = tree_logpdf_and_full_adjoint!(gh_t, tdist, tr_t)
                tnd.logp = ll_t
                tnd.dirty = false
                p.tree_prior_adjoints[ti] = adj_t
                isfinite(ll_t) || return -Inf, grad
            else
                p.tree_prior_adjoints[ti] = nothing
            end
        end
    else
        @inbounds for ti in 1:n_tp
            p.tree_prior_adjoints[ti] = nothing
        end
    end

    lp = 0.0
    if p.include_prior
        @inbounds for nd in dag.prior_nodes
            lp += nd.logp
            isfinite(lp) || return -Inf, grad
        end
    end

    beta = p.include_prior ? dag.likelihood_beta : 1.0
    ll_other = 0.0
    if beta != 0.0
        @inbounds for nd in p.clamped_other
            ll_other += nd.logp
            isfinite(ll_other) || return -Inf, grad
        end
    end

    # Step 1: Compute ONE analytical O(N) adjoint pass per clamped PhyloCTMC node,
    #         simultaneously obtaining its exact log-likelihood and all partial derivatives!
    ll_ctmc = 0.0
    n_ctmcs = length(p.clamped_ctmcs)
    if beta != 0.0
        @inbounds for ci in 1:n_ctmcs
            dnd = p.clamped_ctmcs[ci]
            dist = dnd.last_dist::PhyloCTMC
            rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
            nc_needed = effective_ncategories(dist.sub_model, rm)
            if dnd.cache === nothing || dnd.cache.ncats != nc_needed
                dnd.cache = make_likelihood_cache(dist.backend, dnd.value, dist.tree, dist.sub_model, rm)
            end
            if p.has_continuous && !p.clamped_ctmc_is_mix[ci]
                adj = loglikelihood_and_full_adjoint(dnd.cache, dist.tree, dist.sub_model, rm, dist.clock)
                p.ctmc_adjoints[ci] = adj
                copyto!(p.ctmc_branch_grads[ci], adj.grad_subs)
                ll_i = adj.loglik
            else
                p.ctmc_adjoints[ci] = nothing
                gb = p.ctmc_branch_grads[ci]
                ll_i = loglikelihood_and_branch_gradient!(gb, dnd.cache, dist.tree, dist.sub_model, rm, dist.clock)
            end
            dnd.logp = ll_i
            dnd.dirty = false
            isfinite(ll_i) || return -Inf, grad
            ll_ctmc += ll_i
        end
    end
    # Note: when beta == 0.0, leave clamped_ctmcs dirty so loglikelihood(dag)
    # (e.g. for NRPT swaps) recomputes exact sequence likelihoods rather than reading stale logp.

    val = (p.include_prior ? lp : 0.0) + beta * (ll_other + ll_ctmc)
    target = isfinite(val) ? (val + lj_jac) : -Inf
    isfinite(target) || return target, grad

    eps_fd = p.fd_eps
    z_work = p.z_work
    copyto!(z_work, z)

    # Helper: zero-pruning analytical surrogate for a single continuous parameter spec
    function eval_continuous_surrogate(
        sp::_BlockParamSpec,
        sp_nd::StochasticNode,
        z_vec::Vector{Float64},
        dep_cidxs::Vector{Int},
        dep_priors::Vector{StochasticNode},
        dep_dets::Vector{DeterministicNode},
        dep_ncp_idxs::Vector{Int}
    )::Float64
        sp_nd.value = to_constrained(sp.bijector, z_vec, sp.offset)
        s_val = 0.0
        any_ncp_clamped = false
        if !isempty(dep_ncp_idxs)
            for nsi in dep_ncp_idxs
                for dnd in p.ncp_anc_dets[nsi]
                    dnd.value = dnd.fn(dag)
                end
                br_sp = p.specs[nsi]
                br_nd = p.spec_nodes[nsi]
                bj = br_sp.bijector::BranchRateBijector
                r_buf = p.ncp_r_bufs[nsi]
                if p.ncp_br_kind[nsi] === :abm
                    abm_prior = br_nd.dist_fn(dag)
                    abm_prior isa AutocorrelatedBMClockPrior || return -Inf
                    lj_br, clamped_here = _abm_ncp_decode!(r_buf, abm_prior, bj, z_vec, br_sp.offset)
                    isfinite(lj_br) || return -Inf
                    br_nd.value = r_buf
                    if clamped_here
                        any_ncp_clamped = true
                        p.include_jacobian && (s_val += lj_br)
                    elseif p.include_jacobian && !p.include_prior
                        s_val += lj_br
                    end
                else
                    br_prior = br_nd.dist_fn(dag)
                    (br_prior isa BranchRatePrior{<:LogNormal}) || return -Inf
                    d_ln = br_prior.dist
                    μ = Float64(d_ln.μ)
                    σ = Float64(d_ln.σ)
                    (isfinite(μ) && isfinite(σ) && σ > 0.0) || return -Inf
                    r_buf[bj.root_idx] = 1.0
                    log_σ = log(σ)
                    lj_br = 0.0
                    clamped_here = false
                    k = 0
                    @inbounds for u in 1:bj.ntot
                        u == bj.root_idx && continue
                        raw = μ + σ * z_vec[br_sp.offset + k]
                        if raw < -40.0 || raw > 20.0
                            clamped_here = true
                            log_ru = clamp(raw, -40.0, 20.0)
                        else
                            log_ru = raw
                        end
                        r_buf[u] = exp(log_ru)
                        lj_br += log_σ + log_ru
                        k += 1
                    end
                    br_nd.value = r_buf
                    if clamped_here
                        any_ncp_clamped = true
                        p.include_jacobian && (s_val += lj_br)
                    elseif p.include_jacobian && !p.include_prior
                        s_val += lj_br
                    end
                end
            end
        end
        for dnd in dep_dets
            dnd.value = dnd.fn(dag)
        end
        if beta != 0.0
            for ci in dep_cidxs
                cnd = p.clamped_ctmcs[ci]
                dist = cnd.dist_fn(dag)::PhyloCTMC
                adj = p.ctmc_adjoints[ci]::FullLikelihoodAdjoint
                rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
                Q_cur = rate_matrix(dist.sub_model)
                pi_cur = frequencies(dist.sub_model)
                s_c = dot(adj.grad_Q, Q_cur) + dot(adj.grad_pi, pi_cur)
                cr = category_rates(rm)
                cw = category_weights(rm)
                if length(cr) == length(adj.grad_cat_rates)
                    s_c += dot(adj.grad_cat_rates, cr) + dot(adj.grad_cat_weights, cw)
                end
                nt_cur = ntotal_nodes(dist.tree)
                length(p.subs_buf) == nt_cur || resize!(p.subs_buf, nt_cur)
                branch_substitutions!(p.subs_buf, dist.clock, dist.tree)
                s_c += dot(adj.grad_subs, p.subs_buf)
                s_val += beta * s_c
            end
        end
        if p.include_prior
            s_val += _eval_stochastic_logp(sp_nd, dag)
            for pnd in dep_priors
                if !isempty(dep_ncp_idxs) && haskey(p.ncp_br_node_to_spec_idx, pnd.name)
                    # Exact cancellation: log p(r|μ,σ) + log|∂r/∂z| = -0.5*(log(2π)+z^2) is constant in (μ,σ)
                    if !p.include_jacobian || any_ncp_clamped
                        s_val += _eval_stochastic_logp(pnd, dag)
                    end
                    continue
                end
                ti = get(p.tree_prior_node_to_idx, pnd.name, 0)
                if ti != 0 && p.tree_prior_adjoints[ti] !== nothing
                    s_val += Float64(tree_prior_adjoint_surrogate(p.tree_prior_adjoints[ti], pnd.dist_fn(dag)))
                else
                    s_val += _eval_stochastic_logp(pnd, dag)
                end
            end
        end
        if p.include_jacobian
            s_val += logabsdetjac(sp.bijector, z_vec, sp.offset)
        end
        return s_val
    end

    # 2a. Differentiate all pure-prior AD-compatible continuous specs together in ONE ForwardDiff pass
    ad_ok = !isempty(p.ad_prior_specs)
    if ad_ok
        ad_specs = p.ad_prior_specs
        local_offs = p.ad_prior_local_offs
        z_group = p.ad_prior_z_buf
        g_group = p.ad_prior_g_buf
        touched_dets = p.ad_prior_touched_dets
        touched_stochs = p.ad_prior_touched_stochs
        @inbounds for (k, sp) in enumerate(ad_specs)
            lo = local_offs[k]
            for j in 0:(sp.dim - 1)
                z_group[lo + j] = z_work[sp.offset + j]
            end
        end
        fill!(g_group, 0.0)
        try
            f_group = function (zg::AbstractVector{D}) where {D<:Real}
                s_val = zero(float(zero(D)))
                for (k, sp) in enumerate(ad_specs)
                    lo = local_offs[k]
                    dag.nodes[sp.name].value = to_constrained(sp.bijector, zg, lo)
                    if p.include_jacobian
                        s_val += logabsdetjac(sp.bijector, zg, lo)
                    end
                end
                for dnd in touched_dets
                    dnd.value = dnd.fn(dag)
                end
                if p.include_prior
                    for snd in touched_stochs
                        ti = get(p.tree_prior_node_to_idx, snd.name, 0)
                        if ti != 0 && p.tree_prior_adjoints[ti] !== nothing
                            s_val += tree_prior_adjoint_surrogate(p.tree_prior_adjoints[ti], snd.dist_fn(dag))
                        else
                            s_val += _eval_stochastic_logp_ad(snd, dag)
                        end
                    end
                end
                return s_val
            end
            ForwardDiff.gradient!(g_group, f_group, z_group)
            @inbounds for (k, sp) in enumerate(ad_specs)
                lo = local_offs[k]
                for j in 0:(sp.dim - 1)
                    gj = g_group[lo + j]
                    grad[sp.offset + j] = isfinite(gj) ? gj : 0.0
                end
            end
        catch
            ad_ok = false
        finally
            for sp in ad_specs
                dag.nodes[sp.name].value = to_constrained(sp.bijector, z_work, sp.offset)
            end
            for dnd in touched_dets
                dnd.value = dnd.fn(dag)
            end
        end
    end

    # 2b. Compute exact gradients for every remaining parameter spec in the block
    for (si, sp) in enumerate(p.specs)
        sp_nd = p.spec_nodes[si]
        if sp.kind == :continuous
            (ad_ok && p.ad_prior_mask[si]) && continue
            dep_cidxs = p.spec_dep_ctmc_idxs[si]
            dep_mix = p.spec_dep_mix[si]
            dep_priors = p.spec_dep_priors[si]
            dep_dets = p.spec_dep_dets[si]
            dep_ncp_idxs = p.spec_dep_ncp_idxs[si]

            if !dep_mix
                if _try_branch_rate_analytical_grad!(grad, p, si, sp, sp_nd, z_work, dep_cidxs, dep_priors, beta)
                    continue
                end
                saved_ncp_vals = isempty(dep_ncp_idxs) ? nothing : Any[p.spec_nodes[nsi].value for nsi in dep_ncp_idxs]
                for j in 0:(sp.dim - 1)
                    idx = sp.offset + j
                    orig = z_work[idx]
                    z_work[idx] = orig + eps_fd
                    fp = eval_continuous_surrogate(sp, sp_nd, z_work, dep_cidxs, dep_priors, dep_dets, dep_ncp_idxs)
                    z_work[idx] = orig - eps_fd
                    fm = eval_continuous_surrogate(sp, sp_nd, z_work, dep_cidxs, dep_priors, dep_dets, dep_ncp_idxs)
                    z_work[idx] = orig
                    grad[idx] = (isfinite(fp) && isfinite(fm)) ? (fp - fm) / (2.0 * eps_fd) : 0.0
                end
                sp_nd.value = to_constrained(sp.bijector, z_work, sp.offset)
                if saved_ncp_vals !== nothing
                    for (k_n, nsi) in enumerate(dep_ncp_idxs)
                        p.spec_nodes[nsi].value = saved_ncp_vals[k_n]
                    end
                end
                for dnd in dep_dets
                    dnd.value = dnd.fn(dag)
                end
                for pnd in dep_priors
                    pnd.last_dist = pnd.dist_fn(dag)
                end
            else
                for j in 0:(sp.dim - 1)
                    idx = sp.offset + j
                    orig = z_work[idx]
                    z_work[idx] = orig + eps_fd
                    fp = LogDensityProblems.logdensity(p, z_work)
                    z_work[idx] = orig - eps_fd
                    fm = LogDensityProblems.logdensity(p, z_work)
                    z_work[idx] = orig
                    grad[idx] = (isfinite(fp) && isfinite(fm)) ? (fp - fm) / (2.0 * eps_fd) : 0.0
                end
                unpack_unconstrained!(p, z_work)
                evaluate!(dag; force_full=true)
            end

        elseif sp.kind == :unrooted_branches
            tr = sp_nd.value::UnrootedTree
            ntot = ntotal_nodes(tr)
            r = root_node(tr)
            total_gb = p.tree_grad_buf
            length(total_gb) < ntot && resize!(total_gb, ntot)
            @inbounds for u in 1:ntot; total_gb[u] = 0.0; end

            if beta != 0.0
                for ci in p.spec_dep_ctmc_idxs[si]
                    gs = p.ctmc_branch_grads[ci]
                    @inbounds @simd for u in 1:ntot
                        total_gb[u] += beta * gs[u]
                    end
                end
            end

            if p.include_prior
                tp = sp_nd.last_dist
                if tp isa UniformTreePrior && tp.branch_prior !== nothing
                    _accumulate_unrooted_branch_prior_grad!(total_gb, tp.branch_prior, tr, r)
                end
            end

            k = 0
            @inbounds for u in 1:ntot
                u == r && continue
                grad[sp.offset + k] = tr.branch_length[u] * total_gb[u] + (p.include_jacobian ? 1.0 : 0.0)
                k += 1
            end

        elseif sp.kind == :timetree_heights
            tr = sp_nd.value::TimeTree
            bj = sp.bijector::TimeTreeHeightBijector
            ntot = ntotal_nodes(tr)
            total_gh = p.tree_grad_buf
            length(total_gh) < ntot && resize!(total_gh, ntot)
            @inbounds for u in 1:ntot; total_gh[u] = 0.0; end

            if beta != 0.0
                for ci in p.spec_dep_ctmc_idxs[si]
                    dnd = p.clamped_ctmcs[ci]
                    _accumulate_height_grad_from_clock!(total_gh, p.ctmc_branch_grads[ci], dnd.last_dist.clock, tr, beta)
                end
            end

            if p.include_prior
                ti = get(p.tree_prior_node_to_idx, sp.name, 0)
                if ti != 0 && p.tree_prior_adjoints[ti] !== nothing
                    gh_t = p.tree_prior_grad_h[ti]
                    @inbounds @simd for u in 1:ntot
                        total_gh[u] += gh_t[u]
                    end
                else
                    tree_logpdf_and_height_gradient!(total_gh, sp_nd.last_dist, tr)
                end
            end

            # Exact O(N) height-gradient contribution from any dependent AutocorrelatedBMClockPrior
            # (both centered prior branch-length dependence and NCP tree-structured rate dependence!)
            for pnd in p.spec_dep_priors[si]
                pnd.last_dist isa AutocorrelatedBMClockPrior || continue
                abm_p = pnd.last_dist::AutocorrelatedBMClockPrior
                r_vec = pnd.value::Vector{Float64}
                r_tr = root_node(tr)
                σ = Float64(ForwardDiff.value(abm_p.sigma))
                rr = Float64(ForwardDiff.value(abm_p.root_rate))
                c_drift = abm_p.log_mean_drift ? (0.5 * σ * σ) : 0.0
                nsi = get(p.ncp_br_node_to_spec_idx, pnd.name, 0)
                if nsi != 0 && p.ncp_br_kind[nsi] === :abm
                    sp_abm = p.specs[nsi]
                    g_r_abm = zeros(Float64, ntot)
                    if beta != 0.0
                        for ci in p.spec_dep_ctmc_idxs[nsi]
                            cnd = p.clamped_ctmcs[ci]
                            dist_c = cnd.last_dist::PhyloCTMC
                            gs_c = p.ctmc_branch_grads[ci]
                            clk_c = dist_c.clock
                            if clk_c isa AutocorrelatedBMClock
                                @inbounds for u in 1:ntot
                                    u == r_tr && continue
                                    contrib = 0.5 * beta * tr.branch_length[u] * gs_c[u]
                                    g_r_abm[u] += contrib
                                    par = tr.parent[u]
                                    (par != 0 && par != r_tr) && (g_r_abm[par] += contrib)
                                end
                            elseif clk_c isa UncorrelatedRelaxedClock
                                @inbounds for u in 1:ntot
                                    u == r_tr && continue
                                    g_r_abm[u] += beta * tr.branch_length[u] * gs_c[u]
                                end
                            end
                        end
                    end
                    pre = _abm_preorder_nonroot(tr)
                    acc_logr = zeros(Float64, ntot)
                    bias = (p.include_jacobian ? 1.0 : 0.0) - (p.include_prior ? 1.0 : 0.0)
                    @inbounds for u in 1:ntot
                        u == r_tr && continue
                        acc_logr[u] = r_vec[u] * g_r_abm[u] + bias
                    end
                    @inbounds for idx in length(pre):-1:1
                        u = pre[idx]
                        par = tr.parent[u]
                        par != r_tr && (acc_logr[par] += acc_logr[u])
                    end
                    @inbounds for u in 1:ntot
                        u == r_tr && continue
                        dt = Float64(tr.branch_length[u])
                        par = tr.parent[u]
                        slot = u < r_tr ? (u - 1) : (u - 2)
                        zu = z_work[sp_abm.offset + slot]
                        d_dt = acc_logr[u] * (σ * zu / (2.0 * sqrt(dt)) - c_drift) + bias * (0.5 / dt)
                        total_gh[par] += d_dt
                        total_gh[u] -= d_dt
                    end
                elseif p.include_prior
                    inv_2sig2 = 0.5 / (σ * σ)
                    @inbounds for u in 1:ntot
                        u == r_tr && continue
                        dt = Float64(tr.branch_length[u])
                        par = tr.parent[u]
                        rp = (par == r_tr) ? rr : r_vec[par]
                        a = log(r_vec[u]) - log(rp)
                        d_dt = -0.5 / dt + (a * a) * inv_2sig2 / (dt * dt) - (c_drift * c_drift) * inv_2sig2
                        total_gh[par] += d_dt
                        total_gh[u] -= d_dt
                    end
                end
            end

            pullback_heights!(grad, sp.offset, bj, tr, total_gh, z; include_jacobian=p.include_jacobian)
        end
    end

    p.z_work_valid = (beta != 0.0 || isempty(p.clamped_ctmcs))
    return target, grad
end

function _min_incident_branch(tr::TimeTree, u::Int)
    m = Inf
    for c in tr.children[u]
        m = min(m, tr.node_heights[u] - tr.node_heights[c])
    end
    p = tr.parent[u]
    if p != 0
        m = min(m, tr.node_heights[p] - tr.node_heights[u])
    end
    return m
end
