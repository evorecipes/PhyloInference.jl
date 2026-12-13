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
end

function PhyloCTMC(
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel;
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = (tree isa TimeTree ? StrictClock(1.0) : NoClock()),
    rate_multiplier::Real = 1.0,
    backend::AbstractLikelihoodBackend = NativeBackend()
)
    rate_multiplier > 0 || error("PhyloCTMC rate_multiplier must be > 0")
    return PhyloCTMC(tree, sub_model, rate_model, clock, Float64(rate_multiplier), backend)
end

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
    Dict{Symbol, Bool}()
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
        node.cache = make_likelihood_cache(dist.backend, data, dist.tree, dist.sub_model, dist.rate_model)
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
        nc_needed = effective_ncategories(dist.sub_model, rm)
        if nd.cache === nothing || nd.cache.ncats != nc_needed
            nd.cache = make_likelihood_cache(dist.backend, val, dist.tree, dist.sub_model, rm)
            force_full = true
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
function evaluate!(dag::ModelDAG; force_full::Bool = false)
    # Multi-partition guard: if multiple dirty PhyloCTMC nodes share a tree, preserve
    # `tree.dirty` across all of them so partition 1 clearing `tree.dirty` does not skip partitions 2..K.
    saved_tree_dirty = nothing
    for name in dag.order
        nd = dag.nodes[name]
        if nd isa DeterministicNode
            if force_full || nd.dirty
                nd.value = nd.fn(dag)
                nd.dirty = false
            end
        elseif nd isa StochasticNode
            if force_full || nd.dirty
                ctmc_force = force_full
                if !ctmc_force && nd.last_dist isa PhyloCTMC
                    for p in nd.parents
                        pnd = dag.nodes[p]
                        if !(pnd.value isa AbstractPhyloTree)
                            ctmc_force = true
                            break
                        end
                    end
                    if !ctmc_force
                        tr_p = nd.last_dist.tree
                        if saved_tree_dirty === nothing
                            saved_tree_dirty = Dict{UInt, BitVector}(objectid(tr_p) => copy(tr_p.dirty))
                        elseif haskey(saved_tree_dirty, objectid(tr_p))
                            copyto!(tr_p.dirty, saved_tree_dirty[objectid(tr_p)])
                        else
                            saved_tree_dirty[objectid(tr_p)] = copy(tr_p.dirty)
                        end
                    end
                end
                nd.logp = _eval_stochastic_logp(nd, dag; force_full=ctmc_force, allow_unchanged_skip=!force_full)
                nd.dirty = false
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
            if !has_det && dnd.cache !== nothing && dnd.last_dist isa PhyloCTMC && dnd.last_dist.tree === tr
                if saved_dirty !== nothing && seen_ctmc > 0
                    copyto!(tr.dirty, saved_dirty)
                end
                dnd.logp = _eval_cached_ctmc!(dnd.cache, dnd.last_dist; force_full = false)
                seen_ctmc += 1
            else
                if saved_dirty !== nothing && dnd.last_dist isa PhyloCTMC && dnd.last_dist.tree === tr && seen_ctmc > 0
                    copyto!(tr.dirty, saved_dirty)
                end
                dnd.logp = _eval_stochastic_logp(dnd, dag; force_full = false)
                if dnd.last_dist isa PhyloCTMC && dnd.last_dist.tree === tr
                    seen_ctmc += 1
                end
            end
            dnd.dirty = false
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
    dnds = dag.descendant_nodes[tree_name]
    @inbounds for dnd in dnds
        if dnd isa StochasticNode
            dnd.saved_logp = dnd.logp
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
    tnd.dirty = false
    dnds = dag.descendant_nodes[tree_name]
    @inbounds for dnd in dnds
        if dnd isa StochasticNode
            dnd.logp = dnd.saved_logp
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
    _any_dirty(dag) && evaluate!(dag)
    lp = 0.0
    @inbounds for nd in dag.prior_nodes
        lp += nd.logp
        isfinite(lp) || return -Inf
    end
    beta = dag.likelihood_beta
    if beta == 0.0
        return lp
    end
    ll = 0.0
    @inbounds for nd in dag.clamped_nodes
        ll += nd.logp
        isfinite(ll) || return -Inf
    end
    return lp + beta * ll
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
    fd_eps::Float64 = 1e-6
)
    evaluate!(dag; force_full=true)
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

    if include_trees
        t_names = params === nothing ? tree_nodes(dag) : Symbol[p for p in params if dag.nodes[p].value isa AbstractPhyloTree]
        for tname in t_names
            tr = dag.nodes[tname].value
            if tr isa TimeTree
                bj = TimeTreeHeightBijector(tr)
                d = unconstrained_dim(bj)
                push!(specs, _BlockParamSpec(tname, :timetree_heights, bj, off, d))
                off += d
            elseif tr isa UnrootedTree
                nedges = ntotal_nodes(tr) - 1
                bj = PositiveVectorBijector(nedges)
                push!(specs, _BlockParamSpec(tname, :unrooted_branches, bj, off, nedges))
                off += nedges
            end
        end
    end

    return ContinuousBlockLogDensity(dag, specs, off - 1, include_prior, include_jacobian, fd_eps)
end

LogDensityProblems.dimension(p::ContinuousBlockLogDensity) = p.dim
LogDensityProblems.capabilities(::Type{ContinuousBlockLogDensity}) = LogDensityProblems.LogDensityOrder{1}()

"""Pack current constrained DAG parameter values into unconstrained vector `z`."""
function pack_unconstrained(p::ContinuousBlockLogDensity)::Vector{Float64}
    z = Vector{Float64}(undef, p.dim)
    for sp in p.specs
        val = p.dag.nodes[sp.name].value
        if sp.kind == :continuous
            to_unconstrained!(z, sp.offset, sp.bijector, val)
        elseif sp.kind == :timetree_heights
            encode_heights!(z, sp.offset, sp.bijector::TimeTreeHeightBijector, val::TimeTree)
        elseif sp.kind == :unrooted_branches
            tr = val::UnrootedTree
            r = root_node(tr)
            k = 0
            for u in 1:ntotal_nodes(tr)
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
    lj = 0.0
    for sp in p.specs
        if sp.kind == :continuous
            val = to_constrained(sp.bijector, z, sp.offset)
            set_value!(p.dag, sp.name, val)
            if p.include_jacobian
                lj += logabsdetjac(sp.bijector, z, sp.offset)
            end
        elseif sp.kind == :timetree_heights
            tr = p.dag.nodes[sp.name].value::TimeTree
            lj_h = decode_heights!(tr, sp.bijector::TimeTreeHeightBijector, z, sp.offset)
            mark_node_dirty!(p.dag, sp.name)
            if p.include_jacobian
                lj += lj_h
            end
        elseif sp.kind == :unrooted_branches
            tr = p.dag.nodes[sp.name].value::UnrootedTree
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
    return lj
end

function LogDensityProblems.logdensity(p::ContinuousBlockLogDensity, z::AbstractVector{Float64})::Float64
    lj_jac = unpack_unconstrained!(p, z)
    val = p.include_prior ? logjoint(p.dag) : loglikelihood(p.dag)
    return isfinite(val) ? (val + lj_jac) : -Inf
end

function LogDensityProblems.logdensity_and_gradient(p::ContinuousBlockLogDensity, z::AbstractVector{Float64})
    lj_jac = unpack_unconstrained!(p, z)
    val = p.include_prior ? logjoint(p.dag) : loglikelihood(p.dag)
    target = isfinite(val) ? (val + lj_jac) : -Inf
    grad = zeros(Float64, p.dim)
    isfinite(target) || return target, grad

    has_continuous = any(sp -> sp.kind == :continuous, p.specs)
    eps_fd = p.fd_eps
    z_work = collect(Float64, z)

    # 1. Compute ONE analytical O(N) adjoint pass per clamped PhyloCTMC node!
    #    - If any continuous params are in the block (and non-mixture), compute full
    #      (grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights) in ONE pass!
    #    - If only tree branches/heights are in the block (e.g. :NUTS_TREE), compute
    #      lightweight grad_subs only!
    ctmc_adjoints = Dict{Symbol, FullLikelihoodAdjoint}()
    ctmc_branch_grads = Dict{Symbol, Vector{Float64}}()
    ctmc_is_mixture = Set{Symbol}()

    for obs_name in observed_nodes(p.dag)
        dnd = p.dag.nodes[obs_name]::StochasticNode
        dnd.last_dist isa PhyloCTMC || continue
        dist = dnd.last_dist
        rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
        if has_continuous && !(dist.sub_model isa MixtureSubstitutionModel)
            adj = loglikelihood_and_full_adjoint(dnd.cache, dist.tree, dist.sub_model, rm, dist.clock)
            ctmc_adjoints[obs_name] = adj
            ctmc_branch_grads[obs_name] = adj.grad_subs
        else
            dist.sub_model isa MixtureSubstitutionModel && push!(ctmc_is_mixture, obs_name)
            gb = zeros(Float64, ntotal_nodes(dist.tree))
            loglikelihood_and_branch_gradient!(gb, dnd.cache, dist.tree, dist.sub_model, rm, dist.clock)
            ctmc_branch_grads[obs_name] = gb
        end
    end

    # Helper: zero-mutation ForwardDiff-compatible logp evaluation for stochastic nodes
    function _eval_stochastic_logp_ad(nd::StochasticNode, dag::ModelDAG)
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

    # Helper: zero-pruning analytical surrogate for a single continuous parameter spec
    function eval_continuous_surrogate(sp::_BlockParamSpec, z_vec::Vector{Float64}, dep_ctmcs::Vector{Symbol}, dep_priors::Vector{Symbol})::Float64
        x_val = to_constrained(sp.bijector, z_vec, sp.offset)
        p.dag.nodes[sp.name].value = x_val
        # Recompute ONLY lightweight deterministic descendants (no tree pruning!)
        for dname in p.dag.descendants[sp.name]
            dnd = p.dag.nodes[dname]
            if dnd isa DeterministicNode
                dnd.value = dnd.fn(p.dag)
            end
        end
        s_val = 0.0
        # Analytical inner products with precomputed Frechet/RHAS/Clock adjoints
        for cname in dep_ctmcs
            cnd = p.dag.nodes[cname]::StochasticNode
            dist = cnd.dist_fn(p.dag)::PhyloCTMC
            adj = ctmc_adjoints[cname]
            rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
            # Q and pi contributions
            Q_cur = rate_matrix(dist.sub_model)
            pi_cur = frequencies(dist.sub_model)
            s_val += dot(adj.grad_Q, Q_cur) + dot(adj.grad_pi, pi_cur)
            # RHAS rate & weight contributions
            cr = category_rates(rm)
            cw = category_weights(rm)
            if length(cr) == length(adj.grad_cat_rates)
                s_val += dot(adj.grad_cat_rates, cr) + dot(adj.grad_cat_weights, cw)
            end
            # Clock branch-substitution contribution
            subs_cur = branch_substitutions(dist.clock, dist.tree)
            s_val += dot(adj.grad_subs, subs_cur)
        end
        # Prior contributions (node itself + dependent non-CTMC priors like ConstantCoalescentPrior(Ne))
        if p.include_prior
            s_val += _eval_stochastic_logp(p.dag.nodes[sp.name]::StochasticNode, p.dag)
            for pname in dep_priors
                s_val += _eval_stochastic_logp(p.dag.nodes[pname]::StochasticNode, p.dag)
            end
        end
        if p.include_jacobian
            s_val += logabsdetjac(sp.bijector, z_vec, sp.offset)
        end
        return s_val
    end

    # 2a. Collect all pure-prior continuous specs (no downstream PhyloCTMC, all downstream
    #     priors AD-compatible) so their parameters differentiate together in ONE exact
    #     ForwardDiff pass (e.g. solving a structured coalescent ODE ONCE for all θ)!
    ad_prior_specs = _BlockParamSpec[]
    ad_prior_names = Set{Symbol}()
    for sp in p.specs
        sp.kind == :continuous || continue
        desc = p.dag.descendants[sp.name]
        any(d -> haskey(ctmc_adjoints, d) || d in ctmc_is_mixture, desc) && continue
        dep_priors = Symbol[d for d in desc if p.dag.nodes[d] isa StochasticNode && !p.dag.nodes[d].clamped]
        all_ad = all(dep_priors) do pname
            ld = p.dag.nodes[pname].last_dist
            !(ld isa AbstractTreePrior) || supports_ad_params(ld)
        end
        if all_ad
            push!(ad_prior_specs, sp)
            push!(ad_prior_names, sp.name)
        end
    end

    if !isempty(ad_prior_specs)
        # Collect deduplicated topological list of touched deterministic & stochastic nodes
        touched_det_set = Set{Symbol}()
        touched_stoch_set = Set{Symbol}()
        for sp in ad_prior_specs
            push!(touched_stoch_set, sp.name)
            for d in p.dag.descendants[sp.name]
                nd = p.dag.nodes[d]
                if nd isa DeterministicNode
                    push!(touched_det_set, d)
                elseif nd isa StochasticNode && !nd.clamped
                    push!(touched_stoch_set, d)
                end
            end
        end
        touched_dets = Symbol[n for n in p.dag.order if n in touched_det_set]
        touched_stochs = Symbol[n for n in p.dag.order if n in touched_stoch_set]

        total_ad_dim = sum(sp.dim for sp in ad_prior_specs)
        z_group = Vector{Float64}(undef, total_ad_dim)
        local_offs = Vector{Int}(undef, length(ad_prior_specs))
        pos = 1
        for (k, sp) in enumerate(ad_prior_specs)
            local_offs[k] = pos
            for j in 0:(sp.dim - 1)
                z_group[pos + j] = z_work[sp.offset + j]
            end
            pos += sp.dim
        end

        ad_ok = true
        g_group = zeros(Float64, total_ad_dim)
        try
            f_group = function (zg::AbstractVector{D}) where {D<:Real}
                s_val = zero(float(zero(D)))
                for (k, sp) in enumerate(ad_prior_specs)
                    lo = local_offs[k]
                    p.dag.nodes[sp.name].value = to_constrained(sp.bijector, zg, lo)
                    if p.include_jacobian
                        s_val += logabsdetjac(sp.bijector, zg, lo)
                    end
                end
                for dname in touched_dets
                    dnd = p.dag.nodes[dname]::DeterministicNode
                    dnd.value = dnd.fn(p.dag)
                end
                if p.include_prior
                    for sname in touched_stochs
                        s_val += _eval_stochastic_logp_ad(p.dag.nodes[sname]::StochasticNode, p.dag)
                    end
                end
                return s_val
            end
            ForwardDiff.gradient!(g_group, f_group, z_group)
            for (k, sp) in enumerate(ad_prior_specs)
                lo = local_offs[k]
                for j in 0:(sp.dim - 1)
                    gj = g_group[lo + j]
                    grad[sp.offset + j] = isfinite(gj) ? gj : 0.0
                end
            end
        catch
            ad_ok = false
        finally
            # Always restore plain Float64 node values & deterministic descendants
            for sp in ad_prior_specs
                p.dag.nodes[sp.name].value = to_constrained(sp.bijector, z_work, sp.offset)
            end
            for dname in touched_dets
                dnd = p.dag.nodes[dname]::DeterministicNode
                dnd.value = dnd.fn(p.dag)
            end
        end
        if !ad_ok
            empty!(ad_prior_names)
        end
    end

    # 2b. Compute exact gradients for every remaining parameter spec in the block
    for sp in p.specs
        if sp.kind == :continuous
            sp.name in ad_prior_names && continue
            desc = p.dag.descendants[sp.name]
            dep_ctmcs = Symbol[d for d in desc if haskey(ctmc_adjoints, d)]
            dep_mix   = any(d -> d in ctmc_is_mixture, desc)
            dep_priors = Symbol[d for d in desc if p.dag.nodes[d] isa StochasticNode && !p.dag.nodes[d].clamped]

            if !dep_mix
                # Zero-pruning analytical adjoint pullback (microsecond surrogate!)
                for j in 0:(sp.dim - 1)
                    idx = sp.offset + j
                    orig = z_work[idx]
                    z_work[idx] = orig + eps_fd
                    fp = eval_continuous_surrogate(sp, z_work, dep_ctmcs, dep_priors)
                    z_work[idx] = orig - eps_fd
                    fm = eval_continuous_surrogate(sp, z_work, dep_ctmcs, dep_priors)
                    z_work[idx] = orig
                    grad[idx] = (isfinite(fp) && isfinite(fm)) ? (fp - fm) / (2.0 * eps_fd) : 0.0
                end
                # Restore sp and its deterministic descendants cleanly to z
                p.dag.nodes[sp.name].value = to_constrained(sp.bijector, z_work, sp.offset)
                for dname in desc
                    dnd = p.dag.nodes[dname]
                    if dnd isa DeterministicNode
                        dnd.value = dnd.fn(p.dag)
                    end
                end
            else
                # Fallback FD only for MixtureSubstitutionModel parameters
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
                evaluate!(p.dag; force_full=true)
            end

        elseif sp.kind == :unrooted_branches
            # Reuse already-computed O(N) analytical branch gradients from step 1!
            tr = p.dag.nodes[sp.name].value::UnrootedTree
            ntot = ntotal_nodes(tr)
            r = root_node(tr)
            total_gb = zeros(Float64, ntot)

            for dname in p.dag.descendants[sp.name]
                if haskey(ctmc_branch_grads, dname)
                    total_gb .+= ctmc_branch_grads[dname]
                end
            end

            if p.include_prior
                tnd = p.dag.nodes[sp.name]::StochasticNode
                tp = tnd.last_dist
                if tp isa UniformTreePrior && tp.branch_prior !== nothing
                    bp = tp.branch_prior
                    for u in 1:ntot
                        u == r && continue
                        b = tr.branch_length[u]
                        total_gb[u] += ForwardDiff.derivative(x -> logpdf(bp, x), b)
                    end
                end
            end

            k = 0
            @inbounds for u in 1:ntot
                u == r && continue
                grad[sp.offset + k] = tr.branch_length[u] * total_gb[u] + (p.include_jacobian ? 1.0 : 0.0)
                k += 1
            end

        elseif sp.kind == :timetree_heights
            # Reuse already-computed O(N) branch gradients -> chain rule to heights -> O(N) bijector pullback!
            tr = p.dag.nodes[sp.name].value::TimeTree
            bj = sp.bijector::TimeTreeHeightBijector
            ntot = ntotal_nodes(tr)
            r = root_node(tr)
            total_gh = zeros(Float64, ntot)

            for dname in p.dag.descendants[sp.name]
                if haskey(ctmc_branch_grads, dname)
                    dnd = p.dag.nodes[dname]::StochasticNode
                    clock = dnd.last_dist.clock
                    gs = ctmc_branch_grads[dname]
                    rates = clock isa LocalClock ? effective_branch_rates(clock, tr) : nothing
                    @inbounds for u in (tr.ntips + 1):ntot
                        g = 0.0
                        for c in tr.children[u]
                            rc = rates === nothing ? branch_rate(clock, c) : rates[c]
                            g += rc * gs[c]
                        end
                        if u != r
                            ru = rates === nothing ? branch_rate(clock, u) : rates[u]
                            g -= ru * gs[u]
                        end
                        total_gh[u] += g
                    end
                end
            end

            if p.include_prior
                tnd = p.dag.nodes[sp.name]::StochasticNode
                tp = tnd.last_dist
                tree_logpdf_and_height_gradient!(total_gh, tp, tr)
            end

            pullback_heights!(grad, sp.offset, bj, tr, total_gh, z; include_jacobian=p.include_jacobian)
        end
    end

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
