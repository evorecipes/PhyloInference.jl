# ==============================================================================
# ext/PhyloInferencePhylodynamicsExt.jl
# Weak-dependency package extension bridging PhyloInference.jl and
# epirecipes/Phylodynamics.jl:
# - Bidirectional APE-indexed tree conversion (TimeTree <-> PhyloTree / DatedTree)
# - First-class StructuredCoalescentPrior wrapping Phylodynamics.colik for
#   joint epidemiological + phylogenetic ML/MAP/Bayesian inference from sequences!
# ==============================================================================

module PhyloInferencePhylodynamicsExt

using PhyloInference
using Phylodynamics

"""
    to_phylodynamics_tree(tree::TimeTree; tip_states = nothing, default_state::Int = 1) -> Phylodynamics.PhyloTree

Convert a `PhyloInference.TimeTree` into a `Phylodynamics.PhyloTree`.
Because both types share identical APE `phylo` node numbering (`1:ntips` tips,
`ntips + 1` root, `ntips + 2 : ntotal` internals), conversion is \$O(N)\$ and lossless.
"""
function PhyloInference.to_phylodynamics_tree(
    tree::PhyloInference.TimeTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    default_state::Int = 1
)
    nt = PhyloInference.ntips(tree)
    edge, edge_length = PhyloInference.edge_matrix(tree)
    t_states = if tip_states !== nothing
        length(tip_states) == nt || error("tip_states length ($(length(tip_states))) != ntips ($nt)")
        Int.(tip_states)
    else
        st = Vector{Int}(undef, nt)
        for i in 1:nt
            meta_type = string(get(tree.node_metadata[i], "type", ""))
            st[i] = isempty(meta_type) ? default_state : Phylodynamics.infer_tip_state(tree.tip_labels[i], meta_type)
        end
        st
    end
    ntimes = PhyloInference.node_times(tree)
    return Phylodynamics.PhyloTree(
        edge,
        edge_length,
        copy(tree.tip_labels),
        t_states;
        node_time = ntimes,
        nnode = PhyloInference.ninternal(tree)
    )
end

"""
    to_dated_tree(tree::TimeTree; tip_states = nothing, sampleStates = nothing,
                  demes = ["Y1", "Y2"], minEdgeLength = 1e-6) -> Phylodynamics.DatedTree

Convert a `PhyloInference.TimeTree` into a `Phylodynamics.DatedTree` ready for
`Phylodynamics.colik`, `Phylodynamics.ace`, or `Phylodynamics.island_coalescent_ml`.
"""
function PhyloInference.to_dated_tree(
    tree::PhyloInference.TimeTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Vector{String} = ["Y1", "Y2"],
    minEdgeLength::Float64 = 1e-6
)
    pt = PhyloInference.to_phylodynamics_tree(tree; tip_states=tip_states)
    return Phylodynamics.DatedTree(
        pt;
        sampleTimes = tree.tip_dates,
        sampleStates = sampleStates,
        demes = demes,
        minEdgeLength = minEdgeLength
    )
end

"""
    from_phylodynamics_tree(pt::Phylodynamics.PhyloTree; min_branch_length = 1e-8) -> PhyloInference.TimeTree

Convert a `Phylodynamics.PhyloTree` (collapsing any degree-2 ReMASTER singleton
nodes while preserving total branch lengths and node states) into a
`PhyloInference.TimeTree`.
"""
function PhyloInference.from_phylodynamics_tree(
    pt::Phylodynamics.PhyloTree;
    min_branch_length::Float64 = 1e-8
)
    bt = Phylodynamics.collapse_singletons(pt)
    nt = Phylodynamics.ntips(bt)
    ni = bt.nnode
    ntot = nt + ni

    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    bl = zeros(Float64, ntot)
    for e in 1:size(bt.edge, 1)
        p = bt.edge[e, 1]
        c = bt.edge[e, 2]
        parent[c] = p
        push!(children[p], c)
        bl[c] = max(bt.edge_length[e], min_branch_length)
    end

    tdates = Float64.(bt.node_time[1:nt])
    max_td = maximum(tdates)
    heights = [max(0.0, max_td - Float64(bt.node_time[u])) for u in 1:ntot]

    # Enforce strictly increasing internal heights
    root = nt + 1
    function fix_h(u::Int)
        for c in children[u]
            fix_h(c)
        end
        if u > nt && !isempty(children[u])
            max_ch = maximum(heights[c] for c in children[u])
            if heights[u] <= max_ch + min_branch_length
                heights[u] = max_ch + min_branch_length
            end
        end
    end
    fix_h(root)

    meta = [Dict{String, Any}() for _ in 1:ntot]
    for u in 1:ntot
        if u <= length(bt.node_state) && bt.node_state[u] > 0
            meta[u]["type"] = string(bt.node_state[u])
        end
        meta[u]["time"] = Float64(bt.node_time[u])
    end

    tt = PhyloInference.TimeTree(
        nt, ni, copy(bt.tip_label), parent, children,
        tdates, max_td, heights, bl, meta, trues(ntot)
    )
    PhyloInference.sync_branch_lengths!(tt)
    return tt
end

"""
    StructuredCoalescentPrior(demographic_process, theta::Dict{String, Float64};
                              demes = ["Y1", "Y2"], tip_states = nothing,
                              sample_states = nothing, t0 = 0.0, res = 400,
                              likelihood = :PL2,
                              timeOfOriginBoundaryCondition = false)

First-class `PhyloInference.AbstractStructuredCoalescentPrior` wrapping
`Phylodynamics.colik` over a `Catalyst.jl`/`ModelingToolkit.jl` demographic
process (`build_demographic_process`). Usable directly inside `@phylomodel`
for joint Bayesian/MAP inference of epidemic parameters and dated phylogenies
from multiple sequence alignments!
"""
"""
    to_demographic_trajectory(tfgy::Phylodynamics.TFGY) -> PhyloInference.DemographicTrajectory{Float64}

Convert a `Phylodynamics.TFGY` (stored in reverse forward-time order `t_max -> t_0`)
into a smooth, linearly-interpolated `PhyloInference.DemographicTrajectory{Float64}`
indexed by ascending backward height `h = t_max - t`.
"""
function PhyloInference.to_demographic_trajectory(tfgy::Phylodynamics.TFGY)
    t_max = Float64(tfgy.times[1])
    heights = [max(0.0, t_max - Float64(t)) for t in tfgy.times]
    return PhyloInference.DemographicTrajectory(
        heights,
        tfgy.Fs,
        tfgy.Gs,
        tfgy.Ys;
        demes = copy(tfgy.demes)
    )
end

struct _PhyloDynStructuredCoalescentPrior{DM} <: PhyloInference.AbstractStructuredCoalescentPrior
    demographic_process::DM
    theta::Dict{String, Float64}
    demes::Vector{String}
    tip_states::Union{Nothing, Vector{Int}}
    sample_states::Union{Nothing, Matrix{Float64}}
    t0::Float64
    res::Int
    likelihood::Symbol
    timeOfOriginBoundaryCondition::Bool
    differentiable_ode::Bool
    min_substeps::Int
end

# Phylodynamics.build_demographic_process internally uses Float64 ModelingToolkit/Catalyst caches
PhyloInference.supports_ad_params(::_PhyloDynStructuredCoalescentPrior) = false

function PhyloInference.StructuredCoalescentPrior(
    demographic_process,
    theta::AbstractDict{<:AbstractString, <:Real};
    demes::Vector{String} = ["Y1", "Y2"],
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    t0::Real = 0.0,
    res::Int = 400,
    likelihood::Symbol = :PL2,
    timeOfOriginBoundaryCondition::Bool = false,
    differentiable_ode::Bool = true,
    min_substeps::Int = 4
)
    th = Dict{String, Float64}(String(k) => Float64(v) for (k, v) in theta)
    ts = tip_states === nothing ? nothing : Int.(tip_states)
    ss = sample_states === nothing ? nothing : Float64.(sample_states)
    return _PhyloDynStructuredCoalescentPrior(
        demographic_process, th, copy(demes), ts, ss,
        Float64(t0), res, likelihood, timeOfOriginBoundaryCondition,
        differentiable_ode, min_substeps
    )
end

function _phylodyn_tfgy(p::_PhyloDynStructuredCoalescentPrior, tree::PhyloInference.TimeTree)
    return p.demographic_process(p.theta, nothing, p.t0, tree.max_tip_date; res = p.res)
end

function PhyloInference.tree_logpdf(p::_PhyloDynStructuredCoalescentPrior, tree::PhyloInference.TimeTree)
    PhyloInference.is_valid_timetree(tree) || return -Inf
    if p.differentiable_ode
        tfgy = _phylodyn_tfgy(p, tree)
        traj = PhyloInference.to_demographic_trajectory(tfgy)
        S = PhyloInference._normalize_sample_states(
            PhyloInference.ntips(tree), PhyloInference.ndemes(traj);
            tip_states = p.tip_states, sample_states = p.sample_states, tree = tree
        )
        ll = PhyloInference.structured_coalescent_logpdf(
            tree.node_heights, tree, S, traj;
            likelihood = p.likelihood,
            min_substeps = p.min_substeps,
            time_of_origin_boundary_condition = p.timeOfOriginBoundaryCondition
        )
        return isfinite(ll) ? Float64(ll) : -Inf
    end
    bdt = PhyloInference.to_dated_tree(
        tree;
        tip_states = p.tip_states,
        sampleStates = p.sample_states,
        demes = p.demes
    )
    ll = Phylodynamics.colik(
        bdt,
        p.theta,
        p.demographic_process;
        t0 = p.t0,
        res = p.res,
        timeOfOriginBoundaryCondition = p.timeOfOriginBoundaryCondition,
        likelihood = p.likelihood
    )
    return isfinite(ll) ? Float64(ll) : -Inf
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_PhyloDynStructuredCoalescentPrior,
    tree::PhyloInference.TimeTree
)::Float64
    PhyloInference.is_valid_timetree(tree) || return -Inf
    # Solve the Phylodynamics forward demographic ODE ONCE, then differentiate
    # all (N - 1) internal heights smoothly in ONE chunked ForwardDiff pass!
    tfgy = _phylodyn_tfgy(p, tree)
    traj = PhyloInference.to_demographic_trajectory(tfgy)
    S = PhyloInference._normalize_sample_states(
        PhyloInference.ntips(tree), PhyloInference.ndemes(traj);
        tip_states = p.tip_states, sample_states = p.sample_states, tree = tree
    )
    return PhyloInference._structured_coalescent_height_grad!(
        grad_h, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.timeOfOriginBoundaryCondition
    )
end

end # module PhyloInferencePhylodynamicsExt
