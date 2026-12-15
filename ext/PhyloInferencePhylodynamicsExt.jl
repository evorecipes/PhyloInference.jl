# ==============================================================================
# ext/PhyloInferencePhylodynamicsExt.jl
# Weak-dependency package extension bridging PhyloInference.jl and
# evorecipes/Phylodynamics.jl via PhyloInterfaces.jl:
# - Zero-boilerplate bidirectional constructors & conversions:
#     * TimeTree / UnrootedTree <-> PhyloTree / DatedTree / TreeDatingResult / SimTree / MGPTree
#     * TFGY{T} -> DemographicTrajectory{T} (preserving ForwardDiff.Dual!)
# - Memoized StructuredCoalescentPrior supporting NamedTuple/Dict theta & x0
# - First-class AD-differentiable GLCTCoalescentPrior & SAASIPrior for @phylomodel
# - Direct simulate_alignment on Phylodynamics trees
# ==============================================================================

module PhyloInferencePhylodynamicsExt

using PhyloInterfaces
using PhyloInference
using Phylodynamics
using Random

# ------------------------------------------------------------------------------
# 1. Bidirectional Tree Conversions (Constructors + Backwards-Compatible Aliases)
# ------------------------------------------------------------------------------

function _resolve_tip_states_from_timetree(
    tree::PhyloInference.TimeTree,
    tip_states::Union{Nothing, AbstractVector{Int}},
    demes::Union{Nothing, AbstractVector{<:AbstractString}},
    default_state::Int
)::Vector{Int}
    nt = PhyloInference.ntips(tree)
    if tip_states !== nothing
        length(tip_states) == nt || error("tip_states length ($(length(tip_states))) != ntips ($nt)")
        return Int.(tip_states)
    end
    deme_map = demes === nothing ? nothing : Dict{String, Int}(String(d) => i for (i, d) in enumerate(demes))
    st = Vector{Int}(undef, nt)
    for i in 1:nt
        raw = get(tree.node_metadata[i], "type", nothing)
        if raw === nothing
            st[i] = default_state
        elseif raw isa Integer
            st[i] = Int(raw)
        else
            meta_str = strip(string(raw))
            if isempty(meta_str)
                st[i] = default_state
            elseif deme_map !== nothing && haskey(deme_map, meta_str)
                st[i] = deme_map[meta_str]
            else
                parsed = tryparse(Int, meta_str)
                st[i] = parsed !== nothing ? parsed : Phylodynamics.infer_tip_state(tree.tip_labels[i], meta_str)
            end
        end
    end
    return st
end

"""
    Phylodynamics.PhyloTree(tree::TimeTree; tip_states = nothing, demes = nothing, default_state = 1)
    Phylodynamics.PhyloTree(tree::UnrootedTree; default_state = 1)

Convert a `PhyloInference.TimeTree` or `UnrootedTree` directly into a
`Phylodynamics.PhyloTree` in \$O(N)\$ time while preserving APE node numbering
and string-named deme annotations via `demes`.
"""
function Phylodynamics.PhyloTree(
    tree::PhyloInference.TimeTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    default_state::Int = 1
)
    edge, edge_length = PhyloInference.edge_matrix(tree)
    t_states = _resolve_tip_states_from_timetree(tree, tip_states, demes, default_state)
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

function Phylodynamics.PhyloTree(
    tree::PhyloInference.UnrootedTree;
    default_state::Int = 1
)
    nt = PhyloInference.ntips(tree)
    edge, edge_length = PhyloInference.edge_matrix(tree)
    return Phylodynamics.PhyloTree(
        edge,
        edge_length,
        copy(tree.tip_labels),
        fill(default_state, nt);
        nnode = PhyloInference.ninternal(tree)
    )
end

function PhyloInference.to_phylodynamics_tree(
    tree::PhyloInference.TimeTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    default_state::Int = 1
)
    return Phylodynamics.PhyloTree(tree; tip_states = tip_states, demes = demes, default_state = default_state)
end

PhyloInference.to_phylodynamics_tree(tree::PhyloInference.UnrootedTree; default_state::Int = 1) =
    Phylodynamics.PhyloTree(tree; default_state = default_state)

"""
    Phylodynamics.DatedTree(tree::TimeTree; tip_states = nothing, sampleStates = nothing,
                            demes = nothing, minEdgeLength = 1e-6) -> Phylodynamics.DatedTree

Construct a `Phylodynamics.DatedTree` directly from a `PhyloInference.TimeTree`.
"""
function Phylodynamics.DatedTree(
    tree::PhyloInference.TimeTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    minEdgeLength::Float64 = 1e-6
)
    demes_vec = if demes !== nothing
        String.(collect(demes))
    elseif sampleStates !== nothing
        ["deme_$k" for k in 1:size(sampleStates, 2)]
    elseif tip_states !== nothing
        m = max(1, maximum(tip_states))
        ["Y$k" for k in 1:m]
    else
        ["Y1", "Y2"]
    end
    pt = Phylodynamics.PhyloTree(tree; tip_states = tip_states, demes = demes_vec)
    return Phylodynamics.DatedTree(
        pt;
        sampleTimes = tree.tip_dates,
        sampleStates = sampleStates,
        demes = demes_vec,
        minEdgeLength = minEdgeLength
    )
end

function PhyloInference.to_dated_tree(
    tree::PhyloInference.TimeTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    minEdgeLength::Float64 = 1e-6
)
    return Phylodynamics.DatedTree(
        tree;
        tip_states = tip_states,
        sampleStates = sampleStates,
        demes = demes,
        minEdgeLength = minEdgeLength
    )
end

function _resolve_mgp_tip_demes(
    tree::PhyloInference.TimeTree,
    tip_states::Union{Nothing, AbstractVector{Int}},
    demes::Union{Nothing, AbstractVector{<:AbstractString}},
    use_tip_states::Bool
)::Union{Nothing, Vector{Int}}
    nt = PhyloInference.ntips(tree)
    if tip_states !== nothing
        length(tip_states) == nt || error("tip_states length ($(length(tip_states))) != ntips ($nt)")
        return Int.(tip_states)
    end
    if !use_tip_states && (demes === nothing || isempty(demes))
        return nothing
    end
    deme_map = (demes === nothing || isempty(demes)) ? nothing : Dict{String, Int}(String(d) => i for (i, d) in enumerate(demes))
    st = zeros(Int, nt)
    any_obs = false
    for i in 1:nt
        raw = get(tree.node_metadata[i], "type", nothing)
        if raw === nothing
            st[i] = 0
        elseif raw isa Integer
            v = Int(raw)
            st[i] = v > 0 ? v : 0
            any_obs |= (st[i] > 0)
        else
            meta_str = strip(string(raw))
            if isempty(meta_str)
                st[i] = 0
            elseif deme_map !== nothing && haskey(deme_map, meta_str)
                st[i] = deme_map[meta_str]
                any_obs = true
            else
                parsed = tryparse(Int, meta_str)
                if parsed !== nothing && parsed > 0
                    st[i] = parsed
                    any_obs = true
                elseif deme_map === nothing
                    v = Phylodynamics.infer_tip_state(tree.tip_labels[i], meta_str)
                    st[i] = v > 0 ? v : 0
                    any_obs |= (st[i] > 0)
                else
                    st[i] = 0
                end
            end
        end
    end
    return any_obs ? st : nothing
end

"""
    Phylodynamics.mgp_tree(tree::TimeTree; t0 = nothing, tf = nothing, root_stem = true,
                           tip_states = nothing, use_tip_states = false,
                           deme_names = String[], sa_tol = 1e-10,
                           strict_bounds = false) -> Phylodynamics.MGPTree

Convert a `PhyloInference.TimeTree` directly into a forward-in-time
`Phylodynamics.MGPTree` via `Phylodynamics.mgp_tree_from_arrays` (zero Newick
serialization/parsing overhead). Unobserved tip demes are represented as `0`
(never silently coerced to deme `1`).
"""
function Phylodynamics.mgp_tree(
    tree::PhyloInference.TimeTree;
    t0::Union{Nothing, Real} = nothing,
    tf::Union{Nothing, Real} = nothing,
    root_stem::Bool = true,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    use_tip_states::Bool = false,
    deme_names::AbstractVector{<:AbstractString} = String[],
    sa_tol::Float64 = 1e-10,
    strict_bounds::Bool = false
)
    dnames = String.(collect(deme_names))
    nt = PhyloInference.ntips(tree)
    ntot = PhyloInference.ntotal_nodes(tree)
    ntimes = Vector{Float64}(undef, ntot)
    max_td = tree.max_tip_date
    @inbounds for u in 1:ntot
        ntimes[u] = max_td - tree.node_heights[u]
    end
    t_root = max_td - PhyloInference.root_height(tree)
    t0_val = t0 === nothing ? t_root : Float64(t0)
    tf_val = tf === nothing ? max_td : Float64(tf)
    tdemes = _resolve_mgp_tip_demes(tree, tip_states, isempty(dnames) ? nothing : dnames, use_tip_states)
    return Phylodynamics.mgp_tree_from_arrays(
        tree.parent, tree.children, ntimes;
        t0 = t0_val,
        tf = tf_val,
        root_stem = root_stem,
        tip_demes = tdemes,
        n_tips = nt,
        sa_tol = sa_tol,
        strict_bounds = strict_bounds
    )
end

"""
    TimeTree(pt::Phylodynamics.PhyloTree; demes = nothing, min_branch_length = 1e-8) -> TimeTree
    TimeTree(bdt::Phylodynamics.DatedTree; min_branch_length = 1e-8) -> TimeTree
    TimeTree(tdr::Phylodynamics.TreeDatingResult; min_branch_length = 1e-8) -> TimeTree
    TimeTree(st::Phylodynamics.SimTree; min_branch_length = 1e-8) -> TimeTree

Convert any `Phylodynamics` rooted/dated tree directly into a `PhyloInference.TimeTree`,
collapsing degree-2 ReMASTER singleton nodes while preserving node times and deme labels.
"""
function PhyloInference.TimeTree(
    pt::Phylodynamics.PhyloTree;
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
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

    dnames = demes === nothing ? nothing : String.(collect(demes))
    meta = [Dict{String, Any}() for _ in 1:ntot]
    for u in 1:ntot
        if u <= length(bt.node_state) && bt.node_state[u] > 0
            st_u = bt.node_state[u]
            meta[u]["type"] = (dnames !== nothing && 1 <= st_u <= length(dnames)) ? dnames[st_u] : string(st_u)
        end
        meta[u]["time"] = Float64(bt.node_time[u])
    end
    if pt.true_jumps_12 > 0 || pt.true_jumps_21 > 0
        meta[root]["true_jumps_12"] = pt.true_jumps_12
        meta[root]["true_jumps_21"] = pt.true_jumps_21
    end

    tt = PhyloInference.TimeTree(
        nt, ni, copy(bt.tip_label), parent, children,
        tdates, max_td, heights, bl, meta, trues(ntot)
    )
    PhyloInference.sync_branch_lengths!(tt)
    return tt
end

function PhyloInference.TimeTree(bdt::Phylodynamics.DatedTree; min_branch_length::Float64 = 1e-8)
    tt = PhyloInference.TimeTree(bdt.tree; demes = bdt.demes, min_branch_length = min_branch_length)
    copyto!(tt.tip_dates, bdt.sampleTimes)
    tt.max_tip_date = bdt.maxSampleTime
    return tt
end

PhyloInference.TimeTree(tdr::Phylodynamics.TreeDatingResult; min_branch_length::Float64 = 1e-8) =
    PhyloInference.TimeTree(tdr.tree; min_branch_length = min_branch_length)

PhyloInference.TimeTree(st::Phylodynamics.SimTree; min_branch_length::Float64 = 1e-8) =
    PhyloInference.TimeTree(Phylodynamics.simtree_to_phylotree(st); min_branch_length = min_branch_length)

PhyloInference.from_phylodynamics_tree(
    pt::Union{Phylodynamics.PhyloTree, Phylodynamics.DatedTree, Phylodynamics.TreeDatingResult, Phylodynamics.SimTree};
    kwargs...
) = PhyloInference.TimeTree(pt; kwargs...)

# ------------------------------------------------------------------------------
# 2. Type-Generic Demographic Trajectory Bridge (Preserves ForwardDiff.Dual!)
# ------------------------------------------------------------------------------

"""
    to_demographic_trajectory(tfgy::Phylodynamics.TFGY{T}) -> DemographicTrajectory{T}
    DemographicTrajectory(tfgy::Phylodynamics.TFGY{T}) -> DemographicTrajectory{T}

Convert a `Phylodynamics.TFGY{T}` (reverse forward-time order `t_max -> t_0`) into a
`PhyloInference.DemographicTrajectory{T}` indexed by ascending backward height
`h = t_max - t`, preserving element type `T` (including `ForwardDiff.Dual`).
"""
function PhyloInference.to_demographic_trajectory(tfgy::Phylodynamics.TFGY{T}) where {T<:Real}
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

PhyloInference.DemographicTrajectory(tfgy::Phylodynamics.TFGY) =
    PhyloInference.to_demographic_trajectory(tfgy)

# ------------------------------------------------------------------------------
# 3. Direct Sequence Simulation on Phylodynamics Trees
# ------------------------------------------------------------------------------

for TPD in (:(Phylodynamics.PhyloTree), :(Phylodynamics.DatedTree),
            :(Phylodynamics.TreeDatingResult), :(Phylodynamics.SimTree))
    @eval function PhyloInference.simulate_alignment(
        tree::$TPD,
        sub_model::PhyloInference.AbstractSubstitutionModel,
        nsites::Int;
        kwargs...
    )
        return PhyloInference.simulate_alignment(PhyloInference.TimeTree(tree), sub_model, nsites; kwargs...)
    end
end

# ------------------------------------------------------------------------------
# 4. Memoized StructuredCoalescentPrior (Catalyst / MTK / ModelFGY)
# ------------------------------------------------------------------------------

function _to_param_dict(x::AbstractDict)::Dict{String, Float64}
    return Dict{String, Float64}(String(k) => Float64(v) for (k, v) in x)
end

function _to_param_dict(x::NamedTuple)::Dict{String, Float64}
    return Dict{String, Float64}(String(k) => Float64(v) for (k, v) in pairs(x))
end

struct _PhyloDynStructuredCoalescentPrior{DM} <: PhyloInference.AbstractStructuredCoalescentPrior
    demographic_process::DM
    theta::Dict{String, Float64}
    x0::Union{Nothing, Dict{String, Float64}}
    demes::Vector{String}
    tip_states::Union{Nothing, Vector{Int}}
    sample_states::Union{Nothing, Matrix{Float64}}
    t0::Float64
    res::Int
    likelihood::Symbol
    timeOfOriginBoundaryCondition::Bool
    differentiable_ode::Bool
    min_substeps::Int
    traj_cache_lock::ReentrantLock
    traj_cache::Base.RefValue{Union{Nothing, Tuple{Float64, PhyloInference.DemographicTrajectory{Float64}}}}
end

PhyloInference.supports_ad_params(::_PhyloDynStructuredCoalescentPrior) = false

"""
    StructuredCoalescentPrior(demographic_process, theta;
                              x0 = nothing, demes = ["Y1", "Y2"],
                              tip_states = nothing, sample_states = nothing,
                              t0 = 0.0, res = 400, likelihood = :PL2,
                              timeOfOriginBoundaryCondition = false,
                              differentiable_ode = true, min_substeps = 4)

First-class `AbstractStructuredCoalescentPrior` wrapping a `Phylodynamics`
`build_demographic_process` callable (from `Catalyst.jl`, `ModelingToolkit.jl`,
or `ModelFGY`). Accepts either `Dict` (string or `Symbol` keys) or `NamedTuple`
for `theta` and `x0`, and caches the solved ODE trajectory per `max_tip_date`
so pure tree/substitution MCMC proposals avoid redundant ODE integrations.
"""
function PhyloInference.StructuredCoalescentPrior(
    demographic_process,
    theta::Union{AbstractDict, NamedTuple};
    x0::Union{Nothing, AbstractDict, NamedTuple} = nothing,
    demes::AbstractVector{<:AbstractString} = ["Y1", "Y2"],
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    t0::Real = 0.0,
    res::Int = 400,
    likelihood::Symbol = :PL2,
    timeOfOriginBoundaryCondition::Bool = false,
    differentiable_ode::Bool = true,
    min_substeps::Int = 4
)
    th = _to_param_dict(theta)
    x0_d = x0 === nothing ? nothing : _to_param_dict(x0)
    ts = tip_states === nothing ? nothing : Int.(tip_states)
    ss = sample_states === nothing ? nothing : Float64.(sample_states)
    return _PhyloDynStructuredCoalescentPrior(
        demographic_process, th, x0_d, String.(collect(demes)), ts, ss,
        Float64(t0), res, likelihood, timeOfOriginBoundaryCondition,
        differentiable_ode, min_substeps,
        ReentrantLock(), Ref{Union{Nothing, Tuple{Float64, PhyloInference.DemographicTrajectory{Float64}}}}(nothing)
    )
end

function _phylodyn_cached_traj(
    p::_PhyloDynStructuredCoalescentPrior,
    t_end::Float64
)::PhyloInference.DemographicTrajectory{Float64}
    lock(p.traj_cache_lock) do
        c = p.traj_cache[]
        if c !== nothing && c[1] == t_end
            return c[2]
        end
        tfgy = p.demographic_process(p.theta, p.x0, p.t0, t_end; res = p.res)
        traj = PhyloInference.to_demographic_trajectory(tfgy)
        p.traj_cache[] = (t_end, traj)
        return traj
    end
end

function PhyloInference.tree_logpdf(p::_PhyloDynStructuredCoalescentPrior, tree::PhyloInference.TimeTree)
    PhyloInference.is_valid_timetree(tree) || return -Inf
    if p.differentiable_ode
        traj = _phylodyn_cached_traj(p, tree.max_tip_date)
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
    bdt = Phylodynamics.DatedTree(
        tree;
        tip_states = p.tip_states,
        sampleStates = p.sample_states,
        demes = p.demes
    )
    ll = Phylodynamics.colik(
        bdt,
        p.theta,
        p.demographic_process;
        x0 = p.x0,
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
    traj = _phylodyn_cached_traj(p, tree.max_tip_date)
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

# ------------------------------------------------------------------------------
# 5. AD-Differentiable GLCT Phase-Type Structured Coalescent Prior
# ------------------------------------------------------------------------------

struct _GLCTCoalescentPrior{T<:Real, TS<:Real} <: PhyloInference.AbstractStructuredCoalescentPrior
    spec::Phylodynamics.PhaseTypeSpec{TS}
    beta0::T
    N_pop::T
    I0::T
    u0_S::Union{Nothing, T}
    u0_Y::Union{Nothing, Vector{T}}
    u0_R::T
    t0::Float64
    seed::Symbol
    sis::Bool
    res::Int
    likelihood::Symbol
    min_substeps::Int
    time_of_origin_boundary_condition::Bool
    sample_states::Union{Nothing, Matrix{Float64}}
end

PhyloInference.supports_ad_params(::_GLCTCoalescentPrior) = true

"""
    GLCTCoalescentPrior(spec::PhaseTypeSpec, beta0::Real, N_pop::Real;
                        I0 = 1.0, u0_S = nothing, u0_Y = nothing, u0_R = 0.0,
                        t0 = 0.0, seed = :stable, sis = false, res = 400,
                        likelihood = :PL2, min_substeps = 4,
                        time_of_origin_boundary_condition = false,
                        sample_states = nothing)

`ForwardDiff`-differentiable non-exponential infectious period structured coalescent
tree prior backed by `Phylodynamics.solve_glct_tfgy`. Supports both parameter AD
and analytical/AD internal-node height gradients inside `@phylomodel` / `NUTSOperator`.
"""
function PhyloInference.GLCTCoalescentPrior(
    spec::Phylodynamics.PhaseTypeSpec{TS},
    beta0::Real,
    N_pop::Real;
    I0::Real = 1.0,
    u0_S::Union{Nothing, Real} = nothing,
    u0_Y::Union{Nothing, AbstractVector{<:Real}} = nothing,
    u0_R::Real = 0.0,
    t0::Real = 0.0,
    seed::Symbol = :stable,
    sis::Bool = false,
    res::Int = 400,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    time_of_origin_boundary_condition::Bool = false,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing
) where {TS<:Real}
    T = promote_type(
        Float64, TS, typeof(beta0), typeof(N_pop), typeof(I0), typeof(u0_R),
        u0_S === nothing ? Float64 : typeof(u0_S),
        u0_Y === nothing ? Float64 : eltype(u0_Y)
    )
    return _GLCTCoalescentPrior{T, TS}(
        spec, T(beta0), T(N_pop), T(I0),
        u0_S === nothing ? nothing : T(u0_S),
        u0_Y === nothing ? nothing : Vector{T}(u0_Y),
        T(u0_R), Float64(t0), seed, sis, res, likelihood,
        min_substeps, time_of_origin_boundary_condition,
        sample_states === nothing ? nothing : Float64.(sample_states)
    )
end

function _glct_trajectory(p::_GLCTCoalescentPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    m = Phylodynamics.nstages(p.spec)
    u0_Y = if p.u0_Y !== nothing
        p.u0_Y
    elseif p.seed === :entry
        p.I0 .* T.(p.spec.alpha)
    else
        p.I0 .* T.(Phylodynamics.stable_stage_distribution(p.spec, p.beta0))
    end
    u0_S = p.u0_S === nothing ? max(T(1e-6), p.N_pop - sum(u0_Y) - p.u0_R) : p.u0_S
    t_end = tree.max_tip_date
    t_start = p.t0 < t_end ? p.t0 : (t_end - max(PhyloInference.root_height(tree) * 1.25, 1.0))
    tfgy = Phylodynamics.solve_glct_tfgy(
        p.spec, p.beta0, p.N_pop, u0_S, u0_Y, p.u0_R, (t_start, t_end);
        sis = p.sis, res = p.res
    )
    return PhyloInference.to_demographic_trajectory(tfgy)
end

function _glct_sample_states(p::_GLCTCoalescentPrior, tree::PhyloInference.TimeTree, m::Int)::Matrix{Float64}
    nt = PhyloInference.ntips(tree)
    if p.sample_states !== nothing
        return p.sample_states
    end
    # Unobserved infectious stages: uniform stage sampling probability across the m stages
    return fill(1.0 / m, nt, m)
end

function PhyloInference.tree_logpdf(p::_GLCTCoalescentPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    traj = _glct_trajectory(p, tree)
    S = _glct_sample_states(p, tree, PhyloInference.ndemes(traj))
    return PhyloInference.structured_coalescent_logpdf(
        tree.node_heights, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.time_of_origin_boundary_condition
    )
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_GLCTCoalescentPrior,
    tree::PhyloInference.TimeTree
)::Float64
    PhyloInference.is_valid_timetree(tree) || return -Inf
    traj = _glct_trajectory(p, tree)
    S = _glct_sample_states(p, tree, PhyloInference.ndemes(traj))
    return PhyloInference._structured_coalescent_height_grad!(
        grad_h, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.time_of_origin_boundary_condition
    )
end

# ------------------------------------------------------------------------------
# 6. AD-Differentiable SAASI / Multi-Type Birth-Death-Sampling Tree Prior
# ------------------------------------------------------------------------------

struct _SAASIPrior{T<:Real} <: PhyloInference.AbstractTreePrior
    states::Vector{String}
    Q::Matrix{T}
    lambda::Vector{T}
    mu::Vector{T}
    psi::Vector{T}
    root_prior::Vector{Float64}
    rho::Union{Nothing, Vector{Float64}}
    tip_states::Union{Nothing, Vector{Int}}
    oriented::Bool
    condition_survival::Bool
end

PhyloInference.supports_ad_params(::_SAASIPrior) = true

"""
    SAASIPrior(params::SAASIParams, Q::AbstractMatrix; tip_states = nothing,
               rho = nothing, oriented = false, condition_survival = false)
    SAASIPrior(states, Q, lambda, mu, psi; root_prior = nothing, tip_states = nothing,
               rho = nothing, oriented = false, condition_survival = false)

`ForwardDiff`-differentiable Multi-Type Birth-Death-Sampling (MTBD / SAASI)
tree prior wrapping `Phylodynamics.saasi_loglik` for joint sequence + sampling-aware
phylogeographic inference inside `@phylomodel`.
"""
function PhyloInference.SAASIPrior(
    states::AbstractVector{<:AbstractString},
    Q::AbstractMatrix{<:Real},
    lambda::AbstractVector{<:Real},
    mu::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    root_prior::Union{Nothing, AbstractVector{<:Real}} = nothing,
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false
)
    m = length(states)
    T = promote_type(Float64, eltype(Q), eltype(lambda), eltype(mu), eltype(psi))
    rp = root_prior === nothing ? fill(1.0 / m, m) : Float64.(collect(root_prior))
    return _SAASIPrior{T}(
        String.(collect(states)),
        Matrix{T}(Q),
        Vector{T}(lambda),
        Vector{T}(mu),
        Vector{T}(psi),
        rp,
        rho === nothing ? nothing : Float64.(collect(rho)),
        tip_states === nothing ? nothing : Int.(collect(tip_states)),
        oriented,
        condition_survival
    )
end

function PhyloInference.SAASIPrior(
    params::Phylodynamics.SAASIParams,
    Q::AbstractMatrix{<:Real};
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false
)
    return PhyloInference.SAASIPrior(
        params.states, Q, params.lambda, params.mu, params.psi;
        root_prior = params.root_prior,
        rho = rho,
        tip_states = tip_states,
        oriented = oriented,
        condition_survival = condition_survival
    )
end

function PhyloInference.tree_logpdf(p::_SAASIPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    pt = Phylodynamics.PhyloTree(tree; tip_states = p.tip_states, demes = p.states)
    return Phylodynamics.saasi_loglik(
        pt, p.Q, p.lambda, p.mu, p.psi;
        root_prior = p.root_prior,
        rho = p.rho,
        oriented = p.oriented,
        condition_survival = p.condition_survival
    )
end

# ------------------------------------------------------------------------------
# 7. Marginal Genealogy Process (MGP) Priors:
#    - LBDPExactPrior (analytical linear birth-death-sampling MGP with explicit n0)
#    - SCMGPSurrogatePrior (deterministic Volz SC surrogate with memoized ODE)
#    - MGPPrior (dual-fidelity SC surrogate + seeded exact particle filter)
# ------------------------------------------------------------------------------

function _timetree_to_mgp(
    tree::PhyloInference.TimeTree,
    origin::Float64,
    tf::Float64,
    tip_demes::Union{Nothing, Vector{Int}},
    sa_tol::Float64
)::Union{Nothing, Phylodynamics.MGPTree}
    (isfinite(origin) && origin > 0.0 && isfinite(tf)) || return nothing
    PhyloInference.is_valid_timetree(tree; tol = -sa_tol) || return nothing
    max_td = tree.max_tip_date
    (max_td <= tf + 1e-9) || return nothing
    t0 = tf - origin
    t_root = max_td - PhyloInference.root_height(tree)
    (t_root > t0 + 1e-12) || return nothing
    nt = PhyloInference.ntips(tree)
    ntot = PhyloInference.ntotal_nodes(tree)
    ntimes = Vector{Float64}(undef, ntot)
    @inbounds for u in 1:ntot
        ntimes[u] = max_td - tree.node_heights[u]
    end
    return Phylodynamics.mgp_tree_from_arrays(
        tree.parent, tree.children, ntimes;
        t0 = t0,
        tf = tf,
        root_stem = true,
        tip_demes = tip_demes,
        n_tips = nt,
        sa_tol = sa_tol,
        strict_bounds = true
    )
end

function _normalize_mgp_tip_demes(
    tip_demes::Union{Nothing, AbstractVector{Int}},
    deme_names::Union{Nothing, AbstractVector{<:AbstractString}},
    tree_for_demes::Union{Nothing, PhyloInference.TimeTree}
)::Union{Nothing, Vector{Int}}
    if tip_demes !== nothing
        v = Int.(collect(tip_demes))
        return all(==(0), v) ? nothing : v
    end
    if tree_for_demes !== nothing && deme_names !== nothing && !isempty(deme_names)
        return _resolve_mgp_tip_demes(tree_for_demes, nothing, deme_names, true)
    end
    return nothing
end

# --- 7a. LBDPExactPrior ---

struct _LBDPExactPrior <: PhyloInference.AbstractTreePrior
    lambda::Float64
    mu::Float64
    psi::Float64
    chi::Float64
    origin::Float64
    tf::Float64
    n0::Int
    sa_tol::Float64
end

PhyloInference.supports_ad_params(::_LBDPExactPrior) = false
PhyloInference.supports_tree_hmc(::_LBDPExactPrior) = false

"""
    LBDPExactPrior(λ, μ, ψ, χ, origin; tf, n0::Int = 1, sa_tol::Float64 = 1e-10)

Exact analytical linear birth-death-sampling Marginal Genealogy Process (MGP)
tree prior wrapping `Phylodynamics.lbdp_exact_loglik`.

- `origin`: age of epidemic start `t0 = tf - origin` before fixed surveillance end `tf`.
  Must satisfy `origin > (tf - max_tip_date) + root_height(tree)` (enforced via `-Inf`).
- `n0`: **explicit** integer initial infected count at `t0` (never silently profiled to MLE).
- `tf`: fixed surveillance horizon (`tf >= max_tip_date`).
"""
function PhyloInference.LBDPExactPrior(
    lambda::Real,
    mu::Real,
    psi::Real,
    chi::Real,
    origin::Real;
    tf::Real,
    n0::Int = 1,
    sa_tol::Float64 = 1e-10
)
    n0 >= 1 || throw(ArgumentError("LBDPExactPrior requires explicit integer n0 >= 1, got $n0"))
    return _LBDPExactPrior(
        Float64(lambda), Float64(mu), Float64(psi), Float64(chi),
        Float64(origin), Float64(tf), n0, Float64(sa_tol)
    )
end

function PhyloInference.tree_logpdf(p::_LBDPExactPrior, tree::PhyloInference.TimeTree)::Float64
    (p.lambda > 0.0 && p.mu >= 0.0 && p.psi >= 0.0 && p.chi >= 0.0 && (p.psi + p.chi) > 0.0) || return -Inf
    mgp = _timetree_to_mgp(tree, p.origin, p.tf, nothing, p.sa_tol)
    mgp === nothing && return -Inf
    return Phylodynamics.lbdp_exact_loglik(mgp; λ = p.lambda, μ = p.mu, ψ = p.psi, χ = p.chi, n0 = p.n0)
end

# --- 7b. SCMGPSurrogatePrior ---

struct _SCDemoCacheEntry
    ok::Bool
    Lambda_samp::Float64
    ws::Phylodynamics.SCSurrogateWorkspace
end

struct _SCMGPSurrogatePrior{SK, RP, CD} <: PhyloInference.AbstractTreePrior
    model::Phylodynamics.StochasticPhyloModel
    u0_f::Vector{Float64}
    pv_f::Vector{Float64}
    origin::Float64
    tf::Float64
    tip_demes::Union{Nothing, Vector{Int}}
    include_sampling::Bool
    n_grid::Int
    finite_sample_F::Bool
    min_y::Float64
    skyline::SK
    rho_pulses::RP
    case_data::CD
    sa_tol::Float64
    demo_lock::ReentrantLock
    demo_cache::Base.RefValue{Union{Nothing, _SCDemoCacheEntry}}
end

PhyloInference.supports_ad_params(::_SCMGPSurrogatePrior) = false
PhyloInference.supports_tree_hmc(::_SCMGPSurrogatePrior) = false

"""
    SCMGPSurrogatePrior(model::StochasticPhyloModel, u0, params, origin;
                        tf, tip_demes = nothing, include_sampling = true,
                        n_grid = 129, finite_sample_F = true, min_y = 1e-6,
                        skyline = nothing, rho_pulses = nothing,
                        case_data = nothing, sa_tol = 1e-10)

Deterministic Volz structured-coalescent MGP surrogate tree prior backed by
`Phylodynamics.sc_prepare_demography!` and `sc_mgp_surrogate_tree_pass`
(including deterministic `rho_pulses` and `case_data` observation terms).

Caches the solved forward epidemic ODE per `(u0, params, origin, tf)` instance so
tree-only MCMC moves skip ODE re-integration completely.
"""
function PhyloInference.SCMGPSurrogatePrior(
    model::Phylodynamics.StochasticPhyloModel,
    u0,
    params,
    origin::Real;
    tf::Real,
    tip_demes::Union{Nothing, AbstractVector{Int}} = nothing,
    include_sampling::Bool = true,
    n_grid::Int = 129,
    finite_sample_F::Bool = true,
    min_y::Float64 = 1e-6,
    skyline::Union{Nothing, Phylodynamics.SkylineSchedule} = nothing,
    rho_pulses::Union{Nothing, Vector{Phylodynamics.RhoSamplePulse}} = nothing,
    case_data::Union{Nothing, Phylodynamics.CaseCountData} = nothing,
    sa_tol::Float64 = 1e-10
)
    u0_f = u0 isa Vector{Float64} ? copy(u0) : (u0 isa AbstractVector ? Float64.(u0) : Phylodynamics.pack_state(model, u0))
    pv_f = params isa Vector{Float64} ? copy(params) : (params isa AbstractVector ? Float64.(params) : Phylodynamics.pack_params(model, params))
    td = tip_demes === nothing ? nothing : (all(==(0), tip_demes) ? nothing : Int.(collect(tip_demes)))
    return _SCMGPSurrogatePrior(
        model, u0_f, pv_f, Float64(origin), Float64(tf), td,
        include_sampling, n_grid, finite_sample_F, min_y, skyline, rho_pulses, case_data, Float64(sa_tol),
        ReentrantLock(), Ref{Union{Nothing, _SCDemoCacheEntry}}(nothing)
    )
end

function _check_mgp_aux_bounds(t0::Float64, tf::Float64, rho_pulses, case_data)::Bool
    if case_data !== nothing
        (case_data.t_edges[1] >= t0 - 1e-9 && case_data.t_edges[end] <= tf + 1e-9) || return false
    end
    if rho_pulses !== nothing && !isempty(rho_pulses)
        for rp in rho_pulses
            (t0 - 1e-9 <= rp.time <= tf + 1e-9) || return false
        end
    end
    return true
end

function _sc_mgp_eval_with_mgp(p::_SCMGPSurrogatePrior, mgp::Phylodynamics.MGPTree)::Float64
    t0 = p.tf - p.origin
    _check_mgp_aux_bounds(t0, p.tf, p.rho_pulses, p.case_data) || return -Inf
    return lock(p.demo_lock) do
        entry = p.demo_cache[]
        if entry === nothing || entry.ws.max_slots < mgp.max_slots
            cap = max(mgp.max_slots, mgp.n_terminal + mgp.n_roots + 2)
            ws = Phylodynamics.SCSurrogateWorkspace(p.model, cap; n_grid = p.n_grid)
            ok, Λ_samp = Phylodynamics.sc_prepare_demography!(
                ws, p.model, p.u0_f, p.pv_f, t0, p.tf; skyline = p.skyline
            )
            entry = _SCDemoCacheEntry(ok, Λ_samp, ws)
            p.demo_cache[] = entry
        end
        entry.ok || return -Inf
        return Phylodynamics.sc_mgp_surrogate_tree_pass(
            entry.ws, p.model, mgp, p.pv_f, entry.Lambda_samp;
            include_sampling = p.include_sampling,
            finite_sample_F = p.finite_sample_F,
            min_y = p.min_y,
            skyline = p.skyline,
            rho_pulses = p.rho_pulses,
            case_data = p.case_data
        )
    end
end

function PhyloInference.tree_logpdf(p::_SCMGPSurrogatePrior, tree::PhyloInference.TimeTree)::Float64
    mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return -Inf
    return _sc_mgp_eval_with_mgp(p, mgp)
end

# --- 7c. MGPPrior (Dual-Fidelity: Deterministic Surrogate + Seeded Exact PF) ---

mutable struct _MGPPFEvalCache
    ws::Union{Nothing, Phylodynamics.RBParticleFilterWorkspace}
    ws_mid::Union{Nothing, Phylodynamics.RBParticleFilterWorkspace}
    curr_ckpt::Union{Nothing, Phylodynamics.PFPrefixCheckpoint}
    prop_ckpt::Union{Nothing, Phylodynamics.PFPrefixCheckpoint}
    curr_crn::Union{Nothing, Phylodynamics.ExactJumpCRNNoise}
    prop_crn::Union{Nothing, Phylodynamics.ExactJumpCRNNoise}
    prefix_reused_events::Int
    prefix_total_events::Int
end

struct _MGPPrior{SK, RP, CD} <: PhyloInference.AbstractDualFidelityTreePrior
    model::Phylodynamics.StochasticPhyloModel
    u0_f::Vector{Float64}
    pv_f::Vector{Float64}
    origin::Float64
    tf::Float64
    tip_demes::Union{Nothing, Vector{Int}}
    surrogate_mode::Symbol
    surrogate::_SCMGPSurrogatePrior{SK, RP, CD}
    exact_oracle::Union{Nothing, Symbol}
    n0_exact::Int
    Np::Int
    pf_mode::Symbol
    lineage_mode::Symbol
    rare_deme_threshold::Int
    discrete_guide_strength::Float64
    guide_mode::Symbol
    mid_fidelity::Symbol
    mid_Np::Int
    warn_bk::Bool
    use_prefix_checkpoint::Bool
    hybrid_threshold::Float64
    twist_strength::Float64
    resample_threshold::Float64
    dt_max::Float64
    n_cle_substeps::Int
    skyline::SK
    rho_pulses::RP
    case_data::CD
    sa_tol::Float64
end

PhyloInference.supports_ad_params(::_MGPPrior) = false
PhyloInference.supports_tree_hmc(::_MGPPrior) = false
PhyloInference.is_pseudo_marginal(p::_MGPPrior) = (p.exact_oracle === nothing)
PhyloInference.supports_free_fixed_height_topology(p::_MGPPrior) =
    (p.model.n_demes == 1) && (p.tip_demes === nothing)
PhyloInference.supports_crn_param_block(p::_MGPPrior) =
    (p.exact_oracle === nothing) && (p.pf_mode === :exact_jump)
PhyloInference.has_mid_fidelity(p::_MGPPrior) = (p.mid_fidelity !== :none)

"""
    MGPPrior(model::StochasticPhyloModel, u0, params, origin;
             tf, tip_demes = nothing, Np = 256, mode = :exact_jump,
             lineage_mode = (mode === :exact_jump ? :discrete : (mode === :hybrid ? :adaptive : :marginal)),
             rare_deme_threshold = 4, discrete_guide_strength = 1.0,
             guide_mode = :backward,
             mid_fidelity = :none, mid_Np = 64,
             warn_bk = true, use_prefix_checkpoint = true, hybrid_threshold = 25.0,
             surrogate = :sc, exact_oracle = nothing, n0 = 1,
             include_sampling = true, n_grid = 129, finite_sample_F = true,
             min_y = 1e-6, skyline = nothing, rho_pulses = nothing,
             case_data = nothing, twist_strength = 0.0,
             resample_threshold = 0.5, dt_max = 0.1, n_cle_substeps = 0,
             sa_tol = 1e-10)

Dual-fidelity stochastic Marginal Genealogy Process (MGP) tree prior for joint
Bayesian phylogenetic reconstruction (`sample_mcmc` / `sample_mgp_mcmc`).

- Stage 1 (`tree_logpdf`): evaluates the fast deterministic surrogate
  (`surrogate = :sc` uses `SCMGPSurrogatePrior`; `surrogate = :flat` uses a
  constant `0.0` fallback with full support on `origin > root_height`).
- Optional Mid-Fidelity Stage (`mid_fidelity = :hybrid_adaptive`, `mid_Np = 64`):
  enables 3-level nested delayed acceptance (`SC surrogate → Hybrid CLE/Adaptive PF → Exact-Jump PF`)
  with Gibbs-refreshed mid-stage noise for exact large-N MCMC acceleration.
- Stage 2 (`exact_tree_logpdf!`): evaluates a deterministic seeded particle filter
  (`Phylodynamics.pf_loglik_prefix!` / `pf_loglik_seeded!` with `mode = :exact_jump`
  by default), or when `exact_oracle = :lbdp`, evaluates `lbdp_exact_loglik`
  (requiring `n0::Int`) for noise-free exactness validation.
- Multi-deme lineage tracking (`model.n_demes > 1`):
  - `lineage_mode = :discrete` (default for `mode = :exact_jump`): strictly unbiased
    King–Lin–Ionides discrete-lineage tracking with survival-guided Doob hazard twisting
    (`discrete_guide_strength = 1.0`).
  - `lineage_mode = :adaptive` (default for `mode = :hybrid`, also supported in `:exact_jump`):
    selective rare-deme mode combining exact discrete tracking whenever any infected deme
    `n_k ≤ rare_deme_threshold` (eliminating Boyen–Koller bias) with low-variance
    Rao–Blackwellized marginal tracking when all compartments are well populated.
  - `lineage_mode = :marginal`: pure Rao–Blackwellized marginal tracking (`warn_bk = true`
    warns automatically if particles enter the `n_k ≤ 1, ℓ ≥ 2` Boyen–Koller danger zone).
- Multi-deme prefix checkpointing: `guide_mode = :backward` (default) uses the full
  reverse-time Markov lineage guide for lowest particle variance on joint parameter+tree
  moves; pass `guide_mode = :causal` (1-step prefix-causal lookahead) to unlock bit-identical
  symmetric prefix reuse on shallow multi-deme tree moves when epidemiological parameters are
  fixed or updated infrequently.
"""
function PhyloInference.MGPPrior(
    model::Phylodynamics.StochasticPhyloModel,
    u0,
    params,
    origin::Real;
    tf::Real,
    tip_demes::Union{Nothing, AbstractVector{Int}} = nothing,
    Np::Int = 256,
    mode::Symbol = :exact_jump,
    lineage_mode::Symbol = (mode === :exact_jump ? :discrete : (mode === :hybrid ? :adaptive : :marginal)),
    rare_deme_threshold::Int = 4,
    discrete_guide_strength::Float64 = 1.0,
    use_prefix_checkpoint::Bool = true,
    guide_mode::Symbol = :backward,
    mid_fidelity::Symbol = :none,
    mid_Np::Int = 64,
    warn_bk::Bool = true,
    hybrid_threshold::Float64 = 25.0,
    surrogate::Symbol = :sc,
    exact_oracle::Union{Nothing, Symbol} = nothing,
    n0::Int = 1,
    include_sampling::Bool = true,
    n_grid::Int = 129,
    finite_sample_F::Bool = true,
    min_y::Float64 = 1e-6,
    skyline::Union{Nothing, Phylodynamics.SkylineSchedule} = nothing,
    rho_pulses::Union{Nothing, Vector{Phylodynamics.RhoSamplePulse}} = nothing,
    case_data::Union{Nothing, Phylodynamics.CaseCountData} = nothing,
    twist_strength::Float64 = 0.0,
    resample_threshold::Float64 = 0.5,
    dt_max::Float64 = 0.1,
    n_cle_substeps::Int = 0,
    sa_tol::Float64 = 1e-10
)
    surrogate in (:sc, :flat) || throw(ArgumentError("MGPPrior surrogate must be :sc or :flat, got :$surrogate"))
    lineage_mode in (:marginal, :discrete, :adaptive) ||
        throw(ArgumentError("MGPPrior lineage_mode must be :marginal, :discrete, or :adaptive, got :$lineage_mode"))
    guide_mode in (:backward, :causal) ||
        throw(ArgumentError("MGPPrior guide_mode must be :backward or :causal, got :$guide_mode"))
    mid_fidelity in (:none, :hybrid_adaptive) ||
        throw(ArgumentError("MGPPrior mid_fidelity must be :none or :hybrid_adaptive, got :$mid_fidelity"))
    mid_Np >= 8 || throw(ArgumentError("MGPPrior mid_Np must be >= 8, got $mid_Np"))
    if lineage_mode === :discrete && mode !== :exact_jump && exact_oracle === nothing
        throw(ArgumentError("MGPPrior lineage_mode = :discrete requires mode = :exact_jump (got :$mode)"))
    end
    if lineage_mode === :adaptive && mode === :cle && exact_oracle === nothing
        throw(ArgumentError("MGPPrior lineage_mode = :adaptive requires mode = :exact_jump or :hybrid (got :$mode)"))
    end
    (exact_oracle === nothing || exact_oracle === :lbdp) ||
        throw(ArgumentError("MGPPrior exact_oracle must be nothing or :lbdp, got :$exact_oracle"))
    sc_prior = PhyloInference.SCMGPSurrogatePrior(
        model, u0, params, origin;
        tf = tf, tip_demes = tip_demes, include_sampling = include_sampling,
        n_grid = n_grid, finite_sample_F = finite_sample_F, min_y = min_y,
        skyline = skyline, rho_pulses = rho_pulses, case_data = case_data, sa_tol = sa_tol
    )
    return _MGPPrior(
        model, sc_prior.u0_f, sc_prior.pv_f, sc_prior.origin, sc_prior.tf,
        sc_prior.tip_demes, surrogate, sc_prior, exact_oracle, n0,
        Np, mode, lineage_mode, rare_deme_threshold, Float64(discrete_guide_strength),
        guide_mode, mid_fidelity, mid_Np, warn_bk, use_prefix_checkpoint, Float64(hybrid_threshold),
        Float64(twist_strength), Float64(resample_threshold),
        Float64(dt_max), n_cle_substeps, skyline, rho_pulses, case_data, Float64(sa_tol)
    )
end

function PhyloInference.tree_logpdf(p::_MGPPrior, tree::PhyloInference.TimeTree)::Float64
    t0 = p.tf - p.origin
    _check_mgp_aux_bounds(t0, p.tf, p.rho_pulses, p.case_data) || return -Inf
    mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return -Inf
    if p.surrogate_mode === :flat
        return 0.0
    end
    return _sc_mgp_eval_with_mgp(p.surrogate, mgp)
end

function PhyloInference.make_exact_eval_cache(p::_MGPPrior, tree::PhyloInference.TimeTree)
    return _MGPPFEvalCache(nothing, nothing, nothing, nothing, nothing, nothing, 0, 0)
end

function PhyloInference.accept_exact_proposal!(eval_cache::_MGPPFEvalCache)
    if eval_cache.prop_ckpt !== nothing
        eval_cache.curr_ckpt = eval_cache.prop_ckpt
        eval_cache.prop_ckpt = nothing
    end
    if eval_cache.prop_crn !== nothing
        eval_cache.curr_crn = eval_cache.prop_crn
        eval_cache.prop_crn = nothing
    end
    return nothing
end

function PhyloInference.reject_exact_proposal!(eval_cache::_MGPPFEvalCache)
    eval_cache.prop_ckpt = nothing
    eval_cache.prop_crn = nothing
    return nothing
end

function PhyloInference.mid_tree_logpdf!(
    p::_MGPPrior,
    tree::PhyloInference.TimeTree,
    eval_cache::_MGPPFEvalCache,
    seed::UInt64
)::Float64
    t0 = p.tf - p.origin
    _check_mgp_aux_bounds(t0, p.tf, p.rho_pulses, p.case_data) || return -Inf
    mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return -Inf
    ll, ws_out = Phylodynamics.pf_loglik_seeded!(
        eval_cache.ws_mid, p.model, mgp, p.u0_f, p.pv_f, seed;
        Np = p.mid_Np,
        mode = :hybrid,
        lineage_mode = :adaptive,
        rare_deme_threshold = p.rare_deme_threshold,
        discrete_guide_strength = p.discrete_guide_strength,
        warn_bk = false,
        hybrid_threshold = p.hybrid_threshold,
        twist_strength = p.twist_strength,
        resample_threshold = p.resample_threshold,
        dt_max = p.dt_max,
        n_cle_substeps = p.n_cle_substeps,
        skyline = p.skyline,
        rho_pulses = p.rho_pulses,
        case_data = p.case_data,
        parallel = false
    )
    eval_cache.ws_mid = ws_out
    return ll
end

function PhyloInference.exact_tree_logpdf_crn!(
    p::_MGPPrior,
    tree::PhyloInference.TimeTree,
    eval_cache::_MGPPFEvalCache,
    crn_rho::Float64,
    refresh::Bool,
    seed::UInt64,
    rng::Random.AbstractRNG
)::Float64
    t0 = p.tf - p.origin
    _check_mgp_aux_bounds(t0, p.tf, p.rho_pulses, p.case_data) || return -Inf
    mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return -Inf
    extra_times = Phylodynamics._collect_extra_epoch_times(p.skyline, p.rho_pulses, p.case_data)
    tree_eff = isempty(extra_times) ? mgp : Phylodynamics.inject_epoch_events(mgp, extra_times)
    n_ev = length(tree_eff.events)
    n_rxns = length(p.model.reactions)
    crn = if !refresh && eval_cache.curr_crn !== nothing &&
             eval_cache.curr_crn.Np == p.Np &&
             eval_cache.curr_crn.n_events == n_ev &&
             eval_cache.curr_crn.n_rxns == n_rxns
        Phylodynamics.propose_correlated_ssa_noise(eval_cache.curr_crn, crn_rho, rng)
    else
        Phylodynamics.ExactJumpCRNNoise(p.Np, n_ev, n_rxns; rng = rng)
    end
    eval_cache.prop_crn = crn
    ll, ws_out = Phylodynamics.pf_loglik_seeded!(
        eval_cache.ws, p.model, mgp, p.u0_f, p.pv_f, seed;
        Np = p.Np,
        mode = p.pf_mode,
        lineage_mode = p.lineage_mode,
        guide_mode = p.guide_mode,
        rare_deme_threshold = p.rare_deme_threshold,
        discrete_guide_strength = p.discrete_guide_strength,
        warn_bk = p.warn_bk,
        hybrid_threshold = p.hybrid_threshold,
        twist_strength = p.twist_strength,
        resample_threshold = p.resample_threshold,
        dt_max = p.dt_max,
        n_cle_substeps = p.n_cle_substeps,
        skyline = p.skyline,
        rho_pulses = p.rho_pulses,
        case_data = p.case_data,
        ssa_crn = crn,
        sort_resample = true,
        parallel = false
    )
    eval_cache.ws = ws_out
    return ll
end

function PhyloInference.exact_tree_logpdf!(
    p::_MGPPrior,
    tree::PhyloInference.TimeTree,
    eval_cache::_MGPPFEvalCache,
    seed::UInt64
)::Float64
    t0 = p.tf - p.origin
    _check_mgp_aux_bounds(t0, p.tf, p.rho_pulses, p.case_data) || return -Inf
    mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return -Inf
    if p.exact_oracle === :lbdp
        pnames = p.model.param_names
        λ_idx = findfirst(s -> s === :λ || s === :lambda || s === :β || s === :beta, pnames)
        μ_idx = findfirst(s -> s === :μ || s === :mu || s === :γ || s === :gamma, pnames)
        ψ_idx = findfirst(s -> s === :ψ || s === :psi, pnames)
        χ_idx = findfirst(s -> s === :χ || s === :chi, pnames)
        λ_v = λ_idx === nothing ? 0.0 : p.pv_f[λ_idx]
        μ_v = μ_idx === nothing ? 0.0 : p.pv_f[μ_idx]
        ψ_v = ψ_idx === nothing ? 0.0 : p.pv_f[ψ_idx]
        χ_v = χ_idx === nothing ? 0.0 : p.pv_f[χ_idx]
        return Phylodynamics.lbdp_exact_loglik(mgp; λ = λ_v, μ = μ_v, ψ = ψ_v, χ = χ_v, n0 = p.n0_exact)
    end
    if p.use_prefix_checkpoint
        ll, ws_out, new_ckpt, k_reused = Phylodynamics.pf_loglik_prefix!(
            eval_cache.ws, eval_cache.curr_ckpt, p.model, mgp, p.u0_f, p.pv_f, seed;
            Np = p.Np,
            mode = p.pf_mode,
            lineage_mode = p.lineage_mode,
            guide_mode = p.guide_mode,
            rare_deme_threshold = p.rare_deme_threshold,
            discrete_guide_strength = p.discrete_guide_strength,
            warn_bk = p.warn_bk,
            hybrid_threshold = p.hybrid_threshold,
            twist_strength = p.twist_strength,
            resample_threshold = p.resample_threshold,
            dt_max = p.dt_max,
            n_cle_substeps = p.n_cle_substeps,
            skyline = p.skyline,
            rho_pulses = p.rho_pulses,
            case_data = p.case_data,
            parallel = false
        )
        eval_cache.ws = ws_out
        eval_cache.prop_ckpt = new_ckpt
        eval_cache.prefix_reused_events += k_reused
        eval_cache.prefix_total_events += length(new_ckpt.event_keys)
        return ll
    end
    ll, ws_out = Phylodynamics.pf_loglik_seeded!(
        eval_cache.ws, p.model, mgp, p.u0_f, p.pv_f, seed;
        Np = p.Np,
        mode = p.pf_mode,
        lineage_mode = p.lineage_mode,
        guide_mode = p.guide_mode,
        rare_deme_threshold = p.rare_deme_threshold,
        discrete_guide_strength = p.discrete_guide_strength,
        warn_bk = p.warn_bk,
        hybrid_threshold = p.hybrid_threshold,
        twist_strength = p.twist_strength,
        resample_threshold = p.resample_threshold,
        dt_max = p.dt_max,
        n_cle_substeps = p.n_cle_substeps,
        skyline = p.skyline,
        rho_pulses = p.rho_pulses,
        case_data = p.case_data,
        parallel = false
    )
    eval_cache.ws = ws_out
    return ll
end

function PhyloInference.verify_exact_determinism(
    p::_MGPPrior,
    tree::PhyloInference.TimeTree,
    eval_cache::_MGPPFEvalCache,
    seed::UInt64
)::Float64
    if eval_cache.curr_crn !== nothing && p.exact_oracle === nothing
        mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
        mgp === nothing && return -Inf
        ll, ws_out = Phylodynamics.pf_loglik_seeded!(
            eval_cache.ws, p.model, mgp, p.u0_f, p.pv_f, seed;
            Np = p.Np,
            mode = p.pf_mode,
            lineage_mode = p.lineage_mode,
            guide_mode = p.guide_mode,
            rare_deme_threshold = p.rare_deme_threshold,
            discrete_guide_strength = p.discrete_guide_strength,
            warn_bk = p.warn_bk,
            hybrid_threshold = p.hybrid_threshold,
            twist_strength = p.twist_strength,
            resample_threshold = p.resample_threshold,
            dt_max = p.dt_max,
            n_cle_substeps = p.n_cle_substeps,
            skyline = p.skyline,
            rho_pulses = p.rho_pulses,
            case_data = p.case_data,
            ssa_crn = eval_cache.curr_crn,
            sort_resample = true,
            parallel = false
        )
        eval_cache.ws = ws_out
        return ll
    end
    if p.use_prefix_checkpoint && p.exact_oracle === nothing && eval_cache.curr_ckpt !== nothing
        mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
        mgp === nothing && return -Inf
        ll, ws_out, _, _ = Phylodynamics.pf_loglik_prefix!(
            eval_cache.ws, nothing, p.model, mgp, p.u0_f, p.pv_f, seed;
            Np = p.Np,
            mode = p.pf_mode,
            lineage_mode = p.lineage_mode,
            guide_mode = p.guide_mode,
            rare_deme_threshold = p.rare_deme_threshold,
            discrete_guide_strength = p.discrete_guide_strength,
            warn_bk = p.warn_bk,
            hybrid_threshold = p.hybrid_threshold,
            twist_strength = p.twist_strength,
            resample_threshold = p.resample_threshold,
            dt_max = p.dt_max,
            n_cle_substeps = p.n_cle_substeps,
            skyline = p.skyline,
            rho_pulses = p.rho_pulses,
            case_data = p.case_data,
            force_full_replay = true,
            override_event_seeds = eval_cache.curr_ckpt.event_seeds,
            parallel = false
        )
        eval_cache.ws = ws_out
        return ll
    end
    return PhyloInference.exact_tree_logpdf!(p, tree, eval_cache, seed)
end

function PhyloInference.mgp_input_fingerprint(p::_MGPPrior, tree::PhyloInference.TimeTree)::UInt64
    h = hash(p.origin, hash(p.tf, hash(p.u0_f, hash(p.pv_f))))
    mgp = _timetree_to_mgp(tree, p.origin, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return hash(:invalid_mgp, h)
    if PhyloInference.supports_free_fixed_height_topology(p)
        # m=1 untyped MGP depends on the tree solely through event times & types (LTT curve)
        @inbounds for ev in mgp.events
            h = hash(ev.type, hash(ev.tbeg, h))
        end
    else
        @inbounds for ev in mgp.events
            h = hash(ev.type, hash(ev.tbeg, hash(ev.parlin, hash(ev.chillins, hash(ev.deme_hint, h)))))
        end
    end
    return h
end

end # module PhyloInferencePhylodynamicsExt
