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
using ForwardDiff
using Random
using Statistics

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
    deme_strs = demes === nothing ? nothing : String.(collect(demes))
    deme_map = deme_strs === nothing ? nothing : Dict{String, Int}(d => i for (i, d) in enumerate(deme_strs))
    st = Vector{Int}(undef, nt)
    missing_idx = Int[]
    for i in 1:nt
        raw = get(tree.node_metadata[i], "type", nothing)
        if raw === nothing
            push!(missing_idx, i)
            st[i] = default_state
        elseif raw isa Integer
            st[i] = Int(raw)
        else
            meta_str = strip(string(raw))
            if isempty(meta_str)
                push!(missing_idx, i)
                st[i] = default_state
            elseif deme_map !== nothing && haskey(deme_map, meta_str)
                st[i] = deme_map[meta_str]
            else
                parsed = tryparse(Int, meta_str)
                st[i] = parsed !== nothing ? parsed : Phylodynamics.infer_tip_state(tree.tip_labels[i], meta_str)
            end
        end
    end
    # General Phylodynamics.tips2states label-based resolution for tips lacking metadata
    if !isempty(missing_idx) && deme_map !== nothing && !isempty(deme_map)
        try
            ts_res = Phylodynamics.tips2states(String[tree.tip_labels[i] for i in missing_idx])
            for (j, i) in enumerate(missing_idx)
                lbl_d = ts_res.tipstates[j]
                if haskey(deme_map, lbl_d)
                    st[i] = deme_map[lbl_d]
                end
            end
        catch
            # Keep default_state when tip labels do not encode deme names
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

function _to_param_dict(x::AbstractDict)
    T = Float64
    for (_, v) in x
        T = promote_type(T, typeof(v))
    end
    return Dict{String, T}(String(k) => T(v) for (k, v) in x)
end

function _to_param_dict(x::NamedTuple)
    T = Float64
    for (_, v) in pairs(x)
        T = promote_type(T, typeof(v))
    end
    return Dict{String, T}(String(k) => T(v) for (k, v) in pairs(x))
end

struct _PhyloDynStructuredCoalescentPrior{T<:Real, DM} <: PhyloInference.AbstractStructuredCoalescentPrior
    demographic_process::DM
    theta::Dict{String, T}
    x0::Union{Nothing, Dict{String, T}}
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

PhyloInference.supports_ad_params(p::_PhyloDynStructuredCoalescentPrior) = p.differentiable_ode

"""
    StructuredCoalescentPrior(demographic_process, theta;
                              x0 = nothing, demes = ["Y1", "Y2"],
                              tip_states = nothing, sample_states = nothing,
                              t0 = 0.0, res = 400, likelihood = :PL2,
                              timeOfOriginBoundaryCondition = false,
                              differentiable_ode = true, min_substeps = 4)

First-class `ForwardDiff`-differentiable `AbstractStructuredCoalescentPrior` wrapping a
`Phylodynamics` `build_demographic_process` callable (from `Catalyst.jl`,
`ModelingToolkit.jl`, or `ModelFGY`). Accepts either `Dict` (string or `Symbol` keys)
or `NamedTuple` for `theta` and `x0`, preserves `ForwardDiff.Dual` numbers end-to-end
for HMC/NUTS parameter inference, and caches `Float64` ODE trajectories per `max_tip_date`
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
    th_raw = _to_param_dict(theta)
    x0_raw = x0 === nothing ? nothing : _to_param_dict(x0)
    T = promote_type(Float64, valtype(th_raw), x0_raw === nothing ? Float64 : valtype(x0_raw))
    th = T === valtype(th_raw) ? th_raw : Dict{String, T}(k => T(v) for (k, v) in th_raw)
    x0_d = x0_raw === nothing ? nothing : (T === valtype(x0_raw) ? x0_raw : Dict{String, T}(k => T(v) for (k, v) in x0_raw))
    ts = tip_states === nothing ? nothing : Int.(tip_states)
    ss = sample_states === nothing ? nothing : Float64.(sample_states)
    return _PhyloDynStructuredCoalescentPrior{T, typeof(demographic_process)}(
        demographic_process, th, x0_d, String.(collect(demes)), ts, ss,
        Float64(t0), res, likelihood, timeOfOriginBoundaryCondition,
        differentiable_ode, min_substeps,
        ReentrantLock(), Ref{Union{Nothing, Tuple{Float64, PhyloInference.DemographicTrajectory{Float64}}}}(nothing)
    )
end

function _phylodyn_cached_traj(
    p::_PhyloDynStructuredCoalescentPrior{Float64},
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

function _phylodyn_cached_traj(
    p::_PhyloDynStructuredCoalescentPrior{T},
    t_end::Float64
) where {T<:Real}
    tfgy = p.demographic_process(p.theta, p.x0, p.t0, t_end; res = p.res)
    return PhyloInference.to_demographic_trajectory(tfgy)
end

function PhyloInference.tree_logpdf(p::_PhyloDynStructuredCoalescentPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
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
        return isfinite(ForwardDiff.value(ll)) ? ll : T(-Inf)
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
    return isfinite(ForwardDiff.value(ll)) ? T(ll) : T(-Inf)
end

PhyloInference.supports_tree_hmc(p::_PhyloDynStructuredCoalescentPrior) = p.differentiable_ode

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_PhyloDynStructuredCoalescentPrior,
    tree::PhyloInference.TimeTree
)::Float64
    p.differentiable_ode ||
        throw(ArgumentError("tree_logpdf_and_height_gradient! requires differentiable_ode = true so value and gradient use the same structured-coalescent backend"))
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

const _GLCT_CACHE_LOCK = ReentrantLock()
const _GLCT_CACHE = Dict{UInt64, Tuple{Phylodynamics.TFGY{Float64}, PhyloInference.DemographicTrajectory{Float64}}}()
const _GLCT_CACHE_MAX = 64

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
    mu_nat::T
    Lambda_dem::T
    seasonal_amp::T
    seasonal_omega::Float64
    finite_sample_F::Bool
end

PhyloInference.supports_ad_params(::_GLCTCoalescentPrior) = true

"""
    GLCTCoalescentPrior(spec::PhaseTypeSpec, beta0::Real, N_pop::Real;
                        I0 = 1.0, u0_S = nothing, u0_Y = nothing, u0_R = 0.0,
                        t0 = 0.0, seed = :stable, sis = false, res = 400,
                        likelihood = :SC, min_substeps = 4,
                        time_of_origin_boundary_condition = false,
                        sample_states = nothing, mu_nat = 0.0, Lambda_dem = 0.0,
                        seasonal_amp = 0.0, seasonal_omega = 2π / 365.0,
                        finite_sample_F = true)

`ForwardDiff`-differentiable non-exponential infectious period structured coalescent
tree prior backed by `Phylodynamics.solve_glct_tfgy`. Supports both parameter AD
and analytical/AD internal-node height gradients inside `@phylomodel` / `NUTSOperator`.

Matches `Phylodynamics.glct_sc_loglik`:
- When `seed === :stable`, solves `r = exact_growth_rate(spec, beta0; mu = mu_nat, S0_frac = ...)`
  before computing `stable_stage_distribution(spec, r; mu = mu_nat)`.
- When `sample_states === nothing`, constructs prevalence-weighted unobserved-stage
  tip state probabilities proportional to `Y(t_tip) / sum(Y(t_tip))`.
- Caches `Float64` ODE trajectories across tree/sequence-only MCMC moves.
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
    likelihood::Symbol = :SC,
    min_substeps::Int = 4,
    time_of_origin_boundary_condition::Bool = false,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    mu_nat::Real = 0.0,
    Lambda_dem::Real = 0.0,
    seasonal_amp::Real = 0.0,
    seasonal_omega::Real = 2π / 365.0,
    finite_sample_F::Bool = true
) where {TS<:Real}
    seed in (:stable, :entry) || throw(ArgumentError("seed must be :stable or :entry (got :$seed)"))
    T = promote_type(
        Float64, TS, typeof(beta0), typeof(N_pop), typeof(I0), typeof(u0_R),
        typeof(mu_nat), typeof(Lambda_dem), typeof(seasonal_amp),
        u0_S === nothing ? Float64 : typeof(u0_S),
        u0_Y === nothing ? Float64 : eltype(u0_Y)
    )
    return _GLCTCoalescentPrior{T, TS}(
        spec, T(beta0), T(N_pop), T(I0),
        u0_S === nothing ? nothing : T(u0_S),
        u0_Y === nothing ? nothing : Vector{T}(u0_Y),
        T(u0_R), Float64(t0), seed, sis, res, likelihood,
        min_substeps, time_of_origin_boundary_condition,
        sample_states === nothing ? nothing : Float64.(sample_states),
        T(mu_nat), T(Lambda_dem), T(seasonal_amp), Float64(seasonal_omega),
        finite_sample_F
    )
end

function _glct_cache_key(p::_GLCTCoalescentPrior{Float64, Float64}, t_start::Float64, t_end::Float64)::UInt64
    h = hash(p.spec.alpha)
    h = hash(p.spec.A, h)
    h = hash(p.spec.beta_rel, h)
    h = hash((p.beta0, p.N_pop, p.I0, p.u0_S, p.u0_Y, p.u0_R, t_start, t_end, p.seed, p.sis, p.res,
              p.mu_nat, p.Lambda_dem, p.seasonal_amp, p.seasonal_omega), h)
    return h
end

function _glct_tfgy_and_trajectory(p::_GLCTCoalescentPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    t_end = tree.max_tip_date
    t_start = p.t0 < t_end ? p.t0 : (t_end - max(PhyloInference.root_height(tree) * 1.25, 1.0))
    if T === Float64 && p.spec isa Phylodynamics.PhaseTypeSpec{Float64}
        key = _glct_cache_key(p, t_start, t_end)
        cached = lock(_GLCT_CACHE_LOCK) do
            get(_GLCT_CACHE, key, nothing)
        end
        cached !== nothing && return cached
    end
    u0_Y = if p.u0_Y !== nothing
        p.u0_Y
    elseif p.seed === :entry
        p.I0 .* T.(p.spec.alpha)
    else
        S0_frac_est = p.u0_S === nothing ? (p.N_pop - p.I0 - p.u0_R) / p.N_pop : p.u0_S / p.N_pop
        r_est = Phylodynamics.exact_growth_rate(p.spec, p.beta0; mu = p.mu_nat, S0_frac = S0_frac_est)
        v = Phylodynamics.stable_stage_distribution(p.spec, r_est; mu = p.mu_nat)
        p.I0 .* T.(v)
    end
    u0_S = p.u0_S === nothing ? max(T(1e-6), p.N_pop - sum(u0_Y) - p.u0_R) : p.u0_S
    tfgy = Phylodynamics.solve_glct_tfgy(
        p.spec, p.beta0, p.N_pop, u0_S, u0_Y, p.u0_R, (t_start, t_end);
        mu_nat = p.mu_nat, Lambda_dem = p.Lambda_dem,
        seasonal_amp = p.seasonal_amp, seasonal_omega = p.seasonal_omega,
        sis = p.sis, res = p.res
    )
    traj = PhyloInference.to_demographic_trajectory(tfgy)
    if T === Float64 && p.spec isa Phylodynamics.PhaseTypeSpec{Float64}
        key = _glct_cache_key(p, t_start, t_end)
        lock(_GLCT_CACHE_LOCK) do
            length(_GLCT_CACHE) >= _GLCT_CACHE_MAX && empty!(_GLCT_CACHE)
            _GLCT_CACHE[key] = (tfgy, traj)
        end
    end
    return (tfgy, traj)
end

function _glct_sample_states(p::_GLCTCoalescentPrior, tree::PhyloInference.TimeTree, tfgy::Phylodynamics.TFGY)
    if p.sample_states !== nothing
        return p.sample_states
    end
    nt = PhyloInference.ntips(tree)
    tip_times = Vector{Float64}(undef, nt)
    max_td = tree.max_tip_date
    @inbounds for i in 1:nt
        tip_times[i] = max_td - tree.node_heights[i]
    end
    return Phylodynamics._glct_tip_sample_states(tfgy, tip_times)
end

function PhyloInference.tree_logpdf(p::_GLCTCoalescentPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    tfgy, traj = _glct_tfgy_and_trajectory(p, tree)
    S = _glct_sample_states(p, tree, tfgy)
    return PhyloInference.structured_coalescent_logpdf(
        tree.node_heights, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.time_of_origin_boundary_condition,
        finite_sample_F = p.finite_sample_F
    )
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_GLCTCoalescentPrior,
    tree::PhyloInference.TimeTree
)::Float64
    PhyloInference.is_valid_timetree(tree) || return -Inf
    tfgy, traj = _glct_tfgy_and_trajectory(p, tree)
    S = _glct_sample_states(p, tree, tfgy)
    r_idx = PhyloInference.root_node(tree)
    g_root_before = grad_h[r_idx]
    ll = PhyloInference._structured_coalescent_height_grad!(
        grad_h, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.time_of_origin_boundary_condition,
        finite_sample_F = p.finite_sample_F
    )
    # When fallback t_start = t_end - max(1.25 * h_r, 1.0) depends on root height h_r,
    # include the exact chain-rule contribution (-1.25 * ∂ℓ/∂t_start) via central FD on h_r.
    if isfinite(ll) && p.t0 >= tree.max_tip_date && PhyloInference.root_height(tree) > 0.8
        eps_r = 1e-5
        tr_p = copy(tree); tr_p.node_heights[r_idx] += eps_r; PhyloInference.sync_branch_lengths!(tr_p)
        tr_m = copy(tree); tr_m.node_heights[r_idx] -= eps_r; PhyloInference.sync_branch_lengths!(tr_m)
        lp_r = PhyloInference.tree_logpdf(p, tr_p)
        lm_r = PhyloInference.tree_logpdf(p, tr_m)
        if isfinite(lp_r) && isfinite(lm_r)
            grad_h[r_idx] = g_root_before + (lp_r - lm_r) / (2.0 * eps_r)
        end
    end
    return ll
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
    root_prior::Vector{T}
    rho::Union{Nothing, Vector{T}}
    tip_states::Union{Nothing, Vector{Int}}
    oriented::Bool
    condition_survival::Bool
    use_rho_at_tips::Bool
end

PhyloInference.supports_ad_params(::_SAASIPrior) = true
PhyloInference.supports_tree_hmc(::_SAASIPrior) = true
PhyloInference.supports_tree_prior_adjoint(::_SAASIPrior) = true

"""
    SAASIPrior(params::SAASIParams, Q::AbstractMatrix; tip_states = nothing,
               rho = nothing, oriented = false, condition_survival = false,
               use_rho_at_tips = false)
    SAASIPrior(states, Q, lambda, mu, psi; root_prior = nothing, tip_states = nothing,
               rho = nothing, oriented = false, condition_survival = false,
               use_rho_at_tips = false)

`ForwardDiff`-differentiable Multi-Type Birth-Death-Sampling (MTBD / SAASI)
tree prior wrapping `Phylodynamics.saasi_loglik` for joint sequence + sampling-aware
phylogeographic inference inside `@phylomodel` (differentiable w.r.t. `Q`, `lambda`,
`mu`, `psi`, `root_prior`, and `rho`). Set `use_rho_at_tips = true` to match
`MTBDPrior`'s contemporaneous tip-weight convention (`ρ` at `h ≈ 0` tips when `ρ > 0`).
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
    condition_survival::Bool = false,
    use_rho_at_tips::Bool = false
)
    m = length(states)
    T = promote_type(
        Float64, eltype(Q), eltype(lambda), eltype(mu), eltype(psi),
        root_prior === nothing ? Float64 : eltype(root_prior),
        rho === nothing ? Float64 : eltype(rho)
    )
    rp = root_prior === nothing ? fill(T(1.0 / m), m) : Vector{T}(collect(root_prior))
    return _SAASIPrior{T}(
        String.(collect(states)),
        Matrix{T}(Q),
        Vector{T}(lambda),
        Vector{T}(mu),
        Vector{T}(psi),
        rp,
        rho === nothing ? nothing : Vector{T}(collect(rho)),
        tip_states === nothing ? nothing : Int.(collect(tip_states)),
        oriented,
        condition_survival,
        use_rho_at_tips
    )
end

function PhyloInference.SAASIPrior(
    params::Phylodynamics.SAASIParams,
    Q::AbstractMatrix{<:Real};
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    use_rho_at_tips::Bool = false
)
    return PhyloInference.SAASIPrior(
        params.states, Q, params.lambda, params.mu, params.psi;
        root_prior = params.root_prior,
        rho = rho,
        tip_states = tip_states,
        oriented = oriented,
        condition_survival = condition_survival,
        use_rho_at_tips = use_rho_at_tips
    )
end

function PhyloInference.tree_logpdf(p::_SAASIPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    m = length(p.lambda)
    lam_mat = zeros(T, m, m)
    @inbounds for i in 1:m
        lam_mat[i, i] = p.lambda[i]
    end
    return Phylodynamics.mtbd_loglik_arrays(
        tree.parent, tree.children, tree.node_heights, t_states,
        lam_mat, p.Q, p.mu, p.psi;
        rho = p.rho,
        root_prior = p.root_prior,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        use_rho_at_tips = p.use_rho_at_tips
    )
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_SAASIPrior,
    tree::PhyloInference.TimeTree
)::Float64
    PhyloInference.is_valid_timetree(tree) || return -Inf
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    m = length(p.lambda)
    lam_mat = zeros(Float64, m, m)
    @inbounds for i in 1:m
        lam_mat[i, i] = Float64(ForwardDiff.value(p.lambda[i]))
    end
    Qf = Float64[Float64(ForwardDiff.value(x)) for x in p.Q]
    muf = Float64[Float64(ForwardDiff.value(x)) for x in p.mu]
    psif = Float64[Float64(ForwardDiff.value(x)) for x in p.psi]
    rhof = p.rho === nothing ? nothing : Float64[Float64(ForwardDiff.value(x)) for x in p.rho]
    rpf = Float64[Float64(ForwardDiff.value(x)) for x in p.root_prior]
    return Phylodynamics.mtbd_loglik_and_height_grad!(
        grad_h, tree.parent, tree.children, tree.node_heights, t_states,
        lam_mat, Qf, muf, psif;
        rho = rhof,
        root_prior = rpf,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        use_rho_at_tips = p.use_rho_at_tips
    )
end

function PhyloInference.tree_logpdf_and_full_adjoint!(
    grad_h::AbstractVector{Float64},
    p::_SAASIPrior,
    tree::PhyloInference.TimeTree
)
    PhyloInference.is_valid_timetree(tree) || return -Inf, nothing
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    m = length(p.lambda)
    lam_mat = zeros(Float64, m, m)
    @inbounds for i in 1:m
        lam_mat[i, i] = Float64(ForwardDiff.value(p.lambda[i]))
    end
    Qf = Float64[Float64(ForwardDiff.value(x)) for x in p.Q]
    muf = Float64[Float64(ForwardDiff.value(x)) for x in p.mu]
    psif = Float64[Float64(ForwardDiff.value(x)) for x in p.psi]
    rhof = p.rho === nothing ? nothing : Float64[Float64(ForwardDiff.value(x)) for x in p.rho]
    rpf = Float64[Float64(ForwardDiff.value(x)) for x in p.root_prior]
    return Phylodynamics.mtbd_loglik_and_full_grad!(
        grad_h, tree.parent, tree.children, tree.node_heights, t_states,
        lam_mat, Qf, muf, psif;
        rho = rhof,
        root_prior = rpf,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        use_rho_at_tips = p.use_rho_at_tips
    )
end

function PhyloInference.tree_prior_adjoint_surrogate(
    adj::Phylodynamics.MTBDAdjointGrad,
    p::_SAASIPrior{T}
) where {T<:Real}
    m = length(p.lambda)
    gl = adj.grad_lambdas[1]
    gQ = adj.grad_Qs[1]
    gm = adj.grad_mus[1]
    gp = adj.grad_psis[1]
    s = zero(T)
    @inbounds for i in 1:m
        s += gl[i, i] * p.lambda[i] + gm[i] * p.mu[i] + gp[i] * p.psi[i] + adj.grad_root_prior[i] * p.root_prior[i]
        for j in 1:m
            j != i && (s += gQ[i, j] * p.Q[i, j])
        end
    end
    if p.rho !== nothing
        @inbounds for i in 1:m
            s += adj.grad_rho[i] * p.rho[i]
        end
    end
    return s
end

# ------------------------------------------------------------------------------
# 6b. General Cross-Deme AD-Native MTBDPrior with Exact O(N) Height Gradients
# ------------------------------------------------------------------------------

struct _MTBDPrior{T<:Real} <: PhyloInference.AbstractTreePrior
    states::Vector{String}
    lambda::Matrix{T}
    Q::Matrix{T}
    mu::Vector{T}
    psi::Vector{T}
    rho::Vector{T}
    root_prior::Vector{T}
    origin::Union{Nothing, T}
    tip_states::Union{Nothing, Vector{Int}}
    oriented::Bool
    condition_survival::Bool
    condition_crown_survival::Bool
    contemporaneous_tol::Float64
end

PhyloInference.supports_ad_params(::_MTBDPrior) = true
PhyloInference.supports_tree_hmc(::_MTBDPrior) = true
PhyloInference.supports_tree_prior_adjoint(::_MTBDPrior) = true

struct _SkylineMTBDPrior{T<:Real} <: PhyloInference.AbstractTreePrior
    states::Vector{String}
    lambdas::Vector{Matrix{T}}
    Qs::Vector{Matrix{T}}
    mus::Vector{Vector{T}}
    psis::Vector{Vector{T}}
    change_times::Vector{Float64}
    rho::Vector{T}
    root_prior::Vector{T}
    origin::Union{Nothing, T}
    tip_states::Union{Nothing, Vector{Int}}
    oriented::Bool
    condition_survival::Bool
    condition_crown_survival::Bool
    contemporaneous_tol::Float64
    transition_width::Float64
end

PhyloInference.supports_ad_params(::_SkylineMTBDPrior) = true
PhyloInference.supports_tree_hmc(::_SkylineMTBDPrior) = true
PhyloInference.supports_tree_prior_adjoint(::_SkylineMTBDPrior) = true

function _normalize_mtbd_Q(::Type{T}, Q::AbstractMatrix, m::Int)::Matrix{T} where {T<:Real}
    size(Q) == (m, m) || throw(DimensionMismatch("Q must be $m × $m"))
    Qm = Matrix{T}(Q)
    @inbounds for i in 1:m
        rs = zero(T)
        for j in 1:m
            j != i && (rs += Qm[i, j])
        end
        Qm[i, i] = -rs
    end
    return Qm
end

"""
    MTBDPrior(states, lambda, Q, mu, psi; rho = nothing, root_prior = nothing,
              origin = nothing, tip_states = nothing, oriented = false,
              condition_survival = false, contemporaneous_tol = 1e-9)
    MTBDPrior(states, lambdas::AbstractVector{<:AbstractMatrix}, Q, mu, psi;
              change_times, rho = nothing, root_prior = nothing, origin = nothing,
              tip_states = nothing, oriented = false, condition_survival = false,
              contemporaneous_tol = 1e-9)
    MTBDPrior(params::MTBDParams; tip_states = nothing, origin = nothing,
              oriented = false, condition_survival = false, contemporaneous_tol = 1e-9)

`TimeTree`-native, `ForwardDiff`-differentiable Multi-Type Birth-Death-Migration-Sampling
(MTBD / BDMM-Prime) tree prior supporting constant or piecewise-constant (Skyline) epochs
with general within-deme (`lambda[i,i]`) and cross-deme (`lambda[i,j]`) transmission,
per-lineage migration `Q`, natural death `mu`, continuous sampling `psi`, contemporaneous
sampling `rho`, optional `origin` stem, and exact \$O(N)\$ analytical adjoint internal-node
height gradients for `NUTSOperator(include_trees = true)`.

For Skyline models (`lambdas` as a length-`K` vector of `m × m` matrices with `K - 1`
strictly increasing backward `change_times`), `Q`, `mu`, and `psi` may each be supplied
either as a single constant matrix/vector (broadcast across all `K` epochs) or as a
length-`K` vector of per-epoch matrices/vectors.
"""
function PhyloInference.MTBDPrior(
    states::AbstractVector{<:AbstractString},
    lambda::AbstractMatrix{<:Real},
    Q::AbstractMatrix{<:Real},
    mu::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior::Union{Nothing, AbstractVector{<:Real}} = nothing,
    origin::Union{Nothing, Real} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    condition_crown_survival::Bool = false,
    contemporaneous_tol::Float64 = 1e-9
)
    if condition_crown_survival
        condition_survival && throw(ArgumentError("Specify at most one of condition_survival and condition_crown_survival"))
        origin === nothing || throw(ArgumentError("condition_crown_survival requires origin === nothing (crown tree)"))
    end
    m = length(states)
    size(lambda) == (m, m) || throw(DimensionMismatch("lambda must be $m × $m"))
    size(Q) == (m, m) || throw(DimensionMismatch("Q must be $m × $m"))
    T = promote_type(
        Float64, eltype(lambda), eltype(Q), eltype(mu), eltype(psi),
        rho === nothing ? Float64 : eltype(rho),
        root_prior === nothing ? Float64 : eltype(root_prior),
        origin === nothing ? Float64 : typeof(origin)
    )
    Qm = _normalize_mtbd_Q(T, Q, m)
    rhov = rho === nothing ? zeros(T, m) : Vector{T}(collect(rho))
    rpv = root_prior === nothing ? fill(T(1.0 / m), m) : Vector{T}(collect(root_prior))
    return _MTBDPrior{T}(
        String.(collect(states)),
        Matrix{T}(lambda),
        Qm,
        Vector{T}(collect(mu)),
        Vector{T}(collect(psi)),
        rhov,
        rpv,
        origin === nothing ? nothing : T(origin),
        tip_states === nothing ? nothing : Int.(collect(tip_states)),
        oriented,
        condition_survival,
        condition_crown_survival,
        Float64(contemporaneous_tol)
    )
end

function PhyloInference.MTBDPrior(
    states::AbstractVector{<:AbstractString},
    lambdas::AbstractVector{<:AbstractMatrix{<:Real}},
    Q,
    mu,
    psi;
    change_times::AbstractVector{<:Real},
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior::Union{Nothing, AbstractVector{<:Real}} = nothing,
    origin::Union{Nothing, Real} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    condition_crown_survival::Bool = false,
    contemporaneous_tol::Float64 = 1e-9,
    transition_width::Real = 0.0
)
    if condition_crown_survival
        condition_survival && throw(ArgumentError("Specify at most one of condition_survival and condition_crown_survival"))
        origin === nothing || throw(ArgumentError("condition_crown_survival requires origin === nothing (crown tree)"))
    end
    m = length(states)
    K = length(lambdas)
    K >= 1 || throw(ArgumentError("lambdas must contain at least 1 epoch"))
    length(change_times) == K - 1 ||
        throw(DimensionMismatch("Expected $(K - 1) change_times for $K epochs, got $(length(change_times))"))
    Q_list = Q isa AbstractMatrix ? [Q for _ in 1:K] : collect(Q)
    mu_list = mu isa AbstractVector{<:Real} ? [mu for _ in 1:K] : collect(mu)
    psi_list = psi isa AbstractVector{<:Real} ? [psi for _ in 1:K] : collect(psi)
    (length(Q_list) == K && length(mu_list) == K && length(psi_list) == K) ||
        throw(DimensionMismatch("Q, mu, and psi must match epoch count K = $K"))

    T = Float64
    for k in 1:K
        size(lambdas[k]) == (m, m) || throw(DimensionMismatch("lambdas[$k] must be $m × $m"))
        length(mu_list[k]) == m && length(psi_list[k]) == m ||
            throw(DimensionMismatch("mu[$k] and psi[$k] must have length $m"))
        T = promote_type(T, eltype(lambdas[k]), eltype(Q_list[k]), eltype(mu_list[k]), eltype(psi_list[k]))
    end
    rho !== nothing && (T = promote_type(T, eltype(rho)))
    root_prior !== nothing && (T = promote_type(T, eltype(root_prior)))
    origin !== nothing && (T = promote_type(T, typeof(origin)))

    lamT = Matrix{T}[Matrix{T}(lambdas[k]) for k in 1:K]
    QT = Matrix{T}[_normalize_mtbd_Q(T, Q_list[k], m) for k in 1:K]
    muT = Vector{T}[Vector{T}(collect(mu_list[k])) for k in 1:K]
    psiT = Vector{T}[Vector{T}(collect(psi_list[k])) for k in 1:K]
    ct_f = Float64[Float64(ForwardDiff.value(c)) for c in change_times]
    rhov = rho === nothing ? zeros(T, m) : Vector{T}(collect(rho))
    rpv = root_prior === nothing ? fill(T(1.0 / m), m) : Vector{T}(collect(root_prior))
    tw_f = Float64(ForwardDiff.value(transition_width))
    (isfinite(tw_f) && tw_f >= 0.0) || throw(ArgumentError("transition_width must be finite and >= 0 (got $transition_width)"))
    return _SkylineMTBDPrior{T}(
        String.(collect(states)),
        lamT, QT, muT, psiT, ct_f,
        rhov, rpv,
        origin === nothing ? nothing : T(origin),
        tip_states === nothing ? nothing : Int.(collect(tip_states)),
        oriented,
        condition_survival,
        condition_crown_survival,
        Float64(contemporaneous_tol),
        tw_f
    )
end

function PhyloInference.MTBDPrior(
    params::Phylodynamics.MTBDParams;
    origin::Union{Nothing, Real} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    condition_crown_survival::Bool = false,
    contemporaneous_tol::Float64 = 1e-9
)
    return PhyloInference.MTBDPrior(
        params.states, params.lambda, params.Q, params.mu, params.psi;
        rho = params.rho,
        root_prior = params.root_prior,
        origin = origin,
        tip_states = tip_states,
        oriented = oriented,
        condition_survival = condition_survival,
        condition_crown_survival = condition_crown_survival,
        contemporaneous_tol = contemporaneous_tol
    )
end

function PhyloInference.tree_logpdf(p::_MTBDPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    if p.origin === nothing
        return Phylodynamics.mtbd_loglik_arrays(
            tree.parent, tree.children, tree.node_heights, t_states,
            p.lambda, p.Q, p.mu, p.psi;
            rho = p.rho,
            root_prior = p.root_prior,
            oriented = p.oriented,
            condition_survival = p.condition_survival,
            condition_crown_survival = p.condition_crown_survival,
            contemporaneous_tol = p.contemporaneous_tol,
            use_rho_at_tips = true
        )
    else
        return Phylodynamics.mtbd_skyline_loglik_arrays(
            tree.parent, tree.children, tree.node_heights, t_states,
            [p.lambda], [p.Q], [p.mu], [p.psi], Float64[];
            rho = p.rho,
            root_prior = p.root_prior,
            origin = p.origin,
            oriented = p.oriented,
            condition_survival = p.condition_survival,
            condition_crown_survival = p.condition_crown_survival,
            contemporaneous_tol = p.contemporaneous_tol,
            use_rho_at_tips = true
        )
    end
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_MTBDPrior,
    tree::PhyloInference.TimeTree
)::Float64
    PhyloInference.is_valid_timetree(tree) || return -Inf
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    lamf = Float64[Float64(ForwardDiff.value(x)) for x in p.lambda]
    Qf = Float64[Float64(ForwardDiff.value(x)) for x in p.Q]
    muf = Float64[Float64(ForwardDiff.value(x)) for x in p.mu]
    psif = Float64[Float64(ForwardDiff.value(x)) for x in p.psi]
    rhof = Float64[Float64(ForwardDiff.value(x)) for x in p.rho]
    rpf = Float64[Float64(ForwardDiff.value(x)) for x in p.root_prior]
    if p.origin === nothing
        return Phylodynamics.mtbd_loglik_and_height_grad!(
            grad_h, tree.parent, tree.children, tree.node_heights, t_states,
            lamf, Qf, muf, psif;
            rho = rhof,
            root_prior = rpf,
            oriented = p.oriented,
            condition_survival = p.condition_survival,
            condition_crown_survival = p.condition_crown_survival,
            contemporaneous_tol = p.contemporaneous_tol,
            use_rho_at_tips = true
        )
    else
        return Phylodynamics.mtbd_skyline_loglik_and_height_grad!(
            grad_h, tree.parent, tree.children, tree.node_heights, t_states,
            [lamf], [Qf], [muf], [psif], Float64[];
            rho = rhof,
            root_prior = rpf,
            origin = Float64(ForwardDiff.value(p.origin)),
            oriented = p.oriented,
            condition_survival = p.condition_survival,
            condition_crown_survival = p.condition_crown_survival,
            contemporaneous_tol = p.contemporaneous_tol,
            use_rho_at_tips = true
        )
    end
end

function PhyloInference.tree_logpdf(p::_SkylineMTBDPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    return Phylodynamics.mtbd_skyline_loglik_arrays(
        tree.parent, tree.children, tree.node_heights, t_states,
        p.lambdas, p.Qs, p.mus, p.psis, p.change_times;
        rho = p.rho,
        root_prior = p.root_prior,
        origin = p.origin,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        condition_crown_survival = p.condition_crown_survival,
        contemporaneous_tol = p.contemporaneous_tol,
        use_rho_at_tips = true,
        transition_width = p.transition_width
    )
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_SkylineMTBDPrior,
    tree::PhyloInference.TimeTree
)::Float64
    PhyloInference.is_valid_timetree(tree) || return -Inf
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    K = length(p.lambdas)
    lamf = Matrix{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.lambdas[k]] for k in 1:K]
    Qf = Matrix{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.Qs[k]] for k in 1:K]
    muf = Vector{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.mus[k]] for k in 1:K]
    psif = Vector{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.psis[k]] for k in 1:K]
    rhof = Float64[Float64(ForwardDiff.value(x)) for x in p.rho]
    rpf = Float64[Float64(ForwardDiff.value(x)) for x in p.root_prior]
    origf = p.origin === nothing ? nothing : Float64(ForwardDiff.value(p.origin))
    return Phylodynamics.mtbd_skyline_loglik_and_height_grad!(
        grad_h, tree.parent, tree.children, tree.node_heights, t_states,
        lamf, Qf, muf, psif, p.change_times;
        rho = rhof,
        root_prior = rpf,
        origin = origf,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        condition_crown_survival = p.condition_crown_survival,
        contemporaneous_tol = p.contemporaneous_tol,
        use_rho_at_tips = true,
        transition_width = p.transition_width
    )
end

function PhyloInference.tree_logpdf_and_full_adjoint!(
    grad_h::AbstractVector{Float64},
    p::_MTBDPrior,
    tree::PhyloInference.TimeTree
)
    PhyloInference.is_valid_timetree(tree) || return -Inf, nothing
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    lamf = Float64[Float64(ForwardDiff.value(x)) for x in p.lambda]
    Qf = Float64[Float64(ForwardDiff.value(x)) for x in p.Q]
    muf = Float64[Float64(ForwardDiff.value(x)) for x in p.mu]
    psif = Float64[Float64(ForwardDiff.value(x)) for x in p.psi]
    rhof = Float64[Float64(ForwardDiff.value(x)) for x in p.rho]
    rpf = Float64[Float64(ForwardDiff.value(x)) for x in p.root_prior]
    origf = p.origin === nothing ? nothing : Float64(ForwardDiff.value(p.origin))
    return Phylodynamics.mtbd_loglik_and_full_grad!(
        grad_h, tree.parent, tree.children, tree.node_heights, t_states,
        lamf, Qf, muf, psif;
        rho = rhof,
        root_prior = rpf,
        origin = origf,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        condition_crown_survival = p.condition_crown_survival,
        contemporaneous_tol = p.contemporaneous_tol,
        use_rho_at_tips = true
    )
end

function PhyloInference.tree_prior_adjoint_surrogate(
    adj::Phylodynamics.MTBDAdjointGrad,
    p::_MTBDPrior{T}
) where {T<:Real}
    m = length(p.mu)
    gl = adj.grad_lambdas[1]
    gQ = adj.grad_Qs[1]
    gm = adj.grad_mus[1]
    gp = adj.grad_psis[1]
    s = zero(T)
    @inbounds for i in 1:m
        s += gm[i] * p.mu[i] + gp[i] * p.psi[i] + adj.grad_rho[i] * p.rho[i] + adj.grad_root_prior[i] * p.root_prior[i]
        for j in 1:m
            s += gl[i, j] * p.lambda[i, j]
            j != i && (s += gQ[i, j] * p.Q[i, j])
        end
    end
    if p.origin !== nothing
        s += adj.grad_origin * p.origin
    end
    return s
end

function PhyloInference.tree_logpdf_and_full_adjoint!(
    grad_h::AbstractVector{Float64},
    p::_SkylineMTBDPrior,
    tree::PhyloInference.TimeTree
)
    PhyloInference.is_valid_timetree(tree) || return -Inf, nothing
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.states, 1)
    K = length(p.lambdas)
    lamf = Matrix{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.lambdas[k]] for k in 1:K]
    Qf = Matrix{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.Qs[k]] for k in 1:K]
    muf = Vector{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.mus[k]] for k in 1:K]
    psif = Vector{Float64}[Float64[Float64(ForwardDiff.value(x)) for x in p.psis[k]] for k in 1:K]
    rhof = Float64[Float64(ForwardDiff.value(x)) for x in p.rho]
    rpf = Float64[Float64(ForwardDiff.value(x)) for x in p.root_prior]
    origf = p.origin === nothing ? nothing : Float64(ForwardDiff.value(p.origin))
    return Phylodynamics.mtbd_skyline_loglik_and_full_grad!(
        grad_h, tree.parent, tree.children, tree.node_heights, t_states,
        lamf, Qf, muf, psif, p.change_times;
        rho = rhof,
        root_prior = rpf,
        origin = origf,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        condition_crown_survival = p.condition_crown_survival,
        contemporaneous_tol = p.contemporaneous_tol,
        use_rho_at_tips = true,
        transition_width = p.transition_width
    )
end

function PhyloInference.tree_prior_adjoint_surrogate(
    adj::Phylodynamics.MTBDAdjointGrad,
    p::_SkylineMTBDPrior{T}
) where {T<:Real}
    K = length(p.lambdas)
    m = length(p.mus[1])
    s = zero(T)
    @inbounds for k in 1:K
        gl = adj.grad_lambdas[k]; lam = p.lambdas[k]
        gQ = adj.grad_Qs[k];      Qk  = p.Qs[k]
        gm = adj.grad_mus[k];     muk = p.mus[k]
        gp = adj.grad_psis[k];    psk = p.psis[k]
        for i in 1:m
            s += gm[i] * muk[i] + gp[i] * psk[i]
            for j in 1:m
                s += gl[i, j] * lam[i, j]
                j != i && (s += gQ[i, j] * Qk[i, j])
            end
        end
    end
    @inbounds for i in 1:m
        s += adj.grad_rho[i] * p.rho[i] + adj.grad_root_prior[i] * p.root_prior[i]
    end
    if p.origin !== nothing
        s += adj.grad_origin * p.origin
    end
    return s
end

# ------------------------------------------------------------------------------
# 7. Marginal Genealogy Process (MGP) Priors:
#    - LBDPExactPrior (analytical linear birth-death-sampling MGP with explicit n0)
#    - SCMGPSurrogatePrior (deterministic Volz SC surrogate with memoized ODE)
#    - MGPPrior (dual-fidelity SC surrogate + seeded exact particle filter)
# ------------------------------------------------------------------------------

const _TIMETREE_MGP_CACHE_LOCK = ReentrantLock()
struct _TimeTreeMGPCacheEntry
    parent::Vector{Int}
    heights::Vector{Float64}
    max_tip_date::Float64
    origin::Float64
    tf::Float64
    tip_demes::Union{Nothing, Vector{Int}}
    sa_tol::Float64
    mgp::Phylodynamics.MGPTree
end
const _TIMETREE_MGP_CACHE = Dict{UInt64, _TimeTreeMGPCacheEntry}()
const _TIMETREE_MGP_CACHE_MAX = 32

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

    key = hash(tree.parent, hash(tree.node_heights, hash((max_td, origin, tf, tip_demes, sa_tol))))
    cached = lock(_TIMETREE_MGP_CACHE_LOCK) do
        e = get(_TIMETREE_MGP_CACHE, key, nothing)
        if e !== nothing &&
           e.max_tip_date == max_td && e.origin == origin && e.tf == tf && e.sa_tol == sa_tol &&
           e.parent == tree.parent && e.heights == tree.node_heights && e.tip_demes == tip_demes
            return e.mgp
        end
        return nothing
    end
    cached !== nothing && return cached

    nt = PhyloInference.ntips(tree)
    ntot = PhyloInference.ntotal_nodes(tree)
    ntimes = Vector{Float64}(undef, ntot)
    @inbounds for u in 1:ntot
        ntimes[u] = max_td - tree.node_heights[u]
    end
    mgp = Phylodynamics.mgp_tree_from_arrays(
        tree.parent, tree.children, ntimes;
        t0 = t0,
        tf = tf,
        root_stem = true,
        tip_demes = tip_demes,
        n_tips = nt,
        sa_tol = sa_tol,
        strict_bounds = true
    )
    if mgp !== nothing
        entry = _TimeTreeMGPCacheEntry(
            copy(tree.parent), copy(tree.node_heights), max_td, origin, tf,
            tip_demes === nothing ? nothing : copy(tip_demes), sa_tol, mgp
        )
        lock(_TIMETREE_MGP_CACHE_LOCK) do
            length(_TIMETREE_MGP_CACHE) >= _TIMETREE_MGP_CACHE_MAX && empty!(_TIMETREE_MGP_CACHE)
            _TIMETREE_MGP_CACHE[key] = entry
        end
    end
    return mgp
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
    u0_f::Vector{Float64}
    pv_f::Vector{Float64}
    origin::Float64
    tf::Float64
    n_grid::Int
    skyline_key::UInt64
    ws::Phylodynamics.SCSurrogateWorkspace
end

const _SC_DEMO_GLOBAL_LOCK = ReentrantLock()
const _SC_DEMO_GLOBAL_CACHE = Dict{UInt64, _SCDemoCacheEntry}()
const _SC_DEMO_GLOBAL_CACHE_MAX = 64

@inline function _skyline_cache_key(skyline)::UInt64
    skyline === nothing && return UInt64(0)
    return hash(skyline.change_times, hash(skyline.epoch_params))
end

"""
    PhyloInference.TimeTree(mgp::Phylodynamics.MGPTree; default_state = 1) -> TimeTree

Convert a single-root `Phylodynamics.MGPTree` back into a `PhyloInference.TimeTree`
via `Phylodynamics.PhyloTree(mgp)`, preserving calendar times, tip labels, and
deme annotations.
"""
function PhyloInference.TimeTree(mgp::Phylodynamics.MGPTree; default_state::Int = 1)
    return PhyloInference.TimeTree(Phylodynamics.PhyloTree(mgp; default_state = default_state))
end

@inline function _sc_demo_cache_key(
    model::Phylodynamics.StochasticPhyloModel,
    u0_f::Vector{Float64},
    pv_f::Vector{Float64},
    origin::Float64,
    tf::Float64,
    n_grid::Int,
    sky_key::UInt64
)::UInt64
    return hash(objectid(model), hash(u0_f, hash(pv_f, hash((origin, tf, n_grid, sky_key)))))
end

struct _SCMGPSurrogatePrior{T<:Real, SK, RP, CD} <: PhyloInference.AbstractTreePrior
    model::Phylodynamics.StochasticPhyloModel
    u0_f::Vector{T}
    pv_f::Vector{T}
    origin::T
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

PhyloInference.supports_ad_params(::_SCMGPSurrogatePrior) = true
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

`ForwardDiff`-differentiable with respect to `u0`, `params`, and `origin` via
`Phylodynamics.sc_mgp_surrogate_loglik_ad`, while caching `Float64` solved ODE
trajectories in a global content-hashed cache so tree-only moves skip ODE
re-integration completely.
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
    u0_raw = u0 isa AbstractVector ? collect(u0) : Phylodynamics.pack_state(model, u0)
    pv_raw = params isa AbstractVector ? collect(params) : Phylodynamics.pack_params(model, params)
    T = promote_type(Float64, eltype(u0_raw), eltype(pv_raw), typeof(origin))
    u0_t = T === Float64 ? (u0_raw isa Vector{Float64} ? copy(u0_raw) : Float64.(u0_raw)) : Vector{T}(u0_raw)
    pv_t = T === Float64 ? (pv_raw isa Vector{Float64} ? copy(pv_raw) : Float64.(pv_raw)) : Vector{T}(pv_raw)
    td = tip_demes === nothing ? nothing : (all(==(0), tip_demes) ? nothing : Int.(collect(tip_demes)))
    return _SCMGPSurrogatePrior{T, typeof(skyline), typeof(rho_pulses), typeof(case_data)}(
        model, u0_t, pv_t, T(origin), Float64(tf), td,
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

function _sc_mgp_eval_with_mgp(p::_SCMGPSurrogatePrior{Float64}, mgp::Phylodynamics.MGPTree)::Float64
    t0 = p.tf - p.origin
    _check_mgp_aux_bounds(t0, p.tf, p.rho_pulses, p.case_data) || return -Inf
    sky_k = _skyline_cache_key(p.skyline)
    gkey = _sc_demo_cache_key(p.model, p.u0_f, p.pv_f, p.origin, p.tf, p.n_grid, sky_k)
    return lock(_SC_DEMO_GLOBAL_LOCK) do
        entry = p.demo_cache[]
        if entry === nothing || entry.ws.max_slots < mgp.max_slots
            g_entry = get(_SC_DEMO_GLOBAL_CACHE, gkey, nothing)
            if g_entry !== nothing &&
               g_entry.ws.max_slots >= mgp.max_slots &&
               g_entry.origin == p.origin && g_entry.tf == p.tf &&
               g_entry.n_grid == p.n_grid && g_entry.skyline_key == sky_k &&
               g_entry.u0_f == p.u0_f && g_entry.pv_f == p.pv_f
                entry = g_entry
            else
                cap = max(mgp.max_slots, mgp.n_terminal + mgp.n_roots + 2)
                ws = Phylodynamics.SCSurrogateWorkspace(p.model, cap; n_grid = p.n_grid)
                ok, Λ_samp = Phylodynamics.sc_prepare_demography!(
                    ws, p.model, p.u0_f, p.pv_f, t0, p.tf; skyline = p.skyline
                )
                entry = _SCDemoCacheEntry(ok, Λ_samp, copy(p.u0_f), copy(p.pv_f), p.origin, p.tf, p.n_grid, sky_k, ws)
                length(_SC_DEMO_GLOBAL_CACHE) >= _SC_DEMO_GLOBAL_CACHE_MAX && empty!(_SC_DEMO_GLOBAL_CACHE)
                _SC_DEMO_GLOBAL_CACHE[gkey] = entry
            end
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

function _sc_mgp_eval_with_mgp(p::_SCMGPSurrogatePrior{T}, mgp::Phylodynamics.MGPTree) where {T<:Real}
    t0_t = T(p.tf) - p.origin
    t0_v = Float64(ForwardDiff.value(t0_t))
    _check_mgp_aux_bounds(t0_v, p.tf, p.rho_pulses, p.case_data) || return T(-Inf)
    return Phylodynamics.sc_mgp_surrogate_loglik_ad(
        p.model, mgp, p.u0_f, p.pv_f;
        t0_override = t0_t,
        include_sampling = p.include_sampling,
        n_grid = p.n_grid,
        finite_sample_F = p.finite_sample_F,
        min_y = p.min_y,
        skyline = p.skyline,
        rho_pulses = p.rho_pulses,
        case_data = p.case_data
    )
end

function PhyloInference.tree_logpdf(p::_SCMGPSurrogatePrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    orig_v = Float64(ForwardDiff.value(p.origin))
    mgp = _timetree_to_mgp(tree, orig_v, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return T(-Inf)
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

struct _MGPPrior{T<:Real, SK, RP, CD} <: PhyloInference.AbstractDualFidelityTreePrior
    model::Phylodynamics.StochasticPhyloModel
    u0_f::Vector{T}
    pv_f::Vector{T}
    origin::T
    tf::Float64
    tip_demes::Union{Nothing, Vector{Int}}
    surrogate_mode::Symbol
    surrogate::_SCMGPSurrogatePrior{T, SK, RP, CD}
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
    use_sc_bridge::Bool
    sc_bridge_mode::Symbol
    sc_bridge_strength::Float64
    sc_barrier_strength::Float64
end

PhyloInference.supports_ad_params(p::_MGPPrior) = (p.surrogate_mode === :sc)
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
    sa_tol::Float64 = 1e-10,
    use_sc_bridge::Bool = false,
    sc_bridge_mode::Symbol = :riccati,
    sc_bridge_strength::Float64 = (sc_bridge_mode === :none ? 0.0 : 0.6),
    sc_barrier_strength::Float64 = (sc_bridge_mode === :none ? 0.0 : 0.5)
)
    surrogate in (:sc, :flat) || throw(ArgumentError("MGPPrior surrogate must be :sc or :flat, got :$surrogate"))
    lineage_mode in (:marginal, :discrete, :adaptive) ||
        throw(ArgumentError("MGPPrior lineage_mode must be :marginal, :discrete, or :adaptive, got :$lineage_mode"))
    guide_mode in (:backward, :causal) ||
        throw(ArgumentError("MGPPrior guide_mode must be :backward or :causal, got :$guide_mode"))
    sc_bridge_mode in (:none, :riccati, :kalman_corridor) ||
        throw(ArgumentError("MGPPrior sc_bridge_mode must be :none, :riccati, or :kalman_corridor, got :$sc_bridge_mode"))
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
    if exact_oracle === :lbdp
        isnothing(skyline) ||
            throw(ArgumentError("MGPPrior exact_oracle = :lbdp does not support skyline schedules; set exact_oracle = nothing to use the particle filter"))
        (isnothing(rho_pulses) || isempty(rho_pulses)) ||
            throw(ArgumentError("MGPPrior exact_oracle = :lbdp does not support rho_pulses; set exact_oracle = nothing to use the particle filter"))
        isnothing(case_data) ||
            throw(ArgumentError("MGPPrior exact_oracle = :lbdp does not support case_data; set exact_oracle = nothing to use the particle filter"))
    end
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
        Float64(dt_max), n_cle_substeps, skyline, rho_pulses, case_data, Float64(sa_tol),
        use_sc_bridge, sc_bridge_mode, Float64(sc_bridge_strength), Float64(sc_barrier_strength)
    )
end

function PhyloInference.tree_logpdf(p::_MGPPrior{T}, tree::PhyloInference.TimeTree) where {T<:Real}
    orig_v = Float64(ForwardDiff.value(p.origin))
    t0_v = p.tf - orig_v
    _check_mgp_aux_bounds(t0_v, p.tf, p.rho_pulses, p.case_data) || return T(-Inf)
    mgp = _timetree_to_mgp(tree, orig_v, p.tf, p.tip_demes, p.sa_tol)
    mgp === nothing && return T(-Inf)
    if p.surrogate_mode === :flat
        return zero(T)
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
        use_sc_bridge = p.use_sc_bridge,
        sc_bridge_mode = p.sc_bridge_mode,
        sc_bridge_strength = p.sc_bridge_strength,
        sc_barrier_strength = p.sc_barrier_strength,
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
        use_sc_bridge = p.use_sc_bridge,
        sc_bridge_mode = p.sc_bridge_mode,
        sc_bridge_strength = p.sc_bridge_strength,
        sc_barrier_strength = p.sc_barrier_strength,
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
            use_sc_bridge = p.use_sc_bridge,
            sc_bridge_mode = p.sc_bridge_mode,
            sc_bridge_strength = p.sc_bridge_strength,
            sc_barrier_strength = p.sc_barrier_strength,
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
        use_sc_bridge = p.use_sc_bridge,
        sc_bridge_mode = p.sc_bridge_mode,
        sc_bridge_strength = p.sc_bridge_strength,
        sc_barrier_strength = p.sc_barrier_strength,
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
            use_sc_bridge = p.use_sc_bridge,
            sc_bridge_mode = p.sc_bridge_mode,
            sc_bridge_strength = p.sc_bridge_strength,
            sc_barrier_strength = p.sc_barrier_strength,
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
            use_sc_bridge = p.use_sc_bridge,
            sc_bridge_mode = p.sc_bridge_mode,
            sc_bridge_strength = p.sc_bridge_strength,
            sc_barrier_strength = p.sc_barrier_strength,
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
    h = hash(objectid(p.model), hash(p.origin, hash(p.tf, hash(p.u0_f, hash(p.pv_f)))))
    h = hash((p.exact_oracle, p.n0_exact, p.Np, p.pf_mode, p.lineage_mode, p.guide_mode,
              p.use_sc_bridge, p.sc_bridge_mode, p.sc_bridge_strength, p.sc_barrier_strength, p.sa_tol), h)
    if p.skyline !== nothing
        h = hash(p.skyline.change_times, hash(p.skyline.epoch_params, h))
    end
    if p.rho_pulses !== nothing
        for rp in p.rho_pulses
            h = hash((rp.time, rp.rho, rp.destructive), h)
        end
    end
    if p.case_data !== nothing
        cd = p.case_data
        h = hash((cd.t_edges, cd.counts, cd.reporting_rate, cd.reporting_param_idx, cd.obs_model, cd.dispersion, cd.count_role), h)
    end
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

# ------------------------------------------------------------------------------
# 8. O(1)-in-N Differentiable Moment-Closure Synthetic Likelihood Prior
#    (MomentCoalescentPrior) & Structural Tree-Shape PPC
# ------------------------------------------------------------------------------

function _extract_tree_moment_obs(
    tree::PhyloInference.TimeTree,
    tip_states::Vector{Int},
    k_chars::Int,
    vars::Vector{Symbol},
    s_times::Vector{Float64}
)::Vector{Float64}
    nt = PhyloInference.ntips(tree)
    ntot = PhyloInference.ntotal_nodes(tree)
    hs = tree.node_heights
    par = tree.parent
    chs = tree.children
    cherry_pairs = [(a, b) for a in 1:k_chars for b in a:k_chars]
    cherry_idx = zeros(Int, k_chars, k_chars)
    for (idx, (a, b)) in enumerate(cherry_pairs)
        cherry_idx[a, b] = cherry_idx[b, a] = idx
    end
    # Precompute cherries: internal nodes whose two children are both tips
    cherry_nodes = Tuple{Float64, Int}[]
    for u in (nt + 1):ntot
        cu = chs[u]
        if length(cu) == 2 && cu[1] <= nt && cu[2] <= nt
            a = clamp(tip_states[cu[1]], 1, k_chars)
            b = clamp(tip_states[cu[2]], 1, k_chars)
            push!(cherry_nodes, (hs[u], cherry_idx[a, b]))
        end
    end
    # Precompute partial-time Sackin contributions K(s) = ∑_{u internal, h_u ≤ s} n_desc(u)
    # matching Phylodynamics moment ODE accumulation of coalescing subtree descendant counts.
    need_sackin = any(v -> v === :K || v === :sackin, vars)
    sackin_events = Tuple{Float64, Float64}[]
    if need_sackin
        n_desc = zeros(Int, ntot)
        for i in 1:nt
            n_desc[i] = 1
        end
        ord_post = sortperm(hs)
        for u in ord_post
            u <= nt && continue
            nd = 0
            for c in chs[u]
                nd += n_desc[c]
            end
            n_desc[u] = nd
            push!(sackin_events, (hs[u], Float64(nd)))
        end
    end

    obs = Float64[]
    for sv in s_times
        for v in vars
            if v === :A_tot
                a_cnt = 0.0
                @inbounds for u in 1:ntot
                    hu = hs[u]
                    p = par[u]
                    if p > 0
                        if hu <= sv && hs[p] > sv
                            a_cnt += 1.0
                        end
                    else
                        hu <= sv && (a_cnt += 1.0)
                    end
                end
                push!(obs, a_cnt)
            elseif v === :B_tot
                b_len = 0.0
                @inbounds for u in 1:ntot
                    p = par[u]
                    p == 0 && continue
                    lo = hs[u]
                    hi = min(hs[p], sv)
                    if hi > lo
                        b_len += (hi - lo)
                    end
                end
                push!(obs, b_len)
            elseif v === :C_tot
                c_cnt = 0.0
                for (hc, _) in cherry_nodes
                    hc <= sv && (c_cnt += 1.0)
                end
                push!(obs, c_cnt)
            elseif v === :cherries
                c_vec = zeros(Float64, length(cherry_pairs))
                for (hc, cid) in cherry_nodes
                    hc <= sv && (c_vec[cid] += 1.0)
                end
                append!(obs, c_vec)
            elseif v === :K || v === :sackin
                k_val = 0.0
                for (hu_s, nd_s) in sackin_events
                    hu_s <= sv && (k_val += nd_s)
                end
                push!(obs, k_val)
            else
                throw(ArgumentError("Unsupported observable :$v in MomentCoalescentPrior; choose from :A_tot, :B_tot, :C_tot, :cherries, :K"))
            end
        end
    end
    return obs
end

function _build_samples_from_timetree(tree::PhyloInference.TimeTree, tip_states::Vector{Int}, m::Int, s_max::Float64)
    nt = PhyloInference.ntips(tree)
    hs = tree.node_heights
    n0 = zeros(Float64, m)
    by_s = Dict{Float64, Vector{Float64}}()
    for i in 1:nt
        h_val = Float64(hs[i])
        st_idx = clamp(tip_states[i], 1, m)
        if h_val <= 1e-12
            n0[st_idx] += 1.0
        elseif h_val <= s_max + 1e-9
            h_clamped = min(h_val, s_max)
            v = get!(by_s, h_clamped) do
                zeros(Float64, m)
            end
            v[st_idx] += 1.0
        end
    end
    if isempty(by_s)
        return (n0 = n0, sample_times = nothing, sample_counts = nothing)
    end
    st_bwd = sort!(collect(keys(by_s)))
    sc_vecs = Vector{Float64}[by_s[sv] for sv in st_bwd]
    return (n0 = n0, sample_times = st_bwd, sample_counts = sc_vecs)
end

struct _MomentCoalescentPrior{TF} <: PhyloInference.AbstractTreePrior
    tfgy::TF
    demes::Vector{String}
    tip_states::Union{Nothing, Vector{Int}}
    states::Tuple{Vararg{Symbol}}
    vars::Vector{Symbol}
    s_times::Union{Nothing, Vector{Float64}}
    closure::Symbol
    ridge::Float64
    npoints::Int
end

PhyloInference.supports_ad_params(::_MomentCoalescentPrior) = true
PhyloInference.supports_tree_hmc(::_MomentCoalescentPrior) = false

"""
    MomentCoalescentPrior(tfgy::TFGY; tip_states = nothing, demes = nothing,
                          states = (:lineages, :cherries, :branch_lengths),
                          vars = [:A_tot, :B_tot, :C_tot], s_times = nothing,
                          closure = :NB2, ridge = 1e-6, npoints = 101)

`ForwardDiff`-differentiable, \$O(1)\$-in-\$N\$ structured coalescent moment-closure
Gaussian synthetic-likelihood tree prior backed by `Phylodynamics.solve_structured_moments`
and `Phylodynamics.gaussian_synthetic_loglik`.

Because moment-closure ODE complexity depends only on the number of demes \$m\$ and is
independent of the tip count \$N\$, this prior scales to ultra-large genomic datasets
while retaining full parameter gradients for `NUTSOperator(include_trees = false)`.
"""
function PhyloInference.MomentCoalescentPrior(
    tfgy::Phylodynamics.TFGY;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    states::Tuple{Vararg{Symbol}} = (:lineages, :cherries, :branch_lengths),
    vars::AbstractVector{Symbol} = Symbol[:A_tot, :B_tot, :C_tot],
    s_times::Union{Nothing, AbstractVector{<:Real}} = nothing,
    closure::Symbol = :NB2,
    ridge::Real = 1e-6,
    npoints::Int = 101
)
    dnames = demes === nothing ? copy(tfgy.demes) : String.(collect(demes))
    ts = tip_states === nothing ? nothing : Int.(collect(tip_states))
    st_vec = s_times === nothing ? nothing : sort!(Float64.(collect(s_times)))
    return _MomentCoalescentPrior(
        tfgy, dnames, ts, states, Symbol.(collect(vars)), st_vec,
        closure, Float64(ridge), npoints
    )
end

function PhyloInference.tree_logpdf(p::_MomentCoalescentPrior{Phylodynamics.TFGY{T}}, tree::PhyloInference.TimeTree) where {T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    m = length(p.tfgy.demes)
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.demes, 1)
    rh = PhyloInference.root_height(tree)
    span_tfgy = abs(p.tfgy.times[1] - p.tfgy.times[end])
    s_max = min(rh, span_tfgy)
    s_max > 0.0 || return T(-Inf)
    samp = _build_samples_from_timetree(tree, t_states, m, s_max)
    s_eval = if p.s_times !== nothing
        # Require fixed observable dimension p across moves (never silently drop s_times > s_max)
        all(s -> 0.0 < s <= s_max, p.s_times) || return T(-Inf)
        p.s_times
    else
        Float64[0.25 * s_max, 0.50 * s_max, 0.75 * s_max, 0.95 * s_max]
    end
    isempty(s_eval) && return T(-Inf)
    need_jac = length(s_eval) > 1
    states_use = any(v -> v === :K || v === :sackin, p.vars) && !(:sackin in p.states) ?
        (p.states..., :sackin) : p.states
    res = Phylodynamics.solve_structured_moments(
        p.tfgy, samp.n0;
        states = states_use,
        closure = p.closure,
        T_sample = p.tfgy.times[1],
        t0 = max(p.tfgy.times[end], p.tfgy.times[1] - s_max),
        sample_times = samp.sample_times,
        sample_counts = samp.sample_counts,
        npoints = p.npoints,
        save_jacobians = need_jac,
        stiff_fallback = true
    )
    obs = _extract_tree_moment_obs(tree, t_states, m, p.vars, s_eval)
    s_arg = length(s_eval) == 1 ? s_eval[1] : s_eval
    ll = Phylodynamics.gaussian_synthetic_loglik(obs, res, p.vars; s = s_arg, ridge = p.ridge)
    return isfinite(ForwardDiff.value(ll)) ? T(ll) : T(-Inf)
end

# ------------------------------------------------------------------------------
# 9. Unified Warm-Start Pipeline, Posterior Jump Mapping & Structural Tree PPC
# ------------------------------------------------------------------------------

"""
    warmstart_phylodynamics(tree, tip_dates; method = :treedater,
                            seq_length = 1000, model = nothing, u0 = nothing,
                            fixed_params = NamedTuple(), infer_params = Symbol[],
                            init_vals = Float64[], log_prior_fn = nothing,
                            t0 = nothing, tf = nothing, use_mif2 = false,
                            demographic_process = nothing, demes = nothing,
                            rng = Random.default_rng()) -> NamedTuple

Unified warm-start pipeline bridging `Phylodynamics.jl` fast estimators with
`PhyloInference.jl` Bayesian MCMC:
1. Molecular clock dating from an `UnrootedTree` (or `PhyloTree`) via
   `Phylodynamics.treedater_date` (`method = :treedater`) or `Phylodynamics.lsd_date`
   (`method = :lsd`), returning a dated `TimeTree` and initial clock rate.
2. Optional epidemiological parameter warm-start via `sc_mgp_laplace_fit` (and
   optionally `run_mif2`) when a compiled `StochasticPhyloModel` is supplied, or
   `phylandml` when a structured-coalescent `demographic_process` is supplied.
"""
function PhyloInference.warmstart_phylodynamics(
    tree::PhyloInference.AbstractPhyloTree,
    tip_dates_in::AbstractVector{<:Real};
    method::Symbol = :treedater,
    seq_length::Int = 1000,
    model::Union{Nothing, Phylodynamics.StochasticPhyloModel} = nothing,
    u0 = nothing,
    fixed_params::NamedTuple = NamedTuple(),
    infer_params::AbstractVector{Symbol} = Symbol[],
    init_vals::AbstractVector{<:Real} = Float64[],
    log_prior_fn::Union{Nothing, Function} = nothing,
    t0::Union{Nothing, Real} = nothing,
    tf::Union{Nothing, Real} = nothing,
    use_mif2::Bool = false,
    mif2_Np::Int = 128,
    mif2_iters::Int = 15,
    rng::Random.AbstractRNG = Random.default_rng()
)
    # 1. Obtain dated TimeTree & initial clock rate
    tdr = nothing
    tt, clock_rate = if tree isa PhyloInference.TimeTree
        (copy(tree), NaN)
    else
        pt = Phylodynamics.PhyloTree(tree)
        td_f = Float64.(collect(tip_dates_in))
        res_d = if method === :treedater
            Phylodynamics.treedater_date(pt, td_f; seq_len = seq_length)
        elseif method === :lsd
            Phylodynamics.lsd_date(pt, td_f; seq_len = seq_length)
        else
            throw(ArgumentError("method must be :treedater or :lsd, got :$method"))
        end
        tdr = res_d
        (PhyloInference.TimeTree(res_d), Float64(res_d.rate))
    end

    # 2. Optional epidemiological parameter warm-start
    laplace_fit = nothing
    mif2_res = nothing
    init_params = isempty(init_vals) ? Float64[] : Float64.(collect(init_vals))
    proposal_cov = nothing

    if model !== nothing && u0 !== nothing && !isempty(infer_params)
        t_max = tt.max_tip_date
        tf_val = tf === nothing ? t_max : Float64(tf)
        t0_val = t0 === nothing ? (t_max - 1.25 * PhyloInference.root_height(tt)) : Float64(t0)
        mgp = _timetree_to_mgp(tt, tf_val - t0_val, tf_val, nothing, 1e-10)
        if mgp !== nothing
            lp_fn = log_prior_fn === nothing ? (x -> 0.0) : log_prior_fn
            laplace_fit = Phylodynamics.sc_mgp_laplace_fit(
                model, mgp, u0, fixed_params, Symbol.(collect(infer_params)),
                Float64.(collect(init_vals)), lp_fn
            )
            init_params = copy(laplace_fit.init_vals)
            proposal_cov = copy(laplace_fit.proposal_cov)
            if use_mif2
                p_init_nt = merge(fixed_params, NamedTuple{Tuple(infer_params)}(Tuple(init_params)))
                mif2_res = Phylodynamics.run_mif2(
                    model, mgp, u0, p_init_nt;
                    infer_params = Symbol.(collect(infer_params)),
                    Np = mif2_Np,
                    n_iters = mif2_iters,
                    rng = rng
                )
                init_params = Float64[mif2_res.theta_final[k] for k in infer_params]
            end
        end
    end

    return (
        timetree = tt,
        clock_rate = clock_rate,
        dating_result = tdr,
        init_params = init_params,
        proposal_cov = proposal_cov,
        laplace_fit = laplace_fit,
        mif2_result = mif2_res,
    )
end

"""
    posterior_branch_jumps(post_or_res, tfgy_or_fn; tree_name = nothing,
                           tip_states = nothing, demes = nothing,
                           likelihood = :SC, max_draws = 100,
                           n_stochastic_maps = 0, direction = :forward,
                           rng = Random.default_rng()) -> NamedTuple

Compute posterior Van Loan expected branch jumps (`Phylodynamics.expected_branch_jumps`)
and optional Hobolth–Stone stochastic-map jump counts (`Phylodynamics.stochastic_map_jumps`)
across thinned posterior trees of a `PhyloPosterior` or `MGPResult`, and annotate the
MCC tree (`mcc_tree`) with posterior mean total transition counts and root state probabilities.
"""
function PhyloInference.posterior_branch_jumps(
    post_or_res::Union{PhyloInference.PhyloPosterior, PhyloInference.MGPResult},
    tfgy_or_fn;
    tree_name::Union{Nothing, Symbol} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    likelihood::Symbol = :SC,
    max_draws::Int = 100,
    n_stochastic_maps::Int = 0,
    direction::Symbol = :forward,
    rng::Random.AbstractRNG = Random.default_rng()
)
    post = post_or_res isa PhyloInference.MGPResult ? post_or_res.posterior : post_or_res
    tname = tree_name === nothing ? first(sort!(collect(keys(post.trees)); by = string)) : tree_name
    trs = post.trees[tname]
    S_tot = length(trs)
    S_tot >= 1 || throw(ArgumentError("Posterior has no tree samples under :$tname"))
    stride = max(1, cld(S_tot, max_draws))
    idxs = collect(1:stride:S_tot)

    first_tfgy = tfgy_or_fn isa Phylodynamics.TFGY ? tfgy_or_fn : tfgy_or_fn(post, idxs[1], trs[idxs[1]])
    m = length(first_tfgy.demes)
    dnames = demes === nothing ? copy(first_tfgy.demes) : String.(collect(demes))

    jump_draws = Matrix{Float64}[]
    root_draws = Vector{Float64}[]
    smap_draws = Matrix{Float64}[]
    sizehint!(jump_draws, length(idxs))
    sizehint!(root_draws, length(idxs))

    for idx in idxs
        tr = trs[idx]
        tfgy = tfgy_or_fn isa Phylodynamics.TFGY ? tfgy_or_fn : tfgy_or_fn(post, idx, tr)
        bdt = Phylodynamics.DatedTree(tr; tip_states = tip_states, demes = dnames)
        bdt_ace = Phylodynamics.ace(bdt, tfgy; likelihood = likelihood)
        J_exp = Phylodynamics.expected_branch_jumps(bdt_ace, tfgy; direction = direction)
        push!(jump_draws, J_exp)
        r_idx = Phylodynamics.root_node(bdt_ace)
        push!(root_draws, Float64.(vec(bdt_ace.acestates[:, r_idx])))
        if n_stochastic_maps > 0
            sm = Phylodynamics.stochastic_map_jumps(
                bdt_ace, tfgy; n_maps = n_stochastic_maps, direction = direction, rng = rng
            )
            if sm isa NamedTuple && hasproperty(sm, :maps)
                for k in 1:size(sm.maps, 3)
                    push!(smap_draws, Matrix{Float64}(sm.maps[:, :, k]))
                end
            else
                push!(smap_draws, Matrix{Float64}(sm))
            end
        end
    end

    nd = length(jump_draws)
    J_mean = zeros(Float64, m, m)
    J_sd = zeros(Float64, m, m)
    for J in jump_draws
        J_mean .+= J
    end
    J_mean ./= nd
    if nd >= 2
        for J in jump_draws
            J_sd .+= (J .- J_mean).^2
        end
        J_sd .= sqrt.(J_sd ./ (nd - 1))
    end

    root_mean = zeros(Float64, m)
    for rp in root_draws
        root_mean .+= rp
    end
    root_mean ./= nd

    # Build MCC summary tree and compute expected jumps directly on the MCC topology
    mcc = PhyloInference.mcc_tree(post; name = tname)
    tfgy_mcc = tfgy_or_fn isa Phylodynamics.TFGY ? tfgy_or_fn : tfgy_or_fn(post, idxs[cld(nd, 2)], mcc)
    bdt_mcc = Phylodynamics.DatedTree(mcc; tip_states = tip_states, demes = dnames)
    ace_mcc = Phylodynamics.ace(bdt_mcc, tfgy_mcc; likelihood = likelihood)
    jumps_mcc = Phylodynamics.expected_branch_jumps(ace_mcc, tfgy_mcc; direction = direction)
    # Attach posterior summary metadata onto MCC root node
    r_mcc = PhyloInference.root_node(mcc)
    mcc.node_metadata[r_mcc]["posterior_expected_jumps"] = J_mean
    mcc.node_metadata[r_mcc]["posterior_root_probs"] = root_mean

    return (
        demes = dnames,
        total_jumps_mean = J_mean,
        total_jumps_sd = J_sd,
        total_jumps_draws = jump_draws,
        stochastic_map_draws = smap_draws,
        root_probs_mean = root_mean,
        mcc = mcc,
        jumps_mcc = jumps_mcc,
        ace_mcc = ace_mcc,
    )
end

"""
    structural_tree_ppc(tree::TimeTree, tfgy_or_fn; post = nothing,
                        tip_states = nothing, demes = nothing,
                        vars = [:A_tot, :B_tot, :C_tot], s_times = nothing,
                        closure = :NB2, max_draws = 50, ridge = 1e-6) -> NamedTuple

Mechanistic structural tree-shape posterior predictive check combining
`Phylodynamics.solve_structured_moments`, `Phylodynamics.multi_time_mahalanobis`,
and `Phylodynamics.newman_assortativity_moments` (for `m >= 2` demes).

Returns Mahalanobis goodness-of-fit test statistics (`stat`, `df`, `pvalue`, `z_scores`)
and Newman cherry assortativity diagnostics (`obs_assortativity`, `pred_assortativity_mean`,
`pred_assortativity_sd`, `assortativity_z`) either for a single `TFGY` or averaged across
posterior draws of `post`.
"""
function PhyloInference.structural_tree_ppc(
    tree::PhyloInference.TimeTree,
    tfgy_or_fn;
    post::Union{Nothing, PhyloInference.PhyloPosterior, PhyloInference.MGPResult} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    vars::AbstractVector{Symbol} = Symbol[:A_tot, :B_tot, :C_tot],
    s_times::Union{Nothing, AbstractVector{<:Real}} = nothing,
    closure::Symbol = :NB2,
    max_draws::Int = 50,
    ridge::Real = 1e-6
)
    post_obj = post isa PhyloInference.MGPResult ? post.posterior : post
    tfgy_list = Phylodynamics.TFGY[]
    if tfgy_or_fn isa Phylodynamics.TFGY
        push!(tfgy_list, tfgy_or_fn)
    elseif post_obj !== nothing
        S_tot = PhyloInference.nsamples(post_obj)
        stride = max(1, cld(S_tot, max_draws))
        for idx in 1:stride:S_tot
            push!(tfgy_list, tfgy_or_fn(post_obj, idx, tree))
        end
    else
        push!(tfgy_list, tfgy_or_fn(tree))
    end

    m = length(tfgy_list[1].demes)
    dnames = demes === nothing ? copy(tfgy_list[1].demes) : String.(collect(demes))
    t_states = _resolve_tip_states_from_timetree(tree, tip_states, dnames, 1)
    rh = PhyloInference.root_height(tree)
    vars_v = Symbol.(collect(vars))

    stats = Float64[]
    pvals = Float64[]
    z_list = Vector{Float64}[]
    assort_pred_means = Float64[]
    assort_pred_sds = Float64[]
    names_out = String[]
    df_out = 0

    pt_obs = m >= 2 ? Phylodynamics.PhyloTree(tree; tip_states = t_states, demes = dnames) : nothing
    obs_assort = if m >= 2
        ca = Phylodynamics.cherry_assortativity(pt_obs)
        ca isa NamedTuple ? Float64(ca.r) : Float64(ca)
    else
        NaN
    end

    for tfgy in tfgy_list
        span = abs(tfgy.times[1] - tfgy.times[end])
        s_max = min(rh, span)
        samp = _build_samples_from_timetree(tree, t_states, m, s_max)
        s_eval = s_times === nothing ?
            Float64[0.25 * s_max, 0.50 * s_max, 0.75 * s_max, 0.95 * s_max] :
            sort!(Float64[Float64(s) for s in s_times if 0.0 < Float64(s) <= s_max])
        obs = _extract_tree_moment_obs(tree, t_states, m, vars_v, s_eval)
        ppc_states = any(v -> v === :K || v === :sackin, vars_v) ?
            (:lineages, :cherries, :branch_lengths, :sackin) :
            (:lineages, :cherries, :branch_lengths)
        res = Phylodynamics.solve_structured_moments(
            tfgy, samp.n0;
            states = ppc_states,
            closure = closure,
            T_sample = tfgy.times[1],
            t0 = max(tfgy.times[end], tfgy.times[1] - s_max),
            sample_times = samp.sample_times,
            sample_counts = samp.sample_counts,
            npoints = 101,
            save_jacobians = (length(s_eval) > 1),
            stiff_fallback = true
        )
        mh = Phylodynamics.multi_time_mahalanobis(obs, res, vars_v, s_eval; ridge = ridge)
        push!(stats, Float64(mh.stat))
        push!(pvals, Float64(mh.pvalue))
        push!(z_list, Float64.(mh.z_scores))
        names_out = mh.names
        df_out = mh.df
        if m >= 2
            na = Phylodynamics.newman_assortativity_moments(res)
            push!(assort_pred_means, Float64(na.r_mean[end]))
            push!(assort_pred_sds, Float64(na.r_std[end]))
        end
    end

    mean_z = zeros(Float64, length(names_out))
    for zv in z_list
        mean_z .+= zv
    end
    mean_z ./= max(1, length(z_list))
    a_mean = isempty(assort_pred_means) ? NaN : mean(assort_pred_means)
    # Law of total variance across posterior draws: Var(R | y) = E[σ_θ^2 | y] + Var(μ_θ | y)
    a_sd = if isempty(assort_pred_sds)
        NaN
    else
        within_var = mean(s -> s * s, assort_pred_sds)
        between_var = length(assort_pred_means) >= 2 ? var(assort_pred_means) : 0.0
        sqrt(within_var + between_var)
    end
    a_z = (isfinite(obs_assort) && isfinite(a_mean) && isfinite(a_sd) && a_sd > 0.0) ? ((obs_assort - a_mean) / a_sd) : NaN

    return (
        stat_mean = mean(stats),
        stats = stats,
        df = df_out,
        pvalue_mean = mean(pvals),
        pvalues = pvals,
        z_scores_mean = mean_z,
        names = names_out,
        obs_assortativity = obs_assort,
        pred_assortativity_mean = a_mean,
        pred_assortativity_sd = a_sd,
        assortativity_z = a_z,
    )
end

# ------------------------------------------------------------------------------
# 10. Differentiable Continuum Infection-Age PDE Coalescent Tree Prior
# ------------------------------------------------------------------------------

const _INFAGE_CACHE_LOCK = ReentrantLock()
const _INFAGE_CACHE = Dict{UInt64, Tuple{Phylodynamics.TFGY{Float64}, PhyloInference.DemographicTrajectory{Float64}}}()
const _INFAGE_CACHE_MAX = 64

struct _InfectionAgeCoalescentPrior{K, T<:Real} <: PhyloInference.AbstractStructuredCoalescentPrior
    kernel::K
    beta0::T
    N_pop::T
    I0::T
    t0::Float64
    h::Float64
    n_age_bins::Int
    res::Int
    likelihood::Symbol
    min_substeps::Int
    time_of_origin_boundary_condition::Bool
    mu_nat::T
    Lambda_dem::T
    sis::Bool
    seasonal_amp::T
    seasonal_omega::Float64
    seed_mode::Symbol
    finite_sample_F::Bool
end

PhyloInference.supports_ad_params(::_InfectionAgeCoalescentPrior) = true
PhyloInference.supports_tree_hmc(::_InfectionAgeCoalescentPrior) = true
PhyloInference.supports_tree_prior_adjoint(::_InfectionAgeCoalescentPrior) = true

"""
    InfectionAgeCoalescentPrior(kernel::InfectionAgeKernel, beta0::Real, N_pop::Real;
                                I0 = 1.0, t0 = 0.0, h = 0.02, n_age_bins = 1, res = 200,
                                likelihood = :SC, min_substeps = 4,
                                time_of_origin_boundary_condition = false,
                                mu_nat = 0.0, Lambda_dem = 0.0, sis = false,
                                seasonal_amp = 0.0, seasonal_omega = 2π / 365.0,
                                seed_mode = :equilibrium, finite_sample_F = true)

End-to-end `ForwardDiff`-differentiable continuum McKendrick–von Foerster infection-age
PDE structured coalescent tree prior (`Phylodynamics.solve_infection_age_tfgy`).
Supports BOTH parameter AD (w.r.t. `beta0`, `N_pop`, `I0`, `mean_dur`, `cv2`, `mu_nat`,
`seasonal_amp`) AND exact \$O(N)\$ reverse-mode internal-node height gradients under `NUTSOperator`.
"""
function PhyloInference.InfectionAgeCoalescentPrior(
    kernel::Phylodynamics.InfectionAgeKernel,
    beta0::Real,
    N_pop::Real;
    I0::Real = 1.0,
    t0::Real = 0.0,
    h::Real = 0.02,
    n_age_bins::Int = 1,
    res::Int = 200,
    likelihood::Symbol = :SC,
    min_substeps::Int = 4,
    time_of_origin_boundary_condition::Bool = false,
    mu_nat::Real = 0.0,
    Lambda_dem::Real = 0.0,
    sis::Bool = false,
    seasonal_amp::Real = 0.0,
    seasonal_omega::Real = 2π / 365.0,
    seed_mode::Symbol = :equilibrium,
    finite_sample_F::Bool = true
)
    T = promote_type(
        Float64, typeof(beta0), typeof(N_pop), typeof(I0),
        typeof(mu_nat), typeof(Lambda_dem), typeof(seasonal_amp)
    )
    return _InfectionAgeCoalescentPrior{typeof(kernel), T}(
        kernel, T(beta0), T(N_pop), T(I0),
        Float64(t0), Float64(h), n_age_bins, res, likelihood, min_substeps,
        time_of_origin_boundary_condition,
        T(mu_nat), T(Lambda_dem), sis, T(seasonal_amp), Float64(seasonal_omega),
        seed_mode, finite_sample_F
    )
end

function _infage_cache_sig(p::_InfectionAgeCoalescentPrior{K, Float64}, t_start::Float64, t_end::Float64) where {K}
    ph = p.kernel.ph_spec
    kernel_id = ph === nothing ?
        (p.kernel.name, p.kernel.mean_dur, p.kernel.cv2, p.kernel.a_max, objectid(p.kernel.survival), objectid(p.kernel.beta_rel)) :
        (p.kernel.name, p.kernel.mean_dur, p.kernel.cv2, p.kernel.a_max, ph.alpha, ph.A, ph.beta_rel)
    return (kernel_id, p.beta0, p.N_pop, p.I0, t_start, t_end, p.h, p.n_age_bins, p.res,
            p.mu_nat, p.Lambda_dem, p.sis, p.seasonal_amp, p.seasonal_omega, p.seed_mode)
end

function _infage_tfgy_and_traj(p::_InfectionAgeCoalescentPrior{K, T}, tree::PhyloInference.TimeTree) where {K, T<:Real}
    t_end = tree.max_tip_date
    t_start = p.t0 < t_end ? p.t0 : (t_end - max(PhyloInference.root_height(tree) * 1.25, 1.0))
    # Only cache when prior params, survival output, AND beta_rel output are all Float64
    is_f64_kernel = (T === Float64) &&
                    (typeof(p.kernel.survival(0.5 * p.h)) === Float64) &&
                    (typeof(p.kernel.beta_rel(0.5 * p.h)) === Float64)
    if is_f64_kernel
        key = hash(_infage_cache_sig(p, t_start, t_end))
        cached = lock(_INFAGE_CACHE_LOCK) do
            get(_INFAGE_CACHE, key, nothing)
        end
        cached !== nothing && return cached
    end
    tfgy = Phylodynamics.solve_infection_age_tfgy(
        p.kernel, p.beta0, p.N_pop, p.I0, (t_start, t_end);
        h = p.h, n_age_bins = p.n_age_bins, res = p.res,
        mu_nat = p.mu_nat, Lambda_dem = p.Lambda_dem, sis = p.sis,
        seasonal_amp = p.seasonal_amp, seasonal_omega = p.seasonal_omega,
        seed_mode = p.seed_mode
    )
    traj = PhyloInference.to_demographic_trajectory(tfgy)
    if is_f64_kernel && tfgy isa Phylodynamics.TFGY{Float64}
        key = hash(_infage_cache_sig(p, t_start, t_end))
        lock(_INFAGE_CACHE_LOCK) do
            length(_INFAGE_CACHE) >= _INFAGE_CACHE_MAX && empty!(_INFAGE_CACHE)
            _INFAGE_CACHE[key] = (tfgy, traj)
        end
    end
    return (tfgy, traj)
end

function PhyloInference.tree_logpdf(p::_InfectionAgeCoalescentPrior{K, T}, tree::PhyloInference.TimeTree) where {K, T<:Real}
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    tfgy, traj = _infage_tfgy_and_traj(p, tree)
    nt = PhyloInference.ntips(tree)
    tip_times = Float64[tree.max_tip_date - tree.node_heights[i] for i in 1:nt]
    S = Phylodynamics._glct_tip_sample_states(tfgy, tip_times)
    return PhyloInference.structured_coalescent_logpdf(
        tree.node_heights, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.time_of_origin_boundary_condition,
        finite_sample_F = p.finite_sample_F
    )
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_InfectionAgeCoalescentPrior,
    tree::PhyloInference.TimeTree
)::Float64
    PhyloInference.is_valid_timetree(tree) || return -Inf
    tfgy, traj = _infage_tfgy_and_traj(p, tree)
    nt = PhyloInference.ntips(tree)
    tip_times = Float64[tree.max_tip_date - tree.node_heights[i] for i in 1:nt]
    S = Phylodynamics._glct_tip_sample_states(tfgy, tip_times)
    r_idx = PhyloInference.root_node(tree)
    g_root_before = grad_h[r_idx]
    ll = PhyloInference._structured_coalescent_height_grad!(
        grad_h, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.time_of_origin_boundary_condition,
        finite_sample_F = p.finite_sample_F
    )
    if isfinite(ll) && p.t0 >= tree.max_tip_date && PhyloInference.root_height(tree) > 0.8
        eps_r = 1e-5
        tr_p = copy(tree); tr_p.node_heights[r_idx] += eps_r; PhyloInference.sync_branch_lengths!(tr_p)
        tr_m = copy(tree); tr_m.node_heights[r_idx] -= eps_r; PhyloInference.sync_branch_lengths!(tr_m)
        lp_r = PhyloInference.tree_logpdf(p, tr_p)
        lm_r = PhyloInference.tree_logpdf(p, tr_m)
        if isfinite(lp_r) && isfinite(lm_r)
            grad_h[r_idx] = g_root_before + (lp_r - lm_r) / (2.0 * eps_r)
        end
    end
    return ll
end

function PhyloInference.tree_logpdf_and_full_adjoint!(
    grad_h::AbstractVector{Float64},
    p::_InfectionAgeCoalescentPrior,
    tree::PhyloInference.TimeTree
)
    PhyloInference.is_valid_timetree(tree) || return -Inf, nothing
    t_end = tree.max_tip_date
    t_start = p.t0 < t_end ? p.t0 : (t_end - max(PhyloInference.root_height(tree) * 1.25, 1.0))
    beta0_f = Float64(ForwardDiff.value(p.beta0))
    Npop_f = Float64(ForwardDiff.value(p.N_pop))
    I0_f = Float64(ForwardDiff.value(p.I0))
    mu_f = Float64(ForwardDiff.value(p.mu_nat))
    Lam_f = Float64(ForwardDiff.value(p.Lambda_dem))
    samp_f = Float64(ForwardDiff.value(p.seasonal_amp))
    (isfinite(beta0_f) && beta0_f > 0.0 && isfinite(Npop_f) && Npop_f > 0.0 && isfinite(I0_f) && I0_f > 0.0) ||
        return -Inf, nothing

    tfgy, tape = Phylodynamics.solve_infection_age_tfgy_tape(
        p.kernel, beta0_f, Npop_f, I0_f, (t_start, t_end);
        h = p.h, n_age_bins = p.n_age_bins, res = p.res,
        mu_nat = mu_f, Lambda_dem = Lam_f, sis = p.sis,
        seasonal_amp = samp_f, seasonal_omega = p.seasonal_omega,
        seed_mode = p.seed_mode
    )
    traj = PhyloInference.to_demographic_trajectory(tfgy)
    nt = PhyloInference.ntips(tree)
    m = p.n_age_bins
    tip_times = Float64[tree.max_tip_date - tree.node_heights[i] for i in 1:nt]
    S = Phylodynamics._glct_tip_sample_states(tfgy, tip_times)

    K_grid = length(traj.heights)
    bar_Fs = Matrix{Float64}[zeros(Float64, m, m) for _ in 1:K_grid]
    bar_Gs = Matrix{Float64}[zeros(Float64, m, m) for _ in 1:K_grid]
    bar_Ys = Vector{Float64}[zeros(Float64, m) for _ in 1:K_grid]
    bar_S = zeros(Float64, nt, m)

    r_idx = PhyloInference.root_node(tree)
    g_root_before = grad_h[r_idx]
    ll = PhyloInference.structured_coalescent_reverse_adjoint!(
        grad_h, tree, S, traj;
        likelihood = p.likelihood,
        min_substeps = p.min_substeps,
        time_of_origin_boundary_condition = p.time_of_origin_boundary_condition,
        finite_sample_F = p.finite_sample_F,
        traj_F_bar = bar_Fs,
        traj_G_bar = bar_Gs,
        traj_Y_bar = bar_Ys,
        sample_states_bar = bar_S
    )
    isfinite(ll) || return -Inf, nothing

    if m > 1
        Phylodynamics._glct_tip_sample_states_vjp!(bar_Ys, tfgy, tip_times, bar_S)
    end
    adj = Phylodynamics.solve_infection_age_tfgy_vjp(tape, bar_Fs, bar_Gs, bar_Ys)

    if p.t0 >= tree.max_tip_date && PhyloInference.root_height(tree) > 0.8
        eps_r = 1e-5
        tr_p = copy(tree); tr_p.node_heights[r_idx] += eps_r; PhyloInference.sync_branch_lengths!(tr_p)
        tr_m = copy(tree); tr_m.node_heights[r_idx] -= eps_r; PhyloInference.sync_branch_lengths!(tr_m)
        lp_r = PhyloInference.tree_logpdf(p, tr_p)
        lm_r = PhyloInference.tree_logpdf(p, tr_m)
        if isfinite(lp_r) && isfinite(lm_r)
            grad_h[r_idx] = g_root_before + (lp_r - lm_r) / (2.0 * eps_r)
        end
    end
    return ll, adj
end

# ------------------------------------------------------------------------------
# ReactionNetworkCoalescentPrior: Symbolic Catalyst.jl -> ODEStructuredCoalescentPrior
# with Automatic Single-Pass Discrete Reverse-Mode RK4 + SC Full Adjoint!
# ------------------------------------------------------------------------------

const _RXN_ODE_COMPILE_CACHE = IdDict{Any, Phylodynamics.CompiledReactionNetworkODE}()

function PhyloInference.ReactionNetworkCoalescentPrior(
    compiled::Phylodynamics.CompiledReactionNetworkODE,
    u0,
    params;
    t0::Real = 0.0,
    t1::Union{Nothing, Real} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    nsteps::Int = 200,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Real = 2.0,
    min_y::Real = 1e-6,
    time_of_origin_boundary_condition::Bool = false
)
    return PhyloInference.ODEStructuredCoalescentPrior(
        compiled.ode_rhs!, u0, compiled.fgy_fn, params;
        t0 = t0, t1 = t1, m = compiled.m, demes = compiled.demes,
        tip_states = tip_states, sample_states = sample_states,
        nsteps = nsteps, likelihood = likelihood, min_substeps = min_substeps,
        step_size_res = step_size_res, min_y = min_y,
        time_of_origin_boundary_condition = time_of_origin_boundary_condition
    )
end

function PhyloInference.ReactionNetworkCoalescentPrior(
    rs,
    infected_species::AbstractVector,
    u0,
    params;
    t0::Real = 0.0,
    t1::Union{Nothing, Real} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sample_states::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    nsteps::Int = 200,
    likelihood::Symbol = :PL2,
    min_substeps::Int = 4,
    step_size_res::Real = 2.0,
    min_y::Real = 1e-6,
    time_of_origin_boundary_condition::Bool = false
)
    key = (rs, Tuple(infected_species))
    compiled = get!(_RXN_ODE_COMPILE_CACHE, key) do
        Phylodynamics.compile_reaction_network_ode(rs, infected_species)
    end
    return PhyloInference.ReactionNetworkCoalescentPrior(
        compiled, u0, params;
        t0 = t0, t1 = t1, tip_states = tip_states, sample_states = sample_states,
        nsteps = nsteps, likelihood = likelihood, min_substeps = min_substeps,
        step_size_res = step_size_res, min_y = min_y,
        time_of_origin_boundary_condition = time_of_origin_boundary_condition
    )
end

function PhyloInference.tree_prior_adjoint_surrogate(
    adj::Phylodynamics.InfectionAgeAdjointGrad,
    p::_InfectionAgeCoalescentPrior{K, T}
) where {K, T<:Real}
    s = adj.bar_beta0 * p.beta0 + adj.bar_N_pop * p.N_pop + adj.bar_I0 * p.I0 +
        adj.bar_mu_nat * p.mu_nat + adj.bar_Lambda_dem * p.Lambda_dem +
        adj.bar_seasonal_amp * p.seasonal_amp
    s1 = p.kernel.survival(0.5 * adj.dt_eff)
    b1 = p.kernel.beta_rel(0.5 * adj.dt_eff)
    if !(s1 isa Float64) || !(b1 isa Float64)
        S_surv_d, b_rel_d = Phylodynamics._eval_kernel_uniform_grid(p.kernel, adj.M, adj.dt_eff)
        TK = promote_type(typeof(s), eltype(S_surv_d), eltype(b_rel_d))
        acc = TK(s)
        @inbounds for k in 1:adj.M
            acc += adj.bar_S_surv[k] * S_surv_d[k] + adj.bar_b_rel[k] * b_rel_d[k]
        end
        return acc
    end
    return s
end

# ------------------------------------------------------------------------------
# 11. ReactionNetworkMTBDPrior: Single-Pass Discrete RK4 + Event-Slab Semigroup
#     Reverse-Mode Full Adjoint for Nonlinear Compartmental MTBD Inference!
# ------------------------------------------------------------------------------

struct _ReactionNetworkMTBDPrior{F1, F2, U, P, T<:Real} <: PhyloInference.AbstractTreePrior
    ode_rhs!::F1
    fgyd_fn::F2
    u0::U
    params::P
    psi::Vector{T}
    mu::Union{Nothing, Vector{T}}
    rho::Vector{T}
    root_prior::Vector{T}
    origin::Union{Nothing, T}
    m::Int
    demes::Vector{String}
    tip_states::Union{Nothing, Vector{Int}}
    t0::Float64
    t1::Union{Nothing, Float64}
    nsteps::Int
    oriented::Bool
    condition_survival::Bool
    condition_crown_survival::Bool
    contemporaneous_tol::Float64
    use_rho_at_tips::Bool
    min_y::Float64
end

struct _ReactionNetworkMTBDAdjoint
    t0::Float64
    t1::Float64
    nsteps::Int
    d::Int
    m::Int
    U_tape::Matrix{Float64}
    U2_tape::Matrix{Float64}
    U3_tape::Matrix{Float64}
    U4_tape::Matrix{Float64}
    K1_bar::Matrix{Float64}
    K2_bar::Matrix{Float64}
    K3_bar::Matrix{Float64}
    K4_bar::Matrix{Float64}
    u0_bar::Vector{Float64}
    nl_grad::Phylodynamics.NLMTBDAdjointGrad
end

PhyloInference.supports_ad_params(::_ReactionNetworkMTBDPrior) = true
PhyloInference.supports_tree_hmc(::_ReactionNetworkMTBDPrior) = true
PhyloInference.supports_tree_prior_adjoint(::_ReactionNetworkMTBDPrior) = true

"""
    ReactionNetworkMTBDPrior(rs, infected_species, u0, params, psi;
                             mu = nothing, rho = nothing, root_prior = nothing,
                             origin = nothing, t0 = 0.0, t1 = nothing,
                             tip_states = nothing, nsteps = 150,
                             oriented = false, condition_survival = false,
                             condition_crown_survival = false,
                             contemporaneous_tol = 1e-9, use_rho_at_tips = true,
                             min_y = 1e-6)
    ReactionNetworkMTBDPrior(compiled::CompiledReactionNetworkODE, u0, params, psi; ...)

Single-pass `Float64` reverse-mode full-adjoint nonlinear compartmental MTBD tree prior
compiled directly from any `Catalyst.@reaction_network` (or `CompiledReactionNetworkODE`).
Couples a discrete 4-stage RK4 ODE reverse sweep with the Event-Slab Semigroup
time-inhomogeneous MTBD reverse adjoint to differentiate through nonlinear `(F, G, Y, D)`
trajectories into all reaction-rate parameters, initial conditions `u0`, sampling rates
`psi`/`rho`, `root_prior`, `origin`, and internal node heights in ONE pass.

When `mu === nothing` (default), per-lineage natural removal rates `μ_i(s) = D_i(s)/Y_i(s)`
are extracted automatically from the reaction network's `:removal` reactions.
"""
function PhyloInference.ReactionNetworkMTBDPrior(
    compiled::Phylodynamics.CompiledReactionNetworkODE,
    u0,
    params,
    psi::AbstractVector{<:Real};
    mu::Union{Nothing, AbstractVector{<:Real}} = nothing,
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior::Union{Nothing, AbstractVector{<:Real}} = nothing,
    origin::Union{Nothing, Real} = nothing,
    t0::Real = 0.0,
    t1::Union{Nothing, Real} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    nsteps::Int = 150,
    oriented::Bool = false,
    condition_survival::Bool = false,
    condition_crown_survival::Bool = false,
    contemporaneous_tol::Real = 1e-9,
    use_rho_at_tips::Bool = true,
    min_y::Real = 1e-6
)
    m = compiled.m
    length(psi) == m || throw(DimensionMismatch("psi must have length $m (got $(length(psi)))"))
    mu !== nothing && (length(mu) == m || throw(DimensionMismatch("mu must have length $m")))
    rho !== nothing && (length(rho) == m || throw(DimensionMismatch("rho must have length $m")))
    root_prior !== nothing && (length(root_prior) == m || throw(DimensionMismatch("root_prior must have length $m")))

    T = promote_type(Float64, eltype(psi))
    mu !== nothing && (T = promote_type(T, eltype(mu)))
    rho !== nothing && (T = promote_type(T, eltype(rho)))
    root_prior !== nothing && (T = promote_type(T, eltype(root_prior)))
    origin !== nothing && (T = promote_type(T, typeof(origin)))

    psi_v = Vector{T}(collect(psi))
    mu_v = mu === nothing ? nothing : Vector{T}(collect(mu))
    rho_v = rho === nothing ? zeros(T, m) : Vector{T}(collect(rho))
    rp_v = root_prior === nothing ? fill(T(1.0 / m), m) : Vector{T}(collect(root_prior))
    orig_v = origin === nothing ? nothing : T(origin)
    ts_v = tip_states === nothing ? nothing : Int.(collect(tip_states))
    t1_v = t1 === nothing ? nothing : Float64(t1)

    return _ReactionNetworkMTBDPrior(
        compiled.ode_rhs!, compiled.fgyd_fn, u0, params,
        psi_v, mu_v, rho_v, rp_v, orig_v,
        m, copy(compiled.demes), ts_v,
        Float64(t0), t1_v, nsteps,
        oriented, condition_survival, condition_crown_survival,
        Float64(contemporaneous_tol), use_rho_at_tips, Float64(min_y)
    )
end

function PhyloInference.ReactionNetworkMTBDPrior(
    rs,
    infected_species::AbstractVector,
    u0,
    params,
    psi::AbstractVector{<:Real};
    kwargs...
)
    key = (rs, Tuple(infected_species))
    compiled = get!(_RXN_ODE_COMPILE_CACHE, key) do
        Phylodynamics.compile_reaction_network_ode(rs, infected_species)
    end
    return PhyloInference.ReactionNetworkMTBDPrior(compiled, u0, params, psi; kwargs...)
end

function _solve_fgyd_ode_generic(
    ode_rhs!::F1,
    fgyd_fn::F2,
    u0_raw,
    t0::Float64,
    t1::Float64,
    params;
    m::Int,
    nsteps::Int
) where {F1, F2}
    T = promote_type(Float64, PhyloInference._param_eltype(params), PhyloInference._param_eltype(u0_raw))
    d = length(u0_raw)
    dt = (t1 - t0) / nsteps
    half_dt = T(0.5 * dt)
    sixth_dt = T(dt / 6.0)
    dt_T = T(dt)
    K = nsteps + 1

    u = T[T(v) for v in u0_raw]
    k1 = Vector{T}(undef, d); k2 = Vector{T}(undef, d)
    k3 = Vector{T}(undef, d); k4 = Vector{T}(undef, d)
    utmp = Vector{T}(undef, d)

    heights_grid = Vector{Float64}(undef, K)
    Fs = Vector{Matrix{T}}(undef, K)
    Gs = Vector{Matrix{T}}(undef, K)
    Ys = Vector{Vector{T}}(undef, K)
    Ds = Vector{Vector{T}}(undef, K)

    @inline function _rec!(fwd_idx::Int, u_cur, t_cur::Float64)
        bwd_idx = K - fwd_idx + 1
        heights_grid[bwd_idx] = max(0.0, t1 - t_cur)
        F_r, G_r, Y_r, D_r = fgyd_fn(u_cur, params, t_cur)
        F_mat = Matrix{T}(undef, m, m); G_mat = Matrix{T}(undef, m, m)
        Y_vec = Vector{T}(undef, m); D_vec = Vector{T}(undef, m)
        @inbounds for j in 1:m
            Y_vec[j] = T(Y_r[j]); D_vec[j] = T(D_r[j])
            for i in 1:m
                F_mat[i, j] = T(F_r[i, j]); G_mat[i, j] = T(G_r[i, j])
            end
        end
        Fs[bwd_idx] = F_mat; Gs[bwd_idx] = G_mat; Ys[bwd_idx] = Y_vec; Ds[bwd_idx] = D_vec
        return nothing
    end

    _rec!(1, u, t0)
    for step in 1:nsteps
        t_cur = t0 + (step - 1) * dt
        t_mid = t_cur + 0.5 * dt
        t_nxt = t0 + step * dt
        ode_rhs!(k1, u, params, t_cur)
        @inbounds for i in 1:d; utmp[i] = u[i] + half_dt * k1[i]; end
        ode_rhs!(k2, utmp, params, t_mid)
        @inbounds for i in 1:d; utmp[i] = u[i] + half_dt * k2[i]; end
        ode_rhs!(k3, utmp, params, t_mid)
        @inbounds for i in 1:d; utmp[i] = u[i] + dt_T * k3[i]; end
        ode_rhs!(k4, utmp, params, t_nxt)
        @inbounds for i in 1:d
            u[i] = u[i] + sixth_dt * (k1[i] + T(2.0) * k2[i] + T(2.0) * k3[i] + k4[i])
        end
        _rec!(step + 1, u, t_nxt)
    end
    heights_grid[1] = 0.0
    return heights_grid, Fs, Gs, Ys, Ds
end

function _solve_fgyd_ode_with_tape(
    ode_rhs!::F1,
    fgyd_fn::F2,
    u0_f::Vector{Float64},
    t0::Float64,
    t1::Float64,
    params_f;
    m::Int,
    nsteps::Int
) where {F1, F2}
    d = length(u0_f)
    dt = (t1 - t0) / nsteps
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    K = nsteps + 1

    u = copy(u0_f)
    k1 = Vector{Float64}(undef, d); k2 = Vector{Float64}(undef, d)
    k3 = Vector{Float64}(undef, d); k4 = Vector{Float64}(undef, d)
    utmp = Vector{Float64}(undef, d)

    U_tape = Matrix{Float64}(undef, d, K)
    U2_tape = Matrix{Float64}(undef, d, nsteps)
    U3_tape = Matrix{Float64}(undef, d, nsteps)
    U4_tape = Matrix{Float64}(undef, d, nsteps)

    heights_grid = Vector{Float64}(undef, K)
    Fs = Vector{Matrix{Float64}}(undef, K)
    Gs = Vector{Matrix{Float64}}(undef, K)
    Ys = Vector{Vector{Float64}}(undef, K)
    Ds = Vector{Vector{Float64}}(undef, K)

    @inline function _rec!(fwd_idx::Int, u_cur::Vector{Float64}, t_cur::Float64)
        bwd_idx = K - fwd_idx + 1
        heights_grid[bwd_idx] = max(0.0, t1 - t_cur)
        @inbounds for i in 1:d; U_tape[i, fwd_idx] = u_cur[i]; end
        F_r, G_r, Y_r, D_r = fgyd_fn(u_cur, params_f, t_cur)
        F_mat = Matrix{Float64}(undef, m, m); G_mat = Matrix{Float64}(undef, m, m)
        Y_vec = Vector{Float64}(undef, m); D_vec = Vector{Float64}(undef, m)
        @inbounds for j in 1:m
            Y_vec[j] = Float64(Y_r[j]); D_vec[j] = Float64(D_r[j])
            for i in 1:m
                F_mat[i, j] = Float64(F_r[i, j]); G_mat[i, j] = Float64(G_r[i, j])
            end
        end
        Fs[bwd_idx] = F_mat; Gs[bwd_idx] = G_mat; Ys[bwd_idx] = Y_vec; Ds[bwd_idx] = D_vec
        return nothing
    end

    _rec!(1, u, t0)
    for step in 1:nsteps
        t_cur = t0 + (step - 1) * dt
        t_mid = t_cur + half_dt
        t_nxt = t0 + step * dt
        ode_rhs!(k1, u, params_f, t_cur)
        @inbounds for i in 1:d
            v2 = u[i] + half_dt * k1[i]; utmp[i] = v2; U2_tape[i, step] = v2
        end
        ode_rhs!(k2, utmp, params_f, t_mid)
        @inbounds for i in 1:d
            v3 = u[i] + half_dt * k2[i]; utmp[i] = v3; U3_tape[i, step] = v3
        end
        ode_rhs!(k3, utmp, params_f, t_mid)
        @inbounds for i in 1:d
            v4 = u[i] + dt * k3[i]; utmp[i] = v4; U4_tape[i, step] = v4
        end
        ode_rhs!(k4, utmp, params_f, t_nxt)
        @inbounds for i in 1:d
            u[i] = u[i] + sixth_dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        end
        _rec!(step + 1, u, t_nxt)
    end
    heights_grid[1] = 0.0
    return heights_grid, Fs, Gs, Ys, Ds, U_tape, U2_tape, U3_tape, U4_tape
end

function PhyloInference.tree_logpdf(p::_ReactionNetworkMTBDPrior, tree::PhyloInference.TimeTree)
    u0_raw = p.u0 isa Function ? p.u0(p.params) : p.u0
    T = promote_type(Float64, PhyloInference._param_eltype(p.params), PhyloInference._param_eltype(u0_raw), eltype(p.psi))
    PhyloInference.is_valid_timetree(tree) || return T(-Inf)
    t_end = Float64(p.t1 === nothing ? tree.max_tip_date : p.t1)
    t_start = Float64(p.t0 < t_end ? p.t0 : (t_end - max(PhyloInference.root_height(tree) * 1.25, 1.0)))
    t_end > t_start || return T(-Inf)

    heights_grid, Fs, Gs, Ys, Ds = _solve_fgyd_ode_generic(
        p.ode_rhs!, p.fgyd_fn, u0_raw, t_start, t_end, p.params;
        m = p.m, nsteps = p.nsteps
    )
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.demes, 1)
    return Phylodynamics.nlmtbd_tfgy_loglik_arrays(
        tree.parent, tree.children, tree.node_heights, t_states,
        heights_grid, Fs, Gs, Ys, p.psi;
        Ds = p.mu === nothing ? Ds : nothing,
        mu = p.mu,
        rho = p.rho,
        root_prior = p.root_prior,
        origin = p.origin,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        condition_crown_survival = p.condition_crown_survival,
        contemporaneous_tol = p.contemporaneous_tol,
        use_rho_at_tips = p.use_rho_at_tips,
        min_y = p.min_y
    )
end

function PhyloInference.tree_logpdf_and_full_adjoint!(
    grad_h::AbstractVector{Float64},
    p::_ReactionNetworkMTBDPrior,
    tree::PhyloInference.TimeTree
)
    PhyloInference.is_valid_timetree(tree) || return -Inf, nothing
    t_end = Float64(p.t1 === nothing ? tree.max_tip_date : p.t1)
    t_start = Float64(p.t0 < t_end ? p.t0 : (t_end - max(PhyloInference.root_height(tree) * 1.25, 1.0)))
    t_end > t_start || return -Inf, nothing

    params_f = PhyloInference._strip_dual_params(p.params)
    u0_raw = p.u0 isa Function ? p.u0(params_f) : p.u0
    u0_f = Float64[Float64(ForwardDiff.value(v)) for v in u0_raw]
    psi_f = Float64[Float64(ForwardDiff.value(v)) for v in p.psi]
    mu_f = p.mu === nothing ? nothing : Float64[Float64(ForwardDiff.value(v)) for v in p.mu]
    rho_f = Float64[Float64(ForwardDiff.value(v)) for v in p.rho]
    rp_f = Float64[Float64(ForwardDiff.value(v)) for v in p.root_prior]
    orig_f = p.origin === nothing ? nothing : Float64(ForwardDiff.value(p.origin))

    d = length(u0_f)
    m = p.m
    nsteps = p.nsteps
    K = nsteps + 1

    heights_grid, Fs, Gs, Ys, Ds, U_tape, U2_tape, U3_tape, U4_tape = _solve_fgyd_ode_with_tape(
        p.ode_rhs!, p.fgyd_fn, u0_f, t_start, t_end, params_f;
        m = m, nsteps = nsteps
    )
    t_states = _resolve_tip_states_from_timetree(tree, p.tip_states, p.demes, 1)

    r_idx = PhyloInference.root_node(tree)
    g_root_before = grad_h[r_idx]
    ll, nl_grad = Phylodynamics.nlmtbd_tfgy_loglik_and_full_grad!(
        grad_h, tree.parent, tree.children, tree.node_heights, t_states,
        heights_grid, Fs, Gs, Ys, psi_f;
        Ds = mu_f === nothing ? Ds : nothing,
        mu = mu_f,
        rho = rho_f,
        root_prior = rp_f,
        origin = orig_f,
        oriented = p.oriented,
        condition_survival = p.condition_survival,
        condition_crown_survival = p.condition_crown_survival,
        contemporaneous_tol = p.contemporaneous_tol,
        use_rho_at_tips = p.use_rho_at_tips,
        min_y = p.min_y
    )
    (isfinite(ll) && nl_grad !== nothing) || return -Inf, nothing

    if p.t0 >= t_end && PhyloInference.root_height(tree) > 0.8
        eps_r = 1e-5
        tr_p = copy(tree); tr_p.node_heights[r_idx] += eps_r; PhyloInference.sync_branch_lengths!(tr_p)
        tr_m = copy(tree); tr_m.node_heights[r_idx] -= eps_r; PhyloInference.sync_branch_lengths!(tr_m)
        p_tmp = _ReactionNetworkMTBDPrior(
            p.ode_rhs!, p.fgyd_fn, u0_f, params_f, psi_f, mu_f, rho_f, rp_f, orig_f,
            m, p.demes, p.tip_states, p.t0, p.t1, nsteps,
            p.oriented, p.condition_survival, p.condition_crown_survival,
            p.contemporaneous_tol, p.use_rho_at_tips, p.min_y
        )
        lp_r = PhyloInference.tree_logpdf(p_tmp, tr_p)
        lm_r = PhyloInference.tree_logpdf(p_tmp, tr_m)
        if isfinite(lp_r) && isfinite(lm_r)
            grad_h[r_idx] = g_root_before + (lp_r - lm_r) / (2.0 * eps_r)
        end
    end

    # Discrete reverse-mode RK4 adjoint sweep pulling (traj_F_bar, traj_G_bar, traj_Y_bar, traj_D_bar)
    # back into u0_bar and RK4 stage sensitivities K1_bar..K4_bar!
    dt = (t_end - t_start) / nsteps
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    third_dt = dt / 3.0

    K1_bar = Matrix{Float64}(undef, d, nsteps)
    K2_bar = Matrix{Float64}(undef, d, nsteps)
    K3_bar = Matrix{Float64}(undef, d, nsteps)
    K4_bar = Matrix{Float64}(undef, d, nsteps)
    u_bar = zeros(Float64, d)

    ode_rhs! = p.ode_rhs!
    fgyd_fn = p.fgyd_fn
    use_D = (mu_f === nothing)
    traj_F_bar = nl_grad.traj_F_bar
    traj_G_bar = nl_grad.traj_G_bar
    traj_Y_bar = nl_grad.traj_Y_bar
    traj_D_bar = nl_grad.traj_D_bar

    u_stage = Vector{Float64}(undef, d)
    k1b = Vector{Float64}(undef, d); k2b = Vector{Float64}(undef, d)
    k3b = Vector{Float64}(undef, d); k4b = Vector{Float64}(undef, d)
    g_fgyd_u = Vector{Float64}(undef, d)
    g_rhs_u = Vector{Float64}(undef, d)

    function _acc_fgyd_u_bar!(ub::Vector{Float64}, u_pt::Vector{Float64}, t_cur::Float64, bwd_idx::Int)
        Fb = traj_F_bar[bwd_idx]; Gb = traj_G_bar[bwd_idx]
        Yb = traj_Y_bar[bwd_idx]; Db = traj_D_bar[bwd_idx]
        any_nz = false
        @inbounds for i in 1:m
            (Yb[i] != 0.0 || (use_D && Db[i] != 0.0)) && (any_nz = true; break)
            for j in 1:m
                (Fb[i, j] != 0.0 || Gb[i, j] != 0.0) && (any_nz = true; break)
            end
            any_nz && break
        end
        any_nz || return nothing
        f_fgyd = uv -> begin
            F_r, G_r, Y_r, D_r = fgyd_fn(uv, params_f, t_cur)
            acc = zero(eltype(uv))
            @inbounds for j in 1:m
                acc += Yb[j] * Y_r[j]
                use_D && (acc += Db[j] * D_r[j])
                for i in 1:m
                    acc += Fb[i, j] * F_r[i, j] + Gb[i, j] * G_r[i, j]
                end
            end
            return acc
        end
        ForwardDiff.gradient!(g_fgyd_u, f_fgyd, u_pt)
        @inbounds for i in 1:d; ub[i] += g_fgyd_u[i]; end
        return nothing
    end

    function _rhs_vjp_u!(out::Vector{Float64}, u_pt::Vector{Float64}, v_bar::Vector{Float64}, t_cur::Float64)
        f_rhs = uv -> begin
            du_v = Vector{eltype(uv)}(undef, d)
            ode_rhs!(du_v, uv, params_f, t_cur)
            acc = zero(eltype(uv))
            @inbounds for i in 1:d; acc += v_bar[i] * du_v[i]; end
            return acc
        end
        ForwardDiff.gradient!(out, f_rhs, u_pt)
        return out
    end

    @inbounds for i in 1:d; u_stage[i] = U_tape[i, K]; end
    _acc_fgyd_u_bar!(u_bar, u_stage, t_end, 1)

    for step in nsteps:-1:1
        t_cur = t_start + (step - 1) * dt
        t_mid = t_cur + half_dt
        t_nxt = t_start + step * dt

        @inbounds for i in 1:d
            k4b[i] = sixth_dt * u_bar[i]; K4_bar[i, step] = k4b[i]; u_stage[i] = U4_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k4b, t_nxt)
        u4_bar = copy(g_rhs_u)

        @inbounds for i in 1:d
            k3b[i] = third_dt * u_bar[i] + dt * u4_bar[i]; K3_bar[i, step] = k3b[i]; u_stage[i] = U3_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k3b, t_mid)
        u3_bar = copy(g_rhs_u)

        @inbounds for i in 1:d
            k2b[i] = third_dt * u_bar[i] + half_dt * u3_bar[i]; K2_bar[i, step] = k2b[i]; u_stage[i] = U2_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k2b, t_mid)
        u2_bar = copy(g_rhs_u)

        @inbounds for i in 1:d
            k1b[i] = sixth_dt * u_bar[i] + half_dt * u2_bar[i]; K1_bar[i, step] = k1b[i]; u_stage[i] = U_tape[i, step]
        end
        _rhs_vjp_u!(g_rhs_u, u_stage, k1b, t_cur)

        @inbounds for i in 1:d
            u_bar[i] += g_rhs_u[i] + u2_bar[i] + u3_bar[i] + u4_bar[i]
        end
        _acc_fgyd_u_bar!(u_bar, u_stage, t_cur, K - step + 1)
    end

    adj = _ReactionNetworkMTBDAdjoint(
        t_start, t_end, nsteps, d, m,
        U_tape, U2_tape, U3_tape, U4_tape,
        K1_bar, K2_bar, K3_bar, K4_bar,
        u_bar, nl_grad
    )
    return ll, adj
end

function PhyloInference.tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::_ReactionNetworkMTBDPrior,
    tree::PhyloInference.TimeTree
)::Float64
    ll, _ = PhyloInference.tree_logpdf_and_full_adjoint!(grad_h, p, tree)
    return ll
end

function PhyloInference.tree_prior_adjoint_surrogate(
    adj::_ReactionNetworkMTBDAdjoint,
    p::_ReactionNetworkMTBDPrior
)
    params_p = p.params
    u0_raw = p.u0 isa Function ? p.u0(params_p) : p.u0
    T = promote_type(
        Float64,
        PhyloInference._param_eltype(params_p),
        PhyloInference._param_eltype(u0_raw),
        eltype(p.psi),
        eltype(p.rho),
        eltype(p.root_prior)
    )
    p.mu !== nothing && (T = promote_type(T, eltype(p.mu)))
    p.origin !== nothing && (T = promote_type(T, typeof(p.origin)))

    d = adj.d; m = adj.m; nsteps = adj.nsteps; K = nsteps + 1
    dt = (adj.t1 - adj.t0) / nsteps
    half_dt = 0.5 * dt
    nl = adj.nl_grad
    use_D = (p.mu === nothing)

    s = zero(T)
    # 1. Initial condition sensitivity ⟨u0_bar, u0⟩
    @inbounds for i in 1:d; s += adj.u0_bar[i] * T(u0_raw[i]); end

    # 2. Direct parameter sensitivity in fgyd_fn(u_tape, params, t_j)
    fgyd_fn = p.fgyd_fn
    u_pt = Vector{Float64}(undef, d)
    for fwd_idx in 1:K
        bwd_idx = K - fwd_idx + 1
        Fb = nl.traj_F_bar[bwd_idx]; Gb = nl.traj_G_bar[bwd_idx]
        Yb = nl.traj_Y_bar[bwd_idx]; Db = nl.traj_D_bar[bwd_idx]
        any_nz = false
        @inbounds for i in 1:m
            (Yb[i] != 0.0 || (use_D && Db[i] != 0.0)) && (any_nz = true; break)
            for j in 1:m
                (Fb[i, j] != 0.0 || Gb[i, j] != 0.0) && (any_nz = true; break)
            end
            any_nz && break
        end
        any_nz || continue
        @inbounds for i in 1:d; u_pt[i] = adj.U_tape[i, fwd_idx]; end
        t_cur = adj.t0 + (fwd_idx - 1) * dt
        F_r, G_r, Y_r, D_r = fgyd_fn(u_pt, params_p, t_cur)
        @inbounds for j in 1:m
            s += Yb[j] * T(Y_r[j])
            use_D && (s += Db[j] * T(D_r[j]))
            for i in 1:m
                s += Fb[i, j] * T(F_r[i, j]) + Gb[i, j] * T(G_r[i, j])
            end
        end
    end

    # 3. Direct parameter sensitivity in RK4 stage RHS evaluations
    ode_rhs! = p.ode_rhs!
    du_buf = Vector{T}(undef, d)
    for step in 1:nsteps
        t_cur = adj.t0 + (step - 1) * dt
        t_mid = t_cur + half_dt
        t_nxt = adj.t0 + step * dt

        @inbounds for i in 1:d; u_pt[i] = adj.U_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_cur)
        @inbounds for i in 1:d; s += adj.K1_bar[i, step] * du_buf[i]; end

        @inbounds for i in 1:d; u_pt[i] = adj.U2_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_mid)
        @inbounds for i in 1:d; s += adj.K2_bar[i, step] * du_buf[i]; end

        @inbounds for i in 1:d; u_pt[i] = adj.U3_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_mid)
        @inbounds for i in 1:d; s += adj.K3_bar[i, step] * du_buf[i]; end

        @inbounds for i in 1:d; u_pt[i] = adj.U4_tape[i, step]; end
        ode_rhs!(du_buf, u_pt, params_p, t_nxt)
        @inbounds for i in 1:d; s += adj.K4_bar[i, step] * du_buf[i]; end
    end

    # 4. Direct MTBD sampling / removal / root-prior / origin sensitivities
    @inbounds for i in 1:m
        s += nl.g_psi[i] * T(p.psi[i])
        s += nl.g_rho[i] * T(p.rho[i])
        s += nl.g_root_prior[i] * T(p.root_prior[i])
        p.mu !== nothing && (s += nl.g_mu[i] * T(p.mu[i]))
    end
    if p.origin !== nothing
        s += nl.g_origin * T(p.origin)
    end
    return s
end

end # module PhyloInferencePhylodynamicsExt
