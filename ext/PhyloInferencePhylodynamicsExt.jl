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

"""
    Phylodynamics.mgp_tree(tree::TimeTree; t0 = nothing, tf = nothing, root_stem = true,
                           tip_states = nothing, use_tip_states = false,
                           deme_names = String[]) -> Phylodynamics.MGPTree

Convert a `PhyloInference.TimeTree` directly into a forward-in-time
`Phylodynamics.MGPTree` for stochastic particle filtering (`run_rb_pf`, `run_cpm_pmmh`,
`run_mif2`, `lbdp_exact`).
"""
function Phylodynamics.mgp_tree(
    tree::PhyloInference.TimeTree;
    t0::Union{Nothing, Real} = nothing,
    tf::Union{Nothing, Real} = nothing,
    root_stem::Bool = true,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    use_tip_states::Bool = false,
    deme_names::AbstractVector{<:AbstractString} = String[]
)
    dnames = String.(collect(deme_names))
    pt = Phylodynamics.PhyloTree(
        tree;
        tip_states = tip_states,
        demes = isempty(dnames) ? nothing : dnames
    )
    t_root = tree.max_tip_date - PhyloInference.root_height(tree)
    t0_val = t0 === nothing ? t_root : Float64(t0)
    tf_val = tf === nothing ? tree.max_tip_date : Float64(tf)
    use_st = use_tip_states || tip_states !== nothing || !isempty(dnames)
    return Phylodynamics.mgp_tree(
        pt;
        t0 = t0_val,
        tf = tf_val,
        root_stem = root_stem,
        use_tip_states = use_st,
        deme_names = dnames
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

end # module PhyloInferencePhylodynamicsExt
