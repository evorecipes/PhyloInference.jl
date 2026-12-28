# ==============================================================================
# src/inference/mcmc.jl
# Hybrid Bayesian MCMC + HMC/NUTS engine implementing `AbstractMCMC.jl`.
# Combines BEAST/RevBayes phylogenetic tree topology moves with optional
# NUTS / HMC continuous+height/branch block updates and automatic operator
# schedule construction from `ModelDAG`.
# ==============================================================================

"""
    PhyloPosterior

Posterior MCMC sample container storing parameter traces, tree traces,
log-density traces, and operator acceptance statistics.
"""
struct PhyloPosterior
    iterations::Vector{Int}
    logprior::Vector{Float64}
    loglikelihood::Vector{Float64}
    logjoint::Vector{Float64}
    params::Dict{Symbol, Vector{Any}}
    trees::Dict{Symbol, Vector{AbstractPhyloTree}}
    operator_stats::Vector{Tuple{String, OperatorStats}}
end

Distributions.nsamples(p::PhyloPosterior) = length(p.iterations)

function trees(p::PhyloPosterior; name::Union{Nothing, Symbol} = nothing)
    isempty(p.trees) && return AbstractPhyloTree[]
    if name !== nothing
        return p.trees[name]
    end
    length(p.trees) == 1 && return first(values(p.trees))
    haskey(p.trees, :tree) && return p.trees[:tree]
    return first(values(p.trees))
end

function Base.show(io::IO, p::PhyloPosterior)
    print(io, "PhyloPosterior($(nsamples(p)) samples, params=$(collect(keys(p.params))), trees=$(collect(keys(p.trees))))")
end

"""
    PhyloMCMCSampler <: AbstractMCMC.AbstractSampler

Configurable Metropolis-within-Gibbs + HMC/NUTS hybrid sampler for [`ModelDAG`](@ref).
"""
struct PhyloMCMCSampler <: AbstractMCMC.AbstractSampler
    operators::Vector{AbstractPhyloOperator}
    burnin::Int
    thin::Int
end

"""
    default_operators(dag::ModelDAG; continuous_sampler::Symbol = :NUTS,
                      include_topology::Bool = true,
                      nuts_max_depth::Int = 5) -> Vector{AbstractPhyloOperator}

Construct a balanced phylogenetic operator schedule directly from `dag`:
- `continuous_sampler = :NUTS` (default): discrete tree topology operators +
  `NUTSOperator` over continuous parameters & branch lengths/node heights +
  `UpDownOperator` (when a clock rate and `TimeTree` are present).
- `continuous_sampler = :HMC`: fixed-trajectory HMC block + tree topology operators.
- `continuous_sampler = :MH`: pure Metropolis-within-Gibbs (BEAST-style tree,
  height, scale, slide, and Dirichlet simplex operators).
"""
function default_operators(
    dag::ModelDAG;
    continuous_sampler::Symbol = :NUTS,
    include_topology::Bool = true,
    nuts_max_depth::Int = 5,
    proposal_kernel::Symbol = :bactrian,
    locally_balanced::Bool = false,
    lb_surrogate::Symbol = :exact_local,
    lorentz_spr::Bool = false,
    lorentz_beta::Float64 = 2.5,
    lorentz_dim::Int = 4,
    lorentz_zanella_k::Int = 8,
    lorentz_full_fitch::Bool = false,
    lorentz_eps::Union{Nothing, Float64} = nothing,
    lorentz_height_sigma::Float64 = 0.0,
    lorentz_coord_rates::Bool = false,
    lorentz_weight::Union{Nothing, Float64} = nothing,
    avmvn::Bool = false,
    avmvn_tree::Bool = false,
    avmvn_weight::Float64 = 8.0,
    coord_hr_weight::Union{Nothing, Float64} = nothing,
    ucln_ncp::Bool = true,
    ucln_ncp_weight::Float64 = 6.0,
    ucln_hyper_block::Bool = true,
    ucln_hyper_weight::Float64 = 4.0,
    ucln_swap::Bool = true,
    ucln_subtree_coord::Bool = true,
    ucln_hmc::Bool = false,
    ucln_hmc_weight::Float64 = 4.0,
    ucln_hmc_leapfrog::Int = 4,
    ucln_joint_hmc::Bool = false,
    ucln_joint_hmc_weight::Float64 = 4.0,
    ucln_joint_hmc_leapfrog::Int = 4,
    skygrid_block::Bool = true,
    sc_block::Bool = true,
    sc_block_weight::Float64 = 16.0,
    sc_block_n_inner::Int = 5
)
    evaluate!(dag; force_full=true)
    use_bactrian = (proposal_kernel == :bactrian)
    ops = AbstractPhyloOperator[]
    t_names = tree_nodes(dag)
    c_names = continuous_nodes(dag)

    # Guard: dual-fidelity / non-HMC tree priors must use reversible MH operators (never NUTS/HMC)
    if continuous_sampler != :MH
        for tn in t_names
            dist = (dag.nodes[tn]::StochasticNode).last_dist
            if dist isa AbstractTreePrior && !supports_tree_hmc(dist)
                continuous_sampler = :MH
                break
            end
        end
    end

    # Helper: detect positive scalar rate nodes feeding StrictClock on tree `tn`
    # (works for both deterministic `clk := StrictClock(rate)` and inline `PhyloCTMC(...; clock = StrictClock(rate))`)
    function _strict_clock_rate_nodes_for_tree(tn::Symbol)::Vector{Symbol}
        found = Symbol[]
        tr_ctmcs = StochasticNode[]
        for dname in dag.descendants[tn]
            dnd = dag.nodes[dname]
            if dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC && dnd.last_dist.clock isa StrictClock
                push!(tr_ctmcs, dnd)
            end
        end
        isempty(tr_ctmcs) && return found
        for cn in c_names
            cnd = dag.nodes[cn]::StochasticNode
            (cnd.value isa Real && Float64(cnd.value) > 0.0) || continue
            matched = false
            for dname in dag.descendants[cn]
                if dag[dname] isa StrictClock
                    # Verify this StrictClock feeds one of tn's PhyloCTMCs
                    for ctmc_nd in tr_ctmcs
                        if dname in ctmc_nd.parents || ctmc_nd.name in dag.descendants[dname]
                            matched = true
                            break
                        end
                    end
                    matched && break
                end
            end
            if !matched
                # Check inline StrictClock(rate) inside PhyloCTMC
                for ctmc_nd in tr_ctmcs
                    if cn in ctmc_nd.parents || ctmc_nd.name in dag.descendants[cn]
                        r0 = (ctmc_nd.last_dist::PhyloCTMC).clock.rate
                        old_v = cnd.value
                        try
                            cnd.value = old_v * 1.001
                            # Refresh intermediate deterministic nodes between cn and ctmc_nd
                            saved_dets = Tuple{DeterministicNode, Any}[]
                            for dname in dag.descendants[cn]
                                dnd = dag.nodes[dname]
                                if dnd isa DeterministicNode
                                    push!(saved_dets, (dnd, dnd.value))
                                    dnd.value = dnd.fn(dag)
                                end
                            end
                            r1 = (ctmc_nd.dist_fn(dag)::PhyloCTMC).clock.rate
                            for (dnd, ov) in saved_dets
                                dnd.value = ov
                            end
                            if abs(r1 - r0) > 1e-12 * max(1.0, abs(r0))
                                matched = true
                            end
                        catch
                        finally
                            cnd.value = old_v
                        end
                        matched && break
                    end
                end
            end
            matched && push!(found, cn)
        end
        return found
    end

    # Detect relaxed clock branch_rates vector nodes (UCLN/UCED and AutocorrelatedBMClock) and coalescent pop-size / migration nodes
    relaxed_rate_nodes = Dict{Symbol, Symbol}()
    abm_rate_nodes = Dict{Symbol, Symbol}()
    pop_size_nodes = Dict{Symbol, Symbol}()
    sc_ne_up_nodes = Dict{Symbol, Vector{Symbol}}()
    sc_mig_down_nodes = Dict{Symbol, Vector{Symbol}}()
    for tn in t_names
        tnd = dag.nodes[tn]::StochasticNode
        if tnd.last_dist isa ConstantCoalescentPrior
            for p in tnd.parents
                if p in c_names && dag[p] isa Real
                    pop_size_nodes[tn] = p
                    break
                end
            end
        elseif tnd.last_dist isa IslandStructuredCoalescentPrior
            # Classify positive scalar parents of IslandStructuredCoalescentPrior into Ne (scale up) vs M (scale down)
            ne_ups = Symbol[]
            mig_downs = Symbol[]
            p0 = tnd.last_dist::IslandStructuredCoalescentPrior
            for p in tnd.parents
                (p in c_names && dag[p] isa Real && Float64(dag[p]) > 0.0) || continue
                pnd = dag.nodes[p]::StochasticNode
                old_v = pnd.value
                try
                    pnd.value = old_v * 1.001
                    p1 = tnd.dist_fn(dag)::IslandStructuredCoalescentPrior
                    if any(i -> abs(p1.Ne[i] - p0.Ne[i]) > 1e-12 * max(1.0, abs(p0.Ne[i])), eachindex(p0.Ne))
                        push!(ne_ups, p)
                    elseif any(i -> abs(p1.M[i] - p0.M[i]) > 1e-12 * max(1.0, abs(p0.M[i])), eachindex(p0.M))
                        push!(mig_downs, p)
                    end
                catch
                finally
                    pnd.value = old_v
                end
            end
            !isempty(ne_ups) && (sc_ne_up_nodes[tn] = ne_ups)
            !isempty(mig_downs) && (sc_mig_down_nodes[tn] = mig_downs)
        end
        for dname in dag.descendants[tn]
            dnd = dag.nodes[dname]
            if dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC && dnd.last_dist.clock isa UncorrelatedRelaxedClock
                for p in dnd.parents
                    if p in c_names && dag[p] isa AbstractVector{<:Real} && length(dag[p]) == ntotal_nodes(dag[tn]) &&
                       (dag.nodes[p].last_dist isa BranchRatePrior || dag[p] == dnd.last_dist.clock.branch_rates)
                        relaxed_rate_nodes[tn] = p
                        break
                    elseif dag[p] isa UncorrelatedRelaxedClock
                        for cp in dag.nodes[p].parents
                            if cp in c_names && dag[cp] isa AbstractVector{<:Real} && length(dag[cp]) == ntotal_nodes(dag[tn])
                                relaxed_rate_nodes[tn] = cp
                                break
                            end
                        end
                    end
                end
            elseif dnd isa StochasticNode && dnd.last_dist isa PhyloCTMC && dnd.last_dist.clock isa AutocorrelatedBMClock
                for p in dnd.parents
                    if p in c_names && dag[p] isa AbstractVector{<:Real} && length(dag[p]) == ntotal_nodes(dag[tn]) &&
                       (dag.nodes[p].last_dist isa AutocorrelatedBMClockPrior || dag[p] == dnd.last_dist.clock.branch_rates)
                        abm_rate_nodes[tn] = p
                        break
                    elseif dag[p] isa AutocorrelatedBMClock
                        for cp in dag.nodes[p].parents
                            if cp in c_names && dag[cp] isa AbstractVector{<:Real} && length(dag[cp]) == ntotal_nodes(dag[tn])
                                abm_rate_nodes[tn] = cp
                                break
                            end
                        end
                    end
                end
            end
        end
    end

    # 1. Tree topology (and height/branch for MH) operators
    for tn in t_names
        tr = dag[tn]
        if tr isa TimeTree
            nt = ntips(tr)
            if include_topology && nt >= 3
                if locally_balanced
                    push!(ops, InformedNarrowExchangeOperator(tn; surrogate=lb_surrogate, weight=max(12.0, 0.25 * nt)))
                else
                    push!(ops, NarrowExchangeOperator(tn; weight=max(12.0, 0.25 * nt)))
                end
                push!(ops, WideExchangeOperator(tn; weight=3.0))
                if use_bactrian
                    push!(ops, BactrianSubtreeSlideOperator(tn; sigma=max(0.15 * root_height(tr), 0.05), weight=max(12.0, 0.25 * nt)))
                else
                    push!(ops, SubtreeSlideOperator(tn; sigma=max(0.15 * root_height(tr), 0.05), weight=max(12.0, 0.25 * nt)))
                end
                if lorentz_spr && nt >= 4
                    lw = something(lorentz_weight, max(10.0, 0.15 * nt))
                    alns_found = SiteAlignment[]
                    for dname in dag.descendants[tn]
                        dnd = dag.nodes[dname]
                        if dnd isa StochasticNode && dnd.clamped
                            val = dnd.value
                            if val isa SiteAlignment
                                push!(alns_found, val)
                            elseif val isa PartitionedAlignment
                                append!(alns_found, val.partitions)
                            end
                        end
                    end
                    if !isempty(alns_found)
                        rn_opt = (lorentz_coord_rates && haskey(relaxed_rate_nodes, tn)) ? relaxed_rate_nodes[tn] : nothing
                        push!(ops, LorentzSPROperator(
                            tn, alns_found, tr;
                            dim=lorentz_dim, beta=(lorentz_full_fitch ? 0.0 : lorentz_beta),
                            eps_uniform=lorentz_eps,
                            zanella_k=(nt >= 6 ? lorentz_zanella_k : 0),
                            full_fitch=lorentz_full_fitch,
                            height_sigma_frac=lorentz_height_sigma,
                            rates_name=rn_opt,
                            weight=lw
                        ))
                    elseif lorentz_beta == 0.0
                        Z_dummy = zeros(Float64, lorentz_dim + 1, nt)
                        Z_dummy[1, :] .= 1.0
                        push!(ops, LorentzSPROperator(tn, Z_dummy; beta=0.0, weight=lw))
                    end
                end
            end
            if continuous_sampler == :MH
                if use_bactrian
                    push!(ops, BactrianNodeHeightOperator(tn; sigma=0.60, weight=max(12.0, 0.5 * nt)))
                    push!(ops, BactrianRootHeightScaleOperator(tn; delta=0.25, weight=3.0))
                    push!(ops, BactrianTreeScaleOperator(tn; delta=0.12, weight=3.0))
                    if haskey(relaxed_rate_nodes, tn)
                        chw = something(coord_hr_weight, max(8.0, 0.20 * nt))
                        chw > 0.0 && push!(ops, CoordinatedHeightRateOperator(tn, relaxed_rate_nodes[tn]; sigma=0.60, weight=chw))
                        if ucln_subtree_coord
                            push!(ops, CoordinatedSubtreeRateOperator(tn, relaxed_rate_nodes[tn]; delta=0.20, weight=max(6.0, 0.15 * nt)))
                        end
                    end
                else
                    push!(ops, NodeHeightOperator(tn; weight=max(12.0, 0.5 * nt)))
                    push!(ops, RootHeightScaleOperator(tn; delta=0.25, weight=3.0))
                    push!(ops, TreeScaleOperator(tn; delta=0.12, weight=3.0))
                end
            else
                push!(ops, use_bactrian ? BactrianTreeScaleOperator(tn; delta=0.10, weight=3.0) : TreeScaleOperator(tn; delta=0.10, weight=3.0))
            end
        elseif tr isa UnrootedTree
            if include_topology && ntips(tr) >= 4
                if locally_balanced
                    push!(ops, InformedUnrootedNNIOperator(tn; surrogate=lb_surrogate, weight=15.0))
                else
                    push!(ops, UnrootedNNIOperator(tn; weight=15.0))
                end
                if lorentz_spr
                    lw = something(lorentz_weight, max(10.0, 0.15 * ntips(tr)))
                    aln_u = nothing
                    for dname in dag.descendants[tn]
                        dnd = dag.nodes[dname]
                        if dnd isa StochasticNode && dnd.clamped && dnd.value isa SiteAlignment
                            aln_u = dnd.value
                            break
                        end
                    end
                    if aln_u !== nothing
                        push!(ops, UnrootedLorentzFitchSPROperator(
                            tn, aln_u, tr;
                            dim=lorentz_dim, beta=(lorentz_full_fitch ? 0.0 : lorentz_beta),
                            zanella_k=(ntips(tr) >= 5 ? lorentz_zanella_k : 0),
                            full_fitch=lorentz_full_fitch,
                            weight=lw
                        ))
                    end
                end
            end
            if continuous_sampler == :MH
                push!(ops, BranchLengthScaleOperator(tn; delta=0.30, weight=15.0))
                push!(ops, UnrootedTreeScaleOperator(tn; delta=0.12, weight=5.0))
            else
                push!(ops, UnrootedTreeScaleOperator(tn; delta=0.10, weight=3.0))
            end
        end
    end

    # 2. Continuous parameters & HMC/NUTS block
    if continuous_sampler == :NUTS || continuous_sampler == :HMC
        if !isempty(c_names) || !isempty(t_names)
            push!(ops, NUTSOperator(
                include_continuous = true,
                include_trees = true,
                use_nuts = (continuous_sampler == :NUTS),
                max_depth = nuts_max_depth,
                n_leapfrog = 4,
                step_size = 0.05,
                weight = 15.0
            ))
        end
        for tn in t_names
            if dag[tn] isa TimeTree
                for cn in _strict_clock_rate_nodes_for_tree(tn)
                    if use_bactrian
                        downs_u = vcat(Symbol[cn], get(sc_mig_down_nodes, tn, Symbol[]))
                        ups_u = vcat(pop_size_nodes === nothing ? Symbol[] : (haskey(pop_size_nodes, tn) ? Symbol[pop_size_nodes[tn]] : Symbol[]),
                                     get(sc_ne_up_nodes, tn, Symbol[]))
                        push!(ops, BactrianUpDownOperator(tn, downs_u, ups_u; delta=0.12, weight=6.0))
                    else
                        push!(ops, UpDownOperator(tn, cn; delta=0.12, weight=6.0))
                    end
                end
            end
        end
    elseif continuous_sampler == :NUTS_TREE
        if !isempty(t_names)
            push!(ops, NUTSOperator(
                include_continuous = false,
                include_trees = true,
                use_nuts = true,
                max_depth = nuts_max_depth,
                step_size = 0.08,
                weight = 3.0
            ))
        end
        for cn in c_names
            nd = dag.nodes[cn]::StochasticNode
            dist = nd.last_dist
            if dist isa Dirichlet
                push!(ops, SimplexDirichletOperator(cn; concentration=60.0, weight=12.0))
            elseif dist isa UnivariateDistribution
                lo = minimum(dist)
                if lo == 0.0 && isinf(maximum(dist))
                    push!(ops, use_bactrian ? BactrianScaleOperator(cn; delta=0.30, weight=12.0) : ScaleOperator(cn; delta=0.30, weight=12.0))
                else
                    push!(ops, use_bactrian ? BactrianSlideOperator(cn; width=0.15, weight=12.0) : SlideOperator(cn; width=0.15, weight=12.0))
                end
            end
        end
        for tn in t_names
            if dag[tn] isa TimeTree
                for cn in _strict_clock_rate_nodes_for_tree(tn)
                    if use_bactrian
                        downs_u = vcat(Symbol[cn], get(sc_mig_down_nodes, tn, Symbol[]))
                        ups_u = vcat(haskey(pop_size_nodes, tn) ? Symbol[pop_size_nodes[tn]] : Symbol[],
                                     get(sc_ne_up_nodes, tn, Symbol[]))
                        push!(ops, BactrianUpDownOperator(tn, downs_u, ups_u; delta=0.12, weight=14.0))
                    else
                        push!(ops, UpDownOperator(tn, cn; delta=0.12, weight=14.0))
                    end
                end
            end
        end
    elseif continuous_sampler == :MH
        max_nt = isempty(t_names) ? 4 : maximum(ntips(dag[tn]) for tn in t_names)
        scalar_w = max_nt >= 16 ? 2.5 : 5.0
        for cn in c_names
            nd = dag.nodes[cn]::StochasticNode
            dist = nd.last_dist
            if dist isa Dirichlet
                push!(ops, SimplexDirichletOperator(cn; concentration=60.0, weight=scalar_w))
            elseif dist isa UnivariateDistribution
                lo = minimum(dist)
                if lo == 0.0 && isinf(maximum(dist))
                    push!(ops, use_bactrian ? BactrianScaleOperator(cn; delta=0.30, weight=scalar_w) : ScaleOperator(cn; delta=0.30, weight=scalar_w))
                else
                    push!(ops, use_bactrian ? BactrianSlideOperator(cn; width=0.15, weight=scalar_w) : SlideOperator(cn; width=0.15, weight=scalar_w))
                end
            elseif dist isa BSSVSIndicatorPrior
                push!(ops, BitFlipOperator(cn; min_active = max(dist.min_active, dist.prob === nothing ? dist.offset : 0), weight = max(6.0, Float64(dist.n_routes))))
            elseif nd.value isa AbstractVector{<:Real}
                is_pos_vec = (dist isa BranchRatePrior) ||
                             (dist isa AutocorrelatedBMClockPrior) ||
                             (dist isa Distributions.Product && all(d -> minimum(d) >= 0.0, dist.v))
                skip_idx = if dist isa BranchRatePrior
                    dist.root_idx
                elseif dist isa AutocorrelatedBMClockPrior
                    root_node(dist.tree)
                else
                    0
                end
                tn_for_rate = nothing
                for (tn, rname) in relaxed_rate_nodes
                    if rname == cn
                        tn_for_rate = tn
                        skip_idx == 0 && (skip_idx = root_node(dag[tn]))
                        break
                    end
                end
                if tn_for_rate === nothing
                    for (tn, rname) in abm_rate_nodes
                        if rname == cn
                            tn_for_rate = tn
                            skip_idx == 0 && (skip_idx = root_node(dag[tn]))
                            break
                        end
                    end
                end
                if is_pos_vec
                    push!(ops, BactrianVectorScaleOperator(cn; skip_index=skip_idx, delta=0.35, m=(use_bactrian ? 0.95 : 0.0), weight=max(10.0, 0.5 * length(nd.value)), tree_name=tn_for_rate))
                else
                    push!(ops, BactrianVectorSlideOperator(cn; skip_index=skip_idx, width=0.5, m=(use_bactrian ? 0.95 : 0.0), weight=max(10.0, 0.5 * length(nd.value))))
                end
            end
        end
        for tn in t_names
            if dag[tn] isa TimeTree
                tr_tn = dag[tn]::TimeTree
                is_hetero = maximum(tr_tn.node_heights[1:ntips(tr_tn)]) > 0.0
                pop_nm = get(pop_size_nodes, tn, nothing)
                tnd_sg = dag.nodes[tn]::StochasticNode
                log_ne_nm = nothing
                tau_nm = nothing
                if tnd_sg.last_dist isa SkygridCoalescentPrior
                    for p in tnd_sg.parents
                        if p in c_names
                            if dag[p] isa AbstractVector{<:Real} && length(dag[p]) == length(tnd_sg.last_dist.log_Ne)
                                log_ne_nm = p
                            elseif dag[p] isa Real && minimum(dag.nodes[p].last_dist) == 0.0
                                tau_nm = p
                            end
                        end
                    end
                end
                h_cut_tn = is_hetero ? maximum(tr_tn.node_heights[1:ntips(tr_tn)]) : 0.0
                sg_above_epochs = Int[]
                if tnd_sg.last_dist isa SkygridCoalescentPrior && log_ne_nm !== nothing && is_hetero
                    gt_sg = tnd_sg.last_dist.grid_times
                    M_sg = length(tnd_sg.last_dist.log_Ne)
                    for em in 1:M_sg
                        t_lo = em == 1 ? 0.0 : gt_sg[em - 1]
                        t_lo >= h_cut_tn && push!(sg_above_epochs, em)
                    end
                end
                # L3b: Shift ONLY Skygrid log_Ne epochs whose lower boundary >= h_cut_tn
                # (1.81x MedESS/s & 11.4x tau ESS/s on 150k Ebola Skygrid vs uncoupled UpDown;
                # avoids shifting unscaled epochs < h_cut_tn which halved MedESS/s in K4).
                sg_log_ups = (log_ne_nm !== nothing && !isempty(sg_above_epochs)) ? Symbol[log_ne_nm] : Symbol[]
                sg_log_idx = (log_ne_nm !== nothing && !isempty(sg_above_epochs)) ? Dict{Symbol, Vector{Int}}(log_ne_nm => sg_above_epochs) : Dict{Symbol, Vector{Int}}()
                for cn in _strict_clock_rate_nodes_for_tree(tn)
                    if use_bactrian
                        downs_all = vcat(Symbol[cn], get(sc_mig_down_nodes, tn, Symbol[]))
                        ups_all = vcat(pop_nm === nothing ? Symbol[] : Symbol[pop_nm],
                                       get(sc_ne_up_nodes, tn, Symbol[]))
                        push!(ops, BactrianUpDownOperator(tn, downs_all, ups_all; delta=0.12, weight=6.0))
                        if is_hetero
                            push!(ops, HeightCutoffUpDownOperator(tn, downs_all, ups_all; log_up_names=sg_log_ups, log_up_indices=sg_log_idx, delta=0.15, weight=8.0))
                        end
                    else
                        push!(ops, UpDownOperator(tn, cn; delta=0.12, weight=5.0))
                    end
                end
                if haskey(relaxed_rate_nodes, tn) && use_bactrian
                    rn = relaxed_rate_nodes[tn]
                    downs = Symbol[rn]
                    mean_nm = nothing
                    sd_nm = nothing
                    for p in dag.nodes[rn].parents
                        if p in c_names && dag[p] isa Real && minimum(dag.nodes[p].last_dist) == 0.0
                            sname = lowercase(String(p))
                            if occursin("mean", sname) || occursin("rate", sname)
                                push!(downs, p)
                                mean_nm === nothing && (mean_nm = p)
                            elseif occursin("sd", sname) || occursin("stdev", sname) || occursin("sigma", sname) || occursin("std", sname)
                                sd_nm === nothing && (sd_nm = p)
                            end
                        end
                    end
                    ups = pop_nm === nothing ? Symbol[] : Symbol[pop_nm]
                    push!(ops, BactrianUpDownOperator(tn, downs, ups; skip_vector_idx=Dict(rn => root_node(tr_tn)), delta=0.10, weight=6.0))
                    if is_hetero
                        # Tip-pinning-free heterochronous crown-height + full UCLN rates/mean + pop-size UpDown!
                        push!(ops, HeightCutoffUpDownOperator(tn, downs, ups; skip_vector_idx=Dict(rn => root_node(tr_tn)), delta=0.15, weight=8.0))
                        # L3a: Zero-pruning exact crown-height + crossing/above branch-rate compensation!
                        push!(ops, HeteroCoordinatedCrownRateOperator(tn, rn; mean_name=mean_nm, pop_name=pop_nm, delta=0.20, weight=10.0))
                    end
                    if ucln_ncp && mean_nm !== nothing && sd_nm !== nothing
                        push!(ops, UCLNStdevRescaleOperator(tn, rn, mean_nm, sd_nm; delta=0.25, weight=ucln_ncp_weight))
                    end
                    if ucln_hyper_block && mean_nm !== nothing && sd_nm !== nothing
                        push!(ops, UCLNHyperparameterBlockOperator(tn, rn, mean_nm, sd_nm; n_inner=8, delta=0.20, weight=ucln_hyper_weight))
                    end
                    if ucln_swap
                        push!(ops, UCLNRateSwapOperator(tn, rn; delta=0.25, weight=max(8.0, 0.25 * ntips(tr_tn))))
                    end
                    if ucln_hmc && mean_nm !== nothing && sd_nm !== nothing
                        push!(ops, UCLNNonCenteredHMCOperator(tn, rn, mean_nm, sd_nm; n_leapfrog=ucln_hmc_leapfrog, step_size=0.15, weight=ucln_hmc_weight))
                    end
                    if ucln_joint_hmc && mean_nm !== nothing && sd_nm !== nothing
                        push!(ops, UCLNJointHeightRateHMCOperator(tn, rn, mean_nm, sd_nm; n_leapfrog=ucln_joint_hmc_leapfrog, step_size=0.10, weight=ucln_joint_hmc_weight))
                    end
                elseif haskey(abm_rate_nodes, tn) && use_bactrian
                    rn = abm_rate_nodes[tn]
                    downs = Symbol[rn]
                    for p in dag.nodes[rn].parents
                        if p in c_names && dag[p] isa Real && minimum(dag.nodes[p].last_dist) == 0.0
                            sname = lowercase(String(p))
                            if occursin("root", sname) || occursin("mean", sname) || occursin("rate", sname)
                                push!(downs, p)
                            end
                        end
                    end
                    ups = pop_nm === nothing ? Symbol[] : Symbol[pop_nm]
                    push!(ops, BactrianUpDownOperator(tn, downs, ups; skip_vector_idx=Dict(rn => root_node(tr_tn)), delta=0.10, weight=6.0))
                    if is_hetero
                        push!(ops, HeightCutoffUpDownOperator(tn, downs, ups; skip_vector_idx=Dict(rn => root_node(tr_tn)), delta=0.15, weight=8.0))
                    end
                end
                # I4/J1: Auto-wire zero-pruning exact GMRF Gibbs + Laplace + NCP precision block for Skygrid
                if skygrid_block && tnd_sg.last_dist isa SkygridCoalescentPrior && log_ne_nm !== nothing
                    push!(ops, SkygridBlockOperator(tn, log_ne_nm, tau_nm; weight=12.0))
                end
                # M2a: Auto-wire zero-pruning correlated AVMVN block for Structured Coalescent priors
                if sc_block && tnd_sg.last_dist isa AbstractStructuredCoalescentPrior
                    _, _, _, _, _, _, _, _, _, _, sc_d = _discover_sc_block_params(dag, tn)
                    if sc_d >= 2
                        push!(ops, StructuredCoalescentBlockOperator(dag, tn; weight=sc_block_weight, n_inner=sc_block_n_inner))
                    end
                end
            end
        end
        if avmvn
            scalar_cands = [cn for cn in c_names if dag[cn] isa Real && dag.nodes[cn].last_dist isa UnivariateDistribution]
            if length(scalar_cands) + (avmvn_tree && !isempty(t_names) ? 1 : 0) >= 2
                push!(ops, AVMVNOperator(dag; include_tree=avmvn_tree, weight=avmvn_weight))
            end
        end
    else
        error("continuous_sampler must be :NUTS, :NUTS_TREE, :HMC, or :MH, got :$continuous_sampler")
    end

    return ops
end

# AbstractMCMC.jl step interface
struct _DAGModelWrapper <: AbstractMCMC.AbstractModel
    dag::ModelDAG
end

mutable struct _MCMCState
    dag::ModelDAG
    iter::Int
    cum_weights::Vector{Float64}
    last_prop::Vector{Int}
    last_acc::Vector{Int}
end

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::_DAGModelWrapper,
    sampler::PhyloMCMCSampler;
    kwargs...
)
    dag = deepcopy(model.dag)
    evaluate!(dag; force_full=true)
    w = [operator_weight(op) for op in sampler.operators]
    cw = cumsum(w) ./ sum(w)
    cw[end] = 1.0
    nops = length(sampler.operators)
    state = _MCMCState(dag, 0, cw, zeros(Int, nops), zeros(Int, nops))
    return _snapshot_state(dag, 0), state
end

@inline function _mcmc_advance!(
    rng::AbstractRNG,
    sampler::PhyloMCMCSampler,
    state::_MCMCState
)
    state.iter += 1
    # Periodic burn-in auto-tuning for MH operators (every 100 steps during burnin)
    if state.iter <= sampler.burnin && (state.iter % 100 == 0)
        @inbounds for k in eachindex(sampler.operators)
            op = sampler.operators[k]
            dp = op.stats.proposed - state.last_prop[k]
            da = op.stats.accepted - state.last_acc[k]
            if dp >= 10
                tune_operator!(op, da / dp)
                state.last_prop[k] = op.stats.proposed
                state.last_acc[k] = op.stats.accepted
            end
        end
    end
    # Freeze NUTS, AVMVN, and StructuredCoalescentBlock adaptation after burnin for exact detailed balance
    if state.iter == sampler.burnin + 1
        for op in sampler.operators
            if op isa NUTSOperator || op isa AVMVNOperator || op isa StructuredCoalescentBlockOperator
                op.adapt = false
            end
        end
    end

    # Select operator proportional to weight
    u = rand(rng)
    idx = searchsortedfirst(state.cum_weights, u)
    idx = min(idx, length(sampler.operators))
    step_operator!(sampler.operators[idx], state.dag, rng)
    return state
end

function AbstractMCMC.step(
    rng::AbstractRNG,
    ::_DAGModelWrapper,
    sampler::PhyloMCMCSampler,
    state::_MCMCState;
    kwargs...
)
    _mcmc_advance!(rng, sampler, state)
    return _snapshot_state(state.dag, state.iter), state
end

@inline function _copy_param_val(v)
    v isa AbstractArray && return copy(v)
    isbitstype(typeof(v)) && return v
    return deepcopy(v)
end

function _snapshot_state(dag::ModelDAG, iter::Int)
    return (
        iter = iter,
        lp = logprior(dag),
        ll = loglikelihood(dag),
        lj = logjoint(dag),
        params = Dict{Symbol, Any}(cn => _copy_param_val(dag[cn]) for cn in continuous_nodes(dag)),
        trees = Dict{Symbol, AbstractPhyloTree}(tn => copy(dag[tn]) for tn in tree_nodes(dag))
    )
end

"""
    sample_mcmc(dag::ModelDAG;
                n_iter::Int = 2000,
                burnin::Int = 500,
                thin::Int = 5,
                continuous_sampler::Symbol = :NUTS,
                include_topology::Bool = true,
                operators = nothing,
                nuts_max_depth::Int = 5,
                rng::AbstractRNG = Random.default_rng()) -> PhyloPosterior

Run full Bayesian phylogenetic inference on a [`ModelDAG`](@ref) via our
hybrid MCMC + HMC/NUTS engine (built on `AbstractMCMC.jl`).
"""
function sample_mcmc(
    dag::ModelDAG;
    n_iter::Int = 2000,
    burnin::Int = 500,
    thin::Int = 5,
    continuous_sampler::Symbol = :NUTS,
    include_topology::Bool = true,
    operators::Union{Nothing, AbstractVector{<:AbstractPhyloOperator}} = nothing,
    nuts_max_depth::Int = 5,
    recenter_lorentz::Bool = false,
    ignore_data::Bool = false,
    verify_cache::Bool = false,
    verify_tol::Float64 = 1e-6,
    checkpoint_file::Union{Nothing, AbstractString} = nothing,
    checkpoint_every::Int = 0,
    resume_from::Union{Nothing, AbstractString} = nothing,
    stopping_rules::AbstractVector{<:AbstractStoppingRule} = AbstractStoppingRule[],
    mgp_mode::Symbol = :da,
    mgp_K::Int = 8,
    mgp_scan::Symbol = :random,
    mgp_separate_free_moves::Bool = true,
    _force_deterministic::Bool = false,
    n_chains::Int = 1,
    parallel::Bool = true,
    chain_seeds::Union{Nothing, AbstractVector{<:Integer}} = nothing,
    init_fn::Union{Nothing, Function} = nothing,
    rng::AbstractRNG = Random.default_rng()
)
    if n_chains > 1
        chain_seeds !== nothing && length(chain_seeds) != n_chains &&
            throw(DimensionMismatch("chain_seeds length ($(length(chain_seeds))) must equal n_chains ($n_chains)"))
        seeds = chain_seeds === nothing ? UInt64[rand(rng, UInt64) for _ in 1:n_chains] : UInt64[UInt64(s) for s in chain_seeds]
        function _run_single_chain(c::Int)
            rng_c = MersenneTwister(seeds[c])
            dag_c = deepcopy(dag)
            # Clear cached likelihood buffers so each thread owns an independent cache
            for nd in dag_c.clamped_nodes
                nd.cache = nothing
            end
            if init_fn !== nothing
                init_fn(dag_c, c, rng_c)
            end
            evaluate!(dag_c; force_full = true)
            ops_c = operators === nothing ? nothing : deepcopy(operators)
            ckpt_c = checkpoint_file === nothing ? nothing : "$(checkpoint_file).chain$(c)"
            res_c  = resume_from === nothing ? nothing : "$(resume_from).chain$(c)"
            return sample_mcmc(
                dag_c;
                n_iter = n_iter,
                burnin = burnin,
                thin = thin,
                continuous_sampler = continuous_sampler,
                include_topology = include_topology,
                operators = ops_c,
                nuts_max_depth = nuts_max_depth,
                recenter_lorentz = recenter_lorentz,
                ignore_data = ignore_data,
                verify_cache = verify_cache,
                verify_tol = verify_tol,
                checkpoint_file = ckpt_c,
                checkpoint_every = checkpoint_every,
                resume_from = res_c,
                stopping_rules = stopping_rules,
                mgp_mode = mgp_mode,
                mgp_K = mgp_K,
                mgp_scan = mgp_scan,
                mgp_separate_free_moves = mgp_separate_free_moves,
                _force_deterministic = _force_deterministic,
                n_chains = 1,
                rng = rng_c
            )
        end
        if parallel && Threads.nthreads() > 1
            Threads.atomic_add!(_OUTER_PARALLEL_CHAINS, 1)
            try
                tasks = [Threads.@spawn _run_single_chain(c) for c in 1:n_chains]
                return PhyloPosterior[fetch(t)::PhyloPosterior for t in tasks]
            finally
                Threads.atomic_sub!(_OUTER_PARALLEL_CHAINS, 1)
            end
        else
            return PhyloPosterior[_run_single_chain(c) for c in 1:n_chains]
        end
    end
    # Seamless routing for dual-fidelity / pseudo-marginal MGP tree priors
    if !_force_deterministic
        evaluate!(dag)
        if _find_dual_fidelity_tree_node(dag) !== nothing
            res = sample_mgp_mcmc(
                dag;
                K = mgp_K,
                scan = mgp_scan,
                mode = mgp_mode,
                separate_free_moves = mgp_separate_free_moves,
                n_iter = n_iter,
                burnin = burnin,
                thin = thin,
                operators = operators,
                include_topology = include_topology,
                ignore_data = ignore_data,
                verify_cache = verify_cache,
                verify_tol = verify_tol,
                rng = rng
            )
            return res.posterior
        end
    end

    ops = operators === nothing ?
        default_operators(dag; continuous_sampler=continuous_sampler, include_topology=include_topology, nuts_max_depth=nuts_max_depth) :
        AbstractPhyloOperator[op for op in operators]
    isempty(ops) && error("No MCMC operators available for ModelDAG")

    old_beta = dag.likelihood_beta
    if ignore_data
        dag.likelihood_beta = 0.0
    end
    t0_ns = time_ns()
    try
        sampler = PhyloMCMCSampler(ops, burnin, thin)
        model = _DAGModelWrapper(dag)
        _, state = AbstractMCMC.step(rng, model, sampler)

        st_dag = state.dag
        c_names = continuous_nodes(st_dag)
        t_names = tree_nodes(st_dag)

        start_step = 1
        iters = Int[]
        lp_tr = Float64[]
        ll_tr = Float64[]
        lj_tr = Float64[]
        p_traces = Dict{Symbol, Vector{Any}}(cn => Any[] for cn in c_names)
        t_traces = Dict{Symbol, Vector{AbstractPhyloTree}}(tn => AbstractPhyloTree[] for tn in t_names)

        # Resume from atomic checkpoint if requested
        if resume_from !== nothing && isfile(resume_from)
            ckpt = load_checkpoint(resume_from)
            for (cn, v) in ckpt.param_values
                set_value!(st_dag, cn, deepcopy(v))
            end
            for (tn, tv) in ckpt.tree_values
                set_value!(st_dag, tn, copy(tv))
            end
            evaluate!(st_dag; force_full = true)
            if length(ckpt.operator_stats) == length(ops)
                for (i, st) in enumerate(ckpt.operator_stats)
                    ops[i].stats.proposed = st.proposed
                    ops[i].stats.accepted = st.accepted
                end
            end
            iters = copy(ckpt.iters)
            lp_tr = copy(ckpt.lp_tr)
            ll_tr = copy(ckpt.ll_tr)
            lj_tr = copy(ckpt.lj_tr)
            p_traces = deepcopy(ckpt.p_traces)
            t_traces = deepcopy(ckpt.t_traces)
            if ckpt.rng_state !== nothing && typeof(rng) == typeof(ckpt.rng_state)
                copy!(rng, ckpt.rng_state)
            end
            start_step = ckpt.step + 1
        end

        lor_ops = recenter_lorentz && burnin >= 20 ? [op for op in ops if op isa LorentzSPROperator] : LorentzSPROperator[]
        burnin_trees = Dict{Symbol, Vector{TimeTree}}()
        for op in lor_ops
            burnin_trees[op.tree_name] = TimeTree[]
        end
        rec_start = div(burnin, 2)
        rec_stride = max(1, div(burnin - rec_start, 20))
        has_stop = !isempty(stopping_rules)
        do_ckpt = checkpoint_file !== nothing && checkpoint_every > 0

        for step_i in start_step:n_iter
            _mcmc_advance!(rng, sampler, state)
            if verify_cache
                lj_inc = logjoint(st_dag)
                evaluate!(st_dag; force_full = true)
                lj_ref = logjoint(st_dag)
                if isfinite(lj_inc) && isfinite(lj_ref) && abs(lj_inc - lj_ref) > verify_tol * max(1.0, abs(lj_ref))
                    error("verify_cache mismatch at iteration $step_i: cached=$lj_inc vs fresh=$lj_ref (diff=$(abs(lj_inc - lj_ref)))")
                end
            end
            if !isempty(lor_ops) && step_i >= rec_start && step_i <= burnin
                if (step_i - rec_start) % rec_stride == 0
                    for tn in keys(burnin_trees)
                        push!(burnin_trees[tn], copy(st_dag[tn]::TimeTree))
                    end
                end
                if step_i == burnin
                    for op in lor_ops
                        recenter_lorentz_spr!(op, burnin_trees[op.tree_name])
                    end
                    empty!(burnin_trees)
                end
            end
            if step_i > burnin && ((step_i - burnin) % thin == 0)
                push!(iters, step_i)
                push!(lp_tr, logprior(st_dag))
                push!(ll_tr, st_dag.likelihood_beta == 0.0 ? 0.0 : loglikelihood(st_dag))
                push!(lj_tr, logjoint(st_dag))
                for cn in c_names
                    push!(p_traces[cn], _copy_param_val(st_dag[cn]))
                end
                for tn in t_names
                    push!(t_traces[tn], copy(st_dag[tn]))
                end
            end
            if do_ckpt && (step_i % checkpoint_every == 0)
                ckpt = MCMCCheckpoint(
                    step_i,
                    Dict{Symbol, Any}(cn => _copy_param_val(st_dag[cn]) for cn in c_names),
                    Dict{Symbol, AbstractPhyloTree}(tn => copy(st_dag[tn]) for tn in t_names),
                    [OperatorStats(op.stats.proposed, op.stats.accepted) for op in ops],
                    copy(iters), copy(lp_tr), copy(ll_tr), copy(lj_tr),
                    deepcopy(p_traces), deepcopy(t_traces),
                    rng isa MersenneTwister ? copy(rng) : nothing
                )
                save_checkpoint(checkpoint_file, ckpt)
            end
            if has_stop && step_i > burnin
                should_stop = false
                for rule in stopping_rules
                    if _check_stopping_rule(rule, step_i, t0_ns, p_traces, lj_tr)
                        should_stop = true
                        break
                    end
                end
                should_stop && break
            end
        end

        if checkpoint_file !== nothing
            ckpt = MCMCCheckpoint(
                n_iter,
                Dict{Symbol, Any}(cn => _copy_param_val(st_dag[cn]) for cn in c_names),
                Dict{Symbol, AbstractPhyloTree}(tn => copy(st_dag[tn]) for tn in t_names),
                [OperatorStats(op.stats.proposed, op.stats.accepted) for op in ops],
                copy(iters), copy(lp_tr), copy(ll_tr), copy(lj_tr),
                deepcopy(p_traces), deepcopy(t_traces),
                rng isa MersenneTwister ? copy(rng) : nothing
            )
            save_checkpoint(checkpoint_file, ckpt)
        end

        op_stats = [(operator_name(op), op.stats) for op in ops]
        return PhyloPosterior(iters, lp_tr, ll_tr, lj_tr, p_traces, t_traces, op_stats)
    finally
        if ignore_data
            dag.likelihood_beta = old_beta
        end
    end
end

"""
    multi_chain_summary(posts::AbstractVector{<:PhyloPosterior}) -> Dict{Symbol, NamedTuple}

Compute pooled posterior summaries (`mean`, `sd`, `q025`, `med`, `q975`, pooled bulk `ess`,
and split `rhat` via `MCMCDiagnosticTools`) across multiple independent [`PhyloPosterior`](@ref)
chains for every scalar continuous parameter, `TimeTree` root height, and `:logjoint`.
"""
function multi_chain_summary(posts::AbstractVector{<:PhyloPosterior})
    isempty(posts) && throw(ArgumentError("posts must be non-empty"))
    k = length(posts)
    out = Dict{Symbol, NamedTuple}()

    function _summarize_vec_chains(chains::Vector{Vector{Float64}})
        n = minimum(length.(chains))
        n >= 4 || return (mean = NaN, sd = NaN, q025 = NaN, med = NaN, q975 = NaN, ess = 0.0, rhat = NaN)
        mat = Matrix{Float64}(undef, n, k)
        for c in 1:k
            mat[:, c] .= chains[c][1:n]
        end
        all_v = vec(mat)
        qs = quantile(all_v, [0.025, 0.5, 0.975])
        e = std(all_v) > 1e-15 ? Float64(MCMCDiagnosticTools.ess(mat)) : 0.0
        r = (k >= 2 && std(all_v) > 1e-15) ? Float64(MCMCDiagnosticTools.rhat(mat)) : NaN
        return (
            mean = mean(all_v),
            sd = std(all_v),
            q025 = qs[1],
            med = qs[2],
            q975 = qs[3],
            ess = isfinite(e) ? max(e, 0.0) : 0.0,
            rhat = isfinite(r) ? r : NaN
        )
    end

    for name in sort!(collect(keys(posts[1].params)); by = string)
        vals1 = posts[1].params[name]
        (!isempty(vals1) && vals1[1] isa Real) || continue
        chains = Vector{Float64}[Float64.(p.params[name]) for p in posts]
        out[name] = _summarize_vec_chains(chains)
    end
    for tname in sort!(collect(keys(posts[1].trees)); by = string)
        trs1 = posts[1].trees[tname]
        (!isempty(trs1) && trs1[1] isa TimeTree) || continue
        chains = Vector{Float64}[Float64[root_height(tr) for tr in p.trees[tname]] for p in posts]
        out[Symbol("$(tname).root_height")] = _summarize_vec_chains(chains)
    end
    out[:logjoint] = _summarize_vec_chains(Vector{Float64}[Float64.(p.logjoint) for p in posts])
    return out
end
