# ==============================================================================
# src/inference/pps.jl
# Posterior Predictive Simulation & Model Adequacy (RevBayes `posteriorPredictiveSimulation`)
# Supports both discrete sequence alignments (`PhyloCTMC`) and continuous traits
# (`PhyloContinuousTrait`), computing standard phylogenetic test statistics and
# posterior predictive p-values.
# ==============================================================================

"""
    alignment_pps_statistics(aln::SiteAlignment) -> NamedTuple

Compute standard phylogenetic posterior-predictive test statistics on a
[`SiteAlignment`](@ref):
- `multinomial_loglik`: exact unconstrained multinomial site-pattern log-likelihood (Bollback 2002)
- `invariant_prop`: fraction of constant (invariant) sites
- `informative_prop`: fraction of parsimony-informative sites
- `base_comp_chi2`: chi-squared test statistic for compositional homogeneity across taxa
"""
function alignment_pps_statistics(aln::SiteAlignment)
    pats = aln.patterns
    ns = nstates(aln)
    np = pats.npatterns
    nt = length(pats.taxa)
    N = pats.nsites
    N == 0 && return (multinomial_loglik = 0.0, invariant_prop = 0.0, informative_prop = 0.0, base_comp_chi2 = 0.0)

    # 1. Multinomial log-likelihood: sum_p w_p * log(w_p / N)
    mn_ll = 0.0
    n_inv = 0
    n_inf = 0
    taxon_counts = zeros(Float64, nt, ns)

    counts = zeros(Int, ns)
    @inbounds for p in 1:np
        w = pats.weights[p]
        mn_ll += w * log(w / N)
        fill!(counts, 0)
        for t in 1:nt
            col = pats.tip_partials[t]
            n_ones = 0
            st = 0
            for s in 1:ns
                if col[s, p] > 0.0
                    n_ones += 1
                    st = s
                end
            end
            if n_ones == 1
                counts[st] += 1
                taxon_counts[t, st] += w
            end
        end
        n_present = count(>(0), counts)
        n_ge2 = count(>=(2), counts)
        if n_present <= 1
            n_inv += w
        end
        if n_ge2 >= 2
            n_inf += w
        end
    end

    # 2. Taxon base-composition chi-squared statistic
    col_sums = vec(sum(taxon_counts; dims = 1))
    row_sums = vec(sum(taxon_counts; dims = 2))
    grand = sum(col_sums)
    chi2 = 0.0
    if grand > 0.0
        @inbounds for t in 1:nt, s in 1:ns
            E = row_sums[t] * col_sums[s] / grand
            if E > 0.0
                d = taxon_counts[t, s] - E
                chi2 += (d * d) / E
            end
        end
    end

    return (
        multinomial_loglik = mn_ll,
        invariant_prop = n_inv / N,
        informative_prop = n_inf / N,
        base_comp_chi2 = chi2
    )
end

"""
    continuous_trait_pps_statistics(data::ContinuousTraitData) -> NamedTuple

Compute posterior-predictive adequacy statistics on a [`ContinuousTraitData`](@ref):
mean, variance, and range across observed tip values (averaged across trait dimensions).
"""
function continuous_trait_pps_statistics(data::ContinuousTraitData)
    vals = Float64[]
    @inbounds for i in 1:size(data.values, 1), j in 1:size(data.values, 2)
        if data.observed[i, j] && isfinite(data.values[i, j])
            push!(vals, data.values[i, j])
        end
    end
    isempty(vals) && return (trait_mean = NaN, trait_var = NaN, trait_range = NaN)
    return (
        trait_mean = mean(vals),
        trait_var = var(vals),
        trait_range = maximum(vals) - minimum(vals)
    )
end

"""
    posterior_predictive_simulation(dag::ModelDAG, post::PhyloPosterior;
                                    node::Symbol = :seq,
                                    n_reps::Int = 50,
                                    keep_datasets::Bool = false,
                                    rng::AbstractRNG = Random.default_rng()) -> NamedTuple

Run Posterior Predictive Simulation (PPS; Bollback 2002; RevBayes
`posteriorPredictiveSimulation`) by replaying `n_reps` evenly thinned draws from
`post`, simulating replicate datasets under the clamped `PhyloCTMC` or
`PhyloContinuousTrait` node `node`, and computing observed vs predictive test
statistics plus upper-tail and two-sided posterior predictive `p`-values.
"""
function posterior_predictive_simulation(
    dag::ModelDAG,
    post::PhyloPosterior;
    node::Symbol = :seq,
    n_reps::Int = 50,
    keep_datasets::Bool = false,
    rng::AbstractRNG = Random.default_rng()
)
    S = nsamples(post)
    S >= 1 || error("PhyloPosterior contains no samples")
    nr = min(n_reps, S)
    idxs = nr == S ? collect(1:S) : unique(round.(Int, range(1, S; length = nr)))

    work = deepcopy(dag)
    nd = work.nodes[node]::StochasticNode
    obs_val = nd.value
    c_names = continuous_nodes(work)
    t_names = tree_nodes(work)

    is_ctmc = obs_val isa SiteAlignment
    is_cont = obs_val isa ContinuousTraitData
    (is_ctmc || is_cont) || error("PPS node :$node must be clamped to SiteAlignment or ContinuousTraitData")

    obs_stats = is_ctmc ? alignment_pps_statistics(obs_val) : continuous_trait_pps_statistics(obs_val)
    stat_names = keys(obs_stats)
    sim_stats = Dict{Symbol, Vector{Float64}}(k => Float64[] for k in stat_names)
    datasets = keep_datasets ? Any[] : nothing

    for s in idxs
        for cn in c_names
            set_value!(work, cn, deepcopy(post.params[cn][s]))
        end
        for tn in t_names
            set_value!(work, tn, copy(post.trees[tn][s]))
        end
        evaluate!(work; force_full = true)
        dist = nd.last_dist
        if is_ctmc
            d_ctmc = dist::PhyloCTMC
            rm = d_ctmc.rate_multiplier == 1.0 ? d_ctmc.rate_model : _scale_rate_model(d_ctmc.rate_model, d_ctmc.rate_multiplier)
            sim_aln = simulate_alignment(
                d_ctmc.tree, d_ctmc.sub_model, nsites(obs_val);
                rate_model = rm, clock = d_ctmc.clock, rng = rng
            )
            st = alignment_pps_statistics(sim_aln)
            keep_datasets && push!(datasets, sim_aln)
        else
            d_ct = dist::PhyloContinuousTrait
            sim_res = simulate_continuous_traits(
                d_ct.tree, d_ct.model; clock = d_ct.clock, trait_names = obs_val.trait_names, rng = rng
            )
            # Apply the exact same missing-data mask as observed data
            sim_d = sim_res.data
            if !all(obs_val.observed)
                obs_re = reorder_taxa(obs_val, sim_d.taxa)
                new_vals = copy(sim_d.values)
                for j in 1:size(new_vals, 2), i in 1:size(new_vals, 1)
                    if !obs_re.observed[i, j]
                        new_vals[i, j] = NaN
                    end
                end
                sim_d = ContinuousTraitData(sim_d.taxa, new_vals; trait_names = sim_d.trait_names)
            end
            st = continuous_trait_pps_statistics(sim_d)
            keep_datasets && push!(datasets, sim_d)
        end
        for k in stat_names
            push!(sim_stats[k], Float64(st[k]))
        end
    end

    p_upper = Dict{Symbol, Float64}()
    p_two_sided = Dict{Symbol, Float64}()
    for k in stat_names
        v_obs = Float64(obs_stats[k])
        vs = sim_stats[k]
        pu = mean(v -> v >= v_obs, vs)
        pl = mean(v -> v <= v_obs, vs)
        p_upper[k] = pu
        p_two_sided[k] = min(1.0, 2.0 * min(pu, pl))
    end

    return (
        observed = obs_stats,
        simulated = sim_stats,
        p_upper = p_upper,
        p_two_sided = p_two_sided,
        n_reps = length(idxs),
        datasets = datasets
    )
end
