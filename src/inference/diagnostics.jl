# ==============================================================================
# src/inference/diagnostics.jl
# Posterior summarization (mean, median, 95% HPD, ESS, split R-hat via
# MCMCDiagnosticTools.jl), clade credibilities, Maximum Clade Credibility (MCC)
# summary tree, and BEAST-compatible `.log` & `.trees` exporters.
# ==============================================================================

"""
    hpd_interval(samples::AbstractVector{<:Real}; prob::Float64 = 0.95) -> Tuple{Float64, Float64}

Compute the shortest Highest Posterior Density (HPD) credible interval of mass `prob`.
"""
function hpd_interval(samples::AbstractVector{<:Real}; prob::Float64 = 0.95)
    xs = sort(Float64.(samples))
    n = length(xs)
    n == 0 && return (NaN, NaN)
    n == 1 && return (xs[1], xs[1])
    k = clamp(round(Int, prob * n), 1, n - 1)
    best_w = Inf
    lo, hi = xs[1], xs[end]
    @inbounds for i in 1:(n - k)
        w = xs[i + k] - xs[i]
        if w < best_w
            best_w = w
            lo = xs[i]
            hi = xs[i + k]
        end
    end
    return (lo, hi)
end

function _scalar_summary(vals::Vector{Float64})
    m = mean(vals)
    s = length(vals) > 1 ? std(vals) : 0.0
    med = median(vals)
    lo, hi = hpd_interval(vals; prob=0.95)
    ess_val = NaN
    rhat_val = NaN
    if length(vals) >= 16 && s > 0.0
        try
            # Split single chain into 2 halves for split-Rhat & bulk ESS
            half = div(length(vals), 2)
            mat = hcat(vals[1:half], vals[(half + 1):(2 * half)])
            ess_val = Float64(MCMCDiagnosticTools.ess(mat))
            rhat_val = Float64(MCMCDiagnosticTools.rhat(mat))
        catch
        end
    end
    return (mean=m, std=s, median=med, hpd95=(lo, hi), ess=ess_val, rhat=rhat_val)
end

"""
    summarize_posterior(post::PhyloPosterior) -> Dict{String, NamedTuple}

Compute posterior summaries (`mean`, `std`, `median`, `hpd95`, `ess`, `rhat`)
for log-densities, every continuous scalar/vector parameter, and tree metrics
(`tree_length`, `root_height`).
"""
function summarize_posterior(post::PhyloPosterior)
    out = Dict{String, Any}()
    out["logprior"] = _scalar_summary(post.logprior)
    out["loglikelihood"] = _scalar_summary(post.loglikelihood)
    out["logjoint"] = _scalar_summary(post.logjoint)

    for (name, vals) in post.params
        isempty(vals) && continue
        if vals[1] isa Real
            out[string(name)] = _scalar_summary(Float64.(vals))
        elseif vals[1] isa AbstractVector{<:Real}
            k = length(vals[1])
            for j in 1:k
                out["$(name)[$j]"] = _scalar_summary([Float64(v[j]) for v in vals])
            end
        end
    end

    for (tname, trs) in post.trees
        isempty(trs) && continue
        out["$(tname).length"] = _scalar_summary([tree_length(tr) for tr in trs])
        if trs[1] isa TimeTree
            out["$(tname).root_height"] = _scalar_summary([root_height(tr) for tr in trs])
        end
    end
    return out
end

# ------------------------------------------------------------------------------
# Rooted Clade Credibilities & Maximum Clade Credibility (MCC) Summary Tree
# ------------------------------------------------------------------------------

function _rooted_clades(tr::TimeTree, taxon_order::Vector{String})
    name_to_id = Dict(name => i for (i, name) in enumerate(taxon_order))
    ntot = ntotal_nodes(tr)
    clades = [BitSet() for _ in 1:ntot]
    for u in postorder_nodes(tr)
        if u <= tr.ntips
            push!(clades[u], name_to_id[tr.tip_labels[u]])
        else
            for c in tr.children[u]
                union!(clades[u], clades[c])
            end
        end
    end
    return clades
end

"""
    clade_credibilities(trees::AbstractVector{<:TimeTree}) -> Dict{BitSet, Float64}

Compute the posterior probability of every internal clade across a sample of
rooted [`TimeTree`](@ref)s (indexed by sorted taxon name order).
"""
function clade_credibilities(trees::AbstractVector{<:TimeTree})
    isempty(trees) && error("Cannot compute clade credibilities on empty tree vector")
    taxa = sort(trees[1].tip_labels)
    counts = Dict{BitSet, Int}()
    for tr in trees
        clades = _rooted_clades(tr, taxa)
        for u in (tr.ntips + 1):ntotal_nodes(tr)
            c = clades[u]
            counts[c] = get(counts, c, 0) + 1
        end
    end
    n = length(trees)
    return Dict(c => cnt / n for (c, cnt) in counts)
end

"""
    mcc_tree(trees::AbstractVector{<:TimeTree}; annotate_heights::Symbol = :median) -> TimeTree
    mcc_tree(post::PhyloPosterior; name = nothing, annotate_heights::Symbol = :median) -> TimeTree

Compute the Maximum Clade Credibility (MCC) summary tree (maximizing the sum
of log clade posterior probabilities across internal nodes) and annotate its
internal node heights with `:median` or `:mean` clade heights across matching
posterior trees, storing posterior clade probabilities in `node_metadata[u]["posterior"]`.
"""
function mcc_tree(post::PhyloPosterior; name::Union{Nothing, Symbol} = nothing, annotate_heights::Symbol = :median)
    ts = trees(post; name = name)
    tts = TimeTree[t::TimeTree for t in ts]
    return mcc_tree(tts; annotate_heights = annotate_heights)
end

function mcc_tree(trees::AbstractVector{<:TimeTree}; annotate_heights::Symbol = :median)
    isempty(trees) && error("Cannot compute MCC tree from empty tree vector")
    taxa = sort(trees[1].tip_labels)
    creds = clade_credibilities(trees)

    # Collect clade heights across posterior
    clade_heights = Dict{BitSet, Vector{Float64}}()
    best_idx = 1
    best_score = -Inf

    for (k, tr) in enumerate(trees)
        clades = _rooted_clades(tr, taxa)
        score = 0.0
        for u in (tr.ntips + 1):ntotal_nodes(tr)
            c = clades[u]
            score += log(max(creds[c], 1e-12))
            push!(get!(clade_heights, c, Float64[]), tr.node_heights[u])
        end
        if score > best_score
            best_score = score
            best_idx = k
        end
    end

    summary_tr = copy(trees[best_idx])
    clades = _rooted_clades(summary_tr, taxa)
    # Annotate posterior support & summary heights (enforcing monotonicity postorder)
    for u in postorder_internal_nodes(summary_tr)
        c = clades[u]
        summary_tr.node_metadata[u]["posterior"] = creds[c]
        hs = clade_heights[c]
        h_est = annotate_heights == :mean ? mean(hs) : median(hs)
        max_ch = maximum(summary_tr.node_heights[ch] for ch in summary_tr.children[u])
        summary_tr.node_heights[u] = max(h_est, max_ch + 1e-6)
    end
    sync_branch_lengths!(summary_tr)
    return summary_tr
end

# ------------------------------------------------------------------------------
# BEAST / Tracer `.log` & FigTree `.trees` Exporters
# ------------------------------------------------------------------------------

"""
    write_beast_log(path::AbstractString, post::PhyloPosterior)

Write a Tracer-compatible tab-delimited BEAST `.log` file containing state
numbers, `posterior`, `likelihood`, `prior`, scalar/vector parameters, and
tree heights/lengths.
"""
function write_beast_log(path::AbstractString, post::PhyloPosterior)
    headers = ["state", "posterior", "likelihood", "prior"]
    p_names = sort!(collect(keys(post.params)))
    t_names = sort!(collect(keys(post.trees)))

    for pn in p_names
        isempty(post.params[pn]) && continue
        v1 = post.params[pn][1]
        if v1 isa Real
            push!(headers, string(pn))
        elseif v1 isa AbstractVector{<:Real}
            for j in 1:length(v1)
                push!(headers, "$(pn)_$j")
            end
        end
    end
    for tn in t_names
        isempty(post.trees[tn]) && continue
        push!(headers, "$(tn).length")
        if post.trees[tn][1] isa TimeTree
            push!(headers, "$(tn).root_height")
        end
    end

    open(path, "w") do io
        println(io, join(headers, "\t"))
        for i in 1:nsamples(post)
            row = String[
                string(post.iterations[i]),
                string(post.logjoint[i]),
                string(post.loglikelihood[i]),
                string(post.logprior[i])
            ]
            for pn in p_names
                isempty(post.params[pn]) && continue
                v = post.params[pn][i]
                if v isa Real
                    push!(row, string(v))
                elseif v isa AbstractVector{<:Real}
                    for x in v
                        push!(row, string(x))
                    end
                end
            end
            for tn in t_names
                isempty(post.trees[tn]) && continue
                tr = post.trees[tn][i]
                push!(row, string(tree_length(tr)))
                if tr isa TimeTree
                    push!(row, string(root_height(tr)))
                end
            end
            println(io, join(row, "\t"))
        end
    end
    return path
end

"""
    write_beast_trees(path::AbstractString, post::PhyloPosterior; tree_name::Symbol = first(keys(post.trees)))

Write sampled posterior trees to a BEAST/FigTree-compatible NEXUS `.trees` file.
"""
function write_beast_trees(path::AbstractString, post::PhyloPosterior; tree_name::Union{Nothing, Symbol} = nothing)
    tn = tree_name === nothing ? first(keys(post.trees)) : tree_name
    return write_nexus_trees(path, post.trees[tn]; state_ids=post.iterations)
end
