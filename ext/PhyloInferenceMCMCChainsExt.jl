# ==============================================================================
# ext/PhyloInferenceMCMCChainsExt.jl
# Weak-dependency package extension converting PhyloInference.PhyloPosterior and
# NRPTResult (single-chain or multi-chain vectors) into MCMCChains.Chains for
# seamless diagnostics, summaries, and plotting across the Turing/ArviZ ecosystem.
# ==============================================================================

module PhyloInferenceMCMCChainsExt

using PhyloInference
using MCMCChains

function _extract_posterior_columns(
    post::PhyloInference.PhyloPosterior;
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    n = length(post.iterations)
    n > 0 || throw(ArgumentError("Cannot construct MCMCChains.Chains from an empty PhyloPosterior"))

    param_names = Symbol[]
    param_cols = Vector{Float64}[]

    for name in sort!(collect(keys(post.params)); by = string)
        vals = post.params[name]
        isempty(vals) && continue
        length(vals) == n || throw(DimensionMismatch("Parameter :$name has $(length(vals)) samples, expected $n"))
        first_v = vals[1]
        if first_v isa Real
            push!(param_names, name)
            push!(param_cols, Float64.(vals))
        elseif first_v isa AbstractVector{<:Real}
            k = length(first_v)
            for j in 1:k
                push!(param_names, Symbol("$(name)[$j]"))
                push!(param_cols, Float64[Float64(v[j]) for v in vals])
            end
        end
    end

    if include_tree_metrics
        for tname in sort!(collect(keys(post.trees)); by = string)
            trs = post.trees[tname]
            isempty(trs) && continue
            length(trs) == n || throw(DimensionMismatch("Tree :$tname has $(length(trs)) samples, expected $n"))
            push!(param_names, Symbol("$(tname).length"))
            push!(param_cols, Float64[Float64(PhyloInference.tree_length(tr)) for tr in trs])
            if trs[1] isa PhyloInference.TimeTree
                push!(param_names, Symbol("$(tname).root_height"))
                push!(param_cols, Float64[Float64(PhyloInference.root_height(tr)) for tr in trs])
            end
        end
    end

    internal_names = Symbol[]
    internal_cols = Vector{Float64}[]
    if include_internals
        push!(internal_names, :logprior, :loglikelihood, :logjoint)
        push!(internal_cols, Float64.(post.logprior), Float64.(post.loglikelihood), Float64.(post.logjoint))
    end

    all_names = vcat(param_names, internal_names)
    all_cols = vcat(param_cols, internal_cols)
    isempty(all_names) && throw(ArgumentError("PhyloPosterior contains no numeric parameters or internals to place in Chains"))

    mat = Matrix{Float64}(undef, n, length(all_cols))
    @inbounds for (j, col) in enumerate(all_cols)
        mat[:, j] = col
    end

    return mat, all_names, param_names, internal_names
end

function _infer_start_thin(iters::AbstractVector{Int})
    n = length(iters)
    n == 0 && return (1, 1)
    start = Int(iters[1])
    if n == 1
        return (start, 1)
    end
    step = Int(iters[2] - iters[1])
    if step >= 1 && all(i -> iters[i] - iters[i - 1] == step, 2:n)
        return (start, step)
    end
    return (start, 1)
end

function _operator_info(post::PhyloInference.PhyloPosterior)
    return [
        (name = name, proposed = st.proposed, accepted = st.accepted, rate = PhyloInference.acceptance_rate(st))
        for (name, st) in post.operator_stats
    ]
end

"""
    MCMCChains.Chains(post::PhyloPosterior; include_tree_metrics = true, include_internals = true) -> Chains

Convert a [`PhyloPosterior`](@ref) into an `MCMCChains.Chains` object with continuous
parameters (and optional `tree.length` / `tree.root_height` metrics) in `:parameters`
and `logprior`, `loglikelihood`, and `logjoint` in `:internals`.
"""
function MCMCChains.Chains(
    post::PhyloInference.PhyloPosterior;
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    mat, all_names, _, internal_names = _extract_posterior_columns(
        post;
        include_tree_metrics = include_tree_metrics,
        include_internals = include_internals,
    )
    arr = reshape(mat, size(mat, 1), size(mat, 2), 1)
    start, thin = _infer_start_thin(post.iterations)
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (operator_stats = _operator_info(post),)
    return MCMCChains.Chains(arr, all_names, sections; start = start, thin = thin, info = info)
end

"""
    MCMCChains.Chains(posts::AbstractVector{<:PhyloPosterior}; include_tree_metrics = true, include_internals = true) -> Chains

Combine multiple independent [`PhyloPosterior`](@ref) chains into a single multi-chain
`MCMCChains.Chains` object (`n_samples × n_vars × n_chains`) for multi-chain split-R̂,
ESS, and diagnostic summaries.
"""
function MCMCChains.Chains(
    posts::AbstractVector{<:PhyloInference.PhyloPosterior};
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    isempty(posts) && throw(ArgumentError("Cannot construct MCMCChains.Chains from an empty vector of PhyloPosterior"))
    n_chains = length(posts)
    mat1, all_names, _, internal_names = _extract_posterior_columns(
        posts[1];
        include_tree_metrics = include_tree_metrics,
        include_internals = include_internals,
    )
    n_iter, n_vars = size(mat1)
    arr = Array{Float64, 3}(undef, n_iter, n_vars, n_chains)
    arr[:, :, 1] = mat1
    for c in 2:n_chains
        mat_c, names_c, _, _ = _extract_posterior_columns(
            posts[c];
            include_tree_metrics = include_tree_metrics,
            include_internals = include_internals,
        )
        names_c == all_names || throw(ArgumentError("Chain $c parameter names $names_c do not match chain 1 ($all_names)"))
        size(mat_c, 1) == n_iter || throw(DimensionMismatch("Chain $c has $(size(mat_c, 1)) samples, expected $n_iter"))
        arr[:, :, c] = mat_c
    end
    start, thin = _infer_start_thin(posts[1].iterations)
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (operator_stats = [_operator_info(p) for p in posts],)
    return MCMCChains.Chains(arr, all_names, sections; start = start, thin = thin, info = info)
end

"""
    MCMCChains.Chains(res::NRPTResult; include_tree_metrics = true, include_internals = true) -> Chains

Convert the cold-chain posterior of an [`NRPTResult`](@ref) into an `MCMCChains.Chains`
object, preserving NRPT tempering diagnostics in `chn.info`.
"""
function MCMCChains.Chains(
    res::PhyloInference.NRPTResult;
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    mat, all_names, _, internal_names = _extract_posterior_columns(
        res.posterior;
        include_tree_metrics = include_tree_metrics,
        include_internals = include_internals,
    )
    arr = reshape(mat, size(mat, 1), size(mat, 2), 1)
    start, thin = _infer_start_thin(res.posterior.iterations)
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (
        operator_stats = _operator_info(res.posterior),
        betas = copy(res.betas),
        swap_rates = copy(res.swap_rates),
        round_trips = res.round_trips,
        communication_barrier = res.communication_barrier,
    )
    return MCMCChains.Chains(arr, all_names, sections; start = start, thin = thin, info = info)
end

function MCMCChains.Chains(
    results::AbstractVector{<:PhyloInference.NRPTResult};
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    isempty(results) && throw(ArgumentError("Cannot construct MCMCChains.Chains from an empty vector of NRPTResult"))
    return MCMCChains.Chains(
        [r.posterior for r in results];
        include_tree_metrics = include_tree_metrics,
        include_internals = include_internals,
    )
end

function _extract_mgp_columns(
    res::PhyloInference.MGPResult;
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    mat, all_names, param_names, internal_names = _extract_posterior_columns(
        res.posterior;
        include_tree_metrics = include_tree_metrics,
        include_internals = include_internals,
    )
    if include_internals
        d = res.diagnostics
        n = size(mat, 1)
        if length(d.exact_ll_trace) == n && length(d.surr_ll_trace) == n && length(d.delta_trace) == n
            extra = hcat(Float64.(d.exact_ll_trace), Float64.(d.surr_ll_trace), Float64.(d.delta_trace))
            mat = hcat(mat, extra)
            mgp_int = Symbol[:exact_loglik, :surrogate_loglik, :delta_loglik]
            all_names = vcat(all_names, mgp_int)
            internal_names = vcat(internal_names, mgp_int)
        end
    end
    return mat, all_names, param_names, internal_names
end

"""
    MCMCChains.Chains(res::MGPResult; include_tree_metrics = true, include_internals = true) -> Chains
    MCMCChains.Chains(results::AbstractVector{<:MGPResult}; include_tree_metrics = true, include_internals = true) -> Chains

Convert an [`MGPResult`](@ref) (or vector of independent `MGPResult` chains) into an
`MCMCChains.Chains` object, including `exact_loglik`, `surrogate_loglik`, and `delta_loglik`
in `:internals` and preserving `MGPDADiagnostics` in `chn.info.mgp_diagnostics`.
"""
function MCMCChains.Chains(
    res::PhyloInference.MGPResult;
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    mat, all_names, _, internal_names = _extract_mgp_columns(
        res;
        include_tree_metrics = include_tree_metrics,
        include_internals = include_internals,
    )
    arr = reshape(mat, size(mat, 1), size(mat, 2), 1)
    start, thin = _infer_start_thin(res.posterior.iterations)
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (
        operator_stats = _operator_info(res.posterior),
        mgp_diagnostics = res.diagnostics,
    )
    return MCMCChains.Chains(arr, all_names, sections; start = start, thin = thin, info = info)
end

function MCMCChains.Chains(
    results::AbstractVector{<:PhyloInference.MGPResult};
    include_tree_metrics::Bool = true,
    include_internals::Bool = true,
)
    isempty(results) && throw(ArgumentError("Cannot construct MCMCChains.Chains from an empty vector of MGPResult"))
    n_chains = length(results)
    mat1, all_names, _, internal_names = _extract_mgp_columns(
        results[1];
        include_tree_metrics = include_tree_metrics,
        include_internals = include_internals,
    )
    n_iter, n_vars = size(mat1)
    arr = Array{Float64, 3}(undef, n_iter, n_vars, n_chains)
    arr[:, :, 1] = mat1
    for c in 2:n_chains
        mat_c, names_c, _, _ = _extract_mgp_columns(
            results[c];
            include_tree_metrics = include_tree_metrics,
            include_internals = include_internals,
        )
        names_c == all_names || throw(ArgumentError("Chain $c parameter names $names_c do not match chain 1 ($all_names)"))
        size(mat_c, 1) == n_iter || throw(DimensionMismatch("Chain $c has $(size(mat_c, 1)) samples, expected $n_iter"))
        arr[:, :, c] = mat_c
    end
    start, thin = _infer_start_thin(results[1].posterior.iterations)
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (
        operator_stats = [_operator_info(r.posterior) for r in results],
        mgp_diagnostics = [r.diagnostics for r in results],
    )
    return MCMCChains.Chains(arr, all_names, sections; start = start, thin = thin, info = info)
end

end # module PhyloInferenceMCMCChainsExt
