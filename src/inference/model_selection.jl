# ==============================================================================
# src/inference/model_selection.jl
# Fast Bayesian phylogenetic model selection without power posteriors:
# - site_loglikelihood_matrix(dag, posterior; node = :seq)
# - waic(ll_mat)      (Watanabe 2010 WAIC + p_WAIC + SE)
# - cpo(ll_mat)       (Conditional Predictive Ordinate & LPML, RevBayes #460)
# - psis_loo(ll_mat)  (Vehtari et al. 2017 PSIS-LOO-CV + Pareto k̂ diagnostics)
# ==============================================================================

"""
    site_loglikelihood_matrix(dag::ModelDAG, post::PhyloPosterior;
                              node::Symbol = :seq) -> Matrix{Float64}

Compute the `S × N_sites` matrix of per-site log-likelihoods across all `S`
posterior draws in `post` for the clamped `PhyloCTMC` node `node`.
"""
function site_loglikelihood_matrix(
    dag::ModelDAG,
    post::PhyloPosterior;
    node::Symbol = :seq
)::Matrix{Float64}
    S = nsamples(post)
    S >= 1 || error("PhyloPosterior contains no samples")
    work = deepcopy(dag)
    nd = work.nodes[node]::StochasticNode
    aln = nd.value::SiteAlignment
    n_sites = nsites(aln)
    c_names = continuous_nodes(work)
    t_names = tree_nodes(work)

    ll_mat = Matrix{Float64}(undef, S, n_sites)
    for s in 1:S
        for cn in c_names
            set_value!(work, cn, deepcopy(post.params[cn][s]))
        end
        for tn in t_names
            set_value!(work, tn, copy(post.trees[tn][s]))
        end
        evaluate!(work; force_full = true)
        dist = nd.last_dist::PhyloCTMC
        rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
        sll = site_loglikelihoods(
            aln, dist.tree, dist.sub_model, rm, dist.clock;
            coding = dist.coding,
            root_frequencies = dist.root_frequencies,
            observation_error_prob = dist.observation_error_prob,
            observation_error_freqs = dist.observation_error_freqs
        )
        if s == 1 && length(sll) != n_sites
            ll_mat = Matrix{Float64}(undef, S, length(sll))
        end
        @inbounds ll_mat[s, :] .= sll
    end
    return ll_mat
end

"""
    waic(ll_mat::AbstractMatrix{<:Real}) -> NamedTuple

Compute the Widely Applicable Information Criterion (Watanabe 2010) from an
`S × N` matrix of pointwise log-likelihoods (`S` draws × `N` sites):
returns `(elpd_waic, p_waic, waic, se_elpd, pointwise_elpd)`.
"""
function waic(ll_mat::AbstractMatrix{<:Real})
    S, N = size(ll_mat)
    S >= 2 || error("waic requires at least 2 posterior draws")
    lppd_i = Vector{Float64}(undef, N)
    p_i = Vector{Float64}(undef, N)
    logS = log(Float64(S))
    @inbounds for j in 1:N
        col = view(ll_mat, :, j)
        m = maximum(col)
        acc = 0.0
        for s in 1:S
            acc += exp(col[s] - m)
        end
        lppd_i[j] = m + log(acc) - logS
        p_i[j] = var(col)
    end
    elpd_i = lppd_i .- p_i
    elpd_tot = sum(elpd_i)
    p_tot = sum(p_i)
    se = sqrt(N * var(elpd_i))
    return (
        elpd_waic = elpd_tot,
        p_waic = p_tot,
        waic = -2.0 * elpd_tot,
        se_elpd = se,
        pointwise_elpd = elpd_i
    )
end

"""
    cpo(ll_mat::AbstractMatrix{<:Real}) -> NamedTuple

Compute the Conditional Predictive Ordinate (CPO) for each site and the
Log Pseudo-Marginal Likelihood (`lpml = sum(log.(cpo))`, Lewis et al. 2014 /
RevBayes `#460`) from an `S × N` matrix of per-site log-likelihoods.
"""
function cpo(ll_mat::AbstractMatrix{<:Real})
    S, N = size(ll_mat)
    S >= 2 || error("cpo requires at least 2 posterior draws")
    log_cpo = Vector{Float64}(undef, N)
    logS = log(Float64(S))
    @inbounds for j in 1:N
        col = view(ll_mat, :, j)
        m = maximum(-col[s] for s in 1:S)
        acc = 0.0
        for s in 1:S
            acc += exp(-col[s] - m)
        end
        log_cpo[j] = -(m + log(acc) - logS)
    end
    lpml = sum(log_cpo)
    se = sqrt(N * var(log_cpo))
    return (lpml = lpml, se = se, log_cpo = log_cpo)
end

function _fit_gpd_k(x::Vector{Float64})
    n = length(x)
    n < 5 && return (0.0, 1.0)
    x_sorted = sort(x)
    x_max = x_sorted[end]
    x_max <= 0.0 && return (0.0, 1.0)
    m = 20 + floor(Int, sqrt(n))
    xq = x_sorted[max(1, floor(Int, 0.25 * n + 0.5))]
    xq <= 0.0 && (xq = x_max * 0.1)
    inv_xmax = 1.0 / x_max
    thetas = Vector{Float64}(undef, m)
    l_vals = Vector{Float64}(undef, m)
    for j in 1:m
        th = inv_xmax + (1.0 - sqrt(m / (j - 0.5))) / (3.0 * xq)
        if abs(th) < 1e-12 || th >= inv_xmax
            th = inv_xmax * (1.0 - 1e-6 * j)
        end
        thetas[j] = th
        k_hat = -mean(log1p(-th * v) for v in x_sorted)
        ratio = th / k_hat
        l_vals[j] = (ratio > 0.0 && isfinite(ratio)) ? n * (log(ratio) - k_hat - 1.0) : -Inf
    end
    lmax = maximum(l_vals)
    isfinite(lmax) || return (0.0, max(mean(x_sorted), 1e-12))
    w = [exp(lv - lmax) for lv in l_vals]
    w ./= sum(w)
    th_hat = sum(w[j] * thetas[j] for j in 1:m)
    k_hat = -mean(log1p(-th_hat * v) for v in x_sorted)
    sigma_hat = abs(th_hat) > 1e-12 ? (k_hat / th_hat) : mean(x_sorted)
    k_shrunk = (n * k_hat + 10.0 * 0.5) / (n + 10.0)
    return (k_shrunk, max(sigma_hat, 1e-12))
end

"""
    psis_loo(ll_mat::AbstractMatrix{<:Real}) -> NamedTuple

Compute Pareto-Smoothed Importance Sampling Leave-One-Out Cross-Validation
(PSIS-LOO; Vehtari, Gelman & Gabry 2017) from an `S × N` per-site log-likelihood
matrix. Returns `(elpd_loo, p_loo, looic, se_elpd, pareto_k, pointwise_elpd)`.
"""
function psis_loo(ll_mat::AbstractMatrix{<:Real})
    S, N = size(ll_mat)
    S >= 10 || error("psis_loo requires at least 10 posterior draws")
    elpd_i = Vector{Float64}(undef, N)
    p_i = Vector{Float64}(undef, N)
    k_hats = Vector{Float64}(undef, N)
    logS = log(Float64(S))

    M = min(floor(Int, S / 5), ceil(Int, 3.0 * sqrt(S)))
    M = max(M, 5)

    lw = Vector{Float64}(undef, S)
    for j in 1:N
        col = view(ll_mat, :, j)
        m_ll = maximum(col)
        lppd_j = m_ll + log(sum(exp(col[s] - m_ll) for s in 1:S)) - logS

        @inbounds for s in 1:S
            lw[s] = -col[s]
        end
        lw .-= maximum(lw)
        ord = sortperm(lw)
        cutoff_idx = S - M
        u = lw[ord[cutoff_idx]]
        tail_vals = Float64[exp(lw[ord[cutoff_idx + t]]) - exp(u) for t in 1:M]
        if maximum(tail_vals) <= 0.0
            k_hat = 0.0
        else
            k_hat, sig_hat = _fit_gpd_k(tail_vals)
            u_exp = exp(u)
            for t in 1:M
                p_q = (t - 0.5) / M
                q_gpd = abs(k_hat) < 1e-8 ? (-sig_hat * log1p(-p_q)) : (sig_hat / k_hat) * ((1.0 - p_q)^(-k_hat) - 1.0)
                lw[ord[cutoff_idx + t]] = min(log(u_exp + max(q_gpd, 0.0)), 0.0)
            end
        end
        k_hats[j] = k_hat
        lwm = maximum(lw)
        w_sum = sum(exp(lw[s] - lwm) for s in 1:S)
        log_w_norm = lwm + log(w_sum)

        m_num = maximum(lw[s] + col[s] for s in 1:S)
        num_sum = sum(exp(lw[s] + col[s] - m_num) for s in 1:S)
        elpd_j = (m_num + log(num_sum)) - log_w_norm
        elpd_i[j] = elpd_j
        p_i[j] = lppd_j - elpd_j
    end

    elpd_tot = sum(elpd_i)
    p_tot = sum(p_i)
    se = sqrt(N * var(elpd_i))
    return (
        elpd_loo = elpd_tot,
        p_loo = p_tot,
        looic = -2.0 * elpd_tot,
        se_elpd = se,
        pareto_k = k_hats,
        pointwise_elpd = elpd_i
    )
end
