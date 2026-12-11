# ==============================================================================
# src/likelihood/gradients.jl
# Linear-time O(N) analytical pruning gradient engine (Ji et al. 2020, MBE).
# Computes exact ∂logL/∂s_v for all branches in a single preorder + postorder
# sweep, with chain-rule pullbacks to:
#   - UnrootedTree branch lengths
#   - TimeTree internal node heights
#   - StrictClock / UncorrelatedRelaxedClock rates
# ==============================================================================

"""
    loglikelihood_and_branch_gradient!(grad_subs::AbstractVector{Float64},
                                       cache::TreeLikelihoodCache,
                                       tree::AbstractPhyloTree,
                                       sub_model::AbstractSubstitutionModel,
                                       rate_model::AbstractRateModel = UniformRates(),
                                       clock::AbstractClockModel = NoClock()) -> Float64

Compute the exact phylogenetic log-likelihood AND fill `grad_subs[v] = ∂logL / ∂s_v`
for every non-root branch `(parent[v], v)` in linear \$O(N)\$ time via postorder
downward partials + preorder upward partials (Ji et al. 2020).
"""
function loglikelihood_and_branch_gradient!(
    grad_subs::AbstractVector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock()
)
    # 1. Full postorder pass populates partials, msg_bufs, P_bufs, cat_post, and loglik
    ll = tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; force_full=true, populate_msgs=true)
    fill!(grad_subs, 0.0)
    isfinite(ll) || return ll

    models, rates, _ = _expand_rate_components(sub_model, rate_model)
    ns = cache.nstates
    np = cache.npatterns
    nc = cache.ncats
    r = root_node(tree)

    # 2. Initialize upward partial at root: up_partials[r][i, p, c] = π_c[i]
    up_r = cache.up_partials[r]
    @inbounds for c in 1:nc
        pi_c = frequencies(models[c])
        for p in 1:np
            for i in 1:ns
                up_r[i, p, c] = pi_c[i]
            end
        end
    end

    # Reuse preallocated parent-side buffer q_v (ns × np × nc) from cache
    q_buf = cache.q_buf
    dmsg = cache.grad_scratch # ns × np
    pat_w = cache.weights
    cat_post = cache.cat_post

    # 3. Preorder pass: compute q_v for each child v of u, evaluate ∂logL/∂s_v,
    #    and propagate upward partial up_partials[v] = P_v' * q_v!
    for u in preorder_nodes(tree)
        ch = tree.children[u]
        isempty(ch) && continue
        up_u = cache.up_partials[u]
        nch = length(ch)

        for (ci_idx, v) in enumerate(ch)
            # Build q_v = up_u ⊙ ∏_{w != v} msg_bufs[w]
            copyto!(q_buf, up_u)
            @inbounds for (wj_idx, w) in enumerate(ch)
                wj_idx == ci_idx && continue
                msg_w = cache.msg_bufs[w]
                @simd for idx in eachindex(q_buf)
                    q_buf[idx] *= msg_w[idx]
                end
            end

            # Rescale q_v column-wise to avoid underflow when propagating downward
            @inbounds for c in 1:nc, p in 1:np
                mmax = 0.0
                for s in 1:ns
                    val = q_buf[s, p, c]
                    if val > mmax
                        mmax = val
                    end
                end
                if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                    inv_m = 1.0 / mmax
                    @simd for s in 1:ns
                        q_buf[s, p, c] *= inv_m
                    end
                end
            end

            # Compute P_v and dP_v for branch v across all categories
            sv = cache.subs_buf[v]
            P_v = cache.P_bufs[v]
            dP_v = cache.dP_bufs[v]
            @inbounds for c in 1:nc
                transition_and_derivative!(view(P_v, :, 1:ns, c), view(dP_v, :, :, c), models[c], rates[c] * sv)
            end

            child_p = cache.partials[v][cache.active_slot[v]]
            msg_v = cache.msg_bufs[v]

            # Accumulate ∂logL/∂s_v = sum_p w_p * sum_c γ_{p,c} * r_c * <q_v, dP_v * child_p> / <q_v, msg_v>
            g_v = 0.0
            for c in 1:nc
                rc = rates[c]
                if rc != 0.0
                    # dmsg = dP_v[:, :, c] * child_p[:, :, c]
                    mul!(dmsg, view(dP_v, :, :, c), view(child_p, :, :, c))
                    @inbounds for p in 1:np
                        num = 0.0
                        den = 0.0
                        @simd for i in 1:ns
                            qi = q_buf[i, p, c]
                            num += qi * dmsg[i, p]
                            den += qi * msg_v[i, p, c]
                        end
                        if den > 0.0
                            g_v += pat_w[p] * cat_post[p, c] * rc * (num / den)
                        end
                    end
                end
            end
            @inbounds grad_subs[v] = g_v

            # Propagate upward partial to child v if v is internal: up_v[:, :, c] = P_v[:, :, c]' * q_v[:, :, c]
            if !isempty(tree.children[v])
                up_v = cache.up_partials[v]
                for c in 1:nc
                    mul!(view(up_v, :, :, c), transpose(view(P_v, :, 1:ns, c)), view(q_buf, :, :, c))
                end
            end
        end
    end

    return ll
end

"""
    loglikelihood_and_height_gradient!(grad_heights::AbstractVector{Float64},
                                       cache::TreeLikelihoodCache,
                                       tree::TimeTree,
                                       sub_model::AbstractSubstitutionModel,
                                       rate_model::AbstractRateModel = UniformRates(),
                                       clock::AbstractClockModel = StrictClock(1.0)) -> (ll, grad_subs)

Compute the exact log-likelihood and analytical gradient with respect to every
internal node height `h[u]` (`u > ntips`) of a [`TimeTree`](@ref) in \$O(N)\$ time.
`grad_heights` has length `ntotal_nodes(tree)` (tip entries are set to `0.0`).
"""
function loglikelihood_and_height_gradient!(
    grad_heights::AbstractVector{Float64},
    cache::TreeLikelihoodCache,
    tree::TimeTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = StrictClock(1.0)
)
    ntot = ntotal_nodes(tree)
    grad_subs = Vector{Float64}(undef, ntot)
    ll = loglikelihood_and_branch_gradient!(grad_subs, cache, tree, sub_model, rate_model, clock)
    fill!(grad_heights, 0.0)
    isfinite(ll) || return ll, grad_subs

    rates = clock isa LocalClock ? effective_branch_rates(clock, tree) : nothing
    r = root_node(tree)
    @inbounds for u in (tree.ntips + 1):ntot
        g = 0.0
        for c in tree.children[u]
            rc = rates === nothing ? branch_rate(clock, c) : rates[c]
            g += rc * grad_subs[c]
        end
        if u != r
            ru = rates === nothing ? branch_rate(clock, u) : rates[u]
            g -= ru * grad_subs[u]
        end
        grad_heights[u] = g
    end
    return ll, grad_subs
end

"""
    clock_rate_gradient(grad_subs::AbstractVector{Float64}, clock::StrictClock, tree::TimeTree) -> Float64

Exact analytical derivative `∂logL / ∂rate` for a [`StrictClock`](@ref).
"""
function clock_rate_gradient(grad_subs::AbstractVector{Float64}, ::StrictClock, tree::TimeTree)
    r = root_node(tree)
    g = 0.0
    @inbounds for v in 1:ntotal_nodes(tree)
        v == r && continue
        g += tree.branch_length[v] * grad_subs[v]
    end
    return g
end

"""
    clock_rate_gradient(grad_subs::AbstractVector{Float64}, clock::UncorrelatedRelaxedClock, tree::TimeTree) -> Vector{Float64}

Exact analytical derivative `∂logL / ∂branch_rates[v]` for every branch of an
[`UncorrelatedRelaxedClock`](@ref).
"""
function clock_rate_gradient(grad_subs::AbstractVector{Float64}, ::UncorrelatedRelaxedClock, tree::TimeTree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    g = zeros(Float64, ntot)
    @inbounds for v in 1:ntot
        v == r && continue
        g[v] = tree.branch_length[v] * grad_subs[v]
    end
    return g
end

# ------------------------------------------------------------------------------
# Full Analytical Adjoint Engine (Single O(N) Pass):
# Computes simultaneously:
#   - grad_subs[v]      = ∂logL / ∂s_v    (all branches)
#   - grad_Q            = ∂logL / ∂Q      (S × S Frechet adjoint, single-model)
#   - grad_pi           = ∂logL / ∂π      (S-vector root frequency adjoint)
#   - grad_cat_rates[c] = ∂logL / ∂r_c    (RHAS category rate derivatives)
#   - grad_cat_weights[c] = ∂logL / ∂w_c  (RHAS category weight derivatives)
# ------------------------------------------------------------------------------

struct FullLikelihoodAdjoint
    loglik::Float64
    grad_subs::Vector{Float64}
    grad_Q::Matrix{Float64}
    grad_pi::Vector{Float64}
    grad_cat_rates::Vector{Float64}
    grad_cat_weights::Vector{Float64}
end

"""
    loglikelihood_and_full_adjoint(cache, tree, sub_model, rate_model, clock) -> FullLikelihoodAdjoint

Compute the phylogenetic log-likelihood AND exact analytical partial derivatives
with respect to ALL branch substitution lengths `s_v`, the substitution rate
matrix `Q` (via Daleckii-Krein Frechet adjoint), equilibrium frequencies `π`,
and RHAS category rates `r_c` and weights `w_c` in a **single \$O(N)\$ pass**
(zero extra tree traversals regardless of parameter count).
"""
function loglikelihood_and_full_adjoint(
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::M,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock()
) where {M<:AbstractSubstitutionModel}
    ntot = ntotal_nodes(tree)
    ns = cache.nstates
    np = cache.npatterns
    nc = cache.ncats
    grad_subs = zeros(Float64, ntot)
    grad_Q = zeros(Float64, ns, ns)
    grad_pi = zeros(Float64, ns)
    grad_cat_rates = zeros(Float64, nc)
    grad_cat_weights = zeros(Float64, nc)

    ll = tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; force_full=true, populate_msgs=true)
    isfinite(ll) || return FullLikelihoodAdjoint(ll, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)

    is_mix = sub_model isa MixtureSubstitutionModel
    models = is_mix ? first(_expand_rate_components(sub_model, rate_model)) : nothing
    rates, weights = if is_mix
        _, r_m, w_m = _expand_rate_components(sub_model, rate_model)
        r_m, w_m
    else
        category_rates(rate_model), category_weights(rate_model)
    end
    r = root_node(tree)
    pat_w = cache.weights
    cat_post = cache.cat_post

    # 1. Exact root frequency gradient ∂logL/∂π and category weight gradient ∂logL/∂w_c
    root_p = cache.partials[r][cache.active_slot[r]]
    @inbounds for c in 1:nc
        pi_c = is_mix ? frequencies((models::Vector{AbstractSubstitutionModel})[c]) : frequencies(sub_model)
        wc = weights[c]
        gw = 0.0
        for p in 1:np
            w_gam = pat_w[p] * cat_post[p, c]
            if wc > 0.0
                gw += w_gam / wc
            end
            if !is_mix
                s = 0.0
                @simd for i in 1:ns
                    s += pi_c[i] * root_p[i, p, c]
                end
                if s > 0.0
                    fac = w_gam / s
                    @simd for i in 1:ns
                        grad_pi[i] += fac * root_p[i, p, c]
                    end
                end
            end
        end
        grad_cat_weights[c] = gw
    end

    # 2. Initialize upward partial at root
    up_r = cache.up_partials[r]
    @inbounds for c in 1:nc
        pi_c = is_mix ? frequencies((models::Vector{AbstractSubstitutionModel})[c]) : frequencies(sub_model)
        for p in 1:np
            for i in 1:ns
                up_r[i, p, c] = pi_c[i]
            end
        end
    end

    # Preallocate small S×S adjoint accumulators (tiny: 4×4 for DNA, 20×20 for AA, 61×61 for Codon)
    ecache = is_mix ? nothing : eigen_cache(sub_model)
    M_acc = zeros(Float64, ns, ns)
    H_vc = Matrix{Float64}(undef, ns, ns)
    tmp1 = Matrix{Float64}(undef, ns, ns)
    tmp2 = Matrix{Float64}(undef, ns, ns)
    exp_buf = Vector{Float64}(undef, ns)
    q_weighted = cache.grad_scratch # ns × np
    q_buf = cache.q_buf

    # 3. Single preorder pass: accumulate branch gradients, RHAS rate gradients, AND Frechet Q adjoint!
    for u in preorder_nodes(tree)
        ch = tree.children[u]
        isempty(ch) && continue
        up_u = cache.up_partials[u]

        for (ci_idx, v) in enumerate(ch)
            copyto!(q_buf, up_u)
            @inbounds for (wj_idx, w) in enumerate(ch)
                wj_idx == ci_idx && continue
                msg_w = cache.msg_bufs[w]
                @simd for idx in eachindex(q_buf)
                    q_buf[idx] *= msg_w[idx]
                end
            end

            # Underflow guard for q_buf
            @inbounds for c in 1:nc, p in 1:np
                mmax = 0.0
                for s in 1:ns
                    val = q_buf[s, p, c]
                    if val > mmax
                        mmax = val
                    end
                end
                if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                    inv_m = 1.0 / mmax
                    @simd for s in 1:ns
                        q_buf[s, p, c] *= inv_m
                    end
                end
            end

            sv = cache.subs_buf[v]
            P_v = cache.P_bufs[v]
            dP_v = cache.dP_bufs[v]
            @inbounds for c in 1:nc
                m_c = is_mix ? (models::Vector{AbstractSubstitutionModel})[c] : sub_model
                transition_and_derivative!(view(P_v, :, 1:ns, c), view(dP_v, :, :, c), m_c, rates[c] * sv)
            end

            child_p = cache.partials[v][cache.active_slot[v]]
            msg_v = cache.msg_bufs[v]

            g_v = 0.0
            for c in 1:nc
                rc = rates[c]
                t_vc = rc * sv
                # Build weighted parent partial: q_weighted[i, p] = (w_p * γ_{p,c} / <q, m>) * q_buf[i, p, c]
                @inbounds for p in 1:np
                    den = 0.0
                    @simd for i in 1:ns
                        den += q_buf[i, p, c] * msg_v[i, p, c]
                    end
                    if den > 0.0
                        fac = (pat_w[p] * cat_post[p, c]) / den
                        @simd for i in 1:ns
                            q_weighted[i, p] = fac * q_buf[i, p, c]
                        end
                    else
                        @simd for i in 1:ns
                            q_weighted[i, p] = 0.0
                        end
                    end
                end

                # Compute S×S branch sufficient statistic H_vc = q_weighted * child_p[:, :, c]'
                mul!(H_vc, q_weighted, transpose(view(child_p, :, :, c)))

                # Exact derivative ∂logL / ∂t_vc = <H_vc, dP_v[:, :, c]>_F
                dt_deriv = 0.0
                @inbounds for j in 1:ns, i in 1:ns
                    dt_deriv += H_vc[i, j] * dP_v[i, j, c]
                end
                g_v += rc * dt_deriv
                @inbounds grad_cat_rates[c] += sv * dt_deriv

                # Exact Frechet adjoint accumulation for ∂logL / ∂Q (scaled by rc*sv via E(rc*sv), chain rule * rc!)
                if !is_mix && rc > 0.0 && sv > 0.0
                    # Since P(t_vc) = exp((rc * sv) * Q), ∂P/∂Q = (rc * sv) * Frechet(Q * t_vc) / t_vc
                    # Wait: exp(Q * t) has Frechet derivative U * ((U⁻¹ (t * dQ) U) ⊙ E_1(t)) * U⁻¹
                    # Note E(t)[a,b] = (exp(λ_a t) - exp(λ_b t))/(λ_a - λ_b) ALREADY includes the factor t!
                    # Let's verify: at λ_a = λ_b, E(t) = t * exp(λ_a t), and ∂/∂Q exp(Q t) at scalar q is t * exp(q t)!
                    # YES! E(t) is the exact divided difference for ∂/∂Q exp(Q * t) with t = rc * sv!
                    accumulate_frechet_adjoint!(M_acc, H_vc, ecache::ReversibleEigenCache, t_vc, tmp1, tmp2, exp_buf)
                end
            end
            @inbounds grad_subs[v] = g_v

            # Propagate upward partial to child v if v is internal
            if !isempty(tree.children[v])
                up_v = cache.up_partials[v]
                for c in 1:nc
                    mul!(view(up_v, :, :, c), transpose(view(P_v, :, 1:ns, c)), view(q_buf, :, :, c))
                end
            end
        end
    end

    if !is_mix
        finalize_frechet_adjoint!(grad_Q, M_acc, ecache::ReversibleEigenCache, tmp1)
    end

    return FullLikelihoodAdjoint(ll, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)
end
