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
# ==============================================================================
# Fused 4-state DNA register-resident preorder kernels & single-barrier threading
# ==============================================================================

function _branch_grad_slice_dna4!(
    grad_subs_loc::Vector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    p_lo::Int, p_hi::Int
)
    nc = cache.ncats
    pat_w = cache.weights
    cat_post = cache.cat_post
    r = root_node(tree)

    @inbounds for u in pre
        ch = tree.children[u]
        nch = length(ch)
        nch == 0 && continue
        up_u = cache.up_partials[u]

        for ci_idx in 1:nch
            v = ch[ci_idx]
            P_v = cache.P_bufs[v]
            dP_v = cache.dP_bufs[v]
            child_p = cache.partials[v][cache.active_slot[v]]
            msg_v = cache.msg_bufs[v]
            v_is_int = !isempty(tree.children[v])
            up_v = v_is_int ? cache.up_partials[v] : up_u

            g_v = 0.0
            for c in 1:nc
                rc = rates[c]
                has_d = (rc != 0.0)
                # Load 4x4 P_v and dP_v into registers
                p11 = P_v[1,1,c]; p21 = P_v[2,1,c]; p31 = P_v[3,1,c]; p41 = P_v[4,1,c]
                p12 = P_v[1,2,c]; p22 = P_v[2,2,c]; p32 = P_v[3,2,c]; p42 = P_v[4,2,c]
                p13 = P_v[1,3,c]; p23 = P_v[2,3,c]; p33 = P_v[3,3,c]; p43 = P_v[4,3,c]
                p14 = P_v[1,4,c]; p24 = P_v[2,4,c]; p34 = P_v[3,4,c]; p44 = P_v[4,4,c]

                d11 = dP_v[1,1,c]; d21 = dP_v[2,1,c]; d31 = dP_v[3,1,c]; d41 = dP_v[4,1,c]
                d12 = dP_v[1,2,c]; d22 = dP_v[2,2,c]; d32 = dP_v[3,2,c]; d42 = dP_v[4,2,c]
                d13 = dP_v[1,3,c]; d23 = dP_v[2,3,c]; d33 = dP_v[3,3,c]; d43 = dP_v[4,3,c]
                d14 = dP_v[1,4,c]; d24 = dP_v[2,4,c]; d34 = dP_v[3,4,c]; d44 = dP_v[4,4,c]

                if nch == 2
                    msg_w = cache.msg_bufs[ch[3 - ci_idx]]
                    for p in p_lo:p_hi
                        q1 = up_u[1,p,c] * msg_w[1,p,c]
                        q2 = up_u[2,p,c] * msg_w[2,p,c]
                        q3 = up_u[3,p,c] * msg_w[3,p,c]
                        q4 = up_u[4,p,c] * msg_w[4,p,c]
                        mmax = max(max(q1, q2), max(q3, q4))
                        if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                            im = 1.0 / mmax
                            q1 *= im; q2 *= im; q3 *= im; q4 *= im
                        end
                        if has_d
                            den = muladd(q1, msg_v[1,p,c], muladd(q2, msg_v[2,p,c], muladd(q3, msg_v[3,p,c], q4 * msg_v[4,p,c])))
                            if den > 0.0
                                c1 = child_p[1,p,c]; c2 = child_p[2,p,c]; c3 = child_p[3,p,c]; c4 = child_p[4,p,c]
                                dm1 = muladd(d11, c1, muladd(d12, c2, muladd(d13, c3, d14 * c4)))
                                dm2 = muladd(d21, c1, muladd(d22, c2, muladd(d23, c3, d24 * c4)))
                                dm3 = muladd(d31, c1, muladd(d32, c2, muladd(d33, c3, d34 * c4)))
                                dm4 = muladd(d41, c1, muladd(d42, c2, muladd(d43, c3, d44 * c4)))
                                num = muladd(q1, dm1, muladd(q2, dm2, muladd(q3, dm3, q4 * dm4)))
                                g_v += pat_w[p] * cat_post[p,c] * rc * (num / den)
                            end
                        end
                        if v_is_int
                            up_v[1,p,c] = muladd(p11, q1, muladd(p21, q2, muladd(p31, q3, p41 * q4)))
                            up_v[2,p,c] = muladd(p12, q1, muladd(p22, q2, muladd(p32, q3, p42 * q4)))
                            up_v[3,p,c] = muladd(p13, q1, muladd(p23, q2, muladd(p33, q3, p43 * q4)))
                            up_v[4,p,c] = muladd(p14, q1, muladd(p24, q2, muladd(p34, q3, p44 * q4)))
                        end
                    end
                else
                    for p in p_lo:p_hi
                        q1 = up_u[1,p,c]; q2 = up_u[2,p,c]; q3 = up_u[3,p,c]; q4 = up_u[4,p,c]
                        for wj_idx in 1:nch
                            wj_idx == ci_idx && continue
                            msg_w = cache.msg_bufs[ch[wj_idx]]
                            q1 *= msg_w[1,p,c]; q2 *= msg_w[2,p,c]; q3 *= msg_w[3,p,c]; q4 *= msg_w[4,p,c]
                        end
                        mmax = max(max(q1, q2), max(q3, q4))
                        if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                            im = 1.0 / mmax
                            q1 *= im; q2 *= im; q3 *= im; q4 *= im
                        end
                        if has_d
                            den = muladd(q1, msg_v[1,p,c], muladd(q2, msg_v[2,p,c], muladd(q3, msg_v[3,p,c], q4 * msg_v[4,p,c])))
                            if den > 0.0
                                c1 = child_p[1,p,c]; c2 = child_p[2,p,c]; c3 = child_p[3,p,c]; c4 = child_p[4,p,c]
                                dm1 = muladd(d11, c1, muladd(d12, c2, muladd(d13, c3, d14 * c4)))
                                dm2 = muladd(d21, c1, muladd(d22, c2, muladd(d23, c3, d24 * c4)))
                                dm3 = muladd(d31, c1, muladd(d32, c2, muladd(d33, c3, d34 * c4)))
                                dm4 = muladd(d41, c1, muladd(d42, c2, muladd(d43, c3, d44 * c4)))
                                num = muladd(q1, dm1, muladd(q2, dm2, muladd(q3, dm3, q4 * dm4)))
                                g_v += pat_w[p] * cat_post[p,c] * rc * (num / den)
                            end
                        end
                        if v_is_int
                            up_v[1,p,c] = muladd(p11, q1, muladd(p21, q2, muladd(p31, q3, p41 * q4)))
                            up_v[2,p,c] = muladd(p12, q1, muladd(p22, q2, muladd(p32, q3, p42 * q4)))
                            up_v[3,p,c] = muladd(p13, q1, muladd(p23, q2, muladd(p33, q3, p43 * q4)))
                            up_v[4,p,c] = muladd(p14, q1, muladd(p24, q2, muladd(p34, q3, p44 * q4)))
                        end
                    end
                end
            end
            grad_subs_loc[v] = g_v
        end
    end
end

function _branch_grad_slice_general!(
    grad_subs_loc::Vector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    p_lo::Int, p_hi::Int
)
    ns = cache.nstates
    nc = cache.ncats
    pat_w = cache.weights
    cat_post = cache.cat_post
    q_buf = cache.q_buf
    dmsg = cache.grad_scratch
    rng_p = p_lo:p_hi

    for u in pre
        ch = tree.children[u]
        isempty(ch) && continue
        up_u = cache.up_partials[u]

        for (ci_idx, v) in enumerate(ch)
            @inbounds for c in 1:nc, p in rng_p, s in 1:ns
                q_buf[s, p, c] = up_u[s, p, c]
            end
            @inbounds for (wj_idx, w) in enumerate(ch)
                wj_idx == ci_idx && continue
                msg_w = cache.msg_bufs[w]
                for c in 1:nc, p in rng_p, s in 1:ns
                    q_buf[s, p, c] *= msg_w[s, p, c]
                end
            end
            @inbounds for c in 1:nc, p in rng_p
                mmax = 0.0
                for s in 1:ns
                    val = q_buf[s, p, c]
                    if val > mmax; mmax = val; end
                end
                if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                    inv_m = 1.0 / mmax
                    @simd for s in 1:ns
                        q_buf[s, p, c] *= inv_m
                    end
                end
            end

            P_v = cache.P_bufs[v]
            dP_v = cache.dP_bufs[v]
            child_p = cache.partials[v][cache.active_slot[v]]
            msg_v = cache.msg_bufs[v]

            g_v = 0.0
            for c in 1:nc
                rc = rates[c]
                if rc != 0.0
                    mul!(view(dmsg, :, rng_p), view(dP_v, :, :, c), view(child_p, :, rng_p, c))
                    @inbounds for p in rng_p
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
            @inbounds grad_subs_loc[v] = g_v

            if !isempty(tree.children[v])
                up_v = cache.up_partials[v]
                for c in 1:nc
                    mul!(view(up_v, :, rng_p, c), transpose(view(P_v, :, 1:ns, c)), view(q_buf, :, rng_p, c))
                end
            end
        end
    end
end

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
    ntot = ntotal_nodes(tree)
    r = root_node(tree)

    # 2. Precompute P_v and dP_v for every non-root branch once (read-only inside threaded barrier)
    pre = preorder_nodes(tree)
    @inbounds for v in pre
        v == r && continue
        sv = cache.subs_buf[v]
        P_v = cache.P_bufs[v]
        dP_v = cache.dP_bufs[v]
        for c in 1:nc
            transition_and_derivative!(view(P_v, :, 1:ns, c), view(dP_v, :, :, c), models[c], rates[c] * sv)
        end
    end

    # 3. Initialize upward partial at root: up_partials[r][i, p, c] = π_c[i]
    up_r = cache.up_partials[r]
    @inbounds for c in 1:nc
        pi_c = frequencies(models[c])
        for p in 1:np
            for i in 1:ns
                up_r[i, p, c] = pi_c[i]
            end
        end
    end

    # 4. Single-barrier parallel preorder pass over disjoint pattern slices
    nw = (cache.threaded && Threads.nthreads() > 1 && np >= 64) ? min(Threads.nthreads(), max(1, cld(np, 32))) : 1
    if nw == 1
        gloc = zeros(Float64, ntot)
        if ns == 4
            _branch_grad_slice_dna4!(gloc, cache, tree, pre, rates, 1, np)
        else
            _branch_grad_slice_general!(gloc, cache, tree, pre, rates, 1, np)
        end
        copyto!(grad_subs, gloc)
    else
        glocs = [zeros(Float64, ntot) for _ in 1:nw]
        Threads.@threads :static for tid in 1:nw
            p_lo = div((tid - 1) * np, nw) + 1
            p_hi = div(tid * np, nw)
            if p_lo <= p_hi
                if ns == 4
                    _branch_grad_slice_dna4!(glocs[tid], cache, tree, pre, rates, p_lo, p_hi)
                else
                    _branch_grad_slice_general!(glocs[tid], cache, tree, pre, rates, p_lo, p_hi)
                end
            end
        end
        @inbounds for tid in 1:nw
            gl = glocs[tid]
            for v in 1:ntot
                grad_subs[v] += gl[v]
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
function _full_adjoint_slice_dna4!(
    grad_subs_loc::Vector{Float64},
    grad_cat_rates_loc::Vector{Float64},
    M_acc_loc::Matrix{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    ecache::Union{Nothing, ReversibleEigenCache},
    is_mix::Bool,
    p_lo::Int, p_hi::Int
)
    nc = cache.ncats
    pat_w = cache.weights
    cat_post = cache.cat_post
    H_vc = Matrix{Float64}(undef, 4, 4)
    tmp1 = Matrix{Float64}(undef, 4, 4)
    tmp2 = Matrix{Float64}(undef, 4, 4)
    exp_buf = Vector{Float64}(undef, 4)

    @inbounds for u in pre
        ch = tree.children[u]
        nch = length(ch)
        nch == 0 && continue
        up_u = cache.up_partials[u]

        for ci_idx in 1:nch
            v = ch[ci_idx]
            sv = cache.subs_buf[v]
            P_v = cache.P_bufs[v]
            dP_v = cache.dP_bufs[v]
            child_p = cache.partials[v][cache.active_slot[v]]
            msg_v = cache.msg_bufs[v]
            v_is_int = !isempty(tree.children[v])
            up_v = v_is_int ? cache.up_partials[v] : up_u

            g_v = 0.0
            for c in 1:nc
                rc = rates[c]
                t_vc = rc * sv
                p11 = P_v[1,1,c]; p21 = P_v[2,1,c]; p31 = P_v[3,1,c]; p41 = P_v[4,1,c]
                p12 = P_v[1,2,c]; p22 = P_v[2,2,c]; p32 = P_v[3,2,c]; p42 = P_v[4,2,c]
                p13 = P_v[1,3,c]; p23 = P_v[2,3,c]; p33 = P_v[3,3,c]; p43 = P_v[4,3,c]
                p14 = P_v[1,4,c]; p24 = P_v[2,4,c]; p34 = P_v[3,4,c]; p44 = P_v[4,4,c]

                # Accumulate 4x4 branch sufficient statistic H_vc in 16 scalar registers!
                h11=0.0; h21=0.0; h31=0.0; h41=0.0
                h12=0.0; h22=0.0; h32=0.0; h42=0.0
                h13=0.0; h23=0.0; h33=0.0; h43=0.0
                h14=0.0; h24=0.0; h34=0.0; h44=0.0

                if nch == 2
                    msg_w = cache.msg_bufs[ch[3 - ci_idx]]
                    for p in p_lo:p_hi
                        q1 = up_u[1,p,c] * msg_w[1,p,c]
                        q2 = up_u[2,p,c] * msg_w[2,p,c]
                        q3 = up_u[3,p,c] * msg_w[3,p,c]
                        q4 = up_u[4,p,c] * msg_w[4,p,c]
                        mmax = max(max(q1, q2), max(q3, q4))
                        if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                            im = 1.0 / mmax
                            q1 *= im; q2 *= im; q3 *= im; q4 *= im
                        end
                        den = muladd(q1, msg_v[1,p,c], muladd(q2, msg_v[2,p,c], muladd(q3, msg_v[3,p,c], q4 * msg_v[4,p,c])))
                        if den > 0.0
                            fac = (pat_w[p] * cat_post[p,c]) / den
                            fq1 = fac * q1; fq2 = fac * q2; fq3 = fac * q3; fq4 = fac * q4
                            c1 = child_p[1,p,c]; c2 = child_p[2,p,c]; c3 = child_p[3,p,c]; c4 = child_p[4,p,c]
                            h11 = muladd(fq1, c1, h11); h21 = muladd(fq2, c1, h21); h31 = muladd(fq3, c1, h31); h41 = muladd(fq4, c1, h41)
                            h12 = muladd(fq1, c2, h12); h22 = muladd(fq2, c2, h22); h32 = muladd(fq3, c2, h32); h42 = muladd(fq4, c2, h42)
                            h13 = muladd(fq1, c3, h13); h23 = muladd(fq2, c3, h23); h33 = muladd(fq3, c3, h33); h43 = muladd(fq4, c3, h43)
                            h14 = muladd(fq1, c4, h14); h24 = muladd(fq2, c4, h24); h34 = muladd(fq3, c4, h34); h44 = muladd(fq4, c4, h44)
                        end
                        if v_is_int
                            up_v[1,p,c] = muladd(p11, q1, muladd(p21, q2, muladd(p31, q3, p41 * q4)))
                            up_v[2,p,c] = muladd(p12, q1, muladd(p22, q2, muladd(p32, q3, p42 * q4)))
                            up_v[3,p,c] = muladd(p13, q1, muladd(p23, q2, muladd(p33, q3, p43 * q4)))
                            up_v[4,p,c] = muladd(p14, q1, muladd(p24, q2, muladd(p34, q3, p44 * q4)))
                        end
                    end
                else
                    for p in p_lo:p_hi
                        q1 = up_u[1,p,c]; q2 = up_u[2,p,c]; q3 = up_u[3,p,c]; q4 = up_u[4,p,c]
                        for wj_idx in 1:nch
                            wj_idx == ci_idx && continue
                            msg_w = cache.msg_bufs[ch[wj_idx]]
                            q1 *= msg_w[1,p,c]; q2 *= msg_w[2,p,c]; q3 *= msg_w[3,p,c]; q4 *= msg_w[4,p,c]
                        end
                        mmax = max(max(q1, q2), max(q3, q4))
                        if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                            im = 1.0 / mmax
                            q1 *= im; q2 *= im; q3 *= im; q4 *= im
                        end
                        den = muladd(q1, msg_v[1,p,c], muladd(q2, msg_v[2,p,c], muladd(q3, msg_v[3,p,c], q4 * msg_v[4,p,c])))
                        if den > 0.0
                            fac = (pat_w[p] * cat_post[p,c]) / den
                            fq1 = fac * q1; fq2 = fac * q2; fq3 = fac * q3; fq4 = fac * q4
                            c1 = child_p[1,p,c]; c2 = child_p[2,p,c]; c3 = child_p[3,p,c]; c4 = child_p[4,p,c]
                            h11 = muladd(fq1, c1, h11); h21 = muladd(fq2, c1, h21); h31 = muladd(fq3, c1, h31); h41 = muladd(fq4, c1, h41)
                            h12 = muladd(fq1, c2, h12); h22 = muladd(fq2, c2, h22); h32 = muladd(fq3, c2, h32); h42 = muladd(fq4, c2, h42)
                            h13 = muladd(fq1, c3, h13); h23 = muladd(fq2, c3, h23); h33 = muladd(fq3, c3, h33); h43 = muladd(fq4, c3, h43)
                            h14 = muladd(fq1, c4, h14); h24 = muladd(fq2, c4, h24); h34 = muladd(fq3, c4, h34); h44 = muladd(fq4, c4, h44)
                        end
                        if v_is_int
                            up_v[1,p,c] = muladd(p11, q1, muladd(p21, q2, muladd(p31, q3, p41 * q4)))
                            up_v[2,p,c] = muladd(p12, q1, muladd(p22, q2, muladd(p32, q3, p42 * q4)))
                            up_v[3,p,c] = muladd(p13, q1, muladd(p23, q2, muladd(p33, q3, p43 * q4)))
                            up_v[4,p,c] = muladd(p14, q1, muladd(p24, q2, muladd(p34, q3, p44 * q4)))
                        end
                    end
                end

                H_vc[1,1]=h11; H_vc[2,1]=h21; H_vc[3,1]=h31; H_vc[4,1]=h41
                H_vc[1,2]=h12; H_vc[2,2]=h22; H_vc[3,2]=h32; H_vc[4,2]=h42
                H_vc[1,3]=h13; H_vc[2,3]=h23; H_vc[3,3]=h33; H_vc[4,3]=h43
                H_vc[1,4]=h14; H_vc[2,4]=h24; H_vc[3,4]=h34; H_vc[4,4]=h44

                dt_deriv = 0.0
                for j in 1:4, i in 1:4
                    dt_deriv += H_vc[i, j] * dP_v[i, j, c]
                end
                g_v += rc * dt_deriv
                grad_cat_rates_loc[c] += sv * dt_deriv

                if !is_mix && rc > 0.0 && sv > 0.0
                    accumulate_frechet_adjoint!(M_acc_loc, H_vc, ecache::ReversibleEigenCache, t_vc, tmp1, tmp2, exp_buf)
                end
            end
            grad_subs_loc[v] = g_v
        end
    end
end

function _full_adjoint_slice_general!(
    grad_subs_loc::Vector{Float64},
    grad_cat_rates_loc::Vector{Float64},
    M_acc_loc::Matrix{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    ecache::Union{Nothing, ReversibleEigenCache},
    is_mix::Bool,
    p_lo::Int, p_hi::Int
)
    ns = cache.nstates
    nc = cache.ncats
    pat_w = cache.weights
    cat_post = cache.cat_post
    q_buf = cache.q_buf
    q_weighted = cache.grad_scratch
    rng_p = p_lo:p_hi
    H_vc = Matrix{Float64}(undef, ns, ns)
    tmp1 = Matrix{Float64}(undef, ns, ns)
    tmp2 = Matrix{Float64}(undef, ns, ns)
    exp_buf = Vector{Float64}(undef, ns)

    for u in pre
        ch = tree.children[u]
        isempty(ch) && continue
        up_u = cache.up_partials[u]

        for (ci_idx, v) in enumerate(ch)
            @inbounds for c in 1:nc, p in rng_p, s in 1:ns
                q_buf[s, p, c] = up_u[s, p, c]
            end
            @inbounds for (wj_idx, w) in enumerate(ch)
                wj_idx == ci_idx && continue
                msg_w = cache.msg_bufs[w]
                for c in 1:nc, p in rng_p, s in 1:ns
                    q_buf[s, p, c] *= msg_w[s, p, c]
                end
            end
            @inbounds for c in 1:nc, p in rng_p
                mmax = 0.0
                for s in 1:ns
                    val = q_buf[s, p, c]
                    if val > mmax; mmax = val; end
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
            child_p = cache.partials[v][cache.active_slot[v]]
            msg_v = cache.msg_bufs[v]

            g_v = 0.0
            for c in 1:nc
                rc = rates[c]
                t_vc = rc * sv
                @inbounds for p in rng_p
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

                mul!(H_vc, view(q_weighted, :, rng_p), transpose(view(child_p, :, rng_p, c)))

                dt_deriv = 0.0
                @inbounds for j in 1:ns, i in 1:ns
                    dt_deriv += H_vc[i, j] * dP_v[i, j, c]
                end
                g_v += rc * dt_deriv
                @inbounds grad_cat_rates_loc[c] += sv * dt_deriv

                if !is_mix && rc > 0.0 && sv > 0.0
                    accumulate_frechet_adjoint!(M_acc_loc, H_vc, ecache::ReversibleEigenCache, t_vc, tmp1, tmp2, exp_buf)
                end
            end
            @inbounds grad_subs_loc[v] = g_v

            if !isempty(tree.children[v])
                up_v = cache.up_partials[v]
                for c in 1:nc
                    mul!(view(up_v, :, rng_p, c), transpose(view(P_v, :, 1:ns, c)), view(q_buf, :, rng_p, c))
                end
            end
        end
    end
end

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

    # 2. Precompute P_v and dP_v for all non-root branches once (read-only inside threaded barrier)
    pre = preorder_nodes(tree)
    @inbounds for v in pre
        v == r && continue
        sv = cache.subs_buf[v]
        P_v = cache.P_bufs[v]
        dP_v = cache.dP_bufs[v]
        for c in 1:nc
            m_c = is_mix ? (models::Vector{AbstractSubstitutionModel})[c] : sub_model
            transition_and_derivative!(view(P_v, :, 1:ns, c), view(dP_v, :, :, c), m_c, rates[c] * sv)
        end
    end

    # 3. Initialize upward partial at root
    up_r = cache.up_partials[r]
    @inbounds for c in 1:nc
        pi_c = is_mix ? frequencies((models::Vector{AbstractSubstitutionModel})[c]) : frequencies(sub_model)
        for p in 1:np
            for i in 1:ns
                up_r[i, p, c] = pi_c[i]
            end
        end
    end

    ecache = is_mix ? nothing : eigen_cache(sub_model)
    M_acc = zeros(Float64, ns, ns)
    tmp1 = Matrix{Float64}(undef, ns, ns)

    # 4. Single-barrier parallel preorder adjoint pass over disjoint pattern slices!
    nw = (cache.threaded && Threads.nthreads() > 1 && np >= 64) ? min(Threads.nthreads(), max(1, cld(np, 32))) : 1
    if nw == 1
        if ns == 4
            _full_adjoint_slice_dna4!(grad_subs, grad_cat_rates, M_acc, cache, tree, pre, rates, ecache, is_mix, 1, np)
        else
            _full_adjoint_slice_general!(grad_subs, grad_cat_rates, M_acc, cache, tree, pre, rates, ecache, is_mix, 1, np)
        end
    else
        gs_th = [zeros(Float64, ntot) for _ in 1:nw]
        gr_th = [zeros(Float64, nc) for _ in 1:nw]
        M_th  = [zeros(Float64, ns, ns) for _ in 1:nw]
        Threads.@threads :static for tid in 1:nw
            p_lo = div((tid - 1) * np, nw) + 1
            p_hi = div(tid * np, nw)
            if p_lo <= p_hi
                if ns == 4
                    _full_adjoint_slice_dna4!(gs_th[tid], gr_th[tid], M_th[tid], cache, tree, pre, rates, ecache, is_mix, p_lo, p_hi)
                else
                    _full_adjoint_slice_general!(gs_th[tid], gr_th[tid], M_th[tid], cache, tree, pre, rates, ecache, is_mix, p_lo, p_hi)
                end
            end
        end
        @inbounds for tid in 1:nw
            gs = gs_th[tid]; gr = gr_th[tid]; Mt = M_th[tid]
            for v in 1:ntot; grad_subs[v] += gs[v]; end
            for c in 1:nc; grad_cat_rates[c] += gr[c]; end
            for idx in eachindex(M_acc); M_acc[idx] += Mt[idx]; end
        end
    end

    if !is_mix
        finalize_frechet_adjoint!(grad_Q, M_acc, ecache::ReversibleEigenCache, tmp1)
    end

    return FullLikelihoodAdjoint(ll, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)
end
