# ==============================================================================
# src/models/treepriors/collapsed_coalescent.jl
# Mechanism M2 (Spec §2.3):
# Analytically collapsed (Rao-Blackwellized) conjugate coalescent tree priors.
# Integrates out inverse population size λ = 1/Ne ~ Gamma(alpha, rate = beta)
# (equivalently Ne ~ InverseGamma(alpha, beta)) in closed form, eliminating
# MCMC autocorrelation between Ne and tree node heights!
# ==============================================================================

"""
    coalescent_intensity(tree::TimeTree) -> Float64

Compute the exact Kingman coalescent sufficient statistic
`A(T) = ∑_j binom(k_j, 2) Δt_j` across all homochronous or heterochronous
coalescent/sampling intervals of `tree`.
"""
function coalescent_intensity(heights::AbstractVector{S}, tree::TimeTree) where {S<:Real}
    R = typeof(float(zero(S)))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(NaN)
        end
    end
    order = _coalescent_event_order(heights, nt)
    A = zero(R)
    k = 0
    prev_h = R(heights[order[1]])
    @inbounds for u in order
        h = R(heights[u])
        dt = h - prev_h
        if ForwardDiff.value(dt) > 0.0 && k >= 2
            A += (0.5 * k * (k - 1)) * dt
        end
        if u > nt
            k -= 1
        else
            k += 1
        end
        prev_h = h
    end
    return A
end
function coalescent_intensity(tree::TimeTree)::Float64
    is_valid_timetree(tree) || return NaN
    return _coalescent_intensity_fast(tree)
end

"""
    CollapsedConstantCoalescentPrior(alpha::Real, beta::Real)

Analytically marginalized Kingman constant-size coalescent prior under the
conjugate prior `1/Ne ~ Gamma(shape = alpha, rate = beta)` (equivalently
`Ne ~ InverseGamma(alpha, beta)`):

```math
\\log p(T \\mid \\alpha, \\beta) = \\alpha \\log \\beta + \\log\\Gamma(\\alpha + m) - \\log\\Gamma(\\alpha) - (\\alpha + m)\\log(\\beta + A(T))
```
where `m = n - 1` coalescent events and `A(T) = ∑ binom(k_j, 2) Δt_j`.
Exact posterior draws of `Ne | T` follow `InverseGamma(alpha + m, beta + A(T))`.
"""
struct CollapsedConstantCoalescentPrior{T<:Real} <: AbstractTreePrior
    alpha::T
    beta::T
    function CollapsedConstantCoalescentPrior(alpha::Real, beta::Real)
        ForwardDiff.value(alpha) > 0.0 || error("CollapsedConstantCoalescentPrior alpha must be > 0")
        ForwardDiff.value(beta) > 0.0 || error("CollapsedConstantCoalescentPrior beta must be > 0")
        a, b = promote(float(alpha), float(beta))
        return new{typeof(a)}(a, b)
    end
end

function tree_logpdf(p::CollapsedConstantCoalescentPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    A = coalescent_intensity(heights, tree)
    isnan(ForwardDiff.value(A)) && return R(-Inf)
    m = ntips(tree) - 1
    a = R(p.alpha)
    b = R(p.beta)
    return a * log(b) + loggamma(a + m) - loggamma(a) - (a + m) * log(b + R(A))
end

function tree_logpdf(p::CollapsedConstantCoalescentPrior{Float64}, tree::TimeTree)::Float64
    is_valid_timetree(tree) || return -Inf
    A = _coalescent_intensity_fast(tree)
    isnan(A) && return -Inf
    m = ntips(tree) - 1
    a = p.alpha
    b = p.beta
    return a * log(b) + loggamma(a + m) - loggamma(a) - (a + m) * log(b + A)
end

function tree_logpdf(p::CollapsedConstantCoalescentPrior, tree::TimeTree)
    is_valid_timetree(tree) || return typeof(p.alpha)(-Inf)
    return tree_logpdf(p, tree.node_heights, tree)
end

function tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::CollapsedConstantCoalescentPrior,
    tree::TimeTree
)::Float64
    is_valid_timetree(tree) || return -Inf
    a = Float64(ForwardDiff.value(p.alpha))
    b = Float64(ForwardDiff.value(p.beta))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    ni = ntot - nt
    m = nt - 1
    heights = tree.node_heights
    sc = _get_coal_scratch(nt, ni)
    length(sc.k_at_node) < ni && resize!(sc.k_at_node, ni)
    homo = _prepare_sorted_events!(sc, heights, nt, ni)
    tip_h = sc.tip_h
    int_idx = sc.int_idx
    k_int = sc.k_at_node

    A = 0.0
    if homo
        k = nt
        prev_h = 0.0
        @inbounds for j in 1:ni
            u = int_idx[j]
            h = heights[u]
            dt = h - prev_h
            if dt > 0.0 && k >= 2
                A += (0.5 * k * (k - 1)) * dt
            end
            k_int[j] = k
            k -= 1
            prev_h = h
        end
    else
        k = 0
        i = 1
        j = 1
        prev_h = @inbounds (tip_h[1] <= heights[int_idx[1]] ? tip_h[1] : heights[int_idx[1]])
        @inbounds while i <= nt && j <= ni
            ti = tip_h[i]
            uj = int_idx[j]
            hj = heights[uj]
            if ti <= hj
                dt = ti - prev_h
                if dt > 0.0 && k >= 2
                    A += (0.5 * k * (k - 1)) * dt
                end
                k += 1
                prev_h = ti
                i += 1
            else
                dt = hj - prev_h
                if dt > 0.0 && k >= 2
                    A += (0.5 * k * (k - 1)) * dt
                end
                k_int[j] = k
                k -= 1
                prev_h = hj
                j += 1
            end
        end
        @inbounds while i <= nt
            ti = tip_h[i]
            dt = ti - prev_h
            if dt > 0.0 && k >= 2
                A += (0.5 * k * (k - 1)) * dt
            end
            k += 1
            prev_h = ti
            i += 1
        end
        @inbounds while j <= ni
            uj = int_idx[j]
            hj = heights[uj]
            dt = hj - prev_h
            if dt > 0.0 && k >= 2
                A += (0.5 * k * (k - 1)) * dt
            end
            k_int[j] = k
            k -= 1
            prev_h = hj
            j += 1
        end
    end

    # ∂ log p / ∂ h_u = -((a + m) / (b + A)) * (k_u - 1)
    post_inv_Ne = (a + m) / (b + A)
    @inbounds for j in 1:ni
        ku = k_int[j]
        if ku >= 2
            grad_h[int_idx[j]] -= post_inv_Ne * (ku - 1)
        end
    end
    return a * log(b) + loggamma(a + m) - loggamma(a) - (a + m) * log(b + A)
end

"""
    sample_collapsed_Ne(p::CollapsedConstantCoalescentPrior, tree::TimeTree,
                        rng::AbstractRNG = Random.default_rng()) -> Float64

Draw an exact conditional posterior sample `Ne | tree ~ InverseGamma(alpha + m, beta + A(tree))`.
"""
function sample_collapsed_Ne(
    p::CollapsedConstantCoalescentPrior,
    tree::TimeTree,
    rng::AbstractRNG = Random.default_rng()
)::Float64
    A = Float64(coalescent_intensity(tree))
    m = ntips(tree) - 1
    a_post = Float64(p.alpha) + m
    b_post = Float64(p.beta) + A
    lam = rand(rng, Gamma(a_post, 1.0 / b_post))
    return 1.0 / lam
end

"""
    rao_blackwell_Ne_summary(p::CollapsedConstantCoalescentPrior, trees::AbstractVector{<:TimeTree})

Compute exact Rao-Blackwellized posterior mean, variance, standard deviation,
and exact conditional Monte Carlo draws for `Ne` across a posterior tree sample.
"""
function rao_blackwell_Ne_summary(
    p::CollapsedConstantCoalescentPrior,
    trees::AbstractVector{<:TimeTree};
    rng::AbstractRNG = Random.default_rng()
)
    a = Float64(p.alpha)
    b = Float64(p.beta)
    S = length(trees)
    cond_means = Vector{Float64}(undef, S)
    cond_vars = Vector{Float64}(undef, S)
    draws = Vector{Float64}(undef, S)
    for (i, tr) in enumerate(trees)
        m = ntips(tr) - 1
        A = Float64(coalescent_intensity(tr))
        ap = a + m
        bp = b + A
        cond_means[i] = ap > 1.0 ? bp / (ap - 1.0) : NaN
        cond_vars[i] = ap > 2.0 ? (bp * bp) / ((ap - 1.0)^2 * (ap - 2.0)) : NaN
        draws[i] = bp / rand(rng, Gamma(ap, 1.0))
    end
    rb_mean = mean(cond_means)
    rb_var = mean(cond_vars) + var(cond_means)
    return (mean = rb_mean, sd = sqrt(max(rb_var, 0.0)), var = rb_var, cond_means = cond_means, draws = draws)
end

"""
    CollapsedPiecewiseCoalescentPrior(change_times, alpha, beta)

Analytically marginalized piecewise-constant (skygrid/epoch) coalescent prior
with independent conjugate priors `1/Ne_e ~ Gamma(alpha[e], rate = beta[e])`
on each epoch `e = 1:(length(change_times) + 1)`.
"""
struct CollapsedPiecewiseCoalescentPrior{T<:Real} <: AbstractTreePrior
    change_times::Vector{Float64}
    alpha::Vector{T}
    beta::Vector{T}
    function CollapsedPiecewiseCoalescentPrior(
        change_times::AbstractVector{<:Real},
        alpha::AbstractVector{<:Real},
        beta::AbstractVector{<:Real}
    )
        ct = Float64.(change_times)
        issorted(ct) || error("change_times must be sorted ascending")
        ne = length(ct) + 1
        (length(alpha) == ne && length(beta) == ne) || error("alpha and beta must have length length(change_times) + 1")
        all(a -> ForwardDiff.value(a) > 0.0, alpha) || error("All alpha must be > 0")
        all(b -> ForwardDiff.value(b) > 0.0, beta) || error("All beta must be > 0")
        R = promote_type(typeof(float(first(alpha))), typeof(float(first(beta))))
        return new{R}(ct, R.(alpha), R.(beta))
    end
end

function tree_logpdf(p::CollapsedPiecewiseCoalescentPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
        end
    end

    ne = length(p.alpha)
    A_ep = zeros(R, ne)
    m_ep = zeros(Int, ne)
    order = _coalescent_event_order(heights, nt)

    k = 0
    prev_h = R(heights[order[1]])
    @inbounds for u in order
        h = R(heights[u])
        if ForwardDiff.value(h) > ForwardDiff.value(prev_h) && k >= 2
            rate_k = 0.5 * k * (k - 1)
            t0 = prev_h
            for e in 1:ne
                t_hi = e < ne ? R(p.change_times[e]) : h
                if ForwardDiff.value(t0) < ForwardDiff.value(t_hi) && ForwardDiff.value(t0) < ForwardDiff.value(h)
                    t_end = ForwardDiff.value(h) < ForwardDiff.value(t_hi) ? h : t_hi
                    A_ep[e] += rate_k * (t_end - t0)
                    t0 = t_end
                end
            end
        end
        if u > nt
            ep = searchsortedfirst(p.change_times, ForwardDiff.value(h))
            m_ep[ep] += 1
            k -= 1
        else
            k += 1
        end
        prev_h = h
    end

    lp = zero(R)
    @inbounds for e in 1:ne
        a = R(p.alpha[e])
        b = R(p.beta[e])
        me = m_ep[e]
        lp += a * log(b) + loggamma(a + me) - loggamma(a) - (a + me) * log(b + A_ep[e])
    end
    return lp
end

@inline function _cpw_advance_ep!(
    ep::Int, prev_h::Float64, h::Float64, k::Int,
    ct::Vector{Float64}, A_ep::Vector{Float64}, ne::Int
)::Int
    @inbounds while ep < ne && ct[ep] <= prev_h
        ep += 1
    end
    if h > prev_h && k >= 2
        rate_k = 0.5 * k * (k - 1)
        t_cur = prev_h
        @inbounds while t_cur < h
            t_next = (ep < ne && ct[ep] < h) ? ct[ep] : h
            dt = t_next - t_cur
            if dt > 0.0
                A_ep[ep] += rate_k * dt
            end
            t_cur = t_next
            if t_cur < h && ep < ne
                ep += 1
            end
        end
    end
    return ep
end

@inline function _cpw_coal_ep!(
    sc::_CoalScratch, do_grad::Bool, j::Int, ep::Int, prev_h::Float64, h::Float64, k::Int,
    ct::Vector{Float64}, A_ep::Vector{Float64}, m_ep::Vector{Int}, ne::Int
)::Int
    ep_b = _cpw_advance_ep!(ep, prev_h, h, k, ct, A_ep, ne)
    ep_m = ep_b
    @inbounds while ep_m < ne && ct[ep_m] < h
        ep_m += 1
    end
    @inbounds m_ep[ep_m] += 1
    ep_a = ep_b
    @inbounds while ep_a < ne && ct[ep_a] <= h
        ep_a += 1
    end
    if do_grad
        @inbounds begin
            sc.k_at_node[j] = k
            sc.ep_below[j] = ep_b
            sc.ep_above[j] = ep_a
        end
    end
    return ep_a
end

function _collapsed_piecewise_eval_fast!(
    grad_h::Union{Nothing, AbstractVector{Float64}},
    p::CollapsedPiecewiseCoalescentPrior,
    tree::TimeTree
)::Float64
    is_valid_timetree(tree) || return -Inf
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    ni = ntot - nt
    ne = length(p.alpha)
    ct = p.change_times
    heights = tree.node_heights
    do_grad = (grad_h !== nothing)

    sc = _get_coal_scratch(nt, ni, ne)
    if do_grad
        length(sc.k_at_node) < ni && resize!(sc.k_at_node, ni)
        length(sc.ep_below) < ni && resize!(sc.ep_below, ni)
        length(sc.ep_above) < ni && resize!(sc.ep_above, ni)
    end
    homo = _prepare_sorted_events!(sc, heights, nt, ni)
    tip_h = sc.tip_h
    int_idx = sc.int_idx
    A_ep = sc.A_ep
    m_ep = sc.m_ep
    @inbounds for e in 1:ne
        A_ep[e] = 0.0
        m_ep[e] = 0
    end

    ep = 1
    if homo
        k = nt
        prev_h = 0.0
        @inbounds for j in 1:ni
            h = heights[int_idx[j]]
            ep = _cpw_coal_ep!(sc, do_grad, j, ep, prev_h, h, k, ct, A_ep, m_ep, ne)
            k -= 1
            prev_h = h
        end
    else
        k = 0
        i = 1
        j = 1
        prev_h = @inbounds (tip_h[1] <= heights[int_idx[1]] ? tip_h[1] : heights[int_idx[1]])
        @inbounds while i <= nt && j <= ni
            ti = tip_h[i]
            hj = heights[int_idx[j]]
            if ti <= hj
                ep = _cpw_advance_ep!(ep, prev_h, ti, k, ct, A_ep, ne)
                k += 1
                prev_h = ti
                i += 1
            else
                ep = _cpw_coal_ep!(sc, do_grad, j, ep, prev_h, hj, k, ct, A_ep, m_ep, ne)
                k -= 1
                prev_h = hj
                j += 1
            end
        end
        @inbounds while i <= nt
            ti = tip_h[i]
            ep = _cpw_advance_ep!(ep, prev_h, ti, k, ct, A_ep, ne)
            k += 1
            prev_h = ti
            i += 1
        end
        @inbounds while j <= ni
            hj = heights[int_idx[j]]
            ep = _cpw_coal_ep!(sc, do_grad, j, ep, prev_h, hj, k, ct, A_ep, m_ep, ne)
            k -= 1
            prev_h = hj
            j += 1
        end
    end

    lp = 0.0
    w_ep = sc.inv_ne
    @inbounds for e in 1:ne
        a = Float64(ForwardDiff.value(p.alpha[e]))
        b = Float64(ForwardDiff.value(p.beta[e]))
        me = m_ep[e]
        lp += a * log(b) + loggamma(a + me) - loggamma(a) - (a + me) * log(b + A_ep[e])
        if do_grad
            w_ep[e] = (a + me) / (b + A_ep[e])
        end
    end
    if grad_h !== nothing
        @inbounds for j in 1:ni
            ku = sc.k_at_node[j]
            if ku >= 2
                eb = sc.ep_below[j]
                ea = sc.ep_above[j]
                if eb == ea
                    grad_h[int_idx[j]] -= (ku - 1) * w_ep[eb]
                else
                    grad_h[int_idx[j]] -= (0.5 * ku * (ku - 1)) * w_ep[eb] - (0.5 * (ku - 1) * (ku - 2)) * w_ep[ea]
                end
            end
        end
    end
    return lp
end

tree_logpdf(p::CollapsedPiecewiseCoalescentPrior{Float64}, tree::TimeTree)::Float64 =
    _collapsed_piecewise_eval_fast!(nothing, p, tree)

tree_logpdf(p::CollapsedPiecewiseCoalescentPrior, tree::TimeTree) =
    is_valid_timetree(tree) ? tree_logpdf(p, tree.node_heights, tree) : typeof(first(p.alpha))(-Inf)

tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::CollapsedPiecewiseCoalescentPrior, tree::TimeTree)::Float64 =
    _collapsed_piecewise_eval_fast!(grad_h, p, tree)

supports_ad_params(::CollapsedConstantCoalescentPrior) = true
supports_ad_params(::CollapsedPiecewiseCoalescentPrior) = true
