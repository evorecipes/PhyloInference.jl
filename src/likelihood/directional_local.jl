# ==============================================================================
# src/likelihood/directional_local.jl
# Mechanism R2 (Adaptive Tree Spec §7.1):
# O(1)-Node Directional 4-Subtree Local Likelihood, Exact 1st/2nd-Derivative
# Edge Newton-Raphson Branch Optimization, Fast Euler-Tour ML NNI Sweeps,
# and Path-Only Upward-Message InformedNarrowExchangeOperator(:exact_local).
# ==============================================================================

"""
    transition_012!(P, dP, d2P, model, t)

Compute transition probability matrix `P = exp(Q t)`, first derivative
`dP = Q exp(Q t)`, and second derivative `d2P = Q^2 exp(Q t)` simultaneously
from the reversible eigendecomposition `Q = U diag(λ) U⁻¹`.
"""
function transition_012!(
    P::AbstractMatrix{Float64},
    dP::AbstractMatrix{Float64},
    d2P::AbstractMatrix{Float64},
    model::AbstractSubstitutionModel,
    t::Float64;
    W_buf::Union{Nothing, Matrix{Float64}} = nothing
)
    ec = eigen_cache(model)
    ns = length(ec.lambda)
    U = ec.U
    Uinv = ec.Uinv
    lam = ec.lambda
    if ns <= 4
        @inbounds begin
            e0_1 = exp(lam[1] * t); e0_2 = exp(lam[2] * t); e0_3 = exp(lam[3] * t); e0_4 = exp(lam[4] * t)
            if ns == 4
                l1 = lam[1]; l2 = lam[2]; l3 = lam[3]; l4 = lam[4]
                e1_1 = l1 * e0_1; e1_2 = l2 * e0_2; e1_3 = l3 * e0_3; e1_4 = l4 * e0_4
                e2_1 = l1 * e1_1; e2_2 = l2 * e1_2; e2_3 = l3 * e1_3; e2_4 = l4 * e1_4
                for j in 1:4, i in 1:4
                    u1 = U[i, 1] * Uinv[1, j]; u2 = U[i, 2] * Uinv[2, j]
                    u3 = U[i, 3] * Uinv[3, j]; u4 = U[i, 4] * Uinv[4, j]
                    s0 = u1 * e0_1 + u2 * e0_2 + u3 * e0_3 + u4 * e0_4
                    P[i, j] = s0 < 0.0 ? 0.0 : s0
                    dP[i, j] = u1 * e1_1 + u2 * e1_2 + u3 * e1_3 + u4 * e1_4
                    d2P[i, j] = u1 * e2_1 + u2 * e2_2 + u3 * e2_3 + u4 * e2_4
                end
            else
                e0 = (e0_1, e0_2, e0_3, e0_4)
                for j in 1:ns, i in 1:ns
                    s0 = 0.0; s1 = 0.0; s2 = 0.0
                    for k in 1:ns
                        lk = lam[k]
                        c = U[i, k] * Uinv[k, j] * e0[k]
                        s0 += c; c1 = lk * c; s1 += c1; s2 += lk * c1
                    end
                    P[i, j] = s0 < 0.0 ? 0.0 : s0
                    dP[i, j] = s1; d2P[i, j] = s2
                end
            end
        end
        return P, dP, d2P
    end

    # M5a: O(ns) exp() + BLAS DGEMM for ns > 4 (3,721× fewer exp() calls on Codon61!)
    W = W_buf === nothing ? Matrix{Float64}(undef, ns, ns) : W_buf
    e0v = Vector{Float64}(undef, ns)
    e1v = Vector{Float64}(undef, ns)
    e2v = Vector{Float64}(undef, ns)
    @inbounds for k in 1:ns
        lk = lam[k]
        ev = exp(lk * t)
        e0v[k] = ev
        ev1 = lk * ev
        e1v[k] = ev1
        e2v[k] = lk * ev1
    end
    @inbounds for j in 1:ns, k in 1:ns
        W[k, j] = e0v[k] * Uinv[k, j]
    end
    mul!(P, U, W)
    @inbounds for idx in eachindex(P)
        if P[idx] < 0.0; P[idx] = 0.0; end
    end
    @inbounds for j in 1:ns, k in 1:ns
        W[k, j] = e1v[k] * Uinv[k, j]
    end
    mul!(dP, U, W)
    @inbounds for j in 1:ns, k in 1:ns
        W[k, j] = e2v[k] * Uinv[k, j]
    end
    mul!(d2P, U, W)
    return P, dP, d2P
end

struct EdgeNewtonScratch
    P::Matrix{Float64}
    dP::Matrix{Float64}
    d2P::Matrix{Float64}
    W_ns::Matrix{Float64}
    a0::Matrix{Float64}
    a1::Matrix{Float64}
    a2::Matrix{Float64}
    m0::Matrix{Float64}
    m1::Matrix{Float64}
    m2::Matrix{Float64}
    # M5b: Preallocated eigenspace buffers for ns >= 10 (AA20 / Codon61)
    Z_eig::Array{Float64, 3}
    e0_vec::Vector{Float64}
    e1_vec::Vector{Float64}
    e2_vec::Vector{Float64}
end
EdgeNewtonScratch(ns::Int, np::Int, nc::Int) = EdgeNewtonScratch(
    Matrix{Float64}(undef, ns, ns), Matrix{Float64}(undef, ns, ns), Matrix{Float64}(undef, ns, ns),
    ns > 4 ? Matrix{Float64}(undef, ns, ns) : Matrix{Float64}(undef, 0, 0),
    Matrix{Float64}(undef, np, nc), Matrix{Float64}(undef, np, nc), Matrix{Float64}(undef, np, nc),
    ns > 4 ? Matrix{Float64}(undef, ns, np) : Matrix{Float64}(undef, 0, 0),
    ns > 4 ? Matrix{Float64}(undef, ns, np) : Matrix{Float64}(undef, 0, 0),
    ns > 4 ? Matrix{Float64}(undef, ns, np) : Matrix{Float64}(undef, 0, 0),
    ns >= 10 ? Array{Float64, 3}(undef, ns, np, nc) : Array{Float64, 3}(undef, 0, 0, 0),
    ns >= 10 ? Vector{Float64}(undef, ns) : Float64[],
    ns >= 10 ? Vector{Float64}(undef, ns) : Float64[],
    ns >= 10 ? Vector{Float64}(undef, ns) : Float64[]
)

"""
    edge_loglik_and_derivs(q_top, sc_top, f_bot, sc_bot, weights, models, rates, cat_w, t;
                           need_derivs = true) -> (ll, d1, d2)

Evaluate the EXACT full-tree log-likelihood (and optional exact 1st and 2nd
derivatives w.r.t. branch substitution length `t`) from the two directional
messages `(q_top, sc_top)` and `(f_bot, sc_bot)` across a single edge in O(1)
node operations!
"""
function edge_loglik_and_derivs(
    q_top::Array{Float64, 3},
    sc_top::Matrix{Float64},
    f_bot::Array{Float64, 3},
    sc_bot::Matrix{Float64},
    pat_weights::AbstractVector{<:Real},
    models::Vector{AbstractSubstitutionModel},
    rates::Vector{Float64},
    cat_weights::Vector{Float64},
    t::Float64;
    need_derivs::Bool = true,
    scratch::Union{Nothing, EdgeNewtonScratch} = nothing
)
    ns, np, nc = size(q_top)
    es = scratch === nothing ? EdgeNewtonScratch(ns, np, nc) : scratch
    P = es.P; dP = es.dP; d2P = es.d2P
    a0 = es.a0; a1 = es.a1; a2 = es.a2
    m0 = es.m0; m1 = es.m1; m2 = es.m2

    @inbounds for c in 1:nc
        rc = rates[c]
        if need_derivs
            transition_012!(P, dP, d2P, models[c], rc * t; W_buf = (ns > 4 ? es.W_ns : nothing))
            if rc != 1.0
                r2 = rc * rc
                for idx in eachindex(dP)
                    dP[idx] *= rc
                    d2P[idx] *= r2
                end
            end
        else
            transition_matrix!(P, models[c], rc * t)
        end

        if ns == 4
            p11=P[1,1]; p12=P[1,2]; p13=P[1,3]; p14=P[1,4]
            p21=P[2,1]; p22=P[2,2]; p23=P[2,3]; p24=P[2,4]
            p31=P[3,1]; p32=P[3,2]; p33=P[3,3]; p34=P[3,4]
            p41=P[4,1]; p42=P[4,2]; p43=P[4,3]; p44=P[4,4]
            if need_derivs
                d11=dP[1,1]; d12=dP[1,2]; d13=dP[1,3]; d14=dP[1,4]
                d21=dP[2,1]; d22=dP[2,2]; d23=dP[2,3]; d24=dP[2,4]
                d31=dP[3,1]; d32=dP[3,2]; d33=dP[3,3]; d34=dP[3,4]
                d41=dP[4,1]; d42=dP[4,2]; d43=dP[4,3]; d44=dP[4,4]
                e11=d2P[1,1]; e12=d2P[1,2]; e13=d2P[1,3]; e14=d2P[1,4]
                e21=d2P[2,1]; e22=d2P[2,2]; e23=d2P[2,3]; e24=d2P[2,4]
                e31=d2P[3,1]; e32=d2P[3,2]; e33=d2P[3,3]; e34=d2P[3,4]
                e41=d2P[4,1]; e42=d2P[4,2]; e43=d2P[4,3]; e44=d2P[4,4]
                @simd for p in 1:np
                    q1=q_top[1,p,c]; q2=q_top[2,p,c]; q3=q_top[3,p,c]; q4=q_top[4,p,c]
                    x1=f_bot[1,p,c]; x2=f_bot[2,p,c]; x3=f_bot[3,p,c]; x4=f_bot[4,p,c]
                    a0[p,c] = q1*(p11*x1+p12*x2+p13*x3+p14*x4) + q2*(p21*x1+p22*x2+p23*x3+p24*x4) +
                              q3*(p31*x1+p32*x2+p33*x3+p34*x4) + q4*(p41*x1+p42*x2+p43*x3+p44*x4)
                    a1[p,c] = q1*(d11*x1+d12*x2+d13*x3+d14*x4) + q2*(d21*x1+d22*x2+d23*x3+d24*x4) +
                              q3*(d31*x1+d32*x2+d33*x3+d34*x4) + q4*(d41*x1+d42*x2+d43*x3+d44*x4)
                    a2[p,c] = q1*(e11*x1+e12*x2+e13*x3+e14*x4) + q2*(e21*x1+e22*x2+e23*x3+e24*x4) +
                              q3*(e31*x1+e32*x2+e33*x3+e34*x4) + q4*(e41*x1+e42*x2+e43*x3+e44*x4)
                end
            else
                @simd for p in 1:np
                    q1=q_top[1,p,c]; q2=q_top[2,p,c]; q3=q_top[3,p,c]; q4=q_top[4,p,c]
                    x1=f_bot[1,p,c]; x2=f_bot[2,p,c]; x3=f_bot[3,p,c]; x4=f_bot[4,p,c]
                    a0[p,c] = q1*(p11*x1+p12*x2+p13*x3+p14*x4) + q2*(p21*x1+p22*x2+p23*x3+p24*x4) +
                              q3*(p31*x1+p32*x2+p33*x3+p34*x4) + q4*(p41*x1+p42*x2+p43*x3+p44*x4)
                end
            end
        else
            fc = view(f_bot, :, :, c)
            mul!(m0, P, fc)
            if need_derivs
                mul!(m1, dP, fc)
                mul!(m2, d2P, fc)
            end
            for p in 1:np
                s0 = 0.0; s1 = 0.0; s2 = 0.0
                for i in 1:ns
                    qi = q_top[i, p, c]
                    s0 += qi * m0[i, p]
                    if need_derivs
                        s1 += qi * m1[i, p]
                        s2 += qi * m2[i, p]
                    end
                end
                a0[p, c] = s0
                if need_derivs
                    a1[p, c] = s1
                    a2[p, c] = s2
                end
            end
        end
    end

    total_ll = 0.0
    total_d1 = 0.0
    total_d2 = 0.0
    @inbounds for p in 1:np
        max_lp = -Inf
        for c in 1:nc
            v = a0[p, c]
            lp = v > 0.0 ? (log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) : -Inf
            if lp > max_lp; max_lp = lp; end
        end
        isfinite(max_lp) || return (-Inf, 0.0, 0.0)
        sum_w = 0.0
        for c in 1:nc
            v = a0[p, c]
            if v > 0.0
                sum_w += exp((log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) - max_lp)
            end
        end
        log_Ls = max_lp + log(sum_w)
        wp = pat_weights[p]
        total_ll += wp * log_Ls
        if need_derivs
            r1 = 0.0
            r2 = 0.0
            inv_sw = 1.0 / sum_w
            for c in 1:nc
                v = a0[p, c]
                if v > 0.0
                    gam = exp((log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) - max_lp) * inv_sw
                    r1 += gam * (a1[p, c] / v)
                    r2 += gam * (a2[p, c] / v)
                end
            end
            total_d1 += wp * r1
            total_d2 += wp * (r2 - r1 * r1)
        end
    end
    return (total_ll, total_d1, total_d2)
end

"""
Safeguarded O(1)-node Newton-Raphson optimization of a single branch length `t`
given fixed directional messages `(q_top, sc_top)` and `(f_bot, sc_bot)` plus
optional univariate log-prior `branch_prior`.
"""
# M5b: Eigenspace Z_{k,p,c} edge log-likelihood & 1st/2nd derivatives for ns >= 10 (AA20 / Codon61).
# Builds Z[k,p,c] = (U' * q_top)[k,p,c] * (Uinv * f_bot)[k,p,c] ONCE (2 DGEMMs total per edge),
# then every Newton / backtracking step needs ONLY O(ns) exp() + O(ns * np) FMAs (ZERO DGEMMs!).
function _build_edge_eigenspace!(
    es::EdgeNewtonScratch,
    q_top::Array{Float64, 3},
    f_bot::Array{Float64, 3},
    models::Vector{AbstractSubstitutionModel}
)::Vector{Vector{Float64}}
    ns, np, nc = size(q_top)
    Z = es.Z_eig
    Ut_q = es.m0
    Ui_f = es.m1
    lams = Vector{Vector{Float64}}(undef, nc)
    @inbounds for c in 1:nc
        ec = eigen_cache(models[c])
        lams[c] = ec.lambda
        mul!(Ut_q, transpose(ec.U), view(q_top, :, :, c))
        mul!(Ui_f, ec.Uinv, view(f_bot, :, :, c))
        for p in 1:np
            @simd for k in 1:ns
                Z[k, p, c] = Ut_q[k, p] * Ui_f[k, p]
            end
        end
    end
    return lams
end

function _edge_loglik_and_derivs_eig(
    es::EdgeNewtonScratch,
    lams::Vector{Vector{Float64}},
    sc_top::Matrix{Float64},
    sc_bot::Matrix{Float64},
    pat_weights::AbstractVector{<:Real},
    rates::Vector{Float64},
    cat_weights::Vector{Float64},
    t::Float64
)::Tuple{Float64, Float64, Float64}
    Z = es.Z_eig
    ns, np, nc = size(Z)
    a0 = es.a0; a1 = es.a1; a2 = es.a2
    e0 = es.e0_vec; e1 = es.e1_vec; e2 = es.e2_vec

    @inbounds for c in 1:nc
        rc = rates[c]
        lam = lams[c]
        for k in 1:ns
            rl = rc * lam[k]
            ev0 = exp(rl * t)
            e0[k] = ev0
            ev1 = rl * ev0
            e1[k] = ev1
            e2[k] = rl * ev1
        end
        for p in 1:np
            s0 = 0.0; s1 = 0.0; s2 = 0.0
            @simd for k in 1:ns
                z = Z[k, p, c]
                s0 += z * e0[k]
                s1 += z * e1[k]
                s2 += z * e2[k]
            end
            a0[p, c] = s0
            a1[p, c] = s1
            a2[p, c] = s2
        end
    end

    total_ll = 0.0; total_d1 = 0.0; total_d2 = 0.0
    @inbounds for p in 1:np
        max_lp = -Inf
        for c in 1:nc
            v = a0[p, c]
            lp = v > 0.0 ? (log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) : -Inf
            if lp > max_lp; max_lp = lp; end
        end
        isfinite(max_lp) || return (-Inf, 0.0, 0.0)
        sum_w = 0.0
        for c in 1:nc
            v = a0[p, c]
            if v > 0.0
                sum_w += exp((log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) - max_lp)
            end
        end
        log_Ls = max_lp + log(sum_w)
        wp = pat_weights[p]
        total_ll += wp * log_Ls
        r1 = 0.0; r2 = 0.0
        inv_sw = 1.0 / sum_w
        for c in 1:nc
            v = a0[p, c]
            if v > 0.0
                gam = exp((log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) - max_lp) * inv_sw
                r1 += gam * (a1[p, c] / v)
                r2 += gam * (a2[p, c] / v)
            end
        end
        total_d1 += wp * r1
        total_d2 += wp * (r2 - r1 * r1)
    end
    return (total_ll, total_d1, total_d2)
end

function optimize_edge_newton(
    q_top::Array{Float64, 3},
    sc_top::Matrix{Float64},
    f_bot::Array{Float64, 3},
    sc_bot::Matrix{Float64},
    pat_weights::AbstractVector{<:Real},
    models::Vector{AbstractSubstitutionModel},
    rates::Vector{Float64},
    cat_weights::Vector{Float64},
    t_init::Float64;
    branch_prior::Union{Nothing, UnivariateDistribution} = nothing,
    t_min::Float64 = 1e-6,
    t_max::Float64 = 10.0,
    max_iters::Int = 6,
    tol::Float64 = 1e-5,
    scratch::Union{Nothing, EdgeNewtonScratch} = nothing
)
    ns, np, nc = size(q_top)
    es = scratch === nothing ? EdgeNewtonScratch(ns, np, nc) : scratch
    t = clamp(t_init, t_min, t_max)

    use_eig = (ns >= 10)
    lams_eig = use_eig ? _build_edge_eigenspace!(es, q_top, f_bot, models) : Vector{Float64}[]

    ll, d1, d2 = use_eig ?
        _edge_loglik_and_derivs_eig(es, lams_eig, sc_top, sc_bot, pat_weights, rates, cat_weights, t) :
        edge_loglik_and_derivs(q_top, sc_top, f_bot, sc_bot, pat_weights, models, rates, cat_weights, t; need_derivs=true, scratch=es)
    if branch_prior !== nothing
        # Add prior logpdf + numerical 1st/2nd derivatives in t
        lp0 = Float64(logpdf(branch_prior, t))
        h = min(1e-5, 0.25 * t)
        lpp = Float64(logpdf(branch_prior, t + h))
        lpm = Float64(logpdf(branch_prior, t - h))
        ll += lp0
        d1 += (lpp - lpm) / (2 * h)
        d2 += (lpp - 2 * lp0 + lpm) / (h * h)
    end
    best_t = t
    best_val = ll

    for _ in 1:max_iters
        abs(d1) < tol && break
        step = if d2 < -1e-10
            -d1 / d2
        else
            # Safeguarded ascent step if not locally concave
            sign(d1) * min(0.5 * t + 0.02, 0.25)
        end
        step = clamp(step, -0.8 * t, max(2.0 * t, 0.5))
        t_cand = clamp(t + step, t_min, t_max)
        abs(t_cand - t) < 1e-9 && break

        # Backtracking line search (at most 3 halvings)
        accepted = false
        for _bt in 1:3
            ll_c, d1_c, d2_c = use_eig ?
                _edge_loglik_and_derivs_eig(es, lams_eig, sc_top, sc_bot, pat_weights, rates, cat_weights, t_cand) :
                edge_loglik_and_derivs(q_top, sc_top, f_bot, sc_bot, pat_weights, models, rates, cat_weights, t_cand; need_derivs=true, scratch=es)
            if branch_prior !== nothing
                lp0 = Float64(logpdf(branch_prior, t_cand))
                h = min(1e-5, 0.25 * t_cand)
                lpp = Float64(logpdf(branch_prior, t_cand + h))
                lpm = Float64(logpdf(branch_prior, t_cand - h))
                ll_c += lp0
                d1_c += (lpp - lpm) / (2 * h)
                d2_c += (lpp - 2 * lp0 + lpm) / (h * h)
            end
            if isfinite(ll_c) && ll_c > best_val + 1e-9
                best_val = ll_c
                best_t = t_cand
                t = t_cand
                ll, d1, d2 = ll_c, d1_c, d2_c
                accepted = true
                break
            end
            step *= 0.5
            t_cand = clamp(t + step, t_min, t_max)
        end
        !accepted && break
    end
    return best_t, best_val
end

# ------------------------------------------------------------------------------
# Exact Upward Directional Message Computation (Full Tree OR Single Root->Node Path!)
# ------------------------------------------------------------------------------

"""Compute `msg_v = P_v * f_v` into `dst` (ns × np × nc) from `cache` for node `v`."""
function _compute_node_msg!(
    dst::Array{Float64, 3},
    P_v::Array{Float64, 3},
    cache::TreeLikelihoodCache,
    v::Int
)
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats
    if v <= cache.ntips && cache.tip_is_compact[v]
        st = cache.tip_states[v]
        @inbounds for c in 1:nc, p in 1:np
            sv = st[p]
            for i in 1:ns
                dst[i, p, c] = P_v[i, sv, c]
            end
        end
    else
        fv = cache.partials[v][cache.active_slot[v]]
        if ns == 4
            @inbounds for c in 1:nc
                p11=P_v[1,1,c]; p12=P_v[1,2,c]; p13=P_v[1,3,c]; p14=P_v[1,4,c]
                p21=P_v[2,1,c]; p22=P_v[2,2,c]; p23=P_v[2,3,c]; p24=P_v[2,4,c]
                p31=P_v[3,1,c]; p32=P_v[3,2,c]; p33=P_v[3,3,c]; p34=P_v[3,4,c]
                p41=P_v[4,1,c]; p42=P_v[4,2,c]; p43=P_v[4,3,c]; p44=P_v[4,4,c]
                @simd for p in 1:np
                    x1=fv[1,p,c]; x2=fv[2,p,c]; x3=fv[3,p,c]; x4=fv[4,p,c]
                    dst[1,p,c] = p11*x1 + p12*x2 + p13*x3 + p14*x4
                    dst[2,p,c] = p21*x1 + p22*x2 + p23*x3 + p24*x4
                    dst[3,p,c] = p31*x1 + p32*x2 + p33*x3 + p34*x4
                    dst[4,p,c] = p41*x1 + p42*x2 + p43*x3 + p44*x4
                end
            end
        else
            @inbounds for c in 1:nc
                mul!(view(dst, :, :, c), view(P_v, :, 1:ns, c), view(fv, :, :, c))
            end
        end
    end
    return dst
end

"""Propagate `up_child = P_child' * q_child` with exact log-scale tracking into `(dst_p, dst_sc)`."""
function _propagate_up_step!(
    dst_p::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    q_par::Array{Float64, 3},
    sc_par::Matrix{Float64},
    P_child::Array{Float64, 3}
)
    ns, np, nc = size(q_par)
    @inbounds for c in 1:nc
        if ns == 4
            p11=P_child[1,1,c]; p12=P_child[1,2,c]; p13=P_child[1,3,c]; p14=P_child[1,4,c]
            p21=P_child[2,1,c]; p22=P_child[2,2,c]; p23=P_child[2,3,c]; p24=P_child[2,4,c]
            p31=P_child[3,1,c]; p32=P_child[3,2,c]; p33=P_child[3,3,c]; p34=P_child[3,4,c]
            p41=P_child[4,1,c]; p42=P_child[4,2,c]; p43=P_child[4,3,c]; p44=P_child[4,4,c]
            for p in 1:np
                q1=q_par[1,p,c]; q2=q_par[2,p,c]; q3=q_par[3,p,c]; q4=q_par[4,p,c]
                # Transpose: (P' * q)[j] = sum_i P[i, j] * q[i]
                v1 = p11*q1 + p21*q2 + p31*q3 + p41*q4
                v2 = p12*q1 + p22*q2 + p32*q3 + p42*q4
                v3 = p13*q1 + p23*q2 + p33*q3 + p43*q4
                v4 = p14*q1 + p24*q2 + p34*q3 + p44*q4
                sc = sc_par[p, c]
                m = max(max(v1, v2), max(v3, v4))
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    v1 *= invm; v2 *= invm; v3 *= invm; v4 *= invm
                    sc += log(m)
                end
                dst_p[1,p,c]=v1; dst_p[2,p,c]=v2; dst_p[3,p,c]=v3; dst_p[4,p,c]=v4
                dst_sc[p, c] = sc
            end
        else
            mul!(view(dst_p, :, :, c), transpose(view(P_child, :, 1:ns, c)), view(q_par, :, :, c))
            for p in 1:np
                m = 0.0
                for s in 1:ns
                    v = dst_p[s, p, c]
                    if v > m; m = v; end
                end
                sc = sc_par[p, c]
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    for s in 1:ns; dst_p[s, p, c] *= invm; end
                    sc += log(m)
                end
                dst_sc[p, c] = sc
            end
        end
    end
    return dst_p, dst_sc
end

"""
    populate_all_up_messages!(cache, tree, sub_model, rate_model, clock)

Populate exact downward partials, `msg_bufs`, AND exact upward directional
messages `(up_partials[u], up_scales[u])` for every node `u` in one O(N) sweep!
"""
function populate_all_up_messages!(
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel,
    clock::AbstractClockModel
)
    ll = tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; force_full=true, populate_msgs=true)
    isfinite(ll) || return ll
    models, _, _ = _expand_rate_components(sub_model, rate_model)
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats
    r = root_node(tree)

    up_r = cache.up_partials[r]
    sc_r = cache.up_scales[r]
    fill!(sc_r, 0.0)
    @inbounds for c in 1:nc
        pi_c = frequencies(models[c])
        for p in 1:np, i in 1:ns
            up_r[i, p, c] = pi_c[i]
        end
    end

    q_tmp = cache.q_buf
    sc_tmp = Matrix{Float64}(undef, np, nc)

    for u in preorder_nodes(tree)
        ch = tree.children[u]
        isempty(ch) && continue
        up_u = cache.up_partials[u]
        sc_u = cache.up_scales[u]
        for v in ch
            copyto!(q_tmp, up_u)
            copyto!(sc_tmp, sc_u)
            @inbounds for w in ch
                w == v && continue
                mw = cache.msg_bufs[w]
                scw = cache.cum_scales[w][cache.active_slot[w]]
                @simd for idx in eachindex(q_tmp)
                    q_tmp[idx] *= mw[idx]
                end
                @simd for idx in eachindex(sc_tmp)
                    sc_tmp[idx] += scw[idx]
                end
            end
            # Rescale q_tmp before propagating across P_v'
            @inbounds for c in 1:nc, p in 1:np
                m = 0.0
                for s in 1:ns
                    val = q_tmp[s, p, c]
                    if val > m; m = val; end
                end
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    for s in 1:ns; q_tmp[s, p, c] *= invm; end
                    sc_tmp[p, c] += log(m)
                end
            end
            if !isempty(tree.children[v])
                _propagate_up_step!(cache.up_partials[v], cache.up_scales[v], q_tmp, sc_tmp, cache.P_bufs[v])
            end
        end
    end
    return ll
end

"""
Compute exact upward message `(up_g, sc_g)` arriving at target node `g` by walking
ONLY the single path `root -> ... -> g` (`O(depth(g))` nodes instead of `O(N)`!).
Assumes `cache`'s downward partials and `P_bufs` are currently up-to-date.
"""
function compute_path_up_message!(
    up_g::Array{Float64, 3},
    sc_g::Matrix{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel,
    clock::AbstractClockModel,
    g::Int
)
    models, rates, _ = _expand_rate_components(sub_model, rate_model)
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats
    r = root_node(tree)

    # Initialize at root: up = pi, sc = 0
    fill!(sc_g, 0.0)
    @inbounds for c in 1:nc
        pi_c = frequencies(models[c])
        for p in 1:np, i in 1:ns
            up_g[i, p, c] = pi_c[i]
        end
    end
    g == r && return (up_g, sc_g)

    # Collect path from root down to g: [r, ..., parent[g], g]
    path = Int[g]
    curr = g
    while curr != r
        curr = tree.parent[curr]
        push!(path, curr)
    end
    reverse!(path)

    # Ensure subs_buf is current for sibling edges along the path
    branch_substitutions!(cache.subs_buf, clock, tree)
    mhash = _model_fingerprint(sub_model, rates)
    model_changed = (mhash != cache.last_model_hash)
    if model_changed
        cache.last_model_hash = mhash
        fill!(cache.last_P_subs, -1.0)
    end

    if isempty(cache.q_buf)
        cache.q_buf = Array{Float64, 3}(undef, ns, np, nc)
    end
    msg_sib = cache.q_buf # reuse cache scratch (ns × np × nc)
    up_next = Array{Float64, 3}(undef, ns, np, nc)
    sc_next = Matrix{Float64}(undef, np, nc)

    @inbounds for k in 1:(length(path) - 1)
        u = path[k]
        child_on_path = path[k + 1]
        # Multiply up_g by messages of all siblings of child_on_path
        for w in tree.children[u]
            w == child_on_path && continue
            sw = cache.subs_buf[w]
            if model_changed || sw != cache.last_P_subs[w]
                if sub_model isa MixtureSubstitutionModel
                    _compute_branch_P!(cache.P_bufs[w], models, rates, sw, nc)
                else
                    _compute_branch_P_single!(cache.P_bufs[w], sub_model, rates, sw, nc)
                end
                cache.last_P_subs[w] = sw
            end
            _compute_node_msg!(msg_sib, cache.P_bufs[w], cache, w)
            scw = cache.cum_scales[w][cache.active_slot[w]]
            @simd for idx in eachindex(up_g)
                up_g[idx] *= msg_sib[idx]
            end
            @simd for idx in eachindex(sc_g)
                sc_g[idx] += scw[idx]
            end
        end
        # Ensure P for child_on_path is fresh
        sc_p = cache.subs_buf[child_on_path]
        if model_changed || sc_p != cache.last_P_subs[child_on_path]
            if sub_model isa MixtureSubstitutionModel
                _compute_branch_P!(cache.P_bufs[child_on_path], models, rates, sc_p, nc)
            else
                _compute_branch_P_single!(cache.P_bufs[child_on_path], sub_model, rates, sc_p, nc)
            end
            cache.last_P_subs[child_on_path] = sc_p
        end
        _propagate_up_step!(up_next, sc_next, up_g, sc_g, cache.P_bufs[child_on_path])
        copyto!(up_g, up_next)
        copyto!(sc_g, sc_next)
    end
    return (up_g, sc_g)
end

# ------------------------------------------------------------------------------
# O(1)-Node 4-Subtree Directional NNI Sweep + Branch Newton Optimization for fit_ml
# ------------------------------------------------------------------------------

"""
    directional_branch_and_nni_sweep!(dag, tree_name; include_prior = false,
                                      optimize_nni_branch = true) -> Bool

Perform a single O(N) Euler-tour directional sweep over an `UnrootedTree` in `dag`:
1. Computes exact directional downward + upward messages once (`populate_all_up_messages!`).
2. Optimizes every branch length via safeguarded O(1)-node Newton-Raphson (`optimize_edge_newton`).
3. Evaluates both NNI rearrangements at every internal edge `(p, u)` in O(1) node
   operations using the 4 incident boundary messages (with optional local Newton
   optimization of the central branch length!) and accepts improving moves immediately.
"""
function directional_branch_and_nni_sweep!(
    dag::ModelDAG,
    tree_name::Symbol;
    include_prior::Bool = false,
    optimize_nni_branch::Bool = true,
    optimize_branches::Bool = true,
    do_nni::Bool = true
)::Bool
    tr = dag[tree_name]::UnrootedTree
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    ntot <= nt + 1 && return false

    # Locate primary clamped PhyloCTMC descendant with NativeBackend TreeLikelihoodCache
    seq_nd = nothing
    for dname in dag.descendants[tree_name]
        nd = dag.nodes[dname]
        if nd isa StochasticNode && nd.clamped && nd.last_dist isa PhyloCTMC && nd.cache isa TreeLikelihoodCache
            seq_nd = nd
            break
        end
    end
    seq_nd === nothing && return _nni_sweep_unrooted!(dag, tree_name; include_prior=include_prior)

    # Check if there is only 1 clamped PhyloCTMC node (if multiple partitions, fall back cleanly)
    n_clamped = count(nm -> (dag.nodes[nm] isa StochasticNode && dag.nodes[nm].clamped), dag.order)
    n_clamped == 1 || return _nni_sweep_unrooted!(dag, tree_name; include_prior=include_prior)

    dist = seq_nd.dist_fn(dag)::PhyloCTMC
    cache = seq_nd.cache::TreeLikelihoodCache
    rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
    models, rates, cat_w = _expand_rate_components(dist.sub_model, rm)
    pat_w = cache.weights
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats

    tnd = dag.nodes[tree_name]::StochasticNode
    tprior = tnd.last_dist
    bprior = (include_prior && tprior isa UniformTreePrior) ? tprior.branch_prior : nothing
    es = EdgeNewtonScratch(ns, np, nc)

    improved_any = false

    # Phase 1: Single-pass O(N) directional Newton branch-length optimization
    if optimize_branches
        populate_all_up_messages!(cache, tr, dist.sub_model, rm, dist.clock)
        q_e = Array{Float64, 3}(undef, ns, np, nc)
        sc_e = Matrix{Float64}(undef, np, nc)
        for u in preorder_nodes(tr)
            ch = tr.children[u]
            isempty(ch) && continue
            up_u = cache.up_partials[u]
            sc_u = cache.up_scales[u]
            for v in ch
                copyto!(q_e, up_u)
                copyto!(sc_e, sc_u)
                @inbounds for w in ch
                    w == v && continue
                    mw = cache.msg_bufs[w]
                    scw = cache.cum_scales[w][cache.active_slot[w]]
                    @simd for idx in eachindex(q_e); q_e[idx] *= mw[idx]; end
                    @simd for idx in eachindex(sc_e); sc_e[idx] += scw[idx]; end
                end
                fv = cache.partials[v][cache.active_slot[v]]
                scv = cache.cum_scales[v][cache.active_slot[v]]
                t_old = tr.branch_length[v]
                t_opt, _ = optimize_edge_newton(q_e, sc_e, fv, scv, pat_w, models, rates, cat_w, t_old; branch_prior=bprior, max_iters=4, scratch=es)
                if abs(t_opt - t_old) > 1e-6 * max(t_old, 1e-3)
                    tr.branch_length[v] = t_opt
                    # Refresh P_bufs[v] and msg_bufs[v] immediately so siblings see updated length!
                    if dist.sub_model isa MixtureSubstitutionModel
                        _compute_branch_P!(cache.P_bufs[v], models, rates, t_opt, nc)
                    else
                        _compute_branch_P_single!(cache.P_bufs[v], dist.sub_model, rates, t_opt, nc)
                    end
                    cache.last_P_subs[v] = t_opt
                    _compute_node_msg!(cache.msg_bufs[v], cache.P_bufs[v], cache, v)
                    # Propagate refreshed upward message into v if internal
                    if !isempty(tr.children[v])
                        _propagate_up_step!(cache.up_partials[v], cache.up_scales[v], q_e, sc_e, cache.P_bufs[v])
                    end
                    improved_any = true
                end
            end
        end
        mark_all_dirty!(tr)
        mark_node_dirty!(dag, tree_name)
        evaluate!(dag; force_full=true)
    end

    do_nni || return improved_any

    # Phase 2: O(1)-node 4-subtree directional NNI scoring across all internal edges!
    populate_all_up_messages!(cache, tr, dist.sub_model, rm, dist.clock)
    m_top = Array{Float64, 3}(undef, ns, np, nc)
    sc_top = Matrix{Float64}(undef, np, nc)
    q_cand = Array{Float64, 3}(undef, ns, np, nc)
    sc_qc = Matrix{Float64}(undef, np, nc)
    f_cand = Array{Float64, 3}(undef, ns, np, nc)
    sc_fc = Matrix{Float64}(undef, np, nc)

    for u in (nt + 2):ntot
        p = tr.parent[u]
        p == 0 && continue
        ch_u = tr.children[u]
        length(ch_u) == 2 || continue
        other_p = Int[x for x in tr.children[p] if x != u]
        isempty(other_p) && continue

        c1, c2 = ch_u[1], ch_u[2]
        sib = other_p[1]

        # Build m_top = up_partials[p] * prod_{w in other_p, w != sib} msg[w]
        copyto!(m_top, cache.up_partials[p])
        copyto!(sc_top, cache.up_scales[p])
        @inbounds for w in other_p
            w == sib && continue
            mw = cache.msg_bufs[w]
            scw = cache.cum_scales[w][cache.active_slot[w]]
            @simd for idx in eachindex(m_top); m_top[idx] *= mw[idx]; end
            @simd for idx in eachindex(sc_top); sc_top[idx] += scw[idx]; end
        end

        m_c1 = cache.msg_bufs[c1]; sc_c1 = cache.cum_scales[c1][cache.active_slot[c1]]
        m_c2 = cache.msg_bufs[c2]; sc_c2 = cache.cum_scales[c2][cache.active_slot[c2]]
        m_sib = cache.msg_bufs[sib]; sc_sib = cache.cum_scales[sib][cache.active_slot[sib]]

        t_u = tr.branch_length[u]
        # Current exact score (using current edge u)
        @inbounds for idx in eachindex(q_cand)
            q_cand[idx] = m_top[idx] * m_sib[idx]
        end
        @inbounds for idx in eachindex(sc_qc)
            sc_qc[idx] = sc_top[idx] + sc_sib[idx]
        end
        fu = cache.partials[u][cache.active_slot[u]]
        scu = cache.cum_scales[u][cache.active_slot[u]]
        base_ll, _, _ = edge_loglik_and_derivs(q_cand, sc_qc, fu, scu, pat_w, models, rates, cat_w, t_u; need_derivs=false, scratch=es)
        if bprior !== nothing
            base_ll += Float64(logpdf(bprior, t_u))
        end

        best_swap = 0
        best_ll = base_ll
        best_t = t_u
        t_trial = t_u < 0.02 ? 0.05 : t_u

        # Swap 1: c1 <-> sib  => u has (sib, c2), p has (u, c1)
        @inbounds for idx in eachindex(f_cand)
            f_cand[idx] = m_sib[idx] * m_c2[idx]
            q_cand[idx] = m_top[idx] * m_c1[idx]
        end
        @inbounds for idx in eachindex(sc_fc)
            sc_fc[idx] = sc_sib[idx] + sc_c2[idx]
            sc_qc[idx] = sc_top[idx] + sc_c1[idx]
        end
        ll1_0, _, _ = edge_loglik_and_derivs(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_trial; need_derivs=false, scratch=es)
        bprior !== nothing && (ll1_0 += Float64(logpdf(bprior, t_trial)))
        t1, ll1 = if optimize_nni_branch && ll1_0 > base_ll - 15.0
            optimize_edge_newton(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_trial; branch_prior=bprior, max_iters=3, scratch=es)
        else
            (t_trial, ll1_0)
        end
        if ll1 > best_ll + 1e-6
            best_ll = ll1; best_swap = 1; best_t = t1
        end

        # Swap 2: c2 <-> sib  => u has (c1, sib), p has (u, c2)
        @inbounds for idx in eachindex(f_cand)
            f_cand[idx] = m_c1[idx] * m_sib[idx]
            q_cand[idx] = m_top[idx] * m_c2[idx]
        end
        @inbounds for idx in eachindex(sc_fc)
            sc_fc[idx] = sc_c1[idx] + sc_sib[idx]
            sc_qc[idx] = sc_top[idx] + sc_c2[idx]
        end
        ll2_0, _, _ = edge_loglik_and_derivs(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_trial; need_derivs=false, scratch=es)
        bprior !== nothing && (ll2_0 += Float64(logpdf(bprior, t_trial)))
        t2, ll2 = if optimize_nni_branch && ll2_0 > base_ll - 15.0
            optimize_edge_newton(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_trial; branch_prior=bprior, max_iters=3, scratch=es)
        else
            (t_trial, ll2_0)
        end
        if ll2 > best_ll + 1e-6
            best_ll = ll2; best_swap = 2; best_t = t2
        end

        if best_swap > 0
            c_sw = best_swap == 1 ? c1 : c2
            _replace_child!(tr.children, u, c_sw, sib)
            _replace_child!(tr.children, p, sib, c_sw)
            tr.parent[sib] = u
            tr.parent[c_sw] = p
            tr.branch_length[u] = best_t
            improved_any = true
            # Refresh directional cache after topology edit
            populate_all_up_messages!(cache, tr, dist.sub_model, rm, dist.clock)
        end
    end

    if improved_any
        mark_all_dirty!(tr)
        mark_node_dirty!(dag, tree_name)
        evaluate!(dag; force_full=true)
    end
    return improved_any
end

# ------------------------------------------------------------------------------
# Fast Path-Only Directional Exact-Local Scoring for InformedNarrowExchangeOperator
# ------------------------------------------------------------------------------

"""
Preallocated zero-allocation scratch buffers for directional local NNI scoring
inside hot MCMC loops (`InformedNarrowExchangeOperator`).
"""
mutable struct DirectionalScratch
    ns::Int
    np::Int
    nc::Int
    up_g::Array{Float64, 3}
    sc_g::Matrix{Float64}
    up_next::Array{Float64, 3}
    sc_next::Matrix{Float64}
    m_aunt_p::Array{Float64, 3}
    m_c1_p::Array{Float64, 3}
    m_c1_g::Array{Float64, 3}
    m_c2_p::Array{Float64, 3}
    m_c2_g::Array{Float64, 3}
    f_cand::Array{Float64, 3}
    q_cand::Array{Float64, 3}
    sc_fc::Matrix{Float64}
    sc_qc::Matrix{Float64}
    P_tmp::Array{Float64, 3}
    a0::Matrix{Float64}
    m0::Matrix{Float64}
    path::Vector{Int}
end

function DirectionalScratch(ns::Int, np::Int, nc::Int)
    P_tmp = Array{Float64, 3}(undef, ns, ns + 1, nc)
    for c in 1:nc, s in 1:ns; P_tmp[s, ns + 1, c] = 1.0; end
    return DirectionalScratch(
        ns, np, nc,
        Array{Float64, 3}(undef, ns, np, nc), Matrix{Float64}(undef, np, nc),
        Array{Float64, 3}(undef, ns, np, nc), Matrix{Float64}(undef, np, nc),
        Array{Float64, 3}(undef, ns, np, nc),
        Array{Float64, 3}(undef, ns, np, nc), Array{Float64, 3}(undef, ns, np, nc),
        Array{Float64, 3}(undef, ns, np, nc), Array{Float64, 3}(undef, ns, np, nc),
        Array{Float64, 3}(undef, ns, np, nc), Array{Float64, 3}(undef, ns, np, nc),
        Matrix{Float64}(undef, np, nc), Matrix{Float64}(undef, np, nc),
        P_tmp, Matrix{Float64}(undef, np, nc), Matrix{Float64}(undef, ns, np),
        Int[]
    )
end

function _edge_loglik_fast!(
    a0::Matrix{Float64}, m0::Matrix{Float64},
    q_top::Array{Float64, 3}, sc_top::Matrix{Float64},
    f_bot::Array{Float64, 3}, sc_bot::Matrix{Float64},
    P_edge::Array{Float64, 3},
    pat_weights::AbstractVector{<:Real},
    cat_weights::Vector{Float64},
    any_scaled::Bool
)::Float64
    ns, np, nc = size(q_top)
    @inbounds for c in 1:nc
        if ns == 4
            p11=P_edge[1,1,c]; p12=P_edge[1,2,c]; p13=P_edge[1,3,c]; p14=P_edge[1,4,c]
            p21=P_edge[2,1,c]; p22=P_edge[2,2,c]; p23=P_edge[2,3,c]; p24=P_edge[2,4,c]
            p31=P_edge[3,1,c]; p32=P_edge[3,2,c]; p33=P_edge[3,3,c]; p34=P_edge[3,4,c]
            p41=P_edge[4,1,c]; p42=P_edge[4,2,c]; p43=P_edge[4,3,c]; p44=P_edge[4,4,c]
            @simd for p in 1:np
                q1=q_top[1,p,c]; q2=q_top[2,p,c]; q3=q_top[3,p,c]; q4=q_top[4,p,c]
                x1=f_bot[1,p,c]; x2=f_bot[2,p,c]; x3=f_bot[3,p,c]; x4=f_bot[4,p,c]
                a0[p,c] = q1*(p11*x1+p12*x2+p13*x3+p14*x4) + q2*(p21*x1+p22*x2+p23*x3+p24*x4) +
                          q3*(p31*x1+p32*x2+p33*x3+p34*x4) + q4*(p41*x1+p42*x2+p43*x3+p44*x4)
            end
        else
            mul!(m0, view(P_edge, :, 1:ns, c), view(f_bot, :, :, c))
            for p in 1:np
                s0 = 0.0
                for i in 1:ns; s0 += q_top[i,p,c] * m0[i,p]; end
                a0[p,c] = s0
            end
        end
    end
    total_ll = 0.0
    if !any_scaled
        @inbounds for p in 1:np
            sl = 0.0
            for c in 1:nc
                sl += cat_weights[c] * a0[p, c]
            end
            sl > 0.0 || return -Inf
            total_ll += pat_weights[p] * log(sl)
        end
    else
        @inbounds for p in 1:np
            max_lp = -Inf
            for c in 1:nc
                v = a0[p, c]
                lp = v > 0.0 ? (log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) : -Inf
                if lp > max_lp; max_lp = lp; end
            end
            isfinite(max_lp) || return -Inf
            sw = 0.0
            for c in 1:nc
                v = a0[p, c]
                if v > 0.0
                    sw += exp((log(cat_weights[c]) + log(v) + sc_top[p, c] + sc_bot[p, c]) - max_lp)
                end
            end
            total_ll += pat_weights[p] * (max_lp + log(sw))
        end
    end
    return total_ll
end

"""
Zero-allocation path-only directional exact-local scoring of `{y1, y2}` for
`InformedNarrowExchangeOperator` on `TimeTree`. Returns `(ll_y1, ll_y2)` or `nothing`.
"""
@inline function _fill_P_scratch!(P_tmp::Array{Float64, 3}, sub_model, is_mix::Bool, models, rates::Vector{Float64}, s_len::Float64, nc::Int)
    if is_mix
        _compute_branch_P!(P_tmp, models::Vector{AbstractSubstitutionModel}, rates, s_len, nc)
    else
        _compute_branch_P_single!(P_tmp, sub_model, rates, s_len, nc)
    end
end

function _score_narrow_dir_core!(
    sc::DirectionalScratch,
    cache::TreeLikelihoodCache,
    tr::TimeTree,
    sub_model::M,
    clock::C,
    is_mix::Bool,
    models,
    rates::Vector{Float64},
    cat_w::Vector{Float64},
    p::Int, g::Int, aunt::Int, c1::Int, c2::Int
) where {M<:AbstractSubstitutionModel, C<:AbstractClockModel}
    pat_w = cache.weights
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats
    r = root_node(tr)
    up_g = sc.up_g; sc_g = sc.sc_g
    fill!(sc_g, 0.0)
    pi_single = is_mix ? nothing : frequencies(sub_model)
    @inbounds for c in 1:nc
        pi_c = is_mix ? frequencies((models::Vector{AbstractSubstitutionModel})[c]) : (pi_single::Vector{Float64})
        for pt in 1:np, i in 1:ns
            up_g[i, pt, c] = pi_c[i]
        end
    end
    if g != r
        path = sc.path
        empty!(path)
        curr = g
        push!(path, curr)
        while curr != r
            curr = tr.parent[curr]
            push!(path, curr)
        end
        reverse!(path)
        branch_substitutions!(cache.subs_buf, clock, tr)
        mhash = _model_fingerprint(sub_model, rates)
        model_changed = (mhash != cache.last_model_hash)
        if model_changed
            cache.last_model_hash = mhash
            fill!(cache.last_P_subs, -1.0)
        end
        if isempty(cache.q_buf)
            cache.q_buf = Array{Float64, 3}(undef, ns, np, nc)
        end
        msg_sib = cache.q_buf
        up_next = sc.up_next; sc_next = sc.sc_next
        @inbounds for k in 1:(length(path) - 1)
            u = path[k]
            ch_on = path[k + 1]
            for w in tr.children[u]
                w == ch_on && continue
                sw = cache.subs_buf[w]
                if model_changed || sw != cache.last_P_subs[w]
                    _fill_P_scratch!(cache.P_bufs[w], sub_model, is_mix, models, rates, sw, nc)
                    cache.last_P_subs[w] = sw
                end
                _compute_node_msg!(msg_sib, cache.P_bufs[w], cache, w)
                scw = cache.cum_scales[w][cache.active_slot[w]]
                @simd for idx in eachindex(up_g); up_g[idx] *= msg_sib[idx]; end
                @simd for idx in eachindex(sc_g); sc_g[idx] += scw[idx]; end
            end
            sp_on = cache.subs_buf[ch_on]
            if model_changed || sp_on != cache.last_P_subs[ch_on]
                _fill_P_scratch!(cache.P_bufs[ch_on], sub_model, is_mix, models, rates, sp_on, nc)
                cache.last_P_subs[ch_on] = sp_on
            end
            _propagate_up_step!(up_next, sc_next, up_g, sc_g, cache.P_bufs[ch_on])
            copyto!(up_g, up_next)
            copyto!(sc_g, sc_next)
        end
    end

    hp = tr.node_heights[p]; hg = tr.node_heights[g]
    r_c1 = branch_rate(clock, c1); r_c2 = branch_rate(clock, c2)
    r_aunt = branch_rate(clock, aunt); r_p = branch_rate(clock, p)
    P_tmp = sc.P_tmp
    m_aunt_p = sc.m_aunt_p; m_c1_p = sc.m_c1_p; m_c1_g = sc.m_c1_g
    m_c2_p = sc.m_c2_p; m_c2_g = sc.m_c2_g

    _fill_P_scratch!(P_tmp, sub_model, is_mix, models, rates, r_aunt * (hp - tr.node_heights[aunt]), nc); _compute_node_msg!(m_aunt_p, P_tmp, cache, aunt)
    _fill_P_scratch!(P_tmp, sub_model, is_mix, models, rates, r_c1 * (hp - tr.node_heights[c1]), nc);     _compute_node_msg!(m_c1_p, P_tmp, cache, c1)
    _fill_P_scratch!(P_tmp, sub_model, is_mix, models, rates, r_c1 * (hg - tr.node_heights[c1]), nc);     _compute_node_msg!(m_c1_g, P_tmp, cache, c1)
    _fill_P_scratch!(P_tmp, sub_model, is_mix, models, rates, r_c2 * (hp - tr.node_heights[c2]), nc);     _compute_node_msg!(m_c2_p, P_tmp, cache, c2)
    _fill_P_scratch!(P_tmp, sub_model, is_mix, models, rates, r_c2 * (hg - tr.node_heights[c2]), nc);     _compute_node_msg!(m_c2_g, P_tmp, cache, c2)
    _fill_P_scratch!(P_tmp, sub_model, is_mix, models, rates, r_p * (hg - hp), nc)

    sc_c1 = cache.cum_scales[c1][cache.active_slot[c1]]
    sc_c2 = cache.cum_scales[c2][cache.active_slot[c2]]
    sc_aunt = cache.cum_scales[aunt][cache.active_slot[aunt]]
    need_sc = cache.any_scaled || any(!=(0.0), sc_g)
    f_cand = sc.f_cand; q_cand = sc.q_cand; sc_fc = sc.sc_fc; sc_qc = sc.sc_qc

    @inbounds for idx in eachindex(f_cand)
        f_cand[idx] = m_aunt_p[idx] * m_c2_p[idx]
        q_cand[idx] = up_g[idx] * m_c1_g[idx]
    end
    if need_sc
        @inbounds for idx in eachindex(sc_fc)
            sc_fc[idx] = sc_aunt[idx] + sc_c2[idx]
            sc_qc[idx] = sc_g[idx] + sc_c1[idx]
        end
    end
    ll_1 = _edge_loglik_fast!(sc.a0, sc.m0, q_cand, sc_qc, f_cand, sc_fc, P_tmp, pat_w, cat_w, need_sc)

    @inbounds for idx in eachindex(f_cand)
        f_cand[idx] = m_c1_p[idx] * m_aunt_p[idx]
        q_cand[idx] = up_g[idx] * m_c2_g[idx]
    end
    if need_sc
        @inbounds for idx in eachindex(sc_fc)
            sc_fc[idx] = sc_c1[idx] + sc_aunt[idx]
            sc_qc[idx] = sc_g[idx] + sc_c2[idx]
        end
    end
    ll_2 = _edge_loglik_fast!(sc.a0, sc.m0, q_cand, sc_qc, f_cand, sc_fc, P_tmp, pat_w, cat_w, need_sc)
    return (ll_1, ll_2)
end

function score_narrow_exchange_directional!(
    scratch_ref::Ref{Union{Nothing, DirectionalScratch}},
    dag::ModelDAG,
    tree_name::Symbol,
    p::Int, g::Int, aunt::Int, c1::Int, c2::Int
)
    tr = dag[tree_name]::TimeTree
    seq_nd = nothing
    n_clamped = 0
    for nm in dag.order
        nd = dag.nodes[nm]
        if nd isa StochasticNode && nd.clamped
            n_clamped += 1
            if nd.last_dist isa PhyloCTMC && nd.cache isa TreeLikelihoodCache
                seq_nd = nd
            end
        end
    end
    (n_clamped == 1 && seq_nd !== nothing) || return nothing

    dist = seq_nd.dist_fn(dag)::PhyloCTMC
    cache = seq_nd.cache::TreeLikelihoodCache
    rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
    is_mix = dist.sub_model isa MixtureSubstitutionModel
    models = is_mix ? first(_expand_rate_components(dist.sub_model, rm)) : nothing
    rates, cat_w = if is_mix
        _, r_m, w_m = _expand_rate_components(dist.sub_model, rm)
        r_m, w_m
    else
        category_rates(rm), category_weights(rm)
    end
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats

    sc = scratch_ref[]
    if sc === nothing || sc.ns != ns || sc.np != np || sc.nc != nc
        sc = DirectionalScratch(ns, np, nc)
        scratch_ref[] = sc
    end
    return _score_narrow_dir_core!(sc, cache, tr, dist.sub_model, dist.clock, is_mix, models, rates, cat_w, p, g, aunt, c1, c2)
end
