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
    ec::ReversibleEigenCache,
    t::Float64;
    W_buf::Union{Nothing, Matrix{Float64}} = nothing,
    e0_buf::Union{Nothing, Vector{Float64}} = nothing,
    e1_buf::Union{Nothing, Vector{Float64}} = nothing,
    e2_buf::Union{Nothing, Vector{Float64}} = nothing
)
    ns = length(ec.lambda)
    U = ec.U
    Uinv = ec.Uinv
    lam = ec.lambda
    if ns <= 4
        @inbounds begin
            if ns == 4
                l1 = lam[1]; l2 = lam[2]; l3 = lam[3]; l4 = lam[4]
                e0_1 = exp(l1 * t); e0_2 = exp(l2 * t); e0_3 = exp(l3 * t); e0_4 = exp(l4 * t)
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
                for j in 1:ns, i in 1:ns
                    s0 = 0.0; s1 = 0.0; s2 = 0.0
                    for k in 1:ns
                        lk = lam[k]
                        c = U[i, k] * Uinv[k, j] * exp(lk * t)
                        s0 += c; c1 = lk * c; s1 += c1; s2 += lk * c1
                    end
                    P[i, j] = s0 < 0.0 ? 0.0 : s0
                    dP[i, j] = s1; d2P[i, j] = s2
                end
            end
        end
        return P, dP, d2P
    end

    # M5a: O(ns) exp() + BLAS DGEMM for ns > 4 (zero per-call allocations with scratch buffers!)
    W = W_buf === nothing ? Matrix{Float64}(undef, ns, ns) : W_buf
    e0v = e0_buf === nothing ? Vector{Float64}(undef, ns) : e0_buf
    e1v = e1_buf === nothing ? Vector{Float64}(undef, ns) : e1_buf
    e2v = e2_buf === nothing ? Vector{Float64}(undef, ns) : e2_buf
    @inbounds for k in 1:ns
        lk = lam[k]
        ev = exp(lk * t)
        e0v[k] = ev
        ev1 = lk * ev
        e1v[k] = ev1
        e2v[k] = lk * ev1
    end
    @inbounds for j in 1:ns
        @simd for k in 1:ns
            W[k, j] = e0v[k] * Uinv[k, j]
        end
    end
    mul!(P, U, W)
    @inbounds for idx in eachindex(P)
        if P[idx] < 0.0; P[idx] = 0.0; end
    end
    @inbounds for j in 1:ns
        @simd for k in 1:ns
            W[k, j] = e1v[k] * Uinv[k, j]
        end
    end
    mul!(dP, U, W)
    @inbounds for j in 1:ns
        @simd for k in 1:ns
            W[k, j] = e2v[k] * Uinv[k, j]
        end
    end
    mul!(d2P, U, W)
    return P, dP, d2P
end

function transition_012!(
    P::AbstractMatrix{Float64},
    dP::AbstractMatrix{Float64},
    d2P::AbstractMatrix{Float64},
    model::AbstractSubstitutionModel,
    t::Float64;
    W_buf::Union{Nothing, Matrix{Float64}} = nothing,
    e0_buf::Union{Nothing, Vector{Float64}} = nothing,
    e1_buf::Union{Nothing, Vector{Float64}} = nothing,
    e2_buf::Union{Nothing, Vector{Float64}} = nothing
)
    return transition_012!(P, dP, d2P, eigen_cache(model), t; W_buf=W_buf, e0_buf=e0_buf, e1_buf=e1_buf, e2_buf=e2_buf)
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
    # Eigenspace buffers for ns >= 4 (DNA4 / AA20 / Codon61)
    Z_eig::Array{Float64, 3}
    e0_vec::Vector{Float64}
    e1_vec::Vector{Float64}
    e2_vec::Vector{Float64}
    # Hoisted log-weight and scaled-reduction scratch (zero alloc, eliminates 6x log / 2x exp!)
    log_w::Vector{Float64}
    lp_buf::Vector{Float64}
end
EdgeNewtonScratch(ns::Int, np::Int, nc::Int) = EdgeNewtonScratch(
    Matrix{Float64}(undef, ns, ns), Matrix{Float64}(undef, ns, ns), Matrix{Float64}(undef, ns, ns),
    ns > 4 ? Matrix{Float64}(undef, ns, ns) : Matrix{Float64}(undef, 0, 0),
    Matrix{Float64}(undef, np, nc), Matrix{Float64}(undef, np, nc), Matrix{Float64}(undef, np, nc),
    ns > 4 ? Matrix{Float64}(undef, ns, np) : Matrix{Float64}(undef, 0, 0),
    ns > 4 ? Matrix{Float64}(undef, ns, np) : Matrix{Float64}(undef, 0, 0),
    ns > 4 ? Matrix{Float64}(undef, ns, np) : Matrix{Float64}(undef, 0, 0),
    ns >= 4 ? Array{Float64, 3}(undef, ns, np, nc) : Array{Float64, 3}(undef, 0, 0, 0),
    Vector{Float64}(undef, ns),
    Vector{Float64}(undef, ns),
    Vector{Float64}(undef, ns),
    Vector{Float64}(undef, nc),
    Vector{Float64}(undef, nc)
)

# Shared fast pattern reduction: 1 log + 0 exp on equal-scale/unscaled patterns, 1 log + 1 exp on mixed scales!
@inline function _reduce_edge_ll_derivs(
    es::EdgeNewtonScratch,
    sc_top::Matrix{Float64},
    sc_bot::Matrix{Float64},
    pat_weights::AbstractVector{<:Real},
    cat_weights::Vector{Float64},
    np::Int, nc::Int,
    need_derivs::Bool
)::Tuple{Float64, Float64, Float64}
    a0 = es.a0; a1 = es.a1; a2 = es.a2
    log_w = es.log_w
    lp_buf = es.lp_buf
    @inbounds for c in 1:nc
        cw = cat_weights[c]
        log_w[c] = cw > 0.0 ? log(cw) : -Inf
    end
    total_ll = 0.0
    total_d1 = 0.0
    total_d2 = 0.0
    @inbounds for p in 1:np
        sc0 = sc_top[p, 1] + sc_bot[p, 1]
        same_sc = true
        for c in 2:nc
            if (sc_top[p, c] + sc_bot[p, c]) != sc0
                same_sc = false
                break
            end
        end
        wp = pat_weights[p]
        if same_sc
            tot = 0.0
            if need_derivs
                s1 = 0.0; s2 = 0.0
                for c in 1:nc
                    v = a0[p, c]
                    if v > 0.0
                        wc = cat_weights[c]
                        tot += wc * v
                        s1 += wc * a1[p, c]
                        s2 += wc * a2[p, c]
                    end
                end
                tot > 0.0 || return (-Inf, 0.0, 0.0)
                total_ll += wp * (sc0 + log(tot))
                inv_tot = 1.0 / tot
                r1 = s1 * inv_tot
                r2 = s2 * inv_tot
                total_d1 += wp * r1
                total_d2 += wp * (r2 - r1 * r1)
            else
                for c in 1:nc
                    v = a0[p, c]
                    if v > 0.0
                        tot += cat_weights[c] * v
                    end
                end
                tot > 0.0 || return (-Inf, 0.0, 0.0)
                total_ll += wp * (sc0 + log(tot))
            end
        else
            max_lp = -Inf
            for c in 1:nc
                v = a0[p, c]
                lp = v > 0.0 ? (log_w[c] + log(v) + sc_top[p, c] + sc_bot[p, c]) : -Inf
                lp_buf[c] = lp
                if lp > max_lp; max_lp = lp; end
            end
            isfinite(max_lp) || return (-Inf, 0.0, 0.0)
            sum_w = 0.0
            if need_derivs
                r1_num = 0.0; r2_num = 0.0
                for c in 1:nc
                    lp = lp_buf[c]
                    if isfinite(lp)
                        ew = exp(lp - max_lp)
                        sum_w += ew
                        inv_v = 1.0 / a0[p, c]
                        r1_num += ew * (a1[p, c] * inv_v)
                        r2_num += ew * (a2[p, c] * inv_v)
                    end
                end
                total_ll += wp * (max_lp + log(sum_w))
                inv_sw = 1.0 / sum_w
                r1 = r1_num * inv_sw
                r2 = r2_num * inv_sw
                total_d1 += wp * r1
                total_d2 += wp * (r2 - r1 * r1)
            else
                for c in 1:nc
                    lp = lp_buf[c]
                    if isfinite(lp)
                        sum_w += exp(lp - max_lp)
                    end
                end
                total_ll += wp * (max_lp + log(sum_w))
            end
        end
    end
    return (total_ll, total_d1, total_d2)
end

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
    scratch::Union{Nothing, EdgeNewtonScratch} = nothing,
    ecaches::Union{Nothing, Vector{ReversibleEigenCache}} = nothing
)
    ns, np, nc = size(q_top)
    es = scratch === nothing ? EdgeNewtonScratch(ns, np, nc) : scratch
    P = es.P; dP = es.dP; d2P = es.d2P
    a0 = es.a0; a1 = es.a1; a2 = es.a2
    m0 = es.m0; m1 = es.m1; m2 = es.m2

    @inbounds for c in 1:nc
        rc = rates[c]
        if need_derivs
            if ecaches !== nothing
                transition_012!(P, dP, d2P, ecaches[c], rc * t; W_buf = (ns > 4 ? es.W_ns : nothing), e0_buf = es.e0_vec, e1_buf = es.e1_vec, e2_buf = es.e2_vec)
            else
                transition_012!(P, dP, d2P, models[c], rc * t; W_buf = (ns > 4 ? es.W_ns : nothing), e0_buf = es.e0_vec, e1_buf = es.e1_vec, e2_buf = es.e2_vec)
            end
            if rc != 1.0
                r2 = rc * rc
                for idx in eachindex(dP)
                    dP[idx] *= rc
                    d2P[idx] *= r2
                end
            end
        else
            if ecaches !== nothing
                if ns > 4
                    transition_matrix!(P, es.W_ns, ecaches[c], rc * t)
                else
                    transition_matrix!(P, ecaches[c], rc * t)
                end
            else
                transition_matrix!(P, models[c], rc * t)
            end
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

    return _reduce_edge_ll_derivs(es, sc_top, sc_bot, pat_weights, cat_weights, np, nc, need_derivs)
end

"""
Safeguarded O(1)-node Newton-Raphson optimization of a single branch length `t`
given fixed directional messages `(q_top, sc_top)` and `(f_bot, sc_bot)` plus
optional univariate log-prior `branch_prior`.
"""
# Eigenspace Z_{k,p,c} edge log-likelihood & 1st/2nd derivatives for ns >= 4 (DNA4 / AA20 / Codon61).
# Builds Z[k,p,c] = (U' * q_top)[k,p,c] * (Uinv * f_bot)[k,p,c] ONCE per edge,
# then every Newton / backtracking step needs ONLY O(ns) exp() + O(ns * np) FMAs (ZERO DGEMMs, ZERO P/dP/d2P)!
function _build_edge_eigenspace!(
    es::EdgeNewtonScratch,
    q_top::Array{Float64, 3},
    f_bot::Array{Float64, 3},
    models::Vector{AbstractSubstitutionModel},
    ecaches::Union{Nothing, Vector{ReversibleEigenCache}} = nothing
)::Vector{Vector{Float64}}
    ns, np, nc = size(q_top)
    Z = es.Z_eig
    lams = Vector{Vector{Float64}}(undef, nc)
    if ns == 4
        @inbounds for c in 1:nc
            ec = ecaches !== nothing ? ecaches[c] : eigen_cache(models[c])
            lams[c] = ec.lambda
            U = ec.U; Ui = ec.Uinv
            u11=U[1,1]; u21=U[2,1]; u31=U[3,1]; u41=U[4,1]
            u12=U[1,2]; u22=U[2,2]; u32=U[3,2]; u42=U[4,2]
            u13=U[1,3]; u23=U[2,3]; u33=U[3,3]; u43=U[4,3]
            u14=U[1,4]; u24=U[2,4]; u34=U[3,4]; u44=U[4,4]
            v11=Ui[1,1]; v12=Ui[1,2]; v13=Ui[1,3]; v14=Ui[1,4]
            v21=Ui[2,1]; v22=Ui[2,2]; v23=Ui[2,3]; v24=Ui[2,4]
            v31=Ui[3,1]; v32=Ui[3,2]; v33=Ui[3,3]; v34=Ui[3,4]
            v41=Ui[4,1]; v42=Ui[4,2]; v43=Ui[4,3]; v44=Ui[4,4]
            @simd for p in 1:np
                q1=q_top[1,p,c]; q2=q_top[2,p,c]; q3=q_top[3,p,c]; q4=q_top[4,p,c]
                f1=f_bot[1,p,c]; f2=f_bot[2,p,c]; f3=f_bot[3,p,c]; f4=f_bot[4,p,c]
                Z[1,p,c] = muladd(u11, q1, muladd(u21, q2, muladd(u31, q3, u41*q4))) * muladd(v11, f1, muladd(v12, f2, muladd(v13, f3, v14*f4)))
                Z[2,p,c] = muladd(u12, q1, muladd(u22, q2, muladd(u32, q3, u42*q4))) * muladd(v21, f1, muladd(v22, f2, muladd(v23, f3, v24*f4)))
                Z[3,p,c] = muladd(u13, q1, muladd(u23, q2, muladd(u33, q3, u43*q4))) * muladd(v31, f1, muladd(v32, f2, muladd(v33, f3, v34*f4)))
                Z[4,p,c] = muladd(u14, q1, muladd(u24, q2, muladd(u34, q3, u44*q4))) * muladd(v41, f1, muladd(v42, f2, muladd(v43, f3, v44*f4)))
            end
        end
        return lams
    end
    Ut_q = es.m0
    Ui_f = es.m1
    @inbounds for c in 1:nc
        ec = ecaches !== nothing ? ecaches[c] : eigen_cache(models[c])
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

    if ns == 4
        @inbounds for c in 1:nc
            rc = rates[c]
            lam = lams[c]
            rl1 = rc * lam[1]; rl2 = rc * lam[2]; rl3 = rc * lam[3]; rl4 = rc * lam[4]
            e01 = exp(rl1 * t); e02 = exp(rl2 * t); e03 = exp(rl3 * t); e04 = exp(rl4 * t)
            e11 = rl1 * e01; e12 = rl2 * e02; e13 = rl3 * e03; e14 = rl4 * e04
            e21 = rl1 * e11; e22 = rl2 * e12; e23 = rl3 * e13; e24 = rl4 * e14
            @simd for p in 1:np
                z1 = Z[1,p,c]; z2 = Z[2,p,c]; z3 = Z[3,p,c]; z4 = Z[4,p,c]
                a0[p, c] = muladd(z1, e01, muladd(z2, e02, muladd(z3, e03, z4 * e04)))
                a1[p, c] = muladd(z1, e11, muladd(z2, e12, muladd(z3, e13, z4 * e14)))
                a2[p, c] = muladd(z1, e21, muladd(z2, e22, muladd(z3, e23, z4 * e24)))
            end
        end
    else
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
                    s0 = muladd(z, e0[k], s0)
                    s1 = muladd(z, e1[k], s1)
                    s2 = muladd(z, e2[k], s2)
                end
                a0[p, c] = s0
                a1[p, c] = s1
                a2[p, c] = s2
            end
        end
    end

    return _reduce_edge_ll_derivs(es, sc_top, sc_bot, pat_weights, cat_weights, np, nc, true)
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
    scratch::Union{Nothing, EdgeNewtonScratch} = nothing,
    ecaches::Union{Nothing, Vector{ReversibleEigenCache}} = nothing
)
    ns, np, nc = size(q_top)
    es = scratch === nothing ? EdgeNewtonScratch(ns, np, nc) : scratch
    t = clamp(t_init, t_min, t_max)

    use_eig = (ns >= 4)
    lams_eig = use_eig ? _build_edge_eigenspace!(es, q_top, f_bot, models, ecaches) : Vector{Float64}[]

    ll, d1, d2 = use_eig ?
        _edge_loglik_and_derivs_eig(es, lams_eig, sc_top, sc_bot, pat_weights, rates, cat_weights, t) :
        edge_loglik_and_derivs(q_top, sc_top, f_bot, sc_bot, pat_weights, models, rates, cat_weights, t; need_derivs=true, scratch=es, ecaches=ecaches)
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
                edge_loglik_and_derivs(q_top, sc_top, f_bot, sc_bot, pat_weights, models, rates, cat_weights, t_cand; need_derivs=true, scratch=es, ecaches=ecaches)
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

# Fast eigenspace NNI swap scorer: builds Z_eig ONCE, tests both t_u and scale-aware t_floor,
# and runs safeguarded Newton only when promising (ll > base_ll - 25 or d1 > 0) — zero wasted P-matrix work!
function _score_nni_swap_eig(
    q_top::Array{Float64, 3},
    sc_top::Matrix{Float64},
    f_bot::Array{Float64, 3},
    sc_bot::Matrix{Float64},
    pat_weights::AbstractVector{<:Real},
    models::Vector{AbstractSubstitutionModel},
    rates::Vector{Float64},
    cat_weights::Vector{Float64},
    t_u::Float64,
    t_floor::Float64,
    base_ll::Float64,
    branch_prior::Union{Nothing, UnivariateDistribution},
    es::EdgeNewtonScratch,
    ecaches::Vector{ReversibleEigenCache};
    optimize_branch::Bool = true,
    t_min::Float64 = 1e-6,
    t_max::Float64 = 10.0,
    max_iters::Int = 4,
    tol::Float64 = 1e-5
)
    lams_eig = _build_edge_eigenspace!(es, q_top, f_bot, models, ecaches)
    t = clamp(t_u, t_min, t_max)
    ll, d1, d2 = _edge_loglik_and_derivs_eig(es, lams_eig, sc_top, sc_bot, pat_weights, rates, cat_weights, t)
    if branch_prior !== nothing
        lp0 = Float64(logpdf(branch_prior, t))
        h = min(1e-5, 0.25 * t)
        lpp = Float64(logpdf(branch_prior, t + h))
        lpm = Float64(logpdf(branch_prior, t - h))
        ll += lp0; d1 += (lpp - lpm) / (2 * h); d2 += (lpp - 2 * lp0 + lpm) / (h * h)
    end
    # Also probe scale-aware t_floor (e.g. 0.5 / nsites) so swaps wanting short or newly-positive branches are never missed
    if optimize_branch && (t > 4.0 * t_floor || t < 0.5 * t_floor)
        tf = clamp(t_floor, t_min, t_max)
        ll_f, d1_f, d2_f = _edge_loglik_and_derivs_eig(es, lams_eig, sc_top, sc_bot, pat_weights, rates, cat_weights, tf)
        if branch_prior !== nothing
            lp0 = Float64(logpdf(branch_prior, tf))
            h = min(1e-5, 0.25 * tf)
            lpp = Float64(logpdf(branch_prior, tf + h))
            lpm = Float64(logpdf(branch_prior, tf - h))
            ll_f += lp0; d1_f += (lpp - lpm) / (2 * h); d2_f += (lpp - 2 * lp0 + lpm) / (h * h)
        end
        if isfinite(ll_f) && ll_f > ll
            t = tf; ll = ll_f; d1 = d1_f; d2 = d2_f
        end
    end
    best_t = t
    best_val = ll
    if !optimize_branch || (best_val <= base_ll - 25.0 && d1 <= 0.0)
        return best_t, best_val
    end
    for _ in 1:max_iters
        abs(d1) < tol && break
        step = if d2 < -1e-10
            -d1 / d2
        else
            sign(d1) * min(0.5 * t + t_floor, 0.25)
        end
        step = clamp(step, -0.8 * t, max(2.0 * t, 0.5))
        t_cand = clamp(t + step, t_min, t_max)
        abs(t_cand - t) < 1e-9 && break
        accepted = false
        for _bt in 1:3
            ll_c, d1_c, d2_c = _edge_loglik_and_derivs_eig(es, lams_eig, sc_top, sc_bot, pat_weights, rates, cat_weights, t_cand)
            if branch_prior !== nothing
                lp0 = Float64(logpdf(branch_prior, t_cand))
                h = min(1e-5, 0.25 * t_cand)
                lpp = Float64(logpdf(branch_prior, t_cand + h))
                lpm = Float64(logpdf(branch_prior, t_cand - h))
                ll_c += lp0; d1_c += (lpp - lpm) / (2 * h); d2_c += (lpp - 2 * lp0 + lpm) / (h * h)
            end
            if isfinite(ll_c) && ll_c > best_val + 1e-9
                best_val = ll_c; best_t = t_cand; t = t_cand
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
    if !cache.partials_valid
        tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; force_full=true)
    end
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
            @simd for idx in eachindex(up_g)
                up_g[idx] *= msg_sib[idx]
            end
            if w > cache.ntips || !isempty(cache.cum_scales[w][cache.active_slot[w]])
                scw = cache.cum_scales[w][cache.active_slot[w]]
                @simd for idx in eachindex(sc_g)
                    sc_g[idx] += scw[idx]
                end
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
        up_g, up_next = up_next, up_g
        sc_g, sc_next = sc_next, sc_g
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
    seq_nd === nothing && return (do_nni ? _nni_sweep_unrooted!(dag, tree_name; include_prior=include_prior) : false)

    # Check if there is only 1 clamped PhyloCTMC node (if multiple partitions, fall back cleanly)
    n_clamped = count(nm -> (dag.nodes[nm] isa StochasticNode && dag.nodes[nm].clamped), dag.order)
    n_clamped == 1 || return (do_nni ? _nni_sweep_unrooted!(dag, tree_name; include_prior=include_prior) : false)

    dist = seq_nd.dist_fn(dag)::PhyloCTMC
    cache = seq_nd.cache::TreeLikelihoodCache
    rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
    if !cache.partials_valid
        tree_loglikelihood!(cache, tr, dist.sub_model, rm, dist.clock; force_full=true)
    end
    models, rates, cat_w = _expand_rate_components(dist.sub_model, rm)
    pat_w = cache.weights
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats

    tnd = dag.nodes[tree_name]::StochasticNode
    tprior = tnd.last_dist
    bprior = (include_prior && tprior isa UniformTreePrior) ? tprior.branch_prior : nothing
    es = EdgeNewtonScratch(ns, np, nc)
    # Precompute ReversibleEigenCache ONCE per sweep (eliminates thousands of LAPACK eigen() calls!)
    ecaches = if dist.sub_model isa MixtureSubstitutionModel
        ReversibleEigenCache[eigen_cache(models[c]) for c in 1:nc]
    else
        ec0 = _get_cached_eigen_cache(cache, dist.sub_model)
        fill(ec0, nc)
    end

    improved_any = false

    # Phase 1: Single-pass O(N) directional Newton branch-length optimization
    if optimize_branches
        populate_all_up_messages!(cache, tr, dist.sub_model, rm, dist.clock)
        q_e = Array{Float64, 3}(undef, ns, np, nc)
        sc_e = Matrix{Float64}(undef, np, nc)
        pre_tr = _preorder_nodes!(cache.pre_buf, cache.stack_buf, tr)
        for u in pre_tr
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
                t_opt, _ = optimize_edge_newton(q_e, sc_e, fv, scv, pat_w, models, rates, cat_w, t_old; branch_prior=bprior, max_iters=4, scratch=es, ecaches=ecaches)
                if abs(t_opt - t_old) > 1e-6 * max(t_old, 1e-3)
                    tr.branch_length[v] = t_opt
                    # Refresh P_bufs[v] and msg_bufs[v] immediately so siblings see updated length!
                    if dist.sub_model isa MixtureSubstitutionModel
                        _compute_branch_P!(cache.P_bufs[v], models, rates, t_opt, nc)
                    else
                        _compute_branch_P_single!(cache.P_bufs[v], cache.W_thr[1], dist.sub_model, rates, t_opt, nc)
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
        if !do_nni
            mark_all_dirty!(tr)
            mark_node_dirty!(dag, tree_name)
            evaluate!(dag; force_full=true)
            return improved_any
        end
    end

    do_nni || return improved_any

    # Phase 2: O(N) batched node-disjoint 4-subtree directional NNI scoring (IQ-TREE style, 1 populate_all_up_messages! per sweep!)
    base_total_ll = populate_all_up_messages!(cache, tr, dist.sub_model, rm, dist.clock)
    base_score = if include_prior
        if improved_any
            tnd.logp = _eval_stochastic_logp(tnd, dag)
            tnd.dirty = false
        end
        seq_nd.logp = base_total_ll
        seq_nd.dirty = false
        logjoint(dag)
    else
        base_total_ll
    end
    m_top = Array{Float64, 3}(undef, ns, np, nc)
    sc_top = Matrix{Float64}(undef, np, nc)
    q_cand = Array{Float64, 3}(undef, ns, np, nc)
    sc_qc = Matrix{Float64}(undef, np, nc)
    f_cand = Array{Float64, 3}(undef, ns, np, nc)
    sc_fc = Matrix{Float64}(undef, np, nc)

    # Collect all improving swaps across the tree in a single O(N) pass
    total_sites = Float64(sum(pat_w))
    t_floor = clamp(0.5 / max(total_sites, 1.0), 1e-6, 0.005)
    nni_cands = Tuple{Float64, Int, Int, Int, Int, Float64}[]
    other_p = Int[]

    for u in (nt + 2):ntot
        p = tr.parent[u]
        p == 0 && continue
        ch_u = tr.children[u]
        length(ch_u) == 2 || continue
        empty!(other_p)
        for x in tr.children[p]
            x != u && push!(other_p, x)
        end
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
        @inbounds for idx in eachindex(q_cand)
            q_cand[idx] = m_top[idx] * m_sib[idx]
        end
        @inbounds for idx in eachindex(sc_qc)
            sc_qc[idx] = sc_top[idx] + sc_sib[idx]
        end
        fu = cache.partials[u][cache.active_slot[u]]
        scu = cache.cum_scales[u][cache.active_slot[u]]
        base_ll, _, _ = edge_loglik_and_derivs(q_cand, sc_qc, fu, scu, pat_w, models, rates, cat_w, t_u; need_derivs=false, scratch=es, ecaches=ecaches)
        if bprior !== nothing
            base_ll += Float64(logpdf(bprior, t_u))
        end

        best_swap = 0
        best_ll = base_ll
        best_t = t_u

        # Swap 1: c1 <-> sib  => u has (sib, c2), p has (u, c1)
        @inbounds for idx in eachindex(f_cand)
            f_cand[idx] = m_sib[idx] * m_c2[idx]
            q_cand[idx] = m_top[idx] * m_c1[idx]
        end
        @inbounds for idx in eachindex(sc_fc)
            sc_fc[idx] = sc_sib[idx] + sc_c2[idx]
            sc_qc[idx] = sc_top[idx] + sc_c1[idx]
        end
        t1, ll1 = if ns >= 4
            _score_nni_swap_eig(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_u, t_floor, base_ll, bprior, es, ecaches; optimize_branch=optimize_nni_branch)
        else
            t_tr = max(t_u, t_floor)
            ll1_0, _, _ = edge_loglik_and_derivs(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_tr; need_derivs=false, scratch=es, ecaches=ecaches)
            bprior !== nothing && (ll1_0 += Float64(logpdf(bprior, t_tr)))
            optimize_nni_branch && ll1_0 > base_ll - 25.0 ?
                optimize_edge_newton(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_tr; branch_prior=bprior, max_iters=4, scratch=es, ecaches=ecaches) :
                (t_tr, ll1_0)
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
        t2, ll2 = if ns >= 4
            _score_nni_swap_eig(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_u, t_floor, base_ll, bprior, es, ecaches; optimize_branch=optimize_nni_branch)
        else
            t_tr = max(t_u, t_floor)
            ll2_0, _, _ = edge_loglik_and_derivs(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_tr; need_derivs=false, scratch=es, ecaches=ecaches)
            bprior !== nothing && (ll2_0 += Float64(logpdf(bprior, t_tr)))
            optimize_nni_branch && ll2_0 > base_ll - 25.0 ?
                optimize_edge_newton(q_cand, sc_qc, f_cand, sc_fc, pat_w, models, rates, cat_w, t_tr; branch_prior=bprior, max_iters=4, scratch=es, ecaches=ecaches) :
                (t_tr, ll2_0)
        end
        if ll2 > best_ll + 1e-6
            best_ll = ll2; best_swap = 2; best_t = t2
        end

        if best_swap > 0
            c_sw = best_swap == 1 ? c1 : c2
            push!(nni_cands, (best_ll - base_ll, u, p, c_sw, sib, best_t))
        end
    end

    if !isempty(nni_cands)
        sort!(nni_cands; by = first, rev = true)
        touched = falses(ntot)
        applied = Tuple{Int, Int, Int, Int, Float64, Float64}[]
        for (_, u, p, c_sw, sib, best_t) in nni_cands
            # Guarantee strict neighborhood disjointness (endpoints u, p and all incident children/parent)
            (touched[u] || touched[p] || touched[c_sw] || touched[sib]) && continue
            pp = tr.parent[p]
            (pp != 0 && touched[pp]) && continue
            ch_u = tr.children[u]
            c_other = ch_u[1] == c_sw ? ch_u[2] : ch_u[1]
            touched[c_other] && continue

            old_t = tr.branch_length[u]
            _replace_child!(tr.children, u, c_sw, sib)
            _replace_child!(tr.children, p, sib, c_sw)
            tr.parent[sib] = u
            tr.parent[c_sw] = p
            tr.branch_length[u] = best_t
            push!(applied, (u, p, c_sw, sib, old_t, best_t))

            touched[u] = true; touched[p] = true; touched[c_sw] = true; touched[sib] = true; touched[c_other] = true
            pp != 0 && (touched[pp] = true)
        end

        if !isempty(applied)
            mark_all_dirty!(tr)
            mark_node_dirty!(dag, tree_name)
            evaluate!(dag; force_full=true)
            new_score = include_prior ? logjoint(dag) : loglikelihood(dag)
            # Safeguard: if multiple simultaneous swaps interacted destructively, keep the top single swap!
            if length(applied) > 1 && (!isfinite(new_score) || new_score < base_score + 1e-7)
                for k in length(applied):-1:2
                    (u, p, c_sw, sib, old_t, _) = applied[k]
                    _replace_child!(tr.children, u, sib, c_sw)
                    _replace_child!(tr.children, p, c_sw, sib)
                    tr.parent[c_sw] = u
                    tr.parent[sib] = p
                    tr.branch_length[u] = old_t
                end
                mark_all_dirty!(tr)
                mark_node_dirty!(dag, tree_name)
                evaluate!(dag; force_full=true)
            end
            improved_any = true
        end
    elseif improved_any
        mark_all_dirty!(tr)
        mark_node_dirty!(dag, tree_name)
        evaluate!(dag; force_full=true)
    end
    return improved_any
end

"""
    resolve_polytomies_ml!(dag::ModelDAG, tree_name::Symbol;
                           include_prior::Bool = false,
                           t_collapse_mult::Float64 = 0.5,
                           max_star_k::Int = 28) -> Bool

Collapse connected components of near-zero internal branches (`t <= t_collapse_mult / nsites`)
into soft multifurcations and greedily re-resolve each star by exact maximum likelihood using
an eigenspace `t = 0+` first-derivative filter (`dℓ/dt > 0`) and safeguarded Newton optimization.
Accepts each resolved multifurcation only if the full tree score strictly improves.
"""
function resolve_polytomies_ml!(
    dag::ModelDAG,
    tree_name::Symbol;
    include_prior::Bool = false,
    t_collapse_mult::Float64 = 0.5,
    max_star_k::Int = 28
)::Bool
    tr = dag[tree_name]
    tr isa UnrootedTree || return false
    nt = ntips(tr); ntot = ntotal_nodes(tr)
    r = root_node(tr)
    nt >= 5 || return false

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
    (n_clamped == 1 && seq_nd !== nothing) || return false

    dist = seq_nd.dist_fn(dag)::PhyloCTMC
    cache = seq_nd.cache::TreeLikelihoodCache
    rm = dist.rate_multiplier == 1.0 ? dist.rate_model : _scale_rate_model(dist.rate_model, dist.rate_multiplier)
    if !cache.partials_valid
        tree_loglikelihood!(cache, tr, dist.sub_model, rm, dist.clock; force_full=true)
    end
    models, rates, cat_w = _expand_rate_components(dist.sub_model, rm)
    pat_w = cache.weights
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats
    ns >= 4 || return false
    total_sites = Float64(sum(pat_w))
    t_collapse = clamp(t_collapse_mult / max(total_sites, 1.0), 1e-6, 2e-3)
    t_floor = clamp(0.5 / max(total_sites, 1.0), 1e-6, 0.005)

    # Check if any near-zero internal edges exist before paying for populate_all_up_messages!
    is_zero_int = falses(ntot)
    has_any_zero = false
    @inbounds for u in (nt + 2):ntot
        p = tr.parent[u]
        if p != 0 && tr.branch_length[u] <= t_collapse
            is_zero_int[u] = true
            has_any_zero = true
        end
    end
    has_any_zero || return false

    visited = falses(ntot)
    components = Vector{Vector{Int}}()
    for u in (nt + 1):ntot
        visited[u] && continue
        has_z = (u > nt + 1 && is_zero_int[u]) || any(c -> c > nt && is_zero_int[c], tr.children[u])
        has_z || continue
        comp = Int[]
        q = Int[u]
        visited[u] = true
        while !isempty(q)
            v = pop!(q)
            push!(comp, v)
            pv = tr.parent[v]
            if v > nt + 1 && is_zero_int[v] && pv > nt && !visited[pv]
                visited[pv] = true; push!(q, pv)
            end
            for c in tr.children[v]
                if c > nt && is_zero_int[c] && !visited[c]
                    visited[c] = true; push!(q, c)
                end
            end
        end
        length(comp) >= 2 && push!(components, comp)
    end
    isempty(components) && return false

    tnd = dag.nodes[tree_name]::StochasticNode
    tprior = tnd.last_dist
    bprior = (include_prior && tprior isa UniformTreePrior) ? tprior.branch_prior : nothing
    es = EdgeNewtonScratch(ns, np, nc)
    ecaches = if dist.sub_model isa MixtureSubstitutionModel
        ReversibleEigenCache[eigen_cache(models[c]) for c in 1:nc]
    else
        ec0 = _get_cached_eigen_cache(cache, dist.sub_model)
        fill(ec0, nc)
    end

    populate_all_up_messages!(cache, tr, dist.sub_model, rm, dist.clock)
    base_score = include_prior ? logjoint(dag) : loglikelihood(dag)

    f_ab = Array{Float64, 3}(undef, ns, np, nc)
    sc_ab = Matrix{Float64}(undef, np, nc)
    q_ab = Array{Float64, 3}(undef, ns, np, nc)
    sc_q = Matrix{Float64}(undef, np, nc)
    P_tmp = Array{Float64, 3}(undef, ns, ns + 1, nc)
    for c in 1:nc, s in 1:ns; P_tmp[s, ns + 1, c] = 1.0; end
    improved_any = false
    up_stale = false
    pi_single = dist.sub_model isa MixtureSubstitutionModel ? nothing : frequencies(dist.sub_model)

    for comp in components
        comp_set = Set(comp)
        top_c = 0
        for v in comp
            pv = tr.parent[v]
            if pv == 0 || !(pv in comp_set)
                top_c = v
                break
            end
        end
        top_c == 0 && continue
        is_root_comp = (top_c == r)

        b_nodes = Int[]
        for v in comp
            for c in tr.children[v]
                !(c in comp_set) && push!(b_nodes, c)
            end
        end
        k_init = length(b_nodes) + (is_root_comp ? 0 : 1)
        (k_init >= 4 && k_init <= max_star_k) || continue
        m = length(b_nodes)
        m >= (is_root_comp ? 4 : 3) || continue

        if up_stale
            populate_all_up_messages!(cache, tr, dist.sub_model, rm, dist.clock)
            up_stale = false
        end

        active_ids = copy(b_nodes)
        active_msgs = [copy(cache.msg_bufs[w]) for w in b_nodes]
        active_scs  = [copy(cache.cum_scales[w][cache.active_slot[w]]) for w in b_nodes]
        up_msg = is_root_comp ? nothing : copy(cache.up_partials[top_c])
        up_sc  = is_root_comp ? nothing : copy(cache.up_scales[top_c])

        free_internals = [v for v in comp if v != top_c]
        target_rem = m - length(free_internals)
        (target_rem >= 2 && m > target_rem) || continue
        merges = Tuple{Int, Int, Int, Float64}[]
        any_positive_gain = false

        while length(active_ids) > target_rem
            cur_m = length(active_ids)
            if is_root_comp
                @inbounds for c in 1:nc
                    pic = pi_single === nothing ? frequencies(models[c]) : pi_single
                    for p in 1:np, s in 1:ns
                        q_ab[s, p, c] = pic[s]
                    end
                end
                fill!(sc_q, 0.0)
            else
                copyto!(q_ab, up_msg); copyto!(sc_q, up_sc)
            end
            for j in 1:cur_m
                mj = active_msgs[j]; sj = active_scs[j]
                @inbounds @simd for idx in eachindex(q_ab); q_ab[idx] *= mj[idx]; end
                @inbounds @simd for idx in eachindex(sc_q); sc_q[idx] += sj[idx]; end
            end
            star_ll = 0.0
            @inbounds for p in 1:np
                sc_max = -Inf
                for c in 1:nc
                    v = sc_q[p, c]; v > sc_max && (sc_max = v)
                end
                tot = 0.0
                for c in 1:nc
                    s = 0.0
                    for i in 1:ns; s += q_ab[i, p, c]; end
                    if s > 0.0
                        tot += cat_w[c] * s * exp(sc_q[p, c] - sc_max)
                    end
                end
                star_ll += tot > 0.0 ? pat_w[p] * (sc_max + log(tot)) : -1e30
            end

            best_gain = 1e-4
            best_pair = (1, 2)
            best_t = 1e-6

            for a in 1:(cur_m - 1), b in (a + 1):cur_m
                ma = active_msgs[a]; sa = active_scs[a]
                mb = active_msgs[b]; sb = active_scs[b]
                @inbounds @simd for idx in eachindex(f_ab); f_ab[idx] = ma[idx] * mb[idx]; end
                @inbounds @simd for idx in eachindex(sc_ab); sc_ab[idx] = sa[idx] + sb[idx]; end

                if is_root_comp
                    @inbounds for c in 1:nc
                        pic = pi_single === nothing ? frequencies(models[c]) : pi_single
                        for p in 1:np, s in 1:ns
                            q_ab[s, p, c] = pic[s]
                        end
                    end
                    fill!(sc_q, 0.0)
                else
                    copyto!(q_ab, up_msg); copyto!(sc_q, up_sc)
                end
                for j in 1:cur_m
                    (j == a || j == b) && continue
                    mj = active_msgs[j]; sj = active_scs[j]
                    @inbounds @simd for idx in eachindex(q_ab); q_ab[idx] *= mj[idx]; end
                    @inbounds @simd for idx in eachindex(sc_q); sc_q[idx] += sj[idx]; end
                end

                lams = _build_edge_eigenspace!(es, q_ab, f_ab, models, ecaches)
                _, d1_0, _ = _edge_loglik_and_derivs_eig(es, lams, sc_q, sc_ab, pat_w, rates, cat_w, 1e-6)
                d1_0 <= 0.0 && continue

                t_opt, ll_opt = _score_nni_swap_eig(
                    q_ab, sc_q, f_ab, sc_ab, pat_w, models, rates, cat_w,
                    t_floor, t_floor, star_ll, bprior, es, ecaches;
                    optimize_branch = true, max_iters = 4
                )
                gain = ll_opt - star_ll
                if gain > best_gain
                    best_gain = gain
                    best_pair = (a, b)
                    best_t = t_opt
                end
            end

            best_gain > 1e-4 || break
            any_positive_gain = true
            a_idx, b_idx = best_pair
            u_new = pop!(free_internals)
            id_a = active_ids[a_idx]; id_b = active_ids[b_idx]
            push!(merges, (u_new, id_a, id_b, best_t))

            ma = active_msgs[a_idx]; sa = active_scs[a_idx]
            mb = active_msgs[b_idx]; sb = active_scs[b_idx]
            @inbounds @simd for idx in eachindex(f_ab); f_ab[idx] = ma[idx] * mb[idx]; end
            @inbounds @simd for idx in eachindex(sc_ab); sc_ab[idx] = sa[idx] + sb[idx]; end
            if dist.sub_model isa MixtureSubstitutionModel
                _compute_branch_P!(P_tmp, models, rates, best_t, nc)
            else
                _compute_branch_P_single!(P_tmp, cache.W_thr[1], dist.sub_model, rates, best_t, nc)
            end
            new_msg = Array{Float64, 3}(undef, ns, np, nc)
            @inbounds for c in 1:nc
                if ns == 4
                    p11=P_tmp[1,1,c]; p12=P_tmp[1,2,c]; p13=P_tmp[1,3,c]; p14=P_tmp[1,4,c]
                    p21=P_tmp[2,1,c]; p22=P_tmp[2,2,c]; p23=P_tmp[2,3,c]; p24=P_tmp[2,4,c]
                    p31=P_tmp[3,1,c]; p32=P_tmp[3,2,c]; p33=P_tmp[3,3,c]; p34=P_tmp[3,4,c]
                    p41=P_tmp[4,1,c]; p42=P_tmp[4,2,c]; p43=P_tmp[4,3,c]; p44=P_tmp[4,4,c]
                    @simd for p in 1:np
                        x1=f_ab[1,p,c]; x2=f_ab[2,p,c]; x3=f_ab[3,p,c]; x4=f_ab[4,p,c]
                        new_msg[1,p,c] = muladd(p11,x1,muladd(p12,x2,muladd(p13,x3,p14*x4)))
                        new_msg[2,p,c] = muladd(p21,x1,muladd(p22,x2,muladd(p23,x3,p24*x4)))
                        new_msg[3,p,c] = muladd(p31,x1,muladd(p32,x2,muladd(p33,x3,p34*x4)))
                        new_msg[4,p,c] = muladd(p41,x1,muladd(p42,x2,muladd(p43,x3,p44*x4)))
                    end
                else
                    mul!(view(new_msg, :, :, c), view(P_tmp, :, 1:ns, c), view(f_ab, :, :, c))
                end
            end
            active_ids[a_idx] = u_new
            active_msgs[a_idx] = new_msg
            active_scs[a_idx] = copy(sc_ab)
            deleteat!(active_ids, b_idx)
            deleteat!(active_msgs, b_idx)
            deleteat!(active_scs, b_idx)
        end

        any_positive_gain || continue

        while length(active_ids) > target_rem
            u_new = pop!(free_internals)
            id_a = active_ids[1]; id_b = active_ids[2]
            push!(merges, (u_new, id_a, id_b, 1e-6))
            active_ids[1] = u_new
            deleteat!(active_ids, 2)
        end

        checkpoint!(dag)
        for (u_new, id_a, id_b, t_b) in merges
            tr.children[u_new] = Int[id_a, id_b]
            tr.parent[id_a] = u_new
            tr.parent[id_b] = u_new
            tr.branch_length[u_new] = t_b
        end
        tr.children[top_c] = copy(active_ids)
        for c in active_ids
            tr.parent[c] = top_c
        end
        mark_all_dirty!(tr)
        mark_node_dirty!(dag, tree_name)
        evaluate!(dag; force_full=true)
        new_sc_tot = include_prior ? logjoint(dag) : loglikelihood(dag)
        if isfinite(new_sc_tot) && new_sc_tot > base_score + 1e-5
            base_score = new_sc_tot
            improved_any = true
            up_stale = true
        else
            rollback!(dag)
        end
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
                @simd for idx in eachindex(up_g); up_g[idx] *= msg_sib[idx]; end
                if w > cache.ntips || !isempty(cache.cum_scales[w][cache.active_slot[w]])
                    scw = cache.cum_scales[w][cache.active_slot[w]]
                    @simd for idx in eachindex(sc_g); sc_g[idx] += scw[idx]; end
                end
            end
            sp_on = cache.subs_buf[ch_on]
            if model_changed || sp_on != cache.last_P_subs[ch_on]
                _fill_P_scratch!(cache.P_bufs[ch_on], sub_model, is_mix, models, rates, sp_on, nc)
                cache.last_P_subs[ch_on] = sp_on
            end
            _propagate_up_step!(up_next, sc_next, up_g, sc_g, cache.P_bufs[ch_on])
            up_g, up_next = up_next, up_g
            sc_g, sc_next = sc_next, sc_g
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
    has_sc_c1 = !isempty(sc_c1); has_sc_c2 = !isempty(sc_c2); has_sc_aunt = !isempty(sc_aunt)
    need_sc = cache.any_scaled || any(!=(0.0), sc_g)
    f_cand = sc.f_cand; q_cand = sc.q_cand; sc_fc = sc.sc_fc; sc_qc = sc.sc_qc

    @inbounds for idx in eachindex(f_cand)
        f_cand[idx] = m_aunt_p[idx] * m_c2_p[idx]
        q_cand[idx] = up_g[idx] * m_c1_g[idx]
    end
    if need_sc
        @inbounds for idx in eachindex(sc_fc)
            sc_fc[idx] = (has_sc_aunt ? sc_aunt[idx] : 0.0) + (has_sc_c2 ? sc_c2[idx] : 0.0)
            sc_qc[idx] = sc_g[idx] + (has_sc_c1 ? sc_c1[idx] : 0.0)
        end
    end
    ll_1 = _edge_loglik_fast!(sc.a0, sc.m0, q_cand, sc_qc, f_cand, sc_fc, P_tmp, pat_w, cat_w, need_sc)

    @inbounds for idx in eachindex(f_cand)
        f_cand[idx] = m_c1_p[idx] * m_aunt_p[idx]
        q_cand[idx] = up_g[idx] * m_c2_g[idx]
    end
    if need_sc
        @inbounds for idx in eachindex(sc_fc)
            sc_fc[idx] = (has_sc_c1 ? sc_c1[idx] : 0.0) + (has_sc_aunt ? sc_aunt[idx] : 0.0)
            sc_qc[idx] = sc_g[idx] + (has_sc_c2 ? sc_c2[idx] : 0.0)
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
    if !cache.partials_valid
        tree_loglikelihood!(cache, tr, dist.sub_model, rm, dist.clock; force_full=true)
    end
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
