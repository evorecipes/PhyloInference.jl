# ==============================================================================
# src/likelihood/gradients.jl
# Linear-time O(N) analytical pruning gradient engine (Ji et al. 2020, MBE).
# Computes exact ∂logL/∂s_v for all branches in a single preorder + postorder
# sweep, with chain-rule pullbacks to:
#   - UnrootedTree branch lengths
#   - TimeTree internal node heights
#   - StrictClock / UncorrelatedRelaxedClock rates
# ==============================================================================

const _EMPTY_INT32 = Int32[]

"""Zero-allocation iterative preorder traversal into `out` using `stack`."""
function _preorder_nodes!(out::Vector{Int}, stack::Vector{Int}, t::AbstractPhyloTree)
    empty!(out)
    empty!(stack)
    push!(stack, root_node(t))
    @inbounds while !isempty(stack)
        u = pop!(stack)
        push!(out, u)
        ch = t.children[u]
        for idx in length(ch):-1:1
            push!(stack, ch[idx])
        end
    end
    return out
end

"""Compute `dP_bufs[v][:, :, c] = Q * P_bufs[v][:, 1:ns, c]` from already-computed `P_bufs`."""
@inline function _fill_dP_from_QP_dna4!(
    dP_v::Array{Float64, 3},
    P_v::Array{Float64, 3},
    Q::Matrix{Float64},
    nc::Int
)
    @inbounds begin
        q11 = Q[1,1]; q21 = Q[2,1]; q31 = Q[3,1]; q41 = Q[4,1]
        q12 = Q[1,2]; q22 = Q[2,2]; q32 = Q[3,2]; q42 = Q[4,2]
        q13 = Q[1,3]; q23 = Q[2,3]; q33 = Q[3,3]; q43 = Q[4,3]
        q14 = Q[1,4]; q24 = Q[2,4]; q34 = Q[3,4]; q44 = Q[4,4]
        for c in 1:nc
            for j in 1:4
                p1 = P_v[1, j, c]; p2 = P_v[2, j, c]; p3 = P_v[3, j, c]; p4 = P_v[4, j, c]
                dP_v[1, j, c] = muladd(q11, p1, muladd(q12, p2, muladd(q13, p3, q14 * p4)))
                dP_v[2, j, c] = muladd(q21, p1, muladd(q22, p2, muladd(q23, p3, q24 * p4)))
                dP_v[3, j, c] = muladd(q31, p1, muladd(q32, p2, muladd(q33, p3, q34 * p4)))
                dP_v[4, j, c] = muladd(q41, p1, muladd(q42, p2, muladd(q43, p3, q44 * p4)))
            end
        end
    end
    return dP_v
end

function _compute_all_dP_from_P!(
    cache::TreeLikelihoodCache,
    pre::Vector{Int},
    r::Int,
    sub_model::M,
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    is_mix::Bool,
    use_threads::Bool
) where {M<:AbstractSubstitutionModel}
    ns = cache.nstates
    nc = cache.ncats
    npre = length(pre)
    if !is_mix
        Q = rate_matrix(sub_model)
        if ns == 4
            @inbounds for idx in 1:npre
                v = pre[idx]
                v == r && continue
                _fill_dP_from_QP_dna4!(cache.dP_bufs[v], cache.P_bufs[v], Q, nc)
            end
        elseif use_threads && npre >= 12
            nw = min(Threads.nthreads(), max(1, npre ÷ 4))
            Threads.@threads :static for tid in 1:nw
                local lo_t = ((tid - 1) * npre) ÷ nw + 1
                local hi_t = (tid * npre) ÷ nw
                @inbounds for idx in lo_t:hi_t
                    local vt = pre[idx]
                    vt == r && continue
                    local P_vt = cache.P_bufs[vt]
                    local dP_vt = cache.dP_bufs[vt]
                    for c in 1:nc
                        mul!(view(dP_vt, :, :, c), Q, view(P_vt, :, 1:ns, c))
                    end
                end
            end
        else
            @inbounds for idx in 1:npre
                v = pre[idx]
                v == r && continue
                P_v = cache.P_bufs[v]
                dP_v = cache.dP_bufs[v]
                for c in 1:nc
                    mul!(view(dP_v, :, :, c), Q, view(P_v, :, 1:ns, c))
                end
            end
        end
    else
        mvec = models::Vector{AbstractSubstitutionModel}
        Qs = Matrix{Float64}[rate_matrix(mvec[c]) for c in 1:nc]
        @inbounds for idx in 1:npre
            v = pre[idx]
            v == r && continue
            P_v = cache.P_bufs[v]
            dP_v = cache.dP_bufs[v]
            for c in 1:nc
                mul!(view(dP_v, :, 1:ns, c), Qs[c], view(P_v, :, 1:ns, c))
            end
        end
    end
    return nothing
end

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
    nt = cache.ntips
    pat_w = cache.weights
    cat_post = cache.cat_post

    @inbounds for u in pre
        ch = tree.children[u]
        nch = length(ch)
        nch == 0 && continue
        up_u = cache.up_partials[u]

        for ci_idx in 1:nch
            v = ch[ci_idx]
            P_v = cache.P_bufs[v]
            dP_v = cache.dP_bufs[v]
            msg_v = cache.msg_bufs[v]
            v_is_int = !isempty(tree.children[v])
            v_is_compact_tip = (!v_is_int) && (v <= nt) && cache.tip_is_compact[v]
            sts_v = v_is_compact_tip ? cache.tip_states[v] : _EMPTY_INT32
            child_p = v_is_compact_tip ? up_u : cache.partials[v][cache.active_slot[v]]
            up_v = v_is_int ? cache.up_partials[v] : up_u

            g_v = 0.0
            for c in 1:nc
                rc = rates[c]
                has_d = (rc != 0.0)
                if !has_d && !v_is_int
                    continue
                end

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
                    if v_is_compact_tip
                        # Fast compact-tip path: v_is_int == false, has_d == true, O(4) column lookup!
                        for p in p_lo:p_hi
                            st = sts_v[p]
                            st == Int32(5) && continue # gap: dP * 1 == 0
                            q1 = up_u[1,p,c] * msg_w[1,p,c]
                            q2 = up_u[2,p,c] * msg_w[2,p,c]
                            q3 = up_u[3,p,c] * msg_w[3,p,c]
                            q4 = up_u[4,p,c] * msg_w[4,p,c]
                            den = muladd(q1, msg_v[1,p,c], muladd(q2, msg_v[2,p,c], muladd(q3, msg_v[3,p,c], q4 * msg_v[4,p,c])))
                            if den > 0.0
                                num = muladd(q1, dP_v[1,st,c], muladd(q2, dP_v[2,st,c], muladd(q3, dP_v[3,st,c], q4 * dP_v[4,st,c])))
                                g_v += pat_w[p] * cat_post[p,c] * rc * (num / den)
                            end
                        end
                    elseif v_is_int && has_d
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
                                c1 = child_p[1,p,c]; c2 = child_p[2,p,c]; c3 = child_p[3,p,c]; c4 = child_p[4,p,c]
                                dm1 = muladd(d11, c1, muladd(d12, c2, muladd(d13, c3, d14 * c4)))
                                dm2 = muladd(d21, c1, muladd(d22, c2, muladd(d23, c3, d24 * c4)))
                                dm3 = muladd(d31, c1, muladd(d32, c2, muladd(d33, c3, d34 * c4)))
                                dm4 = muladd(d41, c1, muladd(d42, c2, muladd(d43, c3, d44 * c4)))
                                num = muladd(q1, dm1, muladd(q2, dm2, muladd(q3, dm3, q4 * dm4)))
                                g_v += pat_w[p] * cat_post[p,c] * rc * (num / den)
                            end
                            up_v[1,p,c] = muladd(p11, q1, muladd(p21, q2, muladd(p31, q3, p41 * q4)))
                            up_v[2,p,c] = muladd(p12, q1, muladd(p22, q2, muladd(p32, q3, p42 * q4)))
                            up_v[3,p,c] = muladd(p13, q1, muladd(p23, q2, muladd(p33, q3, p43 * q4)))
                            up_v[4,p,c] = muladd(p14, q1, muladd(p24, q2, muladd(p34, q3, p44 * q4)))
                        end
                    elseif v_is_int
                        # Invariant category (rc == 0): only propagate up_v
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
                            up_v[1,p,c] = muladd(p11, q1, muladd(p21, q2, muladd(p31, q3, p41 * q4)))
                            up_v[2,p,c] = muladd(p12, q1, muladd(p22, q2, muladd(p32, q3, p42 * q4)))
                            up_v[3,p,c] = muladd(p13, q1, muladd(p23, q2, muladd(p33, q3, p43 * q4)))
                            up_v[4,p,c] = muladd(p14, q1, muladd(p24, q2, muladd(p34, q3, p44 * q4)))
                        end
                    else
                        # Non-compact ambiguous tip
                        for p in p_lo:p_hi
                            q1 = up_u[1,p,c] * msg_w[1,p,c]
                            q2 = up_u[2,p,c] * msg_w[2,p,c]
                            q3 = up_u[3,p,c] * msg_w[3,p,c]
                            q4 = up_u[4,p,c] * msg_w[4,p,c]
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
                                if v_is_compact_tip
                                    st = sts_v[p]
                                    if st != Int32(5)
                                        num = muladd(q1, dP_v[1,st,c], muladd(q2, dP_v[2,st,c], muladd(q3, dP_v[3,st,c], q4 * dP_v[4,st,c])))
                                        g_v += pat_w[p] * cat_post[p,c] * rc * (num / den)
                                    end
                                else
                                    c1 = child_p[1,p,c]; c2 = child_p[2,p,c]; c3 = child_p[3,p,c]; c4 = child_p[4,p,c]
                                    dm1 = muladd(d11, c1, muladd(d12, c2, muladd(d13, c3, d14 * c4)))
                                    dm2 = muladd(d21, c1, muladd(d22, c2, muladd(d23, c3, d24 * c4)))
                                    dm3 = muladd(d31, c1, muladd(d32, c2, muladd(d33, c3, d34 * c4)))
                                    dm4 = muladd(d41, c1, muladd(d42, c2, muladd(d43, c3, d44 * c4)))
                                    num = muladd(q1, dm1, muladd(q2, dm2, muladd(q3, dm3, q4 * dm4)))
                                    g_v += pat_w[p] * cat_post[p,c] * rc * (num / den)
                                end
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

# Phase A for general ns > 4: populate up_partials[v] for all internal nodes v on slice p_lo:p_hi
function _preorder_up_slice_general!(
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    q_loc::Matrix{Float64},
    p_lo::Int, p_hi::Int
)
    ns = cache.nstates
    nc = cache.ncats
    rng_p = p_lo:p_hi
    p_len = p_hi - p_lo + 1
    q_view = view(q_loc, 1:ns, 1:p_len)

    @inbounds for u in pre
        ch = tree.children[u]
        nch = length(ch)
        nch == 0 && continue
        up_u = cache.up_partials[u]

        for ci_idx in 1:nch
            v = ch[ci_idx]
            isempty(tree.children[v]) && continue # tips don't need up_partials!
            P_v = cache.P_bufs[v]
            up_v = cache.up_partials[v]

            for c in 1:nc
                if nch == 2
                    msg_w = cache.msg_bufs[ch[3 - ci_idx]]
                    for k in 1:p_len
                        p = p_lo + k - 1
                        mmax = 0.0
                        for s in 1:ns
                            val = up_u[s, p, c] * msg_w[s, p, c]
                            q_loc[s, k] = val
                            if val > mmax; mmax = val; end
                        end
                        if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                            inv_m = 1.0 / mmax
                            @simd for s in 1:ns
                                q_loc[s, k] *= inv_m
                            end
                        end
                    end
                else
                    for k in 1:p_len
                        p = p_lo + k - 1
                        @simd for s in 1:ns
                            q_loc[s, k] = up_u[s, p, c]
                        end
                    end
                    for wj_idx in 1:nch
                        wj_idx == ci_idx && continue
                        msg_w = cache.msg_bufs[ch[wj_idx]]
                        for k in 1:p_len
                            p = p_lo + k - 1
                            @simd for s in 1:ns
                                q_loc[s, k] *= msg_w[s, p, c]
                            end
                        end
                    end
                    for k in 1:p_len
                        mmax = 0.0
                        for s in 1:ns
                            val = q_loc[s, k]
                            if val > mmax; mmax = val; end
                        end
                        if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                            inv_m = 1.0 / mmax
                            @simd for s in 1:ns
                                q_loc[s, k] *= inv_m
                            end
                        end
                    end
                end
                mul!(view(up_v, :, rng_p, c), transpose(view(P_v, :, 1:ns, c)), q_view)
            end
        end
    end
    return nothing
end

# Phase B for general ns > 4 branch gradient: branch-parallel over disjoint branches!
function _branch_grad_branches_general!(
    grad_subs::AbstractVector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    q_loc::Matrix{Float64},
    dmsg_loc::Matrix{Float64},
    idx_lo::Int, idx_hi::Int
)
    ns = cache.nstates
    np = cache.npatterns
    nc = cache.ncats
    nt = cache.ntips
    r = root_node(tree)
    pat_w = cache.weights
    cat_post = cache.cat_post

    @inbounds for idx in idx_lo:idx_hi
        v = pre[idx]
        v == r && continue
        u = tree.parent[v]
        ch = tree.children[u]
        nch = length(ch)
        up_u = cache.up_partials[u]
        dP_v = cache.dP_bufs[v]
        msg_v = cache.msg_bufs[v]
        v_is_compact_tip = (v <= nt) && cache.tip_is_compact[v]
        sts_v = v_is_compact_tip ? cache.tip_states[v] : _EMPTY_INT32
        child_p = v_is_compact_tip ? up_u : cache.partials[v][cache.active_slot[v]]

        sib = nch == 2 ? (ch[1] == v ? ch[2] : ch[1]) : 0
        g_v = 0.0
        for c in 1:nc
            rc = rates[c]
            rc == 0.0 && continue
            if nch == 2
                msg_w = cache.msg_bufs[sib]
                if v_is_compact_tip
                    # Zero-DGEMM compact-tip path!
                    for p in 1:np
                        st = sts_v[p]
                        st == Int32(ns + 1) && continue
                        den = 0.0
                        num = 0.0
                        @simd for i in 1:ns
                            qi = up_u[i, p, c] * msg_w[i, p, c]
                            den += qi * msg_v[i, p, c]
                            num += qi * dP_v[i, st, c]
                        end
                        if den > 0.0
                            g_v += pat_w[p] * cat_post[p, c] * rc * (num / den)
                        end
                    end
                else
                    mul!(dmsg_loc, view(dP_v, :, :, c), view(child_p, :, :, c))
                    for p in 1:np
                        den = 0.0
                        num = 0.0
                        @simd for i in 1:ns
                            qi = up_u[i, p, c] * msg_w[i, p, c]
                            den += qi * msg_v[i, p, c]
                            num += qi * dmsg_loc[i, p]
                        end
                        if den > 0.0
                            g_v += pat_w[p] * cat_post[p, c] * rc * (num / den)
                        end
                    end
                end
            else
                for p in 1:np
                    @simd for i in 1:ns
                        q_loc[i, p] = up_u[i, p, c]
                    end
                end
                for w in ch
                    w == v && continue
                    msg_w = cache.msg_bufs[w]
                    for p in 1:np
                        @simd for i in 1:ns
                            q_loc[i, p] *= msg_w[i, p, c]
                        end
                    end
                end
                if v_is_compact_tip
                    for p in 1:np
                        st = sts_v[p]
                        st == Int32(ns + 1) && continue
                        den = 0.0
                        num = 0.0
                        @simd for i in 1:ns
                            qi = q_loc[i, p]
                            den += qi * msg_v[i, p, c]
                            num += qi * dP_v[i, st, c]
                        end
                        if den > 0.0
                            g_v += pat_w[p] * cat_post[p, c] * rc * (num / den)
                        end
                    end
                else
                    mul!(dmsg_loc, view(dP_v, :, :, c), view(child_p, :, :, c))
                    for p in 1:np
                        den = 0.0
                        num = 0.0
                        @simd for i in 1:ns
                            qi = q_loc[i, p]
                            den += qi * msg_v[i, p, c]
                            num += qi * dmsg_loc[i, p]
                        end
                        if den > 0.0
                            g_v += pat_w[p] * cat_post[p, c] * rc * (num / den)
                        end
                    end
                end
            end
        end
        grad_subs[v] = g_v
    end
    return nothing
end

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
# Round 5: L2-Tiled Single-Barrier Zero-msg_bufs Fused DNA4 Adjoint Engine
# - Eliminates ALL 57+ MB of msg_bufs DRAM writes and 115+ MB of msg_bufs reads
# - Fuses postorder forward + root + preorder upward/adjoint on L2-resident
#   pattern tiles (BLK = 64) inside ONE Threads.@threads barrier
# - Fuses both children (c1, c2) of binary nodes in one loop (1 up_u load,
#   1 den division for both children, 0-FLOP L1 lookup for compact tips)
# ==============================================================================

const _ADJOINT_TILE_BLK = 64
const _EMPTY_F64 = Float64[]

@inline function _dna4_max_deg(tree::AbstractPhyloTree, pre::Vector{Int})::Int
    md = 0
    @inbounds for u in pre
        d = length(tree.children[u])
        d > md && (md = d)
    end
    return md
end

@inline function _dna4_all_tips_compact(cache::TreeLikelihoodCache)::Bool
    nt = cache.ntips
    tc = cache.tip_is_compact
    @inbounds for i in 1:nt
        tc[i] || return false
    end
    return true
end

@noinline function _rescale_cp4_tile!(
    cp_t::Array{Float64, 4}, sc_t::Array{Float64, 3}, len::Int, cat::Int, iu::Int
)
    @inbounds for k in 1:len
        v1 = cp_t[1,k,cat,iu]; v2 = cp_t[2,k,cat,iu]; v3 = cp_t[3,k,cat,iu]; v4 = cp_t[4,k,cat,iu]
        mx = max(max(v1, v2), max(v3, v4))
        if mx > 0.0 && mx < _SCALE_THRESHOLD
            im = 1.0 / mx
            cp_t[1,k,cat,iu] = v1 * im; cp_t[2,k,cat,iu] = v2 * im
            cp_t[3,k,cat,iu] = v3 * im; cp_t[4,k,cat,iu] = v4 * im
            sc_t[k, cat, iu] += log(mx)
        end
    end
    return nothing
end

@noinline function _rescale_up4_tile_4d!(
    up_t::Array{Float64, 4}, len::Int, cat::Int, iu::Int
)
    @inbounds for k in 1:len
        v1 = up_t[1,k,cat,iu]; v2 = up_t[2,k,cat,iu]; v3 = up_t[3,k,cat,iu]; v4 = up_t[4,k,cat,iu]
        mx = max(max(v1, v2), max(v3, v4))
        if mx > 0.0 && mx < _SCALE_THRESHOLD
            im = 1.0 / mx
            up_t[1,k,cat,iu] = v1 * im; up_t[2,k,cat,iu] = v2 * im
            up_t[3,k,cat,iu] = v3 * im; up_t[4,k,cat,iu] = v4 * im
        end
    end
    return nothing
end

# Thread-private L2-resident DNA4 forward pass + root contraction on tile pb:pe (len = pe - pb + 1).
# Populates cp_t[:, 1:len, :, iu], msg_t[:, 1:len, :, i_child], up_t[:, 1:len, :, ir], wcp_tile[1:len, :].
# When !track_scale, if any node underflows below _SCALE_THRESHOLD, returns (NaN, true) so the
# caller retries this single 64-pattern tile with track_scale=true (0% overhead on normal tiles!).
function _dna4_l2_forward_and_root!(
    cp_t::Array{Float64, 4},
    msg_t::Array{Float64, 4},
    up_t::Array{Float64, 4},
    sc_t::Array{Float64, 3},
    wcp::Matrix{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    dirty_nodes::Vector{Int},
    pb::Int, len::Int,
    is_mix::Bool,
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    pi_single::Union{Nothing, Vector{Float64}},
    weights::Vector{Float64},
    track_scale::Bool,
    do_full::Bool,
    grad_pi_loc::Vector{Float64},
    grad_cw_loc::Vector{Float64}
)::Tuple{Float64, Bool}
    nt = cache.ntips
    nc = cache.ncats
    r = root_node(tree)
    @inbounds for u in dirty_nodes
        ch = tree.children[u]
        nch = length(ch)
        iu = u - nt
        if nch == 2
            c1 = ch[1]; c2 = ch[2]
            t1 = (c1 <= nt); t2 = (c2 <= nt)
            P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]
            if t1 && t2
                sts1 = cache.tip_states[c1]; sts2 = cache.tip_states[c2]
                for cat in 1:nc
                    min_m = 1.0
                    @simd for k in 1:len
                        p = pb + k - 1
                        s1 = sts1[p]; s2 = sts2[p]
                        v1 = P1[1,s1,cat] * P2[1,s2,cat]
                        v2 = P1[2,s1,cat] * P2[2,s2,cat]
                        v3 = P1[3,s1,cat] * P2[3,s2,cat]
                        v4 = P1[4,s1,cat] * P2[4,s2,cat]
                        cp_t[1,k,cat,iu] = v1; cp_t[2,k,cat,iu] = v2
                        cp_t[3,k,cat,iu] = v3; cp_t[4,k,cat,iu] = v4
                        track_scale && (sc_t[k, cat, iu] = 0.0)
                        s = v1 + v2 + v3 + v4
                        min_m = ifelse(s > 0.0, Base.FastMath.min_fast(min_m, s), min_m)
                    end
                    if min_m < _SCALE_THRESHOLD
                        track_scale || return (NaN, true)
                        _rescale_cp4_tile!(cp_t, sc_t, len, cat, iu)
                    end
                end
            elseif t1 || t2
                sts_t, Pt, ci, Pi = t1 ? (cache.tip_states[c1], P1, c2, P2) : (cache.tip_states[c2], P2, c1, P1)
                ii = ci - nt
                for cat in 1:nc
                    r11=Pi[1,1,cat]; r12=Pi[1,2,cat]; r13=Pi[1,3,cat]; r14=Pi[1,4,cat]
                    r21=Pi[2,1,cat]; r22=Pi[2,2,cat]; r23=Pi[2,3,cat]; r24=Pi[2,4,cat]
                    r31=Pi[3,1,cat]; r32=Pi[3,2,cat]; r33=Pi[3,3,cat]; r34=Pi[3,4,cat]
                    r41=Pi[4,1,cat]; r42=Pi[4,2,cat]; r43=Pi[4,3,cat]; r44=Pi[4,4,cat]
                    min_m = 1.0
                    @simd for k in 1:len
                        p = pb + k - 1; s1 = sts_t[p]
                        b1 = cp_t[1,k,cat,ii]; b2 = cp_t[2,k,cat,ii]; b3 = cp_t[3,k,cat,ii]; b4 = cp_t[4,k,cat,ii]
                        m2_1 = muladd(r11,b1,muladd(r12,b2,muladd(r13,b3,r14*b4)))
                        m2_2 = muladd(r21,b1,muladd(r22,b2,muladd(r23,b3,r24*b4)))
                        m2_3 = muladd(r31,b1,muladd(r32,b2,muladd(r33,b3,r34*b4)))
                        m2_4 = muladd(r41,b1,muladd(r42,b2,muladd(r43,b3,r44*b4)))
                        msg_t[1,k,cat,ii] = m2_1; msg_t[2,k,cat,ii] = m2_2
                        msg_t[3,k,cat,ii] = m2_3; msg_t[4,k,cat,ii] = m2_4
                        v1 = Pt[1,s1,cat] * m2_1; v2 = Pt[2,s1,cat] * m2_2
                        v3 = Pt[3,s1,cat] * m2_3; v4 = Pt[4,s1,cat] * m2_4
                        cp_t[1,k,cat,iu] = v1; cp_t[2,k,cat,iu] = v2
                        cp_t[3,k,cat,iu] = v3; cp_t[4,k,cat,iu] = v4
                        track_scale && (sc_t[k, cat, iu] = sc_t[k, cat, ii])
                        s = v1 + v2 + v3 + v4
                        min_m = ifelse(s > 0.0, Base.FastMath.min_fast(min_m, s), min_m)
                    end
                    if min_m < _SCALE_THRESHOLD
                        track_scale || return (NaN, true)
                        _rescale_cp4_tile!(cp_t, sc_t, len, cat, iu)
                    end
                end
            else
                i1 = c1 - nt; i2 = c2 - nt
                for cat in 1:nc
                    p11=P1[1,1,cat]; p12=P1[1,2,cat]; p13=P1[1,3,cat]; p14=P1[1,4,cat]
                    p21=P1[2,1,cat]; p22=P1[2,2,cat]; p23=P1[2,3,cat]; p24=P1[2,4,cat]
                    p31=P1[3,1,cat]; p32=P1[3,2,cat]; p33=P1[3,3,cat]; p34=P1[3,4,cat]
                    p41=P1[4,1,cat]; p42=P1[4,2,cat]; p43=P1[4,3,cat]; p44=P1[4,4,cat]
                    r11=P2[1,1,cat]; r12=P2[1,2,cat]; r13=P2[1,3,cat]; r14=P2[1,4,cat]
                    r21=P2[2,1,cat]; r22=P2[2,2,cat]; r23=P2[2,3,cat]; r24=P2[2,4,cat]
                    r31=P2[3,1,cat]; r32=P2[3,2,cat]; r33=P2[3,3,cat]; r34=P2[3,4,cat]
                    r41=P2[4,1,cat]; r42=P2[4,2,cat]; r43=P2[4,3,cat]; r44=P2[4,4,cat]
                    min_m = 1.0
                    @simd for k in 1:len
                        a1 = cp_t[1,k,cat,i1]; a2 = cp_t[2,k,cat,i1]; a3 = cp_t[3,k,cat,i1]; a4 = cp_t[4,k,cat,i1]
                        b1 = cp_t[1,k,cat,i2]; b2 = cp_t[2,k,cat,i2]; b3 = cp_t[3,k,cat,i2]; b4 = cp_t[4,k,cat,i2]
                        m1_1 = muladd(p11,a1,muladd(p12,a2,muladd(p13,a3,p14*a4)))
                        m1_2 = muladd(p21,a1,muladd(p22,a2,muladd(p23,a3,p24*a4)))
                        m1_3 = muladd(p31,a1,muladd(p32,a2,muladd(p33,a3,p34*a4)))
                        m1_4 = muladd(p41,a1,muladd(p42,a2,muladd(p43,a3,p44*a4)))
                        m2_1 = muladd(r11,b1,muladd(r12,b2,muladd(r13,b3,r14*b4)))
                        m2_2 = muladd(r21,b1,muladd(r22,b2,muladd(r23,b3,r24*b4)))
                        m2_3 = muladd(r31,b1,muladd(r32,b2,muladd(r33,b3,r34*b4)))
                        m2_4 = muladd(r41,b1,muladd(r42,b2,muladd(r43,b3,r44*b4)))
                        msg_t[1,k,cat,i1] = m1_1; msg_t[2,k,cat,i1] = m1_2
                        msg_t[3,k,cat,i1] = m1_3; msg_t[4,k,cat,i1] = m1_4
                        msg_t[1,k,cat,i2] = m2_1; msg_t[2,k,cat,i2] = m2_2
                        msg_t[3,k,cat,i2] = m2_3; msg_t[4,k,cat,i2] = m2_4
                        v1 = m1_1 * m2_1; v2 = m1_2 * m2_2; v3 = m1_3 * m2_3; v4 = m1_4 * m2_4
                        cp_t[1,k,cat,iu] = v1; cp_t[2,k,cat,iu] = v2
                        cp_t[3,k,cat,iu] = v3; cp_t[4,k,cat,iu] = v4
                        track_scale && (sc_t[k, cat, iu] = sc_t[k, cat, i1] + sc_t[k, cat, i2])
                        s = v1 + v2 + v3 + v4
                        min_m = ifelse(s > 0.0, Base.FastMath.min_fast(min_m, s), min_m)
                    end
                    if min_m < _SCALE_THRESHOLD
                        track_scale || return (NaN, true)
                        _rescale_cp4_tile!(cp_t, sc_t, len, cat, iu)
                    end
                end
            end
        elseif nch == 3
            c1 = ch[1]; c2 = ch[2]; c3 = ch[3]
            t1 = (c1 <= nt); t2 = (c2 <= nt); t3 = (c3 <= nt)
            P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]; P3 = cache.P_bufs[c3]
            sts1 = t1 ? cache.tip_states[c1] : _EMPTY_INT32
            sts2 = t2 ? cache.tip_states[c2] : _EMPTY_INT32
            sts3 = t3 ? cache.tip_states[c3] : _EMPTY_INT32
            i1 = c1 - nt; i2 = c2 - nt; i3 = c3 - nt
            for cat in 1:nc
                min_m = 1.0
                for k in 1:len
                    p = pb + k - 1
                    if t1
                        s1 = sts1[p]; m1_1=P1[1,s1,cat]; m1_2=P1[2,s1,cat]; m1_3=P1[3,s1,cat]; m1_4=P1[4,s1,cat]
                    else
                        a1=cp_t[1,k,cat,i1]; a2=cp_t[2,k,cat,i1]; a3=cp_t[3,k,cat,i1]; a4=cp_t[4,k,cat,i1]
                        m1_1=P1[1,1,cat]*a1+P1[1,2,cat]*a2+P1[1,3,cat]*a3+P1[1,4,cat]*a4
                        m1_2=P1[2,1,cat]*a1+P1[2,2,cat]*a2+P1[2,3,cat]*a3+P1[2,4,cat]*a4
                        m1_3=P1[3,1,cat]*a1+P1[3,2,cat]*a2+P1[3,3,cat]*a3+P1[3,4,cat]*a4
                        m1_4=P1[4,1,cat]*a1+P1[4,2,cat]*a2+P1[4,3,cat]*a3+P1[4,4,cat]*a4
                        msg_t[1,k,cat,i1]=m1_1; msg_t[2,k,cat,i1]=m1_2; msg_t[3,k,cat,i1]=m1_3; msg_t[4,k,cat,i1]=m1_4
                    end
                    if t2
                        s2 = sts2[p]; m2_1=P2[1,s2,cat]; m2_2=P2[2,s2,cat]; m2_3=P2[3,s2,cat]; m2_4=P2[4,s2,cat]
                    else
                        b1=cp_t[1,k,cat,i2]; b2=cp_t[2,k,cat,i2]; b3=cp_t[3,k,cat,i2]; b4=cp_t[4,k,cat,i2]
                        m2_1=P2[1,1,cat]*b1+P2[1,2,cat]*b2+P2[1,3,cat]*b3+P2[1,4,cat]*b4
                        m2_2=P2[2,1,cat]*b1+P2[2,2,cat]*b2+P2[2,3,cat]*b3+P2[2,4,cat]*b4
                        m2_3=P2[3,1,cat]*b1+P2[3,2,cat]*b2+P2[3,3,cat]*b3+P2[3,4,cat]*b4
                        m2_4=P2[4,1,cat]*b1+P2[4,2,cat]*b2+P2[4,3,cat]*b3+P2[4,4,cat]*b4
                        msg_t[1,k,cat,i2]=m2_1; msg_t[2,k,cat,i2]=m2_2; msg_t[3,k,cat,i2]=m2_3; msg_t[4,k,cat,i2]=m2_4
                    end
                    if t3
                        s3 = sts3[p]; m3_1=P3[1,s3,cat]; m3_2=P3[2,s3,cat]; m3_3=P3[3,s3,cat]; m3_4=P3[4,s3,cat]
                    else
                        e1=cp_t[1,k,cat,i3]; e2=cp_t[2,k,cat,i3]; e3=cp_t[3,k,cat,i3]; e4=cp_t[4,k,cat,i3]
                        m3_1=P3[1,1,cat]*e1+P3[1,2,cat]*e2+P3[1,3,cat]*e3+P3[1,4,cat]*e4
                        m3_2=P3[2,1,cat]*e1+P3[2,2,cat]*e2+P3[2,3,cat]*e3+P3[2,4,cat]*e4
                        m3_3=P3[3,1,cat]*e1+P3[3,2,cat]*e2+P3[3,3,cat]*e3+P3[3,4,cat]*e4
                        m3_4=P3[4,1,cat]*e1+P3[4,2,cat]*e2+P3[4,3,cat]*e3+P3[4,4,cat]*e4
                        msg_t[1,k,cat,i3]=m3_1; msg_t[2,k,cat,i3]=m3_2; msg_t[3,k,cat,i3]=m3_3; msg_t[4,k,cat,i3]=m3_4
                    end
                    v1 = m1_1 * m2_1 * m3_1; v2 = m1_2 * m2_2 * m3_2
                    v3 = m1_3 * m2_3 * m3_3; v4 = m1_4 * m2_4 * m3_4
                    cp_t[1,k,cat,iu] = v1; cp_t[2,k,cat,iu] = v2
                    cp_t[3,k,cat,iu] = v3; cp_t[4,k,cat,iu] = v4
                    if track_scale
                        sc_t[k, cat, iu] = (t1 ? 0.0 : sc_t[k, cat, i1]) +
                                           (t2 ? 0.0 : sc_t[k, cat, i2]) +
                                           (t3 ? 0.0 : sc_t[k, cat, i3])
                    end
                    s = v1 + v2 + v3 + v4
                    min_m = ifelse(s > 0.0, Base.FastMath.min_fast(min_m, s), min_m)
                end
                if min_m < _SCALE_THRESHOLD
                    track_scale || return (NaN, true)
                    _rescale_cp4_tile!(cp_t, sc_t, len, cat, iu)
                end
            end
        end
    end

    # 2. Root contraction + up_t[:, 1:len, :, ir] init + wcp[1:len, :]
    ir = r - nt
    pat_w = cache.weights
    partial_ll = 0.0
    if !is_mix
        pi_v = pi_single::Vector{Float64}
        pi1 = pi_v[1]; pi2 = pi_v[2]; pi3 = pi_v[3]; pi4 = pi_v[4]
        @inbounds for cat in 1:nc, k in 1:len
            up_t[1,k,cat,ir] = pi1; up_t[2,k,cat,ir] = pi2
            up_t[3,k,cat,ir] = pi3; up_t[4,k,cat,ir] = pi4
        end
        if !track_scale
            gpi1 = 0.0; gpi2 = 0.0; gpi3 = 0.0; gpi4 = 0.0
            @inbounds for k in 1:len
                pw = Float64(pat_w[pb + k - 1])
                tot = 0.0
                for cat in 1:nc
                    sc = muladd(pi1, cp_t[1,k,cat,ir], muladd(pi2, cp_t[2,k,cat,ir], muladd(pi3, cp_t[3,k,cat,ir], pi4 * cp_t[4,k,cat,ir])))
                    ws = weights[cat] * sc
                    wcp[k, cat] = ws
                    tot += ws
                end
                tot > 0.0 || return (-Inf, false)
                partial_ll += pw * log(tot)
                pw_it = pw / tot
                if do_full
                    for cat in 1:nc
                        wc = weights[cat]
                        w_gam = wcp[k, cat] * pw_it
                        wcp[k, cat] = w_gam
                        if wc > 0.0
                            fac = pw_it * wc
                            grad_cw_loc[cat] += w_gam / wc
                            gpi1 = muladd(fac, cp_t[1,k,cat,ir], gpi1)
                            gpi2 = muladd(fac, cp_t[2,k,cat,ir], gpi2)
                            gpi3 = muladd(fac, cp_t[3,k,cat,ir], gpi3)
                            gpi4 = muladd(fac, cp_t[4,k,cat,ir], gpi4)
                        end
                    end
                else
                    for cat in 1:nc
                        wcp[k, cat] *= pw_it
                    end
                end
            end
            if do_full
                @inbounds begin
                    grad_pi_loc[1] += gpi1; grad_pi_loc[2] += gpi2
                    grad_pi_loc[3] += gpi3; grad_pi_loc[4] += gpi4
                end
            end
        else
            gpi1 = 0.0; gpi2 = 0.0; gpi3 = 0.0; gpi4 = 0.0
            @inbounds for k in 1:len
                pw = Float64(pat_w[pb + k - 1])
                m_ll = -Inf
                for cat in 1:nc
                    wc = weights[cat]
                    if wc > 0.0
                        s = muladd(pi1, cp_t[1,k,cat,ir], muladd(pi2, cp_t[2,k,cat,ir], muladd(pi3, cp_t[3,k,cat,ir], pi4 * cp_t[4,k,cat,ir])))
                        lv = s > 0.0 ? (log(wc) + log(s) + sc_t[k, cat, ir]) : -Inf
                    else
                        lv = -Inf
                    end
                    wcp[k, cat] = lv
                    lv > m_ll && (m_ll = lv)
                end
                isfinite(m_ll) || return (-Inf, true)
                z = 0.0
                for cat in 1:nc
                    v = exp(wcp[k, cat] - m_ll)
                    wcp[k, cat] = v
                    z += v
                end
                partial_ll += pw * (m_ll + log(z))
                pw_iz = pw / z
                for cat in 1:nc
                    w_gam = wcp[k, cat] * pw_iz
                    wcp[k, cat] = w_gam
                    if do_full
                        wc = weights[cat]
                        if wc > 0.0
                            grad_cw_loc[cat] += w_gam / wc
                            s = muladd(pi1, cp_t[1,k,cat,ir], muladd(pi2, cp_t[2,k,cat,ir], muladd(pi3, cp_t[3,k,cat,ir], pi4 * cp_t[4,k,cat,ir])))
                            if s > 0.0
                                fac = w_gam / s
                                gpi1 = muladd(fac, cp_t[1,k,cat,ir], gpi1)
                                gpi2 = muladd(fac, cp_t[2,k,cat,ir], gpi2)
                                gpi3 = muladd(fac, cp_t[3,k,cat,ir], gpi3)
                                gpi4 = muladd(fac, cp_t[4,k,cat,ir], gpi4)
                            end
                        end
                    end
                end
            end
            if do_full
                @inbounds begin
                    grad_pi_loc[1] += gpi1; grad_pi_loc[2] += gpi2
                    grad_pi_loc[3] += gpi3; grad_pi_loc[4] += gpi4
                end
            end
        end
    else
        mvec = models::Vector{AbstractSubstitutionModel}
        @inbounds for cat in 1:nc
            pi_c = frequencies(mvec[cat])
            p1 = pi_c[1]; p2 = pi_c[2]; p3 = pi_c[3]; p4 = pi_c[4]
            for k in 1:len
                up_t[1,k,cat,ir] = p1; up_t[2,k,cat,ir] = p2
                up_t[3,k,cat,ir] = p3; up_t[4,k,cat,ir] = p4
            end
        end
        @inbounds for k in 1:len
            pw = Float64(pat_w[pb + k - 1])
            m_ll = -Inf
            for cat in 1:nc
                wc = weights[cat]
                if wc > 0.0
                    pi_c = frequencies(mvec[cat])
                    s = muladd(pi_c[1], cp_t[1,k,cat,ir], muladd(pi_c[2], cp_t[2,k,cat,ir], muladd(pi_c[3], cp_t[3,k,cat,ir], pi_c[4] * cp_t[4,k,cat,ir])))
                    lv = s > 0.0 ? (log(wc) + log(s) + (track_scale ? sc_t[k, cat, ir] : 0.0)) : -Inf
                else
                    lv = -Inf
                end
                wcp[k, cat] = lv
                lv > m_ll && (m_ll = lv)
            end
            isfinite(m_ll) || return (-Inf, track_scale)
            z = 0.0
            for cat in 1:nc
                v = exp(wcp[k, cat] - m_ll)
                wcp[k, cat] = v
                z += v
            end
            partial_ll += pw * (m_ll + log(z))
            pw_iz = pw / z
            for cat in 1:nc
                w_gam = wcp[k, cat] * pw_iz
                wcp[k, cat] = w_gam
                if do_full && weights[cat] > 0.0
                    grad_cw_loc[cat] += w_gam / weights[cat]
                end
            end
        end
    end
    return (partial_ll, track_scale)
end

# Thread-private L2-resident DNA4 preorder branch-gradient pass (ZERO P*cp recomputation!)
function _dna4_l2_preorder_bg!(
    grad_subs_loc::Vector{Float64},
    cp_t::Array{Float64, 4},
    msg_t::Array{Float64, 4},
    up_t::Array{Float64, 4},
    wcp::Matrix{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    pb::Int, len::Int
)
    nc = cache.ncats
    nt = cache.ntips
    @inbounds for u in pre
        ch = tree.children[u]
        nch = length(ch)
        nch == 0 && continue
        iu = u - nt
        if nch == 2
            c1 = ch[1]; c2 = ch[2]
            t1 = (c1 <= nt); t2 = (c2 <= nt)
            P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]
            dP1 = cache.dP_bufs[c1]; dP2 = cache.dP_bufs[c2]
            g1 = 0.0; g2 = 0.0
            if t1 && t2
                sts1 = cache.tip_states[c1]; sts2 = cache.tip_states[c2]
                for cat in 1:nc
                    rc = rates[cat]
                    rc == 0.0 && continue
                    g1c = 0.0; g2c = 0.0
                    for k in 1:len
                        p = pb + k - 1; s1 = sts1[p]; s2 = sts2[p]
                        m1_1=P1[1,s1,cat]; m1_2=P1[2,s1,cat]; m1_3=P1[3,s1,cat]; m1_4=P1[4,s1,cat]
                        m2_1=P2[1,s2,cat]; m2_2=P2[2,s2,cat]; m2_3=P2[3,s2,cat]; m2_4=P2[4,s2,cat]
                        u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                        q1_1=u1*m2_1; q1_2=u2*m2_2; q1_3=u3*m2_3; q1_4=u4*m2_4
                        q2_1=u1*m1_1; q2_2=u2*m1_2; q2_3=u3*m1_3; q2_4=u4*m1_4
                        den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                        fac = ifelse(den > 0.0, (wcp[k, cat] * rc) / den, 0.0)
                        g1c = muladd(fac, muladd(q1_1,dP1[1,s1,cat],muladd(q1_2,dP1[2,s1,cat],muladd(q1_3,dP1[3,s1,cat],q1_4*dP1[4,s1,cat]))), g1c)
                        g2c = muladd(fac, muladd(q2_1,dP2[1,s2,cat],muladd(q2_2,dP2[2,s2,cat],muladd(q2_3,dP2[3,s2,cat],q2_4*dP2[4,s2,cat]))), g2c)
                    end
                    g1 += g1c; g2 += g2c
                end
                grad_subs_loc[c1] += g1; grad_subs_loc[c2] += g2
            elseif t1 || t2
                ct, st_t, Pt, dPt, ci, Pi, dPi = t1 ?
                    (c1, cache.tip_states[c1], P1, dP1, c2, P2, dP2) :
                    (c2, cache.tip_states[c2], P2, dP2, c1, P1, dP1)
                ii = ci - nt
                gt = 0.0; gi = 0.0
                for cat in 1:nc
                    rc = rates[cat]
                    r11=Pi[1,1,cat]; r21=Pi[2,1,cat]; r31=Pi[3,1,cat]; r41=Pi[4,1,cat]
                    r12=Pi[1,2,cat]; r22=Pi[2,2,cat]; r32=Pi[3,2,cat]; r42=Pi[4,2,cat]
                    r13=Pi[1,3,cat]; r23=Pi[2,3,cat]; r33=Pi[3,3,cat]; r43=Pi[4,3,cat]
                    r14=Pi[1,4,cat]; r24=Pi[2,4,cat]; r34=Pi[3,4,cat]; r44=Pi[4,4,cat]
                    min_u = 1.0
                    if rc != 0.0
                        gtc = 0.0
                        k11=0.0;k21=0.0;k31=0.0;k41=0.0;k12=0.0;k22=0.0;k32=0.0;k42=0.0
                        k13=0.0;k23=0.0;k33=0.0;k43=0.0;k14=0.0;k24=0.0;k34=0.0;k44=0.0
                        for k in 1:len
                            p = pb + k - 1; s1 = st_t[p]
                            m1_1=Pt[1,s1,cat]; m1_2=Pt[2,s1,cat]; m1_3=Pt[3,s1,cat]; m1_4=Pt[4,s1,cat]
                            m2_1=msg_t[1,k,cat,ii]; m2_2=msg_t[2,k,cat,ii]; m2_3=msg_t[3,k,cat,ii]; m2_4=msg_t[4,k,cat,ii]
                            u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                            q1_1=u1*m2_1; q1_2=u2*m2_2; q1_3=u3*m2_3; q1_4=u4*m2_4
                            q2_1=u1*m1_1; q2_2=u2*m1_2; q2_3=u3*m1_3; q2_4=u4*m1_4
                            den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                            fac = ifelse(den > 0.0, (wcp[k, cat] * rc) / den, 0.0)
                            gtc = muladd(fac, muladd(q1_1,dPt[1,s1,cat],muladd(q1_2,dPt[2,s1,cat],muladd(q1_3,dPt[3,s1,cat],q1_4*dPt[4,s1,cat]))), gtc)
                            gq1=fac*q2_1; gq2=fac*q2_2; gq3=fac*q2_3; gq4=fac*q2_4
                            b1=cp_t[1,k,cat,ii]; b2=cp_t[2,k,cat,ii]; b3=cp_t[3,k,cat,ii]; b4=cp_t[4,k,cat,ii]
                            k11=muladd(gq1,b1,k11); k21=muladd(gq2,b1,k21); k31=muladd(gq3,b1,k31); k41=muladd(gq4,b1,k41)
                            k12=muladd(gq1,b2,k12); k22=muladd(gq2,b2,k22); k32=muladd(gq3,b2,k32); k42=muladd(gq4,b2,k42)
                            k13=muladd(gq1,b3,k13); k23=muladd(gq2,b3,k23); k33=muladd(gq3,b3,k33); k43=muladd(gq4,b3,k43)
                            k14=muladd(gq1,b4,k14); k24=muladd(gq2,b4,k24); k34=muladd(gq3,b4,k34); k44=muladd(gq4,b4,k44)
                            v1 = muladd(r11,q2_1,muladd(r21,q2_2,muladd(r31,q2_3,r41*q2_4)))
                            v2 = muladd(r12,q2_1,muladd(r22,q2_2,muladd(r32,q2_3,r42*q2_4)))
                            v3 = muladd(r13,q2_1,muladd(r23,q2_2,muladd(r33,q2_3,r43*q2_4)))
                            v4 = muladd(r14,q2_1,muladd(r24,q2_2,muladd(r34,q2_3,r44*q2_4)))
                            up_t[1,k,cat,ii] = v1; up_t[2,k,cat,ii] = v2; up_t[3,k,cat,ii] = v3; up_t[4,k,cat,ii] = v4
                            min_u = Base.FastMath.min_fast(min_u, v1 + v2 + v3 + v4)
                        end
                        gt += gtc
                        gi += k11*dPi[1,1,cat]+k21*dPi[2,1,cat]+k31*dPi[3,1,cat]+k41*dPi[4,1,cat] +
                              k12*dPi[1,2,cat]+k22*dPi[2,2,cat]+k32*dPi[3,2,cat]+k42*dPi[4,2,cat] +
                              k13*dPi[1,3,cat]+k23*dPi[2,3,cat]+k33*dPi[3,3,cat]+k43*dPi[4,3,cat] +
                              k14*dPi[1,4,cat]+k24*dPi[2,4,cat]+k34*dPi[3,4,cat]+k44*dPi[4,4,cat]
                    else
                        for k in 1:len
                            p = pb + k - 1; s1 = st_t[p]
                            q2_1 = up_t[1,k,cat,iu] * Pt[1,s1,cat]; q2_2 = up_t[2,k,cat,iu] * Pt[2,s1,cat]
                            q2_3 = up_t[3,k,cat,iu] * Pt[3,s1,cat]; q2_4 = up_t[4,k,cat,iu] * Pt[4,s1,cat]
                            v1 = muladd(r11,q2_1,muladd(r21,q2_2,muladd(r31,q2_3,r41*q2_4)))
                            v2 = muladd(r12,q2_1,muladd(r22,q2_2,muladd(r32,q2_3,r42*q2_4)))
                            v3 = muladd(r13,q2_1,muladd(r23,q2_2,muladd(r33,q2_3,r43*q2_4)))
                            v4 = muladd(r14,q2_1,muladd(r24,q2_2,muladd(r34,q2_3,r44*q2_4)))
                            up_t[1,k,cat,ii] = v1; up_t[2,k,cat,ii] = v2; up_t[3,k,cat,ii] = v3; up_t[4,k,cat,ii] = v4
                            min_u = Base.FastMath.min_fast(min_u, v1 + v2 + v3 + v4)
                        end
                    end
                    min_u < _SCALE_THRESHOLD && _rescale_up4_tile_4d!(up_t, len, cat, ii)
                end
                grad_subs_loc[ct] += gt; grad_subs_loc[ci] += gi
            else
                i1 = c1 - nt; i2 = c2 - nt
                for cat in 1:nc
                    rc = rates[cat]
                    p11=P1[1,1,cat]; p21=P1[2,1,cat]; p31=P1[3,1,cat]; p41=P1[4,1,cat]
                    p12=P1[1,2,cat]; p22=P1[2,2,cat]; p32=P1[3,2,cat]; p42=P1[4,2,cat]
                    p13=P1[1,3,cat]; p23=P1[2,3,cat]; p33=P1[3,3,cat]; p43=P1[4,3,cat]
                    p14=P1[1,4,cat]; p24=P1[2,4,cat]; p34=P1[3,4,cat]; p44=P1[4,4,cat]
                    r11=P2[1,1,cat]; r21=P2[2,1,cat]; r31=P2[3,1,cat]; r41=P2[4,1,cat]
                    r12=P2[1,2,cat]; r22=P2[2,2,cat]; r32=P2[3,2,cat]; r42=P2[4,2,cat]
                    r13=P2[1,3,cat]; r23=P2[2,3,cat]; r33=P2[3,3,cat]; r43=P2[4,3,cat]
                    r14=P2[1,4,cat]; r24=P2[2,4,cat]; r34=P2[3,4,cat]; r44=P2[4,4,cat]
                    min_u1 = 1.0; min_u2 = 1.0
                    if rc != 0.0
                        h11=0.0;h21=0.0;h31=0.0;h41=0.0;h12=0.0;h22=0.0;h32=0.0;h42=0.0
                        h13=0.0;h23=0.0;h33=0.0;h43=0.0;h14=0.0;h24=0.0;h34=0.0;h44=0.0
                        k11=0.0;k21=0.0;k31=0.0;k41=0.0;k12=0.0;k22=0.0;k32=0.0;k42=0.0
                        k13=0.0;k23=0.0;k33=0.0;k43=0.0;k14=0.0;k24=0.0;k34=0.0;k44=0.0
                        @simd for k in 1:len
                            m1_1=msg_t[1,k,cat,i1]; m1_2=msg_t[2,k,cat,i1]; m1_3=msg_t[3,k,cat,i1]; m1_4=msg_t[4,k,cat,i1]
                            m2_1=msg_t[1,k,cat,i2]; m2_2=msg_t[2,k,cat,i2]; m2_3=msg_t[3,k,cat,i2]; m2_4=msg_t[4,k,cat,i2]
                            u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                            q1_1=u1*m2_1; q1_2=u2*m2_2; q1_3=u3*m2_3; q1_4=u4*m2_4
                            q2_1=u1*m1_1; q2_2=u2*m1_2; q2_3=u3*m1_3; q2_4=u4*m1_4
                            den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                            fac = ifelse(den > 0.0, (wcp[k, cat] * rc) / den, 0.0)
                            fq1=fac*q1_1; fq2=fac*q1_2; fq3=fac*q1_3; fq4=fac*q1_4
                            a1=cp_t[1,k,cat,i1]; a2=cp_t[2,k,cat,i1]; a3=cp_t[3,k,cat,i1]; a4=cp_t[4,k,cat,i1]
                            h11=muladd(fq1,a1,h11); h21=muladd(fq2,a1,h21); h31=muladd(fq3,a1,h31); h41=muladd(fq4,a1,h41)
                            h12=muladd(fq1,a2,h12); h22=muladd(fq2,a2,h22); h32=muladd(fq3,a2,h32); h42=muladd(fq4,a2,h42)
                            h13=muladd(fq1,a3,h13); h23=muladd(fq2,a3,h23); h33=muladd(fq3,a3,h33); h43=muladd(fq4,a3,h43)
                            h14=muladd(fq1,a4,h14); h24=muladd(fq2,a4,h24); h34=muladd(fq3,a4,h34); h44=muladd(fq4,a4,h44)
                            gq1=fac*q2_1; gq2=fac*q2_2; gq3=fac*q2_3; gq4=fac*q2_4
                            b1=cp_t[1,k,cat,i2]; b2=cp_t[2,k,cat,i2]; b3=cp_t[3,k,cat,i2]; b4=cp_t[4,k,cat,i2]
                            k11=muladd(gq1,b1,k11); k21=muladd(gq2,b1,k21); k31=muladd(gq3,b1,k31); k41=muladd(gq4,b1,k41)
                            k12=muladd(gq1,b2,k12); k22=muladd(gq2,b2,k22); k32=muladd(gq3,b2,k32); k42=muladd(gq4,b2,k42)
                            k13=muladd(gq1,b3,k13); k23=muladd(gq2,b3,k23); k33=muladd(gq3,b3,k33); k43=muladd(gq4,b3,k43)
                            k14=muladd(gq1,b4,k14); k24=muladd(gq2,b4,k24); k34=muladd(gq3,b4,k34); k44=muladd(gq4,b4,k44)
                            v1 = muladd(p11,q1_1,muladd(p21,q1_2,muladd(p31,q1_3,p41*q1_4)))
                            v2 = muladd(p12,q1_1,muladd(p22,q1_2,muladd(p32,q1_3,p42*q1_4)))
                            v3 = muladd(p13,q1_1,muladd(p23,q1_2,muladd(p33,q1_3,p43*q1_4)))
                            v4 = muladd(p14,q1_1,muladd(p24,q1_2,muladd(p34,q1_3,p44*q1_4)))
                            up_t[1,k,cat,i1] = v1; up_t[2,k,cat,i1] = v2; up_t[3,k,cat,i1] = v3; up_t[4,k,cat,i1] = v4
                            min_u1 = Base.FastMath.min_fast(min_u1, v1 + v2 + v3 + v4)
                            w1 = muladd(r11,q2_1,muladd(r21,q2_2,muladd(r31,q2_3,r41*q2_4)))
                            w2 = muladd(r12,q2_1,muladd(r22,q2_2,muladd(r32,q2_3,r42*q2_4)))
                            w3 = muladd(r13,q2_1,muladd(r23,q2_2,muladd(r33,q2_3,r43*q2_4)))
                            w4 = muladd(r14,q2_1,muladd(r24,q2_2,muladd(r34,q2_3,r44*q2_4)))
                            up_t[1,k,cat,i2] = w1; up_t[2,k,cat,i2] = w2; up_t[3,k,cat,i2] = w3; up_t[4,k,cat,i2] = w4
                            min_u2 = Base.FastMath.min_fast(min_u2, w1 + w2 + w3 + w4)
                        end
                        g1 += h11*dP1[1,1,cat]+h21*dP1[2,1,cat]+h31*dP1[3,1,cat]+h41*dP1[4,1,cat] +
                              h12*dP1[1,2,cat]+h22*dP1[2,2,cat]+h32*dP1[3,2,cat]+h42*dP1[4,2,cat] +
                              h13*dP1[1,3,cat]+h23*dP1[2,3,cat]+h33*dP1[3,3,cat]+h43*dP1[4,3,cat] +
                              h14*dP1[1,4,cat]+h24*dP1[2,4,cat]+h34*dP1[3,4,cat]+h44*dP1[4,4,cat]
                        g2 += k11*dP2[1,1,cat]+k21*dP2[2,1,cat]+k31*dP2[3,1,cat]+k41*dP2[4,1,cat] +
                              k12*dP2[1,2,cat]+k22*dP2[2,2,cat]+k32*dP2[3,2,cat]+k42*dP2[4,2,cat] +
                              k13*dP2[1,3,cat]+k23*dP2[2,3,cat]+k33*dP2[3,3,cat]+k43*dP2[4,3,cat] +
                              k14*dP2[1,4,cat]+k24*dP2[2,4,cat]+k34*dP2[3,4,cat]+k44*dP2[4,4,cat]
                    else
                        @simd for k in 1:len
                            u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                            q1_1=u1*msg_t[1,k,cat,i2]; q1_2=u2*msg_t[2,k,cat,i2]; q1_3=u3*msg_t[3,k,cat,i2]; q1_4=u4*msg_t[4,k,cat,i2]
                            q2_1=u1*msg_t[1,k,cat,i1]; q2_2=u2*msg_t[2,k,cat,i1]; q2_3=u3*msg_t[3,k,cat,i1]; q2_4=u4*msg_t[4,k,cat,i1]
                            v1 = muladd(p11,q1_1,muladd(p21,q1_2,muladd(p31,q1_3,p41*q1_4)))
                            v2 = muladd(p12,q1_1,muladd(p22,q1_2,muladd(p32,q1_3,p42*q1_4)))
                            v3 = muladd(p13,q1_1,muladd(p23,q1_2,muladd(p33,q1_3,p43*q1_4)))
                            v4 = muladd(p14,q1_1,muladd(p24,q1_2,muladd(p34,q1_3,p44*q1_4)))
                            up_t[1,k,cat,i1] = v1; up_t[2,k,cat,i1] = v2; up_t[3,k,cat,i1] = v3; up_t[4,k,cat,i1] = v4
                            min_u1 = Base.FastMath.min_fast(min_u1, v1 + v2 + v3 + v4)
                            w1 = muladd(r11,q2_1,muladd(r21,q2_2,muladd(r31,q2_3,r41*q2_4)))
                            w2 = muladd(r12,q2_1,muladd(r22,q2_2,muladd(r32,q2_3,r42*q2_4)))
                            w3 = muladd(r13,q2_1,muladd(r23,q2_2,muladd(r33,q2_3,r43*q2_4)))
                            w4 = muladd(r14,q2_1,muladd(r24,q2_2,muladd(r34,q2_3,r44*q2_4)))
                            up_t[1,k,cat,i2] = w1; up_t[2,k,cat,i2] = w2; up_t[3,k,cat,i2] = w3; up_t[4,k,cat,i2] = w4
                            min_u2 = Base.FastMath.min_fast(min_u2, w1 + w2 + w3 + w4)
                        end
                    end
                    min_u1 < _SCALE_THRESHOLD && _rescale_up4_tile_4d!(up_t, len, cat, i1)
                    min_u2 < _SCALE_THRESHOLD && _rescale_up4_tile_4d!(up_t, len, cat, i2)
                end
                grad_subs_loc[c1] += g1; grad_subs_loc[c2] += g2
            end
        elseif nch == 3
            c1 = ch[1]; c2 = ch[2]; c3 = ch[3]
            t1 = (c1 <= nt); t2 = (c2 <= nt); t3 = (c3 <= nt)
            P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]; P3 = cache.P_bufs[c3]
            dP1 = cache.dP_bufs[c1]; dP2 = cache.dP_bufs[c2]; dP3 = cache.dP_bufs[c3]
            sts1 = t1 ? cache.tip_states[c1] : _EMPTY_INT32
            sts2 = t2 ? cache.tip_states[c2] : _EMPTY_INT32
            sts3 = t3 ? cache.tip_states[c3] : _EMPTY_INT32
            i1 = c1 - nt; i2 = c2 - nt; i3 = c3 - nt
            g1 = 0.0; g2 = 0.0; g3 = 0.0
            for cat in 1:nc
                rc = rates[cat]
                has_d = (rc != 0.0)
                min_u1 = 1.0; min_u2 = 1.0; min_u3 = 1.0
                for k in 1:len
                    p = pb + k - 1
                    s1 = t1 ? sts1[p] : Int32(0); s2 = t2 ? sts2[p] : Int32(0); s3 = t3 ? sts3[p] : Int32(0)
                    m1_1, m1_2, m1_3, m1_4 = t1 ? (P1[1,s1,cat], P1[2,s1,cat], P1[3,s1,cat], P1[4,s1,cat]) :
                                                  (msg_t[1,k,cat,i1], msg_t[2,k,cat,i1], msg_t[3,k,cat,i1], msg_t[4,k,cat,i1])
                    m2_1, m2_2, m2_3, m2_4 = t2 ? (P2[1,s2,cat], P2[2,s2,cat], P2[3,s2,cat], P2[4,s2,cat]) :
                                                  (msg_t[1,k,cat,i2], msg_t[2,k,cat,i2], msg_t[3,k,cat,i2], msg_t[4,k,cat,i2])
                    m3_1, m3_2, m3_3, m3_4 = t3 ? (P3[1,s3,cat], P3[2,s3,cat], P3[3,s3,cat], P3[4,s3,cat]) :
                                                  (msg_t[1,k,cat,i3], msg_t[2,k,cat,i3], msg_t[3,k,cat,i3], msg_t[4,k,cat,i3])
                    u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                    q1_1=u1*m2_1*m3_1; q1_2=u2*m2_2*m3_2; q1_3=u3*m2_3*m3_3; q1_4=u4*m2_4*m3_4
                    q2_1=u1*m1_1*m3_1; q2_2=u2*m1_2*m3_2; q2_3=u3*m1_3*m3_3; q2_4=u4*m1_4*m3_4
                    q3_1=u1*m1_1*m2_1; q3_2=u2*m1_2*m2_2; q3_3=u3*m1_3*m2_3; q3_4=u4*m1_4*m2_4
                    if has_d
                        den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                        if den > 0.0
                            fac = (wcp[k, cat] * rc) / den
                            if t1
                                g1 = muladd(fac, muladd(q1_1,dP1[1,s1,cat],muladd(q1_2,dP1[2,s1,cat],muladd(q1_3,dP1[3,s1,cat],q1_4*dP1[4,s1,cat]))), g1)
                            else
                                a1=cp_t[1,k,cat,i1]; a2=cp_t[2,k,cat,i1]; a3=cp_t[3,k,cat,i1]; a4=cp_t[4,k,cat,i1]
                                dm1=dP1[1,1,cat]*a1+dP1[1,2,cat]*a2+dP1[1,3,cat]*a3+dP1[1,4,cat]*a4
                                dm2=dP1[2,1,cat]*a1+dP1[2,2,cat]*a2+dP1[2,3,cat]*a3+dP1[2,4,cat]*a4
                                dm3=dP1[3,1,cat]*a1+dP1[3,2,cat]*a2+dP1[3,3,cat]*a3+dP1[3,4,cat]*a4
                                dm4=dP1[4,1,cat]*a1+dP1[4,2,cat]*a2+dP1[4,3,cat]*a3+dP1[4,4,cat]*a4
                                g1 = muladd(fac, q1_1*dm1+q1_2*dm2+q1_3*dm3+q1_4*dm4, g1)
                            end
                            if t2
                                g2 = muladd(fac, muladd(q2_1,dP2[1,s2,cat],muladd(q2_2,dP2[2,s2,cat],muladd(q2_3,dP2[3,s2,cat],q2_4*dP2[4,s2,cat]))), g2)
                            else
                                b1=cp_t[1,k,cat,i2]; b2=cp_t[2,k,cat,i2]; b3=cp_t[3,k,cat,i2]; b4=cp_t[4,k,cat,i2]
                                dm1=dP2[1,1,cat]*b1+dP2[1,2,cat]*b2+dP2[1,3,cat]*b3+dP2[1,4,cat]*b4
                                dm2=dP2[2,1,cat]*b1+dP2[2,2,cat]*b2+dP2[2,3,cat]*b3+dP2[2,4,cat]*b4
                                dm3=dP2[3,1,cat]*b1+dP2[3,2,cat]*b2+dP2[3,3,cat]*b3+dP2[3,4,cat]*b4
                                dm4=dP2[4,1,cat]*b1+dP2[4,2,cat]*b2+dP2[4,3,cat]*b3+dP2[4,4,cat]*b4
                                g2 = muladd(fac, q2_1*dm1+q2_2*dm2+q2_3*dm3+q2_4*dm4, g2)
                            end
                            if t3
                                g3 = muladd(fac, muladd(q3_1,dP3[1,s3,cat],muladd(q3_2,dP3[2,s3,cat],muladd(q3_3,dP3[3,s3,cat],q3_4*dP3[4,s3,cat]))), g3)
                            else
                                e1=cp_t[1,k,cat,i3]; e2=cp_t[2,k,cat,i3]; e3=cp_t[3,k,cat,i3]; e4=cp_t[4,k,cat,i3]
                                dm1=dP3[1,1,cat]*e1+dP3[1,2,cat]*e2+dP3[1,3,cat]*e3+dP3[1,4,cat]*e4
                                dm2=dP3[2,1,cat]*e1+dP3[2,2,cat]*e2+dP3[2,3,cat]*e3+dP3[2,4,cat]*e4
                                dm3=dP3[3,1,cat]*e1+dP3[3,2,cat]*e2+dP3[3,3,cat]*e3+dP3[3,4,cat]*e4
                                dm4=dP3[4,1,cat]*e1+dP3[4,2,cat]*e2+dP3[4,3,cat]*e3+dP3[4,4,cat]*e4
                                g3 = muladd(fac, q3_1*dm1+q3_2*dm2+q3_3*dm3+q3_4*dm4, g3)
                            end
                        end
                    end
                    if !t1
                        v1=P1[1,1,cat]*q1_1+P1[2,1,cat]*q1_2+P1[3,1,cat]*q1_3+P1[4,1,cat]*q1_4
                        v2=P1[1,2,cat]*q1_1+P1[2,2,cat]*q1_2+P1[3,2,cat]*q1_3+P1[4,2,cat]*q1_4
                        v3=P1[1,3,cat]*q1_1+P1[2,3,cat]*q1_2+P1[3,3,cat]*q1_3+P1[4,3,cat]*q1_4
                        v4=P1[1,4,cat]*q1_1+P1[2,4,cat]*q1_2+P1[3,4,cat]*q1_3+P1[4,4,cat]*q1_4
                        up_t[1,k,cat,i1]=v1; up_t[2,k,cat,i1]=v2; up_t[3,k,cat,i1]=v3; up_t[4,k,cat,i1]=v4
                        min_u1 = Base.FastMath.min_fast(min_u1, v1 + v2 + v3 + v4)
                    end
                    if !t2
                        v1=P2[1,1,cat]*q2_1+P2[2,1,cat]*q2_2+P2[3,1,cat]*q2_3+P2[4,1,cat]*q2_4
                        v2=P2[1,2,cat]*q2_1+P2[2,2,cat]*q2_2+P2[3,2,cat]*q2_3+P2[4,2,cat]*q2_4
                        v3=P2[1,3,cat]*q2_1+P2[2,3,cat]*q2_2+P2[3,3,cat]*q2_3+P2[4,3,cat]*q2_4
                        v4=P2[1,4,cat]*q2_1+P2[2,4,cat]*q2_2+P2[3,4,cat]*q2_3+P2[4,4,cat]*q2_4
                        up_t[1,k,cat,i2]=v1; up_t[2,k,cat,i2]=v2; up_t[3,k,cat,i2]=v3; up_t[4,k,cat,i2]=v4
                        min_u2 = Base.FastMath.min_fast(min_u2, v1 + v2 + v3 + v4)
                    end
                    if !t3
                        v1=P3[1,1,cat]*q3_1+P3[2,1,cat]*q3_2+P3[3,1,cat]*q3_3+P3[4,1,cat]*q3_4
                        v2=P3[1,2,cat]*q3_1+P3[2,2,cat]*q3_2+P3[3,2,cat]*q3_3+P3[4,2,cat]*q3_4
                        v3=P3[1,3,cat]*q3_1+P3[2,3,cat]*q3_2+P3[3,3,cat]*q3_3+P3[4,3,cat]*q3_4
                        v4=P3[1,4,cat]*q3_1+P3[2,4,cat]*q3_2+P3[3,4,cat]*q3_3+P3[4,4,cat]*q3_4
                        up_t[1,k,cat,i3]=v1; up_t[2,k,cat,i3]=v2; up_t[3,k,cat,i3]=v3; up_t[4,k,cat,i3]=v4
                        min_u3 = Base.FastMath.min_fast(min_u3, v1 + v2 + v3 + v4)
                    end
                end
                (!t1 && min_u1 < _SCALE_THRESHOLD) && _rescale_up4_tile_4d!(up_t, len, cat, i1)
                (!t2 && min_u2 < _SCALE_THRESHOLD) && _rescale_up4_tile_4d!(up_t, len, cat, i2)
                (!t3 && min_u3 < _SCALE_THRESHOLD) && _rescale_up4_tile_4d!(up_t, len, cat, i3)
            end
            grad_subs_loc[c1] += g1; grad_subs_loc[c2] += g2; grad_subs_loc[c3] += g3
        end
    end
    return nothing
end

# Thread-private L2-resident DNA4 preorder full-adjoint pass (ZERO P*cp recomputation, branchless 4x5 H_acc!)
function _dna4_l2_preorder_adj!(
    H_t::Array{Float64, 4},
    cp_t::Array{Float64, 4},
    msg_t::Array{Float64, 4},
    up_t::Array{Float64, 4},
    wcp::Matrix{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    pb::Int, len::Int
)
    nc = cache.ncats
    nt = cache.ntips
    @inbounds for u in pre
        ch = tree.children[u]
        nch = length(ch)
        nch == 0 && continue
        iu = u - nt
        if nch == 2
            c1 = ch[1]; c2 = ch[2]
            t1 = (c1 <= nt); t2 = (c2 <= nt)
            P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]
            if t1 && t2
                sts1 = cache.tip_states[c1]; sts2 = cache.tip_states[c2]
                for cat in 1:nc
                    for k in 1:len
                        p = pb + k - 1; s1 = sts1[p]; s2 = sts2[p]
                        m1_1=P1[1,s1,cat]; m1_2=P1[2,s1,cat]; m1_3=P1[3,s1,cat]; m1_4=P1[4,s1,cat]
                        m2_1=P2[1,s2,cat]; m2_2=P2[2,s2,cat]; m2_3=P2[3,s2,cat]; m2_4=P2[4,s2,cat]
                        u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                        q1_1=u1*m2_1; q1_2=u2*m2_2; q1_3=u3*m2_3; q1_4=u4*m2_4
                        q2_1=u1*m1_1; q2_2=u2*m1_2; q2_3=u3*m1_3; q2_4=u4*m1_4
                        den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                        fac = ifelse(den > 0.0, wcp[k, cat] / den, 0.0)
                        H_t[1,s1,cat,c1]=muladd(fac,q1_1,H_t[1,s1,cat,c1]); H_t[2,s1,cat,c1]=muladd(fac,q1_2,H_t[2,s1,cat,c1])
                        H_t[3,s1,cat,c1]=muladd(fac,q1_3,H_t[3,s1,cat,c1]); H_t[4,s1,cat,c1]=muladd(fac,q1_4,H_t[4,s1,cat,c1])
                        H_t[1,s2,cat,c2]=muladd(fac,q2_1,H_t[1,s2,cat,c2]); H_t[2,s2,cat,c2]=muladd(fac,q2_2,H_t[2,s2,cat,c2])
                        H_t[3,s2,cat,c2]=muladd(fac,q2_3,H_t[3,s2,cat,c2]); H_t[4,s2,cat,c2]=muladd(fac,q2_4,H_t[4,s2,cat,c2])
                    end
                end
            elseif t1 || t2
                ct, st_t, Pt, ci, Pi = t1 ? (c1, cache.tip_states[c1], P1, c2, P2) : (c2, cache.tip_states[c2], P2, c1, P1)
                ii = ci - nt
                for cat in 1:nc
                    r11=Pi[1,1,cat]; r21=Pi[2,1,cat]; r31=Pi[3,1,cat]; r41=Pi[4,1,cat]
                    r12=Pi[1,2,cat]; r22=Pi[2,2,cat]; r32=Pi[3,2,cat]; r42=Pi[4,2,cat]
                    r13=Pi[1,3,cat]; r23=Pi[2,3,cat]; r33=Pi[3,3,cat]; r43=Pi[4,3,cat]
                    r14=Pi[1,4,cat]; r24=Pi[2,4,cat]; r34=Pi[3,4,cat]; r44=Pi[4,4,cat]
                    k11=0.0;k21=0.0;k31=0.0;k41=0.0;k12=0.0;k22=0.0;k32=0.0;k42=0.0
                    k13=0.0;k23=0.0;k33=0.0;k43=0.0;k14=0.0;k24=0.0;k34=0.0;k44=0.0
                    min_u = 1.0
                    for k in 1:len
                        p = pb + k - 1; s1 = st_t[p]
                        m1_1=Pt[1,s1,cat]; m1_2=Pt[2,s1,cat]; m1_3=Pt[3,s1,cat]; m1_4=Pt[4,s1,cat]
                        m2_1=msg_t[1,k,cat,ii]; m2_2=msg_t[2,k,cat,ii]; m2_3=msg_t[3,k,cat,ii]; m2_4=msg_t[4,k,cat,ii]
                        u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                        q1_1=u1*m2_1; q1_2=u2*m2_2; q1_3=u3*m2_3; q1_4=u4*m2_4
                        q2_1=u1*m1_1; q2_2=u2*m1_2; q2_3=u3*m1_3; q2_4=u4*m1_4
                        den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                        fac = ifelse(den > 0.0, wcp[k, cat] / den, 0.0)
                        H_t[1,s1,cat,ct]=muladd(fac,q1_1,H_t[1,s1,cat,ct]); H_t[2,s1,cat,ct]=muladd(fac,q1_2,H_t[2,s1,cat,ct])
                        H_t[3,s1,cat,ct]=muladd(fac,q1_3,H_t[3,s1,cat,ct]); H_t[4,s1,cat,ct]=muladd(fac,q1_4,H_t[4,s1,cat,ct])
                        gq1=fac*q2_1; gq2=fac*q2_2; gq3=fac*q2_3; gq4=fac*q2_4
                        b1=cp_t[1,k,cat,ii]; b2=cp_t[2,k,cat,ii]; b3=cp_t[3,k,cat,ii]; b4=cp_t[4,k,cat,ii]
                        k11=muladd(gq1,b1,k11); k21=muladd(gq2,b1,k21); k31=muladd(gq3,b1,k31); k41=muladd(gq4,b1,k41)
                        k12=muladd(gq1,b2,k12); k22=muladd(gq2,b2,k22); k32=muladd(gq3,b2,k32); k42=muladd(gq4,b2,k42)
                        k13=muladd(gq1,b3,k13); k23=muladd(gq2,b3,k23); k33=muladd(gq3,b3,k33); k43=muladd(gq4,b3,k43)
                        k14=muladd(gq1,b4,k14); k24=muladd(gq2,b4,k24); k34=muladd(gq3,b4,k34); k44=muladd(gq4,b4,k44)
                        v1 = muladd(r11,q2_1,muladd(r21,q2_2,muladd(r31,q2_3,r41*q2_4)))
                        v2 = muladd(r12,q2_1,muladd(r22,q2_2,muladd(r32,q2_3,r42*q2_4)))
                        v3 = muladd(r13,q2_1,muladd(r23,q2_2,muladd(r33,q2_3,r43*q2_4)))
                        v4 = muladd(r14,q2_1,muladd(r24,q2_2,muladd(r34,q2_3,r44*q2_4)))
                        up_t[1,k,cat,ii] = v1; up_t[2,k,cat,ii] = v2; up_t[3,k,cat,ii] = v3; up_t[4,k,cat,ii] = v4
                        min_u = Base.FastMath.min_fast(min_u, v1 + v2 + v3 + v4)
                    end
                    min_u < _SCALE_THRESHOLD && _rescale_up4_tile_4d!(up_t, len, cat, ii)
                    H_t[1,1,cat,ci]+=k11; H_t[2,1,cat,ci]+=k21; H_t[3,1,cat,ci]+=k31; H_t[4,1,cat,ci]+=k41
                    H_t[1,2,cat,ci]+=k12; H_t[2,2,cat,ci]+=k22; H_t[3,2,cat,ci]+=k32; H_t[4,2,cat,ci]+=k42
                    H_t[1,3,cat,ci]+=k13; H_t[2,3,cat,ci]+=k23; H_t[3,3,cat,ci]+=k33; H_t[4,3,cat,ci]+=k43
                    H_t[1,4,cat,ci]+=k14; H_t[2,4,cat,ci]+=k24; H_t[3,4,cat,ci]+=k34; H_t[4,4,cat,ci]+=k44
                end
            else
                i1 = c1 - nt; i2 = c2 - nt
                for cat in 1:nc
                    p11=P1[1,1,cat]; p21=P1[2,1,cat]; p31=P1[3,1,cat]; p41=P1[4,1,cat]
                    p12=P1[1,2,cat]; p22=P1[2,2,cat]; p32=P1[3,2,cat]; p42=P1[4,2,cat]
                    p13=P1[1,3,cat]; p23=P1[2,3,cat]; p33=P1[3,3,cat]; p43=P1[4,3,cat]
                    p14=P1[1,4,cat]; p24=P1[2,4,cat]; p34=P1[3,4,cat]; p44=P1[4,4,cat]
                    r11=P2[1,1,cat]; r21=P2[2,1,cat]; r31=P2[3,1,cat]; r41=P2[4,1,cat]
                    r12=P2[1,2,cat]; r22=P2[2,2,cat]; r32=P2[3,2,cat]; r42=P2[4,2,cat]
                    r13=P2[1,3,cat]; r23=P2[2,3,cat]; r33=P2[3,3,cat]; r43=P2[4,3,cat]
                    r14=P2[1,4,cat]; r24=P2[2,4,cat]; r34=P2[3,4,cat]; r44=P2[4,4,cat]
                    h11=0.0;h21=0.0;h31=0.0;h41=0.0;h12=0.0;h22=0.0;h32=0.0;h42=0.0
                    h13=0.0;h23=0.0;h33=0.0;h43=0.0;h14=0.0;h24=0.0;h34=0.0;h44=0.0
                    k11=0.0;k21=0.0;k31=0.0;k41=0.0;k12=0.0;k22=0.0;k32=0.0;k42=0.0
                    k13=0.0;k23=0.0;k33=0.0;k43=0.0;k14=0.0;k24=0.0;k34=0.0;k44=0.0
                    min_u1 = 1.0; min_u2 = 1.0
                    @simd for k in 1:len
                        m1_1=msg_t[1,k,cat,i1]; m1_2=msg_t[2,k,cat,i1]; m1_3=msg_t[3,k,cat,i1]; m1_4=msg_t[4,k,cat,i1]
                        m2_1=msg_t[1,k,cat,i2]; m2_2=msg_t[2,k,cat,i2]; m2_3=msg_t[3,k,cat,i2]; m2_4=msg_t[4,k,cat,i2]
                        u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                        q1_1=u1*m2_1; q1_2=u2*m2_2; q1_3=u3*m2_3; q1_4=u4*m2_4
                        q2_1=u1*m1_1; q2_2=u2*m1_2; q2_3=u3*m1_3; q2_4=u4*m1_4
                        den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                        fac = ifelse(den > 0.0, wcp[k, cat] / den, 0.0)
                        fq1=fac*q1_1; fq2=fac*q1_2; fq3=fac*q1_3; fq4=fac*q1_4
                        a1=cp_t[1,k,cat,i1]; a2=cp_t[2,k,cat,i1]; a3=cp_t[3,k,cat,i1]; a4=cp_t[4,k,cat,i1]
                        h11=muladd(fq1,a1,h11); h21=muladd(fq2,a1,h21); h31=muladd(fq3,a1,h31); h41=muladd(fq4,a1,h41)
                        h12=muladd(fq1,a2,h12); h22=muladd(fq2,a2,h22); h32=muladd(fq3,a2,h32); h42=muladd(fq4,a2,h42)
                        h13=muladd(fq1,a3,h13); h23=muladd(fq2,a3,h23); h33=muladd(fq3,a3,h33); h43=muladd(fq4,a3,h43)
                        h14=muladd(fq1,a4,h14); h24=muladd(fq2,a4,h24); h34=muladd(fq3,a4,h34); h44=muladd(fq4,a4,h44)
                        gq1=fac*q2_1; gq2=fac*q2_2; gq3=fac*q2_3; gq4=fac*q2_4
                        b1=cp_t[1,k,cat,i2]; b2=cp_t[2,k,cat,i2]; b3=cp_t[3,k,cat,i2]; b4=cp_t[4,k,cat,i2]
                        k11=muladd(gq1,b1,k11); k21=muladd(gq2,b1,k21); k31=muladd(gq3,b1,k31); k41=muladd(gq4,b1,k41)
                        k12=muladd(gq1,b2,k12); k22=muladd(gq2,b2,k22); k32=muladd(gq3,b2,k32); k42=muladd(gq4,b2,k42)
                        k13=muladd(gq1,b3,k13); k23=muladd(gq2,b3,k23); k33=muladd(gq3,b3,k33); k43=muladd(gq4,b3,k43)
                        k14=muladd(gq1,b4,k14); k24=muladd(gq2,b4,k24); k34=muladd(gq3,b4,k34); k44=muladd(gq4,b4,k44)
                        v1 = muladd(p11,q1_1,muladd(p21,q1_2,muladd(p31,q1_3,p41*q1_4)))
                        v2 = muladd(p12,q1_1,muladd(p22,q1_2,muladd(p32,q1_3,p42*q1_4)))
                        v3 = muladd(p13,q1_1,muladd(p23,q1_2,muladd(p33,q1_3,p43*q1_4)))
                        v4 = muladd(p14,q1_1,muladd(p24,q1_2,muladd(p34,q1_3,p44*q1_4)))
                        up_t[1,k,cat,i1] = v1; up_t[2,k,cat,i1] = v2; up_t[3,k,cat,i1] = v3; up_t[4,k,cat,i1] = v4
                        min_u1 = Base.FastMath.min_fast(min_u1, v1 + v2 + v3 + v4)
                        w1 = muladd(r11,q2_1,muladd(r21,q2_2,muladd(r31,q2_3,r41*q2_4)))
                        w2 = muladd(r12,q2_1,muladd(r22,q2_2,muladd(r32,q2_3,r42*q2_4)))
                        w3 = muladd(r13,q2_1,muladd(r23,q2_2,muladd(r33,q2_3,r43*q2_4)))
                        w4 = muladd(r14,q2_1,muladd(r24,q2_2,muladd(r34,q2_3,r44*q2_4)))
                        up_t[1,k,cat,i2] = w1; up_t[2,k,cat,i2] = w2; up_t[3,k,cat,i2] = w3; up_t[4,k,cat,i2] = w4
                        min_u2 = Base.FastMath.min_fast(min_u2, w1 + w2 + w3 + w4)
                    end
                    min_u1 < _SCALE_THRESHOLD && _rescale_up4_tile_4d!(up_t, len, cat, i1)
                    min_u2 < _SCALE_THRESHOLD && _rescale_up4_tile_4d!(up_t, len, cat, i2)
                    H_t[1,1,cat,c1]+=h11; H_t[2,1,cat,c1]+=h21; H_t[3,1,cat,c1]+=h31; H_t[4,1,cat,c1]+=h41
                    H_t[1,2,cat,c1]+=h12; H_t[2,2,cat,c1]+=h22; H_t[3,2,cat,c1]+=h32; H_t[4,2,cat,c1]+=h42
                    H_t[1,3,cat,c1]+=h13; H_t[2,3,cat,c1]+=h23; H_t[3,3,cat,c1]+=h33; H_t[4,3,cat,c1]+=h43
                    H_t[1,4,cat,c1]+=h14; H_t[2,4,cat,c1]+=h24; H_t[3,4,cat,c1]+=h34; H_t[4,4,cat,c1]+=h44
                    H_t[1,1,cat,c2]+=k11; H_t[2,1,cat,c2]+=k21; H_t[3,1,cat,c2]+=k31; H_t[4,1,cat,c2]+=k41
                    H_t[1,2,cat,c2]+=k12; H_t[2,2,cat,c2]+=k22; H_t[3,2,cat,c2]+=k32; H_t[4,2,cat,c2]+=k42
                    H_t[1,3,cat,c2]+=k13; H_t[2,3,cat,c2]+=k23; H_t[3,3,cat,c2]+=k33; H_t[4,3,cat,c2]+=k43
                    H_t[1,4,cat,c2]+=k14; H_t[2,4,cat,c2]+=k24; H_t[3,4,cat,c2]+=k34; H_t[4,4,cat,c2]+=k44
                end
            end
        elseif nch == 3
            c1 = ch[1]; c2 = ch[2]; c3 = ch[3]
            t1 = (c1 <= nt); t2 = (c2 <= nt); t3 = (c3 <= nt)
            P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]; P3 = cache.P_bufs[c3]
            sts1 = t1 ? cache.tip_states[c1] : _EMPTY_INT32
            sts2 = t2 ? cache.tip_states[c2] : _EMPTY_INT32
            sts3 = t3 ? cache.tip_states[c3] : _EMPTY_INT32
            i1 = c1 - nt; i2 = c2 - nt; i3 = c3 - nt
            for cat in 1:nc
                min_u1 = 1.0; min_u2 = 1.0; min_u3 = 1.0
                for k in 1:len
                    p = pb + k - 1
                    s1 = t1 ? sts1[p] : Int32(0); s2 = t2 ? sts2[p] : Int32(0); s3 = t3 ? sts3[p] : Int32(0)
                    m1_1, m1_2, m1_3, m1_4 = t1 ? (P1[1,s1,cat], P1[2,s1,cat], P1[3,s1,cat], P1[4,s1,cat]) :
                                                  (msg_t[1,k,cat,i1], msg_t[2,k,cat,i1], msg_t[3,k,cat,i1], msg_t[4,k,cat,i1])
                    m2_1, m2_2, m2_3, m2_4 = t2 ? (P2[1,s2,cat], P2[2,s2,cat], P2[3,s2,cat], P2[4,s2,cat]) :
                                                  (msg_t[1,k,cat,i2], msg_t[2,k,cat,i2], msg_t[3,k,cat,i2], msg_t[4,k,cat,i2])
                    m3_1, m3_2, m3_3, m3_4 = t3 ? (P3[1,s3,cat], P3[2,s3,cat], P3[3,s3,cat], P3[4,s3,cat]) :
                                                  (msg_t[1,k,cat,i3], msg_t[2,k,cat,i3], msg_t[3,k,cat,i3], msg_t[4,k,cat,i3])
                    u1=up_t[1,k,cat,iu]; u2=up_t[2,k,cat,iu]; u3=up_t[3,k,cat,iu]; u4=up_t[4,k,cat,iu]
                    q1_1=u1*m2_1*m3_1; q1_2=u2*m2_2*m3_2; q1_3=u3*m2_3*m3_3; q1_4=u4*m2_4*m3_4
                    q2_1=u1*m1_1*m3_1; q2_2=u2*m1_2*m3_2; q2_3=u3*m1_3*m3_3; q2_4=u4*m1_4*m3_4
                    q3_1=u1*m1_1*m2_1; q3_2=u2*m1_2*m2_2; q3_3=u3*m1_3*m2_3; q3_4=u4*m1_4*m2_4
                    den = muladd(q1_1,m1_1,muladd(q1_2,m1_2,muladd(q1_3,m1_3,q1_4*m1_4)))
                    if den > 0.0
                        fac = wcp[k, cat] / den
                        fq1=fac*q1_1; fq2=fac*q1_2; fq3=fac*q1_3; fq4=fac*q1_4
                        if t1
                            H_t[1,s1,cat,c1]+=fq1; H_t[2,s1,cat,c1]+=fq2; H_t[3,s1,cat,c1]+=fq3; H_t[4,s1,cat,c1]+=fq4
                        else
                            a1=cp_t[1,k,cat,i1]; a2=cp_t[2,k,cat,i1]; a3=cp_t[3,k,cat,i1]; a4=cp_t[4,k,cat,i1]
                            H_t[1,1,cat,c1]+=fq1*a1; H_t[2,1,cat,c1]+=fq2*a1; H_t[3,1,cat,c1]+=fq3*a1; H_t[4,1,cat,c1]+=fq4*a1
                            H_t[1,2,cat,c1]+=fq1*a2; H_t[2,2,cat,c1]+=fq2*a2; H_t[3,2,cat,c1]+=fq3*a2; H_t[4,2,cat,c1]+=fq4*a2
                            H_t[1,3,cat,c1]+=fq1*a3; H_t[2,3,cat,c1]+=fq2*a3; H_t[3,3,cat,c1]+=fq3*a3; H_t[4,3,cat,c1]+=fq4*a3
                            H_t[1,4,cat,c1]+=fq1*a4; H_t[2,4,cat,c1]+=fq2*a4; H_t[3,4,cat,c1]+=fq3*a4; H_t[4,4,cat,c1]+=fq4*a4
                        end
                        gq1=fac*q2_1; gq2=fac*q2_2; gq3=fac*q2_3; gq4=fac*q2_4
                        if t2
                            H_t[1,s2,cat,c2]+=gq1; H_t[2,s2,cat,c2]+=gq2; H_t[3,s2,cat,c2]+=gq3; H_t[4,s2,cat,c2]+=gq4
                        else
                            b1=cp_t[1,k,cat,i2]; b2=cp_t[2,k,cat,i2]; b3=cp_t[3,k,cat,i2]; b4=cp_t[4,k,cat,i2]
                            H_t[1,1,cat,c2]+=gq1*b1; H_t[2,1,cat,c2]+=gq2*b1; H_t[3,1,cat,c2]+=gq3*b1; H_t[4,1,cat,c2]+=gq4*b1
                            H_t[1,2,cat,c2]+=gq1*b2; H_t[2,2,cat,c2]+=gq2*b2; H_t[3,2,cat,c2]+=gq3*b2; H_t[4,2,cat,c2]+=gq4*b2
                            H_t[1,3,cat,c2]+=gq1*b3; H_t[2,3,cat,c2]+=gq2*b3; H_t[3,3,cat,c2]+=gq3*b3; H_t[4,3,cat,c2]+=gq4*b3
                            H_t[1,4,cat,c2]+=gq1*b4; H_t[2,4,cat,c2]+=gq2*b4; H_t[3,4,cat,c2]+=gq3*b4; H_t[4,4,cat,c2]+=gq4*b4
                        end
                        hq1=fac*q3_1; hq2=fac*q3_2; hq3=fac*q3_3; hq4=fac*q3_4
                        if t3
                            H_t[1,s3,cat,c3]+=hq1; H_t[2,s3,cat,c3]+=hq2; H_t[3,s3,cat,c3]+=hq3; H_t[4,s3,cat,c3]+=hq4
                        else
                            e1=cp_t[1,k,cat,i3]; e2=cp_t[2,k,cat,i3]; e3=cp_t[3,k,cat,i3]; e4=cp_t[4,k,cat,i3]
                            H_t[1,1,cat,c3]+=hq1*e1; H_t[2,1,cat,c3]+=hq2*e1; H_t[3,1,cat,c3]+=hq3*e1; H_t[4,1,cat,c3]+=hq4*e1
                            H_t[1,2,cat,c3]+=hq1*e2; H_t[2,2,cat,c3]+=hq2*e2; H_t[3,2,cat,c3]+=hq3*e2; H_t[4,2,cat,c3]+=hq4*e2
                            H_t[1,3,cat,c3]+=hq1*e3; H_t[2,3,cat,c3]+=hq2*e3; H_t[3,3,cat,c3]+=hq3*e3; H_t[4,3,cat,c3]+=hq4*e3
                            H_t[1,4,cat,c3]+=hq1*e4; H_t[2,4,cat,c3]+=hq2*e4; H_t[3,4,cat,c3]+=hq3*e4; H_t[4,4,cat,c3]+=hq4*e4
                        end
                    end
                    if !t1
                        v1=P1[1,1,cat]*q1_1+P1[2,1,cat]*q1_2+P1[3,1,cat]*q1_3+P1[4,1,cat]*q1_4
                        v2=P1[1,2,cat]*q1_1+P1[2,2,cat]*q1_2+P1[3,2,cat]*q1_3+P1[4,2,cat]*q1_4
                        v3=P1[1,3,cat]*q1_1+P1[2,3,cat]*q1_2+P1[3,3,cat]*q1_3+P1[4,3,cat]*q1_4
                        v4=P1[1,4,cat]*q1_1+P1[2,4,cat]*q1_2+P1[3,4,cat]*q1_3+P1[4,4,cat]*q1_4
                        up_t[1,k,cat,i1]=v1; up_t[2,k,cat,i1]=v2; up_t[3,k,cat,i1]=v3; up_t[4,k,cat,i1]=v4
                        min_u1 = Base.FastMath.min_fast(min_u1, v1 + v2 + v3 + v4)
                    end
                    if !t2
                        v1=P2[1,1,cat]*q2_1+P2[2,1,cat]*q2_2+P2[3,1,cat]*q2_3+P2[4,1,cat]*q2_4
                        v2=P2[1,2,cat]*q2_1+P2[2,2,cat]*q2_2+P2[3,2,cat]*q2_3+P2[4,2,cat]*q2_4
                        v3=P2[1,3,cat]*q2_1+P2[2,3,cat]*q2_2+P2[3,3,cat]*q2_3+P2[4,3,cat]*q2_4
                        v4=P2[1,4,cat]*q2_1+P2[2,4,cat]*q2_2+P2[3,4,cat]*q2_3+P2[4,4,cat]*q2_4
                        up_t[1,k,cat,i2]=v1; up_t[2,k,cat,i2]=v2; up_t[3,k,cat,i2]=v3; up_t[4,k,cat,i2]=v4
                        min_u2 = Base.FastMath.min_fast(min_u2, v1 + v2 + v3 + v4)
                    end
                    if !t3
                        v1=P3[1,1,cat]*q3_1+P3[2,1,cat]*q3_2+P3[3,1,cat]*q3_3+P3[4,1,cat]*q3_4
                        v2=P3[1,2,cat]*q3_1+P3[2,2,cat]*q3_2+P3[3,2,cat]*q3_3+P3[4,2,cat]*q3_4
                        v3=P3[1,3,cat]*q3_1+P3[2,3,cat]*q3_2+P3[3,3,cat]*q3_3+P3[4,3,cat]*q3_4
                        v4=P3[1,4,cat]*q3_1+P3[2,4,cat]*q3_2+P3[3,4,cat]*q3_3+P3[4,4,cat]*q3_4
                        up_t[1,k,cat,i3]=v1; up_t[2,k,cat,i3]=v2; up_t[3,k,cat,i3]=v3; up_t[4,k,cat,i3]=v4
                        min_u3 = Base.FastMath.min_fast(min_u3, v1 + v2 + v3 + v4)
                    end
                end
                (!t1 && min_u1 < _SCALE_THRESHOLD) && _rescale_up4_tile_4d!(up_t, len, cat, i1)
                (!t2 && min_u2 < _SCALE_THRESHOLD) && _rescale_up4_tile_4d!(up_t, len, cat, i2)
                (!t3 && min_u3 < _SCALE_THRESHOLD) && _rescale_up4_tile_4d!(up_t, len, cat, i3)
            end
        end
    end
    return nothing
end

function _dna4_prepare_P_and_dP!(
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    dirty_nodes::Vector{Int},
    pre::Vector{Int},
    r::Int,
    sub_model::M,
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    rates::Vector{Float64},
    is_mix::Bool
)::Bool where {M<:AbstractSubstitutionModel}
    nc = cache.ncats
    mhash = _model_fingerprint(sub_model, rates)
    model_changed = (mhash != cache.last_model_hash)
    if model_changed
        cache.last_model_hash = mhash
        fill!(cache.last_P_subs, -1.0)
    end
    last_P = cache.last_P_subs
    W_seq = cache.W_thr[1]
    @inbounds for u in dirty_nodes
        for v in tree.children[u]
            sv = cache.subs_buf[v]
            if sv < 0.0 || !isfinite(sv)
                cache.last_loglik = -Inf
                return false
            end
            if model_changed || sv != last_P[v]
                P_v = cache.P_bufs[v]
                if is_mix
                    _compute_branch_P!(P_v, models::Vector{AbstractSubstitutionModel}, rates, sv, nc)
                else
                    _compute_branch_P_single!(P_v, W_seq, sub_model, rates, sv, nc)
                end
                last_P[v] = sv
            end
        end
    end
    _compute_all_dP_from_P!(cache, pre, r, sub_model, models, is_mix, false)
    return true
end

function _dna4_branch_gradient_nomsg!(
    grad_subs::AbstractVector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    sub_model::M,
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    rates::Vector{Float64},
    weights::Vector{Float64},
    is_mix::Bool,
    clock::AbstractClockModel
)::Float64 where {M<:AbstractSubstitutionModel}
    np = cache.npatterns
    nc = cache.ncats
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    length(rates) == nc || error("Cache ncats ($nc) != model effective ncats ($(length(rates)))")
    branch_substitutions!(cache.subs_buf, clock, tree)
    nt_avail = cache.threaded ? Threads.nthreads() : 1
    nw_p = (nt_avail > 1 && np >= 64) ? min(nt_avail, max(1, cld(np, _ADJOINT_TILE_BLK))) : 1
    _ensure_dna4_tile_buffers!(cache, nw_p, _ADJOINT_TILE_BLK)
    dirty_nodes = _collect_dirty_postorder!(cache.dirty_postorder, cache.stack_buf, cache.visited_buf, tree, true)
    _dna4_prepare_P_and_dP!(cache, tree, dirty_nodes, pre, r, sub_model, models, rates, is_mix) || return -Inf

    pi_single = is_mix ? nothing : frequencies(sub_model)
    while length(cache.grad_subs_thr) < nw_p
        push!(cache.grad_subs_thr, zeros(Float64, ntot))
    end
    while length(cache.msg2_thr) < nw_p
        push!(cache.msg2_thr, Matrix{Float64}(undef, _ADJOINT_TILE_BLK, nc))
    end
    @inbounds for tid in 1:nw_p
        if size(cache.msg2_thr[tid]) != (_ADJOINT_TILE_BLK, nc)
            cache.msg2_thr[tid] = Matrix{Float64}(undef, _ADJOINT_TILE_BLK, nc)
        end
    end
    length(cache.local_ll) < nw_p && resize!(cache.local_ll, nw_p)

    if nw_p == 1
        cp_1 = cache.tile_cp_thr[1]; msg_1 = cache.tile_msg_thr[1]
        up_1 = cache.tile_up_thr[1]; sc_1 = cache.tile_sc_thr[1]
        wcp_1 = cache.msg2_thr[1]
        ll_acc = 0.0
        sc_acc = false
        pb = 1
        while pb <= np
            pe = min(pb + _ADJOINT_TILE_BLK - 1, np)
            len = pe - pb + 1
            ll_t, sc_t = _dna4_l2_forward_and_root!(
                cp_1, msg_1, up_1, sc_1, wcp_1, cache, tree, dirty_nodes, pb, len,
                is_mix, models, pi_single, weights, sc_acc, false, _EMPTY_F64, _EMPTY_F64
            )
            if isnan(ll_t) && sc_t
                sc_acc = true
                ll_t, _ = _dna4_l2_forward_and_root!(
                    cp_1, msg_1, up_1, sc_1, wcp_1, cache, tree, dirty_nodes, pb, len,
                    is_mix, models, pi_single, weights, true, false, _EMPTY_F64, _EMPTY_F64
                )
            end
            isfinite(ll_t) || (cache.last_loglik = -Inf; return -Inf)
            ll_acc += ll_t
            _dna4_l2_preorder_bg!(grad_subs, cp_1, msg_1, up_1, wcp_1, cache, tree, pre, rates, pb, len)
            pb = pe + 1
        end
        clear_dirty!(tree)
        cache.partials_valid = false
        cache.last_loglik = ll_acc
        return ll_acc
    else
        let nw = nw_p, pi_s = pi_single, mods = models, wts = weights, rts = rates
            Threads.@threads :static for tid in 1:nw
                local p_lo_t = div((tid - 1) * np, nw) + 1
                local p_hi_t = div(tid * np, nw)
                local gl_t = cache.grad_subs_thr[tid]; fill!(gl_t, 0.0)
                local cp_t = cache.tile_cp_thr[tid]; local msg_t = cache.tile_msg_thr[tid]
                local up_t = cache.tile_up_thr[tid]; local sc_t_buf = cache.tile_sc_thr[tid]
                local wcp_t = cache.msg2_thr[tid]
                local ll_t = 0.0
                local sc_acc = false
                local pb = p_lo_t
                while pb <= p_hi_t
                    local pe = min(pb + _ADJOINT_TILE_BLK - 1, p_hi_t)
                    local len = pe - pb + 1
                    local ll_b, sc_b = _dna4_l2_forward_and_root!(
                        cp_t, msg_t, up_t, sc_t_buf, wcp_t, cache, tree, dirty_nodes, pb, len,
                        is_mix, mods, pi_s, wts, sc_acc, false, _EMPTY_F64, _EMPTY_F64
                    )
                    if isnan(ll_b) && sc_b
                        sc_acc = true
                        ll_b, _ = _dna4_l2_forward_and_root!(
                            cp_t, msg_t, up_t, sc_t_buf, wcp_t, cache, tree, dirty_nodes, pb, len,
                            is_mix, mods, pi_s, wts, true, false, _EMPTY_F64, _EMPTY_F64
                        )
                    end
                    if !isfinite(ll_b)
                        ll_t = -Inf
                        break
                    end
                    ll_t += ll_b
                    _dna4_l2_preorder_bg!(gl_t, cp_t, msg_t, up_t, wcp_t, cache, tree, pre, rts, pb, len)
                    pb = pe + 1
                end
                cache.local_ll[tid] = ll_t
            end
        end
        ll_tot = 0.0
        @inbounds for tid in 1:nw_p
            ll_tot += cache.local_ll[tid]
        end
        if !isfinite(ll_tot)
            cache.last_loglik = -Inf
            return -Inf
        end
        @inbounds for tid in 1:nw_p
            gl = cache.grad_subs_thr[tid]
            for v in 1:ntot
                grad_subs[v] += gl[v]
            end
        end
        clear_dirty!(tree)
        cache.partials_valid = false
        cache.last_loglik = ll_tot
        return ll_tot
    end
end

function loglikelihood_and_branch_gradient!(
    grad_subs::AbstractVector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::M,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock()
) where {M<:AbstractSubstitutionModel}
    fill!(grad_subs, 0.0)
    is_mix = sub_model isa MixtureSubstitutionModel
    models = nothing
    if is_mix
        models, rates, weights = _expand_rate_components(sub_model, rate_model)
    else
        rates = category_rates(rate_model)
        weights = category_weights(rate_model)
    end
    ns = cache.nstates
    np = cache.npatterns
    nc = cache.ncats
    ntot = ntotal_nodes(tree)
    r = root_node(tree)

    if ns == 4 && _dna4_all_tips_compact(cache)
        pre_fast = _preorder_nodes!(cache.pre_buf, cache.stack_buf, tree)
        if _dna4_max_deg(tree, pre_fast) <= 3
            return _dna4_branch_gradient_nomsg!(grad_subs, cache, tree, pre_fast, sub_model, models, rates, weights, is_mix, clock)
        end
    end

    # 1. Full postorder pass populates partials, msg_bufs, P_bufs, cat_post, and loglik
    ll = tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; force_full=true, populate_msgs=true)
    isfinite(ll) || return ll

    pre = _preorder_nodes!(cache.pre_buf, cache.stack_buf, tree)
    nt_avail = cache.threaded ? Threads.nthreads() : 1
    min_blk = ns > 4 ? 16 : 32
    nw_p = (nt_avail > 1 && np >= 2 * min_blk) ? min(nt_avail, max(1, cld(np, min_blk))) : 1
    nw_b = (nt_avail > 1 && ntot >= 12) ? min(nt_avail, max(1, ntot ÷ 4)) : 1

    need_blas_guard = (ns > 4) && (nw_p > 1 || nw_b > 1)
    old_blas_threads = need_blas_guard ? BLAS.get_num_threads() : 1
    if need_blas_guard && old_blas_threads > 1
        BLAS.set_num_threads(1)
    end

    try
        # 2. Compute dP_v = Q * P_v directly from already-computed P_bufs (zero exp(), zero dispatch!)
        _compute_all_dP_from_P!(cache, pre, r, sub_model, models, is_mix, nw_b > 1)

        # 3. Initialize upward partial at root: up_partials[r][i, p, c] = π_c[i]
        up_r = cache.up_partials[r]
        if !is_mix
            pi_s = frequencies(sub_model)
            @inbounds for c in 1:nc, p in 1:np, i in 1:ns
                up_r[i, p, c] = pi_s[i]
            end
        else
            mvec = models::Vector{AbstractSubstitutionModel}
            @inbounds for c in 1:nc
                pi_c = frequencies(mvec[c])
                for p in 1:np, i in 1:ns
                    up_r[i, p, c] = pi_c[i]
                end
            end
        end

        # 4. Preorder pass
        if ns == 4
            if nw_p == 1
                _branch_grad_slice_dna4!(grad_subs, cache, tree, pre, rates, 1, np)
            else
                while length(cache.grad_subs_thr) < nw_p
                    push!(cache.grad_subs_thr, zeros(Float64, ntot))
                end
                Threads.@threads :static for tid in 1:nw_p
                    local p_lo_t = div((tid - 1) * np, nw_p) + 1
                    local p_hi_t = div(tid * np, nw_p)
                    local gl_t = cache.grad_subs_thr[tid]
                    fill!(gl_t, 0.0)
                    if p_lo_t <= p_hi_t
                        _branch_grad_slice_dna4!(gl_t, cache, tree, pre, rates, p_lo_t, p_hi_t)
                    end
                end
                @inbounds for tid in 1:nw_p
                    gl = cache.grad_subs_thr[tid]
                    for v in 1:ntot
                        grad_subs[v] += gl[v]
                    end
                end
            end
        else
            n_thr_need = max(nw_p, nw_b)
            while length(cache.msg1_thr) < n_thr_need
                push!(cache.msg1_thr, Matrix{Float64}(undef, ns, np))
                push!(cache.msg2_thr, Matrix{Float64}(undef, ns, np))
            end
            # Phase A: populate up_partials[v] for internal nodes
            if nw_p == 1
                _preorder_up_slice_general!(cache, tree, pre, cache.msg1_thr[1], 1, np)
            else
                Threads.@threads :static for tid in 1:nw_p
                    local p_lo_t = div((tid - 1) * np, nw_p) + 1
                    local p_hi_t = div(tid * np, nw_p)
                    if p_lo_t <= p_hi_t
                        _preorder_up_slice_general!(cache, tree, pre, cache.msg1_thr[tid], p_lo_t, p_hi_t)
                    end
                end
            end
            # Phase B: branch-parallel gradient accumulation with compact-tip fast path
            npre = length(pre)
            if nw_b == 1
                _branch_grad_branches_general!(grad_subs, cache, tree, pre, rates, cache.msg1_thr[1], cache.msg2_thr[1], 1, npre)
            else
                Threads.@threads :static for tid in 1:nw_b
                    local lo_t = ((tid - 1) * npre) ÷ nw_b + 1
                    local hi_t = (tid * npre) ÷ nw_b
                    if lo_t <= hi_t
                        _branch_grad_branches_general!(grad_subs, cache, tree, pre, rates, cache.msg1_thr[tid], cache.msg2_thr[tid], lo_t, hi_t)
                    end
                end
            end
        end
    finally
        if need_blas_guard && old_blas_threads > 1
            BLAS.set_num_threads(old_blas_threads)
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
    H_vc::Matrix{Float64},
    tmp1::Matrix{Float64},
    tmp2::Matrix{Float64},
    exp_buf::Vector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    ecache::Union{Nothing, ReversibleEigenCache},
    is_mix::Bool,
    p_lo::Int, p_hi::Int
)
    nc = cache.ncats
    nt = cache.ntips
    pat_w = cache.weights
    cat_post = cache.cat_post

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
            msg_v = cache.msg_bufs[v]
            v_is_int = !isempty(tree.children[v])
            v_is_compact_tip = (!v_is_int) && (v <= nt) && cache.tip_is_compact[v]
            sts_v = v_is_compact_tip ? cache.tip_states[v] : _EMPTY_INT32
            child_p = v_is_compact_tip ? up_u : cache.partials[v][cache.active_slot[v]]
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
                    if v_is_compact_tip
                        # Fast compact-tip scatter: no child_p loads, no up_v writes!
                        for p in p_lo:p_hi
                            q1 = up_u[1,p,c] * msg_w[1,p,c]
                            q2 = up_u[2,p,c] * msg_w[2,p,c]
                            q3 = up_u[3,p,c] * msg_w[3,p,c]
                            q4 = up_u[4,p,c] * msg_w[4,p,c]
                            den = muladd(q1, msg_v[1,p,c], muladd(q2, msg_v[2,p,c], muladd(q3, msg_v[3,p,c], q4 * msg_v[4,p,c])))
                            if den > 0.0
                                fac = (pat_w[p] * cat_post[p,c]) / den
                                fq1 = fac * q1; fq2 = fac * q2; fq3 = fac * q3; fq4 = fac * q4
                                st = sts_v[p]
                                if st == Int32(1)
                                    h11 += fq1; h21 += fq2; h31 += fq3; h41 += fq4
                                elseif st == Int32(2)
                                    h12 += fq1; h22 += fq2; h32 += fq3; h42 += fq4
                                elseif st == Int32(3)
                                    h13 += fq1; h23 += fq2; h33 += fq3; h43 += fq4
                                elseif st == Int32(4)
                                    h14 += fq1; h24 += fq2; h34 += fq3; h44 += fq4
                                else
                                    h11 += fq1; h21 += fq2; h31 += fq3; h41 += fq4
                                    h12 += fq1; h22 += fq2; h32 += fq3; h42 += fq4
                                    h13 += fq1; h23 += fq2; h33 += fq3; h43 += fq4
                                    h14 += fq1; h24 += fq2; h34 += fq3; h44 += fq4
                                end
                            end
                        end
                    elseif v_is_int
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
                            up_v[1,p,c] = muladd(p11, q1, muladd(p21, q2, muladd(p31, q3, p41 * q4)))
                            up_v[2,p,c] = muladd(p12, q1, muladd(p22, q2, muladd(p32, q3, p42 * q4)))
                            up_v[3,p,c] = muladd(p13, q1, muladd(p23, q2, muladd(p33, q3, p43 * q4)))
                            up_v[4,p,c] = muladd(p14, q1, muladd(p24, q2, muladd(p34, q3, p44 * q4)))
                        end
                    else
                        for p in p_lo:p_hi
                            q1 = up_u[1,p,c] * msg_w[1,p,c]
                            q2 = up_u[2,p,c] * msg_w[2,p,c]
                            q3 = up_u[3,p,c] * msg_w[3,p,c]
                            q4 = up_u[4,p,c] * msg_w[4,p,c]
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
                            if v_is_compact_tip
                                st = sts_v[p]
                                if st == Int32(1)
                                    h11 += fq1; h21 += fq2; h31 += fq3; h41 += fq4
                                elseif st == Int32(2)
                                    h12 += fq1; h22 += fq2; h32 += fq3; h42 += fq4
                                elseif st == Int32(3)
                                    h13 += fq1; h23 += fq2; h33 += fq3; h43 += fq4
                                elseif st == Int32(4)
                                    h14 += fq1; h24 += fq2; h34 += fq3; h44 += fq4
                                else
                                    h11 += fq1; h21 += fq2; h31 += fq3; h41 += fq4
                                    h12 += fq1; h22 += fq2; h32 += fq3; h42 += fq4
                                    h13 += fq1; h23 += fq2; h33 += fq3; h43 += fq4
                                    h14 += fq1; h24 += fq2; h34 += fq3; h44 += fq4
                                end
                            else
                                c1 = child_p[1,p,c]; c2 = child_p[2,p,c]; c3 = child_p[3,p,c]; c4 = child_p[4,p,c]
                                h11 = muladd(fq1, c1, h11); h21 = muladd(fq2, c1, h21); h31 = muladd(fq3, c1, h31); h41 = muladd(fq4, c1, h41)
                                h12 = muladd(fq1, c2, h12); h22 = muladd(fq2, c2, h22); h32 = muladd(fq3, c2, h32); h42 = muladd(fq4, c2, h42)
                                h13 = muladd(fq1, c3, h13); h23 = muladd(fq2, c3, h23); h33 = muladd(fq3, c3, h33); h43 = muladd(fq4, c3, h43)
                                h14 = muladd(fq1, c4, h14); h24 = muladd(fq2, c4, h24); h34 = muladd(fq3, c4, h34); h44 = muladd(fq4, c4, h44)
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

# Phase B for general ns > 4 full adjoint: branch-parallel so accumulate_frechet_adjoint! runs ONCE per (v, c)!
function _full_adjoint_branches_general!(
    grad_subs::Vector{Float64},
    grad_cat_rates_loc::Vector{Float64},
    M_acc_loc::Matrix{Float64},
    q_loc::Matrix{Float64},
    H_vc::Matrix{Float64},
    tmp1::Matrix{Float64},
    tmp2::Matrix{Float64},
    exp_buf::Vector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    rates::Vector{Float64},
    ecache::Union{Nothing, ReversibleEigenCache},
    is_mix::Bool,
    idx_lo::Int, idx_hi::Int
)
    ns = cache.nstates
    np = cache.npatterns
    nc = cache.ncats
    nt = cache.ntips
    r = root_node(tree)
    pat_w = cache.weights
    cat_post = cache.cat_post

    @inbounds for idx in idx_lo:idx_hi
        v = pre[idx]
        v == r && continue
        u = tree.parent[v]
        ch = tree.children[u]
        nch = length(ch)
        up_u = cache.up_partials[u]
        sv = cache.subs_buf[v]
        dP_v = cache.dP_bufs[v]
        msg_v = cache.msg_bufs[v]
        v_is_compact_tip = (v <= nt) && cache.tip_is_compact[v]
        sts_v = v_is_compact_tip ? cache.tip_states[v] : _EMPTY_INT32
        child_p = v_is_compact_tip ? up_u : cache.partials[v][cache.active_slot[v]]
        sib = nch == 2 ? (ch[1] == v ? ch[2] : ch[1]) : 0

        g_v = 0.0
        for c in 1:nc
            rc = rates[c]
            t_vc = rc * sv
            if nch == 2
                msg_w = cache.msg_bufs[sib]
                if v_is_compact_tip
                    fill!(H_vc, 0.0)
                    for p in 1:np
                        den = 0.0
                        @simd for i in 1:ns
                            qi = up_u[i, p, c] * msg_w[i, p, c]
                            q_loc[i, 1] = qi
                            den += qi * msg_v[i, p, c]
                        end
                        if den > 0.0
                            fac = (pat_w[p] * cat_post[p, c]) / den
                            st = sts_v[p]
                            if st <= Int32(ns)
                                @simd for i in 1:ns
                                    H_vc[i, st] += fac * q_loc[i, 1]
                                end
                            else
                                for j in 1:ns
                                    @simd for i in 1:ns
                                        H_vc[i, j] += fac * q_loc[i, 1]
                                    end
                                end
                            end
                        end
                    end
                else
                    for p in 1:np
                        den = 0.0
                        @simd for i in 1:ns
                            qi = up_u[i, p, c] * msg_w[i, p, c]
                            q_loc[i, p] = qi
                            den += qi * msg_v[i, p, c]
                        end
                        if den > 0.0
                            fac = (pat_w[p] * cat_post[p, c]) / den
                            @simd for i in 1:ns
                                q_loc[i, p] *= fac
                            end
                        else
                            @simd for i in 1:ns
                                q_loc[i, p] = 0.0
                            end
                        end
                    end
                    mul!(H_vc, q_loc, transpose(view(child_p, :, :, c)))
                end
            else
                for p in 1:np
                    @simd for i in 1:ns
                        q_loc[i, p] = up_u[i, p, c]
                    end
                end
                for w in ch
                    w == v && continue
                    msg_w = cache.msg_bufs[w]
                    for p in 1:np
                        @simd for i in 1:ns
                            q_loc[i, p] *= msg_w[i, p, c]
                        end
                    end
                end
                if v_is_compact_tip
                    fill!(H_vc, 0.0)
                    for p in 1:np
                        den = 0.0
                        @simd for i in 1:ns
                            den += q_loc[i, p] * msg_v[i, p, c]
                        end
                        if den > 0.0
                            fac = (pat_w[p] * cat_post[p, c]) / den
                            st = sts_v[p]
                            if st <= Int32(ns)
                                @simd for i in 1:ns
                                    H_vc[i, st] += fac * q_loc[i, p]
                                end
                            else
                                for j in 1:ns
                                    @simd for i in 1:ns
                                        H_vc[i, j] += fac * q_loc[i, p]
                                    end
                                end
                            end
                        end
                    end
                else
                    for p in 1:np
                        den = 0.0
                        @simd for i in 1:ns
                            den += q_loc[i, p] * msg_v[i, p, c]
                        end
                        if den > 0.0
                            fac = (pat_w[p] * cat_post[p, c]) / den
                            @simd for i in 1:ns
                                q_loc[i, p] *= fac
                            end
                        else
                            @simd for i in 1:ns
                                q_loc[i, p] = 0.0
                            end
                        end
                    end
                    mul!(H_vc, q_loc, transpose(view(child_p, :, :, c)))
                end
            end

            dt_deriv = 0.0
            for j in 1:ns
                @simd for i in 1:ns
                    dt_deriv += H_vc[i, j] * dP_v[i, j, c]
                end
            end
            g_v += rc * dt_deriv
            grad_cat_rates_loc[c] += sv * dt_deriv

            if !is_mix && rc > 0.0 && sv > 0.0
                accumulate_frechet_adjoint!(M_acc_loc, H_vc, ecache::ReversibleEigenCache, t_vc, tmp1, tmp2, exp_buf)
            end
        end
        grad_subs[v] = g_v
    end
    return nothing
end

function _dna4_full_adjoint_nomsg!(
    grad_subs::Vector{Float64},
    grad_Q::Matrix{Float64},
    grad_pi::Vector{Float64},
    grad_cat_rates::Vector{Float64},
    grad_cat_weights::Vector{Float64},
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    pre::Vector{Int},
    sub_model::M,
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    rates::Vector{Float64},
    weights::Vector{Float64},
    is_mix::Bool,
    clock::AbstractClockModel
)::FullLikelihoodAdjoint where {M<:AbstractSubstitutionModel}
    np = cache.npatterns
    nc = cache.ncats
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    length(rates) == nc || error("Cache ncats ($nc) != model effective ncats ($(length(rates)))")
    branch_substitutions!(cache.subs_buf, clock, tree)
    nt_avail = cache.threaded ? Threads.nthreads() : 1
    nw_p = (nt_avail > 1 && np >= 64) ? min(nt_avail, max(1, cld(np, _ADJOINT_TILE_BLK))) : 1
    _ensure_dna4_tile_buffers!(cache, nw_p, _ADJOINT_TILE_BLK)
    dirty_nodes = _collect_dirty_postorder!(cache.dirty_postorder, cache.stack_buf, cache.visited_buf, tree, true)
    _dna4_prepare_P_and_dP!(cache, tree, dirty_nodes, pre, r, sub_model, models, rates, is_mix) ||
        return FullLikelihoodAdjoint(-Inf, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)

    ecache = is_mix ? nothing : _get_cached_eigen_cache(cache, sub_model)
    pi_single = is_mix ? nothing : frequencies(sub_model)

    while length(cache.H_acc_thr) < nw_p
        push!(cache.H_acc_thr, zeros(Float64, 4, 5, nc, ntot))
        push!(cache.grad_pi_thr, zeros(Float64, 4))
        push!(cache.grad_cw_thr, zeros(Float64, nc))
    end
    @inbounds for tid in 1:nw_p
        if size(cache.H_acc_thr[tid], 2) != 5
            cache.H_acc_thr[tid] = zeros(Float64, 4, 5, nc, ntot)
        end
    end
    while length(cache.M_acc_thr) < 1
        push!(cache.grad_subs_thr, zeros(Float64, ntot))
        push!(cache.grad_cat_thr, zeros(Float64, nc))
        push!(cache.M_acc_thr, zeros(Float64, 4, 4))
        push!(cache.H_vc_thr, Matrix{Float64}(undef, 4, 4))
        push!(cache.f_tmp1_thr, Matrix{Float64}(undef, 4, 4))
        push!(cache.f_tmp2_thr, Matrix{Float64}(undef, 4, 4))
        push!(cache.f_exp_thr, Vector{Float64}(undef, 4))
    end
    while length(cache.msg2_thr) < nw_p
        push!(cache.msg2_thr, Matrix{Float64}(undef, _ADJOINT_TILE_BLK, nc))
    end
    @inbounds for tid in 1:nw_p
        if size(cache.msg2_thr[tid]) != (_ADJOINT_TILE_BLK, nc)
            cache.msg2_thr[tid] = Matrix{Float64}(undef, _ADJOINT_TILE_BLK, nc)
        end
    end
    length(cache.local_ll) < nw_p && resize!(cache.local_ll, nw_p)

    ll_tot = 0.0
    if nw_p == 1
        H_acc = cache.H_acc_thr[1]; fill!(H_acc, 0.0)
        cp_1 = cache.tile_cp_thr[1]; msg_1 = cache.tile_msg_thr[1]
        up_1 = cache.tile_up_thr[1]; sc_1 = cache.tile_sc_thr[1]
        wcp_1 = cache.msg2_thr[1]
        sc_acc = false
        pb = 1
        while pb <= np
            pe = min(pb + _ADJOINT_TILE_BLK - 1, np)
            len = pe - pb + 1
            ll_t, sc_t = _dna4_l2_forward_and_root!(
                cp_1, msg_1, up_1, sc_1, wcp_1, cache, tree, dirty_nodes, pb, len,
                is_mix, models, pi_single, weights, sc_acc, true, grad_pi, grad_cat_weights
            )
            if isnan(ll_t) && sc_t
                sc_acc = true
                ll_t, _ = _dna4_l2_forward_and_root!(
                    cp_1, msg_1, up_1, sc_1, wcp_1, cache, tree, dirty_nodes, pb, len,
                    is_mix, models, pi_single, weights, true, true, grad_pi, grad_cat_weights
                )
            end
            if !isfinite(ll_t)
                cache.last_loglik = -Inf
                return FullLikelihoodAdjoint(-Inf, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)
            end
            ll_tot += ll_t
            _dna4_l2_preorder_adj!(H_acc, cp_1, msg_1, up_1, wcp_1, cache, tree, pre, pb, len)
            pb = pe + 1
        end
    else
        let nw = nw_p, pi_s = pi_single, mods = models, wts = weights
            Threads.@threads :static for tid in 1:nw
                local p_lo_t = div((tid - 1) * np, nw) + 1
                local p_hi_t = div(tid * np, nw)
                local H_t = cache.H_acc_thr[tid]; fill!(H_t, 0.0)
                local gpi_t = cache.grad_pi_thr[tid]; fill!(gpi_t, 0.0)
                local gcw_t = cache.grad_cw_thr[tid]; fill!(gcw_t, 0.0)
                local cp_t = cache.tile_cp_thr[tid]; local msg_t = cache.tile_msg_thr[tid]
                local up_t = cache.tile_up_thr[tid]; local sc_t_buf = cache.tile_sc_thr[tid]
                local wcp_t = cache.msg2_thr[tid]
                local ll_t = 0.0
                local sc_acc = false
                local pb = p_lo_t
                while pb <= p_hi_t
                    local pe = min(pb + _ADJOINT_TILE_BLK - 1, p_hi_t)
                    local len = pe - pb + 1
                    local ll_b, sc_b = _dna4_l2_forward_and_root!(
                        cp_t, msg_t, up_t, sc_t_buf, wcp_t, cache, tree, dirty_nodes, pb, len,
                        is_mix, mods, pi_s, wts, sc_acc, true, gpi_t, gcw_t
                    )
                    if isnan(ll_b) && sc_b
                        sc_acc = true
                        ll_b, _ = _dna4_l2_forward_and_root!(
                            cp_t, msg_t, up_t, sc_t_buf, wcp_t, cache, tree, dirty_nodes, pb, len,
                            is_mix, mods, pi_s, wts, true, true, gpi_t, gcw_t
                        )
                    end
                    if !isfinite(ll_b)
                        ll_t = -Inf
                        break
                    end
                    ll_t += ll_b
                    _dna4_l2_preorder_adj!(H_t, cp_t, msg_t, up_t, wcp_t, cache, tree, pre, pb, len)
                    pb = pe + 1
                end
                cache.local_ll[tid] = ll_t
            end
        end
        @inbounds for tid in 1:nw_p
            ll_tot += cache.local_ll[tid]
        end
        if !isfinite(ll_tot)
            cache.last_loglik = -Inf
            return FullLikelihoodAdjoint(-Inf, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)
        end
        @inbounds for tid in 1:nw_p
            gpi = cache.grad_pi_thr[tid]
            gcw = cache.grad_cw_thr[tid]
            for i in 1:4; grad_pi[i] += gpi[i]; end
            for c in 1:nc; grad_cat_weights[c] += gcw[c]; end
        end
        H1_red = cache.H_acc_thr[1]
        @inbounds for tid in 2:nw_p
            Ht = cache.H_acc_thr[tid]
            @simd for idx in eachindex(H1_red)
                H1_red[idx] += Ht[idx]
            end
        end
    end

    M_acc = cache.M_acc_thr[1]; fill!(M_acc, 0.0)
    H_vc = cache.H_vc_thr[1]
    tmp1 = cache.f_tmp1_thr[1]; tmp2 = cache.f_tmp2_thr[1]; exp_buf = cache.f_exp_thr[1]
    H1 = cache.H_acc_thr[1]
    @inbounds for v in 1:ntot
        v == r && continue
        sv = cache.subs_buf[v]
        dP_v = cache.dP_bufs[v]
        g_v = 0.0
        for c in 1:nc
            rc = rates[c]
            dt_deriv = 0.0
            for j in 1:4, i in 1:4
                h_ij = H1[i, j, c, v] + H1[i, 5, c, v]
                H_vc[i, j] = h_ij
                dt_deriv += h_ij * dP_v[i, j, c]
            end
            g_v += rc * dt_deriv
            grad_cat_rates[c] += sv * dt_deriv
            if !is_mix && rc > 0.0 && sv > 0.0
                accumulate_frechet_adjoint!(M_acc, H_vc, ecache::ReversibleEigenCache, rc * sv, tmp1, tmp2, exp_buf)
            end
        end
        grad_subs[v] = g_v
    end
    if !is_mix
        finalize_frechet_adjoint!(grad_Q, M_acc, ecache::ReversibleEigenCache, tmp1)
    end
    clear_dirty!(tree)
    cache.partials_valid = false
    cache.last_loglik = ll_tot
    return FullLikelihoodAdjoint(ll_tot, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)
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

    is_mix = sub_model isa MixtureSubstitutionModel
    models = nothing
    if is_mix
        models, rates, weights = _expand_rate_components(sub_model, rate_model)
    else
        rates = category_rates(rate_model)
        weights = category_weights(rate_model)
    end
    r = root_node(tree)

    if ns == 4 && _dna4_all_tips_compact(cache)
        pre_fast = _preorder_nodes!(cache.pre_buf, cache.stack_buf, tree)
        if _dna4_max_deg(tree, pre_fast) <= 3
            return _dna4_full_adjoint_nomsg!(
                grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights,
                cache, tree, pre_fast, sub_model, models, rates, weights, is_mix, clock
            )
        end
    end

    ll = tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; force_full=true, populate_msgs=true)
    isfinite(ll) || return FullLikelihoodAdjoint(ll, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)

    pat_w = cache.weights
    cat_post = cache.cat_post

    # 1. Exact root frequency gradient ∂logL/∂π and category weight gradient ∂logL/∂w_c
    root_p = cache.partials[r][cache.active_slot[r]]
    if !is_mix
        pi_s = frequencies(sub_model)
        @inbounds for c in 1:nc
            wc = weights[c]
            inv_wc = wc > 0.0 ? (1.0 / wc) : 0.0
            gw = 0.0
            for p in 1:np
                w_gam = pat_w[p] * cat_post[p, c]
                gw += w_gam * inv_wc
                s = 0.0
                @simd for i in 1:ns
                    s += pi_s[i] * root_p[i, p, c]
                end
                if s > 0.0
                    fac = w_gam / s
                    @simd for i in 1:ns
                        grad_pi[i] += fac * root_p[i, p, c]
                    end
                end
            end
            grad_cat_weights[c] = gw
        end
    else
        @inbounds for c in 1:nc
            wc = weights[c]
            inv_wc = wc > 0.0 ? (1.0 / wc) : 0.0
            gw = 0.0
            for p in 1:np
                gw += pat_w[p] * cat_post[p, c] * inv_wc
            end
            grad_cat_weights[c] = gw
        end
    end

    pre = _preorder_nodes!(cache.pre_buf, cache.stack_buf, tree)
    nt_avail = cache.threaded ? Threads.nthreads() : 1
    min_blk = ns > 4 ? 16 : 32
    nw_p = (nt_avail > 1 && np >= 2 * min_blk) ? min(nt_avail, max(1, cld(np, min_blk))) : 1
    nw_b = (nt_avail > 1 && ntot >= 12) ? min(nt_avail, max(1, ntot ÷ 4)) : 1

    ecache = is_mix ? nothing : _get_cached_eigen_cache(cache, sub_model)

    need_blas_guard = (ns > 4) && (nw_p > 1 || nw_b > 1)
    old_blas_threads = need_blas_guard ? BLAS.get_num_threads() : 1
    if need_blas_guard && old_blas_threads > 1
        BLAS.set_num_threads(1)
    end

    try
        # 2. Compute dP_v = Q * P_v directly from already-computed P_bufs (zero exp(), zero dispatch!)
        _compute_all_dP_from_P!(cache, pre, r, sub_model, models, is_mix, nw_b > 1)

        # 3. Initialize upward partial at root
        up_r = cache.up_partials[r]
        if !is_mix
            pi_s = frequencies(sub_model)
            @inbounds for c in 1:nc, p in 1:np, i in 1:ns
                up_r[i, p, c] = pi_s[i]
            end
        else
            mvec = models::Vector{AbstractSubstitutionModel}
            @inbounds for c in 1:nc
                pi_c = frequencies(mvec[c])
                for p in 1:np, i in 1:ns
                    up_r[i, p, c] = pi_c[i]
                end
            end
        end

        n_thr_need = max(nw_p, nw_b)
        while length(cache.grad_subs_thr) < n_thr_need
            push!(cache.grad_subs_thr, zeros(Float64, ntot))
            push!(cache.grad_cat_thr, zeros(Float64, nc))
            push!(cache.M_acc_thr, zeros(Float64, ns, ns))
            push!(cache.H_vc_thr, Matrix{Float64}(undef, ns, ns))
            push!(cache.f_tmp1_thr, Matrix{Float64}(undef, ns, ns))
            push!(cache.f_tmp2_thr, Matrix{Float64}(undef, ns, ns))
            push!(cache.f_exp_thr, Vector{Float64}(undef, ns))
        end

        M_acc = cache.M_acc_thr[1]
        fill!(M_acc, 0.0)

        if ns == 4
            if nw_p == 1
                _full_adjoint_slice_dna4!(
                    grad_subs, grad_cat_rates, M_acc,
                    cache.H_vc_thr[1], cache.f_tmp1_thr[1], cache.f_tmp2_thr[1], cache.f_exp_thr[1],
                    cache, tree, pre, rates, ecache, is_mix, 1, np
                )
            else
                Threads.@threads :static for tid in 1:nw_p
                    local p_lo_t = div((tid - 1) * np, nw_p) + 1
                    local p_hi_t = div(tid * np, nw_p)
                    local gs_t = cache.grad_subs_thr[tid]; fill!(gs_t, 0.0)
                    local gr_t = cache.grad_cat_thr[tid]; fill!(gr_t, 0.0)
                    local Mt_t = cache.M_acc_thr[tid]; fill!(Mt_t, 0.0)
                    if p_lo_t <= p_hi_t
                        _full_adjoint_slice_dna4!(
                            gs_t, gr_t, Mt_t,
                            cache.H_vc_thr[tid], cache.f_tmp1_thr[tid], cache.f_tmp2_thr[tid], cache.f_exp_thr[tid],
                            cache, tree, pre, rates, ecache, is_mix, p_lo_t, p_hi_t
                        )
                    end
                end
                @inbounds for tid in 1:nw_p
                    gs = cache.grad_subs_thr[tid]; gr = cache.grad_cat_thr[tid]
                    for v in 1:ntot; grad_subs[v] += gs[v]; end
                    for c in 1:nc; grad_cat_rates[c] += gr[c]; end
                    if tid > 1
                        Mt = cache.M_acc_thr[tid]
                        for idx in eachindex(M_acc); M_acc[idx] += Mt[idx]; end
                    end
                end
            end
        else
            while length(cache.msg1_thr) < n_thr_need
                push!(cache.msg1_thr, Matrix{Float64}(undef, ns, np))
                push!(cache.msg2_thr, Matrix{Float64}(undef, ns, np))
            end
            # Phase A: populate up_partials[v] for internal nodes
            if nw_p == 1
                _preorder_up_slice_general!(cache, tree, pre, cache.msg1_thr[1], 1, np)
            else
                Threads.@threads :static for tid in 1:nw_p
                    local p_lo_t = div((tid - 1) * np, nw_p) + 1
                    local p_hi_t = div(tid * np, nw_p)
                    if p_lo_t <= p_hi_t
                        _preorder_up_slice_general!(cache, tree, pre, cache.msg1_thr[tid], p_lo_t, p_hi_t)
                    end
                end
            end
            # Phase B: branch-parallel H_vc + Frechet adjoint (1x per branch, zero nw-duplication!)
            npre = length(pre)
            if nw_b == 1
                _full_adjoint_branches_general!(
                    grad_subs, grad_cat_rates, M_acc,
                    cache.msg1_thr[1], cache.H_vc_thr[1], cache.f_tmp1_thr[1], cache.f_tmp2_thr[1], cache.f_exp_thr[1],
                    cache, tree, pre, rates, ecache, is_mix, 1, npre
                )
            else
                Threads.@threads :static for tid in 1:nw_b
                    local lo_t = ((tid - 1) * npre) ÷ nw_b + 1
                    local hi_t = (tid * npre) ÷ nw_b
                    local gr_t = cache.grad_cat_thr[tid]; fill!(gr_t, 0.0)
                    local Mt_t = cache.M_acc_thr[tid]; fill!(Mt_t, 0.0)
                    if lo_t <= hi_t
                        _full_adjoint_branches_general!(
                            grad_subs, gr_t, Mt_t,
                            cache.msg1_thr[tid], cache.H_vc_thr[tid], cache.f_tmp1_thr[tid], cache.f_tmp2_thr[tid], cache.f_exp_thr[tid],
                            cache, tree, pre, rates, ecache, is_mix, lo_t, hi_t
                        )
                    end
                end
                @inbounds for tid in 1:nw_b
                    gr = cache.grad_cat_thr[tid]
                    for c in 1:nc; grad_cat_rates[c] += gr[c]; end
                    if tid > 1
                        Mt = cache.M_acc_thr[tid]
                        for idx in eachindex(M_acc); M_acc[idx] += Mt[idx]; end
                    end
                end
            end
        end

        if !is_mix
            finalize_frechet_adjoint!(grad_Q, M_acc, ecache::ReversibleEigenCache, cache.f_tmp1_thr[1])
        end
    finally
        if need_blas_guard && old_blas_threads > 1
            BLAS.set_num_threads(old_blas_threads)
        end
    end

    return FullLikelihoodAdjoint(ll, grad_subs, grad_Q, grad_pi, grad_cat_rates, grad_cat_weights)
end
