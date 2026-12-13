# ==============================================================================
# src/inference/unrooted_lorentz_spr.jl
# Experiment F3:
#   - F3a: Exact-Hastings-Ratio `UnrootedLorentzFitchSPROperator` for Bayesian
#          MCMC on `UnrootedTree` (combining O(N*d) Lorentz top-K shortlisting
#          with 64-pattern Bit-Plane Fitch two-pass Zanella reweighting + exact
#          3×3 branch-length split/merge Jacobian |J| = l_v / (l_s + l_p)).
#   - F3b: `spr_escape_unrooted!` parsimony/Lorentz-guided global SPR escape
#          pass for `fit_ml` / `fit_map`.
# ==============================================================================

function build_unrooted_bitplane_fitch_cache(aln::SiteAlignment{DNAAlphabet}, tr::UnrootedTree)
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    np = npatterns(aln)
    nchunks = cld(np, 64)
    rem = np % 64
    last_mask = rem == 0 ? typemax(UInt64) : ((UInt64(1) << rem) - UInt64(1))
    w = Float64.(aln.patterns.weights)
    unit_mask = zeros(UInt64, nchunks)
    nonunit_mask = zeros(UInt64, nchunks)
    @inbounds for p in 1:np
        c = ((p - 1) >>> 6) + 1
        bit = UInt64(1) << ((p - 1) & 63)
        if w[p] == 1.0
            unit_mask[c] |= bit
        else
            nonunit_mask[c] |= bit
        end
    end
    dA = zeros(UInt64, nchunks, ntot); dC = zeros(UInt64, nchunks, ntot)
    dG = zeros(UInt64, nchunks, ntot); dT = zeros(UInt64, nchunks, ntot)
    uA = zeros(UInt64, nchunks, ntot); uC = zeros(UInt64, nchunks, ntot)
    uG = zeros(UInt64, nchunks, ntot); uT = zeros(UInt64, nchunks, ntot)
    empty_m = zeros(UInt64, 0, 0)

    name_to_row = Dict{String, Int}(nm => i for (i, nm) in enumerate(aln.taxa))
    for u in 1:nt
        row = name_to_row[tr.tip_labels[u]]
        tp = aln.patterns.tip_partials[row]
        @inbounds for p in 1:np
            c = ((p - 1) >>> 6) + 1
            bit = UInt64(1) << ((p - 1) & 63)
            a = tp[1, p] > 0.0; cc = tp[2, p] > 0.0; g = tp[3, p] > 0.0; t = tp[4, p] > 0.0
            if !(a || cc || g || t)
                a = cc = g = t = true
            end
            a  && (dA[c, u] |= bit)
            cc && (dC[c, u] |= bit)
            g  && (dG[c, u] |= bit)
            t  && (dT[c, u] |= bit)
        end
    end
    return BitPlaneFitchCache(
        nchunks, np, last_mask, w, unit_mask, nonunit_mask,
        dA, dC, dG, dT, uA, uC, uG, uT, empty_m, empty_m, empty_m, empty_m,
        empty_m, empty_m, empty_m, empty_m, empty_m, empty_m, empty_m, empty_m, empty_m, empty_m, empty_m, empty_m,
        Int[], Int[], 0, Bool[], Bool[],
        Int32[], Int32[], Int32[], Int32[],
        Int32(0), false, Int[], falses(ntot)
    )
end

# Postorder down-pass on UnrootedTree subtree (handles degree-3 root r cleanly!)
function _unrooted_fitch_down!(fc::BitPlaneFitchCache, tr::UnrootedTree, root_v::Int, skip_p::Int, repl_s::Int)
    nt = ntips(tr); nc = fc.nchunks
    dA = fc.dA; dC = fc.dC; dG = fc.dG; dT = fc.dT
    st = fc.stack; vis = fc.vis
    empty!(st); push!(st, root_v); vis[root_v] = false
    @inbounds while !isempty(st)
        v = st[end]
        if vis[v]
            pop!(st)
            if v > nt
                ch = tr.children[v]
                if length(ch) == 2
                    c1 = ch[1] == skip_p ? repl_s : ch[1]
                    c2 = ch[2] == skip_p ? repl_s : ch[2]
                    for c in 1:nc
                        oA, oC, oG, oT = _fitch_combine_64(dA[c, c1], dC[c, c1], dG[c, c1], dT[c, c1],
                                                           dA[c, c2], dC[c, c2], dG[c, c2], dT[c, c2])
                        dA[c, v] = oA; dC[c, v] = oC; dG[c, v] = oG; dT[c, v] = oT
                    end
                end
                # Note: for degree-3 root r, we don't need d[:, r] since r is never a regraft target!
            end
        else
            vis[v] = true
            if v > nt
                for raw_c in tr.children[v]
                    ce = raw_c == skip_p ? repl_s : raw_c
                    push!(st, ce); vis[ce] = false
                end
            end
        end
    end
end

# Preorder up-pass on UnrootedTree T \ u rooted at degree-3 root r (bypasses p -> s)
function _unrooted_fitch_up!(fc::BitPlaneFitchCache, tr::UnrootedTree, r::Int, skip_p::Int, repl_s::Int)
    nt = ntips(tr); nc = fc.nchunks
    dA = fc.dA; dC = fc.dC; dG = fc.dG; dT = fc.dT
    uA = fc.uA; uC = fc.uC; uG = fc.uG; uT = fc.uT
    st = fc.stack
    empty!(st)
    ch_r = tr.children[r]
    if length(ch_r) == 2
        rc1 = ch_r[1] == skip_p ? repl_s : ch_r[1]
        rc2 = ch_r[2] == skip_p ? repl_s : ch_r[2]
        @inbounds for c in 1:nc
            uA[c, rc1] = dA[c, rc2]; uC[c, rc1] = dC[c, rc2]; uG[c, rc1] = dG[c, rc2]; uT[c, rc1] = dT[c, rc2]
            uA[c, rc2] = dA[c, rc1]; uC[c, rc2] = dC[c, rc1]; uG[c, rc2] = dG[c, rc1]; uT[c, rc2] = dT[c, rc1]
        end
        rc1 > nt && push!(st, rc1)
        rc2 > nt && push!(st, rc2)
    else
        rc1 = ch_r[1] == skip_p ? repl_s : ch_r[1]
        rc2 = ch_r[2] == skip_p ? repl_s : ch_r[2]
        rc3 = ch_r[3] == skip_p ? repl_s : ch_r[3]
        @inbounds for c in 1:nc
            oA, oC, oG, oT = _fitch_combine_64(dA[c, rc2], dC[c, rc2], dG[c, rc2], dT[c, rc2],
                                               dA[c, rc3], dC[c, rc3], dG[c, rc3], dT[c, rc3])
            uA[c, rc1] = oA; uC[c, rc1] = oC; uG[c, rc1] = oG; uT[c, rc1] = oT

            oA2, oC2, oG2, oT2 = _fitch_combine_64(dA[c, rc1], dC[c, rc1], dG[c, rc1], dT[c, rc1],
                                                   dA[c, rc3], dC[c, rc3], dG[c, rc3], dT[c, rc3])
            uA[c, rc2] = oA2; uC[c, rc2] = oC2; uG[c, rc2] = oG2; uT[c, rc2] = oT2

            oA3, oC3, oG3, oT3 = _fitch_combine_64(dA[c, rc1], dC[c, rc1], dG[c, rc1], dT[c, rc1],
                                                   dA[c, rc2], dC[c, rc2], dG[c, rc2], dT[c, rc2])
            uA[c, rc3] = oA3; uC[c, rc3] = oC3; uG[c, rc3] = oG3; uT[c, rc3] = oT3
        end
        rc1 > nt && push!(st, rc1)
        rc2 > nt && push!(st, rc2)
        rc3 > nt && push!(st, rc3)
    end
    @inbounds while !isempty(st)
        v = pop!(st)
        ch = tr.children[v]
        c1 = ch[1] == skip_p ? repl_s : ch[1]
        c2 = ch[2] == skip_p ? repl_s : ch[2]
        for c in 1:nc
            oA, oC, oG, oT = _fitch_combine_64(uA[c, v], uC[c, v], uG[c, v], uT[c, v],
                                               dA[c, c2], dC[c, c2], dG[c, c2], dT[c, c2])
            uA[c, c1] = oA; uC[c, c1] = oC; uG[c, c1] = oG; uT[c, c1] = oT
            oA2, oC2, oG2, oT2 = _fitch_combine_64(uA[c, v], uC[c, v], uG[c, v], uT[c, v],
                                                   dA[c, c1], dC[c, c1], dG[c, c1], dT[c, c1])
            uA[c, c2] = oA2; uC[c, c2] = oC2; uG[c, c2] = oG2; uT[c, c2] = oT2
        end
        c1 > nt && push!(st, c1)
        c2 > nt && push!(st, c2)
    end
end

function _unrooted_subtree_midpoint!(
    out::AbstractVector{Float64}, tr::UnrootedTree, u::Int, Z_tips::Matrix{Float64},
    in_pruned::Vector{Bool}, stack::Vector{Int}, K::Float64
)
    d1 = size(Z_tips, 1); nt = ntips(tr)
    fill!(out, 0.0); empty!(stack); push!(stack, u)
    @inbounds while !isempty(stack)
        v = pop!(stack)
        in_pruned[v] = true
        if v <= nt
            for k in 1:d1; out[k] += Z_tips[k, v]; end
        else
            for c in tr.children[v]; push!(stack, c); end
        end
    end
    lorentz_einstein_midpoint!(out, out; K = K)
    return out
end

function _unrooted_pruned_midpoints!(
    cs::Matrix{Float64}, zn::Matrix{Float64}, Z_tips::Matrix{Float64},
    tr::UnrootedTree, r::Int, p::Int, s::Int, K::Float64,
    stack::Vector{Int}, vis::Vector{Bool}
)
    d1 = size(Z_tips, 1); nt = ntips(tr)
    empty!(stack); push!(stack, r); vis[r] = false
    @inbounds while !isempty(stack)
        v = stack[end]
        if vis[v]
            pop!(stack)
            if v <= nt
                for k in 1:d1; val = Z_tips[k, v]; cs[k, v] = val; zn[k, v] = val; end
            else
                for k in 1:d1; cs[k, v] = 0.0; end
                for c in tr.children[v]
                    c_eff = (c == p) ? s : c
                    for k in 1:d1; cs[k, v] += cs[k, c_eff]; end
                end
                lorentz_einstein_midpoint!(view(zn, :, v), view(cs, :, v); K = K)
            end
        else
            vis[v] = true
            if v > nt
                for c in tr.children[v]
                    c_eff = (c == p) ? s : c
                    push!(stack, c_eff); vis[c_eff] = false
                end
            end
        end
    end
end

"""
    UnrootedLorentzFitchSPROperator(tree_name::Symbol, aln::SiteAlignment, tree::UnrootedTree;
                                    dim = 4, K = 1.0, beta = 2.5, eps_uniform = 0.20,
                                    zanella_k = 8, zanella_prob = 0.7, zanella_gamma = 0.5,
                                    full_fitch = false, weight = 12.0, rng = MersenneTwister(42))

Exact-Hastings-ratio non-local SPR operator on `UnrootedTree` combining Lorentz
hyperboloid proximity with 64-pattern Bit-Plane Fitch Zanella reweighting and an
exact 3×3 split/merge branch-length bijection (`|J| = l_v / (l_s + l_p)`).
"""
mutable struct UnrootedLorentzFitchSPROperator <: AbstractPhyloOperator
    tree_name::Symbol
    Z_tips::Matrix{Float64}
    K::Float64
    beta::Float64
    eps_uniform::Float64
    weight::Float64
    stats::OperatorStats
    zanella_k::Int
    zanella_prob::Float64
    zanella_gamma::Float64
    full_fitch::Bool
    fitch_bp::Union{Nothing, BitPlaneFitchCache}
    clade_sum::Matrix{Float64}
    z_node::Matrix{Float64}
    in_pruned::Vector{Bool}
    valid_u::Vector{Int}
    cand_nodes::Vector{Int}
    cand_dist::Vector{Float64}
    cand_logw::Vector{Float64}
    top_idx::Vector{Int}
    top_logw::Vector{Float64}
    dfs_stack::Vector{Int}
    dfs_vis::Vector{Bool}
end

function UnrootedLorentzFitchSPROperator(
    tree_name::Symbol,
    aln::SiteAlignment,
    tree::UnrootedTree;
    dim::Int = 4,
    K::Float64 = 1.0,
    beta::Float64 = 2.5,
    eps_uniform::Float64 = 0.20,
    zanella_k::Int = (aln.alphabet isa DNAAlphabet && ntips(tree) >= 5 ? 8 : 0),
    zanella_prob::Float64 = 0.7,
    zanella_gamma::Float64 = 0.5,
    full_fitch::Bool = false,
    weight::Float64 = 12.0,
    rng::AbstractRNG = MersenneTwister(42)
)
    Z_aln = hyperbolic_mds(aln; dim = dim, K = K, rng = rng)
    idx_map = Dict(t => i for (i, t) in enumerate(aln.taxa))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    Z_tips = Matrix{Float64}(undef, dim + 1, nt)
    for i in 1:nt
        Z_tips[:, i] .= view(Z_aln, :, idx_map[tree.tip_labels[i]])
    end
    fbp = ((full_fitch || zanella_k >= 2) && aln.alphabet isa DNAAlphabet) ? build_unrooted_bitplane_fitch_cache(aln, tree) : nothing
    return UnrootedLorentzFitchSPROperator(
        tree_name, Z_tips, K, beta, eps_uniform, weight, OperatorStats(),
        zanella_k, zanella_prob, zanella_gamma, full_fitch, fbp,
        zeros(Float64, dim + 1, ntot), zeros(Float64, dim + 1, ntot),
        falses(ntot), Int[], Int[], Float64[], Float64[], Int[], Float64[],
        Int[], falses(ntot)
    )
end

function step_operator!(op::UnrootedLorentzFitchSPROperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::UnrootedTree
    nt = ntips(tr); ntot = ntotal_nodes(tr)
    nt >= 4 || return false
    r = root_node(tr)

    # 1. Pick u uniformly from {v : v != r && parent[v] != r} (always exact count 2*nt - 6!)
    empty!(op.valid_u)
    @inbounds for v in 1:ntot
        (v != r && tr.parent[v] != r) && push!(op.valid_u, v)
    end
    isempty(op.valid_u) && return false
    u = op.valid_u[rand(rng, 1:length(op.valid_u))]
    p = tr.parent[u]
    g = tr.parent[p] # guaranteed != 0 since p != r
    # Find sibling s of u under degree-2 node p
    ch_p = tr.children[p]
    s = (ch_p[1] == u) ? ch_p[2] : ch_p[1]

    # 2. Mark pruned subtree & compute hyperbolic midpoints if needed
    need_lorentz = (op.beta != 0.0) || (!op.full_fitch && op.zanella_k >= 2)
    fill!(op.in_pruned, false)
    op.in_pruned[p] = true
    z_u = view(op.z_node, :, p)
    if need_lorentz
        _unrooted_subtree_midpoint!(z_u, tr, u, op.Z_tips, op.in_pruned, op.dfs_stack, op.K)
        _unrooted_pruned_midpoints!(op.clade_sum, op.z_node, op.Z_tips, tr, r, p, s, op.K, op.dfs_stack, op.dfs_vis)
    else
        empty!(op.dfs_stack); push!(op.dfs_stack, u)
        @inbounds while !isempty(op.dfs_stack)
            v = pop!(op.dfs_stack)
            op.in_pruned[v] = true
            if v > nt
                for c in tr.children[v]; push!(op.dfs_stack, c); end
            end
        end
    end

    # 3. Collect all non-root edges v in T \ u
    empty!(op.cand_nodes); empty!(op.cand_dist); empty!(op.cand_logw)
    orig_idx = 0
    @inbounds for v in 1:ntot
        (v == r || op.in_pruned[v]) && continue
        d_uv = need_lorentz ? lorentz_dist_exact(z_u, view(op.z_node, :, v); K = op.K) : 0.0
        push!(op.cand_nodes, v); push!(op.cand_dist, d_uv); push!(op.cand_logw, -op.beta * d_uv)
        (v == s) && (orig_idx = length(op.cand_nodes))
    end
    ncand = length(op.cand_nodes)
    (ncand >= 2 && orig_idx != 0) || return false

    # 4. Propose target edge pick_idx != orig_idx with exact forward/reverse density
    pick_idx = 0
    log_q_fwd = 0.0; log_q_rev = 0.0

    if op.full_fitch && op.fitch_bp !== nothing
        fc = op.fitch_bp::BitPlaneFitchCache
        _unrooted_fitch_down!(fc, tr, u, 0, 0)
        _unrooted_fitch_down!(fc, tr, r, p, s)
        _unrooted_fitch_up!(fc, tr, r, p, s)
        max_lw = -Inf
        @inbounds for j in 1:ncand
            df = _bitplane_fitch_attach_delta(fc, u, op.cand_nodes[j], false)
            lw = op.cand_logw[j] - op.zanella_gamma * df
            op.cand_logw[j] = lw
            (j != orig_idx && lw > max_lw) && (max_lw = lw)
        end
        eps = op.eps_uniform
        if eps > 0.0 && rand(rng) < eps
            k_u = rand(rng, 1:(ncand - 1))
            pick_idx = k_u >= orig_idx ? k_u + 1 : k_u
        else
            sum_fwd = 0.0
            @inbounds for j in 1:ncand; j == orig_idx && continue; sum_fwd += exp(op.cand_logw[j] - max_lw); end
            u_draw = rand(rng) * sum_fwd; acc_w = 0.0
            @inbounds for j in 1:ncand
                j == orig_idx && continue
                acc_w += exp(op.cand_logw[j] - max_lw)
                if acc_w >= u_draw; pick_idx = j; break; end
            end
            pick_idx == 0 && (pick_idx = (orig_idx == ncand) ? (ncand - 1) : ncand)
        end
        max_all = max(max_lw, op.cand_logw[orig_idx])
        Z_all = 0.0
        @inbounds for j in 1:ncand; Z_all += exp(op.cand_logw[j] - max_all); end
        w_orig = exp(op.cand_logw[orig_idx] - max_all); w_pick = exp(op.cand_logw[pick_idx] - max_all)
        Z_fwd = Z_all - w_orig; Z_rev = Z_all - w_pick
        (Z_fwd > 0.0 && Z_rev > 0.0) || return false
        p_unif = 1.0 / (ncand - 1)
        q_fwd = (1.0 - eps) * (w_pick / Z_fwd) + eps * p_unif
        q_rev = (1.0 - eps) * (w_orig / Z_rev) + eps * p_unif
        (q_fwd > 0.0 && q_rev > 0.0) || return false
        log_q_fwd = log(q_fwd); log_q_rev = log(q_rev)
    elseif op.zanella_k >= 2 && op.fitch_bp !== nothing && rand(rng) < op.zanella_prob
        K_top = min(op.zanella_k, ncand)
        _select_top_k_indices!(op.top_idx, op.cand_dist, op.cand_nodes, ncand, K_top)
        pos_orig = 0
        @inbounds for m in 1:K_top; if op.top_idx[m] == orig_idx; pos_orig = m; break; end; end
        pos_orig == 0 && return false

        fc = op.fitch_bp::BitPlaneFitchCache
        _unrooted_fitch_down!(fc, tr, u, 0, 0)
        _unrooted_fitch_down!(fc, tr, r, p, s)
        _unrooted_fitch_up!(fc, tr, r, p, s)
        resize!(op.top_logw, K_top)
        max_lw = -Inf
        @inbounds for m in 1:K_top
            j = op.top_idx[m]
            df = _bitplane_fitch_attach_delta(fc, u, op.cand_nodes[j], false)
            lw = -op.beta * op.cand_dist[j] - op.zanella_gamma * df
            op.top_logw[m] = lw
            (m != pos_orig && lw > max_lw) && (max_lw = lw)
        end
        sum_fwd = 0.0
        @inbounds for m in 1:K_top; m == pos_orig && continue; sum_fwd += exp(op.top_logw[m] - max_lw); end
        u_draw = rand(rng) * sum_fwd; acc_w = 0.0; pos_pick = 0
        @inbounds for m in 1:K_top
            m == pos_orig && continue
            acc_w += exp(op.top_logw[m] - max_lw)
            if acc_w >= u_draw; pos_pick = m; break; end
        end
        pos_pick == 0 && (pos_pick = (pos_orig == K_top) ? (K_top - 1) : K_top)
        pick_idx = op.top_idx[pos_pick]
        max_all = max(max_lw, op.top_logw[pos_orig])
        Z_all = 0.0
        @inbounds for m in 1:K_top; Z_all += exp(op.top_logw[m] - max_all); end
        w_orig = exp(op.top_logw[pos_orig] - max_all); w_pick = exp(op.top_logw[pos_pick] - max_all)
        Z_fwd = Z_all - w_orig; Z_rev = Z_all - w_pick
        (Z_fwd > 0.0 && Z_rev > 0.0 && w_pick > 0.0 && w_orig > 0.0) || return false
        log_q_fwd = log(w_pick) - log(Z_fwd)
        log_q_rev = log(w_orig) - log(Z_rev)
    else
        max_lw = -Inf
        @inbounds for j in 1:ncand; j == orig_idx && continue; lw = op.cand_logw[j]; lw > max_lw && (max_lw = lw); end
        eps = op.eps_uniform
        if eps > 0.0 && rand(rng) < eps
            k_u = rand(rng, 1:(ncand - 1))
            pick_idx = k_u >= orig_idx ? k_u + 1 : k_u
        else
            sum_fwd = 0.0
            @inbounds for j in 1:ncand; j == orig_idx && continue; sum_fwd += exp(op.cand_logw[j] - max_lw); end
            u_draw = rand(rng) * sum_fwd; acc_w = 0.0
            @inbounds for j in 1:ncand
                j == orig_idx && continue
                acc_w += exp(op.cand_logw[j] - max_lw)
                if acc_w >= u_draw; pick_idx = j; break; end
            end
            pick_idx == 0 && (pick_idx = (orig_idx == ncand) ? (ncand - 1) : ncand)
        end
        max_all = max(max_lw, op.cand_logw[orig_idx])
        Z_all = 0.0
        @inbounds for j in 1:ncand; Z_all += exp(op.cand_logw[j] - max_all); end
        w_orig = exp(op.cand_logw[orig_idx] - max_all); w_pick = exp(op.cand_logw[pick_idx] - max_all)
        Z_fwd = Z_all - w_orig; Z_rev = Z_all - w_pick
        (Z_fwd > 0.0 && Z_rev > 0.0) || return false
        p_unif = 1.0 / (ncand - 1)
        q_fwd = (1.0 - eps) * (w_pick / Z_fwd) + eps * p_unif
        q_rev = (1.0 - eps) * (w_orig / Z_rev) + eps * p_unif
        (q_fwd > 0.0 && q_rev > 0.0) || return false
        log_q_fwd = log(q_fwd); log_q_rev = log(q_rev)
    end

    # 5. Exact 3×3 branch-length split/merge bijection (l_s, l_p, l_v) <-> (l_s', l_v', l_p')
    v_new = op.cand_nodes[pick_idx]
    l_s = tr.branch_length[s]
    l_p = tr.branch_length[p]
    l_v = tr.branch_length[v_new]
    l_s_new = l_s + l_p
    (l_s > 1e-12 && l_p > 1e-12 && l_v > 1e-12 && l_s_new > 1e-12) || return false
    f = l_s / l_s_new
    l_v_new = f * l_v
    l_p_new = (1.0 - f) * l_v
    (l_v_new > 1e-12 && l_p_new > 1e-12) || return false
    log_hr = (log_q_rev - log_q_fwd) + (log(l_v) - log(l_s_new))

    # 6. Apply unrooted SPR edit
    lj_old = logjoint(dag)
    checkpoint!(dag)
    _replace_child!(tr.children, g, p, s)
    tr.parent[s] = g
    _remove_child!(tr.children, p, s)

    pv_new = tr.parent[v_new]
    _replace_child!(tr.children, pv_new, v_new, p)
    tr.parent[p] = pv_new
    push!(tr.children[p], v_new)
    tr.parent[v_new] = p

    tr.branch_length[s] = l_s_new
    tr.branch_length[v_new] = l_v_new
    tr.branch_length[p] = l_p_new

    mark_dirty_to_root!(tr, p)
    mark_dirty_to_root!(tr, g)
    mark_node_dirty!(dag, op.tree_name)
    acc = _mh_accept_tree!(dag, op.tree_name, lj_old, log_hr, rng)
    acc && (op.stats.accepted += 1)
    return acc
end

# ------------------------------------------------------------------------------
# F3b: Parsimony-Guided Global SPR Escape Pass for `fit_ml` / `fit_map`
# ------------------------------------------------------------------------------

# ------------------------------------------------------------------------------
# K2: General <=64-state UInt64-mask Unrooted Fitch (handles 20-state AA & 61-state Codon!)
# ------------------------------------------------------------------------------

struct _Gen64FitchCache
    np::Int
    w::Vector{Float64}
    down::Matrix{UInt64} # np x ntot
    up::Matrix{UInt64}   # np x ntot
    stack::Vector{Int}
    vis::BitVector
end

function _build_gen64_fitch_cache(aln::SiteAlignment, tr::UnrootedTree)
    nt = ntips(tr); ntot = ntotal_nodes(tr); np = npatterns(aln); ns = nstates(aln)
    all_mask = ns == 64 ? typemax(UInt64) : ((UInt64(1) << ns) - UInt64(1))
    down = zeros(UInt64, np, ntot)
    up = zeros(UInt64, np, ntot)
    name_to_row = Dict{String, Int}(nm => i for (i, nm) in enumerate(aln.taxa))
    for u in 1:nt
        tp = aln.patterns.tip_partials[name_to_row[tr.tip_labels[u]]]
        @inbounds for p in 1:np
            m = UInt64(0)
            for s in 1:ns
                tp[s, p] > 0.0 && (m |= (UInt64(1) << (s - 1)))
            end
            down[p, u] = m == UInt64(0) ? all_mask : m
        end
    end
    return _Gen64FitchCache(np, Float64.(aln.patterns.weights), down, up, Int[], falses(ntot))
end

function _gen64_fitch_down!(fc::_Gen64FitchCache, tr::UnrootedTree, root_v::Int, skip_p::Int, repl_s::Int)
    nt = ntips(tr); np = fc.np; dn = fc.down; st = fc.stack; vis = fc.vis
    empty!(st); push!(st, root_v); vis[root_v] = false
    @inbounds while !isempty(st)
        v = st[end]
        if vis[v]
            pop!(st)
            if v > nt
                ch = tr.children[v]
                if length(ch) == 2
                    c1 = ch[1] == skip_p ? repl_s : ch[1]
                    c2 = ch[2] == skip_p ? repl_s : ch[2]
                    for p in 1:np
                        m1 = dn[p, c1]; m2 = dn[p, c2]
                        inter = m1 & m2
                        dn[p, v] = inter != UInt64(0) ? inter : (m1 | m2)
                    end
                end
            end
        else
            vis[v] = true
            if v > nt
                for raw_c in tr.children[v]
                    ce = raw_c == skip_p ? repl_s : raw_c
                    push!(st, ce); vis[ce] = false
                end
            end
        end
    end
end

function _gen64_fitch_up!(fc::_Gen64FitchCache, tr::UnrootedTree, r::Int, skip_p::Int, repl_s::Int)
    nt = ntips(tr); np = fc.np; dn = fc.down; up = fc.up; st = fc.stack
    ch_r = tr.children[r]
    empty!(st)
    if length(ch_r) == 2
        rc1 = ch_r[1] == skip_p ? repl_s : ch_r[1]
        rc2 = ch_r[2] == skip_p ? repl_s : ch_r[2]
        @inbounds for p in 1:np
            up[p, rc1] = dn[p, rc2]
            up[p, rc2] = dn[p, rc1]
        end
        rc1 > nt && push!(st, rc1); rc2 > nt && push!(st, rc2)
    else
        rc1 = ch_r[1] == skip_p ? repl_s : ch_r[1]
        rc2 = ch_r[2] == skip_p ? repl_s : ch_r[2]
        rc3 = ch_r[3] == skip_p ? repl_s : ch_r[3]
        @inbounds for p in 1:np
            a1 = dn[p, rc1]; a2 = dn[p, rc2]; a3 = dn[p, rc3]
            i23 = a2 & a3; up[p, rc1] = i23 != UInt64(0) ? i23 : (a2 | a3)
            i13 = a1 & a3; up[p, rc2] = i13 != UInt64(0) ? i13 : (a1 | a3)
            i12 = a1 & a2; up[p, rc3] = i12 != UInt64(0) ? i12 : (a1 | a2)
        end
        rc1 > nt && push!(st, rc1); rc2 > nt && push!(st, rc2); rc3 > nt && push!(st, rc3)
    end
    @inbounds while !isempty(st)
        v = pop!(st)
        ch = tr.children[v]
        length(ch) == 2 || continue
        c1 = ch[1] == skip_p ? repl_s : ch[1]
        c2 = ch[2] == skip_p ? repl_s : ch[2]
        for p in 1:np
            uv = up[p, v]; d1 = dn[p, c1]; d2 = dn[p, c2]
            i1 = uv & d2; up[p, c1] = i1 != UInt64(0) ? i1 : (uv | d2)
            i2 = uv & d1; up[p, c2] = i2 != UInt64(0) ? i2 : (uv | d1)
        end
        c1 > nt && push!(st, c1); c2 > nt && push!(st, c2)
    end
end

@inline function _gen64_fitch_attach_delta(fc::_Gen64FitchCache, u::Int, v::Int)::Float64
    dn = fc.down; up = fc.up; w = fc.w; np = fc.np
    cost = 0.0
    @inbounds for p in 1:np
        dv = dn[p, v]; uv = up[p, v]
        ev = dv & uv
        ev_set = ev != UInt64(0) ? ev : (dv | uv)
        if (ev_set & dn[p, u]) == UInt64(0)
            cost += w[p]
        end
    end
    return cost
end

# Fast 1D local branch-length polish on 3 incident edges (u, p, v_new) after SPR regraft
function _polish_spr_incident_branches!(dag::ModelDAG, tree_name::Symbol, tr::UnrootedTree, u::Int, p::Int, v_new::Int, score_fn)::Float64
    best_sc = score_fn()
    for edge in (u, p, v_new)
        l0 = tr.branch_length[edge]
        best_l = l0
        for mult in (0.35, 2.5)
            l_try = clamp(l0 * mult, 1e-5, 2.0)
            tr.branch_length[edge] = l_try
            mark_dirty_to_root!(tr, edge)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
            sc = score_fn()
            if sc > best_sc + 1e-6
                best_sc = sc
                best_l = l_try
            end
        end
        if tr.branch_length[edge] != best_l
            tr.branch_length[edge] = best_l
            mark_dirty_to_root!(tr, edge)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
        end
    end
    return best_sc
end

"""
    spr_escape_unrooted!(dag::ModelDAG, tree_name::Symbol;
                         include_prior::Bool = false, top_k::Int = 6,
                         max_fitch_slack::Float64 = 4.0,
                         polish_branches::Bool = true,
                         polish_margin::Float64 = 5.0) -> Bool

Perform one greedy parsimony-guided non-local SPR escape sweep on an `UnrootedTree`
inside `dag`: uses bit-plane Fitch two-pass scoring (DNA, 20-state AA, and 61-state
Codon!) to shortlist at most `top_k` parsimony-promising regraft edges per subtree `u`,
evaluates exact likelihood with local incident-branch optimization on promising
regrafts, and accepts the best improving move.
"""
function spr_escape_unrooted!(
    dag::ModelDAG,
    tree_name::Symbol;
    include_prior::Bool = false,
    top_k::Int = 5,
    max_fitch_slack::Float64 = 2.0,
    polish_branches::Bool = false,
    polish_margin::Float64 = 5.0
)::Bool
    tr = dag[tree_name]
    tr isa UnrootedTree || return false
    nt = ntips(tr); ntot = ntotal_nodes(tr)
    nt >= 5 || return false
    r = root_node(tr)

    # Locate primary alignment descending from tree_name (supports DNA, AA, and Codon <= 64 states!)
    aln_any = nothing
    for dnd in dag.descendant_nodes[tree_name]
        if dnd isa StochasticNode && dnd.clamped && dnd.value isa SiteAlignment && nstates(dnd.value) <= 64
            aln_any = dnd.value::SiteAlignment
            break
        end
    end
    aln_any === nothing && return false

    use_dna_bp = aln_any isa SiteAlignment{DNAAlphabet}
    fc_dna = use_dna_bp ? build_unrooted_bitplane_fitch_cache(aln_any::SiteAlignment{DNAAlphabet}, tr) : nothing
    fc_gen = use_dna_bp ? nothing : _build_gen64_fitch_cache(aln_any, tr)

    total_sites_spr = Float64(sum(aln_any.patterns.weights))
    t_min_spr = clamp(0.1 / max(total_sites_spr, 1.0), 1e-6, 1e-4)
    score_fn() = include_prior ? logjoint(dag) : loglikelihood(dag)
    best_global = score_fn()
    improved_any = false
    in_pruned = falses(ntot)
    stack = Int[]
    cands = Tuple{Float64, Int}[]

    for u in 1:ntot
        (u == r || tr.parent[u] == r) && continue
        p = tr.parent[u]
        g = tr.parent[p]
        g == 0 && continue
        ch_p = tr.children[p]
        length(ch_p) == 2 || continue
        s = (ch_p[1] == u) ? ch_p[2] : ch_p[1]

        # Mark pruned subtree
        fill!(in_pruned, false)
        in_pruned[p] = true
        empty!(stack); push!(stack, u)
        @inbounds while !isempty(stack)
            v = pop!(stack)
            in_pruned[v] = true
            if v > nt
                for c in tr.children[v]; push!(stack, c); end
            end
        end

        # Microsecond 2-pass Fitch scoring over all edges of T \ u
        df_orig = 0.0
        if use_dna_bp
            fc = fc_dna::BitPlaneFitchCache
            _unrooted_fitch_down!(fc, tr, u, 0, 0)
            _unrooted_fitch_down!(fc, tr, r, p, s)
            _unrooted_fitch_up!(fc, tr, r, p, s)
            df_orig = _bitplane_fitch_attach_delta(fc, u, s, false)
            thresh = df_orig + max_fitch_slack
            empty!(cands)
            @inbounds for v in 1:ntot
                (v == r || v == s || in_pruned[v]) && continue
                df = _bitplane_fitch_attach_delta(fc, u, v, false)
                if df <= thresh
                    push!(cands, (df, v))
                end
            end
        else
            fc = fc_gen::_Gen64FitchCache
            _gen64_fitch_down!(fc, tr, u, 0, 0)
            _gen64_fitch_down!(fc, tr, r, p, s)
            _gen64_fitch_up!(fc, tr, r, p, s)
            df_orig = _gen64_fitch_attach_delta(fc, u, s)
            thresh = df_orig + max_fitch_slack
            empty!(cands)
            @inbounds for v in 1:ntot
                (v == r || v == s || in_pruned[v]) && continue
                df = _gen64_fitch_attach_delta(fc, u, v)
                if df <= thresh
                    push!(cands, (df, v))
                end
            end
        end
        isempty(cands) && continue
        sort!(cands; by = first)
        n_try = min(top_k, length(cands))

        best_v = 0
        best_sc = best_global + 1e-5
        best_bls = (0.0, 0.0, 0.0)
        l_s = tr.branch_length[s]
        l_p = tr.branch_length[p]
        l_s_new = max(l_s + l_p, t_min_spr)

        n_polished = 0
        for idx in 1:n_try
            v_new = cands[idx][2]
            l_v = tr.branch_length[v_new]
            checkpoint!(dag)
            _replace_child!(tr.children, g, p, s)
            tr.parent[s] = g
            _remove_child!(tr.children, p, s)

            pv_new = tr.parent[v_new]
            _replace_child!(tr.children, pv_new, v_new, p)
            tr.parent[p] = pv_new
            push!(tr.children[p], v_new)
            tr.parent[v_new] = p

            tr.branch_length[s] = l_s_new
            tr.branch_length[v_new] = max(0.5 * l_v, t_min_spr)
            tr.branch_length[p] = max(0.5 * l_v, t_min_spr)
            if tr.branch_length[u] < t_min_spr
                tr.branch_length[u] = t_min_spr
            end

            mark_dirty_to_root!(tr, p)
            mark_dirty_to_root!(tr, g)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
            sc = score_fn()
            did_polish = false
            if polish_branches && n_polished < 2 && sc > best_sc - polish_margin
                sc = _polish_spr_incident_branches!(dag, tree_name, tr, u, p, v_new, score_fn)
                n_polished += 1
                did_polish = true
            end
            if sc > best_sc
                best_sc = sc
                best_v = v_new
                best_bls = (tr.branch_length[u], tr.branch_length[p], tr.branch_length[v_new])
            end
            rollback!(dag)
            did_polish && _invalidate_ctmc_partials!(dag)
        end

        if best_v > 0
            _replace_child!(tr.children, g, p, s)
            tr.parent[s] = g
            _remove_child!(tr.children, p, s)

            pv_new = tr.parent[best_v]
            _replace_child!(tr.children, pv_new, best_v, p)
            tr.parent[p] = pv_new
            push!(tr.children[p], best_v)
            tr.parent[best_v] = p

            tr.branch_length[s] = l_s_new
            tr.branch_length[u] = best_bls[1]
            tr.branch_length[p] = best_bls[2]
            tr.branch_length[best_v] = best_bls[3]
            mark_dirty_to_root!(tr, p)
            mark_dirty_to_root!(tr, g)
            mark_node_dirty!(dag, tree_name)
            evaluate_tree_move!(dag, tree_name)
            best_global = score_fn()
            improved_any = true
        end
    end
    return improved_any
end
