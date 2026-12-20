# ==============================================================================
# src/inference/lorentz_spr.jl
# Exact Hyperbolic-Guided Non-Local SPR (`LorentzSPROperator`):
#   - H1: Fixed Hyperbolic MDS tip coordinates Z_tips ∈ (H^d_K)^n + O(N * d)
#         deterministic Lorentz Einstein clade midpoints on T \ u.
#   - E3b (promoted): Closed top-K Lorentz-shortlisted 64-pattern bit-plane Fitch
#         parsimony two-pass Zanella refinement (O(N * ceil(np/64)) bitwise ops).
#   - E3a (opt-in): Exact substitution-preserving UCLN branch-rate coordination
#         with closed-form 3×3 Jacobian on (s, p, v) and 1×1 Jacobian on u.
#   - E2  (opt-in): Burn-in posterior patristic-distance recentering
#         (`recenter_lorentz_spr!`), frozen before production for exactness.
#   - E1  (defensive): Optional uniform mixture floor `eps_uniform ∈ [0, 1]`.
# ==============================================================================

abstract type AbstractFitchAttachCache end

"""64-pattern-parallel DNA bit-plane Fitch parsimony cache with incremental unpruned caching,
pruned sparse-overlay updates, precomputed edge masks, and unit-weight popcount scoring."""
mutable struct BitPlaneFitchCache <: AbstractFitchAttachCache
    nchunks::Int
    np::Int
    last_mask::UInt64
    weights::Vector{Float64}
    unit_mask::Vector{UInt64}
    nonunit_mask::Vector{UInt64}
    # Persistent unpruned tree bit-planes: down (d), up (u), combined edge (m = combine(d, u))
    dA::Matrix{UInt64}; dC::Matrix{UInt64}; dG::Matrix{UInt64}; dT::Matrix{UInt64}
    uA::Matrix{UInt64}; uC::Matrix{UInt64}; uG::Matrix{UInt64}; uT::Matrix{UInt64}
    mA::Matrix{UInt64}; mC::Matrix{UInt64}; mG::Matrix{UInt64}; mT::Matrix{UInt64}
    # Pruned-tree sparse overlay bit-planes (indexed via epoch stamps!)
    pdA::Matrix{UInt64}; pdC::Matrix{UInt64}; pdG::Matrix{UInt64}; pdT::Matrix{UInt64}
    puA::Matrix{UInt64}; puC::Matrix{UInt64}; puG::Matrix{UInt64}; puT::Matrix{UInt64}
    pmA::Matrix{UInt64}; pmC::Matrix{UInt64}; pmG::Matrix{UInt64}; pmT::Matrix{UInt64}
    # Topology-change tracking for unpruned incremental sync
    last_c1::Vector{Int}
    last_c2::Vector{Int}
    last_root::Int
    node_dirty::Vector{Bool}
    u_dirty::Vector{Bool}
    # Epoch stamps for pruned overlay
    pd_stamp::Vector{Int32}
    pu_stamp::Vector{Int32}
    pm_stamp::Vector{Int32}
    on_path_stamp::Vector{Int32}
    cur_stamp::Int32
    use_overlay::Bool
    stack::Vector{Int}
    vis::Vector{Bool}
end

"""64-pattern-parallel general-alphabet (e.g., 20-state AAAlphabet) bit-plane Fitch cache."""
struct GeneralBitPlaneFitchCache <: AbstractFitchAttachCache
    ns::Int
    nchunks::Int
    np::Int
    last_mask::UInt64
    weights::Vector{Float64}
    d::Array{UInt64, 3}   # (ns, nchunks, ntot)
    u::Array{UInt64, 3}   # (ns, nchunks, ntot)
    inter::Vector{UInt64} # (ns,) scratch
    stack::Vector{Int}
    vis::Vector{Bool}
end

"""Multi-partition bit-plane Fitch cache summing exact parsimony attachment deltas across partitions."""
struct MultiPartitionFitchCache <: AbstractFitchAttachCache
    parts::Vector{AbstractFitchAttachCache}
end

function build_general_bitplane_fitch_cache(aln::SiteAlignment, tr::TimeTree)
    ns = nstates(aln.alphabet)
    nt = ntips(tr); ntot = ntotal_nodes(tr)
    np = npatterns(aln); nchunks = cld(np, 64)
    rem = np % 64
    last_mask = rem == 0 ? typemax(UInt64) : ((UInt64(1) << rem) - UInt64(1))
    d = zeros(UInt64, ns, nchunks, ntot)
    u = zeros(UInt64, ns, nchunks, ntot)
    name_to_row = Dict{String, Int}(nm => i for (i, nm) in enumerate(aln.taxa))
    for tip in 1:nt
        row = name_to_row[tr.tip_labels[tip]]
        tp = aln.patterns.tip_partials[row]
        @inbounds for p in 1:np
            c = ((p - 1) >>> 6) + 1
            bit = UInt64(1) << ((p - 1) & 63)
            any_pos = false
            for s in 1:ns
                if tp[s, p] > 0.0
                    d[s, c, tip] |= bit
                    any_pos = true
                end
            end
            if !any_pos
                for s in 1:ns
                    d[s, c, tip] |= bit
                end
            end
        end
    end
    return GeneralBitPlaneFitchCache(ns, nchunks, np, last_mask, copy(aln.patterns.weights), d, u, zeros(UInt64, ns), Int[], falses(ntot))
end

function build_fitch_attach_cache(aln::SiteAlignment, tr::TimeTree)::AbstractFitchAttachCache
    if aln.alphabet isa DNAAlphabet
        return build_bitplane_fitch_cache(aln, tr)
    else
        return build_general_bitplane_fitch_cache(aln, tr)
    end
end

function build_fitch_attach_cache(alns::AbstractVector{<:SiteAlignment}, tr::TimeTree)::AbstractFitchAttachCache
    length(alns) == 1 && return build_fitch_attach_cache(alns[1], tr)
    return MultiPartitionFitchCache(AbstractFitchAttachCache[build_fitch_attach_cache(a, tr) for a in alns])
end

function _bitplane_fitch_down!(fc::GeneralBitPlaneFitchCache, tr::TimeTree, root_v::Int, skip_p::Int, repl_s::Int)
    nt = ntips(tr); nc = fc.nchunks; ns = fc.ns
    d = fc.d; inter = fc.inter; st = fc.stack; vis = fc.vis
    empty!(st); push!(st, root_v); vis[root_v] = false
    @inbounds while !isempty(st)
        v = st[end]
        if vis[v]
            pop!(st)
            if v > nt
                ch = tr.children[v]
                c1 = ch[1] == skip_p ? repl_s : ch[1]
                c2 = ch[2] == skip_p ? repl_s : ch[2]
                for c in 1:nc
                    hi = UInt64(0)
                    for s in 1:ns
                        iv = d[s, c, c1] & d[s, c, c2]
                        inter[s] = iv
                        hi |= iv
                    end
                    nhi = ~hi
                    for s in 1:ns
                        d[s, c, v] = inter[s] | ((d[s, c, c1] | d[s, c, c2]) & nhi)
                    end
                end
            end
        else
            vis[v] = true
            if v > nt
                ch = tr.children[v]
                c1 = ch[1] == skip_p ? repl_s : ch[1]
                c2 = ch[2] == skip_p ? repl_s : ch[2]
                push!(st, c1); vis[c1] = false
                push!(st, c2); vis[c2] = false
            end
        end
    end
end

function _bitplane_fitch_up!(fc::GeneralBitPlaneFitchCache, tr::TimeTree, r_pruned::Int, skip_p::Int, repl_s::Int)
    nt = ntips(tr); nc = fc.nchunks; ns = fc.ns
    d = fc.d; u = fc.u; inter = fc.inter; st = fc.stack
    empty!(st)
    r_pruned <= nt && return
    ch_r = tr.children[r_pruned]
    rc1 = ch_r[1] == skip_p ? repl_s : ch_r[1]
    rc2 = ch_r[2] == skip_p ? repl_s : ch_r[2]
    @inbounds for c in 1:nc, s in 1:ns
        u[s, c, rc1] = d[s, c, rc2]
        u[s, c, rc2] = d[s, c, rc1]
    end
    rc1 > nt && push!(st, rc1)
    rc2 > nt && push!(st, rc2)
    @inbounds while !isempty(st)
        v = pop!(st)
        ch = tr.children[v]
        c1 = ch[1] == skip_p ? repl_s : ch[1]
        c2 = ch[2] == skip_p ? repl_s : ch[2]
        for c in 1:nc
            hi1 = UInt64(0)
            for s in 1:ns
                iv = u[s, c, v] & d[s, c, c2]
                inter[s] = iv; hi1 |= iv
            end
            nhi1 = ~hi1
            for s in 1:ns
                u[s, c, c1] = inter[s] | ((u[s, c, v] | d[s, c, c2]) & nhi1)
            end
            hi2 = UInt64(0)
            for s in 1:ns
                iv = u[s, c, v] & d[s, c, c1]
                inter[s] = iv; hi2 |= iv
            end
            nhi2 = ~hi2
            for s in 1:ns
                u[s, c, c2] = inter[s] | ((u[s, c, v] | d[s, c, c1]) & nhi2)
            end
        end
        c1 > nt && push!(st, c1)
        c2 > nt && push!(st, c2)
    end
end

function _bitplane_fitch_attach_delta(fc::GeneralBitPlaneFitchCache, u_node::Int, v::Int, is_root_edge::Bool)::Float64
    nc = fc.nchunks; ns = fc.ns
    d = fc.d; u = fc.u; inter = fc.inter; w = fc.weights; lm = fc.last_mask
    score = 0.0
    @inbounds for c in 1:nc
        cmask = (c == nc) ? lm : typemax(UInt64)
        hit = UInt64(0)
        if is_root_edge
            for s in 1:ns
                hit |= d[s, c, v] & d[s, c, u_node]
            end
        else
            hi = UInt64(0)
            for s in 1:ns
                iv = d[s, c, v] & u[s, c, v]
                inter[s] = iv; hi |= iv
            end
            nhi = ~hi
            for s in 1:ns
                mv = inter[s] | ((d[s, c, v] | u[s, c, v]) & nhi)
                hit |= mv & d[s, c, u_node]
            end
        end
        diff = (~hit) & cmask
        if diff != UInt64(0)
            base = (c - 1) << 6
            while diff != UInt64(0)
                b = trailing_zeros(diff)
                score += w[base + b + 1]
                diff &= diff - UInt64(1)
            end
        end
    end
    return score
end

function _bitplane_fitch_down!(fc::MultiPartitionFitchCache, tr::TimeTree, root_v::Int, skip_p::Int, repl_s::Int)
    for part in fc.parts
        _bitplane_fitch_down!(part, tr, root_v, skip_p, repl_s)
    end
end
function _bitplane_fitch_up!(fc::MultiPartitionFitchCache, tr::TimeTree, r_pruned::Int, skip_p::Int, repl_s::Int)
    for part in fc.parts
        _bitplane_fitch_up!(part, tr, r_pruned, skip_p, repl_s)
    end
end
function _bitplane_fitch_attach_delta(fc::MultiPartitionFitchCache, u_node::Int, v::Int, is_root_edge::Bool)::Float64
    s = 0.0
    for part in fc.parts
        s += _bitplane_fitch_attach_delta(part, u_node, v, is_root_edge)
    end
    return s
end

function build_bitplane_fitch_cache(aln::SiteAlignment{DNAAlphabet}, tr::TimeTree)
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
    mA = zeros(UInt64, nchunks, ntot); mC = zeros(UInt64, nchunks, ntot)
    mG = zeros(UInt64, nchunks, ntot); mT = zeros(UInt64, nchunks, ntot)

    pdA = zeros(UInt64, nchunks, ntot); pdC = zeros(UInt64, nchunks, ntot)
    pdG = zeros(UInt64, nchunks, ntot); pdT = zeros(UInt64, nchunks, ntot)
    puA = zeros(UInt64, nchunks, ntot); puC = zeros(UInt64, nchunks, ntot)
    puG = zeros(UInt64, nchunks, ntot); puT = zeros(UInt64, nchunks, ntot)
    pmA = zeros(UInt64, nchunks, ntot); pmC = zeros(UInt64, nchunks, ntot)
    pmG = zeros(UInt64, nchunks, ntot); pmT = zeros(UInt64, nchunks, ntot)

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
        dA, dC, dG, dT, uA, uC, uG, uT, mA, mC, mG, mT,
        pdA, pdC, pdG, pdT, puA, puC, puG, puT, pmA, pmC, pmG, pmT,
        zeros(Int, ntot), zeros(Int, ntot), 0, falses(ntot), falses(ntot),
        zeros(Int32, ntot), zeros(Int32, ntot), zeros(Int32, ntot), zeros(Int32, ntot),
        Int32(0), false, Int[], falses(ntot)
    )
end

@inline function _fitch_next_stamp!(fc::BitPlaneFitchCache)::Int32
    st = fc.cur_stamp + Int32(1)
    if st <= Int32(0)
        fill!(fc.pd_stamp, Int32(0))
        fill!(fc.pu_stamp, Int32(0))
        fill!(fc.pm_stamp, Int32(0))
        fill!(fc.on_path_stamp, Int32(0))
        st = Int32(1)
    end
    fc.cur_stamp = st
    return st
end

"""Incrementally synchronize unpruned `(d, u, m)` bit-planes for `tr`, doing ZERO bit-plane work on unchanged subtrees."""
function _fitch_sync_unpruned!(fc::BitPlaneFitchCache, tr::TimeTree)
    nt = ntips(tr); nc = fc.nchunks
    r = root_node(tr)
    dA = fc.dA; dC = fc.dC; dG = fc.dG; dT = fc.dT
    uA = fc.uA; uC = fc.uC; uG = fc.uG; uT = fc.uT
    mA = fc.mA; mC = fc.mC; mG = fc.mG; mT = fc.mT
    lc1 = fc.last_c1; lc2 = fc.last_c2
    ndirty = fc.node_dirty; udirty = fc.u_dirty
    st = fc.stack; vis = fc.vis

    # 1. Incremental postorder down-pass
    any_topo_dirty = (r != fc.last_root)
    empty!(st); push!(st, r); vis[r] = false
    @inbounds while !isempty(st)
        v = st[end]
        if vis[v]
            pop!(st)
            if v <= nt
                ndirty[v] = false
            else
                ch = tr.children[v]
                c1 = ch[1]; c2 = ch[2]
                if c1 != lc1[v] || c2 != lc2[v] || ndirty[c1] || ndirty[c2]
                    ndirty[v] = true
                    any_topo_dirty = true
                    for c in 1:nc
                        oA, oC, oG, oT = _fitch_combine_64(dA[c, c1], dC[c, c1], dG[c, c1], dT[c, c1],
                                                           dA[c, c2], dC[c, c2], dG[c, c2], dT[c, c2])
                        dA[c, v] = oA; dC[c, v] = oC; dG[c, v] = oG; dT[c, v] = oT
                    end
                    lc1[v] = c1; lc2[v] = c2
                else
                    ndirty[v] = false
                end
            end
        else
            vis[v] = true
            if v > nt
                ch = tr.children[v]
                c1 = ch[1]; c2 = ch[2]
                push!(st, c1); vis[c1] = false
                push!(st, c2); vis[c2] = false
            end
        end
    end

    !any_topo_dirty && return nothing

    # 2. Incremental preorder up-pass + precomputed combined edge bit-planes `m = combine(d, u)`
    full_reset = (r != fc.last_root)
    fc.last_root = r
    r <= nt && return nothing

    empty!(st)
    ch_r = tr.children[r]
    rc1 = ch_r[1]; rc2 = ch_r[2]
    if full_reset || ndirty[r] || ndirty[rc2]
        chg1 = false
        @inbounds for c in 1:nc
            nA = dA[c, rc2]; nC = dC[c, rc2]; nG = dG[c, rc2]; nT = dT[c, rc2]
            if full_reset || nA != uA[c, rc1] || nC != uC[c, rc1] || nG != uG[c, rc1] || nT != uT[c, rc1]
                uA[c, rc1] = nA; uC[c, rc1] = nC; uG[c, rc1] = nG; uT[c, rc1] = nT
                chg1 = true
            end
        end
        udirty[rc1] = chg1
    else
        udirty[rc1] = false
    end
    if full_reset || ndirty[r] || ndirty[rc1]
        chg2 = false
        @inbounds for c in 1:nc
            nA = dA[c, rc1]; nC = dC[c, rc1]; nG = dG[c, rc1]; nT = dT[c, rc1]
            if full_reset || nA != uA[c, rc2] || nC != uC[c, rc2] || nG != uG[c, rc2] || nT != uT[c, rc2]
                uA[c, rc2] = nA; uC[c, rc2] = nC; uG[c, rc2] = nG; uT[c, rc2] = nT
                chg2 = true
            end
        end
        udirty[rc2] = chg2
    else
        udirty[rc2] = false
    end

    if full_reset || udirty[rc1] || ndirty[rc1]
        @inbounds for c in 1:nc
            oA, oC, oG, oT = _fitch_combine_64(dA[c, rc1], dC[c, rc1], dG[c, rc1], dT[c, rc1],
                                               uA[c, rc1], uC[c, rc1], uG[c, rc1], uT[c, rc1])
            mA[c, rc1] = oA; mC[c, rc1] = oC; mG[c, rc1] = oG; mT[c, rc1] = oT
        end
        rc1 > nt && push!(st, rc1)
    end
    if full_reset || udirty[rc2] || ndirty[rc2]
        @inbounds for c in 1:nc
            oA, oC, oG, oT = _fitch_combine_64(dA[c, rc2], dC[c, rc2], dG[c, rc2], dT[c, rc2],
                                               uA[c, rc2], uC[c, rc2], uG[c, rc2], uT[c, rc2])
            mA[c, rc2] = oA; mC[c, rc2] = oC; mG[c, rc2] = oG; mT[c, rc2] = oT
        end
        rc2 > nt && push!(st, rc2)
    end

    @inbounds while !isempty(st)
        v = pop!(st)
        ch = tr.children[v]
        c1 = ch[1]; c2 = ch[2]
        uv = udirty[v] || full_reset
        dv = ndirty[v] || full_reset

        if uv || dv || ndirty[c2]
            chg1 = false
            for c in 1:nc
                oA, oC, oG, oT = _fitch_combine_64(uA[c, v], uC[c, v], uG[c, v], uT[c, v],
                                                   dA[c, c2], dC[c, c2], dG[c, c2], dT[c, c2])
                if full_reset || oA != uA[c, c1] || oC != uC[c, c1] || oG != uG[c, c1] || oT != uT[c, c1]
                    uA[c, c1] = oA; uC[c, c1] = oC; uG[c, c1] = oG; uT[c, c1] = oT
                    chg1 = true
                end
            end
            udirty[c1] = chg1
        else
            udirty[c1] = false
        end
        if full_reset || udirty[c1] || ndirty[c1]
            for c in 1:nc
                oA, oC, oG, oT = _fitch_combine_64(dA[c, c1], dC[c, c1], dG[c, c1], dT[c, c1],
                                                   uA[c, c1], uC[c, c1], uG[c, c1], uT[c, c1])
                mA[c, c1] = oA; mC[c, c1] = oC; mG[c, c1] = oG; mT[c, c1] = oT
            end
            c1 > nt && push!(st, c1)
        end

        if uv || dv || ndirty[c1]
            chg2 = false
            for c in 1:nc
                oA, oC, oG, oT = _fitch_combine_64(uA[c, v], uC[c, v], uG[c, v], uT[c, v],
                                                   dA[c, c1], dC[c, c1], dG[c, c1], dT[c, c1])
                if full_reset || oA != uA[c, c2] || oC != uC[c, c2] || oG != uG[c, c2] || oT != uT[c, c2]
                    uA[c, c2] = oA; uC[c, c2] = oC; uG[c, c2] = oG; uT[c, c2] = oT
                    chg2 = true
                end
            end
            udirty[c2] = chg2
        else
            udirty[c2] = false
        end
        if full_reset || udirty[c2] || ndirty[c2]
            for c in 1:nc
                oA, oC, oG, oT = _fitch_combine_64(dA[c, c2], dC[c, c2], dG[c, c2], dT[c, c2],
                                                   uA[c, c2], uC[c, c2], uG[c, c2], uT[c, c2])
                mA[c, c2] = oA; mC[c, c2] = oC; mG[c, c2] = oG; mT[c, c2] = oT
            end
            c2 > nt && push!(st, c2)
        end
    end
    return nothing
end

"""Prepare exact pruned-tree `T \\ u` Fitch overlay for `(u, p, s, r_pruned)` touching ONLY changed nodes!"""
function _fitch_prepare_pruned!(fc::BitPlaneFitchCache, tr::TimeTree, u::Int, p::Int, s::Int, r_pruned::Int)
    _fitch_sync_unpruned!(fc, tr)
    nt = ntips(tr); nc = fc.nchunks
    dA = fc.dA; dC = fc.dC; dG = fc.dG; dT = fc.dT
    uA = fc.uA; uC = fc.uC; uG = fc.uG; uT = fc.uT
    pdA = fc.pdA; pdC = fc.pdC; pdG = fc.pdG; pdT = fc.pdT
    puA = fc.puA; puC = fc.puC; puG = fc.puG; puT = fc.puT
    pmA = fc.pmA; pmC = fc.pmC; pmG = fc.pmG; pmT = fc.pmT
    pd_st = fc.pd_stamp; pu_st = fc.pu_stamp; pm_st = fc.pm_stamp; op_st = fc.on_path_stamp
    st = _fitch_next_stamp!(fc)
    fc.use_overlay = true
    stk = fc.stack
    empty!(stk)

    if p == root_node(tr)
        r_pruned <= nt && return nothing
        ch_s = tr.children[r_pruned]
        sc1 = ch_s[1]; sc2 = ch_s[2]
        @inbounds begin
            chg1 = false
            for c in 1:nc
                nA = dA[c, sc2]; nC = dC[c, sc2]; nG = dG[c, sc2]; nT = dT[c, sc2]
                puA[c, sc1] = nA; puC[c, sc1] = nC; puG[c, sc1] = nG; puT[c, sc1] = nT
                if nA != uA[c, sc1] || nC != uC[c, sc1] || nG != uG[c, sc1] || nT != uT[c, sc1]
                    chg1 = true
                end
            end
            if chg1
                pu_st[sc1] = st; pm_st[sc1] = st
                for c in 1:nc
                    oA, oC, oG, oT = _fitch_combine_64(dA[c, sc1], dC[c, sc1], dG[c, sc1], dT[c, sc1],
                                                       puA[c, sc1], puC[c, sc1], puG[c, sc1], puT[c, sc1])
                    pmA[c, sc1] = oA; pmC[c, sc1] = oC; pmG[c, sc1] = oG; pmT[c, sc1] = oT
                end
                sc1 > nt && push!(stk, sc1)
            end
            chg2 = false
            for c in 1:nc
                nA = dA[c, sc1]; nC = dC[c, sc1]; nG = dG[c, sc1]; nT = dT[c, sc1]
                puA[c, sc2] = nA; puC[c, sc2] = nC; puG[c, sc2] = nG; puT[c, sc2] = nT
                if nA != uA[c, sc2] || nC != uC[c, sc2] || nG != uG[c, sc2] || nT != uT[c, sc2]
                    chg2 = true
                end
            end
            if chg2
                pu_st[sc2] = st; pm_st[sc2] = st
                for c in 1:nc
                    oA, oC, oG, oT = _fitch_combine_64(dA[c, sc2], dC[c, sc2], dG[c, sc2], dT[c, sc2],
                                                       puA[c, sc2], puC[c, sc2], puG[c, sc2], puT[c, sc2])
                    pmA[c, sc2] = oA; pmC[c, sc2] = oC; pmG[c, sc2] = oG; pmT[c, sc2] = oT
                end
                sc2 > nt && push!(stk, sc2)
            end
        end
    else
        gp = tr.parent[p]
        prev_orig = p
        prev_eff = s
        prev_is_pd = false
        top_changed = 0
        a = gp
        @inbounds while a != 0
            op_st[a] = st
            ch = tr.children[a]
            c1 = ch[1]; c2 = ch[2]
            if c1 == prev_orig
                a1 = prev_eff; pd1 = prev_is_pd
                a2 = c2;       pd2 = false
            else
                a1 = c1;       pd1 = false
                a2 = prev_eff; pd2 = prev_is_pd
            end
            src1A = pd1 ? pdA : dA; src1C = pd1 ? pdC : dC; src1G = pd1 ? pdG : dG; src1T = pd1 ? pdT : dT
            src2A = pd2 ? pdA : dA; src2C = pd2 ? pdC : dC; src2G = pd2 ? pdG : dG; src2T = pd2 ? pdT : dT
            diff_a = false
            for c in 1:nc
                oA, oC, oG, oT = _fitch_combine_64(src1A[c, a1], src1C[c, a1], src1G[c, a1], src1T[c, a1],
                                                   src2A[c, a2], src2C[c, a2], src2G[c, a2], src2T[c, a2])
                pdA[c, a] = oA; pdC[c, a] = oC; pdG[c, a] = oG; pdT[c, a] = oT
                if oA != dA[c, a] || oC != dC[c, a] || oG != dG[c, a] || oT != dT[c, a]
                    diff_a = true
                end
            end
            if diff_a
                pd_st[a] = st
                top_changed = a
                prev_orig = a
                prev_eff = a
                prev_is_pd = true
                a = tr.parent[a]
            else
                break
            end
        end

        seed = if top_changed == 0
            gp
        else
            pt = tr.parent[top_changed]
            pt == 0 ? top_changed : pt
        end
        if seed == r_pruned
            ch_r = tr.children[r_pruned]
            rc1 = ch_r[1] == p ? s : ch_r[1]
            rc2 = ch_r[2] == p ? s : ch_r[2]
            @inbounds begin
                d2_pd = (pd_st[rc2] == st)
                s2A = d2_pd ? pdA : dA; s2C = d2_pd ? pdC : dC; s2G = d2_pd ? pdG : dG; s2T = d2_pd ? pdT : dT
                chg1 = false
                for c in 1:nc
                    nA = s2A[c, rc2]; nC = s2C[c, rc2]; nG = s2G[c, rc2]; nT = s2T[c, rc2]
                    puA[c, rc1] = nA; puC[c, rc1] = nC; puG[c, rc1] = nG; puT[c, rc1] = nT
                    if nA != uA[c, rc1] || nC != uC[c, rc1] || nG != uG[c, rc1] || nT != uT[c, rc1]
                        chg1 = true
                    end
                end
                d1_pd = (pd_st[rc1] == st)
                s1A = d1_pd ? pdA : dA; s1C = d1_pd ? pdC : dC; s1G = d1_pd ? pdG : dG; s1T = d1_pd ? pdT : dT
                if chg1 || d1_pd
                    chg1 && (pu_st[rc1] = st)
                    pm_st[rc1] = st
                    for c in 1:nc
                        oA, oC, oG, oT = _fitch_combine_64(s1A[c, rc1], s1C[c, rc1], s1G[c, rc1], s1T[c, rc1],
                                                           puA[c, rc1], puC[c, rc1], puG[c, rc1], puT[c, rc1])
                        pmA[c, rc1] = oA; pmC[c, rc1] = oC; pmG[c, rc1] = oG; pmT[c, rc1] = oT
                    end
                end
                (rc1 > nt && (chg1 || op_st[rc1] == st)) && push!(stk, rc1)

                chg2 = false
                for c in 1:nc
                    nA = s1A[c, rc1]; nC = s1C[c, rc1]; nG = s1G[c, rc1]; nT = s1T[c, rc1]
                    puA[c, rc2] = nA; puC[c, rc2] = nC; puG[c, rc2] = nG; puT[c, rc2] = nT
                    if nA != uA[c, rc2] || nC != uC[c, rc2] || nG != uG[c, rc2] || nT != uT[c, rc2]
                        chg2 = true
                    end
                end
                if chg2 || d2_pd
                    chg2 && (pu_st[rc2] = st)
                    pm_st[rc2] = st
                    for c in 1:nc
                        oA, oC, oG, oT = _fitch_combine_64(s2A[c, rc2], s2C[c, rc2], s2G[c, rc2], s2T[c, rc2],
                                                           puA[c, rc2], puC[c, rc2], puG[c, rc2], puT[c, rc2])
                        pmA[c, rc2] = oA; pmC[c, rc2] = oC; pmG[c, rc2] = oG; pmT[c, rc2] = oT
                    end
                end
                (rc2 > nt && (chg2 || op_st[rc2] == st)) && push!(stk, rc2)
            end
        else
            push!(stk, seed)
        end
    end

    @inbounds while !isempty(stk)
        v = pop!(stk)
        ch = tr.children[v]
        c1 = ch[1] == p ? s : ch[1]
        c2 = ch[2] == p ? s : ch[2]
        uv_pu = (pu_st[v] == st)
        uvA = uv_pu ? puA : uA; uvC = uv_pu ? puC : uC; uvG = uv_pu ? puG : uG; uvT = uv_pu ? puT : uT
        d1_pd = (pd_st[c1] == st)
        d2_pd = (pd_st[c2] == st)
        d1A = d1_pd ? pdA : dA; d1C = d1_pd ? pdC : dC; d1G = d1_pd ? pdG : dG; d1T = d1_pd ? pdT : dT
        d2A = d2_pd ? pdA : dA; d2C = d2_pd ? pdC : dC; d2G = d2_pd ? pdG : dG; d2T = d2_pd ? pdT : dT

        chg1 = false
        for c in 1:nc
            oA, oC, oG, oT = _fitch_combine_64(uvA[c, v], uvC[c, v], uvG[c, v], uvT[c, v],
                                               d2A[c, c2], d2C[c, c2], d2G[c, c2], d2T[c, c2])
            puA[c, c1] = oA; puC[c, c1] = oC; puG[c, c1] = oG; puT[c, c1] = oT
            if oA != uA[c, c1] || oC != uC[c, c1] || oG != uG[c, c1] || oT != uT[c, c1]
                chg1 = true
            end
        end
        if chg1 || d1_pd
            chg1 && (pu_st[c1] = st)
            pm_st[c1] = st
            for c in 1:nc
                oA, oC, oG, oT = _fitch_combine_64(d1A[c, c1], d1C[c, c1], d1G[c, c1], d1T[c, c1],
                                                   puA[c, c1], puC[c, c1], puG[c, c1], puT[c, c1])
                pmA[c, c1] = oA; pmC[c, c1] = oC; pmG[c, c1] = oG; pmT[c, c1] = oT
            end
        end
        (c1 > nt && (chg1 || op_st[c1] == st)) && push!(stk, c1)

        chg2 = false
        for c in 1:nc
            oA, oC, oG, oT = _fitch_combine_64(uvA[c, v], uvC[c, v], uvG[c, v], uvT[c, v],
                                               d1A[c, c1], d1C[c, c1], d1G[c, c1], d1T[c, c1])
            puA[c, c2] = oA; puC[c, c2] = oC; puG[c, c2] = oG; puT[c, c2] = oT
            if oA != uA[c, c2] || oC != uC[c, c2] || oG != uG[c, c2] || oT != uT[c, c2]
                chg2 = true
            end
        end
        if chg2 || d2_pd
            chg2 && (pu_st[c2] = st)
            pm_st[c2] = st
            for c in 1:nc
                oA, oC, oG, oT = _fitch_combine_64(d2A[c, c2], d2C[c, c2], d2G[c, c2], d2T[c, c2],
                                                   puA[c, c2], puC[c, c2], puG[c, c2], puT[c, c2])
                pmA[c, c2] = oA; pmC[c, c2] = oC; pmG[c, c2] = oG; pmT[c, c2] = oT
            end
        end
        (c2 > nt && (chg2 || op_st[c2] == st)) && push!(stk, c2)
    end
    return nothing
end

function _fitch_prepare_pruned!(fc::AbstractFitchAttachCache, tr::TimeTree, u::Int, p::Int, s::Int, r_pruned::Int)
    _bitplane_fitch_down!(fc, tr, u, 0, 0)
    _bitplane_fitch_down!(fc, tr, r_pruned, p, s)
    _bitplane_fitch_up!(fc, tr, r_pruned, p, s)
    return nothing
end

@inline function _fitch_combine_64(aA::UInt64, aC::UInt64, aG::UInt64, aT::UInt64,
                                   bA::UInt64, bC::UInt64, bG::UInt64, bT::UInt64)
    iA = aA & bA; iC = aC & bC; iG = aG & bG; iT = aT & bT
    nhi = ~(iA | iC | iG | iT)
    return (iA | ((aA | bA) & nhi),
            iC | ((aC | bC) & nhi),
            iG | ((aG | bG) & nhi),
            iT | ((aT | bT) & nhi))
end

function _bitplane_fitch_down!(fc::BitPlaneFitchCache, tr::TimeTree, root_v::Int, skip_p::Int, repl_s::Int)
    fc.use_overlay = false
    fc.last_root = 0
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
                c1 = ch[1] == skip_p ? repl_s : ch[1]
                c2 = ch[2] == skip_p ? repl_s : ch[2]
                for c in 1:nc
                    oA, oC, oG, oT = _fitch_combine_64(dA[c, c1], dC[c, c1], dG[c, c1], dT[c, c1],
                                                       dA[c, c2], dC[c, c2], dG[c, c2], dT[c, c2])
                    dA[c, v] = oA; dC[c, v] = oC; dG[c, v] = oG; dT[c, v] = oT
                end
            end
        else
            vis[v] = true
            if v > nt
                ch = tr.children[v]
                c1 = ch[1] == skip_p ? repl_s : ch[1]
                c2 = ch[2] == skip_p ? repl_s : ch[2]
                push!(st, c1); vis[c1] = false
                push!(st, c2); vis[c2] = false
            end
        end
    end
end

function _bitplane_fitch_up!(fc::BitPlaneFitchCache, tr::TimeTree, r_pruned::Int, skip_p::Int, repl_s::Int)
    nt = ntips(tr); nc = fc.nchunks
    dA = fc.dA; dC = fc.dC; dG = fc.dG; dT = fc.dT
    uA = fc.uA; uC = fc.uC; uG = fc.uG; uT = fc.uT
    st = fc.stack
    empty!(st)
    r_pruned <= nt && return
    ch_r = tr.children[r_pruned]
    rc1 = ch_r[1] == skip_p ? repl_s : ch_r[1]
    rc2 = ch_r[2] == skip_p ? repl_s : ch_r[2]
    @inbounds for c in 1:nc
        uA[c, rc1] = dA[c, rc2]; uC[c, rc1] = dC[c, rc2]; uG[c, rc1] = dG[c, rc2]; uT[c, rc1] = dT[c, rc2]
        uA[c, rc2] = dA[c, rc1]; uC[c, rc2] = dC[c, rc1]; uG[c, rc2] = dG[c, rc1]; uT[c, rc2] = dT[c, rc1]
    end
    rc1 > nt && push!(st, rc1)
    rc2 > nt && push!(st, rc2)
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

function _bitplane_fitch_attach_delta(fc::BitPlaneFitchCache, u::Int, v::Int, is_root_edge::Bool)::Float64
    nc = fc.nchunks
    dA = fc.dA; dC = fc.dC; dG = fc.dG; dT = fc.dT
    w = fc.weights
    um = fc.unit_mask; num = fc.nonunit_mask
    unit_cnt = 0
    score = 0.0
    if fc.use_overlay
        st = fc.cur_stamp
        if is_root_edge
            use_pd = (fc.pd_stamp[v] == st)
            sA = use_pd ? fc.pdA : dA; sC = use_pd ? fc.pdC : dC
            sG = use_pd ? fc.pdG : dG; sT = use_pd ? fc.pdT : dT
        else
            use_pm = (fc.pm_stamp[v] == st)
            sA = use_pm ? fc.pmA : fc.mA; sC = use_pm ? fc.pmC : fc.mC
            sG = use_pm ? fc.pmG : fc.mG; sT = use_pm ? fc.pmT : fc.mT
        end
        @inbounds for c in 1:nc
            diff = ~((sA[c, v] & dA[c, u]) | (sC[c, v] & dC[c, u]) | (sG[c, v] & dG[c, u]) | (sT[c, v] & dT[c, u]))
            ub = diff & um[c]
            ub != UInt64(0) && (unit_cnt += count_ones(ub))
            nb = diff & num[c]
            if nb != UInt64(0)
                base = (c - 1) << 6
                while nb != UInt64(0)
                    b = trailing_zeros(nb)
                    score += w[base + b + 1]
                    nb &= nb - UInt64(1)
                end
            end
        end
        return score + Float64(unit_cnt)
    end

    uA = fc.uA; uC = fc.uC; uG = fc.uG; uT = fc.uT
    @inbounds for c in 1:nc
        mA, mC, mG, mT = if is_root_edge
            (dA[c, v], dC[c, v], dG[c, v], dT[c, v])
        else
            _fitch_combine_64(dA[c, v], dC[c, v], dG[c, v], dT[c, v],
                              uA[c, v], uC[c, v], uG[c, v], uT[c, v])
        end
        diff = ~((mA & dA[c, u]) | (mC & dC[c, u]) | (mG & dG[c, u]) | (mT & dT[c, u]))
        ub = diff & um[c]
        ub != UInt64(0) && (unit_cnt += count_ones(ub))
        nb = diff & num[c]
        if nb != UInt64(0)
            base = (c - 1) << 6
            while nb != UInt64(0)
                b = trailing_zeros(nb)
                score += w[base + b + 1]
                nb &= nb - UInt64(1)
            end
        end
    end
    return score + Float64(unit_cnt)
end

"""
    LorentzSPROperator(tree_name::Symbol, aln::SiteAlignment, tree::TimeTree;
                       dim::Int = 4, K::Float64 = 1.0, beta::Float64 = 2.5,
                       eps_uniform::Float64 = 0.2,
                       zanella_k::Int = 8, zanella_prob::Float64 = 0.7, zanella_gamma::Float64 = 0.5,
                       rates_name::Union{Nothing, Symbol} = nothing,
                       weight::Float64 = 12.0, rng = MersenneTwister(42))

Exact-Hastings-ratio non-local SPR operator on `TimeTree` guided by Lorentz
hyperboloid proximity `w_v = exp(-beta * d_L(z_u, z_v))` of clade Einstein midpoints.
When `zanella_k >= 2` on DNA alignments, combines `O(N * d)` hyperbolic top-`K`
shortlisting with 64-pattern bit-plane Fitch parsimony Zanella reweighting (with
exact full-tree defensive fallback) to boost large-tree SPR acceptance 2–18×.
"""
mutable struct LorentzSPROperator <: AbstractPhyloOperator
    tree_name::Symbol
    Z_tips::Matrix{Float64}
    K::Float64
    beta::Float64
    eps_uniform::Float64
    weight::Float64
    stats::OperatorStats
    rates_name::Union{Nothing, Symbol}
    zanella_k::Int
    zanella_prob::Float64
    zanella_gamma::Float64
    full_fitch::Bool
    height_sigma_frac::Float64
    height_eps::Float64
    max_height_frac::Float64
    fitch_bp::Union{Nothing, AbstractFitchAttachCache}
    clade_sum::Matrix{Float64}
    z_node::Matrix{Float64}
    in_pruned::Vector{Bool}
    cand_nodes::Vector{Int}
    cand_dist::Vector{Float64}
    cand_logw::Vector{Float64}
    cand_dh::Vector{Float64}
    cand_is_root::Vector{Bool}
    top_idx::Vector{Int}
    top_logw::Vector{Float64}
    dfs_stack::Vector{Int}
    dfs_vis::Vector{Bool}
end

function LorentzSPROperator(
    tree_name::Symbol,
    Z_tips::Matrix{Float64};
    K::Float64 = 1.0,
    beta::Float64 = 2.5,
    eps_uniform::Float64 = 0.0,
    weight::Float64 = 12.0,
    rates_name::Union{Nothing, Symbol} = nothing,
    zanella_k::Int = 0,
    zanella_prob::Float64 = 0.7,
    zanella_gamma::Float64 = 0.5,
    full_fitch::Bool = false,
    height_sigma_frac::Float64 = 0.0,
    height_eps::Float64 = 0.20,
    max_height_frac::Float64 = 1.0,
    fitch_bp::Union{Nothing, AbstractFitchAttachCache} = nothing
)
    0.0 <= eps_uniform <= 1.0 || error("eps_uniform must lie in [0, 1], got $eps_uniform")
    0.0 < max_height_frac <= 1.0 || error("max_height_frac must lie in (0, 1], got $max_height_frac")
    d1, nt = size(Z_tips)
    ntot = 2 * nt - 1
    return LorentzSPROperator(
        tree_name, copy(Z_tips), K, beta, eps_uniform, weight, OperatorStats(),
        rates_name, zanella_k, zanella_prob, zanella_gamma, full_fitch, height_sigma_frac, height_eps, max_height_frac, fitch_bp,
        zeros(Float64, d1, ntot), zeros(Float64, d1, ntot), falses(ntot),
        Int[], Float64[], Float64[], Float64[], Bool[],
        Int[], Float64[], Int[], falses(ntot)
    )
end

function LorentzSPROperator(
    tree_name::Symbol,
    aln::SiteAlignment,
    tree::TimeTree;
    dim::Int = 4,
    K::Float64 = 1.0,
    beta::Float64 = 2.5,
    eps_uniform::Union{Nothing, Float64} = nothing,
    zanella_k::Int = (ntips(tree) >= 6 ? 8 : 0),
    zanella_prob::Float64 = 0.7,
    zanella_gamma::Float64 = 0.5,
    full_fitch::Bool = false,
    height_sigma_frac::Float64 = 0.0,
    height_eps::Float64 = 0.20,
    max_height_frac::Float64 = 1.0,
    rates_name::Union{Nothing, Symbol} = nothing,
    weight::Float64 = 12.0,
    rng::AbstractRNG = MersenneTwister(42)
)
    Z_aln = hyperbolic_mds(aln; dim = dim, K = K, rng = rng)
    idx_map = Dict(t => i for (i, t) in enumerate(aln.taxa))
    nt = ntips(tree)
    Z_tips = Matrix{Float64}(undef, dim + 1, nt)
    for i in 1:nt
        Z_tips[:, i] .= view(Z_aln, :, idx_map[tree.tip_labels[i]])
    end
    fbp = ((full_fitch || zanella_k >= 2) && nstates(aln.alphabet) <= 64) ? build_fitch_attach_cache(aln, tree) : nothing
    eps_eff = something(eps_uniform, fbp !== nothing ? 0.20 : 0.0)
    return LorentzSPROperator(
        tree_name, Z_tips;
        K = K, beta = beta, eps_uniform = eps_eff, weight = weight,
        rates_name = rates_name,
        zanella_k = zanella_k, zanella_prob = zanella_prob, zanella_gamma = zanella_gamma,
        full_fitch = full_fitch, height_sigma_frac = height_sigma_frac, height_eps = height_eps,
        max_height_frac = max_height_frac,
        fitch_bp = fbp
    )
end

"""
    HeightStratifiedLorentzSPROperator(tree_name, aln_or_Z, tree; max_height_frac = 0.35, kwargs...) -> LorentzSPROperator

Convenience constructor for a height-stratified locally balanced hyperbolic SPR operator
restricted to shallow recent windows `[0, max_height_frac * root_height(tree)]` (strictly
below the root). Leaves all early epidemic events above `H_cap = max_height_frac * h_root`
bit-identically untouched, enabling high-rate `PFPrefixCheckpoint` reuse (`k_reused / n_ev ≈ 0.7–0.95`)
in large-`N` joint MGP + sequence inference while preserving exact detailed balance.
"""
function HeightStratifiedLorentzSPROperator(
    tree_name::Symbol,
    aln::SiteAlignment,
    tree::TimeTree;
    max_height_frac::Float64 = 0.35,
    kwargs...
)
    0.0 < max_height_frac < 1.0 || throw(ArgumentError("HeightStratifiedLorentzSPROperator requires 0 < max_height_frac < 1, got $max_height_frac"))
    return LorentzSPROperator(tree_name, aln, tree; max_height_frac = max_height_frac, kwargs...)
end

function HeightStratifiedLorentzSPROperator(
    tree_name::Symbol,
    Z_tips::Matrix{Float64};
    max_height_frac::Float64 = 0.35,
    kwargs...
)
    0.0 < max_height_frac < 1.0 || throw(ArgumentError("HeightStratifiedLorentzSPROperator requires 0 < max_height_frac < 1, got $max_height_frac"))
    return LorentzSPROperator(tree_name, Z_tips; max_height_frac = max_height_frac, kwargs...)
end

function LorentzSPROperator(
    tree_name::Symbol,
    alns::AbstractVector{<:SiteAlignment},
    tree::TimeTree;
    dim::Int = 4,
    K::Float64 = 1.0,
    beta::Float64 = 2.5,
    eps_uniform::Union{Nothing, Float64} = nothing,
    zanella_k::Int = (ntips(tree) >= 6 ? 8 : 0),
    zanella_prob::Float64 = 0.7,
    zanella_gamma::Float64 = 0.5,
    full_fitch::Bool = false,
    height_sigma_frac::Float64 = 0.0,
    height_eps::Float64 = 0.20,
    rates_name::Union{Nothing, Symbol} = nothing,
    weight::Float64 = 12.0,
    rng::AbstractRNG = MersenneTwister(42)
)
    length(alns) == 1 && return LorentzSPROperator(
        tree_name, alns[1], tree;
        dim = dim, K = K, beta = beta, eps_uniform = eps_uniform,
        zanella_k = zanella_k, zanella_prob = zanella_prob, zanella_gamma = zanella_gamma,
        full_fitch = full_fitch, height_sigma_frac = height_sigma_frac, height_eps = height_eps,
        rates_name = rates_name, weight = weight, rng = rng
    )
    nt = ntips(tree)
    D_sum = zeros(Float64, nt, nt)
    w_tot = 0.0
    for a in alns
        w_a = Float64(nsites(a))
        Da = (a.alphabet isa DNAAlphabet && ntaxa(a) <= 256) ? bitpacked_distance_matrix(a) : pairwise_distances(a)
        idx_map = Dict(t => i for (i, t) in enumerate(a.taxa))
        perm = [idx_map[lbl] for lbl in tree.tip_labels]
        @inbounds for j in 1:nt, i in 1:nt
            D_sum[i, j] += w_a * Da[perm[i], perm[j]]
        end
        w_tot += w_a
    end
    D_sum ./= max(w_tot, 1.0)
    Z_tips = hyperbolic_mds(D_sum; dim = dim, K = K)
    fbp = ((full_fitch || zanella_k >= 2) && all(a -> nstates(a.alphabet) <= 64, alns)) ? build_fitch_attach_cache(alns, tree) : nothing
    eps_eff = something(eps_uniform, fbp !== nothing ? 0.20 : 0.0)
    return LorentzSPROperator(
        tree_name, Z_tips;
        K = K, beta = beta, eps_uniform = eps_eff, weight = weight,
        rates_name = rates_name,
        zanella_k = zanella_k, zanella_prob = zanella_prob, zanella_gamma = zanella_gamma,
        full_fitch = full_fitch, height_sigma_frac = height_sigma_frac, height_eps = height_eps,
        fitch_bp = fbp
    )
end

@inline function _norm_logcdf_diff(z_lo::Float64, z_hi::Float64)::Float64
    if z_lo <= 0.0 && z_hi >= 0.0
        return log(max(cdf(Normal(), z_hi) - cdf(Normal(), z_lo), 1e-300))
    elseif z_hi < 0.0
        return logsubexp(logcdf(Normal(), z_hi), logcdf(Normal(), z_lo))
    else
        return logsubexp(logcdf(Normal(), -z_lo), logcdf(Normal(), -z_hi))
    end
end

@inline function _focused_height_logpdf(x::Float64, mu::Float64, sigma::Float64, lo::Float64, hi::Float64, eta::Float64)::Float64
    dh = hi - lo
    z_lo = (lo - mu) / sigma
    z_hi = (hi - mu) / sigma
    log_Z = _norm_logcdf_diff(z_lo, z_hi)
    log_tn = -0.5 * ((x - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * pi) - log_Z
    return logaddexp(log(1.0 - eta) + log_tn, log(eta) - log(dh))
end

"""
    recenter_lorentz_spr!(op::LorentzSPROperator, D_pat::AbstractMatrix{<:Real}; target_diam::Float64 = 3.0)
    recenter_lorentz_spr!(op::LorentzSPROperator, trees::AbstractVector{<:TimeTree}; target_diam::Float64 = 3.0)

Re-embed `op.Z_tips` onto `H^d_K` using a posterior patristic distance matrix (or mean
patristic distances across burn-in trees), normalized to `target_diam` for clock/unit
invariance. Call once at the end of burn-in and keep `op.Z_tips` frozen during production
to preserve exact detailed balance.
"""
function recenter_lorentz_spr!(
    op::LorentzSPROperator,
    D_pat::AbstractMatrix{<:Real};
    target_diam::Float64 = 3.0
)
    d1, nt = size(op.Z_tips)
    size(D_pat) == (nt, nt) || error("D_pat must be ($nt, $nt), got $(size(D_pat))")
    d_max = maximum(D_pat)
    d_max > 1e-12 || return op
    D_scaled = (target_diam / d_max) .* Float64.(D_pat)
    Z_new = hyperbolic_mds(D_scaled; dim = d1 - 1, K = op.K, scale = 1.0)
    copyto!(op.Z_tips, Z_new)
    return op
end

function recenter_lorentz_spr!(
    op::LorentzSPROperator,
    trees::AbstractVector{<:TimeTree};
    target_diam::Float64 = 3.0
)
    isempty(trees) && return op
    nt = size(op.Z_tips, 2)
    D_sum = zeros(Float64, nt, nt)
    for tr in trees
        D_sum .+= patristic_distance_matrix(tr)
    end
    D_sum ./= length(trees)
    return recenter_lorentz_spr!(op, D_sum; target_diam = target_diam)
end

function _subtree_lorentz_midpoint!(
    out::AbstractVector{Float64},
    tr::TimeTree,
    u::Int,
    Z_tips::Matrix{Float64},
    in_pruned::Vector{Bool},
    stack::Vector{Int},
    K::Float64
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

function _pruned_tree_midpoints!(op::LorentzSPROperator, tr::TimeTree, r_pruned::Int, p::Int, s::Int)
    d1 = size(op.Z_tips, 1); nt = ntips(tr)
    cs = op.clade_sum; zn = op.z_node; stack = op.dfs_stack; vis = op.dfs_vis
    empty!(stack); push!(stack, r_pruned); vis[r_pruned] = false
    @inbounds while !isempty(stack)
        v = stack[end]
        if vis[v]
            pop!(stack)
            if v <= nt
                for k in 1:d1; val = op.Z_tips[k, v]; cs[k, v] = val; zn[k, v] = val; end
            else
                for k in 1:d1; cs[k, v] = 0.0; end
                for c in tr.children[v]
                    c_eff = (c == p) ? s : c
                    for k in 1:d1; cs[k, v] += cs[k, c_eff]; end
                end
                lorentz_einstein_midpoint!(view(zn, :, v), view(cs, :, v); K = op.K)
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

function _evaluate_tree_and_rates_incremental!(dag::ModelDAG, tree_name::Symbol, rates_name::Symbol)
    tnd = dag.nodes[tree_name]::StochasticNode
    tr = tnd.value
    tnd.logp = (tnd.last_dist isa AbstractTreePrior) ? tree_logpdf(tnd.last_dist, tr) : _eval_stochastic_logp(tnd, dag; force_full = false)
    tnd.dirty = false
    rnd = dag.nodes[rates_name]::StochasticNode
    rnd.logp = _eval_stochastic_logp(rnd, dag; force_full = false)
    rnd.dirty = false
    for dnd in dag.descendant_nodes[rates_name]
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag); dnd.dirty = false
        end
    end
    for dnd in dag.descendant_nodes[tree_name]
        if dnd isa DeterministicNode
            dnd.value = dnd.fn(dag); dnd.dirty = false
        elseif dnd isa StochasticNode
            dnd.logp = _eval_stochastic_logp(dnd, dag; force_full = false)
            dnd.dirty = false
        end
    end
    return dag
end

# Concrete function barriers eliminating dynamic dispatch on AbstractFitchAttachCache
function _fitch_score_full_barrier!(
    cand_logw::Vector{Float64},
    fc::AbstractFitchAttachCache,
    u::Int,
    cand_nodes::Vector{Int},
    cand_is_root::Vector{Bool},
    ncand::Int,
    orig_idx::Int,
    gamma::Float64
)::Float64
    max_lw = -Inf
    @inbounds for j in 1:ncand
        df = _bitplane_fitch_attach_delta(fc, u, cand_nodes[j], cand_is_root[j])
        lw = cand_logw[j] - gamma * df
        cand_logw[j] = lw
        (j != orig_idx && lw > max_lw) && (max_lw = lw)
    end
    return max_lw
end

function _fitch_score_topk_barrier!(
    top_logw::Vector{Float64},
    fc::AbstractFitchAttachCache,
    u::Int,
    top_idx::Vector{Int},
    cand_nodes::Vector{Int},
    cand_is_root::Vector{Bool},
    cand_dist::Vector{Float64},
    K_top::Int,
    pos_orig::Int,
    beta::Float64,
    gamma::Float64
)::Float64
    max_lw = -Inf
    @inbounds for m in 1:K_top
        j = top_idx[m]
        df = _bitplane_fitch_attach_delta(fc, u, cand_nodes[j], cand_is_root[j])
        lw = -beta * cand_dist[j] - gamma * df
        top_logw[m] = lw
        (m != pos_orig && lw > max_lw) && (max_lw = lw)
    end
    return max_lw
end

# Zero-alloc O(ncand + K_top^2 log ncand) exact deterministic top-K selection by (cand_dist[j], cand_nodes[j])
function _select_top_k_indices!(
    top_idx::Vector{Int},
    cand_dist::Vector{Float64},
    cand_nodes::Vector{Int},
    ncand::Int,
    K_top::Int
)
    resize!(top_idx, K_top)
    len = 0
    @inbounds for j in 1:ncand
        dj = cand_dist[j]
        nj = cand_nodes[j]
        if len < K_top
            len += 1
            pos = len
            while pos > 1
                prev = top_idx[pos - 1]
                dp = cand_dist[prev]
                if dj < dp || (dj == dp && nj < cand_nodes[prev])
                    top_idx[pos] = prev
                    pos -= 1
                else
                    break
                end
            end
            top_idx[pos] = j
        else
            worst = top_idx[K_top]
            dw = cand_dist[worst]
            if dj < dw || (dj == dw && nj < cand_nodes[worst])
                pos = K_top
                while pos > 1
                    prev = top_idx[pos - 1]
                    dp = cand_dist[prev]
                    if dj < dp || (dj == dp && nj < cand_nodes[prev])
                        top_idx[pos] = prev
                        pos -= 1
                    else
                        break
                    end
                end
                top_idx[pos] = j
            end
        end
    end
    return top_idx
end

function step_operator!(op::LorentzSPROperator, dag::ModelDAG, rng::AbstractRNG)::Bool
    op.stats.proposed += 1
    tr = dag[op.tree_name]::TimeTree
    nt = ntips(tr); ntot = ntotal_nodes(tr)
    nt >= 3 || return false
    r = root_node(tr)

    # 1. Pick random eligible non-root node u uniformly
    # When max_height_frac < 1.0, restrict to shallow window [0, H_cap] (p != r && h_p <= H_cap),
    # leaving all events above H_cap bit-identical for PFPrefixCheckpoint reuse while preserving
    # exact combinatorial invariance |E(T)| == |E(T')|!
    stratified = (op.max_height_frac < 1.0)
    H_cap = stratified ? (op.max_height_frac * tr.node_heights[r]) : Inf
    u = 0
    if stratified
        empty!(op.dfs_stack)
        @inbounds for cand_u in 1:ntot
            cand_u == r && continue
            pu = tr.parent[cand_u]
            if pu != r && tr.node_heights[pu] <= H_cap
                push!(op.dfs_stack, cand_u)
            end
        end
        isempty(op.dfs_stack) && return false
        u = op.dfs_stack[rand(rng, 1:length(op.dfs_stack))]
    else
        k_pick = rand(rng, 1:(ntot - 1))
        u = k_pick >= r ? k_pick + 1 : k_pick
    end
    p = tr.parent[u]; g = tr.parent[p]; s = sibling(tr, u)
    h_u = tr.node_heights[u]; h_p = tr.node_heights[p]
    r_pruned = (p == r) ? s : r
    h_r_pruned = tr.node_heights[r_pruned]

    # 2. Mark pruned subtree (compute hyperbolic midpoints ONLY when needed)
    need_lorentz = (op.beta != 0.0) || (!op.full_fitch && op.zanella_k >= 2)
    fill!(op.in_pruned, false)
    op.in_pruned[p] = true
    z_u = view(op.z_node, :, p)
    if need_lorentz
        _subtree_lorentz_midpoint!(z_u, tr, u, op.Z_tips, op.in_pruned, op.dfs_stack, op.K)
        _pruned_tree_midpoints!(op, tr, r_pruned, p, s)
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

    # 3. Collect all valid regraft target edges in T \ u
    empty!(op.cand_nodes); empty!(op.cand_dist); empty!(op.cand_logw); empty!(op.cand_dh); empty!(op.cand_is_root)
    h_root_base = max(h_u, h_r_pruned)
    lam_root = 1.0 / max(h_r_pruned, 0.1)

    orig_idx = 0
    @inbounds for v in 1:ntot
        op.in_pruned[v] && continue
        if v == r_pruned
            stratified && continue
            d_uv = need_lorentz ? lorentz_dist_exact(z_u, view(op.z_node, :, v); K = op.K) : 0.0
            push!(op.cand_nodes, v); push!(op.cand_dist, d_uv); push!(op.cand_logw, -op.beta * d_uv)
            push!(op.cand_dh, 0.0); push!(op.cand_is_root, true)
            (p == r) && (orig_idx = length(op.cand_nodes))
        else
            pv = tr.parent[v]
            pv_eff = (pv == p) ? g : pv
            h_hi_v = stratified ? min(tr.node_heights[pv_eff], H_cap) : tr.node_heights[pv_eff]
            dh = h_hi_v - max(h_u, tr.node_heights[v])
            if dh > 1e-12
                d_uv = need_lorentz ? lorentz_dist_exact(z_u, view(op.z_node, :, v); K = op.K) : 0.0
                push!(op.cand_nodes, v); push!(op.cand_dist, d_uv); push!(op.cand_logw, -op.beta * d_uv)
                push!(op.cand_dh, dh); push!(op.cand_is_root, false)
                (p != r && v == s) && (orig_idx = length(op.cand_nodes))
            end
        end
    end

    ncand = length(op.cand_nodes)
    (ncand >= 2 && orig_idx != 0) || return false

    # 4. Edge selection: F1 full-tree Fitch OR E3b top-K Fitch-Zanella OR full Lorentz SPR
    pick_idx = 0
    log_q_edge_fwd = 0.0
    log_q_edge_rev = 0.0

    if op.full_fitch && op.fitch_bp !== nothing
        fc = op.fitch_bp::AbstractFitchAttachCache
        _fitch_prepare_pruned!(fc, tr, u, p, s, r_pruned)
        max_lw = _fitch_score_full_barrier!(op.cand_logw, fc, u, op.cand_nodes, op.cand_is_root, ncand, orig_idx, op.zanella_gamma)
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
        log_q_edge_fwd = log(q_fwd); log_q_edge_rev = log(q_rev)
    elseif op.zanella_k >= 2 && op.fitch_bp !== nothing && rand(rng) < op.zanella_prob
        K_top = min(op.zanella_k, ncand)
        _select_top_k_indices!(op.top_idx, op.cand_dist, op.cand_nodes, ncand, K_top)

        pos_orig = 0
        @inbounds for m in 1:K_top
            if op.top_idx[m] == orig_idx; pos_orig = m; break; end
        end
        pos_orig == 0 && return false

        fc = op.fitch_bp::AbstractFitchAttachCache
        _fitch_prepare_pruned!(fc, tr, u, p, s, r_pruned)

        resize!(op.top_logw, K_top)
        max_lw = _fitch_score_topk_barrier!(op.top_logw, fc, u, op.top_idx, op.cand_nodes, op.cand_is_root, op.cand_dist, K_top, pos_orig, op.beta, op.zanella_gamma)

        sum_fwd = 0.0
        @inbounds for m in 1:K_top
            m == pos_orig && continue
            sum_fwd += exp(op.top_logw[m] - max_lw)
        end
        u_draw = rand(rng) * sum_fwd
        acc_w = 0.0; pos_pick = 0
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
        w_orig = exp(op.top_logw[pos_orig] - max_all)
        w_pick = exp(op.top_logw[pos_pick] - max_all)
        Z_fwd = Z_all - w_orig; Z_rev = Z_all - w_pick
        (Z_fwd > 0.0 && Z_rev > 0.0 && w_pick > 0.0 && w_orig > 0.0) || return false
        log_q_edge_fwd = log(w_pick) - log(Z_fwd)
        log_q_edge_rev = log(w_orig) - log(Z_rev)
    else
        max_lw = -Inf
        @inbounds for j in 1:ncand
            j == orig_idx && continue
            lw = op.cand_logw[j]; lw > max_lw && (max_lw = lw)
        end
        eps = op.eps_uniform
        if eps > 0.0 && rand(rng) < eps
            k_u = rand(rng, 1:(ncand - 1))
            pick_idx = k_u >= orig_idx ? k_u + 1 : k_u
        else
            sum_fwd = 0.0
            @inbounds for j in 1:ncand
                j == orig_idx && continue
                sum_fwd += exp(op.cand_logw[j] - max_lw)
            end
            u_draw = rand(rng) * sum_fwd
            acc_w = 0.0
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
        w_orig = exp(op.cand_logw[orig_idx] - max_all)
        w_pick = exp(op.cand_logw[pick_idx] - max_all)
        Z_fwd = Z_all - w_orig; Z_rev = Z_all - w_pick
        (Z_fwd > 0.0 && Z_rev > 0.0) || return false
        p_unif = 1.0 / (ncand - 1)
        q_fwd = (1.0 - eps) * (w_pick / Z_fwd) + eps * p_unif
        q_rev = (1.0 - eps) * (w_orig / Z_rev) + eps * p_unif
        (q_fwd > 0.0 && q_rev > 0.0) || return false
        log_q_edge_fwd = log(q_fwd)
        log_q_edge_rev = log(q_rev)
    end

    v_new = op.cand_nodes[pick_idx]
    is_new_root = op.cand_is_root[pick_idx]
    is_orig_root = op.cand_is_root[orig_idx]

    # 5. Sample new attachment height h_new & compute height-density ratio (optional F2 focused)
    h_new = 0.0; log_q_h_fwd = 0.0; log_q_h_rev = 0.0
    if !is_new_root && !is_orig_root && op.height_sigma_frac > 0.0
        sigma_h = max(op.height_sigma_frac * h_r_pruned, 1e-6)
        eta_h = op.height_eps
        h_lo_new = max(h_u, tr.node_heights[v_new])
        dh_new = op.cand_dh[pick_idx]; h_hi_new = h_lo_new + dh_new
        h_lo_orig = max(h_u, tr.node_heights[s])
        dh_orig = op.cand_dh[orig_idx]; h_hi_orig = h_lo_orig + dh_orig
        h_new = (rand(rng) < eta_h) ? (h_lo_new + rand(rng) * dh_new) : rand(rng, truncated(Normal(h_p, sigma_h), h_lo_new, h_hi_new))
        (isfinite(h_new) && h_new > h_lo_new && h_new < h_hi_new) || return false
        log_q_h_fwd = _focused_height_logpdf(h_new, h_p, sigma_h, h_lo_new, h_hi_new, eta_h)
        log_q_h_rev = _focused_height_logpdf(h_p, h_new, sigma_h, h_lo_orig, h_hi_orig, eta_h)
        (isfinite(log_q_h_fwd) && isfinite(log_q_h_rev)) || return false
    else
        if is_new_root
            ext = -log(max(rand(rng), 1e-300)) / lam_root
            h_new = h_root_base + ext
            log_q_h_fwd = log(lam_root) - lam_root * ext
        else
            h_lo_new = max(h_u, tr.node_heights[v_new])
            dh_new = op.cand_dh[pick_idx]
            h_new = h_lo_new + rand(rng) * dh_new
            log_q_h_fwd = -log(dh_new)
        end
        log_q_h_rev = if is_orig_root
            ext_old = h_p - h_root_base
            ext_old > 0.0 || return false
            log(lam_root) - lam_root * ext_old
        else
            -log(op.cand_dh[orig_idx])
        end
    end

    log_hr = (log_q_edge_rev + log_q_h_rev) - (log_q_edge_fwd + log_q_h_fwd)

    # 6. Optional exact substitution-preserving UCLN branch-rate bijection (E3a)
    do_rates = (op.rates_name !== nothing)
    rates_new = nothing
    if do_rates
        rn = op.rates_name::Symbol
        rates_old = dag[rn]::Vector{Float64}
        l_u_old = h_p - h_u; l_u_new = h_new - h_u
        (l_u_old > 1e-12 && l_u_new > 1e-12) || return false
        r_u_new = rates_old[u] * (l_u_old / l_u_new)
        (isfinite(r_u_new) && r_u_new > 0.0) || return false
        rates_new = copy(rates_old)
        rates_new[u] = r_u_new
        log_hr += log(l_u_old / l_u_new)

        if g != 0 && !is_new_root
            pv_new = tr.parent[v_new]
            l_s = h_p - tr.node_heights[s]
            l_p = tr.node_heights[g] - h_p
            l_v = tr.node_heights[pv_new] - tr.node_heights[v_new]
            l_v_new = h_new - tr.node_heights[v_new]
            l_p_new = tr.node_heights[pv_new] - h_new
            if l_s > 1e-12 && l_p > 1e-12 && l_v > 1e-12 && l_v_new > 1e-12 && l_p_new > 1e-12
                ws = l_s / (l_s + l_p); wp = 1.0 - ws
                wv_new = l_v_new / l_v; wp_new = 1.0 - wv_new
                rs = rates_old[s]; rp = rates_old[p]; rv = rates_old[v_new]
                rs_new = ws * rs + wp * rp
                denom = wv_new * rs + wp_new * rp
                (rs_new > 0.0 && denom > 0.0 && rp > 0.0 && rv > 0.0) || return false
                rp_new = rv * rp / denom
                rv_new = rv * rs / denom
                (isfinite(rp_new) && isfinite(rv_new) && rp_new > 0.0 && rv_new > 0.0) || return false
                rates_new[s] = rs_new; rates_new[p] = rp_new; rates_new[v_new] = rv_new
                log_hr += log(rs_new) - log(rv) + 2.0 * (log(rp_new) - log(rp))
            else
                return false
            end
        end
    end

    # 7. Apply SPR edit to TimeTree
    lj_old = logjoint(dag)
    checkpoint!(dag)
    if g == 0
        tr.parent[s] = 0; _remove_child!(tr.children, p, s)
    else
        _replace_child!(tr.children, g, p, s); tr.parent[s] = g; _remove_child!(tr.children, p, s)
    end
    if is_new_root
        tr.parent[p] = 0; push!(tr.children[p], v_new); tr.parent[v_new] = p
        tr.node_heights[p] = h_new
        (p != r) && _swap_node_ids!(tr, p, r)
        sync_branch_lengths!(tr); mark_all_dirty!(tr)
    else
        pv_new = tr.parent[v_new]
        _replace_child!(tr.children, pv_new, v_new, p); tr.parent[p] = pv_new
        push!(tr.children[p], v_new); tr.parent[v_new] = p
        tr.node_heights[p] = h_new
        if g == 0
            _swap_node_ids!(tr, s, r); sync_branch_lengths!(tr); mark_all_dirty!(tr)
        else
            @inbounds begin
                tr.branch_length[s] = tr.node_heights[g] - tr.node_heights[s]
                tr.branch_length[p] = tr.node_heights[pv_new] - h_new
                tr.branch_length[v_new] = h_new - tr.node_heights[v_new]
                tr.branch_length[u] = h_new - h_u
            end
            mark_dirty_to_root!(tr, p); mark_dirty_to_root!(tr, g)
        end
    end

    if !is_valid_timetree(tr)
        rollback!(dag); return false
    end

    if do_rates
        rn = op.rates_name::Symbol
        rnd = dag.nodes[rn]::StochasticNode
        rnd.value = rates_new; rnd.dirty = true
        tnd = dag.nodes[op.tree_name]::StochasticNode
        tnd.dirty = true
        _evaluate_tree_and_rates_incremental!(dag, op.tree_name, rn)
        lj_new = logjoint(dag)
        if isfinite(lj_new) && log(rand(rng)) < (lj_new - lj_old + log_hr)
            op.stats.accepted += 1; return true
        else
            rollback!(dag); return false
        end
    else
        mark_node_dirty!(dag, op.tree_name)
        acc = _mh_accept_tree!(dag, op.tree_name, lj_old, log_hr, rng)
        acc && (op.stats.accepted += 1)
        return acc
    end
end
