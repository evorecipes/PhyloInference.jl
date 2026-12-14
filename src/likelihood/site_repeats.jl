# ==============================================================================
# src/likelihood/site_repeats.jl
# Mechanism R1 (Adaptive Tree Spec §8.1; Kobert et al. 2017, MBE):
# Exact Per-Node Site-Repeat Compression (`ExactRepeatBackend`,
# `SiteRepeatLikelihoodCache`).
#
# Exploits local column repeats within every subtree: for any binary internal
# node u with children (c1, c2), all global alignment patterns p sharing the
# identical child-pattern-ID pair (id[c1][p], id[c2][p]) produce bit-identical
# conditional likelihoods and cumulative log-scales.
#
# Key engineering properties:
# - 100% Float64 exact (zero approximation; agrees with NativeBackend to < 1e-11)
# - Epoch-stamped flat direct/hash deduplication (ZERO per-move heap allocations)
# - Topology-signature caching: fixed-topology moves (heights, branches, clock,
#   substitution params) reuse existing repeat maps at ZERO table-rebuild cost!
# - Double-buffered partials, scales, AND repeat maps for O(1) MCMC rollback!
# ==============================================================================

"""
    ExactRepeatBackend(; threaded::Bool = true)

Exact Felsenstein pruning backend using per-node site-repeat compression
(Kobert et al. 2017). Produces bit-exact Float64 log-likelihoods matching
`NativeBackend` while skipping redundant contractions on locally identical
subtree columns.
"""
struct ExactRepeatBackend <: AbstractLikelihoodBackend
    threaded::Bool
end
ExactRepeatBackend(; threaded::Bool = true) = ExactRepeatBackend(threaded)

"""
    AutoBackend(; threaded::Bool = true)

Adaptive exact likelihood backend that selects between [`NativeBackend`](@ref)
and [`ExactRepeatBackend`](@ref) based on dataset dimensions `(ntips, npatterns)`
and available thread count so both high-pattern medium-taxa and large-taxa
datasets achieve peak throughput with 100% bit-exact Float64 likelihoods.
"""
struct AutoBackend <: AbstractLikelihoodBackend
    threaded::Bool
end
AutoBackend(; threaded::Bool = true) = AutoBackend(threaded)

mutable struct _NodeRepeatMap
    nuniq::Int
    is_dense::Bool
    topo_sig::UInt64
    c1::Int
    c2::Int
    pat_to_uniq::Vector{Int32} # length np: p -> q in 1:nuniq (unused when is_dense=true)
    rep_c1::Vector{Int32}      # length np (1:nuniq active): q -> child1 unique ID
    rep_c2::Vector{Int32}      # length np (1:nuniq active): q -> child2 unique ID
end

function _NodeRepeatMap(np::Int)
    return _NodeRepeatMap(0, false, UInt64(0), 0, 0, zeros(Int32, np), zeros(Int32, np), zeros(Int32, np))
end

mutable struct SiteRepeatLikelihoodCache <: AbstractLikelihoodCache
    nstates::Int
    npatterns::Int
    ncats::Int
    ntips::Int
    ntotal::Int
    weights::Vector{Float64}
    # Tip canonical repeat info (immutable for a given alignment + tree)
    tip_nuniq::Vector{Int}
    tip_pat_to_uniq::Vector{Vector{Int32}}
    tip_uniq_partials::Vector{Matrix{Float64}} # tip i: (ns × tip_nuniq[i])
    tip_uniq_state::Vector{Vector{Int32}}      # tip i: 1..ns, ns+1 for gap/N, 0 for partial ambig
    tip_is_compact::Vector{Bool}
    tip_topo_sig::Vector{UInt64}
    # Internal-node double-buffered partials & cumulative log-scales:
    # partials[u][slot] has shape (ns, np, nc), only columns 1:rmap.nuniq are computed/read!
    partials::Vector{NTuple{2, Array{Float64, 3}}}
    cum_scales::Vector{NTuple{2, Matrix{Float64}}}
    rmaps::Vector{NTuple{2, _NodeRepeatMap}}
    active_slot::Vector{Int}
    saved_slot::Vector{Int}
    rmap_slot::Vector{Int}
    saved_rmap_slot::Vector{Int}
    # Cached branch transition probability matrices P_bufs[u] (ns × (ns+1) × nc)
    P_bufs::Vector{Array{Float64, 3}}
    P_bufs_alt::Vector{Array{Float64, 3}}
    last_P_subs::Vector{Float64}
    last_P_subs_alt::Vector{Float64}
    P_dirty::BitVector
    P_swapped::Vector{Int}
    last_model_hash::UInt64
    saved_model_hash::UInt64
    # Zero-alloc epoch-stamped deduplication tables
    direct_stamp::Vector{Int32}
    direct_val::Vector{Int32}
    ht_mask::UInt64
    ht_stamp::Vector{Int32}
    ht_key::Vector{UInt64}
    ht_val::Vector{Int32}
    cur_stamp::Int32
    # Scratch buffers for pruning, hybrid dense-tier scheduling, BLAS (ns > 4), root weights, and threading
    subs_buf::Vector{Float64}
    stack_buf::Vector{Int}
    visited_buf::Vector{Bool}
    dirty_postorder::Vector{Int}
    dense_dirty::Vector{Int}
    dense_thresh::Int
    root_uniq_weights::Vector{Float64}
    root_weights_sig::UInt64
    root_weights_node::Int
    blas_in1::Matrix{Float64}  # ns × np (gathered unique child1 cols for ns > 4)
    blas_in2::Matrix{Float64}  # ns × np
    blas_msg1::Matrix{Float64} # ns × np
    blas_msg2::Matrix{Float64} # ns × np
    W_thr::Vector{Matrix{Float64}}
    local_ll::Vector{Float64}
    worker_scaled::Vector{Bool}
    any_scaled::Bool
    saved_any_scaled::Bool
    ever_scaled::Bool
    partials_valid::Bool
    saved_partials_valid::Bool
    threaded::Bool
    last_loglik::Float64
    saved_loglik::Float64
    aln::SiteAlignment
    native_grad_cache::Union{Nothing, TreeLikelihoodCache}
end

const _DIRECT_TABLE_MAX = 65_536

function SiteRepeatLikelihoodCache(
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates();
    threaded::Bool = true
)
    pats = aln.patterns
    ns = nstates(aln)
    nstates(sub_model) == ns || error("Substitution model states ($(nstates(sub_model))) != alignment states ($ns)")
    np = pats.npatterns
    nc = effective_ncategories(sub_model, rate_model)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)

    taxon_to_idx = Dict(name => i for (i, name) in enumerate(pats.taxa))
    tip_map = Vector{Int}(undef, nt)
    for i in 1:nt
        lbl = tree.tip_labels[i]
        haskey(taxon_to_idx, lbl) || error("Tree tip '$lbl' not found in alignment taxa")
        tip_map[i] = taxon_to_idx[lbl]
    end

    # Deduplicate each tip's own columns into canonical local IDs 1..tip_nuniq[i]
    tip_nuniq = Vector{Int}(undef, nt)
    tip_pat_to_uniq = Vector{Vector{Int32}}(undef, nt)
    tip_uniq_partials = Vector{Matrix{Float64}}(undef, nt)
    tip_uniq_state = Vector{Vector{Int32}}(undef, nt)
    tip_is_compact = Vector{Bool}(undef, nt)
    tip_topo_sig = Vector{UInt64}(undef, nt)

    canonical_uid = Vector{Int32}(undef, ns + 1)
    for i in 1:nt
        src = pats.tip_partials[tip_map[i]] # ns × np
        p2u = Vector{Int32}(undef, np)
        fill!(canonical_uid, Int32(0))
        col_dict = nothing
        uniq_cols = Vector{Vector{Float64}}()
        uniq_st = Int32[]
        all_compact = true
        @inbounds for p in 1:np
            n_ones = 0
            found = Int32(0)
            valid_oh = true
            for s in 1:ns
                v = src[s, p]
                if v == 1.0
                    n_ones += 1
                    found = Int32(s)
                elseif v != 0.0
                    valid_oh = false
                    break
                end
            end
            if valid_oh && (n_ones == 1 || n_ones == ns)
                c_idx = n_ones == 1 ? Int(found) : (ns + 1)
                uid = canonical_uid[c_idx]
                if uid == Int32(0)
                    uid = Int32(length(uniq_cols) + 1)
                    canonical_uid[c_idx] = uid
                    col = zeros(Float64, ns)
                    if n_ones == 1
                        col[found] = 1.0
                    else
                        fill!(col, 1.0)
                    end
                    push!(uniq_cols, col)
                    push!(uniq_st, Int32(c_idx))
                end
                p2u[p] = uid
            else
                all_compact = false
                if col_dict === nothing
                    col_dict = Dict{Vector{Float64}, Int32}()
                end
                col = Float64[src[s, p] for s in 1:ns]
                uid = get(col_dict, col, Int32(0))
                if uid == Int32(0)
                    uid = Int32(length(uniq_cols) + 1)
                    col_dict[col] = uid
                    push!(uniq_cols, col)
                    push!(uniq_st, Int32(0))
                end
                p2u[p] = uid
            end
        end
        nu = length(uniq_cols)
        mat = Matrix{Float64}(undef, ns, nu)
        for q in 1:nu, s in 1:ns
            mat[s, q] = uniq_cols[q][s]
        end
        tip_nuniq[i] = nu
        tip_pat_to_uniq[i] = p2u
        tip_uniq_partials[i] = mat
        tip_uniq_state[i] = uniq_st
        tip_is_compact[i] = all_compact
        # Unique deterministic hash per tip index
        tip_topo_sig[i] = hash(UInt64(i) * 0x9e3779b97f4a7c15)
    end

    # Allocate double-buffered internal node buffers (tip slots 1..nt hold tiny dummies)
    partials = Vector{NTuple{2, Array{Float64, 3}}}(undef, ntot)
    cum_scales = Vector{NTuple{2, Matrix{Float64}}}(undef, ntot)
    rmaps = Vector{NTuple{2, _NodeRepeatMap}}(undef, ntot)
    dummy_p = zeros(Float64, 0, 0, 0)
    dummy_s = zeros(Float64, 0, 0)
    for i in 1:nt
        partials[i] = (dummy_p, dummy_p)
        cum_scales[i] = (dummy_s, dummy_s)
        rm = _NodeRepeatMap(tip_nuniq[i], false, tip_topo_sig[i], 0, 0, tip_pat_to_uniq[i], Int32[], Int32[])
        rmaps[i] = (rm, rm)
    end
    for i in (nt + 1):ntot
        partials[i] = (Array{Float64, 3}(undef, ns, np, nc), Array{Float64, 3}(undef, ns, np, nc))
        cum_scales[i] = (zeros(Float64, np, nc), zeros(Float64, np, nc))
        rmaps[i] = (_NodeRepeatMap(np), _NodeRepeatMap(np))
    end

    P_bufs = [Array{Float64, 3}(undef, ns, ns + 1, nc) for _ in 1:ntot]
    P_bufs_alt = [Array{Float64, 3}(undef, ns, ns + 1, nc) for _ in 1:ntot]
    for u in 1:ntot, c in 1:nc, s in 1:ns
        P_bufs[u][s, ns + 1, c] = 1.0
        P_bufs_alt[u][s, ns + 1, c] = 1.0
    end

    ht_size = max(64, nextpow(2, 2 * np + 16))
    nw = max(1, Threads.nthreads())
    # Enable hybrid dense tier on 4-state multi-threaded high-pattern alignments:
    # nodes with nq >= 0.40 * np switch to contiguous global pattern order 1:np and execute
    # together with the root in a SINGLE Threads.@threads :static pattern-slice barrier!
    dense_thresh = (ns == 4 && threaded && nw > 1 && np >= 1_024) ? round(Int, 0.25 * np) : (np + 1)

    return SiteRepeatLikelihoodCache(
        ns, np, nc, nt, ntot, Float64.(pats.weights),
        tip_nuniq, tip_pat_to_uniq, tip_uniq_partials, tip_uniq_state, tip_is_compact, tip_topo_sig,
        partials, cum_scales, rmaps,
        ones(Int, ntot), ones(Int, ntot),
        ones(Int, ntot), ones(Int, ntot),
        P_bufs, P_bufs_alt, fill(-1.0, ntot), fill(-1.0, ntot), falses(ntot), sizehint!(Int[], ntot), UInt64(0), UInt64(0),
        zeros(Int32, _DIRECT_TABLE_MAX), zeros(Int32, _DIRECT_TABLE_MAX),
        UInt64(ht_size - 1), zeros(Int32, ht_size), zeros(UInt64, ht_size), zeros(Int32, ht_size),
        Int32(0),
        zeros(Float64, ntot), Vector{Int}(undef, ntot), falses(ntot), sizehint!(Int[], ntot),
        sizehint!(Int[], ntot), dense_thresh,
        zeros(Float64, np), UInt64(0), 0,
        Matrix{Float64}(undef, ns, np), Matrix{Float64}(undef, ns, np),
        Matrix{Float64}(undef, ns, np), Matrix{Float64}(undef, ns, np),
        [Matrix{Float64}(undef, ns == 4 ? 0 : ns, ns == 4 ? 0 : ns) for _ in 1:nw],
        zeros(Float64, nw), falses(nw),
        false, false, false, true, true, threaded, -Inf, -Inf,
        aln, nothing
    )
end

make_likelihood_cache(b::ExactRepeatBackend, aln::SiteAlignment, tree::AbstractPhyloTree,
                      sub_model::AbstractSubstitutionModel, rate_model::AbstractRateModel) =
    SiteRepeatLikelihoodCache(aln, tree, sub_model, rate_model; threaded=b.threaded)

function make_likelihood_cache(b::AutoBackend, aln::SiteAlignment, tree::AbstractPhyloTree,
                               sub_model::AbstractSubstitutionModel, rate_model::AbstractRateModel)
    nt = ntips(tree)
    np = npatterns(aln)
    ns = nstates(aln.alphabet)
    n_th = b.threaded ? Threads.nthreads() : 1
    # With H1 hybrid tiered caching (repeat-compressed lower subtrees + single-barrier
    # dense SIMD near the root), SiteRepeatLikelihoodCache beats NativeBackend across
    # all 4-state DNA alignments with nt > 20. Keep NativeBackend for tiny high-pattern
    # trees (nt <= 20) and non-4-state (AA/Codon) high-pattern trees where hybrid DNA
    # dense tiering is inactive.
    use_native = (ns != 4 && n_th >= 4 && nt <= 256 && np >= 1800) || (nt <= 20 && np >= 500)
    if use_native
        return TreeLikelihoodCache(aln, tree, sub_model, rate_model; threaded=b.threaded)
    else
        return SiteRepeatLikelihoodCache(aln, tree, sub_model, rate_model; threaded=b.threaded)
    end
end

@inline function _swap_P_for_write!(cache::SiteRepeatLikelihoodCache, v::Int)
    @inbounds if !cache.P_dirty[v]
        cache.P_dirty[v] = true
        push!(cache.P_swapped, v)
        cache.P_bufs[v], cache.P_bufs_alt[v] = cache.P_bufs_alt[v], cache.P_bufs[v]
        cache.last_P_subs[v], cache.last_P_subs_alt[v] = cache.last_P_subs_alt[v], cache.last_P_subs[v]
    end
    return nothing
end

function checkpoint_cache!(cache::SiteRepeatLikelihoodCache)
    copyto!(cache.saved_slot, cache.active_slot)
    copyto!(cache.saved_rmap_slot, cache.rmap_slot)
    @inbounds for v in cache.P_swapped
        cache.P_dirty[v] = false
    end
    empty!(cache.P_swapped)
    cache.saved_model_hash = cache.last_model_hash
    cache.saved_loglik = cache.last_loglik
    cache.saved_any_scaled = cache.any_scaled
    cache.saved_partials_valid = cache.partials_valid
    return cache
end

function rollback_cache!(cache::SiteRepeatLikelihoodCache)
    copyto!(cache.active_slot, cache.saved_slot)
    copyto!(cache.rmap_slot, cache.saved_rmap_slot)
    @inbounds for v in cache.P_swapped
        cache.P_bufs[v], cache.P_bufs_alt[v] = cache.P_bufs_alt[v], cache.P_bufs[v]
        cache.last_P_subs[v], cache.last_P_subs_alt[v] = cache.last_P_subs_alt[v], cache.last_P_subs[v]
        cache.P_dirty[v] = false
    end
    empty!(cache.P_swapped)
    cache.last_model_hash = cache.saved_model_hash
    cache.last_loglik = cache.saved_loglik
    cache.any_scaled = cache.saved_any_scaled
    cache.partials_valid = cache.saved_partials_valid
    return cache
end

@inline function _invalidate_cache_partials!(cache::SiteRepeatLikelihoodCache)
    cache.partials_valid = false
    return cache
end

@inline function _next_stamp!(cache::SiteRepeatLikelihoodCache)::Int32
    st = cache.cur_stamp + Int32(1)
    if st <= Int32(0)
        fill!(cache.direct_stamp, Int32(0))
        fill!(cache.ht_stamp, Int32(0))
        st = Int32(1)
    end
    cache.cur_stamp = st
    return st
end

"""
Zero-allocation O(P) site-repeat map builder for binary internal node `u` with children `(c1, c2)`.
Uses an epoch-stamped direct table when `n1 * n2 <= 65536` (cherries & lower clades)
and an epoch-stamped flat power-of-2 hash table otherwise.
"""
function _build_binary_repeat_map!(
    cache::SiteRepeatLikelihoodCache,
    dst::_NodeRepeatMap,
    id1::Vector{Int32}, n1::Int,
    id2::Vector{Int32}, n2::Int,
    c1::Int, c2::Int, sig::UInt64
)
    np = cache.npatterns
    p2u = dst.pat_to_uniq
    rc1 = dst.rep_c1
    rc2 = dst.rep_c2
    st = _next_stamp!(cache)
    nq = 0

    if Int64(n1) * Int64(n2) <= _DIRECT_TABLE_MAX
        dstamp = cache.direct_stamp
        dval = cache.direct_val
        @inbounds for p in 1:np
            a = id1[p]
            b = id2[p]
            key = (Int(a) - 1) * n2 + Int(b)
            if dstamp[key] == st
                p2u[p] = dval[key]
            else
                nq += 1
                q32 = Int32(nq)
                dstamp[key] = st
                dval[key] = q32
                rc1[nq] = a
                rc2[nq] = b
                p2u[p] = q32
            end
        end
    else
        mask = cache.ht_mask
        ht_st = cache.ht_stamp
        ht_k = cache.ht_key
        ht_v = cache.ht_val
        @inbounds for p in 1:np
            a = id1[p]
            b = id2[p]
            key = (UInt64(UInt32(a)) << 32) | UInt64(UInt32(b))
            slot = Int(((key * 0x9e3779b97f4a7c15) >> 32) & mask) + 1
            while true
                if ht_st[slot] != st
                    nq += 1
                    q32 = Int32(nq)
                    ht_st[slot] = st
                    ht_k[slot] = key
                    ht_v[slot] = q32
                    rc1[nq] = a
                    rc2[nq] = b
                    p2u[p] = q32
                    break
                elseif ht_k[slot] == key
                    p2u[p] = ht_v[slot]
                    break
                end
                slot = (slot & Int(mask)) + 1
            end
        end
    end

    dst.nuniq = nq
    dst.topo_sig = sig
    dst.c1 = c1
    dst.c2 = c2
    return nq
end

"""Ensure `rmaps[u][rmap_slot[u]]` holds the exact repeat map for `(c1, c2)`, with ZERO copying on fixed-topology moves and O(1) dense upward closure!"""
@inline function _ensure_binary_repeat_map!(
    cache::SiteRepeatLikelihoodCache,
    u::Int,
    c1::Int,
    c2::Int
)
    @inbounds begin
        rm1 = cache.rmaps[c1][cache.rmap_slot[c1]]
        rm2 = cache.rmaps[c2][cache.rmap_slot[c2]]
        sig = hash((c1, c2, rm1.topo_sig, rm2.topo_sig))

        cur_slot = cache.rmap_slot[u]
        cur = cache.rmaps[u][cur_slot]
        if cur.topo_sig == sig && cur.nuniq > 0
            return cur
        end
        new_rm_slot = 3 - cur_slot
        cache.rmap_slot[u] = new_rm_slot
        dst = cache.rmaps[u][new_rm_slot]
        if dst.topo_sig == sig && dst.nuniq > 0
            return dst
        end
        np = cache.npatterns
        dt = cache.dense_thresh
        # Upward closure: if either child is already dense (global 1:np), u is dense at O(1) cost!
        if dt <= np && (rm1.is_dense || rm2.is_dense)
            dst.is_dense = true
            dst.nuniq = np
            dst.topo_sig = sig
            dst.c1 = c1
            dst.c2 = c2
            return dst
        end
        nq = _build_binary_repeat_map!(cache, dst, rm1.pat_to_uniq, rm1.nuniq, rm2.pat_to_uniq, rm2.nuniq, c1, c2, sig)
        if nq >= dt
            dst.is_dense = true
            dst.nuniq = np
        else
            dst.is_dense = false
        end
        return dst
    end
end

# ------------------------------------------------------------------------------
# Exact Binary Contraction Kernels Over q ∈ q_lo:q_hi Unique Site Repeats
# ------------------------------------------------------------------------------

function _repeat_contract_dna4_tt!(
    out_p::Array{Float64, 3}, out_sc::Matrix{Float64},
    P1::Array{Float64, 3}, st1::Vector{Int32},
    P2::Array{Float64, 3}, st2::Vector{Int32},
    rc1::Vector{Int32}, rc2::Vector{Int32},
    q_lo::Int, q_hi::Int, nc::Int, track_scale::Bool
)::Bool
    @inbounds for c in 1:nc
        for q in q_lo:q_hi
            s1 = st1[rc1[q]]
            s2 = st2[rc2[q]]
            out_p[1, q, c] = P1[1, s1, c] * P2[1, s2, c]
            out_p[2, q, c] = P1[2, s1, c] * P2[2, s2, c]
            out_p[3, q, c] = P1[3, s1, c] * P2[3, s2, c]
            out_p[4, q, c] = P1[4, s1, c] * P2[4, s2, c]
        end
        if track_scale
            @simd for q in q_lo:q_hi
                out_sc[q, c] = 0.0
            end
        end
    end
    return false
end

function _repeat_contract_dna4_ti!(
    out_p::Array{Float64, 3}, out_sc::Matrix{Float64},
    P1::Array{Float64, 3}, st1::Vector{Int32},
    P2::Array{Float64, 3}, f2::Array{Float64, 3}, sc2::Matrix{Float64},
    rc1::Vector{Int32}, rc2::Vector{Int32},
    q_lo::Int, q_hi::Int, nc::Int, track_scale::Bool
)::Bool
    scaled_any = false
    @inbounds for c in 1:nc
        p11=P2[1,1,c]; p12=P2[1,2,c]; p13=P2[1,3,c]; p14=P2[1,4,c]
        p21=P2[2,1,c]; p22=P2[2,2,c]; p23=P2[2,3,c]; p24=P2[2,4,c]
        p31=P2[3,1,c]; p32=P2[3,2,c]; p33=P2[3,3,c]; p34=P2[3,4,c]
        p41=P2[4,1,c]; p42=P2[4,2,c]; p43=P2[4,3,c]; p44=P2[4,4,c]
        min_v = Inf
        for q in q_lo:q_hi
            s1 = st1[rc1[q]]
            q2 = rc2[q]
            x1 = f2[1, q2, c]; x2 = f2[2, q2, c]; x3 = f2[3, q2, c]; x4 = f2[4, q2, c]
            v1 = P1[1, s1, c] * muladd(p11, x1, muladd(p12, x2, muladd(p13, x3, p14 * x4)))
            v2 = P1[2, s1, c] * muladd(p21, x1, muladd(p22, x2, muladd(p23, x3, p24 * x4)))
            v3 = P1[3, s1, c] * muladd(p31, x1, muladd(p32, x2, muladd(p33, x3, p34 * x4)))
            v4 = P1[4, s1, c] * muladd(p41, x1, muladd(p42, x2, muladd(p43, x3, p44 * x4)))
            out_p[1, q, c] = v1; out_p[2, q, c] = v2; out_p[3, q, c] = v3; out_p[4, q, c] = v4
            m = max(max(v1, v2), max(v3, v4))
            min_v = ifelse(m > 0.0, min(min_v, m), min_v)
        end
        if track_scale
            for q in q_lo:q_hi
                out_sc[q, c] = sc2[rc2[q], c]
            end
        end
        if min_v < _SCALE_THRESHOLD
            for q in q_lo:q_hi
                v1 = out_p[1, q, c]; v2 = out_p[2, q, c]; v3 = out_p[3, q, c]; v4 = out_p[4, q, c]
                m = max(max(v1, v2), max(v3, v4))
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    out_p[1, q, c] = v1 * invm; out_p[2, q, c] = v2 * invm
                    out_p[3, q, c] = v3 * invm; out_p[4, q, c] = v4 * invm
                    out_sc[q, c] = (track_scale ? out_sc[q, c] : 0.0) + log(m)
                    scaled_any = true
                elseif !track_scale
                    out_sc[q, c] = 0.0
                end
            end
        end
    end
    return scaled_any
end

function _repeat_contract_dna4_ii!(
    out_p::Array{Float64, 3}, out_sc::Matrix{Float64},
    P1::Array{Float64, 3}, f1::Array{Float64, 3}, sc1::Matrix{Float64},
    P2::Array{Float64, 3}, f2::Array{Float64, 3}, sc2::Matrix{Float64},
    rc1::Vector{Int32}, rc2::Vector{Int32},
    q_lo::Int, q_hi::Int, nc::Int, track_scale::Bool
)::Bool
    scaled_any = false
    @inbounds for c in 1:nc
        a11=P1[1,1,c]; a12=P1[1,2,c]; a13=P1[1,3,c]; a14=P1[1,4,c]
        a21=P1[2,1,c]; a22=P1[2,2,c]; a23=P1[2,3,c]; a24=P1[2,4,c]
        a31=P1[3,1,c]; a32=P1[3,2,c]; a33=P1[3,3,c]; a34=P1[3,4,c]
        a41=P1[4,1,c]; a42=P1[4,2,c]; a43=P1[4,3,c]; a44=P1[4,4,c]
        b11=P2[1,1,c]; b12=P2[1,2,c]; b13=P2[1,3,c]; b14=P2[1,4,c]
        b21=P2[2,1,c]; b22=P2[2,2,c]; b23=P2[2,3,c]; b24=P2[2,4,c]
        b31=P2[3,1,c]; b32=P2[3,2,c]; b33=P2[3,3,c]; b34=P2[3,4,c]
        b41=P2[4,1,c]; b42=P2[4,2,c]; b43=P2[4,3,c]; b44=P2[4,4,c]
        min_v = Inf
        for q in q_lo:q_hi
            q1 = rc1[q]
            q2 = rc2[q]
            x1 = f1[1, q1, c]; x2 = f1[2, q1, c]; x3 = f1[3, q1, c]; x4 = f1[4, q1, c]
            y1 = f2[1, q2, c]; y2 = f2[2, q2, c]; y3 = f2[3, q2, c]; y4 = f2[4, q2, c]
            v1 = muladd(a11, x1, muladd(a12, x2, muladd(a13, x3, a14 * x4))) *
                 muladd(b11, y1, muladd(b12, y2, muladd(b13, y3, b14 * y4)))
            v2 = muladd(a21, x1, muladd(a22, x2, muladd(a23, x3, a24 * x4))) *
                 muladd(b21, y1, muladd(b22, y2, muladd(b23, y3, b24 * y4)))
            v3 = muladd(a31, x1, muladd(a32, x2, muladd(a33, x3, a34 * x4))) *
                 muladd(b31, y1, muladd(b32, y2, muladd(b33, y3, b34 * y4)))
            v4 = muladd(a41, x1, muladd(a42, x2, muladd(a43, x3, a44 * x4))) *
                 muladd(b41, y1, muladd(b42, y2, muladd(b43, y3, b44 * y4)))
            out_p[1, q, c] = v1; out_p[2, q, c] = v2; out_p[3, q, c] = v3; out_p[4, q, c] = v4
            m = max(max(v1, v2), max(v3, v4))
            min_v = ifelse(m > 0.0, min(min_v, m), min_v)
        end
        if track_scale
            for q in q_lo:q_hi
                out_sc[q, c] = sc1[rc1[q], c] + sc2[rc2[q], c]
            end
        end
        if min_v < _SCALE_THRESHOLD
            for q in q_lo:q_hi
                v1 = out_p[1, q, c]; v2 = out_p[2, q, c]; v3 = out_p[3, q, c]; v4 = out_p[4, q, c]
                m = max(max(v1, v2), max(v3, v4))
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    out_p[1, q, c] = v1 * invm; out_p[2, q, c] = v2 * invm
                    out_p[3, q, c] = v3 * invm; out_p[4, q, c] = v4 * invm
                    out_sc[q, c] = (track_scale ? out_sc[q, c] : 0.0) + log(m)
                    scaled_any = true
                elseif !track_scale
                    out_sc[q, c] = 0.0
                end
            end
        end
    end
    return scaled_any
end

@inline function _small_matvec_col!(
    m::Matrix{Float64}, P::Array{Float64, 3}, f::Array{Float64, 3},
    rc::Vector{Int32}, nq::Int, ns::Int, c::Int
)
    # Column-oriented SIMD matvec: m[s, q] = sum_j P[s, j, c] * f[j, rc[q], c]
    # Zero gather copy and zero BLAS dispatch overhead for small nq (e.g. AA nq <= 16).
    @inbounds for q in 1:nq
        q_c = Int(rc[q])
        f1 = f[1, q_c, c]
        @simd for s in 1:ns
            m[s, q] = P[s, 1, c] * f1
        end
        for j in 2:ns
            fj = f[j, q_c, c]
            fj == 0.0 && continue
            @simd for s in 1:ns
                m[s, q] = muladd(P[s, j, c], fj, m[s, q])
            end
        end
    end
end

"""General arbitrary-state (DNA partial-ambig, 20-state AA, 61-state Codon) binary contraction on 1:nq.
Exploits compact tip state lookups (O(ns) instead of O(ns^2) BLAS dgemm!) and avoids
small-nq BLAS dispatch overhead via column-oriented SIMD matvec for AA/Codon."""
function _repeat_contract_general!(
    cache::SiteRepeatLikelihoodCache,
    out_p::Array{Float64, 3}, out_sc::Matrix{Float64},
    c1::Int, c2::Int,
    rc1::Vector{Int32}, rc2::Vector{Int32},
    nq::Int
)::Bool
    ns = cache.nstates
    nc = cache.ncats
    nt = cache.ntips
    P1 = cache.P_bufs[c1]
    P2 = cache.P_bufs[c2]
    is_t1 = c1 <= nt
    is_t2 = c2 <= nt
    comp1 = is_t1 && cache.tip_is_compact[c1]
    comp2 = is_t2 && cache.tip_is_compact[c2]
    scaled_any = false

    # Fast Path 1: Compact Tip × Compact Tip -> pure O(ns) column lookup product (zero BLAS!)
    if comp1 && comp2
        st1 = cache.tip_uniq_state[c1]
        st2 = cache.tip_uniq_state[c2]
        @inbounds for c in 1:nc
            for q in 1:nq
                s1 = Int(st1[rc1[q]])
                s2 = Int(st2[rc2[q]])
                mmax = 0.0
                for s in 1:ns
                    v = P1[s, s1, c] * P2[s, s2, c]
                    out_p[s, q, c] = v
                    if v > mmax; mmax = v; end
                end
                if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                    invm = 1.0 / mmax
                    @simd for s in 1:ns; out_p[s, q, c] *= invm; end
                    out_sc[q, c] = log(mmax)
                    scaled_any = true
                else
                    out_sc[q, c] = 0.0
                end
            end
        end
        return scaled_any
    end

    # Fast Path 2: Compact Tip × Internal (or Internal × Compact Tip) -> skip BLAS on tip side!
    if (comp1 && !is_t2) || (comp2 && !is_t1)
        P_t, st_t, rc_t, P_i, f_i, sc_i, rc_i = comp1 ?
            (P1, cache.tip_uniq_state[c1], rc1, P2, cache.partials[c2][cache.active_slot[c2]], cache.cum_scales[c2][cache.active_slot[c2]], rc2) :
            (P2, cache.tip_uniq_state[c2], rc2, P1, cache.partials[c1][cache.active_slot[c1]], cache.cum_scales[c1][cache.active_slot[c1]], rc1)
        use_small = (ns <= 20 && nq <= 16) || (ns > 20 && nq <= 4)
        in_i = view(cache.blas_in1, :, 1:nq)
        m_i = view(cache.blas_msg1, :, 1:nq)
        @inbounds for c in 1:nc
            if use_small
                _small_matvec_col!(cache.blas_msg1, P_i, f_i, rc_i, nq, ns, c)
            else
                for q in 1:nq
                    qi = Int(rc_i[q])
                    @simd for s in 1:ns; in_i[s, q] = f_i[s, qi, c]; end
                end
                mul!(m_i, view(P_i, :, 1:ns, c), in_i)
            end
            for q in 1:nq
                st = Int(st_t[rc_t[q]])
                mmax = 0.0
                for s in 1:ns
                    v = P_t[s, st, c] * cache.blas_msg1[s, q]
                    out_p[s, q, c] = v
                    if v > mmax; mmax = v; end
                end
                sc = sc_i[rc_i[q], c]
                if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                    invm = 1.0 / mmax
                    @simd for s in 1:ns; out_p[s, q, c] *= invm; end
                    sc += log(mmax)
                    scaled_any = true
                end
                out_sc[q, c] = sc
            end
        end
        return scaled_any
    end

    # Fast Path 3: Internal × Internal (and general partial-ambiguity tips)
    f1_tip = is_t1 ? cache.tip_uniq_partials[c1] : nothing
    f2_tip = is_t2 ? cache.tip_uniq_partials[c2] : nothing
    f1_int = is_t1 ? nothing : cache.partials[c1][cache.active_slot[c1]]
    f2_int = is_t2 ? nothing : cache.partials[c2][cache.active_slot[c2]]
    sc1 = is_t1 ? nothing : cache.cum_scales[c1][cache.active_slot[c1]]
    sc2 = is_t2 ? nothing : cache.cum_scales[c2][cache.active_slot[c2]]
    use_small = !is_t1 && !is_t2 && ((ns <= 20 && nq <= 16) || (ns > 20 && nq <= 4))

    in1 = view(cache.blas_in1, :, 1:nq)
    in2 = view(cache.blas_in2, :, 1:nq)
    m1 = view(cache.blas_msg1, :, 1:nq)
    m2 = view(cache.blas_msg2, :, 1:nq)

    @inbounds for c in 1:nc
        if use_small
            _small_matvec_col!(cache.blas_msg1, P1, f1_int::Array{Float64, 3}, rc1, nq, ns, c)
            _small_matvec_col!(cache.blas_msg2, P2, f2_int::Array{Float64, 3}, rc2, nq, ns, c)
        else
            if comp1
                st1 = cache.tip_uniq_state[c1]
                for q in 1:nq
                    s1 = Int(st1[rc1[q]])
                    @simd for s in 1:ns; m1[s, q] = P1[s, s1, c]; end
                end
            else
                if is_t1
                    ft1 = f1_tip::Matrix{Float64}
                    for q in 1:nq
                        q1 = rc1[q]
                        @simd for s in 1:ns; in1[s, q] = ft1[s, q1]; end
                    end
                else
                    fi1 = f1_int::Array{Float64, 3}
                    for q in 1:nq
                        q1 = rc1[q]
                        @simd for s in 1:ns; in1[s, q] = fi1[s, q1, c]; end
                    end
                end
                mul!(m1, view(P1, :, 1:ns, c), in1)
            end
            if comp2
                st2 = cache.tip_uniq_state[c2]
                for q in 1:nq
                    s2 = Int(st2[rc2[q]])
                    @simd for s in 1:ns; m2[s, q] = P2[s, s2, c]; end
                end
            else
                if is_t2
                    ft2 = f2_tip::Matrix{Float64}
                    for q in 1:nq
                        q2 = rc2[q]
                        @simd for s in 1:ns; in2[s, q] = ft2[s, q2]; end
                    end
                else
                    fi2 = f2_int::Array{Float64, 3}
                    for q in 1:nq
                        q2 = rc2[q]
                        @simd for s in 1:ns; in2[s, q] = fi2[s, q2, c]; end
                    end
                end
                mul!(m2, view(P2, :, 1:ns, c), in2)
            end
        end

        for q in 1:nq
            mmax = 0.0
            for s in 1:ns
                v = cache.blas_msg1[s, q] * cache.blas_msg2[s, q]
                out_p[s, q, c] = v
                if v > mmax; mmax = v; end
            end
            sc = (is_t1 ? 0.0 : (sc1::Matrix{Float64})[rc1[q], c]) +
                 (is_t2 ? 0.0 : (sc2::Matrix{Float64})[rc2[q], c])
            if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                invm = 1.0 / mmax
                @simd for s in 1:ns; out_p[s, q, c] *= invm; end
                sc += log(mmax)
                scaled_any = true
            end
            out_sc[q, c] = sc
        end
    end
    return scaled_any
end

"""Fast SIMD/BLAS contraction for trifurcating/multifurcating nodes (e.g., UnrootedTree root)."""
function _repeat_contract_multifurcating!(
    cache::SiteRepeatLikelihoodCache,
    u::Int, slot::Int, ch::Vector{Int},
    track_sc::Bool = true
)::Bool
    ns = cache.nstates
    np = cache.npatterns
    nc = cache.ncats
    nt = cache.ntips
    rm_slot = 3 - cache.rmap_slot[u]
    cache.rmap_slot[u] = rm_slot
    rm = cache.rmaps[u][rm_slot]
    rm.nuniq = np
    rm.is_dense = false
    # Sentinel topo_sig = UInt64(1) marks identity pat_to_uniq[p] == p (skips root_uniq_weights rebuild!)
    rm.topo_sig = UInt64(1)
    @inbounds for p in 1:np
        rm.pat_to_uniq[p] = Int32(p)
    end
    out_p = cache.partials[u][slot]
    out_sc = cache.cum_scales[u][slot]
    fill!(out_p, 1.0)
    track_sc && fill!(out_sc, 0.0)

    if ns == 4
        @inbounds for v in ch
            Pv = cache.P_bufs[v]
            rm_v = cache.rmaps[v][cache.rmap_slot[v]]
            p2u_v = rm_v.pat_to_uniq
            is_tv = v <= nt
            if is_tv && cache.tip_is_compact[v]
                st_v = cache.tip_uniq_state[v]
                for c in 1:nc
                    @simd for p in 1:np
                        sv = st_v[p2u_v[p]]
                        out_p[1, p, c] *= Pv[1, sv, c]
                        out_p[2, p, c] *= Pv[2, sv, c]
                        out_p[3, p, c] *= Pv[3, sv, c]
                        out_p[4, p, c] *= Pv[4, sv, c]
                    end
                end
            elseif is_tv
                ft = cache.tip_uniq_partials[v]
                for c in 1:nc
                    p11=Pv[1,1,c]; p12=Pv[1,2,c]; p13=Pv[1,3,c]; p14=Pv[1,4,c]
                    p21=Pv[2,1,c]; p22=Pv[2,2,c]; p23=Pv[2,3,c]; p24=Pv[2,4,c]
                    p31=Pv[3,1,c]; p32=Pv[3,2,c]; p33=Pv[3,3,c]; p34=Pv[3,4,c]
                    p41=Pv[4,1,c]; p42=Pv[4,2,c]; p43=Pv[4,3,c]; p44=Pv[4,4,c]
                    @simd for p in 1:np
                        qv = p2u_v[p]
                        a1=ft[1,qv]; a2=ft[2,qv]; a3=ft[3,qv]; a4=ft[4,qv]
                        out_p[1, p, c] *= muladd(p11, a1, muladd(p12, a2, muladd(p13, a3, p14*a4)))
                        out_p[2, p, c] *= muladd(p21, a1, muladd(p22, a2, muladd(p23, a3, p24*a4)))
                        out_p[3, p, c] *= muladd(p31, a1, muladd(p32, a2, muladd(p33, a3, p34*a4)))
                        out_p[4, p, c] *= muladd(p41, a1, muladd(p42, a2, muladd(p43, a3, p44*a4)))
                    end
                end
            else
                fi = cache.partials[v][cache.active_slot[v]]
                scv = cache.cum_scales[v][cache.active_slot[v]]
                v_dense = rm_v.is_dense
                for c in 1:nc
                    p11=Pv[1,1,c]; p12=Pv[1,2,c]; p13=Pv[1,3,c]; p14=Pv[1,4,c]
                    p21=Pv[2,1,c]; p22=Pv[2,2,c]; p23=Pv[2,3,c]; p24=Pv[2,4,c]
                    p31=Pv[3,1,c]; p32=Pv[3,2,c]; p33=Pv[3,3,c]; p34=Pv[3,4,c]
                    p41=Pv[4,1,c]; p42=Pv[4,2,c]; p43=Pv[4,3,c]; p44=Pv[4,4,c]
                    if v_dense
                        @simd for p in 1:np
                            a1=fi[1,p,c]; a2=fi[2,p,c]; a3=fi[3,p,c]; a4=fi[4,p,c]
                            out_p[1, p, c] *= muladd(p11, a1, muladd(p12, a2, muladd(p13, a3, p14*a4)))
                            out_p[2, p, c] *= muladd(p21, a1, muladd(p22, a2, muladd(p23, a3, p24*a4)))
                            out_p[3, p, c] *= muladd(p31, a1, muladd(p32, a2, muladd(p33, a3, p34*a4)))
                            out_p[4, p, c] *= muladd(p41, a1, muladd(p42, a2, muladd(p43, a3, p44*a4)))
                        end
                        if track_sc
                            @simd for p in 1:np; out_sc[p, c] += scv[p, c]; end
                        end
                    else
                        @simd for p in 1:np
                            qv = p2u_v[p]
                            a1=fi[1,qv,c]; a2=fi[2,qv,c]; a3=fi[3,qv,c]; a4=fi[4,qv,c]
                            out_p[1, p, c] *= muladd(p11, a1, muladd(p12, a2, muladd(p13, a3, p14*a4)))
                            out_p[2, p, c] *= muladd(p21, a1, muladd(p22, a2, muladd(p23, a3, p24*a4)))
                            out_p[3, p, c] *= muladd(p31, a1, muladd(p32, a2, muladd(p33, a3, p34*a4)))
                            out_p[4, p, c] *= muladd(p41, a1, muladd(p42, a2, muladd(p43, a3, p44*a4)))
                        end
                        if track_sc
                            for p in 1:np; out_sc[p, c] += scv[p2u_v[p], c]; end
                        end
                    end
                end
            end
        end
        min_m = Inf
        @inbounds for c in 1:nc
            @simd for p in 1:np
                mmax = max(max(out_p[1, p, c], out_p[2, p, c]), max(out_p[3, p, c], out_p[4, p, c]))
                min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
            end
        end
        if min_m < _SCALE_THRESHOLD
            return _rescale_4_slice!(out_p, out_sc, 1, np, nc, !track_sc)
        end
        return false
    end

    # General ns > 4 (AA20 / Codon61): BLAS DGEMM over unique child states + scatter/multiply!
    in_buf = cache.blas_in1
    msg_buf = cache.blas_msg1
    @inbounds for v in ch
        Pv = cache.P_bufs[v]
        rm_v = cache.rmaps[v][cache.rmap_slot[v]]
        p2u_v = rm_v.pat_to_uniq
        is_tv = v <= nt
        if is_tv && cache.tip_is_compact[v]
            st_v = cache.tip_uniq_state[v]
            for c in 1:nc, p in 1:np
                sv = st_v[p2u_v[p]]
                @simd for i in 1:ns
                    out_p[i, p, c] *= Pv[i, sv, c]
                end
            end
        elseif is_tv
            ft = cache.tip_uniq_partials[v]
            nq_v = size(ft, 2)
            mv = view(msg_buf, :, 1:nq_v)
            for c in 1:nc
                mul!(mv, view(Pv, :, 1:ns, c), ft)
                for p in 1:np
                    qv = p2u_v[p]
                    @simd for i in 1:ns
                        out_p[i, p, c] *= mv[i, qv]
                    end
                end
            end
        else
            fi = cache.partials[v][cache.active_slot[v]]
            scv = cache.cum_scales[v][cache.active_slot[v]]
            v_dense = rm_v.is_dense
            nq_v = v_dense ? np : rm_v.nuniq
            mv = view(msg_buf, :, 1:nq_v)
            for c in 1:nc
                mul!(mv, view(Pv, :, 1:ns, c), view(fi, :, 1:nq_v, c))
                if v_dense
                    for p in 1:np
                        @simd for i in 1:ns
                            out_p[i, p, c] *= mv[i, p]
                        end
                    end
                    if track_sc
                        @simd for p in 1:np; out_sc[p, c] += scv[p, c]; end
                    end
                else
                    for p in 1:np
                        qv = p2u_v[p]
                        @simd for i in 1:ns
                            out_p[i, p, c] *= mv[i, qv]
                        end
                    end
                    if track_sc
                        for p in 1:np; out_sc[p, c] += scv[p2u_v[p], c]; end
                    end
                end
            end
        end
    end

    min_m = Inf
    @inbounds for c in 1:nc, p in 1:np
        mmax = 0.0
        for i in 1:ns
            v = out_p[i, p, c]
            if v > mmax; mmax = v; end
        end
        min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_gen_slice!(out_p, out_sc, 1, np, ns, nc, !track_sc)
    end
    return false
end

function _contract_repeat_node_binary!(
    cache::SiteRepeatLikelihoodCache,
    u::Int, slot::Int, c1::Int, c2::Int, rm::_NodeRepeatMap, use_threads::Bool, track_scale::Bool
)::Bool
    ns = cache.nstates
    nc = cache.ncats
    nt = cache.ntips
    nq = rm.nuniq
    out_p = cache.partials[u][slot]
    out_sc = cache.cum_scales[u][slot]
    rc1 = rm.rep_c1
    rc2 = rm.rep_c2
    is_t1 = c1 <= nt
    is_t2 = c2 <= nt

    if ns == 4 && (!is_t1 || cache.tip_is_compact[c1]) && (!is_t2 || cache.tip_is_compact[c2])
        P1 = cache.P_bufs[c1]
        P2 = cache.P_bufs[c2]
        if use_threads && (nq * nc) >= 16_384 && Threads.nthreads() > 1
            nw = min(Threads.nthreads(), max(1, nq ÷ 256))
            if length(cache.worker_scaled) < nw
                resize!(cache.worker_scaled, nw)
            end
            if is_t1 && is_t2
                let st1_b = cache.tip_uniq_state[c1], st2_b = cache.tip_uniq_state[c2]
                    Threads.@threads :static for tid in 1:nw
                        local q_lo = ((tid - 1) * nq) ÷ nw + 1
                        local q_hi = (tid * nq) ÷ nw
                        cache.worker_scaled[tid] = _repeat_contract_dna4_tt!(out_p, out_sc, P1, st1_b, P2, st2_b, rc1, rc2, q_lo, q_hi, nc, track_scale)
                    end
                end
            elseif is_t1
                let st1_b = cache.tip_uniq_state[c1], f2_b = cache.partials[c2][cache.active_slot[c2]], sc2_b = cache.cum_scales[c2][cache.active_slot[c2]]
                    Threads.@threads :static for tid in 1:nw
                        local q_lo = ((tid - 1) * nq) ÷ nw + 1
                        local q_hi = (tid * nq) ÷ nw
                        cache.worker_scaled[tid] = _repeat_contract_dna4_ti!(out_p, out_sc, P1, st1_b, P2, f2_b, sc2_b, rc1, rc2, q_lo, q_hi, nc, track_scale)
                    end
                end
            elseif is_t2
                let st2_b = cache.tip_uniq_state[c2], f1_b = cache.partials[c1][cache.active_slot[c1]], sc1_b = cache.cum_scales[c1][cache.active_slot[c1]]
                    Threads.@threads :static for tid in 1:nw
                        local q_lo = ((tid - 1) * nq) ÷ nw + 1
                        local q_hi = (tid * nq) ÷ nw
                        cache.worker_scaled[tid] = _repeat_contract_dna4_ti!(out_p, out_sc, P2, st2_b, P1, f1_b, sc1_b, rc2, rc1, q_lo, q_hi, nc, track_scale)
                    end
                end
            else
                let f1_b = cache.partials[c1][cache.active_slot[c1]], sc1_b = cache.cum_scales[c1][cache.active_slot[c1]],
                    f2_b = cache.partials[c2][cache.active_slot[c2]], sc2_b = cache.cum_scales[c2][cache.active_slot[c2]]
                    Threads.@threads :static for tid in 1:nw
                        local q_lo = ((tid - 1) * nq) ÷ nw + 1
                        local q_hi = (tid * nq) ÷ nw
                        cache.worker_scaled[tid] = _repeat_contract_dna4_ii!(out_p, out_sc, P1, f1_b, sc1_b, P2, f2_b, sc2_b, rc1, rc2, q_lo, q_hi, nc, track_scale)
                    end
                end
            end
            sc = false
            @inbounds for tid in 1:nw; sc |= cache.worker_scaled[tid]; end
            return sc
        else
            if is_t1 && is_t2
                return _repeat_contract_dna4_tt!(out_p, out_sc, P1, cache.tip_uniq_state[c1], P2, cache.tip_uniq_state[c2], rc1, rc2, 1, nq, nc, track_scale)
            elseif is_t1
                return _repeat_contract_dna4_ti!(out_p, out_sc, P1, cache.tip_uniq_state[c1], P2, cache.partials[c2][cache.active_slot[c2]], cache.cum_scales[c2][cache.active_slot[c2]], rc1, rc2, 1, nq, nc, track_scale)
            elseif is_t2
                return _repeat_contract_dna4_ti!(out_p, out_sc, P2, cache.tip_uniq_state[c2], P1, cache.partials[c1][cache.active_slot[c1]], cache.cum_scales[c1][cache.active_slot[c1]], rc2, rc1, 1, nq, nc, track_scale)
            else
                return _repeat_contract_dna4_ii!(out_p, out_sc, P1, cache.partials[c1][cache.active_slot[c1]], cache.cum_scales[c1][cache.active_slot[c1]], P2, cache.partials[c2][cache.active_slot[c2]], cache.cum_scales[c2][cache.active_slot[c2]], rc1, rc2, 1, nq, nc, track_scale)
            end
        end
    else
        return _repeat_contract_general!(cache, out_p, out_sc, c1, c2, rc1, rc2, nq)
    end
end

"""Fast range-sliced root log-likelihood accumulation for SiteRepeatLikelihoodCache."""
function _repeat_root_ll_range(
    root_p::Array{Float64, 3},
    root_sc::Matrix{Float64},
    rw::Vector{Float64},
    weights::Vector{Float64},
    pi_single::Union{Nothing, Vector{Float64}},
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    is_mix::Bool,
    ns::Int, nc::Int,
    any_sc::Bool,
    q_lo::Int, q_hi::Int
)::Float64
    partial_ll = 0.0
    if !any_sc
        if ns == 4 && !is_mix
            piv = pi_single::Vector{Float64}
            pi1 = piv[1]; pi2 = piv[2]; pi3 = piv[3]; pi4 = piv[4]
            if nc == 4
                w1 = weights[1]; w2 = weights[2]; w3 = weights[3]; w4 = weights[4]
                @inbounds for q in q_lo:q_hi
                    s1 = muladd(pi1, root_p[1,q,1], muladd(pi2, root_p[2,q,1], muladd(pi3, root_p[3,q,1], pi4*root_p[4,q,1])))
                    s2 = muladd(pi1, root_p[1,q,2], muladd(pi2, root_p[2,q,2], muladd(pi3, root_p[3,q,2], pi4*root_p[4,q,2])))
                    s3 = muladd(pi1, root_p[1,q,3], muladd(pi2, root_p[2,q,3], muladd(pi3, root_p[3,q,3], pi4*root_p[4,q,3])))
                    s4 = muladd(pi1, root_p[1,q,4], muladd(pi2, root_p[2,q,4], muladd(pi3, root_p[3,q,4], pi4*root_p[4,q,4])))
                    tot = muladd(w1, s1, muladd(w2, s2, muladd(w3, s3, w4 * s4)))
                    tot > 0.0 || return -Inf
                    partial_ll += rw[q] * log(tot)
                end
            else
                @inbounds for q in q_lo:q_hi
                    site_l = 0.0
                    for c in 1:nc
                        sc = muladd(pi1, root_p[1,q,c], muladd(pi2, root_p[2,q,c], muladd(pi3, root_p[3,q,c], pi4*root_p[4,q,c])))
                        site_l += weights[c] * sc
                    end
                    site_l > 0.0 || return -Inf
                    partial_ll += rw[q] * log(site_l)
                end
            end
        else
            pis_u = is_mix ? Vector{Float64}[frequencies((models::Vector{AbstractSubstitutionModel})[c]) for c in 1:nc] : nothing
            @inbounds for q in q_lo:q_hi
                site_l = 0.0
                for c in 1:nc
                    pi_c = is_mix ? (pis_u::Vector{Vector{Float64}})[c] : (pi_single::Vector{Float64})
                    s = 0.0
                    @simd for i in 1:ns
                        s += pi_c[i] * root_p[i, q, c]
                    end
                    site_l += weights[c] * s
                end
                site_l > 0.0 || return -Inf
                partial_ll += rw[q] * log(site_l)
            end
        end
        return partial_ll
    end

    # Scaled path: fast 1-log max_sc factoring for 4-state non-mixture (falls back to exact log-sum-exp if extreme)
    if ns == 4 && !is_mix
        piv = pi_single::Vector{Float64}
        pi1 = piv[1]; pi2 = piv[2]; pi3 = piv[3]; pi4 = piv[4]
        if nc == 4
            w1 = weights[1]; w2 = weights[2]; w3 = weights[3]; w4 = weights[4]
            @inbounds for q in q_lo:q_hi
                s1 = muladd(pi1, root_p[1,q,1], muladd(pi2, root_p[2,q,1], muladd(pi3, root_p[3,q,1], pi4*root_p[4,q,1])))
                s2 = muladd(pi1, root_p[1,q,2], muladd(pi2, root_p[2,q,2], muladd(pi3, root_p[3,q,2], pi4*root_p[4,q,2])))
                s3 = muladd(pi1, root_p[1,q,3], muladd(pi2, root_p[2,q,3], muladd(pi3, root_p[3,q,3], pi4*root_p[4,q,3])))
                s4 = muladd(pi1, root_p[1,q,4], muladd(pi2, root_p[2,q,4], muladd(pi3, root_p[3,q,4], pi4*root_p[4,q,4])))
                sc1 = root_sc[q, 1]; sc2 = root_sc[q, 2]; sc3 = root_sc[q, 3]; sc4 = root_sc[q, 4]
                if sc1 == sc2 && sc1 == sc3 && sc1 == sc4
                    tot = muladd(w1, s1, muladd(w2, s2, muladd(w3, s3, w4 * s4)))
                    tot > 0.0 || return -Inf
                    partial_ll += rw[q] * (log(tot) + sc1)
                else
                    max_sc = -Inf
                    s1 > 0.0 && sc1 > max_sc && (max_sc = sc1)
                    s2 > 0.0 && sc2 > max_sc && (max_sc = sc2)
                    s3 > 0.0 && sc3 > max_sc && (max_sc = sc3)
                    s4 > 0.0 && sc4 > max_sc && (max_sc = sc4)
                    isfinite(max_sc) || return -Inf
                    tot = (s1 > 0.0 ? (sc1 == max_sc ? w1 * s1 : w1 * s1 * exp(sc1 - max_sc)) : 0.0) +
                          (s2 > 0.0 ? (sc2 == max_sc ? w2 * s2 : w2 * s2 * exp(sc2 - max_sc)) : 0.0) +
                          (s3 > 0.0 ? (sc3 == max_sc ? w3 * s3 : w3 * s3 * exp(sc3 - max_sc)) : 0.0) +
                          (s4 > 0.0 ? (sc4 == max_sc ? w4 * s4 : w4 * s4 * exp(sc4 - max_sc)) : 0.0)
                    if tot > 1e-250
                        partial_ll += rw[q] * (log(tot) + max_sc)
                    else
                        lp1 = s1 > 0.0 ? (log(w1 * s1) + sc1) : -Inf
                        lp2 = s2 > 0.0 ? (log(w2 * s2) + sc2) : -Inf
                        lp3 = s3 > 0.0 ? (log(w3 * s3) + sc3) : -Inf
                        lp4 = s4 > 0.0 ? (log(w4 * s4) + sc4) : -Inf
                        mlp = max(max(lp1, lp2), max(lp3, lp4))
                        isfinite(mlp) || return -Inf
                        se = (s1 > 0.0 ? exp(lp1 - mlp) : 0.0) + (s2 > 0.0 ? exp(lp2 - mlp) : 0.0) +
                             (s3 > 0.0 ? exp(lp3 - mlp) : 0.0) + (s4 > 0.0 ? exp(lp4 - mlp) : 0.0)
                        partial_ll += rw[q] * (mlp + log(se))
                    end
                end
            end
        else
            @inbounds for q in q_lo:q_hi
                max_sc = -Inf
                all_eq = true
                sc0 = root_sc[q, 1]
                for c in 1:nc
                    sc_c = root_sc[q, c]
                    all_eq &= (sc_c == sc0)
                    s_c = muladd(pi1, root_p[1,q,c], muladd(pi2, root_p[2,q,c], muladd(pi3, root_p[3,q,c], pi4*root_p[4,q,c])))
                    if s_c > 0.0 && sc_c > max_sc
                        max_sc = sc_c
                    end
                end
                isfinite(max_sc) || return -Inf
                if all_eq
                    tot = 0.0
                    for c in 1:nc
                        s_c = muladd(pi1, root_p[1,q,c], muladd(pi2, root_p[2,q,c], muladd(pi3, root_p[3,q,c], pi4*root_p[4,q,c])))
                        tot += weights[c] * s_c
                    end
                    tot > 0.0 || return -Inf
                    partial_ll += rw[q] * (log(tot) + sc0)
                else
                    tot = 0.0
                    for c in 1:nc
                        s_c = muladd(pi1, root_p[1,q,c], muladd(pi2, root_p[2,q,c], muladd(pi3, root_p[3,q,c], pi4*root_p[4,q,c])))
                        if s_c > 0.0
                            sc_c = root_sc[q, c]
                            tot += (sc_c == max_sc ? weights[c] * s_c : weights[c] * s_c * exp(sc_c - max_sc))
                        end
                    end
                    if tot > 1e-250
                        partial_ll += rw[q] * (log(tot) + max_sc)
                    else
                        mlp = -Inf
                        for c in 1:nc
                            s_c = muladd(pi1, root_p[1,q,c], muladd(pi2, root_p[2,q,c], muladd(pi3, root_p[3,q,c], pi4*root_p[4,q,c])))
                            if s_c > 0.0
                                lp_c = log(weights[c] * s_c) + root_sc[q, c]
                                lp_c > mlp && (mlp = lp_c)
                            end
                        end
                        isfinite(mlp) || return -Inf
                        se = 0.0
                        for c in 1:nc
                            s_c = muladd(pi1, root_p[1,q,c], muladd(pi2, root_p[2,q,c], muladd(pi3, root_p[3,q,c], pi4*root_p[4,q,c])))
                            if s_c > 0.0
                                se += exp(log(weights[c] * s_c) + root_sc[q, c] - mlp)
                            end
                        end
                        partial_ll += rw[q] * (mlp + log(se))
                    end
                end
            end
        end
        return partial_ll
    end

    # General scaled path (AA20 / Codon61 / mixtures): hoist pis & log_w, single dot pass + 1-log fast path!
    if !is_mix
        piv = pi_single::Vector{Float64}
        @inbounds for q in q_lo:q_hi
            sc0 = root_sc[q, 1]
            sc_max = sc0
            same_sc = true
            for c in 2:nc
                scc = root_sc[q, c]
                if scc != sc0; same_sc = false; end
                if scc > sc_max; sc_max = scc; end
            end
            tot = 0.0
            for c in 1:nc
                s = 0.0
                @simd for i in 1:ns
                    s += piv[i] * root_p[i, q, c]
                end
                if s > 0.0
                    scc = root_sc[q, c]
                    tot += weights[c] * s * (same_sc || scc == sc_max ? 1.0 : exp(scc - sc_max))
                end
            end
            if tot > 1e-250
                partial_ll += rw[q] * (sc_max + log(tot))
            else
                max_lp = -Inf
                for c in 1:nc
                    s = 0.0
                    @simd for i in 1:ns; s += piv[i] * root_p[i, q, c]; end
                    lp_c = s > 0.0 ? (log(weights[c]) + log(s) + root_sc[q, c]) : -Inf
                    if lp_c > max_lp; max_lp = lp_c; end
                end
                isfinite(max_lp) || return -Inf
                sum_e = 0.0
                for c in 1:nc
                    s = 0.0
                    @simd for i in 1:ns; s += piv[i] * root_p[i, q, c]; end
                    if s > 0.0
                        sum_e += exp(log(weights[c]) + log(s) + root_sc[q, c] - max_lp)
                    end
                end
                partial_ll += rw[q] * (max_lp + log(sum_e))
            end
        end
        return partial_ll
    end

    pis_m = Vector{Float64}[frequencies((models::Vector{AbstractSubstitutionModel})[c]) for c in 1:nc]
    log_wm = Float64[weights[c] > 0.0 ? log(weights[c]) : -Inf for c in 1:nc]
    lp_m = Vector{Float64}(undef, nc)
    @inbounds for q in q_lo:q_hi
        max_lp = -Inf
        for c in 1:nc
            pi_c = pis_m[c]
            s = 0.0
            @simd for i in 1:ns
                s += pi_c[i] * root_p[i, q, c]
            end
            lp_c = s > 0.0 ? (log_wm[c] + log(s) + root_sc[q, c]) : -Inf
            lp_m[c] = lp_c
            if lp_c > max_lp; max_lp = lp_c; end
        end
        isfinite(max_lp) || return -Inf
        sum_e = 0.0
        for c in 1:nc
            lp_c = lp_m[c]
            if isfinite(lp_c)
                sum_e += exp(lp_c - max_lp)
            end
        end
        partial_ll += rw[q] * (max_lp + log(sum_e))
    end
    return partial_ll
end

# Hybrid Tiered Boundary Kernels (global pattern range p_lo:p_hi):
#   - tip × dense-internal (contiguous on child2, compact tip lookup on child1)
#   - compressed-internal × dense-internal (contiguous on child2, indirect gather on child1)
function _hybrid_contract_dna4_td!(
    out_p::Array{Float64, 3}, out_sc::Matrix{Float64},
    P1::Array{Float64, 3}, st1::Vector{Int32}, p2u1::Vector{Int32},
    P2::Array{Float64, 3}, f2::Array{Float64, 3}, sc2::Matrix{Float64},
    p_lo::Int, p_hi::Int, nc::Int, track_scale::Bool
)::Bool
    scaled_any = false
    @inbounds for c in 1:nc
        p11=P2[1,1,c]; p12=P2[1,2,c]; p13=P2[1,3,c]; p14=P2[1,4,c]
        p21=P2[2,1,c]; p22=P2[2,2,c]; p23=P2[2,3,c]; p24=P2[2,4,c]
        p31=P2[3,1,c]; p32=P2[3,2,c]; p33=P2[3,3,c]; p34=P2[3,4,c]
        p41=P2[4,1,c]; p42=P2[4,2,c]; p43=P2[4,3,c]; p44=P2[4,4,c]
        min_v = Inf
        for p in p_lo:p_hi
            s1 = st1[p2u1[p]]
            x1 = f2[1, p, c]; x2 = f2[2, p, c]; x3 = f2[3, p, c]; x4 = f2[4, p, c]
            v1 = P1[1, s1, c] * muladd(p11, x1, muladd(p12, x2, muladd(p13, x3, p14 * x4)))
            v2 = P1[2, s1, c] * muladd(p21, x1, muladd(p22, x2, muladd(p23, x3, p24 * x4)))
            v3 = P1[3, s1, c] * muladd(p31, x1, muladd(p32, x2, muladd(p33, x3, p34 * x4)))
            v4 = P1[4, s1, c] * muladd(p41, x1, muladd(p42, x2, muladd(p43, x3, p44 * x4)))
            out_p[1, p, c] = v1; out_p[2, p, c] = v2; out_p[3, p, c] = v3; out_p[4, p, c] = v4
            m = max(max(v1, v2), max(v3, v4))
            min_v = ifelse(m > 0.0, min(min_v, m), min_v)
        end
        if track_scale
            @simd for p in p_lo:p_hi
                out_sc[p, c] = sc2[p, c]
            end
        end
        if min_v < _SCALE_THRESHOLD
            for p in p_lo:p_hi
                v1 = out_p[1, p, c]; v2 = out_p[2, p, c]; v3 = out_p[3, p, c]; v4 = out_p[4, p, c]
                m = max(max(v1, v2), max(v3, v4))
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    out_p[1, p, c] = v1 * invm; out_p[2, p, c] = v2 * invm
                    out_p[3, p, c] = v3 * invm; out_p[4, p, c] = v4 * invm
                    out_sc[p, c] = (track_scale ? out_sc[p, c] : 0.0) + log(m)
                    scaled_any = true
                elseif !track_scale
                    out_sc[p, c] = 0.0
                end
            end
        end
    end
    return scaled_any
end

function _hybrid_contract_dna4_cd!(
    out_p::Array{Float64, 3}, out_sc::Matrix{Float64},
    P1::Array{Float64, 3}, f1::Array{Float64, 3}, sc1::Matrix{Float64}, p2u1::Vector{Int32},
    P2::Array{Float64, 3}, f2::Array{Float64, 3}, sc2::Matrix{Float64},
    p_lo::Int, p_hi::Int, nc::Int, track_scale::Bool
)::Bool
    scaled_any = false
    @inbounds for c in 1:nc
        a11=P1[1,1,c]; a12=P1[1,2,c]; a13=P1[1,3,c]; a14=P1[1,4,c]
        a21=P1[2,1,c]; a22=P1[2,2,c]; a23=P1[2,3,c]; a24=P1[2,4,c]
        a31=P1[3,1,c]; a32=P1[3,2,c]; a33=P1[3,3,c]; a34=P1[3,4,c]
        a41=P1[4,1,c]; a42=P1[4,2,c]; a43=P1[4,3,c]; a44=P1[4,4,c]
        b11=P2[1,1,c]; b12=P2[1,2,c]; b13=P2[1,3,c]; b14=P2[1,4,c]
        b21=P2[2,1,c]; b22=P2[2,2,c]; b23=P2[2,3,c]; b24=P2[2,4,c]
        b31=P2[3,1,c]; b32=P2[3,2,c]; b33=P2[3,3,c]; b34=P2[3,4,c]
        b41=P2[4,1,c]; b42=P2[4,2,c]; b43=P2[4,3,c]; b44=P2[4,4,c]
        min_v = Inf
        for p in p_lo:p_hi
            q1 = p2u1[p]
            x1 = f1[1, q1, c]; x2 = f1[2, q1, c]; x3 = f1[3, q1, c]; x4 = f1[4, q1, c]
            y1 = f2[1, p, c];  y2 = f2[2, p, c];  y3 = f2[3, p, c];  y4 = f2[4, p, c]
            v1 = muladd(a11, x1, muladd(a12, x2, muladd(a13, x3, a14 * x4))) *
                 muladd(b11, y1, muladd(b12, y2, muladd(b13, y3, b14 * y4)))
            v2 = muladd(a21, x1, muladd(a22, x2, muladd(a23, x3, a24 * x4))) *
                 muladd(b21, y1, muladd(b22, y2, muladd(b23, y3, b24 * y4)))
            v3 = muladd(a31, x1, muladd(a32, x2, muladd(a33, x3, a34 * x4))) *
                 muladd(b31, y1, muladd(b32, y2, muladd(b33, y3, b34 * y4)))
            v4 = muladd(a41, x1, muladd(a42, x2, muladd(a43, x3, a44 * x4))) *
                 muladd(b41, y1, muladd(b42, y2, muladd(b43, y3, b44 * y4)))
            out_p[1, p, c] = v1; out_p[2, p, c] = v2; out_p[3, p, c] = v3; out_p[4, p, c] = v4
            m = max(max(v1, v2), max(v3, v4))
            min_v = ifelse(m > 0.0, min(min_v, m), min_v)
        end
        if track_scale
            for p in p_lo:p_hi
                out_sc[p, c] = sc1[p2u1[p], c] + sc2[p, c]
            end
        end
        if min_v < _SCALE_THRESHOLD
            for p in p_lo:p_hi
                v1 = out_p[1, p, c]; v2 = out_p[2, p, c]; v3 = out_p[3, p, c]; v4 = out_p[4, p, c]
                m = max(max(v1, v2), max(v3, v4))
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    out_p[1, p, c] = v1 * invm; out_p[2, p, c] = v2 * invm
                    out_p[3, p, c] = v3 * invm; out_p[4, p, c] = v4 * invm
                    out_sc[p, c] = (track_scale ? out_sc[p, c] : 0.0) + log(m)
                    scaled_any = true
                elseif !track_scale
                    out_sc[p, c] = 0.0
                end
            end
        end
    end
    return scaled_any
end

"""General DNA4 hybrid slice contraction when at least one child is a non-compact IUPAC partial tip."""
function _hybrid_contract_dna4_partial!(
    out_p::Array{Float64, 3}, out_sc::Matrix{Float64},
    P1::Array{Float64, 3}, is_t1::Bool, d1::Bool, ft1, f1, sc1, p2u1::Vector{Int32},
    P2::Array{Float64, 3}, is_t2::Bool, d2::Bool, ft2, f2, sc2, p2u2::Vector{Int32},
    p_lo::Int, p_hi::Int, nc::Int, track_scale::Bool
)::Bool
    scaled_any = false
    @inbounds for c in 1:nc
        a11=P1[1,1,c]; a12=P1[1,2,c]; a13=P1[1,3,c]; a14=P1[1,4,c]
        a21=P1[2,1,c]; a22=P1[2,2,c]; a23=P1[2,3,c]; a24=P1[2,4,c]
        a31=P1[3,1,c]; a32=P1[3,2,c]; a33=P1[3,3,c]; a34=P1[3,4,c]
        a41=P1[4,1,c]; a42=P1[4,2,c]; a43=P1[4,3,c]; a44=P1[4,4,c]
        b11=P2[1,1,c]; b12=P2[1,2,c]; b13=P2[1,3,c]; b14=P2[1,4,c]
        b21=P2[2,1,c]; b22=P2[2,2,c]; b23=P2[2,3,c]; b24=P2[2,4,c]
        b31=P2[3,1,c]; b32=P2[3,2,c]; b33=P2[3,3,c]; b34=P2[3,4,c]
        b41=P2[4,1,c]; b42=P2[4,2,c]; b43=P2[4,3,c]; b44=P2[4,4,c]
        min_v = Inf
        for p in p_lo:p_hi
            q1 = d1 ? p : Int(p2u1[p])
            q2 = d2 ? p : Int(p2u2[p])
            if is_t1
                t1 = ft1::Matrix{Float64}
                x1 = t1[1, q1]; x2 = t1[2, q1]; x3 = t1[3, q1]; x4 = t1[4, q1]
            else
                fi1 = f1::Array{Float64, 3}
                x1 = fi1[1, q1, c]; x2 = fi1[2, q1, c]; x3 = fi1[3, q1, c]; x4 = fi1[4, q1, c]
            end
            if is_t2
                t2 = ft2::Matrix{Float64}
                y1 = t2[1, q2]; y2 = t2[2, q2]; y3 = t2[3, q2]; y4 = t2[4, q2]
            else
                fi2 = f2::Array{Float64, 3}
                y1 = fi2[1, q2, c]; y2 = fi2[2, q2, c]; y3 = fi2[3, q2, c]; y4 = fi2[4, q2, c]
            end
            v1 = muladd(a11, x1, muladd(a12, x2, muladd(a13, x3, a14 * x4))) *
                 muladd(b11, y1, muladd(b12, y2, muladd(b13, y3, b14 * y4)))
            v2 = muladd(a21, x1, muladd(a22, x2, muladd(a23, x3, a24 * x4))) *
                 muladd(b21, y1, muladd(b22, y2, muladd(b23, y3, b24 * y4)))
            v3 = muladd(a31, x1, muladd(a32, x2, muladd(a33, x3, a34 * x4))) *
                 muladd(b31, y1, muladd(b32, y2, muladd(b33, y3, b34 * y4)))
            v4 = muladd(a41, x1, muladd(a42, x2, muladd(a43, x3, a44 * x4))) *
                 muladd(b41, y1, muladd(b42, y2, muladd(b43, y3, b44 * y4)))
            out_p[1, p, c] = v1; out_p[2, p, c] = v2; out_p[3, p, c] = v3; out_p[4, p, c] = v4
            if track_scale
                out_sc[p, c] = (is_t1 ? 0.0 : (sc1::Matrix{Float64})[q1, c]) +
                               (is_t2 ? 0.0 : (sc2::Matrix{Float64})[q2, c])
            end
            m = max(max(v1, v2), max(v3, v4))
            min_v = ifelse(m > 0.0, min(min_v, m), min_v)
        end
        if min_v < _SCALE_THRESHOLD
            for p in p_lo:p_hi
                v1 = out_p[1, p, c]; v2 = out_p[2, p, c]; v3 = out_p[3, p, c]; v4 = out_p[4, p, c]
                m = max(max(v1, v2), max(v3, v4))
                if m > 0.0 && m < _SCALE_THRESHOLD
                    invm = 1.0 / m
                    out_p[1, p, c] = v1 * invm; out_p[2, p, c] = v2 * invm
                    out_p[3, p, c] = v3 * invm; out_p[4, p, c] = v4 * invm
                    out_sc[p, c] = (track_scale ? out_sc[p, c] : 0.0) + log(m)
                    scaled_any = true
                elseif !track_scale
                    out_sc[p, c] = 0.0
                end
            end
        end
    end
    return scaled_any
end

"""Process all dense near-root dirty nodes (and optional dense root contraction) on pattern slice p_lo:p_hi in ONE thread barrier!"""
function _hybrid_dense_and_root_range!(
    cache::SiteRepeatLikelihoodCache,
    tree::AbstractPhyloTree,
    dense_dirty::Vector{Int},
    do_root::Bool,
    r::Int,
    p_lo::Int, p_hi::Int,
    is_mix::Bool,
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    pi_single::Union{Nothing, Vector{Float64}},
    weights::Vector{Float64},
    start_scaled::Bool
)::Tuple{Float64, Bool}
    nc = cache.ncats
    nt = cache.ntips
    local_sc = start_scaled
    @inbounds for u in dense_dirty
        slot = cache.active_slot[u]
        out_p = cache.partials[u][slot]
        out_sc = cache.cum_scales[u][slot]
        ch = tree.children[u]
        c1 = ch[1]; c2 = ch[2]
        P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]
        is_t1 = c1 <= nt; is_t2 = c2 <= nt
        rm1 = cache.rmaps[c1][cache.rmap_slot[c1]]
        rm2 = cache.rmaps[c2][cache.rmap_slot[c2]]
        d1 = !is_t1 && rm1.is_dense
        d2 = !is_t2 && rm2.is_dense
        c1_ok = !is_t1 || cache.tip_is_compact[c1]
        c2_ok = !is_t2 || cache.tip_is_compact[c2]
        did_sc = if !(c1_ok && c2_ok)
            s1 = is_t1 ? 1 : cache.active_slot[c1]
            s2 = is_t2 ? 1 : cache.active_slot[c2]
            _hybrid_contract_dna4_partial!(
                out_p, out_sc,
                P1, is_t1, d1, is_t1 ? cache.tip_uniq_partials[c1] : nothing,
                is_t1 ? nothing : cache.partials[c1][s1], is_t1 ? nothing : cache.cum_scales[c1][s1], rm1.pat_to_uniq,
                P2, is_t2, d2, is_t2 ? cache.tip_uniq_partials[c2] : nothing,
                is_t2 ? nothing : cache.partials[c2][s2], is_t2 ? nothing : cache.cum_scales[c2][s2], rm2.pat_to_uniq,
                p_lo, p_hi, nc, local_sc
            )
        elseif d1 && d2
            s1 = cache.active_slot[c1]; s2 = cache.active_slot[c2]
            _fuse_bin4_int_int!(out_p, out_sc, P1, cache.partials[c1][s1], cache.cum_scales[c1][s1],
                                P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, nc, local_sc)
        elseif d1 && is_t2
            s1 = cache.active_slot[c1]
            _hybrid_contract_dna4_td!(out_p, out_sc, P2, cache.tip_uniq_state[c2], rm2.pat_to_uniq,
                                      P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], p_lo, p_hi, nc, local_sc)
        elseif d2 && is_t1
            s2 = cache.active_slot[c2]
            _hybrid_contract_dna4_td!(out_p, out_sc, P1, cache.tip_uniq_state[c1], rm1.pat_to_uniq,
                                      P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, nc, local_sc)
        elseif d1 && !d2
            s1 = cache.active_slot[c1]; s2 = cache.active_slot[c2]
            _hybrid_contract_dna4_cd!(out_p, out_sc, P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], rm2.pat_to_uniq,
                                      P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], p_lo, p_hi, nc, local_sc)
        elseif d2 && !d1
            s1 = cache.active_slot[c1]; s2 = cache.active_slot[c2]
            _hybrid_contract_dna4_cd!(out_p, out_sc, P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], rm1.pat_to_uniq,
                                      P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, nc, local_sc)
        elseif is_t1 && is_t2
            _repeat_contract_dna4_tt!(out_p, out_sc, P1, cache.tip_uniq_state[c1], P2, cache.tip_uniq_state[c2],
                                      rm1.pat_to_uniq, rm2.pat_to_uniq, p_lo, p_hi, nc, local_sc)
        elseif is_t1
            s2 = cache.active_slot[c2]
            _repeat_contract_dna4_ti!(out_p, out_sc, P1, cache.tip_uniq_state[c1], P2, cache.partials[c2][s2], cache.cum_scales[c2][s2],
                                      rm1.pat_to_uniq, rm2.pat_to_uniq, p_lo, p_hi, nc, local_sc)
        elseif is_t2
            s1 = cache.active_slot[c1]
            _repeat_contract_dna4_ti!(out_p, out_sc, P2, cache.tip_uniq_state[c2], P1, cache.partials[c1][s1], cache.cum_scales[c1][s1],
                                      rm2.pat_to_uniq, rm1.pat_to_uniq, p_lo, p_hi, nc, local_sc)
        else
            s1 = cache.active_slot[c1]; s2 = cache.active_slot[c2]
            _repeat_contract_dna4_ii!(out_p, out_sc, P1, cache.partials[c1][s1], cache.cum_scales[c1][s1],
                                      P2, cache.partials[c2][s2], cache.cum_scales[c2][s2],
                                      rm1.pat_to_uniq, rm2.pat_to_uniq, p_lo, p_hi, nc, local_sc)
        end
        if did_sc
            local_sc = true
        end
    end

    if !do_root
        return (0.0, local_sc)
    end
    r_slot = cache.active_slot[r]
    ll = _repeat_root_ll_range(
        cache.partials[r][r_slot], cache.cum_scales[r][r_slot],
        cache.weights, weights, pi_single, models, is_mix, 4, nc, local_sc, p_lo, p_hi
    )
    return (ll, local_sc)
end

function tree_loglikelihood!(
    cache::SiteRepeatLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::M,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock();
    force_full::Bool = false,
    populate_msgs::Bool = false
) where {M<:AbstractSubstitutionModel}
    is_mix = sub_model isa MixtureSubstitutionModel
    models = nothing
    if is_mix
        models, rates, weights = _expand_rate_components(sub_model, rate_model)
    else
        rates = category_rates(rate_model)
        weights = category_weights(rate_model)
    end
    nc = cache.ncats
    length(rates) == nc || error("Cache ncats ($nc) != model effective ncats ($(length(rates)))")

    branch_substitutions!(cache.subs_buf, clock, tree)
    ns = cache.nstates
    np = cache.npatterns

    if !cache.partials_valid
        force_full = true
    end
    mhash = _model_fingerprint(sub_model, rates)
    model_changed = force_full || (mhash != cache.last_model_hash)
    if model_changed
        cache.last_model_hash = mhash
        @inbounds for v in 1:cache.ntotal
            _swap_P_for_write!(cache, v)
            cache.last_P_subs[v] = -1.0
        end
    end

    dirty_nodes = _collect_dirty_postorder!(cache.dirty_postorder, cache.stack_buf, cache.visited_buf, tree, model_changed)
    last_P = cache.last_P_subs
    use_threads = cache.threaded && (Threads.nthreads() > 1)
    any_sc = cache.any_scaled
    track_sc = cache.ever_scaled
    dense_dirty = cache.dense_dirty
    empty!(dense_dirty)
    pi_single = is_mix ? nothing : frequencies(sub_model)
    r = root_node(tree)

    # I3: For high-state models (20-state AA, 61-state Codon), precompute dirty branch
    # transition matrices P_bufs[v] in parallel across threads using BLAS W_thr!
    if use_threads && ns >= 20 && length(dirty_nodes) >= 6
        dirty_br = cache.stack_buf
        length(dirty_br) < cache.ntotal && resize!(dirty_br, cache.ntotal)
        n_db = 0
        @inbounds for u in dirty_nodes
            for v in tree.children[u]
                sv = cache.subs_buf[v]
                if sv < 0.0 || !isfinite(sv)
                    cache.last_loglik = -Inf
                    return -Inf
                end
                if model_changed || sv != last_P[v]
                    _swap_P_for_write!(cache, v)
                    n_db += 1
                    dirty_br[n_db] = v
                end
            end
        end
        if n_db >= 6
            n_wP = min(Threads.nthreads(), n_db)
            while length(cache.W_thr) < n_wP
                push!(cache.W_thr, Matrix{Float64}(undef, ns, ns))
            end
            old_bt = BLAS.get_num_threads()
            old_bt > 1 && BLAS.set_num_threads(1)
            try
                Threads.@threads :static for tid in 1:n_wP
                    local lo_t = ((tid - 1) * n_db) ÷ n_wP + 1
                    local hi_t = (tid * n_db) ÷ n_wP
                    local W_tid = cache.W_thr[tid]
                    @inbounds for idx in lo_t:hi_t
                        local vt = dirty_br[idx]
                        local svt = cache.subs_buf[vt]
                        local P_vt = cache.P_bufs[vt]
                        if is_mix
                            _compute_branch_P!(P_vt, models::Vector{AbstractSubstitutionModel}, rates, svt, nc)
                        else
                            _compute_branch_P_single!(P_vt, W_tid, sub_model, rates, svt, nc)
                        end
                        last_P[vt] = svt
                    end
                end
            finally
                old_bt > 1 && BLAS.set_num_threads(old_bt)
            end
            model_changed = false
        end
    end

    # Stage A: Resolve P_bufs & repeat maps in postorder; contract compressed lower nodes serially
    # and queue dense near-root nodes for single-barrier multi-threaded SIMD execution (Stage B)!
    W_seq = cache.W_thr[1]
    @inbounds for u in dirty_nodes
        if cache.active_slot[u] == cache.saved_slot[u]
            cache.active_slot[u] = 3 - cache.active_slot[u]
        end
        new_slot = cache.active_slot[u]
        ch = tree.children[u]
        for v in ch
            sv = cache.subs_buf[v]
            if sv < 0.0 || !isfinite(sv)
                cache.last_loglik = -Inf
                return -Inf
            end
            if model_changed || sv != last_P[v]
                _swap_P_for_write!(cache, v)
                P_v = cache.P_bufs[v]
                if is_mix
                    _compute_branch_P!(P_v, models::Vector{AbstractSubstitutionModel}, rates, sv, nc)
                else
                    _compute_branch_P_single!(P_v, W_seq, sub_model, rates, sv, nc)
                end
                last_P[v] = sv
            end
        end

        if length(ch) == 2
            c1, c2 = ch[1], ch[2]
            rm = _ensure_binary_repeat_map!(cache, u, c1, c2)
            if rm.is_dense
                push!(dense_dirty, u)
            else
                sc_u = _contract_repeat_node_binary!(cache, u, new_slot, c1, c2, rm, false, track_sc)
                if sc_u
                    any_sc = true
                    track_sc = true
                end
            end
        else
            # Flush any dense children before multifurcating contraction (e.g. unrooted degree-3 root)
            if !isempty(dense_dirty)
                _, sc_d = _hybrid_dense_and_root_range!(
                    cache, tree, dense_dirty, false, r, 1, np, is_mix, models, pi_single, weights, track_sc
                )
                empty!(dense_dirty)
                if sc_d; any_sc = true; track_sc = true; end
            end
            sc_u = _repeat_contract_multifurcating!(cache, u, new_slot, ch, track_sc)
            if sc_u
                any_sc = true
                track_sc = true
            end
        end
    end

    rm_r = cache.rmaps[r][cache.rmap_slot[r]]

    # Stage B: If root is in the dense tier, execute ALL dense_dirty nodes + root accumulation
    # inside ONE single Threads.@threads :static pattern-slice barrier!
    # Bind track_sc / any_sc in immutable `let` blocks so Julia NEVER Core.Box-es them!
    total_ll = if rm_r.is_dense
        nw = use_threads ? min(Threads.nthreads(), max(1, np ÷ 64)) : 1
        if nw > 1 && (length(dense_dirty) > 0 || (np * nc) >= 4_096)
            if length(cache.local_ll) < nw
                resize!(cache.local_ll, nw)
                resize!(cache.worker_scaled, nw)
            end
            let track_sc_b = track_sc
                Threads.@threads :static for tid in 1:nw
                    local p_lo_t = ((tid - 1) * np) ÷ nw + 1
                    local p_hi_t = (tid * np) ÷ nw
                    local ll_t, sc_t = _hybrid_dense_and_root_range!(
                        cache, tree, dense_dirty, true, r, p_lo_t, p_hi_t,
                        is_mix, models, pi_single, weights, track_sc_b
                    )
                    cache.local_ll[tid] = ll_t
                    cache.worker_scaled[tid] = sc_t
                end
            end
            s_ll = 0.0
            @inbounds for tid in 1:nw
                s_ll += cache.local_ll[tid]
                if cache.worker_scaled[tid]
                    any_sc = true
                    track_sc = true
                end
            end
            s_ll
        else
            ll_s, sc_s = _hybrid_dense_and_root_range!(
                cache, tree, dense_dirty, true, r, 1, np,
                is_mix, models, pi_single, weights, track_sc
            )
            if sc_s; any_sc = true; track_sc = true; end
            ll_s
        end
    else
        # Pure compressed root path (MERS, Flu HA, 1-thread, unrooted root, or ns > 4)
        r_slot = cache.active_slot[r]
        nq_r = rm_r.nuniq
        rw = if rm_r.topo_sig == UInt64(1) && nq_r == np
            # Identity pat_to_uniq (multifurcating unrooted root): use cache.weights directly!
            cache.weights
        else
            rw_buf = cache.root_uniq_weights
            if r != cache.root_weights_node || rm_r.topo_sig == UInt64(0) || rm_r.topo_sig != cache.root_weights_sig
                @inbounds for q in 1:nq_r
                    rw_buf[q] = 0.0
                end
                p2u_r = rm_r.pat_to_uniq
                pat_w = cache.weights
                @inbounds for p in 1:np
                    rw_buf[p2u_r[p]] += pat_w[p]
                end
                cache.root_weights_node = r
                cache.root_weights_sig = rm_r.topo_sig
            end
            rw_buf
        end
        root_p = cache.partials[r][r_slot]
        root_sc = cache.cum_scales[r][r_slot]
        if use_threads && (nq_r * nc) >= 16_384
            nw = min(Threads.nthreads(), max(1, nq_r ÷ 256))
            if length(cache.local_ll) < nw
                resize!(cache.local_ll, nw)
            end
            let any_sc_r = any_sc
                Threads.@threads :static for tid in 1:nw
                    local q_lo_t = ((tid - 1) * nq_r) ÷ nw + 1
                    local q_hi_t = (tid * nq_r) ÷ nw
                    cache.local_ll[tid] = _repeat_root_ll_range(
                        root_p, root_sc, rw, weights, pi_single, models, is_mix, ns, nc, any_sc_r, q_lo_t, q_hi_t
                    )
                end
            end
            s_ll = 0.0
            @inbounds for tid in 1:nw
                s_ll += cache.local_ll[tid]
            end
            s_ll
        else
            _repeat_root_ll_range(
                root_p, root_sc, rw, weights, pi_single, models, is_mix, ns, nc, any_sc, 1, nq_r
            )
        end
    end

    cache.any_scaled = any_sc
    if track_sc
        cache.ever_scaled = true
    end

    if !isfinite(total_ll)
        cache.last_loglik = -Inf
        return -Inf
    end
    clear_dirty!(tree)
    cache.partials_valid = true
    cache.last_loglik = total_ll
    return total_ll
end

"""Diagnostic helper: return `(total_unique_entries, dense_entries, compression_ratio)` across all internal nodes."""
function repeat_compression_stats(cache::SiteRepeatLikelihoodCache)
    tot_u = 0
    n_int = cache.ntotal - cache.ntips
    for u in (cache.ntips + 1):cache.ntotal
        tot_u += cache.rmaps[u][cache.rmap_slot[u]].nuniq
    end
    dense = n_int * cache.npatterns
    return (unique_entries = tot_u, dense_entries = dense, ratio = dense / max(tot_u, 1))
end

# ==============================================================================
# I1: Analytical Gradient & Full Frechet Adjoint Support on SiteRepeatLikelihoodCache
# ==============================================================================

function _ensure_native_grad_cache!(
    cache::SiteRepeatLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel
)::TreeLikelihoodCache
    nc = cache.native_grad_cache
    eff_nc = effective_ncategories(sub_model, rate_model)
    if nc === nothing || nc.ncats != eff_nc || nc.threaded != cache.threaded
        nc = TreeLikelihoodCache(cache.aln, tree, sub_model, rate_model; threaded = cache.threaded)
        cache.native_grad_cache = nc
    end
    return nc
end

function loglikelihood_and_branch_gradient!(
    grad_subs::AbstractVector{Float64},
    cache::SiteRepeatLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock()
)
    nc = _ensure_native_grad_cache!(cache, tree, sub_model, rate_model)
    ll = loglikelihood_and_branch_gradient!(grad_subs, nc, tree, sub_model, rate_model, clock)
    cache.partials_valid = false
    cache.last_loglik = ll
    return ll
end

function loglikelihood_and_height_gradient!(
    grad_heights::AbstractVector{Float64},
    cache::SiteRepeatLikelihoodCache,
    tree::TimeTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = StrictClock(1.0)
)
    nc = _ensure_native_grad_cache!(cache, tree, sub_model, rate_model)
    ll, grad_subs = loglikelihood_and_height_gradient!(grad_heights, nc, tree, sub_model, rate_model, clock)
    cache.partials_valid = false
    cache.last_loglik = ll
    return ll, grad_subs
end

function loglikelihood_and_full_adjoint(
    cache::SiteRepeatLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock()
)
    nc = _ensure_native_grad_cache!(cache, tree, sub_model, rate_model)
    adj = loglikelihood_and_full_adjoint(nc, tree, sub_model, rate_model, clock)
    cache.partials_valid = false
    cache.last_loglik = adj.loglik
    return adj
end
