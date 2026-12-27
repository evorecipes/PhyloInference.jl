# ==============================================================================
# src/likelihood/pruning.jl
# High-performance Felsenstein pruning engine with:
# - Site-pattern compression & compact Int32 tip states (with ns+1 gap padding)
# - Branchless SIMD fused binary node kernels (Tip×Tip, Tip×Int, Int×Int)
# - Lazy underflow detection (zero scaling overhead & 1-log root on normal trees,
#   exact log-scaling protection on deep trees!)
# - Cached branch transition matrices P_bufs (skips clean sibling edges on dirty moves)
# - Zero-allocation postorder traversal + single-barrier Threads.@threads :static
# - Double-buffered dirty-node incremental updates & O(1) MCMC rollback
# - AbstractLikelihoodCache / AbstractLikelihoodBackend interface for BEAGLE
# ==============================================================================

const _SCALE_THRESHOLD = 1e-30
const _SCALE_POW2 = ldexp(1.0, 128)
const _LOG_INV_SCALE_POW2 = -128.0 * log(2.0)

# Global counter of active outer multi-chain Threads.@spawn pools:
# suppresses inner site-level Threads.@threads :static (avoiding Julia 1.13
# nested-:static errors AND preventing thread oversubscription across chains).
const _OUTER_PARALLEL_CHAINS = Threads.Atomic{Int}(0)
@inline _inner_nthreads(threaded::Bool)::Int =
    (threaded && _OUTER_PARALLEL_CHAINS[] == 0) ? Threads.nthreads() : 1

"""
    AbstractLikelihoodCache

Abstract supertype for reusable phylogenetic tree likelihood workspaces
([`TreeLikelihoodCache`](@ref) for native Julia CPU, [`BeagleTreeLikelihoodCache`](@ref)
for `libhmsbeagle` CPU/SSE/GPU).
"""
abstract type AbstractLikelihoodCache end

"""
    AbstractLikelihoodBackend

Abstract supertype selecting the pruning likelihood execution backend inside
[`PhyloCTMC`](@ref):
- [`NativeBackend`](@ref) (default): pure-Julia fused tip-aware SIMD/BLAS + `Threads.@threads`
- [`BeagleBackend`](@ref): `libhmsbeagle` C-API (CPU SSE 1t/Nt, OpenCL/CUDA GPU)
"""
abstract type AbstractLikelihoodBackend end

"""Default pure-Julia fused SIMD/BLAS + multi-threaded pruning backend."""
struct NativeBackend <: AbstractLikelihoodBackend
    threaded::Bool
end
NativeBackend(; threaded::Bool = true) = NativeBackend(threaded)

"""Expand `(sub_model, rate_model)` into flat component lists `(models, rates, weights)`."""
function _expand_rate_components(sub_model::AbstractSubstitutionModel, rate_model::AbstractRateModel)
    rr = category_rates(rate_model)
    rw = category_weights(rate_model)
    if sub_model isa MixtureSubstitutionModel
        km = ncomponents(sub_model)
        kr = length(rr)
        M = km * kr
        models = Vector{AbstractSubstitutionModel}(undef, M)
        rates = Vector{Float64}(undef, M)
        weights = Vector{Float64}(undef, M)
        idx = 1
        for i in 1:km, j in 1:kr
            models[idx] = sub_model.components[i]
            rates[idx] = sub_model.rates[i] * rr[j]
            weights[idx] = sub_model.weights[i] * rw[j]
            idx += 1
        end
        return models, rates, weights
    else
        kr = length(rr)
        models = AbstractSubstitutionModel[sub_model for _ in 1:kr]
        return models, rr, rw
    end
end

effective_ncategories(sub_model::AbstractSubstitutionModel, rate_model::AbstractRateModel) =
    (sub_model isa MixtureSubstitutionModel ? ncomponents(sub_model) : 1) * ncategories(rate_model)

"""
    TreeLikelihoodCache <: AbstractLikelihoodCache

Pre-allocated, double-buffered workspace for zero-allocation Felsenstein
pruning likelihood and linear-time \$O(N)\$ gradient evaluation.
"""
mutable struct TreeLikelihoodCache <: AbstractLikelihoodCache
    nstates::Int
    npatterns::Int
    ncats::Int
    ntips::Int
    ntotal::Int
    weights::Vector{Int}
    # Compact unambiguous tip states (1..ns, ns+1 for gap/N, 0 for partial IUPAC)
    tip_states::Vector{Vector{Int32}}
    tip_is_compact::Vector{Bool}
    # Double-buffered downward partial likelihoods: partials[u][slot] is (ns × np × nc)
    partials::Vector{NTuple{2, Array{Float64, 3}}}
    # Double-buffered cumulative downward log-scaling factors: cum_scales[u][slot] is (np × nc)
    cum_scales::Vector{NTuple{2, Matrix{Float64}}}
    # Active & saved buffer slot indices (1 or 2) for O(1) MCMC rollback
    active_slot::Vector{Int}
    saved_slot::Vector{Int}
    # Cached branch transition matrices P_bufs[u] (ns × (ns+1) × nc) & derivatives dP_bufs[u]
    # Double-buffered via O(1) pointer swap on write (P_bufs_alt / last_P_subs_alt) so rejected
    # MCMC moves never clobber accepted transition matrices (RevBayes PR #1136 trick).
    P_bufs::Vector{Array{Float64, 3}}
    P_bufs_alt::Vector{Array{Float64, 3}}
    dP_bufs::Vector{Array{Float64, 3}}
    last_P_subs::Vector{Float64}
    last_P_subs_alt::Vector{Float64}
    P_dirty::BitVector
    P_swapped::Vector{Int}
    last_model_hash::UInt64
    saved_model_hash::UInt64
    # Cached child-to-parent messages msg_bufs[u] (ns × np × nc) (lazily allocated for gradients/adjoints!)
    msg_bufs::Vector{Array{Float64, 3}}
    # M1: Per-thread L1/L2-resident scratch matrices for ns != 4 hot-loop DGEMM
    msg1_thr::Vector{Matrix{Float64}}
    msg2_thr::Vector{Matrix{Float64}}
    W_thr::Vector{Matrix{Float64}}
    adjoint_ready::Bool
    # Upward (root-side) partial likelihoods for O(N) gradient pass (lazily allocated)
    up_partials::Vector{Array{Float64, 3}}
    up_scales::Vector{Matrix{Float64}}
    # Cached eigendecomposition for closed-form models (JC69/K80/F81/HKY85/TN93/PoissonAA)
    last_ecache::Union{Nothing, ReversibleEigenCache}
    last_ecache_hash::UInt64
    # Scratch vectors & matrices (zero per-call allocation!)
    subs_buf::Vector{Float64}
    post_buf::Vector{Int}
    pre_buf::Vector{Int}
    stack_buf::Vector{Int}
    visited_buf::Vector{Bool}
    dirty_postorder::Vector{Int}
    local_ll::Vector{Float64}
    worker_scaled::Vector{Bool}
    cat_loglik::Matrix{Float64}   # np × nc
    cat_post::Matrix{Float64}     # np × nc
    pattern_ll::Vector{Float64}   # np
    grad_scratch::Matrix{Float64} # ns × np
    q_buf::Array{Float64, 3}      # ns × np × nc
    # Lazy per-thread gradient/adjoint scratch buffers (allocated in _ensure_adjoint_buffers!)
    grad_subs_thr::Vector{Vector{Float64}}
    grad_cat_thr::Vector{Vector{Float64}}
    M_acc_thr::Vector{Matrix{Float64}}
    H_vc_thr::Vector{Matrix{Float64}}
    f_tmp1_thr::Vector{Matrix{Float64}}
    f_tmp2_thr::Vector{Matrix{Float64}}
    f_exp_thr::Vector{Vector{Float64}}
    H_acc_thr::Vector{Array{Float64, 4}}
    grad_pi_thr::Vector{Vector{Float64}}
    grad_cw_thr::Vector{Vector{Float64}}
    # Thread-private L2-resident tile buffers for DNA4 O(N) gradient/adjoint (4 x BLK x nc x nint)
    tile_cp_thr::Vector{Array{Float64, 4}}
    tile_msg_thr::Vector{Array{Float64, 4}}
    tile_up_thr::Vector{Array{Float64, 4}}
    tile_sc_thr::Vector{Array{Float64, 3}}
    grad_subs_tmp::Vector{Float64}
    # Underflow-scaling state (double-buffered for O(1) rollback)
    any_scaled::Bool
    saved_any_scaled::Bool
    # Full-alignment partials coherence flag (set false by L2-tiled adjoint, restored on next full prune)
    partials_valid::Bool
    saved_partials_valid::Bool
    # Threading enable flag
    threaded::Bool
    # Last cached log-likelihood (and saved for rollback)
    last_loglik::Float64
    saved_loglik::Float64
end

function TreeLikelihoodCache(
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

    partials = Vector{NTuple{2, Array{Float64, 3}}}(undef, ntot)
    cum_scales = Vector{NTuple{2, Matrix{Float64}}}(undef, ntot)
    tip_states = Vector{Vector{Int32}}(undef, nt)
    tip_is_compact = Vector{Bool}(undef, nt)

    for i in 1:nt
        src = pats.tip_partials[tip_map[i]]
        sts = Vector{Int32}(undef, np)
        all_compact = true
        @inbounds for p in 1:np
            found = Int32(0)
            n_ones = 0
            valid_one_hot = true
            for s in 1:ns
                v = src[s, p]
                if v == 1.0
                    found = Int32(s)
                    n_ones += 1
                elseif v != 0.0
                    valid_one_hot = false
                    break
                end
            end
            if valid_one_hot && n_ones == 1
                sts[p] = found
            elseif valid_one_hot && n_ones == ns
                sts[p] = Int32(ns + 1)
            else
                sts[p] = Int32(0)
                all_compact = false
            end
        end
        tip_states[i] = sts
        tip_is_compact[i] = all_compact
        if all_compact
            # M1: Defer compact-tip partial arrays until _ensure_adjoint_buffers! (saves ~400 MB on 64t AA!)
            empty_p = Array{Float64, 3}(undef, 0, 0, 0)
            empty_sc = Matrix{Float64}(undef, 0, 0)
            partials[i] = (empty_p, empty_p)
            cum_scales[i] = (empty_sc, empty_sc)
        else
            tip_arr = Array{Float64, 3}(undef, ns, np, nc)
            for c in 1:nc
                copyto!(view(tip_arr, :, :, c), src)
            end
            sc = zeros(Float64, np, nc)
            partials[i] = (tip_arr, tip_arr)
            cum_scales[i] = (sc, sc)
        end
    end

    for u in (nt + 1):ntot
        partials[u] = (ones(Float64, ns, np, nc), ones(Float64, ns, np, nc))
        cum_scales[u] = (zeros(Float64, np, nc), zeros(Float64, np, nc))
    end

    P_bufs = [ones(Float64, ns, ns + 1, nc) for _ in 1:ntot]
    P_bufs_alt = [ones(Float64, ns, ns + 1, nc) for _ in 1:ntot]
    # M1: Lazily allocate gradient/adjoint buffers ONLY when populate_msgs=true / gradients are called!
    dP_bufs = [Array{Float64, 3}(undef, 0, 0, 0) for _ in 1:ntot]
    msg_bufs = [Array{Float64, 3}(undef, 0, 0, 0) for _ in 1:ntot]
    up_partials = [Array{Float64, 3}(undef, 0, 0, 0) for _ in 1:ntot]
    up_scales = [Matrix{Float64}(undef, 0, 0) for _ in 1:ntot]

    n_thr = max(Threads.nthreads(), 1)
    msg_ns = ns == 4 ? 0 : ns
    msg_np = ns == 4 ? 0 : np
    msg1_thr = [Matrix{Float64}(undef, msg_ns, msg_np) for _ in 1:n_thr]
    msg2_thr = [Matrix{Float64}(undef, msg_ns, msg_np) for _ in 1:n_thr]
    W_thr = [Matrix{Float64}(undef, msg_ns, msg_ns) for _ in 1:n_thr]

    return TreeLikelihoodCache(
        ns, np, nc, nt, ntot, copy(pats.weights),
        tip_states, tip_is_compact,
        partials, cum_scales,
        ones(Int, ntot), ones(Int, ntot),
        P_bufs, P_bufs_alt, dP_bufs,
        fill(-1.0, ntot), fill(-1.0, ntot),
        falses(ntot), sizehint!(Int[], ntot),
        UInt64(0), UInt64(0),
        msg_bufs, msg1_thr, msg2_thr, W_thr, false,
        up_partials, up_scales,
        nothing, UInt64(0),
        zeros(Float64, ntot),
        sizehint!(Int[], ntot - nt),
        sizehint!(Int[], ntot),
        sizehint!(Int[], ntot),
        falses(ntot),
        sizehint!(Int[], ntot - nt),
        zeros(Float64, n_thr),
        falses(n_thr),
        Matrix{Float64}(undef, np, nc),
        Matrix{Float64}(undef, np, nc),
        Vector{Float64}(undef, np),
        Matrix{Float64}(undef, 0, 0),
        Array{Float64, 3}(undef, 0, 0, 0),
        Vector{Float64}[],
        Vector{Float64}[],
        Matrix{Float64}[],
        Matrix{Float64}[],
        Matrix{Float64}[],
        Matrix{Float64}[],
        Vector{Float64}[],
        Array{Float64, 4}[],
        Vector{Float64}[],
        Vector{Float64}[],
        Array{Float64, 4}[],
        Array{Float64, 4}[],
        Array{Float64, 4}[],
        Array{Float64, 3}[],
        Float64[],
        false, false,
        true, true,
        threaded,
        -Inf, -Inf
    )
end

# Lightweight buffer allocator for L2-tiled DNA4 single-barrier gradient/adjoint kernels:
# allocates ONLY dP_bufs and compact thread-private L2 tile buffers (ZERO msg_bufs, ZERO full up_partials, ZERO tip partials!).
function _ensure_dna4_tile_buffers!(cache::TreeLikelihoodCache, nw::Int, blk::Int)
    ns = cache.nstates; nc = cache.ncats
    nt = cache.ntips; ntot = cache.ntotal
    nint = ntot - nt
    ncols_dP = ns == 4 ? 5 : ns
    @inbounds for u in 1:ntot
        if isempty(cache.dP_bufs[u]) || size(cache.dP_bufs[u], 2) != ncols_dP
            cache.dP_bufs[u] = zeros(Float64, ns, ncols_dP, nc)
        end
    end
    while length(cache.tile_cp_thr) < nw
        push!(cache.tile_cp_thr, Array{Float64, 4}(undef, 4, blk, nc, nint))
        push!(cache.tile_msg_thr, Array{Float64, 4}(undef, 4, blk, nc, nint))
        push!(cache.tile_up_thr, Array{Float64, 4}(undef, 4, blk, nc, nint))
        push!(cache.tile_sc_thr, Array{Float64, 3}(undef, blk, nc, nint))
    end
    return nothing
end

function _ensure_adjoint_buffers!(cache::TreeLikelihoodCache)
    cache.adjoint_ready && return nothing
    ns = cache.nstates; np = cache.npatterns; nc = cache.ncats
    nt = cache.ntips; ntot = cache.ntotal
    ncols_dP = ns == 4 ? 5 : ns
    for u in 1:ntot
        if isempty(cache.dP_bufs[u]) || size(cache.dP_bufs[u], 2) != ncols_dP
            cache.dP_bufs[u] = zeros(Float64, ns, ncols_dP, nc)
        end
        if isempty(cache.msg_bufs[u])
            cache.msg_bufs[u] = Array{Float64, 3}(undef, ns, np, nc)
        end
        if isempty(cache.up_partials[u])
            cache.up_partials[u] = Array{Float64, 3}(undef, ns, np, nc)
        end
        if isempty(cache.up_scales[u])
            cache.up_scales[u] = zeros(Float64, np, nc)
        end
    end
    for i in 1:nt
        if cache.tip_is_compact[i] && isempty(cache.partials[i][1])
            tip_arr = zeros(Float64, ns, np, nc)
            sts = cache.tip_states[i]
            @inbounds for p in 1:np
                st = sts[p]
                if st == ns + 1
                    for c in 1:nc, s in 1:ns
                        tip_arr[s, p, c] = 1.0
                    end
                elseif 1 <= st <= ns
                    for c in 1:nc
                        tip_arr[st, p, c] = 1.0
                    end
                end
            end
            sc = zeros(Float64, np, nc)
            cache.partials[i] = (tip_arr, tip_arr)
            cache.cum_scales[i] = (sc, sc)
        end
    end
    if isempty(cache.grad_scratch)
        cache.grad_scratch = Matrix{Float64}(undef, ns, np)
    end
    if isempty(cache.q_buf)
        cache.q_buf = Array{Float64, 3}(undef, ns, np, nc)
    end
    n_thr = max(Threads.nthreads(), 1)
    if isempty(cache.grad_subs_thr)
        cache.grad_subs_thr = [zeros(Float64, ntot) for _ in 1:n_thr]
        cache.grad_cat_thr = [zeros(Float64, nc) for _ in 1:n_thr]
        cache.M_acc_thr = [zeros(Float64, ns, ns) for _ in 1:n_thr]
        cache.H_vc_thr = [Matrix{Float64}(undef, ns, ns) for _ in 1:n_thr]
        cache.f_tmp1_thr = [Matrix{Float64}(undef, ns, ns) for _ in 1:n_thr]
        cache.f_tmp2_thr = [Matrix{Float64}(undef, ns, ns) for _ in 1:n_thr]
        cache.f_exp_thr = [Vector{Float64}(undef, ns) for _ in 1:n_thr]
        cache.grad_subs_tmp = zeros(Float64, ntot)
    end
    cache.adjoint_ready = true
    return nothing
end

"""Return cached `ReversibleEigenCache` for `sub_model` without repeated LAPACK `eigen()`."""
@inline function _get_cached_eigen_cache(cache::TreeLikelihoodCache, sub_model::M) where {M<:AbstractSubstitutionModel}
    if hasfield(M, :cache)
        c = getfield(sub_model, :cache)
        if c isa ReversibleEigenCache
            return c
        end
    end
    mh = cache.last_model_hash
    if cache.last_ecache !== nothing && cache.last_ecache_hash == mh && mh != UInt64(0)
        return cache.last_ecache::ReversibleEigenCache
    end
    ec = eigen_cache(sub_model)
    cache.last_ecache = ec
    cache.last_ecache_hash = mh
    return ec
end

@inline function _swap_P_for_write!(cache::TreeLikelihoodCache, v::Int)
    @inbounds if !cache.P_dirty[v]
        cache.P_dirty[v] = true
        push!(cache.P_swapped, v)
        cache.P_bufs[v], cache.P_bufs_alt[v] = cache.P_bufs_alt[v], cache.P_bufs[v]
        cache.last_P_subs[v], cache.last_P_subs_alt[v] = cache.last_P_subs_alt[v], cache.last_P_subs[v]
    end
    return nothing
end

"""Save active double-buffer slot indices before an MCMC proposal for O(1) rollback."""
function checkpoint_cache!(cache::TreeLikelihoodCache)
    copyto!(cache.saved_slot, cache.active_slot)
    @inbounds for v in cache.P_swapped
        cache.P_dirty[v] = false
    end
    empty!(cache.P_swapped)
    cache.saved_model_hash = cache.last_model_hash
    cache.saved_any_scaled = cache.any_scaled
    cache.saved_partials_valid = cache.partials_valid
    cache.saved_loglik = cache.last_loglik
    return cache
end

"""Restore double-buffer slot indices after a rejected MCMC proposal in O(1) time."""
function rollback_cache!(cache::TreeLikelihoodCache)
    copyto!(cache.active_slot, cache.saved_slot)
    @inbounds for v in cache.P_swapped
        cache.P_bufs[v], cache.P_bufs_alt[v] = cache.P_bufs_alt[v], cache.P_bufs[v]
        cache.last_P_subs[v], cache.last_P_subs_alt[v] = cache.last_P_subs_alt[v], cache.last_P_subs[v]
        cache.P_dirty[v] = false
    end
    empty!(cache.P_swapped)
    cache.last_model_hash = cache.saved_model_hash
    if cache.any_scaled && !cache.saved_any_scaled
        # Clear any scale buffers written by the rejected proposal so fast unscaled path stays exact
        for u in (cache.ntips + 1):cache.ntotal
            fill!(cache.cum_scales[u][1], 0.0)
            fill!(cache.cum_scales[u][2], 0.0)
        end
    end
    cache.any_scaled = cache.saved_any_scaled
    cache.partials_valid = cache.saved_partials_valid
    cache.last_loglik = cache.saved_loglik
    return cache
end

@inline _invalidate_cache_partials!(::AbstractLikelihoodCache) = nothing
@inline function _invalidate_cache_partials!(cache::TreeLikelihoodCache)
    cache.partials_valid = false
    return cache
end

# Zero-allocation iterative postorder traversal collecting dirty internal nodes
function _collect_dirty_postorder!(
    dirty_out::Vector{Int},
    stack::Vector{Int},
    visited::Vector{Bool},
    tree::AbstractPhyloTree,
    force_full::Bool
)
    empty!(dirty_out)
    empty!(stack)
    r = root_node(tree)
    nt = ntips(tree)
    if !force_full && !tree.dirty[r]
        return dirty_out
    end
    push!(stack, r)
    visited[r] = false
    @inbounds while !isempty(stack)
        u = stack[end]
        if visited[u]
            pop!(stack)
            if u > nt
                push!(dirty_out, u)
            end
        else
            visited[u] = true
            for c in tree.children[u]
                if c > nt && (force_full || tree.dirty[c])
                    push!(stack, c)
                    visited[c] = false
                end
            end
        end
    end
    return dirty_out
end

# Lightweight fingerprint of (sub_model, rate_model) to skip redundant P_bufs recomputation
@inline function _model_fingerprint(sub_model::HKY85, rates::Vector{Float64})::UInt64
    pv = frequencies(sub_model)
    h = hash(sub_model.kappa, hash(pv[1], hash(pv[2], hash(pv[3], hash(pv[4], objectid(HKY85))))))
    @inbounds for r in rates
        h = hash(r, h)
    end
    return h
end

@inline function _model_fingerprint(sub_model::DiscreteTraitModel, rates::Vector{Float64})::UInt64
    h = objectid(DiscreteTraitModel)
    h = hash(sub_model.symmetric, hash(sub_model.is_valid, h))
    @inbounds for v in sub_model.Q
        h = hash(v, h)
    end
    @inbounds for v in sub_model.pi
        h = hash(v, h)
    end
    @inbounds for r in rates
        h = hash(r, h)
    end
    return h
end

@inline function _model_fingerprint(::JC69, rates::Vector{Float64})::UInt64
    h = objectid(JC69)
    @inbounds for r in rates; h = hash(r, h); end
    return h
end

@inline function _model_fingerprint(m::K80, rates::Vector{Float64})::UInt64
    h = hash(m.kappa, objectid(K80))
    @inbounds for r in rates; h = hash(r, h); end
    return h
end

@inline function _model_fingerprint(m::F81, rates::Vector{Float64})::UInt64
    h = objectid(F81)
    @inbounds for v in m.pi; h = hash(v, h); end
    @inbounds for r in rates; h = hash(r, h); end
    return h
end

@inline function _model_fingerprint(m::TN93, rates::Vector{Float64})::UInt64
    h = hash(m.kappa1, hash(m.kappa2, objectid(TN93)))
    @inbounds for v in m.pi; h = hash(v, h); end
    @inbounds for r in rates; h = hash(r, h); end
    return h
end

@inline function _model_fingerprint(m::PoissonAA, rates::Vector{Float64})::UInt64
    h = objectid(PoissonAA)
    @inbounds for v in m.pi; h = hash(v, h); end
    @inbounds for r in rates; h = hash(r, h); end
    return h
end

@inline function _model_fingerprint(sub_model::M, rates::Vector{Float64})::UInt64 where {M<:AbstractSubstitutionModel}
    h = objectid(M)
    if sub_model isa MixtureSubstitutionModel
        h = hash(sub_model.rates, h)
        for comp in sub_model.components
            h = hash(_model_fingerprint(comp, _UNIFORM_ONE), h)
        end
    elseif hasfield(M, :cache)
        c = getfield(sub_model, :cache)
        if c isa ReversibleEigenCache
            Q = c.Q
            pi_v = c.pi
            @inbounds for x in Q
                h = hash(x, h)
            end
            @inbounds for v in pi_v
                h = hash(v, h)
            end
        else
            Q = rate_matrix(sub_model)
            pi_v = frequencies(sub_model)
            @inbounds for x in Q
                h = hash(x, h)
            end
            @inbounds for v in pi_v
                h = hash(v, h)
            end
        end
    else
        Q = rate_matrix(sub_model)
        pi_v = frequencies(sub_model)
        @inbounds for x in Q
            h = hash(x, h)
        end
        @inbounds for v in pi_v
            h = hash(v, h)
        end
    end
    @inbounds for r in rates
        h = hash(r, h)
    end
    return h
end

# ------------------------------------------------------------------------------
# Branch Transition Probability Helpers
# ------------------------------------------------------------------------------

@inline function _compute_branch_P_single!(
    P_buf::Array{Float64, 3},
    sub_model::TN93,
    rates::Vector{Float64},
    s_v::Float64,
    nc::Int
)
    pi = sub_model.pi
    pi1 = pi[1]; pi2 = pi[2]; pi3 = pi[3]; pi4 = pi[4]
    piR = sub_model.pi_R
    piY = sub_model.pi_Y
    inv_piR = 1.0 / piR
    inv_piY = 1.0 / piY
    piY_piR = piY * inv_piR
    piR_piY = piR * inv_piY
    pi1_R = pi1 * inv_piR; pi3_R = pi3 * inv_piR
    pi2_Y = pi2 * inv_piY; pi4_Y = pi4 * inv_piY
    b = sub_model.beta
    l_tv = -b
    l_R  = -b * (sub_model.kappa1 * piR + piY)
    l_Y  = -b * (piR + sub_model.kappa2 * piY)
    @inbounds for c in 1:nc
        tf = max(rates[c] * s_v, 0.0)
        e_tv = exp(l_tv * tf)
        e_R  = exp(l_R * tf)
        e_Y  = exp(l_Y * tf)
        c_R  = 1.0 + piY_piR * e_tv
        c_Y  = 1.0 + piR_piY * e_tv
        c_tv = 1.0 - e_tv
        p1_tv = pi1 * c_tv; p2_tv = pi2 * c_tv; p3_tv = pi3 * c_tv; p4_tv = pi4 * c_tv
        p1_R  = pi1 * c_R;  p3_R  = pi3 * c_R
        p2_Y  = pi2 * c_Y;  p4_Y  = pi4 * c_Y
        t3_R  = pi3_R * e_R; t1_R = pi1_R * e_R
        t4_Y  = pi4_Y * e_Y; t2_Y = pi2_Y * e_Y
        P_buf[1, 1, c] = p1_R + t3_R
        P_buf[1, 2, c] = p2_tv
        P_buf[1, 3, c] = p3_R - t3_R
        P_buf[1, 4, c] = p4_tv
        P_buf[2, 1, c] = p1_tv
        P_buf[2, 2, c] = p2_Y + t4_Y
        P_buf[2, 3, c] = p3_tv
        P_buf[2, 4, c] = p4_Y - t4_Y
        P_buf[3, 1, c] = p1_R - t1_R
        P_buf[3, 2, c] = p2_tv
        P_buf[3, 3, c] = p3_R + t1_R
        P_buf[3, 4, c] = p4_tv
        P_buf[4, 1, c] = p1_tv
        P_buf[4, 2, c] = p2_Y - t2_Y
        P_buf[4, 3, c] = p3_tv
        P_buf[4, 4, c] = p4_Y + t2_Y
    end
    return P_buf
end

@inline function _compute_branch_P_single!(
    P_buf::Array{Float64, 3},
    sub_model::HKY85,
    rates::Vector{Float64},
    s_v::Float64,
    nc::Int
)
    return _compute_branch_P_single!(P_buf, sub_model.tn, rates, s_v, nc)
end

@inline function _compute_branch_P_single!(
    P_buf::Array{Float64, 3},
    sub_model::M,
    rates::Vector{Float64},
    s_v::Float64,
    nc::Int
) where {M<:AbstractSubstitutionModel}
    ns = size(P_buf, 1)
    @inbounds for c in 1:nc
        transition_matrix!(view(P_buf, :, 1:ns, c), sub_model, rates[c] * s_v)
    end
    return P_buf
end

@inline function _compute_branch_P_single!(
    P_buf::Array{Float64, 3},
    W::Matrix{Float64},
    sub_model::M,
    rates::Vector{Float64},
    s_v::Float64,
    nc::Int
) where {M<:AbstractSubstitutionModel}
    ns = size(P_buf, 1)
    if ns > 4 && hasfield(M, :cache)
        c_eig = getfield(sub_model, :cache)
        if c_eig isa ReversibleEigenCache
            @inbounds for c in 1:nc
                transition_matrix!(view(P_buf, :, 1:ns, c), W, c_eig, rates[c] * s_v)
            end
            return P_buf
        end
    end
    return _compute_branch_P_single!(P_buf, sub_model, rates, s_v, nc)
end

@inline function _compute_branch_P!(
    P_buf::Array{Float64, 3},
    models::Vector{AbstractSubstitutionModel},
    rates::Vector{Float64},
    s_v::Float64,
    nc::Int
)
    ns = size(P_buf, 1)
    @inbounds for c in 1:nc
        transition_matrix!(view(P_buf, :, 1:ns, c), models[c], rates[c] * s_v)
    end
    return P_buf
end

# Rare rescaling pass invoked ONLY when min_mmax < _SCALE_THRESHOLD!
# Uses exact IEEE-754 power-of-two scaling (2^128): zero divisions, zero log(), zero mantissa rounding!
@noinline function _rescale_4_slice!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    nc::Int,
    init_zero::Bool
)::Bool
    did_scale = false
    @inbounds for c in 1:nc
        for p in p_lo:p_hi
            v1 = dst[1, p, c]; v2 = dst[2, p, c]; v3 = dst[3, p, c]; v4 = dst[4, p, c]
            mmax = max(max(v1, v2), max(v3, v4))
            if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                lsc = 0.0
                while mmax < _SCALE_THRESHOLD
                    v1 *= _SCALE_POW2
                    v2 *= _SCALE_POW2
                    v3 *= _SCALE_POW2
                    v4 *= _SCALE_POW2
                    mmax *= _SCALE_POW2
                    lsc += _LOG_INV_SCALE_POW2
                end
                dst[1, p, c] = v1
                dst[2, p, c] = v2
                dst[3, p, c] = v3
                dst[4, p, c] = v4
                dst_sc[p, c] = init_zero ? lsc : (dst_sc[p, c] + lsc)
                did_scale = true
            elseif init_zero
                dst_sc[p, c] = 0.0
            end
        end
    end
    return did_scale
end

@noinline function _rescale_gen_slice!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    ns::Int,
    nc::Int,
    init_zero::Bool
)::Bool
    did_scale = false
    @inbounds for c in 1:nc
        for p in p_lo:p_hi
            mmax = 0.0
            for s in 1:ns
                v = dst[s, p, c]
                if v > mmax
                    mmax = v
                end
            end
            if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                mult = 1.0
                lsc = 0.0
                while mmax < _SCALE_THRESHOLD
                    mult *= _SCALE_POW2
                    mmax *= _SCALE_POW2
                    lsc += _LOG_INV_SCALE_POW2
                end
                @simd for s in 1:ns
                    dst[s, p, c] *= mult
                end
                dst_sc[p, c] = init_zero ? lsc : (dst_sc[p, c] + lsc)
                did_scale = true
            elseif init_zero
                dst_sc[p, c] = 0.0
            end
        end
    end
    return did_scale
end

# ------------------------------------------------------------------------------
# Branchless SIMD Fused 4-State DNA Binary Kernels (over pattern slice p_lo:p_hi)
# Returns `true` iff any site in p_lo:p_hi triggered underflow rescaling.
# ------------------------------------------------------------------------------

@inline function _fuse_bin4_tip_tip!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    P1::Array{Float64, 3},
    st1::Vector{Int32},
    P2::Array{Float64, 3},
    st2::Vector{Int32},
    p_lo::Int,
    p_hi::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    @inbounds for c in 1:nc
        @simd for p in p_lo:p_hi
            s1 = st1[p]
            s2 = st2[p]
            v1 = P1[1, s1, c] * P2[1, s2, c]
            v2 = P1[2, s1, c] * P2[2, s2, c]
            v3 = P1[3, s1, c] * P2[3, s2, c]
            v4 = P1[4, s1, c] * P2[4, s2, c]
            dst[1, p, c] = v1
            dst[2, p, c] = v2
            dst[3, p, c] = v3
            dst[4, p, c] = v4
            mmax = max(max(v1, v2), max(v3, v4))
            min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_4_slice!(dst, dst_sc, p_lo, p_hi, nc, true)
    elseif track_scale
        @inbounds for c in 1:nc, p in p_lo:p_hi
            dst_sc[p, c] = 0.0
        end
    end
    return false
end

@inline function _fuse_bin4_tip_int!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    P1::Array{Float64, 3},
    st1::Vector{Int32},
    P2::Array{Float64, 3},
    ch2::Array{Float64, 3},
    sc2::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    @inbounds for c in 1:nc
        q11 = P2[1, 1, c]; q12 = P2[1, 2, c]; q13 = P2[1, 3, c]; q14 = P2[1, 4, c]
        q21 = P2[2, 1, c]; q22 = P2[2, 2, c]; q23 = P2[2, 3, c]; q24 = P2[2, 4, c]
        q31 = P2[3, 1, c]; q32 = P2[3, 2, c]; q33 = P2[3, 3, c]; q34 = P2[3, 4, c]
        q41 = P2[4, 1, c]; q42 = P2[4, 2, c]; q43 = P2[4, 3, c]; q44 = P2[4, 4, c]
        @simd for p in p_lo:p_hi
            s1 = st1[p]
            u1 = ch2[1, p, c]; u2 = ch2[2, p, c]; u3 = ch2[3, p, c]; u4 = ch2[4, p, c]
            v1 = P1[1, s1, c] * muladd(q11, u1, muladd(q12, u2, muladd(q13, u3, q14 * u4)))
            v2 = P1[2, s1, c] * muladd(q21, u1, muladd(q22, u2, muladd(q23, u3, q24 * u4)))
            v3 = P1[3, s1, c] * muladd(q31, u1, muladd(q32, u2, muladd(q33, u3, q34 * u4)))
            v4 = P1[4, s1, c] * muladd(q41, u1, muladd(q42, u2, muladd(q43, u3, q44 * u4)))
            dst[1, p, c] = v1
            dst[2, p, c] = v2
            dst[3, p, c] = v3
            dst[4, p, c] = v4
            mmax = max(max(v1, v2), max(v3, v4))
            min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
        end
    end
    if track_scale
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                dst_sc[p, c] = sc2[p, c]
            end
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_4_slice!(dst, dst_sc, p_lo, p_hi, nc, !track_scale)
    end
    return false
end

@inline function _fuse_bin4_int_int!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    P1::Array{Float64, 3},
    ch1::Array{Float64, 3},
    sc1::Matrix{Float64},
    P2::Array{Float64, 3},
    ch2::Array{Float64, 3},
    sc2::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    @inbounds for c in 1:nc
        p11 = P1[1, 1, c]; p12 = P1[1, 2, c]; p13 = P1[1, 3, c]; p14 = P1[1, 4, c]
        p21 = P1[2, 1, c]; p22 = P1[2, 2, c]; p23 = P1[2, 3, c]; p24 = P1[2, 4, c]
        p31 = P1[3, 1, c]; p32 = P1[3, 2, c]; p33 = P1[3, 3, c]; p34 = P1[3, 4, c]
        p41 = P1[4, 1, c]; p42 = P1[4, 2, c]; p43 = P1[4, 3, c]; p44 = P1[4, 4, c]

        q11 = P2[1, 1, c]; q12 = P2[1, 2, c]; q13 = P2[1, 3, c]; q14 = P2[1, 4, c]
        q21 = P2[2, 1, c]; q22 = P2[2, 2, c]; q23 = P2[2, 3, c]; q24 = P2[2, 4, c]
        q31 = P2[3, 1, c]; q32 = P2[3, 2, c]; q33 = P2[3, 3, c]; q34 = P2[3, 4, c]
        q41 = P2[4, 1, c]; q42 = P2[4, 2, c]; q43 = P2[4, 3, c]; q44 = P2[4, 4, c]

        @simd for p in p_lo:p_hi
            a1 = ch1[1, p, c]; a2 = ch1[2, p, c]; a3 = ch1[3, p, c]; a4 = ch1[4, p, c]
            b1 = ch2[1, p, c]; b2 = ch2[2, p, c]; b3 = ch2[3, p, c]; b4 = ch2[4, p, c]
            v1 = muladd(p11, a1, muladd(p12, a2, muladd(p13, a3, p14 * a4))) *
                 muladd(q11, b1, muladd(q12, b2, muladd(q13, b3, q14 * b4)))
            v2 = muladd(p21, a1, muladd(p22, a2, muladd(p23, a3, p24 * a4))) *
                 muladd(q21, b1, muladd(q22, b2, muladd(q23, b3, q24 * b4)))
            v3 = muladd(p31, a1, muladd(p32, a2, muladd(p33, a3, p34 * a4))) *
                 muladd(q31, b1, muladd(q32, b2, muladd(q33, b3, q34 * b4)))
            v4 = muladd(p41, a1, muladd(p42, a2, muladd(p43, a3, p44 * a4))) *
                 muladd(q41, b1, muladd(q42, b2, muladd(q43, b3, q44 * b4)))
            dst[1, p, c] = v1
            dst[2, p, c] = v2
            dst[3, p, c] = v3
            dst[4, p, c] = v4
            mmax = max(max(v1, v2), max(v3, v4))
            min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
        end
    end
    if track_scale
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                dst_sc[p, c] = sc1[p, c] + sc2[p, c]
            end
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_4_slice!(dst, dst_sc, p_lo, p_hi, nc, !track_scale)
    end
    return false
end

# Fused 4-state DNA binary kernels that ALSO populate msg1 & msg2 in a single pass
# (eliminates 3x DRAM round-trip & unconditional rescaling in populate_msgs=true / gradients!)
@inline function _fuse_bin4_tip_tip_msgs!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    msg1::Array{Float64, 3},
    msg2::Array{Float64, 3},
    P1::Array{Float64, 3},
    st1::Vector{Int32},
    P2::Array{Float64, 3},
    st2::Vector{Int32},
    p_lo::Int,
    p_hi::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    @inbounds for c in 1:nc
        @simd for p in p_lo:p_hi
            s1 = st1[p]
            s2 = st2[p]
            a1 = P1[1, s1, c]; a2 = P1[2, s1, c]; a3 = P1[3, s1, c]; a4 = P1[4, s1, c]
            b1 = P2[1, s2, c]; b2 = P2[2, s2, c]; b3 = P2[3, s2, c]; b4 = P2[4, s2, c]
            msg1[1, p, c] = a1; msg1[2, p, c] = a2; msg1[3, p, c] = a3; msg1[4, p, c] = a4
            msg2[1, p, c] = b1; msg2[2, p, c] = b2; msg2[3, p, c] = b3; msg2[4, p, c] = b4
            v1 = a1 * b1; v2 = a2 * b2; v3 = a3 * b3; v4 = a4 * b4
            dst[1, p, c] = v1; dst[2, p, c] = v2; dst[3, p, c] = v3; dst[4, p, c] = v4
            mmax = max(max(v1, v2), max(v3, v4))
            min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_4_slice!(dst, dst_sc, p_lo, p_hi, nc, true)
    elseif track_scale
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                dst_sc[p, c] = 0.0
            end
        end
    end
    return false
end

@inline function _fuse_bin4_tip_int_msgs!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    msg1::Array{Float64, 3},
    msg2::Array{Float64, 3},
    P1::Array{Float64, 3},
    st1::Vector{Int32},
    P2::Array{Float64, 3},
    ch2::Array{Float64, 3},
    sc2::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    @inbounds for c in 1:nc
        q11 = P2[1, 1, c]; q12 = P2[1, 2, c]; q13 = P2[1, 3, c]; q14 = P2[1, 4, c]
        q21 = P2[2, 1, c]; q22 = P2[2, 2, c]; q23 = P2[2, 3, c]; q24 = P2[2, 4, c]
        q31 = P2[3, 1, c]; q32 = P2[3, 2, c]; q33 = P2[3, 3, c]; q34 = P2[3, 4, c]
        q41 = P2[4, 1, c]; q42 = P2[4, 2, c]; q43 = P2[4, 3, c]; q44 = P2[4, 4, c]
        @simd for p in p_lo:p_hi
            s1 = st1[p]
            a1 = P1[1, s1, c]; a2 = P1[2, s1, c]; a3 = P1[3, s1, c]; a4 = P1[4, s1, c]
            u1 = ch2[1, p, c]; u2 = ch2[2, p, c]; u3 = ch2[3, p, c]; u4 = ch2[4, p, c]
            b1 = muladd(q11, u1, muladd(q12, u2, muladd(q13, u3, q14 * u4)))
            b2 = muladd(q21, u1, muladd(q22, u2, muladd(q23, u3, q24 * u4)))
            b3 = muladd(q31, u1, muladd(q32, u2, muladd(q33, u3, q34 * u4)))
            b4 = muladd(q41, u1, muladd(q42, u2, muladd(q43, u3, q44 * u4)))
            msg1[1, p, c] = a1; msg1[2, p, c] = a2; msg1[3, p, c] = a3; msg1[4, p, c] = a4
            msg2[1, p, c] = b1; msg2[2, p, c] = b2; msg2[3, p, c] = b3; msg2[4, p, c] = b4
            v1 = a1 * b1; v2 = a2 * b2; v3 = a3 * b3; v4 = a4 * b4
            dst[1, p, c] = v1; dst[2, p, c] = v2; dst[3, p, c] = v3; dst[4, p, c] = v4
            mmax = max(max(v1, v2), max(v3, v4))
            min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
        end
    end
    if track_scale
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                dst_sc[p, c] = sc2[p, c]
            end
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_4_slice!(dst, dst_sc, p_lo, p_hi, nc, !track_scale)
    end
    return false
end

@inline function _fuse_bin4_int_int_msgs!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    msg1::Array{Float64, 3},
    msg2::Array{Float64, 3},
    P1::Array{Float64, 3},
    ch1::Array{Float64, 3},
    sc1::Matrix{Float64},
    P2::Array{Float64, 3},
    ch2::Array{Float64, 3},
    sc2::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    @inbounds for c in 1:nc
        p11 = P1[1, 1, c]; p12 = P1[1, 2, c]; p13 = P1[1, 3, c]; p14 = P1[1, 4, c]
        p21 = P1[2, 1, c]; p22 = P1[2, 2, c]; p23 = P1[2, 3, c]; p24 = P1[2, 4, c]
        p31 = P1[3, 1, c]; p32 = P1[3, 2, c]; p33 = P1[3, 3, c]; p34 = P1[3, 4, c]
        p41 = P1[4, 1, c]; p42 = P1[4, 2, c]; p43 = P1[4, 3, c]; p44 = P1[4, 4, c]
        q11 = P2[1, 1, c]; q12 = P2[1, 2, c]; q13 = P2[1, 3, c]; q14 = P2[1, 4, c]
        q21 = P2[2, 1, c]; q22 = P2[2, 2, c]; q23 = P2[2, 3, c]; q24 = P2[2, 4, c]
        q31 = P2[3, 1, c]; q32 = P2[3, 2, c]; q33 = P2[3, 3, c]; q34 = P2[3, 4, c]
        q41 = P2[4, 1, c]; q42 = P2[4, 2, c]; q43 = P2[4, 3, c]; q44 = P2[4, 4, c]
        @simd for p in p_lo:p_hi
            a1 = ch1[1, p, c]; a2 = ch1[2, p, c]; a3 = ch1[3, p, c]; a4 = ch1[4, p, c]
            b1 = ch2[1, p, c]; b2 = ch2[2, p, c]; b3 = ch2[3, p, c]; b4 = ch2[4, p, c]
            m1_1 = muladd(p11, a1, muladd(p12, a2, muladd(p13, a3, p14 * a4)))
            m1_2 = muladd(p21, a1, muladd(p22, a2, muladd(p23, a3, p24 * a4)))
            m1_3 = muladd(p31, a1, muladd(p32, a2, muladd(p33, a3, p34 * a4)))
            m1_4 = muladd(p41, a1, muladd(p42, a2, muladd(p43, a3, p44 * a4)))
            m2_1 = muladd(q11, b1, muladd(q12, b2, muladd(q13, b3, q14 * b4)))
            m2_2 = muladd(q21, b1, muladd(q22, b2, muladd(q23, b3, q24 * b4)))
            m2_3 = muladd(q31, b1, muladd(q32, b2, muladd(q33, b3, q34 * b4)))
            m2_4 = muladd(q41, b1, muladd(q42, b2, muladd(q43, b3, q44 * b4)))
            msg1[1, p, c] = m1_1; msg1[2, p, c] = m1_2; msg1[3, p, c] = m1_3; msg1[4, p, c] = m1_4
            msg2[1, p, c] = m2_1; msg2[2, p, c] = m2_2; msg2[3, p, c] = m2_3; msg2[4, p, c] = m2_4
            v1 = m1_1 * m2_1; v2 = m1_2 * m2_2; v3 = m1_3 * m2_3; v4 = m1_4 * m2_4
            dst[1, p, c] = v1; dst[2, p, c] = v2; dst[3, p, c] = v3; dst[4, p, c] = v4
            mmax = max(max(v1, v2), max(v3, v4))
            min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
        end
    end
    if track_scale
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                dst_sc[p, c] = sc1[p, c] + sc2[p, c]
            end
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_4_slice!(dst, dst_sc, p_lo, p_hi, nc, !track_scale)
    end
    return false
end

# ------------------------------------------------------------------------------
# General-State (ns = 20 AA, ns = 61 Codon) Tip-Aware & Range-Sliced Kernels
# ------------------------------------------------------------------------------

@inline function _fuse_bin_gen_tip_tip!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    P1::Array{Float64, 3},
    st1::Vector{Int32},
    P2::Array{Float64, 3},
    st2::Vector{Int32},
    p_lo::Int,
    p_hi::Int,
    ns::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    @inbounds for c in 1:nc
        for p in p_lo:p_hi
            s1 = st1[p]
            s2 = st2[p]
            mmax = 0.0
            @simd for s in 1:ns
                v = P1[s, s1, c] * P2[s, s2, c]
                dst[s, p, c] = v
                mmax = max(mmax, v)
            end
            min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_gen_slice!(dst, dst_sc, p_lo, p_hi, ns, nc, true)
    elseif track_scale
        @inbounds for c in 1:nc, p in p_lo:p_hi
            dst_sc[p, c] = 0.0
        end
    end
    return false
end

@inline function _fuse_bin_gen_tip_int!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    msg2::Matrix{Float64},
    P1::Array{Float64, 3},
    st1::Vector{Int32},
    P2::Array{Float64, 3},
    ch2::Array{Float64, 3},
    sc2::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    ns::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    blk = 256
    @inbounds for c in 1:nc
        P2c = view(P2, :, 1:ns, c)
        b_lo = p_lo
        while b_lo <= p_hi
            b_hi = min(b_lo + blk - 1, p_hi)
            b_len = b_hi - b_lo + 1
            mul!(view(msg2, :, 1:b_len), P2c, view(ch2, :, b_lo:b_hi, c))
            for q in 1:b_len
                p = b_lo + q - 1
                s1 = st1[p]
                mmax = 0.0
                @simd for s in 1:ns
                    v = P1[s, s1, c] * msg2[s, q]
                    dst[s, p, c] = v
                    mmax = max(mmax, v)
                end
                min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
            end
            b_lo = b_hi + 1
        end
    end
    if track_scale
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                dst_sc[p, c] = sc2[p, c]
            end
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_gen_slice!(dst, dst_sc, p_lo, p_hi, ns, nc, !track_scale)
    end
    return false
end

@inline function _fuse_bin_gen_int_int!(
    dst::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    msg1::Matrix{Float64},
    msg2::Matrix{Float64},
    P1::Array{Float64, 3},
    ch1::Array{Float64, 3},
    sc1::Matrix{Float64},
    P2::Array{Float64, 3},
    ch2::Array{Float64, 3},
    sc2::Matrix{Float64},
    p_lo::Int,
    p_hi::Int,
    ns::Int,
    nc::Int,
    track_scale::Bool
)::Bool
    min_m = Inf
    blk = 256
    @inbounds for c in 1:nc
        P1c = view(P1, :, 1:ns, c)
        P2c = view(P2, :, 1:ns, c)
        b_lo = p_lo
        while b_lo <= p_hi
            b_hi = min(b_lo + blk - 1, p_hi)
            b_len = b_hi - b_lo + 1
            mul!(view(msg1, :, 1:b_len), P1c, view(ch1, :, b_lo:b_hi, c))
            mul!(view(msg2, :, 1:b_len), P2c, view(ch2, :, b_lo:b_hi, c))
            for q in 1:b_len
                p = b_lo + q - 1
                mmax = 0.0
                @simd for s in 1:ns
                    v = msg1[s, q] * msg2[s, q]
                    dst[s, p, c] = v
                    mmax = max(mmax, v)
                end
                min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
            end
            b_lo = b_hi + 1
        end
    end
    if track_scale
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                dst_sc[p, c] = sc1[p, c] + sc2[p, c]
            end
        end
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_gen_slice!(dst, dst_sc, p_lo, p_hi, ns, nc, !track_scale)
    end
    return false
end

# ------------------------------------------------------------------------------
# Legacy / Non-Binary (Trifurcating Root) & Message-Populating Path
# ------------------------------------------------------------------------------

@inline function _contract_4_range!(
    msg::Array{Float64, 3},
    P::Array{Float64, 3},
    child_p::Array{Float64, 3},
    p_lo::Int,
    p_hi::Int,
    nc::Int
)
    @inbounds for c in 1:nc
        p11 = P[1, 1, c]; p12 = P[1, 2, c]; p13 = P[1, 3, c]; p14 = P[1, 4, c]
        p21 = P[2, 1, c]; p22 = P[2, 2, c]; p23 = P[2, 3, c]; p24 = P[2, 4, c]
        p31 = P[3, 1, c]; p32 = P[3, 2, c]; p33 = P[3, 3, c]; p34 = P[3, 4, c]
        p41 = P[4, 1, c]; p42 = P[4, 2, c]; p43 = P[4, 3, c]; p44 = P[4, 4, c]
        @simd for p in p_lo:p_hi
            v1 = child_p[1, p, c]
            v2 = child_p[2, p, c]
            v3 = child_p[3, p, c]
            v4 = child_p[4, p, c]
            msg[1, p, c] = muladd(p11, v1, muladd(p12, v2, muladd(p13, v3, p14 * v4)))
            msg[2, p, c] = muladd(p21, v1, muladd(p22, v2, muladd(p23, v3, p24 * v4)))
            msg[3, p, c] = muladd(p31, v1, muladd(p32, v2, muladd(p33, v3, p34 * v4)))
            msg[4, p, c] = muladd(p41, v1, muladd(p42, v2, muladd(p43, v3, p44 * v4)))
        end
    end
    return msg
end

@inline function _contract_tip_range!(
    msg::Array{Float64, 3},
    P::Array{Float64, 3},
    sts::Vector{Int32},
    p_lo::Int,
    p_hi::Int,
    ns::Int,
    nc::Int
)
    @inbounds for c in 1:nc
        for p in p_lo:p_hi
            sp = sts[p]
            @simd for s in 1:ns
                msg[s, p, c] = P[s, sp, c]
            end
        end
    end
    return msg
end

@inline function _contract_general_range!(
    msg::Array{Float64, 3},
    P::Array{Float64, 3},
    child_p::Array{Float64, 3},
    p_lo::Int,
    p_hi::Int,
    nc::Int
)
    ns = size(P, 1)
    @inbounds for c in 1:nc
        mul!(view(msg, :, p_lo:p_hi, c), view(P, :, 1:ns, c), view(child_p, :, p_lo:p_hi, c))
    end
    return msg
end

@inline _contract_4!(msg, P, child_p, np::Int, nc::Int) = _contract_4_range!(msg, P, child_p, 1, np, nc)
@inline _contract_general!(msg, P, child_p, nc::Int) = _contract_general_range!(msg, P, child_p, 1, size(msg, 2), nc)

function _combine_children_range!(
    dst_p::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    children::Vector{Int},
    cache::TreeLikelihoodCache,
    p_lo::Int,
    p_hi::Int
)::Bool
    ns = cache.nstates
    nc = cache.ncats
    nch = length(children)
    did_scale = false

    c1 = children[1]
    msg1 = cache.msg_bufs[c1]
    sc1 = cache.cum_scales[c1][cache.active_slot[c1]]

    @inbounds for c in 1:nc
        for p in p_lo:p_hi
            @simd for s in 1:ns
                dst_p[s, p, c] = msg1[s, p, c]
            end
            dst_sc[p, c] = sc1[p, c]
        end
        for k in 2:nch
            ck = children[k]
            msgk = cache.msg_bufs[ck]
            sck = cache.cum_scales[ck][cache.active_slot[ck]]
            for p in p_lo:p_hi
                @simd for s in 1:ns
                    dst_p[s, p, c] *= msgk[s, p, c]
                end
                dst_sc[p, c] += sck[p, c]
            end
        end
        for p in p_lo:p_hi
            mmax = 0.0
            for s in 1:ns
                v = dst_p[s, p, c]
                if v > mmax
                    mmax = v
                end
            end
            if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                inv_m = 1.0 / mmax
                @simd for s in 1:ns
                    dst_p[s, p, c] *= inv_m
                end
                dst_sc[p, c] += log(mmax)
                did_scale = true
            end
        end
    end
    return did_scale
end

# Process all dirty nodes + root likelihood on pattern slice p_lo:p_hi
# Multifurcating (e.g. unrooted trifurcating root) zero-msg_bufs fusion using per-thread scratch
@inline function _fuse_multi_fp64_range!(
    dst_p::Array{Float64, 3},
    dst_sc::Matrix{Float64},
    ch::Vector{Int},
    cache::TreeLikelihoodCache,
    p_lo::Int,
    p_hi::Int,
    track_scale::Bool,
    msg_buf::Matrix{Float64}
)::Bool
    ns = cache.nstates; nc = cache.ncats; nt = cache.ntips
    if ns == 4
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                track_scale && (dst_sc[p, c] = 0.0)
                dst_p[1, p, c] = 1.0; dst_p[2, p, c] = 1.0; dst_p[3, p, c] = 1.0; dst_p[4, p, c] = 1.0
            end
        end
        @inbounds for v in ch
            Pv = cache.P_bufs[v]
            if v <= nt && cache.tip_is_compact[v]
                stv = cache.tip_states[v]
                for c in 1:nc
                    @simd for p in p_lo:p_hi
                        sv = stv[p]
                        dst_p[1, p, c] *= Pv[1, sv, c]
                        dst_p[2, p, c] *= Pv[2, sv, c]
                        dst_p[3, p, c] *= Pv[3, sv, c]
                        dst_p[4, p, c] *= Pv[4, sv, c]
                    end
                end
            else
                sv_slot = cache.active_slot[v]
                chv = cache.partials[v][sv_slot]
                for c in 1:nc
                    p11 = Pv[1,1,c]; p12 = Pv[1,2,c]; p13 = Pv[1,3,c]; p14 = Pv[1,4,c]
                    p21 = Pv[2,1,c]; p22 = Pv[2,2,c]; p23 = Pv[2,3,c]; p24 = Pv[2,4,c]
                    p31 = Pv[3,1,c]; p32 = Pv[3,2,c]; p33 = Pv[3,3,c]; p34 = Pv[3,4,c]
                    p41 = Pv[4,1,c]; p42 = Pv[4,2,c]; p43 = Pv[4,3,c]; p44 = Pv[4,4,c]
                    @simd for p in p_lo:p_hi
                        a1 = chv[1,p,c]; a2 = chv[2,p,c]; a3 = chv[3,p,c]; a4 = chv[4,p,c]
                        dst_p[1, p, c] *= muladd(p11, a1, muladd(p12, a2, muladd(p13, a3, p14 * a4)))
                        dst_p[2, p, c] *= muladd(p21, a1, muladd(p22, a2, muladd(p23, a3, p24 * a4)))
                        dst_p[3, p, c] *= muladd(p31, a1, muladd(p32, a2, muladd(p33, a3, p34 * a4)))
                        dst_p[4, p, c] *= muladd(p41, a1, muladd(p42, a2, muladd(p43, a3, p44 * a4)))
                    end
                end
                if track_scale && v > nt
                    scv = cache.cum_scales[v][sv_slot]
                    for c in 1:nc
                        @simd for p in p_lo:p_hi
                            dst_sc[p, c] += scv[p, c]
                        end
                    end
                end
            end
        end
        min_m = Inf
        @inbounds for c in 1:nc
            @simd for p in p_lo:p_hi
                mmax = max(max(dst_p[1, p, c], dst_p[2, p, c]), max(dst_p[3, p, c], dst_p[4, p, c]))
                min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
            end
        end
        if min_m < _SCALE_THRESHOLD
            return _rescale_4_slice!(dst_p, dst_sc, p_lo, p_hi, nc, !track_scale)
        end
        return false
    end

    p_len = p_hi - p_lo + 1
    msgv = view(msg_buf, :, 1:p_len)
    @inbounds for c in 1:nc, p in p_lo:p_hi
        track_scale && (dst_sc[p, c] = 0.0)
        for s in 1:ns
            dst_p[s, p, c] = 1.0
        end
    end
    @inbounds for v in ch
        Pv = cache.P_bufs[v]
        if v <= nt && cache.tip_is_compact[v]
            stv = cache.tip_states[v]
            for c in 1:nc, p in p_lo:p_hi
                sv = stv[p]
                @simd for s in 1:ns
                    dst_p[s, p, c] *= Pv[s, sv, c]
                end
            end
        else
            sv_slot = cache.active_slot[v]
            chv = cache.partials[v][sv_slot]
            for c in 1:nc
                mul!(msgv, view(Pv, :, 1:ns, c), view(chv, :, p_lo:p_hi, c))
                for q in 1:p_len
                    p = p_lo + q - 1
                    @simd for s in 1:ns
                        dst_p[s, p, c] *= msg_buf[s, q]
                    end
                end
            end
            if track_scale && v > nt
                scv = cache.cum_scales[v][sv_slot]
                for c in 1:nc
                    @simd for p in p_lo:p_hi
                        dst_sc[p, c] += scv[p, c]
                    end
                end
            end
        end
    end
    min_m = Inf
    @inbounds for c in 1:nc, p in p_lo:p_hi
        mmax = 0.0
        for s in 1:ns
            v = dst_p[s, p, c]
            if v > mmax; mmax = v; end
        end
        min_m = ifelse(mmax > 0.0, min(min_m, mmax), min_m)
    end
    if min_m < _SCALE_THRESHOLD
        return _rescale_gen_slice!(dst_p, dst_sc, p_lo, p_hi, ns, nc, !track_scale)
    end
    return false
end

function _prune_and_root_range!(
    cache::TreeLikelihoodCache,
    tree::AbstractPhyloTree,
    dirty_nodes::Vector{Int},
    p_lo::Int,
    p_hi::Int,
    is_mix::Bool,
    models::Union{Nothing, Vector{AbstractSubstitutionModel}},
    pi_single::Union{Nothing, Vector{Float64}},
    weights::Vector{Float64},
    populate_msgs::Bool,
    start_scaled::Bool,
    msg1::Matrix{Float64},
    msg2::Matrix{Float64}
)::Tuple{Float64, Bool}
    ns = cache.nstates
    nc = cache.ncats
    nt = cache.ntips
    r = root_node(tree)
    local_scaled = start_scaled || populate_msgs

    @inbounds for u in dirty_nodes
        slot_u = cache.active_slot[u]
        dst_p = cache.partials[u][slot_u]
        dst_sc = cache.cum_scales[u][slot_u]
        ch = tree.children[u]
        nch = length(ch)

        if !populate_msgs && nch == 2
            c1 = ch[1]
            c2 = ch[2]
            t1 = (c1 <= nt) && cache.tip_is_compact[c1]
            t2 = (c2 <= nt) && cache.tip_is_compact[c2]
            P1 = cache.P_bufs[c1]
            P2 = cache.P_bufs[c2]
            did_sc = if ns == 4
                if t1 && t2
                    _fuse_bin4_tip_tip!(dst_p, dst_sc, P1, cache.tip_states[c1], P2, cache.tip_states[c2], p_lo, p_hi, nc, local_scaled)
                elseif t1
                    s2 = cache.active_slot[c2]
                    _fuse_bin4_tip_int!(dst_p, dst_sc, P1, cache.tip_states[c1], P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, nc, local_scaled)
                elseif t2
                    s1 = cache.active_slot[c1]
                    _fuse_bin4_tip_int!(dst_p, dst_sc, P2, cache.tip_states[c2], P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], p_lo, p_hi, nc, local_scaled)
                else
                    s1 = cache.active_slot[c1]; s2 = cache.active_slot[c2]
                    _fuse_bin4_int_int!(dst_p, dst_sc, P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, nc, local_scaled)
                end
            else
                if t1 && t2
                    _fuse_bin_gen_tip_tip!(dst_p, dst_sc, P1, cache.tip_states[c1], P2, cache.tip_states[c2], p_lo, p_hi, ns, nc, local_scaled)
                elseif t1
                    s2 = cache.active_slot[c2]
                    _fuse_bin_gen_tip_int!(dst_p, dst_sc, msg2, P1, cache.tip_states[c1], P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, ns, nc, local_scaled)
                elseif t2
                    s1 = cache.active_slot[c1]
                    _fuse_bin_gen_tip_int!(dst_p, dst_sc, msg1, P2, cache.tip_states[c2], P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], p_lo, p_hi, ns, nc, local_scaled)
                else
                    s1 = cache.active_slot[c1]; s2 = cache.active_slot[c2]
                    _fuse_bin_gen_int_int!(dst_p, dst_sc, msg1, msg2, P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, ns, nc, local_scaled)
                end
            end
            if did_sc
                local_scaled = true
            end
        elseif !populate_msgs
            if _fuse_multi_fp64_range!(dst_p, dst_sc, ch, cache, p_lo, p_hi, local_scaled, msg1)
                local_scaled = true
            end
        elseif nch == 2 && ns == 4
            c1 = ch[1]
            c2 = ch[2]
            t1 = (c1 <= nt) && cache.tip_is_compact[c1]
            t2 = (c2 <= nt) && cache.tip_is_compact[c2]
            P1 = cache.P_bufs[c1]; P2 = cache.P_bufs[c2]
            m1 = cache.msg_bufs[c1]; m2 = cache.msg_bufs[c2]
            did_sc = if t1 && t2
                _fuse_bin4_tip_tip_msgs!(dst_p, dst_sc, m1, m2, P1, cache.tip_states[c1], P2, cache.tip_states[c2], p_lo, p_hi, nc, local_scaled)
            elseif t1
                s2 = cache.active_slot[c2]
                _fuse_bin4_tip_int_msgs!(dst_p, dst_sc, m1, m2, P1, cache.tip_states[c1], P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, nc, local_scaled)
            elseif t2
                s1 = cache.active_slot[c1]
                _fuse_bin4_tip_int_msgs!(dst_p, dst_sc, m2, m1, P2, cache.tip_states[c2], P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], p_lo, p_hi, nc, local_scaled)
            else
                s1 = cache.active_slot[c1]; s2 = cache.active_slot[c2]
                _fuse_bin4_int_int_msgs!(dst_p, dst_sc, m1, m2, P1, cache.partials[c1][s1], cache.cum_scales[c1][s1], P2, cache.partials[c2][s2], cache.cum_scales[c2][s2], p_lo, p_hi, nc, local_scaled)
            end
            if did_sc
                local_scaled = true
            end
        else
            for v in ch
                P_v = cache.P_bufs[v]
                msg_v = cache.msg_bufs[v]
                if (v <= nt) && cache.tip_is_compact[v]
                    _contract_tip_range!(msg_v, P_v, cache.tip_states[v], p_lo, p_hi, ns, nc)
                else
                    child_p = cache.partials[v][cache.active_slot[v]]
                    if ns == 4
                        _contract_4_range!(msg_v, P_v, child_p, p_lo, p_hi, nc)
                    else
                        _contract_general_range!(msg_v, P_v, child_p, p_lo, p_hi, nc)
                    end
                end
            end
            if _combine_children_range!(dst_p, dst_sc, ch, cache, p_lo, p_hi)
                local_scaled = true
            end
        end
    end

    root_p = cache.partials[r][cache.active_slot[r]]
    pat_w = cache.weights

    # Fast 1-log-per-pattern root contraction when no underflow rescaling occurred and !populate_msgs!
    # Eliminates 8/9 transcendental log/exp calls per pattern!
    if !local_scaled && !populate_msgs
        partial_ll = 0.0
        if !is_mix && ns == 4
            pi_v = pi_single::Vector{Float64}
            pi1 = pi_v[1]; pi2 = pi_v[2]; pi3 = pi_v[3]; pi4 = pi_v[4]
            if nc == 4
                w1 = weights[1]; w2 = weights[2]; w3 = weights[3]; w4 = weights[4]
                @inbounds for p in p_lo:p_hi
                    s1 = muladd(pi1, root_p[1, p, 1], muladd(pi2, root_p[2, p, 1], muladd(pi3, root_p[3, p, 1], pi4 * root_p[4, p, 1])))
                    s2 = muladd(pi1, root_p[1, p, 2], muladd(pi2, root_p[2, p, 2], muladd(pi3, root_p[3, p, 2], pi4 * root_p[4, p, 2])))
                    s3 = muladd(pi1, root_p[1, p, 3], muladd(pi2, root_p[2, p, 3], muladd(pi3, root_p[3, p, 3], pi4 * root_p[4, p, 3])))
                    s4 = muladd(pi1, root_p[1, p, 4], muladd(pi2, root_p[2, p, 4], muladd(pi3, root_p[3, p, 4], pi4 * root_p[4, p, 4])))
                    tot = muladd(w1, s1, muladd(w2, s2, muladd(w3, s3, w4 * s4)))
                    tot > 0.0 || return (-Inf, false)
                    partial_ll += pat_w[p] * log(tot)
                end
            elseif nc == 1
                @inbounds for p in p_lo:p_hi
                    tot = muladd(pi1, root_p[1, p, 1], muladd(pi2, root_p[2, p, 1], muladd(pi3, root_p[3, p, 1], pi4 * root_p[4, p, 1])))
                    tot > 0.0 || return (-Inf, false)
                    partial_ll += pat_w[p] * log(tot)
                end
            else
                @inbounds for p in p_lo:p_hi
                    tot = 0.0
                    for c in 1:nc
                        sc = muladd(pi1, root_p[1, p, c], muladd(pi2, root_p[2, p, c], muladd(pi3, root_p[3, p, c], pi4 * root_p[4, p, c])))
                        tot += weights[c] * sc
                    end
                    tot > 0.0 || return (-Inf, false)
                    partial_ll += pat_w[p] * log(tot)
                end
            end
            return (partial_ll, false)
        else
            @inbounds for p in p_lo:p_hi
                tot = 0.0
                for c in 1:nc
                    pi_c = is_mix ? frequencies((models::Vector{AbstractSubstitutionModel})[c]) : pi_single::Vector{Float64}
                    s = 0.0
                    @simd for i in 1:ns
                        s += pi_c[i] * root_p[i, p, c]
                    end
                    tot += weights[c] * s
                end
                tot > 0.0 || return (-Inf, false)
                partial_ll += pat_w[p] * log(tot)
            end
            return (partial_ll, false)
        end
    end

    # Fast 1-log scaled root contraction when !populate_msgs (no cat_ll/cat_post/pat_ll writes!)
    root_sc = cache.cum_scales[r][cache.active_slot[r]]
    if !populate_msgs && !is_mix
        partial_ll = 0.0
        pi_v = pi_single::Vector{Float64}
        if ns == 4 && nc == 4
            pi1 = pi_v[1]; pi2 = pi_v[2]; pi3 = pi_v[3]; pi4 = pi_v[4]
            w1 = weights[1]; w2 = weights[2]; w3 = weights[3]; w4 = weights[4]
            @inbounds for p in p_lo:p_hi
                s1 = muladd(pi1, root_p[1, p, 1], muladd(pi2, root_p[2, p, 1], muladd(pi3, root_p[3, p, 1], pi4 * root_p[4, p, 1])))
                s2 = muladd(pi1, root_p[1, p, 2], muladd(pi2, root_p[2, p, 2], muladd(pi3, root_p[3, p, 2], pi4 * root_p[4, p, 2])))
                s3 = muladd(pi1, root_p[1, p, 3], muladd(pi2, root_p[2, p, 3], muladd(pi3, root_p[3, p, 3], pi4 * root_p[4, p, 3])))
                s4 = muladd(pi1, root_p[1, p, 4], muladd(pi2, root_p[2, p, 4], muladd(pi3, root_p[3, p, 4], pi4 * root_p[4, p, 4])))
                sc1 = root_sc[p, 1]; sc2 = root_sc[p, 2]; sc3 = root_sc[p, 3]; sc4 = root_sc[p, 4]
                if sc1 == sc2 && sc1 == sc3 && sc1 == sc4
                    tot = muladd(w1, s1, muladd(w2, s2, muladd(w3, s3, w4 * s4)))
                    tot > 0.0 || return (-Inf, local_scaled)
                    partial_ll += pat_w[p] * (sc1 + log(tot))
                else
                    sc_max = max(max(sc1, sc2), max(sc3, sc4))
                    tot = (s1 > 0.0 ? w1 * s1 * (sc1 == sc_max ? 1.0 : exp(sc1 - sc_max)) : 0.0) +
                          (s2 > 0.0 ? w2 * s2 * (sc2 == sc_max ? 1.0 : exp(sc2 - sc_max)) : 0.0) +
                          (s3 > 0.0 ? w3 * s3 * (sc3 == sc_max ? 1.0 : exp(sc3 - sc_max)) : 0.0) +
                          (s4 > 0.0 ? w4 * s4 * (sc4 == sc_max ? 1.0 : exp(sc4 - sc_max)) : 0.0)
                    if tot > 0.0
                        partial_ll += pat_w[p] * (sc_max + log(tot))
                    else
                        # Extreme underflow safeguard: exact per-category log-sum-exp
                        l1 = s1 > 0.0 ? log(w1) + log(s1) + sc1 : -Inf
                        l2 = s2 > 0.0 ? log(w2) + log(s2) + sc2 : -Inf
                        l3 = s3 > 0.0 ? log(w3) + log(s3) + sc3 : -Inf
                        l4 = s4 > 0.0 ? log(w4) + log(s4) + sc4 : -Inf
                        lm = max(max(l1, l2), max(l3, l4))
                        isfinite(lm) || return (-Inf, local_scaled)
                        partial_ll += pat_w[p] * (lm + log(exp(l1 - lm) + exp(l2 - lm) + exp(l3 - lm) + exp(l4 - lm)))
                    end
                end
            end
            return (partial_ll, local_scaled)
        elseif nc == 1
            @inbounds for p in p_lo:p_hi
                s = 0.0
                @simd for i in 1:ns
                    s += pi_v[i] * root_p[i, p, 1]
                end
                s > 0.0 || return (-Inf, local_scaled)
                partial_ll += pat_w[p] * (log(s) + root_sc[p, 1])
            end
            return (partial_ll, local_scaled)
        else
            @inbounds for p in p_lo:p_hi
                sc0 = root_sc[p, 1]
                sc_max = sc0
                same_sc = true
                for c in 2:nc
                    scc = root_sc[p, c]
                    if scc != sc0; same_sc = false; end
                    if scc > sc_max; sc_max = scc; end
                end
                tot = 0.0
                for c in 1:nc
                    s = 0.0
                    @simd for i in 1:ns
                        s += pi_v[i] * root_p[i, p, c]
                    end
                    if s > 0.0
                        scc = root_sc[p, c]
                        tot += weights[c] * s * (same_sc || scc == sc_max ? 1.0 : exp(scc - sc_max))
                    end
                end
                if tot > 0.0
                    partial_ll += pat_w[p] * (sc_max + log(tot))
                else
                    lm = -Inf
                    for c in 1:nc
                        s = 0.0
                        @simd for i in 1:ns; s += pi_v[i] * root_p[i, p, c]; end
                        lc = s > 0.0 ? (log(weights[c]) + log(s) + root_sc[p, c]) : -Inf
                        if lc > lm; lm = lc; end
                    end
                    isfinite(lm) || return (-Inf, local_scaled)
                    se = 0.0
                    for c in 1:nc
                        s = 0.0
                        @simd for i in 1:ns; s += pi_v[i] * root_p[i, p, c]; end
                        if s > 0.0
                            se += exp(log(weights[c]) + log(s) + root_sc[p, c] - lm)
                        end
                    end
                    partial_ll += pat_w[p] * (lm + log(se))
                end
            end
            return (partial_ll, local_scaled)
        end
    end

    # Full log-scaled root contraction (and cat_post population for O(N) gradients!)
    cat_ll = cache.cat_loglik
    cat_post = cache.cat_post
    pat_ll = cache.pattern_ll

    @inbounds for c in 1:nc
        pi_c = is_mix ? frequencies((models::Vector{AbstractSubstitutionModel})[c]) : pi_single::Vector{Float64}
        lw_c = log(weights[c])
        if ns == 4
            pi1 = pi_c[1]; pi2 = pi_c[2]; pi3 = pi_c[3]; pi4 = pi_c[4]
            for p in p_lo:p_hi
                s = muladd(pi1, root_p[1, p, c], muladd(pi2, root_p[2, p, c], muladd(pi3, root_p[3, p, c], pi4 * root_p[4, p, c])))
                cat_ll[p, c] = s > 0.0 ? (lw_c + log(s) + root_sc[p, c]) : -Inf
            end
        else
            for p in p_lo:p_hi
                s = 0.0
                @simd for i in 1:ns
                    s += pi_c[i] * root_p[i, p, c]
                end
                cat_ll[p, c] = s > 0.0 ? (lw_c + log(s) + root_sc[p, c]) : -Inf
            end
        end
    end

    partial_ll = 0.0
    @inbounds for p in p_lo:p_hi
        if nc == 1
            lp = cat_ll[p, 1]
            pat_ll[p] = lp
            cat_post[p, 1] = 1.0
        else
            mmax = -Inf
            for c in 1:nc
                v = cat_ll[p, c]
                if v > mmax
                    mmax = v
                end
            end
            if !isfinite(mmax)
                return (-Inf, local_scaled)
            end
            sum_e = 0.0
            for c in 1:nc
                e = exp(cat_ll[p, c] - mmax)
                cat_post[p, c] = e
                sum_e += e
            end
            inv_s = 1.0 / sum_e
            for c in 1:nc
                cat_post[p, c] *= inv_s
            end
            lp = mmax + log(sum_e)
            pat_ll[p] = lp
        end
        isfinite(lp) || return (-Inf, local_scaled)
        partial_ll += pat_w[p] * lp
    end
    return (partial_ll, local_scaled)
end

"""
    tree_loglikelihood!(cache::TreeLikelihoodCache, tree::AbstractPhyloTree,
                        sub_model::AbstractSubstitutionModel,
                        rate_model::AbstractRateModel = UniformRates(),
                        clock::AbstractClockModel = NoClock();
                        force_full::Bool = false,
                        populate_msgs::Bool = false) -> Float64

Evaluate the exact phylogenetic log-likelihood of `tree` using Felsenstein's
pruning algorithm with incremental dirty-node caching, branchless fused SIMD
binary kernels, lazy underflow scaling, cached transition matrices, and
single-barrier multi-threading across pattern slices.
"""
function tree_loglikelihood!(
    cache::TreeLikelihoodCache,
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

    # Check whether substitution/rate model changed since last P_bufs computation
    mhash = _model_fingerprint(sub_model, rates)
    model_changed = force_full || (mhash != cache.last_model_hash)
    if model_changed
        cache.last_model_hash = mhash
        @inbounds for v in 1:cache.ntotal
            _swap_P_for_write!(cache, v)
            cache.last_P_subs[v] = -1.0
        end
    end

    if populate_msgs
        _ensure_adjoint_buffers!(cache)
    end

    # 1. Zero-allocation dirty postorder traversal + cached transition probability matrices!
    need_full_post = model_changed || !cache.partials_valid
    dirty_nodes = _collect_dirty_postorder!(cache.dirty_postorder, cache.stack_buf, cache.visited_buf, tree, need_full_post)
    last_P = cache.last_P_subs
    nt_avail = _inner_nthreads(cache.threaded)
    n_dirty = length(dirty_nodes)
    work_est = ns > 4 ? (n_dirty * np * nc * ns * (ns ÷ 4)) : (n_dirty * np * nc * ns)
    min_np_thr = ns > 4 ? 32 : 128
    do_thr_prune = (nt_avail > 1 && np >= min_np_thr && work_est >= 40_000)
    do_thr_P = (nt_avail > 1 && ns >= 20 && n_dirty >= 6)

    # Single BLAS.set_num_threads(1) guard covering BOTH threaded P_bufs AND threaded pruning!
    need_blas_guard = (ns > 4) && (do_thr_prune || do_thr_P)
    old_blas_threads = need_blas_guard ? BLAS.get_num_threads() : 1
    if need_blas_guard && old_blas_threads > 1
        BLAS.set_num_threads(1)
    end

    total_ll = try
        if do_thr_P
            dirty_br = cache.stack_buf
            length(dirty_br) < cache.ntotal && resize!(dirty_br, cache.ntotal)
            n_db = 0
            @inbounds for u in dirty_nodes
                if cache.active_slot[u] == cache.saved_slot[u]
                    cache.active_slot[u] = 3 - cache.active_slot[u]
                end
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
                n_wP = min(nt_avail, n_db)
                while length(cache.W_thr) < n_wP
                    push!(cache.W_thr, Matrix{Float64}(undef, ns == 4 ? 0 : ns, ns == 4 ? 0 : ns))
                end
                Threads.@threads :static for tid in 1:n_wP
                    local idx_lo = ((tid - 1) * n_db) ÷ n_wP + 1
                    local idx_hi = (tid * n_db) ÷ n_wP
                    local W_tid = cache.W_thr[tid]
                    @inbounds for idx in idx_lo:idx_hi
                        local v_t = dirty_br[idx]
                        local sv_t = cache.subs_buf[v_t]
                        local P_vt = cache.P_bufs[v_t]
                        if is_mix
                            _compute_branch_P!(P_vt, models::Vector{AbstractSubstitutionModel}, rates, sv_t, nc)
                        else
                            _compute_branch_P_single!(P_vt, W_tid, sub_model, rates, sv_t, nc)
                        end
                        last_P[v_t] = sv_t
                    end
                end
            else
                W_seq = cache.W_thr[1]
                @inbounds for idx in 1:n_db
                    v = dirty_br[idx]
                    sv = cache.subs_buf[v]
                    P_v = cache.P_bufs[v]
                    if is_mix
                        _compute_branch_P!(P_v, models::Vector{AbstractSubstitutionModel}, rates, sv, nc)
                    else
                        _compute_branch_P_single!(P_v, W_seq, sub_model, rates, sv, nc)
                    end
                    last_P[v] = sv
                end
            end
        else
            W_seq2 = cache.W_thr[1]
            @inbounds for u in dirty_nodes
                if cache.active_slot[u] == cache.saved_slot[u]
                    cache.active_slot[u] = 3 - cache.active_slot[u]
                end
                for v in tree.children[u]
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
                            _compute_branch_P_single!(P_v, W_seq2, sub_model, rates, sv, nc)
                        end
                        last_P[v] = sv
                    end
                end
            end
        end

        pi_single = is_mix ? nothing : frequencies(sub_model)
        start_scaled = cache.any_scaled

        if do_thr_prune
            min_blk = ns > 4 ? 16 : 64
            n_workers = min(nt_avail, max(1, np ÷ min_blk))
            if length(cache.local_ll) < n_workers
                resize!(cache.local_ll, n_workers)
                resize!(cache.worker_scaled, n_workers)
            end
            while length(cache.msg1_thr) < n_workers
                push!(cache.msg1_thr, Matrix{Float64}(undef, ns == 4 ? 0 : ns, ns == 4 ? 0 : np))
                push!(cache.msg2_thr, Matrix{Float64}(undef, ns == 4 ? 0 : ns, ns == 4 ? 0 : np))
            end
            Threads.@threads :static for tid in 1:n_workers
                p_lo = ((tid - 1) * np) ÷ n_workers + 1
                p_hi = (tid * np) ÷ n_workers
                ll_t, sc_t = _prune_and_root_range!(
                    cache, tree, dirty_nodes, p_lo, p_hi,
                    is_mix, models, pi_single, weights, populate_msgs, start_scaled,
                    cache.msg1_thr[tid], cache.msg2_thr[tid]
                )
                cache.local_ll[tid] = ll_t
                cache.worker_scaled[tid] = sc_t
            end
            s_ll = 0.0
            any_sc = start_scaled
            @inbounds for tid in 1:n_workers
                s_ll += cache.local_ll[tid]
                any_sc |= cache.worker_scaled[tid]
            end
            if any_sc && !start_scaled
                cache.any_scaled = true
            end
            s_ll
        else
            ll_s, sc_s = _prune_and_root_range!(
                cache, tree, dirty_nodes, 1, np,
                is_mix, models, pi_single, weights, populate_msgs, start_scaled,
                cache.msg1_thr[1], cache.msg2_thr[1]
            )
            if sc_s && !start_scaled
                cache.any_scaled = true
            end
            ll_s
        end
    finally
        if need_blas_guard && old_blas_threads > 1
            BLAS.set_num_threads(old_blas_threads)
        end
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

"""Convenience stateless log-likelihood evaluation (allocates a temporary cache)."""
function tree_loglikelihood(
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock();
    threaded::Bool = true
)
    cache = TreeLikelihoodCache(aln, tree, sub_model, rate_model; threaded=threaded)
    return tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; force_full=true)
end

"""
    partitioned_loglikelihood(pa::PartitionedAlignment, trees, sub_models,
                              rate_models, clocks; multipliers = nothing) -> Float64

Evaluate total log-likelihood across a [`PartitionedAlignment`](@ref) (potentially
mixing DNA, Codon, and AA partitions).
"""
function partitioned_loglikelihood(
    pa::PartitionedAlignment,
    trees::Union{AbstractPhyloTree, AbstractVector{<:AbstractPhyloTree}},
    sub_models::AbstractVector{<:AbstractSubstitutionModel},
    rate_models::AbstractVector{<:AbstractRateModel} = [UniformRates() for _ in 1:npartitions(pa)],
    clocks::Union{AbstractClockModel, AbstractVector{<:AbstractClockModel}} = NoClock();
    multipliers::Union{Nothing, AbstractVector{<:Real}} = nothing
)
    K = npartitions(pa)
    length(sub_models) == K || error("sub_models length must match npartitions ($K)")
    length(rate_models) == K || error("rate_models length must match npartitions ($K)")
    mults = multipliers === nothing ? ones(Float64, K) : Float64.(multipliers)

    lls = Vector{Float64}(undef, K)
    if _inner_nthreads(true) > 1 && K > 1
        Threads.@threads for k in 1:K
            tr_k = trees isa AbstractPhyloTree ? copy(trees) : trees[k]
            ck_k = clocks isa AbstractClockModel ? clocks : clocks[k]
            rm_k = mults[k] == 1.0 ? rate_models[k] : _scale_rate_model(rate_models[k], mults[k])
            lls[k] = tree_loglikelihood(pa.partitions[k], tr_k, sub_models[k], rm_k, ck_k; threaded=false)
        end
    else
        for k in 1:K
            tr_k = trees isa AbstractPhyloTree ? trees : trees[k]
            ck_k = clocks isa AbstractClockModel ? clocks : clocks[k]
            rm_k = mults[k] == 1.0 ? rate_models[k] : _scale_rate_model(rate_models[k], mults[k])
            lls[k] = tree_loglikelihood(pa.partitions[k], tr_k, sub_models[k], rm_k, ck_k)
        end
    end
    return sum(lls)
end

function _scale_rate_model(rm::AbstractRateModel, mult::Float64)
    return FreeRate(category_rates(rm) .* mult, category_weights(rm); normalize_mean=false)
end
