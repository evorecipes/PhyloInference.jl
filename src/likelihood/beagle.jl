# ==============================================================================
# src/likelihood/beagle.jl
# Direct zero-overhead Julia Libdl/@ccall backend for libhmsbeagle (BEAGLE v3/v4):
# - Dynamic discovery of libhmsbeagle (ENV["BEAGLE_LIB"], Homebrew /opt/homebrew/lib,
#   /usr/local/lib, system linker search path) with zero hard dependency when unused
# - Supports CPU (arm64/x86_64), SSE/NEON vectorization, BEAGLE C++ thread pools
#   (beagleSetCPUThreadCount), and OpenCL/CUDA GPU execution
# - Full O(1) double-buffered dirty-node MCMC caching & rollback inside BEAGLE
# - Supports binary TimeTrees, trifurcating UnrootedTrees, compact tip states,
#   ambiguous tip partials, RHAS (+G, +I, +R), and reversible CTMC models
# ==============================================================================

const _BEAGLE_SUCCESS = Cint(0)
const _BEAGLE_OP_NONE = Cint(-1)

# Bitflags matching libhmsbeagle/beagle.h (64-bit Clonglong)
const BEAGLE_FLAG_PRECISION_SINGLE    = Int64(1) << 0
const BEAGLE_FLAG_PRECISION_DOUBLE    = Int64(1) << 1
const BEAGLE_FLAG_COMPUTATION_SYNCH   = Int64(1) << 2
const BEAGLE_FLAG_COMPUTATION_ASYNCH  = Int64(1) << 3
const BEAGLE_FLAG_EIGEN_REAL          = Int64(1) << 4
const BEAGLE_FLAG_EIGEN_COMPLEX       = Int64(1) << 5
const BEAGLE_FLAG_SCALING_MANUAL      = Int64(1) << 6
const BEAGLE_FLAG_SCALING_AUTO        = Int64(1) << 7
const BEAGLE_FLAG_SCALING_ALWAYS      = Int64(1) << 8
const BEAGLE_FLAG_SCALERS_RAW         = Int64(1) << 9
const BEAGLE_FLAG_SCALERS_LOG         = Int64(1) << 10
const BEAGLE_FLAG_VECTOR_SSE          = Int64(1) << 11
const BEAGLE_FLAG_VECTOR_NONE         = Int64(1) << 12
const BEAGLE_FLAG_THREADING_OPENMP    = Int64(1) << 13
const BEAGLE_FLAG_THREADING_NONE      = Int64(1) << 14
const BEAGLE_FLAG_PROCESSOR_CPU       = Int64(1) << 15
const BEAGLE_FLAG_PROCESSOR_GPU       = Int64(1) << 16
const BEAGLE_FLAG_INVEVEC_STANDARD    = Int64(1) << 20
const BEAGLE_FLAG_FRAMEWORK_CUDA      = Int64(1) << 22
const BEAGLE_FLAG_FRAMEWORK_OPENCL    = Int64(1) << 23
const BEAGLE_FLAG_VECTOR_AVX          = Int64(1) << 24
const BEAGLE_FLAG_FRAMEWORK_CPU       = Int64(1) << 27
const BEAGLE_FLAG_THREADING_CPP       = Int64(1) << 30

# C ABI structs matching libhmsbeagle/beagle.h
struct _CBeagleInstanceDetails
    resourceNumber::Cint
    resourceName::Cstring
    implName::Cstring
    implDescription::Cstring
    flags::Clonglong
end

struct _CBeagleResource
    name::Cstring
    description::Cstring
    supportFlags::Clonglong
    requiredFlags::Clonglong
end

struct _CBeagleResourceList
    list::Ptr{_CBeagleResource}
    length::Cint
end

struct _CBeagleOperation
    destinationPartials::Cint
    destinationScaleWrite::Cint
    destinationScaleRead::Cint
    child1Partials::Cint
    child1TransitionMatrix::Cint
    child2Partials::Cint
    child2TransitionMatrix::Cint
end

# Cached Libdl handle + function pointers (resolved once lazily on demand)
mutable struct _BeagleLib
    handle::Ptr{Cvoid}
    path::String
    fn_get_version::Ptr{Cvoid}
    fn_get_resource_list::Ptr{Cvoid}
    fn_create_instance::Ptr{Cvoid}
    fn_finalize_instance::Ptr{Cvoid}
    fn_set_cpu_thread_count::Ptr{Cvoid}
    fn_set_tip_states::Ptr{Cvoid}
    fn_set_tip_partials::Ptr{Cvoid}
    fn_set_eigen_decomp::Ptr{Cvoid}
    fn_set_state_freqs::Ptr{Cvoid}
    fn_set_cat_weights::Ptr{Cvoid}
    fn_set_cat_rates::Ptr{Cvoid}
    fn_set_pattern_weights::Ptr{Cvoid}
    fn_update_trans_mats::Ptr{Cvoid}
    fn_set_trans_mat::Ptr{Cvoid}
    fn_update_partials::Ptr{Cvoid}
    fn_reset_scale_factors::Ptr{Cvoid}
    fn_accumulate_scale_factors::Ptr{Cvoid}
    fn_remove_scale_factors::Ptr{Cvoid}
    fn_copy_scale_factors::Ptr{Cvoid}
    fn_calc_root_ll::Ptr{Cvoid}
end

const _BEAGLE_LIB_REF = Ref{Union{Nothing, _BeagleLib}}(nothing)

function _find_beagle_library(custom_path::Union{Nothing, String} = nothing)::Union{Nothing, String}
    candidates = String[]
    custom_path !== nothing && push!(candidates, custom_path)
    haskey(ENV, "BEAGLE_LIB") && push!(candidates, ENV["BEAGLE_LIB"])
    append!(candidates, [
        "/opt/homebrew/lib/libhmsbeagle.dylib",
        "/opt/homebrew/opt/beagle/lib/libhmsbeagle.dylib",
        "/usr/local/lib/libhmsbeagle.dylib",
        "/usr/local/lib/libhmsbeagle.so",
        "/usr/lib/libhmsbeagle.so",
        "libhmsbeagle"
    ])
    for path in candidates
        h = Libdl.dlopen(path, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL; throw_error = false)
        if h !== nothing
            Libdl.dlclose(h)
            return path
        end
    end
    return nothing
end

function _load_beagle(custom_path::Union{Nothing, String} = nothing)::_BeagleLib
    if _BEAGLE_LIB_REF[] !== nothing && (custom_path === nothing || _BEAGLE_LIB_REF[].path == custom_path)
        return _BEAGLE_LIB_REF[]
    end
    path = _find_beagle_library(custom_path)
    path === nothing && error(
        "Could not locate libhmsbeagle shared library. Install via `brew install beagle` " *
        "or set `ENV[\"BEAGLE_LIB\"] = \"/path/to/libhmsbeagle.dylib\"`."
    )
    h = Libdl.dlopen(path, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
    sym(name::Symbol) = Libdl.dlsym(h, name)
    sym_opt(name::Symbol) = Libdl.dlsym(h, name; throw_error = false)
    lib = _BeagleLib(
        h, path,
        sym(:beagleGetVersion),
        sym(:beagleGetResourceList),
        sym(:beagleCreateInstance),
        sym(:beagleFinalizeInstance),
        something(sym_opt(:beagleSetCPUThreadCount), C_NULL),
        sym(:beagleSetTipStates),
        sym(:beagleSetTipPartials),
        sym(:beagleSetEigenDecomposition),
        sym(:beagleSetStateFrequencies),
        sym(:beagleSetCategoryWeights),
        sym(:beagleSetCategoryRates),
        sym(:beagleSetPatternWeights),
        sym(:beagleUpdateTransitionMatrices),
        sym(:beagleSetTransitionMatrix),
        sym(:beagleUpdatePartials),
        sym(:beagleResetScaleFactors),
        sym(:beagleAccumulateScaleFactors),
        sym(:beagleRemoveScaleFactors),
        sym(:beagleCopyScaleFactors),
        sym(:beagleCalculateRootLogLikelihoods),
    )
    _BEAGLE_LIB_REF[] = lib
    return lib
end

"""Return `true` if `libhmsbeagle` can be dynamically loaded on this machine."""
beagle_available(; libpath::Union{Nothing, String} = nothing)::Bool =
    _find_beagle_library(libpath) !== nothing

"""Return the installed `libhmsbeagle` version string."""
function beagle_version(; libpath::Union{Nothing, String} = nothing)::String
    lib = _load_beagle(libpath)
    ptr = ccall(lib.fn_get_version, Cstring, ())
    return ptr == C_NULL ? "unknown" : unsafe_string(ptr)
end

"""List hardware resources detected by `libhmsbeagle`."""
function beagle_resources(; libpath::Union{Nothing, String} = nothing)
    lib = _load_beagle(libpath)
    rl_ptr = ccall(lib.fn_get_resource_list, Ptr{_CBeagleResourceList}, ())
    rl_ptr == C_NULL && return NamedTuple[]
    rl = unsafe_load(rl_ptr)
    out = NamedTuple{(:id, :name, :description, :support_flags, :required_flags), Tuple{Int, String, String, Int64, Int64}}[]
    for i in 0:(Int(rl.length) - 1)
        r = unsafe_load(rl.list, i + 1)
        push!(out, (
            id = i,
            name = r.name == C_NULL ? "" : unsafe_string(r.name),
            description = r.description == C_NULL ? "" : unsafe_string(r.description),
            support_flags = Int64(r.supportFlags),
            required_flags = Int64(r.requiredFlags)
        ))
    end
    return out
end

"""
    BeagleBackend(; resource = :cpu, sse = true, threads = 1,
                    precision = :double, scaling = :auto, libpath = nothing)

Configure `libhmsbeagle` as the pruning likelihood engine for [`PhyloCTMC`](@ref).

Keyword arguments:
- `resource::Symbol`: `:cpu` (default), `:gpu` (OpenCL/CUDA), or `:auto`
- `sse::Bool`: enable BEAGLE SSE/NEON SIMD vectorization on CPU (default `true`)
- `threads::Int`: CPU thread pool count (`> 1` activates `BEAGLE_FLAG_THREADING_CPP`)
- `precision::Symbol`: `:double` (default) or `:single` (recommended for Apple OpenCL GPU)
- `scaling::Symbol`: `:auto` (scale on single precision or `ntips >= 32`), `:manual` (always scale), or `:none`
- `libpath`: optional explicit path to `libhmsbeagle.dylib` / `libhmsbeagle.so`
"""
struct BeagleBackend <: AbstractLikelihoodBackend
    resource::Symbol
    sse::Bool
    threads::Int
    precision::Symbol
    scaling::Symbol
    libpath::Union{Nothing, String}
end

function BeagleBackend(;
    resource::Symbol = :cpu,
    sse::Bool = true,
    threads::Int = 1,
    precision::Symbol = (resource === :gpu ? :single : :double),
    scaling::Symbol = :auto,
    libpath::Union{Nothing, String} = nothing
)
    resource in (:cpu, :gpu, :auto) || error("BeagleBackend resource must be :cpu, :gpu, or :auto")
    precision in (:double, :single) || error("BeagleBackend precision must be :double or :single")
    scaling in (:auto, :manual, :none) || error("BeagleBackend scaling must be :auto, :manual, or :none")
    threads >= 1 || error("BeagleBackend threads must be >= 1")
    return BeagleBackend(resource, sse, threads, precision, scaling, libpath)
end

@inline function _beagle_check(rc::Cint, fn::String)
    rc == _BEAGLE_SUCCESS || error("libhmsbeagle $fn failed with error code $rc")
    return nothing
end

"""
    BeagleTreeLikelihoodCache <: AbstractLikelihoodCache

Double-buffered, O(1)-rollback `libhmsbeagle` likelihood cache calling the C API
directly via `Libdl`/`ccall` (zero JVM/JNI overhead!).
"""
mutable struct BeagleTreeLikelihoodCache <: AbstractLikelihoodCache
    lib::_BeagleLib
    instance::Cint
    backend::BeagleBackend
    resource_name::String
    impl_name::String
    nstates::Int
    npatterns::Int
    ncats::Int
    ntips::Int
    ntotal::Int
    use_scaling::Bool
    # Double-buffered slot indices (1 or 2) per node for O(1) MCMC rollback
    active_slot::Vector{Int}
    saved_slot::Vector{Int}
    # Preallocated C-API call buffers (zero allocations per likelihood evaluation!)
    subs_buf::Vector{Float64}
    mat_indices::Vector{Cint}
    edge_lengths::Vector{Float64}
    ops_buf::Vector{_CBeagleOperation}
    scale_indices_buf::Vector{Cint}
    old_scale_indices_buf::Vector{Cint}
    cum_scale_slots::Tuple{Cint, Cint}
    active_cum_slot::Int
    saved_cum_slot::Int
    cum_scale_initialized::Bool
    trifurc_partial_idx::Cint
    identity_mat_idx::Cint
    # Flat row-major eigen/freq/rate buffers
    evec_buf::Vector{Float64}
    ievec_buf::Vector{Float64}
    eval_buf::Vector{Float64}
    freq_buf::Vector{Float64}
    rate_buf::Vector{Float64}
    weight_buf::Vector{Float64}
    # Last uploaded substitution/RHAS fingerprint to skip redundant eigen uploads
    last_Q_hash::UInt64
    last_rates_hash::UInt64
    # Lazy native fallback cache for analytical O(N) gradients (NUTS/MAP/ML)
    aln::SiteAlignment
    native_grad_cache::Union{Nothing, TreeLikelihoodCache}
    last_loglik::Float64
    saved_loglik::Float64
    partials_valid::Bool
    saved_partials_valid::Bool
    finalized::Bool
end

@inline _beagle_partial_idx(u::Int, slot::Int, nt::Int) =
    u <= nt ? Cint(u - 1) : Cint(nt + 2 * (u - nt - 1) + (slot - 1))

@inline _beagle_mat_idx(u::Int, slot::Int) = Cint(2 * (u - 1) + (slot - 1))

@inline _beagle_scale_idx(u::Int, slot::Int, nt::Int) = Cint(2 * (u - nt - 1) + (slot - 1))

function BeagleTreeLikelihoodCache(
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates();
    backend::BeagleBackend = BeagleBackend()
)
    sub_model isa MixtureSubstitutionModel &&
        error("BeagleTreeLikelihoodCache currently supports single reversible substitution models + RHAS; use NativeBackend for MixtureSubstitutionModel")

    lib = _load_beagle(backend.libpath)
    pats = aln.patterns
    ns = nstates(aln)
    nstates(sub_model) == ns || error("Substitution model states ($(nstates(sub_model))) != alignment states ($ns)")
    np = pats.npatterns
    nc = effective_ncategories(sub_model, rate_model)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    ni = ntot - nt

    # Map tips to alignment rows and detect compact (unambiguous) tips
    taxon_to_idx = Dict(name => i for (i, name) in enumerate(pats.taxa))
    tip_map = Vector{Int}(undef, nt)
    for i in 1:nt
        lbl = tree.tip_labels[i]
        haskey(taxon_to_idx, lbl) || error("Tree tip '$lbl' not found in alignment taxa")
        tip_map[i] = taxon_to_idx[lbl]
    end

    tip_states = Vector{Vector{Cint}}(undef, nt)
    tip_compact = Vector{Bool}(undef, nt)
    n_compact = 0
    for i in 1:nt
        src = pats.tip_partials[tip_map[i]]
        sts = Vector{Cint}(undef, np)
        ok = true
        @inbounds for p in 1:np
            found = Cint(-1)
            n_ones = 0
            valid = true
            for s in 1:ns
                v = src[s, p]
                if v == 1.0
                    found = Cint(s - 1) # BEAGLE uses 0-based states!
                    n_ones += 1
                elseif v != 0.0
                    valid = false
                    break
                end
            end
            if valid && n_ones == 1
                sts[p] = found
            elseif valid && n_ones == ns
                # BEAGLE natively encodes fully ambiguous/gap sites ('N', '-', '?') as state == ns!
                sts[p] = Cint(ns)
            else
                sts[p] = Cint(ns) # partial IUPAC ambiguity -> fall back to tip partials
                ok = false
            end
        end
        tip_states[i] = sts
        tip_compact[i] = ok
        ok && (n_compact += 1)
    end

    use_scaling = backend.scaling === :manual ||
                  (backend.scaling === :auto && (backend.precision === :single || nt >= 32))

    # Buffer counts:
    # - Tip buffers: 0:(nt-1) (n_compact compact + (nt - n_compact) partial)
    # - Internal double buffers: nt:(nt + 2*ni - 1)
    # - 1 extra partial buffer for trifurcating unrooted roots: nt + 2*ni
    trifurc_partial_idx = Cint(nt + 2 * ni)
    partials_buf_count = Cint((nt - n_compact) + 2 * ni + 1)
    compact_buf_count = Cint(n_compact)
    # Matrix buffers: 2*ntot for double-buffered edges + 1 identity matrix buffer
    identity_mat_idx = Cint(2 * ntot)
    mat_buf_count = Cint(2 * ntot + 1)
    # Scale buffers: 2*ni double-buffered per-node scalers + 2 cumulative buffers for O(dirty) incremental updates & O(1) rollback!
    cum_scale_slots = use_scaling ? (Cint(2 * ni), Cint(2 * ni + 1)) : (_BEAGLE_OP_NONE, _BEAGLE_OP_NONE)
    scale_buf_count = use_scaling ? Cint(2 * ni + 2) : Cint(0)

    # Assemble preference & requirement flags
    pref = BEAGLE_FLAG_EIGEN_REAL | BEAGLE_FLAG_INVEVEC_STANDARD | BEAGLE_FLAG_COMPUTATION_SYNCH
    req = Int64(0)
    if backend.precision === :single
        pref |= BEAGLE_FLAG_PRECISION_SINGLE
        req  |= BEAGLE_FLAG_PRECISION_SINGLE
    else
        pref |= BEAGLE_FLAG_PRECISION_DOUBLE
        req  |= BEAGLE_FLAG_PRECISION_DOUBLE
    end
    if use_scaling
        pref |= BEAGLE_FLAG_SCALING_MANUAL | BEAGLE_FLAG_SCALERS_LOG
    end
    if backend.resource === :cpu
        pref |= BEAGLE_FLAG_PROCESSOR_CPU | BEAGLE_FLAG_FRAMEWORK_CPU
        req  |= BEAGLE_FLAG_PROCESSOR_CPU
        pref |= backend.sse ? BEAGLE_FLAG_VECTOR_SSE : BEAGLE_FLAG_VECTOR_NONE
        if backend.threads > 1
            pref |= BEAGLE_FLAG_THREADING_CPP
        else
            pref |= BEAGLE_FLAG_THREADING_NONE
        end
    elseif backend.resource === :gpu
        pref |= BEAGLE_FLAG_PROCESSOR_GPU | BEAGLE_FLAG_FRAMEWORK_OPENCL
        req  |= BEAGLE_FLAG_PROCESSOR_GPU
    end

    details = Ref(_CBeagleInstanceDetails(Cint(-1), C_NULL, C_NULL, C_NULL, Clonglong(0)))
    inst = ccall(
        lib.fn_create_instance,
        Cint,
        (Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint,
         Ptr{Cint}, Cint, Clonglong, Clonglong, Ptr{_CBeagleInstanceDetails}),
        Cint(nt), partials_buf_count, compact_buf_count, Cint(ns), Cint(np),
        Cint(1), mat_buf_count, Cint(nc), scale_buf_count,
        C_NULL, Cint(0), Clonglong(pref), Clonglong(req), details
    )
    inst >= 0 || error("beagleCreateInstance failed with code $inst (resource=$(backend.resource), precision=$(backend.precision))")

    # Configure BEAGLE C++ thread pool count on CPU if requested
    if backend.resource === :cpu && backend.threads > 1 && lib.fn_set_cpu_thread_count != C_NULL
        ccall(lib.fn_set_cpu_thread_count, Cint, (Cint, Cint), inst, Cint(backend.threads))
    end

    # Upload tip states / tip partials & pattern weights
    for i in 1:nt
        if tip_compact[i]
            rc = ccall(lib.fn_set_tip_states, Cint, (Cint, Cint, Ptr{Cint}), inst, Cint(i - 1), tip_states[i])
            _beagle_check(rc, "beagleSetTipStates")
        else
            src = pats.tip_partials[tip_map[i]] # ns × np column-major (which is pattern-major in C!)
            rc = ccall(lib.fn_set_tip_partials, Cint, (Cint, Cint, Ptr{Cdouble}), inst, Cint(i - 1), vec(src))
            _beagle_check(rc, "beagleSetTipPartials")
        end
    end

    pw = Float64.(pats.weights)
    rc = ccall(lib.fn_set_pattern_weights, Cint, (Cint, Ptr{Cdouble}), inst, pw)
    _beagle_check(rc, "beagleSetPatternWeights")

    # Initialize identity transition matrix buffer (used for trifurcating unrooted roots)
    id_flat = zeros(Float64, ns * ns * nc)
    @inbounds for c in 0:(nc - 1), s in 0:(ns - 1)
        id_flat[c * ns * ns + s * ns + s + 1] = 1.0
    end
    rc = ccall(lib.fn_set_trans_mat, Cint, (Cint, Cint, Ptr{Cdouble}, Cdouble), inst, identity_mat_idx, id_flat, 1.0)
    _beagle_check(rc, "beagleSetTransitionMatrix(identity)")

    det = details[]
    rname = det.resourceName == C_NULL ? "unknown" : unsafe_string(det.resourceName)
    iname = det.implName == C_NULL ? "unknown" : unsafe_string(det.implName)

    cache = BeagleTreeLikelihoodCache(
        lib, inst, backend, rname, iname,
        ns, np, nc, nt, ntot, use_scaling,
        ones(Int, ntot), ones(Int, ntot),
        zeros(Float64, ntot),
        Vector{Cint}(undef, ntot),
        Vector{Float64}(undef, ntot),
        Vector{_CBeagleOperation}(undef, ni + 2),
        Vector{Cint}(undef, ni),
        Vector{Cint}(undef, ni),
        cum_scale_slots, 1, 1, false, trifurc_partial_idx, identity_mat_idx,
        Vector{Float64}(undef, ns * ns),
        Vector{Float64}(undef, ns * ns),
        Vector{Float64}(undef, ns),
        Vector{Float64}(undef, ns),
        Vector{Float64}(undef, nc),
        Vector{Float64}(undef, nc),
        UInt64(0), UInt64(0),
        aln, nothing,
        -Inf, -Inf, true, true, false
    )

    finalizer(cache) do c
        if !c.finalized && c.instance >= 0
            c.finalized = true
            ccall(c.lib.fn_finalize_instance, Cint, (Cint,), c.instance)
        end
    end

    return cache
end

function checkpoint_cache!(cache::BeagleTreeLikelihoodCache)
    copyto!(cache.saved_slot, cache.active_slot)
    cache.saved_cum_slot = cache.active_cum_slot
    cache.saved_loglik = cache.last_loglik
    cache.saved_partials_valid = cache.partials_valid
    return cache
end

function rollback_cache!(cache::BeagleTreeLikelihoodCache)
    copyto!(cache.active_slot, cache.saved_slot)
    cache.active_cum_slot = cache.saved_cum_slot
    cache.last_loglik = cache.saved_loglik
    cache.partials_valid = cache.saved_partials_valid
    return cache
end

@inline function _invalidate_cache_partials!(cache::BeagleTreeLikelihoodCache)
    cache.partials_valid = false
    return cache
end

# Upload substitution model eigendecomposition & equilibrium frequencies to BEAGLE
function _beagle_sync_model!(
    cache::BeagleTreeLikelihoodCache,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel
)
    ns = cache.nstates
    nc = cache.ncats
    changed = false
    Q = rate_matrix(sub_model)
    pi_v = frequencies(sub_model)
    qh = hash(Q, hash(pi_v))
    if qh != cache.last_Q_hash
        changed = true
        ec = eigen_cache(sub_model)
        # Convert Julia column-major U, Uinv to BEAGLE C row-major layout!
        @inbounds for i in 1:ns, j in 1:ns
            idx = (i - 1) * ns + j
            cache.evec_buf[idx] = ec.U[i, j]
            cache.ievec_buf[idx] = ec.Uinv[i, j]
        end
        copyto!(cache.eval_buf, ec.lambda)
        copyto!(cache.freq_buf, pi_v)
        rc1 = ccall(cache.lib.fn_set_eigen_decomp, Cint,
            (Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
            cache.instance, Cint(0), cache.evec_buf, cache.ievec_buf, cache.eval_buf)
        _beagle_check(rc1, "beagleSetEigenDecomposition")
        rc2 = ccall(cache.lib.fn_set_state_freqs, Cint,
            (Cint, Cint, Ptr{Cdouble}), cache.instance, Cint(0), cache.freq_buf)
        _beagle_check(rc2, "beagleSetStateFrequencies")
        cache.last_Q_hash = qh
    end

    rates = category_rates(rate_model)
    weights = category_weights(rate_model)
    rh = hash(rates, hash(weights))
    if rh != cache.last_rates_hash
        changed = true
        copyto!(cache.rate_buf, rates)
        copyto!(cache.weight_buf, weights)
        rc3 = ccall(cache.lib.fn_set_cat_rates, Cint, (Cint, Ptr{Cdouble}), cache.instance, cache.rate_buf)
        _beagle_check(rc3, "beagleSetCategoryRates")
        rc4 = ccall(cache.lib.fn_set_cat_weights, Cint, (Cint, Cint, Ptr{Cdouble}), cache.instance, Cint(0), cache.weight_buf)
        _beagle_check(rc4, "beagleSetCategoryWeights")
        cache.last_rates_hash = rh
    end
    return changed
end

function tree_loglikelihood!(
    cache::BeagleTreeLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock();
    force_full::Bool = false,
    populate_msgs::Bool = false
)::Float64
    if _beagle_sync_model!(cache, sub_model, rate_model) || !cache.partials_valid
        force_full = true
    end
    branch_substitutions!(cache.subs_buf, clock, tree)

    nt = cache.ntips
    r = root_node(tree)
    post_int = postorder_internal_nodes(tree)

    n_mats = 0
    n_ops = 0
    n_dirty_sc = 0
    mat_idx = cache.mat_indices
    edge_len = cache.edge_lengths
    ops = cache.ops_buf
    new_sc_buf = cache.scale_indices_buf
    old_sc_buf = cache.old_scale_indices_buf

    @inbounds for u in post_int
        if !force_full && !tree.dirty[u]
            continue
        end
        old_slot = cache.active_slot[u]
        new_slot = 3 - old_slot
        cache.active_slot[u] = new_slot
        dst_p = _beagle_partial_idx(u, new_slot, nt)
        dst_sc = cache.use_scaling ? _beagle_scale_idx(u, new_slot, nt) : _BEAGLE_OP_NONE
        if cache.use_scaling
            n_dirty_sc += 1
            old_sc_buf[n_dirty_sc] = _beagle_scale_idx(u, old_slot, nt)
            new_sc_buf[n_dirty_sc] = dst_sc
        end

        ch = tree.children[u]
        nch = length(ch)

        # Flip matrix slots & enqueue transition matrix updates for children of dirty node u
        for v in ch
            sv = cache.subs_buf[v]
            if sv < 0.0 || !isfinite(sv)
                cache.last_loglik = -Inf
                return -Inf
            end
            # For tips (whose partial slot is fixed), flip active_slot[v] purely as matrix slot!
            if v <= nt
                cache.active_slot[v] = 3 - cache.active_slot[v]
            end
            mv = _beagle_mat_idx(v, cache.active_slot[v])
            n_mats += 1
            mat_idx[n_mats] = mv
            edge_len[n_mats] = sv
        end

        if nch == 2
            c1, c2 = ch[1], ch[2]
            n_ops += 1
            ops[n_ops] = _CBeagleOperation(
                dst_p, dst_sc, _BEAGLE_OP_NONE,
                _beagle_partial_idx(c1, cache.active_slot[c1], nt),
                _beagle_mat_idx(c1, cache.active_slot[c1]),
                _beagle_partial_idx(c2, cache.active_slot[c2], nt),
                _beagle_mat_idx(c2, cache.active_slot[c2])
            )
        elseif nch == 3
            # Unrooted trifurcating root: (c1, c2) -> trifurc_buf, then (trifurc_buf, c3) -> dst_p
            c1, c2, c3 = ch[1], ch[2], ch[3]
            n_ops += 1
            ops[n_ops] = _CBeagleOperation(
                cache.trifurc_partial_idx, _BEAGLE_OP_NONE, _BEAGLE_OP_NONE,
                _beagle_partial_idx(c1, cache.active_slot[c1], nt),
                _beagle_mat_idx(c1, cache.active_slot[c1]),
                _beagle_partial_idx(c2, cache.active_slot[c2], nt),
                _beagle_mat_idx(c2, cache.active_slot[c2])
            )
            n_ops += 1
            ops[n_ops] = _CBeagleOperation(
                dst_p, dst_sc, _BEAGLE_OP_NONE,
                cache.trifurc_partial_idx, cache.identity_mat_idx,
                _beagle_partial_idx(c3, cache.active_slot[c3], nt),
                _beagle_mat_idx(c3, cache.active_slot[c3])
            )
        else
            error("BeagleTreeLikelihoodCache supports binary nodes and trifurcating roots (got degree $nch)")
        end
    end

    if n_mats > 0
        rc = ccall(cache.lib.fn_update_trans_mats, Cint,
            (Cint, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Cint),
            cache.instance, Cint(0), mat_idx, C_NULL, C_NULL, edge_len, Cint(n_mats))
        _beagle_check(rc, "beagleUpdateTransitionMatrices")
    end

    if n_ops > 0
        rc = ccall(cache.lib.fn_update_partials, Cint,
            (Cint, Ptr{_CBeagleOperation}, Cint, Cint),
            cache.instance, ops, Cint(n_ops), _BEAGLE_OP_NONE)
        _beagle_check(rc, "beagleUpdatePartials")
    end

    cum_idx_use = _BEAGLE_OP_NONE
    if cache.use_scaling
        if force_full || !cache.cum_scale_initialized
            new_cs_slot = 3 - cache.active_cum_slot
            cache.active_cum_slot = new_cs_slot
            cum_idx_use = cache.cum_scale_slots[new_cs_slot]
            rc_rst = ccall(cache.lib.fn_reset_scale_factors, Cint, (Cint, Cint), cache.instance, cum_idx_use)
            _beagle_check(rc_rst, "beagleResetScaleFactors")
            n_sc = length(post_int)
            @inbounds for (k, u) in enumerate(post_int)
                new_sc_buf[k] = _beagle_scale_idx(u, cache.active_slot[u], nt)
            end
            rc_acc = ccall(cache.lib.fn_accumulate_scale_factors, Cint,
                (Cint, Ptr{Cint}, Cint, Cint),
                cache.instance, new_sc_buf, Cint(n_sc), cum_idx_use)
            _beagle_check(rc_acc, "beagleAccumulateScaleFactors")
            cache.cum_scale_initialized = true
        elseif n_dirty_sc > 0
            # O(dirty) incremental cumulative scaler update + O(1) rollback!
            old_cs_idx = cache.cum_scale_slots[cache.active_cum_slot]
            new_cs_slot = 3 - cache.active_cum_slot
            cache.active_cum_slot = new_cs_slot
            cum_idx_use = cache.cum_scale_slots[new_cs_slot]
            rc_cp = ccall(cache.lib.fn_copy_scale_factors, Cint, (Cint, Cint, Cint), cache.instance, cum_idx_use, old_cs_idx)
            _beagle_check(rc_cp, "beagleCopyScaleFactors")
            rc_rm = ccall(cache.lib.fn_remove_scale_factors, Cint,
                (Cint, Ptr{Cint}, Cint, Cint),
                cache.instance, old_sc_buf, Cint(n_dirty_sc), cum_idx_use)
            _beagle_check(rc_rm, "beagleRemoveScaleFactors")
            rc_acc = ccall(cache.lib.fn_accumulate_scale_factors, Cint,
                (Cint, Ptr{Cint}, Cint, Cint),
                cache.instance, new_sc_buf, Cint(n_dirty_sc), cum_idx_use)
            _beagle_check(rc_acc, "beagleAccumulateScaleFactors")
        else
            cum_idx_use = cache.cum_scale_slots[cache.active_cum_slot]
        end
    end

    root_buf = Ref(_beagle_partial_idx(r, cache.active_slot[r], nt))
    cw_idx = Ref(Cint(0))
    sf_idx = Ref(Cint(0))
    cs_idx = Ref(cum_idx_use)
    out_ll = Ref(0.0)
    rc_ll = ccall(cache.lib.fn_calc_root_ll, Cint,
        (Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Cint, Ptr{Cdouble}),
        cache.instance, root_buf, cw_idx, sf_idx, cs_idx, Cint(1), out_ll)
    _beagle_check(rc_ll, "beagleCalculateRootLogLikelihoods")

    ll = out_ll[]
    if !isfinite(ll)
        cache.last_loglik = -Inf
        return -Inf
    end
    clear_dirty!(tree)
    cache.partials_valid = true
    cache.last_loglik = ll
    return ll
end

# Seamless analytical O(N) gradient fallback for BeagleTreeLikelihoodCache (enables NUTS/MAP/ML!)
function _ensure_native_grad_cache!(
    cache::BeagleTreeLikelihoodCache,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel
)::TreeLikelihoodCache
    if cache.native_grad_cache === nothing || cache.native_grad_cache.ncats != cache.ncats
        cache.native_grad_cache = TreeLikelihoodCache(cache.aln, tree, sub_model, rate_model)
    end
    return cache.native_grad_cache
end

function loglikelihood_and_branch_gradient!(
    grad_subs::AbstractVector{Float64},
    cache::BeagleTreeLikelihoodCache,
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

function loglikelihood_and_full_adjoint(
    cache::BeagleTreeLikelihoodCache,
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

# Factory helper constructing the right cache for any AbstractLikelihoodBackend
function make_likelihood_cache(
    backend::NativeBackend,
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel
)
    return TreeLikelihoodCache(aln, tree, sub_model, rate_model; threaded = backend.threaded)
end

function make_likelihood_cache(
    backend::BeagleBackend,
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel
)
    return BeagleTreeLikelihoodCache(aln, tree, sub_model, rate_model; backend = backend)
end
