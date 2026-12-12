# ==============================================================================
# src/models/treepriors/treepriors.jl
# Phylogenetic tree prior distributions (all ForwardDiff-differentiable w.r.t.
# both demographic/epidemiological parameters and TimeTree internal heights):
# - UniformTreePrior / BranchLengthPrior (for unrooted trees)
# - YulePrior (pure birth)
# - BirthDeathPrior (Stadler 2009/2010 constant-rate birth-death)
# - BirthDeathSkylinePrior (Stadler et al. 2013 piecewise-constant BDSKY)
# - ConstantCoalescentPrior (Kingman coalescent, homochronous & heterochronous)
# - SkylineCoalescentPrior (Drummond et al. 2005 Bayesian Skyline)
# - SkygridCoalescentPrior (Gill et al. 2013 Bayesian Skygrid + GMRF)
# - AbstractStructuredCoalescentPrior (native differentiable ODE priors &
#   Phylodynamics.jl extension hook)
# ==============================================================================

"""
    AbstractTreePrior

Abstract supertype for prior probability distributions over phylogenetic trees
(`UnrootedTree` or `TimeTree`). Implement `tree_logpdf(prior, tree)` and
optionally `tree_logpdf_and_height_gradient!(grad_h, prior, tree)`.
"""
abstract type AbstractTreePrior end

"""
    AbstractStructuredCoalescentPrior <: AbstractTreePrior

Abstract supertype for multi-deme structured coalescent tree priors (implemented
natively in `structured_coalescent.jl` and via `PhyloInferencePhylodynamicsExt`).
"""
abstract type AbstractStructuredCoalescentPrior <: AbstractTreePrior end

Distributions.logpdf(p::AbstractTreePrior, tree::AbstractPhyloTree) = tree_logpdf(p, tree)

"""
    supports_ad_params(p::AbstractTreePrior) -> Bool

Return `true` if `p` can be constructed and evaluated with `ForwardDiff.Dual`
continuous parameters inside `ContinuousBlockLogDensity`. Extensions wrapping
`Float64`-only external solvers may override this to `false`.
"""
supports_ad_params(::AbstractTreePrior) = true

# Generic fallback height-gradient using central finite differences (for custom external priors)
function tree_logpdf_and_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::AbstractTreePrior,
    tree::TimeTree;
    eps_fd::Float64 = 1e-6
)::Float64
    val = Float64(tree_logpdf(p, tree))
    isfinite(val) || return -Inf
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    for u in (nt + 1):ntot
        orig_h = tree.node_heights[u]
        m_br = Inf
        for c in tree.children[u]
            m_br = min(m_br, orig_h - tree.node_heights[c])
        end
        par = tree.parent[u]
        if par != 0
            m_br = min(m_br, tree.node_heights[par] - orig_h)
        end
        h_step = min(eps_fd, 0.25 * m_br)
        if h_step > 1e-12
            tree.node_heights[u] = orig_h + h_step; sync_branch_lengths!(tree)
            fp = Float64(tree_logpdf(p, tree))
            tree.node_heights[u] = orig_h - h_step; sync_branch_lengths!(tree)
            fm = Float64(tree_logpdf(p, tree))
            tree.node_heights[u] = orig_h; sync_branch_lengths!(tree)
            if isfinite(fp) && isfinite(fm)
                grad_h[u] += (fp - fm) / (2.0 * h_step)
            end
        end
    end
    return val
end

# Helper: ForwardDiff height gradient for any prior supporting `tree_logpdf(p, heights, tree)`
function _ad_tree_height_gradient!(
    grad_h::AbstractVector{Float64},
    p::AbstractTreePrior,
    tree::TimeTree
)::Float64
    is_valid_timetree(tree) || return -Inf
    nt = ntips(tree)
    ni = ninternal(tree)
    ntot = ntotal_nodes(tree)
    h_tips = tree.node_heights[1:nt]
    h_int = Float64[tree.node_heights[nt + i] for i in 1:ni]

    f_int = let p = p, tree = tree, h_tips = h_tips, nt = nt, ntot = ntot
        function (hi::AbstractVector{D}) where {D<:Real}
            h_full = Vector{D}(undef, ntot)
            @inbounds for i in 1:nt
                h_full[i] = D(h_tips[i])
            end
            @inbounds for i in 1:length(hi)
                h_full[nt + i] = hi[i]
            end
            return tree_logpdf(p, h_full, tree)
        end
    end

    res = ForwardDiff.DiffResults.GradientResult(h_int)
    ForwardDiff.gradient!(res, f_int, h_int)
    val = Float64(ForwardDiff.DiffResults.value(res))
    g_int = ForwardDiff.DiffResults.gradient(res)
    if isfinite(val)
        @inbounds for i in 1:ni
            gi = g_int[i]
            if isfinite(gi)
                grad_h[nt + i] += gi
            end
        end
    end
    return val
end

# ------------------------------------------------------------------------------
# Unrooted Tree Priors
# ------------------------------------------------------------------------------

"""
    UniformTreePrior(; branch_prior::UnivariateDistribution = Exponential(0.1))

Uniform prior over unrooted topologies combined with an i.i.d. prior over
branch lengths (default `Exponential(0.1)`). Pass `branch_prior = nothing` for
an improper flat prior (useful for pure ML).
"""
struct UniformTreePrior{D<:Union{Nothing, UnivariateDistribution}} <: AbstractTreePrior
    branch_prior::D
end
UniformTreePrior(; branch_prior::Union{Nothing, UnivariateDistribution} = Exponential(0.1)) =
    UniformTreePrior(branch_prior)

function tree_logpdf(p::UniformTreePrior, tree::AbstractPhyloTree)
    p.branch_prior === nothing && return 0.0
    r = root_node(tree)
    lp = 0.0
    @inbounds for u in 1:ntotal_nodes(tree)
        u == r && continue
        b = tree.branch_length[u]
        b > 0.0 || return -Inf
        lp += logpdf(p.branch_prior, b)
    end
    return lp
end

# ------------------------------------------------------------------------------
# Yule (Pure Birth) Prior
# ------------------------------------------------------------------------------

"""
    YulePrior(birth_rate::Real)

Pure-birth Yule tree prior on a rooted [`TimeTree`](@ref) with speciation/birth
rate `lambda > 0`:
`log p(T | λ) = (n - 1) * log(λ) - λ * sum(branch_lengths)` (up to labeling constant).
"""
struct YulePrior{T<:Real} <: AbstractTreePrior
    birth_rate::T
    function YulePrior(lambda::Real)
        ForwardDiff.value(lambda) > 0.0 || error("YulePrior birth_rate must be > 0")
        lf = float(lambda)
        return new{typeof(lf)}(lf)
    end
end

function tree_logpdf(p::YulePrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    tl = zero(R)
    @inbounds for u in 1:ntot
        u == r && continue
        par = tree.parent[u]
        b = heights[par] - heights[u]
        ForwardDiff.value(b) > 0.0 || return R(-Inf)
        tl += b
    end
    lam = R(p.birth_rate)
    return (nt - 1) * log(lam) - lam * tl
end

function tree_logpdf(p::YulePrior, tree::TimeTree)
    is_valid_timetree(tree) || return typeof(p.birth_rate)(-Inf)
    n = ntips(tree)
    lam = p.birth_rate
    return (n - 1) * log(lam) - lam * tree_length(tree)
end

function tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::YulePrior, tree::TimeTree)::Float64
    is_valid_timetree(tree) || return -Inf
    lam = Float64(ForwardDiff.value(p.birth_rate))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    @inbounds for u in (nt + 1):ntot
        deg_c = length(tree.children[u])
        coeff = u == r ? deg_c : (deg_c - 1)
        grad_h[u] -= lam * coeff
    end
    return (nt - 1) * log(lam) - lam * tree_length(tree)
end

# ------------------------------------------------------------------------------
# Constant-Rate Birth-Death Prior (Stadler 2009 / 2010, conditioned on n tips & root)
# ------------------------------------------------------------------------------

"""
    BirthDeathPrior(birth_rate::Real, death_rate::Real; rho::Real = 1.0,
                    sampling_rate::Real = 0.0, condition_on_root::Bool = true)

Constant-rate Birth-Death(-Sampling) tree prior (Stadler 2009, 2010).
- `birth_rate` (`λ > 0`): lineage birth/transmission rate
- `death_rate` (`μ >= 0`): lineage death/recovery rate (excluding serial sampling)
- `rho` (`0 <= ρ <= 1`): extant sampling probability at `t = 0`
- `sampling_rate` (`ψ >= 0`): serial sampling rate (for heterochronous trees)
"""
struct BirthDeathPrior{T<:Real} <: AbstractTreePrior
    birth_rate::T
    death_rate::T
    rho::T
    sampling_rate::T
    condition_on_root::Bool
    function BirthDeathPrior(
        birth_rate::Real,
        death_rate::Real;
        rho::Real = 1.0,
        sampling_rate::Real = 0.0,
        condition_on_root::Bool = true
    )
        ForwardDiff.value(birth_rate) > 0.0 || error("birth_rate must be > 0")
        ForwardDiff.value(death_rate) >= 0.0 || error("death_rate must be >= 0")
        (0.0 <= ForwardDiff.value(rho) <= 1.0) || error("rho must be in [0, 1]")
        ForwardDiff.value(sampling_rate) >= 0.0 || error("sampling_rate must be >= 0")
        lam, mu, rh, psi = promote(float(birth_rate), float(death_rate), float(rho), float(sampling_rate))
        return new{typeof(lam)}(lam, mu, rh, psi, condition_on_root)
    end
end

@inline function _bd_c1_c2(lam::R, mu::R, psi::R, rho::R) where {R<:Real}
    a = lam - mu - psi
    c1 = sqrt(a * a + 4 * lam * psi)
    c2 = -(a - 2 * lam * rho) / c1
    return c1, c2
end

@inline function _bd_log_q(t::R, c1::R, c2::R) where {R<:Real}
    e1 = exp(-c1 * t)
    val = (one(R) + c2)^2 + 2 * (one(R) - c2^2) * e1 + (one(R) - c2)^2 * e1 * e1
    ForwardDiff.value(val) > 0.0 || return R(-Inf)
    return c1 * t + log(val)
end

@inline function _bd_p0(t::R, lam::R, mu::R, psi::R, c1::R, c2::R) where {R<:Real}
    e1 = exp(-c1 * t)
    num = (one(R) - c2) * e1 - (one(R) + c2)
    den = (one(R) - c2) * e1 + (one(R) + c2)
    return (lam + mu + psi + c1 * (num / den)) / (2 * lam)
end

function tree_logpdf(p::BirthDeathPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
        end
    end

    lam, mu, psi, rho = R(p.birth_rate), R(p.death_rate), R(p.sampling_rate), R(p.rho)
    h_root = R(heights[r])

    if ForwardDiff.value(mu) == 0.0 && ForwardDiff.value(psi) == 0.0 && ForwardDiff.value(rho) == 1.0 &&
       !(T <: ForwardDiff.Dual)
        tl = zero(R)
        @inbounds for u in 1:ntot
            u == r && continue
            tl += heights[tree.parent[u]] - heights[u]
        end
        return (nt - 1) * log(lam) - lam * tl
    end

    c1, c2 = _bd_c1_c2(lam, mu, psi, rho)
    lp = zero(R)
    for u in (nt + 1):ntot
        hu = R(heights[u])
        lq = _bd_log_q(hu, c1, c2)
        isfinite(ForwardDiff.value(lq)) || return R(-Inf)
        lp += log(4 * lam) - lq
    end
    for i in 1:nt
        hi = R(heights[i])
        if ForwardDiff.value(hi) <= 1e-10
            ForwardDiff.value(rho) > 0.0 || return R(-Inf)
            lp += log(rho)
        else
            ForwardDiff.value(psi) > 0.0 || return R(-Inf)
            lq = _bd_log_q(hi, c1, c2)
            isfinite(ForwardDiff.value(lq)) || return R(-Inf)
            lp += log(psi) + lq - log(4.0)
        end
    end
    if p.condition_on_root
        p0_r = _bd_p0(h_root, lam, mu, psi, c1, c2)
        surv = one(R) - p0_r
        ForwardDiff.value(surv) > 0.0 || return R(-Inf)
        lp -= 2 * log(surv)
    end
    return lp
end

tree_logpdf(p::BirthDeathPrior, tree::TimeTree) =
    is_valid_timetree(tree) ? tree_logpdf(p, tree.node_heights, tree) : typeof(p.birth_rate)(-Inf)

tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::BirthDeathPrior, tree::TimeTree) =
    _ad_tree_height_gradient!(grad_h, p, tree)

# ------------------------------------------------------------------------------
# Birth-Death Skyline Prior (Stadler et al. 2013, PNAS)
# ------------------------------------------------------------------------------

"""
    BirthDeathSkylinePrior(birth_rates, death_rates, sampling_rates, change_times;
                           rho = 1.0)

Piecewise-constant Birth-Death Skyline (BDSKY, Stadler et al. 2013) tree prior.
Intervals are defined backward from present `t = 0`:
- Interval 1: `[0, change_times[1])`
- Interval `k`: `[change_times[k-1], change_times[k])`
- Interval `m`: `[change_times[m-1], Inf)`
"""
struct BirthDeathSkylinePrior{T<:Real} <: AbstractTreePrior
    birth_rates::Vector{T}
    death_rates::Vector{T}
    sampling_rates::Vector{T}
    change_times::Vector{Float64} # sorted positive times (length m - 1)
    rho::T
    function BirthDeathSkylinePrior(
        birth_rates::AbstractVector{<:Real},
        death_rates::AbstractVector{<:Real},
        sampling_rates::AbstractVector{<:Real},
        change_times::AbstractVector{<:Real};
        rho::Real = 1.0
    )
        m = length(birth_rates)
        m >= 1 || error("BDSKY requires at least 1 interval")
        length(death_rates) == m || error("death_rates length must match birth_rates")
        length(sampling_rates) == m || error("sampling_rates length must match birth_rates")
        length(change_times) == m - 1 || error("change_times length must be length(birth_rates) - 1")
        all(x -> ForwardDiff.value(x) > 0.0, birth_rates) || error("birth_rates must be > 0")
        all(x -> ForwardDiff.value(x) >= 0.0, death_rates) || error("death_rates must be >= 0")
        all(x -> ForwardDiff.value(x) >= 0.0, sampling_rates) || error("sampling_rates must be >= 0")
        ct = Float64.(ForwardDiff.value.(change_times))
        issorted(ct) || error("change_times must be sorted ascending")
        T = promote_type(
            typeof(float(zero(eltype(birth_rates)))),
            typeof(float(zero(eltype(death_rates)))),
            typeof(float(zero(eltype(sampling_rates)))),
            typeof(float(rho))
        )
        return new{T}(Vector{T}(birth_rates), Vector{T}(death_rates), Vector{T}(sampling_rates), ct, T(rho))
    end
end

function tree_logpdf(p::BirthDeathSkylinePrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
        end
    end

    m = length(p.birth_rates)
    if m == 1
        return tree_logpdf(
            BirthDeathPrior(p.birth_rates[1], p.death_rates[1]; rho=p.rho, sampling_rate=p.sampling_rates[1], condition_on_root=false),
            heights, tree
        )
    end

    t_bounds = vcat(0.0, p.change_times, Inf)
    A = Vector{R}(undef, m)
    B = Vector{R}(undef, m)

    p_curr = one(R) - R(p.rho)
    for i in 1:m
        lam = R(p.birth_rates[i])
        mu = R(p.death_rates[i])
        psi = R(p.sampling_rates[i])
        Ai = sqrt((lam - mu - psi)^2 + 4 * lam * psi)
        Bi = ((one(R) - 2 * p_curr) * lam + mu + psi) / Ai
        A[i] = Ai
        B[i] = Bi
        if i < m
            dt = t_bounds[i + 1] - t_bounds[i]
            e = exp(-Ai * dt)
            num = e * (one(R) - Bi) - (one(R) + Bi)
            den = e * (one(R) - Bi) + (one(R) + Bi)
            p_curr = (lam + mu + psi + Ai * (num / den)) / (2 * lam)
        end
    end

    @inline function log_q_ratio(i::Int, dt)
        Ai, Bi = A[i], B[i]
        e = exp(-Ai * dt)
        val = (one(R) + Bi)^2 + 2 * (one(R) - Bi^2) * e + (one(R) - Bi)^2 * e * e
        ForwardDiff.value(val) > 0.0 || return R(-Inf)
        return log(4.0) - (Ai * dt + log(val))
    end

    cum_log_q = zeros(R, m)
    for i in 2:m
        cum_log_q[i] = cum_log_q[i - 1] + log_q_ratio(i - 1, R(t_bounds[i] - t_bounds[i - 1]))
    end

    function find_interval(h_val::Float64)
        for i in 1:(m - 1)
            h_val < p.change_times[i] && return i
        end
        return m
    end

    lp = zero(R)
    for u in (nt + 1):ntot
        hu = R(heights[u])
        idx = find_interval(ForwardDiff.value(hu))
        lq = cum_log_q[idx] + log_q_ratio(idx, hu - t_bounds[idx])
        isfinite(ForwardDiff.value(lq)) || return R(-Inf)
        lp += log(R(p.birth_rates[idx])) + lq
    end
    for u in 1:nt
        hu = R(heights[u])
        if ForwardDiff.value(hu) <= 1e-10
            if ForwardDiff.value(p.rho) > 0.0
                lp += log(R(p.rho))
            elseif ForwardDiff.value(p.sampling_rates[1]) > 0.0
                # Purely serial BDSKY (`rho == 0`): latest tip has h == 0 by
                # convention (`max_date - date`), contributing `log(psi_1)` since `q_1(0) = 1`.
                lp += log(R(p.sampling_rates[1]))
            else
                return R(-Inf)
            end
        else
            idx = find_interval(ForwardDiff.value(hu))
            ForwardDiff.value(p.sampling_rates[idx]) > 0.0 || return R(-Inf)
            lq = cum_log_q[idx] + log_q_ratio(idx, hu - t_bounds[idx])
            isfinite(ForwardDiff.value(lq)) || return R(-Inf)
            lp += log(R(p.sampling_rates[idx])) - lq
        end
    end
    return lp
end

tree_logpdf(p::BirthDeathSkylinePrior, tree::TimeTree) =
    is_valid_timetree(tree) ? tree_logpdf(p, tree.node_heights, tree) : typeof(p.rho)(-Inf)

tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::BirthDeathSkylinePrior, tree::TimeTree) =
    _ad_tree_height_gradient!(grad_h, p, tree)

# ------------------------------------------------------------------------------
# Coalescent Tree Priors (Homochronous & Heterochronous Event Sweep)
# ------------------------------------------------------------------------------

function _coalescent_event_order(heights::AbstractVector{<:Real}, nt::Int)
    ntot = length(heights)
    order = collect(1:ntot)
    sort!(order; by = u -> (ForwardDiff.value(heights[u]), u > nt))
    return order
end

function _coalescent_intervals(tree::TimeTree)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    events = Vector{Tuple{Float64, Bool}}(undef, ntot)
    @inbounds for u in 1:nt
        events[u] = (tree.node_heights[u], false)
    end
    @inbounds for u in (nt + 1):ntot
        events[u] = (tree.node_heights[u], true)
    end
    sort!(events; by = e -> (e[1], e[2]))
    return events
end

"""
    ConstantCoalescentPrior(Ne::Real)

Kingman coalescent tree prior with constant effective population size `Ne > 0`.
Supports both homochronous and heterochronous (serially sampled) [`TimeTree`](@ref)s.
"""
struct ConstantCoalescentPrior{T<:Real} <: AbstractTreePrior
    Ne::T
    function ConstantCoalescentPrior(Ne::Real)
        ForwardDiff.value(Ne) > 0.0 || error("ConstantCoalescentPrior Ne must be > 0")
        nf = float(Ne)
        return new{typeof(nf)}(nf)
    end
end

function tree_logpdf(p::ConstantCoalescentPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
        end
    end

    order = _coalescent_event_order(heights, nt)
    inv_Ne = one(R) / R(p.Ne)
    log_inv_Ne = -log(R(p.Ne))

    lp = zero(R)
    k = 0
    prev_h = R(heights[order[1]])
    @inbounds for u in order
        h = R(heights[u])
        dt = h - prev_h
        if ForwardDiff.value(dt) > 0.0 && k >= 2
            lp -= (0.5 * k * (k - 1)) * dt * inv_Ne
        end
        if u > nt
            lp += log_inv_Ne
            k -= 1
        else
            k += 1
        end
        prev_h = h
    end
    return lp
end

struct _CoalScratch
    tip_h::Vector{Float64}
    int_h::Vector{Float64}
end

const _COAL_SCRATCH = _CoalScratch[_CoalScratch(Float64[], Float64[]) for _ in 1:64]

@inline function _get_coal_scratch(nt::Int, ni::Int)::_CoalScratch
    tid = Threads.threadid()
    if tid > length(_COAL_SCRATCH)
        while length(_COAL_SCRATCH) < tid
            push!(_COAL_SCRATCH, _CoalScratch(Float64[], Float64[]))
        end
    end
    sc = @inbounds _COAL_SCRATCH[tid]
    length(sc.tip_h) == nt || resize!(sc.tip_h, nt)
    length(sc.int_h) == ni || resize!(sc.int_h, ni)
    return sc
end

# Zero-allocation O(N log N) Kingman coalescent intensity A(T) = sum binom(k_j, 2) dt_j
# Bit-exact with _coalescent_event_order (tips ordered before coalescent events on ties).
function _coalescent_intensity_fast(tree::TimeTree)::Float64
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    ni = ntot - nt
    ni == nt - 1 || return NaN
    h = tree.node_heights
    sc = _get_coal_scratch(nt, ni)
    tip_h = sc.tip_h
    int_h = sc.int_h

    homo = true
    @inbounds for i in 1:nt
        hi = h[i]
        tip_h[i] = hi
        if hi != 0.0
            homo = false
        end
    end
    @inbounds for i in 1:ni
        int_h[i] = h[nt + i]
    end
    sort!(int_h; alg = QuickSort)

    if homo
        # Homochronous fast path: all nt tips at height 0.0
        A = 0.0
        k = nt
        prev_h = 0.0
        @inbounds for j in 1:ni
            hj = int_h[j]
            dt = hj - prev_h
            if dt > 0.0 && k >= 2
                A += (0.5 * k * (k - 1)) * dt
            end
            k -= 1
            prev_h = hj
        end
        return A
    end

    sort!(tip_h; alg = QuickSort)
    A = 0.0
    k = 0
    i = 1
    j = 1
    prev_h = @inbounds (tip_h[1] <= int_h[1] ? tip_h[1] : int_h[1])
    @inbounds while i <= nt && j <= ni
        ti = tip_h[i]
        hj = int_h[j]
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
        hj = int_h[j]
        dt = hj - prev_h
        if dt > 0.0 && k >= 2
            A += (0.5 * k * (k - 1)) * dt
        end
        k -= 1
        prev_h = hj
        j += 1
    end
    return A
end

function tree_logpdf(p::ConstantCoalescentPrior{Float64}, tree::TimeTree)::Float64
    is_valid_timetree(tree) || return -Inf
    A = _coalescent_intensity_fast(tree)
    isnan(A) && return -Inf
    nt = ntips(tree)
    return -(nt - 1) * log(p.Ne) - A / p.Ne
end

tree_logpdf(p::ConstantCoalescentPrior, tree::TimeTree) =
    is_valid_timetree(tree) ? tree_logpdf(p, tree.node_heights, tree) : typeof(p.Ne)(-Inf)

# Exact O(N log N) analytical height gradient for Kingman ConstantCoalescentPrior:
# Moving internal node u at height h_u up by +δ lengthens the k-lineage interval
# below h_u and shortens the (k-1)-lineage interval above h_u:
# ∂ log p / ∂ h_u = - [k(k-1)/2 - (k-1)(k-2)/2] / Ne = -(k - 1) / Ne !
function tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::ConstantCoalescentPrior, tree::TimeTree)::Float64
    is_valid_timetree(tree) || return -Inf
    Ne = Float64(ForwardDiff.value(p.Ne))
    inv_Ne = 1.0 / Ne
    log_inv_Ne = -log(Ne)
    nt = ntips(tree)
    order = _coalescent_event_order(tree.node_heights, nt)

    lp = 0.0
    k = 0
    prev_h = tree.node_heights[order[1]]
    @inbounds for u in order
        h = tree.node_heights[u]
        dt = h - prev_h
        if dt > 0.0 && k >= 2
            lp -= (0.5 * k * (k - 1)) * dt * inv_Ne
        end
        if u > nt
            lp += log_inv_Ne
            if k >= 2
                grad_h[u] -= (k - 1) * inv_Ne
            end
            k -= 1
        else
            k += 1
        end
        prev_h = h
    end
    return lp
end

"""
    SkylineCoalescentPrior(Ne_values::AbstractVector{<:Real}, group_sizes::AbstractVector{Int})

Drummond et al. (2005) Bayesian Skyline Plot (BSP) piecewise-constant coalescent
tree prior. `group_sizes` specifies the number of coalescent events grouped into
each piecewise population-size epoch (`sum(group_sizes) == ntips - 1`).
"""
struct SkylineCoalescentPrior{T<:Real} <: AbstractTreePrior
    Ne_values::Vector{T}
    group_sizes::Vector{Int}
    function SkylineCoalescentPrior(Ne_values::AbstractVector{<:Real}, group_sizes::AbstractVector{Int})
        length(Ne_values) == length(group_sizes) || error("Ne_values and group_sizes must have equal length")
        all(x -> ForwardDiff.value(x) > 0.0, Ne_values) || error("Skyline Ne_values must be > 0")
        all(>=(1), group_sizes) || error("Skyline group_sizes must be >= 1")
        Tf = typeof(float(zero(eltype(Ne_values))))
        return new{Tf}(Vector{Tf}(Ne_values), copy(group_sizes))
    end
end

function tree_logpdf(p::SkylineCoalescentPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
        end
    end
    sum(p.group_sizes) == nt - 1 || error("sum(group_sizes) ($(sum(p.group_sizes))) != ntips - 1 ($(nt - 1))")
    order = _coalescent_event_order(heights, nt)

    lp = zero(R)
    k = 0
    prev_h = R(heights[order[1]])
    group_idx = 1
    coals_in_group = 0

    @inbounds for u in order
        h = R(heights[u])
        dt = h - prev_h
        Ne_curr = R(p.Ne_values[group_idx])
        if ForwardDiff.value(dt) > 0.0 && k >= 2
            lp -= (0.5 * k * (k - 1)) * dt / Ne_curr
        end
        if u > nt
            lp -= log(Ne_curr)
            k -= 1
            coals_in_group += 1
            if coals_in_group >= p.group_sizes[group_idx] && group_idx < length(p.Ne_values)
                group_idx += 1
                coals_in_group = 0
            end
        else
            k += 1
        end
        prev_h = h
    end
    return lp
end

tree_logpdf(p::SkylineCoalescentPrior{T}, tree::TimeTree) where {T} =
    is_valid_timetree(tree) ? tree_logpdf(p, tree.node_heights, tree) : T(-Inf)

tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::SkylineCoalescentPrior, tree::TimeTree) =
    _ad_tree_height_gradient!(grad_h, p, tree)

"""
    SkygridCoalescentPrior(log_Ne::AbstractVector{<:Real}, grid_times::AbstractVector{<:Real};
                           precision::Real = 1.0, include_gmrf_prior::Bool = true)

Gill et al. (2013) Bayesian Skygrid piecewise-constant coalescent prior over
fixed backward grid change-points `0 < grid_times[1] < ... < grid_times[M-1]`
with `M = length(log_Ne)` epochs (`Ne[m] = exp(log_Ne[m])`) and optional first-order
Gaussian Markov Random Field (GMRF) smoothing prior with precision `tau`.
"""
struct SkygridCoalescentPrior{T<:Real} <: AbstractTreePrior
    log_Ne::Vector{T}
    grid_times::Vector{Float64} # length M - 1
    precision::T
    include_gmrf_prior::Bool
    function SkygridCoalescentPrior(
        log_Ne::AbstractVector{<:Real},
        grid_times::AbstractVector{<:Real};
        precision::Real = 1.0,
        include_gmrf_prior::Bool = true
    )
        M = length(log_Ne)
        M >= 1 || error("Skygrid requires at least 1 epoch")
        length(grid_times) == M - 1 || error("grid_times must have length length(log_Ne) - 1")
        gt = Float64.(ForwardDiff.value.(grid_times))
        issorted(gt) || error("grid_times must be sorted ascending")
        ForwardDiff.value(precision) > 0.0 || error("GMRF precision must be > 0")
        T = promote_type(typeof(float(zero(eltype(log_Ne)))), typeof(float(precision)))
        return new{T}(Vector{T}(log_Ne), gt, T(precision), include_gmrf_prior)
    end
end

function tree_logpdf(p::SkygridCoalescentPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    @inbounds for u in (nt + 1):ntot
        hu_v = ForwardDiff.value(heights[u])
        for c in tree.children[u]
            ForwardDiff.value(heights[c]) < hu_v || return R(-Inf)
        end
    end

    order = _coalescent_event_order(heights, nt)
    M = length(p.log_Ne)
    lp = zero(R)
    k = 0
    prev_h = R(heights[order[1]])

    @inline function epoch_at(h_val::Float64)
        for m in 1:(M - 1)
            h_val < p.grid_times[m] && return m
        end
        return M
    end

    @inbounds for u in order
        h = R(heights[u])
        hv = ForwardDiff.value(h)
        if hv > ForwardDiff.value(prev_h) && k >= 2
            rate_k = 0.5 * k * (k - 1)
            t_cur = prev_h
            ep = epoch_at(ForwardDiff.value(t_cur))
            while ForwardDiff.value(t_cur) < hv
                t_next = (ep < M && p.grid_times[ep] < hv) ? R(p.grid_times[ep]) : h
                dt = t_next - t_cur
                if ForwardDiff.value(dt) > 0.0
                    lp -= rate_k * dt * exp(-R(p.log_Ne[ep]))
                end
                t_cur = t_next
                if ForwardDiff.value(t_cur) < hv && ep < M
                    ep += 1
                end
            end
        end
        if u > nt
            ep_c = epoch_at(hv)
            lp -= R(p.log_Ne[ep_c])
            k -= 1
        else
            k += 1
        end
        prev_h = h
    end

    if p.include_gmrf_prior && M > 1
        tau = R(p.precision)
        quad = zero(R)
        @inbounds for m in 1:(M - 1)
            d = R(p.log_Ne[m + 1]) - R(p.log_Ne[m])
            quad += d * d
        end
        lp += 0.5 * (M - 1) * log(tau / (2.0 * pi)) - 0.5 * tau * quad
    end
    return lp
end

tree_logpdf(p::SkygridCoalescentPrior{T}, tree::TimeTree) where {T} =
    is_valid_timetree(tree) ? tree_logpdf(p, tree.node_heights, tree) : T(-Inf)

tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::SkygridCoalescentPrior, tree::TimeTree) =
    _ad_tree_height_gradient!(grad_h, p, tree)
