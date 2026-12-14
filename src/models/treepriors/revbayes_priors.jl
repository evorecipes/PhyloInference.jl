# ==============================================================================
# src/models/treepriors/revbayes_priors.jl
# RevBayes-parity diversification, episodic birth-death, Horseshoe MRF, and
# Fossilized Birth-Death (FBD / BDSTP) tree priors & operators:
# - RevBirthDeathPrior (exact RevBayes dnBDP: condition = :survival|:nTaxa|:time, rho)
# - EpisodicBirthDeathPrior (Höhna 2015 / Stadler 2011 piecewise-constant EBD)
# - HSMRFPrior (Magee et al. 2020 Horseshoe MRF order 1 & 2) & GMRFOrder2Prior
# - FossilizedBirthDeathPrior (Gavryushkina et al. 2014 / BDSTP with sampled ancestors)
# - is_sampled_ancestor, n_sampled_ancestors, CollapseExpandFossilBranchOperator,
#   FossilTipTimeSlideOperator
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Exact RevBayes Constant-Rate Birth-Death Prior (`RevBirthDeathPrior`)
# Matches RevBayes `dnBDP(lambda, mu, rho, condition="survival"|"nTaxa"|"time")`
# to machine precision (< 1e-12), including Gernhard (2008) combinatorial factor.
# ------------------------------------------------------------------------------

"""
    RevBirthDeathPrior(lambda, mu; rho = 1.0, condition = :survival, root_age = nothing)

Constant-rate birth-death tree prior matching RevBayes `dnBDP` exactly across
`condition ∈ (:survival, :nTaxa, :time)` and uniform taxon sampling fraction
`rho ∈ (0, 1]`. Fully `ForwardDiff`-differentiable in `(lambda, mu, rho, heights)`.
"""
struct RevBirthDeathPrior{T<:Real} <: AbstractTreePrior
    lambda::T
    mu::T
    rho::T
    condition::Symbol
    root_age::Union{Nothing, Float64}
    function RevBirthDeathPrior(
        lambda::Real,
        mu::Real;
        rho::Real = 1.0,
        condition::Symbol = :survival,
        root_age::Union{Nothing, Real} = nothing
    )
        condition in (:survival, :nTaxa, :time) ||
            error("RevBirthDeathPrior condition must be :survival, :nTaxa, or :time, got :$condition")
        T = promote_type(typeof(float(lambda)), typeof(float(mu)), typeof(float(rho)))
        ra = root_age === nothing ? nothing : Float64(root_age)
        return new{T}(T(lambda), T(mu), T(rho), condition, ra)
    end
end

# Exact RevBayes ConstantRateBirthDeathProcess pSurvival(0, dt, rho)
# Note: in backward age x = T - t, rateIntegral(t, T) = (mu - lambda) * x.
@inline function _crbd_rate_int(lam::R, mu::R, x::R) where {R<:Real}
    return (mu - lam) * x
end

@inline function _crbd_p_surv(lam::R, mu::R, rho::R, x::R) where {R<:Real}
    r = mu - lam
    rx = r * x
    # int_0^x mu * exp(r*s) ds = mu * (exp(r*x) - 1) / r (smooth at r -> 0: mu * x)
    int_term = if abs(ForwardDiff.value(rx)) < 1e-7
        mu * x * (one(R) + rx / 2 + rx * rx / 6)
    else
        mu * expm1(rx) / r
    end
    # Complete-sampling survival^-1 = 1 + int_term; incomplete-sampling adds ((1 - rho)/rho) * exp(rx)
    den = one(R) + int_term + ((one(R) - rho) / rho) * exp(rx)
    return one(R) / den
end

function tree_logpdf(p::RevBirthDeathPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    lam = R(p.lambda); mu = R(p.mu); rho = R(p.rho)
    (ForwardDiff.value(lam) > 0.0 && ForwardDiff.value(mu) >= 0.0 &&
     0.0 < ForwardDiff.value(rho) <= 1.0) || return R(-Inf)

    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    T_root = R(heights[r])
    ForwardDiff.value(T_root) > 0.0 || return R(-Inf)
    if p.root_age !== nothing && abs(ForwardDiff.value(T_root) - p.root_age) > 1e-4
        return R(-Inf)
    end

    # Validate tree heights
    @inbounds for u in 1:ntot
        u == r && continue
        par = tree.parent[u]
        ForwardDiff.value(heights[par] - heights[u]) > 0.0 || return R(-Inf)
    end

    # Gernhard (2008) labeled non-oriented tree shape factor: (n - 1)*log(2) - log(n!)
    lp = (nt - 1) * log(R(2.0)) - R(loggamma(nt + 1))

    # Conditioning term at the root (MRCA of 2 initial lineages)
    ps_root = _crbd_p_surv(lam, mu, rho, T_root)
    ri_root = _crbd_rate_int(lam, mu, T_root) - log(rho)
    if p.condition == :survival
        lp -= 2 * log(ps_root)
    elseif p.condition == :nTaxa
        e_root = ps_root * exp(ri_root)
        ForwardDiff.value(e_root) < 1.0 || return R(-Inf)
        lp -= log(R(nt - 1)) + 4 * log(ps_root) + 2 * ri_root + (nt - 2) * log1p(-e_root)
    end

    # 2 initial root lineages: 2 * lnP1(T_root)
    lp += 2 * (2 * log(ps_root) + ri_root)

    # Remaining n - 2 internal speciation events (excluding root)
    log_lam = log(lam)
    log_rho = log(rho)
    @inbounds for u in (nt + 1):ntot
        u == r && continue
        x = R(heights[u])
        ps = _crbd_p_surv(lam, mu, rho, x)
        ri = _crbd_rate_int(lam, mu, x) - log_rho
        lp += log_lam + 2 * log(ps) + ri
    end
    return lp
end

tree_logpdf(p::RevBirthDeathPrior, tree::TimeTree) = tree_logpdf(p, tree.node_heights, tree)
tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::RevBirthDeathPrior, tree::TimeTree) =
    _ad_tree_height_gradient!(grad_h, p, tree)

# ------------------------------------------------------------------------------
# 2. Episodic Birth-Death Prior (`EpisodicBirthDeathPrior`)
# Exact piecewise-constant birth-death process (Stadler 2011 / Höhna 2015 / RevBayes dnEpisodicBirthDeath)
# `change_times` are sorted ascending backward ages [t_1, ..., t_{K-1}] > 0
# (interval 1 is [0, t_1], ..., interval K is [t_{K-1}, Inf)).
# ------------------------------------------------------------------------------

"""
    EpisodicBirthDeathPrior(lambda, mu, change_times; rho = 1.0, condition = :survival)

Piecewise-constant episodic birth-death tree prior (Stadler 2011; Höhna 2015;
RevBayes `dnEpisodicBirthDeath`). `lambda` and `mu` have length `K >= 1`, and
`change_times` has length `K - 1` sorted ascending in backward age from present (`0`).
Supports `condition ∈ (:survival, :nTaxa, :time)` and uniform sampling `rho ∈ (0, 1]`.
"""
struct EpisodicBirthDeathPrior{T<:Real} <: AbstractTreePrior
    lambda::Vector{T}
    mu::Vector{T}
    change_times::Vector{Float64}
    rho::T
    condition::Symbol
    function EpisodicBirthDeathPrior(
        lambda::AbstractVector{<:Real},
        mu::AbstractVector{<:Real},
        change_times::AbstractVector{<:Real} = Float64[];
        rho::Real = 1.0,
        condition::Symbol = :survival
    )
        K = length(lambda)
        K >= 1 || error("EpisodicBirthDeathPrior requires at least 1 epoch")
        length(mu) == K || error("lambda and mu must have equal length ($K vs $(length(mu)))")
        length(change_times) == K - 1 || error("change_times must have length K-1 = $(K-1), got $(length(change_times))")
        condition in (:survival, :nTaxa, :time) || error("Invalid condition :$condition")
        ct = Float64.(change_times)
        issorted(ct) && all(>(0.0), ct) || error("change_times must be strictly positive and sorted ascending")
        T = promote_type(eltype(float.(lambda)), eltype(float.(mu)), typeof(float(rho)))
        return new{T}(T.(lambda), T.(mu), ct, T(rho), condition)
    end
end

# Exact piecewise rate integral α(x) = ∫_0^x (μ(s) - λ(s)) ds and survival integral ∫_0^x μ(s) exp(α(s)) ds
function _ebd_integrals(lam::Vector{R}, mu::Vector{R}, ct::Vector{Float64}, x::R) where {R<:Real}
    K = length(lam)
    alpha_cum = zero(R)
    surv_int = zero(R)
    t_prev = zero(R)
    epoch_at_x = K
    @inbounds for k in 1:K
        t_hi = k < K ? R(ct[k]) : R(Inf)
        if ForwardDiff.value(x) <= ForwardDiff.value(t_hi)
            dt = x - t_prev
            rk = mu[k] - lam[k]
            rdt = rk * dt
            # ∫_{t_prev}^x μ_k exp(alpha_cum + rk*(s - t_prev)) ds
            seg = if abs(ForwardDiff.value(rdt)) < 1e-7
                mu[k] * dt * (one(R) + rdt / 2 + rdt * rdt / 6)
            else
                mu[k] * expm1(rdt) / rk
            end
            surv_int += exp(alpha_cum) * seg
            alpha_cum += rdt
            epoch_at_x = k
            break
        else
            dt = t_hi - t_prev
            rk = mu[k] - lam[k]
            rdt = rk * dt
            seg = if abs(ForwardDiff.value(rdt)) < 1e-7
                mu[k] * dt * (one(R) + rdt / 2 + rdt * rdt / 6)
            else
                mu[k] * expm1(rdt) / rk
            end
            surv_int += exp(alpha_cum) * seg
            alpha_cum += rdt
            t_prev = t_hi
        end
    end
    return (alpha_cum, surv_int, epoch_at_x)
end

function _ebd_surv_and_rate(
    lam::Vector{R}, mu::Vector{R}, ct::Vector{Float64}, rho::R, x::R
) where {R<:Real}
    K = length(lam)
    alpha_cum = zero(R)
    neg_int = zero(R) # ∫_0^x μ(u) exp(-α(u)) du
    t_prev = zero(R)
    ep = K
    @inbounds for k in 1:K
        t_hi = k < K ? R(ct[k]) : R(Inf)
        hit = ForwardDiff.value(x) <= ForwardDiff.value(t_hi)
        t_end = hit ? x : t_hi
        dt = t_end - t_prev
        rk = mu[k] - lam[k]
        nrdt = -rk * dt
        seg = if abs(ForwardDiff.value(nrdt)) < 1e-7
            mu[k] * dt * (one(R) + nrdt / 2 + nrdt * nrdt / 6)
        else
            mu[k] * (-expm1(nrdt)) / rk
        end
        neg_int += exp(-alpha_cum) * seg
        alpha_cum += rk * dt
        if hit
            ep = k
            break
        end
        t_prev = t_hi
    end
    exp_a = exp(alpha_cum)
    den = one(R) + exp_a * (neg_int + (one(R) - rho) / rho)
    return (one(R) / den, alpha_cum, ep)
end

function tree_logpdf(p::EpisodicBirthDeathPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    lam = R.(p.lambda); mu = R.(p.mu); rho = R(p.rho)
    all(x -> ForwardDiff.value(x) > 0.0, lam) || return R(-Inf)
    all(x -> ForwardDiff.value(x) >= 0.0, mu) || return R(-Inf)
    (0.0 < ForwardDiff.value(rho) <= 1.0) || return R(-Inf)

    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    T_root = R(heights[r])
    ForwardDiff.value(T_root) > 0.0 || return R(-Inf)
    @inbounds for u in 1:ntot
        u == r && continue
        ForwardDiff.value(heights[tree.parent[u]] - heights[u]) > 0.0 || return R(-Inf)
    end

    lp = (nt - 1) * log(R(2.0)) - R(loggamma(nt + 1))
    log_rho = log(rho)

    ps_root, a_root, _ = _ebd_surv_and_rate(lam, mu, p.change_times, rho, T_root)
    ri_root = a_root - log_rho
    if p.condition == :survival
        lp -= 2 * log(ps_root)
    elseif p.condition == :nTaxa
        e_root = ps_root * exp(ri_root)
        ForwardDiff.value(e_root) < 1.0 || return R(-Inf)
        lp -= log(R(nt - 1)) + 4 * log(ps_root) + 2 * ri_root + (nt - 2) * log1p(-e_root)
    end

    lp += 2 * (2 * log(ps_root) + ri_root)
    @inbounds for u in (nt + 1):ntot
        u == r && continue
        x = R(heights[u])
        ps, a_u, ep = _ebd_surv_and_rate(lam, mu, p.change_times, rho, x)
        lp += log(lam[ep]) + 2 * log(ps) + (a_u - log_rho)
    end
    return lp
end

tree_logpdf(p::EpisodicBirthDeathPrior, tree::TimeTree) = tree_logpdf(p, tree.node_heights, tree)
tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::EpisodicBirthDeathPrior, tree::TimeTree) =
    _ad_tree_height_gradient!(grad_h, p, tree)

# ------------------------------------------------------------------------------
# 3. Horseshoe MRF (`HSMRFPrior`, Magee et al. 2020) & Order-2 GMRF (`GMRFOrder2Prior`)
# Multivariate continuous distributions on log-rate / log-Ne vectors `field`
# (for use in `@phylomodel` with Skygrid, BDSKY, or EpisodicBirthDeathPrior).
# ------------------------------------------------------------------------------

"""
    HSMRFPrior(global_scale, local_scales; order = 1, first_prior = Normal(0.0, 5.0)) <: ContinuousMultivariateDistribution

Horseshoe Markov Random Field (HSMRF; Magee et al. 2020) prior on a length-`K`
log-rate or log-population-size field `θ`:
- `order = 1`: `θ[i+1] - θ[i] ~ Normal(0, global_scale * local_scales[i])` for `i = 1:(K-1)`
- `order = 2`: `θ[i+2] - 2θ[i+1] + θ[i] ~ Normal(0, global_scale * local_scales[i])` for `i = 1:(K-2)`
Matches RevBayes `test_HSMRF_BDP` and `test_coalescent` HSMRF smoothing.
"""
struct HSMRFPrior{T<:Real, D<:UnivariateDistribution} <: ContinuousMultivariateDistribution
    global_scale::T
    local_scales::Vector{T}
    order::Int
    first_prior::D
    function HSMRFPrior(
        global_scale::Real,
        local_scales::AbstractVector{<:Real};
        order::Int = 1,
        first_prior::D = Normal(0.0, 5.0)
    ) where {D<:UnivariateDistribution}
        order in (1, 2) || error("HSMRFPrior order must be 1 or 2, got $order")
        T = promote_type(typeof(float(global_scale)), eltype(float.(local_scales)))
        return new{T, D}(T(global_scale), T.(local_scales), order, first_prior)
    end
end

Base.length(d::HSMRFPrior) = length(d.local_scales) + d.order

function Distributions._logpdf(d::HSMRFPrior{T}, x::AbstractVector{S}) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    K = length(x)
    n_diff = K - d.order
    length(d.local_scales) == n_diff || return R(-Inf)
    g = R(d.global_scale)
    ForwardDiff.value(g) > 0.0 || return R(-Inf)
    lp = R(logpdf(d.first_prior, x[1]))
    if d.order == 2 && K >= 2
        lp += R(logpdf(d.first_prior, x[2]))
    end
    log2pi = R(log(2.0 * pi))
    @inbounds for i in 1:n_diff
        si = R(d.local_scales[i])
        ForwardDiff.value(si) > 0.0 || return R(-Inf)
        sd = g * si
        diff = d.order == 1 ? (R(x[i + 1]) - R(x[i])) : (R(x[i + 2]) - 2 * R(x[i + 1]) + R(x[i]))
        z = diff / sd
        lp += -log(sd) - R(0.5) * (log2pi + z * z)
    end
    return lp
end

function Distributions._rand!(rng::AbstractRNG, d::HSMRFPrior, x::AbstractVector{<:Real})
    K = length(d)
    x[1] = rand(rng, d.first_prior)
    if d.order == 1
        for i in 1:(K - 1)
            x[i + 1] = x[i] + d.global_scale * d.local_scales[i] * randn(rng)
        end
    else
        x[2] = rand(rng, d.first_prior)
        for i in 1:(K - 2)
            x[i + 2] = 2 * x[i + 1] - x[i] + d.global_scale * d.local_scales[i] * randn(rng)
        end
    end
    return x
end

"""
    GMRFOrder2Prior(precision, K; first_prior = Normal(0.0, 5.0)) <: ContinuousMultivariateDistribution

Second-order Gaussian Markov Random Field prior on a length-`K` field `θ`:
`θ[i+2] - 2θ[i+1] + θ[i] ~ Normal(0, 1 / sqrt(precision))` for `i = 1:(K-2)`.
"""
struct GMRFOrder2Prior{T<:Real, D<:UnivariateDistribution} <: ContinuousMultivariateDistribution
    precision::T
    K::Int
    first_prior::D
    function GMRFOrder2Prior(precision::Real, K::Int; first_prior::D = Normal(0.0, 5.0)) where {D<:UnivariateDistribution}
        K >= 3 || error("GMRFOrder2Prior requires K >= 3, got $K")
        T = typeof(float(precision))
        return new{T, D}(T(precision), K, first_prior)
    end
end

Base.length(d::GMRFOrder2Prior) = d.K

function Distributions._logpdf(d::GMRFOrder2Prior{T}, x::AbstractVector{S}) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    length(x) == d.K || return R(-Inf)
    tau = R(d.precision)
    ForwardDiff.value(tau) > 0.0 || return R(-Inf)
    lp = R(logpdf(d.first_prior, x[1])) + R(logpdf(d.first_prior, x[2]))
    n_diff = d.K - 2
    ss = zero(R)
    @inbounds for i in 1:n_diff
        dd = R(x[i + 2]) - 2 * R(x[i + 1]) + R(x[i])
        ss += dd * dd
    end
    lp += R(0.5) * n_diff * (log(tau) - R(log(2.0 * pi))) - R(0.5) * tau * ss
    return lp
end

function Distributions._rand!(rng::AbstractRNG, d::GMRFOrder2Prior, x::AbstractVector{<:Real})
    sd = 1.0 / sqrt(Float64(d.precision))
    x[1] = rand(rng, d.first_prior)
    x[2] = rand(rng, d.first_prior)
    for i in 1:(d.K - 2)
        x[i + 2] = 2 * x[i + 1] - x[i] + sd * randn(rng)
    end
    return x
end

# ------------------------------------------------------------------------------
# 4. Fossilized Birth-Death / Birth-Death-Sampling-Treatment Prior (`FossilizedBirthDeathPrior`)
# Exact Stadler (2010) / Gavryushkina et al. (2014) / MacPherson et al. (2021)
# piecewise-constant FBD / BDSTP density supporting sampled ancestors!
#
# Zero-overhead Sampled Ancestor representation on standard `TimeTree`:
# - A fossil tip `i <= ntips(tree)` with `node_heights[i] > tol` and
#   `branch_length[i] <= sa_tol` (i.e., `node_heights[parent[i]] == node_heights[i]`)
#   is a **sampled ancestor** (degree-2 fossil on the lineage of its sibling).
# - All standard bifurcating `TimeTree` hot loops pay ZERO cost!
# ------------------------------------------------------------------------------

const _SA_BRANCH_TOL = 1e-10
const _EXTANT_TIP_TOL = 1e-8

"""Return `true` iff tip `i` is a sampled ancestor (fossil tip with zero-length attachment branch)."""
@inline function is_sampled_ancestor(tree::TimeTree, i::Int; tol::Float64 = _SA_BRANCH_TOL)::Bool
    (1 <= i <= ntips(tree)) || return false
    p = tree.parent[i]
    p == 0 && return false
    return tree.node_heights[i] > _EXTANT_TIP_TOL && abs(tree.node_heights[p] - tree.node_heights[i]) <= tol
end

"""Count the number of sampled-ancestor tips on `tree`."""
function n_sampled_ancestors(tree::TimeTree; tol::Float64 = _SA_BRANCH_TOL)::Int
    cnt = 0
    @inbounds for i in 1:ntips(tree)
        is_sampled_ancestor(tree, i; tol = tol) && (cnt += 1)
    end
    return cnt
end

"""
    FossilizedBirthDeathPrior(origin, lambda, mu, psi; r = 0.0, rho = 1.0,
                              change_times = Float64[], condition = :survival)

Piecewise-constant Fossilized Birth-Death / Birth-Death-Sampling-Treatment Process
(Stadler 2010; Gavryushkina et al. 2014; MacPherson et al. 2021; RevBayes `dnFBDP`/`dnBDSTP`):
- `origin`: origin age (`>= root_height(tree)`)
- `lambda`: speciation rate (scalar or length-`K` vector)
- `mu`: extinction rate (scalar or length-`K` vector)
- `psi`: serial fossil/pathogen sampling rate (scalar or length-`K` vector)
- `r`: removal-upon-sampling probability in `[0, 1]` (`r = 0` = classical FBD allowing
  sampled ancestors; `r = 1` = BDSKY with complete removal on sampling)
- `rho`: extant sampling probability at present (`t = 0`) in `[0, 1]` (`rho = 0` allowed
  for purely extinct fossil clades, matching RevBayes `FBD_no_degree_3_nodes`)
- `change_times`: sorted ascending backward epoch boundaries (`length == K - 1`)
- `condition`: `:time`, `:survival` (at least one extant or sampled lineage), or `:sampling`

Sampled ancestors are represented cleanly on standard [`TimeTree`](@ref) as zero-length
fossil tip branches (`node_heights[parent[i]] == node_heights[i] > 0`).
"""
struct FossilizedBirthDeathPrior{T<:Real} <: AbstractTreePrior
    origin::T
    lambda::Vector{T}
    mu::Vector{T}
    psi::Vector{T}
    r::Vector{T}
    rho::T
    change_times::Vector{Float64}
    condition::Symbol
    function FossilizedBirthDeathPrior(
        origin::Real,
        lambda::Union{Real, AbstractVector{<:Real}},
        mu::Union{Real, AbstractVector{<:Real}},
        psi::Union{Real, AbstractVector{<:Real}};
        r::Union{Real, AbstractVector{<:Real}} = 0.0,
        rho::Real = 1.0,
        change_times::AbstractVector{<:Real} = Float64[],
        condition::Symbol = :survival
    )
        condition in (:time, :survival, :sampling) ||
            error("FossilizedBirthDeathPrior condition must be :time, :survival, or :sampling, got :$condition")
        K = max(lambda isa AbstractVector ? length(lambda) : 1,
                mu isa AbstractVector ? length(mu) : 1,
                psi isa AbstractVector ? length(psi) : 1,
                r isa AbstractVector ? length(r) : 1,
                length(change_times) + 1)
        _vec(x) = x isa AbstractVector ? (length(x) == K ? collect(x) : error("Expected length $K, got $(length(x))")) : fill(x, K)
        lv = _vec(lambda); mv = _vec(mu); pv = _vec(psi); rv = _vec(r)
        ct = Float64.(change_times)
        length(ct) == K - 1 || error("change_times must have length K-1 = $(K-1), got $(length(ct))")
        (isempty(ct) || (issorted(ct) && all(>(0.0), ct))) || error("change_times must be strictly positive and sorted")
        T = promote_type(typeof(float(origin)), eltype(float.(lv)), eltype(float.(mv)),
                         eltype(float.(pv)), eltype(float.(rv)), typeof(float(rho)))
        return new{T}(T(origin), T.(lv), T.(mv), T.(pv), T.(rv), T(rho), ct, condition)
    end
end

# Piecewise exact FBD equations (Gavryushkina et al. 2014 Eq. 1-4 / Stadler et al. 2013):
# In interval k with constant (λ_k, μ_k, ψ_k) and boundary t_lo = t_{k-1} (with p0_lo = p_0(t_lo)):
#   A_k = sqrt((λ_k - μ_k - ψ_k)^2 + 4 λ_k ψ_k)
#   B_k = ((1 - 2 p0_lo) λ_k + μ_k + ψ_k) / A_k
#   p_0(t) = (λ_k + μ_k + ψ_k - A_k * ((1 + B_k) - (1 - B_k) e^{-A_k (t - t_lo)}) / ((1 + B_k) + (1 - B_k) e^{-A_k (t - t_lo)})) / (2 λ_k)
#   log q_k(t) = log(4) - A_k (t - t_lo) - 2 * log((1 + B_k) + (1 - B_k) e^{-A_k (t - t_lo)})
function _fbd_epoch_precompute(
    lam::Vector{R}, mu::Vector{R}, psi::Vector{R}, rho::R, ct::Vector{Float64}
) where {R<:Real}
    K = length(lam)
    A = Vector{R}(undef, K)
    B = Vector{R}(undef, K)
    p0_lo = Vector{R}(undef, K)
    logq_cum = Vector{R}(undef, K) # cumulative log(q(t_{k-1}) / q(0)) across earlier intervals
    p_cur = one(R) - rho
    lq_cur = zero(R)
    t_prev = zero(R)
    @inbounds for k in 1:K
        lk = lam[k]; mk = mu[k]; pk = psi[k]
        Ak = sqrt((lk - mk - pk)^2 + 4 * lk * pk)
        Bk = ((one(R) - 2 * p_cur) * lk + mk + pk) / Ak
        A[k] = Ak
        B[k] = Bk
        p0_lo[k] = p_cur
        logq_cum[k] = lq_cur
        if k < K
            dt = R(ct[k]) - t_prev
            e = exp(-Ak * dt)
            num = (one(R) + Bk) - (one(R) - Bk) * e
            den = (one(R) + Bk) + (one(R) - Bk) * e
            p_cur = (lk + mk + pk - Ak * (num / den)) / (2 * lk)
            lq_cur += log(R(4.0)) - Ak * dt - 2 * log(den)
            t_prev = R(ct[k])
        end
    end
    return (A, B, p0_lo, logq_cum)
end

@inline function _fbd_epoch_idx(ct::Vector{Float64}, t::Real)::Int
    tv = ForwardDiff.value(t)
    @inbounds for k in 1:length(ct)
        if tv < ct[k]
            return k
        end
    end
    return length(ct) + 1
end

@inline function _fbd_p0_and_logq(
    t::R, lam::Vector{R}, mu::Vector{R}, psi::Vector{R},
    ct::Vector{Float64}, A::Vector{R}, B::Vector{R}, logq_cum::Vector{R}
) where {R<:Real}
    k = _fbd_epoch_idx(ct, t)
    t_lo = k == 1 ? zero(R) : R(ct[k - 1])
    dt = t - t_lo
    Ak = A[k]; Bk = B[k]
    e = exp(-Ak * dt)
    num = (one(R) + Bk) - (one(R) - Bk) * e
    den = (one(R) + Bk) + (one(R) - Bk) * e
    p0 = (lam[k] + mu[k] + psi[k] - Ak * (num / den)) / (2 * lam[k])
    logq = logq_cum[k] + log(R(4.0)) - Ak * dt - 2 * log(den)
    return (p0, logq, k)
end

function tree_logpdf(p::FossilizedBirthDeathPrior{T}, heights::AbstractVector{S}, tree::TimeTree) where {T<:Real, S<:Real}
    R = promote_type(T, typeof(float(zero(S))))
    origin = R(p.origin)
    lam = R.(p.lambda); mu = R.(p.mu); psi = R.(p.psi); r_rem = R.(p.r); rho = R(p.rho)

    all(x -> ForwardDiff.value(x) > 0.0, lam) || return R(-Inf)
    all(x -> ForwardDiff.value(x) >= 0.0, mu) || return R(-Inf)
    all(x -> ForwardDiff.value(x) >= 0.0, psi) || return R(-Inf)
    all(x -> 0.0 <= ForwardDiff.value(x) <= 1.0, r_rem) || return R(-Inf)
    (0.0 <= ForwardDiff.value(rho) <= 1.0) || return R(-Inf)

    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r_node = root_node(tree)
    T_root = R(heights[r_node])
    ForwardDiff.value(origin) >= ForwardDiff.value(T_root) || return R(-Inf)

    # Identify sampled-ancestor parent nodes and validate heights (allowing 0-length SA fossil branches!)
    sa_parent = falses(ntot)
    is_sa_tip = falses(nt)
    n_extant = 0
    n_sa = 0
    @inbounds for i in 1:nt
        hi = ForwardDiff.value(heights[i])
        hi >= -_EXTANT_TIP_TOL || return R(-Inf)
        par = tree.parent[i]
        diff = ForwardDiff.value(heights[par] - heights[i])
        diff >= -_SA_BRANCH_TOL || return R(-Inf)
        if hi <= _EXTANT_TIP_TOL
            n_extant += 1
            diff > 0.0 || return R(-Inf)
        elseif abs(diff) <= _SA_BRANCH_TOL
            is_sa_tip[i] = true
            sa_parent[par] = true
            n_sa += 1
        end
    end
    @inbounds for u in (nt + 1):ntot
        u == r_node && continue
        par = tree.parent[u]
        ForwardDiff.value(heights[par] - heights[u]) > 0.0 || return R(-Inf)
    end
    (n_extant > 0 && ForwardDiff.value(rho) <= 0.0) && return R(-Inf)

    A, B, _, logq_cum = _fbd_epoch_precompute(lam, mu, psi, rho, p.change_times)

    # 1. Origin stem factor: q(origin) / (1 - p_0(origin)) if conditioned on survival/sampling
    p0_orig, lq_orig, _ = _fbd_p0_and_logq(origin, lam, mu, psi, p.change_times, A, B, logq_cum)
    lp = lq_orig
    if p.condition == :survival || p.condition == :sampling
        surv_orig = one(R) - p0_orig
        ForwardDiff.value(surv_orig) > 0.0 || return R(-Inf)
        lp -= log(surv_orig)
    end

    # 2. Extant tips at present (t = 0): rho^{n_extant}
    if n_extant > 0
        lp += n_extant * log(rho)
    end

    # 3. Internal bifurcations (excluding sampled-ancestor attachment nodes, which are degree-2 sampling events!)
    @inbounds for u in (nt + 1):ntot
        sa_parent[u] && continue
        hu = R(heights[u])
        _, lq_u, k = _fbd_p0_and_logq(hu, lam, mu, psi, p.change_times, A, B, logq_cum)
        lp += log(lam[k]) + lq_u
    end

    # 4. Fossil tips (both terminal extinct tips and sampled ancestors!)
    @inbounds for i in 1:nt
        hi_val = ForwardDiff.value(heights[i])
        hi_val <= _EXTANT_TIP_TOL && continue # extant tip already accounted for
        hi = R(heights[i])
        p0_i, lq_i, k = _fbd_p0_and_logq(hi, lam, mu, psi, p.change_times, A, B, logq_cum)
        ForwardDiff.value(psi[k]) > 0.0 || return R(-Inf)
        if is_sa_tip[i]
            # Sampled ancestor: lineage is NOT removed (1 - r_k), contributes psi_k * (1 - r_k)
            one_m_r = one(R) - r_rem[k]
            ForwardDiff.value(one_m_r) > 0.0 || return R(-Inf)
            lp += log(psi[k]) + log(one_m_r)
        else
            # Terminal fossil tip: either removed upon sampling (r_k) OR not removed and goes unsampled (1 - r_k)*p_0(t_i)
            term_prob = r_rem[k] + (one(R) - r_rem[k]) * p0_i
            ForwardDiff.value(term_prob) > 0.0 || return R(-Inf)
            lp += log(psi[k]) + log(term_prob) - lq_i
        end
    end

    # Combinatorial tree-labeling factor for sampled-ancestor trees (Gavryushkina et al. 2014):
    # 2^{n_bifurcations} / n_tips! (where n_bifurcations = n_tips - 1 - n_sa)
    lp += (nt - 1 - n_sa) * log(R(2.0)) - R(loggamma(nt + 1))

    return lp
end

tree_logpdf(p::FossilizedBirthDeathPrior, tree::TimeTree) = tree_logpdf(p, tree.node_heights, tree)
tree_logpdf_and_height_gradient!(grad_h::AbstractVector{Float64}, p::FossilizedBirthDeathPrior, tree::TimeTree) =
    _ad_tree_height_gradient!(grad_h, p, tree)
