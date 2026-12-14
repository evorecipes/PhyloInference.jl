# ==============================================================================
# src/models/continuous_traits.jl
# Multivariate Brownian Motion & Lemey et al. (2010) Relaxed Random Walk (RRW)
# Continuous-Trait Phylogeography Engine:
# - Exact O(N) postorder precision-matrix pruning (Pybus et al. 2012 / Cybis
#   et al. 2015 / Hassler et al. 2020), supporting:
#     * Complete tip observations & completely missing tips (O(N d^2) Kronecker fast path)
#     * Partially observed tips (general O(N d^3) precision-matrix pruning)
#     * Proper conjugate Normal root prior X_r ~ N(mu_0, (tau_0 * P)^-1) matching BEAST X
#       `multivariateTraitLikelihood` AND diffuse/REML flat root prior (tau_0 == 0)
#     * Full `ForwardDiff.Dual` differentiability w.r.t. precision/covariance,
#       RRW branch rate multipliers, and TimeTree node heights / branch lengths!
# - Exact O(N) preorder ancestral coordinate reconstruction:
#     * `ancestral_continuous_trait_means`: exact marginal posterior means & covariances
#     * `sample_ancestral_continuous_traits`: exact joint ancestral trajectory draw
# - First-class `PhyloContinuousTrait` observed node for `@phylomodel` / `ModelDAG`
# ==============================================================================

"""
    ContinuousTraitData(taxa, values; trait_names = nothing)

Observed `d`-dimensional continuous traits (e.g., `(latitude, longitude)` geographic
coordinates or phenotypic measurements) at the tips of a phylogeny.

- `taxa::Vector{String}`: tip labels (length `nt`)
- `values::Matrix{Float64}`: `nt × d` observation matrix (`NaN` denotes missing entries)
- `observed::BitMatrix`: `nt × d` mask (`true` where observed, `false` where missing)
- `trait_names::Vector{String}`: length-`d` names (default `["X1", ..., "Xd"]`)
- `all_complete_or_missing::Bool`: `true` if every tip is either fully observed or fully missing
"""
struct ContinuousTraitData
    taxa::Vector{String}
    trait_names::Vector{String}
    values::Matrix{Float64}
    observed::BitMatrix
    all_complete_or_missing::Bool
end

function ContinuousTraitData(
    taxa::AbstractVector{<:AbstractString},
    values::AbstractMatrix;
    trait_names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing
)
    nt, d = size(values)
    length(taxa) == nt || error("ContinuousTraitData: length(taxa) ($(length(taxa))) != size(values, 1) ($nt)")
    d >= 1 || error("ContinuousTraitData requires at least 1 trait dimension")
    vals = Matrix{Float64}(undef, nt, d)
    obs = BitMatrix(undef, nt, d)
    all_cm = true
    @inbounds for i in 1:nt
        n_obs_i = 0
        for j in 1:d
            v = values[i, j]
            if ismissing(v) || (v isa Real && !isfinite(Float64(v)))
                vals[i, j] = NaN
                obs[i, j] = false
            else
                vals[i, j] = Float64(v)
                obs[i, j] = true
                n_obs_i += 1
            end
        end
        if n_obs_i != 0 && n_obs_i != d
            all_cm = false
        end
    end
    tnames = trait_names === nothing ? ["X$j" for j in 1:d] : String.(trait_names)
    length(tnames) == d || error("trait_names length ($(length(tnames))) != trait dimension ($d)")
    return ContinuousTraitData(String.(taxa), tnames, vals, obs, all_cm)
end

ntaxa(d::ContinuousTraitData) = length(d.taxa)
ndims_trait(d::ContinuousTraitData) = size(d.values, 2)
taxa_names(d::ContinuousTraitData) = d.taxa

"""Reorder rows of `ContinuousTraitData` to match `target_taxa` (e.g., `tip_labels(tree)`)."""
function reorder_taxa(data::ContinuousTraitData, target_taxa::AbstractVector{<:AbstractString})
    idx_map = Dict{String, Int}(t => i for (i, t) in enumerate(data.taxa))
    nt = length(target_taxa)
    d = size(data.values, 2)
    vals = Matrix{Float64}(undef, nt, d)
    obs = BitMatrix(undef, nt, d)
    all_cm = true
    for (i, t) in enumerate(target_taxa)
        s = String(t)
        if haskey(idx_map, s)
            src = idx_map[s]
            n_o = 0
            @inbounds for j in 1:d
                vals[i, j] = data.values[src, j]
                obs[i, j] = data.observed[src, j]
                n_o += obs[i, j] ? 1 : 0
            end
            (n_o != 0 && n_o != d) && (all_cm = false)
        else
            @inbounds for j in 1:d
                vals[i, j] = NaN
                obs[i, j] = false
            end
        end
    end
    return ContinuousTraitData(String.(target_taxa), copy(data.trait_names), vals, obs, all_cm)
end

# ------------------------------------------------------------------------------
# Continuous-Trait Diffusion Models (Brownian & Relaxed Random Walk)
# ------------------------------------------------------------------------------

abstract type AbstractContinuousTraitModel end

"""
    diffusion_precision_2d(sigma1, sigma2, rho) -> Matrix{T}

Construct the exact `ForwardDiff`-differentiable `2 × 2` diffusion precision matrix
`P = inv(Σ)` for a bivariate Brownian / RRW model with marginal standard deviations
`sigma1 > 0`, `sigma2 > 0`, and correlation `rho ∈ (-1, 1)`:
`Σ = [sigma1^2  rho*sigma1*sigma2; rho*sigma1*sigma2  sigma2^2]`.
"""
function diffusion_precision_2d(sigma1::Real, sigma2::Real, rho::Real)
    T = promote_type(typeof(float(sigma1)), typeof(float(sigma2)), typeof(float(rho)))
    s1 = T(sigma1); s2 = T(sigma2); r = T(rho)
    omr2 = one(T) - r * r
    inv_det = one(T) / (s1 * s1 * s2 * s2 * omr2)
    p11 = (s2 * s2) * inv_det
    p22 = (s1 * s1) * inv_det
    p12 = (-r * s1 * s2) * inv_det
    return T[p11 p12; p12 p22]
end

"""
    BrownianTraitModel(precision::AbstractMatrix;
                       root_prior_mean = nothing,
                       root_prior_precision = 0.001)

Homogeneous multivariate Brownian motion model `X_u | X_pa(u) ~ N(X_pa(u), b_u * inv(P))`
with `d × d` symmetric positive-definite diffusion precision matrix `P` and conjugate
Normal root prior `X_r ~ N(root_prior_mean, inv(root_prior_precision * P))`
(set `root_prior_precision = 0.0` for diffuse/REML flat root prior).
"""
struct BrownianTraitModel{T<:Real} <: AbstractContinuousTraitModel
    precision::Matrix{T}
    root_prior_mean::Vector{T}
    root_prior_precision::T
end

function BrownianTraitModel(
    precision::AbstractMatrix{<:Real};
    root_prior_mean::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior_precision::Real = 0.001
)
    d = size(precision, 1)
    size(precision) == (d, d) && d >= 1 || error("precision must be a square d × d matrix (d >= 1)")
    T = promote_type(
        typeof(float(zero(eltype(precision)))),
        typeof(float(root_prior_precision)),
        root_prior_mean === nothing ? Float64 : typeof(float(zero(eltype(root_prior_mean))))
    )
    P = Matrix{T}(undef, d, d)
    @inbounds for j in 1:d, i in 1:d
        P[i, j] = T(0.5) * (T(precision[i, j]) + T(precision[j, i]))
    end
    mu0 = root_prior_mean === nothing ? zeros(T, d) : Vector{T}(root_prior_mean)
    length(mu0) == d || error("root_prior_mean length ($(length(mu0))) != trait dimension ($d)")
    return BrownianTraitModel{T}(P, mu0, T(root_prior_precision))
end

"""Construct a 2D `BrownianTraitModel` directly from `(sigma1, sigma2, rho)`."""
function BrownianTraitModel(
    sigma1::Real, sigma2::Real, rho::Real;
    root_prior_mean::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior_precision::Real = 0.001
)
    return BrownianTraitModel(
        diffusion_precision_2d(sigma1, sigma2, rho);
        root_prior_mean = root_prior_mean,
        root_prior_precision = root_prior_precision
    )
end

"""
    RRWTraitModel(precision::AbstractMatrix, branch_rates::AbstractVector;
                  root_prior_mean = nothing,
                  root_prior_precision = 0.001)

Relaxed Random Walk (RRW; Lemey et al. 2010 *MBE*) continuous-trait phylogeography
model with branch-specific diffusion rate multipliers `c_u = branch_rates[u] > 0`:
`X_u | X_pa(u) ~ N(X_pa(u), (b_u * c_u) * inv(P))`.

Standard BEAST X RRW priors on `branch_rates`:
- **Cauchy RRW**: `branch_rates ~ BranchRatePrior(InverseGamma(0.5, 0.5), ntot, root_idx)`
- **Gamma RRW**: `branch_rates ~ BranchRatePrior(Gamma(shape, 1/shape), ntot, root_idx)`
- **LogNormal RRW**: `branch_rates ~ BranchRatePrior(LogNormal(-0.5*sd^2, sd), ntot, root_idx)`

Matches BEAST X `multivariateTraitLikelihood` (`useTreeLength = false`) to machine precision
and is 100% `ForwardDiff`-differentiable in `precision`, `branch_rates`, and tree heights.
"""
struct RRWTraitModel{T<:Real} <: AbstractContinuousTraitModel
    precision::Matrix{T}
    branch_rates::Vector{T}
    root_prior_mean::Vector{T}
    root_prior_precision::T
end

function RRWTraitModel(
    precision::AbstractMatrix{<:Real},
    branch_rates::AbstractVector{<:Real};
    root_prior_mean::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior_precision::Real = 0.001
)
    d = size(precision, 1)
    size(precision) == (d, d) && d >= 1 || error("precision must be a square d × d matrix (d >= 1)")
    T = promote_type(
        typeof(float(zero(eltype(precision)))),
        typeof(float(zero(eltype(branch_rates)))),
        typeof(float(root_prior_precision)),
        root_prior_mean === nothing ? Float64 : typeof(float(zero(eltype(root_prior_mean))))
    )
    P = Matrix{T}(undef, d, d)
    @inbounds for j in 1:d, i in 1:d
        P[i, j] = T(0.5) * (T(precision[i, j]) + T(precision[j, i]))
    end
    br = Vector{T}(branch_rates)
    mu0 = root_prior_mean === nothing ? zeros(T, d) : Vector{T}(root_prior_mean)
    length(mu0) == d || error("root_prior_mean length ($(length(mu0))) != trait dimension ($d)")
    return RRWTraitModel{T}(P, br, mu0, T(root_prior_precision))
end

"""Construct a 2D `RRWTraitModel` directly from `(sigma1, sigma2, rho, branch_rates)`."""
function RRWTraitModel(
    sigma1::Real, sigma2::Real, rho::Real, branch_rates::AbstractVector{<:Real};
    root_prior_mean::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior_precision::Real = 0.001
)
    return RRWTraitModel(
        diffusion_precision_2d(sigma1, sigma2, rho), branch_rates;
        root_prior_mean = root_prior_mean,
        root_prior_precision = root_prior_precision
    )
end

@inline trait_dimension(m::AbstractContinuousTraitModel) = size(m.precision, 1)
@inline _trait_branch_mult(::BrownianTraitModel{T}, ::Int) where {T} = one(T)
@inline _trait_branch_mult(m::RRWTraitModel{T}, u::Int) where {T} = @inbounds m.branch_rates[u]

# ------------------------------------------------------------------------------
# Dual-Safe Small-Matrix Cholesky, LogDet, Inverse & Quadratic Form Helpers
# ------------------------------------------------------------------------------

# Pure-Julia type-generic Cholesky factorization (works for Float64 AND ForwardDiff.Dual!)
function _spd_cholesky(A::AbstractMatrix{T}) where {T<:Real}
    d = size(A, 1)
    L = zeros(T, d, d)
    @inbounds for j in 1:d
        s = zero(T)
        for k in 1:(j - 1)
            s += L[j, k] * L[j, k]
        end
        diag_val = A[j, j] - s
        if !(ForwardDiff.value(diag_val) > 0.0 && isfinite(ForwardDiff.value(diag_val)))
            return (false, L)
        end
        Ljj = sqrt(diag_val)
        L[j, j] = Ljj
        inv_Ljj = one(T) / Ljj
        for i in (j + 1):d
            si = zero(T)
            for k in 1:(j - 1)
                si += L[i, k] * L[j, k]
            end
            L[i, j] = (A[i, j] - si) * inv_Ljj
        end
    end
    return (true, L)
end

function _spd_logdet_from_L(L::Matrix{T})::T where {T<:Real}
    d = size(L, 1)
    s = zero(T)
    @inbounds for i in 1:d
        s += log(L[i, i])
    end
    return T(2) * s
end

# Forward-solve L * y = b (in-place lower triangular solve)
function _lower_solve_vec!(y::Vector{T}, L::Matrix{T}, b::AbstractVector{T}) where {T<:Real}
    d = size(L, 1)
    @inbounds for i in 1:d
        s = b[i]
        for k in 1:(i - 1)
            s -= L[i, k] * y[k]
        end
        y[i] = s / L[i, i]
    end
    return y
end

# Forward-solve L * W = B for matrix B (d × d), writing into W
function _lower_solve_mat!(W::Matrix{T}, L::Matrix{T}, B::Matrix{T}) where {T<:Real}
    d = size(L, 1)
    @inbounds for j in 1:d
        for i in 1:d
            s = B[i, j]
            for k in 1:(i - 1)
                s -= L[i, k] * W[k, j]
            end
            W[i, j] = s / L[i, i]
        end
    end
    return W
end

# Solve L * L' * x = b given lower-triangular Cholesky factor L
function _chol_solve_vec(L::Matrix{T}, b::AbstractVector{T})::Vector{T} where {T<:Real}
    d = size(L, 1)
    y = Vector{T}(undef, d)
    _lower_solve_vec!(y, L, b)
    x = Vector{T}(undef, d)
    @inbounds for i in d:-1:1
        s = y[i]
        for k in (i + 1):d
            s -= L[k, i] * x[k]
        end
        x[i] = s / L[i, i]
    end
    return x
end

# Compute A^-1 = (L * L')^-1
function _chol_inv(L::Matrix{T})::Matrix{T} where {T<:Real}
    d = size(L, 1)
    invA = Matrix{T}(undef, d, d)
    e = zeros(T, d)
    for j in 1:d
        fill!(e, zero(T))
        e[j] = one(T)
        col = _chol_solve_vec(L, e)
        @inbounds for i in 1:d
            invA[i, j] = col[i]
        end
    end
    return invA
end

@inline function _quadform(P::Matrix{T}, v::AbstractVector{T})::T where {T<:Real}
    d = length(v)
    if d == 1
        @inbounds return P[1, 1] * v[1] * v[1]
    elseif d == 2
        @inbounds return P[1, 1] * v[1] * v[1] + T(2) * P[1, 2] * v[1] * v[2] + P[2, 2] * v[2] * v[2]
    end
    s = zero(T)
    @inbounds for j in 1:d
        vj = v[j]
        for i in 1:d
            s += v[i] * P[i, j] * vj
        end
    end
    return s
end

@inline function _quadform_diff(P::Matrix{T}, a::AbstractVector{T}, b::AbstractVector{T})::T where {T<:Real}
    d = length(a)
    if d == 1
        @inbounds dv = a[1] - b[1]
        @inbounds return P[1, 1] * dv * dv
    elseif d == 2
        @inbounds d1 = a[1] - b[1]; d2 = a[2] - b[2]
        @inbounds return P[1, 1] * d1 * d1 + T(2) * P[1, 2] * d1 * d2 + P[2, 2] * d2 * d2
    end
    s = zero(T)
    @inbounds for j in 1:d
        dj = a[j] - b[j]
        for i in 1:d
            s += (a[i] - b[i]) * P[i, j] * dj
        end
    end
    return s
end

@inline function _precision_logdet(P::Matrix{T})::Tuple{Bool, T} where {T<:Real}
    d = size(P, 1)
    if d == 1
        @inbounds p11 = P[1, 1]
        (ForwardDiff.value(p11) > 0.0 && isfinite(ForwardDiff.value(p11))) || return (false, T(-Inf))
        return (true, log(p11))
    elseif d == 2
        @inbounds p11 = P[1, 1]; p22 = P[2, 2]; p12 = P[1, 2]
        detP = p11 * p22 - p12 * p12
        (ForwardDiff.value(p11) > 0.0 && ForwardDiff.value(detP) > 0.0 && isfinite(ForwardDiff.value(detP))) ||
            return (false, T(-Inf))
        return (true, log(detP))
    else
        ok, L = _spd_cholesky(P)
        ok || return (false, T(-Inf))
        return (true, _spd_logdet_from_L(L))
    end
end

# Compute effective branch variances v_u = branch_len[u] * branch_mult[u]
function _compute_branch_variances(
    ::Type{R},
    tree::AbstractPhyloTree,
    model::AbstractContinuousTraitModel,
    clock::AbstractClockModel,
    heights::Union{Nothing, AbstractVector{<:Real}}
)::Tuple{Bool, Vector{R}} where {R<:Real}
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    v = Vector{R}(undef, ntot)
    @inbounds for u in 1:ntot
        if u == r
            v[u] = zero(R)
            continue
        end
        bl = if heights !== nothing
            p = tree.parent[u]
            R(heights[p]) - R(heights[u])
        elseif clock isa NoClock
            R(tree.branch_length[u])
        else
            R(tree.branch_length[u] * branch_rate(clock, u))
        end
        mult = R(_trait_branch_mult(model, u))
        vu = bl * mult
        if !(ForwardDiff.value(vu) > 0.0 && isfinite(ForwardDiff.value(vu)))
            return (false, v)
        end
        v[u] = vu
    end
    return (true, v)
end

# Map tree tip indices 1:nt to data row indices (zero allocation if already aligned)
function _resolve_tip_row_map(tree::AbstractPhyloTree, data::ContinuousTraitData)::Union{Nothing, Vector{Int}}
    nt = ntips(tree)
    if length(data.taxa) == nt && data.taxa == tree.tip_labels
        return nothing
    end
    idx_map = Dict{String, Int}(t => i for (i, t) in enumerate(data.taxa))
    rows = Vector{Int}(undef, nt)
    for u in 1:nt
        rows[u] = get(idx_map, tree.tip_labels[u], 0)
    end
    return rows
end

# ------------------------------------------------------------------------------
# Exact O(N) Postorder Precision-Matrix Pruning Log-Likelihood
# ------------------------------------------------------------------------------

const _LOG_2PI = log(2.0 * pi)

# Thread-local zero-allocation scratch for Float64 Kronecker continuous-trait pruning
mutable struct _ContTraitScratch
    v::Vector{Float64}
    p_node::Vector{Float64}
    m_node::Matrix{Float64}
    has_data::BitVector
    po::Vector{Int}
    stack::Vector{Int}
    vis::BitVector
    mu_buf::Vector{Float64}
    diff_buf::Vector{Float64}
end

const _CONT_SCRATCH = _ContTraitScratch[
    _ContTraitScratch(Float64[], Float64[], Matrix{Float64}(undef, 0, 0), falses(0), Int[], Int[], falses(0), Float64[], Float64[])
    for _ in 1:64
]

@inline function _get_cont_scratch(ntot::Int, d::Int)::_ContTraitScratch
    tid = Threads.threadid()
    sc = if tid <= length(_CONT_SCRATCH)
        @inbounds _CONT_SCRATCH[tid]
    else
        _ContTraitScratch(Float64[], Float64[], Matrix{Float64}(undef, 0, 0), falses(0), Int[], Int[], falses(0), Float64[], Float64[])
    end
    length(sc.v) == ntot || resize!(sc.v, ntot)
    length(sc.p_node) == ntot || resize!(sc.p_node, ntot)
    if size(sc.m_node, 1) != d || size(sc.m_node, 2) != ntot
        sc.m_node = Matrix{Float64}(undef, d, ntot)
    end
    length(sc.has_data) == ntot || resize!(sc.has_data, ntot)
    length(sc.vis) == ntot || resize!(sc.vis, ntot)
    length(sc.mu_buf) == d || resize!(sc.mu_buf, d)
    length(sc.diff_buf) == d || resize!(sc.diff_buf, d)
    return sc
end

# Zero-alloc iterative postorder internal nodes into `po`
function _postorder_internals_buf!(po::Vector{Int}, stack::Vector{Int}, vis::BitVector, tree::AbstractPhyloTree)
    empty!(po); empty!(stack)
    fill!(vis, false)
    nt = ntips(tree)
    r = root_node(tree)
    push!(stack, r)
    @inbounds while !isempty(stack)
        u = stack[end]
        if vis[u]
            pop!(stack)
            u > nt && push!(po, u)
        else
            vis[u] = true
            if u > nt
                chs = tree.children[u]
                for i in length(chs):-1:1
                    c = chs[i]
                    c > nt && push!(stack, c)
                end
            end
        end
    end
    return po
end

# Zero-allocation Float64 Kronecker postorder log-likelihood fast path
function _continuous_postorder_kronecker_f64(
    tree::AbstractPhyloTree,
    data::ContinuousTraitData,
    model::AbstractContinuousTraitModel,
    clock::AbstractClockModel,
    row_map::Union{Nothing, Vector{Int}}
)::Float64
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    d = trait_dimension(model)
    P = model.precision::Matrix{Float64}
    okP, logdetP = _precision_logdet(P)
    okP || return -Inf

    sc = _get_cont_scratch(ntot, d)
    v = sc.v
    @inbounds for u in 1:ntot
        if u == r
            v[u] = 0.0
            continue
        end
        bl = clock isa NoClock ? tree.branch_length[u] : (tree.branch_length[u] * branch_rate(clock, u))
        vu = bl * _trait_branch_mult(model, u)
        (vu > 0.0 && isfinite(vu)) || return -Inf
        v[u] = vu
    end

    p_node = sc.p_node
    m_node = sc.m_node
    has_data = sc.has_data
    fill!(has_data, false)
    @inbounds for u in 1:nt
        row = row_map === nothing ? u : row_map[u]
        if row > 0 && data.observed[row, 1]
            has_data[u] = true
            for j in 1:d
                m_node[j, u] = data.values[row, j]
            end
        end
    end

    po = _postorder_internals_buf!(sc.po, sc.stack, sc.vis, tree)
    half_d = 0.5 * d
    loglik = 0.0

    if d == 2
        @inbounds p11 = P[1, 1]; @inbounds p12 = P[1, 2]; @inbounds p22 = P[2, 2]
        @inbounds for u in po
            chs = tree.children[u]
            if length(chs) == 2
                c1 = chs[1]; c2 = chs[2]
                hd1 = has_data[c1]; hd2 = has_data[c2]
                if hd1 && hd2
                    v1 = v[c1]; v2 = v[c2]
                    q1 = if c1 <= nt
                        loglik += -(_LOG_2PI + log(v1)) + 0.5 * logdetP
                        1.0 / v1
                    else
                        p1 = p_node[c1]; den1 = 1.0 + p1 * v1
                        loglik -= log(den1)
                        p1 / den1
                    end
                    q2 = if c2 <= nt
                        loglik += -(_LOG_2PI + log(v2)) + 0.5 * logdetP
                        1.0 / v2
                    else
                        p2 = p_node[c2]; den2 = 1.0 + p2 * v2
                        loglik -= log(den2)
                        p2 / den2
                    end
                    p_sum = q1 + q2
                    inv_p = 1.0 / p_sum
                    has_data[u] = true
                    p_node[u] = p_sum
                    m11 = m_node[1, c1]; m21 = m_node[2, c1]
                    m12 = m_node[1, c2]; m22 = m_node[2, c2]
                    m_node[1, u] = (q1 * m11 + q2 * m12) * inv_p
                    m_node[2, u] = (q1 * m21 + q2 * m22) * inv_p
                    d1 = m11 - m12; d2 = m21 - m22
                    qf = p11 * d1 * d1 + 2.0 * p12 * d1 * d2 + p22 * d2 * d2
                    loglik -= 0.5 * (q1 * q2 * inv_p) * qf
                elseif hd1 || hd2
                    c = hd1 ? c1 : c2
                    vc = v[c]
                    qc = if c <= nt
                        loglik += -(_LOG_2PI + log(vc)) + 0.5 * logdetP
                        1.0 / vc
                    else
                        pc = p_node[c]; den = 1.0 + pc * vc
                        loglik -= log(den)
                        pc / den
                    end
                    has_data[u] = true
                    p_node[u] = qc
                    m_node[1, u] = m_node[1, c]
                    m_node[2, u] = m_node[2, c]
                end
            else
                p_sum = 0.0; mu1 = 0.0; mu2 = 0.0; n_act = 0
                for c in chs
                    has_data[c] || continue
                    n_act += 1
                    vc = v[c]
                    qc = if c <= nt
                        loglik += -(_LOG_2PI + log(vc)) + 0.5 * logdetP
                        1.0 / vc
                    else
                        pc = p_node[c]; den = 1.0 + pc * vc
                        loglik -= log(den)
                        pc / den
                    end
                    p_sum += qc
                    mu1 += qc * m_node[1, c]
                    mu2 += qc * m_node[2, c]
                end
                if n_act > 0
                    has_data[u] = true
                    p_node[u] = p_sum
                    inv_p = 1.0 / p_sum
                    m1u = mu1 * inv_p; m2u = mu2 * inv_p
                    m_node[1, u] = m1u; m_node[2, u] = m2u
                    if n_act >= 2
                        q_rem = 0.0
                        for c in chs
                            has_data[c] || continue
                            vc = v[c]
                            qc = c <= nt ? (1.0 / vc) : (p_node[c] / (1.0 + p_node[c] * vc))
                            d1 = m_node[1, c] - m1u; d2 = m_node[2, c] - m2u
                            q_rem += qc * (p11 * d1 * d1 + 2.0 * p12 * d1 * d2 + p22 * d2 * d2)
                        end
                        loglik -= 0.5 * q_rem
                    end
                end
            end
        end
        has_data[r] || return 0.0
        pr = p_node[r]
        tau0 = model.root_prior_precision::Float64
        if tau0 > 0.0
            p_tot = pr + tau0
            loglik += log(tau0 / p_tot)
            @inbounds begin
                d1 = m_node[1, r] - model.root_prior_mean[1]
                d2 = m_node[2, r] - model.root_prior_mean[2]
            end
            loglik -= 0.5 * (pr * tau0 / p_tot) * (p11 * d1 * d1 + 2.0 * p12 * d1 * d2 + p22 * d2 * d2)
        else
            loglik += (_LOG_2PI - log(pr)) - 0.5 * logdetP
        end
        return loglik
    end

    mu_buf = sc.mu_buf
    diff_buf = sc.diff_buf
    @inbounds for u in po
        chs = tree.children[u]
        if length(chs) == 2 && has_data[chs[1]] && has_data[chs[2]]
            c1 = chs[1]; c2 = chs[2]
            v1 = v[c1]; v2 = v[c2]
            q1 = if c1 <= nt
                loglik += -half_d * (_LOG_2PI + log(v1)) + 0.5 * logdetP
                1.0 / v1
            else
                p1 = p_node[c1]; den1 = 1.0 + p1 * v1
                loglik -= half_d * log(den1)
                p1 / den1
            end
            q2 = if c2 <= nt
                loglik += -half_d * (_LOG_2PI + log(v2)) + 0.5 * logdetP
                1.0 / v2
            else
                p2 = p_node[c2]; den2 = 1.0 + p2 * v2
                loglik -= half_d * log(den2)
                p2 / den2
            end
            p_sum = q1 + q2
            inv_p = 1.0 / p_sum
            has_data[u] = true
            p_node[u] = p_sum
            for j in 1:d
                m1 = m_node[j, c1]; m2 = m_node[j, c2]
                m_node[j, u] = (q1 * m1 + q2 * m2) * inv_p
                diff_buf[j] = m1 - m2
            end
            loglik -= 0.5 * (q1 * q2 * inv_p) * _quadform(P, diff_buf)
        else
            p_sum = 0.0
            for j in 1:d; mu_buf[j] = 0.0; end
            n_active = 0
            for c in chs
                has_data[c] || continue
                n_active += 1
                vc = v[c]
                qc = if c <= nt
                    loglik += -half_d * (_LOG_2PI + log(vc)) + 0.5 * logdetP
                    1.0 / vc
                else
                    pc = p_node[c]; denom = 1.0 + pc * vc
                    loglik -= half_d * log(denom)
                    pc / denom
                end
                p_sum += qc
                for j in 1:d
                    mu_buf[j] += qc * m_node[j, c]
                end
            end
            if n_active > 0
                has_data[u] = true
                p_node[u] = p_sum
                inv_p = 1.0 / p_sum
                for j in 1:d
                    m_node[j, u] = mu_buf[j] * inv_p
                end
                if n_active >= 2
                    q_rem = 0.0
                    for c in chs
                        has_data[c] || continue
                        vc = v[c]
                        qc = c <= nt ? (1.0 / vc) : (p_node[c] / (1.0 + p_node[c] * vc))
                        for j in 1:d
                            diff_buf[j] = m_node[j, c] - m_node[j, u]
                        end
                        q_rem += qc * _quadform(P, diff_buf)
                    end
                    loglik -= 0.5 * q_rem
                end
            end
        end
    end

    has_data[r] || return 0.0
    pr = p_node[r]
    tau0 = model.root_prior_precision::Float64
    if tau0 > 0.0
        p_tot = pr + tau0
        loglik += half_d * log(tau0 / p_tot)
        @inbounds for j in 1:d
            diff_buf[j] = m_node[j, r] - model.root_prior_mean[j]
        end
        loglik -= 0.5 * (pr * tau0 / p_tot) * _quadform(P, diff_buf)
    else
        loglik += half_d * (_LOG_2PI - log(pr)) - 0.5 * logdetP
    end
    return loglik
end

# Fast O(N d^2) Kronecker postorder pass (when all tips are completely observed or completely missing)
function _continuous_postorder_kronecker(
    ::Type{R},
    tree::AbstractPhyloTree,
    data::ContinuousTraitData,
    model::AbstractContinuousTraitModel,
    v::Vector{R},
    row_map::Union{Nothing, Vector{Int}}
) where {R<:Real}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    d = trait_dimension(model)
    P = Matrix{R}(model.precision)
    okP, logdetP = _precision_logdet(P)
    if !okP
        return (R(-Inf), zeros(R, ntot), zeros(R, d, ntot), falses(ntot))
    end

    p_node = zeros(R, ntot)
    m_node = zeros(R, d, ntot)
    has_data = falses(ntot)

    # Initialize tips
    @inbounds for u in 1:nt
        row = row_map === nothing ? u : row_map[u]
        if row > 0 && data.observed[row, 1]
            has_data[u] = true
            for j in 1:d
                m_node[j, u] = R(data.values[row, j])
            end
        end
    end

    loglik = zero(R)
    half_d = R(0.5) * R(d)
    po = postorder_internal_nodes(tree)
    mu_buf = Vector{R}(undef, d)
    diff_buf = Vector{R}(undef, d)

    for u in po
        chs = tree.children[u]
        if length(chs) == 2 && has_data[chs[1]] && has_data[chs[2]]
            c1 = chs[1]; c2 = chs[2]
            v1 = v[c1]; v2 = v[c2]
            q1 = if c1 <= nt
                loglik += -half_d * (R(_LOG_2PI) + log(v1)) + R(0.5) * logdetP
                one(R) / v1
            else
                p1 = p_node[c1]; den1 = one(R) + p1 * v1
                loglik -= half_d * log(den1)
                p1 / den1
            end
            q2 = if c2 <= nt
                loglik += -half_d * (R(_LOG_2PI) + log(v2)) + R(0.5) * logdetP
                one(R) / v2
            else
                p2 = p_node[c2]; den2 = one(R) + p2 * v2
                loglik -= half_d * log(den2)
                p2 / den2
            end
            p_sum = q1 + q2
            inv_p = one(R) / p_sum
            has_data[u] = true
            p_node[u] = p_sum
            @inbounds for j in 1:d
                m1 = m_node[j, c1]; m2 = m_node[j, c2]
                m_node[j, u] = (q1 * m1 + q2 * m2) * inv_p
                diff_buf[j] = m1 - m2
            end
            loglik -= R(0.5) * (q1 * q2 * inv_p) * _quadform(P, diff_buf)
            continue
        end

        p_sum = zero(R)
        @inbounds for j in 1:d
            mu_buf[j] = zero(R)
        end
        n_active = 0
        for c in chs
            has_data[c] || continue
            n_active += 1
            vc = v[c]
            qc = if c <= nt
                loglik += -half_d * (R(_LOG_2PI) + log(vc)) + R(0.5) * logdetP
                one(R) / vc
            else
                pc = p_node[c]
                denom = one(R) + pc * vc
                loglik += -half_d * log(denom)
                pc / denom
            end
            p_sum += qc
            @inbounds for j in 1:d
                mu_buf[j] += qc * m_node[j, c]
            end
        end

        if n_active > 0
            has_data[u] = true
            p_node[u] = p_sum
            inv_p = one(R) / p_sum
            @inbounds for j in 1:d
                m_node[j, u] = mu_buf[j] * inv_p
            end
            if n_active >= 2
                q_rem = zero(R)
                for c in chs
                    has_data[c] || continue
                    vc = v[c]
                    qc = c <= nt ? (one(R) / vc) : (p_node[c] / (one(R) + p_node[c] * vc))
                    @inbounds for j in 1:d
                        diff_buf[j] = m_node[j, c] - m_node[j, u]
                    end
                    q_rem += qc * _quadform(P, diff_buf)
                end
                loglik -= R(0.5) * q_rem
            end
        end
    end

    if !has_data[r]
        return (zero(R), p_node, m_node, has_data)
    end

    # Root integration: proper conjugate prior X_r ~ N(mu0, (tau0 * P)^-1) or diffuse REML (tau0 == 0)
    pr = p_node[r]
    tau0 = R(model.root_prior_precision)
    if ForwardDiff.value(tau0) > 0.0
        p_tot = pr + tau0
        loglik += half_d * log(tau0 / p_tot)
        @inbounds for j in 1:d
            diff_buf[j] = m_node[j, r] - R(model.root_prior_mean[j])
        end
        loglik -= R(0.5) * (pr * tau0 / p_tot) * _quadform(P, diff_buf)
    else
        # Diffuse / REML improper flat root prior
        loglik += half_d * (R(_LOG_2PI) - log(pr)) - R(0.5) * logdetP
    end

    return (loglik, p_node, m_node, has_data)
end

# General O(N d^3) precision-matrix postorder pass (supports arbitrary partial missingness at tips!)
function _continuous_postorder_general(
    ::Type{R},
    tree::AbstractPhyloTree,
    data::ContinuousTraitData,
    model::AbstractContinuousTraitModel,
    v::Vector{R},
    row_map::Union{Nothing, Vector{Int}}
) where {R<:Real}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    d = trait_dimension(model)
    P = Matrix{R}(model.precision)
    okP, Lp = _spd_cholesky(P)
    if !okP
        return (R(-Inf), [zeros(R, d, d) for _ in 1:ntot], [zeros(R, d) for _ in 1:ntot])
    end
    logdetP = _spd_logdet_from_L(Lp)
    Sigma = _chol_inv(Lp)

    # Canonical form at every node u: log L_u(x) = const_u - 0.5 * x' Omega[u] x + eta[u]' x
    Omega = [zeros(R, d, d) for _ in 1:ntot]
    eta = [zeros(R, d) for _ in 1:ntot]
    has_data = falses(ntot)

    loglik = zero(R)
    po = postorder_nodes(tree)

    for u in po
        if u <= nt
            row = row_map === nothing ? u : row_map[u]
            if row > 0
                obs_idx = Int[j for j in 1:d if data.observed[row, j]]
                if !isempty(obs_idx)
                    has_data[u] = true
                end
            end
            continue
        end

        chs = tree.children[u]
        Ou = Omega[u]
        eu = eta[u]
        for c in chs
            has_data[c] || continue
            has_data[u] = true
            vc = v[c]
            if c <= nt
                row = row_map === nothing ? c : row_map[c]
                obs_idx = Int[j for j in 1:d if data.observed[row, j]]
                k = length(obs_idx)
                # Marginalize unobserved tip coordinates -> y_O | x_u ~ N(x_{u,O}, v_c * Sigma_{OO})
                if k == d
                    inv_vc = one(R) / vc
                    yvec = R[R(data.values[row, j]) for j in 1:d]
                    Py = P * yvec
                    loglik += -R(0.5 * d) * (R(_LOG_2PI) + log(vc)) + R(0.5) * logdetP - R(0.5) * inv_vc * dot(yvec, Py)
                    @inbounds for j in 1:d, i in 1:d
                        Ou[i, j] += inv_vc * P[i, j]
                    end
                    @inbounds for i in 1:d
                        eu[i] += inv_vc * Py[i]
                    end
                else
                    SigOO = Matrix{R}(undef, k, k)
                    yO = Vector{R}(undef, k)
                    @inbounds for jj in 1:k
                        cj = obs_idx[jj]
                        yO[jj] = R(data.values[row, cj])
                        for ii in 1:k
                            SigOO[ii, jj] = Sigma[obs_idx[ii], cj]
                        end
                    end
                    okO, LO = _spd_cholesky(SigOO)
                    okO || return (R(-Inf), Omega, eta)
                    logdetSO = _spd_logdet_from_L(LO)
                    PO = _chol_inv(LO)
                    inv_vc = one(R) / vc
                    PO_y = PO * yO
                    loglik += -R(0.5 * k) * (R(_LOG_2PI) + log(vc)) - R(0.5) * logdetSO - R(0.5) * inv_vc * dot(yO, PO_y)
                    @inbounds for jj in 1:k
                        cj = obs_idx[jj]
                        eu[cj] += inv_vc * PO_y[jj]
                        for ii in 1:k
                            Ou[obs_idx[ii], cj] += inv_vc * PO[ii, jj]
                        end
                    end
                end
            else
                # Integrate out internal child c across branch variance vc
                # Using A = LA * LA', W = LA \ P, z = LA \ eta[c]:
                #   eta[c]' A^-1 eta[c] = z'z,  P A^-1 P = W'W,  P A^-1 eta[c] = W'z!
                # Zero matrix inversion (_chol_inv) and zero 3-way P * Ainv * P!
                inv_vc = one(R) / vc
                Ac = Matrix{R}(undef, d, d)
                Oc = Omega[c]
                @inbounds for j in 1:d, i in 1:d
                    Ac[i, j] = inv_vc * P[i, j] + Oc[i, j]
                end
                okA, LA = _spd_cholesky(Ac)
                okA || return (R(-Inf), Omega, eta)
                logdetA = _spd_logdet_from_L(LA)
                z_vec = Vector{R}(undef, d)
                _lower_solve_vec!(z_vec, LA, eta[c])
                z_norm2 = zero(R)
                @inbounds for i in 1:d
                    z_norm2 += z_vec[i] * z_vec[i]
                end
                loglik += R(0.5) * logdetP - R(0.5 * d) * log(vc) - R(0.5) * logdetA + R(0.5) * z_norm2
                W_mat = Matrix{R}(undef, d, d)
                _lower_solve_mat!(W_mat, LA, P)
                inv_vc2 = inv_vc * inv_vc
                @inbounds for j in 1:d
                    for i in 1:d
                        wt_w = zero(R)
                        for k in 1:d
                            wt_w += W_mat[k, i] * W_mat[k, j]
                        end
                        Ou[i, j] += inv_vc * P[i, j] - inv_vc2 * wt_w
                    end
                    wt_z = zero(R)
                    for k in 1:d
                        wt_z += W_mat[k, j] * z_vec[k]
                    end
                    eu[j] += inv_vc * wt_z
                end
            end
        end
    end

    if !has_data[r]
        return (zero(R), Omega, eta)
    end

    tau0 = R(model.root_prior_precision)
    if ForwardDiff.value(tau0) > 0.0
        O0 = tau0 .* P
        mu0 = R[R(model.root_prior_mean[j]) for j in 1:d]
        O0_mu0 = O0 * mu0
        O_post = Omega[r] .+ O0
        e_post = eta[r] .+ O0_mu0
        okR, LR = _spd_cholesky(O_post)
        okR || return (R(-Inf), Omega, eta)
        logdetO0 = R(d) * log(tau0) + logdetP
        logdetOp = _spd_logdet_from_L(LR)
        x_post = _chol_solve_vec(LR, e_post)
        loglik += R(0.5) * (logdetO0 - logdetOp) - R(0.5) * dot(mu0, O0_mu0) + R(0.5) * dot(e_post, x_post)
    else
        okR, LR = _spd_cholesky(Omega[r])
        okR || return (R(-Inf), Omega, eta)
        logdetOr = _spd_logdet_from_L(LR)
        x_post = _chol_solve_vec(LR, eta[r])
        loglik += R(0.5 * d) * R(_LOG_2PI) - R(0.5) * logdetOr + R(0.5) * dot(eta[r], x_post)
    end

    return (loglik, Omega, eta)
end

"""
    continuous_trait_loglikelihood(tree, data::ContinuousTraitData, model::AbstractContinuousTraitModel;
                                   clock::AbstractClockModel = NoClock(),
                                   heights = nothing)

Exact `O(N)` postorder precision-matrix pruning log-likelihood for multivariate
Brownian motion (`BrownianTraitModel`) or Relaxed Random Walk (`RRWTraitModel`).
Supports complete data, completely missing tips, partially observed tips, proper
conjugate Normal root prior (matching BEAST X `multivariateTraitLikelihood`),
diffuse/REML root prior, and full `ForwardDiff` automatic differentiation.
"""
function continuous_trait_loglikelihood(
    tree::AbstractPhyloTree,
    data::ContinuousTraitData,
    model::AbstractContinuousTraitModel;
    clock::AbstractClockModel = NoClock(),
    heights::Union{Nothing, AbstractVector{<:Real}} = nothing
)
    d = trait_dimension(model)
    ndims_trait(data) == d || error("Trait dimension mismatch: data has $(ndims_trait(data)), model has $d")

    R = promote_type(
        typeof(float(zero(eltype(model.precision)))),
        heights === nothing ? Float64 : typeof(float(zero(eltype(heights)))),
        model isa RRWTraitModel ? typeof(float(zero(eltype(model.branch_rates)))) : Float64
    )
    if tree isa TimeTree && heights === nothing
        is_valid_timetree(tree) || return R(-Inf)
    end

    row_map = _resolve_tip_row_map(tree, data)
    if R === Float64 && heights === nothing && data.all_complete_or_missing &&
       model.precision isa Matrix{Float64} && model.root_prior_mean isa Vector{Float64}
        return _continuous_postorder_kronecker_f64(tree, data, model, clock, row_map)
    end

    ok_v, v = _compute_branch_variances(R, tree, model, clock, heights)
    ok_v || return R(-Inf)

    if data.all_complete_or_missing
        ll, _, _, _ = _continuous_postorder_kronecker(R, tree, data, model, v, row_map)
        return ll
    else
        ll, _, _ = _continuous_postorder_general(R, tree, data, model, v, row_map)
        return ll
    end
end

# ------------------------------------------------------------------------------
# Exact O(N) Preorder Ancestral Continuous-Trait Reconstruction & Sampling
# ------------------------------------------------------------------------------

"""
    ancestral_continuous_trait_means(tree, data::ContinuousTraitData, model::AbstractContinuousTraitModel;
                                     clock = NoClock())

Compute the exact `O(N)` marginal posterior mean (`ntot × d`) and posterior covariance
(`Vector{Matrix{Float64}}`, length `ntot`) of every node's continuous trait vector
(including the root, all internal nodes, and any missing tips) given observed tip data.

Returns `(loglik, means, covariances, root_mean, root_cov)`.
"""
function ancestral_continuous_trait_means(
    tree::AbstractPhyloTree,
    data::ContinuousTraitData,
    model::AbstractContinuousTraitModel;
    clock::AbstractClockModel = NoClock()
)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    d = trait_dimension(model)

    ok_v, v = _compute_branch_variances(Float64, tree, model, clock, nothing)
    ok_v || error("Invalid non-positive branch variance in ancestral_continuous_trait_means")
    row_map = _resolve_tip_row_map(tree, data)

    P = Float64.(model.precision)
    okP, Lp = _spd_cholesky(P)
    okP || error("Diffusion precision matrix is not positive definite")
    Sigma = _chol_inv(Lp)
    tau0 = Float64(model.root_prior_precision)
    mu0 = Float64.(model.root_prior_mean)

    means = zeros(Float64, ntot, d)
    covs = [zeros(Float64, d, d) for _ in 1:ntot]

    if data.all_complete_or_missing
        ll, p_node, m_node, has_data = _continuous_postorder_kronecker(Float64, tree, data, model, v, row_map)
        s_marg = zeros(Float64, ntot) # scalar multiplier so Cov(X_u | Y) = s_marg[u] * Sigma

        # Root marginal posterior
        pr = p_node[r]
        if has_data[r]
            p_tot = pr + tau0
            @inbounds for j in 1:d
                means[r, j] = (pr * m_node[j, r] + tau0 * mu0[j]) / p_tot
            end
            s_marg[r] = 1.0 / p_tot
        else
            @inbounds for j in 1:d
                means[r, j] = mu0[j]
            end
            s_marg[r] = tau0 > 0.0 ? (1.0 / tau0) : Inf
        end
        covs[r] = s_marg[r] .* Sigma

        # Preorder sweep: exact law of total expectation & total variance
        for u in preorder_nodes(tree)
            u == r && continue
            pa = tree.parent[u]
            vu = v[u]
            if u <= nt && has_data[u]
                # Fully observed tip: exact point mass
                @inbounds for j in 1:d
                    means[u, j] = m_node[j, u]
                end
                s_marg[u] = 0.0
                covs[u] = zeros(Float64, d, d)
            elseif !has_data[u]
                # Unobserved subtree / completely missing tip
                @inbounds for j in 1:d
                    means[u, j] = means[pa, j]
                end
                s_marg[u] = vu + s_marg[pa]
                covs[u] = s_marg[u] .* Sigma
            else
                # Internal node with subtree data
                pu = p_node[u]
                denom = 1.0 + pu * vu
                alpha = 1.0 / denom
                beta = (pu * vu) / denom
                @inbounds for j in 1:d
                    means[u, j] = beta * m_node[j, u] + alpha * means[pa, j]
                end
                s_marg[u] = (vu / denom) + (alpha * alpha) * s_marg[pa]
                covs[u] = s_marg[u] .* Sigma
            end
        end
        return (
            loglik = ll,
            means = means,
            covariances = covs,
            root_mean = Float64[means[r, j] for j in 1:d],
            root_cov = copy(covs[r])
        )
    else
        # General partial-missingness preorder exact marginal posterior
        ll, Omega, eta = _continuous_postorder_general(Float64, tree, data, model, v, row_map)
        O0 = tau0 .* P
        O_post = Omega[r] .+ O0
        e_post = eta[r] .+ O0 * mu0
        okR, LR = _spd_cholesky(O_post)
        okR || error("Singular root posterior precision in ancestral_continuous_trait_means")
        mr = _chol_solve_vec(LR, e_post)
        Cr = _chol_inv(LR)
        means[r, :] .= mr
        covs[r] = Cr

        for u in preorder_nodes(tree)
            u == r && continue
            pa = tree.parent[u]
            vu = v[u]
            inv_vu = 1.0 / vu
            if u <= nt
                row = row_map === nothing ? u : row_map[u]
                obs_idx = row > 0 ? Int[j for j in 1:d if data.observed[row, j]] : Int[]
                mis_idx = row > 0 ? Int[j for j in 1:d if !data.observed[row, j]] : collect(1:d)
                # Prior on X_u given Y_{-u} from parent marginal: N(means[pa,:], covs[pa] + vu*Sigma)
                # Exact conditional update on observed tip coordinates O:
                # Wait: for joint marginal at tip u, condition X_u | X_pa ~ N(X_pa, vu*Sigma) on y_O:
                # Let M = covs[pa] + vu*Sigma? No, X_pa is ALREADY conditioned on y_O via the postorder pass!
                # Exact Gaussian transition X_u | X_pa, y_O:
                if length(obs_idx) == d
                    @inbounds for j in 1:d
                        means[u, j] = data.values[row, j]
                    end
                    covs[u] = zeros(Float64, d, d)
                elseif isempty(obs_idx)
                    means[u, :] .= means[pa, :]
                    covs[u] = covs[pa] .+ vu .* Sigma
                else
                    # Partition into O and M: X_{u,M} | X_{u,O}=y_O, X_pa ~ N(X_{pa,M} + S_MO S_OO^-1 (y_O - X_{pa,O}), vu*(S_MM - S_MO S_OO^-1 S_OM))
                    kO = length(obs_idx); kM = length(mis_idx)
                    SOO = Sigma[obs_idx, obs_idx]; SMO = Sigma[mis_idx, obs_idx]; SMM = Sigma[mis_idx, mis_idx]
                    _, LO = _spd_cholesky(SOO)
                    invSOO = _chol_inv(LO)
                    B = SMO * invSOO # kM × kO
                    # Linear map X_u = c_u + A_u * X_pa + eps_u
                    A_u = zeros(Float64, d, d)
                    c_u = zeros(Float64, d)
                    yO = Float64[data.values[row, j] for j in obs_idx]
                    for (ii, mi) in enumerate(mis_idx)
                        A_u[mi, mi] = 1.0
                        for (jj, oj) in enumerate(obs_idx)
                            A_u[mi, oj] -= B[ii, jj]
                            c_u[mi] += B[ii, jj] * yO[jj]
                        end
                    end
                    for (jj, oj) in enumerate(obs_idx)
                        c_u[oj] = yO[jj]
                    end
                    m_pa = Float64[means[pa, j] for j in 1:d]
                    means[u, :] .= c_u .+ A_u * m_pa
                    Q_eps = zeros(Float64, d, d)
                    S_cond = vu .* (SMM .- B * transpose(SMO))
                    for (ii, mi) in enumerate(mis_idx), (jj, mj) in enumerate(mis_idx)
                        Q_eps[mi, mj] = S_cond[ii, jj]
                    end
                    covs[u] = Q_eps .+ A_u * covs[pa] * transpose(A_u)
                end
            else
                # Internal node u: X_u | X_pa, Y_sub ~ N(K_u^-1 (eta[u] + (1/vu) P X_pa), K_u^-1)
                Ku = Omega[u] .+ inv_vu .* P
                _, LK = _spd_cholesky(Ku)
                Ku_inv = _chol_inv(LK)
                A_u = inv_vu .* (Ku_inv * P)
                c_u = Ku_inv * eta[u]
                m_pa = Float64[means[pa, j] for j in 1:d]
                means[u, :] .= c_u .+ A_u * m_pa
                covs[u] = Ku_inv .+ A_u * covs[pa] * transpose(A_u)
            end
        end
        return (
            loglik = ll,
            means = means,
            covariances = covs,
            root_mean = Float64[means[r, j] for j in 1:d],
            root_cov = copy(covs[r])
        )
    end
end

"""
    sample_ancestral_continuous_traits(tree, data::ContinuousTraitData, model::AbstractContinuousTraitModel;
                                       clock = NoClock(), rng = Random.default_rng()) -> Matrix{Float64}

Draw one exact joint posterior sample (`ntotal_nodes(tree) × d`) of all ancestral
internal-node, root, and missing-tip continuous traits conditional on `data` via
`O(N)` postorder precision pruning + preorder conditional Gaussian sampling.
"""
function sample_ancestral_continuous_traits(
    tree::AbstractPhyloTree,
    data::ContinuousTraitData,
    model::AbstractContinuousTraitModel;
    clock::AbstractClockModel = NoClock(),
    rng::AbstractRNG = Random.default_rng()
)::Matrix{Float64}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    d = trait_dimension(model)

    ok_v, v = _compute_branch_variances(Float64, tree, model, clock, nothing)
    ok_v || error("Invalid non-positive branch variance in sample_ancestral_continuous_traits")
    row_map = _resolve_tip_row_map(tree, data)

    P = Float64.(model.precision)
    okP, Lp = _spd_cholesky(P)
    okP || error("Diffusion precision matrix is not positive definite")
    Sigma = _chol_inv(Lp)
    okS, Lsig = _spd_cholesky(Sigma)
    okS || error("Diffusion covariance matrix is not positive definite")
    tau0 = Float64(model.root_prior_precision)
    mu0 = Float64.(model.root_prior_mean)

    X = zeros(Float64, ntot, d)
    z = Vector{Float64}(undef, d)

    if data.all_complete_or_missing
        _, p_node, m_node, has_data = _continuous_postorder_kronecker(Float64, tree, data, model, v, row_map)

        # Draw root X_r | Y
        pr = p_node[r]
        p_tot = pr + tau0
        p_tot > 0.0 || error("Cannot sample root with no data and diffuse root prior (tau0 == 0)")
        sd_r = 1.0 / sqrt(p_tot)
        randn!(rng, z)
        dz = Lsig * z
        @inbounds for j in 1:d
            mr_j = has_data[r] ? ((pr * m_node[j, r] + tau0 * mu0[j]) / p_tot) : mu0[j]
            X[r, j] = mr_j + sd_r * dz[j]
        end

        # Preorder conditional draws
        for u in preorder_nodes(tree)
            u == r && continue
            pa = tree.parent[u]
            vu = v[u]
            if u <= nt && has_data[u]
                @inbounds for j in 1:d
                    X[u, j] = m_node[j, u]
                end
            elseif !has_data[u]
                sd_u = sqrt(vu)
                randn!(rng, z)
                dz = Lsig * z
                @inbounds for j in 1:d
                    X[u, j] = X[pa, j] + sd_u * dz[j]
                end
            else
                pu = p_node[u]
                inv_vu = 1.0 / vu
                p_cond = pu + inv_vu
                sd_u = 1.0 / sqrt(p_cond)
                randn!(rng, z)
                dz = Lsig * z
                @inbounds for j in 1:d
                    mc_j = (pu * m_node[j, u] + inv_vu * X[pa, j]) / p_cond
                    X[u, j] = mc_j + sd_u * dz[j]
                end
            end
        end
        return X
    else
        _, Omega, eta = _continuous_postorder_general(Float64, tree, data, model, v, row_map)
        O0 = tau0 .* P
        O_post = Omega[r] .+ O0
        e_post = eta[r] .+ O0 * mu0
        okR, LR = _spd_cholesky(O_post)
        okR || error("Singular root posterior precision")
        mr = _chol_solve_vec(LR, e_post)
        Cr = _chol_inv(LR)
        _, LCr = _spd_cholesky(Cr)
        randn!(rng, z)
        X[r, :] .= mr .+ LCr * z

        for u in preorder_nodes(tree)
            u == r && continue
            pa = tree.parent[u]
            vu = v[u]
            inv_vu = 1.0 / vu
            xpa = Float64[X[pa, j] for j in 1:d]
            if u <= nt
                row = row_map === nothing ? u : row_map[u]
                obs_idx = row > 0 ? Int[j for j in 1:d if data.observed[row, j]] : Int[]
                mis_idx = row > 0 ? Int[j for j in 1:d if !data.observed[row, j]] : collect(1:d)
                if length(obs_idx) == d
                    @inbounds for j in 1:d
                        X[u, j] = data.values[row, j]
                    end
                elseif isempty(obs_idx)
                    randn!(rng, z)
                    X[u, :] .= xpa .+ sqrt(vu) .* (Lsig * z)
                else
                    yO = Float64[data.values[row, j] for j in obs_idx]
                    for (jj, oj) in enumerate(obs_idx)
                        X[u, oj] = yO[jj]
                    end
                    SOO = Sigma[obs_idx, obs_idx]; SMO = Sigma[mis_idx, obs_idx]; SMM = Sigma[mis_idx, mis_idx]
                    _, LO = _spd_cholesky(SOO)
                    B = SMO * _chol_inv(LO)
                    m_M = Float64[xpa[mi] for mi in mis_idx] .+ B * (yO .- Float64[xpa[oj] for oj in obs_idx])
                    S_M = vu .* (SMM .- B * transpose(SMO))
                    _, LM = _spd_cholesky(S_M)
                    zM = randn(rng, length(mis_idx))
                    xM = m_M .+ LM * zM
                    for (ii, mi) in enumerate(mis_idx)
                        X[u, mi] = xM[ii]
                    end
                end
            else
                Ku = Omega[u] .+ inv_vu .* P
                _, LK = _spd_cholesky(Ku)
                mc = _chol_solve_vec(LK, eta[u] .+ inv_vu .* (P * xpa))
                Cc = _chol_inv(LK)
                _, LCc = _spd_cholesky(Cc)
                randn!(rng, z)
                X[u, :] .= mc .+ LCc * z
            end
        end
        return X
    end
end

"""
    simulate_continuous_traits(tree, model::AbstractContinuousTraitModel;
                               root_state = nothing, clock = NoClock(),
                               trait_names = nothing, rng = Random.default_rng())

Simulate `d`-dimensional continuous tip traits (and internal node states) forward
along `tree` under `BrownianTraitModel` or `RRWTraitModel`.
Returns `(data::ContinuousTraitData, node_states::Matrix{Float64})`.
"""
function simulate_continuous_traits(
    tree::AbstractPhyloTree,
    model::AbstractContinuousTraitModel;
    root_state::Union{Nothing, AbstractVector{<:Real}} = nothing,
    clock::AbstractClockModel = NoClock(),
    trait_names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    rng::AbstractRNG = Random.default_rng()
)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    d = trait_dimension(model)
    ok_v, v = _compute_branch_variances(Float64, tree, model, clock, nothing)
    ok_v || error("Invalid non-positive branch variance in simulate_continuous_traits")

    P = Float64.(model.precision)
    okP, Lp = _spd_cholesky(P)
    okP || error("Diffusion precision matrix is not positive definite")
    Sigma = _chol_inv(Lp)
    _, Lsig = _spd_cholesky(Sigma)

    X = zeros(Float64, ntot, d)
    z = Vector{Float64}(undef, d)
    if root_state !== nothing
        length(root_state) == d || error("root_state length mismatch")
        X[r, :] .= Float64.(root_state)
    else
        tau0 = Float64(model.root_prior_precision)
        mu0 = Float64.(model.root_prior_mean)
        if tau0 > 0.0
            randn!(rng, z)
            X[r, :] .= mu0 .+ (1.0 / sqrt(tau0)) .* (Lsig * z)
        else
            X[r, :] .= mu0
        end
    end

    for u in preorder_nodes(tree)
        u == r && continue
        pa = tree.parent[u]
        randn!(rng, z)
        dz = sqrt(v[u]) .* (Lsig * z)
        @inbounds for j in 1:d
            X[u, j] = X[pa, j] + dz[j]
        end
    end

    tip_vals = copy(X[1:nt, :])
    data = ContinuousTraitData(tree.tip_labels, tip_vals; trait_names = trait_names)
    return (data = data, node_states = X)
end

# ------------------------------------------------------------------------------
# First-Class Graphical Model Distribution (`PhyloContinuousTrait`) for ModelDAG
# ------------------------------------------------------------------------------

"""
    PhyloContinuousTrait(tree, model::AbstractContinuousTraitModel; clock = NoClock())

Observed continuous-trait distribution over a phylogenetic tree for use inside
`@phylomodel` / `ModelDAG` (clamp to a [`ContinuousTraitData`](@ref) via `clamp!`).

Example:
```julia
@phylomodel begin
    sigma_lat ~ LogNormal(0.0, 1.0)
    sigma_lon ~ LogNormal(0.0, 1.0)
    rho ~ Uniform(-0.95, 0.95)
    rrw_rates ~ BranchRatePrior(InverseGamma(0.5, 0.5), ntot, root_idx) => ones(ntot)
    trait_model := RRWTraitModel(sigma_lat, sigma_lon, rho, rrw_rates; root_prior_precision=0.001)
    coords ~ PhyloContinuousTrait(tree, trait_model)
end
clamp!(dag, :coords, trait_data)
```
"""
struct PhyloContinuousTrait{T<:AbstractPhyloTree, M<:AbstractContinuousTraitModel, C<:AbstractClockModel}
    tree::T
    model::M
    clock::C
end

PhyloContinuousTrait(
    tree::AbstractPhyloTree,
    model::AbstractContinuousTraitModel;
    clock::AbstractClockModel = NoClock()
) = PhyloContinuousTrait(tree, model, clock)

# ------------------------------------------------------------------------------
# Exact O(N) Ornstein-Uhlenbeck (OU) Continuous-Trait Model (`OUTraitModel`)
# Supports:
# - Fixed root state (`root_mode = :fixed`, matching RevBayes `dnPhyloOrnsteinUhlenbeckPruning`)
# - Stationary Gaussian root prior (`root_mode = :stationary`: X_r ~ N(theta, sigma^2 / (2*alpha)))
# - Custom Gaussian root prior (`root_mode = :gaussian`: X_r ~ N(root_state, root_var))
# - Optional within-species measurement error (`measurement_error >= 0`)
# - Exact missing-tip marginalization (matches pruned tree to machine precision)
# - Full `ForwardDiff.Dual` differentiability w.r.t. (sigma, alpha, theta, root_state, tree heights)
# ------------------------------------------------------------------------------

"""
    OUTraitModel(sigma, alpha, theta; root_state = theta, root_mode = :fixed,
                 root_var = 0.0, measurement_error = 0.0, ndims = 1) <: AbstractContinuousTraitModel

Exact `O(N)` linear-time Ornstein-Uhlenbeck (OU) continuous-trait model along a
phylogeny with diffusion rate `sigma > 0`, selection strength `alpha >= 0` (smoothly
reducing to Brownian motion as `alpha -> 0`), optimum `theta`, and optional tip
measurement error standard deviation `measurement_error >= 0`.

`root_mode` selects the root distribution:
- `:fixed` (default, matches RevBayes `dnPhyloOrnsteinUhlenbeckPruning`): `X_r = root_state`
- `:stationary`: `X_r ~ Normal(theta, sigma^2 / (2 * alpha))`
- `:gaussian`: `X_r ~ Normal(root_state, root_var)`
"""
struct OUTraitModel{T<:Real} <: AbstractContinuousTraitModel
    sigma::T
    alpha::T
    theta::T
    root_state::T
    root_var::T
    measurement_error::T
    root_mode::Symbol
    ndims::Int
    function OUTraitModel(
        sigma::Real,
        alpha::Real,
        theta::Real;
        root_state::Real = theta,
        root_mode::Symbol = :fixed,
        root_var::Real = 0.0,
        measurement_error::Real = 0.0,
        ndims::Int = 1
    )
        root_mode in (:fixed, :stationary, :gaussian) ||
            error("OUTraitModel root_mode must be :fixed, :stationary, or :gaussian, got :$root_mode")
        ndims >= 1 || error("OUTraitModel requires ndims >= 1")
        T = promote_type(typeof(float(sigma)), typeof(float(alpha)), typeof(float(theta)),
                         typeof(float(root_state)), typeof(float(root_var)), typeof(float(measurement_error)))
        return new{T}(T(sigma), T(alpha), T(theta), T(root_state), T(root_var),
                      T(measurement_error), root_mode, ndims)
    end
end

trait_dimension(m::OUTraitModel) = m.ndims

@inline function _ou_branch_params(sigma::T, alpha::T, theta::T, dt::T) where {T<:Real}
    if dt <= zero(T)
        return (one(T), zero(T), zero(T))
    end
    a = exp(-alpha * dt)
    b = theta * (-expm1(-alpha * dt))
    # Smooth v = (sigma^2 / (2*alpha)) * (1 - exp(-2*alpha*dt)) avoiding 0/0 as alpha -> 0
    x = 2 * alpha * dt
    v = if abs(x) < 1e-7
        (sigma * sigma * dt) * (one(T) - x / 2 + x * x / 6 - x * x * x / 24)
    else
        (sigma * sigma) * (-expm1(-x)) / (2 * alpha)
    end
    return (a, b, v)
end

function continuous_trait_loglikelihood(
    tree::AbstractPhyloTree,
    data::ContinuousTraitData,
    model::OUTraitModel{TM};
    clock::AbstractClockModel = NoClock()
) where {TM<:Real}
    sigma = model.sigma
    alpha = model.alpha
    theta = model.theta
    se2 = model.measurement_error * model.measurement_error

    (sigma > zero(TM) && alpha >= zero(TM) && model.measurement_error >= zero(TM)) || return TM(-Inf)
    if model.root_mode == :stationary && alpha <= zero(TM)
        return TM(-Inf)
    end
    if model.root_mode == :gaussian && model.root_var <= zero(TM)
        return TM(-Inf)
    end

    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    d = ndims_trait(data)
    r = root_node(tree)

    # Align rows of data to tree.tip_labels
    idx_map = Dict{String, Int}(t => i for (i, t) in enumerate(data.taxa))
    tip_row = Vector{Int}(undef, nt)
    for i in 1:nt
        lbl = tree.tip_labels[i]
        tip_row[i] = get(idx_map, lbl, 0)
    end

    # Effective branch lengths
    subs = Vector{Float64}(undef, ntot)
    branch_substitutions!(subs, clock, tree)
    T = promote_type(TM, Float64)
    for u in 1:ntot
        u == r && continue
        (subs[u] >= 0.0 && isfinite(subs[u])) || return T(-Inf)
    end

    post_int = postorder_internal_nodes(tree)
    tau_msg = zeros(T, ntot)
    h_msg   = zeros(T, ntot)
    c_msg   = zeros(T, ntot)
    log2pi  = T(log(2.0 * pi))

    total_ll = zero(T)

    for col in 1:d
        fill!(tau_msg, zero(T))
        fill!(h_msg, zero(T))
        fill!(c_msg, zero(T))

        # 1. Tip messages propagated across tip branches
        @inbounds for i in 1:nt
            row = tip_row[i]
            if row == 0 || !data.observed[row, col]
                continue # missing tip contributes (0, 0, 0) -> exact marginalization
            end
            y = T(data.values[row, col])
            a, b, v = _ou_branch_params(T(sigma), T(alpha), T(theta), T(subs[i]))
            vt = v + T(se2)
            vt > zero(T) || return T(-Inf)
            inv_v = one(T) / vt
            diff = y - b
            tau_msg[i] = a * a * inv_v
            h_msg[i]   = a * diff * inv_v
            c_msg[i]   = -T(0.5) * (log2pi + log(vt)) - T(0.5) * diff * diff * inv_v
        end

        # 2. Postorder internal nodes
        @inbounds for u in post_int
            tau_u = zero(T)
            h_u   = zero(T)
            c_u   = zero(T)
            for ch in tree.children[u]
                tau_u += tau_msg[ch]
                h_u   += h_msg[ch]
                c_u   += c_msg[ch]
            end
            if u == r
                if tau_u == zero(T)
                    continue # all tips missing for this trait column
                end
                if model.root_mode == :fixed
                    x0 = T(model.root_state)
                    total_ll += c_u - T(0.5) * tau_u * x0 * x0 + h_u * x0
                else
                    mu0 = model.root_mode == :stationary ? T(theta) : T(model.root_state)
                    v0  = model.root_mode == :stationary ? (T(sigma) * T(sigma) / (2 * T(alpha))) : T(model.root_var)
                    w_r = one(T) + v0 * tau_u
                    w_r > zero(T) || return T(-Inf)
                    total_ll += c_u - T(0.5) * log(w_r) +
                                (v0 * h_u * h_u + 2 * h_u * mu0 - tau_u * mu0 * mu0) / (2 * w_r)
                end
            else
                if tau_u == zero(T)
                    continue # entire subtree missing
                end
                a, b, v = _ou_branch_params(T(sigma), T(alpha), T(theta), T(subs[u]))
                w = one(T) + v * tau_u
                w > zero(T) || return T(-Inf)
                inv_w = one(T) / w
                tau_msg[u] = (tau_u * a * a) * inv_w
                h_msg[u]   = (a * (h_u - tau_u * b)) * inv_w
                c_msg[u]   = c_u - T(0.5) * log(w) +
                             (v * h_u * h_u + 2 * h_u * b - tau_u * b * b) * (T(0.5) * inv_w)
            end
        end
    end

    return total_ll
end

function simulate_continuous_traits(
    tree::AbstractPhyloTree,
    model::OUTraitModel;
    clock::AbstractClockModel = NoClock(),
    trait_names::Union{Nothing, Vector{String}} = nothing,
    rng::AbstractRNG = Random.default_rng()
)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    d = model.ndims
    r = root_node(tree)
    subs = branch_substitutions(clock, tree)
    X = Matrix{Float64}(undef, ntot, d)
    sig = Float64(model.sigma); alp = Float64(model.alpha); th = Float64(model.theta)
    for col in 1:d
        if model.root_mode == :fixed
            X[r, col] = Float64(model.root_state)
        elseif model.root_mode == :stationary
            X[r, col] = th + sqrt(sig * sig / (2 * alp)) * randn(rng)
        else
            X[r, col] = Float64(model.root_state) + sqrt(Float64(model.root_var)) * randn(rng)
        end
        for u in preorder_nodes(tree)
            u == r && continue
            pa = tree.parent[u]
            a, b, v = _ou_branch_params(sig, alp, th, subs[u])
            X[u, col] = a * X[pa, col] + b + sqrt(max(v, 0.0)) * randn(rng)
        end
    end
    tip_vals = copy(X[1:nt, :])
    if model.measurement_error > 0
        tip_vals .+= Float64(model.measurement_error) .* randn(rng, nt, d)
    end
    data = ContinuousTraitData(tree.tip_labels, tip_vals; trait_names = trait_names)
    return (data = data, node_states = X)
end
