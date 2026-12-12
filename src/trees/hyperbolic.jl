# ==============================================================================
# src/trees/hyperbolic.jl
# Lorentz (Minkowski) Hyperboloid Geometry H^d_K for Phylogenetic Trees:
#   - Smooth unconstrained lift R^d -> H^d_K (ForwardDiff-compatible)
#   - Geodesic distance, Exp/Log maps, parallel transport, Einstein midpoints
#   - Nagano et al. (2019) exact Lorentz Wrapped Normal density & sampler
#   - Hyperbolic MDS from pairwise distance matrices / BitPackedDNA alignments
#   - O(N) Sarkar-style radial-angle tree embedding & tree decoding
# ==============================================================================

"""Minkowski inner product `<x, y>_L = -x[1]*y[1] + sum_{i=2}^end x[i]*y[i]`."""
@inline function lorentz_dot(x::AbstractVector, y::AbstractVector)
    s = -x[1] * y[1]
    @inbounds for i in 2:length(x)
        s += x[i] * y[i]
    end
    return s
end

"""Lift unconstrained spatial vector `xs ∈ R^d` smoothly onto the upper hyperboloid sheet `H^d_K`."""
function lorentz_lift(xs::AbstractVector{T}; K::Real = 1.0) where {T<:Real}
    R = typeof(float(zero(T)) + float(zero(K)))
    invK = one(R) / R(K)
    sq = zero(R)
    @inbounds for i in eachindex(xs)
        sq += R(xs[i]) * R(xs[i])
    end
    out = Vector{R}(undef, length(xs) + 1)
    out[1] = sqrt(invK + sq)
    @inbounds for i in eachindex(xs)
        out[i + 1] = R(xs[i])
    end
    return out
end

@inline function lorentz_lift!(out::AbstractVector{Float64}, xs::AbstractVector{Float64}; K::Float64 = 1.0)
    sq = 0.0
    @inbounds for i in eachindex(xs)
        xi = xs[i]
        sq += xi * xi
        out[i + 1] = xi
    end
    @inbounds out[1] = sqrt(1.0 / K + sq)
    return out
end

"""Origin of `H^d_K`: `o = (1/sqrt(K), 0, ..., 0)` of length `d + 1`."""
function lorentz_origin(d::Int; K::Float64 = 1.0)::Vector{Float64}
    o = zeros(Float64, d + 1)
    o[1] = 1.0 / sqrt(K)
    return o
end

"""Project a timelike vector `x` (`x[1] > 0`, `<x, x>_L < 0`) back onto `H^d_K`."""
function lorentz_project!(x::AbstractVector{Float64}; K::Float64 = 1.0)
    sq = 0.0
    @inbounds for i in 2:length(x)
        sq += x[i] * x[i]
    end
    @inbounds x[1] = sqrt(1.0 / K + sq)
    return x
end

"""
    lorentz_dist(x, y; K = 1.0, eps = 1e-12)

Smooth geodesic distance on `H^d_K`: `d_L(x, y) = (1/sqrt(K)) * arccosh(-K * <x, y>_L)`.
Uses smooth clamping (`eps > 0`) for finite ForwardDiff derivatives near `x == y`.
"""
@inline function lorentz_dist(x::AbstractVector, y::AbstractVector; K::Real = 1.0, eps::Float64 = 1e-12)
    z = -K * lorentz_dot(x, y)
    # Safe smooth arccosh: when z <= 1 + eps, avoid infinite derivative of acosh at 1
    zv = ForwardDiff.value(z)
    if zv <= 1.0 + eps
        # Exact Taylor leading term near z = 1: acosh(1 + u) ≈ sqrt(2u)
        # Keep smooth finite value and gradient
        u = max(z - one(z), zero(z))
        return sqrt(2.0 * u + eps) / sqrt(K)
    end
    return acosh(z) / sqrt(K)
end

"""Exact geodesic distance (cancellation-free chord formula, exact `0.0` at `x == y`) for Float64 evaluation."""
@inline function lorentz_dist_exact(x::AbstractVector{Float64}, y::AbstractVector{Float64}; K::Float64 = 1.0)::Float64
    # <x - y, x - y>_L = (4/K) * sinh^2(sqrt(K)*d / 2)
    dx0 = x[1] - y[1]
    sq = -dx0 * dx0
    @inbounds for i in 2:length(x)
        dxi = x[i] - y[i]
        sq += dxi * dxi
    end
    sq <= 0.0 && return 0.0
    return (2.0 / sqrt(K)) * asinh(0.5 * sqrt(K * sq))
end

"""Riemannian exponential map `Exp_x(v)` on `H^d_K` for tangent vector `v ∈ T_x H^d_K` (`<x, v>_L == 0`)."""
function lorentz_exp_map(x::AbstractVector{T}, v::AbstractVector{S}; K::Real = 1.0) where {T<:Real, S<:Real}
    R = promote_type(typeof(float(zero(T))), typeof(float(zero(S))), typeof(float(zero(K))))
    nv2 = lorentz_dot(v, v)
    nv2_val = ForwardDiff.value(nv2)
    sqrtK = sqrt(R(K))
    if nv2_val <= 1e-24
        return R.(x) .+ R.(v)
    end
    nv = sqrt(nv2)
    arg = sqrtK * nv
    c = cosh(arg)
    s = sinh(arg) / arg
    out = Vector{R}(undef, length(x))
    @inbounds for i in eachindex(x)
        out[i] = c * R(x[i]) + s * R(v[i])
    end
    return out
end

"""Riemannian logarithmic map `Log_x(y) ∈ T_x H^d_K` on `H^d_K`."""
function lorentz_log_map(x::AbstractVector{T}, y::AbstractVector{S}; K::Real = 1.0) where {T<:Real, S<:Real}
    R = promote_type(typeof(float(zero(T))), typeof(float(zero(S))), typeof(float(zero(K))))
    xy = lorentz_dot(x, y)
    alpha = -R(K) * xy
    av = ForwardDiff.value(alpha)
    out = Vector{R}(undef, length(x))
    if av <= 1.0 + 1e-14
        # Limit as y -> x: Log_x(y) ≈ y - alpha * x -> 0
        @inbounds for i in eachindex(x)
            out[i] = R(y[i]) - alpha * R(x[i])
        end
        return out
    end
    dist_k = acosh(alpha)
    denom = sqrt(alpha * alpha - one(R))
    scale = dist_k / denom
    @inbounds for i in eachindex(x)
        out[i] = scale * (R(y[i]) - alpha * R(x[i]))
    end
    return out
end

"""Parallel transport `P_{x -> y}(v)` of tangent vector `v ∈ T_x H^d_K` along geodesic from `x` to `y`."""
function lorentz_parallel_transport(x::AbstractVector{T}, y::AbstractVector{S}, v::AbstractVector{U}; K::Real = 1.0) where {T<:Real, S<:Real, U<:Real}
    R = promote_type(typeof(float(zero(T))), typeof(float(zero(S))), typeof(float(zero(U))), typeof(float(zero(K))))
    xy = lorentz_dot(x, y)
    yv = lorentz_dot(y, v)
    denom = one(R) / R(K) - xy
    coef = yv / denom
    out = Vector{R}(undef, length(x))
    @inbounds for i in eachindex(x)
        out[i] = R(v[i]) + coef * (R(x[i]) + R(y[i]))
    end
    return out
end

"""
    lorentz_einstein_midpoint!(out, sum_vec; K = 1.0)

Compute the exact Lorentz Einstein midpoint of points whose coordinate sum is `sum_vec`:
`m = sum_vec / sqrt(-K * <sum_vec, sum_vec>_L) ∈ H^d_K`.
"""
@inline function lorentz_einstein_midpoint!(out::AbstractVector{Float64}, sum_vec::AbstractVector{Float64}; K::Float64 = 1.0)
    n2 = -K * lorentz_dot(sum_vec, sum_vec)
    inv_n = 1.0 / sqrt(max(n2, 1e-30))
    @inbounds for i in eachindex(out)
        out[i] = sum_vec[i] * inv_n
    end
    return out
end

# ------------------------------------------------------------------------------
# Exact Lorentz Wrapped Normal Distribution on H^d_K (Nagano et al. 2019, ICML)
# ------------------------------------------------------------------------------

"""
    lorentz_wrapped_normal_sample(rng, mu, sigma; K = 1.0) -> Vector{Float64}

Draw an exact sample `z ~ WN_{H^d_K}(mu, sigma^2 I_d)` by sampling `v_0 ~ N(0, sigma^2 I_d)`
in `T_o H^d_K`, parallel-transporting `u = P_{o -> mu}(v_0)`, and applying `z = Exp_mu(u)`.
"""
function lorentz_wrapped_normal_sample(
    rng::AbstractRNG,
    mu::AbstractVector{Float64},
    sigma::Float64;
    K::Float64 = 1.0
)::Vector{Float64}
    d = length(mu) - 1
    o = lorentz_origin(d; K = K)
    v0 = zeros(Float64, d + 1)
    @inbounds for i in 1:d
        v0[i + 1] = sigma * randn(rng)
    end
    u = lorentz_parallel_transport(o, mu, v0; K = K)
    z = lorentz_exp_map(mu, u; K = K)
    lorentz_project!(z; K = K)
    return z
end

"""
    lorentz_wrapped_normal_logpdf(z, mu, sigma; K = 1.0)

Exact log probability density of `z ∈ H^d_K` under the Lorentz Wrapped Normal
`WN_{H^d_K}(mu, sigma^2 I_d)` with respect to the Riemannian volume measure `dVol_{H^d_K}`:
`log p(z | mu, sigma) = -0.5*d*log(2π*sigma^2) - ||v||^2/(2*sigma^2) - (d - 1)*log(sinh(sqrt(K)*||v||)/(sqrt(K)*||v||))`
where `||v|| = d_L(mu, z)` (since parallel transport is an isometry!).
"""
@inline function lorentz_wrapped_normal_logpdf(
    z::AbstractVector{T},
    mu::AbstractVector{S},
    sigma::U;
    K::Real = 1.0
) where {T<:Real, S<:Real, U<:Real}
    R = promote_type(typeof(float(zero(T))), typeof(float(zero(S))), typeof(float(zero(U))), typeof(float(zero(K))))
    d = length(z) - 1
    sig = R(sigma)
    ForwardDiff.value(sig) > 0.0 || return R(-Inf)
    alpha = -R(K) * lorentz_dot(z, mu)
    av = ForwardDiff.value(alpha)
    sqrtK = sqrt(R(K))

    # r_k = sqrt(K) * d_L(mu, z) = acosh(alpha)
    # Note: sinh(r_k)/r_k -> 1 + r_k^2/6 as r_k -> 0, smooth everywhere!
    if av <= 1.0 + 1e-10
        # Exact smooth Taylor expansion in u = max(alpha - 1, 0): r_k^2 = 2u - u^2/3 + ...
        u = max(alpha - one(R), zero(R))
        rk2 = 2.0 * u * (one(R) - u / 6.0)
        dist2 = rk2 / R(K)
        log_jac = (d - 1) * (rk2 / 6.0)
        return -0.5 * d * log(2.0 * pi * sig * sig) - 0.5 * dist2 / (sig * sig) - log_jac
    else
        rk = acosh(alpha)
        dist = rk / sqrtK
        # log(sinh(rk)/rk) numerically stable for large rk: rk - log(2*rk) + log(1 - exp(-2*rk))
        log_sinhc = if ForwardDiff.value(rk) > 20.0
            rk - log(2.0 * rk) + log1p(-exp(-2.0 * rk))
        else
            log(sinh(rk) / rk)
        end
        return -0.5 * d * log(2.0 * pi * sig * sig) - 0.5 * (dist * dist) / (sig * sig) - (d - 1) * log_sinhc
    end
end

# ------------------------------------------------------------------------------
# Hyperbolic MDS (Pairwise Distances / Alignment -> Lorentz Coordinates H^d_K)
# ------------------------------------------------------------------------------

"""
    hyperbolic_mds(D::AbstractMatrix{Float64}; dim::Int = 4, K::Float64 = 1.0, scale::Float64 = 1.0) -> Matrix{Float64}

Embed `n` taxa with pairwise distances `D` onto the Lorentz hyperboloid `H^dim_K`
(returning a `(dim + 1) × n` matrix whose columns lie on `H^dim_K`) via Minkowski
Gram-matrix spectral decomposition (`G_ij = -cosh(sqrt(K) * scale * D_ij) / K`).
"""
function hyperbolic_mds(
    D::AbstractMatrix{Float64};
    dim::Int = 4,
    K::Float64 = 1.0,
    scale::Float64 = 1.0
)::Matrix{Float64}
    n = size(D, 1)
    size(D, 2) == n || error("Distance matrix D must be square")
    d = min(dim, max(2, n - 1))

    # Auto-scale distances gently so cosh(sqrt(K) * s * D_max) never overflows Float64
    d_max = maximum(D)
    s_eff = d_max > 0.0 ? min(scale, 5.0 / (sqrt(K) * d_max)) : scale
    sqrtK_s = sqrt(K) * s_eff

    G = Matrix{Float64}(undef, n, n)
    invK = 1.0 / K
    @inbounds for j in 1:n
        G[j, j] = -invK
        for i in (j + 1):n
            v = -invK * cosh(sqrtK_s * max(D[i, j], 0.0))
            G[i, j] = v
            G[j, i] = v
        end
    end

    F = eigen(Symmetric(G))
    # Largest positive eigenvalues correspond to spatial dimensions (indices n, n-1, ..., n-d+1)
    Z = zeros(Float64, dim + 1, n)
    @inbounds for k in 1:d
        eig_idx = n - k + 1
        lam = F.values[eig_idx]
        if lam > 1e-12
            rt = sqrt(lam)
            for i in 1:n
                Z[k + 1, i] = rt * F.vectors[i, eig_idx]
            end
        end
    end
    # Lift spatial columns strictly onto H^dim_K
    @inbounds for i in 1:n
        sq = 0.0
        for k in 2:(dim + 1)
            sq += Z[k, i] * Z[k, i]
        end
        Z[1, i] = sqrt(invK + sq)
    end
    return Z
end

"""
    hyperbolic_mds(aln::SiteAlignment; dim::Int = 4, K::Float64 = 1.0, max_landmarks::Int = 96, rng = Random.default_rng())

Fast Hyperbolic MDS directly from a `SiteAlignment`: uses `bitpacked_distance_matrix`
for `n <= 256` DNA alignments, or Nyström landmark Hyperbolic MDS via `SparseDistanceOracle`
for larger alignments (`O(n * m)`).
"""
function hyperbolic_mds(
    aln::SiteAlignment;
    dim::Int = 4,
    K::Float64 = 1.0,
    max_landmarks::Int = 96,
    rng::AbstractRNG = Random.default_rng()
)::Matrix{Float64}
    n = ntaxa(aln)
    if aln.alphabet isa DNAAlphabet && n <= 256
        D = bitpacked_distance_matrix(aln)
        return hyperbolic_mds(D; dim = dim, K = K)
    elseif n <= 256
        D = pairwise_distances(aln)
        return hyperbolic_mds(D; dim = dim, K = K)
    end

    # Landmark Nyström Hyperbolic MDS for large n > 256
    oracle = SparseDistanceOracle(aln)
    m = min(n, max(dim + 8, max_landmarks))
    lm_idx = sort!(randperm(rng, n)[1:m])
    D_lm = zeros(Float64, m, m)
    for a in 1:m, b in (a + 1):m
        d = query_distance!(oracle, lm_idx[a], lm_idx[b]).value
        D_lm[a, b] = d; D_lm[b, a] = d
    end
    d_max = max(maximum(D_lm), 1e-4)
    s_eff = min(1.0, 5.0 / (sqrt(K) * d_max))
    sqrtK_s = sqrt(K) * s_eff
    invK = 1.0 / K

    G_lm = Matrix{Float64}(undef, m, m)
    @inbounds for b in 1:m
        G_lm[b, b] = -invK
        for a in (b + 1):m
            v = -invK * cosh(sqrtK_s * D_lm[a, b])
            G_lm[a, b] = v; G_lm[b, a] = v
        end
    end
    F = eigen(Symmetric(G_lm))
    d = min(dim, m - 1)
    Z = zeros(Float64, dim + 1, n)
    # Project all n points onto top-d positive eigenvectors of G_lm
    col_buf = Vector{Float64}(undef, m)
    @inbounds for i in 1:n
        for b in 1:m
            d_ib = query_distance!(oracle, i, lm_idx[b]).value
            col_buf[b] = -invK * cosh(sqrtK_s * d_ib)
        end
        for k in 1:d
            eig_idx = m - k + 1
            lam = F.values[eig_idx]
            if lam > 1e-12
                proj = 0.0
                for b in 1:m
                    proj += col_buf[b] * F.vectors[b, eig_idx]
                end
                Z[k + 1, i] = proj / sqrt(lam)
            end
        end
        sq = 0.0
        for k in 2:(dim + 1)
            sq += Z[k, i] * Z[k, i]
        end
        Z[1, i] = sqrt(invK + sq)
    end
    return Z
end

# ------------------------------------------------------------------------------
# O(N) Sarkar-Style Tree Embedding onto H^d_K & Lorentz Tree Decoding
# ------------------------------------------------------------------------------

"""
    embed_tree_lorentz(tree::AbstractPhyloTree; dim::Int = 4, K::Float64 = 1.0, scale::Float64 = 1.0, rng = MersenneTwister(42)) -> Matrix{Float64}

Embed all `ntotal_nodes(tree)` nodes onto `H^dim_K` in `O(N * dim)` time:
root sits at the origin `o`, and each child `c` is placed at geodesic distance
`scale * max(branch_length[c], 1e-4)` from its parent along well-separated tangent directions.
"""
function embed_tree_lorentz(
    tree::AbstractPhyloTree;
    dim::Int = 4,
    K::Float64 = 1.0,
    scale::Float64 = 1.0,
    rng::AbstractRNG = MersenneTwister(42)
)::Matrix{Float64}
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    Z = zeros(Float64, dim + 1, ntot)
    o = lorentz_origin(dim; K = K)
    Z[:, r] .= o

    # Preorder DFS placing each child via Exp_p(parallel_transport(o -> p, dir * len))
    stack = Int[r]
    dir_buf = zeros(Float64, dim + 1)
    while !isempty(stack)
        p = pop!(stack)
        zp = view(Z, :, p)
        ch = tree.children[p]
        nch = length(ch)
        for (idx, c) in enumerate(ch)
            # Pick well-separated tangent directions in T_o H^d_K
            fill!(dir_buf, 0.0)
            nrm2 = 0.0
            for k in 1:dim
                val = randn(rng)
                dir_buf[k + 1] = val
                nrm2 += val * val
            end
            # Push siblings apart on first coordinate if binary
            if nch == 2 && p != r
                # Orthogonalize slightly against incoming direction from grandparent
                gp = tree.parent[p]
                if gp != 0
                    inc = lorentz_log_map(zp, view(Z, :, gp); K = K)
                    inc_o = lorentz_parallel_transport(zp, o, inc; K = K)
                    # Subtract projection so children fan forward away from grandparent
                    inc_n2 = sum(inc_o[k]^2 for k in 2:(dim + 1))
                    if inc_n2 > 1e-18
                        dot_io = sum(dir_buf[k] * inc_o[k] for k in 2:(dim + 1))
                        for k in 2:(dim + 1)
                            dir_buf[k] -= (dot_io / inc_n2) * inc_o[k]
                            # Bias forward away from grandparent + opposite sign per sibling
                            dir_buf[k] -= 0.5 * inc_o[k] / sqrt(inc_n2)
                        end
                    end
                end
            end
            if idx == 2 && nch == 2
                # Reflect first non-zero spatial component relative to sibling 1 for angular spread
                dir_buf[2] = -dir_buf[2]
            end
            nrm = sqrt(max(sum(dir_buf[k]^2 for k in 2:(dim + 1)), 1e-18))
            step_len = scale * max(tree.branch_length[c], 1e-4)
            for k in 2:(dim + 1)
                dir_buf[k] = (dir_buf[k] / nrm) * step_len
            end
            v_p = lorentz_parallel_transport(o, zp, dir_buf; K = K)
            zc = lorentz_exp_map(zp, v_p; K = K)
            lorentz_project!(zc; K = K)
            Z[:, c] .= zc
            push!(stack, c)
        end
    end
    return Z
end

"""Pairwise Lorentz geodesic distance matrix `D_ij = d_L(Z[:, i], Z[:, j])`."""
function lorentz_distance_matrix(Z::AbstractMatrix{Float64}; K::Float64 = 1.0)::Matrix{Float64}
    n = size(Z, 2)
    D = zeros(Float64, n, n)
    @inbounds for j in 1:n
        zj = view(Z, :, j)
        for i in (j + 1):n
            d = lorentz_dist_exact(view(Z, :, i), zj; K = K)
            D[i, j] = d
            D[j, i] = d
        end
    end
    return D
end

"""Decode an `UnrootedTree` from tip coordinates `Z ∈ H^dim_K` via Neighbor-Joining on Lorentz distances."""
function decode_lorentz_tree(Z::AbstractMatrix{Float64}, tip_labels::Vector{String}; K::Float64 = 1.0)::UnrootedTree
    D = lorentz_distance_matrix(Z; K = K)
    return neighbor_joining(D, tip_labels)
end

"""Decode a dated `TimeTree` from tip coordinates `Z ∈ H^dim_K` via Lorentz NJ + root-to-tip dating."""
function decode_lorentz_timetree(
    Z::AbstractMatrix{Float64},
    tip_labels::Vector{String},
    tip_dates::AbstractVector{<:Real};
    K::Float64 = 1.0
)::TimeTree
    ut = decode_lorentz_tree(Z, tip_labels; K = K)
    return date_unrooted_tree(ut, tip_dates)
end
