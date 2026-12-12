# ==============================================================================
# src/models/substitution/discrete_trait.jl
# J5b: Discrete-Trait Phylogeography & Host-Jump Models (Lemey et al. 2009)
# - DiscreteTraitAlphabet (arbitrary K >= 2 named states + missing data "?")
# - discrete_trait_alignment (1-site SiteAlignment{DiscreteTraitAlphabet})
# - DiscreteTraitModel (symmetric reversible & asymmetric non-reversible CTMC,
#   normalized to unit expected rate matching BEAST <generalSubstitutionModel>)
# - Exact marginal ancestral_state_probabilities & joint sample_ancestral_states
# ==============================================================================

"""
    DiscreteTraitAlphabet(states::AbstractVector{<:AbstractString}) <: AbstractAlphabet

Arbitrary `K >= 2`-state discrete character alphabet for phylogeography,
host-jump, or morphological trait models (e.g. `["Avian", "Cattle", "Human"]`
or `["Guinea", "Liberia", "SierraLeone"]`). Missing/ambiguous values (`"?"`,
`"-"`, `""`, `"NA"`, `"N"`) map to all-1 tip partial likelihoods.
"""
struct DiscreteTraitAlphabet <: AbstractAlphabet
    states::Vector{String}
    state_map::Dict{String, Int}
    upper_map::Dict{String, Int}
    function DiscreteTraitAlphabet(states::AbstractVector{<:AbstractString})
        st = String.(states)
        length(st) >= 2 || error("DiscreteTraitAlphabet requires at least 2 states, got $(length(st))")
        length(unique(st)) == length(st) || error("DiscreteTraitAlphabet states must be unique")
        sm = Dict{String, Int}(s => i for (i, s) in enumerate(st))
        um = Dict{String, Int}(uppercase(s) => i for (i, s) in enumerate(st))
        return new(st, sm, um)
    end
end

nstates(a::DiscreteTraitAlphabet) = length(a.states)
symbols(a::DiscreteTraitAlphabet) = a.states

@inline function state_index(a::DiscreteTraitAlphabet, sym::AbstractString)::Int
    idx = get(a.state_map, sym, 0)
    idx != 0 && return idx
    return get(a.upper_map, uppercase(sym), 0)
end
state_index(a::DiscreteTraitAlphabet, sym::AbstractChar) = state_index(a, string(sym))

function fill_tip_likelihood!(dest::AbstractVector{Float64}, a::DiscreteTraitAlphabet, sym::AbstractString)
    K = length(a.states)
    idx = state_index(a, sym)
    if idx != 0
        @inbounds for s in 1:K
            dest[s] = (s == idx) ? 1.0 : 0.0
        end
    else
        # Missing / unknown / ambiguous trait ("?", "-", "", "NA", etc.) -> all 1s
        @inbounds for s in 1:K
            dest[s] = 1.0
        end
    end
    return dest
end
fill_tip_likelihood!(dest::AbstractVector{Float64}, a::DiscreteTraitAlphabet, sym::AbstractChar) =
    fill_tip_likelihood!(dest, a, string(sym))

"""
    discrete_trait_alignment(taxa::AbstractVector{<:AbstractString},
                             traits::AbstractVector{<:AbstractString},
                             alphabet::Union{Nothing, DiscreteTraitAlphabet} = nothing) -> SiteAlignment{DiscreteTraitAlphabet}

Build a 1-site `SiteAlignment{DiscreteTraitAlphabet}` associating each taxon with
a discrete trait state (supporting multi-character names such as `"Avian"`,
`"Cattle"`, `"SierraLeone"`, and missing values `"?"`, `"-"`, `""`, `"NA"`).
"""
function discrete_trait_alignment(
    taxa::AbstractVector{<:AbstractString},
    traits::AbstractVector{<:AbstractString},
    alphabet::Union{Nothing, DiscreteTraitAlphabet} = nothing
)
    nt = length(taxa)
    length(traits) == nt || error("Length of traits ($(length(traits))) != length of taxa ($nt)")
    nt > 0 || error("discrete_trait_alignment requires at least 1 taxon")
    tx = String.(taxa)
    tr = String.(traits)
    alpha = if alphabet === nothing
        missing_set = Set(["?", "-", "", "NA", "N", "UNKNOWN"])
        uniq = sort(unique([t for t in tr if !(uppercase(t) in missing_set)]))
        DiscreteTraitAlphabet(uniq)
    else
        alphabet
    end
    K = nstates(alpha)
    tip_partials = [Matrix{Float64}(undef, K, 1) for _ in 1:nt]
    tip_states = Matrix{Int}(undef, 1, nt)
    for t in 1:nt
        tip_states[1, t] = state_index(alpha, tr[t])
        fill_tip_likelihood!(view(tip_partials[t], :, 1), alpha, tr[t])
    end
    pats = SitePatterns{DiscreteTraitAlphabet}(
        alpha, copy(tx), 1, 1, [1], [1], tip_partials, tip_states
    )
    return SiteAlignment{DiscreteTraitAlphabet}(alpha, tx, tr, pats)
end

# Compute stationary distribution π solving π' Q = 0, sum(π) = 1
function _stationary_distribution(Q::Matrix{Float64})::Vector{Float64}
    K = size(Q, 1)
    # Solve [Q'; 1'] * pi = [0; 1] in least squares / linear solve (replace last row of Q' by 1s)
    A = Matrix{Float64}(Q')
    A[K, :] .= 1.0
    b = zeros(Float64, K)
    b[K] = 1.0
    pi_v = A \ b
    @inbounds for i in 1:K
        pi_v[i] = max(pi_v[i], 1e-12)
    end
    pi_v ./= sum(pi_v)
    return pi_v
end

function _is_undirected_connected(S::Matrix{Float64})::Bool
    K = size(S, 1)
    K <= 1 && return true
    visited = falses(K)
    stack = Int[1]
    visited[1] = true
    nvis = 1
    @inbounds while !isempty(stack)
        u = pop!(stack)
        for v in 1:K
            if !visited[v] && (S[u, v] > 0.0 || S[v, u] > 0.0)
                visited[v] = true
                nvis += 1
                push!(stack, v)
            end
        end
    end
    return nvis == K
end

"""
    DiscreteTraitModel(rates::AbstractVector{<:Real},
                       freqs::Union{Nothing, AbstractVector{<:Real}} = nothing;
                       alphabet::DiscreteTraitAlphabet,
                       symmetric::Bool = true,
                       normalize::Bool = true,
                       indicators::Union{Nothing, AbstractVector{<:Real}} = nothing,
                       check_connected::Bool = true) <: AbstractSubstitutionModel

Discrete-trait CTMC model for phylogeography and host-jump inference
(Lemey et al. 2009, *PLoS Comput Biol*), matching BEAST `<generalSubstitutionModel>`:
- `symmetric = true` (default): `K*(K-1)÷2` upper-triangular exchangeability rates
  `(1,2), (1,3), ..., (K-1,K)` with equilibrium frequencies `freqs` (default uniform
  `1/K`), reversible eigendecomposition `ReversibleEigenCache`.
- `symmetric = false`: `K*(K-1)` off-diagonal transition rates in row-major order
  `(1,2), (1,3), ..., (1,K), (2,1), ..., (K,K-1)` with exact stationary distribution
  `π' Q = 0` (or user-supplied root `freqs` when `freqs !== nothing`) and exact
  matrix exponential `P(t) = exp(Q t)`.
- Optional `indicators` (`0`/`1` vector matching `rates` length) enables **BSSVS**
  (Bayesian Stochastic Search Variable Selection, Lemey et al. 2009): routes with
  `indicators[e] == 0` are masked off (`r_eff[e] = 0`). When `check_connected = true`
  on symmetric models, disconnected graphs mark `is_valid = false` (yielding `-Inf`
  likelihood, matching BEAST `SVSGeneralSubstitutionModel-connectedness`).
- When `normalize = true` (default), `Q` is scaled so `-sum(π_i Q_{ii}) == 1.0`.
"""
struct DiscreteTraitModel <: AbstractSubstitutionModel
    alpha::DiscreteTraitAlphabet
    symmetric::Bool
    rates::Vector{Float64}
    indicators::Union{Nothing, Vector{Float64}}
    pi::Vector{Float64}
    Q::Matrix{Float64}
    cache::Union{Nothing, ReversibleEigenCache}
    is_valid::Bool
    function DiscreteTraitModel(
        rates::AbstractVector{<:Real},
        freqs::Union{Nothing, AbstractVector{<:Real}} = nothing;
        alphabet::DiscreteTraitAlphabet,
        symmetric::Bool = true,
        normalize::Bool = true,
        indicators::Union{Nothing, AbstractVector{<:Real}} = nothing,
        check_connected::Bool = true
    )
        K = nstates(alphabet)
        r_raw = Float64.(rates)
        all(>=(0.0), r_raw) || error("DiscreteTraitModel rates must be >= 0")

        ind_vec = indicators === nothing ? nothing : Float64.(indicators)
        if ind_vec !== nothing
            length(ind_vec) == length(r_raw) || error("indicators length ($(length(ind_vec))) != rates length ($(length(r_raw)))")
        end
        r = ind_vec === nothing ? r_raw : [ind_vec[e] > 0.5 ? r_raw[e] : 0.0 for e in eachindex(r_raw)]

        if symmetric
            n_exp = (K * (K - 1)) ÷ 2
            length(r) == n_exp || error("Symmetric DiscreteTraitModel for K=$K requires $n_exp rates, got $(length(r))")
            pi_v = freqs === nothing ? fill(1.0 / K, K) : Float64.(freqs)
            length(pi_v) == K || error("freqs length ($(length(pi_v))) != K ($K)")
            S = zeros(Float64, K, K)
            idx = 1
            @inbounds for i in 1:(K - 1), j in (i + 1):K
                S[i, j] = r[idx]
                S[j, i] = r[idx]
                idx += 1
            end
            valid = any(>(0.0), r) && (!check_connected || _is_undirected_connected(S))
            ec = build_reversible_cache(S, pi_v; normalize = normalize)
            return new(alphabet, true, r_raw, ind_vec, ec.pi, ec.Q, ec, valid)
        else
            n_exp = K * (K - 1)
            length(r) == n_exp || error("Asymmetric DiscreteTraitModel for K=$K requires $n_exp rates, got $(length(r))")
            Q = zeros(Float64, K, K)
            w_f = freqs === nothing ? ones(Float64, K) : (Float64.(freqs) ./ sum(Float64.(freqs)))
            length(w_f) == K || error("freqs length ($(length(w_f))) != K ($K)")
            idx = 1
            @inbounds for i in 1:K
                row_s = 0.0
                for j in 1:K
                    if i != j
                        val = r[idx] * w_f[j]
                        Q[i, j] = val
                        row_s += val
                        idx += 1
                    end
                end
                Q[i, i] = -row_s
            end
            pi_root = freqs === nothing ? _stationary_distribution(Q) : w_f
            mu = 0.0
            @inbounds for i in 1:K
                mu -= pi_root[i] * Q[i, i]
            end
            valid = mu > 0.0
            if normalize && mu > 0.0
                Q ./= mu
            end
            return new(alphabet, false, r_raw, ind_vec, pi_root, Q, nothing, valid)
        end
    end
end

alphabet(m::DiscreteTraitModel) = m.alpha
frequencies(m::DiscreteTraitModel) = m.pi
rate_matrix(m::DiscreteTraitModel) = m.Q
eigen_cache(m::DiscreteTraitModel) = m.cache === nothing ? error("Asymmetric DiscreteTraitModel is non-reversible") : m.cache

function transition_matrix!(P::AbstractMatrix{Float64}, m::DiscreteTraitModel, t::Real)
    if !m.is_valid
        fill!(P, 0.0)
        return P
    end
    if m.cache !== nothing
        return transition_matrix!(P, m.cache, t)
    end
    tf = Float64(t)
    K = size(m.Q, 1)
    if tf == 0.0
        fill!(P, 0.0)
        @inbounds for i in 1:K; P[i, i] = 1.0; end
        return P
    end
    E = exp(m.Q .* tf)
    @inbounds for j in 1:K, i in 1:K
        v = E[i, j]
        P[i, j] = v < 0.0 ? 0.0 : v
    end
    return P
end

function transition_and_derivative!(P::AbstractMatrix{Float64}, dP::AbstractMatrix{Float64}, m::DiscreteTraitModel, t::Real)
    if !m.is_valid
        fill!(P, 0.0); fill!(dP, 0.0)
        return P, dP
    end
    if m.cache !== nothing
        return transition_and_derivative!(P, dP, m.cache, t)
    end
    transition_matrix!(P, m, t)
    mul!(dP, m.Q, P)
    return P, dP
end

# ------------------------------------------------------------------------------
# K1: BSSVS Indicator Prior & Bayes Factor Summary (Lemey et al. 2009)
# ------------------------------------------------------------------------------

"""
    BSSVSIndicatorPrior(n_routes::Int; prob = nothing, poisson_mean = log(2.0),
                        offset = 0, min_active = 1) <: DiscreteMultivariateDistribution

Prior over binary BSSVS route indicators `δ ∈ {0, 1}^{n_routes}`:
- If `prob !== nothing`: independent `Bernoulli(prob)` on each indicator, truncated
  to `sum(δ) >= min_active`.
- Otherwise (default, matching Lemey et al. 2009 / BEAST X): truncated Poisson prior
  on active route count `S = sum(δ)` with `S - offset ~ Poisson(poisson_mean)` for
  `max(min_active, offset) <= S <= n_routes` (divided by `binomial(n_routes, S)` when
  `uniform_over_configs = true`, or matching BEAST `<poissonPrior>` directly when
  `uniform_over_configs = false`).
"""
struct BSSVSIndicatorPrior <: DiscreteMultivariateDistribution
    n_routes::Int
    prob::Union{Nothing, Float64}
    poisson_mean::Float64
    offset::Int
    min_active::Int
    uniform_over_configs::Bool
    log_norm::Float64
    function BSSVSIndicatorPrior(
        n_routes::Int;
        prob::Union{Nothing, Real} = nothing,
        poisson_mean::Real = log(2.0),
        offset::Int = 0,
        min_active::Int = 1,
        uniform_over_configs::Bool = false
    )
        n_routes >= 1 || error("n_routes must be >= 1")
        lo = max(min_active, offset)
        lo <= n_routes || error("min_active/offset ($lo) > n_routes ($n_routes)")
        p_opt = prob === nothing ? nothing : Float64(prob)
        if p_opt !== nothing
            (0.0 < p_opt < 1.0) || error("prob must be in (0, 1)")
            # Exact log normalizing constant over configurations with S >= min_active
            lterms = [log(binomial(big(n_routes), s)) + s * log(p_opt) + (n_routes - s) * log(1.0 - p_opt) for s in min_active:n_routes]
            ln = logsumexp(Float64.(lterms))
            return new(n_routes, p_opt, Float64(poisson_mean), offset, min_active, uniform_over_configs, ln)
        else
            lam = Float64(poisson_mean)
            lam > 0.0 || error("poisson_mean must be > 0")
            lterms = Float64[]
            for s in lo:n_routes
                k = s - offset
                lp_s = k * log(lam) - lam - loggamma(k + 1.0)
                if !uniform_over_configs
                    # BEAST puts poisson prior directly on sum(δ) -> total mass over configs sums C(R, s) * exp(lp_s)
                    push!(lterms, lp_s + log(Float64(binomial(big(n_routes), s))))
                else
                    push!(lterms, lp_s)
                end
            end
            ln = logsumexp(lterms)
            return new(n_routes, nothing, lam, offset, min_active, uniform_over_configs, ln)
        end
    end
end

Base.length(d::BSSVSIndicatorPrior) = d.n_routes

function Distributions._logpdf(d::BSSVSIndicatorPrior, x::AbstractVector{<:Real})
    length(x) == d.n_routes || return -Inf
    s = 0
    @inbounds for v in x
        if v == 0.0
            continue
        elseif v == 1.0
            s += 1
        else
            return -Inf
        end
    end
    lo = max(d.min_active, d.prob === nothing ? d.offset : 0)
    (s >= lo && s <= d.n_routes) || return -Inf
    if d.prob !== nothing
        p = d.prob::Float64
        return s * log(p) + (d.n_routes - s) * log(1.0 - p) - d.log_norm
    else
        k = s - d.offset
        lp_s = k * log(d.poisson_mean) - d.poisson_mean - loggamma(k + 1.0)
        if d.uniform_over_configs
            lp_s -= log(Float64(binomial(big(d.n_routes), s)))
        end
        return lp_s - d.log_norm
    end
end

Distributions.logpdf(d::BSSVSIndicatorPrior, x::AbstractVector{<:Real}) = Distributions._logpdf(d, x)

"""
    bssvs_prior_inclusion_prob(d::BSSVSIndicatorPrior) -> Float64

Exact marginal prior inclusion probability `q = P(δ_e = 1)` for a single route
under `d` (used in Lemey et al. 2009 Bayes Factor computation).
"""
function bssvs_prior_inclusion_prob(d::BSSVSIndicatorPrior)::Float64
    R = d.n_routes
    lo = max(d.min_active, d.prob === nothing ? d.offset : 0)
    num = 0.0
    den = 0.0
    for s in lo:R
        log_c = log(Float64(binomial(big(R), s)))
        lp = if d.prob !== nothing
            p = d.prob::Float64
            log_c + s * log(p) + (R - s) * log(1.0 - p) - d.log_norm
        else
            k = s - d.offset
            lp_s = k * log(d.poisson_mean) - d.poisson_mean - loggamma(k + 1.0)
            (d.uniform_over_configs ? lp_s : (lp_s + log_c)) - d.log_norm
        end
        w = exp(lp)
        num += (s / R) * w
        den += w
    end
    return clamp(num / den, 1e-12, 1.0 - 1e-12)
end

"""
    bssvs_bayes_factors(samples::AbstractVector, prior::BSSVSIndicatorPrior) -> NamedTuple

Compute posterior inclusion probabilities `pip[e]` and exact Lemey et al. (2009)
Bayes Factors `bf[e] = (pip[e] / (1 - pip[e])) / (q / (1 - q))` from posterior
samples of binary indicator vectors.
"""
function bssvs_bayes_factors(samples::AbstractVector, prior::BSSVSIndicatorPrior)
    ns = length(samples)
    ns > 0 || error("samples must be non-empty")
    R = prior.n_routes
    pip = zeros(Float64, R)
    for s in samples
        @inbounds for e in 1:R
            pip[e] += (s[e] > 0.5 ? 1.0 : 0.0)
        end
    end
    pip ./= ns
    q = bssvs_prior_inclusion_prob(prior)
    prior_odds = q / (1.0 - q)
    bf = Vector{Float64}(undef, R)
    @inbounds for e in 1:R
        pe = clamp(pip[e], 1.0 / (2.0 * ns + 2.0), 1.0 - 1.0 / (2.0 * ns + 2.0))
        bf[e] = (pe / (1.0 - pe)) / prior_odds
    end
    return (pip = pip, prior_prob = q, bf = bf)
end

# ------------------------------------------------------------------------------
# Exact Ancestral State Reconstruction & Joint Stochastic Sampling (1-site trait)
# ------------------------------------------------------------------------------

"""
    ancestral_state_probabilities(tree::TimeTree, aln::SiteAlignment,
                                  sub_model::AbstractSubstitutionModel,
                                  clock::AbstractClockModel = NoClock();
                                  site::Int = 1) -> Matrix{Float64}

Compute exact marginal posterior ancestral state probabilities
`P(X_u = s | tip_states, tree, sub_model, clock)` as a `(K × ntotal)` matrix
across all nodes `u = 1:ntotal` (tips + internal nodes + root) via Felsenstein
downward + preorder upward message passing.
"""
function ancestral_state_probabilities(
    tree::TimeTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel,
    clock::AbstractClockModel = NoClock();
    site::Int = 1
)::Matrix{Float64}
    K = nstates(sub_model)
    nstates(aln) == K || error("Alignment states ($(nstates(aln))) != model states ($K)")
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    pid = aln.patterns.site_to_pattern[site]
    taxa_map = Dict(t => i for (i, t) in enumerate(aln.taxa))

    subs = branch_substitutions(clock, tree)
    P_list = [Matrix{Float64}(undef, K, K) for _ in 1:ntot]
    r = root_node(tree)
    for u in 1:ntot
        u == r && continue
        transition_matrix!(P_list[u], sub_model, subs[u])
    end

    # Downward partials L[s, u] and child messages M[s, v] = (P_v * L[:, v])[s]
    L = zeros(Float64, K, ntot)
    M = zeros(Float64, K, ntot)
    for u in 1:nt
        aln_idx = taxa_map[tree.tip_labels[u]]
        @inbounds for s in 1:K
            L[s, u] = aln.patterns.tip_partials[aln_idx][s, pid]
        end
    end
    for u in postorder_nodes(tree)
        u <= nt && continue
        @inbounds for s in 1:K; L[s, u] = 1.0; end
        for v in tree.children[u]
            mul!(view(M, :, v), P_list[v], view(L, :, v))
            @inbounds for s in 1:K
                L[s, u] *= M[s, v]
            end
        end
        mmax = maximum(view(L, :, u))
        if mmax > 0.0 && mmax < 1e-20
            L[:, u] ./= mmax
        end
    end

    # Upward partials U[s, u]: P(data outside subtree(u), X_u = s)
    U = zeros(Float64, K, ntot)
    pi_r = frequencies(sub_model)
    @inbounds for s in 1:K
        U[s, r] = pi_r[s]
    end
    q_tmp = zeros(Float64, K)
    for u in preorder_nodes(tree)
        ch = tree.children[u]
        isempty(ch) && continue
        for v in ch
            # q_tmp[s] = U[s, u] * prod_{w in ch, w != v} M[s, w]
            @inbounds for s in 1:K
                qv = U[s, u]
                for w in ch
                    w == v && continue
                    qv *= M[s, w]
                end
                q_tmp[s] = qv
            end
            # U[:, v] = P_v' * q_tmp
            mul!(view(U, :, v), transpose(P_list[v]), q_tmp)
            mmax = maximum(view(U, :, v))
            if mmax > 0.0 && mmax < 1e-20
                U[:, v] ./= mmax
            end
        end
    end

    # Marginal posterior P(X_u = s | data) ∝ U[s, u] * L[s, u]
    post = zeros(Float64, K, ntot)
    @inbounds for u in 1:ntot
        tot = 0.0
        for s in 1:K
            val = U[s, u] * L[s, u]
            post[s, u] = val
            tot += val
        end
        if tot > 0.0
            for s in 1:K
                post[s, u] /= tot
            end
        end
    end
    return post
end

"""
    sample_ancestral_states(tree::TimeTree, aln::SiteAlignment,
                            sub_model::AbstractSubstitutionModel,
                            clock::AbstractClockModel = NoClock();
                            site::Int = 1, rng::AbstractRNG = Random.default_rng()) -> Vector{Int}

Draw an exact joint sample `(X_1, ..., X_{ntotal})` from the conditional posterior
distribution `P(X | tip_states, tree, sub_model, clock)` via Felsenstein downward
pruning followed by exact root-to-tip conditional preorder sampling.
"""
function sample_ancestral_states(
    tree::TimeTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel,
    clock::AbstractClockModel = NoClock();
    site::Int = 1,
    rng::AbstractRNG = Random.default_rng()
)::Vector{Int}
    K = nstates(sub_model)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    pid = aln.patterns.site_to_pattern[site]
    taxa_map = Dict(t => i for (i, t) in enumerate(aln.taxa))

    subs = branch_substitutions(clock, tree)
    P_list = [Matrix{Float64}(undef, K, K) for _ in 1:ntot]
    r = root_node(tree)
    for u in 1:ntot
        u == r && continue
        transition_matrix!(P_list[u], sub_model, subs[u])
    end

    L = zeros(Float64, K, ntot)
    M_tmp = zeros(Float64, K)
    for u in 1:nt
        aln_idx = taxa_map[tree.tip_labels[u]]
        @inbounds for s in 1:K
            L[s, u] = aln.patterns.tip_partials[aln_idx][s, pid]
        end
    end
    for u in postorder_nodes(tree)
        u <= nt && continue
        @inbounds for s in 1:K; L[s, u] = 1.0; end
        for v in tree.children[u]
            mul!(M_tmp, P_list[v], view(L, :, v))
            @inbounds for s in 1:K
                L[s, u] *= M_tmp[s]
            end
        end
        mmax = maximum(view(L, :, u))
        if mmax > 0.0 && mmax < 1e-20
            L[:, u] ./= mmax
        end
    end

    states = zeros(Int, ntot)
    probs = zeros(Float64, K)
    pi_r = frequencies(sub_model)

    @inline function _cat_draw(pvec::Vector{Float64})
        tot = sum(pvec)
        u = rand(rng) * tot
        acc = 0.0
        for s in 1:K
            acc += pvec[s]
            u <= acc && return s
        end
        return K
    end

    for u in preorder_nodes(tree)
        if u == r
            @inbounds for s in 1:K
                probs[s] = pi_r[s] * L[s, r]
            end
        else
            p_st = states[tree.parent[u]]
            Pv = P_list[u]
            @inbounds for s in 1:K
                probs[s] = Pv[p_st, s] * L[s, u]
            end
        end
        states[u] = _cat_draw(probs)
    end
    return states
end

# ------------------------------------------------------------------------------
# K1: Exact Analytical Markov Jumps & Waiting-Time Rewards (Minin & Suchard 2008)
# Uses the exact Van Loan (1978) block-triangular adjoint identity:
#   exp(s_v * [Q  A_v'; 0  Q]) = [P_v  G_v; 0  P_v]
# yielding ALL K^2 expected jump counts E[N_{ij}(v) | data] = Q[i,j] * G_v[j,i]
# and ALL K expected waiting-time rewards E[R_i(v) | data] = G_v[i,i] / r_v
# in ONE single 2K x 2K matrix exponential per branch (valid for symmetric,
# asymmetric, and BSSVS reducible rate matrices!).
# ------------------------------------------------------------------------------

"""
    expected_markov_jumps_and_rewards(tree::TimeTree, aln::SiteAlignment,
                                      sub_model::AbstractSubstitutionModel,
                                      clock::AbstractClockModel = NoClock();
                                      site::Int = 1) -> NamedTuple

Compute exact posterior expected Markov jump counts `jumps[i, j] = E[N_{i->j} | data]`
(off-diagonal `i != j`, summed over the entire tree) and exact posterior expected
Markov rewards `rewards_time[i]` (in tree time units, summing to `tree_length(tree)`)
and `rewards_subs[i]` (in expected substitutions) using the Van Loan adjoint
formulation of Minin & Suchard (2008). Works identically for symmetric reversible,
asymmetric non-reversible, and BSSVS indicator-masked models.
"""
function expected_markov_jumps_and_rewards(
    tree::TimeTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel,
    clock::AbstractClockModel = NoClock();
    site::Int = 1
)
    K = nstates(sub_model)
    nstates(aln) == K || error("Alignment states ($(nstates(aln))) != model states ($K)")
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    pid = aln.patterns.site_to_pattern[site]
    taxa_map = Dict(t => i for (i, t) in enumerate(aln.taxa))
    Q = rate_matrix(sub_model)
    r = root_node(tree)

    subs = branch_substitutions(clock, tree)
    P_list = [Matrix{Float64}(undef, K, K) for _ in 1:ntot]
    for u in 1:ntot
        u == r && continue
        transition_matrix!(P_list[u], sub_model, subs[u])
    end

    # Downward partials L and child messages M
    L = zeros(Float64, K, ntot)
    M = zeros(Float64, K, ntot)
    for u in 1:nt
        aln_idx = taxa_map[tree.tip_labels[u]]
        @inbounds for s in 1:K
            L[s, u] = aln.patterns.tip_partials[aln_idx][s, pid]
        end
    end
    for u in postorder_nodes(tree)
        u <= nt && continue
        @inbounds for s in 1:K; L[s, u] = 1.0; end
        for v in tree.children[u]
            mul!(view(M, :, v), P_list[v], view(L, :, v))
            @inbounds for s in 1:K
                L[s, u] *= M[s, v]
            end
        end
        mmax = maximum(view(L, :, u))
        if mmax > 0.0 && mmax < 1e-20
            L[:, u] ./= mmax
        end
    end

    # Upward partials U
    U = zeros(Float64, K, ntot)
    pi_r = frequencies(sub_model)
    @inbounds for s in 1:K
        U[s, r] = pi_r[s]
    end
    q_tmp = zeros(Float64, K)
    jumps_tot = zeros(Float64, K, K)
    rewards_subs = zeros(Float64, K)
    rewards_time = zeros(Float64, K)
    B = zeros(Float64, 2K, 2K)
    A_T = zeros(Float64, K, K)

    for u in preorder_nodes(tree)
        ch = tree.children[u]
        isempty(ch) && continue
        for v in ch
            # Parent environment excluding branch v: q_tmp[a] = U[a, u] * prod_{w != v} M[a, w]
            @inbounds for a in 1:K
                qv = U[a, u]
                for w in ch
                    w == v && continue
                    qv *= M[a, w]
                end
                q_tmp[a] = qv
            end
            Pv = P_list[v]
            # Propagate upward partial to child v
            mul!(view(U, :, v), transpose(Pv), q_tmp)
            mmax = maximum(view(U, :, v))
            if mmax > 0.0 && mmax < 1e-20
                U[:, v] ./= mmax
            end

            sv = subs[v]
            bl_v = tree.branch_length[v]
            if sv <= 0.0 && bl_v <= 0.0
                continue
            end

            # Normalizing constant Z_v = sum_{a, b} q_tmp[a] * Pv[a, b] * L[b, v]
            Z_v = 0.0
            @inbounds for b in 1:K
                lb = L[b, v]
                lb == 0.0 && continue
                for a in 1:K
                    Z_v += q_tmp[a] * Pv[a, b] * lb
                end
            end
            Z_v > 0.0 || continue
            inv_Z = 1.0 / Z_v

            if sv == 0.0
                # Zero substitution length but positive calendar time: stays in endpoint state
                @inbounds for a in 1:K
                    rewards_time[a] += q_tmp[a] * L[a, v] * inv_Z * bl_v
                end
                continue
            end

            # A_v[a, b] = W_v[a, b] / Pv[a, b] = q_tmp[a] * L[b, v] / Z_v (independent of dividing by Pv!)
            # Note: A_T[b, a] = A_v[a, b] = q_tmp[a] * L[b, v] * inv_Z!
            @inbounds for a in 1:K, b in 1:K
                A_T[b, a] = q_tmp[a] * L[b, v] * inv_Z
            end

            # Build 2K x 2K Van Loan block matrix: s_v * [Q  A_T; 0  Q]
            fill!(B, 0.0)
            @inbounds for j in 1:K, i in 1:K
                sQ = sv * Q[i, j]
                B[i, j] = sQ
                B[K + i, K + j] = sQ
                B[i, K + j] = sv * A_T[i, j]
            end
            E = exp(B)
            # Upper-right block G_v = E[1:K, (K+1):2K]:
            #   E[N_{i->j}(v) | data] = Q[i, j] * G_v[j, i]  (i != j)
            #   E[R_i(v) | data]      = G_v[i, i]  (in substitutions; * (bl_v / sv) in time units)
            time_scale = bl_v / sv
            @inbounds for i in 1:K
                gii = max(0.0, E[i, K + i])
                rewards_subs[i] += gii
                rewards_time[i] += gii * time_scale
                for j in 1:K
                    if i != j && Q[i, j] > 0.0
                        jumps_tot[i, j] += max(0.0, Q[i, j] * E[j, K + i])
                    end
                end
            end
        end
    end

    return (
        jumps = jumps_tot,
        total_jumps = sum(jumps_tot),
        rewards_time = rewards_time,
        rewards_subs = rewards_subs
    )
end
