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

"""
    DiscreteTraitModel(rates::AbstractVector{<:Real},
                       freqs::Union{Nothing, AbstractVector{<:Real}} = nothing;
                       alphabet::DiscreteTraitAlphabet,
                       symmetric::Bool = true,
                       normalize::Bool = true) <: AbstractSubstitutionModel

Discrete-trait CTMC model for phylogeography and host-jump inference
(Lemey et al. 2009, *PLoS Comput Biol*), matching BEAST `<generalSubstitutionModel>`:
- `symmetric = true` (default): `K*(K-1)÷2` upper-triangular exchangeability rates
  `(1,2), (1,3), ..., (K-1,K)` with equilibrium frequencies `freqs` (default uniform
  `1/K`), reversible eigendecomposition `ReversibleEigenCache`.
- `symmetric = false`: `K*(K-1)` off-diagonal transition rates in row-major order
  `(1,2), (1,3), ..., (1,K), (2,1), ..., (K,K-1)` with exact stationary distribution
  `π' Q = 0` (or user-supplied root `freqs` when `freqs !== nothing`) and exact
  matrix exponential `P(t) = exp(Q t)`.
- When `normalize = true` (default), `Q` is scaled so `-sum(π_i Q_{ii}) == 1.0`.
"""
struct DiscreteTraitModel <: AbstractSubstitutionModel
    alpha::DiscreteTraitAlphabet
    symmetric::Bool
    rates::Vector{Float64}
    pi::Vector{Float64}
    Q::Matrix{Float64}
    cache::Union{Nothing, ReversibleEigenCache}
    function DiscreteTraitModel(
        rates::AbstractVector{<:Real},
        freqs::Union{Nothing, AbstractVector{<:Real}} = nothing;
        alphabet::DiscreteTraitAlphabet,
        symmetric::Bool = true,
        normalize::Bool = true
    )
        K = nstates(alphabet)
        r = Float64.(rates)
        all(>=(0.0), r) || error("DiscreteTraitModel rates must be >= 0")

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
            ec = build_reversible_cache(S, pi_v; normalize = normalize)
            return new(alphabet, true, r, ec.pi, ec.Q, ec)
        else
            n_exp = K * (K - 1)
            length(r) == n_exp || error("Asymmetric DiscreteTraitModel for K=$K requires $n_exp rates, got $(length(r))")
            Q = zeros(Float64, K, K)
            # Optional frequency weighting matching BEAST <generalSubstitutionModel>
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
            if normalize
                mu = 0.0
                @inbounds for i in 1:K
                    mu -= pi_root[i] * Q[i, i]
                end
                if mu > 0.0
                    Q ./= mu
                end
            end
            return new(alphabet, false, r, pi_root, Q, nothing)
        end
    end
end

alphabet(m::DiscreteTraitModel) = m.alpha
frequencies(m::DiscreteTraitModel) = m.pi
rate_matrix(m::DiscreteTraitModel) = m.Q
eigen_cache(m::DiscreteTraitModel) = m.cache === nothing ? error("Asymmetric DiscreteTraitModel is non-reversible") : m.cache

function transition_matrix!(P::AbstractMatrix{Float64}, m::DiscreteTraitModel, t::Real)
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
    if m.cache !== nothing
        return transition_and_derivative!(P, dP, m.cache, t)
    end
    transition_matrix!(P, m, t)
    mul!(dP, m.Q, P)
    return P, dP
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
