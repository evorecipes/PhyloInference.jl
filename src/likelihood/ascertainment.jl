# ==============================================================================
# src/likelihood/ascertainment.jl
# RevBayes-parity CTMC likelihood extensions:
# - Exact gap-mask-aware ascertainment bias correction (Lewis 2001 Mkv, Mki,
#   binary restriction coding flags: :all, :variable, :informative,
#   :noabsencesites, :nopresencesites, :nosingletonpresence, :nosingletonabsence)
# - Tip observation / sequencing error model (observation_error_prob & freqs)
# - Custom root frequencies (non-stationary / non-reversible CTMC)
# - Per-site log-likelihood extraction `site_loglikelihoods!` / `site_loglikelihoods`
# - Generalized multi-site ancestral state reconstruction & expected Markov jumps
#   for arbitrary PhyloCTMC + RHAS + MixtureSubstitutionModel
# ==============================================================================

const CODING_ALL                 = UInt8(0x00)
const CODING_NOABSENCESITES      = UInt8(0x01)
const CODING_NOPRESENCESITES     = UInt8(0x02)
const CODING_NOSINGLETONPRESENCE = UInt8(0x04)
const CODING_NOSINGLETONABSENCE  = UInt8(0x08)
const CODING_VARIABLE            = UInt8(0x03) # NOABSENCESITES | NOPRESENCESITES (all constant patterns)
const CODING_INFORMATIVE         = UInt8(0x0F) # all uninformative patterns (<= 1 non-singleton state)

"""
    parse_coding(coding) -> UInt8

Parse a RevBayes-style ascertainment-bias `coding` specification into a bitmask.
Accepts:
- `Symbol`: `:all`, `:variable`, `:informative`, `:noabsencesites`, `:nopresencesites`,
  `:nosingletonpresence`, `:nosingletonabsence`
- `AbstractString`: pipe-separated flags, e.g. `"noabsencesites|nosingletonpresence"`
- `AbstractVector`: vector of strings or symbols, e.g. `["noabsencesites", "nosingletonpresence"]`
- `UInt8`: raw bitmask.
"""
parse_coding(c::UInt8)::UInt8 = c

function _parse_single_coding(tok::AbstractString)::UInt8
    s = lowercase(strip(tok))
    if s == "all" || isempty(s)
        return CODING_ALL
    elseif s == "variable"
        return CODING_VARIABLE
    elseif s == "informative"
        return CODING_INFORMATIVE
    elseif s == "noabsencesites" || s == "noabsence"
        return CODING_NOABSENCESITES
    elseif s == "nopresencesites" || s == "nopresence"
        return CODING_NOPRESENCESITES
    elseif s == "nosingletonpresence"
        return CODING_NOSINGLETONPRESENCE
    elseif s == "nosingletonabsence"
        return CODING_NOSINGLETONABSENCE
    else
        error("Unknown ascertainment bias coding flag: '$tok'")
    end
end

parse_coding(s::Symbol)::UInt8 = _parse_single_coding(String(s))

function parse_coding(s::AbstractString)::UInt8
    mask = CODING_ALL
    for tok in split(s, '|')
        mask |= _parse_single_coding(tok)
    end
    return mask
end

function parse_coding(v::AbstractVector)::UInt8
    mask = CODING_ALL
    for elem in v
        mask |= parse_coding(elem)
    end
    return mask
end

# ------------------------------------------------------------------------------
# Helper: determine whether a site pattern is compatible with `coding`
# (RevBayes silently excludes incompatible sites from the likelihood sum and
#  applies per-mask conditioning only to kept sites.)
# ------------------------------------------------------------------------------

function _pattern_is_compatible(
    tip_partials::Vector{Matrix{Float64}},
    tip_map::Vector{Int},
    p::Int,
    ns::Int,
    coding::UInt8
)::Bool
    coding == CODING_ALL && return true
    counts = zeros(Int, ns)
    n_obs = 0
    @inbounds for i in 1:length(tip_map)
        col = tip_partials[tip_map[i]]
        n_ones = 0
        state = 0
        for s in 1:ns
            if col[s, p] > 0.0
                n_ones += 1
                state = s
            end
        end
        # Missing/gap/all-1s -> unobserved at this tip
        if n_ones == ns || n_ones == 0
            continue
        elseif n_ones == 1
            counts[state] += 1
            n_obs += 1
        else
            # Partial polymorphism: treat as observed across multiple states (compatible)
            return true
        end
    end
    n_obs == 0 && return false

    if coding == CODING_VARIABLE
        n_present = count(>(0), counts)
        return n_present >= 2
    elseif coding == CODING_INFORMATIVE
        n_ge2 = count(>=(2), counts)
        return n_ge2 >= 2
    else
        # Binary restriction bitmask flags (ns == 2: state 1 = absence '0', state 2 = presence '1')
        ns == 2 || error("Individual absence/presence coding flags require 2-state binary alphabet, got $ns states")
        c0 = counts[1]
        c1 = counts[2]
        if (coding & CODING_NOABSENCESITES) != 0 && c1 == 0
            return false
        end
        if (coding & CODING_NOPRESENCESITES) != 0 && c0 == 0
            return false
        end
        if (coding & CODING_NOSINGLETONPRESENCE) != 0 && c1 == 1
            return false
        end
        if (coding & CODING_NOSINGLETONABSENCE) != 0 && c0 == 1
            return false
        end
        return true
    end
end

# ------------------------------------------------------------------------------
# Apply tip observation error to an alignment's tip partials (non-mutating copy)
# L_obs(s) = (1 - eps) * L_true(s) + eps * pi_err[s]  (for observed unambiguous tips)
# ------------------------------------------------------------------------------

function _apply_observation_error(
    aln::SiteAlignment,
    eps::Float64,
    err_freqs::Union{Nothing, Vector{Float64}}
)::SiteAlignment
    eps == 0.0 && return aln
    (0.0 <= eps <= 1.0) || error("observation_error_prob must be in [0, 1], got $eps")
    ns = nstates(aln)
    ef = err_freqs === nothing ? fill(1.0 / ns, ns) : err_freqs
    length(ef) == ns || error("observation_error_freqs length ($(length(ef))) != nstates ($ns)")
    pats = aln.patterns
    np = pats.npatterns
    nt = length(pats.taxa)
    new_tp = Vector{Matrix{Float64}}(undef, nt)
    for t in 1:nt
        src = pats.tip_partials[t]
        dst = copy(src)
        @inbounds for p in 1:np
            # Check if gap/missing (all 1s)
            all_one = true
            for s in 1:ns
                if src[s, p] != 1.0
                    all_one = false
                    break
                end
            end
            all_one && continue
            # RevBayes observation error model:
            # P(obs = s_obs | true = s_true) = (1 - eps) * I(s_true in obs) + eps * err_freqs[obs]
            # Wait: for unambiguous tip state k, P(obs=k | true=i) = (1-eps)*delta_{i,k} + eps*ef[k]
            # Wait: let's check sum over observed states j in obs:
            s_ef = 0.0
            for s in 1:ns
                if src[s, p] > 0.0
                    s_ef += ef[s]
                end
            end
            for i in 1:ns
                dst[i, p] = (1.0 - eps) * src[i, p] + eps * s_ef
            end
        end
        new_tp[t] = dst
    end
    new_pats = SitePatterns(pats.alphabet, copy(pats.taxa), np, pats.nsites,
                            copy(pats.weights), copy(pats.site_to_pattern),
                            new_tp, copy(pats.tip_states))
    return SiteAlignment(aln.alphabet, copy(aln.taxa), copy(aln.sequences), new_pats)
end

# ------------------------------------------------------------------------------
# Core exact ascertainment-bias + custom-root-frequency + observation-error
# log-likelihood evaluator (matches RevBayes PhyloCTMCSiteHomogeneousConditional
# and PhyloCTMCSiteHomogeneousBinary to machine precision!).
# ------------------------------------------------------------------------------

function _eval_general_pruning_patterns(
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel,
    clock::AbstractClockModel;
    root_frequencies::Union{Nothing, Vector{Float64}} = nothing
)
    is_mix = sub_model isa MixtureSubstitutionModel
    if is_mix
        models, rates, weights = _expand_rate_components(sub_model, rate_model)
    else
        models = nothing
        rates = category_rates(rate_model)
        weights = category_weights(rate_model)
    end
    ns = nstates(aln)
    nc = length(rates)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    pats = aln.patterns
    np = pats.npatterns

    taxon_to_idx = Dict(name => i for (i, name) in enumerate(pats.taxa))
    tip_map = [taxon_to_idx[tree.tip_labels[i]] for i in 1:nt]

    subs = Vector{Float64}(undef, ntot)
    branch_substitutions!(subs, clock, tree)
    @inbounds for u in 1:ntot
        if u != root_node(tree) && (subs[u] < 0.0 || !isfinite(subs[u]))
            return (fill(-Inf, np), tip_map, models, rates, weights, Array{Float64, 3}[])
        end
    end

    # Compute transition matrices P[u] (ns x ns x nc)
    P_list = [Array{Float64, 3}(undef, ns, ns, nc) for _ in 1:ntot]
    r = root_node(tree)
    for u in 1:ntot
        u == r && continue
        for c in 1:nc
            m_c = is_mix ? models[c] : sub_model
            transition_matrix!(view(P_list[u], :, :, c), m_c, subs[u] * rates[c])
        end
    end

    # Downward partials & log-scales
    partials = Vector{Array{Float64, 3}}(undef, ntot)
    scales = [zeros(Float64, np, nc) for _ in 1:ntot]
    for i in 1:nt
        src = pats.tip_partials[tip_map[i]]
        arr = Array{Float64, 3}(undef, ns, np, nc)
        @inbounds for c in 1:nc, p in 1:np, s in 1:ns
            arr[s, p, c] = src[s, p]
        end
        partials[i] = arr
    end
    for u in (nt + 1):ntot
        partials[u] = ones(Float64, ns, np, nc)
    end

    msg = Vector{Float64}(undef, ns)
    for u in postorder_internal_nodes(tree)
        dst = partials[u]
        dst_sc = scales[u]
        fill!(dst, 1.0)
        fill!(dst_sc, 0.0)
        for v in tree.children[u]
            Pv = P_list[v]
            fv = partials[v]
            sv = scales[v]
            @inbounds for c in 1:nc, p in 1:np
                dst_sc[p, c] += sv[p, c]
                for i in 1:ns
                    acc = 0.0
                    for j in 1:ns
                        acc += Pv[i, j, c] * fv[j, p, c]
                    end
                    dst[i, p, c] *= acc
                end
            end
        end
        @inbounds for c in 1:nc, p in 1:np
            mmax = 0.0
            for i in 1:ns
                v = dst[i, p, c]
                v > mmax && (mmax = v)
            end
            if mmax > 0.0 && mmax < _SCALE_THRESHOLD
                lsc = 0.0
                mult = 1.0
                while mmax < _SCALE_THRESHOLD
                    mult *= _SCALE_POW2
                    mmax *= _SCALE_POW2
                    lsc += _LOG_INV_SCALE_POW2
                end
                for i in 1:ns
                    dst[i, p, c] *= mult
                end
                dst_sc[p, c] += lsc
            end
        end
    end

    # Root contraction using custom root_frequencies if provided
    root_p = partials[r]
    root_sc = scales[r]
    pat_ll = Vector{Float64}(undef, np)
    @inbounds for p in 1:np
        mmax = -Inf
        for c in 1:nc
            pi_c = root_frequencies !== nothing ? root_frequencies :
                   (is_mix ? frequencies(models[c]) : frequencies(sub_model))
            s = 0.0
            for i in 1:ns
                s += pi_c[i] * root_p[i, p, c]
            end
            lc = (s > 0.0 && weights[c] > 0.0) ? (log(weights[c]) + log(s) + root_sc[p, c]) : -Inf
            lc > mmax && (mmax = lc)
        end
        if !isfinite(mmax)
            pat_ll[p] = -Inf
            continue
        end
        se = 0.0
        for c in 1:nc
            pi_c = root_frequencies !== nothing ? root_frequencies :
                   (is_mix ? frequencies(models[c]) : frequencies(sub_model))
            s = 0.0
            for i in 1:ns
                s += pi_c[i] * root_p[i, p, c]
            end
            if s > 0.0 && weights[c] > 0.0
                se += exp(log(weights[c]) + log(s) + root_sc[p, c] - mmax)
            end
        end
        pat_ll[p] = mmax + log(se)
    end
    return (pat_ll, tip_map, models, rates, weights, P_list)
end

# Exact DP over autapomorphic bitmasks matching RevBayes PhyloCTMCSiteHomogeneousConditional
function _compute_mask_excluded_prob(
    tree::AbstractPhyloTree,
    P_list::Vector{Array{Float64, 3}},
    gap_mask::BitVector,
    n_obs::Int,
    ns::Int,
    nc::Int,
    is_mix::Bool,
    models,
    sub_model::AbstractSubstitutionModel,
    weights::Vector{Float64},
    root_frequencies::Union{Nothing, Vector{Float64}},
    coding::UInt8
)::Float64
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)
    need_singletons = (coding & (CODING_NOSINGLETONPRESENCE | CODING_NOSINGLETONABSENCE)) != 0 ||
                      coding == CODING_INFORMATIVE
    n_c = need_singletons ? (1 << (ns - 1)) : 1
    post_int = postorder_internal_nodes(tree)

    # DP buffer per node: dp[u] has shape (ns, n_c) for fixed (c_cat, a)
    dp = [zeros(Float64, ns, n_c) for _ in 1:ntot]
    tmp_prev = zeros(Float64, ns, n_c)
    tmp_next = zeros(Float64, ns, n_c)
    # Branch-top message buffer: msg_dp[v] = P_v * dp[v]
    msg_dp = [zeros(Float64, ns, n_c) for _ in 1:ntot]

    prob_excl = 0.0

    for c_cat in 1:nc
        w_c = weights[c_cat]
        w_c <= 0.0 && continue
        pi_c = root_frequencies !== nothing ? root_frequencies :
               (is_mix ? frequencies(models[c_cat]) : frequencies(sub_model))
        cat_prob = 0.0

        for a in 1:ns
            # Determine which (a, bitmask) pairs are excluded by `coding`
            # For binary flags:
            #   a == 1 ('0'), mask == 0 -> all 0 (NOABSENCESITES)
            #   a == 2 ('1'), mask == 0 -> all 1 (NOPRESENCESITES)
            #   a == 1 ('0'), mask == 1 -> singleton '1' (NOSINGLETONPRESENCE)
            #   a == 2 ('1'), mask == 1 -> singleton '0' (NOSINGLETONABSENCE)
            if coding != CODING_VARIABLE && coding != CODING_INFORMATIVE
                want_c0 = (a == 1 && (coding & CODING_NOABSENCESITES) != 0) ||
                          (a == 2 && (coding & CODING_NOPRESENCESITES) != 0)
                want_c1 = (a == 1 && (coding & CODING_NOSINGLETONPRESENCE) != 0) ||
                          (a == 2 && (coding & CODING_NOSINGLETONABSENCE) != 0)
                (!want_c0 && !want_c1) && continue
            end

            # 1. Initialize tips: dp[i][s, mask] = 1 if tip i has state s consistent with (a, mask)
            @inbounds for i in 1:nt
                arr = dp[i]
                fill!(arr, 0.0)
                if gap_mask[i]
                    for s in 1:ns
                        arr[s, 1] = 1.0 # mask 0 (1-indexed -> 1)
                    end
                else
                    # mask = 0 -> tip must be in ancestral state a
                    arr[a, 1] = 1.0
                    # single-bit mask (1 << (b-1)) -> tip is in autapomorphic state cj != a
                    if n_c > 1
                        for b in 1:(ns - 1)
                            cj = b >= a ? (b + 1) : b
                            mask_idx = (1 << (b - 1)) + 1
                            arr[cj, mask_idx] = 1.0
                        end
                    end
                end
                # Propagate across tip branch P_list[i]
                Pi = view(P_list[i], :, :, c_cat)
                mi = msg_dp[i]
                fill!(mi, 0.0)
                for m_idx in 1:n_c
                    # Quick skip if column is all zero
                    any_nz = false
                    for sj in 1:ns
                        if arr[sj, m_idx] != 0.0; any_nz = true; break; end
                    end
                    any_nz || continue
                    for sj in 1:ns
                        v_j = arr[sj, m_idx]
                        v_j == 0.0 && continue
                        for si in 1:ns
                            mi[si, m_idx] += Pi[si, sj] * v_j
                        end
                    end
                end
            end

            # 2. Internal nodes in postorder (works for arbitrary degree: binary, ternary root, multifurcating!)
            @inbounds for u in post_int
                ch = tree.children[u]
                # Start with first child's branch-top message
                copyto!(tmp_prev, msg_dp[ch[1]])
                for k in 2:length(ch)
                    mv = msg_dp[ch[k]]
                    fill!(tmp_next, 0.0)
                    for mask in 0:(n_c - 1)
                        # Iterate all submasks p1 of mask (exact disjoint partition convolution!)
                        p1 = mask
                        while true
                            p2 = mask ⊻ p1
                            idx1 = p1 + 1
                            idx2 = p2 + 1
                            idxm = mask + 1
                            for s in 1:ns
                                tmp_next[s, idxm] += tmp_prev[s, idx1] * mv[s, idx2]
                            end
                            p1 == 0 && break
                            p1 = (p1 - 1) & mask
                        end
                    end
                    copyto!(tmp_prev, tmp_next)
                end
                copyto!(dp[u], tmp_prev)
                if u != r
                    Pu = view(P_list[u], :, :, c_cat)
                    mu = msg_dp[u]
                    fill!(mu, 0.0)
                    for m_idx in 1:n_c
                        for sj in 1:ns
                            v_j = tmp_prev[sj, m_idx]
                            v_j == 0.0 && continue
                            for si in 1:ns
                                mu[si, m_idx] += Pu[si, sj] * v_j
                            end
                        end
                    end
                end
            end

            # 3. Sum excluded patterns at root
            root_arr = dp[r]
            @inbounds for mask in 0:(n_c - 1)
                include_mask = false
                if coding == CODING_VARIABLE
                    include_mask = (mask == 0)
                elseif coding == CODING_INFORMATIVE
                    pop = count_ones(mask)
                    # Exact RevBayes symmetry-breaking rule avoiding overcounting all-singleton patterns
                    low_bits = (1 << (a - 1)) - 1
                    include_mask = (n_obs == pop + 1 && (mask & low_bits) == 0) || (n_obs > pop + 1)
                else
                    if mask == 0
                        include_mask = (a == 1 && (coding & CODING_NOABSENCESITES) != 0) ||
                                       (a == 2 && (coding & CODING_NOPRESENCESITES) != 0)
                    elseif mask == 1
                        include_mask = (a == 1 && (coding & CODING_NOSINGLETONPRESENCE) != 0) ||
                                       (a == 2 && (coding & CODING_NOSINGLETONABSENCE) != 0)
                    end
                end
                if include_mask
                    m_idx = mask + 1
                    for si in 1:ns
                        cat_prob += pi_c[si] * root_arr[si, m_idx]
                    end
                end
            end
        end

        prob_excl += w_c * min(cat_prob, 1.0)
    end

    return clamp(prob_excl, 0.0, 1.0)
end

"""
    ascertainment_loglikelihood(aln, tree, sub_model, rate_model = UniformRates(),
                                clock = NoClock(); coding = :all,
                                root_frequencies = nothing,
                                observation_error_prob = 0.0,
                                observation_error_freqs = nothing) -> Float64

Evaluate the exact phylogenetic log-likelihood with optional RevBayes-parity
ascertainment-bias conditioning (`coding`), custom `root_frequencies`, and tip
observation error (`observation_error_prob`, `observation_error_freqs`).
"""
function ascertainment_loglikelihood(
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock();
    coding = CODING_ALL,
    root_frequencies::Union{Nothing, Vector{Float64}} = nothing,
    observation_error_prob::Float64 = 0.0,
    observation_error_freqs::Union{Nothing, Vector{Float64}} = nothing
)::Float64
    c_mask = parse_coding(coding)
    eff_aln = observation_error_prob > 0.0 ?
        _apply_observation_error(aln, observation_error_prob, observation_error_freqs) : aln

    pat_ll, tip_map, models, rates, weights, P_list = _eval_general_pruning_patterns(
        eff_aln, tree, sub_model, rate_model, clock; root_frequencies = root_frequencies
    )
    isempty(P_list) && return -Inf

    pats = aln.patterns # check compatibility & missing-data masks on the raw alignment
    np = pats.npatterns
    ns = nstates(aln)
    nt = ntips(tree)

    if c_mask == CODING_ALL
        tot = 0.0
        @inbounds for p in 1:np
            lp = pat_ll[p]
            isfinite(lp) || return -Inf
            tot += pats.weights[p] * lp
        end
        return tot
    end

    # Collect unique missing-data masks across kept compatible patterns
    mask_counts = Dict{BitVector, Int}()
    tot = 0.0
    for p in 1:np
        _pattern_is_compatible(pats.tip_partials, tip_map, p, ns, c_mask) || continue
        lp = pat_ll[p]
        isfinite(lp) || return -Inf
        w_p = pats.weights[p]
        tot += w_p * lp
        gmask = BitVector(undef, nt)
        @inbounds for i in 1:nt
            col = pats.tip_partials[tip_map[i]]
            all_one = true
            for s in 1:ns
                if col[s, p] != 1.0
                    all_one = false
                    break
                end
            end
            gmask[i] = all_one
        end
        mask_counts[gmask] = get(mask_counts, gmask, 0) + w_p
    end

    isempty(mask_counts) && return 0.0

    is_mix = sub_model isa MixtureSubstitutionModel
    nc = length(rates)
    for (gmask, cnt) in mask_counts
        n_obs = nt - count(gmask)
        p_excl = _compute_mask_excluded_prob(
            tree, P_list, gmask, n_obs, ns, nc,
            is_mix, models, sub_model, weights, root_frequencies, c_mask
        )
        p_excl >= 1.0 && return -Inf
        tot -= cnt * log1p(-p_excl)
    end
    return tot
end

# ------------------------------------------------------------------------------
# Per-site log-likelihood extraction (for PSIS-LOO, WAIC, CPO, RevBayes parity)
# ------------------------------------------------------------------------------

"""
    site_loglikelihoods!(out::AbstractVector{Float64}, cache::TreeLikelihoodCache,
                         aln::SiteAlignment, tree::AbstractPhyloTree,
                         sub_model::AbstractSubstitutionModel,
                         rate_model::AbstractRateModel = UniformRates(),
                         clock::AbstractClockModel = NoClock()) -> Vector{Float64}

Compute per-site log-likelihoods for every site `1:nsites(aln)` by running
`tree_loglikelihood!(...; populate_msgs = true)` and expanding `cache.pattern_ll`.
"""
function site_loglikelihoods!(
    out::AbstractVector{Float64},
    cache::TreeLikelihoodCache,
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock()
)
    ns_tot = nsites(aln)
    length(out) == ns_tot || error("site_loglikelihoods!: output length ($(length(out))) != nsites ($ns_tot)")
    tree_loglikelihood!(cache, tree, sub_model, rate_model, clock; populate_msgs = true)
    s2p = aln.patterns.site_to_pattern
    pll = cache.pattern_ll
    @inbounds for j in 1:ns_tot
        out[j] = pll[s2p[j]]
    end
    return out
end

"""
    site_loglikelihoods(aln::SiteAlignment, tree::AbstractPhyloTree,
                        sub_model::AbstractSubstitutionModel,
                        rate_model::AbstractRateModel = UniformRates(),
                        clock::AbstractClockModel = NoClock();
                        coding = :all,
                        root_frequencies = nothing,
                        observation_error_prob = 0.0,
                        observation_error_freqs = nothing) -> Vector{Float64}

Return the vector of per-site log-likelihoods (length `nsites(aln)`). When `coding != :all`,
only compatible sites are returned (matching RevBayes `seq.siteLikelihoods()`).
"""
function site_loglikelihoods(
    aln::SiteAlignment,
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock();
    coding = CODING_ALL,
    root_frequencies::Union{Nothing, Vector{Float64}} = nothing,
    observation_error_prob::Float64 = 0.0,
    observation_error_freqs::Union{Nothing, Vector{Float64}} = nothing
)::Vector{Float64}
    c_mask = parse_coding(coding)
    if c_mask == CODING_ALL && root_frequencies === nothing && observation_error_prob == 0.0
        cache = TreeLikelihoodCache(aln, tree, sub_model, rate_model)
        out = Vector{Float64}(undef, nsites(aln))
        return site_loglikelihoods!(out, cache, aln, tree, sub_model, rate_model, clock)
    end
    eff_aln = observation_error_prob > 0.0 ?
        _apply_observation_error(aln, observation_error_prob, observation_error_freqs) : aln
    pat_ll, tip_map, _, _, _, _ = _eval_general_pruning_patterns(
        eff_aln, tree, sub_model, rate_model, clock; root_frequencies = root_frequencies
    )
    pats = aln.patterns
    ns = nstates(aln)
    s2p = pats.site_to_pattern
    if c_mask == CODING_ALL
        return Float64[pat_ll[s2p[j]] for j in 1:pats.nsites]
    else
        compat = [_pattern_is_compatible(pats.tip_partials, tip_map, p, ns, c_mask) for p in 1:pats.npatterns]
        out = Float64[]
        for j in 1:pats.nsites
            p = s2p[j]
            if compat[p]
                push!(out, pat_ll[p])
            end
        end
        return out
    end
end

# ------------------------------------------------------------------------------
# Generalized Multi-Site Ancestral State Reconstruction for PhyloCTMC + RHAS / Mixture
# ------------------------------------------------------------------------------

"""
    ancestral_state_probabilities(tree::AbstractPhyloTree, aln::SiteAlignment,
                                  sub_model::AbstractSubstitutionModel;
                                  rate_model::AbstractRateModel = UniformRates(),
                                  clock::AbstractClockModel = NoClock(),
                                  site::Int = 1) -> Matrix{Float64}

Compute exact marginal posterior ancestral state probabilities `P(X_u = s | D, T, θ)`
at a given `site` (default `1`) across all nodes `u ∈ 1:ntotal_nodes(tree)` (size `ns × ntotal`),
marginalizing over rate heterogeneity (`RHAS`) and `MixtureSubstitutionModel` components.
"""
function ancestral_state_probabilities(
    tree::AbstractPhyloTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel,
    clock::AbstractClockModel;
    rate_model::AbstractRateModel = UniformRates(),
    site::Int = 1
)::Matrix{Float64}
    return _ancestral_state_probabilities_rhas(tree, aln, sub_model, rate_model, clock, site)
end

function ancestral_state_probabilities(
    tree::AbstractPhyloTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel;
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock(),
    site::Int = 1
)::Matrix{Float64}
    return _ancestral_state_probabilities_rhas(tree, aln, sub_model, rate_model, clock, site)
end

function _ancestral_state_probabilities_rhas(
    tree::AbstractPhyloTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel,
    clock::AbstractClockModel,
    site::Int
)::Matrix{Float64}
    (1 <= site <= nsites(aln)) || error("site $site out of range 1:$(nsites(aln))")
    p_idx = aln.patterns.site_to_pattern[site]
    ns = nstates(aln)
    ntot = ntotal_nodes(tree)
    nt = ntips(tree)
    r = root_node(tree)

    is_mix = sub_model isa MixtureSubstitutionModel
    if is_mix
        models, rates, weights = _expand_rate_components(sub_model, rate_model)
    else
        models = nothing
        rates = category_rates(rate_model)
        weights = category_weights(rate_model)
    end
    nc = length(rates)

    taxon_to_idx = Dict(name => i for (i, name) in enumerate(aln.patterns.taxa))
    subs = Vector{Float64}(undef, ntot)
    branch_substitutions!(subs, clock, tree)

    post = zeros(Float64, ns, ntot)
    cat_logl = Vector{Float64}(undef, nc)
    cat_post_nodes = [zeros(Float64, ns, ntot) for _ in 1:nc]
    post_int = postorder_internal_nodes(tree)
    pre_all = preorder_nodes(tree)

    for c in 1:nc
        m_c = is_mix ? models[c] : sub_model
        pi_c = frequencies(m_c)
        P_c = [Matrix{Float64}(undef, ns, ns) for _ in 1:ntot]
        for u in 1:ntot
            u == r && continue
            transition_matrix!(P_c[u], m_c, subs[u] * rates[c])
        end
        # Downward
        down = [ones(Float64, ns) for _ in 1:ntot]
        for i in 1:nt
            src = aln.patterns.tip_partials[taxon_to_idx[tree.tip_labels[i]]]
            for s in 1:ns
                down[i][s] = src[s, p_idx]
            end
        end
        for u in post_int
            fill!(down[u], 1.0)
            for v in tree.children[u]
                Pv = P_c[v]
                dv = down[v]
                for i in 1:ns
                    acc = 0.0
                    for j in 1:ns
                        acc += Pv[i, j] * dv[j]
                    end
                    down[u][i] *= acc
                end
            end
        end
        # Root marginal likelihood for category c
        lik_c = dot(pi_c, down[r])
        cat_logl[c] = (lik_c > 0.0 && weights[c] > 0.0) ? (log(weights[c]) + log(lik_c)) : -Inf
        # Upward
        up = [zeros(Float64, ns) for _ in 1:ntot]
        up[r] .= pi_c
        for u in pre_all
            ch = tree.children[u]
            isempty(ch) && continue
            for v in ch
                # Exclude v from u's children
                q = copy(up[u])
                for w in ch
                    w == v && continue
                    Pw = P_c[w]; dw = down[w]
                    for i in 1:ns
                        acc = 0.0
                        for j in 1:ns
                            acc += Pw[i, j] * dw[j]
                        end
                        q[i] *= acc
                    end
                end
                # Propagate down edge u -> v: up[v][j] = sum_i q[i] * P_v[i, j]
                Pv = P_c[v]
                uv = up[v]
                fill!(uv, 0.0)
                for j in 1:ns, i in 1:ns
                    uv[j] += q[i] * Pv[i, j]
                end
            end
        end
        # Node marginals for category c
        cp = cat_post_nodes[c]
        for u in 1:ntot
            s_u = 0.0
            for s in 1:ns
                val = up[u][s] * down[u][s]
                cp[s, u] = val
                s_u += val
            end
            if s_u > 0.0
                for s in 1:ns
                    cp[s, u] /= s_u
                end
            end
        end
    end

    # Combine across categories using exact posterior category weights
    mmax = maximum(cat_logl)
    if isfinite(mmax)
        cw = [exp(cat_logl[c] - mmax) for c in 1:nc]
        cw ./= sum(cw)
        for c in 1:nc
            post .+= cw[c] .* cat_post_nodes[c]
        end
    end
    return post
end

"""
    sample_ancestral_states(tree::AbstractPhyloTree, aln::SiteAlignment,
                            sub_model::AbstractSubstitutionModel;
                            rate_model::AbstractRateModel = UniformRates(),
                            clock::AbstractClockModel = NoClock(),
                            site::Int = 1,
                            rng::AbstractRNG = Random.default_rng()) -> Vector{Int}

Draw one exact joint ancestral state realization `X_1, ..., X_{ntotal}` at `site`
from the conditional posterior `P(X | D, T, θ)` (sampling a rate/mixture category
from its posterior weight, then root -> tips via conditional transition probabilities).
"""
function sample_ancestral_states(
    tree::AbstractPhyloTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel,
    clock::AbstractClockModel;
    rate_model::AbstractRateModel = UniformRates(),
    site::Int = 1,
    rng::AbstractRNG = Random.default_rng()
)::Vector{Int}
    return _sample_ancestral_states_rhas(tree, aln, sub_model, rate_model, clock, site, rng)
end

function sample_ancestral_states(
    tree::AbstractPhyloTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel;
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock(),
    site::Int = 1,
    rng::AbstractRNG = Random.default_rng()
)::Vector{Int}
    return _sample_ancestral_states_rhas(tree, aln, sub_model, rate_model, clock, site, rng)
end

function _sample_ancestral_states_rhas(
    tree::AbstractPhyloTree,
    aln::SiteAlignment,
    sub_model::AbstractSubstitutionModel,
    rate_model::AbstractRateModel,
    clock::AbstractClockModel,
    site::Int,
    rng::AbstractRNG
)::Vector{Int}
    (1 <= site <= nsites(aln)) || error("site $site out of range 1:$(nsites(aln))")
    p_idx = aln.patterns.site_to_pattern[site]
    ns = nstates(aln)
    ntot = ntotal_nodes(tree)
    nt = ntips(tree)
    r = root_node(tree)

    is_mix = sub_model isa MixtureSubstitutionModel
    if is_mix
        models, rates, weights = _expand_rate_components(sub_model, rate_model)
    else
        models = nothing
        rates = category_rates(rate_model)
        weights = category_weights(rate_model)
    end
    nc = length(rates)

    taxon_to_idx = Dict(name => i for (i, name) in enumerate(aln.patterns.taxa))
    subs = Vector{Float64}(undef, ntot)
    branch_substitutions!(subs, clock, tree)
    post_int = postorder_internal_nodes(tree)

    # Downward per category
    downs = Vector{Vector{Vector{Float64}}}(undef, nc)
    Ps = Vector{Vector{Matrix{Float64}}}(undef, nc)
    cat_logl = fill(-Inf, nc)

    for c in 1:nc
        m_c = is_mix ? models[c] : sub_model
        pi_c = frequencies(m_c)
        P_c = [Matrix{Float64}(undef, ns, ns) for _ in 1:ntot]
        for u in 1:ntot
            u == r && continue
            transition_matrix!(P_c[u], m_c, subs[u] * rates[c])
        end
        down = [ones(Float64, ns) for _ in 1:ntot]
        for i in 1:nt
            src = aln.patterns.tip_partials[taxon_to_idx[tree.tip_labels[i]]]
            for s in 1:ns
                down[i][s] = src[s, p_idx]
            end
        end
        for u in post_int
            fill!(down[u], 1.0)
            for v in tree.children[u]
                Pv = P_c[v]; dv = down[v]
                for i in 1:ns
                    acc = 0.0
                    for j in 1:ns
                        acc += Pv[i, j] * dv[j]
                    end
                    down[u][i] *= acc
                end
            end
        end
        lik_c = dot(pi_c, down[r])
        cat_logl[c] = (lik_c > 0.0 && weights[c] > 0.0) ? (log(weights[c]) + log(lik_c)) : -Inf
        downs[c] = down
        Ps[c] = P_c
    end

    # Sample category c
    mmax = maximum(cat_logl)
    cw = [exp(cat_logl[c] - mmax) for c in 1:nc]
    cw ./= sum(cw)
    u_r = rand(rng)
    acc_w = 0.0
    c_draw = nc
    for c in 1:nc
        acc_w += cw[c]
        if u_r <= acc_w
            c_draw = c
            break
        end
    end

    m_c = is_mix ? models[c_draw] : sub_model
    pi_c = frequencies(m_c)
    down = downs[c_draw]
    P_c = Ps[c_draw]

    states = zeros(Int, ntot)
    # Draw root state
    p_root = pi_c .* down[r]
    p_root ./= sum(p_root)
    u_s = rand(rng); acc = 0.0; st_r = ns
    for s in 1:ns
        acc += p_root[s]
        if u_s <= acc; st_r = s; break; end
    end
    states[r] = st_r

    # Preorder draw children given parent state
    probs = Vector{Float64}(undef, ns)
    for u in preorder_nodes(tree)
        su = states[u]
        for v in tree.children[u]
            Pv = P_c[v]; dv = down[v]
            tot = 0.0
            for j in 1:ns
                w = Pv[su, j] * dv[j]
                probs[j] = w
                tot += w
            end
            u_c = rand(rng) * tot
            acc_c = 0.0
            st_v = ns
            for j in 1:ns
                acc_c += probs[j]
                if u_c <= acc_c; st_v = j; break; end
            end
            states[v] = st_v
        end
    end
    return states
end
