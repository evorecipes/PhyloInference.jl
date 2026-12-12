# ==============================================================================
# src/likelihood/simulator.jl
# Exact CTMC molecular sequence alignment simulator along UnrootedTree or
# TimeTree for DNA, RNA, Amino Acid, Codon, and Mixture models with RHAS & Clocks.
# ==============================================================================

function _sample_categorical(rng::AbstractRNG, probs::AbstractVector{Float64})::Int
    u = rand(rng)
    acc = 0.0
    @inbounds for i in 1:length(probs)
        acc += probs[i]
        if u <= acc
            return i
        end
    end
    return length(probs)
end

"""
    simulate_alignment(tree::AbstractPhyloTree,
                       sub_model::AbstractSubstitutionModel,
                       nsites::Int;
                       rate_model::AbstractRateModel = UniformRates(),
                       clock::AbstractClockModel = NoClock(),
                       rng::AbstractRNG = Random.default_rng()) -> SiteAlignment

Simulate an exact multiple sequence alignment of length `nsites` along `tree`
under `(sub_model, rate_model, clock)`. Supports nucleotide, codon, amino acid,
and mixture substitution models.
"""
function simulate_alignment(
    tree::AbstractPhyloTree,
    sub_model::AbstractSubstitutionModel,
    nsites::Int;
    rate_model::AbstractRateModel = UniformRates(),
    clock::AbstractClockModel = NoClock(),
    rng::AbstractRNG = Random.default_rng()
)
    nsites >= 1 || error("nsites must be >= 1")
    models, rates, weights = _expand_rate_components(sub_model, rate_model)
    nc = length(models)
    alph = alphabet(sub_model)
    ns = nstates(alph)
    syms = symbols(alph)
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    r = root_node(tree)

    subs = branch_substitutions(clock, tree)
    # Precompute cumulative transition CDFs for every (branch, category)
    P_cdfs = Dict{Tuple{Int, Int}, Matrix{Float64}}()
    P_tmp = Matrix{Float64}(undef, ns, ns)
    for u in 1:ntot
        u == r && continue
        for c in 1:nc
            transition_matrix!(P_tmp, models[c], rates[c] * subs[u])
            # Row-wise cumulative distribution for fast inverse-CDF sampling
            cdf_mat = Matrix{Float64}(undef, ns, ns)
            @inbounds for i in 1:ns
                acc = 0.0
                for j in 1:ns
                    acc += P_tmp[i, j]
                    cdf_mat[i, j] = acc
                end
                cdf_mat[i, ns] = 1.0
            end
            P_cdfs[(u, c)] = cdf_mat
        end
    end

    # Precompute root frequency CDFs per category
    pi_cdfs = Vector{Vector{Float64}}(undef, nc)
    for c in 1:nc
        pi_c = frequencies(models[c])
        cdf_v = cumsum(pi_c)
        cdf_v[end] = 1.0
        pi_cdfs[c] = cdf_v
    end

    pre = preorder_nodes(tree)
    # Simulate states at all nodes for each site
    tip_state_mat = Matrix{Int}(undef, nt, nsites)
    node_state = Vector{Int}(undef, ntot)

    @inbounds for site in 1:nsites
        c = nc == 1 ? 1 : _sample_categorical(rng, weights)
        # Draw root state
        u_r = rand(rng)
        pi_cdf = pi_cdfs[c]
        s_r = ns
        for j in 1:ns
            if u_r <= pi_cdf[j]
                s_r = j
                break
            end
        end
        node_state[r] = s_r

        # Propagate down tree in preorder
        for idx in 2:ntot
            v = pre[idx]
            p = tree.parent[v]
            sp = node_state[p]
            cdf_mat = P_cdfs[(v, c)]
            u_v = rand(rng)
            sv = ns
            for j in 1:ns
                if u_v <= cdf_mat[sp, j]
                    sv = j
                    break
                end
            end
            node_state[v] = sv
        end

        for i in 1:nt
            tip_state_mat[i, site] = node_state[i]
        end
    end

    if alph isa DiscreteTraitAlphabet
        tx = copy(tree.tip_labels)
        pat_map = Dict{Vector{Int}, Int}()
        pat_cols = Vector{Vector{Int}}()
        weights_p = Int[]
        site_to_pat = Vector{Int}(undef, nsites)
        for site in 1:nsites
            col = [tip_state_mat[i, site] for i in 1:nt]
            pid = get(pat_map, col, 0)
            if pid == 0
                pid = length(pat_cols) + 1
                pat_map[col] = pid
                push!(pat_cols, col)
                push!(weights_p, 1)
            else
                weights_p[pid] += 1
            end
            site_to_pat[site] = pid
        end
        np = length(pat_cols)
        tip_partials = [zeros(Float64, ns, np) for _ in 1:nt]
        tip_states_p = Matrix{Int}(undef, np, nt)
        @inbounds for p in 1:np
            col = pat_cols[p]
            for i in 1:nt
                st = col[i]
                tip_states_p[p, i] = st
                tip_partials[i][st, p] = 1.0
            end
        end
        seqs_dt = [nsites == 1 ? syms[tip_state_mat[i, 1]] : join([syms[tip_state_mat[i, s]] for s in 1:nsites], " ") for i in 1:nt]
        pats = SitePatterns{DiscreteTraitAlphabet}(alph, copy(tx), np, nsites, weights_p, site_to_pat, tip_partials, tip_states_p)
        return SiteAlignment{DiscreteTraitAlphabet}(alph, tx, seqs_dt, pats)
    end

    seqs = Vector{String}(undef, nt)
    for i in 1:nt
        io = IOBuffer()
        for site in 1:nsites
            write(io, syms[tip_state_mat[i, site]])
        end
        seqs[i] = String(take!(io))
    end

    return SiteAlignment(copy(tree.tip_labels), seqs, alph)
end
