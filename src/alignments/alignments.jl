# ==============================================================================
# src/alignments/alignments.jl
# SitePattern compression, SiteAlignment{A}, PartitionedAlignment, empirical
# frequencies, and alignment subsetting / codon conversion utilities.
# ==============================================================================

"""
    SitePatterns{A<:AbstractAlphabet}

Compressed site-pattern representation of a multiple sequence alignment.
Identical columns across all taxa are collapsed into unique patterns with integer
multiplicities `weights`, drastically reducing pruning likelihood evaluations.
"""
struct SitePatterns{A<:AbstractAlphabet}
    alphabet::A
    taxa::Vector{String}
    npatterns::Int
    nsites::Int
    weights::Vector{Int}
    site_to_pattern::Vector{Int}
    tip_partials::Vector{Matrix{Float64}} # length ntaxa; each is (nstates × npatterns)
    tip_states::Matrix{Int}               # npatterns × ntaxa (0 if ambiguous/gap)
end

"""
    SiteAlignment{A<:AbstractAlphabet}

Multiple sequence alignment over alphabet `A`, storing raw sequences together
with compressed [`SitePatterns`](@ref).
"""
struct SiteAlignment{A<:AbstractAlphabet}
    alphabet::A
    taxa::Vector{String}
    sequences::Vector{String}
    patterns::SitePatterns{A}
end

function _extract_site_symbols(seq::AbstractString, alphabet::AbstractAlphabet)::Vector{String}
    k = chars_per_site(alphabet)
    len = ncodeunits(seq)
    len % k == 0 || error("Sequence length ($len) is not divisible by chars_per_site ($k) for $(typeof(alphabet))")
    ns = div(len, k)
    syms = Vector{String}(undef, ns)
    if k == 1
        for i in 1:ns
            syms[i] = string(uppercase(Char(codeunit(seq, i))))
        end
    else
        for i in 1:ns
            s = (i - 1) * k + 1
            syms[i] = uppercase(seq[s:(s + k - 1)])
        end
    end
    return syms
end

function compress_patterns(alphabet::A, taxa::Vector{String}, sequences::Vector{String}) where {A<:AbstractAlphabet}
    ntaxa = length(taxa)
    ntaxa == length(sequences) || error("Number of taxa ($ntaxa) != number of sequences ($(length(sequences)))")
    ntaxa > 0 || error("Alignment must contain at least one taxon")

    site_syms = [_extract_site_symbols(seq, alphabet) for seq in sequences]
    nsites = length(site_syms[1])
    for i in 2:ntaxa
        length(site_syms[i]) == nsites || error("Sequence $(taxa[i]) has $(length(site_syms[i])) sites, expected $nsites")
    end

    # Deduplicate columns
    pattern_map = Dict{Vector{String}, Int}()
    unique_cols = Vector{Vector{String}}()
    weights = Int[]
    site_to_pattern = Vector{Int}(undef, nsites)

    col_buf = Vector{String}(undef, ntaxa)
    for j in 1:nsites
        for i in 1:ntaxa
            col_buf[i] = site_syms[i][j]
        end
        pid = get(pattern_map, col_buf, 0)
        if pid == 0
            key = copy(col_buf)
            push!(unique_cols, key)
            push!(weights, 1)
            pid = length(unique_cols)
            pattern_map[key] = pid
        else
            weights[pid] += 1
        end
        site_to_pattern[j] = pid
    end

    npat = length(unique_cols)
    ns = nstates(alphabet)
    tip_partials = [Matrix{Float64}(undef, ns, npat) for _ in 1:ntaxa]
    tip_states = Matrix{Int}(undef, npat, ntaxa)

    for p in 1:npat
        col = unique_cols[p]
        for t in 1:ntaxa
            sym = col[t]
            tip_states[p, t] = state_index(alphabet, sym)
            fill_tip_likelihood!(view(tip_partials[t], :, p), alphabet, sym)
        end
    end

    return SitePatterns{A}(alphabet, copy(taxa), npat, nsites, weights, site_to_pattern, tip_partials, tip_states)
end

function SiteAlignment(taxa::Vector{String}, sequences::Vector{String}, alphabet::A = DNAAlphabet()) where {A<:AbstractAlphabet}
    pats = compress_patterns(alphabet, taxa, sequences)
    return SiteAlignment{A}(alphabet, copy(taxa), copy(sequences), pats)
end

ntaxa(aln::SiteAlignment) = length(aln.taxa)
nsites(aln::SiteAlignment) = aln.patterns.nsites
npatterns(aln::SiteAlignment) = aln.patterns.npatterns
nstates(aln::SiteAlignment) = nstates(aln.alphabet)
taxa_names(aln::SiteAlignment) = aln.taxa

function Base.show(io::IO, aln::SiteAlignment)
    print(io, "SiteAlignment{$(typeof(aln.alphabet))}($(ntaxa(aln)) taxa, $(nsites(aln)) sites, $(npatterns(aln)) unique patterns)")
end

"""
    empirical_frequencies(aln::SiteAlignment; pseudocount::Float64 = 1e-6) -> Vector{Float64}

Compute empirical equilibrium state frequencies across all unambiguous sites in `aln`.
"""
function empirical_frequencies(aln::SiteAlignment; pseudocount::Float64 = 1e-6)
    ns = nstates(aln)
    counts = fill(pseudocount, ns)
    pats = aln.patterns
    for p in 1:pats.npatterns
        w = pats.weights[p]
        for t in 1:length(pats.taxa)
            s = pats.tip_states[p, t]
            if s > 0
                counts[s] += w
            end
        end
    end
    counts ./= sum(counts)
    return counts
end

"""
    subset_sites(aln::SiteAlignment, site_indices::AbstractVector{Int}) -> SiteAlignment

Extract a subset of sites (e.g., codon positions 1+2 or a gene window) from `aln`.
"""
function subset_sites(aln::SiteAlignment, site_indices::AbstractVector{Int})
    k = chars_per_site(aln.alphabet)
    new_seqs = Vector{String}(undef, ntaxa(aln))
    for (i, seq) in enumerate(aln.sequences)
        io = IOBuffer()
        for idx in site_indices
            s = (idx - 1) * k + 1
            write(io, seq[s:(s + k - 1)])
        end
        new_seqs[i] = String(take!(io))
    end
    return SiteAlignment(aln.taxa, new_seqs, aln.alphabet)
end

"""
    dna_to_codon_alignment(aln::SiteAlignment{DNAAlphabet}; genetic_code=STANDARD_GENETIC_CODE) -> SiteAlignment{CodonAlphabet}

Reinterpret an in-frame nucleotide alignment (length divisible by 3) as a `CodonAlphabet` alignment.
"""
function dna_to_codon_alignment(aln::SiteAlignment{DNAAlphabet}; genetic_code::GeneticCode = STANDARD_GENETIC_CODE)
    nsites(aln) % 3 == 0 || error("DNA alignment length ($(nsites(aln))) must be divisible by 3 for codon conversion")
    return SiteAlignment(aln.taxa, aln.sequences, CodonAlphabet(genetic_code))
end

"""
    reorder_taxa(aln::SiteAlignment, target_taxa::Vector{String}) -> SiteAlignment

Reorder (or pad with missing gaps if absent) sequences in `aln` to match `target_taxa`.
"""
function reorder_taxa(aln::SiteAlignment, target_taxa::Vector{String})
    idx_map = Dict(t => i for (i, t) in enumerate(aln.taxa))
    gap_seq = repeat("-", nsites(aln) * chars_per_site(aln.alphabet))
    new_seqs = [haskey(idx_map, t) ? aln.sequences[idx_map[t]] : gap_seq for t in target_taxa]
    return SiteAlignment(target_taxa, new_seqs, aln.alphabet)
end

# ------------------------------------------------------------------------------
# PartitionedAlignment (supports mixed DNA + Codon + AA partitions)
# ------------------------------------------------------------------------------

"""
    PartitionedAlignment

Collection of named [`SiteAlignment`](@ref) partitions aligned to a common taxon
ordering. Partitions may freely mix nucleotide (`DNAAlphabet`/`RNAAlphabet`),
codon (`CodonAlphabet`), and amino acid (`AAAlphabet`) alphabets.
"""
struct PartitionedAlignment
    taxa::Vector{String}
    names::Vector{String}
    partitions::Vector{SiteAlignment}
end

function PartitionedAlignment(pairs::AbstractVector{<:Pair{<:AbstractString, <:SiteAlignment}})
    isempty(pairs) && error("PartitionedAlignment requires at least one partition")
    # Build ordered union of taxa preserving order of first appearance
    taxa = String[]
    seen = Set{String}()
    for (_, aln) in pairs
        for t in aln.taxa
            if !(t in seen)
                push!(seen, t)
                push!(taxa, t)
            end
        end
    end
    names = [String(first(p)) for p in pairs]
    parts = SiteAlignment[reorder_taxa(last(p), taxa) for p in pairs]
    return PartitionedAlignment(taxa, names, parts)
end

PartitionedAlignment(alns::AbstractVector{<:SiteAlignment}) =
    PartitionedAlignment(["part_$i" => aln for (i, aln) in enumerate(alns)])

ntaxa(pa::PartitionedAlignment) = length(pa.taxa)
npartitions(pa::PartitionedAlignment) = length(pa.partitions)
nsites(pa::PartitionedAlignment) = sum(nsites, pa.partitions)
taxa_names(pa::PartitionedAlignment) = pa.taxa

Base.getindex(pa::PartitionedAlignment, i::Int) = pa.partitions[i]
function Base.getindex(pa::PartitionedAlignment, name::AbstractString)
    idx = findfirst(==(name), pa.names)
    idx === nothing && error("Partition '$name' not found")
    return pa.partitions[idx]
end

function Base.show(io::IO, pa::PartitionedAlignment)
    print(io, "PartitionedAlignment($(ntaxa(pa)) taxa, $(npartitions(pa)) partitions, $(nsites(pa)) total sites)")
end
