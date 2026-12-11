# ==============================================================================
# src/alphabets/alphabets.jl
# Nucleotide (DNA/RNA), Amino Acid (20-state canonical), and Codon (configurable
# NCBI genetic codes) alphabets with IUPAC ambiguity bitmasks.
# ==============================================================================

"""
    AbstractAlphabet

Abstract supertype for discrete molecular state alphabets (`DNAAlphabet`,
`RNAAlphabet`, `AAAlphabet`, `CodonAlphabet`).
"""
abstract type AbstractAlphabet end

"""Return the number of canonical non-ambiguous states in the alphabet."""
function nstates end

"""Return the vector of canonical state symbols (as `String`s) in state index order."""
function symbols end

"""Return the number of characters per site symbol (1 for DNA/RNA/AA, 3 for Codon)."""
chars_per_site(::AbstractAlphabet) = 1

# ------------------------------------------------------------------------------
# DNA & RNA Alphabets (4 states: A=1, C=2, G=3, T/U=4)
# ------------------------------------------------------------------------------

"""
    DNAAlphabet()

4-state DNA alphabet (`A=1, C=2, G=3, T=4`) with full IUPAC ambiguity support.
"""
struct DNAAlphabet <: AbstractAlphabet end

"""
    RNAAlphabet()

4-state RNA alphabet (`A=1, C=2, G=3, U=4`) with full IUPAC ambiguity support.
"""
struct RNAAlphabet <: AbstractAlphabet end

nstates(::DNAAlphabet) = 4
nstates(::RNAAlphabet) = 4
symbols(::DNAAlphabet) = ["A", "C", "G", "T"]
symbols(::RNAAlphabet) = ["A", "C", "G", "U"]

# Bitmask encoding: bit 0 = A, bit 1 = C, bit 2 = G, bit 3 = T/U
const _NUC_MASKS = Dict{Char, UInt8}(
    'A' => 0b0001,
    'C' => 0b0010,
    'G' => 0b0100,
    'T' => 0b1000,
    'U' => 0b1000,
    'M' => 0b0011, # A, C
    'R' => 0b0101, # A, G
    'W' => 0b1001, # A, T
    'S' => 0b0110, # C, G
    'Y' => 0b1010, # C, T
    'K' => 0b1100, # G, T
    'V' => 0b0111, # A, C, G
    'H' => 0b1011, # A, C, T
    'D' => 0b1101, # A, G, T
    'B' => 0b1110, # C, G, T
    'N' => 0b1111, # A, C, G, T
    '-' => 0b1111,
    '?' => 0b1111,
    '.' => 0b1111,
)

@inline function nuc_bitmask(c::Char)::UInt8
    cu = uppercase(c)
    return get(_NUC_MASKS, cu, 0b1111)
end

@inline function state_index(::Union{DNAAlphabet, RNAAlphabet}, sym::AbstractChar)::Int
    cu = uppercase(sym)
    cu == 'A' && return 1
    cu == 'C' && return 2
    cu == 'G' && return 3
    (cu == 'T' || cu == 'U') && return 4
    return 0
end

@inline function state_index(a::Union{DNAAlphabet, RNAAlphabet}, sym::AbstractString)::Int
    length(sym) == 1 || return 0
    return state_index(a, first(sym))
end

function fill_tip_likelihood!(dest::AbstractVector{Float64}, ::Union{DNAAlphabet, RNAAlphabet}, sym::AbstractChar)
    m = nuc_bitmask(sym)
    @inbounds for s in 1:4
        dest[s] = ((m >> (s - 1)) & 0x01) != 0 ? 1.0 : 0.0
    end
    return dest
end

function fill_tip_likelihood!(dest::AbstractVector{Float64}, a::Union{DNAAlphabet, RNAAlphabet}, sym::AbstractString)
    return fill_tip_likelihood!(dest, a, first(sym))
end

# ------------------------------------------------------------------------------
# Amino Acid Alphabet (20 states, canonical phylogenetic order)
# A R N D C Q E G H I L K M F P S T W Y V
# Matches PAML, IQ-TREE, BEAST, LG, WAG, JTT, Dayhoff exchangeability matrices.
# ------------------------------------------------------------------------------

"""
    AAAlphabet()

20-state amino acid alphabet in canonical phylogenetic order:
`A R N D C Q E G H I L K M F P S T W Y V` (matching PAML, IQ-TREE, LG, WAG, JTT, and Dayhoff).
Supports standard ambiguity symbols (`B`, `Z`, `J`, `X`, `-`, `?`, `*`).
"""
struct AAAlphabet <: AbstractAlphabet end

const AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
const _AA_SYMBOLS = [string(c) for c in AA_ORDER]
const _AA_INDEX = Dict{Char, Int}(c => i for (i, c) in enumerate(AA_ORDER))

nstates(::AAAlphabet) = 20
symbols(::AAAlphabet) = copy(_AA_SYMBOLS)

@inline function state_index(::AAAlphabet, sym::AbstractChar)::Int
    return get(_AA_INDEX, uppercase(sym), 0)
end

@inline function state_index(a::AAAlphabet, sym::AbstractString)::Int
    length(sym) == 1 || return 0
    return state_index(a, first(sym))
end

function fill_tip_likelihood!(dest::AbstractVector{Float64}, ::AAAlphabet, sym::AbstractChar)
    cu = uppercase(sym)
    idx = get(_AA_INDEX, cu, 0)
    if idx > 0
        fill!(dest, 0.0)
        @inbounds dest[idx] = 1.0
    elseif cu == 'B' # D or N
        fill!(dest, 0.0)
        @inbounds dest[_AA_INDEX['D']] = 1.0
        @inbounds dest[_AA_INDEX['N']] = 1.0
    elseif cu == 'Z' # E or Q
        fill!(dest, 0.0)
        @inbounds dest[_AA_INDEX['E']] = 1.0
        @inbounds dest[_AA_INDEX['Q']] = 1.0
    elseif cu == 'J' # I or L
        fill!(dest, 0.0)
        @inbounds dest[_AA_INDEX['I']] = 1.0
        @inbounds dest[_AA_INDEX['L']] = 1.0
    else
        # X, -, ?, *, unknown -> fully ambiguous
        fill!(dest, 1.0)
    end
    return dest
end

function fill_tip_likelihood!(dest::AbstractVector{Float64}, a::AAAlphabet, sym::AbstractString)
    return fill_tip_likelihood!(dest, a, first(sym))
end

# ------------------------------------------------------------------------------
# Genetic Codes & Codon Alphabet (sense codons, configurable NCBI tables)
# ------------------------------------------------------------------------------

"""
    GeneticCode

NCBI genetic code table mapping all 64 DNA triplets (in lexicographic `A,C,G,T`
order) to amino acid one-letter codes or `'*'` for stop codons.
"""
struct GeneticCode
    id::Int
    name::String
    translation::Dict{String, Char}
end

function _build_genetic_code(id::Int, name::String, aa_str::AbstractString)
    # Standard NCBI string order: Base1 = TTTTTTTTTTTTTTTTCCCCCCCCCCCCCCCCAAAAAAAAAAAAAAAAGGGGGGGGGGGGGGGG
    # Base2 = TTTTCCCCAAAAGGGG... Base3 = TCAGTCAG...
    length(aa_str) == 64 || error("NCBI genetic code string must have length 64")
    bases = ('T', 'C', 'A', 'G')
    tbl = Dict{String, Char}()
    k = 1
    for b1 in bases, b2 in bases, b3 in bases
        tbl[string(b1, b2, b3)] = aa_str[k]
        k += 1
    end
    return GeneticCode(id, name, tbl)
end

const STANDARD_GENETIC_CODE = _build_genetic_code(
    1, "Standard",
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
)

const VERTEBRATE_MITOCHONDRIAL_CODE = _build_genetic_code(
    2, "Vertebrate Mitochondrial",
    "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG"
)

const INVERTEBRATE_MITOCHONDRIAL_CODE = _build_genetic_code(
    5, "Invertebrate Mitochondrial",
    "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSSSVVVVAAAADDEEGGGG"
)

const BACTERIAL_GENETIC_CODE = _build_genetic_code(
    11, "Bacterial, Archaeal and Plant Plastid",
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
)

"""
    CodonAlphabet(genetic_code::GeneticCode = STANDARD_GENETIC_CODE)

Sense-codon alphabet (61 states under `STANDARD_GENETIC_CODE`, 60 under
`VERTEBRATE_MITOCHONDRIAL_CODE`, etc.). Stop codons are excluded from the state
space. Precomputes nucleotide triplets and amino acid translations for fast
`MG94` and `GY94` rate-matrix construction.
"""
struct CodonAlphabet <: AbstractAlphabet
    genetic_code::GeneticCode
    sense_codons::Vector{String}
    codon_to_index::Dict{String, Int}
    codon_to_aa::Vector{Char}
    codon_nuc::Matrix{Int} # 3 × nstates, values in 1:4 (A=1, C=2, G=3, T=4)
end

function CodonAlphabet(gc::GeneticCode = STANDARD_GENETIC_CODE)
    nucs = ('A', 'C', 'G', 'T')
    sense = String[]
    aas = Char[]
    idx_map = Dict{String, Int}()
    for b1 in nucs, b2 in nucs, b3 in nucs
        cod = string(b1, b2, b3)
        aa = gc.translation[cod]
        if aa != '*'
            push!(sense, cod)
            push!(aas, aa)
            idx_map[cod] = length(sense)
        end
    end
    n = length(sense)
    cnuc = Matrix{Int}(undef, 3, n)
    dna = DNAAlphabet()
    for (j, cod) in enumerate(sense)
        cnuc[1, j] = state_index(dna, cod[1])
        cnuc[2, j] = state_index(dna, cod[2])
        cnuc[3, j] = state_index(dna, cod[3])
    end
    return CodonAlphabet(gc, sense, idx_map, aas, cnuc)
end

nstates(a::CodonAlphabet) = length(a.sense_codons)
symbols(a::CodonAlphabet) = copy(a.sense_codons)
chars_per_site(::CodonAlphabet) = 3

function Base.:(==)(a::CodonAlphabet, b::CodonAlphabet)
    return a.genetic_code.id == b.genetic_code.id && a.sense_codons == b.sense_codons
end

function state_index(a::CodonAlphabet, sym::AbstractString)::Int
    length(sym) == 3 || return 0
    s = replace(uppercase(String(sym)), 'U' => 'T')
    return get(a.codon_to_index, s, 0)
end

function fill_tip_likelihood!(dest::AbstractVector{Float64}, a::CodonAlphabet, sym::AbstractString)
    n = nstates(a)
    if length(sym) != 3
        fill!(dest, 1.0)
        return dest
    end
    s = replace(uppercase(String(sym)), 'U' => 'T')
    idx = get(a.codon_to_index, s, 0)
    if idx > 0
        fill!(dest, 0.0)
        @inbounds dest[idx] = 1.0
        return dest
    end
    # Check if stop codon -> treat as missing/ambiguous or warn; standard practice: all 1.0 if gap/N
    m1 = nuc_bitmask(s[1])
    m2 = nuc_bitmask(s[2])
    m3 = nuc_bitmask(s[3])
    any_match = false
    @inbounds for j in 1:n
        ok = (((m1 >> (a.codon_nuc[1, j] - 1)) & 0x01) != 0) &&
             (((m2 >> (a.codon_nuc[2, j] - 1)) & 0x01) != 0) &&
             (((m3 >> (a.codon_nuc[3, j] - 1)) & 0x01) != 0)
        dest[j] = ok ? 1.0 : 0.0
        any_match |= ok
    end
    if !any_match
        # E.g. internal stop codon in noisy alignment -> treat as fully ambiguous
        fill!(dest, 1.0)
    end
    return dest
end

"""Return true if nucleotide pair `(n1, n2)` (in `1:4`, A/C/G/T) is a transition (A<->G or C<->T)."""
@inline function is_transition(n1::Int, n2::Int)::Bool
    return (n1 == 1 && n2 == 3) || (n1 == 3 && n2 == 1) ||
           (n1 == 2 && n2 == 4) || (n1 == 4 && n2 == 2)
end
