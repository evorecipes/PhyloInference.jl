# ==============================================================================
# ext/PhyloInferenceBioSequencesExt.jl
# Weak-dependency package extension enabling seamless construction of
# `PhyloInference.SiteAlignment` from BioSequences.jl and FASTX.jl objects.
# ==============================================================================

module PhyloInferenceBioSequencesExt

using PhyloInference
using BioSequences
using FASTX

function _infer_alphabet(seq::BioSequences.BioSequence)
    if seq isa BioSequences.LongDNA
        return PhyloInference.DNAAlphabet()
    elseif seq isa BioSequences.LongRNA
        return PhyloInference.RNAAlphabet()
    elseif seq isa BioSequences.LongAA
        return PhyloInference.AAAlphabet()
    else
        return PhyloInference.DNAAlphabet()
    end
end

"""Construct a `SiteAlignment` from taxon names and `BioSequences.BioSequence` vectors."""
function PhyloInference.SiteAlignment(
    taxa::AbstractVector{<:AbstractString},
    seqs::AbstractVector{<:BioSequences.BioSequence};
    alphabet::Union{Nothing, PhyloInference.AbstractAlphabet} = nothing
)
    isempty(seqs) && error("Cannot build SiteAlignment from empty BioSequence vector")
    alph = alphabet === nothing ? _infer_alphabet(seqs[1]) : alphabet
    return PhyloInference.SiteAlignment(String.(taxa), [String(s) for s in seqs], alph)
end

"""Construct a `SiteAlignment` directly from `FASTX.FASTA.Record` vectors."""
function PhyloInference.SiteAlignment(
    records::AbstractVector{<:FASTX.FASTA.Record},
    alphabet::PhyloInference.AbstractAlphabet = PhyloInference.DNAAlphabet()
)
    taxa = [String(FASTX.identifier(r)) for r in records]
    seqs = [String(FASTX.sequence(r)) for r in records]
    return PhyloInference.SiteAlignment(taxa, seqs, alphabet)
end

end # module PhyloInferenceBioSequencesExt
