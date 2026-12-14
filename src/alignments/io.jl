# ==============================================================================
# src/alignments/io.jl
# Lightweight pure-Julia FASTA, PHYLIP (sequential & interleaved), and NEXUS
# alignment readers and writers.
# ==============================================================================

"""
    parse_fasta(str::AbstractString, alphabet::AbstractAlphabet = DNAAlphabet()) -> SiteAlignment

Parse a FASTA-formatted multiple sequence alignment string into a [`SiteAlignment`](@ref).
"""
function parse_fasta(str::AbstractString, alphabet::AbstractAlphabet = DNAAlphabet())
    taxa = String[]
    seq_bufs = IOBuffer[]
    for raw_line in split(str, r"\r?\n")
        line = strip(raw_line)
        isempty(line) && continue
        if startswith(line, ">")
            # Use first whitespace-delimited token as canonical taxon name (matching PHYLIP/Newick)
            header = strip(line[2:end])
            taxon = isempty(header) ? "taxon_$(length(taxa) + 1)" : String(first(split(header)))
            push!(taxa, taxon)
            push!(seq_bufs, IOBuffer())
        else
            isempty(seq_bufs) && error("FASTA sequence data encountered before header '>'")
            for c in line
                isspace(c) || write(seq_bufs[end], c)
            end
        end
    end
    seqs = [String(take!(b)) for b in seq_bufs]
    return SiteAlignment(taxa, seqs, alphabet)
end

read_fasta(path::AbstractString, alphabet::AbstractAlphabet = DNAAlphabet()) =
    parse_fasta(read(path, String), alphabet)

"""
    write_fasta(path::AbstractString, aln::SiteAlignment; wrap::Int = 80)

Write a [`SiteAlignment`](@ref) to a FASTA file.
"""
function write_fasta(path::AbstractString, aln::SiteAlignment; wrap::Int = 80)
    open(path, "w") do io
        for (taxon, seq) in zip(aln.taxa, aln.sequences)
            println(io, ">", taxon)
            if wrap > 0
                for s in 1:wrap:length(seq)
                    println(io, seq[s:min(s + wrap - 1, length(seq))])
                end
            else
                println(io, seq)
            end
        end
    end
    return path
end

"""
    parse_phylip(str::AbstractString, alphabet::AbstractAlphabet = DNAAlphabet()) -> SiteAlignment

Parse a relaxed PHYLIP alignment (both sequential and interleaved formats).
"""
function parse_phylip(str::AbstractString, alphabet::AbstractAlphabet = DNAAlphabet())
    lines = [strip(l) for l in split(str, r"\r?\n") if !isempty(strip(l))]
    isempty(lines) && error("Empty PHYLIP input")

    header_parts = split(lines[1])
    length(header_parts) >= 2 || error("Invalid PHYLIP header: '$(lines[1])'")
    nt = parse(Int, header_parts[1])
    ns_chars = parse(Int, header_parts[2])

    body = lines[2:end]
    length(body) >= nt || error("PHYLIP file has fewer sequence lines ($(length(body))) than declared taxa ($nt)")

    # First block has taxon names + first chunk of sequence
    taxa = Vector{String}(undef, nt)
    bufs = [IOBuffer() for _ in 1:nt]

    # Detect sequential vs interleaved:
    # In sequential format, each taxon's full sequence of length ns_chars completes before next taxon.
    # Try first-block parsing first (standard single-line or interleaved):
    first_chunk_lens = Int[]
    idx = 1
    for i in 1:nt
        parts = split(body[idx])
        taxa[i] = String(parts[1])
        seq_chunk = length(parts) > 1 ? join(parts[2:end]) : ""
        write(bufs[i], seq_chunk)
        push!(first_chunk_lens, length(seq_chunk))
        idx += 1
    end

    if all(==(ns_chars), first_chunk_lens)
        # Complete on first block
        seqs = [String(take!(b)) for b in bufs]
        return SiteAlignment(taxa, seqs, alphabet)
    elseif length(unique(first_chunk_lens)) == 1 && first_chunk_lens[1] < ns_chars && idx <= length(body)
        # Interleaved blocks
        while idx <= length(body)
            for i in 1:nt
                idx > length(body) && break
                chunk = replace(body[idx], r"\s+" => "")
                write(bufs[i], chunk)
                idx += 1
            end
        end
        seqs = [String(take!(b)) for b in bufs]
        if all(s -> length(s) == ns_chars, seqs)
            return SiteAlignment(taxa, seqs, alphabet)
        end
    end

    # Fallback: strict sequential multi-line format
    taxa_seq = Vector{String}(undef, nt)
    seqs_seq = Vector{String}(undef, nt)
    pos = 1
    for i in 1:nt
        pos <= length(body) || error("Unexpected end of sequential PHYLIP at taxon $i")
        parts = split(body[pos])
        taxa_seq[i] = String(parts[1])
        b = IOBuffer()
        if length(parts) > 1
            write(b, join(parts[2:end]))
        end
        pos += 1
        while b.size < ns_chars && pos <= length(body)
            write(b, replace(body[pos], r"\s+" => ""))
            pos += 1
        end
        seqs_seq[i] = String(take!(b))
    end
    return SiteAlignment(taxa_seq, seqs_seq, alphabet)
end

read_phylip(path::AbstractString, alphabet::AbstractAlphabet = DNAAlphabet()) =
    parse_phylip(read(path, String), alphabet)

"""
    write_phylip(path::AbstractString, aln::SiteAlignment)

Write a [`SiteAlignment`](@ref) in relaxed PHYLIP format.
"""
function write_phylip(path::AbstractString, aln::SiteAlignment)
    open(path, "w") do io
        println(io, " ", ntaxa(aln), " ", length(aln.sequences[1]))
        pad = maximum(length, aln.taxa) + 2
        for (taxon, seq) in zip(aln.taxa, aln.sequences)
            println(io, rpad(taxon, pad), seq)
        end
    end
    return path
end

"""
    parse_nexus_alignment(str::AbstractString; alphabet=nothing) -> SiteAlignment

Parse a NEXUS `DATA` or `CHARACTERS` block into a [`SiteAlignment`](@ref).
Supports inline, interleaved, and SeaView/multi-line wrapped `MATRIX` blocks,
quoted taxon names, and automatically detects `DATATYPE=DNA|RNA|PROTEIN|STANDARD|RESTRICTION`
unless `alphabet` is explicitly provided.
"""
function parse_nexus_alignment(str::AbstractString; alphabet::Union{Nothing, AbstractAlphabet} = nothing)
    # Strip NEXUS bracket comments [...]
    cleaned = replace(str, r"\[[^\]]*\]" => "")

    # Optional NCHAR hint (used for wrapped non-interleaved matrices where taxon is on its own line)
    m_nchar = match(r"\bnchar\s*=\s*(\d+)"i, cleaned)
    nchar_hint = m_nchar === nothing ? 0 : parse(Int, m_nchar.captures[1])

    if alphabet === nothing
        m_dt = match(r"datatype\s*=\s*([A-Za-z]+)"i, cleaned)
        if m_dt !== nothing
            dt = uppercase(m_dt.captures[1])
            if dt == "DNA" || dt == "NUCLEOTIDE"
                alphabet = DNAAlphabet()
            elseif dt == "RNA"
                alphabet = RNAAlphabet()
            elseif dt == "PROTEIN" || dt == "AA"
                alphabet = AAAlphabet()
            elseif dt == "RESTRICTION"
                alphabet = DiscreteTraitAlphabet(["0", "1"])
            elseif dt == "STANDARD"
                m_sym = match(r"symbols\s*=\s*\"([^\"]+)\""i, cleaned)
                if m_sym !== nothing
                    raw_syms = replace(m_sym.captures[1], r"\s+" => "")
                    alphabet = DiscreteTraitAlphabet([string(c) for c in raw_syms])
                else
                    alphabet = DiscreteTraitAlphabet(["0", "1"])
                end
            else
                alphabet = DNAAlphabet()
            end
        else
            alphabet = DNAAlphabet()
        end
    end

    m_mat = match(r"(?is)\bmatrix\b(.*?);"s, cleaned)
    m_mat === nothing && error("No MATRIX block found in NEXUS alignment")
    mat_body = m_mat.captures[1]

    taxa_order = String[]
    seq_dict = Dict{String, IOBuffer}()
    current_taxon::Union{Nothing, String} = nothing
    current_len::Int = 0

    for raw_line in split(mat_body, r"\r?\n")
        line = strip(raw_line)
        isempty(line) && continue

        # Support quoted taxon names: 'taxon name' seq... OR 'taxon name' alone on a line
        if startswith(line, "'")
            m = match(r"^'((?:''|[^'])+)'(?:\s+(.+))?$", line)
            m === nothing && continue
            taxon = replace(String(m.captures[1]), "''" => "'")
            if !haskey(seq_dict, taxon)
                push!(taxa_order, taxon)
                seq_dict[taxon] = IOBuffer()
            end
            current_taxon = taxon
            if m.captures[2] !== nothing
                chunk = replace(m.captures[2], r"\s+" => "")
                write(seq_dict[taxon], chunk)
                current_len = position(seq_dict[taxon])
                if nchar_hint > 0 && current_len >= nchar_hint
                    current_taxon = nothing
                end
            else
                current_len = position(seq_dict[taxon])
            end
            continue
        end

        parts = split(line)
        if length(parts) >= 2
            taxon = String(parts[1])
            seq_chunk = join(parts[2:end])
            if !haskey(seq_dict, taxon)
                push!(taxa_order, taxon)
                seq_dict[taxon] = IOBuffer()
            end
            write(seq_dict[taxon], seq_chunk)
            current_taxon = taxon
            current_len = position(seq_dict[taxon])
            if nchar_hint > 0 && current_len >= nchar_hint
                current_taxon = nothing
            end
        else
            # Single token on line: either a wrapped sequence continuation OR a taxon name on its own line
            tok = String(parts[1])
            if current_taxon !== nothing && (nchar_hint == 0 || current_len < nchar_hint) && !haskey(seq_dict, tok)
                # Distinguish sequence continuation vs new taxon header:
                # If we know nchar_hint and current_len < nchar_hint, this MUST be sequence continuation.
                if nchar_hint > 0 && current_len < nchar_hint
                    write(seq_dict[current_taxon], tok)
                    current_len = position(seq_dict[current_taxon])
                    if current_len >= nchar_hint
                        current_taxon = nothing
                    end
                    continue
                end
            end
            # Treat as a taxon name alone on its own line (e.g., SeaView NEXUS format)
            taxon = tok
            if !haskey(seq_dict, taxon)
                push!(taxa_order, taxon)
                seq_dict[taxon] = IOBuffer()
            end
            current_taxon = taxon
            current_len = position(seq_dict[taxon])
        end
    end

    seqs = [String(take!(seq_dict[t])) for t in taxa_order]
    return SiteAlignment(taxa_order, seqs, alphabet)
end

read_nexus_alignment(path::AbstractString; alphabet::Union{Nothing, AbstractAlphabet} = nothing) =
    parse_nexus_alignment(read(path, String); alphabet=alphabet)

"""
    write_nexus_alignment(path::AbstractString, aln::SiteAlignment)

Write a [`SiteAlignment`](@ref) in standard NEXUS `DATA` block format.
"""
function write_nexus_alignment(path::AbstractString, aln::SiteAlignment)
    dt = aln.alphabet isa AAAlphabet ? "PROTEIN" :
         aln.alphabet isa RNAAlphabet ? "RNA" : "DNA"
    open(path, "w") do io
        println(io, "#NEXUS")
        println(io, "BEGIN DATA;")
        println(io, "  DIMENSIONS NTAX=$(ntaxa(aln)) NCHAR=$(length(aln.sequences[1]));")
        println(io, "  FORMAT DATATYPE=$dt GAP=- MISSING=?;")
        println(io, "  MATRIX")
        pad = maximum(length, aln.taxa) + 2
        for (taxon, seq) in zip(aln.taxa, aln.sequences)
            println(io, "    ", rpad(taxon, pad), seq)
        end
        println(io, "  ;")
        println(io, "END;")
    end
    return path
end
