@testset "Phase 1: Alphabets, Alignments, I/O & Trees" begin
    @testset "Alphabets" begin
        dna = DNAAlphabet()
        @test nstates(dna) == 4
        @test symbols(dna) == ["A", "C", "G", "T"]
        @test state_index(dna, 'A') == 1
        @test state_index(dna, 't') == 4
        @test state_index(dna, 'u') == 4
        @test state_index(dna, 'R') == 0

        v = zeros(4)
        fill_tip_likelihood!(v, dna, 'R') # A or G
        @test v == [1.0, 0.0, 1.0, 0.0]
        fill_tip_likelihood!(v, dna, 'N')
        @test v == [1.0, 1.0, 1.0, 1.0]
        fill_tip_likelihood!(v, dna, '-')
        @test v == [1.0, 1.0, 1.0, 1.0]

        rna = RNAAlphabet()
        @test nstates(rna) == 4
        @test symbols(rna) == ["A", "C", "G", "U"]

        aa = AAAlphabet()
        @test nstates(aa) == 20
        @test state_index(aa, 'A') == 1
        @test state_index(aa, 'V') == 20
        vaa = zeros(20)
        fill_tip_likelihood!(vaa, aa, 'B') # D or N
        @test sum(vaa) == 2.0
        @test vaa[state_index(aa, 'D')] == 1.0
        @test vaa[state_index(aa, 'N')] == 1.0
        fill_tip_likelihood!(vaa, aa, 'X')
        @test all(==(1.0), vaa)

        cod_std = CodonAlphabet(STANDARD_GENETIC_CODE)
        @test nstates(cod_std) == 61
        @test chars_per_site(cod_std) == 3
        @test state_index(cod_std, "ATG") > 0
        @test state_index(cod_std, "TAA") == 0 # stop codon
        @test state_index(cod_std, "TAG") == 0
        @test state_index(cod_std, "TGA") == 0

        cod_mt = CodonAlphabet(VERTEBRATE_MITOCHONDRIAL_CODE)
        @test nstates(cod_mt) == 60
        @test state_index(cod_mt, "TGA") > 0 # Trp in vertebrate mtDNA
        @test state_index(cod_mt, "AGA") == 0 # stop in vertebrate mtDNA

        vc = zeros(61)
        fill_tip_likelihood!(vc, cod_std, "AAN") # AAA, AAC, AAG, AAT -> all 4 are sense
        @test sum(vc) == 4.0
        fill_tip_likelihood!(vc, cod_std, "---")
        @test all(==(1.0), vc)
    end

    @testset "Alignments, Compression & I/O" begin
        fasta_str = """
        >t1
        ACGTAACCGGTT
        >t2
        ACGTAACCTGTT
        >t3
        ACGTAACCTGTA
        """
        aln = parse_fasta(fasta_str, DNAAlphabet())
        @test ntaxa(aln) == 3
        @test nsites(aln) == 12
        @test npatterns(aln) < nsites(aln) # compression works
        @test sum(aln.patterns.weights) == 12
        freqs = empirical_frequencies(aln)
        @test isapprox(sum(freqs), 1.0; atol=1e-12)

        # Round-trip FASTA, PHYLIP, NEXUS
        mktempdir() do dir
            fp = joinpath(dir, "test.fasta")
            write_fasta(fp, aln)
            aln_f = read_fasta(fp, DNAAlphabet())
            @test aln_f.taxa == aln.taxa
            @test aln_f.sequences == aln.sequences

            pp = joinpath(dir, "test.phy")
            write_phylip(pp, aln)
            aln_p = read_phylip(pp, DNAAlphabet())
            @test aln_p.taxa == aln.taxa
            @test aln_p.sequences == aln.sequences

            np = joinpath(dir, "test.nex")
            write_nexus_alignment(np, aln)
            aln_n = read_nexus_alignment(np)
            @test aln_n.taxa == aln.taxa
            @test aln_n.sequences == aln.sequences
        end

        # Interleaved PHYLIP parsing
        interleaved_phy = """
        3 8
        t1 ACGT
        t2 ACGA
        t3 TTGA

        AACC
        AACC
        GGCC
        """
        aln_il = parse_phylip(interleaved_phy, DNAAlphabet())
        @test nsites(aln_il) == 8
        @test aln_il.sequences[1] == "ACGTAACC"
        @test aln_il.sequences[3] == "TTGAGGCC"

        # DNA -> Codon & Partitioned mixed DNA + Codon + AA alignment
        cod_aln = dna_to_codon_alignment(aln)
        @test nsites(cod_aln) == 4
        @test nstates(cod_aln) == 61

        aa_aln = SiteAlignment(["t1", "t2", "t3"], ["ACDE", "ACDF", "ACGF"], AAAlphabet())
        pa = PartitionedAlignment(["dna" => aln, "codon" => cod_aln, "protein" => aa_aln])
        @test npartitions(pa) == 3
        @test ntaxa(pa) == 3
        @test nsites(pa) == 12 + 4 + 4
        @test pa["codon"].alphabet isa CodonAlphabet
        @test pa["protein"].alphabet isa AAAlphabet
    end

    @testset "Trees, Newick, NJ, UPGMA & RF Distance" begin
        nwk = "((A:0.1,B:0.1):0.2,(C:0.15,D:0.15):0.15);"
        tt = read_newick(nwk; rooted=true)
        @test tt isa TimeTree
        @test ntips(tt) == 4
        @test root_node(tt) == 5 # APE numbering: ntips + 1
        @test is_valid_timetree(tt)
        @test isapprox(root_height(tt), 0.3; atol=1e-6)
        @test isapprox(tree_length(tt), 0.85; atol=1e-6)

        # Round-trip Newick
        nwk_out = write_newick(tt)
        tt2 = read_newick(nwk_out; rooted=true)
        @test rf_distance(tt, tt2) == 0

        # Extended BEAST/ReMASTER metadata Newick
        meta_nwk = "((tip1[&type=\"Y1\",time=10.0]:2.0,tip2[&type=\"Y2\",time=12.0]:4.0)[&type=\"Y1\"]:3.0,tip3[&type=\"Y1\",time=11.0]:6.0)[&type=\"Y1\"];"
        tt_meta = read_newick(meta_nwk; rooted=true)
        @test tt_meta.node_metadata[1]["type"] == "Y1"
        @test tt_meta.tip_dates == [10.0, 12.0, 11.0]
        @test tt_meta.max_tip_date == 12.0
        @test is_valid_timetree(tt_meta)
        @test isapprox(tt_meta.node_heights[2], 0.0; atol=1e-8)
        @test isapprox(tt_meta.node_heights[1], 2.0; atol=1e-8)

        # NJ & UPGMA builders
        taxa = ["A", "B", "C", "D"]
        D = [0.0 0.2 0.6 0.6;
             0.2 0.0 0.6 0.6;
             0.6 0.6 0.0 0.2;
             0.6 0.6 0.2 0.0]
        nj = neighbor_joining(D, taxa)
        @test nj isa UnrootedTree
        @test ntips(nj) == 4
        @test root_node(nj) == 5
        @test rf_distance(nj, tt) == 0

        up = upgma(D, taxa; tip_dates=[0.0, 0.0, 0.0, 0.0])
        @test up isa TimeTree
        @test is_valid_timetree(up)
        @test rf_distance(up, tt) == 0

        # Copy & zero-alloc rollback
        up_copy = copy(up)
        up.node_heights[root_node(up)] += 1.0
        sync_branch_lengths!(up)
        copy_into!(up, up_copy)
        @test up.node_heights == up_copy.node_heights
        @test up.branch_length == up_copy.branch_length
    end
end
