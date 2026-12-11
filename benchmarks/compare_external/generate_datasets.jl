#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/generate_datasets.jl
# Generates reproducible molecular sequence alignments (DNA, AA, Codon, Mixed
# DNA+AA, and Heterochronous Dated DNA) for head-to-head validation against
# IQ-TREE 3, BEAST 2, BEAST X, MrBayes, and RevBayes.
# ==============================================================================

using PhyloInference
using Random

const DATA_DIR = joinpath(@__DIR__, "data")
mkpath(DATA_DIR)

function main()
    # 1. 8-taxon Unrooted DNA (1,200 sites, GTR + G4)
    rng1 = MersenneTwister(202601)
    true_dna_nwk = "((t1:0.08,t2:0.09):0.12,(t3:0.07,t4:0.10):0.11,((t5:0.09,t6:0.08):0.13,(t7:0.10,t8:0.07):0.10):0.09);"
    tr_dna = read_newick(true_dna_nwk; rooted=false)
    sub_gtr = GTR([1.0, 4.5, 0.8, 1.2, 3.8, 1.0], [0.30, 0.20, 0.22, 0.28])
    rhas_dna = DiscreteGamma(0.8, 4)
    aln_dna = simulate_alignment(tr_dna, sub_gtr, 1200; rate_model=rhas_dna, rng=rng1)

    write_fasta(joinpath(DATA_DIR, "dna_gtr_g4.fasta"), aln_dna)
    write_phylip(joinpath(DATA_DIR, "dna_gtr_g4.phy"), aln_dna)
    write_nexus_alignment(joinpath(DATA_DIR, "dna_gtr_g4.nex"), aln_dna)
    write(joinpath(DATA_DIR, "dna_gtr_g4.true.nwk"), write_newick(tr_dna) * "\n")

    # 2. 8-taxon Unrooted Amino Acid (500 sites, LG + G4)
    rng2 = MersenneTwister(202602)
    sub_aa = LG()
    rhas_aa = DiscreteGamma(1.0, 4)
    aln_aa = simulate_alignment(tr_dna, sub_aa, 500; rate_model=rhas_aa, rng=rng2)

    write_fasta(joinpath(DATA_DIR, "aa_lg_g4.fasta"), aln_aa)
    write_phylip(joinpath(DATA_DIR, "aa_lg_g4.phy"), aln_aa)
    write(joinpath(DATA_DIR, "aa_lg_g4.true.nwk"), write_newick(tr_dna) * "\n")

    # 3. 6-taxon Unrooted Codon (300 codons = 900 nt, GY94 omega=0.25, kappa=3.5)
    rng3 = MersenneTwister(202603)
    true_cod_nwk = "((c1:0.10,c2:0.12):0.15,(c3:0.09,c4:0.11):0.14,(c5:0.13,c6:0.10):0.12);"
    tr_cod = read_newick(true_cod_nwk; rooted=false)
    sub_cod = GY94(0.25, 3.5)
    aln_cod = simulate_alignment(tr_cod, sub_cod, 300; rng=rng3)

    write_fasta(joinpath(DATA_DIR, "codon_gy94.fasta"), aln_cod)
    write_phylip(joinpath(DATA_DIR, "codon_gy94.phy"), aln_cod)
    write(joinpath(DATA_DIR, "codon_gy94.true.nwk"), write_newick(tr_cod) * "\n")

    # 4. 6-taxon Mixed-Datatype Partitioned (DNA 600 bp HKY85 + AA 300 aa LG)
    rng4 = MersenneTwister(202604)
    aln_mix_dna = simulate_alignment(tr_cod, HKY85(3.5, [0.30, 0.20, 0.22, 0.28]), 600; rng=rng4)
    aln_mix_aa  = simulate_alignment(tr_cod, LG(), 300; rng=rng4)
    write_fasta(joinpath(DATA_DIR, "mixed_dna.fasta"), aln_mix_dna)
    write_fasta(joinpath(DATA_DIR, "mixed_aa.fasta"), aln_mix_aa)
    write(joinpath(DATA_DIR, "mixed_partitions.nex"), """#nexus
begin sets;
    charset part_dna = $(joinpath(DATA_DIR, "mixed_dna.fasta")): 1-600;
    charset part_aa  = $(joinpath(DATA_DIR, "mixed_aa.fasta")): 1-300;
    charpartition mine = HKY:part_dna, LG:part_aa;
end;
""")

    # 5. 6-taxon Heterochronous Dated DNA (1,000 bp, HKY85 + StrictClock + ConstantCoalescent)
    # Tip sampling times: s1=2018.0, s2=2019.0, s3=2020.0, s4=2021.0, s5=2022.0, s6=2022.0
    # max_tip_date = 2022.0 -> tip heights: s1=4.0, s2=3.0, s3=2.0, s4=1.0, s5=0.0, s6=0.0
    # Internal heights: p(s1,s2)=6.0, p(s3,s4)=4.0, p(s5,s6)=2.0, p(p34,p56)=7.0, root=10.0
    rng5 = MersenneTwister(202605)
    dated_nwk = "((s1[&time=2018.0]:2.0,s2[&time=2019.0]:3.0):4.0,((s3[&time=2020.0]:2.0,s4[&time=2021.0]:3.0):3.0,(s5[&time=2022.0]:2.0,s6[&time=2022.0]:2.0):5.0):3.0);"
    tr_dated = read_newick(dated_nwk; rooted=true)
    @assert is_valid_timetree(tr_dated)
    @assert isapprox(root_height(tr_dated), 10.0; atol=1e-8)

    sub_dated = HKY85(4.0, [0.30, 0.20, 0.22, 0.28])
    clk_dated = StrictClock(0.02)
    aln_dated = simulate_alignment(tr_dated, sub_dated, 1000; clock=clk_dated, rng=rng5)

    write_fasta(joinpath(DATA_DIR, "dated_het.fasta"), aln_dated)
    write_nexus_alignment(joinpath(DATA_DIR, "dated_het.nex"), aln_dated)
    write(joinpath(DATA_DIR, "dated_het.true.nwk"), write_newick(tr_dated) * "\n")

    println("Generated all 5 shared benchmark datasets in: ", DATA_DIR)
    println("  DNA GTR+G4 exact logL at truth:      ", tree_loglikelihood(aln_dna, tr_dna, sub_gtr, rhas_dna))
    println("  AA LG+G4 exact logL at truth:        ", tree_loglikelihood(aln_aa, tr_dna, sub_aa, rhas_aa))
    println("  Codon GY94 exact logL at truth:      ", tree_loglikelihood(aln_cod, tr_cod, sub_cod))
    println("  Mixed DNA+AA exact logL at truth:    ", tree_loglikelihood(aln_mix_dna, tr_cod, HKY85(3.5, [0.30, 0.20, 0.22, 0.28])) + tree_loglikelihood(aln_mix_aa, tr_cod, LG()))
    println("  Dated Het HKY exact logL at truth:   ", tree_loglikelihood(aln_dated, tr_dated, sub_dated, UniformRates(), clk_dated))
    println("  Dated Het Coal(Ne=4.0) logP at truth:", tree_logpdf(ConstantCoalescentPrior(4.0), tr_dated))
end

main()
