#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/compare_iqtree.jl
# Head-to-head comparison of PhyloInference.jl against IQ-TREE 3.1.4:
#   1. Exact log-likelihood at IQ-TREE 3's fitted ML tree & parameters
#   2. Independent full ML optimization (PhyloInference.fit_ml vs IQ-TREE 3)
# across DNA GTR+FO+G4, AA LG+G4, Codon GY+FQ / GY+F3X4, and Mixed DNA+AA!
# ==============================================================================

using PhyloInference
using Distributions
using Printf

const DATA_DIR = joinpath(@__DIR__, "data")
const IQ_DIR   = joinpath(@__DIR__, "out_iqtree")

function parse_iqtree_metric(path::String, pat::Regex)
    txt = read(path, String)
    m = match(pat, txt)
    m === nothing && error("Pattern $pat not found in $path")
    return parse(Float64, m.captures[1])
end

function main()
    println("="^88)
    println("HEAD-TO-HEAD COMPARISON: PhyloInference.jl vs IQ-TREE 3.1.4")
    println("="^88)

    # --------------------------------------------------------------------------
    # 1. DNA GTR+FO+G4
    # --------------------------------------------------------------------------
    aln_dna = read_fasta(joinpath(DATA_DIR, "dna_gtr_g4.fasta"), DNAAlphabet())
    iq_dna_tree = read_newick(read(joinpath(IQ_DIR, "dna_gtr_g4.treefile"), String); rooted=false)
    iq_dna_file = joinpath(IQ_DIR, "dna_gtr_g4.iqtree")
    iq_dna_ll = parse_iqtree_metric(iq_dna_file, r"Log-likelihood of the tree:\s+([-0-9.]+)")
    iq_dna_tl = parse_iqtree_metric(iq_dna_file, r"Total tree length \(sum of branch lengths\):\s+([0-9.]+)")
    iq_dna_alpha = parse_iqtree_metric(iq_dna_file, r"Gamma shape alpha:\s+([0-9.]+)")
    iq_er = [
        parse_iqtree_metric(iq_dna_file, r"A-C:\s+([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"A-G:\s+([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"A-T:\s+([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"C-G:\s+([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"C-T:\s+([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"G-T:\s+([0-9.]+)"),
    ]
    iq_pi = [
        parse_iqtree_metric(iq_dna_file, r"pi\(A\)\s*=\s*([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"pi\(C\)\s*=\s*([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"pi\(G\)\s*=\s*([0-9.]+)"),
        parse_iqtree_metric(iq_dna_file, r"pi\(T\)\s*=\s*([0-9.]+)"),
    ]

    # Exact logL at IQ-TREE's tree & parameters (note: IQ-TREE uses :mean DiscreteGamma by default)
    pi_ll_at_iq_dna = tree_loglikelihood(aln_dna, iq_dna_tree, GTR(iq_er, iq_pi), DiscreteGamma(iq_dna_alpha, 4; method=:mean))

    # Independent full ML in PhyloInference.jl starting from NJ tree
    nj_dna = neighbor_joining(aln_dna)
    model_dna = @phylomodel begin
        pi    ~ Dirichlet(ones(4))
        er    ~ Dirichlet(ones(6))
        alpha ~ Exponential(1.0)
        Q     := GTR(er, pi)
        rhas  := DiscreteGamma(alpha, 4)
        tree  ~ (UniformTreePrior(branch_prior=nothing) => nj_dna)
        seq   ~ PhyloCTMC(tree, Q; rate_model=rhas)
        clamp!(seq, aln_dna)
    end
    t0 = time()
    fit_dna = fit_ml(model_dna; optimize_topology=true, max_rounds=8, max_lbfgs_iters=120)
    dt_dna = time() - t0
    er_norm = fit_dna.params[:er] ./ fit_dna.params[:er][6]

    println("\n[1] DNA GTR+FO+G4 (8 taxa, 1200 bp)")
    @printf("  Fixed-tree logL @ IQ-TREE params: PhyloInference = %.6f | IQ-TREE3 = %.4f | diff = %.6f\n",
            pi_ll_at_iq_dna, iq_dna_ll, pi_ll_at_iq_dna - iq_dna_ll)
    @printf("  Independent ML logL:              PhyloInference = %.4f | IQ-TREE3 = %.4f | diff = %.4f (%.2fs)\n",
            fit_dna.loglikelihood, iq_dna_ll, fit_dna.loglikelihood - iq_dna_ll, dt_dna)
    @printf("  RF distance (PhyloInference vs IQ-TREE3): %d\n", rf_distance(fit_dna.trees[:tree], iq_dna_tree))
    @printf("  Tree length:                      PhyloInference = %.4f | IQ-TREE3 = %.4f\n", tree_length(fit_dna.trees[:tree]), iq_dna_tl)
    @printf("  Gamma alpha:                      PhyloInference = %.4f | IQ-TREE3 = %.4f\n", fit_dna.params[:alpha], iq_dna_alpha)
    @printf("  GTR rates (rel G-T=1):            PhyloInference = %s | IQ-TREE3 = %s\n",
            string(round.(er_norm, digits=3)), string(round.(iq_er, digits=3)))
    @printf("  Base freqs pi:                    PhyloInference = %s | IQ-TREE3 = %s\n",
            string(round.(fit_dna.params[:pi], digits=4)), string(round.(iq_pi, digits=4)))

    # --------------------------------------------------------------------------
    # 2. Amino Acid LG+G4
    # --------------------------------------------------------------------------
    aln_aa = read_fasta(joinpath(DATA_DIR, "aa_lg_g4.fasta"), AAAlphabet())
    iq_aa_tree = read_newick(read(joinpath(IQ_DIR, "aa_lg_g4.treefile"), String); rooted=false)
    iq_aa_file = joinpath(IQ_DIR, "aa_lg_g4.iqtree")
    iq_aa_ll = parse_iqtree_metric(iq_aa_file, r"Log-likelihood of the tree:\s+([-0-9.]+)")
    iq_aa_tl = parse_iqtree_metric(iq_aa_file, r"Total tree length \(sum of branch lengths\):\s+([0-9.]+)")
    iq_aa_alpha = parse_iqtree_metric(iq_aa_file, r"Gamma shape alpha:\s+([0-9.]+)")

    pi_ll_at_iq_aa = tree_loglikelihood(aln_aa, iq_aa_tree, LG(), DiscreteGamma(iq_aa_alpha, 4; method=:mean))

    nj_aa = neighbor_joining(aln_aa)
    model_aa = @phylomodel begin
        alpha ~ Exponential(1.0)
        Q     := LG()
        rhas  := DiscreteGamma(alpha, 4)
        tree  ~ (UniformTreePrior(branch_prior=nothing) => nj_aa)
        seq   ~ PhyloCTMC(tree, Q; rate_model=rhas)
        clamp!(seq, aln_aa)
    end
    t0 = time()
    fit_aa = fit_ml(model_aa; optimize_topology=true, max_rounds=8, max_lbfgs_iters=100)
    dt_aa = time() - t0

    println("\n[2] Amino Acid LG+G4 (8 taxa, 500 aa)")
    @printf("  Fixed-tree logL @ IQ-TREE params: PhyloInference = %.6f | IQ-TREE3 = %.4f | diff = %.6f\n",
            pi_ll_at_iq_aa, iq_aa_ll, pi_ll_at_iq_aa - iq_aa_ll)
    @printf("  Independent ML logL:              PhyloInference = %.4f | IQ-TREE3 = %.4f | diff = %.4f (%.2fs)\n",
            fit_aa.loglikelihood, iq_aa_ll, fit_aa.loglikelihood - iq_aa_ll, dt_aa)
    @printf("  RF distance (PhyloInference vs IQ-TREE3): %d\n", rf_distance(fit_aa.trees[:tree], iq_aa_tree))
    @printf("  Tree length:                      PhyloInference = %.4f | IQ-TREE3 = %.4f\n", tree_length(fit_aa.trees[:tree]), iq_aa_tl)
    @printf("  Gamma alpha:                      PhyloInference = %.4f | IQ-TREE3 = %.4f\n", fit_aa.params[:alpha], iq_aa_alpha)

    # --------------------------------------------------------------------------
    # 3. Codon GY94 (GY+FQ uniform & GY+F3X4)
    # --------------------------------------------------------------------------
    aln_cod = dna_to_codon_alignment(read_fasta(joinpath(DATA_DIR, "codon_gy94.fasta"), DNAAlphabet()))
    iq_cod_tree = read_newick(read(joinpath(IQ_DIR, "codon_gy_fq.treefile"), String); rooted=false)
    iq_cod_file = joinpath(IQ_DIR, "codon_gy_fq.iqtree")
    iq_cod_ll = parse_iqtree_metric(iq_cod_file, r"Log-likelihood of the tree:\s+([-0-9.]+)")
    iq_cod_tl = parse_iqtree_metric(iq_cod_file, r"Total tree length \(sum of branch lengths\):\s+([0-9.]+)")
    iq_cod_omega = parse_iqtree_metric(iq_cod_file, r"Nonsynonymous/synonymous ratio \(omega\):\s+([0-9.]+)")
    iq_cod_kappa = parse_iqtree_metric(iq_cod_file, r"Transition/transversion ratio \(kappa\):\s+([0-9.]+)")

    # Note: IQ-TREE codon branch lengths are measured in expected nucleotide subs per CODON (same as ours: 1.0/codon!)
    pi_ll_at_iq_cod = tree_loglikelihood(aln_cod, iq_cod_tree, GY94(iq_cod_omega, iq_cod_kappa))

    nj_cod = neighbor_joining(aln_cod)
    model_cod = @phylomodel begin
        omega ~ LogNormal(0.0, 1.0)
        kappa ~ LogNormal(1.0, 1.0)
        Q     := GY94(omega, kappa)
        tree  ~ (UniformTreePrior(branch_prior=nothing) => nj_cod)
        seq   ~ PhyloCTMC(tree, Q)
        clamp!(seq, aln_cod)
    end
    t0 = time()
    fit_cod = fit_ml(model_cod; optimize_topology=true, max_rounds=6, max_lbfgs_iters=80)
    dt_cod = time() - t0

    println("\n[3a] Codon GY+FQ (6 taxa, 300 codons = 900 bp)")
    @printf("  Fixed-tree logL @ IQ-TREE params: PhyloInference = %.6f | IQ-TREE3 = %.4f | diff = %.6f\n",
            pi_ll_at_iq_cod, iq_cod_ll, pi_ll_at_iq_cod - iq_cod_ll)
    @printf("  Independent ML logL:              PhyloInference = %.4f | IQ-TREE3 = %.4f | diff = %.4f (%.2fs)\n",
            fit_cod.loglikelihood, iq_cod_ll, fit_cod.loglikelihood - iq_cod_ll, dt_cod)
    @printf("  RF distance (PhyloInference vs IQ-TREE3): %d\n", rf_distance(fit_cod.trees[:tree], iq_cod_tree))
    @printf("  Tree length:                      PhyloInference = %.4f | IQ-TREE3 = %.4f\n", tree_length(fit_cod.trees[:tree]), iq_cod_tl)
    @printf("  omega (dN/dS):                    PhyloInference = %.4f | IQ-TREE3 = %.4f\n", fit_cod.params[:omega], iq_cod_omega)
    @printf("  kappa (Ts/Tv):                    PhyloInference = %.4f | IQ-TREE3 = %.4f\n", fit_cod.params[:kappa], iq_cod_kappa)

    # Also check GY+F3X4
    iq_f3_tree = read_newick(read(joinpath(IQ_DIR, "codon_gy_f3x4.treefile"), String); rooted=false)
    iq_f3_file = joinpath(IQ_DIR, "codon_gy_f3x4.iqtree")
    iq_f3_ll = parse_iqtree_metric(iq_f3_file, r"Log-likelihood of the tree:\s+([-0-9.]+)")
    iq_f3_omega = parse_iqtree_metric(iq_f3_file, r"Nonsynonymous/synonymous ratio \(omega\):\s+([0-9.]+)")
    iq_f3_kappa = parse_iqtree_metric(iq_f3_file, r"Transition/transversion ratio \(kappa\):\s+([0-9.]+)")
    f3x4 = f3x4_codon_frequencies(aln_cod; pseudocount=0.0)
    pi_ll_at_iq_f3 = tree_loglikelihood(aln_cod, iq_f3_tree, GY94(iq_f3_omega, iq_f3_kappa, f3x4))
    println("\n[3b] Codon GY+F3X4 (exact point likelihood check)")
    @printf("  Fixed-tree logL @ IQ-TREE params: PhyloInference = %.6f | IQ-TREE3 = %.4f | diff = %.6f\n",
            pi_ll_at_iq_f3, iq_f3_ll, pi_ll_at_iq_f3 - iq_f3_ll)

    # --------------------------------------------------------------------------
    # 4. Mixed-Datatype Partitioned DNA (HKY) + AA (LG), Linked Tree
    # --------------------------------------------------------------------------
    aln_mix_dna = read_fasta(joinpath(DATA_DIR, "mixed_dna.fasta"), DNAAlphabet())
    aln_mix_aa  = read_fasta(joinpath(DATA_DIR, "mixed_aa.fasta"), AAAlphabet())
    iq_mix_tree = read_newick(read(joinpath(IQ_DIR, "mixed_dna_aa.treefile"), String); rooted=false)
    iq_mix_file = joinpath(IQ_DIR, "mixed_dna_aa.iqtree")
    iq_mix_ll = parse_iqtree_metric(iq_mix_file, r"Log-likelihood of the tree:\s+([-0-9.]+)")
    iq_mix_tl = parse_iqtree_metric(iq_mix_file, r"Total tree length \(sum of branch lengths\):\s+([0-9.]+)")

    nj_mix = neighbor_joining(aln_mix_dna)
    emp_mix_pi = empirical_frequencies(aln_mix_dna; pseudocount=0.0)
    model_mix = @phylomodel begin
        pi_dna <- emp_mix_pi
        kappa  ~ LogNormal(1.0, 1.0)
        Q_dna  := HKY85(kappa, pi_dna)
        Q_aa   := LG()
        tree   ~ (UniformTreePrior(branch_prior=nothing) => nj_mix)
        seq_dna ~ PhyloCTMC(tree, Q_dna)
        seq_aa  ~ PhyloCTMC(tree, Q_aa)
        clamp!(seq_dna, aln_mix_dna)
        clamp!(seq_aa,  aln_mix_aa)
    end
    t0 = time()
    fit_mix = fit_ml(model_mix; optimize_topology=true, max_rounds=6, max_lbfgs_iters=80)
    dt_mix = time() - t0

    println("\n[4] Mixed-Datatype Partitioned DNA(HKY) + AA(LG) (6 taxa, 600 bp + 300 aa)")
    @printf("  Independent ML logL:              PhyloInference = %.4f | IQ-TREE3 = %.4f | diff = %.4f (%.2fs)\n",
            fit_mix.loglikelihood, iq_mix_ll, fit_mix.loglikelihood - iq_mix_ll, dt_mix)
    @printf("  RF distance (PhyloInference vs IQ-TREE3): %d\n", rf_distance(fit_mix.trees[:tree], iq_mix_tree))
    @printf("  Tree length:                      PhyloInference = %.4f | IQ-TREE3 = %.4f\n", tree_length(fit_mix.trees[:tree]), iq_mix_tl)
    println("="^88)
end

main()
