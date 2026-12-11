# Tutorials & Graphical Model DSL

## 1. Unrooted Nucleotide GTR+G4 ML & Bayesian Analysis

```julia
using PhyloInference, Distributions

aln = read_fasta("alignment.fasta", DNAAlphabet())
init_tree = neighbor_joining(aln)

model = @phylomodel begin
    pi    ~ Dirichlet(ones(4))
    er    ~ Dirichlet(ones(6))
    alpha ~ Exponential(1.0)
    Q     := GTR(er, pi)
    rhas  := DiscreteGamma(alpha, 4)
    tree  ~ (UniformTreePrior(branch_prior=Exponential(0.1)) => init_tree)
    seq   ~ PhyloCTMC(tree, Q; rate_model=rhas)
    clamp!(seq, aln)
end

res_ml = fit_ml(model)
post   = sample_mcmc(model; n_iter=5000, burnin=1000, continuous_sampler=:NUTS)
```

## 2. Codon Selection (`GY94` / `MG94` + Mixture Classes)

```julia
cod_aln = dna_to_codon_alignment(read_fasta("coding_dna.fasta", DNAAlphabet()))
f3x4    = f3x4_codon_frequencies(cod_aln)
init_tr = neighbor_joining(cod_aln)

model = @phylomodel begin
    omega ~ LogNormal(0.0, 0.5)
    kappa ~ LogNormal(0.7, 0.5)
    Q     := GY94(omega, kappa, f3x4)
    tree  ~ (UniformTreePrior() => init_tr)
    seq   ~ PhyloCTMC(tree, Q)
    clamp!(seq, cod_aln)
end

res_map = fit_map(model)
```

## 3. Mixed DNA + Codon + Amino Acid Partitioned TimeTree

```julia
model = @phylomodel begin
    kappa ~ LogNormal(1.0, 0.5)
    omega ~ LogNormal(-0.5, 0.5)
    rate  ~ LogNormal(-4.0, 1.0)
    Ne    ~ LogNormal(1.0, 1.0)

    Q_dna := HKY85(kappa, empirical_frequencies(aln_dna))
    Q_cod := GY94(omega, kappa)
    Q_aa  := LG()
    clock := StrictClock(rate)

    tree  ~ (ConstantCoalescentPrior(Ne) => init_timetree)
    seq1  ~ PhyloCTMC(tree, Q_dna; clock=clock)
    seq2  ~ PhyloCTMC(tree, Q_cod; clock=clock)
    seq3  ~ PhyloCTMC(tree, Q_aa;  clock=clock)

    clamp!(seq1, aln_dna)
    clamp!(seq2, aln_cod)
    clamp!(seq3, aln_aa)
end

post = sample_mcmc(model; n_iter=5000, burnin=1000, continuous_sampler=:NUTS)
mcc  = mcc_tree(TimeTree[t for t in post.trees[:tree]])
write_beast_log("mixed_run.log", post)
write_beast_trees("mixed_run.trees", post)
```
