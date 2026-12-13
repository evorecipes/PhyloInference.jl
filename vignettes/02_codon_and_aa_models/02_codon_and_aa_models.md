# Amino Acid, Codon, and Mixed-Datatype Phylogenetic Models
Simon Frost


## Overview

`PhyloInference.jl` natively supports **20-state amino acid models** (`LG`, `WAG`, `JTT`, `Dayhoff`, `GTR_AA`), **61-state codon selection models** (`GY94`, `MG94`, `ECM_default` with `f3x4_codon_frequencies`), and **mixed-datatype partitioned models** sharing a common phylogeny.

For 20-state AA and 61-state Codon ML optimization, `fit_ml` automatically uses the **eigenspace directional Newton solver** ($Z_{k,p,c} = (U^\top q_{\text{top}})_{k,p,c}(U^{-1} f_{\text{bot}})_{k,p,c}$), computing 2 DGEMMs once per edge and running exact 1st/2nd-derivative Newton steps with zero matrix builds per iteration.

## Setup

``` julia
using PhyloInference
using Distributions
using Random
using Statistics
using Printf

rng = MersenneTwister(2027)
```

## 1. Protein Alignment under `LG + G4`

``` julia
tr_nwk = "(((T1:0.12,T2:0.15):0.10,(T3:0.11,T4:0.14):0.09):0.13,((T5:0.16,T6:0.09):0.11,(T7:0.12,T8:0.13):0.10):0.12);"
true_tr = read_newick(tr_nwk; rooted = false)

aln_aa = simulate_alignment(true_tr, LG(), 300; rate_model = DiscreteGamma(0.7, 4), clock = NoClock(), rng = rng)
nj_aa  = neighbor_joining(pairwise_distances(aln_aa), taxa_names(aln_aa))

dag_aa = @phylomodel begin
    alpha ~ Exponential(1.0)
    Q     := LG()
    rhas  := DiscreteGamma(alpha, 4)
    tree  ~ (UniformTreePrior() => copy(nj_aa))
    seq   ~ PhyloCTMC(tree, Q; rate_model = rhas)
    clamp!(seq, aln_aa)
end

t0 = time_ns()
res_aa = fit_ml(dag_aa; use_directional = true)
el_aa = (time_ns() - t0) / 1e9
@printf("AA LG+G4 ML (directional eigenspace): %.3fs | logL = %.2f | alpha = %.3f (true 0.70) | RF = %d\n",
        el_aa, res_aa.loglikelihood, res_aa.params[:alpha], rf_distance(res_aa.trees[:tree], true_tr))
```

```
AA LG+G4 ML (directional eigenspace): 0.337s | logL = -2814.20 | alpha = 0.712 (true 0.70) | RF = 0
```

## 2. Codon Selection (`GY94`) with F3x4 Equilibrium Frequencies

Under Goldman & Yang (1994), nonsynonymous substitutions are scaled by $\omega = dN/dS$ and transitions by $\kappa$:

$$
Q_{ij} \propto \begin{cases}
\pi_j & \text{synonymous transversion} \\
\kappa \pi_j & \text{synonymous transition} \\
\omega \pi_j & \text{nonsynonymous transversion} \\
\omega \kappa \pi_j & \text{nonsynonymous transition}
\end{cases}
$$

Here we simulate purifying selection ($\omega = 0.25$, $\kappa = 3.0$) across 200 sense codons and recover $(\omega, \kappa)$ by ML:

``` julia
cod_alpha = CodonAlphabet(STANDARD_GENETIC_CODE)
Q_cod_true = GY94(0.25, 3.0; alphabet = cod_alpha)
aln_cod = simulate_alignment(true_tr, Q_cod_true, 200; rate_model = UniformRates(), clock = NoClock(), rng = rng)

f3x4 = f3x4_codon_frequencies(aln_cod)
nj_cod = neighbor_joining(pairwise_distances(aln_cod), taxa_names(aln_cod))

dag_cod = @phylomodel begin
    omega ~ LogNormal(0.0, 1.0)
    kappa ~ LogNormal(1.0, 1.0)
    Q     := GY94(omega, kappa, f3x4)
    tree  ~ (UniformTreePrior() => copy(nj_cod))
    seq   ~ PhyloCTMC(tree, Q)
    clamp!(seq, aln_cod)
end

t0 = time_ns()
res_cod = fit_ml(dag_cod; use_directional = true)
el_cod = (time_ns() - t0) / 1e9
@printf("Codon GY94 ML: %.3fs | logL = %.2f | omega = %.3f (true 0.25) | kappa = %.3f (true 3.00) | RF = %d\n",
        el_cod, res_cod.loglikelihood, res_cod.params[:omega], res_cod.params[:kappa],
        rf_distance(res_cod.trees[:tree], true_tr))
```

```
Codon GY94 ML: 0.313s | logL = -2225.32 | omega = 0.249 (true 0.25) | kappa = 3.790 (true 3.00) | RF = 0
```

## 3. Mixed DNA + Amino Acid Partitioned Model

Multiple `PhyloCTMC` nodes with different alphabets and rate multipliers can share a single `tree` node inside one `@phylomodel`:

``` julia
aln_dna = simulate_alignment(true_tr, HKY85(3.5, [0.28, 0.22, 0.22, 0.28]), 400; clock = NoClock(), rng = rng)
pi_dna  = empirical_frequencies(aln_dna)

dag_mix = @phylomodel begin
    kappa   ~ LogNormal(1.0, 0.8)
    alpha   ~ Exponential(1.0)
    aa_mult ~ LogNormal(0.0, 0.5)
    Q_dna   := HKY85(kappa, pi_dna)
    Q_aa    := LG()
    rhas_aa := DiscreteGamma(alpha, 4)
    tree    ~ (UniformTreePrior() => copy(nj_aa))
    seq_dna ~ PhyloCTMC(tree, Q_dna)
    seq_aa  ~ PhyloCTMC(tree, Q_aa; rate_model = rhas_aa, rate_multiplier = aa_mult)
    clamp!(seq_dna, aln_dna)
    clamp!(seq_aa,  aln_aa)
end

res_mix = fit_ml(dag_mix)
@printf("Mixed DNA+AA ML: total logL = %.2f | kappa = %.3f | alpha_aa = %.3f | aa_rate_mult = %.3f | RF = %d\n",
        res_mix.loglikelihood, res_mix.params[:kappa], res_mix.params[:alpha],
        res_mix.params[:aa_mult], rf_distance(res_mix.trees[:tree], true_tr))
```

```
Mixed DNA+AA ML: total logL = -5476.97 | kappa = 3.186 | alpha_aa = 0.714 | aa_rate_mult = 1.009 | RF = 0
```
