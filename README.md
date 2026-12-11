# PhyloInference.jl

A modular, high-performance Julia package for **Maximum Likelihood (ML)**, **Maximum A Posteriori (MAP)**, and **full Bayesian (MCMC + HMC/NUTS hybrid)** phylogenetic inference from multiple sequence alignments of **nucleotides**, **codons**, **amino acids**, or **partitioned/mixed** combinations.

## Key Features

- **RevBayes-Style Graphical Model DSL (`@phylomodel`)**: Declarative DAG (`~` stochastic, `:=` deterministic, `<-` constant, `clamp!` observations) with automatic dirty-node propagation, $O(1)$ rollback, and compilation to `LogDensityProblems.jl`.
- **Rich Phylogenetic Model Library**:
  - **Alphabets & I/O**: `DNAAlphabet`, `RNAAlphabet`, `AAAlphabet` (20-state canonical order), `CodonAlphabet` (configurable NCBI genetic codes: Standard, Vertebrate/Invertebrate Mitochondrial, Bacterial); native FASTA, PHYLIP (sequential & interleaved), NEXUS, and extended BEAST/ReMASTER Newick (`[&...]`) parsers & writers; `PartitionedAlignment` mixing DNA + Codon + AA partitions.
  - **Substitution Models**:
    - Nucleotide: `JC69`, `K80`, `F81`, `HKY85`, `TN93` (closed-form), `GTR`
    - Codon: `MG94` (F1x4/F3x4), `GY94` ($\omega = dN/dS$, $\kappa$), `EmpiricalCodonModel` (`ECM_default`)
    - Amino Acid: `LG`, `WAG`, `JTT`, `Dayhoff` (with `+F` support), `PoissonAA`, `GTR_AA`
    - Mixtures: `MixtureSubstitutionModel` (arbitrary profile or codon-class mixtures)
  - **Rate Heterogeneity Across Sites (RHAS)**: `UniformRates`, `DiscreteGamma` (`+G`), `InvariantSites` (`+I`), `GammaInvariant` (`+I+G`), `FreeRate` (`+R`).
  - **Molecular Clocks**: `NoClock`, `StrictClock`, `UncorrelatedRelaxedClock` (`UCLNClock`, `UCEDClock`), `LocalClock`.
  - **Tree Priors**: `UniformTreePrior`, `YulePrior`, `BirthDeathPrior`, `BirthDeathSkylinePrior` (BDSKY), `ConstantCoalescentPrior`, `SkylineCoalescentPrior` (BSP), `SkygridCoalescentPrior` (with GMRF smoothing).
- **High-Performance Native Core**:
  - Site-pattern compression (`SitePatterns`)
  - Double-buffered `(nstates, npatterns, ncats)` partial-likelihood cache (`TreeLikelihoodCache`) with thresholded log-scaling underflow protection
  - Unrolled SIMD 4-state DNA kernel + zero-copy OpenBLAS `DGEMM` 20-state AA & 61-state codon kernels
  - **Linear-time $O(N)$ analytical pruning gradients** (Ji et al. 2020) for branch lengths, `TimeTree` node heights (via smooth `TimeTreeHeightBijector`), and molecular clock rates.
- **Unified ML, MAP & Hybrid Bayesian MCMC + NUTS**:
  - `fit_ml(model)` and `fit_map(model)`: analytical-gradient `LBFGS` interleaved with NNI / Narrow-Exchange topology search.
  - `sample_mcmc(model; continuous_sampler=:NUTS)`: `AbstractMCMC.jl`-compatible hybrid combining exact-Hastings-ratio phylogenetic tree operators (`NarrowExchangeOperator`, `WideExchangeOperator`, `SubtreeSlideOperator`, `UnrootedNNIOperator`, `UpDownOperator`, etc.) with adaptive multinomial `NUTSOperator` / HMC continuous blocks.
  - Diagnostics & outputs: `summarize_posterior` (mean, median, 95% HPD, bulk ESS, split-$\hat{R}$), `clade_credibilities`, `mcc_tree`, BEAST/Tracer `write_beast_log`, and FigTree `write_beast_trees`.
- **Lightweight Weak-Dependency Package Extensions**:
  - **`Phylodynamics.jl`**: APE-indexed bidirectional conversion (`to_phylodynamics_tree`, `to_dated_tree`, `from_phylodynamics_tree`) and first-class `StructuredCoalescentPrior` wrapping `Phylodynamics.colik` for joint epidemiological + phylogenetic inference from sequences.
  - **`BioSequences.jl` / `FASTX.jl`**: Seamless `SiteAlignment` construction from `BioSequence` and `FASTA.Record` objects.
  - **`KernelAbstractions.jl`**: Portable GPU pruning contraction kernel (`gpu_contract_child!`).
- **OKF v0.3 Engineering Wiki**: Full architectural decisions, mathematical specs, benchmarks, and attested computations maintained in [`lab/wiki/`](lab/wiki/index.md).

## Quick Start

### 1. Maximum Likelihood & Bayesian Mixed-Datatype Analysis

```julia
using PhyloInference, Distributions

# Load or simulate DNA, Codon, and Amino Acid alignments
aln_dna = read_fasta("gene1.fasta", DNAAlphabet())
aln_cod = dna_to_codon_alignment(read_fasta("coding.fasta", DNAAlphabet()))
aln_aa  = read_fasta("protein.fasta", AAAlphabet())

init_tree = neighbor_joining(aln_dna)
emp_pi = empirical_frequencies(aln_dna)

model = @phylomodel begin
    pi    <- emp_pi
    kappa ~ LogNormal(1.0, 0.5)
    omega ~ LogNormal(0.0, 0.5)
    alpha ~ Exponential(1.0)

    Q_dna := HKY85(kappa, pi)
    Q_cod := GY94(omega, kappa)
    Q_aa  := LG()
    rhas  := DiscreteGamma(alpha, 4)

    tree ~ (UniformTreePrior(branch_prior=Exponential(0.1)) => init_tree)

    seq_dna ~ PhyloCTMC(tree, Q_dna; rate_model=rhas)
    seq_cod ~ PhyloCTMC(tree, Q_cod)
    seq_aa  ~ PhyloCTMC(tree, Q_aa)

    clamp!(seq_dna, aln_dna)
    clamp!(seq_cod, aln_cod)
    clamp!(seq_aa,  aln_aa)
end

# Unified ML, MAP, and Bayesian MCMC+NUTS on the same model:
ml_fit  = fit_ml(model)
map_fit = fit_map(model)
post    = sample_mcmc(model; n_iter=5000, burnin=1000, continuous_sampler=:NUTS)
summary = summarize_posterior(post)
```

### 2. Joint Epidemiological Phylodynamics with `Phylodynamics.jl`

```julia
using PhyloInference, Phylodynamics, Distributions

# Given a ModelingToolkit/Catalyst demographic process `dm` from Phylodynamics.jl:
model = @phylomodel begin
    kappa   ~ LogNormal(1.0, 0.5)
    rate    ~ LogNormal(-6.0, 1.0)
    epsilon ~ LogNormal(-4.0, 1.0)
    phi     ~ LogNormal(1.0, 0.5)

    Q     := HKY85(kappa, emp_pi)
    clock := StrictClock(rate)
    theta := Dict("epsilon" => epsilon, "phi" => phi, "psi" => 1.0)

    tree ~ (StructuredCoalescentPrior(dm, theta; demes=["Y1", "Y2"], tip_states=states) => init_tt)
    seq  ~ PhyloCTMC(tree, Q; clock=clock)
    clamp!(seq, alignment)
end

post = sample_mcmc(model; n_iter=10_000, burnin=2000, continuous_sampler=:MH)
mcc  = mcc_tree(TimeTree[t for t in post.trees[:tree]])
bdt  = to_dated_tree(mcc; demes=["Y1", "Y2"], tip_states=states)
anc  = Phylodynamics.ace(bdt, theta_hat, dm)
```

## Running Tests & Benchmarks

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. benchmarks/run_benchmarks.jl
julia lab/wiki/references/validate_okf.jl lab/wiki
```
