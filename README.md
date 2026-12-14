# PhyloInference.jl

A modular, high-performance Julia package for **Maximum Likelihood (ML)**, **Maximum A Posteriori (MAP)**, and **full Bayesian (MCMC + HMC/NUTS + NRPT)** phylogenetic and phylodynamic inference from multiple sequence alignments of **nucleotides**, **codons**, **amino acids**, **discrete traits**, **continuous traits**, or **partitioned/mixed** combinations.

## Installation

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/evorecipes/EvorecipesRegistry.git")
Pkg.add("PhyloInference")
```

## Key Features

- **RevBayes-Style Graphical Model DSL (`@phylomodel`)**: Declarative `ModelDAG` (`~` stochastic, `:=` deterministic, `<-` constant, `clamp!` observations) with Markov-blanket dirty propagation, $O(1)$ local rollback, zero-pruning hyperparameter invariance checks, and `LogDensityProblems.jl` compilation.
- **Rich Phylogenetic, Phylodynamic & Phylogeographic Model Library**:
  - **Alphabets & I/O**: `DNAAlphabet`, `RNAAlphabet`, `AAAlphabet` (20-state), `CodonAlphabet` (Standard, Vertebrate/Invertebrate Mitochondrial, Bacterial genetic codes), `DiscreteTraitAlphabet`, and `ContinuousTraitData` (supporting complete, missing, and partially observed coordinates); native FASTA, PHYLIP, NEXUS, and extended BEAST/ReMASTER Newick (`[&...]`) parsers & writers; `PartitionedAlignment` mixing DNA + Codon + AA + trait partitions.
  - **Substitution Models**:
    - Nucleotide: `JC69`, `K80`, `F81`, `HKY85`, `TN93` (closed-form), `GTR`
    - Codon: `MG94`, `GY94` ($\omega = dN/dS$, $\kappa$, `f3x4_codon_frequencies`), `EmpiricalCodonModel` (`ECM_default`)
    - Amino Acid: `LG`, `WAG`, `JTT`, `Dayhoff` (`+F`), `PoissonAA`, `GTR_AA`
    - Mixtures: `MixtureSubstitutionModel`
  - **Rate Heterogeneity Across Sites (RHAS)**: `UniformRates`, `DiscreteGamma` (`+G`, `:mean` & `:median` Yang quartiles), `InvariantSites` (`+I`), `GammaInvariant` (`+I+G`), `FreeRate` (`+R`).
  - **Molecular Clocks**: `NoClock`, `StrictClock`, `UncorrelatedRelaxedClock` (`UCLNClock`, `UCEDClock` with exact $2n-2$ `BranchRatePrior`), `LocalClock`, plus analytical TempEst `clock_signal_check` and `date_unrooted_tree`.
  - **Tree & Phylodynamic Priors**:
    - Standard & nonparametric: `UniformTreePrior`, `YulePrior`, `BirthDeathPrior`, `BirthDeathSkylinePrior` (BDSKY, serial & extant), `ConstantCoalescentPrior`, `CollapsedConstantCoalescentPrior`, `CollapsedPiecewiseCoalescentPrior`, `SkylineCoalescentPrior` (BSP), `SkygridCoalescentPrior` (exact BEAST X `gmrfSkyGridLikelihood` parity + zero-pruning `SkygridBlockOperator`).
    - Differentiable Structured Coalescent ODEs: `IslandStructuredCoalescentPrior` (exact closed-form 2-deme + $M_0$-collapsed matrix-exponential Boole kernel for $D \ge 3$), `ODEStructuredCoalescentPrior`, `SIRStructuredCoalescentPrior`, `TwoDemeSIRStructuredCoalescentPrior`, `StructuredCoalescentTrajectoryPrior`, exact internal/root deme probabilities (`structured_coalescent_ancestral_states`), and zero-pruning correlated `StructuredCoalescentBlockOperator`.
  - **Discrete & Continuous Phylogeography**:
    - Discrete: Symmetric & asymmetric `DiscreteTraitModel` (machine-precision BEAST X parity), Lemey et al. (2009) BSSVS (`BSSVSIndicatorPrior`, `BitFlipOperator`, `bssvs_bayes_factors`), Lemey et al. (2014) `GLMDiscreteTraitModel`, ancestral state sampling (`ancestral_state_probabilities`, `sample_ancestral_states`), and exact analytical Van Loan `expected_markov_jumps_and_rewards` & `markov_jump_skyline`.
    - Continuous: `BrownianTraitModel` and Lemey et al. (2010) Relaxed Random Walk (`RRWTraitModel`, `PhyloContinuousTrait`) with $O(N)$ postorder precision-matrix pruning (matching BEAST X `multivariateTraitLikelihood` to $2.5\times 10^{-12}$), missing/partial tip support, full `ForwardDiff` AD, and $O(N)$ preorder `ancestral_continuous_trait_means` / `sample_ancestral_continuous_traits`.
- **High-Performance Likelihood Backends & Analytical Gradients**:
  - **`AutoBackend()`**: Automatically selects between **`NativeBackend()`** (double-buffered FP64 cache with lazy adjoint buffers, per-thread L1/L2 scratch, SIMD DNA4 & OpenBLAS `DGEMM` AA20/Codon61) and **`ExactRepeatBackend()`** (hybrid tiered site-repeat compression + 8-thread dense SIMD near root).
  - **`Float32Backend()`**: Opt-in FP32 SIMD/SGEMM pruning with FP64 root log-likelihood accumulation for large AA/Codon supermatrices (`3.3×–5.4×` lower RAM).
  - **`BeagleBackend()`**: Direct `libhmsbeagle` v4 C-API backend (`CPU SSE` & `OpenCL GPU`).
  - **Linear-time $O(N)$ Analytical Gradients**: Single-barrier multithreaded pruning gradients & Daleckii-Krein Frechet adjoints (`loglikelihood_and_full_adjoint`) for branch lengths, `TimeTree` node heights, clock rates, $Q$, $\pi$, and RHAS parameters.
- **Unified ML, MAP & Bayesian Inference**:
  - `fit_ml(model)` / `fit_map(model)`: Analytical-gradient L-BFGS + $O(1)$ eigenspace directional Newton branch/NNI sweeps (124×–195× faster than IQ-TREE 3 on 20-state AA & 61-state Codon alignments), bit-plane Fitch SPR (`use_spr=true`), and opt-in stochastic NNI candidate pool (`perturbation_rounds`).
  - `sample_mcmc(model)` & `sample_nrpt(model)`: `AbstractMCMC.jl`-compatible sampler with Bactrian & heterochronous UpDown/coordinated operators (`HeightCutoffUpDownOperator`, `HeteroCoordinatedCrownRateOperator`, `UCLNStdevRescaleOperator`, `UCLNHyperparameterBlockOperator`, `UCLNRateSwapOperator`, `SkygridBlockOperator`, `StructuredCoalescentBlockOperator`, `AVMVNOperator`, `LorentzSPROperator`, `NUTSOperator`).
  - Diagnostics & exports: `summarize_posterior`, `clade_credibilities`, `mcc_tree`, `warmstart_timetree`, BEAST/Tracer `write_beast_log`, and FigTree `write_beast_trees`.
- **Weak-Dependency Package Extensions**:
  - `Phylodynamics.jl` (`PhyloTree`, `DatedTree`, `mgp_tree`, `TimeTree`, `DemographicTrajectory`, `StructuredCoalescentPrior`, `GLCTCoalescentPrior`, `SAASIPrior`)
  - `MCMCChains.jl` (`Chains(::PhyloPosterior)`, `Chains(::Vector{PhyloPosterior})`, `Chains(::NRPTResult)`)
  - `BioSequences.jl` / `FASTX.jl`
  - `KernelAbstractions.jl` (`gpu_contract_child!`)
  - `BEAGLE.jl` (`PhyloInferenceBEAGLEExt`)
- **OKF v0.3 Engineering Wiki**: Full architectural decisions, mathematical derivations, external parity validations (IQ-TREE 3, BEAST X/2, MrBayes, RevBayes), and an exhaustive ledger of promoted & rejected/deferred experiments in [`lab/wiki/`](lab/wiki/index.md).

## Quick Start

### 1. Maximum Likelihood & Bayesian Mixed-Datatype Analysis

```julia
using PhyloInference, Distributions

# Load DNA, Codon, and Amino Acid alignments
aln_dna = read_fasta("gene1.fasta", DNAAlphabet())
aln_cod = dna_to_codon_alignment(read_fasta("coding.fasta", DNAAlphabet()))
aln_aa  = read_fasta("protein.fasta", AAAlphabet())

init_tree = neighbor_joining(aln_dna)
emp_pi = empirical_frequencies(aln_dna)
f3x4   = f3x4_codon_frequencies(aln_cod)

model = @phylomodel begin
    pi    <- emp_pi
    kappa ~ LogNormal(1.0, 0.5)
    omega ~ LogNormal(0.0, 0.5)
    alpha ~ Exponential(1.0)

    Q_dna := HKY85(kappa, pi)
    Q_cod := GY94(omega, kappa, f3x4)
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

### 2. Joint Viral Phylodynamics + Continuous 2D `(lat, lon)` RRW Phylogeography

```julia
using PhyloInference, Distributions

# Given dated alignment `aln`, dated initial `tr0`, and `ContinuousTraitData` `coords_data`:
ntot = ntotal_nodes(tr0); r_idx = root_node(tr0)
emp_pi = empirical_frequencies(aln)

model = @phylomodel begin
    clock_rate ~ LogNormal(-5.5, 1.0)
    kappa      ~ LogNormal(1.0, 1.0)
    alpha      ~ Exponential(1.0)
    pop_size   ~ LogNormal(0.0, 1.5)
    sigma_lat  ~ LogNormal(1.5, 1.0)
    sigma_lon  ~ LogNormal(2.0, 1.0)
    rho        ~ Uniform(-0.95, 0.95)
    rrw_rates  ~ (BranchRatePrior(InverseGamma(0.5, 0.5), ntot, r_idx) => ones(ntot))

    Q    := HKY85(kappa, emp_pi)
    rm   := DiscreteGamma(alpha, 4)
    clk  := StrictClock(clock_rate)
    tmod := RRWTraitModel(sigma_lat, sigma_lon, rho, rrw_rates; root_prior_precision=0.001)

    tree   ~ (ConstantCoalescentPrior(pop_size) => copy(tr0))
    seq    ~ PhyloCTMC(tree, Q; rate_model=rm, clock=clk, backend=AutoBackend())
    coords ~ PhyloContinuousTrait(tree, tmod)

    clamp!(seq, aln)
    clamp!(coords, coords_data)
end

post = sample_mcmc(model; n_iter=15_000, burnin=4_000, thin=10, continuous_sampler=:MH)
```

## Vignettes & Documentation

- **Worked Quarto Vignettes**: Eight self-contained executable Quarto vignettes (`.qmd` + checked-in GFM `.md` renders) live in [`vignettes/`](vignettes/README.md), covering `@phylomodel` ML/MAP/`:NUTS`, AA/Codon/mixed partitions, heterochronous UCLN clocks, collapsed/Skygrid/BDSKY phylodynamics, differentiable structured coalescent ODEs, discrete BSSVS/GLM/Markov-jump phylogeography, continuous Brownian/RRW `(lat, lon)` phylogeography, and backends/NRPT.
- **Documenter.jl Reference**: Executable `@example` guides and full API reference in [`docs/`](docs/src/index.md) (including a dedicated [`Vignettes`](docs/src/vignettes.md) section).
- **Engineering Wiki**: Full OKF v0.3 benchmark & ablation archive in [`lab/wiki/`](lab/wiki/index.md).

## Running Tests & Wiki Validation

```bash
julia --project=. -t 8 -e 'using Pkg; Pkg.test()'
julia lab/wiki/references/validate_okf.jl lab/wiki
```
