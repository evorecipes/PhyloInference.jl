# PhyloInference.jl

Welcome to **`PhyloInference.jl`**, a modular, high-performance Julia package for **Maximum Likelihood (ML)**, **Maximum A Posteriori (MAP)**, and **full Bayesian (MCMC + HMC/NUTS + NRPT)** phylogenetic, phylodynamic, and phylogeographic inference.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/evorecipes/PhyloInference.jl")
```

## Architecture Overview

1. **RevBayes-Style Graphical Model DSL (`@phylomodel`)**: Express arbitrary phylogenetic models as a [`ModelDAG`](@ref) with stochastic (`~`), deterministic (`:=`), and constant (`<-`) nodes plus observed data clamping (`clamp!`).
2. **Comprehensive Model Library**:
   - Nucleotide (`JC69`, `K80`, `F81`, `HKY85`, `TN93`, `GTR`), Codon (`GY94`, `MG94`, `ECM_default`), Amino Acid (`LG`, `WAG`, `JTT`, `Dayhoff`, `GTR_AA`), and `MixtureSubstitutionModel`.
   - Rate heterogeneity (`UniformRates`, `DiscreteGamma`, `InvariantSites`, `GammaInvariant`, `FreeRate`) and molecular clocks (`NoClock`, `StrictClock`, `UCLNClock`, `UCEDClock`, `LocalClock`).
   - Tree & phylodynamic priors (`UniformTreePrior`, `YulePrior`, `BirthDeathPrior`, `BirthDeathSkylinePrior`, `ConstantCoalescentPrior`, `CollapsedConstantCoalescentPrior`, `SkylineCoalescentPrior`, `SkygridCoalescentPrior`, and `ForwardDiff`-differentiable structured coalescent ODEs).
   - Discrete (`DiscreteTraitModel`, BSSVS, `GLMDiscreteTraitModel`, analytical Van Loan Markov jumps & skyline) and continuous (`BrownianTraitModel`, Lemey et al. 2010 `RRWTraitModel`, `PhyloContinuousTrait`) phylogeography.
3. **High-Performance Backends & $O(N)$ Gradients**: [`AutoBackend`](@ref), [`NativeBackend`](@ref) (lazy adjoint FP64 cache), [`ExactRepeatBackend`](@ref), [`Float32Backend`](@ref), and [`BeagleBackend`](@ref), paired with multithreaded $O(N)$ analytical pruning gradients and eigenspace directional Newton ML.
4. **Worked Quarto Vignettes**: See the [Vignettes](@ref vignettes) section for twelve full worked workflows with live outputs.
5. **Package Extensions**: Lightweight weak-dependency extensions for `Phylodynamics.jl`, `BioSequences.jl`/`FASTX.jl`, `KernelAbstractions.jl`, and `BEAGLE.jl`.
