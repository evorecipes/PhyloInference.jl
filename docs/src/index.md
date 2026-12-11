# PhyloInference.jl

Welcome to `PhyloInference.jl`, a modular, high-performance Julia package for
Maximum Likelihood (ML), Maximum A Posteriori (MAP), and full Bayesian
(MCMC + HMC/NUTS hybrid) phylogenetic inference from nucleotide, codon,
amino acid, and mixed-datatype partitioned alignments.

## Architecture Overview

1. **RevBayes-Style Graphical Model DSL (`@phylomodel`)**: Express arbitrary
   phylogenetic models as a `ModelDAG` with stochastic (`~`), deterministic (`:=`),
   and constant (`<-`) nodes plus observed data clamping (`clamp!`).
2. **High-Performance Native Core**: Column-major `(nstates, npatterns, ncats)`
   double-buffered partial-likelihood caches, SIMD 4-state DNA & OpenBLAS `DGEMM`
   20/61-state kernels, and linear-time \$O(N)\$ analytical pruning gradients.
3. **Unified Inference Backends**: Run `fit_ml`, `fit_map`, or `sample_mcmc`
   (`:NUTS`, `:HMC`, or `:MH`) on the exact same `@phylomodel` object.
4. **Package Extensions**: First-class weak-dependency extensions for
   `Phylodynamics.jl`, `BioSequences.jl`/`FASTX.jl`, and `KernelAbstractions.jl`.
