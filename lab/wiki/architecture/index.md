# Architectural Decision Records

* [ADR-001: Layered DAG & RevBayes-Style DSL Architecture](adr-001-layered-dag-architecture.md) - Separation of declarative graphical model front-end from zero-allocation compiled inference core.
* [ADR-002: Phylodynamics.jl Interoperability](adr-002-phylodynamics-integration.md) - APE node indexing alignment, weakdep extension, and joint structured coalescent tree priors.
* [ADR-003: Pruning Cache & Linear-Time Gradient Memory Layout](adr-003-pruning-memory-layout.md) - Double-buffered partial likelihood tensors, site-pattern compression, and O(N) preorder/postorder gradients.
* [ADR-004: Joint Phylogenetic MCMC with MGP Priors](adr-004-mgp-delayed-acceptance.md) - Best-of-both-worlds dual-DAG delayed-acceptance architecture combining deterministic surrogate Stage 1 with seeded exact particle-filter Stage 2.
* [RevBayes-Style DSL & Bijector Compiler](dsl-and-bijectors.md) - Declarative @phylomodel syntax, ModelDAG dirty propagation, TimeTreeHeightBijector, and LogDensityProblems compilation.
* [Weak-Dependency Package Extensions](extensions.md) - Phylodynamics.jl, BioSequences.jl/FASTX.jl, and KernelAbstractions.jl weakdep extension specifications.
