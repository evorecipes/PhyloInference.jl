---
okf_version: "0.3"
title: PhyloInference.jl Engineering & Mathematical Knowledge Base
description: Architectural decisions, phylogenetic model specifications, pruning and gradient algorithms, benchmarks, and attested validation computations for PhyloInference.jl.
license: MIT
---

# Architecture

* [Architecture Overview](architecture/) - Core architectural decision records, DAG compilation, memory layout, and `Phylodynamics.jl` integration.

# Models

* [Phylogenetic Models](models/) - Mathematical parameterizations for nucleotide, codon, amino-acid, mixture, RHAS, molecular clock, and tree prior models.

# Algorithms

* [Inference & Pruning Algorithms](algorithms/) - Felsenstein pruning, linear-time $O(N)$ analytical gradients, ML/MAP search, and hybrid MCMC + HMC/NUTS operators.

# Benchmarks

* [Benchmarks & Profiling](benchmarks/) - Allocation budgets, throughput targets, and measured CPU performance profiles.

# Attested Computations

* [Sanctioned Computations](computations/) - Attestable Julia validation suites and benchmark runners.

# References

* [References & Tooling](references/) - Literature sources, specifications, and the OKF v0.3 conformance validator.
