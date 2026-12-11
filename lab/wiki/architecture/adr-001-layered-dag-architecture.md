---
type: Architecture Decision Record
title: "ADR-001: Layered DAG & RevBayes-Style DSL Architecture"
description: Separates a declarative RevBayes-inspired graphical model DSL (@phylomodel) from a zero-allocation compiled native core supporting ML, MAP, and hybrid MCMC+HMC/NUTS inference.
tags: [architecture, dsl, dag, inference]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T16:05:00Z" }
sources:
  - id: revbayes-2016
    resource: https://doi.org/10.1093/sysbio/syw021
    title: "RevBayes: Bayesian Phylogenetic Inference Using Graphical Models and an Interactive Model-Specification Language"
    author: "team:revbayes"
---

# Context

Phylogenetic models combine discrete graph structures (unrooted or dated rooted trees), continuous constrained parameters (simplexes, positive rates, ordered node heights), heterogeneous data types (nucleotides, codons, amino acids, mixtures), and diverse tree priors. Hard-coding fixed model templates makes it difficult to compose partitioned analyses or plug in external tree priors such as [Phylodynamics.jl structured coalescent models](adr-002-phylodynamics-integration.md).

# Decision

Adopt a two-layer architecture inspired by RevBayes[^revbayes-2016]:

1. **Front-end Graphical Model DSL (`src/dag/`)**:
   - Models are directed acyclic graphs (`ModelDAG`) composed of `ConstantNode` (`<-`), `DeterministicNode` (`:=`), and `StochasticNode` (`~`), with observed alignments bound via `clamp!`.
   - The `@phylomodel` macro lowers declarative Julia syntax directly into a `ModelDAG`.
   - Every node tracks dirty status and caches its current value and log-density, supporting `checkpoint!` / `restore!` rollback on MCMC rejection.

2. **Compiled Native Backend (`src/likelihood/`, `src/inference/`)**:
   - `compile_model(dag)` lowers the DAG into a `CompiledPhyloModel` with pre-allocated [pruning likelihood caches](adr-003-pruning-memory-layout.md), unconstrained parameter bijectors (log, logit, stick-breaking simplex, internal node-height ratio transforms), and a `LogDensityProblems`-compatible continuous-block interface.
   - The same compiled model drives `fit_ml`, `fit_map`, and `sample_mcmc` (Metropolis-within-Gibbs tree moves paired with HMC/NUTS continuous blocks).

# Consequences

- Partitioned and mixed-datatype alignments (e.g., linked tree across DNA + Codon + AA partitions) require zero special-case engine code: multiple `PhyloCTMC` nodes simply share parent tree/clock nodes in the DAG.
- Adding a new substitution model, clock, or tree prior only requires implementing its lightweight abstract interface.
- Overhead of DAG traversal is kept outside the inner likelihood hot loop via topological compilation and dirty-set invalidation.

[^revbayes-2016]: Hohna et al. (2016), Systematic Biology 65(4):726-736.
