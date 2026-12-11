---
type: Architecture
title: RevBayes-Style Graphical Model DSL and Bijector Compiler
description: Specification of @phylomodel syntax, ModelDAG dirty-set propagation, unconstrained bijectors including the smooth TimeTreeHeightBijector, and LogDensityProblems compilation.
tags: [architecture, dsl, dag, bijectors, logdensityproblems]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T16:50:00Z" }
---

# Declarative `@phylomodel` Syntax

The `@phylomodel` macro compiles a RevBayes-inspired block into a `ModelDAG` (see [ADR-001](adr-001-layered-dag-architecture.md)):

- `x ~ Dist(...)` or `x ~ (Dist(...) => init_val)`: registers a `StochasticNode` (`Distribution`, `AbstractTreePrior`, or `PhyloCTMC`).
- `y := expr`: registers a `DeterministicNode` with automatically inferred parent symbols.
- `c <- expr` (or `c = expr`): registers a `ConstantNode`.
- `clamp!(node, alignment)`: clamps observed sequence data onto a `PhyloCTMC` node and pre-allocates its `TreeLikelihoodCache`.

# Unconstrained Bijectors & `TimeTreeHeightBijector`

`compile_continuous_block(dag)` maps constrained continuous parameters and tree branch lengths / ordered node heights onto unconstrained $\mathbb{R}^D$ implementing `LogDensityProblems.jl` (`LogDensityOrder{1}`):

- Positive scalars / vectors: `LogBijector`, `PositiveVectorBijector`.
- Bounded scalars: `LogitBijector`.
- Simplexes ($\pi$, GTR exchangeabilities): `SimplexBijector` (Stan stick-breaking transform with exact analytical log-Jacobian).
- Dated `TimeTree` internal heights: `TimeTreeHeightBijector` maps $\mathbb{R}^{n-1}$ diffeomorphically onto valid strictly ordered internal heights (`h_r = lb[r] + exp(z_r)`, `h_u = lb[u] + (h_p - lb[u]) * σ(z_u)`), with exact $O(N)$ postorder reverse-mode pullback of both the [analytical pruning height gradient](../algorithms/pruning-and-gradients.md) and the Jacobian determinant gradient.
