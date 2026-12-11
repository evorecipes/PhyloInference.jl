---
type: Architecture Decision Record
title: "ADR-002: Phylodynamics.jl Interoperability"
description: Defines APE-compatible node indexing, bidirectional tree conversion, and a weakdep extension wrapping Phylodynamics.colik as a first-class tree prior.
tags: [architecture, phylodynamics, integration, extension]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T16:05:00Z" }
sources:
  - id: phylodynamics-jl
    resource: https://github.com/epirecipes/Phylodynamics.jl
    title: Phylodynamics.jl repository
    author: "human:sdwfrost"
---

# Context

`Phylodynamics.jl`[^phylodynamics-jl] provides structured coalescent likelihoods (`colik` on `DatedTree` with `:PL2`, `:PL1`, `:QL` approximations), ModelingToolkit/Catalyst reaction-network demographic processes (`build_demographic_process`), forward-backward ancestral character estimation (`ace`), and Mk2/parsimony trait inference. Its core tree type `PhyloTree` uses APE `phylo` node numbering:

- Tips: `1:ntips`
- Root: `ntips + 1`
- Remaining internal nodes: `ntips + 2 : ntips + nnode`
- `edge::Matrix{Int}` (`nedges x 2` parent-child) and `edge_length::Vector{Float64}`

# Decision

1. **Align Core Node Indexing**: `PhyloInference.TimeTree` and `PhyloInference.RootedTree` adopt the exact APE numbering convention (`1:ntips` tips, `ntips + 1` root, `ntips + 2 : ntotal` internals). This guarantees $O(N)$ lossless conversion with zero tip-order ambiguity.
2. **Weak Dependency Extension (`PhyloInferencePhylodynamicsExt`)**: Keep `PhyloInference.jl` lightweight by declaring `Phylodynamics` under `[weakdeps]` in `Project.toml`. When both packages are loaded, `ext/PhyloInferencePhylodynamicsExt.jl` activates:
   - `to_phylodynamics_tree(tree::TimeTree; tip_states=...) -> Phylodynamics.PhyloTree`
   - `to_dated_tree(tree::TimeTree; demes=..., sampleStates=...) -> Phylodynamics.DatedTree`
   - `from_phylodynamics_tree(tree::Phylodynamics.PhyloTree) -> PhyloInference.TimeTree`
   - `StructuredCoalescentPrior` wrapping `Phylodynamics.colik` as a native `AbstractTreePrior` usable directly inside `@phylomodel` (see [ADR-001](adr-001-layered-dag-architecture.md)).

# Consequences

- Core `PhyloInference.jl` does not pull in `ModelingToolkit`, `Catalyst`, `OrdinaryDiffEq`, or `CairoMakie`, preserving fast precompilation.
- Users performing epidemiological phylodynamics can jointly infer transmission/migration parameters and dated phylogenies directly from pathogen sequence alignments.

[^phylodynamics-jl]: epirecipes/Phylodynamics.jl (`src/types_and_trees.jl`, `src/phydynr_phyland.jl`).
