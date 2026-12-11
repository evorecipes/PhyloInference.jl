---
type: Reference
title: Weak-Dependency Package Extensions
description: Specification of PhyloInferencePhylodynamicsExt, PhyloInferenceBioSequencesExt, and PhyloInferenceKernelAbstractionsExt weakdep extensions.
tags: [architecture, extensions, phylodynamics, biosequences, gpu]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T17:20:00Z" }
---

# Package Extension Architecture

To keep core precompilation fast (~2 seconds) while integrating deeply with the Julia scientific ecosystem (see [ADR-002](adr-002-phylodynamics-integration.md)), `PhyloInference.jl` declares three Julia 1.9+ `[weakdeps]` extensions:

| Extension | Trigger Package(s) | Provided Capabilities |
| :--- | :--- | :--- |
| `PhyloInferencePhylodynamicsExt` | `Phylodynamics` | `to_phylodynamics_tree`, `to_dated_tree`, `from_phylodynamics_tree`, and `StructuredCoalescentPrior` wrapping `Phylodynamics.colik` inside `@phylomodel` |
| `PhyloInferenceBioSequencesExt` | `BioSequences`, `FASTX` | `SiteAlignment` constructors from `BioSequence` vectors (auto-detecting DNA/RNA/AA) and `FASTX.FASTA.Record` vectors |
| `PhyloInferenceKernelAbstractionsExt` | `KernelAbstractions` | `gpu_contract_child!` portable device kernel for CUDA, Metal, AMDGPU, and CPU backends |
