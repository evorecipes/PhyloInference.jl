---
type: Reference
title: Alphabets, Site-Pattern Compression, and Tree Representations
description: Specification of molecular alphabets (DNA, RNA, AA, Codon), SitePatterns compression, and APE-indexed UnrootedTree and TimeTree structures.
tags: [alphabets, alignments, trees, io]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T16:15:00Z" }
---

# Alphabets

`PhyloInference.jl` implements four concrete subtypes of `AbstractAlphabet`:

| Type | States | Ordering | Ambiguity Handling |
| :--- | :---: | :--- | :--- |
| `DNAAlphabet` | 4 | `A, C, G, T` | Full 4-bit IUPAC bitmasks (`R, Y, S, W, K, M, B, D, H, V, N, -, ?`) |
| `RNAAlphabet` | 4 | `A, C, G, U` | Full 4-bit IUPAC bitmasks (`T` accepted as alias for `U`) |
| `AAAlphabet` | 20 | `A R N D C Q E G H I L K M F P S T W Y V` | Canonical PAML/IQ-TREE/LG/WAG order; supports `B, Z, J, X, -, ?, *` |
| `CodonAlphabet` | 60–62 | Lexicographic sense codons over `A,C,G,T` | Configurable NCBI `GeneticCode` tables (1, 2, 5, 11); stop codons excluded; partial triplet ambiguities expand to matching sense codons |

# Site-Pattern Compression & Mixed Partitions

`SiteAlignment{A}` automatically collapses identical columns into `SitePatterns{A}` with integer multiplicity weights (`sum(weights) == nsites`). `PartitionedAlignment` aligns multiple heterogeneous `SiteAlignment` objects (freely mixing DNA, Codon, and AA partitions) to a shared taxon order.

# Tree Representations

Both `UnrootedTree` and `TimeTree` obey APE `phylo` node numbering (see [ADR-002](../architecture/adr-002-phylodynamics-integration.md)):

- Tips: `1:ntips`
- Root / pseudo-root: `ntips + 1`
- Remaining internal nodes: `ntips + 2 : ntotal_nodes`

`TimeTree` supports heterochronous tip dates (`tip_dates`, `max_tip_date`), stores backward `node_heights` (`h[parent] > h[child]`), synchronizes `branch_length[u] = h[parent[u]] - h[u]`, and preserves extended BEAST/ReMASTER `[&key=val,...]` Newick annotations.
