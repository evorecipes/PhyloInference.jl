---
type: Attested Computation
title: Pruning Throughput & Allocation Benchmark Runner
description: Sanctioned benchmark script measuring DNA GTR+G4, AA LG+G4, and Codon GY94 full pruning, incremental dirty-node updates, and O(N) analytical gradients.
tags: [benchmarks, performance, attested]
status: stable
runtime: julia
executor:
  resource: /references/validate_okf.jl
  receipt: [exit_code, dna_full_ms, dna_dirty_ms, dna_alloc_bytes]
attester:
  resource: /references/attest_suite.jl
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T17:22:00Z" }
verified: { by: "process:julia-benchmark-runner", at: "2026-12-10T17:23:00Z" }
---

# Computation

```bash
julia --project=. benchmarks/run_benchmarks.jl
```

Executes the standardized CPU benchmark suite and reports median latency and single-evaluation heap allocations summarized in [CPU Pruning Throughput & Allocation Profile](../benchmarks/pruning-performance.md).
