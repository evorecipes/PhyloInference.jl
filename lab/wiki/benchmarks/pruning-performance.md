---
type: Benchmark
title: CPU Pruning Throughput and Allocation Profile
description: Measured single-threaded Julia 1.13.4 latency and heap allocation profiles for DNA GTR+G4, AA LG+G4, and Codon GY94 pruning and linear-time O(N) gradients.
tags: [benchmarks, performance, pruning, gradients, allocations]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T17:20:00Z" }
verified: { by: "process:julia-benchmark-runner", at: "2026-12-10T17:21:00Z" }
---

# Measured CPU Benchmarks (Julia 1.13.4, 1 Thread)

Produced by [the sanctioned pruning benchmark computation](../computations/pruning-benchmark.md) (`benchmarks/run_benchmarks.jl`) after specializing non-mixture concrete substitution model dispatch and pre-allocating `TreeLikelihoodCache.q_buf`:

| Workload | Before Optimization | After Optimization | Heap Allocations |
| :--- | :---: | :---: | :---: |
| DNA `GTR+G4` (64 taxa, 1000 sites) — full pass | 2.432 ms | **1.647 ms** | 640 B |
| DNA `GTR+G4` (64 taxa, 1000 sites) — dirty MCMC step | 0.927 ms | **0.201 ms** | 640 B |
| DNA `GTR+G4` (64 taxa, 1000 sites) — $O(N)$ height gradient | 7.913 ms | **7.137 ms** | 343 KB |
| AA `LG+G4` (32 taxa, 400 sites) — full pass | 4.635 ms | **3.513 ms** | 368 B |
| AA `LG+G4` (32 taxa, 400 sites) — $O(N)$ height gradient | 11.268 ms | **10.156 ms** | 497 KB |
| Codon `GY94` (16 taxa, 200 codons) — full pass | 2.657 ms | **2.186 ms** | 240 B |
| Codon `GY94` (16 taxa, 200 codons) — $O(N)$ height gradient | 6.556 ms | **6.070 ms** | 203 KB |

# Key Findings

- Eliminating abstract-vector dispatch on single substitution models reduced hot-loop pruning allocations by **~1,840x** (from ~1.18 MB down to 240–640 bytes per evaluation).
- Incremental dirty-node pruning achieves an **8.18x speedup** over full pruning on 64-taxon trees (~5,000 MCMC likelihood evaluations/sec on a single CPU core).
