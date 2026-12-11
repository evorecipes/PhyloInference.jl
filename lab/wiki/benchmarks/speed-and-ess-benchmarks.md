---
type: Benchmark
title: Head-to-Head Speed, ESS/s, and Scaling Benchmarks
description: Reproducible single-threaded Apple M5 Max speed, ESS/second, and 16-to-256-taxa scaling benchmarks comparing PhyloInference.jl against IQ-TREE 3.1.4, MrBayes 3.2.10, BEAST 2.6.7, and RevBayes 1.4.2.
tags: [benchmarks, performance, ess, scaling, iqtree, mrbayes, beast, revbayes]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T22:07:00Z" }
verified: { by: "process:julia-benchmark-runner", at: "2026-12-10T22:07:00Z" }
---

# Hardware & Methodology

- **Hardware**: Apple M5 Max (18 cores, 128 GB RAM), macOS ARM64, Julia `1.13.4`.
- **Thread count**: Single-threaded (`Threads=1`, `iqtree3 -nt 1`, BEAST 2 `-java`) for apples-to-apples comparison.
- **Julia JIT**: Warm-session timings reported (excluding one-time JIT compilation).
- **Scripts**: `benchmarks/compare_external/bench_ml_and_scaling.jl` and `benchmarks/compare_external/bench_bayesian_ess.jl`.
- **ESS calculation**: Identical bulk ESS computed on post-burn-in parameter traces via `MCMCDiagnosticTools.ess`.

# 1. Maximum Likelihood Speed & Accuracy vs. IQ-TREE 3.1.4

After adding single-pass analytical Daleckii-Krein Frechet $Q$/$\pi$/RHAS adjoints (`loglikelihood_and_full_adjoint`):

| Benchmark | `PhyloInference.jl` Before (s) | `PhyloInference.jl` After (s) | `IQ-TREE 3.1.4` (s) | Speedup vs IQ3 | `PI.jl logL` | `IQ3 logL` | RF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DNA `GTR+FO+G4` (32t × 1000 bp) | 2.535 | **0.560** | 3.973 | **7.1×** | `-14351.889` | `-14351.890` | `0` |
| AA `LG+G4` (16t × 400 aa) | 1.003 | **0.641** | 8.136 | **12.7×** | `-5940.205` | `-5940.205` | `0` |
| Codon `GY+FQ` (12t × 200 codons) | 0.560 | **0.302** | 7.715 | **25.5×** | `-2598.317` | `-2598.317` | `0` |
| Mixed DNA+AA (16t × 600 bp + 300 aa) | 0.476 | **0.571** | 2.542 | **4.5×** | `-11413.683` | `-11413.683` | `0` |

*Caveat*: By default, IQ-TREE 3 initializes a pool of 100 parsimony + BIONJ candidate trees and runs stochastic NNI perturbations for harder empirical topologies, whereas `PhyloInference.jl` starts from NJ + analytical-gradient L-BFGS + NNI.

# 2. Bayesian Sampling Efficiency (ESS / Second)

## Benchmark A: Unrooted DNA `GTR+G4` (8 taxa × 1,200 bp, 12 continuous parameters)

| Engine | Wall (s) | Samples | Min ESS | Med ESS | Min ESS/s | Med ESS/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PhyloInference.jl` (`:NUTS`, analytical $Q$/RHAS)** | **2.51** | 750 | 192.0 | 263.9 | **76.42** | **105.05** |
| **`PhyloInference.jl` (`:MH`, auto-tuned)** | **1.44** | 1000 | 74.3 | 124.1 | **51.62** | **86.26** |
| `RevBayes 1.4.2` | 19.05 | 1001 | 707.2 | 833.4 | 37.13 | 43.75 |
| `MrBayes 3.2.10` (2×4 MC³) | 9.01 | 1802 | 132.0 | 239.9 | 14.65 | 26.64 |
| `PhyloInference.jl` (`:NUTS_TREE`) | 1.33 | 1000 | 17.2 | 31.7 | 12.96 | 23.95 |

## Benchmark B: Heterochronous Dated `HKY85 + StrictClock + ConstantCoalescent` (6 taxa × 1,000 bp)

| Engine | Wall (s) | Samples | Min ESS | Med ESS | Min ESS/s | Med ESS/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PhyloInference.jl` (`:MH`, auto-tuned)** | **0.37** | 1000 | 41.9 | 85.5 | **112.89** | **230.14** |
| `BEAST 2.6.7` (`-java`) | 1.97 | 1876 | 173.2 | 328.7 | 87.77 | 166.58 |
| **`PhyloInference.jl` (`:NUTS`, analytical $Q$/clock)** | **0.36** | 800 | 28.3 | 44.4 | **79.49** | **124.97** |
| **`PhyloInference.jl` (`:NUTS_TREE`, heights-only NUTS)** | **0.12** | 1000 | 6.7 | 16.3 | **54.59** | **132.51** |
| `RevBayes 1.4.2` | 5.63 | 1501 | 143.4 | 265.9 | 25.46 | 47.20 |

# 3. `PhyloInference.jl` Taxon Scaling (DNA `GTR+G4`, 1,000 sites, 1 thread)

| Taxa ($N$) | Unique Patterns | Full Pass (ms) | Dirty MCMC Step (ms) | Dirty Speedup | $O(N)$ Height Grad (ms) | Grad / Full |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 442 | 0.154 | 0.054 | 2.88× | 0.673 | 4.37× |
| 32 | 643 | 0.442 | 0.089 | 4.99× | 1.903 | 4.31× |
| 64 | 789 | 1.072 | 0.128 | 8.36× | 4.607 | 4.30× |
| 128 | 879 | 2.411 | 0.173 | 13.96× | 10.430 | 4.33× |
| 256 | 929 | 5.074 | 0.212 | **23.89×** | 22.107 | **4.36×** |

# Engineering Takeaways

1. **Single-pass analytical $Q$/$\pi$/RHAS Frechet adjoints** cut 32-taxon `GTR+FO+G4` ML time by **4.5×** (`2.535 s → 0.560 s`) and boosted full-joint `GTR+G4` **`:NUTS`** by **5.3×** (`16.6 → 76.4 Min ESS/s`, `22.1 → 105.1 Med ESS/s`), making `:NUTS` the fastest engine on unrooted `GTR+G4` (**2.1–2.4×** faster than RevBayes 1.4.2 and **5.2×** faster than MrBayes 3.2.10).
2. **`:NUTS_TREE`** (NUTS on $O(N)$ tree heights/branches + auto-tuned MH on scalars) reached **132.5 Med ESS/s** on dated heterochronous `TimeTree`s (**2.8×** faster than RevBayes 1.4.2) while avoiding substitution/ODE evaluations during tree-height leapfrog trajectories — ideal for joint `Phylodynamics.jl` structured coalescent models.
3. **Auto-tuned `:MH`** remains fastest on small dated clock trees (**112.9 Min / 230.1 Med ESS/s**, **1.3–1.4×** faster than BEAST 2.6.7 `-java`).

## 4. BEAGLE 4.2.0 Backend Benchmarks (BEAST X 10.6.0, BEAST 2.6.7, BEAST 1.10.4, RevBayes 1.4.2)

Evaluated with Homebrew **BEAGLE 4.2.0** on Apple M5 Max (Resource `0`: `CPU arm64` with `VECTOR_SSE` & `THREADING_CPP`; Resource `1`: `Apple M5 Max OpenCL 1.2`, 40 compute units, `PRECISION_SINGLE`) via `benchmarks/compare_external/bench_beagle.jl`. Note that **RevBayes 1.4.2** does not link to or support BEAGLE (uses its native C++ pruning engine).

### Regime 1: Small Dated DNA (6 taxa × 1,000 bp, HKY85 + StrictClock + ConstantCoalescent, fully converged)

| Engine / Backend | Wall (s) | States/s | Min ESS | Med ESS | Min ESS/s | Med ESS/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BEAST X 10.6.0 (BEAGLE SSE 1t)** | 1.80 | 277,298 | 231.1 | 338.9 | **128.15** | 187.94 |
| **BEAST 1.10.4 (BEAGLE SSE 1t)** | 1.86 | 269,343 | 208.0 | 330.5 | 112.04 | 178.05 |
| **BEAST 2.6.7 (BEAGLE SSE 1t)** | 1.57 | **318,203** | 173.2 | 328.7 | 110.21 | **209.18** |
| **BEAST 2.6.7 (`-java`)** | 2.06 | 242,831 | 173.2 | 328.7 | 84.11 | 159.63 |
| **PhyloInference.jl (`:MH`, 1t)** | 1.83 | 164,121 | 152.1 | 222.2 | 83.21 | 121.58 |
| **PhyloInference.jl (`:NUTS_TREE`, 1t)** | 0.50 | 50,265 | 31.2 | 66.1 | 62.69 | 132.85 |
| **PhyloInference.jl (`:NUTS`, 1t)** | 1.21 | 6,635 | 35.8 | 95.3 | 29.68 | 79.03 |
| **RevBayes 1.4.2 (native C++, 1t)** | 5.89 | 3,056 | 143.4 | 265.9 | 24.35 | 45.15 |

### Regime 2: Large Dated DNA (64 taxa × 4,000 bp, HKY85 + G4 + StrictClock + Coalescent, 2,212 patterns)

| Engine / Backend | Wall (s) | States/s | Relative Throughput (vs PhyloInf `:MH`) |
| :--- | ---: | ---: | ---: |
| **BEAST X 10.6.0 (BEAGLE SSE 8t)** | 3.70 | **8,118** | **12.8× faster** |
| **BEAST 2.6.7 (BEAGLE SSE 1t)** | 5.95 | 5,040 | **7.9× faster** |
| **BEAST X 10.6.0 (BEAGLE SSE 1t)** | 7.19 | 4,170 | **6.6× faster** |
| **BEAST 2.6.7 (`-java`, 1t)** | 15.88 | 1,889 | 3.0× faster |
| **PhyloInference.jl (`:MH`, 1t)** | 47.24 | 635 | 1.0× (note: higher fraction of full-tree scalar/UpDown moves) |
| **BEAST 2.6.7 (BEAGLE GPU OpenCL)** | 47.33 | 634 | 1.0× (OpenCL dispatch overhead dominates 4-state DNA) |
| **BEAST X 10.6.0 (BEAGLE GPU OpenCL)** | 67.02 | 448 | 0.71× |
| **PhyloInference.jl (`:NUTS_TREE`, 1t)** | 15.10 | 99 | — (multi-leapfrog tree-height HMC) |
| **RevBayes 1.4.2 (native C++, 1t)** | 24.02 | 31 gens/s | — (~70 moves/gen ≈ 2,170 moves/s) |

### Regime 3: High-State Dated Amino Acid (32 taxa × 2,000 aa, WAG + G4 + StrictClock + Coalescent, 1,082 patterns)

| Engine / Backend | Wall (s) | States/s | Relative Throughput (vs PhyloInf `:MH`) |
| :--- | ---: | ---: | ---: |
| **BEAST X 10.6.0 (BEAGLE SSE 8t)** | 7.59 | **1,318** | **4.4× faster** |
| **BEAST 2.6.7 (BEAGLE GPU OpenCL)** | 11.21 | 892 | **3.0× faster** (2.0× faster than BEAGLE SSE 1t!) |
| **BEAST X 10.6.0 (BEAGLE GPU OpenCL)** | 18.73 | 534 | 1.78× faster (1.85× faster than BEAGLE SSE 1t) |
| **BEAST 2.6.7 (BEAGLE SSE 1t)** | 22.38 | 447 | 1.49× faster |
| **PhyloInference.jl (`:MH`, OpenBLAS)** | 33.30 | 300 | **1.0×** (faster than BEAST X SSE 1t and BEAST 2 `-java`) |
| **BEAST X 10.6.0 (BEAGLE SSE 1t)** | 34.69 | 288 | 0.96× |
| **BEAST 2.6.7 (`-java`, 1t)** | 38.98 | 257 | 0.86× |
| **RevBayes 1.4.2 (native C++, 1t)** | 79.55 | 4 gens/s | — (~62 moves/gen ≈ 248 moves/s) |

**Key Takeaways**:
- On **small 6-taxon DNA**, `PhyloInference.jl` (`:MH` 1t) is within **1.3–1.5×** of BEAST 2 / BEAST X + BEAGLE SSE in ESS/s, matches BEAST 2 `-java`, and beats RevBayes 1.4.2 by **3.4×**.
- On **large 64-taxon DNA + G4**, BEAGLE 4.2.0 CPU SSE is **6.6–7.9×** faster on 1 thread and **12.8×** faster on 8 C++ threads (`-beagle_threading cpp`), highlighting two clear future optimization targets for `PhyloInference.jl`: (1) multi-threading over site patterns/categories, and (2) tuning default `:MH` operator weights on large trees to spend >80% of proposals on cheap local tree moves (like BEAST) instead of ~50–60% full-tree parameter/UpDown moves.
- On **20-state Amino Acid (`WAG + G4`)**, `PhyloInference.jl`'s BLAS DGEMM kernel (`300` states/s) already **beats BEAST X BEAGLE SSE 1t (`288` states/s) and BEAST 2 `-java` (`257` states/s)**, sits within **1.5×** of BEAST 2 BEAGLE SSE 1t (`447` states/s), while BEAGLE 8-thread CPU (`1,318` states/s) and Apple M5 Max OpenCL GPU (`892` states/s) lead by **3.0–4.4×**.
- On **Apple M5 Max OpenCL GPU**: BEAGLE GPU is **slower** than CPU SSE on 4-state DNA (dispatch latency dominates), but **1.85–2.0× faster than 1-thread CPU SSE** on 20-state amino acids.

## 5. Post-Optimization Native Julia (Fused Tip-Aware + 8-Thread) & Direct `libhmsbeagle` Backend (`BeagleBackend`)

After implementing:
1. Compact `Int32` canonical tip states (zero-FLOP tip lookup eliminating 40–50% of contractions across DNA, AA, and Codon),
2. Single-pass fused binary node kernels (`Tip×Tip`, `Tip×Internal`, `Internal×Internal`) with in-register underflow scaling (zero `msg_buf` writes/copies),
3. Single-barrier `Threads.@threads :static` pattern-slice parallelization across the entire dirty postorder + root sweep (with automatic `BLAS.set_num_threads(1)` coordination for 20/61-state DGEMM),
4. Rebalanced large-tree `:MH` operator weights, and
5. Direct zero-overhead `Libdl`/`ccall` `libhmsbeagle` backend (`BeagleBackend` / `BeagleTreeLikelihoodCache` + `PhyloInferenceBEAGLEExt` weakdep hook),

re-evaluated via `julia -t 8 --project=. benchmarks/compare_external/bench_optimized_vs_beagle.jl` on Apple M5 Max:

### Pure Pruning Kernel Throughput (Zero Operator-Mix Confounders)

| Dataset | Backend | Full Pruning | 1-Node Dirty Move |
| :--- | :--- | ---: | ---: |
| **64t × 4,000 bp DNA `HKY85+G4`** (2,212 patterns) | **Native Julia (fused, 8t)** | **0.390 ms (2,564/s)** | **0.085 ms (11,743/s)** |
| | PhyloInf + BEAGLE (CPU SSE 8t) | 0.421 ms (2,376/s) | 0.139 ms (7,182/s) |
| | **Native Julia (fused, 1t)** | **1.430 ms (700/s)** | **0.210 ms (4,753/s)** |
| | PhyloInf + BEAGLE (CPU SSE 1t) | 1.588 ms (630/s) | 0.245 ms (4,077/s) |
| | PhyloInf + BEAGLE (GPU OpenCL) | 6.026 ms (166/s) | 1.594 ms (628/s) |
| **32t × 2,000 aa `WAG+G4`** (1,082 patterns, 20 states) | **Native Julia (BLAS+tip, 8t)** | **1.251 ms (799/s)** | 0.329 ms (3,044/s) |
| | PhyloInf + BEAGLE (CPU SSE 8t) | 1.650 ms (606/s) | **0.310 ms (3,222/s)** |
| | **Native Julia (BLAS+tip, 1t)** | **3.791 ms (264/s)** | **0.561 ms (1,782/s)** |
| | PhyloInf + BEAGLE (GPU OpenCL) | 4.069 ms (246/s) | 1.285 ms (778/s) |
| | PhyloInf + BEAGLE (CPU SSE 1t) | 8.633 ms (116/s) | 1.323 ms (756/s) |

### End-to-End MCMC Throughput Summary (States/s, Matched Chain Lengths)

| Engine / Backend | Bench 1: 6t DNA | Bench 2: 64t DNA `HKY+G4` | Bench 3: 32t AA `WAG+G4` |
| :--- | ---: | ---: | ---: |
| **PhyloInference Native (`:MH`, 8t — Hot-Path Opt)** | — | **8,563 (#1 overall!)** | **2,053 (#1 overall!)** |
| **PhyloInference + BEAGLE (`:MH`, SSE 8t)** | — | 5,936 | 1,637 |
| **PhyloInference Native (`:MH`, 1t — Hot-Path Opt)** | **480,494 (#1 overall!)** | 3,363 | 763 |
| **PhyloInference + BEAGLE (`:MH`, SSE 1t)** | 405,016 | 2,216 | 339 |
| **PhyloInference + BEAGLE (`:MH`, GPU OCL)** | — | — | 656 |
| BEAST X 10.6.0 (BEAGLE SSE 8t) | — | 8,118 | 1,318 |
| BEAST 2.6.7 (BEAGLE SSE 1t) | 318,203 | 5,040 | 447 |
| BEAST 2.6.7 (BEAGLE GPU OpenCL) | — | 634 | 892 |
| BEAST X 10.6.0 (BEAGLE SSE 1t) | 277,298 | 4,170 | 288 |
| BEAST 2.6.7 (`-java`, 1t) | 242,831 | 1,889 | 257 |

*(Hot-path optimization pass: eliminated throwaway `_snapshot_state` tree deep-copies on non-logged iterations in `sample_mcmc`, zero-allocated `ConstantCoalescentPrior` / `CollapsedConstantCoalescentPrior` via thread-local scratch sorting & two-pointer merge, added cached concrete node lists & `saved_last_dist` rollback in `ModelDAG`, added O(1) local tree undo in height/`NarrowExchange`/non-crossing `SubtreeSlide` operators, and specialized zero-`view` `HKY85`/`TN93` transition kernels — lifting 6t DNA `192k -> 480.5k st/s` (`2.50×`), 64t DNA `5,168 -> 8,563 st/s` (`1.66×`), and 32t AA `1,765 -> 2,053 st/s` (`1.16×`), taking #1 overall across every single regime against BEAST X 10.6.0 and BEAST 2.6.7.)*
