---
type: Evaluation
title: West African Ebola 1,610-Genome Benchmark (ebov/space-time)
description: Real-world 1,610-genome (18,996 bp; 30.6M sites; 7,930 patterns) West African Ebola virus phylodynamic benchmark comparing PhyloInference.jl (Native Julia 1t/8t and libhmsbeagle 1t/8t/GPU) against BEAST X 10.6.0, BEAST 2.6.7, and Dudas et al. (2017) Nature.
tags: [benchmarks, ebov, ebola, phylodynamics, beagle, beast, scaling]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-11T18:35:00Z" }
sources:
  - id: dudas-2017
    resource: https://doi.org/10.1038/nature22040
    title: "Virus genomes reveal factors that spread and sustained the Ebola epidemic"
  - id: ebov-space-time
    resource: https://github.com/ebov/space-time
    title: "ebov/space-time: 1,610 West African Ebola virus genomes and BEAST analyses"
---

# West African Ebola 1,610-Genome Benchmark (`ebov/space-time`)

Evaluated on Apple M5 Max (`Julia 1.13.4 -t 8`, Homebrew `BEAGLE 4.2.0`, `BEAST X 10.6.0`, `BEAST 2.6.7`) using the full real-world dataset from [ebov/space-time](https://github.com/ebov/space-time) (`Makona_1610_genomes_2016-06-23.fasta`, `Makona_1610_cds_ig.MCC.tree`, and `Makona_1610_cds_ig.xml`) via `benchmarks/ebov/bench_ebov.jl`.

- **Dataset**: **1,610 genomes × 18,996 bp = 30,583,560 bases** (`7,930` unique site patterns; `2.40×` compression; loaded in `1.32 s`).
- **Real-world viral ambiguity optimization**: The alignment contains `494,475` (`1.62%`) gap/missing (`N`, `-`, `?`) characters and only `21` (`0.00007%`) partial IUPAC characters (`R, Y, W, K, M`). Padding `P_bufs` to `(ns, ns + 1, nc)` with column `ns + 1 == 1.0` (and encoding `N`/`-`/`?` as `state == ns` in `beagleSetTipStates`) kept **`1,597 / 1,610` (`99.2%`)** taxa on the zero-FLOP compact tip-lookup fast path!
- **Incremental $O(\text{dirty})$ BEAGLE scaling**: Replacing full-$O(N)$ `beagleAccumulateScaleFactors` with double-buffered `beagleCopyScaleFactors` + `beagleRemoveScaleFactors` + `beagleAccumulateScaleFactors` over only dirty nodes accelerated 1,610-taxon `PhyloInference + BEAGLE` 1-node moves by **6.4×** (`4.27 ms -> 0.67 ms`).

## 1. Full 1,610-Taxon × 18,996-bp Pure Pruning & $O(N)$ Gradient Speed (`HKY85 + G4`)

| Backend (1,610 taxa × 7,930 patterns × G4) | Full Pruning | 1-Node Dirty Move | Log-Likelihood |
| :--- | ---: | ---: | ---: |
| **Native Julia (fused, 8t)** | **25.26 ms (39.6/s)** | **0.47 ms (2,137/s)** | `-56824.0136` |
| PhyloInf + BEAGLE (CPU SSE 8t) | 29.93 ms (33.4/s) | 0.67 ms (1,499/s) | `-56824.0136` |
| **Native Julia (fused, 1t)** | **124.96 ms (8.0/s)** | **1.74 ms (576/s)** | `-56824.0136` |
| PhyloInf + BEAGLE (GPU OpenCL, single) | 131.57 ms (7.6/s) | 2.84 ms (352/s) | `-56824.2663` |
| PhyloInf + BEAGLE (CPU SSE 1t) | 141.72 ms (7.1/s) | 1.87 ms (535/s) | `-56824.0136` |

- **$O(N)$ Analytical Gradients on ALL 1,610 Genomes (`3,218` branches + $Q$ + $\pi$ + `G4`)**:
  - `loglikelihood_and_branch_gradient!`: **`948.0 ms`** (all 3,218 branch derivatives in 1 pass)
  - `loglikelihood_and_full_adjoint`: **`901.1 ms`** (all 3,218 branches + $\partial/\partial Q$ + $\partial/\partial \pi$ + $\partial/\partial \text{G4}$)

## 2. Full 1,610-Taxon End-to-End MCMC Throughput (`2,000` states, `HKY85 + G4 + StrictClock + Coalescent`)

| Engine / Backend (1,610 Ebola Genomes) | Wall (s) | States/s | Hours / 1M States |
| :--- | ---: | ---: | ---: |
| **PhyloInference Native (`:MH`, 8t)** | **7.20** | **277.7** | **1.00 h** |
| **PhyloInference + BEAGLE (`:MH`, SSE 8t)** | 12.91 | 154.9 | 1.79 h |
| BEAST 2.6.7 (BEAGLE SSE 1t) | 24.21 | 82.6 | 3.36 h |
| BEAST X 10.6.0 (BEAGLE SSE 8t) | 28.02 | 71.4 | 3.89 h |
| **PhyloInference Native (`:MH`, 1t)** | 31.72 | 63.1 | 4.41 h |
| PhyloInference + BEAGLE (`:MH`, SSE 1t) | 37.96 | 52.7 | 5.27 h |
| PhyloInference + BEAGLE (`:MH`, GPU OCL) | 39.60 | 50.5 | 5.50 h |
| BEAST 2.6.7 (BEAGLE GPU OCL) | 48.52 | 41.2 | 6.74 h |
| BEAST X 10.6.0 (BEAGLE GPU OCL) | 64.95 | 30.8 | 9.02 h |
| BEAST X 10.6.0 (Orig 4-part Dudas XML, SSE 8t) | 81.43 | 24.6 | 11.31 h |
| BEAST X 10.6.0 (BEAGLE SSE 1t) | 125.02 | 16.0 | 17.36 h |

*(Note: On 1,610 taxa, `PhyloInference`'s scaled operator schedule allocates ~98% weight to local tree moves vs ~84% in the BEAST XML, contributing ~1.8× of the MCMC gap on top of the 1.18–1.43× pure kernel speedup.)*

## 3. Bayesian Posterior Parameter Agreement (100 Stratified 2014–2015 Ebola Genomes × 18,996 bp, `60,000` states)

| Engine (100 Ebola Genomes, `463` patterns) | Wall | States/s | tMRCA (yr) | Clock ($\times 10^{-3}$/yr) | $\kappa$ | $\alpha$ | $N_e$ | Med ESS/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PhyloInference Native (`:MH`, 8t)** | 5.5 s | 10,977 | **2013.835** | **0.834** | **12.61** | **0.08** | **3.23** | 0.47 |
| **PhyloInf + BEAGLE (`:MH`, SSE 8t)** | 6.5 s | 9,245 | **2013.835** | **0.834** | **12.61** | **0.08** | **3.23** | 0.39 |
| **BEAST X 10.6.0 (BEAGLE SSE 8t)** | **3.6 s** | **16,766** | **2013.838** | **0.850** | **11.69** | **0.07** | **3.78** | **0.88** |

- `PhyloInference` Native 8t and `PhyloInference + BEAGLE 8t` produce **bit-identical posterior means** (confirming exact numerical parity), and Native 8t is **1.19× faster**.
- `PhyloInference` and **BEAST X 10.6.0** agree on outbreak **tMRCA within `0.003` years (`1.1` days!)** (`2013.835` vs `2013.838`), Ebola clock rate (`0.834` vs `0.850 × 10^-3` subs/site/yr), strong transition bias ($\kappa \approx 12$), and strong rate heterogeneity ($\alpha \approx 0.08$).

## 4. Closing the 100-Genome Gap & Equal Wall-Clock (~8–10 s) Estimation Error Comparison

Profiling the 100-genome (`463`-pattern) Ebola run revealed three hotspots that were subsequently fixed:
1. **Branchless SIMD fused pruning + lazy 1-`log`-per-pattern root contraction** in `src/likelihood/pruning.jl` (eliminating `if mmax < _SCALE_THRESHOLD` branches inside the hot `@simd` loop and cutting root transcendentals from `9` to `1` `log` per pattern when unscaled, plus caching `P_bufs` on clean sibling edges and zero-alloc dirty postorder): sped up 1t full pruning (`477 -> 345 µs`), 1t 1-node dirty move (`133 -> 102 µs`), and 8t 1-node dirty move (`66.6 -> 59.1 µs`).
2. **Incremental `SubtreeSlideOperator`** in `src/inference/operators.jl`: replaced `mark_all_dirty!(tr)` on non-root subtree slides (~98% of slides) with `mark_dirty_to_root!(tr, p); mark_dirty_to_root!(tr, gp)`.
3. **Markov-blanket `_rebuild_descendants!`** in `src/dag/dag.jl`: value propagation stops at downstream `StochasticNode`s so changing tree-prior parameters (like `Ne`) updates `tree` log-prior without re-pruning `seq` (`PhyloCTMC`).

Together these lifted 100-genome 60,000-state `PhyloInference Native (:MH, 8t)` throughput from **`5.50 s` (`10,977 states/s`)** to **`3.80 s` (`15,783 states/s`, +44%)**, closing the gap with BEAST X 10.6.0 (`3.6 s`, `16,766 states/s`).

### Sampler-Agnostic Equal Wall-Clock (~8–10 s) Estimation Error (`benchmarks/ebov/bench_estimation_error.jl`)

Because a "step" differs dramatically across BEAST/PhyloInference `:MH` (1 proposal), RevBayes (~88 weighted moves/generation), and `:NUTS_TREE` (multi-leapfrog HMC trajectory), all engines were evaluated over **3 independent random seeds** at equal **~8–10 s wall-clock budgets** against a **1.2M-state gold-standard reference posterior** (600k BEAST X + 600k `PhyloInference` states, which agreed to `2.4 days` on `tMRCA`: `2013.948` vs `2013.942`, and `0.00096` vs `0.00096` on `clock_rate`):

| Engine / Sampler (100 Ebola Genomes) | Avg Wall | Mean z-RMSE ($\sigma^*$ units) | tMRCA RMSE | Clock Rate RMSE | SD RelErr | Min ESS/s | Med ESS/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BEAST X 10.6.0 (BEAGLE SSE 8t)** | 8.2 s | **0.244** | **5.5 d** | 2.31% | 17.2% | 1.69 | 2.67 |
| **PhyloInf + BEAGLE (`:MH`, SSE 8t)** | **7.7 s** | **0.282** | 8.6 d | **2.16%** | 39.8% | **2.22** | **4.31** |
| **PhyloInference Native (`:MH`, 8t)** | 9.7 s | **0.284** | 13.5 d | 2.83% | **11.9%** | 1.41 | 2.78 |
| **BEAST 2.6.7 (BEAGLE SSE 1t)** | 7.3 s | 0.667 | 8.8 d | 6.40% | 44.2% | 0.31 | 0.58 |
| **PhyloInference Native (`:NUTS_TREE`)** | 5.8 s | 5.846 | 241.0 d | 38.52% | 130.8% | 0.80 | 1.03 |
| **RevBayes 1.4.2 (native C++, 1t)** | 9.1 s | 8.875 | 722.7 d | 28.56% | 122.8% | 0.19 | 2.99 |

*(Note: In ~8–10 s on 100 Ebola genomes, BEAST X 8t, `PhyloInference + BEAGLE 8t`, and `PhyloInference Native 8t` all achieve `< 0.29` posterior-SD z-RMSE and `2.2–2.8%` clock-rate RMSE, beating BEAST 2.6.7 SSE 1t by 2.4–2.7× in estimation error; RevBayes 1.4.2 and `:NUTS_TREE` had not yet burned in the 100-taxon topology within 9 s, illustrating why equal-wall-clock z-RMSE is far more diagnostic than raw scalar ESS/s.)*
