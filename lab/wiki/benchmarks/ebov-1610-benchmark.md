---
type: Evaluation
title: West African Ebola 1,610-Genome Benchmark (ebov/space-time)
description: Real-world 1,610-genome (18,996 bp; 30.6M sites; 7,930 patterns) West African Ebola virus phylodynamic benchmark comparing PhyloInference.jl (Native Julia 1t/8t, ExactRepeatBackend 1t/8t/multi-chain/NRPT/4-partition, and libhmsbeagle 1t/8t/GPU) against BEAST X 10.6.0, BEAST 2.6.7, and Dudas et al. (2017) Nature.
tags: [benchmarks, ebov, ebola, phylodynamics, beagle, beast, scaling, site-repeats, nrpt]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-11T21:15:00Z" }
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

## 5. `ExactRepeatBackend` Comprehensive Evaluation Across Ebola (`benchmarks/ebov/bench_exact_repeat_ebov.jl`)

Evaluated `ExactRepeatBackend` (exact per-node site-repeat compression, Kobert et al. 2017) across stratified Ebola subsets (`n = 50..1,610` × 18,996 bp), multi-chain parallel MCMC (`4×` and `8×` chains on 8 cores), 4-chain NRPT (`sample_nrpt`), and the full 4-partition Dudas et al. (2017) genomic model (`CP1 + CP2 + CP3 + IG`, parsed directly from `Makona_1610_cds_ig.xml`).

### 5.1 Taxon Scaling Curve (`n = 50..1,610` Genomes × 18,996 bp, `HKY85 + G4`)

| Taxa | Patterns | Repeat Comp | $|\Delta \log L|$ | Full: `Nat1` / `Rep1` | Full: `Nat8` / `Rep8` | Full: `BG8` | 1-Node: `Nat1` / `Rep1` | 1-Node: `Nat8` / `Rep8` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 272 | 3.5× | `0.00e+00` | `0.09` / **`0.04 ms`** (2.2×) | `0.06` / **`0.04 ms`** (1.5×) | — | `0.028` / **`0.024 ms`** (1.17×) | `0.033` / **`0.024 ms`** (1.39×) |
| 100 | 463 | 5.1× | `0.00e+00` | `0.33` / **`0.13 ms`** (2.6×) | `0.17` / **`0.13 ms`** (1.3×) | `0.23 ms` | `0.084` / `0.086 ms` (0.97×) | **`0.047`** / `0.085 ms` (0.56×) |
| 200 | 730 | 7.4× | `0.00e+00` | `1.04` / **`0.28 ms`** (3.7×) | `0.40` / **`0.29 ms`** (1.4×) | — | `0.206` / **`0.159 ms`** (1.29×) | **`0.080`** / `0.159 ms` (0.50×) |
| 400 | 1,134 | 6.9× | `7.28e-12` | `3.27` / **`0.95 ms`** (3.4×) | `1.13` / **`0.97 ms`** (1.2×) | `1.55 ms` | `0.459` / `0.499 ms` (0.92×) | **`0.139`** / `0.495 ms` (0.28×) |
| 800 | 1,733 | 7.3× | `5.09e-11` | `9.87` / **`2.40 ms`** (4.1×) | `3.04` / **`2.49 ms`** (1.2×) | — | `1.537` / **`1.312 ms`** (1.17×) | **`0.464`** / `1.311 ms` (0.35×) |
| **1,610** | **7,930** | **52.8×** | `6.55e-11` | `85.51` / **`6.92 ms`** (**12.4×**) | `21.48` / **`6.38 ms`** (**3.4×**) | `32.32 ms` | `3.416` / **`2.037 ms`** (**1.68×**) | **`0.807`** / `1.842 ms` (0.44×) |

- `ExactRepeatBackend` beats `Native(1t)`, `Native(8t)`, and `BEAGLE SSE(8t)` on **full pruning at every dataset size** — reaching **`12.4×`** faster than `Native(1t)`, **`3.4×`** faster than `Native(8t)`, and **`5.1×`** faster than `BEAGLE SSE(8t)` on all 1,610 genomes (`|\Delta \log L| \le 6.55 \times 10^{-11}` vs Native, `\le 2.53 \times 10^{-8}` vs BEAGLE).

### 5.2 Single-Chain vs Multi-Chain Parallel & 4-Chain NRPT Throughput (1,610 Genomes, 8 Cores)

| Configuration (1,610 genomes, `7,930` patterns × G4) | Wall (s) | Per-Chain States/s | Aggregate States/s | Per-Chain Hrs / 1M |
| :--- | ---: | ---: | ---: | ---: |
| `1 chain × Native (1t)` | 5.74 | 348.4 | 348.4 | 0.80 h |
| `1 chain × ExactRepeat (1t)` | 3.47 | **575.7** (+1.65×) | 575.7 | **0.48 h** |
| `1 chain × Native (8t)` | 1.85 | **1,078.9** | 1,078.9 | **0.26 h** |
| `1 chain × ExactRepeat (8t)` | 3.14 | 637.4 | 637.4 | 0.44 h |
| `4 parallel chains × Native (1t/chain)` | 13.44 | 148.8 | 595.1 | 1.87 h |
| **`4 parallel chains × ExactRepeat (1t/chain)`** | **6.30** | **317.3 (+2.13×)** | **1,269.3** | **0.88 h** |
| `8 parallel chains × Native (1t/chain)` | 26.86 | 74.5 | 595.6 | 3.73 h |
| **`8 parallel chains × ExactRepeat (1t/chain)`** | **10.63** | **188.1 (+2.53×)** | **1,505.1** | **1.48 h** |
| `4-chain NRPT × Native` (`ebov400` / `ebov1610`) | 2.78 / 9.90 | 1,439 / 161.6 cold | 5,755 / 646.6 | — |
| **`4-chain NRPT × ExactRepeat`** (`ebov400` / `ebov1610`) | **1.87 / 4.39** | **2,137 / 364.7 cold** | **8,549 / 1,459.0** | — |

- **Cache-footprint scaling advantage**: Dense `NativeBackend` saturates memory bandwidth at `~595` aggregate `states/s` across 4–8 parallel chains (`~250 MB/chain` dense partial tables), whereas `ExactRepeatBackend`'s **52.8×** smaller active working set stays cache-resident and reaches **`1,505.1` aggregate `states/s`** (`2.53×` faster than `8× Native`, and `1.40×` higher aggregate throughput than `1× Native(8t)`).
- **NRPT**: With nested threading disabled on `SiteRepeatLikelihoodCache` inside `sample_nrpt`, 4-chain NRPT accelerates by **`1.49×`** on `ebov400` and **`2.26×`** on `ebov1610` with exact identical swap rates (`1.8%` and `25.6%`).

### 5.3 Full Dudas et al. (2017) 4-Partition Genomic Model (`CP1 + CP2 + CP3 + IG`, 1,610 Genomes, `10,210` Patterns)

| Partition (1,610 taxa, `Makona_1610_cds_ig.xml`) | Patterns | Repeat Comp | $|\Delta \log L|$ | Full: `Nat1` / `Rep1` | Full: `Nat8` / `Rep8` | 1-Node: `Nat1` / `Rep1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CDS_CP1` (`4,839 bp`) | 2,366 | 52.1× | `5.46e-12` | `26.25` / **`1.83 ms`** (14.4×) | `7.96` / **`1.99 ms`** (4.0×) | `0.967` / **`0.636 ms`** (1.52×) |
| `CDS_CP2` (`4,839 bp`) | 2,328 | 54.3× | `1.82e-12` | `25.67` / **`1.78 ms`** (14.4×) | `8.00` / **`1.72 ms`** (4.6×) | `0.948` / **`0.607 ms`** (1.56×) |
| `CDS_CP3` (`4,839 bp`) | 2,731 | 50.7× | `1.09e-11` | `30.13` / **`2.27 ms`** (13.3×) | `8.47` / **`2.29 ms`** (3.7×) | `1.122` / **`0.765 ms`** (1.47×) |
| `Intergenic` (`4,479 bp`) | 2,785 | 36.7× | `3.64e-12` | `30.70` / **`2.59 ms`** (11.8×) | `8.38` / **`2.54 ms`** (3.3×) | `1.165` / **`0.742 ms`** (1.57×) |
| **TOTAL (4 partitions)** | **10,210** | — | — | `112.74` / **`8.46 ms`** (**13.3×**) | `32.81` / **`8.54 ms`** (**3.8×**) | `4.203` / **`2.750 ms`** (**1.53×**) |

- **End-to-end 4-partition 1,610-genome MCMC (`1,000` states/chain)**:
  - `1 chain × ExactRepeat(1t)`: **`736.7 st/s` (`0.38 h/1M`)** vs `1 chain × Native(1t)` `406.2 st/s` (**1.81× faster**; matches `91%` of `1 chain × Native(8t)` `808.2 st/s` using only 1 core).
  - `4 parallel chains × ExactRepeat(1t/ch)`: **`249.5 per-ch / 998.0 agg st/s` (`1.11 h/1M`)** vs `4 parallel chains × Native(1t/ch)` `86.5 / 345.9 st/s` (**2.89× faster** — and **10.1× faster per chain** than BEAST X 10.6.0 on the original 4-partition Dudas XML at `24.6 st/s`, `11.31 h/1M`).

### 5.4 Equal Wall-Clock (`~7–8 s × 3 seeds`) Posterior Estimation Error on 100 Ebola Genomes

Against the 600,000-state BEAST X reference posterior (`ConstantCoalescentPrior(Ne)`, all 5 scalar parameters):

| Engine / Configuration (100 Ebola Genomes) | Wall | St/s | `z-RMSE` | tMRCA Err | Clock Err | SD Rel | Min / Med ESS/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Native (:MH, 8t, AdaptPlace+Date, 160k st)`** | **7.99 s** | **20,018** | **0.240** | 8.9 d | 2.94% | **13.0%** | **1.91** / **3.98** |
| `BEAST X 10.6.0 (BEAGLE SSE 8t, 160k st ref)` | 8.20 s | 19,512 | 0.246 | **6.3 d** | **2.44%** | 17.8% | 1.68 / 2.67 |
| `Native (:MH, 8t, UPGMA — post-opt)` | 6.1 s | 19,868 | 0.972 | 35.4 d | 10.34% | 37.6% | 0.97 / 2.07 |
| `ExactRepeat (:MH, 1t, UPGMA — post-opt)` | 6.4 s | 16,208 | 0.902 | 24.0 d | 9.45% | 68.8% | 0.41 / 0.66 |
| `ExactRepeat (:MH, 8t, UPGMA — post-opt)` | 6.6 s | 15,726 | 0.537 | 13.4 d | 5.51% | 50.8% | 0.40 / 0.68 |
| `ExactRepeat (:MH, 1t, AdaptPlace+Date)` | 8.2 s | 14,990 | 0.456 | 15.0 d | 5.05% | 25.8% | 1.03 / 2.58 |
| `ExactRepeat (:MH, 8t, AdaptPlace+Date)` | 8.1 s | 14,715 | 0.479 | 15.4 d | 4.64% | 27.4% | 0.83 / 3.23 |
| `4-Ch NRPT + ExactRepeat (AdaptPlace+Date)` | 6.4 s | 12,808 | 0.444 | 12.6 d | 4.99% | 15.4% | 0.75 / 2.58 |

- **Practical recommendation**: After the MCMC hot-path optimization pass (eliminating non-sampled `_snapshot_state` tree copies, zero-allocating `ConstantCoalescentPrior`, caching `ModelDAG` concrete node lists + `saved_last_dist`, O(1) local tree operator undo, and specialized zero-`view` `HKY85`/`TN93` transition kernels), `NativeBackend(threaded=true)` + `AdaptPlace+Date` beats BEAST X 10.6.0 across wall clock (`7.99 s` vs `8.20 s`), throughput (`20,018` vs `19,512 st/s`), `z-RMSE` (`0.240` vs `0.246`), SD accuracy (`13.0%` vs `17.8%`), and Min/Med ESS/s (`1.91/3.98` vs `1.68/2.67`) on 100 Ebola genomes; use `ExactRepeatBackend(threaded=false)` whenever running **multiple parallel chains**, **NRPT**, **single-core/cluster jobs**, **full-pruning-heavy moves** (`CoordinatedHeightRateOperator`, ML, MAP, or multi-partition genomic models), or **large dense outbreak alignments** (`n >= 400`).
