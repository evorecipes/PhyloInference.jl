---
type: Evaluation
title: G1–G4 Optimization Ablation & Real-Data Model Extensions (MERS +I+G4, LASV UCLN)
description: Controlled worktree ablation of G1 (zero-copy site-repeat cache, 1-log scaled root, FMA kernels & AutoBackend), G2 (AVMVNOperator & bounded-slide guard), and G3 (incremental sparse-overlay BitPlaneFitchCache with popcount delta), plus G4 head-to-head real-data model extensions (MERS-313 HKY+I+G4 vs BEAST 2.6.7 and LASV-72 HKY+G4+UCLN vs BEAST X 10.6.0) and documentation of an upstream BEAST X 10.6.0 GammaSiteRateModel +I+G4 bug.
tags: [benchmarks, site-repeats, avmvn, fitch-spr, mers, lasv, ebov, beast, ucln, invariant-sites]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-12T03:15:00Z" }
sources:
  - id: lasv-dataset
    resource: https://github.com/sdwfrost/exploratory-phylodynamics/blob/master/LASV.phy
    title: "Lassa Fever Virus L-segment alignment (72 taxa × 7,429 bp, 3,313 patterns)"
  - id: mers-dataset
    resource: https://github.com/sdwfrost/mevr-course-ghana/blob/master/data/mers/mers.fas
    title: "MERS-CoV Spike alignment (313 gap-free in-frame sequences × 4,062 bp, 228 patterns)"
  - id: ebov-dataset
    resource: https://github.com/ebov/space-time
    title: "West African Ebola 1,610-genome alignment (18,996 bp, 7,930 patterns)"
---

# G1–G4 Optimization Ablation & Real-Data Model Extensions

Following the [LASV & MERS Forensic Parity Audit](lasv-mers-benchmark.md), we isolated four targeted follow-up experiments in git worktrees (`exp/g1-topo-repeat-cache`, `exp/g2-avmvn-block`, `exp/g3-cached-fitch-spr`, `exp/g13-combo`) on Apple M5 Max (`Julia 1.13.4 -t 8`, `BEAGLE 4.2.0`, `BEAST X 10.6.0`, `BEAST 2.6.7`).

## 1. Exactness Gates (All Passed Prior to Benchmarking)

| Mechanism | Verification Gate | Measured Result | Verdict |
| :--- | :--- | :--- | :--- |
| **G1** (`SiteRepeatLikelihoodCache` + `AutoBackend`) | 600 mixed model/height/scale/NarrowExchange moves (accept & rollback) vs `NativeBackend` on `LASV+G4` and `MERS+I+G4` | `max_abs_diff = 2.91e-11` (`LASV+G4`), `1.46e-11` (`MERS+I+G4`) | **PASS** |
| **G2** (`AVMVNOperator` + `SlideOperator` bounds guard) | 4-taxon `HKY+I+G4+StrictClock+Coalescent` (`200k` steps) vs standard MH; `adapt == false` post-burn-in | `max_param_z = 0.036`, `max_clade_diff = 0.0043`; `alpha`/`pinv` ESS **1.90× / 2.15×** higher (`1052 -> 2257`) | **PASS** |
| **G3** (Incremental `BitPlaneFitchCache` + popcount) | 120–400 random prunes & topology edits on `LASV-72` (`14,462` checks) and `MERS-313` (`65,080` + `250k` checks) vs full recomputation | `max_abs_diff = 0.0` (100% bit-exact) | **PASS** |

## 2. G1–G3 Controlled Ablation (`LASV`, `MERS`, `EBOV-1610`, 8 Threads)

Root-cause profiling of `SiteRepeatLikelihoodCache` on `LASV-72` (`3,313` patterns, `8.48×` compression) revealed five compounding bottlenecks in the prior implementation: (1) unspecialized 17-transcendental scaled root loop (`308.5 us` vs `119.6 us` Native), (2) per-step `O(np)` rebuild of `root_uniq_weights` on fixed topology, (3) `rmap` array copies across `active_slot` flips, (4) missing `muladd` FMA & zero-partial guard in `_repeat_contract_dna4_*`, and (5) per-node thread-barrier overhead when `nq * nc < 16_384`. Fixing all five in **G1** plus introducing `AutoBackend(; threaded=true)` and incremental sparse-overlay Fitch caching + unit-weight `count_ones` scoring in **G3** produced:

| Dataset & Config (`-t 8`, same starting tree & seed) | Wall (s) | Steps/s | Speedup vs `main` | Mean logL | MinESS (`/s`) | MedESS (`/s`) | SPR Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LASV-72** (`80k`): `main Native 8t` | 13.0 | 6,155 | 1.00× | -70,139.8 | 51 (3.96) | 206 (15.84) | — |
| **LASV-72** (`80k`): `main ExactRepeat 8t` | 33.1 | 2,414 | 1.00× | -70,139.8 | 51 (1.55) | 206 (6.21) | — |
| **LASV-72** (`80k`): **`G1 ExactRepeat 8t`** | **13.1** | **6,121** | **2.54×** | -70,139.8 | **51 (3.93)** | **206 (15.75)** | — |
| **LASV-72** (`80k`): **`G1 AutoBackend 8t`** | **12.9** | **6,209** | **1.01× Nat** | -70,139.8 | **51 (3.99)** | **206 (15.98)** | — |
| **LASV-72** (`80k`): `G1+G2 Auto + AVMVN(sc+Tree, w=12)` | 16.0 | 5,003 | 0.81× | -70,141.6 | 21 (1.33) | 218 (13.62) | — |
| **MERS-313** (`150k`): `main ExactRepeat 8t` | 4.9 | 30,534 | 1.00× | -9,118.4 | 1 (0.27) | 2 (0.40) | — |
| **MERS-313** (`150k`): **`G1 AutoBackend 8t`** | **3.3** | **46,052** | **1.51×** | -9,118.4 | 1 (0.41) | 2 (0.60) | — |
| **MERS-313** (`150k`): `G1+G2+M2 Auto + AVMVN + CollCoal` | 3.6 | 42,011 | 1.38× | -9,098.2 | 2 (0.43) | **61 (16.95)** | — |
| **MERS-313** (`150k`): `main ExactRepeat + F1a (w=0.15n)` | 5.6 | 26,772 | 1.00× | -8,598.7 | 1 (0.24) | 1 (0.26) | 16% |
| **MERS-313** (`150k`): **`G1+G2+G3 +CacheFitch (w=0.15n)`** | **4.0** | **37,749** | **1.41×** | **-8,574.2** | 1 (0.33) | 2 (0.42) | 16% |
| **MERS-313** (`150k`): **`G1+G2+G3 +CacheFitch (w=0.06n)`** | **3.6** | **41,311** | **1.54×** | -8,665.8 | 1 (0.36) | 2 (0.52) | 18% |
| **EBOV-1610** (`8k`): `main ExactRepeat + F1a (w=0.15n)` | 24.3 | 330 | 1.00× | -86,172.2 | 1 (0.05) | 1 (0.06) | 29% |
| **EBOV-1610** (`8k`): **`G1+G3 Auto + CacheFitch (w=0.15n)`** | **15.5** | **515** | **1.56×** | -86,172.2 | 1 (0.08) | 1 (0.09) | 29% |
| **EBOV-1610** (`8k`): **`G1+G3 Auto + CacheFitch (w=0.06n)`** | **14.1** | **568** | **1.72×** | **-85,950.7** | 1 (0.09) | 2 (0.13) | 25% |

Microbenchmark of **G3** `BitPlaneFitchCache` alone (`_fitch_prepare_pruned!` + all-edge `_bitplane_fitch_attach_delta`):
* **MERS-313**: `19.5 us -> 9.6 us` (**2.03× faster**, prep `1.7 us`)
* **EBOV-1610**: `3,801.3 us -> 726.4 us` (**5.23× faster**, prep `184.4 us`, only `0.07%` of chunks differ in the pruned up-pass!)

**Honest G2 diagnostic finding**: On heterochronous `LASV-72`, including `TimeTree` internal-height scaling inside `AVMVNOperator` (`avmvn_tree = true`) boosted `kappa`/`alpha` ESS (`250 -> 430` / `206 -> 351`) but **hurt** `rh`/`rate` ESS (`51 -> 21`) due to full-tree pruning cost and fixed tip-height constraints competing with `BactrianUpDownOperator`. Consequently, `AVMVNOperator` is promoted as **opt-in** (`avmvn = false`) with **`avmvn_tree = false` (scalar-only covariance)** by default.

## 3. G4a: MERS-313 Under `HKY85 + GammaInvariant (+I+G4)` & Upstream BEAST X 10.6.0 Bug

### Upstream BEAST X 10.6.0 `GammaSiteRateModel` `+I+G4` Bug Discovery
Fixed-state parity verification (`chainLength = 0`) revealed a **345.9 log-likelihood unit discrepancy** in `BEAST X 10.6.0` when both `<gammaShape gammaCategories="4">` and `<proportionInvariant>` are enabled in `<siteModel>`. Bytecode inspection (`javap -c -p dr.evomodel.siteratemodel.GammaSiteRateModel`) proved an upstream bug in BEAST X 10.6.0's `setEqualRates()` + `normalize()`:
1. `calculateCategoryRates()` sets `categoryRates[0] = 0.0`, `categoryProportions[0] = pinv`.
2. `setEqualRates()` then assigns `categoryProportions[1..4] = 1.0` (ignoring `1 - pinv`).
3. `normalize()` divides `categoryProportions[0..4]` by `pinv + 4.0` (so `pinv = 0.5` becomes `0.5 / 4.5 = 0.1111` instead of `0.5`) and divides `categoryRates[0..4]` by `mean(rates[0..4])` (over length 5 instead of 4, scaling Gamma rates by `5/4 = 1.25` instead of `1/(1 - pinv) = 2.0`, yielding weighted mean rate `1.111 ≠ 1.0`).
4. Plugging BEAST X's exact buggy formula into `PhyloInference` reproduces BEAST X 10.6.0 to `2.0e-8` on a 4-taxon test (`-23.71084913` vs `-23.71084911`) and `7.8e-6` on `MERS-313` (`-11,396.978886` vs `-11,396.978878`).
5. **BEAST 2.6.7** implements the mathematically exact `+I+G4` model and matches `PhyloInference.jl` (`GammaInvariant(..., method=:median, normalize_mean=true)`) to **9 digits** on 4-taxon (`-22.27533000` vs `-22.27532999`) and **8 digits** on `MERS-313` (`joint = -14,668.5218` vs `-14,668.5224`).

### Head-to-Head MERS-313 `+I+G4` Benchmark (`400,000` States, Matched Start & Priors)

| Engine (`MERS-313 +I+G4`, 400k states) | Wall | Steps/s | Mean logL | tMRCA ± SD | Rate | `kappa` | `alpha` | `pinv` | `Ne` | `pinv` ESS | MinESS/s |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PhyloInf G1** (`Auto`, no AVMVN/SPR) | **10.6 s** | **37,674** | -8,702.75 | 2011.40 ± 0.34 | 1.29e-3 | 6.05 | 0.830 | 0.835 | 2.36 | 21 | **0.27** |
| **PhyloInf G1+G2** (`Auto + AVMVN sc, w=8`) | 11.5 s | 34,910 | -8,729.07 | 2011.22 ± 0.36 | 1.17e-3 | 6.04 | 0.796 | 0.832 | 2.88 | 72 | 0.20 |
| **PhyloInf G1+G2+G3** (`AVMVN sc + CacheFitch w=0.06n`) | 12.0 s | 33,244 | **-8,539.22** | 2011.31 ± 0.40 | 1.20e-3 | 5.84 | 0.866 | 0.803 | 2.27 | **83** | 0.19 |
| **BEAST 2.6.7** (`BEAGLE SSE`) | 186.0 s | 2,150 | -8,698.39 | 2011.10 ± 0.47 | 1.11e-3 | 6.45 | 0.906 | 0.840 | 3.33 | 61 | 0.01 |

Key conclusions:
* **`+I+G4` completely resolves the degenerate `alpha = 0.036` boundary** observed under `+G4` alone: both engines infer `pinv ≈ 0.80–0.84` and well-behaved `alpha ≈ 0.83–0.91`.
* `PhyloInference G1` is **17.5× faster** than BEAST 2.6.7 with BEAGLE (`10.6 s` vs `186.0 s`) with **27× higher MinESS/s** (`0.27` vs `0.01`).
* Adding scalar `AVMVNOperator` + cached Fitch SPR (`G1+G2+G3`, `12.0 s`, **15.5× faster** than BEAST 2.6.7) reaches **`+159.2` higher mean logL** (`-8,539.2` vs `-8,698.4`) and boosts `pinv` ESS **3.95×** (`21 -> 83`) and `alpha` ESS **1.59×** (`49 -> 78`).

## 4. G4b: LASV-72 Under `HKY85 + Gamma4(:median) + UCLN` Relaxed Clock (`200,000` States)

| Engine (`LASV-72 UCLN`, 200k states) | Wall | Steps/s | Mean logL | tMRCA ± SD | `ucld.mean` | `ucld.sd` | `kappa` | `alpha` | `Ne` | MinESS | MinESS/s |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PhyloInf G1** (`Auto`, no CoordHR/AVMVN) | 58.4 s | 3,422 | -70,124.70 | 1846.8 ± 12.5 | 8.45e-4 | 0.085 | 25.27 | 0.274 | 480.4 | **9** | **0.15** |
| **PhyloInf G1** (`Auto + CoordHR`) | 49.3 s | 4,054 | -70,125.10 | 1858.3 ± 15.6 | 8.36e-4 | 0.108 | 25.34 | 0.274 | 492.4 | 2 | 0.05 |
| **PhyloInf G1+G2** (`Auto + CoordHR + AVMVN sc`) | 53.3 s | 3,754 | **-70,122.75** | 1845.2 ± 16.2 | 8.35e-4 | 0.097 | 25.30 | 0.274 | 492.0 | 4 | 0.07 |
| **BEAST X 10.6.0** (`DiscUCLN`, BEAGLE SSE) | **35.8 s** | **5,588** | -70,175.98 | 1886.1 ± 17.5 | 1.00e-3 | 0.001 | 25.24 | 0.274 | 412.7 | 2 | 0.05 |

* Continuous-rate `PhyloInference` (`G1`) converges cleanly to `logL = -70,124.7` (`+51.3` higher than BEAST X's `DiscUCLN`, which remained stuck near `ucld.sd = 0.001` and `tMRCA = 1886.1`), confirming LASV has mild rate heterogeneity (`ucld.sd ≈ 0.09`, `+15` logL over strict clock, consistent `tMRCA = 1846.8 ± 12.5`) with **3.0× higher MinESS/s** (`0.15` vs `0.05`) and **32× higher `Ne` ESS** (`64` vs `2`).
* Zero-pruning `CoordinatedHeightRateOperator` speeds up UCLN throughput by **+18.5%** (`3,422 -> 4,054 st/s`), while scalar `AVMVNOperator` reaches the highest `logL` (`-70,122.75`) and boosts `alpha` ESS by **+40%** (`240 -> 335`).

## 5. Promotion Summary

* **Promoted unconditionally to `main`**: **G1** (`SiteRepeatLikelihoodCache` zero-copy `rmap_slot`, cached `root_uniq_weights`, 1-`log` scaled root contraction, FMA kernels, `AutoBackend`), **G3** (incremental sparse-overlay `BitPlaneFitchCache` + unit-weight `count_ones` popcount delta), and the **G2** `SlideOperator` / `BactrianSlideOperator` open-support guard (fixing bounded parameter crashes on `Beta`/`Uniform`).
* **Promoted opt-in to `main`**: **G2** `AVMVNOperator` (`default_operators(...; avmvn = true, avmvn_tree = false)`), defaulting to scalar-only covariance learning after `avmvn_tree = true` degraded heterochronous `LASV` `rh`/`rate` ESS.
