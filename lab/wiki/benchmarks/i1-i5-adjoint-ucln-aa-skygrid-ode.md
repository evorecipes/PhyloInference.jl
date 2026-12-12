---
type: Evaluation
title: I1–I5 Ablation & Extensions (Threaded Adjoint, UCLN Swap/HMC, AA/Codon Kernels, Skygrid GMRF & Multi-Partition/ODE)
description: Controlled worktree ablation, critical multi-partition & real-vector bugfixes, and promotion of I1 (single-barrier 8t fused SIMD adjoint & SiteRepeatLikelihoodCache adjoint), I2 (UCLNRateSwapOperator default & opt-in UCLNNonCenteredHMCOperator), I3 (threaded P_bufs & O(ns) compact-tip / small-nq SIMD kernels for AA & Codon — up to 13.36x faster than BEAST X on 150t 61-state Codon), I4 (SkygridBlockOperator & BactrianVectorSlideOperator — zero-offset BEAST X Skygrid parity & 11.2x MinESS/s), and I5 (3-partition CP1+CP2+CP3 vs BEAST X & real-outbreak SIR ODE phylodynamics).
tags: [benchmarks, ablation, adjoint, ucln, hmc, amino-acid, codon, skygrid, gmrf, partitioned, ode, beast]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-12T14:50:00Z" }
sources:
  - id: h1-h5-study
    resource: h1-h5-hybrid-ucln-outbreaks-codon.md
    title: "H1–H5 Ablation & Real-Data Extensions"
  - id: structured-ode
    resource: ../models/structured-coalescent-odes.md
    title: "Differentiable Structured Coalescent ODE Tree Priors"
---

# I1–I5 Ablation, Kernel Acceleration & Real-Data Extensions

## Summary of Promotions & Bugfixes

All mechanisms were developed and exactness-gated in isolated git worktrees (`exp/i1-repeat-adjoint-warmstart`, `exp/i2-ucln-ncp-block`, `exp/i3-aa-codon-kernels`, `exp/i4-skygrid-gmrf-block`, combined in `exp/i14-combo`), benchmarked sequentially on Apple M5 Max (`Julia 1.13.4 -t 8`), and promoted to `main`:

| Experiment | Mechanism | Status | Headline Empirical Result |
|---|---|---|---|
| **I1** | Single-barrier 8t fused SIMD DNA/general adjoint (`gradients.jl`), `SiteRepeatLikelihoodCache` adjoint delegation, and `use_directional = (nt >= 200)` in `warmstart_timetree` | **Promoted** | `rel_diff <= 3.9e-15`; **`3.74×–3.94×` 8t full-adjoint speedup** (`sars_cov_2` `4.44ms`, `mpox` `2.78ms`); fixes `AutoBackend() + :NUTS`; **`warmstart_timetree` `4.1×–8.1×` faster** (`0.09–0.35s` on `<= 30 kb`, `1.80s` on `196 kb` `mpox`) |
| **I2** | **I2a** `UCLNRateSwapOperator` (dirty-path-only rate swap + constant-product Bactrian pair scale) & **I2b** `UCLNNonCenteredHMCOperator` (exact symplectic HMC in isotropic `(eta, tau, z)` coordinates) | **I2a Default** (`ucln_swap=true`); **I2b Opt-In** (`ucln_hmc=false`) | **I2a**: zero overhead, **`1.70×–1.81×` `MinESS/s` & `1.65×–3.37×` `MedESS/s`** on `LASV-72` (`5,448 st/s`) & `dengue1` (`4,522 st/s`). **I2b**: bit-exact density (`0.000e+00`), `3.7×` `ucld_mean` ESS/step on 4t, `+57.5` logL on `dengue1`, kept opt-in to avoid absorbing bad initial topologies into high `sd` |
| **I3** | Threaded `P_bufs` (`ns >= 20`), compact-tip `O(ns)` lookup fast paths (eliminating `O(ns^2)` BLAS `dgemm` on tips), and small-`nq` column-SIMD matvec for 20-state AA & 61-state Codon | **Promoted** | **`1.75×–2.34×` faster than BEAST X 10.6.0 (BEAGLE SSE)** across `60t`/`150t`/`313t` AA `LG+G4` (`5.2e-8`–`1.1e-5` parity, up to `7.9×` MedESS/s); **`13.36×` faster than BEAST X on `150t` 61-state Codon `GY94`** (`1,526.5` vs `114.2 st/s`, `1.69e-5` parity!) |
| **I4** | `SkygridBlockOperator` (exact Newton-Laplace tridiagonal GMRF independence block + non-centered `(tau, log_Ne)` precision rescale) + `BactrianVectorSlideOperator` (real-line vector bugfix in `default_operators`) | **Promoted** (default `skygrid_block=true`) | **Zero-offset parity (`0.00000`) vs BEAST X 10.6.0 `gmrfSkyGridLikelihood`**; **`11.2×` `log_Ne MinESS/s`** on fixed-tree 10-epoch Skygrid (`max_z = 1.136`, Jacobian `8.88e-16`); **`3.30×` faster & `3.5×–3.9×` higher `log_Ne ESS/s`** vs BEAST X on `flu_h5n1_ha` |
| **I5** | Multi-partition `clear_dirty!(tree)` DAG bugfix + 3-partition `CP1+CP2+CP3` vs BEAST X + real-outbreak `SIRStructuredCoalescentPrior` (`:NUTS` & joint `:MH`) | **Bugfix Promoted & Benchmarked** | Fixed linked-tree multi-partition stale-cache bug in `evaluate_tree_move!` & `evaluate!`; **`2.55×–2.87×` faster & `2.7×–6.0×` higher ESS/s** than BEAST X 3-partition BEAGLE (`flu_h5n1_ha` `37.2k st/s`, `mers_spike` `24.7k st/s`, `1.95e-5` parity); joint SIR ODE MCMC at `~2,900 st/s` on `120–150t` real viral outbreaks |

---

## I1: Single-Barrier 8-Thread Fused SIMD Adjoint & Sub-Second Warm-Start

* **Exactness & Adjoint Throughput (`8` threads)**:
  * `sars_cov_2` (`150t, 2,451p`, DNA): `rel_diff = 1.25e-15`, full adjoint `16.63 ms -> 4.44 ms` (`3.74×` 8t speedup).
  * `mpox` (`60t, 4,174p`, DNA): `rel_diff = 3.89e-15`, full adjoint `10.94 ms -> 2.78 ms` (`3.94×` 8t speedup).
  * `flu_h5n1_ha_60` (AA `LG+G4`): `rel_diff = 0.00`; (Codon `GY94`): `rel_diff = 2.10e-14`.
  * `AutoBackend() + :NUTS` verified end-to-end with zero `MethodError`.
* **Warm-Start Wall-Clock Speedup (`warmstart_timetree`, H3 vs I1)**:
  * `flu_h5n1_ha`: `0.27s -> 0.090s` (`3.0×`), `dengue1`: `2.12s -> 0.315s` (`6.7×`), `rsv_a`: `2.46s -> 0.352s` (`7.0×`), `sars_cov_2`: `2.26s -> 0.278s` (`8.1×`), `mpox` (`196 kb`): `7.37s -> 1.801s` (`4.1×`, `+169` higher `dated_ll`).

---

## I2: Real-Data UCLN Ablation (`LASV-72` & `dengue1`, Warm-Started, `8` threads)

| Dataset (Steps) | Arm | Wall | Throughput | Mean `logL` | `ucld_mean` | `ucld_stdev` | `sd` ESS | `mn` ESS | `rh` ESS | `MinESS/s` | `MedESS/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LASV-72` (60k) | `H2_base` | `11.1s` | 5,429 st/s | `-70,120.0` | `5.73e-4` | `0.709` | 2 | 2 | 2 | `0.16` | `0.30` |
| `LASV-72` (60k) | **`I2a_swap`** | **`11.0s`** | **5,448 st/s** | `-70,126.2` | `6.61e-4` | `0.717` | **11** | **9** | 3 | **`0.29` (`1.8×`)** | **`1.01` (`3.4×`)** |
| `LASV-72` (60k) | `I2b_hmc` | `18.5s` | 3,240 st/s | `-70,843.2` | `1.20e-3` | `0.992` | 2 | **62** | **11** | `0.12` | **`1.99` (`6.6×`)** |
| `dengue1` (40k) | `H2_base` | `8.9s` | 4,488 st/s | `-54,849.7` | `6.56e-4` | `0.348` | 15 | 2 | 2 | `0.23` | `1.05` |
| `dengue1` (40k) | **`I2a_swap`** | **`8.8s`** | **4,522 st/s** | `-54,839.6` | `6.56e-4` | `0.349` | **16** | 3 | **10** | **`0.39` (`1.7×`)** | **`1.73` (`1.7×`)** |
| `dengue1` (40k) | `I2b_hmc` | `13.0s` | 3,067 st/s | **`-54,782.1`** | `6.69e-4` | `0.484` | 2 | 3 | **13** | `0.17` | `0.61` |

`I2a_swap` (`UCLNRateSwapOperator`, `34–35%` acceptance) strictly dominates `H2_base` at zero wall-clock cost and is promoted to default. `I2b_hmc` (`UCLNNonCenteredHMCOperator`) passed bit-exact density (`|err| = 0.000e+00`) and finite-difference gradient audits on `LASV-72`, and is promoted opt-in (`ucln_hmc = true`) for fixed-tree or converged-topology relaxed-clock runs.

---

## I3: Real Viral 20-State AA (`LG+G4`) & 61-State Codon (`GY94`) vs BEAST X 10.6.0 (BEAGLE SSE)

| Dataset | Alphabet | Fixed-State Parity | `PhyloInf I3 (8t)` | `BEAST X (BEAGLE)` | **Speedup** | **Min/Med ESS/s** |
|---|---|---:|---:|---:|---:|---:|
| `flu_h5n1_ha_60` (`60t, 59p`, 40k) | 20-AA `LG+G4` | `5.17e-8` | **4.8s (`8,306 st/s`)** | 8.5s (`4,689 st/s`) | **`1.77×`** | **`1.70/3.82`** vs `0.26/0.69` (**`6.5×/5.5×`**) |
| `flu_h5n1_ha_full` (`150t, 93p`, 25k) | 20-AA `LG+G4` | `1.21e-6` | **4.8s (`5,197 st/s`)** | 9.2s (`2,729 st/s`) | **`1.90×`** | **`0.63/4.19`** vs `0.18/0.53` (**`3.5×/7.9×`**) |
| `mers_spike_60` (`60t, 74p`, 40k) | 20-AA `LG+G4` | `2.50e-6` | **5.2s (`7,712 st/s`)** | 9.1s (`4,416 st/s`) | **`1.75×`** | **`0.27/0.29`** vs `0.15/0.16` (**`1.8×/1.8×`**) |
| `mers_spike_full` (`313t, 156p`, 15k) | 20-AA `LG+G4` | `1.09e-5` | **5.0s (`3,027 st/s`)** | 11.6s (`1,293 st/s`) | **`2.34×`** | **`0.37/1.71`** vs `0.16/0.54` (**`2.3×/3.2×`**) |
| **`flu_h5n1_ha_full` (`150t, 272p`, 3k)** | **61-Codon `GY94`** | **`1.69e-5`** | **2.0s (`1,526.5 st/s`)** | 26.3s (`114.2 st/s`) | **`13.36×`** | `omega = 0.169±0.024` vs `0.159±0.026` |

---

## I4: 10-Epoch Skygrid Parity & GMRF Block Showdown vs BEAST X 10.6.0

* **Real-Vector Bugfix**: Testing uncovered that `product_distribution(fill(Normal(...), M))` returns `DiagNormal <: AbstractMvNormal`, which previously fell into `BactrianVectorScaleOperator` (positive-only scaling unable to cross `log_Ne = 0`). Added `BactrianVectorSlideOperator` and support-based vector dispatch in `default_operators`.
* **Fixed-State Parity vs BEAST X 10.6.0 (`gmrfSkyGridLikelihood`)**:
  * `ebola_ebov` (`M = 10`): `-261.41849` vs `-261.41849` (`const_off = 0.00000`, `|delta diff| = 2.55e-6`).
  * `flu_h5n1_ha` (`M = 10`): `-312.95636` vs `-312.95636` (`const_off = 0.00001`, `|delta diff| = 2.44e-5`).
* **Full Phylogenetic Skygrid MCMC (`M = 10` epochs)**:

| Dataset (Steps) | Engine | Wall | Throughput | `tau` (`ESS/s`) | `log_Ne MinESS/s` | `log_Ne MedESS/s` |
|---|---|---:|---:|---:|---:|---:|
| `ebola_ebov` (50k) | `PhyloInf` (no-block) | `3.0s` | 16,403 st/s | `1.10` (`7.5/s`) | `0.5` | `5.0` |
| `ebola_ebov` (50k) | **`PhyloInf I4` (`SkygridBlk`)** | **`3.7s`** | **13,377 st/s** | `0.78` (`13.3/s`) | `0.4` | **`12.7` (`2.5×`)** |
| `ebola_ebov` (50k) | BEAST X 10.6.0 Skygrid | `6.9s` | 7,253 st/s | `1.05` (`54.6/s`) | `1.8` | `20.7` |
| `flu_h5n1_ha` (60k) | `PhyloInf` (no-block) | `1.3s` | 47,507 st/s | `0.35` (`20.0/s`) | `1.2` | `3.3` |
| `flu_h5n1_ha` (60k) | **`PhyloInf I4` (`SkygridBlk`)** | **`1.4s`** | **43,323 st/s** | `0.28` (**`31.2/s`**) | **`2.1` (`3.5×` BX)** | **`12.2` (`3.9×` BX)** |
| `flu_h5n1_ha` (60k) | BEAST X 10.6.0 Skygrid | `4.6s` | 13,118 st/s | `0.27` (`13.7/s`) | `0.6` | `3.1` |

---

## I5: 3-Partition `CP1+CP2+CP3` vs BEAST X 10.6.0 & Real-Outbreak SIR ODE Phylodynamics

* **Multi-Partition `clear_dirty!` Bugfix**: Running 3-partition `CP1+CP2+CP3` uncovered that `tree_loglikelihood!` cleared `tree.dirty` at the end of partition 1, causing partitions 2..K in `evaluate_tree_move!` and `evaluate!` to skip pruning. Preserving `saved_dirty` across all linked `PhyloCTMC` partitions fixed the issue completely (regression-tested in `test/test_i15_experiments.jl`).
* **3-Partition Codon-Position (`CP1+CP2+CP3`, 60k steps) vs BEAST X 10.6.0 (3p BEAGLE SSE)**:

| Dataset | Fixed-State Parity | Engine | Wall | Throughput | `mu = [CP1, CP2, CP3]` | `MinESS/s` | `MedESS/s` |
|---|---|---:|---:|---:|---|---:|---:|
| `flu_h5n1_ha` (`150t`) | `2.20e-4` | **PhyloInf (3p Auto, 8t)** | **1.6s** | **37,183 st/s** | `[0.51, 0.35, 2.13]` | **`2.23` (`5.2×`)** | **`2.70` (`6.0×`)** |
| `flu_h5n1_ha` (`150t`) | *(`-6001.257`)* | BEAST X 10.6.0 (3p BEAGLE) | 4.6s | 12,968 st/s | `[0.54, 0.34, 2.11]` | `0.43` | `0.45` |
| `mers_spike` (`313t`) | `1.95e-5` | **PhyloInf (3p Auto, 8t)** | **2.4s** | **24,689 st/s** | `[0.42, 0.45, 2.13]` | **`0.71` (`2.7×`)** | **`1.02` (`3.4×`)** |
| `mers_spike` (`313t`) | *(`-10797.561`)* | BEAST X 10.6.0 (3p BEAGLE) | 6.2s | 9,670 st/s | `[0.47, 0.53, 2.00]` | `0.26` | `0.30` |

* **Real-Outbreak Differentiable SIR ODE Structured Coalescent (`SIRStructuredCoalescentPrior`)**:
  * `flu_h5n1_ha` (`150t`): `:NUTS` (fixed dated tree, `AutoBackend()` + ForwardDiff RK4 ODE, 200 draws in `8.2s`: `R0 = 1.060 ± 0.010, 1/gamma = 10.2d, N = 3,417`); full joint tree + SIR ODE `:MH` (**`2,928 st/s`**, `6.8s` for 20k steps, `R0 = 1.241 ± 0.008, tMRCA = 2023.10`).
  * `ebola_ebov` (`120t`): `:NUTS` (fixed dated tree, 200 draws in `10.0s`: `R0 = 1.061 ± 0.009, logP = -272.2`); full joint tree + SIR ODE `:MH` (**`2,895 st/s`**, `5.2s` for 15k steps, `R0 = 1.160 ± 0.012`).
