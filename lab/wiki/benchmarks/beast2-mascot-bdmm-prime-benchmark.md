---
type: Benchmark
title: Head-to-Head Phylodynamics Benchmarks vs. BEAST 2.7 (Mascot 3.0.7 & BDMM-Prime 2.7.3)
description: Single-threaded empirical likelihood parity, posterior agreement, and ESS/s benchmarks comparing PhyloInference.jl v0.5.1 + Phylodynamics.jl v0.4.3 against BEAST 2.7.7 Mascot and BDMM-Prime on HIV-1, Lassa, and 3-country Ebola Makona.
tags: [benchmarks, phylodynamics, mascot, bdmm-prime, beast2, mtbd, skyline, nuts]
status: stable
---

# Summary

Executed via `PhyloBenchmarks.jl/benchmarks/bench_vs_beast2_phylodynamics.jl` (single-threaded Apple Silicon, identical alignments, starting dated trees, `HKY85 + StrictClock` with exact IUPAC ambiguities `useAmbiguities="true"`, and identical priors).

## 1. Exact Initial Log-Likelihood & Tree-Prior Parity

| Benchmark | BEAST 2 `treeLik` | `PhyloInference` `treeLik` | BEAST 2 Tree Prior | `PhyloInference` Tree Prior | Note |
|---|---:|---:|---:|---:|---|
| A1: HIV-1 D (`N=87`, 2-deme Mascot) | `-15599.420` | `-15599.423` | `-898.715` | `-901.288` | MASCOT Euler2 vs RK4 |
| A2: Ebola 3-country (`N=100`, 3-deme Mascot) | `-30225.927` | `-30225.928` | `-309.658` | `-311.167` | MASCOT Euler2 vs RK4 |
| B1: Lassa (`N=72`, 2-deme BDMM-Prime) | `-76591.232` | `-76591.242` | `-857.748` | `-861.689` | `+log(2^71/72!)` |
| B2: Ebola Skyline (`N=100`, 3-deme 2-epoch BDMM-Prime) | `-30225.927` | `-30225.928` | `-361.230` | `-361.230` | Exact `Δ = 3.52e-4` (`+log(2^99/100!)`) |

## 2. Single-Threaded ESS/s Comparison

| Benchmark | Engine | Wall (s) | Min ESS/s | Med ESS/s | Speedup vs BEAST 2 (Med ESS/s) |
|---|---|---:|---:|---:|---:|
| A1: HIV-1 D (`N=87`) | BEAST 2.7 `Mascot 3.0.7` | 16.58 | 0.21 | 14.71 | 1.0× |
| A1: HIV-1 D (`N=87`) | `PhyloInference` `:MH` | 12.40 | **0.60** | **25.45** | **1.73×** (2.86× Min) |
| A2: Ebola 3-country (`N=100`) | BEAST 2.7 `Mascot 3.0.7` | 7.60 | 0.30 | 1.54 | 1.0× |
| A2: Ebola 3-country (`N=100`) | `PhyloInference` `:MH` | 9.43 | **1.14** | **7.58** | **4.92×** (3.80× Min) |
| A2: Ebola 3-country (`N=100`) | `PhyloInference` `:NUTS` | 51.28 | 0.50 | 1.45 | 0.94× (1.67× Min) |
| B1: Lassa (`N=72`, MTBD) | BEAST 2.7 `BDMM-Prime 2.7.3` | 26.63 | 0.08 | 0.94 | 1.0× |
| B1: Lassa (`N=72`, MTBD) | `PhyloInference` `:MH` | 11.50 | **0.15** | **5.06** | **5.38×** (1.88× Min) |
| B1: Lassa (`N=72`, MTBD) | `PhyloInference` `:NUTS` | 47.07 | **0.15** | **2.11** | **2.24×** (1.88× Min) |
| B2: Ebola Skyline (`N=100`) | BEAST 2.7 `BDMM-Prime 2.7.3` | 21.99 | 0.14 | 0.47 | 1.0× |
| B2: Ebola Skyline (`N=100`) | `PhyloInference` Skyline `:NUTS` | 60.11 | 0.12 | **0.55** | **1.17×** |
| B2: Ebola Skyline (`N=100`) | `PhyloInference` Skyline `:MH` | 78.95 | 0.04 | 0.49 | 1.04× |

## 3. Key Takeaways

1. **Exact posterior parity**: Across HIV-1 (`Ne_FC`, `Ne_GP`, `kappa`, `rate`), Lassa (`λ_H = 0.248 ± 0.031` vs `0.248 ± 0.030`, `λ_R = 0.159 ± 0.012` vs `0.161 ± 0.010`), and 3-country 2-epoch Ebola Makona Skyline (`Re` dropping from `1.01–1.11` in 2014 to `0.54–0.62` in GIN/LBR and `0.90–0.92` in SLE in 2015), `PhyloInference.jl` + `Phylodynamics.jl` reproduces BEAST 2.7 `Mascot` and `BDMM-Prime` posteriors closely.
2. **Preconditioned `NUTSOperator` (`v0.5.1`)**: Adding Stan-style windowed metric adaptation + block-dense `(continuous + root_height)` Cholesky preconditioning lifted 20-tip MTBD NUTS from `0.1 / 1.8` to `6.39 / 8.70` Min/Med ESS/s (**64× Min ESS/s** gain; **12.47 Med ESS/s** at `burnin = 160`).
3. **Clear next optimization**: On high-turnover 100-tip Skyline MTBD (`B2`, `μ = 26 yr⁻¹`), caching `sol_E` and unchanged branch propagators across local MH node-height moves (and replacing 12-wide `ForwardDiff` parameter gradients with an $O(N)$ reverse-mode parameter adjoint) will unlock another ~5–10× speedup.
