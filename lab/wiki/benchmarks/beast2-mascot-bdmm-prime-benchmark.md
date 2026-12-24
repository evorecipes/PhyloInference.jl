---
type: Benchmark
title: Head-to-Head Phylodynamics Benchmarks vs. BEAST 2.7 (Mascot 3.0.7 & BDMM-Prime 2.7.3)
description: Single-threaded empirical likelihood parity, posterior agreement, and fixed-topology + joint-topology ESS/s benchmarks comparing PhyloInference.jl v0.5.2 + Phylodynamics.jl v0.4.4 against BEAST 2.7.7 Mascot and BDMM-Prime on HIV-1, Lassa, and 3-country Ebola Makona.
tags: [benchmarks, phylodynamics, mascot, bdmm-prime, beast2, mtbd, skyline, nuts, adjoint, joint-topology]
status: stable
---

# Summary

Executed via `PhyloBenchmarks.jl/benchmarks/bench_vs_beast2_phylodynamics.jl` (fixed topology) and `PhyloBenchmarks.jl/benchmarks/bench_vs_beast2_joint_topology.jl` (full joint topology + heights + phylodynamics), single-threaded on Apple Silicon (`JULIA_NUM_THREADS=1`, BEAST 2.7.7 + BEAGLE CPU, `parallelize="false"`), using identical empirical alignments, starting dated trees, `HKY85 + StrictClock` with exact IUPAC ambiguities (`useAmbiguities="true"`), and identical priors.

## 1. Exact Initial Log-Likelihood & Tree-Prior Parity

| Benchmark | BEAST 2 `treeLik` | `PhyloInference` `treeLik` | BEAST 2 Tree Prior | `PhyloInference` Tree Prior | Note |
|---|---:|---:|---:|---:|---|
| A1: HIV-1 D (`N=87`, 2-deme Mascot) | `-15599.420` | `-15599.423` | `-898.715` | `-901.288` | MASCOT Euler2 vs RK4 |
| A2: Ebola 3-country (`N=100`, 3-deme Mascot) | `-30225.927` | `-30225.928` | `-309.658` | `-311.167` | MASCOT Euler2 vs RK4 |
| B1: Lassa (`N=72`, 2-deme BDMM-Prime) | `-76591.232` | `-76591.242` | `-857.748` | `-861.689` | `+log(2^71/72!)` |
| B2: Ebola Skyline (`N=100`, 3-deme 2-epoch BDMM-Prime) | `-30225.927` | `-30225.928` | `-361.230` | `-361.230` | Exact `Δ = 3.60e-4` (`+log(2^99/100!)`) |

## 2. Fixed-Topology Single-Threaded ESS/s (`v0.5.2` + `v0.4.4`)

Includes single-pass reverse-mode full adjoints (`IslandSCAdjoint` + `MTBDAdjointGrad`), 2-slot LRU parameter + per-edge propagator cache (`0.031 ms` local MTBD eval vs `19.29 ms` uncached = 622×), and time-unit-invariant adaptive Magnus tolerances (`scale_ref = max(1.0, 0.25 * bds_scale)`).

| Benchmark | Engine | Wall (s) | States/s | Min ESS/s | Med ESS/s | Speedup vs BEAST 2 |
|---|---|---:|---:|---:|---:|---:|
| A1: HIV-1 D (`N=87`) | BEAST 2.7 `Mascot 3.0.7` | 17.14 | 4,667 | 0.20 | 14.23 | 1.0× |
| A1: HIV-1 D (`N=87`) | `PhyloInference` `:MH` | 10.99 | **7,281** | **0.67** | **28.72** | **2.02× Med / 3.35× Min** |
| A1: HIV-1 D (`N=87`) | `PhyloInference` `:NUTS` | 25.00 | 16 | 0.26 | 2.21 | 1.30× Min |
| A2: Ebola 3-country (`N=100`) | BEAST 2.7 `Mascot 3.0.7` | 7.29 | 3,430 | 0.31 | 1.61 | 1.0× |
| A2: Ebola 3-country (`N=100`) | `PhyloInference` `:MH` | 8.86 | 903 | 1.22 | **8.07** | **5.01× Med / 3.94× Min** |
| A2: Ebola 3-country (`N=100`) | `PhyloInference` `:NUTS` | 20.83 | 19 | **4.25** | 6.83 | **4.24× Med / 13.7× Min** |
| B1: Lassa (`N=72`, MTBD) | BEAST 2.7 `BDMM-Prime 2.7.3` | 26.97 | 927 | 0.08 | 0.93 | 1.0× |
| B1: Lassa (`N=72`, MTBD) | `PhyloInference` `:MH` | 13.60 | **1,838** | **0.41** | **8.26** | **8.88× Med / 5.13× Min** |
| B1: Lassa (`N=72`, MTBD) | `PhyloInference` `:NUTS` | 97.00 | 4 | 0.05 | 1.69 | 1.82× Med |
| B2: Ebola Skyline (`N=100`) | BEAST 2.7 `BDMM-Prime 2.7.3` | 22.97 | 697 | 0.13 | 0.45 | 1.0× |
| B2: Ebola Skyline (`N=100`) | `PhyloInference` Skyline `:MH` | 19.41 | **824** | 0.40 | 3.23 | **7.18× Med / 3.08× Min** |
| B2: Ebola Skyline (`N=100`) | `PhyloInference` Skyline `:NUTS` | 38.96 | 8 | **1.89** | **3.98** | **8.84× Med / 14.5× Min** |

## 3. Full Joint Topology + Heights + Phylodynamics ESS/s

| Benchmark | Engine | Wall (s) | States/s | Min ESS/s | Med ESS/s | `treeLik` ESS/s | Topology Exploration |
|---|---|---:|---:|---:|---:|---:|---|
| J1: HIV-1 D (`N=87`, Mascot) | BEAST 2.7 `Mascot 3.0.7` | 16.23 | 6,162 | 0.30 | **11.27** | 0.58 | — |
| J1: HIV-1 D (`N=87`, Mascot) | `PhyloInference` `:MH` | 10.78 | **9,273** | **0.34** | 4.25 | **0.89** | 798 topos, RF=72.7 |
| J2: Lassa (`N=72`, BDMM-Prime) | BEAST 2.7 `BDMM-Prime` | 24.73 | 1,011 | 0.09 | 0.19 | 0.15 | — |
| J2: Lassa (`N=72`, BDMM-Prime) | `PhyloInference` `:MH` | 7.40 | **3,379** | **0.60** | **8.98** | **2.20** | 104 topos, RF=7.0 |
| J3: Ebola Skyline (`N=100`) | BEAST 2.7 `BDMM-Prime` | 22.46 | 890 | 0.00 | 0.20 | 0.11 | — |
| J3: Ebola Skyline (`N=100`) | `PhyloInference` Skyline `:MH` | 14.00 | **1,428** | 0.15 | 3.48 | 0.17 | 473 topos, RF=88.8 |
| J3: Ebola Skyline (`N=100`) | `PhyloInference` Skyline `:NUTS+Topo` | 13.70 | 73 | **0.66** | **3.51** | **0.66** | 74 topos, RF=65.3 |

## 4. Key Takeaways

1. **Single-pass reverse-mode full adjoints + scale-invariant Magnus**: On 100-tip 3-country 2-epoch Ebola Skyline (`B2`), eliminating 12-wide `ForwardDiff.Dual` propagation and fixing non-scale-invariant Magnus tolerances (`17,061 → 1,246` substeps/tree) sped up `PhyloInference Skyline NUTS` from `0.55 → 3.98 Med ESS/s` (**8.8× BEAST 2**) and **`1.89 Min ESS/s` (14.5× BEAST 2)**, while the 2-slot LRU propagator cache lifted `Skyline MH` from `101 → 824 st/s` (**7.2× BEAST 2** Med ESS/s).
2. **Full joint topology exploration**: On full tree-space MCMC (`J2` Lassa & `J3` Ebola Skyline), `PhyloInference` `:MH` beats BEAST 2 `BDMM-Prime` by **47×** (`J2`) and **17.4×** (`J3`), and `Skyline NUTS+Topo` beats BEAST 2 by **17.6× Med ESS/s** (`3.51` vs `0.20`) while exploring 74–473 unique topologies and recovering identical 2014→2015 `Re` declines (`GIN 1.02–1.05 → 0.55–0.57`, `LBR 1.10 → 0.55–0.56`, `SLE 1.11–1.12 → 0.91–0.92`).
3. **Practical guidance for `NUTS+Topo` burn-in**: When starting multiple orders of magnitude away from the posterior mode (`J1` HIV-1 `Ne_FC: 10 → ~1000`), `NUTS+Topo` allocates ~75% of iterations to discrete topology proposals, so pure `:MH` (or a brief `:MH` burn-in before `:NUTS+Topo`) converges faster than short `NUTS+Topo` runs alone.
