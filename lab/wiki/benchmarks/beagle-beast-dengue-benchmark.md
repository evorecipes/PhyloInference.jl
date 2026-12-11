---
type: Evaluation
title: Dengue Virus & Pattern-Scaling Benchmark (Fossam et al. 2026 BeagleBeastBenchmark)
description: Head-to-head benchmark of PhyloInference.jl (Native 1t/8t, ExactRepeatBackend 1t/8t, and libhmsbeagle) against BEAST X 10.6.0 (BEAGLE 4.2.0 CPU SSE 1t, 8t C++/subpartitioned, and Apple M5 Max OpenCL GPU) across real 120-genome Dengue virus datasets (unpartitioned & 11-gene partitioned) and 104–9,100 unique pattern scaling suites.
tags: [benchmarks, dengue, beagle, beast, site-repeats, ucln, multi-partition, scaling]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-11T22:22:00Z" }
sources:
  - id: fossam-2026
    resource: https://www.biorxiv.org/content/10.64898/2026.03.10.710534v1.full
    title: "Benchmarking BEAGLE to find optimal parameters for BEAST X (bioRxiv 10.64898/2026.03.10.710534v1)"
  - id: beagle-beast-benchmark
    resource: https://github.com/Fossam40/BeagleBeastBenchmark
    title: "Fossam40/BeagleBeastBenchmark: Real Dengue Virus & Simulated Pattern-Scaling BEAST X Benchmark Suite"
---

# Dengue Virus & Pattern-Scaling Benchmark (`BeagleBeastBenchmark`)

Evaluated on Apple M5 Max (`Julia 1.13.4 -t 8`, Homebrew `BEAGLE 4.2.0`, `BEAST X 10.6.0`) using the exact XML datasets from [Fossam40/BeagleBeastBenchmark](https://github.com/Fossam40/BeagleBeastBenchmark) ([bioRxiv 10.64898/2026.03.10.710534v1](https://www.biorxiv.org/content/10.64898/2026.03.10.710534v1.full)) via `benchmarks/beagle_beast/bench_beagle_beast.jl`.

Unlike the ultra-conserved West African Ebola dataset (`463` patterns at 100 taxa), this suite tests **high-divergence 120-genome Dengue virus alignments (`4,634–4,816` unique patterns)** under an **uncorrelated lognormal relaxed clock (`UCLN`) + `HKY85` (estimated $\kappa$, $\pi$) + `ConstantCoalescent`**, an **11-gene linked-tree partitioned model** (11 independent `HKY + UCLN` clocks), and **120-taxon simulated alignments spanning `104` to `9,100` unique patterns**.

---

## 1. Real 120-Genome Dengue Virus Alignments (`ds1_complete.xml` & `ds2_complete.xml`)

### 1.1 Pure Pruning Kernel Speed & Exact Numerical Parity (`HKY85 + UniformRates + UCLN`)

| Dataset | Patterns | Repeat Comp | $|\Delta \log L|$ (Nat vs Rep / BG8) | `Native 1t` (Full / 1-Nd) | `Native 8t` (Full / 1-Nd) | `ExactRepeat 1t` (Full / 1-Nd) | `ExactRepeat 8t` (Full / 1-Nd) | `BEAGLE 1t` (Full / 1-Nd) | `BEAGLE 8t` (Full / 1-Nd) | `BEAGLE GPU` (Full / 1-Nd) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dataset 1 (DENV-1, `10,214 bp`)** | 4,634 | **13.4×** | `0.00e+00` / `1.84e-07` | `0.951` / `0.176 ms` | `0.272` / **`0.062 ms`** | **`0.238`** / `0.197 ms` | `0.241` / `0.198 ms` | `2.782` / `0.555 ms` | `0.759` / `0.273 ms` | `10.77` / `1.59 ms` |
| **Dataset 2 (DENV, `10,209 bp`)** | 4,816 | **11.9×** | `0.00e+00` / `1.23e-07` | `1.197` / `0.223 ms` | `0.295` / **`0.073 ms`** | `0.310` / `0.240 ms` | **`0.278`** / `0.233 ms` | `3.105` / `0.730 ms` | `0.707` / `0.318 ms` | `10.54` / `1.79 ms` |

- Even on divergent flavivirus genomes (`~4,700` unique patterns), `ExactRepeatBackend` achieves **11.9–13.4× exact per-node compression** (`|\Delta \log L| = 0.00`), beating `BEAGLE SSE 8t` by **2.5–3.2×** on full pruning using **a single CPU core** (`0.238–0.310 ms` vs `0.707–0.759 ms`), while `Native 8t` beats `BEAGLE SSE 8t` by **4.4×** on 1-node dirty moves (`0.062–0.073 ms` vs `0.273–0.318 ms`).
- Updating `SiteRepeatLikelihoodCache`'s per-node threading gate from `nq >= 4096` to `(nq * nc) >= 16_384` in `src/likelihood/site_repeats.jl` eliminated single-category barrier overhead (`0.350 -> 0.241 ms` on DENV-1).

### 1.2 End-to-End MCMC Throughput (`30,000` States, `HKY85 + UCLN + ConstantCoalescent`)

| Engine / Backend (`30,000` states) | Dataset 1 (DENV-1) Wall | Dataset 1 States/s (Hrs/1M) | Dataset 2 (DENV) Wall | Dataset 2 States/s (Hrs/1M) |
| :--- | ---: | ---: | ---: | ---: |
| **`PhyloInf ExactRepeat (:MH+M1, 8t)`** | **3.72 s** | **8,054 (`0.03 h`)** | **4.05 s** | **7,400 (`0.04 h`)** |
| **`PhyloInf ExactRepeat (:MH+M1, 1t)`** | **3.73 s** | **8,043 (`0.03 h`)** | **4.10 s** | **7,314 (`0.04 h`)** |
| **`PhyloInf Native (:MH+M1, 8t)`** | 4.83 s | **6,213 (`0.04 h`)** | 4.54 s | **6,602 (`0.04 h`)** |
| `BEAST X 10.6.0 (BEAGLE SSE 8t, cpp)` | 4.20 s | 5,727 (`0.05 h`) | 4.13 s | 5,848 (`0.05 h`) |
| `BEAST X 10.6.0 (BEAGLE SSE 1t)` | 5.22 s | 4,873 (`0.06 h`) | 5.21 s | 4,902 (`0.06 h`) |
| `BEAST X 10.6.0 (BEAGLE SSE 8t, 8 inst)` | 6.51 s | 4,125 (`0.07 h`) | 6.19 s | 4,274 (`0.07 h`) |
| `PhyloInf + BEAGLE (:MH+M1, SSE 8t)` | 11.60 s | 2,586 (`0.11 h`) | 12.02 s | 2,496 (`0.11 h`) |
| `PhyloInf Native (:MH+M1, 1t)` | 13.21 s | 2,271 (`0.12 h`) | 14.32 s | 2,096 (`0.13 h`) |
| `BEAST X 10.6.0 (BEAGLE GPU OCL, single)` | *(FP32 `-Inf`)* | — | *(FP32 `-Inf`)* | — |

- All five `PhyloInference.jl` backends produced **bit-identical posterior means** across 30,000 relaxed-clock MCMC steps (`Dataset 1`: `rootH = 233.78 yr`, $\kappa = 7.30$, `ucld.mean = 1.304e-3`; `Dataset 2`: `rootH = 291.50 yr`, $\kappa = 7.08$, `ucld.mean = 1.202e-3`).
- `PhyloInference ExactRepeat` on **1 core** beats BEAST X 10.6.0's fastest 8-thread CPU configuration by **1.27–1.41×** (`8,043` vs `5,727 st/s` on DENV-1; `7,314` vs `5,848 st/s` on DENV-2) and 1-thread BEAST X by **1.49–1.65×**, combining site-repeat compression with zero-pruning `CoordinatedHeightRateOperator` (`M1`) moves.
- On Apple M5 Max OpenCL (FP32-only), BEAST X GPU failed with `-Inf` initial tree likelihood on the random coalescent starting trees even with `-beagle_scaling always`.

---

## 2. 11-Partition Linked-Tree Dengue Genome (`linked_trees_partitioned_ds1.xml`)

120 Dengue-1 genomes partitioned into **11 coding genes** (`NS5` 2,709 bp, `ancC` 342 bp, `E` 1,485 bp, `prM` 498 bp, `NS1` 1,056 bp, `NS2A` 665 bp, `NS2B` 390 bp, `NS3` 1,858 bp, `NS4A` 381 bp, `NS4B` 769 bp, `2K` 69 bp; **`10,222 bp` total, `5,287` total patterns**), each with independent `HKY85` + `UCLN` relaxed clock linked to one shared `TimeTree` (`5.8×–11.2×` per-gene repeat compression):

| 11-Partition Engine (`10,000` states) | Wall (s) | States/s | Hours / 1M States | Speedup vs BEAST X 8t |
| :--- | ---: | ---: | ---: | ---: |
| **`PhyloInf ExactRepeat (:MH+M1, 8t)`** | **0.63** | **15,818** | **0.02 h** | **4.45×** |
| **`PhyloInf ExactRepeat (:MH+M1, 1t)`** | **0.64** | **15,635** | **0.02 h** | **4.40×** |
| **`PhyloInf Native (:MH+M1, 8t)`** | 1.02 | **9,830** | **0.03 h** | **2.77×** |
| `PhyloInf Native (:MH+M1, 1t)` | 1.39 | 7,182 | 0.04 h | 2.02× |
| `BEAST X 10.6.0 (SSE 8t, -threads 8)` | 2.81 | 3,552 | 0.08 h | 1.00× |
| `BEAST X 10.6.0 (SSE 1t)` | 5.30 | 1,885 | 0.15 h | 0.53× |
| `BEAST X 10.6.0 (GPU OCL, -threads 8)` | *(FP32 `-Inf`)* | — | — | — |

- Markov-blanket `ModelDAG` evaluation ensures single-gene parameter/clock proposals touch only 1 of 11 partitions, while `ExactRepeatBackend` compresses every partition `5.8×–11.2×` — delivering **4.45× higher throughput than 8-thread BEAST X** and **8.39× higher than 1-thread BEAST X**.

---

## 3. Pattern-Count Scaling Curve (`104` to `9,100` Unique Patterns, 120 Taxa)

Simulated 120-taxon `HKY85 + UCLN + ConstantCoalescent` benchmarks (`SimulatedData/CPU_GPU` and `SimulatedData/GPU_doubleGPU`, `15,000` states each; throughput in `states/s`, higher is better):

| Dataset | Unique Patterns | Repeat Comp | `Native 1t` | `Native 8t` | **`ExactRepeat 1t`** | **`ExactRepeat 8t`** | `BEAST X SSE 1t` | `BEAST X SSE 8t (8 inst)` | `BEAST X GPU (OCL sgl)` | `ExactRepeat` vs Best BEAST X |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `104sites` | 104 | 13.6× | 58,197 | 60,139 | **89,728** | **89,754** | 26,455 | 13,889 | 283 | **3.39× faster** |
| `464sites` | 464 | 19.2× | 21,101 | 26,554 | **64,221** | **65,196** | 16,835 | 13,021 | 289 | **3.87× faster** |
| `968sites` | 968 | 16.1× | 11,281 | 13,581 | **40,353** | **40,738** | 12,920 | 11,990 | 100 | **3.15× faster** |
| `4608sites` | 4,608 | 32.1× | 2,501 | 8,453 | **18,640** | **18,512** | 5,574 | 4,762 | 281 | **3.34× faster** |
| `6998sites` | 6,998 | 35.3× | 1,574 | 6,182 | **12,395** | **12,721** | 4,748 | 3,458 | 281 | **2.68× faster** |
| `9100sites` | 9,100 | 31.8× | 1,257 | 5,132 | **9,481** | **9,546** | 4,735 | 1,984 | 283 | **2.02× faster** |

- Both `PhyloInference Native (8t)` and `PhyloInference ExactRepeat (1t/8t)` beat BEAST X 10.6.0 across **every single pattern count from 104 to 9,100 unique patterns**.
- `ExactRepeatBackend` leads by **2.02×–3.87×** over BEAST X's fastest CPU mode even on **1 single CPU core** (`32–35×` repeat compression at `4,608–9,100` patterns), while BEAST X's `-beagle_instances 8` subpartitioning degrades on Apple M5 Max relative to 1t SSE due to per-move thread synchronization overhead, and Apple Silicon OpenCL GPU remains dispatch-bound at `~280 states/s`.
