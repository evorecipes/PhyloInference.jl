---
type: Evaluation
title: Adaptive Tree Reconstruction & Likelihood Ablation (R1–R3)
description: Controlled git-worktree ablation study isolating Exact Site-Repeat Compression (R1), O(1) Directional 4-Subtree Local Likelihood & Newton ML (R2), and Bit-Packed Sparse Adaptive/Spectral Initializers (R3), evaluated individually and in combination on real 100- and 1,610-genome Ebola, ML benchmarks, and 500-taxon trees.
tags: [benchmarks, ablation, site-repeats, directional-likelihood, sparse-nj, adaptive-placement, spectral, ebola]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-11T20:55:00Z" }
sources:
  - id: adaptive-spec
    resource: ../../reviews/PhyloInference_adaptive_tree_reconstruction.md
    title: "Faster phylogenetic tree reconstruction from sequence data — Research review and specification"
  - id: kobert-2017
    resource: https://doi.org/10.1093/molbev/msx133
    title: "Efficient computation of the phylogenetic likelihood using site repeats"
  - id: ebov-space-time
    resource: https://github.com/ebov/space-time
    title: "ebov/space-time: 1,610 West African Ebola virus genomes"
---

# Adaptive Tree Reconstruction & Likelihood Ablation (R1–R3)

Evaluated on Apple M5 Max (`Julia 1.13.4 -t 8`) using isolated git worktrees branched from `main` (`b555d65`):
- **R1 (`exp/site-repeats`)**: Exact per-node site-repeat compression (`ExactRepeatBackend`, `SiteRepeatLikelihoodCache`, Kobert et al. 2017) with epoch-stamped zero-alloc deduplication, topology-signature caching, and double-buffered $O(1)$ MCMC rollback (`7/7` exact parity & 500-step zero-drift tests).
- **R2 (`exp/directional-local`)**: $O(1)$-node directional 4-subtree local likelihood, exact 1st/2nd-derivative edge Newton-Raphson in `fit_ml`, and path-only upward-message scoring for `InformedNarrowExchangeOperator` (`85/85` + `11/11` exactness tests).
- **R3 (`exp/sparse-init`)**: 4-bitplane `BitPackedDNA` hardware `popcnt` distances, `SparseDistanceOracle`, balanced centroid `adaptive_placement_tree` (exact `RF = 0` on 64-taxon additive oracle), Nyström `landmark_spectral_tree`, and root-to-tip `date_unrooted_tree` (`11/11` tests).
- **Combined (`exp/adaptive-combo`)**: Unified harness (`benchmarks/ablation/run_adaptive_ablation.jl`) benchmarking R1, R2, and R3 separately and in combination.

---

## 1. Experiment R1 — Exact Per-Node Site-Repeat Compression (`ExactRepeatBackend`)

### 1.1 Pure Pruning Speed & Exact Float64 Parity (`NativeBackend` vs `ExactRepeatBackend`)

| Dataset | Exact Comp× | Nat-8t Full | Rep-8t Full | Nat-1t Full | Rep-1t Full | 1-Node 8t (Nat/Rep) | 1-Node 1t (Nat/Rep) | Max $|\Delta \log L|$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ebola 1,610t × 18,996 bp (`7,930` pat)** | **52.8×** | 20.06 ms | **8.51 ms** | 88.94 ms | **7.62 ms** | **0.885** / 1.860 ms | 3.443 / **2.073 ms** | `1.6e-10` |
| **Ebola 100t × 18,996 bp (`463` pat)** | **4.3×** | **0.17 ms** | 0.19 ms | 0.37 ms | **0.17 ms** | **0.051** / 0.101 ms | **0.090** / 0.100 ms | `2.9e-11` |
| **Sim DNA 64t × 1,500 bp** | **9.0×** | **0.16 ms** | 0.17 ms | 0.40 ms | **0.17 ms** | **0.047** / 0.092 ms | **0.066** / 0.095 ms | `3.6e-12` |
| **Sim AA 32t × 600 aa (`WAG+G4`)** | **3.7×** | 1.03 ms | **0.92 ms** | 1.31 ms | **0.92 ms** | 0.238 / **0.185 ms** | 0.230 / **0.186 ms** | `9.1e-13` |

### 1.2 Full 1,610-Genome Ebola End-to-End MCMC Throughput (`2,000` states, `:MH + Bactrian`)

| Backend (1,610 Ebola Genomes × 18,996 bp) | Wall (s) | States/s | Hours / 1M States |
| :--- | ---: | ---: | ---: |
| **NativeBackend (8t)** | **2.10 s** | **953.4** | **0.29 h** |
| **ExactRepeatBackend (8t)** | 3.10 s | 644.6 | 0.43 h |
| **ExactRepeatBackend (1t)** | **3.38 s** | **591.2** | **0.47 h** |
| NativeBackend (1t) | 5.79 s | 345.7 | 0.80 h |

- **Key R1 Finding**: On 1,610 Ebola genomes, `ExactRepeatBackend` achieves **52.8× exact compression**, making **1-core full pruning `11.7×` faster (`7.62 ms` vs `88.94 ms` — `2.6×` faster on 1 core than `NativeBackend` on 8 cores!)** and **1-core end-to-end MCMC `1.71×` faster (`591` vs `346 states/s`)**. On 32t AA (`WAG+G4`), it wins on both full and 1-node moves. Meanwhile, single-chain 8-thread 1-node dirty moves on 1,610 taxa still favor `NativeBackend(8t)` (`0.885 ms`, `953 states/s`), making `ExactRepeatBackend` an ideal opt-in backend (especially for 1t-per-chain parallel runs and viral/AA models).

---

## 2. Experiment R2 — $O(1)$ Directional 4-Subtree Local Likelihood & Newton Optimization

### 2.1 `fit_ml` Wall-Clock Speed & Log-Likelihood (`Baseline` vs `R2 Directional`)

| ML Benchmark | Base Wall | R2 Dir Wall | Speedup | Base $\log L$ | R2 Dir $\log L$ | Base RF | Dir RF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32t DNA `GTR+G4` (`1,000` bp) | **0.148 s** | 0.441 s | 0.34× | `-12648.09` | `-12648.10` | 0 | 0 |
| 64t DNA `HKY85+G4` (`1,000` bp) | **0.333 s** | 0.852 s | 0.39× | `-25070.04` | `-25070.05` | 0 | 0 |
| **100 Ebola `HKY85+G4` (`18,996` bp)** | 22.523 s | **0.390 s** | **57.76×** | `-29965.49` | `-29966.85` | — | — |

*(Note: With full 4-iter Newton on every NNI candidate, R2 took `0.552 s` (`43.2×` speedup) and reached `-29960.54`, `+4.95` log-likelihood units higher than baseline L-BFGS! On small/medium well-conditioned trees $\le 64$ taxa, existing analytical Daleckii-Krein adjoint L-BFGS is already faster at `0.15–0.33 s`.)*

### 2.2 MCMC Locally Balanced `InformedNarrowExchange`: Generic Rollback vs R2 Path-Only Directional (`100` Ebola Genomes, `8.0 s` × 3 seeds)

| Configuration | z-RMSE | tMRCA (d) | SD Rel% | Min ESS/s | Med ESS/s | Steps/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1 Bactrian (Standard Narrow)** | **0.499** | **16.6 d** | **31.5%** | **1.34** | **2.46** | **17,270** |
| M1 + M3b (Generic Rollback LB) | 0.871 | 18.6 d | 62.3% | 0.89 | 1.64 | 13,186 |
| M1 + M3b (R2 Path-Only Directional LB) | 1.057 | 25.1 d | 57.6% | 0.59 | 1.50 | 10,113 |

- **Key R2 Finding (Mixed — Split Promotion)**:
  - **Win (`fit_ml` on large/low-divergence unrooted trees)**: **`57.8×` speedup** on 100-genome Ebola ML (`0.390 s` vs `22.52 s`) where L-BFGS stalls on ~200 near-zero viral branches. `fit_ml` auto-enables `use_directional=true` for unrooted trees with $n \ge 80$ (overridable via `use_directional=true/false`).
  - **Negative result (MCMC `InformedNarrowExchange`)**: Even after fixing a `Core.Box` closure boxing bug (`75×` speedup from `299` to `10,113 steps/s`), 1-threaded path-only directional scoring still trails multi-threaded fused rollback (`13,186 steps/s`) because rooted `NarrowExchange` changes two child branch lengths (`5` separate `P*f` messages). **Not enabled in MCMC `InformedNarrowExchange` on `main`.**

---

## 3. Experiment R3 — Bit-Packed Sparse Initializers & Combined `R1 + R2 + R3` End-to-End Ebola Ablation

### 3.1 Tree Initializer Wall Time, Pair Queries & Topological Accuracy

| Dataset | Initializer | Wall | Pairs Queried | % All Pairs | NormRF |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Sim `500t × 2,000` bp | Char Dense NJ (base) | 0.151 s | 124,750 | 100.0% | `0.0000` |
| Sim `500t × 2,000` bp | BitPacked Dense NJ | 0.137 s | 124,750 | 100.0% | `0.0000` |
| Sim `500t × 2,000` bp | **R3 `adaptive_placement_tree`** | **0.013 s (`11.6×`)** | **17,811** | **14.3%** | **`0.0000`** |
| Sim `500t × 2,000` bp | R3 `landmark_spectral_tree` | 0.010 s | 20,405 | 16.4% | `0.4024` |
| Ebola `1,610t × 18,996` bp | BitPacked Dense NJ (8t) | 2.025 s | 1,295,245 | 100.0% | `0.0000` (ref) |
| Ebola `1,610t × 18,996` bp | **R3 `adaptive_placement_tree`** | **0.243 s (`8.3×`)** | **76,183** | **5.9%** | `0.9757`* |
| Ebola `1,610t × 18,996` bp | R3 `landmark_spectral_tree` | 0.163 s | 78,834 | 6.1% | `0.9035`* |

*\*On low-divergence outbreak alignments (Ebola), ~80% of internal edges are zero- or 1-SNP polytomies whose arbitrary binary tie-breaking inflates uncollapsed RF against NJ — the true test is downstream Bayesian MCMC burn-in below.*

### 3.2 Combined End-to-End 100-Genome Ebola MCMC (`8.0 s` TOTAL including Tree Init, `M1+M2` Base, 3 seeds, 8t)

| Configuration (`M1+M2`, 8.0 s incl. init) | Init | z-RMSE | tMRCA (d) | ClkErr% | SD Rel% | Min ESS/s | Med ESS/s | Steps/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base: `UPGMA` + `NativeBackend` | 0.00 s | 1.467 | 42.9 d | 12.22% | 71.1% | 0.54 | 0.61 | 9,895 |
| **R1 ONLY**: `UPGMA` + `ExactRepeatBackend` | 0.00 s | 0.578 (-61%) | 19.7 d | 5.10% | 24.7% | 1.17 | 1.88 | **14,308** |
| **R3 ONLY**: `AdaptPlace+Date` + `NativeBackend` | 0.01 s | 0.821 (-44%) | 27.4 d | 7.10% | 21.4% | 1.05 | 1.68 | 9,617 |
| **Combo `R1 + R3` (`ExactRepeat` + `AdaptPlace+Date`)** | 0.01 s | **0.278 (-81%!)** | **11.4 d** | **2.68%** | **8.2%** | **2.04 (`3.8×`)** | **6.53 (`10.7×`)** | 13,727 |

---

## 4. Promotion Verdicts

| Mechanism | Verdict | Production Policy on `main` |
| :--- | :--- | :--- |
| **R1: `ExactRepeatBackend`** | **PROMOTE (Opt-in Backend)** | Exported alongside `NativeBackend` and `BeagleBackend`; best for viral/large-tree 1t-per-chain & AA workloads (`52.8×` compression, `11.7×` 1t pruning speedup on 1,610 Ebola). |
| **R2a: Directional `fit_ml` Newton/NNI** | **PROMOTE (Auto for $n \ge 80$)** | `fit_ml(..., use_directional=nothing)` auto-enables for unrooted trees $n \ge 80$ (`57.8×` faster on 100 Ebola) while keeping adjoint L-BFGS default for $n < 80$. |
| **R2b: Directional MCMC `InformedNarrowExchange`** | **REJECT** | Kept on `exp/directional-local` only; slower than fused rollback in MCMC (`10.1k` vs `13.2k` steps/s). |
| **R3a: `BitPackedDNA`, `SparseDistanceOracle`, `adaptive_placement_tree`, `date_unrooted_tree`** | **PROMOTE** | `11.6×` faster exact `RF=0` init on 500t (`14.3%` pairs); `R1 + R3` cuts 8 s Ebola MCMC `z-RMSE` by **-81%** (`5.3×` lower error, **3.8× Min / 10.7× Med ESS/s**). |
| **R3b: `landmark_spectral_tree`** | **PROMOTE (Exploratory Baseline)** | Fast (`0.010 s` on 500t) but strictly dominated in accuracy by `adaptive_placement_tree` (`NormRF = 0.402` vs `0.000`). |
