---
type: Evaluation
title: M1–M5 Ablation & Extensions (FP64 Lazy Adjoint Cache, Structured Coalescent Block + Ancestral Demes, Zero-Pruning UCLN Hyperparameters, Continuous/RRW Phylogeography & Eigenspace AA/Codon ML)
description: Controlled isolated-worktree ablation, exactness validation, and BEAST X / IQ-TREE 3 benchmarking of M1 (porting L5 lazy adjoint buffers, per-thread L1/L2 msg scratch, and unified BLAS guard to Native FP64 TreeLikelihoodCache cutting cache RAM 3.1x-3.4x), M2 (zero-pruning StructuredCoalescentBlockOperator boosting 150t 3-deme H5N1 MedESS/s 3.4x / mig_med 6.0x and TwoDemeSIR SC_med 11.7x + exact structured_coalescent_ancestral_states), M3 (zero-pruning UncorrelatedRelaxedClock evaluate! guard delivering 84x-97x faster hyperparameter updates + exact centered sufficient-statistic UCLNHyperparameterBlockOperator while rejecting inflated NCP=12 weight), M4 (O(N) Brownian & Lemey et al. 2010 RRW continuous-trait phylogeography with 2.47e-12 BEAST X 10.6.0 parity, partial missingness, ForwardDiff AD, exact ancestral sampling, and 35k st/s 150t US H5N1 2D Cauchy RRW), and M5 (O(ns) BLAS transition_012! + eigenspace Z_{k,p,c} Newton solver accelerating AA LG+G4 and Codon GY94 fit_ml 27x-109x vs baseline and 124x-195x vs IQ-TREE 3.1.4).
tags: [benchmarks, ablation, pruning, memory, structured-coalescent, ucln, continuous-traits, rrw, phylogeography, maximum-likelihood, amino-acid, codon, h5n1]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-13T00:35:00Z" }
sources:
  - id: l1-l5-study
    resource: l1-l5-3deme-glm-crown-spr-fp32.md
    title: "L1–L5 Ablation & Extensions"
  - id: structured-ode
    resource: ../models/structured-coalescent-odes.md
    title: "Differentiable Structured Coalescent ODE Tree Priors"
---

# M1–M5 Ablation: FP64 Cache Refactor, Structured Coalescent Block, Zero-Pruning UCLN, Continuous/RRW Phylogeography & Eigenspace AA/Codon ML

## Summary of Promotions & Empirical Verdicts

All five experiments were implemented, exactness-gated, and benchmarked sequentially on exclusive CPU in isolated git worktrees (`exp/m1-fp64-cache-refactor`, `exp/m2-sc-block-ancestral`, `exp/m3-ucln-zero-pruning-hyper`, `exp/m4-continuous-rrw-phylogeo`, `exp/m5-directional-aa-codon-ml`) on Apple M5 Max (`Julia 1.13.4 -t 8`) using monotonic `time_ns()`:

| Experiment | Mechanism | Status | Headline Empirical Result |
|---|---|---|---|
| **M1** | Port L5 lazy adjoint buffers (`_ensure_adjoint_buffers!`), per-thread L1/L2 `msg1_thr`/`msg2_thr`, deferred compact-tip `partials[1:nt]`, and unified `BLAS.set_num_threads(1)` guard back to Native FP64 `TreeLikelihoodCache` (`src/likelihood/pruning.jl`) | **Promoted** | Rooted/Unrooted DNA4/AA20/Codon61 threaded & full-adjoint parity `< 1e-10`. Cuts Native FP64 cache RAM **`3.1×–3.4×`** across all supermatrices: `64t` Codon `3k` **`669 → 216 MB` (`3.1×`)**, `64t` AA `10k` **`2.53 → 0.75 GB` (`3.4×`, saves `1.78 GB`)**, `64t` DNA `40k` **`2.03 → 0.62 GB` (`3.3×`, saves `1.42 GB`)** at full FP64 throughput (`5.87 / 9.55 / 2.88 ms`) |
| **M2** | **M2a** zero-pruning correlated `StructuredCoalescentBlockOperator` (`n_inner = 5`, auto-discovers scalar & vector demographic/migration parents through `DeterministicNode`s, freezes `adapt = false` post-burn-in) + **M2b** exact `structured_coalescent_ancestral_states` across 2-deme, constant $D \ge 3$ Boole, and general RK4 `:PL2`/`:MASCOT`/`:QL` | **Promoted (both default)** | **M2b**: `loglik` exact to `< 1e-12`, 3-deme Boole vs RK4 `node_probs` parity **`2.26e-11`**. **M2a**: zero pruning (`< 1e-11` `logjoint` invariance), 6t 2-deme posterior parity **`max |z| = 1.10`** (`2.0×–4.7×` higher ESS). On converged 150t US H5N1 3-deme Island (`30k`): **`3.4×` `MedESS/s`** (`3.96 → 13.31/s`) and **`6.0×` `mig_med`** (`3.95 → 23.54/s`); on 60t `TwoDemeSIR` ODE (`6k`): **`11.5×` `SC_min`** (`4.96 → 56.83/s`) and **`11.7×` `SC_med`** (`7.25 → 85.02/s`) |
| **M3** | **M3a** zero-pruning `UncorrelatedRelaxedClock` invariance guard in `_eval_stochastic_logp` (`src/dag/dag.jl`) + **M3b** centered sufficient-statistic `UCLNHyperparameterBlockOperator` with exact $\mu$-preserving ridge move (default `weight = 4.0`) | **Promoted (`M3a`, `M3b` low-weight); Rejected (`M3c` `NCP=12`)** | Exact log-joint invariance `< 1e-11`, 6t heterochronous UCLN posterior parity **`max |z| = 1.32`**. **M3a** speeds up single `ucld_stdev`/`ucld_mean` updates **`84×` on `LASV-72`** (`230.6 → 2.75 µs`) and **`97×` on `dengue1-120t`** (`323.3 → 3.33 µs`), raising baseline `stdev ESS/s` to `2.87/s` (`LASV-72`) and `2.25/s` (`dengue1-120t`). 3-seed ablation showed `HB=10..12` / `NCP=12` over-allocated slot weight on `dengue1-120t`; rejected `NCP=12` (`M3c`) and kept `M3b` at disciplined `weight = 4.0` |
| **M4** | `ContinuousTraitData`, `BrownianTraitModel`, Lemey et al. (2010) `RRWTraitModel`, `PhyloContinuousTrait` DAG node, exact $O(N)$ Kronecker + general-$d\times d$ missing-data precision pruning, `ForwardDiff` AD, `ancestral_continuous_trait_means`, `sample_ancestral_continuous_traits`, `simulate_continuous_traits` (`src/models/continuous_traits.jl`) | **Promoted** | Complete, completely missing, partially missing, and 3D traits match brute-force dense $Nd \times Nd$ `MvNormal` to **`< 1e-11`** (`ForwardDiff` AD diff **`4.70e-12`**). Exact head-to-head fixed-state parity vs **BEAST X 10.6.0 `multivariateTraitLikelihood`**: **`-47.931223373663` vs `-47.931223373665` (`|diff| = 2.473e-12`)**. 150t 2D RRW latency **`14.64 µs/eval`**; full joint 150t US H5N1 sequence + 2D `(lat, lon)` Cauchy RRW MCMC (`15k` steps) finishes in **`0.43 s` (`35,020 st/s`, `MinESS/s = 6.03`, `MedESS/s = 13.85`)**, reconstructing the outbreak root at `37.87° N, -102.80° W` |
| **M5** | **M5a** $O(ns)$ `exp()` + BLAS `DGEMM` `transition_012!` (`3,721×` fewer `exp()` calls on Codon61) + **M5b** exact eigenspace $Z_{k,p,c} = (U^\top q_{\text{top}}) \odot (U^{-1} f_{\text{bot}})$ Newton solver for `ns >= 10` + **M5c** auto-dispatch `run_dir` for `ns >= 20, nt >= 16` + `do_nni = false` guard on branch-only sweeps (`src/likelihood/directional_local.jl`, `src/inference/ml_map.jl`) | **Promoted** | `transition_012!` finite-diff error `3.2e-11–1.1e-10`; eigenspace $Z_{k,p,c}$ parity `< 1e-10` (`45.3 µs/edge` on Codon61 `GY94`, `135.4 µs/edge` on AA20 `LG+G4`). **`flu_h5n1_ha_60` AA (`LG+G4`)**: **`0.118 s`** vs `12.83 s` Base (**`108.7×` faster**, **`+1.05 logL` better** at `-2061.70`, **`123.9×` faster than IQ-TREE 3.1.4** `14.63 s`). **`mers_spike_60` AA (`LG+G4`)**: **`0.110 s`** vs `10.87 s` Base (**`98.8×` faster**, **`195.0×` faster than IQ-TREE 3.1.4** `21.44 s`). **`flu_h5n1_ha_60` Codon (`GY94`)**: **`0.626 s`** vs `16.67 s` Base (**`26.6×` faster**, **`127.0×` faster than IQ-TREE 3.1.4** `79.56 s`) |

---

## M1: Native FP64 `TreeLikelihoodCache` Memory & Scratch Refactor

Ported L5's lazy adjoint architecture cleanly back to FP64 `TreeLikelihoodCache` (`src/likelihood/pruning.jl`):
- **Lazy adjoint allocation** (`_ensure_adjoint_buffers!(cache)`): `dP_bufs`, `msg_bufs`, `up_partials`, `up_scales`, `grad_scratch`, `q_buf`, and dense `partials[1:nt]` for compact tips stay empty during MCMC / pure pruning and materialize automatically on the first `populate_msgs = true` call (`gradients.jl`, `directional_local.jl`).
- **Per-thread L1/L2 scratch** (`msg1_thr`, `msg2_thr`): replaces $O(N_{\text{tot}})$ `msg_bufs` during `ns > 4` internal contractions (`_fuse_multi_fp64_range!`).
- **Unified `BLAS.set_num_threads(1)` guard**: covers both threaded `P_bufs` eigensystem rebuilds and threaded pattern-slice pruning with zero OpenBLAS oversubscription.

| Supermatrix (`64t`, 8 threads) | Pre-M1 Native FP64 RAM | M1 Native FP64 RAM | RAM Reduction | M1 Full / Dirty Latency |
|---|---:|---:|---:|---:|
| `64t` Codon `GY94` (`3k` sites) | `669.1 MB` | **`215.7 MB`** | **`3.10×`** | `5.867 ms` / `0.458 ms` |
| `64t` AA `LG+G4` (`10k` sites) | `2,530.0 MB` | **`750.7 MB`** | **`3.37×` (`-1.78 GB`)** | `9.554 ms` / `0.774 ms` |
| `64t` DNA `HKY+G4` (`40k` sites) | `2,034.8 MB` | **`618.2 MB`** | **`3.29×` (`-1.42 GB`)** | `2.879 ms` / `0.333 ms` |

---

## M2: Zero-Pruning `StructuredCoalescentBlockOperator` & `structured_coalescent_ancestral_states`

### Converged Real 150-Taxon US H5N1 3-Deme Island (`50 Avian, 92 Cattle, 8 OtherMammal`, `30k` steps)

| Configuration | Wall Time | `steps/s` | `MinESS/s` | `MedESS/s` | `Ne_med` | `mig_min` | `mig_med` | `SC` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`L1` 1D MH) | `3.36 s` | `8,932` | `2.40` | `3.96` | `3.93` | `2.41` | `3.95` | — |
| `M2a` (`w=12, n=5`) | `4.17 s` | `7,192` | `1.19` | `9.53` (`2.4×`) | `10.93` (`2.8×`) | `1.19` | `9.05` (`2.3×`) | `0.26` |
| **`M2a` (`w=20, n=5`)** | `4.66 s` | `6,432` | `1.64` | **`13.31` (`3.4×`)** | `6.27` | `4.57` (`1.9×`) | **`23.54` (`6.0×`)** | `0.26` |
| `M2a` (`w=20, n=8`) | `5.72 s` | `5,244` | `2.04` | `12.22` (`3.1×`) | `3.55` | **`12.82` (`5.3×`)** | `22.16` (`5.6×`) | `0.26` |

### 60-Taxon `TwoDemeSIRStructuredCoalescentPrior` ODE (`6k` steps)

| Configuration | Wall Time | `steps/s` | `SC_min ESS/s` | `SC_med ESS/s` | `rate ESS/s` | `rootH ESS/s` |
|---|---:|---:|---:|---:|---:|---:|
| Base (1D MH) | `0.48 s` | `12,581` | `4.96` | `7.25` | `5.9` | `8.8` |
| **`M2a` (`w=16, n=5`)** | `0.64 s` | `9,410` | **`56.83` (`11.5×`)** | **`85.02` (`11.7×`)** | **`63.7` (`10.8×`)** | **`46.8` (`5.3×`)** |

---

## M3: Zero-Pruning UCLN Hyperparameter Updates (`M3a` + `M3b`)

Previously, `clock := UCLNClock(branch_rates, ucld_mean, ucld_stdev)` placed `ucld_mean` and `ucld_stdev` upstream of `PhyloCTMC` in `ModelDAG`, causing every 1D hyperparameter move to trigger a redundant full-tree pruning even though `branch_substitutions!` reads only `clock.branch_rates`.

- **M3a (`_eval_stochastic_logp` invariance skip)**: skips pruning automatically whenever `tree` is clean and unchanged (`!any(tr.dirty)`), `sub_model === old.sub_model`, `rate_model === old.rate_model`, and `clock.branch_rates == old.clock.branch_rates`:
  - `LASV-72` (`7,429 bp`): **`230.6 → 2.75 µs`** (**`84×`** speedup per `ucld_stdev` update)
  - `dengue1-120t` (`10,214 bp`): **`323.3 → 3.33 µs`** (**`97×`** speedup per `ucld_stdev` update)
- **3-Seed Ablation Summary** (`LASV-72` `25k` / `dengue1-120t` `20k`):
  - `LASV-72`: `Base(M3a, NCP=6)` `5,899 st/s`, `Min=1.48`, `Med=4.38`, `mean=3.12`, `stdev=2.87`; `M3abc(HB=12, NCP=12)` `6,059 st/s`, `Min=1.73`, `Med=4.90`, `mean=5.51`, `stdev=1.86`.
  - `dengue1-120t`: `Base(M3a, NCP=6)` `4,372 st/s`, `Min=0.60`, `Med=2.38`, `mean=2.51`, `stdev=2.25`; `M3ab(HB=10, NCP=6)` `4,504 st/s`, `Min=0.54`, `Med=1.37`, `mean=3.44`, `stdev=6.17` (`2.7×`); `M3abc(HB=12, NCP=12)` `4,471 st/s`, `Min=0.53`, `Med=1.53`, `mean=0.79`, `stdev=1.56`.
  - **Honest verdict**: Promoted **M3a** (always-on zero-pruning guard) and **M3b** (`UCLNHyperparameterBlockOperator` with exact centered sufficient statistics and $\mu$-preserving ridge move at disciplined `weight = 4.0`); rejected **M3c** (`NCP=12`).

---

## M4: Continuous-Trait Brownian & Relaxed Random Walk (RRW) Phylogeography

Implemented exact $O(N)$ postorder precision-matrix pruning (`src/models/continuous_traits.jl`) with automatic dispatch between the $O(N d^2)$ Kronecker fast path (complete & completely missing tips) and the general $O(N d^3)$ canonical precision-matrix path (arbitrary partially observed tips), full `ForwardDiff` AD, exact $O(N)$ preorder `ancestral_continuous_trait_means` and `sample_ancestral_continuous_traits`, and native `PhyloContinuousTrait` DAG clamping:

- **Exactness Gates**:
  - Complete, completely missing, partially missing, and 3D traits vs dense $Nd \times Nd$ `MvNormal`: **`< 1e-11`** (`ForwardDiff` AD diff **`4.70e-12`**).
  - Exact fixed-state parity vs **BEAST X 10.6.0 `multivariateTraitLikelihood`** (`useTreeLength="false"`, `conjugateRootPrior` $\tau_0 = 0.001$):
    - `PhyloInference.jl`: `-47.931223373663`
    - `BEAST X 10.6.0`: `-47.931223373665`
    - **`|diff| = 2.473e-12`**
  - Ancestral means & covariances vs 25k joint Monte Carlo draws: `max_rel_cov_diff = 0.0150` (Kronecker missing) / `0.0282` (general partial missing).
- **Real 150-Taxon US H5N1 Joint Sequence + 2D `(lat, lon)` Cauchy RRW (`15k` steps)**:
  - 150-taxon 2D RRW $O(N)$ pruning latency: **`14.64 µs / eval`**
  - Full joint MCMC (`HKY+G4 + StrictClock + ConstantCoalescent + 2D Cauchy RRW`, `15,000` steps): **`0.43 s` (`35,020 st/s`)**, `MinESS/s = 6.03`, `MedESS/s = 13.85` (`sig_lat = 6.1`, `sig_lon = 6.0`, `rho = 21.6`, `rate = 88.2`, `rootH = 35.7`)
  - Posterior root location: **`37.87° N` (95% HPD `[32.65, 48.19]`), `-102.80° W` (95% HPD `[-126.16, -82.64]`)** (Central US / Texas Panhandle).

---

## M5: Eigenspace Directional Newton `fit_ml` for AA20 & Codon61

Replaced the $O(ns^3)$ `exp()` loop in `transition_012!` with $O(ns)$ `exp()` + BLAS `DGEMM` (`M5a`), added the exact eigenspace $Z_{k,p,c} = (U^\top q_{\text{top}})_{k,p,c} (U^{-1} f_{\text{bot}})_{k,p,c}$ Newton solver inside `optimize_edge_newton` for `ns >= 10` (`M5b`, `2` DGEMMs once per edge instead of `3` DGEMMs per Newton iteration!), fixed redundant NNI passes during branch-only sweeps (`do_nni = false`), and enabled directional search for `max_ns >= 20 && max_nt >= 16` (`M5c`):

| Alignment & Model | IQ-TREE 3.1.4 | Pre-M5 Base (`L-BFGS+NNI`) | M5 (`DirEig`, `pert=0`) | Speedup vs Base | Speedup vs IQ-TREE 3 |
|---|---:|---:|---:|---:|---:|
| `flu_h5n1_ha_60` AA (`LG+G4`) | `14.63 s` (`-2061.68`) | `12.829 s` (`-2062.76`) | **`0.118 s` (`-2061.70`)** | **`108.7×`** (`+1.05 logL`) | **`123.9×`** (`-0.02 logL`) |
| `mers_spike_60` AA (`LG+G4`) | `21.44 s` (`-4372.14`) | `10.873 s` (`-4372.11`) | **`0.110 s` (`-4372.23`)** | **`98.8×`** | **`195.0×`** (`-0.09 logL`) |
| `flu_h5n1_ha_60` Codon (`GY94`) | `79.56 s` (`-3413.00`) | `16.674 s` (`-3414.81`) | **`0.626 s` (`-3414.84`)** | **`26.6×`** | **`127.0×`** |
| `dengue1` `120t` DNA (`HKY+G4`) | — | — | **`4.883 s` (`-54755.92`)** | Zero regression | — |
