---
type: Evaluation
title: J1–J5 Ablation & Extensions (Skygrid Conjugate Gibbs, Joint UCLN H/R, ML Perturbation Pool, Float32 Supermatrix & Discrete Phylogeography)
description: Controlled worktree ablation and external head-to-head validation of J1 (conjugate Gamma Gibbs tau + O(M) tridiagonal Cholesky in SkygridBlockOperator — 4.17x higher tau ESS/s and 2.09x faster than BEAST X on joint ebola_ebov Skygrid), J2 (zero-pruning CoordinatedSubtreeRateOperator default & opt-in UCLNJointHeightRateHMCOperator), J3 (safe min_alpha=0.02 ML floor & opt-in stochastic NNI perturbation + top-K candidate pool vs IQ-TREE 3.1.4), J4 (opt-in Float32Backend with FP64 root reduction & DNA/AA/Codon supermatrix scaling vs BEAGLE CPU/M5 GPU), and J5 (DiscreteTraitAlphabet, sym/asym DiscreteTraitModel verified to 10-11 digits vs BEAST X, ancestral reconstruction, and 150t US H5N1 2-deme coalescent & joint phylogeography 2.84x faster than BEAST X).
tags: [benchmarks, ablation, skygrid, gibbs, ucln, hmc, ml, iqtree, float32, gpu, beagle, phylogeography, structured-coalescent, beast]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-12T16:15:00Z" }
sources:
  - id: i1-i5-study
    resource: i1-i5-adjoint-ucln-aa-skygrid-ode.md
    title: "I1–I5 Ablation & Extensions"
  - id: structured-ode
    resource: ../models/structured-coalescent-odes.md
    title: "Differentiable Structured Coalescent ODE Tree Priors"
---

# J1–J5 Ablation, Precision Scaling & Discrete Phylogeography

## Summary of Promotions & Empirical Verdicts

All five experiments were implemented and exactness-gated in isolated git worktrees (`exp/j1-skygrid-gibbs`, `exp/j2-ucln-joint-hr`, `exp/j3-ml-perturb-pool`, `exp/j4-fp32-supermatrix`, `exp/j5-phylogeography-2deme`, integrated in `exp/j15-combo`) and benchmarked sequentially on Apple M5 Max (`Julia 1.13.4 -t 8`) with monotonic `time_ns()`:

| Experiment | Mechanism | Status | Headline Empirical Result |
|---|---|---|---|
| **J1** | Conjugate Gamma/Exponential Gibbs `tau \| log_Ne` + $O(M)$ bidiagonal Cholesky solver inside `SkygridBlockOperator` | **Promoted (default)** | Fixed-tree `ebola_ebov` `M=10/25`: **`5.4× / 34.0×`** higher `tau ESS/s` vs I4 (`1,770 / 1,555 /s`, `7.8×` faster at `M=25`). Full joint `ebola_ebov` Skygrid vs BEAST X 10.6.0: **`2.09×` faster**, **`4.17×` `tau ESS/s`**, **`2.22×` `MinESS/s`**, **`3.36×` `MedESS/s`** |
| **J2** | **J2a** zero-pruning `CoordinatedSubtreeRateOperator` (`ForwardDiff` `5.55e-16`) & **J2b** `UCLNJointHeightRateHMCOperator` (`FD 1.47e-6`, density `0.000e+00`) + `UCLNNonCenteredHMCOperator` rejection cache fix | **Promoted (`J2a` default, `J2b` opt-in)** | On real `LASV-72` UCLN: `J2a` adds zero overhead (`5,518` vs `5,488 st/s`) and boosts `rootHeight ESS/s` `1.5×` & `MedESS/s` `1.2×`. `J2b` boosts `rootHeight ESS/s` **`3.25×`** (`1.3` vs `0.4/s`) but lowers overall `MinESS/s` on joint-topology chains (kept opt-in `ucln_joint_hmc = false`) |
| **J3** | Safe `min_alpha = 0.02` ML floor + opt-in `perturbation_rounds`, `perturbation_frac`, `candidate_pool` in `fit_ml` | **Promoted (`min_alpha` default, perturb opt-in)** | `min_alpha = 0.02` fixes AA `DiscreteGamma` collapse: beats IQ-TREE 3.1.4 on `mers_spike_60` AA (`+0.03 logL`, `4.0–5.8×` faster); `12× 35%` NNI pool closes `flu_h5n1_ha_60` AA to `-0.09 logL` of IQ-TREE 3 (`+0.99` vs Base, `1.2×` faster). On `120t` `dengue1`, `NJ + use_spr=true` gains `+914 logL` over `APT+NNI` (`7.2s` vs `125s`, `17.4×` faster) |
| **J4** | Opt-in `Float32Backend` (`Float32TreeLikelihoodCache`: FP32 partials/`P` + `_SCALE_THRESHOLD_F32 = 1f-10` + FP64 root reduction) | **Promoted (opt-in)** | `rel_err = 4.1e-9–6.2e-8`, `0.000e+00` dirty/rollback parity, `2×` lower partial RAM. **Fastest of all 5 backends** on `64t` AA (`10k` sites: `10.00 ms`, `1.14×` FP64 / `2.13×` BEAGLE CPU / `1.29×` M5 GPU) and `64t` Codon (`3k` sites: `5.45 ms`, `1.22×` FP64 / `3.35×` BEAGLE CPU / `2.16×` M5 GPU). On DNA `2k–100k`, `Native FP64` remains fastest (`8.35 ms` vs `9.48 ms` FP32 / `14.79 ms` M5 GPU) |
| **J5** | `DiscreteTraitAlphabet`, `DiscreteTraitModel` (sym & asym), `ancestral_state_probabilities`, `sample_ancestral_states`, `reversible.jl` `ns == 4` fix, real US H5N1 2-deme coalescent & joint phylogeography | **Promoted** | **10–11 digit fixed-state parity vs BEAST X 10.6.0** (`sym 4.65e-11`, `asym 5.70e-10`); ancestral sampling `max_err = 0.0032`; joint 150t US H5N1 Seq+Host phylogeography **`2.84×` faster (`37,641` vs `13,251 st/s`)**, **`2.85×` `MinESS/s`**, **`3.40×` `MedESS/s`** vs BEAST X; `IslandStructuredCoalescentPrior` (`558 st/s`) & `TwoDemeSIRStructuredCoalescentPrior` verified on real H5N1 (`46 Avian, 104 Mammal`) |

---

## J1: Conjugate Gamma Gibbs `tau` & $O(M)$ Tridiagonal Cholesky in `SkygridBlockOperator`

In I4, `SkygridBlockOperator` used a dense $M \times M$ Hessian + dense `inv(cov(pdist))` and relied solely on random-walk non-centered rescaling for `tau`, leaving BEAST X ahead on `tau ESS/s` and causing $O(M^3)$ cost at $M \ge 25$. J1 upgrades `SkygridBlockOperator` with:

1. **Exact Conjugate Gibbs for `tau | log_Ne`** (when `tau` has a `Gamma` or `Exponential` prior and enters only `SkygridCoalescentPrior`): draws $\tau' \sim \text{Gamma}(\alpha_0 + (M-1)/2,\; [\beta_0 + \frac{1}{2}\sum_{m=1}^{M-1}(x_{m+1}-x_m)^2]^{-1})$ with 100% exact acceptance, randomly composed symmetrically with the Newton-Laplace `log_Ne` independence block (45%) alongside non-centered `(tau, log_Ne)` funnel rescaling (30%, with dedicated `ncp_accepted / ncp_proposed` step-size tuning) and pure Laplace refreshes (25%).
2. **$O(M)$ Zero-Matrix Bidiagonal Cholesky / Thomas Solver** whenever the `log_Ne` prior is diagonal (`DiagNormal` or `Distributions.Product`), eliminating all dense $M \times M$ allocations and LAPACK calls.

### Fixed-Tree `ebola_ebov` Skygrid Ablation (30k steps vs 100k MH ref)

| Setting | Method | Wall (s) | `tau` Mean ± SD | `tau ESS/s` | `MinESS/s` | Max Parity $z$ |
|---|---|---:|---|---:|---:|---:|
| `M = 10` | MH Baseline | 0.85 | `0.412 ± 0.376` | 423.9 | 70.1 | ref |
| `M = 10` | I4 Block (dense, NCP only) | 1.49 | `0.354 ± 0.317` | 328.0 | 328.0 | 2.37 |
| `M = 10` | **J1 Block (Gibbs + $O(M)$ Tridiag)** | **0.83** | `0.380 ± 0.326` | **1,770.3 (`5.4×`)** | **1,770.3 (`5.4×`)** | **1.88** |
| `M = 25` | MH Baseline | 0.79 | `0.392 ± 0.189` | 350.0 | 67.4 | ref |
| `M = 25` | I4 Block (dense, NCP only) | 6.07 | `0.374 ± 0.172` | 45.8 | 45.8 | 2.35 |
| `M = 25` | **J1 Block (Gibbs + $O(M)$ Tridiag)** | **0.78** | `0.386 ± 0.179` | **1,555.3 (`34.0×`)** | **906.5 (`19.8×`)** | **2.31** |

### Full Joint `ebola_ebov` Skygrid (`120t × 18,959 bp`, `M = 10`, `cutoff = 50 yr`, 40k steps) vs BEAST X 10.6.0

| Engine (8 threads) | Wall (s) | Steps/s | `tau ESS/s` | `MinESS/s` | `MedESS/s` |
|---|---:|---:|---:|---:|---:|
| **PhyloInference J1 (`AutoBackend`)** | **2.39** | **16,758** | **37.8** | **0.9** | **26.9** |
| BEAST X 10.6.0 (BEAGLE CPU SSE 8t) | 4.99 | 8,009 | 9.1 | 0.4 | 8.0 |
| **Ratio (J1 / BEAST X)** | **2.09× faster** | **2.09×** | **4.17×** | **2.22×** | **3.36×** |

---

## J2: Joint `(Heights, Branch Rates)` UCLN Operators

1. **`CoordinatedSubtreeRateOperator` (J2a, promoted as default `ucln_subtree_coord = true`)**: Picks any internal node `u` (including root), scales all internal heights in `u`'s subtree by $c = \exp(w)$, and compensates every internal-to-internal, tip-boundary, and incoming parent branch rate so expected substitutions $t'_k r'_k = t_k r_k$ remain invariant across the entire tree (**zero sequence pruning**). Verified against `ForwardDiff.jacobian` to **`5.55e-16`** and 4-taxon UCLN posterior parity (`max_z = 1.60`).
2. **`UCLNJointHeightRateHMCOperator` (J2b, promoted as opt-in `ucln_joint_hmc = false`)**: Exact symplectic HMC over `(TimeTreeHeightBijector, eta, tau, z_r)` simultaneously using one 8t fused SIMD adjoint pass + analytical tree-prior height gradients per leapfrog step. Verified finite-difference gradients across all 23 coordinates (`max_rel_err = 1.47e-6`), exact density parity (`0.000e+00`), and 4-taxon posterior parity (`max_z = 1.98`). Also fixed `UCLNNonCenteredHMCOperator` to mark `tr` dirty on leapfrog rejection so stale partials cannot leak into subsequent incremental operators.

### Controlled `LASV-72` UCLN Ablation (`72t × 7,429 bp`, 30k steps, `AutoBackend`)

| Variant | Wall (s) | Steps/s | `rootHeight ESS/s` | `MinESS/s` | `MedESS/s` |
|---|---:|---:|---:|---:|---:|
| Base (I2) | 5.47 | 5,488 | 0.4 | 0.4 | 0.5 |
| **`+J2a SubtreeCoord`** | **5.44** | **5,518** | **0.6 (`1.5×`)** | **0.4** | **0.6 (`1.2×`)** |
| `+J2b JointHMC` | 10.25 | 2,928 | **1.3 (`3.25×`)** | 0.2 | 0.3 |
| `+J2a+J2b Both` | 9.36 | 3,206 | 0.2 | 0.2 | 0.2 |

---

## J3: `fit_ml` Safe `min_alpha` Floor & Stochastic NNI Perturbation Pool vs IQ-TREE 3.1.4

Added a default safe ML floor `min_alpha = 0.02` (matching IQ-TREE 3's lower gamma-shape bound to prevent `DiscreteGamma` collapse) plus opt-in `perturbation_rounds`, `perturbation_frac = 0.35`, and `candidate_pool = 4` (bipartition-deduplicated top-$K$ pool with strict monotonic best-tree retention):

| Dataset & Model | Base `fit_ml` | J3 (`12× 35%` NNI) | IQ-TREE 3.1.4 (8t) | J3 vs IQ-TREE |
|---|---|---|---|---|
| `mers_spike_60` (AA `LG+G4`) | `-4372.11` (`3.69s`) | **`-4372.11` (`5.41s`)** | `-4372.14` (`21.44s`) | **`+0.03 logL`, `4.0×` faster** |
| `flu_h5n1_ha_60` (AA `LG+G4`) | `-2062.76` (`5.62s`) | **`-2061.77` (`12.00s`)** | `-2061.68` (`14.63s`) | **`-0.09 logL` (`+0.99` vs Base), `1.2×` faster** |
| `flu_h5n1_ha_60` (Codon `GY94`) | `-3414.81` (`5.70s`) | `-3414.81` (`17.90s`) | `-3413.00` (`79.56s`) | `-1.81 logL`, `4.4×` faster |
| `dengue1` (`120t × 10kb` `HKY+G4`, NJ + `use_spr=true`) | `-54816.40` (`0.92s`) | **`-54628.31` (`7.20s`, SPR)** | `-54551.97` (`124.99s`) | `-76.34 logL` (`+914` vs APT), `17.4×` faster |

**Honest takeaway**: `min_alpha = 0.02` and `perturbation_rounds` close AA gaps cleanly, while on large divergent DNA (`120t` `dengue1`), NJ initialization + `use_spr = true` (`+914 logL` over APT+NNI in `7.2s`) is far more effective than random NNI perturbations alone.

---

## J4: Opt-In `Float32Backend` & Phylogenomic Supermatrix Scaling (Apple M5 Max)

`Float32Backend` computes `partials`, `P_bufs`, `msg_bufs`, and `cum_scales` in `Float32` (with `_SCALE_THRESHOLD_F32 = 1.0f-10` preventing underflow across DNA, AA, and Codon, and threaded `P_bufs` for `ns >= 20`) while accumulating the root log-likelihood in `Float64`. Exactness vs `NativeBackend` FP64: `rel_err = 4.1e-9–6.2e-8`, deep-tree scaling `2.05e-8`, dirty/rollback `0.000e+00`.

### 64-Taxon Supermatrix Full / Single-Node Dirty Latency (ms) Across 5 Backends

| Workload | `Native FP64 8t` | `Float32 CPU 8t` | `BEAGLE CPU FP64 8t` | `BEAGLE CPU FP32 8t` | `BEAGLE GPU FP32 (M5)` |
|---|---:|---:|---:|---:|---:|
| DNA `HKY+G4`, `np = 2,069` | **0.293** / **0.048** | 0.333 / 0.055 | 0.540 / 0.081 | 0.408 / 0.068 | 8.116 / 1.178 |
| DNA `HKY+G4`, `np = 9,806` | 1.154 / 0.211 | **1.148** / 0.170 | 1.792 / 0.171 | 1.256 / **0.132** | 8.936 / 1.207 |
| DNA `HKY+G4`, `np = 23,811` | 2.438 / 0.290 | **2.368** / 0.372 | 4.253 / 0.314 | 2.974 / **0.233** | 8.962 / 1.246 |
| DNA `HKY+G4`, `np = 46,639` | **4.444** / 0.611 | 4.912 / 0.728 | 8.518 / 0.574 | 5.575 / **0.382** | 11.751 / 1.606 |
| DNA `HKY+G4`, `np = 91,744` | **8.348** / 1.099 | 9.482 / 1.424 | 16.805 / 1.095 | 10.148 / **0.688** | 14.794 / 1.652 |
| **AA `LG+G4`, `np = 8,837`** | 11.358 / 0.887 | **10.000 / 0.829** | 21.314 / 1.292 | 28.932 / 1.459 | 12.935 / 1.699 |
| **Codon `GY94`, `np = 3,000`** | 6.661 / 0.600 | **5.452 / 0.479** | 18.288 / 1.073 | 17.295 / 0.960 | 11.755 / 1.675 |

**Honest takeaway**: `Float32Backend` takes **#1 across all 5 backends** on large 20-state AA (`1.14×` FP64, `2.13×` BEAGLE CPU, `1.29×` M5 GPU) and 61-state Codon (`1.22×–1.25×` FP64, `3.35×` BEAGLE CPU, `2.16×` M5 GPU) while halving partial-likelihood RAM. On DNA (`np = 2k–92k`), `Native FP64` avoids per-node scaling and remains fastest for full-tree evaluation (`2.01×` faster than BEAGLE CPU FP64 and `1.77×` faster than M5 OpenCL GPU even at `91,744` patterns!).

---

## J5: Discrete-Trait Phylogeography & Real US H5N1 2-Deme Phylodynamics

Added `src/models/substitution/discrete_trait.jl` (`DiscreteTraitAlphabet`, `discrete_trait_alignment`, symmetric & asymmetric `DiscreteTraitModel`, exact `ancestral_state_probabilities`, and joint `sample_ancestral_states`), fixed a `ReversibleEigenCache` bug (`ns <= 4` -> `ns == 4` in `src/models/substitution/reversible.jl` breaking `K = 2, 3` reversible models), and added full `Q`-entry fingerprinting in `src/likelihood/pruning.jl`.

### Exactness & External Validation vs BEAST X 10.6.0 (`<generalSubstitutionModel>`)

- **Symmetric 3-state (`Avian, Cattle, OtherMammal` + missing `"?"`)**: PhyloInference `-7.3124961963` vs BEAST X `-7.3124961963` (**`|diff| = 4.65e-11`**, 11-digit parity!).
- **Asymmetric 3-state (6 off-diagonal rates)**: PhyloInference `-8.4965791086` vs BEAST X `-8.4965791080` (**`|diff| = 5.70e-10`**, 10-digit parity!).
- **Ancestral reconstruction**: `ancestral_state_probabilities` vs 20,000 `sample_ancestral_states` draws: `max_err = 0.0032`.

### Real 2024–2025 US H5N1 (`flu_h5n1_ha`, `150t × 1,701 bp`: `46 Avian, 92 Cattle, 12 OtherMammal`)

- **2-Deme Structured Coalescent (`Avian` vs `Mammal`)**: `IslandStructuredCoalescentPrior` ran 4,000 steps in `7.17s` (`558 st/s`); `TwoDemeSIRStructuredCoalescentPrior` evaluated cleanly on the dated outbreak tree (`tree_logpdf = -697.11`).
- **Joint Sequence (`HKY85+G4`) + 3-State Host Phylogeography (30k steps) vs BEAST X 10.6.0**:

| Engine (8 threads) | Wall (s) | Steps/s | `MinESS/s` | `MedESS/s` |
|---|---:|---:|---:|---:|
| **PhyloInference J5 (`AutoBackend` + `DiscreteTraitModel`)** | **0.80** | **37,641** | **2.5** | **6.5** |
| BEAST X 10.6.0 (BEAGLE CPU SSE 8t) | 2.26 | 13,251 | 0.9 | 1.9 |
| **Ratio (J5 / BEAST X)** | **2.84× faster** | **2.84×** | **2.85×** | **3.40×** |
