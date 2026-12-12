---
type: Evaluation
title: L1–L5 Ablation & Extensions (General-D 3-Deme Coalescent, GLM Phylogeography + Jump Skyline, Crown-Rate UpDown, ML Adjoint Fix & FP32 L1/L2 Refactor)
description: Controlled isolated-worktree ablation and exactness validation of L1 (M0-collapsed matrix-exponential Boole kernel for D>=3 constant Island delivering 11.4x on 150t 3-deme H5N1 + flat-buffer TwoDemeSIR ODE delivering 8.0x and 35x less RAM + fixing boundary-zero AD discontinuity), L2 (Lemey et al. 2014 GLMDiscreteTraitModel + exact forward-backward Van Loan markov_jump_skyline + multi-char DiscreteTraitAlphabet simulator fix), L3 (zero-pruning HeteroCoordinatedCrownRateOperator boosting LASV-72 UCLN +41% MedESS/s + epoch-filtered Skygrid UpDown boosting 150k Ebola Skygrid 1.81x MedESS/s & 11.4x tau ESS/s), L4 (Float32TreeLikelihoodCache loglikelihood_and_full_adjoint delegation fix while rejecting slow L4a parabolic SPR polish & neutral L4b FP32 search on small np), and L5 (Float32Backend per-thread L1/L2 msg scratch, pure-FP32 P_bufs SGEMM, and zero compact-tip RAM delivering 1.73x faster 150t Codon MCMC, 1.54x faster 64t Codon pruning, and 3.3x-5.4x lower cache RAM).
tags: [benchmarks, ablation, structured-coalescent, glm, phylogeography, markov-jumps, ucln, skygrid, updown, float32, codon, h5n1]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-12T22:45:00Z" }
sources:
  - id: k1-k5-study
    resource: k1-k5-bssvs-spr-soa-updown-2deme.md
    title: "K1–K5 Ablation & Extensions"
  - id: structured-ode
    resource: ../models/structured-coalescent-odes.md
    title: "Differentiable Structured Coalescent ODE Tree Priors"
---

# L1–L5 Ablation: General-$D$ Structured Coalescent, GLM Phylogeography, Crown-Rate UpDown, ML & `Float32Backend`

## Summary of Promotions & Empirical Verdicts

All five experiments were implemented, exactness-gated, and ablated in isolated git worktrees (`exp/l1-general-d-structured-coal`, `exp/l2-glm-markov-skyline`, `exp/l3-hetero-crown-rate-op`, `exp/l4-local5-spr-fp32-ml`, `exp/l5-fp32-compact-tip-pbufs`) on Apple M5 Max (`Julia 1.13.4 -t 8`) using monotonic `time_ns()`:

| Experiment | Mechanism | Status | Headline Empirical Result |
|---|---|---|---|
| **L1** | **L1a** $M_0$-collapsed matrix-exponential 5-pt Boole kernel for constant $D \ge 3$ `:PL2` + **L1b** zero-alloc flat-buffer `TwoDemeSIR` forward ODE (`structured_coalescent.jl`) | **Promoted** | Primal & `ForwardDiff` AD parity `2.1e-11–7.8e-9` (and fixes boundary-zero AD error `0.517 → 7.7e-6` on reducible $D=3$); `TwoDemeSIR` `0.000e+00` primal / `1.8e-14–2.1e-14` AD. On real 150t US H5N1: **`D=3` `Island :PL2` `11.4×` faster** (`2.289 → 0.201 ms`), **`D=5` `9.9×` faster**, **`TwoDemeSIR+ODE` `8.0×` faster & `35×` less RAM** (`91.7 → 2.6 KB`). Full joint 150t US H5N1 **3-deme (`Avian/Cattle/OtherMammal`)** MCMC (`10k` steps) completes in **`2.02 s` (`4,941 st/s`)** |
| **L2** | **L2a** Lemey et al. (2014) `GLMDiscreteTraitModel` (`glm_design_matrix`, `standardize_glm_predictors`) + **L2b** exact sub-interval Van Loan `markov_jump_skyline` + `DiscreteTraitAlphabet` `simulate_alignment` fix | **Promoted** | `markov_jump_skyline` sum rules exact to **`2.2e-16–2.2e-15`** on symmetric & asymmetric reducible-sink models; 12k Gillespie bridge per-bin parity `0.0077–0.0092`. `GLMDiscreteTraitModel` BSSVS (`K=6`, `30` edges, `4` predictors, `7,131 st/s`): recovers both true covariates (`PIP=1.000, BF=6401`) and rejects both noise covariates (`PIP=0.097/0.152`). 200-tree US H5N1 quarterly skyline runs in `364.7 ms` (`1.82 ms/tree`) |
| **L3** | **L3a** zero-pruning `HeteroCoordinatedCrownRateOperator` + **L3b** epoch-filtered `log_up_indices` (`epochs >= h_cut`) in `HeightCutoffUpDownOperator` | **Promoted (both default)** | `ForwardDiff` Jacobian **`4.44e-16`**, zero-pruning subs invariance **`6.94e-18`**, 6t hetero UCLN parity `max_z = 0.90`. On `LASV-72` UCLN: **L3a** adds **`0.00 s`** overhead (`4,364 st/s`) and boosts **`+41%` `rh`**, **`+45%` `clock_mean`**, **`+75%` `Ne`**, and **`+41%` `MedESS/s`** (`2.2 → 3.1/s`) on top of K4. On 150k `ebola_ebov` Skygrid: **L3b** boosts **`1.81×` `MedESS/s`** (`26.2 → 47.5`) and **`11.4×` `tau ESS/s`** (`5.8 → 65.9`) |
| **L4** | `loglikelihood_and_full_adjoint(::Float32TreeLikelihoodCache, ...)` delegation fix | **Promoted (adjoint fix); Rejected (`L4a` parabolic SPR polish, `L4b` `use_fp32_search`)** | **L4a** 4-edge parabolic polish inside `spr_escape_unrooted!` slowed `flu_h5n1_ha_60` AA **`5.1×`** (`9.82 → 50.45 s`) for `0.00 logL` gain and `mers_spike_60` AA **`7.5×`** (`3.59 → 27.04 s`) for `+0.03 logL`; **L4b** was neutral (`3.52` vs `3.53 s`, `8.72` vs `8.68 s`) because FP64 L-BFGS adjoints dominate `fit_ml`. Reverted both; promoted the missing `Float32TreeLikelihoodCache` full-adjoint delegation fix (`< 1e-10` FP64 parity) |
| **L5** | `Float32Backend` per-thread L1/L2-resident `msg1_thr`/`msg2_thr` (eliminating `O(ntot)` `msg_bufs`), pure-`Float32` `SGEMM` `P_bufs` eigensystem (single `BLAS.set_num_threads(1)` guard), and zero compact-tip partial RAM | **Promoted** | **`64t` Codon `GY94` (`3k`)**: **`3.819 ms`** (`1.54×` FP64, **`4.53×` BEAGLE CPU FP64**, **`4.27×` BEAGLE CPU FP32**, **`2.84×` M5 GPU**), `3.3×` less RAM (`669 → 205 MB`). **`64t` AA `LG+G4` (`10k`)**: **`8.625 ms`** (`1.12×` FP64), **`5.4×` less RAM** (`2.53 → 0.47 GB`). **`64t` DNA `40k`**: **`2.709 ms`** (`1.06×` FP64, **`5.2×` less RAM**). Real **150t US H5N1 Codon `GY94` MCMC**: **`1,836 st/s`** (**`1.73×` faster than FP64**, **`16.1×` faster than BEAST X**) |

---

## L1: General-$D$ ($D \ge 3$) Constant Structured Coalescent & Flat-Buffer `TwoDemeSIR` ODE

### Algebraic Collapse ($M_0$ Identity)
For constant $D \ge 3$ `:PL2` (`enforce_pop_bound = false`), lineage states evolve linearly via $P(t) = E(t) P(0)$ with $E(t) = \exp(t R)$, so the pairwise coalescent matrix collapses across all $n_{\text{ext}}$ lineages into a single $D \times D$ matrix independent of $n_{\text{ext}}$:
$$M(t) = A(t) A(t)^\top - P(t) P(t)^\top = E(t)\,\underbrace{\bigl(a(0) a(0)^\top - P(0) P(0)^\top\bigr)}_{M_0 \in \mathbb{R}^{D \times D}}\,E(t)^\top, \qquad dL(t) = \operatorname{tr}(\Phi_{\text{sym}} M(t)).$$
Using a single pure-Julia `ForwardDiff.Dual`-safe order-8 Horner-Taylor scaling-and-squaring matrix exponential $E_q = \exp(\tfrac{1}{4} h_{\text{step}} R)$ and 5-point Boole quadrature over $M$, every interval executes just **one** $O(D^2 n_{\text{ext}})$ reduction to $M_0$ and **one** $O(D^2 n_{\text{ext}})$ update $P \leftarrow E(\Delta t) P$, removing the boundary-zero derivative guard that caused `0.517` AD error in general-$D$ RK4 on reducible matrices (`L1a vs FD = 7.7e-6`). For `TwoDemeSIRStructuredCoalescentPrior`, `_solve_two_deme_sir_flat` writes the forward 4-state RK4 trajectory directly into thread-local flat `Vector` buffers (`_Flat2DemeTrajectory`), cutting `1,206` heap allocations to zero in `Float64`.

### Real 150-Taxon US H5N1 (`46 Avian, 92 Cattle, 12 OtherMammal`) Benchmarks & Biological Contrast

| 150-Taxon US H5N1 Model | General-$D$ RK4 (ms / alloc) | **L1 Kernel (ms / alloc)** | Speedup / RAM Reduction |
|---|---:|---:|---:|
| **`Island` $D=3$ `:PL2`** (`Avian/Cattle/OtherMammal`) | 2.289 ms / 35,248 B | **0.201 ms / 2,624 B** | **`11.4×` faster / `13.4×` less RAM** |
| **`Island` $D=5$ `:PL2`** | 5.471 ms / 48,160 B | **0.551 ms / 2,624 B** | **`9.9×` faster / `18.4×` less RAM** |
| **`TwoDemeSIR` Full + Forward ODE (`:PL2`)** | 1.497 ms / 91,680 B | **0.187 ms / 2,624 B** | **`8.0×` faster / `35.0×` less RAM** |

- **Joint 150-Taxon US H5N1 3-Deme Structured Coalescent vs K1 Discrete-Trait BSSVS (`10,000` steps in `2.02 s`, `4,941 st/s`)**:
  - Under K1's sampling-unaware discrete CTMC, heavy cattle sampling (`92/150` sequences) inflated `Cattle → Avian` (`E[J] = 12.75`) above `Avian → Cattle` (`E[J] = 6.73`).
  - Under L1's sampling-bias-aware 3-deme structured coalescent, **`Ne_Avian = 512.5`** (`140×` larger than `Ne_Cattle = 3.64` and `182×` larger than `Ne_OtherMammal = 2.82`), and **forward `Avian → Cattle` (`4.48 / yr`) is `21.5×` stronger than forward `Cattle → Avian` (`0.21 / yr`)**, directly illustrating De Maio et al. (2015) sampling-bias correction in real time.

---

## L2: GLM Discrete Phylogeography & Exact Temporal Markov Jump Skyline

1. **`GLMDiscreteTraitModel` (`glm_design_matrix`, `standardize_glm_predictors`)**: Implements Lemey et al. (2014) $\log r_e = \text{intercept} + \sum_{p=1}^P \beta_p \delta_p X_{e,p}$ with predictor-level `BSSVSIndicatorPrior` / `BitFlipOperator`. On a simulated 6-state (`30` directed edges, `40t × 25` loci) dataset (`20k` steps in `2.80 s`, `7,131 st/s`), recovered `X1 (true +2.2): PIP=1.000, BF=6401, E[β|δ=1]=+1.95` and `X2 (true -1.8): PIP=1.000, BF=6401, E[β|δ=1]=-1.55`, while rejecting noise `X3 (PIP=0.097, BF=0.1)` and `X4 (PIP=0.152, BF=0.2)`.
2. **`markov_jump_skyline`**: Splits each branch `[h_v, h_u]` across `bin_edges` via exact forward-backward propagation ($q_1^\top = q_{\text{top}}^\top P(s_1)$, $L_2 = P(s_{\text{rem}}) L_v$) and one Van Loan exponential per intersecting slice. Verified sum rules to `2.2e-16–2.2e-15` (symmetric & asymmetric reducible sink) and 4-bin 12,000-bridge Gillespie parity (`max_jump_err = 0.0092`, `max_rew_err = 0.0077`). Across 200 posterior 150-taxon US H5N1 trees, exact quarterly skyline evaluation took `364.7 ms` (`1.82 ms/tree`).
3. **Bugfix (`src/likelihood/simulator.jl`)**: Fixed `simulate_alignment` for `DiscreteTraitAlphabet` with multi-character state labels (previously round-tripped through 1-char strings, turning simulated discrete traits into missing states).

---

## L3: Zero-Pruning `HeteroCoordinatedCrownRateOperator` & Epoch-Filtered Skygrid UpDown

1. **`HeteroCoordinatedCrownRateOperator` (L3a)**: Scales internal heights $> h_{\text{cut}}$ by $c = e^u$, above-$h_{\text{cut}}$ branch rates by $c^{-1}$, **crossing** branch rates ($h_k \le h_{\text{cut}} < h_p$) by exact $t_k / t'_k$, leaves below-$h_{\text{cut}}$ rates untouched, and scales `ucld_mean` by $e^{-\alpha u}$ using the invariant above/crossing branch fraction $\alpha$ (**zero sequence pruning**, exact `ForwardDiff` Jacobian `4.44e-16`, subs invariance `6.94e-18`, 6t UCLN parity `max_z = 0.90`).
2. **Epoch-Filtered `HeightCutoffUpDownOperator` (L3b)**: Adds `log_up_indices::Dict{Symbol, Vector{Int}}` and auto-wires Skygrid epochs whose lower boundary $\ge h_{\text{cut}}$ (leaving unscaled recent epochs $< h_{\text{cut}}$ untouched while keeping all scaled crown epochs smooth together).

| Dataset & Model | Variant | Wall (s) | `rh ESS/s` | `rate / mean ESS/s` | `tau / Ne ESS/s` | `MinESS/s` | `MedESS/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`LASV-72` UCLN** (`30k`) | Base (K4) | 6.87 | 2.2 | 2.2 | 1.6 (`Ne`) | 0.8 | 2.2 |
| **`LASV-72` UCLN** (`30k`) | **+L3a `HeteroCoordinatedCrownRate`** | **6.87 (`+0.00s`)** | **3.1 (`+41%`)** | **3.2 (`+45%`)** | **2.8 (`+75%`)** | **0.9 (`+13%`)** | **3.1 (`+41%`)** |
| **`ebola_ebov` Skygrid** (`150k`) | Base (K4-A, no `log_Ne` shift) | 7.04 | 2.8 | 2.7 | 5.8 (`tau`) | 2.4 | 26.2 |
| **`ebola_ebov` Skygrid** (`150k`) | L3b (`epoch [10]` only — rejected) | 7.16 | 2.7 | 2.7 | 36.1 (`tau`) | 2.2 | 12.9 (`-51%`) |
| **`ebola_ebov` Skygrid** (`150k`) | **L3b (`epochs >= h_cut` `[4..10]`)** | **7.08** | **3.2 (`+14%`)** | **2.6** | **65.9 (`11.4×`)** | **2.6 (`+8%`)** | **47.5 (`1.81×`)** |

---

## L4 & L5: `Float32Backend` Full Adjoint Fix, Zero `msg_bufs`/Compact-Tip RAM & Pure-FP32 `P_bufs`

- **L4 Honest Ablation**: Parabolic 4-edge polish inside `spr_escape_unrooted!` (`L4a`) slowed `flu_h5n1_ha_60` AA `5.1×` (`9.82 → 50.45 s`) for `0.00 logL` and `mers_spike_60` AA `7.5×` (`3.59 → 27.04 s`) for `+0.03 logL`; `use_fp32_search` (`L4b`) was wall-clock neutral on `np = 175–430` (`3.52` vs `3.53 s`; `8.72` vs `8.68 s`) because FP64 L-BFGS adjoints dominate `fit_ml`. Both were rejected/reverted, while the missing `loglikelihood_and_full_adjoint(::Float32TreeLikelihoodCache, ...)` delegation discovered during L4 was promoted (`< 1e-10` FP64 parity).
- **L5 `Float32Backend` Architecture Upgrade**: Eliminated all `O(ntot)` `msg_bufs` (replaced with per-thread L1/L2-resident `msg1_thr`/`msg2_thr`), eliminated compact-tip `partials`/`cum_scales` allocations, added cached pure-`Float32` `SGEMM` eigensystem `P_bufs` transforms under a single `BLAS.set_num_threads(1)` guard (also avoiding Julia closure-box races in `Threads.@threads`):

| Workload (`8` threads, Apple M5 Max) | `Native FP64` | **`Float32Backend` (L5)** | Speedup / RAM Reduction | `rel_err` |
|---|---:|---:|---:|---:|
| **`64t` Codon `GY94` (`3k` sites)** full / dirty | 5.882 / 0.461 ms (669 MB) | **3.819 / 0.408 ms (205 MB)** | **`1.54×` full / `1.13×` dirty / `3.3×` less RAM** | `2.2e-7` |
| **`64t` AA `LG+G4` (`10k` sites)** full / dirty | 9.671 / 0.794 ms (2,530 MB) | **8.625 / 0.741 ms (469 MB)** | **`1.12×` full / `1.07×` dirty / `5.4×` less RAM** | `1.3e-8` |
| **`64t` DNA `HKY+G4` (`40k` sites)** full | 2.868 ms (2,035 MB) | **2.709 ms (393 MB)** | **`1.06×` full / `5.2×` less RAM** | `6.9e-9` |
| **Real 150t US H5N1 Codon `GY94` MCMC** (`3k` steps) | 1,060.0 st/s (2.83 s) | **1,836.0 st/s (1.63 s)** | **`1.73×` vs FP64 (`16.1×` vs BEAST X)** | — |
| **Real 150t US H5N1 AA `LG+G4` MCMC** (`3k` steps) | 1,901.0 st/s (1.58 s) | **1,951.0 st/s (1.54 s)** | **`1.03×` vs FP64** | — |
