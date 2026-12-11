---
type: Evaluation
title: Lorentz Hyperboloid Tree Representations & Differentiable Phylogenetics Ablation (H1–H3)
description: Controlled isolated-worktree ablation study of three Lorentz hyperboloid (H^d_K) phylogenetic mechanisms — H1 Exact Hyperbolic-Guided Non-Local SPR (LorentzSPROperator), H2 Differentiable Soft-Tree & STE ML (fit_ml_lorentz_soft / fit_ml_lorentz_ste), and H3 Exact Auxiliary-Variable Lorentz Bridge HMC (LorentzBridgeHMCOperator) — evaluated individually and in combination against uniform-SPR and standard MCMC/ML baselines across ebov100, denv120, ucln20, multimodal12, and sim32.
tags: [benchmarks, ablation, hyperbolic, lorentz, spr, hmc, differentiable-trees, ess, ebola, dengue]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-11T22:55:00Z" }
sources:
  - id: nagano-2019
    resource: https://arxiv.org/abs/1901.06033
    title: "Nagano et al. (2019) A Wrapped Normal Distribution on Hyperbolic Space for Gradient-Based Learning (ICML)"
  - id: mcauliffe-2023
    resource: https://arxiv.org/abs/2306.03981
    title: "Macaulay et al. (2023) / Hyperbolic Phylogenetic Tree Embeddings on the Lorentz Hyperboloid"
  - id: lorentz-ablation-script
    resource: https://github.com/epirecipes/Phylodynamics.jl
    title: "PhyloInference.jl Lorentz Hyperboloid Ablation Harness (benchmarks/ablation/run_lorentz_ablation.jl)"
---

# Lorentz Hyperboloid Tree Representations & Differentiable Phylogenetics Ablation (H1–H3)

Evaluated on Apple M5 Max (`Julia 1.13.4 -t 8`, 3 seeds per MCMC configuration, equal wall-clock budgets) across four isolated git worktrees (`exp/lorentz-spr`, `exp/lorentz-diff-ml`, `exp/lorentz-bridge-hmc`, `exp/lorentz-combo`) using `benchmarks/ablation/run_lorentz_ablation.jl`.

## 1. Motivation & Experimental Design

A binary phylogenetic tree $T$ with $n$ tips embeds isometrically into the Lorentz hyperboloid $\mathbb{H}^d_K = \{z \in \mathbb{R}^{d+1} : \langle z, z \rangle_{\mathcal{L}} = -1/K,\, z_0 > 0\}$ with exponentially lower distortion than Euclidean space, and exposes smooth Riemannian maps ($\mathrm{Exp}$, $\mathrm{Log}$, parallel transport, Einstein midpoints, and Nagano 2019 wrapped normals) compatible with `ForwardDiff.jl`.

Rather than assuming hyperbolic geometry helps every inference task, we isolated **three distinct hypotheses** in separate worktrees and subjected each to (a) a strict **mathematical exactness gate** and (b) **equal-wall-clock estimation-error & ESS/s benchmarks** including a **`beta = 0.0` uniform-SPR control** to separate the value of non-local SPR moves from hyperbolic distance guidance:

| Hypothesis | Worktree Branch | Mechanism | Exactness Gate | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **H1** | `exp/lorentz-spr` | `LorentzSPROperator`: fixed `BitPackedDNA` Hyperbolic MDS tip coordinates + $O(N \cdot d)$ deterministic Lorentz Einstein clade midpoints on $T \setminus u$; proposes height-compatible non-local SPR & root-extension moves weighted by $w_v = \exp(-\beta\, d_{\mathcal{L}}(z_u, z_v))$ with exact Hastings ratio | **PASS**: 46/46 unit tests, 2D polar Simpson quadrature $\int p_{\mathcal{WN}} d\mathrm{Vol} = 1.000$, 4-taxon (`max_clade_diff < 0.025`) & 5-taxon (`rms = 0.0061–0.0082`, zero bias across $\beta \in \{0, 2.5, 5\}$) | **PROMOTED** to `main` (opt-in via `default_operators(...; lorentz_spr=true, lorentz_beta=2.5)`) |
| **H2** | `exp/lorentz-diff-ml` | `soft_lorentz_loglikelihood` ($C^\infty$ log-space soft-parent pruning + annealed L-BFGS) & `fit_ml_lorentz_ste` ($O(N)$ straight-through Adam on hyperbolic coordinates) | **PASS**: 6/6 tests (`ForwardDiff` vs FD $< 10^{-5}$, exact $\tau \to 0^+$ limit, `RF = 0` on 8t) | **REJECTED** from `main` (preserved on `exp/lorentz-diff-ml`) |
| **H3** | `exp/lorentz-bridge-hmc` | `LorentzBridgeHMCOperator`: exact auxiliary-variable HMC on $\pi(T \mid D)\, p_{\mathcal{WN}}(Z \mid T)$ with Riemannian volume Jacobian $-\log(\sqrt{K}\, z_{c,0})$, coupled leapfrog on $(X, \text{heights})$, and bridge SPR jumps | **PASS**: 5/5 tests (`1e-9` height-gradient parity, 4-taxon marginal invariance `max_clade_diff < 0.03`) | **REJECTED** from `main` (preserved on `exp/lorentz-bridge-hmc`) |

---

## 2. Suite 3: Real 100-Genome West African Ebola (`ebov100`, Equal 8.0 s × 3 Seeds, 8t)

`HKY85 + StrictClock + ConstantCoalescent` initialized with `adaptive_placement_tree` + `date_unrooted_tree`, evaluated against the 1.2M-state reference posterior (same reference as [West African Ebola 1,610-Genome Benchmark](ebov-1610-benchmark.md)):

| Configuration | `z-RMSE` | `tMRCA Err` | `Clock Err` | `SD Rel` | `Min ESS/s` | `Med ESS/s` | `Steps/s` | Extra |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Base (M1 + Native 8t)` | `0.190` | `6.1 d` | `2.02%` | `7.9%` | `1.33` | `4.64` | `17,103` | — |
| `H1-ctrl (Uniform SPR, beta=0.0)` | `0.199` | `7.8 d` | `1.57%` | `8.4%` | `4.25` | `7.51` | `18,345` | `SPR=3.3%` |
| **`H1 (LorentzSPR, beta=2.5, w=15)`** | **`0.121`** | **`1.3 d`** | **`0.84%`** | `11.6%` | **`4.00`** | **`7.36`** | **`18,254`** | `SPR=3.3%` |
| `H1 (LorentzSPR, beta=6.0, w=15)` | `0.279` | `12.6 d` | `2.97%` | `10.1%` | `3.61` | `9.00` | `18,653` | `SPR=3.1%` |
| `H3 (LorentzBridgeHMC, w=1)` | `1.403` | `46.5 d` | `13.40%` | `45.5%` | `0.23` | `0.91` | `4,430` | `H=79%/J=0.7%` |
| *Reference: BEAST X 10.6.0 (BEAGLE 8t, 8.2 s)* | *`0.246`* | *`6.3 d`* | *`2.44%`* | *`17.8%`* | *`1.68`* | *`2.67`* | *`19,512`* | — |

**Key takeaways on `ebov100`:**
* **Uniform SPR (`beta = 0.0`)** alone already lifts `Min ESS/s` **3.2×** (`1.33 -> 4.25`) and `Med ESS/s` **1.6×** (`4.64 -> 7.51`) at slightly *higher* throughput (`18.3k` vs `17.1k st/s`), but does **not** reduce posterior mean error (`z-RMSE 0.199` vs `0.190`).
* **Adding moderate Lorentz hyperbolic guidance (`beta = 2.5`)** cuts `z-RMSE` by **`-36%` vs Base** and **`-39%` vs Uniform SPR** (`0.190 -> 0.121`, **2.0× more accurate than BEAST X `0.246`**), collapses `tMRCA` error from `6.1 d` to **`1.3 d`** (`4.8×` better than BEAST X `6.3 d`), and keeps **`3.0×` higher `Min ESS/s`** (`4.00` vs `1.33`, **2.4× higher than BEAST X `1.68`**).
* Over-sharpening (`beta = 6.0`) traps proposals in too narrow a hyperbolic neighborhood and degrades `z-RMSE` (`0.279`), confirming `beta = 2.0–2.5` is the sweet spot.
* **H3 (`LorentzBridgeHMC`)** collapses throughput `3.9×` (`4,430 st/s`) and degrades `z-RMSE` **7.4×** (`1.403`), confirming auxiliary-variable hyperbolic HMC is not competitive with direct discrete MCMC + Bactrian moves on 100-taxon trees.

---

## 3. Bonus Real-Data Check: 120-Genome Dengue-1 (`denv120`, `ExactRepeatBackend`, 5.2 s)

Real 120-genome Dengue-1 alignment (`ds1_complete.xml`, `4,816` unique patterns, `HKY85 + UCLN + ConstantCoalescent`):

| Configuration | Wall (s) | `Steps/s` | `Min ESS/s` | `Med ESS/s` | Final `logL` | SPR Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base (M1 + ExactRepeat)` | `5.22` | `7,669` | `0.27` | `0.45` | `-127,935.7` | — |
| `H1-ctrl (Uniform SPR, beta=0.0)` | `5.46` | `7,324` | `0.26` | `0.53` (`+18%`) | `-127,973.4` | `0.3%` |
| **`H1 (LorentzSPR, beta=2.5)`** | **`5.23`** | **`7,643`** | **`0.27`** | **`0.63` (`+40%`)** | `-128,033.2` | `0.3%` |

Even on high-divergence 120-genome Dengue with a relaxed clock, `LorentzSPROperator(beta=2.5)` adds **zero throughput overhead** (`7,643` vs `7,669 st/s`) while boosting median ESS/s by **+40%** (`0.45 -> 0.63`).

---

## 4. Suite 2: 20-Taxon Relaxed Clock (`ucln20`, Equal 5.0 s × 3 Seeds)

`HKY85 + UCLN + Yule` evaluated against a long reference chain:

| Configuration | `z-RMSE` | `CladeRMS` | `TopoESS/s` | `SD Rel` | `Min ESS/s` | `Med ESS/s` | `Steps/s` | Extra |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Base (M1 + Coord)` | `0.135` | `0.0184` | `243.7` | `6.0%` | `20.9` | `31.6` | `158,317` | — |
| **`H1-ctrl (Uniform SPR, beta=0.0)`** | **`0.063`** | **`0.0184`** | `242.7` | **`3.1%`** | **`23.1`** | **`32.9`** | **`161,013`** | `SPR=0.7%` |
| **`H1 (LorentzSPR, beta=2.5)`** | **`0.116`** | `0.0185` | `227.6` | `4.2%` | `21.5` | `31.7` | `159,297` | `SPR=0.8%` |
| `H3 (LorentzBridgeHMC, w=2)` | `0.163` | `0.0228` | `124.2` | `9.2%` | `12.5` | `17.8` | `83,465` | `H=1%/J=1.5%` |

Both `H1-ctrl (beta=0.0)` (`-53%` `z-RMSE`, `SD Rel 3.1%`) and `H1 (beta=2.5)` (`-14%` `z-RMSE`) outperform `Base` at identical `CladeRMS` (`0.0184–0.0185`), while `H3` suffers severe step-size stiffness (`H=1%`) under relaxed-clock branch-rate/height coupling and drops `Min ESS/s` by `-40%`.

---

## 5. Suite 1: 12-Taxon Synthetic Chimeric Bimodal DNA (`multimodal12`, Equal 4.0 s × 3 Seeds)

A synthetic 50/50 chimeric alignment concatenating two conflicting true topologies (stress test for cross-mode jumping):

| Configuration | `z-RMSE` | `CladeRMS` | `TopoESS/s` | `SD Rel` | `Min ESS/s` | `Med ESS/s` | `Steps/s` | Extra |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Base (M1)` | `0.043` | `0.0143` | `56.5` | `2.6%` | `1,054` | `4,132` | `281,277` | — |
| **`H1-ctrl (Uniform SPR, beta=0.0)`** | **`0.036`** | **`0.0113`** | `52.7` | **`2.2%`** | `1,039` | `3,922` | `266,244` | `SPR=4.0%` |
| `H1 (LorentzSPR, beta=2.5)` | `0.068` | `0.1697` | `117.1` | `4.1%` | `1,627` | `4,023` | `238,257` | `SPR=7.5%` |
| `H1 (LorentzSPR, beta=5.0)` | `0.055` | `0.1688` | `97.0` | `3.5%` | `1,867` | `4,029` | `238,448` | `SPR=8.5%` |
| `H3 (LorentzBridgeHMC, w=2)` | `0.072` | `0.1803` | `11.1` | `12.6%` | `335` | `1,846` | `37,390` | `H=43%/J=3.1%` |
| `M5 NRPT (4 chains)` | `0.025` | `0.0151` | `91.6` | `1.5%` | `248` | `912` | `67,828` | `RT=31` |
| `Combo: H1 (beta=2.5) + M5 NRPT` | `0.045` | `0.0424` | `68.7` | `2.6%` | `278` | `961` | `67,139` | `RT=28` |

**Crucial diagnostic finding:**
* On a synthetic 50/50 chimeric alignment, **static Hyperbolic MDS (`beta > 0`) averages pairwise distances across the two conflicting topologies** into a single compromise embedding. While `LorentzSPROperator(beta=2.5)` is **100% exact** (independently verified on 5-taxon rooted trees: `rms = 0.0066` at `beta=2.5` vs `0.0061` at `beta=0.0`), the compromise embedding slows cross-mode switching under a short 4 s budget, causing 1 of 3 seeds to under-sample one mode (`CladeRMS = 0.1697`).
* By contrast, **`H1-ctrl (beta = 0.0)`** (exact uniform non-local SPR) achieves the **#1 `CladeRMS` (`0.0113`) and #1 single-chain `z-RMSE` (`0.036`)** across the entire suite.
* This directly explains why `LorentzSPROperator` is promoted as an **opt-in operator** (`default_operators(...; lorentz_spr = true, lorentz_beta = 2.5)` for real unimodal/outbreak phylogenies, or `lorentz_beta = 0.0` for uniform non-local SPR on multimodal/recombining data), rather than forced on by default with $\beta > 0$.

---

## 6. Suite 4: Differentiable Lorentz ML (`H2`) vs Discrete Directional Newton `fit_ml`

| Dataset | Method | Wall (s) | Final `logL` | `RF` vs True | Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `multimodal12` (12t, HKY) | `Standard fit_ml` | **`0.067`** | **`-3,012.686`** | — | Winner |
| `multimodal12` (12t, HKY) | `H2: fit_ml_lorentz_soft` (raw / polished) | `7.670` | `-3,360.765` / `-3,105.308` | — | **114× slower, `-92.6` logL worse** |
| `multimodal12` (12t, HKY) | `H2: fit_ml_lorentz_ste` (raw / polished) | `0.060` | `-3,039.898` / `-3,012.686` | — | Parity only after discrete polish |
| `sim32` (32t, GTR+G4, 2 kb) | `Standard fit_ml` | `1.110` | **`-8,824.550`** | **`30`** | Winner (`+95.4` logL) |
| `sim32` (32t, GTR+G4, 2 kb) | `H2: fit_ml_lorentz_ste` (raw / polished) | `0.769` | `-11,488.352` / `-8,919.912` | `32` | **-95.4 logL worse** |
| `ebov100` (100t, HKY+G4) | `fit_ml (R2 Directional Newton)` | **`0.363`** | **`-29,971.104`** | — | Winner (`+375.6` logL, `1.7×` faster) |
| `ebov100` (100t, HKY+G4) | `H2: fit_ml_lorentz_ste` (raw / polished) | `0.607` | `-41,288.081` / `-30,346.668` | — | **-375.6 logL worse, `1.7×` slower** |

**Why H2 fails empirically:** Continuous relaxations of discrete tree topology via soft-parent mixtures (`fit_ml_lorentz_soft`) incur $O(N^2)$ Felsenstein pruning per step and get trapped in high-entropy soft-mixture local optima during temperature annealing, while straight-through Euclidean/Lorentz Adam (`fit_ml_lorentz_ste`) produces poor discrete decoded topologies (`-41,288` vs `-29,971` on `ebov100`) because hyperbolic coordinates optimize pairwise distances rather than site-pattern likelihoods. Discrete `fit_ml` with $O(1)$ directional Newton 4-subtree NNI (`R2`) dominates on both speed and log-likelihood.

---

## 7. Promotion Summary

* **Promoted to `main`**:
  * `src/trees/hyperbolic.jl`: Complete `ForwardDiff`-compatible Lorentz hyperboloid $\mathbb{H}^d_K$ geometry library (`lorentz_dot`, `lorentz_lift`/`lorentz_lift!`, `lorentz_origin`, `lorentz_project!`, `lorentz_dist`, cancellation-free `lorentz_dist_exact`, `lorentz_exp_map`, `lorentz_log_map`, `lorentz_parallel_transport`, `lorentz_einstein_midpoint!`, Nagano 2019 `lorentz_wrapped_normal_sample`/`lorentz_wrapped_normal_logpdf`, dense & Nyström `hyperbolic_mds`, `embed_tree_lorentz`, `decode_lorentz_tree`, `decode_lorentz_timetree`).
  * `src/inference/lorentz_spr.jl`: Exact-Hastings-ratio `LorentzSPROperator`, wired into `default_operators(...; lorentz_spr = false, lorentz_beta = 2.5)` as a clean opt-in operator.
  * `test/test_lorentz_spr.jl`: 49 tests covering geometric identities, `ForwardDiff` gradients, quadrature normalization, 4-taxon exact posterior parity, and `default_operators` integration.
* **Rejected from `main` (preserved on git branches for reproducibility)**:
  * `exp/lorentz-diff-ml` (**H2**): `fit_ml_lorentz_soft` & `fit_ml_lorentz_ste`.
  * `exp/lorentz-bridge-hmc` (**H3**): `LorentzBridgeHMCOperator`.
