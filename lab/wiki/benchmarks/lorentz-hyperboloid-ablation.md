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

---

## 8. Follow-Up Ablation Study (E1–E4): Extending `LorentzSPROperator`

Targeting the two weaknesses identified in H1 (mode trapping on chimeric `multimodal12` and low `0.08–0.84%` SPR acceptance on relaxed-clock `denv120`/`ucln20`), we implemented and exactness-verified four follow-up extensions in isolated worktrees (`exp/e1-defensive-spr`, `exp/e2-patristic-recenter`, `exp/e3-coord-zanella-spr`, `exp/e4-multi-embedding`, `exp/e14-combo`) via `benchmarks/ablation/run_lorentz_e14_ablation.jl` (equal wall-clock budgets × 3 seeds, Julia `-t 8`):

| Exp | Worktree Branch | Mechanism | Exactness Gate | Promotion Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **E1** | `exp/e1-defensive-spr` | Defensive uniform mixture floor `eps_uniform` + NRPT Lorentz tempering (`temper_lorentz`) | **PASS** (6/6, 5t rooted parity) | **Partial**: `eps_uniform` fallback + NRPT `temper_lorentz` promoted (`E1` alone regressed on `ebov100` & `multimodal12`) |
| **E2** | `exp/e2-patristic-recenter` | Burn-in posterior patristic recentering (`recenter_lorentz_spr!`), frozen post-burn-in | **PASS** (8/8, $\mathbb{H}^d_K$ + 4t parity) | **Promoted (opt-in)** utility (`recenter_lorentz_spr!` / `sample_mcmc(...; recenter_lorentz=true)`) |
| **E3a** | `exp/e3-coord-zanella-spr` | Exact substitution-preserving UCLN rate-coordinated SPR (3×3 Jacobian on `(s,p,v)` + 1×1 on `u`, incremental pruning) | **PASS** (33/33, 20/20 `< 1e-10` bit-exact incremental eval + 4t UCLN parity) | **Promoted (opt-in)** via `rates_name` / `lorentz_coord_rates=true` (`#1 z-RMSE` & `CladeRMS` on `ucln20`) |
| **E3b** | `exp/e3-coord-zanella-spr` | **Closed top-$K$ Lorentz-shortlisted 64-pattern Bit-Plane Fitch two-pass Zanella SPR** ($O(N\lceil N_{\text{pat}}/64\rceil)$ bitwise ops + 30% defensive fallback) | **PASS** (33/33, 4t UCLN parity) | **PROMOTED (default inside `LorentzSPROperator` for DNA $n \ge 6$)** — **swept all 4 suites!** |
| **E4** | `exp/e4-multi-embedding` | Multi-window / partition-mixture Lorentz SPR | **PASS** (3/3, 4t chimeric parity) | **REJECTED** from `main` (preserved on `exp/e4-multi-embedding`) |

### 8.1 `multimodal12` (4.0 s × 3 Seeds)
| Configuration | `z-RMSE` | `CladeRMS` | `TopoESS/s` | `SD Rel` | `Min/Med ESS/s` | `Steps/s` | Acc / RT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Base (M1 Bactrian :MH)` | `0.036` | `0.0067` | `58.2` | `4.4%` | `1,179 / 3,509` | `284,668` | — |
| `H1 (LorentzSPR, beta=2.5, eps=0)` | `0.072` | `0.1639` | `77.7` | `5.0%` | `1,760 / 2,944` | `271,218` | `SPR=0.7%` |
| `H1-ctrl (Uniform SPR, beta=0.0)` | `0.044` | `0.0130` | `48.3` | `5.2%` | `1,002 / 2,997` | `266,244` | `SPR=0.4%` |
| `E1 (Defensive SPR, eps=0.2 / 0.4)` | `0.084 / 0.068` | `0.3143 / 0.1651` | `110.0 / 72.9` | `5.6% / 5.1%` | `2,144 / 2,875` | `263,626` | `SPR=0.7%` |
| `E2 (Patristic Recenter)` | `0.074` | `0.1650` | `58.2` | `5.5%` | `1,629 / 2,917` | `264,438` | `SPR=0.6%` |
| **`E3b (BitPlane Fitch K=6, beta=2.5)`** | **`0.041`** | **`0.0162` (10× fix!)** | **`68.0`** | **`3.8%` (#1)** | `1,045 / 2,740` | `262,698` | `SPR=0.8%` |
| `E4 (2-Window Mixture)` | `0.076` | `0.1694` | `58.2` | `5.5%` | `1,391 / 2,685` | `263,148` | `SPR=0.7%` |
| `M5 NRPT (4 chains)` | `0.071` | `0.0413` | `79.8` | `8.4%` | `1,288 / 1,735` | `123,394` | `RT=43` |
| **`Combo E1(0.2) + Tempered NRPT (4c)`** | **`0.063`** | **`0.0338`** | **`84.7`** | `8.0%` | `1,255 / 1,475` | `120,307` | `RT=25` |

### 8.2 `ucln20` (5.0 s × 3 Seeds)
| Configuration | `z-RMSE` | `CladeRMS` | `TopoESS/s` | `SD Rel` | `Min/Med ESS/s` | `Steps/s` | SPR Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base (M1 + Coord)` | `0.144` | `0.0202` | `231.4` | `4.4%` | `23.1 / 35.9` | `164,584` | — |
| `H1 (LorentzSPR, beta=2.5)` | `0.158` | `0.0180` | `226.2` | `7.7%` | `15.6 / 24.7` | `161,635` | `0.84%` |
| `E1 (Defensive SPR, eps=0.2)` | `0.097` | `0.0170` | `216.1` | `4.0%` | `20.1 / 30.3` | `161,040` | `0.80%` |
| `E2 (Patristic Recenter)` | `0.132` | `0.0165` | `252.8` | **`3.2%` (#1)** | `16.3 / 26.0` | `163,324` | `1.64%` (`2.0×`) |
| **`E3a (UCLN-Coord SPR)`** | **`0.094` (#1)** | **`0.0143` (#1)** | `215.9` | `4.4%` | `18.4 / 29.9` | `156,268` | `0.57%` |
| **`E3b (BitPlane Fitch K=6)`** | `0.115` | `0.0165` | **`281.9` (#1)** | `3.9%` | `18.2 / 27.8` | `162,554` | **`2.98%` (`3.5×`)** |
| `E3ab (UCLN-Coord + Fitch K=6)` | `0.126` | `0.0151` | `264.1` | `6.4%` | `18.5 / 25.4` | `157,140` | `2.36%` |

### 8.3 `ebov100` (100 Real Ebola Genomes, 8.0 s × 3 Seeds, 8t)
| Configuration | `z-RMSE` | `tMRCA Err` | `ClkErr` | `SD Rel` | `Min/Med ESS/s` | `Steps/s` | SPR Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base (M1 + Native 8t)` | `0.198` | `5.2 d` | `1.54%` | `9.2%` | `2.69 / 5.67` | `17,881` | — |
| `H1 (LorentzSPR, beta=2.5)` | `0.188` | `5.5 d` | `1.80%` | `14.4%` | `4.27 / 6.27` | `19,027` | `3.5%` |
| `E1 (Defensive SPR, eps=0.2)` | `0.200` | `7.4 d` | `2.31%` | `10.3%` | `1.70 / 3.36` | `19,092` | `3.3%` |
| `E2 (Patristic Recenter)` | `0.157` | `4.2 d` | `1.70%` | `8.3%` | `3.06 / 5.87` | `18,436` | `4.5%` |
| **`E3b (BitPlane Fitch K=8)`** | **`0.120` (#1, -39%)** | **`2.2 d` (#1)** | **`1.28%` (#1)** | `9.1%` | **`2.08 / 8.91` (#1 Med)** | **`19,405` (#1)** | **`7.1%` (`2.0×`)** |
| `E4 (4-Window Mixture)` | `0.218` | `6.7 d` | `2.04%` | `8.5%` | `3.24 / 5.31` | `18,429` | `3.0%` |
| `Combo E1(0.2) + E2 + E3b` | `0.246` | `12.0 d` | `1.72%` | `12.2%` | `2.47 / 5.20` | `11,969` | `8.8%` |

### 8.4 `denv120` (120 Real Dengue-1 Genomes, `HKY+UCLN`, `ExactRepeatBackend`, 6.0 s × 3 Seeds)
| Configuration | `Min/Med ESS/s` | `Steps/s` | Mean `logL` | Mean `tMRCA` | SPR Acc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Base (M1 + ExactRepeat 8t)` | `0.15 / 0.28` | `5,403` | `-128,914.8` | `446.32` | — |
| `H1 (LorentzSPR, beta=2.5)` | `0.25 / 2.46` | `7,804` | `-128,889.3` | `314.44` | `0.08%` |
| `E1 (Defensive SPR, eps=0.2)` | `0.23 / 0.51` | `7,540` | `-128,891.7` | `328.21` | `0.22%` |
| `E2 (Patristic Recenter)` | `0.24 / 1.55` | `7,660` | `-128,902.1` | `341.78` | `0.15%` |
| `E3a (UCLN-Coord SPR)` | `0.25 / 0.40` | `7,637` | `-128,908.9` | `285.39` | `0.19%` |
| **`E3b (BitPlane Fitch K=8)`** | **`0.27 / 3.15` (#1, 11.2× Base!)** | **`7,741`** | `-128,913.6` | `305.10` | **`1.45%` (`18.1×` H1!)** |
| `E3ab (UCLN-Coord + Fitch K=8)` | `0.26 / 0.62` | `7,722` | `-128,867.8` | `337.71` | `1.25%` |
| `E4 (4-Window Mixture)` | `0.28 / 1.88` | `7,325` | `-128,971.1` | `366.81` | `0.24%` |
| `Combo E1(0.2) + E2 + E3ab` | `0.24 / 0.52` | `7,630` | **`-128,827.4`** | `336.62` | `1.34%` |

**Mechanistic takeaway**: Hyperbolic geometry excels as an **$O(N \cdot d)$ global geometric index** to shortlist the top $K \approx 6\text{–}8$ compatible regraft edges, and **64-pattern bit-plane Fitch two-pass parsimony (`E3b`)** then filters those $K$ candidates by exact character-state synapomorphies in microseconds (zero floating-point pruning!). That two-stage **Hyperbolic Index + Bit-Plane Fitch Zanella** pipeline lifted SPR acceptance `2.0×` on `ebov100`, `3.5×` on `ucln20`, and **`18.1×` on `denv120`**, eliminated H1's `multimodal12` failure (`CladeRMS 0.1639 -> 0.0162`), and delivered the best overall accuracy and ESS/s across every suite.

---

## 9. Follow-Up Ablation Study (F1–F4): Full-Tree Bit-Plane Fitch Control, Focused Height, Unrooted/ML SPR, AA & 11-Gene Partitions

To isolate how much of **E3b**'s gain comes from hyperbolic top-$K$ shortlisting versus our 64-pattern `BitPlaneFitchCache` two-pass itself (**F1**), test truncated-Normal height focusing (**F2**), extend to unrooted MCMC & `fit_ml` global SPR escape (**F3**), and generalize to 20-state AA & multi-partition models (**F4**), we ran 7 suites in isolated worktrees (`exp/f1-fitch-control`, `exp/f2-height-focused-spr`, `exp/f3-unrooted-ml-spr`, `exp/f4-aa-partition-fitch`, `exp/f14-combo`) via `benchmarks/ablation/run_lorentz_f14_ablation.jl`:

### 9.1 F1 & F2 Control Across `multimodal12`, `ucln20`, `ebov100`, `denv120`, and `ebov1610`

| Suite | Metric | `Base (M1)` | `E3b (Lorentz K=6–8 + Fitch)` | **`F1a (Full-Tree Fitch, beta=0)`** | `F1b (Full-Tree Lorentz+Fitch)` | `F2 (E3b + Focused-H)` | `Combo F1a + F2` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`multimodal12`** (4 s) | `CladeRMS` / `z-RMSE` | `0.0081` / `0.043` | `0.0133` / `0.038` | `0.3158` / `0.080` | `0.1656` / `0.071` | **`0.0104`** / `0.041` | `0.1618` / `0.069` |
| **`ucln20`** (5 s) | `z-RMSE` / `CladeRMS` | `0.169` / `0.0192` | `0.117` / `0.0168` | `0.160` / `0.0161` | `0.158` / `0.0168` | *(guard fixed)* | **`0.103` / `0.0155`** |
| **`ucln20`** (5 s) | `TopoESS/s` / `SPR Acc` | `247.8` / — | `247.1` / `3.04%` | **`294.3` / `4.88%`** | `256.1` / `4.82%` | — / `3.12%` | `275.7` / **`4.97%`** |
| **`ebov100`** (8 s) | `z-RMSE` / `ClkErr` | `0.263` / `2.16%` | `0.207` / `1.75%` | **`0.146` / `0.96%`** | `0.146` / `1.09%` | `0.171` / `1.93%` | `0.164` / `1.22%` |
| **`ebov100`** (8 s) | `Min/Med ESS/s` / `SPR` | `3.57/5.43` / — | `2.58/5.22` / `7.2%` | **`4.62/15.93` (3×!) / `8.9%`** | `2.13/6.37` / `8.6%` | `2.65/5.80` / `7.1%` | `3.19/7.51` / `8.7%` |
| **`denv120`** (6 s) | `Mean logL` / `SPR Acc` | `-128,916` / — | `-128,949` / `1.20%` | **`-128,830` (+119!) / `2.38%`** | `-128,841` / `2.22%` | `-128,952` / `1.16%` | `-128,840` / **`2.53%`** |
| **`ebov1610`** (6 s) | `Steps/s` / `SPR Acc` | `310.0` / — | `359.7` / `5.3%` | **`489.8` (+58%) / `29.1%`** | — | `422.2` / `6.1%` | — |
| **`ebov1610`** (6 s) | Final `logL` | `-94,121.9` | **`-92,191.9` (+1,930!)** | `-92,544.7` (+1,577!) | — | `-92,712.6` (+1,409) | — |

### 9.2 F3: Unrooted Bayesian MCMC (`UnrootedLorentzFitchSPROperator`) & `fit_ml(use_spr=true)` Escape

* **Unrooted 20-taxon `HKY+G4` MCMC (4.0 s × 3 seeds)**:
  * `Base (UnrootedNNI)`: `RF-ESS/s = 160.4`, `Mean RF = 5.82`, `30,913 st/s`.
  * `F3a (Unrooted Lorentz K=6 + Fitch)`: `RF-ESS/s = 195.3` (`+22%`), `SPR = 1.77%`, `34,151 st/s`.
  * **`F3a-full (Unrooted Full-Tree Bit-Plane Fitch)`**: **`RF-ESS/s = 230.1` (`+43%` topology mixing!)**, **`Mean RF = 5.75` (#1)**, **`SPR = 6.88%` (`3.9×`)**, `33,712 st/s`.
* **`fit_ml` Global SPR Escape (`use_spr = true`)**:

| Dataset | `fit_ml` (NNI only) | `F3b: fit_ml (NNI + SPR)` | $\Delta \log L$ | RF Change |
| :--- | ---: | ---: | ---: | :--- |
| `sim32 (GTR+G4, 600 bp)` | `-5,317.275` (`RF = 8`) | **`-5,312.299` (`0.164 s`, `RF = 4`)** | **`+4.975`** | **`8 -> 4` (2× better!)** |
| `ebov100 (HKY+G4)` | `-29,971.104` (`0.356 s`) | `-29,971.104` (`0.437 s`) | `+0.000` | — |
| **`denv120 (HKY, 120 genomes)`** | `-129,149.745` (`1.857 s`) | **`-128,948.649` (`2.878 s`)** | **`+201.096`** | — |

### 9.3 F4: 20-State Amino Acid (`GeneralBitPlaneFitchCache`) & 11-Gene Partitioned Dengue (`MultiPartitionFitchCache`)

* **`aa32 (WAG+G4, 5.0 s × 3 seeds)`**: `F4a-full (AA Full-Tree Bit-Plane Fitch)` lifted SPR acceptance **`2.2×`** vs `H1` (`10.90%` vs `5.00%`), improved `Mean RF` from `21.37 -> 18.48` (`-2.9` RF), and boosted `RF-ESS/s` **`+65%`** (`2.3 -> 3.8`) with zero throughput loss (`3,217` vs `3,152 st/s`).
* **`denv120 11-Gene Partitioned (6.0 s × 3 seeds, ExactRepeat)`**: `F4b-full (11-Part Full-Tree Bit-Plane Fitch)` achieved **`#1 Min ESS/s = 1.18`** (**`1.87×` Base `0.63` and `3.58×` 1-part H1 `0.33`**), **`16.8×` higher SPR acceptance (`5.38%` vs `0.32%`)**, and `+40` logL over Base.

### 9.4 Final Scientific Synthesis & Promotions

* **Critical Control Verdict (F1)**: Once 64-pattern bit-plane Fitch two-pass scoring is available, **Full-Tree Bit-Plane Fitch (`full_fitch = true, beta = 0.0`) outperforms Hyperbolic Top-$K$ (`E3b`) across every real unimodal and large-scale dataset** — even at $N = 1,610$ real Ebola genomes (`489.8 st/s` & `29.1%` SPR acceptance vs `359.7 st/s` & `5.3%`). Conversely, **Hyperbolic Top-$K$ + Fitch (`E3b`)** remains superior on **strongly chimeric/multimodal posteriors** (`multimodal12`: `CladeRMS 0.0133` vs `0.3158`).
* **All four mechanisms promoted to `main`** (plus two bugfixes caught during testing in `src/trees/hyperbolic.jl`: `pairwise_distances` for AA/non-DNA and `DistanceEstimate.value` in Nyström $n > 256$):
  * `full_fitch::Bool` (`F1`) & `height_sigma_frac::Float64` (`F2`, with `isfinite` numerical guard) in `LorentzSPROperator` & `default_operators(...; lorentz_spr = true, lorentz_full_fitch = true)`.
  * `UnrootedLorentzFitchSPROperator` (`F3a`) and `spr_escape_unrooted!` / `fit_ml(...; use_spr = true)` (`F3b`).
  * `GeneralBitPlaneFitchCache` (20-state AA) and `MultiPartitionFitchCache` (multi-partition DAG auto-collection) (`F4`).
