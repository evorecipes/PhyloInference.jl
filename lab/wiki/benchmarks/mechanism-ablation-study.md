---
type: Evaluation
title: Algorithmic Mechanism Ablation Study (Isolated & Combined)
description: Controlled git-worktree ablation study isolating six exact-target phylogenetic inference mechanisms from the research specification and evaluating them individually and in combination under equal wall-clock budgets across three benchmark suites.
tags: [benchmarks, ablation, bactrian, coalescent, locally-balanced, delayed-acceptance, nrpt, ccd-sbn]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-11T19:50:00Z" }
sources:
  - id: research-spec
    resource: ../../reviews/PhyloInference_jl_research_and_implementation_spec.md
    title: "PhyloInference.jl Research & Implementation Specification"
  - id: yang-2013
    resource: https://doi.org/10.1073/pnas.1311790110
    title: "Searching for efficient Markov chain Monte Carlo proposal kernels (Bactrian)"
  - id: zanella-2020
    resource: https://doi.org/10.1080/01621459.2019.1585255
    title: "Informed proposals for local MCMC in discrete spaces"
  - id: christen-2005
    resource: https://doi.org/10.1198/106186005X76983
    title: "Markov chain Monte Carlo using an approximation (Delayed Acceptance)"
  - id: syed-2022
    resource: https://academic.oup.com/jrsssb/article/84/2/321/7056147
    title: "Non-reversible parallel tempering: a scalable highly parallel MCMC scheme"
  - id: zhang-2018
    resource: https://arxiv.org/abs/1805.07834
    title: "Generalizing tree probability estimation via Bayesian networks (SBN/CCD)"
---

# Algorithmic Mechanism Ablation Study (Isolated & Combined)

Evaluated on Apple M5 Max (`Julia 1.13.4`) following the empirical discipline in `lab/reviews/PhyloInference_jl_research_and_implementation_spec.md` (§10–11). Each of six exact-target mechanisms was implemented in its own isolated `git worktree` branched from the clean baseline (`main`, commit `97872dc`, `561/561` tests passing), verified for **exact stationary target correctness** before benchmarking, and evaluated **individually and in combination** via `benchmarks/ablation/run_ablation.jl` under strict equal wall-clock budgets (including pilot, surrogate, and adaptation time) across **3 independent random seeds** (`101, 202, 303`).

## 1. Isolated Worktrees & Exactness Verification Gates

| ID | Worktree / Branch | Spec § | Exactness Verification Gate (All Passed) | Tests |
| :--- | :--- | :--- | :--- | ---: |
| **M1** | `exp/bactrian-coord` | §3, §5.1 | Bactrian moments (`mean≈0, var≈1`); `ForwardDiff` exact Jacobian check (`< 1e-11`) for `CoordinatedHeightRateOperator`; zero-drift likelihood invariance (`< 1e-10`); stationary target match on `StrictClock` and `UCLNClock`. | 647/647 |
| **M2** | `exp/collapsed-coal` | §2.3 | Exact marginal quadrature parity (`< 1e-9`) vs $\int_0^\infty p(T\mid N_e)p(N_e)\,dN_e$; exact $O(N\log N)$ analytical height gradient vs FD; MCMC posterior mean/SD parity vs explicit `InverseGamma`. | 578/578 |
| **M3** | `exp/locally-balanced` | §5.2 | Exact 3-topology unrooted enumeration (`< 0.025`) + exact 18-ranked-history rooted 4-taxon enumeration (`max_clade_err = 0.006–0.008`) for both `:parsimony` and `:exact_local` with exact $E(x)/E(y)$ and $Z(x)/Z(y)$. | 572/572 |
| **M4** | `exp/delayed-acceptance` | §5.3 | Deterministic stratified pattern surrogate; zero full & surrogate cache drift (`0.0`); exact Stage-1 + Stage-2 stationary target parity even under coarse 35% surrogate. *(Caught & fixed two bugs during testing: stale `nd.last_dist` after Stage-2 rollback, and greedy top-weight selection dropping transversions.)* | 571/571 |
| **M5** | `exp/nrpt` | §6.1 | Exact 3-topology unrooted enumeration (`< 0.03`) + full rooted `TimeTree` posterior parity; DEO non-reversible swaps; positive cold↔hot round trips; zero shared mutable state across threads. | 572/572 |
| **M6** | `exp/ccd-sbn` | §7.1, §7.4 | Exact normalization $\sum_{\tau \in \mathcal{T}_4} q_{\text{CCD}}(\tau) = 1.000000000000$ across all 15 rooted 4-taxon topologies; `15,000/15,000` sampled density checks (`< 1e-11`) under permuted tip labels; exact defensive MH posterior parity. | 30,568/30,568 |
| **Combo** | `exp/combined` | §11 | Integrated toggleable harness verifying all 6 mechanisms jointly with zero cross-mechanism regression. | 30,703/30,703 |

---

## 2. Suite A — Real-World Large Viral Alignment (`100` Ebola Genomes × `18,996` bp, `463` patterns, 8 Threads)

Model: `HKY85 + G4 + StrictClock + ConstantCoalescent` (`ebov/space-time`, 100 stratified 2014–2015 genomes). Reference posteriors: `600k` BEAST X (`LogNormal` $N_e$: `tMRCA = 2013.948 ± 0.075`, `clock = 0.00096 ± 0.00006`, `kappa = 12.09 ± 1.70`, `alpha = 0.124 ± 0.103`, `Ne = 2.40 ± 0.32`) and `180k` exact `InverseGamma(2, 3)` reference for M2 (`tMRCA = 2013.964 ± 0.076`, `Ne = 2.37 ± 0.33`).

### 2.1 Short Budget (`8.0 s` × 3 seeds)

| Configuration (`ebov100`, 8.0 s, 8t) | z-RMSE | tMRCA (d) | ClkErr% | SD Rel% | Min ESS/s | Med ESS/s | Steps/s | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Base (Standard MH, 8t)** | **0.303** | **4.8 d** | **2.50%** | 28.5% | 1.17 | 1.72 | 17,626 | Control (`LogNormal`) |
| **M1: Bactrian + JointUpDown** | 0.373 | 10.3 d | 2.99% | **16.0%** | **2.29** | **4.37** | **17,794** | **+1.96× / +2.54× ESS/s** |
| **M2: Collapsed Coal (vs IG)** | **0.433** | **14.7 d** | **3.52%** | **24.7%** | 1.47 | **2.67** | 17,597 | **-28% z-RMSE vs Base-IG** |
| Base-IG (Control for M2) | 0.601 | 23.8 d | 5.01% | 25.9% | 1.59 | 2.08 | 17,819 | Exact IG control |
| M3a: LocallyBal (`:parsimony`) | 2.158 | 56.1 d | 16.49% | 109.4% | 0.49 | 0.58 | 10,464 | -41% throughput |
| M3b: LocallyBal (`:exact_loc`) | 1.009 | 28.5 d | 8.78% | 59.2% | 0.81 | 0.95 | 13,681 | -22% throughput |
| M4: DelayedAccept (`25%` pat) | 1.536 | 22.7 d | 21.56% | 27.9% | 0.51 | 2.00 | 11,744 | `S1filt=41%`, net slower |
| M5: NRPT (4 chains × 1t) | 2.943 | 70.4 d | 21.28% | 109.0% | 0.56 | 0.65 | 29,924 | `RT=0` (barrier too high) |
| Base-4Par (4 ind chains × 1t) | 2.095 | 54.1 d | 15.53% | 117.2% | 2.05 | 2.79 | 38,475 | Slow per-chain burn-in |
| M6: CCD/SBN Defensive MH | 0.546 | 12.0 d | 4.79% | 24.1% | 1.34 | 1.75 | 18,272 | **`CCD acc=0.0%`** ($n=100$) |
| Combo `M1 + M2` (vs IG) | 0.574 | 18.2 d | 5.29% | 24.5% | 1.89 | 2.63 | 17,678 | Improves further at 16s |
| Combo `M1 + M2 + M4` | 1.544 | 20.2 d | 23.43% | 35.9% | 0.61 | 1.91 | 12,299 | M4 ruins `M1+M2` |
| Combo `M1 + M3b` | 0.502 | 12.7 d | 3.73% | 45.0% | 0.89 | 1.03 | 13,614 | M3b overhead hurts M1 |

### 2.2 Post-Burn-In Budget (`16.0 s` × 3 seeds)

| Configuration (`ebov100`, 16.0 s, 8t) | z-RMSE | tMRCA (d) | ClkErr% | SD Rel% | Min ESS/s | Med ESS/s | Steps/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (Standard MH, 8t) | 0.131 | **2.7 d** | 0.82% | 10.5% | 2.17 | 3.31 | 17,685 |
| M1: Bactrian + JointUpDown (8t) | 0.187 | 3.1 d | 1.78% | 7.1% | 2.76 | 4.40 | 17,416 |
| **Combo `M1 + M2` (Bactrian + Collapsed)** | **0.093** | 4.0 d | **0.71%** | **4.8%** | **4.39** | **5.74** | 17,307 |

- **Takeaway (Suite A)**: Once past initial 100-taxon topology burn-in (`16 s`), **`M1 + M2` cuts `z-RMSE` by 29% (`0.093`), cuts posterior SD error by 2.2× (`4.8%` vs `10.5%`), and doubles Min ESS/s (`4.39` vs `2.17`)** with zero throughput penalty. Conversely, **M3, M4, M5, and full-tree M6 all hurt or contribute 0% acceptance** at $n = 100 \times 18,996$ bp.

---

## 3. Suite B — Heterochronous Relaxed-Clock Ridge (`20` Taxa × `2,000` bp, `HKY85 + UCLN + Coalescent`, `5.0 s` × 3 seeds)

Exact identical target across all configurations (`Ne ~ InverseGamma(3, 5)`). Reference: 4×100k converged posterior (`root_h = 16.348 ± 3.629`, `ucln_mean = 0.0066 ± 0.0011`, `kappa = 4.36 ± 0.35`, `Ne = 5.36 ± 1.64`).

| Configuration (`ucln20`, 5.0 s) | z-RMSE | SD Rel% | CladeRMS | TopoESS/s | Min ESS/s | Med ESS/s | Steps/s | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Base (Standard MH, 1 chain) | 0.195 | 9.6% | 0.0184 | 213.1 | 9.26 | 16.53 | 142,085 | Control |
| M1a: Bactrian ONLY (no CoordHR) | 0.143 | 6.0% | 0.0169 | 226.8 | 9.64 | 21.40 | 134,637 | Sub-ablation: -27% z-RMSE |
| **M1: Bactrian + CoordHR + UD** | **0.114** | 5.3% | 0.0184 | 219.1 | 25.59 | 40.73 | **146,140** | **-42% z-RMSE, +2.76× MinESS/s** |
| M2: Collapsed Coalescent | 0.197 | 7.1% | 0.0185 | 225.4 | 10.02 | 21.35 | 140,745 | +29% MedESS/s, -26% SD err |
| M3a: LocallyBal (`:parsimony`) | 0.219 | 10.8% | 0.0203 | 209.5 | 9.51 | 16.83 | 117,893 | Worse than Base |
| M3b: LocallyBal (`:exact_loc`) | 0.177 | 9.9% | 0.0199 | 244.8 | 8.60 | 16.62 | 119,638 | +15% TopoESS/s |
| M4: DelayedAccept (`25%` pat) | 1.090 | 20.3% | 0.0381 | 103.1 | 9.45 | 25.32 | 131,619 | `S1filt=66%`, **5.6× worse z-RMSE** |
| Base-4Par (4 ind chains, 4t) | 0.112 | 2.6% | 0.0154 | 659.0 | 33.17 | 60.19 | 480,229 | 4× CPU control |
| M5: NRPT (4 chains, 4t) | 0.243 | 6.2% | 0.0192 | 155.4 | 10.48 | 17.96 | 390,429 | `RT=0` (loses to 4 ind chains) |
| M6: CCD/SBN Defensive MH | 0.162 | 9.2% | 0.0171 | 155.8 | 7.41 | 14.48 | 124,676 | **`CCD acc=0.0%`** ($n=20$) |
| **Combo `M1 + M2`** | 0.136 | 4.6% | 0.0166 | 232.1 | **26.88** | **43.48** | 145,153 | **#1 1-chain ESS/s (+2.90×)** |
| **Combo `M1 + M2 + M3b`** | **0.114** | **3.0%** | **0.0165** | **295.1** | 18.56 | 31.65 | 124,557 | **#1 1-chain Clade/SD/TopoESS** |
| Combo `M1 + M2 + M5` (4t) | 0.150 | 4.2% | 0.0186 | 179.7 | 20.20 | 33.52 | 403,595 | `RT=3`, still trails 4 ind |

- **Takeaway (Suite B)**: **M1 (`Bactrian + CoordinatedHeightRate + JointUpDown`) is transformative for relaxed clocks** — a **single chain** (`z-RMSE = 0.114`) matches **4 parallel baseline chains** (`0.112`) at **4× lower CPU cost**, while running *faster* (`146k` vs `142k` steps/s) because `CoordinatedHeightRateOperator` preserves $t_k r_k$ identically with zero pruning evaluations. Combining **`M1 + M2 + M3b`** yields the best single-chain clade error (`0.0165`), SD accuracy (`3.0%`, 3.2× better than Base), and topology ESS/s (`295.1`, +38%).

---

## 4. Suite C — Conflicting-Signal Bimodal Topology (`12` Taxa × `500` bp, `4.0 s` × 3 seeds)

Chimeric conflicting alignment (260 bp from Topology 1 + 240 bp from Topology 2, 4 uncertain clades in $[0.10, 0.90]$). Exact identical target across all configurations (`Ne ~ InverseGamma(3, 1.5)`). Reference: two independent 6-chain NRPT replicates (`RT = 64`).

| Configuration (`multimodal12`, 4.0 s) | CladeRMS | MaxClErr | TopoESS/s | z-RMSE | Min ESS/s | Med ESS/s | Steps/s | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Base (Standard MH, 1 chain) | 0.0120 | 0.0359 | 49.2 | 0.040 | 428.2 | 437.2 | 234,632 | Control (`uniq=30`) |
| Base-4Par (4 ind chains, 4t) | 0.0422 | 0.1205 | 164.7 | 0.045 | 1,529.1 | 1,572.0 | 838,429 | Stuck in local modes |
| M1: Bactrian + JointUpDown | 0.0188 | 0.0587 | 50.5 | 0.041 | 959.6 | **3,179.0** | 224,398 | **+2.24× / +7.27× ESS/s** |
| M2: Collapsed Coalescent | 0.0185 | 0.0593 | 58.6 | 0.040 | 861.4 | 2,759.1 | 230,569 | **+2.01× / +6.31× ESS/s** |
| M3a: LocallyBal (`:parsimony`) | 0.1240 | 0.3153 | 47.6 | 0.065 | 306.8 | 317.3 | 187,118 | Parsimony bias hurts |
| M3b: LocallyBal (`:exact_loc`) | 0.0229 | 0.0716 | 68.3 | 0.045 | 335.6 | 344.2 | 188,199 | **+39% TopoESS/s**, `u=38` |
| M4: DelayedAccept (`25%` pat) | 0.4061 | 0.9970 | 0.0 | 0.141 | 388.4 | 404.5 | 222,048 | **Topology froze** |
| M5: NRPT (4 chains DEO, 4t) | 0.0163 | 0.0527 | 64.5 | 0.052 | 345.7 | 352.8 | 604,198 | **`RT=71`, 2.6× < 4Par err** |
| M6: CCD/SBN (tuned reuse) | 0.0347 | 0.0912 | **127.5** | 0.046 | 179.5 | 186.4 | 194,948 | `CCD=2.0%`, **+2.59× TopoESS** |
| **Combo `M1 + M3b + M6` (1 chain)** | **0.0084** | **0.0270** | **111.6** | 0.041 | **1,122.9** | 1,705.9 | 155,034 | **#1 OVERALL Clade accuracy!** |
| Combo `M1 + M3b + M5` (4t) | 0.0151 | 0.0478 | 79.4 | 0.051 | 1,112.9 | 1,885.5 | 484,619 | `RT=54`, +61% TopoESS/s |
| Combo `M1 + M2 + M3b + M5` (4t) | 0.0182 | 0.0575 | 87.1 | 0.045 | 1,102.6 | 2,421.4 | 474,114 | `RT=69`, +77% TopoESS/s |

- **Takeaway (Suite C)**: Empirically validates Spec §11's hypothesis on small/medium multimodal trees ($n \le 12$): **`Combo M1 + M3b + M6` (Bactrian + Locally Balanced `:exact_local` + Fixed CCD/SBN defensive independence MH) achieved #1 overall clade accuracy (`CladeRMS = 0.0084`, `MaxClErr = 0.0270`), `+2.27×` TopoESS/s (`111.6`), and `+2.62×` MinESS/s (`1,122.9`)** on a single thread! Meanwhile, **M5 (NRPT)** achieved `71` round trips and **`2.6×` lower clade error** than 4 independent parallel chains (`Base-4Par`), proving NRPT's value specifically when genuine multimodality exists and $K \gtrsim 2\Lambda$.

---

## 5. Final Promotion Verdicts & Engineering Decisions

| Mechanism | Verdict | Production Integration Policy on `main` | Key Evidence |
| :--- | :--- | :--- | :--- |
| **M1: Bactrian + CoordHR + JointUpDown** | **PROMOTE (Default)** | Enabled by default in `default_operators(..., proposal_kernel=:bactrian)` (`:standard` preserved). | Consistent `2.0–7.3×` scalar ESS/s gain across all 3 suites, `-42%` `z-RMSE` on UCLN relaxed clocks, zero throughput cost. |
| **M2: Collapsed Coalescent** | **PROMOTE (Opt-in Prior)** | Exported as `CollapsedConstantCoalescentPrior` & `CollapsedPiecewiseCoalescentPrior` + `rao_blackwell_Ne_summary`. | Synergizes strongly with M1 (`ebov100` 16s #1 `z-RMSE = 0.093`, `2.0×` MinESS/s; `ucln20` #1 `MinESS/s = 26.9`; `multimodal12` `2.0× / 6.3×` ESS/s). |
| **M3b: Locally Balanced (`:exact_local`)** | **PROMOTE (Opt-in)** | Exported as `InformedNarrowExchangeOperator` / `InformedUnrootedNNIOperator` (`locally_balanced=false` default). | `+15–39%` TopoESS/s on $n \le 20$ ambiguous trees; `-22%` throughput hurt at $n = 100$ Ebola. `:parsimony` consistently inferior to `:exact_local`. |
| **M5: NRPT (`sample_nrpt`)** | **PROMOTE (Opt-in Sampler)** | Exported as `sample_nrpt` + `ModelDAG.likelihood_beta`. | `2.6×` lower clade error than 4 independent chains on bimodal `multimodal12` (`RT=71`); `RT=0` on high-barrier unimodal alignments (`ucln20`, `ebov100`). |
| **M6: Rooted CCD/SBN** | **PROMOTE (Opt-in / Small-Tree)** | Exported as `ConditionalCladeDistribution`, `fit_ccd`, `CCDTopologyOperator`. | `M1+M3b+M6` won #1 clade accuracy (`0.0084`) on $n=12$; full-tree height proposal drops to `0.0%` at $n \ge 20$ (future work: subtree-level CCD). |
| **M4: Pattern-Subset Delayed Acceptance** | **REJECT from `main`** | Kept isolated on git branch `exp/delayed-acceptance` (not merged to `main`). | Degraded accuracy and throughput on **all 3 suites** (`ebov100`: `-33%` steps/s, `z-RMSE 0.30→1.54`; `ucln20`: `0.20→1.09`; `multimodal12`: topology froze). Native SIMD incremental pruning is already too fast for 25%-pattern surrogates to pay off. |
