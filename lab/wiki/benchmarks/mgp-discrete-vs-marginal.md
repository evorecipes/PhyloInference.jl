---
okf_version: "0.3"
type: benchmark
title: "MGP Exact-Jump Benchmarks: Discrete vs. Marginal Multi-Deme Particle Filtering"
summary: Head-to-head benchmarks of Phylodynamics.jl / PhyloInference.jl lineage_mode = :discrete (exact King-Lin-Ionides) vs. :marginal (Boyen-Koller RB-PF) under mode = :exact_jump across an exact N=6 SEIR matrix-exponential oracle, stiff-sigma (E -> 0) profile, serial SEIR scaling (n=12-59, N=100-1000), homochronous collapse, and joint sequence+tree+SEIR delayed-acceptance MCMC.
status: complete
created: "2026-12-15"
updated: "2026-12-15"
tags: [benchmarks, phylodynamics, mgp, boyen-koller, particle-filter, seir, mcmc, vignette]
---

# MGP Exact-Jump Benchmarks: Discrete vs. Marginal Multi-Deme Particle Filtering

Head-to-head evaluation of `lineage_mode = :discrete` (strictly exact King–Lin–Ionides discrete one-hot lineage tracking, introduced in `Phylodynamics v0.2.1` / `PhyloInference v0.3.1`) vs. `lineage_mode = :marginal` (Boyen–Koller assumed-density marginal-lineage Rao–Blackwellized PF with exact $O(\ell \cdot \text{cap})$ Poisson-binomial prefix–suffix DP), holding `mode = :exact_jump` constant for both. Reproduced in executable Quarto Vignette 10 (`vignettes/10_discrete_vs_marginal_mgp/10_discrete_vs_marginal_mgp.qmd` & `.md`).

## 1. Exact Small-$N$ SEIR Matrix-Exponential Oracle ($N = 6, m = 2, \ell = 2$)

Exact generator matrix-exponential ground truth: $\log L_{\text{exact}} = -2.485373$ (`Np = 1024`, 100 replicates):

| Mode | `mean(L̂ / L)` ± SE | `z`-score | `Δ log L` | `SD(log L̂)` | Time / eval |
|---|---:|---:|---:|---:|---:|
| `:marginal` | `1.03734 ± 0.00393` | `+9.49σ` | `+0.03666` | `0.0378` | `1.17 ms` |
| **`:discrete`** | **`1.00048 ± 0.01395`** | **`+0.03σ`** | **`+0.00048`** | `0.1298` | **`0.39 ms`** (`3.0×` faster) |

## 2. Stiff-$\sigma$ ($E \to 0$) Boyen–Koller Boundary (Serial SEIR, $N = 80, n = 13$ tips)

Exact Gillespie serially sampled SEIR tree drawn at true $(\beta = 1.6, \sigma = 0.6, \gamma = 0.35, \chi = 0.20, t_f = 10.0)$, `Np = 512`, 16 replicates per $\sigma$ (zero particle failures in both modes):

| $\sigma$ | `:marginal` `lme` (SD) | `:discrete` `lme` (SD) | Bias (`marg − disc`) |
|---:|---:|---:|---:|
| `0.3` | `-42.12 (0.58)` | `-40.45 (1.16)` | `-1.67` |
| **`0.6` (truth)** | `-40.14 (0.54)` | **`-39.09 (1.08)`** (peak) | `-1.05` |
| `1.5` | `-38.17 (0.42)` | `-41.48 (1.48)` | `+3.31` |
| `4.0` | `-26.59 (0.66)` | `-44.68 (5.06)` | `+18.09` |
| `10.0` | `-19.76 (1.95)` | `-49.89 (5.24)` | `+30.14` |
| `25.0` | **`-17.11 (2.79)`** (false peak) | `-50.43 (4.20)` | **`+33.31`** |
| `50.0` | `-18.09 (3.88)` | `-48.13 (4.39)` | `+30.04` |

This directly reproduces the Boyen–Koller $E \to 0$ boundary analyzed in Paper 3 (`PhyloPapers.jl/papers/03_stochastic_phylodynamics/manuscript/manuscript.qmd`, lines 105, 411, 448).

## 3. Scaling Across Tree Size $n$ and Population Size $N$ (Realistic Populated SEIR, $\sigma = 0.6$)

Serially sampled SEIR trees (16–20 replicates per setting, zero failures in both modes; net efficiency $\text{Eff} = 1 / (\mathrm{Var}(\log \hat L) \cdot t_{\text{eval}})$):

| $N$ | $n$ | `Np` | `:marginal` `lme` / `SD` / `ms` / `surv` | `:discrete` `lme` / `SD` / `ms` / `surv` | `Eff(m / d)` |
|---:|---:|---:|---|---|---:|
| `100` | `12` | `256` | `-35.53` / `0.36` / `3.9 ms` / `0.962` | `-34.66` / `1.11` / `1.6 ms` / `0.619` | `3.9×` |
| `250` | `19` | `256` | `-58.06` / `0.56` / `10.1 ms` / `0.957` | `-56.74` / `1.86` / `4.2 ms` / `0.612` | `4.4×` |
| `500` | `38` | `256` | `-121.36` / `0.78` / `48.9 ms` / `0.966` | `-119.17` / `2.94` / `11.8 ms` / `0.576` | `3.4×` |
| `1000` | `59` | `256` | `-195.60` / `0.62` / `123.0 ms` / `0.971` | `-197.16` / `5.90` / `28.6 ms` / `0.584` | `20.9×` |
| `1000` | `59` | `1024` | `-195.08` / `0.67` / `513.0 ms` / `0.970` | `-194.59` / `2.43` / `98.2 ms` / `0.543` | `2.5×` |

- **Per-particle speed**: `:discrete` is `2.3×–5.2×` faster per particle than `:marginal` ($O(\ell)$ integer counts vs. $O(\ell \cdot \text{cap})$ Poisson-binomial DP).
- **Variance & efficiency**: In populated serial trees, `:marginal` yields `3×–10×` lower `SD(log L̂)` and `2.5×–20.9×` higher net statistical efficiency while agreeing closely in mean log-likelihood (`-195.08` vs `-194.59` at `N=1000, n=59`).
- **Homochronous (contemporaneous) collapse**: On a 30-tip $N = 2{,}000$ homochronous `ReMASTERStepper` tree (all 30 tips sampled simultaneously at $t_f$), `:discrete` collapsed (`0/20` surviving runs even at `Np = 4096`) because every particle must place all 30 tips in $I$ at $t_f$, whereas `:marginal` survived at `98.8%` with `Np = 256`.

## 4. End-to-End Joint Sequence + Tree + SEIR MCMC (`sample_mgp_mcmc`)

400-site `HKY85(κ=2.8) + StrictClock(r=0.04)` alignment on the simulated 13-tip $N = 80$ serial SEIR tree (true $\beta = 1.6, \sigma = 0.6, \text{orig} = 10.0, \text{root\_height} = 9.20$), broad $\sigma \sim \mathrm{LogNormal}(\log 0.8, 1.0)$ prior, `K = 3`, `1,600` outer iterations (`400` burn-in, `thin = 3`), post-JIT wall-clock timings:

| Metric / Parameter (Truth) | `:marginal` (`Np = 256`) | `:discrete` (`Np = 512`) |
|---|---:|---:|
| Wall time | `8.5 s` | **`4.4 s`** (`1.9×` faster at 2× `Np`) |
| Stage-2 acceptance | `17.2% (112/653)` | **`37.6% (245/652)`** |
| $\sigma$ (`0.60`) | `18.86 ± 11.11` (`31×` upward bias) | **`0.816 ± 0.290`** (`R̂ = 1.01`) |
| $\beta$ (`1.60`) | `1.459 ± 0.144` | **`1.727 ± 0.313`** (`R̂ = 1.00`) |
| `orig` (`10.00`) | `10.459 ± 0.490` | **`9.738 ± 0.261`** (`R̂ = 1.12`) |
| `rate` (`0.0400`) | `0.0369 ± 0.0018` | **`0.0398 ± 0.0020`** (`R̂ = 1.07`) |
| `tree.root_height` (`9.20`) | `9.522 ± 0.257` | **`9.193 ± 0.121`** |

## 5. Four-Hole Upgrade (`Phylodynamics v0.3.0` / `PhyloInference v0.4.0`): `:adaptive`, Survival-Guided `:discrete`, and $m = 3$ SEEIR Oracle

Updated benchmarks in Vignette 10 (`10_discrete_vs_marginal_mgp.qmd` & `.md`) and standalone $m = 3$ oracle validation:

- **Exact $m = 2$ SEIR ($N = 6$, `Np = 1024`, 80 reps, $\log L_{\text{exact}} = -2.485373$)**:
  - `:discrete` (`dgs = 0`): `mean(L̂/L) = 0.9730 ± 0.0225` (`z = -1.20`), `SD = 0.1864`, `0.43 ms`
  - **`:discrete` (`dgs = 1.0`, default)** & **`:adaptive` (`C = 4`)**: **`mean(L̂/L) = 1.0132 ± 0.0195` (`z = +0.67`)**, **`SD = 0.1566`**, `0.54–0.62 ms`
- **Exact $m = 3$ SEEIR ($S \to E_1 \to E_2 \to I \to R$, $N = 5$, `Np = 1024`, 60 reps, $\log L_{\text{exact}} = -4.287186$)**:
  - `:discrete` (`dgs = 0`): `-4.28630` (`z = +0.03`), `SD = 0.1879`
  - **`:discrete` (`dgs = 1.0`)** & **`:adaptive` (`C = 4`)**: **`-4.30131` (`z = -0.84`)**, **`SD = 0.1241`** (`1.51×` lower SD)
  - `:marginal` (exact trinomial DP, `0/200` mismatches vs. $3^\ell$ enumeration, error `< 6.5e-15`): `-4.19293` (`+0.094` small-$N$ BK bias)
- **Stiff-$\sigma$ boundary ($N = 80, n = 13, N_p = 512$)**:
  - At $\sigma = 0.6$ (truth): `:adaptive(:exact_jump) = -39.37 (0.68)`, `:adaptive(:hybrid) = -39.38 (0.68)` vs `:marginal = -40.28 (0.39)`.
  - At $\sigma = 25.0$: `:marginal = -18.53` (`+32.6` bias), while **`:adaptive(:exact_jump) = -52.28`**, **`:adaptive(:hybrid) = -52.28`**, and **`:discrete = -51.09`** completely eliminate the Boyen–Koller false peak.
- **Populated serial scaling ($N = 1{,}000, n = 59, N_p = 1{,}024$)**:
  - `:marginal(:exact_jump)`: `SD = 0.62`, `571.3 ms`
  - `:discrete(:exact_jump)`: `SD = 2.75`, `223.5 ms`
  - **`:adaptive(:exact_jump)`**: **`SD = 0.50`**, `645.2 ms`
  - **`:adaptive(:hybrid)`**: **`SD = 0.41`**, **`243.3 ms`** (**`41.3×`** higher net efficiency than `:discrete` and **`5.4×`** higher than `:marginal`)
- **30-tip $N = 2{,}000$ homochronous rescue (`Np = 256`, 8 reps)**:
  - `:discrete(dgs = 0)`: `0/8` finite; `:discrete(dgs = 1.0)`: `1/8` finite (`surv = 0.102`)
  - **`:adaptive(:exact_jump)`**: **`8/8` finite** (`surv = 0.972`, `SD = 2.72` vs `:marginal` `SD = 5.63`)
  - **`:adaptive(:hybrid)`**: **`8/8` finite** (`surv = 0.970`)
- **Joint free-$\sigma$ SEIR DA MCMC (Vignette 10, `guide_mode = :backward` default, `1,600` iters)**:
  - `:marginal` (`Np = 256`): `12.0 s`, `Stage-2 acc = 1.7%`, $\hat{\sigma} = 19.68$ (trapped in BK peak), `root_height = 9.69`
  - `:discrete` (`Np = 512`): `9.8 s`, `Stage-2 acc = 25.3%`, **$\hat{\sigma} = 0.651 \pm 0.257$**, `orig = 10.03 ± 0.40`, `root_height = 9.35`
  - **`:adaptive` (`Np = 256`)**: **`5.3 s`** (`2.3×` faster than `:marginal`), **`Stage-2 acc = 28.9%`**, **$\hat{\sigma} = 0.507 \pm 0.339$**, `rate = 0.0392`, **`root_height = 9.25`** (true `9.20`)
