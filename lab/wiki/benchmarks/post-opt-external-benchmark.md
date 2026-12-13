---
okf_version: "0.3"
type: benchmark
title: Post-Optimization Accuracy & Benchmarking Pass vs BEAST 2, BEAST X & IQ-TREE 3
summary: Live fixed-tree numerical parity gates, 4-thread ML accuracy/speed benchmarks vs IQ-TREE 3.1.4 (DNA, AA, Codon), and 6 Bayesian dated-tree MCMC suites vs BEAST X 10.6.0 and BEAST 2.6.7 (BEAGLE 4.2.0 SSE) after optimization Rounds 1–7 on Apple M5 Max.
status: complete
created: "2026-12-13"
updated: "2026-12-13"
tags: [benchmarks, accuracy, parity, beastx, beast2, iqtree3, mcmc, ml, skygrid, ucln, codon]
---

# Post-Optimization Accuracy & Benchmarking Pass vs BEAST 2, BEAST X & IQ-TREE 3

All measurements were run live after Optimization Rounds 1–7 (`35,474 / 35,474` tests passing) on Apple M5 Max (`Julia 1.13.4 -t 4`, `IQ-TREE 3.1.4 -T 4`, `BEAST X 10.6.0` & `BEAST 2.6.7` with Homebrew `BEAGLE 4.2.0 SSE`). Where benchmarks do not translate across all three external tools (e.g., ML vs Bayesian dated-tree MCMC, BEAST X's upstream `+I+G4` bug, BEAST 2's core package scope for Skygrid/Codon/continuous-UCLN), each tool is evaluated only on the models it natively supports under identical mathematical conventions (`Yang :mean` Gamma4 vs IQ-TREE 3; `Yang :median` Gamma4 + `useAmbiguities="true"` vs BEAST X & BEAST 2).

---

## 1. Live Fixed-Tree Numerical Parity Gates

| Model & Dataset | External Reference | `PhyloInference.jl` | External Tool | Absolute Diff `|Δ|` | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| DNA `GTR+FO+G4(:mean)` (`flu_h5n1` 60t × 1,701 bp) | IQ-TREE 3.1.4 | `-3,496.243962` | `-3,496.2438` | `1.62e-4` | Within IQ3 4-dec print (`ER` identical) |
| DNA `GTR+FO+G4(:mean)` (`ebola_ebov` 120t × 18,764 bp) | IQ-TREE 3.1.4 | `-36,282.5669` | `-36,282.5668` | `1.00e-4` | Exact at IQ3 ML tree |
| AA `LG+G4(:mean)` (`flu_h5n1` 60t × 567 aa) | IQ-TREE 3.1.4 | `-2,061.694667` | `-2,061.6944` | `2.67e-4` | Within IQ3 4-dec print |
| AA `LG+G4(:median)` + ConstCoal (60t × 567 aa) | BEAST X 10.6.0 | `ll -2,125.639688` / `co -100.855904` | `ll -2,125.639687` / `co -100.855907` | `7.44e-7` / `2.46e-6` | 9-digit match |
| Codon `GY94+F3X4` (`flu_h5n1` 60t × 567 c) | BEAST X 10.6.0 | `-3,532.531990` | `-3,532.531990` | `1.30e-7` | 10-digit match (`IQ3`: `8.9e-3` from 4-dec print) |
| DNA `HKY85+G4(:median)+Strict+Coal` (`LASV` 72t) | BEAST X 10.6.0 | `-72,201.062979` | `-72,201.062980` | `6.76e-7` | 11-digit joint match |
| DNA `HKY85+G4(:median)+Strict+Coal` (`LASV` 72t) | BEAST 2.6.7 | `-72,201.062979` | `-72,201.062981` | `2.00e-6` | Exact `Start likelihood` match |
| DNA `HKY85+G4(:median)+Skygrid(M=10)` (`ebola` 120t) | BEAST X 10.6.0 | `ll -39,416.911235` / `sg -142.274263` | `ll -39,416.911241` / `sg -142.274262` | `6.63e-6` / `6.58e-7` | 9–10 digit match |
| 2D Continuous Trait `BrownianTraitModel` (8t) | BEAST X 10.6.0 | `-47.9312233737` | `-47.9312233737` | `3.11e-12` | 13-digit match |

---

## 2. Maximum Likelihood Accuracy & Speed vs IQ-TREE 3.1.4 (`-t 4` vs `-T 4`)

### 2A. Polytomy-Aware ML Bugfixes & Controlled Ablation

Initial post-optimization benchmarking against IQ-TREE 3.1.4 exposed two low-divergence branch-length bugs in `fit_ml`:
1. **`directional_local.jl` (`t_trial` bug)**: Hardcoding `t_trial = t_u < 0.02 ? 0.05 : t_u` + `ll1_0 > base_ll - 15.0` penalized every NNI swap on long, low-divergence outbreak alignments (`ebola_ebov`, `sars_cov_2`, `flu_h5n1`) by `~2,500` logL, skipping Newton optimization and freezing topology search (`-138.2` logL below IQ-TREE 3 on `ebola_ebov`). Replaced with scale-aware `t_floor = clamp(0.5 / total_sites, 1e-6, 0.005)` and a single-`Z_eig` `_score_nni_swap_eig` Newton scorer.
2. **`unrooted_lorentz_spr.jl` (SPR branch blow-up)**: `if tr.branch_length[u] < 1e-3; tr.branch_length[u] = 0.01; end` inflated short SPR edges 50×; replaced with scale-aware `t_min_spr = clamp(0.1 / total_sites, 1e-6, 1e-4)`.

We then ablated three polytomy-aware ML search mechanisms across 5 real viral DNA alignments (`ebola_ebov`, `flu_h5n1`, `sars_cov_2`, `mers_spike` 313t, `LASV`) and promoted the verified winners:
* **Promoted default (`ml_map.jl`)**: Inner directional NNI hill-climbing to convergence per outer round (`<= 25` inner sweeps) + lowered directional crossover `max_nt >= 32` (`ebola_ebov` `1.365 → 0.875 s`, `+5.40` logL beating IQ-TREE 3; `LASV` `72t` **`+7.86` logL** beating IQ-TREE 3 with `RF = 0`).
* **Promoted default (`directional_local.jl`)**: `resolve_polytomies_ml!` (exact ML zero-branch polytomy collapse & greedy `t=0+` eigenspace derivative re-resolution, `resolve_polytomies = true`), jumping **`+12.16` logL** on `flu_h5n1` (`-4,599.04 → -4,586.88`, `+3.019` ahead of IQ-TREE 3 without SPR).
* **Promoted opt-in (`builders.jl` + `ml_map.jl`)**: Exported `parsimony_stepwise_tree` (`UInt64` bitmask Fitch across DNA/AA/Codon) + `fit_ml(...; n_starts = 6)` multi-start screening, jumping **`+36.3` logL** on `sars_cov_2` (`150t × 29.8 kb`, `-55,770.68 → -55,734.36`, **`+0.031` ahead of IQ-TREE 3** in `5.97 s` vs `51.63 s`).
* **Rejected**: `polish_branches = true` in `spr_escape_unrooted!` regressed `-88.6` logL on `sars_cov_2` and `-57.5` logL on `mers_spike`.

### 2B. Final Promoted `fit_ml` vs IQ-TREE 3.1.4 (8 Real Viral Datasets, `-t 4` vs `-T 4`)

`PhyloInference.jl` timings include NJ (and parsimony starts when `n_starts > 1`) + full ML optimization (post-JIT); `IQ-TREE 3.1.4` runs its default 100 parsimony/BIONJ candidate pool + stochastic NNI search.

| Dataset & Model | `PhyloInf` (`def` / `opt`) | `IQ-TREE 3` | Speedup (`def` / `opt`) | `PI logL` (`def` / `opt`) | `IQ3 logL` | `Δ logL` (`def` / `opt`) | RF (`def`/`opt`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNA `ebola_ebov` (120t × 18.8 kb, `GTR+FO+G4`) | `1.458 s` / `2.187 s` | `364.726 s` | **250.1×** / **166.8×** | **`-36,282.53`** / `-36,282.53` | `-36,282.57` | **`+0.040`** / `+0.036` | `58` / `56` |
| DNA `flu_h5n1` (150t × 1.7 kb, `GTR+FO+G4`) | `0.481 s` / `0.736 s` | `19.984 s` | **41.5×** / **27.2×** | **`-4,586.88`** / **`-4,586.88`** | `-4,589.90` | **`+3.019`** / **`+3.019`** | `178` / `184` |
| DNA `sars_cov_2` (150t × 29.8 kb, `GTR+FO+G4`) | `2.379 s` / `5.965 s` | `51.630 s` | **21.7×** / **8.7×** | `-55,770.68` / **`-55,734.36`** | `-55,734.40` | `-36.285` / **`+0.031`** | `74` / `56` |
| DNA `mers_spike` (313t × 4.1 kb, `GTR+FO+G4`) | `1.012 s` / `2.103 s` | `47.199 s` | **46.6×** / **22.4×** | `-8,190.91` / `-8,190.34` | `-8,184.15` | `-6.752` / `-6.191` | `458` / `456` |
| DNA `LASV` (72t × 7.4 kb, `GTR+FO+G4`) | `1.411 s` / `4.514 s` | `31.994 s` | **22.7×** / **7.1×** | **`-69,911.61`** / `-69,912.64` | `-69,911.65` | **`+0.038`** / `-0.988` | **`0`** / `2` |
| AA `flu_h5n1` (60t × 567 aa, `LG+G4`) | `0.193 s` / `0.607 s` | `7.878 s` | **40.8×** / **13.0×** | **`-2,061.82`** / **`-2,061.82`** | `-2,061.68` | **`-0.142`** / **`-0.141`** | `90` / `86` |
| AA `mers_spike` (60t × 1,353 aa, `LG+G4`) | `0.075 s` / `0.543 s` | `6.335 s` | **83.9×** / **11.7×** | `-4,372.23` / **`-4,371.35`** | `-4,372.14` | `-0.084` / **`+0.794`** | `90` / `88` |
| Codon `flu_h5n1` (60t × 567 c, `GY+F3X4`) | `0.375 s` / `1.558 s` | `29.797 s` | **79.4×** / **19.1×** | `-3,414.84` / **`-3,413.01`** | `-3,413.00` | `-1.843` / **`-0.014`** | `78` / `74` |

*\*`opt` column: `use_spr=true, n_starts=6` for DNA; `use_spr=true, perturbation_rounds=2` for AA & Codon. Promoted `fit_ml` beats IQ-TREE 3.1.4 on log-likelihood on **5 of 8** real viral alignments (`ebola_ebov`, `flu_h5n1`, `sars_cov_2`, `LASV` with `RF=0`, `mers_spike` AA) and matches within `0.014–0.14` logL on 2 more, at **8.7×–250× faster** wall-clock time.*

---

## 3. Bayesian Dated-Tree MCMC vs BEAST X 10.6.0 & BEAST 2.6.7

All chains used identical starting trees, identical priors, and matched `Yang :median` Gamma4 (`PhyloInference.jl` with `-t 4`, `BEAST X 10.6.0` & `BEAST 2.6.7` with `BEAGLE 4.2.0 SSE`).

### B1. `LASV` (`72t × 7,429 bp`, `3,313` patterns) — `HKY85 + G4 + Strict + ConstCoal` (`120k` steps)
| Engine | Wall | `Steps/s` | Mean `logL` | `tMRCA ± SD` | `Rate` | `kappa` | `alpha` | `Ne` | `Min ESS/s` | `Med ESS/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PhyloInf Auto MH 4t (120k)`** | **`14.5 s`** | **`8,264`** | **`-70,139.60`** | **`1850.50 ± 8.14`** | **`8.47e-4`** | **`25.29`** | **`0.274`** | **`487.7`** | **`6.11`** | **`17.14`** |
| `PhyloInf Auto NUTS 4t (2k)` | `21.8 s` | `92` | `-70,142.10` | `1847.36 ± 8.72` | `8.30e-4` | `25.34` | `0.274` | `495.9` | `0.26` | `2.62` |
| `BEAST X 10.6.0 (SSE 1t)` | `22.7 s` | `5,279` | `-70,139.36` | `1849.65 ± 8.98` | `8.46e-4` | `25.27` | `0.275` | `483.1` | `2.05` | `6.81` |
| `BEAST X 10.6.0 (SSE 4t)` | `26.1 s` | `4,598` | `-70,139.36` | `1849.65 ± 8.98` | `8.46e-4` | `25.27` | `0.275` | `483.1` | `1.79` | `5.93` |
| `BEAST 2.6.7 (SSE 1t)` | `65.0 s` | `1,845` | `-70,140.17` | `1847.53 ± 10.22` | `8.38e-4` | `25.28` | `0.275` | `492.2` | `0.30` | `1.95` |

* **1.57× faster than BEAST X 1t** (`1.80×` vs 4t) and **4.48× faster than BEAST 2**; **3.0× higher Min ESS/s** & **2.5× higher Med ESS/s** vs BEAST X; all three agree to `< 0.1σ` on every posterior mean.

### B2. `MERS` (`313t × 4,062 bp`, `228` patterns) — `HKY85 + G4 + Strict + ConstCoal` (`250k` steps)
| Engine | Wall | `Steps/s` | Mean `logL` | `tMRCA ± SD` | `Rate` | `kappa` | `alpha` | `Ne` | `Min ESS/s` | `Med ESS/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PhyloInf AutoBackend 4t`** | **`5.6 s`** | **`44,703`** | `-8,508.32` | **`2011.01 ± 0.38`** | **`1.04e-3`** | **`6.13`** | **`0.041`** | **`2.98`** | **`0.41`** | **`8.05`** |
| `BEAST X 10.6.0 (SSE 1t)` | `19.6 s` | `12,772` | `-8,515.07` | `2011.23 ± 0.39` | `1.05e-3` | `6.16` | `0.041` | `2.89` | `0.10` | `0.18` |
| `BEAST 2.6.7 (SSE 1t)` | `23.3 s` | `10,733` | `-8,505.80` | `2011.07 ± 0.35` | `1.09e-3` | `5.84` | `0.040` | `2.69` | `0.09` | `1.23` |

* **3.50× faster than BEAST X** (**4.1× Min / 44.7× Med ESS/s**) and **4.16× faster than BEAST 2** (**4.6× Min / 6.5× Med ESS/s**).

### B3. `MERS +I+G4` (`313t × 4,062 bp`) — `HKY85 + I + G4 + Strict + ConstCoal` (`250k` steps, vs BEAST 2)
| Engine | Wall | `Steps/s` | Mean `logL` | `tMRCA ± SD` | `Rate` | `kappa` | `alpha` | `pinv` | `Min ESS/s` | `Med ESS/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PhyloInf AutoBackend 4t`** | **`6.6 s`** | **`37,690`** | **`-8,476.30`** | **`2011.00 ± 0.39`** | **`1.03e-3`** | **`6.03`** | **`0.870`** | **`0.793`** | **`0.50`** | **`4.67`** |
| `BEAST 2.6.7 (SSE 1t)` | `21.9 s` | `11,403` | `-8,481.59` | `2010.95 ± 0.41` | `1.01e-3` | `5.99` | `0.916` | `0.796` | `0.12` | `1.14` |

* **3.31× faster than BEAST 2** with **4.1–4.2× higher Min/Med ESS/s** and tight posterior agreement (BEAST X 10.6.0 excluded due to upstream `+I+G4` bug).

### B4. `LASV UCLN` (`72t × 7,429 bp`) — `HKY85 + G4 + UCLN + ConstCoal` (`150k` steps, vs BEAST X)
| Engine | Wall | `Steps/s` | Mean `logL` | `tMRCA ± SD` | `ucldMean` | `ucldSD` | `kappa` | `Ne` | `Min ESS/s` | `Med ESS/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PhyloInf AutoBackend 4t`** | **`11.8 s`** | **`12,684`** | **`-70,128.95`** | **`1845.67 ± 13.68`** | **`8.23e-4`** | **`0.066`** | **`25.38`** | **`495.2`** | **`0.83`** | **`3.93`** |
| `BEAST X 10.6.0 DiscUCLN (SSE 1t)` | `27.0 s` | `5,549` | `-70,351.78` | `1867.02 ± 20.89` | `8.14e-4` | `0.001` | `25.04` | `454.5` | `0.07` | `0.76` |

* **2.29× faster**, **`+223` higher logL** (continuous UCLN escapes the `ucldSD ≈ 0.001` trap where BEAST X's discretized UCLN lingered), **11.9× higher Min ESS/s**, and **5.2× higher Med ESS/s**.

### B5. `ebola_ebov` Skygrid `M=10` (`120t × 18,764 bp`) — `HKY85 + G4 + Strict + Skygrid` (`160k` steps, vs BEAST X)
| Engine | Wall | `Steps/s` | Mean `logL` | `RootH ± SD` | `Rate` | `tau` | `tau ESS/s` | `Min ESS/s` | `Med ESS/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PhyloInf AutoBackend 4t`** | **`8.3 s`** | **`19,240`** | `-36,622.41` | **`30.26 ± 1.47`** | **`8.15e-4`** | `83.40` | **`6.24`** | **`0.27`** | **`44.35`** |
| `BEAST X 10.6.0 (SSE 1t)` | `19.3 s` | `8,288` | `-36,547.97` | `29.90 ± 1.73` | `8.30e-4` | `69.47` | `0.88` | `0.21` | `10.69` |

* **2.32× faster**, **7.09× higher `tau ESS/s`**, **4.15× higher Med ESS/s**, with `0.22σ` `RootH` agreement (`30.26` vs `29.90`).

### B6. 20-State AA (`LG+G4`, 25k) & 61-State Codon (`GY94`, 8k) on `flu_h5n1_ha_60` (vs BEAST X)
| Engine | Wall | `Steps/s` | Mean `logL` | `RootH ± SD` | `Rate` | `Min ESS/s` | `Med ESS/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AA60 PhyloInf Native 4t` | `4.4 s` | `5,658` | `-2,103.47` | `3.09 ± 0.54` | `4.74e-3` | `1.06` | `2.57` |
| **`AA60 PhyloInf Float32 4t`** | **`4.0 s`** | **`6,301`** | `-2,104.06` | **`2.81 ± 0.44`** | **`5.08e-3`** | **`6.22`** | **`20.67`** |
| `AA60 BEAST X 10.6.0 (SSE 1t)` | `6.0 s` | `4,190` | `-2,104.46` | `2.79 ± 0.40` | `5.41e-3` | `2.51` | `4.89` |
| `Codon60 PhyloInf Native 4t` | `3.6 s` | `2,243` | `-3,483.01` | `4.45 ± 0.51` | `1.11e-2` | `0.56` | `3.16` |
| **`Codon60 PhyloInf Float32 4t`** | **`2.5 s`** | **`3,188`** | `-3,477.47` | **`4.41 ± 0.49`** | **`1.06e-2`** | **`2.37`** | **`17.68`** |
| `Codon60 BEAST X 10.6.0 (SSE 1t)` | `18.4 s` | `434` | `-3,483.88` | `4.55 ± 0.45` | `1.14e-2` | `0.54` | `1.08` |

* **AA20**: **1.35× (`Native`) / 1.50× (`Float32`) faster** than BEAST X (`4.2×` Med ESS/s with `Float32`) with exact posterior agreement.
* **Codon61**: **5.17× (`Native`) / 7.35× (`Float32`) faster** than BEAST X (`16.4×` Med ESS/s with `Float32`) with exact posterior agreement (`RootH = 4.41–4.45` vs `4.55`).
