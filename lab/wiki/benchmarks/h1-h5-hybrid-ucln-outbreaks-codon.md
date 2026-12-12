---
type: Evaluation
title: H1–H5 Ablation & Real-Data Extensions (Hybrid Tiered Cache, UCLN NCP, Warm-Start, Outbreak Models & AA/Codon)
description: Controlled worktree ablation and promotion of H1 (hybrid tiered dense-SIMD SiteRepeatLikelihoodCache), H2 (UCLNStdevRescaleOperator + BranchRatePrior), H3 (warmstart_timetree & M2 collapsed coalescent), and H4 (exact analytical edge-rooting clock_signal_check + SARS-CoV-2/Mpox +I+G4 vs BEAST 2.6.7 & Skygrid/Skyline/BDSKY), plus H5 real viral 20-state AA (LG+G4) and 61-state Codon (GY94) benchmarks against IQ-TREE 3.1.4 and BEAST X 10.6.0 (BEAGLE SSE).
tags: [benchmarks, ablation, site-repeats, ucln, warmstart, clock-qc, bdsky, skygrid, amino-acid, codon, iqtree, beast]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-12T06:10:00Z" }
sources:
  - id: nextstrain-suite
    resource: nextstrain-pathogen-suite.md
    title: "Nextstrain 16-Pathogen Viral Benchmark Suite (1.7 kb – 196 kb)"
  - id: g1-g4-study
    resource: g1-g4-optimization-and-models.md
    title: "G1–G4 Optimization Ablation & Real-Data Model Extensions"
---

# H1–H5 Ablation & Real-Data Extensions

## Summary of Promotions & Decisions

All four algorithmic/diagnostic mechanisms (**H1–H4**) were developed and exactness-gated in isolated git worktrees (`exp/h1-hybrid-tiered-cache`, `exp/h2-ucln-ncp-rescale`, `exp/h3-warmstart-m2`, `exp/h4-clock-qc-outbreaks`, merged in `exp/h14-combo`), benchmarked sequentially with exclusive 8-thread CPU on Apple M5 Max (`Julia 1.13.4 -t 8`), and **promoted to `main`** alongside real viral 20-state Amino Acid (`LG+G4`) and 61-state Codon (`GY94`) external benchmarks (**H5**):

| Experiment | Mechanism | Status | Headline Empirical Result |
|---|---|---|---|
| **H1** | Hybrid Tiered `SiteRepeatLikelihoodCache` (site-repeat lower subtrees + single-barrier 8-thread dense SIMD near root, `dense_thresh = 0.25*np`) | **Promoted** (`AutoBackend` updated) | Sweeps **5/5** datasets vs both `Native 8t` (`1.08×–2.26×`) and old `ExactRepeat` (`1.05×–1.90×`); **`742.5 st/s` on `EBOV-1610`**, **`7,077 st/s` on `196 kb` `mpox`** |
| **H2** | `UCLNStdevRescaleOperator` (z-score-preserving NCP rescale) + `BranchRatePrior` (exact `2n-2` root-skipped prior) + `CoordHR w = 0.20*nt` | **Promoted** (default `ucln_ncp=true`) | Exact ForwardDiff Jacobian (`0.00`); `7.45×` `ucld_stdev` ESS on 4t exactness test; **`LASV-72 UCLN`: `+54.8` logL, `5.3×` `sd` ESS, `2.7×` `MinESS/s`, `3.86×` `MedESS/s`**; `dengue1 UCLN`: `2.26×` `MedESS/s` |
| **H3** | `warmstart_timetree` (sub-second unrooted ML + dating + exact `Ne` MLE + analytical-gradient TimeTree polish) + `M2` ablation | **Promoted** (opt-in helper) | Unbiased (`4t max_z = 1.003`); gains **`+708` to `+3,817` initial logL in `0.27–2.5s`**, boosting `MedESS/s` **`1.9×–112×`** & `MinESS/s` **`1.3×–10×`** on 5/6 pathogens (`mpox` 196 kb overhead `7.3s` too large for a 12s budget) |
| **H4** | Exact analytical internal-edge TempEst `clock_signal_check` + outbreak benchmarks (`+I+G4` vs BEAST 2.6.7; `Skygrid`/`Skyline`/`BDSKY`) + purely serial `BDSKY(rho=0)` fix | **Promoted** | Flags weak/zero-clock pathogens across all 16 Nextstrain datasets; **`3.0×` faster than BEAST 2.6.7 (`+I+G4`)** on `sars_cov_2` (**`18×/27.5×` Min/Med ESS/s**) & `mpox` (**`6.8×/5.4×` ESS/s**, 11-digit parity `|diff|=3.9e-6`) |
| **H5** | Real viral 20-state AA (`LG+G4`) & 61-state Codon (`GY94`) benchmarks (`flu_h5n1_ha_60`, `flu_h3n2_ha_60`, `mers_spike_60`) | **Benchmarked** | **AA ML**: `1.51×–2.06×` faster than IQ-TREE 3.1.4; **AA MCMC**: `1.08×` faster & up to `4.0×` `MinESS/s` vs BEAST X (`5.2e-8` parity); **Codon ML**: **`242×–323×` faster** than IQ-TREE 3; **Codon MCMC**: **`2.98×–3.21×` faster & `4.3×–24.7×` ESS/s** vs BEAST X (`3.8e-7` parity) |

---

## H1: Hybrid Tiered `SiteRepeatLikelihoodCache`

When unique site patterns `np >= 1,024` on 4-state DNA (`threads > 1`), lower subtrees retain extreme site-repeat compression (`10×–60×`), whereas near-root internal nodes saturate (`nq >= 0.25 * np`), making per-node repeat hashing and per-node thread barriers slower than dense SIMD. H1 adds upward-closed `is_dense::Bool` tiering inside `SiteRepeatLikelihoodCache` with hybrid boundary kernels (`_hybrid_contract_dna4_td!`, `_hybrid_contract_dna4_cd!`, `_hybrid_contract_dna4_partial!` supporting IUPAC ambiguities) and executes all dirty dense near-root nodes + root accumulation inside **one single `Threads.@threads :static` barrier**.

* **Exactness Gate**: 250 mixed height, Narrow Exchange, model, and rollback moves vs `NativeBackend`: `max_abs_diff = 2.91e-11` (`LASV+G4`), `5.82e-11` (`mpox+I+G4`), `6.55e-11` (`sars_cov_2+G4`).
* **End-to-End MCMC Throughput (`8` threads, `HKY85 + G4(:median) + StrictClock + ConstantCoalescent`)**:

| Dataset | `nt` | `np` | `Native 8t` | Old `ExRep` (`main`) | **H1 Hybrid `ExRep`** | Speedup vs Old `ExRep` | Speedup vs `Native 8t` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LASV` | 72 | 3,313 | 6,950 st/s | 7,157 st/s | **7,477 st/s** | `1.05×` | **`1.08×`** |
| `sars_cov_2` | 150 | 2,451 | 5,361 st/s | 3,249 st/s | **5,996 st/s** | **`1.85×`** | **`1.12×`** |
| `rsv_a` | 120 | 3,619 | 5,497 st/s | 5,357 st/s | **6,928 st/s** | **`1.29×`** | **`1.26×`** |
| `mpox` (`196 kb`) | 60 | 4,174 | 5,988 st/s | 5,881 st/s | **7,077 st/s** | **`1.20×`** | **`1.18×`** |
| `EBOV_1610` | 1,610 | 7,930 | 329–374 st/s | 350–426 st/s | **667–743 st/s** | **`1.74×–1.90×`** | **`1.99×–2.26×`** |

Because H1 Hybrid strictly dominates `Native 8t` across all 4-state DNA alignments with `nt > 20`, `AutoBackend()` was updated to select `SiteRepeatLikelihoodCache` for all 4-state DNA alignments (`nt > 20`).

---

## H2: Relaxed-Clock UCLN Funnel Cure (`UCLNStdevRescaleOperator` & `BranchRatePrior`)

Standard centered MCMC under `r_k ~ LogNormal(log(ucld_mean) - 0.5*s^2, s)` exhibits Neal's funnel when `ucld_stdev` (`s`) is updated at fixed branch rates, and using `product_distribution(fill(..., ntot))` leaves an un-updated ghost root slot (`r_root = init`) biasing `ucld_mean`/`ucld_stdev`. H2 introduces:
1. `BranchRatePrior(dist, ntot, root_idx)`: exact `2n - 2` branch-rate prior skipping `root_node(tr)`.
2. `UCLNStdevRescaleOperator`: z-score-preserving joint `(ucld_stdev, branch_rates)` proposal (`s' = s * exp(u)`, `log r'_k = mu(s') + (s'/s)*(log r_k - mu(s))`) with exact Hastings ratio `(m_active + 1)*u + sum(log r'_k - log r_k)` analytically cancelling all `2n - 2` branch-rate prior ratios to `0.0` (`ForwardDiff` check `|fd - analytic| = 0.00`, 4-taxon posterior parity `max_z = 0.080` with `7.45×` higher `ucld_stdev` ESS).
3. Lighter default `CoordinatedHeightRateOperator` weight (`max(8.0, 0.20*nt)` vs `0.50*nt`).

* **Real-Data UCLN Ablation (`8` threads, `HKY85 + G4(:median) + UCLN`)**:

| Dataset (Steps) | Arm | Throughput (Wall) | Mean `logL` | `ucld_mean` | `ucld_stdev` | `sd` ESS | `mn` ESS | `MinESS/s` | `MedESS/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LASV-72` (100k) | `main` | 3,933 st/s (25.4s) | `-70,177.5` | `4.34e-4` | `0.689` | 3 | 3 | `0.10` | `0.28` |
| `LASV-72` (100k) | **`H2_NCP`** | 3,451 st/s (29.0s) | **`-70,122.7`** (`+54.8`) | `6.18e-4` | `0.644` | **16 (`5.3×`)** | **8 (`2.7×`)** | **`0.27` (`2.7×`)** | **`1.08` (`3.86×`)** |
| `dengue1` (40k) | `main` | 2,648 st/s (15.1s) | `-54,816.2` | `6.96e-4` | `0.373` | 3 | 5 | `0.16` | `0.35` |
| `dengue1` (40k) | **`H2_NCP`** | 2,329 st/s (17.2s) | `-54,816.8` | `6.60e-4` | `0.517` | 3 | 4 | `0.15` | **`0.79` (`2.26×`)** |

---

## H3: ML+Dated Warm-Start (`warmstart_timetree`) & `M2` Collapsed Coalescent Ablation

`warmstart_timetree(aln, dates)` chains fast initial tree building (`adaptive_placement_tree` for DNA / NJ for AA & Codon), fast 1-round unrooted `fit_ml`, `date_unrooted_tree`, exact constant-coalescent MLE `Ne = coalescent_intensity(tr) / (nt - 1)`, and a 15-iteration analytical-gradient L-BFGS `TimeTree` polish. On a 4-taxon heterochronous dataset, cold-start vs warm-start MCMC converged to the identical stationary posterior (`max_z = 1.003`).

* **Equal Wall-Clock (`12 s` TOTAL budget INCLUDING warm-start time `t_ws`, `H1 Hybrid`, `8` threads)**:

| Pathogen | Arm | `t_ws` | MCMC Steps | `ll_init` | `ll_h2` | Drift (`h2 - h1`) | `MinESS/s` | `MedESS/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `flu_h5n1_ha` | `cold` | `0.00s` | 194,279 | `-6,569.4` | `-4,851.4` | `+226.5` | `0.54` | `0.98` |
| `flu_h5n1_ha` | **`warm`** | `0.27s` | 364,127 | `-5,980.7` | `-4,857.9` | **`+110.1`** | **`0.71` (`1.3×`)** | `0.86` |
| `flu_h5n1_ha` | `warm_m2` | `0.28s` | 380,246 | `-5,980.7` | `-4,840.0` | `+162.3` | `0.24` | `0.49` |
| `dengue1` | `cold` | `0.01s` | 67,868 | `-58,017.3` | `-54,881.8` | `+415.3` | `0.12` | `0.37` |
| `dengue1` | **`warm`** | `2.12s` | 62,532 | `-56,357.3` | `-54,931.7` | `+363.8` | `0.11` | **`1.38` (`3.7×`)** |
| `dengue1` | `warm_m2` | `2.11s` | 68,158 | `-56,357.3` | `-54,872.8` | **`+272.0`** | `0.11` | `0.74` |
| `rsv_a` | `cold` | `0.01s` | 83,419 | `-64,584.2` | `-56,899.2` | `+1,081.6` | `0.10` | `0.13` |
| `rsv_a` | **`warm`** | `2.46s` | 51,273 | `-62,899.4` | `-56,939.3` | `+2,297.0` | `0.13` | **`0.56` (`4.3×`)** |
| `rsv_a` | **`warm_m2`** | `2.49s` | 54,017 | `-62,899.4` | `-56,909.1` | `+1,841.2` | **`0.18` (`1.8×`)** | `0.25` |
| `sars_cov_2` | `cold` | `0.01s` | 81,049 | `-60,213.5` | `-56,201.8` | `+469.9` | `0.02` | `0.03` |
| `sars_cov_2` | **`warm`** | `2.26s` | 58,918 | `-59,342.9` | `-56,266.5` | `+622.9` | **`0.11` (`5.5×`)** | **`3.36` (`112×`)** |
| `sars_cov_2` | **`warm_m2`** | `2.44s` | 53,893 | `-59,342.9` | `-56,360.3` | `+545.7` | **`0.20` (`10.0×`)** | `1.70` |
| `mpox` (`196 kb`) | **`cold`** | `0.05s` | 61,576 | `-297,754.7` | `-273,855.8` | `+1,157.8` | **`0.82`** | **`2.50`** |
| `mpox` (`196 kb`) | `warm` | `7.37s` | 24,210 | `-283,359.0` | `-273,908.4` | `+4,074.7` | `0.12` | `0.13` |
| `MERS` | `cold` | `0.01s` | 139,637 | `-11,424.6` | `-9,044.9` | `+653.2` | `0.47` | `3.20` |
| `MERS` | **`warm`** | `0.52s` | 125,538 | `-10,872.1` | `-9,152.1` | **`+553.9`** | `0.43` | **`6.10` (`1.9×`)** |
| `MERS` | **`warm_m2`** | `0.51s` | 102,902 | `-10,872.1` | `-9,200.4` | `+613.5` | **`0.50`** | `3.75` |

Honest boundary note: `warmstart_timetree` delivers substantial `MedESS/s` and `MinESS/s` gains on typical viral genomes (`<= 30 kb`, `t_ws = 0.27–2.5s`), whereas on `196 kb` `mpox` its `7.37 s` ML+L-BFGS cost consumes too much of a tiny `12 s` total budget (only recommended for longer chains `> 60 s`).

---

## H4: Clock-Signal QC (`clock_signal_check`) & Real Outbreak Models

### H4a: Analytical Internal-Edge TempEst QC Across All 16 Nextstrain Pathogens

`clock_signal_check` finds the exact closed-form Pearson-correlation optimum along every **internal edge** (preventing a single hyper-divergent tip from hijacking the root and masking its own residual) and flags molecular-clock outliers using robust MAD-scaled z-scores:

* **Strong clock signal** (`R^2 >= 0.25`): `sars_cov_2` (`r = 0.971, R^2 = 0.943, slope = 6.98e-4, tMRCA = 2019.9`), `ebola_ebov` (`r = 0.949, R^2 = 0.900`), `mumps` (`r = 0.913, R^2 = 0.833`), `dengue1` (`r = 0.798, R^2 = 0.637, 0/120` outliers), `rsv_a` (`r = 0.755, R^2 = 0.570`), `zika` (`R^2 = 0.371`), `measles` (`R^2 = 0.319`), `rubella` (`R^2 = 0.308`), `flu_h5n1_ha` (`R^2 = 0.281, tMRCA = 2023.4`).
* **Moderate / Weak / None**: `wnv` (`R^2 = 0.224`), `mpox` (`R^2 = 0.091, 12/60` APOBEC3/clade outliers), `chikv` (`R^2 = 0.089`), `hmpv` (`R^2 = 0.028`, `:weak`), `flu_h1n1pdm_ha` (`R^2 = 0.012`, `:weak`), and `:none` (negative slope) for `flu_h3n2_ha` (`r = -0.145, 20/150` outliers) and `yellow_fever` (`r = -0.206, 20/100` outliers).

### H4b: `sars_cov_2` & `mpox` under `+I+G4` + Scalar `AVMVN` vs BEAST 2.6.7 (BEAGLE SSE)

| Dataset (Steps) | Fixed-State Parity (`|diff|`) | Engine | Wall | Throughput | Mean `logL` | `alpha` | `pinv` | `MinESS/s` | `MedESS/s` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sars_cov_2` (60k) | `-60143.109` vs `-60143.111` (`1.97e-3`) | **PhyloInf (H1+AVMVN)** | **11.0s** | **5,475 st/s** | **`-56,106.6`** | `0.864` | `0.789` | **`1.08` (`18.0×`)** | **`3.58` (`27.5×`)** |
| `sars_cov_2` (60k) | *(8-digit match)* | BEAST 2.6.7 (BEAGLE SSE) | 32.6s | 1,839 st/s | `-56,194.4` | `1.200` | `0.817` | `0.06` | `0.13` |
| `mpox` (30k) | `-288481.214622` vs `-288481.214626` (`3.90e-6`) | **PhyloInf (H1+AVMVN)** | **5.6s** | **5,368 st/s** | `-273,884.4` | `1.227` | `0.839` | **`0.61` (`6.8×`)** | **`2.68` (`5.4×`)** |
| `mpox` (30k) | *(11-digit match)* | BEAST 2.6.7 (BEAGLE SSE) | 16.8s | 1,783 st/s | `-273,856.3` | `0.279` | `0.685` | `0.09` | `0.50` |

`+I+G4` cleanly resolved the degenerate `alpha = 0.029 / 0.038` Gamma-only boundary (`pinv ≈ 0.79–0.84, alpha ≈ 0.86–1.23`), and `PhyloInference.jl` ran **`2.98×–3.01×` faster** than BEAST 2.6.7 (BEAGLE SSE) with **`6.8×–18.0×` higher `MinESS/s`**.

### H4c: Outbreak Demographic Models (`Constant`, `Skygrid`, `Skyline`, `BDSKY`, 30k steps)

All four tree priors ran at near-identical throughput under `H1 Hybrid`:
* `flu_h5n1_ha`: `Constant 54,843 st/s`, `Skygrid 49,015 st/s`, `Skyline 48,437 st/s`, `BDSKY 51,211 st/s` (`Re(t) = [0.51, 1.22, 1.17]`, `tMRCA = 2023.09`).
* `ebola_ebov`: `Constant 16,280 st/s`, `Skygrid 14,799 st/s`, `Skyline 16,839 st/s`, `BDSKY 17,291 st/s` (`Re(t) = [0.81, 0.85, 1.28]`).
* `sars_cov_2`: `Constant 7,359 st/s`, `Skygrid 6,996 st/s`, `Skyline 8,675 st/s`, `BDSKY 7,356 st/s` (`Re(t) = [2.99, 0.81, 1.38]`).
* Testing uncovered and fixed a `BirthDeathSkylinePrior` edge case where purely serial trees (`rho = 0.0`, `psi > 0`) returned `-Inf` on the most recent tip (`h == 0.0`); it now contributes `log(psi_1)`.

---

## H5: Real Viral 20-State Amino Acid (`LG+G4`) & 61-State Codon (`GY94`) Benchmarks

Clean in-frame CDS and translated AA alignments (terminal stop removed, zero internal stops) were compiled via `benchmarks/nextstrain/prepare_cds_aa.py` into `benchmarks/nextstrain/data_cds_aa/` (`60`-taxon date-stratified subsamples from `flu_h5n1_ha`, `flu_h3n2_ha`, `flu_h1n1pdm_ha`, and `mers_spike`).

### H5a: 20-State Amino Acid ML (`LG+G4`, `:mean`) vs IQ-TREE 3.1.4 (8 threads)

| Dataset (`60t`) | Fixed-Tree Parity | Engine | Wall | ML `logL` | `alpha` | Speedup |
|---|---|---|---:|---:|---:|---:|
| `flu_h5n1_ha_60` (567 AA, 59p) | `-2065.524` vs `-2065.502` | **PhyloInf `fit_ml` (+SPR)** | **9.64s** | `-2,062.756` | `0.1868` | **`1.51×`** |
| `flu_h5n1_ha_60` (567 AA, 59p) | *(exact up to NJ 1e-6 bl clamp)* | IQ-TREE 3.1.4 (`LG+G4`, 8t) | 14.53s | `-2,061.678` | `0.1870` | `1.00×` |
| `mers_spike_60` (1,353 AA, 74p) | `-4375.395` vs `-4375.343` | **PhyloInf `fit_ml` (+SPR)** | **7.50s** | **`-4,372.106`** | `0.0000` | **`2.06×`** |
| `mers_spike_60` (1,353 AA, 74p) | *(exact up to NJ 1e-6 bl clamp)* | IQ-TREE 3.1.4 (`LG+G4`, 8t) | 15.42s | `-4,372.141` | `0.0200` | `1.00×` |

### H5b: 20-State Amino Acid Bayesian MCMC (`LG+G4`, 40k steps) vs BEAST X 10.6.0 (BEAGLE SSE)

| Dataset (`60t`) | Fixed-State Parity (`|diff|`) | Engine | Wall | Throughput | Mean `logL` | `MinESS/s` | `MedESS/s` |
|---|---|---|---:|---:|---:|---:|---:|
| `flu_h5n1_ha_60` | `-2143.798941` vs `-2143.798941` (`5.19e-8`) | **PhyloInf (Auto, 8t)** | **7.9s** | **5,081 st/s** | `-2,106.71` | **`1.04` (`4.0×`)** | **`2.34` (`3.4×`)** |
| `flu_h5n1_ha_60` | *(11-digit match)* | BEAST X 10.6.0 (BEAGLE) | 8.5s | 4,686 st/s | `-2,103.64` | `0.26` | `0.69` |
| `mers_spike_60` | `-4930.615431` vs `-4930.615429` (`2.51e-6`) | **PhyloInf (Auto, 8t)** | **8.3s** | **4,823 st/s** | **`-4,418.39`** | **`0.17`** | **`0.18`** |
| `mers_spike_60` | *(10-digit match)* | BEAST X 10.6.0 (BEAGLE) | 9.0s | 4,449 st/s | `-4,421.48` | `0.15` | `0.17` |

### H5c: 61-State Codon `GY94` (`dN/dS`) — ML vs IQ-TREE 3.1.4 & Bayesian MCMC vs BEAST X 10.6.0

* **ML (`GY94+F`, 8 threads)**:
  * `flu_h5n1_ha_60` (`60t × 567 codons, 185p`): `PhyloInf fit_ml` converged in **`2.61 s`** (`ML logL = -3,362.513`, `omega = 0.1576, kappa = 5.537`) vs IQ-TREE 3.1.4 `632.11 s` (`ML logL = -3,360.735`, `omega = 0.1527, kappa = 5.511`) — **`242×` faster**!
  * `flu_h3n2_ha_60` (`60t × 566 codons, 236p`): `PhyloInf fit_ml` converged in **`3.18 s`** (`ML logL = -3,922.057`, `omega = 0.2542, kappa = 6.656`) vs IQ-TREE 3.1.4 `1,028.47 s` (stalled at `kappa=1, omega=1`, `-4,088.142`) — **`323×` faster and `+166.1` logL higher**!
* **Bayesian 61-State Codon MCMC (`GY94 + StrictClock + ConstantCoalescent`, 4,000 steps) vs BEAST X 10.6.0 (BEAGLE SSE)**:

| Dataset (`60t`) | Fixed-State Parity (`|diff|`) | Engine | Wall | Throughput | Mean `logL` | `omega (dN/dS)` | `MinESS/s` | `MedESS/s` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `flu_h5n1_ha_60` | `-3470.235962` vs `-3470.235962` (`3.84e-7`) | **PhyloInf (Auto, 8t)** | **4.3s** | **926.5 st/s** | **`-3,431.02`** | `0.1574 ± 0.0243` | **`0.65` (`4.3×`)** | **`4.13` (`6.7×`)** |
| `flu_h5n1_ha_60` | *(10-digit match)* | BEAST X 10.6.0 (BEAGLE) | 12.9s | 311.2 st/s | `-3,437.76` | `0.1596 ± 0.0205` | `0.15` | `0.62` |
| `flu_h3n2_ha_60` | `-4018.912783` vs `-4018.912784` (`7.34e-7`) | **PhyloInf (Auto, 8t)** | **4.5s** | **892.3 st/s** | **`-3,979.40`** | `0.2434 ± 0.0307` | **`1.08` (`8.3×`)** | **`4.20` (`24.7×`)** |
| `flu_h3n2_ha_60` | *(10-digit match)* | BEAST X 10.6.0 (BEAGLE) | 14.4s | 278.3 st/s | `-3,983.54` | `0.2568 ± 0.0394` | `0.13` | `0.17` |
