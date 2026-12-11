---
type: Benchmark
title: External Tool Validation (IQ-TREE 3, MrBayes, BEAST 2/X, RevBayes)
description: Head-to-head numerical comparison of PhyloInference.jl against IQ-TREE 3.1.4, MrBayes 3.2.10, BEAST 2.6.7, and RevBayes 1.4.2 across DNA, AA, Codon, mixed-partition ML, and unrooted/dated Bayesian analyses.
tags: [benchmarks, validation, iqtree, mrbayes, beast, revbayes]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T17:45:00Z" }
verified: { by: "process:external-comparison-suite", at: "2026-12-10T17:45:00Z" }
sources:
  - id: iqtree3-fork
    resource: https://github.com/sdwfrost/iqtree3
    title: "IQ-TREE 3 fork (sdwfrost/iqtree3, upstream iqtree/iqtree3 v3.1.4)"
    author: "human:sdwfrost"
  - id: mrbayes
    resource: https://github.com/NBISweden/MrBayes
    title: "MrBayes v3.2.10"
    author: "team:mrbayes"
  - id: beast2
    resource: https://github.com/CompEvol/beast2
    title: "BEAST 2 v2.6.7"
    author: "team:beast2"
  - id: revbayes
    resource: https://github.com/revbayes/revbayes
    title: "RevBayes v1.4.2"
    author: "team:revbayes"
---

# Overview

Reproducible scripts in `benchmarks/compare_external/` (`generate_datasets.jl`, `compare_iqtree.jl`, `write_bayesian_configs.jl`, `compare_bayesian.jl`) validate `PhyloInference.jl` against four established phylogenetic packages on identical alignments and matched priors.

Note on forks and runtimes:
- `sdwfrost/iqtree3`[^iqtree3-fork] adds recombination-screening flags (`--single-bp`, `--bootscan`) on top of upstream `iqtree/iqtree3` without modifying the core likelihood or ML optimization paths; comparisons used the official macOS ARM64 `iqtree3 v3.1.4` binary.
- BEAST X (`v10.6.0`) and BEAST 1 (`v1.10.4`) require a native `libhmsbeagle-jni` installation (`GeneralBeagleImpl` does not implement `getSiteLogLikelihoods`), whereas **BEAST 2 (`v2.6.7`)**[^beast2] executed the exact heterochronous `HKY + StrictClock + ConstantCoalescent` model in pure Java (`-java`).

# 1. Maximum Likelihood & Fixed-Tree Likelihood vs. IQ-TREE 3.1.4

| Benchmark | Fixed-Tree $\Delta \log L$ | Independent ML $\Delta \log L$ | RF Dist | Key Parameter Comparison (`PhyloInference` vs `IQ-TREE 3`) |
| :--- | :---: | :---: | :---: | :--- |
| DNA `GTR+FO+G4` (8 taxa, 1200 bp) | `-0.000026` | `+0.0015` | `0` | `TL`: `1.2740` vs `1.2736`; `α`: `0.8040` vs `0.8048`; `π`: `[0.3082, 0.1970, 0.2121, 0.2827]` vs `[0.3083, 0.1971, 0.2119, 0.2827]` |
| AA `LG+G4` (8 taxa, 500 aa) | `+0.000010` | `0.0000` | `0` | `TL`: `1.1428` vs `1.1428`; `α`: `0.9984` vs `0.9980` |
| Codon `GY+FQ` (6 taxa, 300 codons) | `-0.000028` | `0.0000` | `0` | `ω`: `0.2482` vs `0.2482`; `κ`: `3.0126` vs `3.0122`; `TL`: `1.0930` vs `1.0930` |
| Codon `GY+F3X4` (6 taxa, 300 codons) | `-0.000047` | — | — | Exact match to IQ-TREE's 4-decimal log-likelihood output |
| Mixed DNA (`HKY`) + AA (`LG`) | — | `0.0000` | `0` | `TL`: `0.9652` vs `0.9652` |

All fixed-tree log-likelihood differences lie within IQ-TREE 3's 4-decimal printed precision (`< 5e-5`).

# 2. Unrooted Bayesian DNA `GTR+G4` vs. MrBayes 3.2.10 & RevBayes 1.4.2

Matched priors: `pi ~ Dir(1,1,1,1)`, `er ~ Dir(1,1,1,1,1,1)`, `alpha ~ Exp(1.0)`, `branch_length ~ Exp(mean=0.1)` (rate `10.0`). Values are posterior mean and 95% HPD interval.

| Parameter | `PhyloInference.jl` (NUTS+NNI) | `MrBayes 3.2.10`[^mrbayes] | `RevBayes 1.4.2`[^revbayes] |
| :--- | :---: | :---: | :---: |
| Tree Length | `1.2788 [1.1503, 1.3942]` | `1.2821 [1.1732, 1.4090]` | `1.2836 [1.1778, 1.3996]` |
| Gamma $\alpha$ | `0.8128 [0.6509, 0.9870]` | `0.8056 [0.6452, 0.9706]` | `0.8053 [0.6606, 0.9937]` |
| $\pi_A$ | `0.3079 [0.2840, 0.3284]` | `0.3082 [0.2853, 0.3302]` | `0.3083 [0.2875, 0.3312]` |
| $\pi_C$ | `0.1968 [0.1793, 0.2133]` | `0.1969 [0.1803, 0.2169]` | `0.1969 [0.1778, 0.2132]` |
| $\pi_G$ | `0.2125 [0.1967, 0.2322]` | `0.2121 [0.1933, 0.2284]` | `0.2124 [0.1951, 0.2329]` |
| $\pi_T$ | `0.2828 [0.2603, 0.3064]` | `0.2829 [0.2611, 0.3031]` | `0.2824 [0.2582, 0.3040]` |
| $r_{A \leftrightarrow G}$ | `0.3609 [0.3229, 0.4165]` | `0.3624 [0.3234, 0.4122]` | `0.3607 [0.3194, 0.4005]` |
| $r_{C \leftrightarrow T}$ | `0.3120 [0.2691, 0.3609]` | `0.3100 [0.2627, 0.3490]` | `0.3127 [0.2696, 0.3519]` |
| $\log L$ | `-6427.29 [-6433.93, -6421.97]` | `-6427.22 [-6433.86, -6421.39]` | `-6427.39 [-6433.80, -6420.83]` |

Posterior probability of exact true topology (`RF == 0`): `1.000`.

# 3. Heterochronous Dated Bayesian `HKY85 + StrictClock + ConstantCoalescent` vs. BEAST 2.6.7 & RevBayes 1.4.2

Six tips sampled across years `2018.0`–`2022.0` (1,000 bp). Matched priors: `kappa ~ LogNormal(1.0, 0.75)`, `clock_rate ~ LogNormal(ln(0.02), 0.75)`, `Ne ~ LogNormal(ln(4.0), 0.75)`, fixed empirical base frequencies.

| Parameter | `PhyloInference.jl` (NUTS, 1.13s) | `BEAST 2.6.7`[^beast2] (1.77s) | `RevBayes 1.4.2`[^revbayes] |
| :--- | :---: | :---: | :---: |
| Root Height (tMRCA) | `10.2667 [7.2104, 13.9674]` | `10.1030 [6.6668, 14.2243]` | `9.9950 [6.4758, 13.8118]` |
| Clock Rate | `0.0209 [0.0121, 0.0295]` | `0.0214 [0.0119, 0.0318]` | `0.0214 [0.0121, 0.0318]` |
| Pop Size $N_e$ | `6.4272 [2.2966, 17.0721]` | `6.0834 [1.6763, 12.1584]` | `5.9976 [1.9866, 12.1228]` |
| HKY $\kappa$ | `3.6498 [3.0401, 4.3445]` | `3.6750 [3.0367, 4.3821]` | `3.6573 [3.0860, 4.4261]` |
| $\log L$ | `-3659.13 [-3662.40, -3656.25]` | `-3659.26 [-3662.99, -3656.41]` | `-3659.16 [-3662.81, -3656.18]` |

`PhyloInference.jl` MCC summary tree recovered exact topology (`RF == 0`) with median root height `9.854` (simulated truth: `10.000`).

[^iqtree3-fork]: sdwfrost/iqtree3 (upstream iqtree/iqtree3 v3.1.4).
[^mrbayes]: NBISweden/MrBayes v3.2.10 ARM64.
[^beast2]: CompEvol/beast2 v2.6.7 (`-java`).
[^revbayes]: revbayes/revbayes v1.4.2 ARM64.
