---
type: Evaluation
title: Nextstrain 16-Pathogen Viral Benchmark Suite (1.7 kb – 196 kb)
description: Curated local benchmark suite of 16 dated viral alignments compiled from public datasets linked at nextstrain.org/pathogens (spanning 1.7 kb Flu HA to 196 kb Mpox dsDNA and 33%–70% GC), stress-testing PhyloInference.jl exactness, AutoBackend calibration, CachedFitch SPR, and head-to-head performance against BEAST X 10.6.0 (BEAGLE SSE).
tags: [benchmarks, nextstrain, pathogens, beast, beagle, site-repeats, auto-backend, sars-cov-2, mpox, influenza]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-12T03:50:00Z" }
sources:
  - id: nextstrain-pathogens
    resource: https://nextstrain.org/pathogens
    title: "Nextstrain core pathogen builds and open sequence/metadata catalog"
  - id: nextstrain-data
    resource: https://data.nextstrain.org/
    title: "Nextstrain public S3 open sequence, alignment, and metadata archive"
  - id: nextclade-v3
    resource: https://data.clades.nextstrain.org/v3/index.json
    title: "Nextclade v3 official pathogen reference genome index"
---

# Nextstrain 16-Pathogen Viral Benchmark Suite

To stress-test `PhyloInference.jl` across real viral genomics regimes beyond Ebola, Dengue, LASV, and MERS, we compiled **16 dated multiple sequence alignments** from public open datasets linked at `https://nextstrain.org/pathogens` into `benchmarks/nextstrain/data/` (gitignored; reproducible via `benchmarks/nextstrain/fetch_and_prepare.py`, indexed in `benchmarks/nextstrain/manifest.tsv`, and benchmarked via `benchmarks/nextstrain/bench_nextstrain.jl`).

* **Compilation protocol**:
  * Official `sequences.fasta.{zst,xz}` (or pre-aligned `alignment.fasta.{zst,xz}` for `sars_cov_2` and `mpox`) and `metadata.tsv.{zst,gz,xz}` downloaded directly from `https://data.nextstrain.org/files/`.
  * Filtered strictly to complete sequences with exact `YYYY-MM-DD` sampling dates, deterministically temporally stratified (`seed = 42`), aligned against official Nextclade v3 reference genomes using `nextclade 3.30.0`, and trimmed of ragged flanking UTR columns (`< 2.4%` ambiguity across all 16 alignments).
* **Span**: 10 viral families, genome lengths from **`1,701 bp`** (Influenza HA) to **`195,967 bp`** (Mpox dsDNA), GC content from **`33.0%`** (Mpox) to **`69.8%`** (Rubella), and **`210–4,174`** unique site patterns.

## 1. Stage 1: Exactness, Pruning Profile & MCMC Throughput Across All 16 Pathogens

Evaluated on Apple M5 Max (`Julia 1.13.4 -t 8`) under `HKY85 + DiscreteGamma(alpha, 4; method=:median) + StrictClock + ConstantCoalescent` with `Bactrian + CachedFitch F1a SPR (w = 0.08 * nt)`. **Zero exactness warnings** (`|ll_Native - ll_Repeat| < 1e-8` across all 16/16 pathogens):

| Pathogen | Taxa | Sites | Patterns | Repeat Comp. | Native `ff` | Repeat `ff` | Native `1h` | Repeat `1h` | `Auto` (tuned) | MCMC st/s | SPR Acc | Mean logL | tMRCA ± SD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `flu_h3n2_ha` | 150 | 1,701 | 309 | 5.0× | 215 µs | **106 µs** | 79 µs | **74 µs** | Repeat | 30,067 | 29.2% | -7,755.5 | —* |
| `flu_h1n1pdm_ha` | 150 | 1,701 | 290 | 7.1× | 197 µs | **80 µs** | 60 µs | **44 µs** | Repeat | 51,634 | 10.7% | -5,671.7 | 2020.5 ± 0.8 |
| `flu_h5n1_ha` | 150 | 1,704 | 210 | 5.3× | 191 µs | **66 µs** | 86 µs | **34 µs** | Repeat | **59,451** | 14.2% | -4,773.0 | 2022.4 ± 0.3 |
| `rubella` (70% GC) | 34 | 9,761 | 1,337 | 8.9× | 114 µs | **70 µs** | 80 µs | **50 µs** | Repeat | 25,123 | 1.8% | -35,265.6 | 1938.8 ± 7.6 |
| `zika` | 100 | 10,439 | 1,738 | 9.1× | 385 µs | **214 µs** | **125 µs** | 177 µs | Repeat | 11,119 | 9.5% | -33,150.6 | 1860.8 ± 7.6 |
| `dengue1` | 120 | 10,214 | 3,012 | 14.4× | 713 µs | **399 µs** | **169 µs** | 247 µs | Native | 6,306 | 8.7% | -54,992.2 | 1912.4 ± 4.9 |
| `wnv` | 120 | 10,302 | 2,493 | 7.9× | 628 µs | **419 µs** | **177 µs** | 332 µs | Native | 6,812 | 10.7% | -46,201.5 | 1160.8 ± 360 |
| `yellow_fever` | 100 | 10,172 | 1,447 | 15.8× | 341 µs | **110 µs** | 106 µs | **87 µs** | Repeat | 16,326 | 8.3% | -35,862.8 | —* |
| `chikv` | 100 | 11,162 | 1,332 | 6.7× | 326 µs | **181 µs** | **111 µs** | 156 µs | Repeat | 14,239 | 8.1% | -32,957.0 | 1940.4 ± 3.9 |
| `hmpv` | 100 | 13,201 | 3,616 | 8.8× | 697 µs | **521 µs** | **201 µs** | 430 µs | Native | 6,030 | 5.2% | -81,201.2 | 1837.4 ± 12.0 |
| `rsv_a` | 120 | 14,992 | 3,619 | 12.1× | 819 µs | **538 µs** | **187 µs** | 484 µs | Native | 5,710 | 9.9% | -57,265.6 | 2003.7 ± 0.7 |
| `mumps` | 100 | 15,110 | 971 | 14.7× | 189 µs | **74 µs** | 72 µs | **57 µs** | Repeat | 23,605 | 10.3% | -38,131.8 | 1936.6 ± 3.7 |
| `measles` | 120 | 15,712 | 2,224 | 14.7× | 593 µs | **287 µs** | **138 µs** | 171 µs | Native | 7,946 | 12.9% | -48,057.3 | 1960.7 ± 1.8 |
| `ebola_ebov` | 120 | 18,764 | 1,341 | 8.7× | 377 µs | **188 µs** | **103 µs** | 119 µs | Repeat | 19,344 | 10.2% | -36,553.9 | 1996.9 ± 1.5 |
| `sars_cov_2` | 150 | 29,784 | 2,451 | 7.9× | 794 µs | **632 µs** | **212 µs** | 547 µs | **Native** | **5,585** | 13.0% | -56,205.7 | 2019.6 ± 0.2 |
| `mpox` (196 kb) | 60 | 195,967 | 4,174 | 4.3× | **389 µs** | 928 µs | **189 µs** | 887 µs | Native | 6,095 | 13.6% | -273,866.2 | 1979.7 ± 5.1 |

*\*Note: `flu_h3n2_ha` and `yellow_fever` include deeply divergent lineages / weak strict-clock signal over the uninformative `LogNormal(log(1e-3), 1.5)` prior in 6 s runs.*

### `AutoBackend()` Empirical Calibration Caught by `sars_cov_2`
Profiling all 16 pathogens caught that `sars_cov_2` (`150t, 2,451p`) originally fell into `ExactRepeat` (`nt > 128`, `3,742 st/s`) even though `Native 8t` was `2.58×` faster on `1-node_h` (`212 µs` vs `547 µs`). Widening the multi-threaded `AutoBackend` rule in `src/likelihood/site_repeats.jl` to `(n_th >= 4 && nt <= 256 && np >= 1800) || (nt <= 20 && np >= 500)` sped up `sars_cov_2` MCMC by **+49.3%** (`3,742 -> 5,585 st/s`, `16.0 s -> 10.7 s`, `MedESS/s 2.71 -> 4.05`), beating BEAST X across all 6 Stage 2 pathogens.

## 2. Stage 2: Head-to-Head vs BEAST X 10.6.0 (BEAGLE SSE) on 6 Diverse Pathogens

Matched starting tree (`AdaptPlace+Date`), matched `Gamma4(:median)`, matched priors; **9–10 digit fixed-state parity verified on all 6 pathogens** before timing:

| Pathogen (steps) | Fixed-State `\|d_jt\|` | Engine | Wall | Steps/s | Speedup | Mean logL | tMRCA ± SD | `MinESS/s` | `MedESS/s` |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`flu_h5n1_ha`** (`100k`, 1.7 kb) | `2.3e-5` | **PhyloInf Auto 8t + SPR** | **1.7 s** | **57,379** | **3.36×** | **-4,781.7** | 2021.9 ± 0.7 | **0.79** | **0.82** |
| | | BEAST X 10.6.0 (BEAGLE) | 5.8 s | 17,102 | 1.00× | -4,872.1 | 2022.0 ± 0.4 | 0.26 | 0.36 |
| **`rubella`** (`100k`, 9.8 kb, 70% GC) | `6.7e-6` | **PhyloInf Auto 8t + SPR** | **4.0 s** | **24,854** | **1.96×** | -35,265.3 | 1938.3 ± 4.4 | **4.53** | **28.28** |
| | | BEAST X 10.6.0 (BEAGLE) | 7.9 s | 12,682 | 1.00× | -35,265.2 | 1938.3 ± 4.7 | 0.29 | 1.07 |
| **`dengue1`** (`60k`, 10.2 kb) | `1.4e-5` | **PhyloInf Auto 8t + SPR** | **10.0 s** | **6,008** | **1.27×** | **-54,815.8** | 1911.4 ± 3.1 | **0.35** | **5.24** |
| | | BEAST X 10.6.0 (BEAGLE) | 12.7 s | 4,725 | 1.00× | -54,867.1 | 1919.1 ± 3.2 | 0.14 | 1.54 |
| **`rsv_a`** (`60k`, 15.0 kb) | `2.3e-5` | **PhyloInf Auto 8t + SPR** | **11.8 s** | **5,074** | **1.18×** | -56,894.4 | 2008.7 ± 0.6 | **0.24** | **0.84** |
| | | BEAST X 10.6.0 (BEAGLE) | 13.9 s | 4,314 | 1.00× | -56,893.8 | 2008.3 ± 0.8 | 0.11 | 0.15 |
| **`sars_cov_2`** (`60k`, 29.8 kb) | `1.2e-4` | **PhyloInf Auto 8t + SPR** | **10.7 s** | **5,585** | **1.15×** | -56,205.7 | 2019.6 ± 0.2 | 0.20 | **4.05** |
| | | BEAST X 10.6.0 (BEAGLE) | 12.4 s | 4,848 | 1.00× | -56,201.9 | 2019.1 ± 0.4 | **0.47** | 2.37 |
| **`mpox`** (`40k`, 196 kb dsDNA) | `3.2e-4` | **PhyloInf Auto 8t + SPR** | **6.9 s** | **5,760** | **1.17×** | **-273,857.5** | 1966.7 ± 4.5 | **0.25** | 0.52 |
| | | BEAST X 10.6.0 (BEAGLE) | 8.1 s | 4,911 | 1.00× | -273,859.4 | 1976.0 ± 3.3 | 0.21 | **0.57** |

**Clean 6-for-6 wall-clock sweep (`1.15×` to `3.36×` faster than BEAST X 10.6.0 with BEAGLE SSE)** with higher `MedESS/s` on 5/6 pathogens (up to **`26.4×` on Rubella**, **`5.6×` on RSV-A**, **`3.4×` on DENV-1**) and **`+51` to `+90` higher `logL`** on `dengue1` and `flu_h5n1_ha` via cached-Fitch non-local SPR.
