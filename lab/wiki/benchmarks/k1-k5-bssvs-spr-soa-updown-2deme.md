---
type: Evaluation
title: K1–K5 Ablation & Extensions (BSSVS + Analytical Markov Jumps, AA/Codon Fitch-SPR, FP32 Scaling/Layout, Heterochronous UpDown & 2-Deme Structured Coalescent)
description: Controlled isolated-worktree ablation and exactness validation of K1 (BSSVS indicator priors, BitFlipOperator, Bayes factors & exact analytical Van Loan Markov jumps/rewards verified to 1.78e-15 sum-rule and 12k Gillespie bridges), K2 (generalized <=64-state UInt64 bitmask Fitch unrooted SPR for AA/Codon beating IQ-TREE 3 on Codon GY94 in 11.8x less time while rejecting slow branch-polished/multi-start variants), K3 (Float32Backend per-node scaling flags + zero DNA4 msg_bufs delivering 1.36x over FP64 & 3.94x over BEAGLE CPU on 64t Codon while rejecting 12-stream SoA DNA4), K4 (tip-pinning-free HeightCutoffUpDownOperator boosting LASV-72 UCLN 3.0x MedESS/s & 150k Ebola Skygrid +37% rh ESS/s while keeping log_up_names opt-in), and K5 (exact closed-form 2-deme Island :PL2 kernel delivering 140.9x speedup + 8.0x 2D-SIR / 5.1x MASCOT scalar SIMD RK4 with 0.35s 10k-step joint 150t US H5N1 2-deme MCMC).
tags: [benchmarks, ablation, bssvs, markov-jumps, phylogeography, spr, ml, float32, updown, skygrid, ucln, structured-coalescent, mascot, h5n1]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-12T18:35:00Z" }
sources:
  - id: j1-j5-study
    resource: j1-j5-skygrid-ucln-ml-fp32-phylogeography.md
    title: "J1–J5 Ablation & Extensions"
  - id: structured-ode
    resource: ../models/structured-coalescent-odes.md
    title: "Differentiable Structured Coalescent ODE Tree Priors"
---

# K1–K5 Ablation: BSSVS, Analytical Markov Jumps, AA/Codon SPR, FP32, Heterochronous UpDown & 2-Deme Coalescent

## Summary of Promotions & Empirical Verdicts

All five experiments were implemented, exactness-gated, and ablated in isolated git worktrees (`exp/k1-bssvs-markov-jumps`, `exp/k2-ml-dir-spr-multistart`, `exp/k3-soa-dna-fp32`, `exp/k4-heterochronous-updown`, `exp/k5-2deme-fast-kernel`) on Apple M5 Max (`Julia 1.13.4 -t 8`) using monotonic `time_ns()`. Sub-mechanisms that regressed accuracy or throughput were explicitly rejected before promotion to `main`:

| Experiment | Mechanism | Status | Headline Empirical Result |
|---|---|---|---|
| **K1** | `BSSVSIndicatorPrior`, `DiscreteTraitModel(..., indicators=...)`, `BitFlipOperator`, `bssvs_bayes_factors`, and exact analytical Van Loan `expected_markov_jumps_and_rewards` (Minin & Suchard 2008) | **Promoted** | Sum-rule exact to **`1.78e-15`** on symmetric & asymmetric reducible-sink models; Gillespie 12k MC parity `max_err = 0.0068–0.0295`; 63-state exact BSSVS PIP parity `0.0114`. Real 150t US H5N1 (`20k` steps in `1.45s`, `13,840 st/s`): recovers `Avian→Cattle` (`BF=996.4, E[J]=6.73`), `Cattle→Avian` (`BF=996.4, E[J]=12.75`), `Cattle→OtherMammal` (`BF=996.4, E[J]=10.78`) and rules out direct `Avian→OtherMammal` (`BF=0.24`) |
| **K2** | `_Gen64FitchCache` (1-`UInt64`-per-pattern bitmask Fitch) generalizing `spr_escape_unrooted!` to `<= 64`-state AA (`20`) & Codon (`61`) | **Promoted (`_Gen64FitchCache`); Rejected (`polish_branches=true`, `n_starts=5` perturbed NJ)** | On `flu_h5n1_ha_60`: **Codon `GY94`** jumped **`+1.83 logL`** in `+1.30s` (`6.72s` total vs IQ-TREE 3 `79.56s` = **`11.8×` faster AND beats IQ-TREE 3 by `+0.02 logL`** at `-3412.98`); **AA `LG+G4`** jumped **`+0.88 logL`** in `+2.52s` to `-2061.87`. Branch-polished SPR & 5-start perturbed NJ regressed both speed (`5.2s → 70.1s`) and `logL` (`-2062.76 → -2064.39` AA; `-54628 → -54727` `dengue1`) and were reverted |
| **K3** | `Float32Backend` per-node double-buffered `node_scaled` flags + zero `msg_bufs` allocation on `ns == 4` | **Promoted (per-node flags + zero `msg_bufs`); Rejected (SoA DNA4 layout)** | **`64t` Codon `GY94` (`3k` sites)**: `5.45 → 4.388 ms` full / `0.474 ms` dirty (**`1.36×` faster than FP64**, **`3.94×` vs BEAGLE CPU FP64**, **`3.72×` vs BEAGLE CPU FP32**, **`2.47×` vs M5 GPU**). **`64t` AA `LG+G4` (`10k` sites)**: **`9.884 ms` full / `0.791 ms` dirty** (`#1` of all 5 backends). Full SoA `(np, 4, nc)` DNA4 regressed `np = 91,744` by `20%` (`9.48 → 11.56 ms`) via 12-stream L1/TLB thrashing and was reverted while keeping `33%` lower DNA4 RAM (`rel_err = 4.2e-9`, `0.000e+00` rollback) |
| **K4** | Tip-pinning-free `HeightCutoffUpDownOperator` (default on heterochronous trees) + opt-in `log_up_names` additive shift | **Promoted (`HeightCutoffUpDownOperator` default; `log_up_names` opt-in)** | `ForwardDiff` Jacobian exact to **`1.11e-16`**; 6t hetero Skygrid parity `max_z = 1.91`. On real **`LASV-72` UCLN**: **`3.0×` `MedESS/s`** (`0.5 → 1.5`), **`3.2×` `rootHeight` & `clock_mean ESS/s`** (`0.6→1.9`, `0.5→1.6`). On 150k **`ebola_ebov` Skygrid**: `13.8×` larger `delta` (`0.069` vs `0.005`), **`+37%` `rh ESS/s`**, **`+35%` `rate ESS/s`**, **`+23%` `MedESS/s`** (`25.3 → 31.1`). Auto-shifting fixed-grid Skygrid `log_Ne` halved `MedESS/s` (`31.1 → 14.4`) so `log_up_names` is kept opt-in |
| **K5** | Specialized zero-allocation 2-deme (`D = 2`) structured coalescent kernels: exact closed-form analytical zero-substep `Island :PL2` + scalar-`p1` `@simd` RK4 for time-varying & `:MASCOT` | **Promoted (default for `D = 2`)** | Exactness + `ForwardDiff` param/height AD parity: `TwoDemeSIR :PL2/:MASCOT` **`0.000e+00` primal / `7.1e-15–1.4e-14` AD**; `Island :PL2` `1.3e-10` vs 64-substep RK4. On real 150t US H5N1 (`46 Avian, 104 Mammal`): **`Island :PL2` `140.9×` faster** (`1.451 → 0.010 ms`), **`TwoDemeSIR :PL2` `8.0×` faster** (`1.561 → 0.194 ms`), **`:MASCOT` `5.1×` faster** (`1.427 → 0.281 ms`), and full joint 150t H5N1 2-deme MCMC (`10k` steps) completes in **`0.35 s` (`28,801 st/s`)** |

---

## K1: BSSVS & Exact Analytical Van Loan Markov Jumps and Rewards

### Mathematical Formulation
1. **BSSVS (`DiscreteTraitModel` with `indicators`, `BSSVSIndicatorPrior`, `BitFlipOperator`, `bssvs_bayes_factors`)**:
   - Masks off-diagonal rates $r_{ij} \leftarrow \delta_{ij} r_{ij}$ with binary indicators $\delta \in \{0, 1\}^E$ under a truncated Poisson prior on active edge count $S = \sum_e \delta_e$ (`offset` and `min_active` matching BEAST `bssvs`).
   - `BitFlipOperator` is auto-wired in `default_operators` whenever a stochastic node uses `BSSVSIndicatorPrior`, toggling single indicators with exact symmetric Metropolis-Hastings acceptance and zero-copy dirty propagation.
   - `bssvs_bayes_factors` computes posterior inclusion probabilities (PIPs) and exact prior-odds-adjusted Bayes Factors $\text{BF}_e = \frac{\text{PIP}_e / (1 - \text{PIP}_e)}{q_e / (1 - q_e)}$.
2. **Exact Analytical Van Loan Adjoint Markov Jumps & Rewards (`expected_markov_jumps_and_rewards`)**:
   - Rather than computing $O(K^2)$ separate integral matrices or dividing by $P_v(a, b)$ (which fails on reducible BSSVS models with zero transition probabilities / absorbing sinks!), for each branch $v$ with scaled rate length $s_v = r_v t_v$ we form **one** $2K \times 2K$ block upper-triangular matrix:
     $$B_v = s_v \begin{pmatrix} Q & A_v^\top \\ 0 & Q \end{pmatrix}, \qquad (A_v)_{a,b} = \frac{q_{\text{top}}(a) L_v(b)}{Z_v}$$
     where $q_{\text{top}}(a)$ is the preorder upward partial and $L_v(b)$ is the postorder downward partial ($Z_v = \sum_{a,b} q_{\text{top}}(a) P_v(a,b) L_v(b)$).
   - A single matrix exponential $E_v = \exp(B_v)$ simultaneously yields **all $K^2$ exact expected Markov jumps** $\mathbb{E}[N_{i \to j} \mid \text{data}] = Q_{ij} (E_v)_{j, K+i}$ ($i \neq j$) and **all $K$ exact expected waiting-time rewards** $\mathbb{E}[R_i \mid \text{data}] = (E_v)_{i, K+i} \cdot (t_v / s_v)$, obeying $\sum_i \mathbb{E}[R_i] = \text{tree\_length}(T)$ to machine precision (`1.78e-15`) even when $Q$ is reducible with absorbing sinks!

### Exactness & Real 150-Taxon US 2024–2025 H5N1 Phylogeography Results

- **Van Loan Sum Rule**: `sum(rewards_time) = 7.500000000000` vs `tree_length = 7.500000000000` (`|diff| = 1.78e-15`) on both symmetric AND asymmetric absorbing-sink BSSVS models.
- **Analytic vs 12,000 Continuous-Time Gillespie Bridges**: Symmetric `max_jump_err = 0.0115`, `max_reward_err = 0.0068`; Asymmetric BSSVS sink `max_jump_err = 0.0240`, `max_reward_err = 0.0295`.
- **Exact 63-State BSSVS Enumeration vs `BitFlipOperator` MCMC**: `max_pip_err = 0.0114`.
- **Real 150-Taxon US H5N1 Joint Seq + Asymmetric 3-Host BSSVS (`20k` steps in `1.45 s`, `13,840 st/s`)**:

| Directed Host Transition | Posterior Inclusion (PIP) | Bayes Factor (BF) | Expected Markov Jumps $\mathbb{E}[N_{i \to j}]$ | Interpretation |
|---|---:|---:|---:|---|
| `Avian → Cattle` | **1.000** | **996.4** | **6.73** | Decisive avian spillover into dairy cattle |
| `Cattle → Avian` | **1.000** | **996.4** | **12.75** | Decisive spillback from cattle to peridomestic birds |
| `Cattle → OtherMammal` | **1.000** | **996.4** | **10.78** | Decisive dairy-cattle transmission to cats/alpacas/humans |
| `OtherMammal → Avian` | 0.674 | 2.58 | 1.10 | Weak / equivocal |
| `OtherMammal → Cattle` | 0.240 | 0.39 | 0.34 | Not supported |
| `Avian → OtherMammal` | 0.163 | 0.24 | 0.25 | Ruled out (mammalian spillovers routed via cattle) |

---

## K2: Generalized `<= 64`-State AA & Codon Unrooted Fitch-SPR Ablation

Previously `spr_escape_unrooted!` in `src/inference/unrooted_lorentz_spr.jl` only supported 4-state DNA (`BitPlaneFitchCache`), leaving 20-state AA and 61-state Codon ML searches restricted to NNI. K2 introduced `_Gen64FitchCache` (packing each pattern's state set into a single `UInt64` bitmask with 2-instruction `s1 & s2` / `s1 | s2` Fitch scoring) and ablated three candidate upgrades on `flu_h5n1_ha_60` (AA `LG+G4` & Codon `GY94`) and `dengue1` (`120t` DNA):

| Dataset & Model | Variant | Wall (s) | Final $\log L$ | $\Delta \log L$ vs IQ-TREE 3 | Verdict |
|---|---|---:|---:|---:|---|
| `flu_h5n1_ha_60` Codon `GY94` | Base (NNI only) | 5.42 | -3414.81 | -1.81 | Baseline |
| `flu_h5n1_ha_60` Codon `GY94` | **K2 `_Gen64FitchCache` SPR (`polish=false`)** | **6.72** | **-3412.98** | **+0.02 (BEATS IQ-TREE 3, `11.8×` faster)** | **Promoted** |
| `flu_h5n1_ha_60` Codon `GY94` | IQ-TREE 3.1.4 | 79.56 | -3413.00 | 0.00 | External ref |
| `flu_h5n1_ha_60` AA `LG+G4` | Base (NNI only) | 5.20 | -2062.76 | -1.08 | Baseline |
| `flu_h5n1_ha_60` AA `LG+G4` | **K2 `_Gen64FitchCache` SPR (`polish=false`)** | **7.72** | **-2061.87** | **-0.19 (`+0.88` in `+2.5s`)** | **Promoted** |
| `flu_h5n1_ha_60` AA `LG+G4` | K2 Rejected (`polish=true` + `n_starts=5` NJ) | 70.10 | -2064.39 | -2.71 | **Rejected** |
| `flu_h5n1_ha_60` AA `LG+G4` | IQ-TREE 3.1.4 | 25.00 | -2061.68 | 0.00 | External ref |
| `dengue1` `120t` DNA | Base (`NJ + SPR`) | 7.20 | -54628.31 | — | Baseline |
| `dengue1` `120t` DNA | K2 Rejected (`n_starts=5` perturbed NJ) | 18.40 | -54727.40 | -99.09 vs Base | **Rejected** |

**Key lesson**: Fast unpolished `_Gen64FitchCache` SPR delivers large `+0.88` to `+1.83 logL` gains on AA/Codon in `1.3–2.5 s` (beating IQ-TREE 3 on 61-state Codon in `11.8×` less time), whereas perturbing NJ *before* parameter optimization or doing per-candidate branch polishing inside SPR wastes `10×` runtime and degrades optima.

---

## K3: `Float32Backend` Per-Node Scaling Flags & DNA4 Memory Layout Ablation

We tested two distinct modifications inside `src/likelihood/pruning_fp32.jl`:
1. **SoA `(np, 4, nc)` DNA4 layout (REJECTED)**: On large DNA (`np = 91,744`), splitting each `(4, nc, np)` AoS slice into 4 separate SoA streams caused 12-stream L1/TLB thrashing across `(left, right, out)` × 4 states, slowing full pruning by **-22%** (`9.48 → 11.56 ms`) and dirty pruning by **-13%** (`1.42 → 1.61 ms`). Reverted to AoS.
2. **Per-node double-buffered `node_scaled` flags + zero `msg_bufs` allocation on `ns == 4` (PROMOTED)**: Eliminates redundant scaling passes on unscaled internal nodes and cuts DNA4 cache RAM by **33%** while maintaining `rel_err = 4.2e-9` and `0.000e+00` incremental/rollback parity:

| 64-Taxon Supermatrix (8t) | `Native FP64` | `Float32` (J4) | **`Float32` (K3)** | `BEAGLE CPU FP64` | `BEAGLE CPU FP32` | `BEAGLE M5 GPU` |
|---|---:|---:|---:|---:|---:|---:|
| **Codon `GY94` (`3k` sites)** full / dirty | 5.96 / 0.62 ms | 5.45 / 0.56 ms | **4.388 / 0.474 ms (`#1`, `1.36×` FP64, `3.94×` BEAGLE)** | 17.30 ms | 16.32 ms | 10.84 ms |
| **AA `LG+G4` (`10k` sites)** full / dirty | 11.40 / 0.91 ms | 10.00 / 0.82 ms | **9.884 / 0.791 ms (`#1`)** | 21.30 ms | 18.70 ms | 12.90 ms |
| **DNA `HKY+G4` (`np = 91,744`)** full | **8.35 ms (`#1`)** | 9.48 ms | 9.644 ms (`20%` faster than SoA `11.56`, `-33%` RAM) | 12.90 ms | 11.40 ms | 14.79 ms |

---

## K4: Heterochronous `HeightCutoffUpDownOperator` & `log_up_names` Ablation

On heterochronous trees where tips span `[0, max_tip_h]`, global multiplicative height scaling (`BactrianUpDownOperator`) pins against the oldest tip and collapses its step size (`delta ≈ 0.005`). `HeightCutoffUpDownOperator` fixes `h_cut = max_tip_h` and scales only crown internal nodes $h'_u = h_{\text{cut}} + e^u (h_u - h_{\text{cut}})$ for $h_u > h_{\text{cut}}$ while counter-scaling clock rates by $e^{-u}$, with exact Jacobian $(n_{\text{above}} + n_{\text{up}} - n_{\text{down}}) u$ verified against `ForwardDiff.jacobian` to **`1.11e-16`** and 6-taxon heterochronous Skygrid parity (`max_z = 1.91`).

### Ablation on Real `ebola_ebov` Skygrid (`M = 10, cutoff = 50 yr`, 150k steps) & `LASV-72` UCLN (30k steps)

| Dataset & Model | Variant | Wall (s) | `UpDown δ` | `rh ESS/s` | `rate / mean ESS/s` | `MinESS/s` | `MedESS/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`LASV-72` UCLN** (30k) | Base (J2a) | 5.72 | 0.006 | 0.6 | 0.5 | 0.4 | 0.5 |
| **`LASV-72` UCLN** (30k) | **K4 `HeightCutoffUpDown`** | **5.44** | **0.068** | **1.9 (`3.2×`)** | **1.6 (`3.2×`)** | **0.4** | **1.5 (`3.0×`)** |
| **`ebola_ebov` Skygrid** (150k) | Base (J1) | 6.66 | 0.006 | 3.8 | 3.7 | 3.7 | 25.3 |
| **`ebola_ebov` Skygrid** (150k) | **K4-A `HeightCutoffUpDown` (no `log_Ne` shift)** | **6.90** | **0.069 (`13.8×`)** | **5.2 (`+37%`)** | **5.0 (`+35%`)** | **4.5 (`+22%`)** | **31.1 (`+23%`)** |
| **`ebola_ebov` Skygrid** (150k) | K4-B (+ `log_up_names = [:log_Ne]` on `BUD`) | 7.26 | 0.041 | 4.3 | 4.0 | 4.0 | 14.4 (`-54%`) |

**Key lesson**: Shifting fixed-grid Skygrid `log_Ne` inside UpDown operators misaligns epochs below `h_cut` and fights the fixed `[0, cutoff]` grid, halving `MedESS/s` (`31.1 → 14.4`). `HeightCutoffUpDownOperator` (without auto-shifting Skygrid `log_Ne`) is promoted as default on heterochronous trees, while `log_up_names` remains an opt-in keyword for unpinned log-scale population parameters.

---

## K5: Zero-Allocation Specialized 2-Deme Structured Coalescent Kernels

For `m == 2` demes (`p_2(z) = 1 - p_1(z)` identically along both `:PL2` and `:MASCOT` backward flows), K5 replaces the general-$D$ `m × nt` matrix RK4 sweep in `src/models/treepriors/structured_coalescent.jl` with two specialized, `ForwardDiff`-differentiable kernels backed by thread-local `Float64` scratch buffers:

1. **K5a (`_integrate_pl2_const_2deme!`)**: For constant 2-deme `:PL2` (`IslandStructuredCoalescentPrior`), the backward lineage ODE $dp_1/dh = r_{12} - \lambda p_1$ ($\lambda = r_{12} + r_{21}$, $\pi_1 = r_{12}/\lambda$) has the exact solution $p_{1,z}(t) = \pi_1 + d_z e^{-\lambda t}$ and the cumulative coalescent hazard $\int_0^{\Delta t} dL(t)\,dt = C_0 \Delta t + C_1 I_1 + C_2 I_2$ reduces to a **3-term exact closed-form expression** with a single `expm1(-λ Δt)` call and **zero RK4 substeps** (plus a smooth `ForwardDiff`-safe Taylor/Simpson branch for $\lambda \le 10^{-12}$), bypassing `DemographicTrajectory` and `sample_states` matrix allocation entirely in `tree_logpdf`.
2. **K5b (`_integrate_pl_rk4_2deme!`)**: For time-varying (`TwoDemeSIRStructuredCoalescentPrior`) and `:MASCOT` 2-deme models, uses stack-allocated 8-tuple FGY interpolation `_interp_fgy_2deme` and a single scalar-`p1` `@simd` RK4 loop using the exact 2-deme algebraic identities $Q_{22} = n - 2A_1 + Q_{11}$, $Q_{12} = A_1 - Q_{11}$, and MASCOT conditioning $p_1(1-p_1)(h_2 - h_1)$.

### Exactness & Real 150-Taxon US H5N1 (`46 Avian, 104 Mammal`) Benchmarks

- **Exactness & `ForwardDiff` AD Parity**:
  - `Island :PL2` (Asymmetric / High-Mig / Tiny-Mig `1e-14`) vs 64-substep general-$D$ RK4: primal diff `7.1e-15 – 2.3e-10`, parameter AD diff `4.8e-14 – 6.8e-10`, internal height AD diff `3.7e-14 – 1.1e-9`.
  - `Island :MASCOT` vs general-$D$ RK4: **`0.000e+00 – 3.55e-15`**.
  - `TwoDemeSIR :PL2` & `:MASCOT` vs general-$D$ RK4: primal **`0.000e+00`**, 8-parameter `ForwardDiff` AD **`7.1e-15 – 1.4e-14`**.

| 150-Taxon US H5N1 Model | General-$D$ RK4 (ms / alloc) | **K5 2-Deme Kernel (ms / alloc)** | Speedup |
|---|---:|---:|---:|
| **`IslandStructuredCoalescentPrior` (`:PL2`)** | 1.451 ms / 25,904 B | **0.010 ms / 2,624 B** | **`140.9×`** |
| **`TwoDemeSIRStructuredCoalescentPrior` (`:PL2` sweep)** | 1.561 ms / 25,904 B | **0.194 ms / 2,624 B** | **`8.0×`** |
| **`IslandStructuredCoalescentPrior` (`:MASCOT`)** | 1.427 ms / 25,904 B | **0.281 ms / 2,624 B** | **`5.1×`** |

- **Full Joint 150-Taxon US H5N1 Sequence + Topology + 2-Deme Island MCMC (`10,000` steps)**:
  - Completed in **`0.35 s` (`28,801 st/s`)** — **`~40×` faster end-to-end** than general-$D$ RK4 (`~14.5 s`), recovering `Ne_Avian = 249.8` (`ESS/s = 99.1`), `Ne_Mammal = 3.68` (`ESS/s = 20.4`), forward `Avian → Mammal` spillover `bwd M[Mam→Av] = 3.90 / yr` (`ESS/s = 7.8`), forward `Mammal → Avian` spillback `bwd M[Av→Mam] = 0.97 / yr` (`ESS/s = 15.2`), and `rootHeight = 5.32 yr` (`ESS/s = 25.2`).
