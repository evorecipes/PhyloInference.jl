---
type: Reference
title: Master Experiment Ledger (Promoted, Opt-In & Rejected/Deferred Mechanisms)
description: Complete index of all controlled ablation experiments (A/M1-M6, R1-R3, Lorentz H1-H3, E1-E4, F1-F4, G1-G4, H1-H5, I1-I5, J1-J5, K1-K5, L1-L5, and M1-M5) documenting every promoted, opt-in, and rejected/deferred mechanism so the full experimental record is preserved in lab/wiki after local worktree/branch cleanup.
tags: [benchmarks, ablation, ledger, governance, reproducibility]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-13T00:45:00Z" }
sources:
  - id: mech-ablation
    resource: mechanism-ablation-study.md
    title: "Algorithmic Mechanism Ablation Study"
  - id: r1-r3
    resource: adaptive-reconstruction-ablation.md
    title: "Adaptive Tree Reconstruction & Likelihood Ablation (R1-R3)"
  - id: lorentz
    resource: lorentz-hyperboloid-ablation.md
    title: "Lorentz Hyperboloid Tree Representations & Ablation (H1-H3, E1-E4, F1-F4)"
  - id: g1-g4
    resource: g1-g4-optimization-and-models.md
    title: "G1-G4 Optimization Ablation & Real-Data Model Extensions"
  - id: h1-h5
    resource: h1-h5-hybrid-ucln-outbreaks-codon.md
    title: "H1-H5 Ablation & Real-Data Extensions"
  - id: i1-i5
    resource: i1-i5-adjoint-ucln-aa-skygrid-ode.md
    title: "I1-I5 Ablation & Extensions"
  - id: j1-j5
    resource: j1-j5-skygrid-ucln-ml-fp32-phylogeography.md
    title: "J1-J5 Ablation & Extensions"
  - id: k1-k5
    resource: k1-k5-bssvs-spr-soa-updown-2deme.md
    title: "K1-K5 Ablation & Extensions"
  - id: l1-l5
    resource: l1-l5-3deme-glm-crown-spr-fp32.md
    title: "L1-L5 Ablation & Extensions"
  - id: m1-m5
    resource: m1-m5-fp64-scblock-uclnhyper-rrw-dirml.md
    title: "M1-M5 Ablation & Extensions"
---

# Master Experiment Ledger

This ledger consolidates the outcomes of every controlled isolated-worktree ablation study conducted during `PhyloInference.jl` development. Rejected and deferred experimental branches were intentionally omitted from the public repository (`main` contains only promoted and opt-in verified mechanisms), while all quantitative findings and rationales are preserved here and in the linked evaluation reports.

## 1. Promoted Mechanisms (Active on `main`)

| Series | Promoted Mechanism(s) | Default / Opt-In | Report |
|---|---|---|---|
| **A / M1–M6** | Bactrian proposals + `CoordinatedHeightRateOperator` + `BactrianUpDownOperator` (M1), `CollapsedConstantCoalescentPrior` (M2), Zanella `:exact_local` locally balanced topology moves (M3b), `sample_nrpt` parallel tempering (M5), rooted `CCD`/`SBN` proposals (M6) | M1 default; M2/M3b/M5/M6 opt-in | [mechanism-ablation-study.md](mechanism-ablation-study.md) |
| **R1–R3** | `ExactRepeatBackend` (`SiteRepeatLikelihoodCache`, R1), $O(1)$ directional Newton + 4-subtree NNI for `fit_ml` (R2a), `BitPackedDNA` + `SparseDistanceOracle` + `adaptive_placement_tree` + `date_unrooted_tree` (R3) | R1 via `AutoBackend()`, R2a auto for unrooted $n \ge 80$ (expanded in M5), R3 utility | [adaptive-reconstruction-ablation.md](adaptive-reconstruction-ablation.md) |
| **Lorentz H1, E1–E3, F1–F4** | `LorentzSPROperator` (H1), defensive fallback & NRPT tempering (E1), `recenter_lorentz_spr!` (E2), exact 3×3-Jacobian UCLN rate coordination (E3a), 64-pattern Bit-Plane Fitch Zanella SPR (E3b), full-tree bit-plane Fitch (`full_fitch=true, beta=0`, F1), `UnrootedLorentzFitchSPROperator` & `fit_ml(use_spr=true)` (F3), 20-state AA & multi-partition Fitch (F4) | Opt-in (`lorentz_spr=true`, `use_spr=true`) | [lorentz-hyperboloid-ablation.md](lorentz-hyperboloid-ablation.md) |
| **G1–G4** | Zero-copy `rmap_slot` / 1-`log` root contraction / `AutoBackend` (G1), open-support slide guard + scalar `AVMVNOperator` (G2), sparse-overlay `BitPlaneFitchCache` + popcount (G3) | G1/G3 default; G2 scalar `AVMVN` opt-in | [g1-g4-optimization-and-models.md](g1-g4-optimization-and-models.md) |
| **H1–H5** | Hybrid tiered `SiteRepeatLikelihoodCache` (H1), `UCLNStdevRescaleOperator` + exact $2n-2$ `BranchRatePrior` (H2), `warmstart_timetree` (H3), analytical TempEst `clock_signal_check` + serial `BDSKY` fix (H4) | H1/H2 default; H3/H4 utilities | [h1-h5-hybrid-ucln-outbreaks-codon.md](h1-h5-hybrid-ucln-outbreaks-codon.md) |
| **I1–I5** | Single-barrier 8t fused SIMD adjoint + `SiteRepeat` adjoint delegation (I1), `UCLNRateSwapOperator` + `UCLNNonCenteredHMCOperator` (I2), threaded `P_bufs` + compact-tip AA/Codon kernels (I3), `SkygridBlockOperator` + `BactrianVectorSlideOperator` (I4), multi-partition `clear_dirty!` fix (I5) | I1/I2-swap/I3/I4/I5 default; I2-HMC opt-in | [i1-i5-adjoint-ucln-aa-skygrid-ode.md](i1-i5-adjoint-ucln-aa-skygrid-ode.md) |
| **J1–J5** | Conjugate Gamma Gibbs `tau` + $O(M)$ tridiagonal Cholesky in `SkygridBlockOperator` (J1), `CoordinatedSubtreeRateOperator` + `UCLNJointHeightRateHMCOperator` (J2), safe `min_alpha=0.02` + opt-in ML perturbation pool (J3), `Float32Backend` (J4), `DiscreteTraitAlphabet` / sym & asym `DiscreteTraitModel` + ancestral reconstruction (J5) | J1/J2-coord/J3-floor default; J2-HMC/J3-pool/J4/J5 opt-in | [j1-j5-skygrid-ucln-ml-fp32-phylogeography.md](j1-j5-skygrid-ucln-ml-fp32-phylogeography.md) |
| **K1–K5** | BSSVS (`BSSVSIndicatorPrior`, `BitFlipOperator`, `bssvs_bayes_factors`) + Van Loan `expected_markov_jumps_and_rewards` (K1), `_Gen64FitchCache` AA/Codon SPR (K2), `Float32Backend` per-node `node_scaled` + zero DNA4 `msg_bufs` (K3), `HeightCutoffUpDownOperator` (K4), zero-alloc 2-deme structured coalescent kernels (K5) | K2/K3/K4/K5 default; K1 model/utilities | [k1-k5-bssvs-spr-soa-updown-2deme.md](k1-k5-bssvs-spr-soa-updown-2deme.md) |
| **L1–L5** | $M_0$-collapsed matrix-exponential Boole kernel for constant $D \ge 3$ `Island :PL2` + flat-buffer `TwoDemeSIR` ODE (L1), `GLMDiscreteTraitModel` + sub-interval Van Loan `markov_jump_skyline` (L2), `HeteroCoordinatedCrownRateOperator` + epoch-filtered Skygrid UpDown (L3), `Float32TreeLikelihoodCache` full-adjoint delegation fix (L4), `Float32Backend` per-thread L1/L2 `msg` scratch + pure-FP32 `SGEMM` `P_bufs` + zero compact-tip RAM (L5) | L1/L3/L4-fix/L5 default; L2 model/utilities | [l1-l5-3deme-glm-crown-spr-fp32.md](l1-l5-3deme-glm-crown-spr-fp32.md) |
| **M1–M5** | Native FP64 `TreeLikelihoodCache` lazy adjoint buffers + per-thread L1/L2 scratch (`3.1×–3.4×` less RAM, M1), `StructuredCoalescentBlockOperator` + `structured_coalescent_ancestral_states` (M2), zero-pruning `UncorrelatedRelaxedClock` `evaluate!` guard + `UCLNHyperparameterBlockOperator` (M3), $O(N)$ `BrownianTraitModel` & Lemey et al. (2010) `RRWTraitModel` continuous phylogeography (M4), $O(ns)$ BLAS `transition_012!` + eigenspace $Z_{k,p,c}$ Newton solver for AA/Codon `fit_ml` (M5) | M1/M2/M3a/M3b(`w=4`)/M5 default; M4 model | [m1-m5-fp64-scblock-uclnhyper-rrw-dirml.md](m1-m5-fp64-scblock-uclnhyper-rrw-dirml.md) |

---

## 2. Rejected & Deferred Experiments (Excluded from Public Repo)

| Experiment | Former Branch | Reason Rejected / Deferred | Quantitative Evidence | Source Report |
|---|---|---|---|---|
| **M4: Pattern-Subset Delayed Acceptance** | `exp/delayed-acceptance` | Worse ESS/s and `z-RMSE` across all 3 suites due to false rejections & screening overhead on fast SIMD pruning | Regressed on `ebov100`, `ucln20`, and `multimodal12` | [mechanism-ablation-study.md](mechanism-ablation-study.md) |
| **R2b: Path-Only Directional MCMC Narrow Exchange** | `exp/directional-local` | Path upward message rebuild was slower than direct incremental dirty-path pruning during MCMC | `10.1k` vs `13.2k st/s` (`-23%` throughput) | [adaptive-reconstruction-ablation.md](adaptive-reconstruction-ablation.md) |
| **H2: Differentiable Lorentz Soft-Tree & STE ML** | `exp/lorentz-diff-ml` | Non-convex continuous relaxation trapped far below discrete NNI/SPR ML optima and orders of magnitude slower | `114×` slower (`fit_ml_lorentz_soft`), `-95` to `-376 logL` worse (`ste`) | [lorentz-hyperboloid-ablation.md](lorentz-hyperboloid-ablation.md) |
| **H3: Auxiliary-Variable Lorentz Bridge HMC** | `exp/lorentz-bridge-hmc` | Bridge overhead and low topology crossing rate degraded both throughput and estimation accuracy | `4×–7×` slower and `2×–7×` worse `z-RMSE` / ESS/s | [lorentz-hyperboloid-ablation.md](lorentz-hyperboloid-ablation.md) |
| **E4: Multi-Window Lorentz Embedding Mixture** | `exp/e4-multi-embedding` | Added embedding maintenance complexity with no gain over single-embedding E3b / F1 bit-plane Fitch | Neutral/worse than E3b across all 4 suites | [lorentz-hyperboloid-ablation.md](lorentz-hyperboloid-ablation.md) |
| **G2 (`avmvn_tree = true`)** | `exp/g2-avmvn-block` | Jointly scaling `TimeTree` inside AVMVN hurt heterochronous `rootHeight`/`rate` mixing due to tip-pinning | Lower `rh`/`rate` ESS on `LASV-72`; kept `avmvn_tree = false` | [g1-g4-optimization-and-models.md](g1-g4-optimization-and-models.md) |
| **K2 / L4a: Branch-Polished SPR & 5-Start Perturbed NJ** | `exp/k2-ml-dir-spr-multistart`, `exp/l4-local5-spr-fp32-ml` | Local 4-edge parabolic polish inside `spr_escape_unrooted!` multiplied wall time without meaningful `logL` gain | `5.1×–7.5×` slower on `flu_h5n1_ha_60` / `mers_spike_60` AA for `0.00–0.03 logL` | [k1-k5-bssvs-spr-soa-updown-2deme.md](k1-k5-bssvs-spr-soa-updown-2deme.md), [l1-l5-3deme-glm-crown-spr-fp32.md](l1-l5-3deme-glm-crown-spr-fp32.md) |
| **K3: 12-Stream SoA `(np, 4, nc)` DNA4 Layout** | `exp/k3-soa-dna-fp32` | 12 concurrent memory streams caused L1/TLB thrashing on large alignments | `-22%` slower on `np = 91,744` DNA4 vs AoS `(4, np, nc)` | [k1-k5-bssvs-spr-soa-updown-2deme.md](k1-k5-bssvs-spr-soa-updown-2deme.md) |
| **K4: Auto-Shifted Skygrid `log_up_names` (All Epochs)** | `exp/k4-heterochronous-updown` | Shifting fixed-grid epochs below `h_cut` distorted Skygrid trajectory when tips were pinned | Halved `MedESS/s`; superseded by L3b epoch-filtered `epochs >= h_cut` | [k1-k5-bssvs-spr-soa-updown-2deme.md](k1-k5-bssvs-spr-soa-updown-2deme.md) |
| **L4b: `use_fp32_search` inside `fit_ml`** | `exp/l4-local5-spr-fp32-ml` | FP64 L-BFGS adjoints dominated `> 85%` of `fit_ml` runtime on small `np`, making FP32 topology screening neutral | `3.52` vs `3.53 s`, `8.72` vs `8.68 s`; superseded by M5 eigenspace Newton (`0.11 s`) | [l1-l5-3deme-glm-crown-spr-fp32.md](l1-l5-3deme-glm-crown-spr-fp32.md) |
| **M3c: Inflated `ucln_ncp_weight = 12.0`** | `exp/m3-ucln-zero-pruning-hyper` | 3-seed ablation showed doubling NCP weight diluted tree/rate moves on `dengue1-120t` once M3a zero-pruning skip was active | `-12%` `MinESS/s` on `dengue1-120t`; retained `ucln_ncp_weight = 6.0` | [m1-m5-fp64-scblock-uclnhyper-rrw-dirml.md](m1-m5-fp64-scblock-uclnhyper-rrw-dirml.md) |
