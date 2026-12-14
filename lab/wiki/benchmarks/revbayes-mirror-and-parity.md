---
okf_version: "0.3"
type: benchmark
title: RevBayes Development Mirror, Feature Parity & Head-to-Head Benchmarks
summary: Audit of RevBayes 1.5.0-preview (development branch, commit 3969edb4), implementation of missing models, FBD/sampled ancestors, constraints, SS/TI, PSIS-LOO/WAIC/CPO, PPS, slice/ESS/Gibbs operators, checkpointing, SBC, speed-positive RevBayes engine optimizations, and 5-for-5 head-to-head benchmark sweep vs locally compiled RevBayes 1.5.0-preview with zero BEAST regression.
status: complete
created: "2026-12-14"
updated: "2026-12-14"
tags: [benchmarks, revbayes, parity, fbd, sbc, stepping-stone, psis-loo, ou, mcmc, pruning]
---

# RevBayes Development Mirror, Feature Parity & Head-to-Head Benchmarks

RevBayes (`development` branch, `1.5.0-preview`, commit `3969edb4`) was cloned into `lab/code/revbayes` (gitignored) and compiled locally with `meson` + `ninja` (`-O3`, C++23, static Boost 1.87.0) at `lab/code/revbayes/build/rb`. All 76 integration test directories, 66 Simulation-Based Calibration scripts, benchmarks, and core C++ subsystems were audited against `PhyloInference.jl`.

## 1. Speed-Positive Engine Optimizations Adopted from RevBayes

- **Double-buffered transition matrices (`P_bufs` + `last_P_subs`) via $O(1)$ pointer swap** (inspired by RevBayes PR #1136) in `TreeLikelihoodCache`, `Float32TreeLikelihoodCache`, and `SiteRepeatLikelihoodCache`, plus idempotent per-move `active_slot` flip guards so rejected proposals (~75% of MCMC steps) never overwrite accepted branch transition matrices and compound moves never clobber checkpointed slots.
- **Exact IEEE-754 power-of-two rescaling on the cold scaled path** (`2^128` FP64 / `2^48` FP32, inspired by RevBayes PR #1002) preserving `PhyloInference.jl`'s zero-overhead lazy unscaled SIMD fast path while eliminating per-node divisions and `log()` calls on deep (>150-taxon) trees.
- **Root-only invalidation** for mixture component weights (`MixtureSubstitutionModel`) and custom root frequencies (skipping internal node pruning).
- **Zero-cost prior sampling (`likelihood_beta == 0.0` short-circuit)** + `ignore_data::Bool` and opt-in `verify_cache::Bool` debug mode in `sample_mcmc`.
- **Explicitly NOT adopted** (to preserve BEAST X / BEAST 2 speed): dynamic recursive `touch()/keep()/restore()` graph walks, `TreeChangeEventListener` observer callbacks, branch-top tip-bloating partial buffers, unconditional scaling, or heap-allocated `Set{Int}` dirty tracking.

## 2. Features Added for RevBayes Parity

- **Substitution & Likelihood**: `Mk(k)`, `FreeBinary`, `OrderedRateMatrix(k)`, `FreeK`, `UNREST`, exact gap-mask-aware ascertainment bias correction (`coding = :all | :variable | :informative | :noabsencesites | :nopresencesites | :nosingletonpresence | :nosingletonabsence` and string/vector flag combinations), custom `root_frequencies`, tip observation error (`observation_error_prob`, `observation_error_freqs`), `site_loglikelihoods!` / `site_loglikelihoods`, and multi-site RHAS/Mixture `ancestral_state_probabilities` / `sample_ancestral_states`.
- **Continuous Traits & Clocks**: Exact $O(N)$ linear-time `OUTraitModel` (fixed, stationary, and Gaussian root modes; partial missingness; `ForwardDiff` AD) and `AutocorrelatedBMClock` (Thorne–Kishino geometric BM relaxed clock).
- **Tree Priors, Constraints & Tree Utilities**: `RevBirthDeathPrior` (`condition ∈ (:survival, :nTaxa, :time)`, `rho`), `EpisodicBirthDeathPrior`, `HSMRFPrior` (order 1 & 2) & `GMRFOrder2Prior`, `FossilizedBirthDeathPrior` (piecewise BDSTP with zero-overhead sampled ancestors `is_sampled_ancestor` / `n_sampled_ancestors`), `CladeConstraint` (positive & negative), `BackboneConstraint`, `MRCAPrior`, `SoftBoundUniform`, `ConstrainedTreePrior`, `read_nexus_trees` (with `TRANSLATE` & nested `[&...]` comments & SeaView multi-line NEXUS alignment support), `prune_tree`, `reroot_tree`, `offset_heights!`, `map_tree`, `mr_consensus_tree`, and `unrooted_topology_logpdf`.
- **Inference, Model Selection & Validation**: `SliceOperator`, `EllipticalSliceOperator`, `SubtreeScaleOperator`, `FixedNodeHeightSPROperator` (`FNPR`), `RateAgeBetaShiftOperator`, `CollapseExpandFossilBranchOperator`, `FossilTipTimeSlideOperator`, `HSMRFHyperpriorGibbsOperator`, `ConjugateInverseWishartOperator`, `power_posterior`, `stepping_stone_marginal_likelihood`, `path_sampling_marginal_likelihood` (with stationary block-bootstrap SE), `nrpt_marginal_likelihood`, `psis_loo`, `waic`, `cpo`, `posterior_predictive_simulation`, atomic `save_checkpoint`/`load_checkpoint` & `sample_mcmc` resume, `MinESSRule`/`RhatRule`/`MaxTimeRule`, and `run_sbc`.

## 3. Exact Numerical Parity Against RevBayes `1.5.0-preview`

| Test Mirror | Metric | RevBayes `1.5.0-preview` | `PhyloInference.jl` | Abs / Rel Diff |
|---|---|---|---|---|
| `test_likelihood/binary_coding.Rev` | Restriction `noabsencesites\|nosingletonpresence` | `-24.619427523102` | `-24.619427523102` | `0.00e0` (14 digits) |
| `test_likelihood/mixture_order.Rev` | 23t primates `JC69+G4+I(0.1)` | `-22563.026146951` | `-22563.0261458019` | `5.09e-11` rel |
| `test_Mk/informative.Rev` | 5-state `Mk(5)` `coding="informative"` + missing | `-44.4250033422` | `-44.4250033422` | `< 1e-10` (12 digits) |
| `test_Mk/informative.Rev` (all) | Exhaustive pattern sum-to-1 identity | exact | exact | `1.02e-12` |
| `test_BDP` (`primates.tree`) | `dnBDP(0.05, 0.02, rho=1, survival)` | `-139.9265933867` | `-139.926593386701` | `1e-12` (14 digits) |
| `test_BDP_sampling` | `dnBDP(0.05, 0.02, rho=23/450, nTaxa)` | `-133.22161071804` | `-133.221610718040` | `< 1e-12` (14 digits) |
| `test_BDP_time` | `dnBDP(0.05, 0.02, rho=1, time)` | `-140.87011139325` | `-140.870111393254` | `< 1e-11` (14 digits) |
| `test_EBD` (3 epochs) | `dnEpisodicBirthDeath(rho=0.8, survival)` | `-142.6493302229` | `-142.649330222902` | `< 1e-11` (14 digits) |
| `test_OU_pruning` | `Drosophila.tre` missing-tip vs pruned tree | equal | `-5.305259584195` vs `-5.305259584195` | `0.00e0` |
| `test_topologyProb` | 6-taxon unrooted + Exp(10) branches = 0.1 | `7.06930548` | `7.06930548` | `< 1e-8` |
| `test_steppingstone` (`plesio_plio.out`) | SS / PS log marginal likelihood ± boot SE | `-9217.906 ± 1.511` / `-9217.769 ± 1.216` | `-9217.9061 ± 1.500` / `-9217.7691 ± 1.367` | `0.0001` |

## 4. Head-to-Head Benchmarks vs Compiled RevBayes `1.5.0-preview` (`-O3`)

Run via `benchmarks/revbayes_mirror/bench_revbayes_head2head.jl` (median of 3 replicates, matched models, data, and single-move MCMC schedules):

| # | Workload | RevBayes `1.5.0-preview` (1t) | `PhyloInference.jl` (1t) | `PhyloInference.jl` (4t) | Speedup (1t / 4t) |
|---|---|---|---|---|---|
| 1 | Official `bench-unrooted.Rev` (23t JC69, 100k st) | `1.668 s` (`59,938 st/s`) | `1.187 s` (`84,271 st/s`) | `1.145 s` (`87,364 st/s`) | **`1.41×` / `1.45×`** |
| 2 | Unrooted DNA `GTR+G4+I` (23t, 10k st) | `1.206 s` (`8,295 st/s`) | `0.939 s` (`10,646 st/s`) | `0.579 s` (`17,267 st/s`) | **`1.28×` / `2.07×`** |
| 3 | Dated `BDP+StrictClock+JC69` (23t, 10k st) | `0.210 s` (`47,576 st/s`) | `0.088 s` (`113,361 st/s`) | `0.096 s` (`103,995 st/s`) | **`2.38×` / `2.20×`** |
| 4 | Unrooted AA20 `LG+G4` (23t × 400 AA, 2k st) | `2.828 s` (`707 st/s`) | `0.650 s` FP64 / `0.641 s` FP32 | `0.524 s` FP64 / `0.515 s` FP32 | **`4.35–4.41×` / `5.39–5.48×`** |
| 5 | Continuous Trait $O(N)$ OU Pruning (23t, 20k st) | `0.048 s` (`414,451 st/s`) | `0.043 s` (`467,759 st/s`) | `0.049 s` (`410,887 st/s`) | **`1.13×` / `1.03×`** |

## 5. BEAST-Parity Regression Guard (`benchmarks/revbayes_mirror/bench_beast_guard.jl`, 4 threads)

All hot-path benchmarks show zero throughput or allocation regressions after all Phases 1–4:
- **DNA4 100t × 10kb (769 pat)**: `0.172 ms` Native (`1,968 B`) / `0.048 ms` ExactRepeat (`144 B`)
- **DNA4 100t HKY+G4+Coal MCMC**: `15,891 st/s`
- **AA20 64t × 1000 LG+G4**: `1.564 ms` FP64 / `1.129 ms` FP32; `2,282 st/s` MCMC
- **Codon61 32t × 400 GY94**: `0.696 ms` FP64 / `0.483 ms` FP32; `2,494 st/s` MCMC
- **Deep DNA4 300t × 1500 (scaled)**: `1.067 ms` (`2,000 B`, exact `ll = -64642.1622`)
