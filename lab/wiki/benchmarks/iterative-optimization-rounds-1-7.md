---
okf_version: "0.3"
type: benchmark
title: Iterative Performance Optimization & Profiling Audit (Rounds 1–7)
summary: Seven-round static code review and empirical CPU/allocation profiling campaign across pruning, O(N) adjoints, DAG/NUTS, MCMC operators, tree priors, structured coalescent ODEs, phylogeography, ML search, and tree builders on Apple M5 Max (Julia 1.13.4, 4 threads).
status: complete
created: "2026-12-13"
updated: "2026-12-13"
tags: [optimization, profiling, performance, adjoint, pruning, mcmc, treepriors, phylogeography]
---

# Iterative Performance Optimization & Profiling Audit (Rounds 1–7)

## Methodology

Every optimization round followed a strict measure-verify-keep discipline on Apple M5 Max (`Julia 1.13.4`, `-t 4`):

1. **Static review + empirical CPU & allocation profiling** (`Profile.@profile`, `Profile.Allocs.@profile`, `@code_warntype`, per-operator microbenchmarks).
2. **Controlled before/after benchmarking** using a unified 30-metric benchmark covering DNA100 (4,000 bp, 2,262 patterns), AA60 LG+G4 (108 patterns), COD40 GY94 (121 patterns), O(N) branch & full adjoints, tree priors & analytical height gradients, structured coalescent ODEs, discrete/continuous phylogeography, end-to-end MCMC (MH, NUTS, UCLN+Skygrid), and `fit_ml`.
3. **Zero-regression verification** under `--check-bounds=yes -t 4` with exact numerical parity (ForwardDiff, finite differences, deep-tree underflow scaling, and hybrid NUTS→incremental cache coherence).
4. **Honest rejection of false leads**: hypothesized optimizations that proved neutral or regressive were reverted or refined (e.g., `blk = 64` tiling on AA60/COD40 adjusted to `blk = 256`; initial branched `msg_bufs`-free DNA4 adjoint kernels that regressed +12–15% due to register spilling were replaced by thread-private L2-tiled `cp_t`/`msg_t`/`up_t` kernels; `ExactRepeat` incremental threading on 1 dirty node was kept after measuring a 2.0–3.1× speedup; `UCLNClock` vector aliasing was skipped to preserve value-isolation safety).

---

## Summary of Results (Baseline vs Final, `-t 4`)

| Benchmark | Baseline (`078a476`) | Final (Round 7) | Speedup | Alloc Change |
| :--- | ---: | ---: | ---: | ---: |
| `DNA100 full (Native)` | `0.785 ms` (`1,632 B`) | **`0.559 ms`** (`2,032 B`) | **1.40×** | ~flat |
| `DNA100 incr 1-node (Native)` | `0.151 ms` (`1,632 B`) | **`0.081 ms`** (`2,032 B`) | **1.86×** | ~flat |
| `DNA100 full (ExactRepeat)` | `0.242 ms` (`10,768 B`) | **`0.150 ms`** (`2,576 B`) | **1.61×** | **4.2× less** |
| `DNA100 incr 1-node (ExactRepeat)` | `0.133 ms` (`2,512 B`) | **`0.079 ms`** (`2,576 B`) | **1.68×** | ~flat |
| `DNA100 full (Float32)` | `0.637 ms` (`2,288 B`) | **`0.411 ms`** (`2,064 B`) | **1.55×** | ~flat |
| `AA60 LG+G4 full (Native)` | `1.154 ms` (`16 B`) | **`0.311 ms`** (`1,952 B`) | **3.71×** | 4-thread |
| `AA60 LG+G4 full (ExactRepeat)` | `0.402 ms` (`5,760 B`) | **`0.264 ms`** (`128 B`) | **1.52×** | **45× less** |
| `AA60 LG+G4 full (Float32)` | `1.065 ms` (`240 B`) | **`0.294 ms`** (`1,984 B`) | **3.62×** | 4-thread |
| `COD40 GY94 full (Native)` | `1.378 ms` (`144 B`) | **`0.355 ms`** (`1,952 B`) | **3.88×** | 4-thread |
| `COD40 GY94 full (Float32)` | `0.963 ms` (`208 B`) | **`0.268 ms`** (`1,888 B`) | **3.59×** | 4-thread |
| `DNA100 branch gradient` | `5.509 ms` (`793,872 B`) | **`1.274 ms`** (`1,808 B`) | **4.32×** | **439× less** |
| `DNA100 full adjoint` | `4.895 ms` (`18,704 B`) | **`1.520 ms`** (`4,048 B`) | **3.22×** | **4.6× less** + `-85 MB` cache |
| `AA60 full adjoint` | `5.649 ms` (`81,280 B`) | **`1.360 ms`** (`19,648 B`) | **4.15×** | **4.1× less** |
| `ConstantCoalescent grad (100t)` | `0.003 ms` (`3,344 B`) | **`0.001 ms`** (`16 B`) | **3.0×** | **209× less** |
| `Skygrid(20) logpdf (100t)` | `0.006 ms` (`3,344 B`) | **`0.001 ms`** (`16 B`) | **6.0×** | **209× less** |
| `Skygrid(20) grad (100t)` | `0.089 ms` (`228,992 B`) | **`0.001 ms`** (`16 B`) | **89.0×** | **14,312× less** |
| `BDSKY(5) logpdf (100t)` | `0.004 ms` (`544 B`) | **`0.002 ms`** (`16 B`) | **2.0×** | **34× less** |
| `IslandSC 2d PL2 (60t)` | `0.004 ms` (`1,056 B`) | **`0.002 ms`** (`1,056 B`) | **2.0×** | ~flat |
| `IslandSC 3d PL2 (60t)` | `0.046 ms` (`1,056 B`) | **`0.021 ms`** (`1,056 B`) | **2.19×** | ~flat |
| `TwoDemeSIR PL2 (60t, cached/fresh)` | `0.060 ms` (`1,056 B`) | **`0.014 / 0.021 ms`** | **2.9–4.3×** | ~flat |
| `DiscreteTrait 5-state sym (100t)` | `0.009 ms` (`144 B`) | **`0.006 ms`** (`144 B`) | **1.50×** | ~flat |
| `MarkovJumps 5-state (100t)` | `0.838 ms` (`1.34 MB`) | **`0.044 ms`** (`91.9 KB`) | **19.0×** | **14.6× less** |
| `BrownianTrait / RRWTrait 2D (100t)` | `0.007 ms` (`9,200 B`) | **`0.001–0.002 ms`** (`16 B`) | **3.5–7.0×** | **575× less** |
| `MCMC DNA100 GTR+G4+Strict MH` | `1,713.6 st/s` | **`2,669–2,779 st/s`** | **1.56–1.62×** | — |
| `MCMC DNA100 GTR+G4+Strict NUTS` | — (`643 st/s` R5) | **`782–852 st/s`** | **+22–32% vs R5** | — |
| `MCMC DNA80 HKY+G4+UCLN+Skygrid` | `989.0 st/s` | **`1,528.8 st/s`** | **1.55×** | — |
| `fit_ml DNA50 GTR+G4 (3 rounds)` | `0.189 s` | **`0.021 s`** | **9.0×** | — |
| `fit_ml AA50 LG+G4 (3 rounds)` | `0.119 s` | **`0.036 s`** | **3.3×** | — |

---

## Round-by-Round Key Optimizations

### Round 1 — DAG, Gradients, HMC/NUTS & `fit_ml`
* Eliminated per-call `dP` recomputation and dynamic dispatch in `src/likelihood/gradients.jl` (`_compute_all_dP_from_P!` from cached `P_bufs`), fused Fréchet adjoint accumulation in `src/models/substitution/reversible.jl`, zero-alloc bijector pullbacks in `src/dag/bijectors.jl`, concrete function barriers in `src/dag/dag.jl`, and preallocated scratch / directional local NNI tightening in `src/inference/hmc.jl`, `src/inference/ml_map.jl`, and `src/likelihood/directional_local.jl`.

### Round 2 — Core Pruning & Site-Repeat Engines
* Eliminated `Core.Box` closure boxing across `src/likelihood/site_repeats.jl` and `src/likelihood/pruning_fp32.jl` (`AA60 ExactRepeat` allocs `5,760 B → 128 B`, 45× reduction).
* Added fast 1-`log` scaled/unscaled root contractions, L2-friendly `blk = 256` tiling in `src/likelihood/pruning.jl`, SIMD/BLAS `_repeat_contract_multifurcating!`, and `BLAS.set_num_threads(1)` guards; zero-allocated helpers in `nucleotide.jl`, `rhas.jl`, and `clocks.jl`.

### Round 3 — MCMC Operators, Checkpointing & Trees
* Added scoped `_checkpoint_node!` / `_rollback_node!` in `src/dag/dag.jl` (zero `TimeTree` copies on non-tree moves; `BactrianScaleOperator(:Ne)` now `2.1 µs / 80 B`).
* Added $O(1)$ local undo paths on `WideExchangeOperator`, `UnrootedNNIOperator`, `BranchLengthScaleOperator`, `CoordinatedHeightRateOperator`, and `UCLNRateSwapOperator`; wired $O(\text{depth})$ incremental `BactrianVectorScaleOperator` into `default_operators`; added homochronous zero-pruning fast path in `BactrianUpDownOperator`.
* Hoisted node lookups + alias-safe buffers in `StructuredCoalescentBlockOperator`, added concrete `fitch_bp` barrier + $O(N)$ top-$K$ selection in `LorentzSPROperator`/`UnrootedLorentzFitchSPROperator`, and optimized `src/trees/sparse_init.jl` with branch-and-bound leaf search.
* Fixed multi-partition `_collect_dirty_postorder!(..., model_changed)` across `pruning.jl`, `pruning_fp32.jl`, and `site_repeats.jl`.

### Round 4 — Tree Priors, Structured Coalescent & Phylogeography
* Implemented exact zero-alloc $O(N)$/$O(N \log N)$ analytical height gradients & evaluators for `ConstantCoalescentPrior`, `SkylineCoalescentPrior`, `SkygridCoalescentPrior`, `BirthDeathPrior`, `BirthDeathSkylinePrior`, `CollapsedConstantCoalescentPrior`, and `CollapsedPiecewiseCoalescentPrior` (`Skygrid(20) grad`: `0.089 ms / 229 KB → 0.001 ms / 16 B`, **89× faster**), avoiding nested-closure `Core.Box` traps via top-level `@inline` helpers.
* Added `NonReversibleEigenCache`, rank-1 spectral Daleckii-Krein accumulation for `expected_markov_jumps_and_rewards` / `markov_jump_skyline` (**19× faster**), $O(1)$ `log_pmf_by_s` BSSVS table, and disconnected BSSVS short-circuiting in `src/models/substitution/discrete_trait.jl`.
* Added zero-alloc TLS `_ContTraitScratch`, binary-node & 2D scalar fast paths, and Cholesky solve `W = LA \ P; W'W` in `src/models/continuous_traits.jl` (**3.5–7× faster, 16 B**).
* Added exact 2-scalar affine collapse + Stage-4→Stage-1 FGY reuse in `_integrate_pl_rk4_2deme!`, exact spectral closed-form integral for constant $D \ge 3$ `:PL2`, cached ODE trajectories on `ODEStructuredCoalescentPrior`, and hoisted allocations out of `_integrate_ql_rk4!` in `src/models/treepriors/structured_coalescent.jl`.

### Round 5 — `SkygridBlockOperator` `IsoNormal` Fix & Initial Zero-`msg_bufs` Adjoint
* Fixed `_skygrid_laplace_proposal!` in `src/inference/bactrian_operators.jl` to dispatch `IsoNormal` / `ZeroMeanIsoNormal` onto the $O(M)$ tridiagonal solver (**`165 µs / 208 KB → 8.5 µs / 13 KB`**, **19.4× faster**).
* Added `subs_buf` reuse in `ContinuousBlockLogDensity`, contiguous 3D `P_all` in Markov jumps, and `spec_cache` on `IslandStructuredCoalescentPrior`.
* Eliminated `Core.Box` variable sharing in DNA4 adjoint fast paths by extracting top-level `_dna4_branch_gradient_nomsg!` / `_dna4_full_adjoint_nomsg!` helpers.

### Round 6 — Thread-Private L2-Resident Tiled DNA4 Adjoint, Typed Operators & In-Place NJ/UPGMA
* Replaced full-alignment DNA4 `msg_bufs` (57 MB) + `up_partials` (28 MB) and preorder `P*cp` recomputation with compact thread-private L2 tiles (`tile_cp_thr`, `tile_msg_thr`, `tile_up_thr`, `tile_sc_thr` of shape `4 × 64 × nc × nint`), zero-overhead on-demand tile scaling retry, branchless `4 × 5` `H_acc` tip accumulation, and double-buffered `partials_valid` cache coherence (`DNA100 branch gradient` **`1.274 ms`**, `DNA100 full adjoint` **`1.520 ms`**, `NUTS` **`782–852 st/s`**).
* Fixed `Float64(dag[sym])::Any` boxing across `bactrian_operators.jl`, `operators.jl`, and `avmvn_operator.jl` (`UCLNStdevRescaleOperator` allocs `29.2 KB → 6.3 KB`, `BactrianUpDownOperator` / `HeightCutoffUpDownOperator` `19.6 KB → 7.0 KB`).
* Rewrote `neighbor_joining` and `upgma` in `src/trees/builders.jl` to update `D` in-place ($O(N^2)$ memory instead of $O(N^3)$ allocations).

### Round 7 — AA20/Codon61 Multi-Threading Thresholds & Convergence Audit
* Lowered the pattern-count threading threshold for `ns > 4` (`min_np_thr = 32`, `min_blk = 16`) in `pruning.jl`, `pruning_fp32.jl`, and `gradients.jl`, unlocking 4-thread parallel BLAS pruning on realistic 100-pattern AA/Codon alignments (**`AA60 full (Native)` `0.704 → 0.311 ms`**, **`COD40 full (Native)` `0.881 → 0.355 ms`**, **`AA60 full adjoint` `1.829 → 1.360 ms`**).
* Added `Float32TreeLikelihoodCache` to NRPT's `_set_dag_threaded!` guard in `src/inference/nrpt.jl`, guarded `partitioned_loglikelihood` against nested `@threads :static`, and made `BeagleTreeLikelihoodCache` force a full prune on model/rate changes and initial `clamp!` evaluation.
* Final profiling confirmed compute/cache saturation across all hot paths (`87%` 4-thread utilization on L2-tiled DNA4 adjoint, `16 B` zero-alloc tree priors & continuous traits, and verified 2–3× incremental speedup on `ExactRepeat`).
* Verified **35,474 / 35,474 tests passing (0 failed, 0 errored)** across the entire package test suite under `--check-bounds=yes -t 4` (`test/runtests.jl`).
