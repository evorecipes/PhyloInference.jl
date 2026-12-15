---
type: Architecture Decision Record
title: "ADR-004: Joint Phylogenetic MCMC with Marginal Genealogy Process (MGP) Priors"
description: Best-of-both-worlds dual-DAG delayed-acceptance architecture combining a deterministic Stage-1 surrogate DAG with an outer seeded exact particle-filter Stage-2 correction across PhyloInference.jl and Phylodynamics.jl.
tags: [architecture, phylodynamics, mgp, delayed-acceptance, pseudo-marginal, mcmc]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-14T17:05:00Z" }
sources:
  - id: phylodynamics-jl
    resource: https://github.com/evorecipes/Phylodynamics.jl
    title: Phylodynamics.jl repository
    author: "human:sdwfrost"
---

# Context

Joint Bayesian phylogenetic reconstruction under a stochastic Marginal Genealogy Process (MGP) prior targets

$$p(\mathcal T, \theta_{\text{seq}}, \theta_{\text{epi}}, t_0 \mid D) \propto p(D \mid \mathcal T, \theta_{\text{seq}})\, p_{\text{MGP}}(\mathcal T \mid \theta_{\text{epi}}, t_0)\, p(\theta),$$

where $p_{\text{MGP}}$ is evaluated unbiasedly by `Phylodynamics.run_rb_pf` (Rao–Blackwellized guided particle filtering) and approximated deterministically by `Phylodynamics.sc_mgp_surrogate_loglik` (Volz structured coalescent + Poisson sampling).

Naively wrapping `run_rb_pf` inside `ModelDAG`'s deterministic `tree_logpdf` fails for three reasons:
1. Running a particle filter on every NNI/SPR/height proposal is orders of magnitude slower than Felsenstein pruning.
2. Core `ModelDAG` routines (`evaluate!(; force_full=true)`, `verify_cache`, `NUTSOperator`, finite-difference height gradients) assume deterministic densities and would trigger Monte-Carlo-within-Metropolis (MCWM) bias or $2(n-1)$ PF calls per HMC leapfrog step.
3. Multi-step inner transitions overwrite single-move `_checkpoint_tree_local!` rollback slots.

Independent architectural reviews (Claude Code Opus 5.5 and Codex GPT-6.3 Astra) converged on a staged A → B architecture and identified several Phase-0 defects in `Phylodynamics.jl` that blocked topology-changing MGP inference.

# Decision

Adopt a **"Best of Both Worlds" Dual-DAG Delayed-Acceptance Architecture** spanning both packages:

1. **Phase 0 (`Phylodynamics.jl` foundations)**[^phylodynamics-jl]:
   - Replace the $O(n^2)$ Newick serialization/regex round-trip with a direct array builder `mgp_tree_from_arrays` (preserving typed sampled-ancestor collapsing and strict horizon validation).
   - Fix the multi-deme ($m > 1$) `@inbounds` out-of-bounds bug in `update_model_fsmarkov_guide!` / `run_rb_pf` via per-event shape verification (`_ensure_fsmarkov_guide_shape!`), `rebind_tree!`, and allocate-before-free peak slot capacity (`ntips + n_roots + 2`).
   - Split `sc_mgp_surrogate_loglik` into `sc_prepare_demography!` (memoizable ODE solve) and `sc_mgp_surrogate_tree_pass`.
   - Add deterministic seeded `pf_loglik_seeded!` (`StableRNG(seed)`) and zero-allocation `lbdp_exact_loglik(...; n0::Int)` requiring an explicit integer `n0`.
2. **Phase 1 (Deterministic priors & IS²/PSIS diagnostics)**:
   - Expose `LBDPExactPrior` (explicit `origin`, fixed `tf`, explicit `n0`) and `SCMGPSurrogatePrior` (memoized ODE demography per parameter vector) in `ext/PhyloInferencePhylodynamicsExt.jl`.
   - Provide `mgp_importance_diagnostics` reusing `psis_loo`'s GPD tail estimator (`_fit_gpd_k`) to measure surrogate-error variance $\hat\tau^2 = \mathrm{Var}(\log \hat L_2 - \log \tilde p)$ and Pareto $\hat k$.
3. **Phase 2 (Dual-DAG exact $K$-step Delayed Acceptance)**:
   - Keep `ModelDAG` 100% deterministic: `AbstractDualFidelityTreePrior` (`MGPPrior`) evaluates the deterministic surrogate inside `tree_logpdf`, while `supports_tree_hmc = false` and `tree_logpdf_and_height_gradient!` guards prevent accidental NUTS/finite-diff PF calls.
   - Maintain two independent `ModelDAG` instances (`current_dag`, `working_dag`, synced with zero tree/cache aliasing via `_sync_dag!`) plus the retained exact PF estimate `(curr_exact_ll, curr_surr_ll, curr_fp, curr_seed)` outside `ModelDAG`.
   - Run pure sequence/clock moves — and for $m=1$ untyped MGP, fixed-height topology moves (`NarrowExchangeOperator`, `WideExchangeOperator`, `FixedNodeHeightSPROperator`) — in an outer PF-free exact conditional block.
   - Execute $K$ strictly reversible Stage-1 transitions (`:random`, `:palindromic`, or `:symmetric_sweep`, with adaptation frozen before production and verified via `is_reversible`), then apply the exact Christen–Fox endpoint ratio $\log \alpha_2 = (\log \hat L_2(y, u^*) - \log \hat L_2(x, u)) - (\log \tilde p(y) - \log \tilde p(x))$, skipping symmetrically whenever `mgp_input_fingerprint` is unchanged.
   - Route `sample_mcmc(dag)` seamlessly to `sample_mgp_mcmc` whenever a model contains an `AbstractDualFidelityTreePrior`.

# Verification Summary

- **Phase 0 (`Phylodynamics.jl`)**: 52/52 targeted tests passed (builder parity with typed SAs, `lbdp_exact_loglik`, $m>1$ workspace reuse across differing topologies with identical event count, seeded PF bit-determinism, split SC surrogate).
- **Core DA (`test/test_delayed_acceptance.jl`)**: 28/28 passed (zero-aliasing `_sync_dag!`, NUTS/gradient guards, unbiased-noisy Stage-2 exactness with `verify_cache = true`, palindromic/symmetric sweeps, `sample_mcmc` routing, IS²/PSIS diagnostics).
- **End-to-end MGP (`test/test_mgp_extension.jl`)**: 90/90 passed:
  - V1–V2: Direct `TimeTree → MGPTree` builder parity and PF unbiasedness vs. `lbdp_exact_loglik(n0=1)`.
  - V3: `LBDPExactPrior` vs. `FossilizedBirthDeathPrior(condition=:time)` constant difference `< 1e-9` across varying `(λ, μ, ψ, χ, origin)` and perturbed heights.
  - V4 (prior-only exactness, `ignore_data=true`): Analytical `LBDPExactPrior` (`λ = 0.873 ± 0.211`, `origin = 5.159`, `rh = 3.763`) matched `MGPPrior(mode=:exact_jump, Np=192)` DA (`λ = 0.841`, `origin = 5.151`, `rh = 3.835`, Stage-2 acceptance = 66.8%) with `verify_cache = true`.
  - V5: Joint sequence + tree + MGP inference passed for both 1-deme SIR and 2-deme SEIR with `verify_cache = true`.
  - V6 (negative control): Non-reversible fixed scan demonstrably broke invariance (`err > 1e-3`), while `:random`, `:palindromic`, and `:symmetric_sweep` were exact (`err < 1e-14`).
- **Full `PhyloInference.jl` regression suite**: 35,861/35,861 tests passed under `--warn-overwrite=yes`.
- **Phase 3 optimizations (`Phylodynamics v0.2.0` / `PhyloInference v0.3.0`)**:
  - **Prefix-checkpointed PF (`PFPrefixCheckpoint`, `pf_loglik_prefix!`)**: Per-event independent RNG seeds (`StableRNG(event_seeds[i])`) with symmetric prefix matching (`pf_prefix_match_index`) skip unchanged prefix events on shallow tree-height moves while preserving bit-identical (`===`) full-replay equivalence (`verify_cache = true`); V4 Stage-2 acceptance increased from 66.8% to 70.3%.
  - **Exact-Jump MNRM CRN (`ExactJumpCRNNoise`, `propose_correlated_ssa_noise!`)**: Anderson (2007) Modified Next Reaction Method coupled via Gaussian Crank–Nicolson gives unbiased `mean(L̂/L) = 1.005 ± 0.032` and `Corr(ρ = 0.98) = 0.536` in `:exact_jump` mode.
  - **Deterministic `case_data` & `rho_pulses` SC surrogate terms**: `sc_case_data_loglik` (Poisson / Negative Binomial ODE incidence) and contemporaneous `RhoSamplePulse` sampling terms wired into `SCMGPSurrogatePrior` and `MGPPrior`, with out-of-support `t0` bounds returning `-Inf`.
  - **Vignette 09**: Added `vignettes/09_mgp_phylodynamics/09_mgp_phylodynamics.qmd` & `.md` demonstrating joint SIR + `CaseCountData` + `HKY85` + `StrictClock` reconstruction with `MCMCChains`, `CairoMakie`, and `PairPlots`.

[^phylodynamics-jl]: evorecipes/Phylodynamics.jl (`src/stochastic_pf/mgp_tree.jl`, `rb_guided_pf.jl`, `sc_da_proposal.jl`, `mif2.jl`).
