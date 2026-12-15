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
- **Exact multi-deme discrete-lineage mode & Boyen–Koller guard (`Phylodynamics v0.2.1–v0.2.2` / `PhyloInference v0.3.1–v0.3.2`)**:
  - Added `lineage_mode::Symbol` (`:discrete` vs `:marginal`) to `Phylodynamics.run_rb_pf` and `PhyloInference.MGPPrior`, with `MGPPrior` defaulting to `lineage_mode = :discrete` whenever `mode = :exact_jump` (strictly unbiased King–Lin–Ionides exactness by default) and `run_rb_pf` tracking `PFDiagnostics.n_bk_binding_jumps` and emitting an automatic rate-limited `@warn` (`warn_bk = true`) whenever `:marginal` encounters frequent low-compartment ($n_k \le 1, \ell \ge 2$) capacity-binding jumps.
  - Default `lineage_mode = :marginal` simulates the exact discrete stochastic epidemic jump process on $X(t)$ (not Volz's ODE) while Rao–Blackwellizing active lineage demes into independent columns $Q \in \mathbb{R}^{m \times \ell}$ (Boyen–Koller assumed-density marginalization with exact Poisson-binomial capacity conditioning), which is strictly exact for $m=1$ or $\ell \le 1$ and lower variance for large $N$, but exhibits a measurable small-$N$ finite-population bias when $m > 1, \ell > 1$ (on the exact $N=6, m=2, \ell=2$ SEIR matrix-exponential oracle: $\mathrm{mean}(\hat L / L) = 1.0467 \pm 0.0027$, $z = +17.4\sigma$, $\Delta \log L = +0.0456$).
  - New `lineage_mode = :discrete` tracks exact one-hot discrete deme assignments per lineage (King–Lin–Ionides MGP particle filter, zero Boyen–Koller factorization across concurrent lineages), eliminating the bias completely on both exact small-$N$ oracles: SEIR $N=6$ $\mathrm{mean}(\hat L / L) = 0.9949 \pm 0.0114$ ($z = -0.45\sigma$, `twist=0.0`) and $0.9892 \pm 0.0094$ ($z = -1.15\sigma$, `twist=1.0`); 2-channel $N=6$ $0.9977 \pm 0.0018$ ($z = -1.28\sigma$). Verified end-to-end in joint 2-deme SEIR DA MCMC with `verify_cache = true`.
- **Closing all four methodological holes (`Phylodynamics v0.3.0` / `PhyloInference v0.4.0`)**:
  - **Hole 1 (`lineage_mode = :adaptive` + survival-guided Doob `:discrete`)**: Selective rare-deme `:adaptive` mode (`rare_deme_threshold = 4`, default for `mode = :hybrid` in both packages) runs exact one-hot discrete tracking whenever any infected deme satisfies $n_k \le C_{\text{rare}}$ (collapsing fractional marginals via exact Poisson–binomial backward sampling on downward crossings) and low-variance `:marginal` / `:hybrid` CLE when all demes exceed $C_{\text{rare}}$. Simultaneously, `discrete_guide_strength = 1.0` adds an exact piecewise-constant Radon–Nikodym Doob hazard boost for urgent lineage-exit reactions in `:discrete` (cutting exact-oracle SD `1.5×` on both $m=2$ SEIR and $m=3$ SEEIR while remaining strictly unbiased). On the 13-tip stiff-$\sigma$ SEIR profile, `:adaptive` eliminates the `+33` log-unit Boyen–Koller false peak in both `:exact_jump` and `:hybrid`; on the 30-tip $N=2{,}000$ homochronous tree (where untwisted `:discrete` collapsed `0/8`), `:adaptive` survives `8/8` (`97%` particle survival, lower SD than `:marginal`); on 59-tip $N=1{,}000$ serial SEIR, `:adaptive(:hybrid)` runs `2.4×` faster than `:marginal(:exact_jump)` (`53 ms` vs `128 ms`) with lower SD (`0.90` vs `1.28`).
  - **Hole 2 (Exact $m \ge 3$ trinomial binding-capacity DP & post-branch capacity conditioning)**: Added division-free divide-and-conquer trinomial DP `_rb_trinomial_jump_mge3!` (`0/200` mismatches vs brute-force $3^\ell$ enumeration, max error `< 6.5e-15` for both transmission and migration) and zero-alloc `_rb_condition_branch_others!` at `MGP_BRANCH`, plus an exact $m=3$ SEEIR ($N=5$) matrix-exponential oracle test confirming unbiasedness of `discrete(dgs=0/1)` and `adaptive(C=4)`.
  - **Hole 3 (`m > 1` causal prefix checkpointing, fixed-tree CRN epi block & 3-level nested DA)**:
    - Opt-in `guide_mode = :causal` (`update_model_causal_guide!`, keeping full reverse-time `guide_mode = :backward` as default for lowest particle variance on joint parameter+tree moves) plus causal slot-ordered `active_slots` in `mgp_tree.jl` unlock bit-identical (`===`), symmetric prefix reuse (`k_fwd == k_rev == 6` on an 8-tip SEIR shallow height move) across `:adaptive`, `:discrete`, and `:marginal`.
    - `use_crn_param_block = true` adds a $\bar\pi$-reversible fixed-tree correlated MNRM CRN block (`ExactJumpCRNNoise`) before the joint tree+parameter block (`crn_epi_acc = 59.4%`, `stage2_acc = 65.8%` on LBDP prior-only exactness with `verify_cache = true`).
    - `mid_fidelity = :hybrid_adaptive` (`K_mid = 3`, `mid_Np = 64`) adds 3-level nested delayed acceptance (`SC surrogate → Hybrid Adaptive PF → Exact-Jump PF`) with Gibbs-refreshed mid-stage noise (`stage2_acc` jumps from `21.3% → 56.1%` on $N=2{,}000$ SEIR and `78.6%` on LBDP prior-only exactness with `verify_cache = true`).
  - **Hole 4 (Bidirectional mid-interval `CLE ↔ exact_jump` switching)**: Mid-interval hysteresis re-entry (`min_inf < 0.8 * hybrid_threshold`) with conservation-preserving integer rounding eliminates CLE floor clipping during mid-interval epidemic fade-outs (`handoffs = 512, clips = 0`, matching `exact_jump` within `0.07` log-units).
  - **Verification**: `PhyloInference.jl` core `35,861/35,861`, `test_mgp_extension.jl` `123/123`, `Phylodynamics.jl/test/stochastic_pf.jl` passing under `--warn-overwrite=yes`.

[^phylodynamics-jl]: evorecipes/Phylodynamics.jl (`src/stochastic_pf/mgp_tree.jl`, `rb_guided_pf.jl`, `sc_da_proposal.jl`, `mif2.jl`).
