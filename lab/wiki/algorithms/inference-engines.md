---
type: Algorithm
title: ML, MAP, and Hybrid Bayesian MCMC + HMC/NUTS Inference Engines
description: Unified inference engines operating on ModelDAG: analytical-gradient L-BFGS with NNI/Narrow-Exchange topology search, BEAST-style tree MCMC operators, multinomial NUTS continuous blocks, and MCC summarization.
tags: [algorithms, ml, map, mcmc, nuts, hmc, operators]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T17:05:00Z" }
sources:
  - id: hoffman-gelman-2014
    resource: https://jmlr.org/papers/v15/hoffman14a.html
    title: "The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo"
  - id: hohna-2008
    resource: https://doi.org/10.1093/sysbio/syn042
    title: "Clock-Constrained Tree Proposal Distributions in Bayesian Phylogenetic Inference"
---

# ML & MAP Estimation (`fit_ml`, `fit_map`)

Both `fit_ml` and `fit_map` operate directly on a compiled [`ModelDAG`](../architecture/dsl-and-bijectors.md), alternating:

1. **Continuous & branch/height optimization**: `Optim.LBFGS()` on unconstrained `ContinuousBlockLogDensity` (`include_jacobian = false`, `include_prior = (mode == :MAP)`), powered by our [linear-time $O(N)$ analytical gradient engine](pruning-and-gradients.md).
2. **Topology search**: Greedy steepest-ascent NNI sweeps (`UnrootedTree`, including $O(1)$ directional Newton 4-subtree NNI for $n \ge 80$), optional parsimony-guided global SPR escape (`use_spr = true`, `spr_escape_unrooted!`), or Narrow-Exchange sweeps (`TimeTree`) using incremental dirty-node cache rollback.

# Hybrid Bayesian MCMC + HMC/NUTS (`sample_mcmc`)

Implements `AbstractMCMC.AbstractSampler` (`PhyloMCMCSampler`), combining discrete phylogenetic tree operators with adaptive HMC/NUTS continuous blocks:

- **TimeTree operators** (maintaining APE root index `ntips + 1`):
  - `NodeHeightOperator` ($\log q_{\text{HR}} = 0$)
  - `RootHeightScaleOperator` ($\log q_{\text{HR}} = u$)
  - `TreeScaleOperator` ($\log q_{\text{HR}} = n_{\text{internal}} \cdot u$)
  - `UpDownOperator` (simultaneous height/clock scaling, $\log q_{\text{HR}} = (n_{\text{internal}} - 1) \cdot u$)
  - `NarrowExchangeOperator` & `WideExchangeOperator` (exact involutions, $\log q_{\text{HR}} = 0$)
  - `SubtreeSlideOperator`[^hohna-2008] ($\log q_{\text{HR}} = \pm n_{\text{crossed}} \log 2$)
  - `LorentzSPROperator` (opt-in exact-Hastings-ratio non-local SPR & root-extension move supporting $O(N \cdot d)$ Hyperbolic MDS / Einstein-midpoint top-$K$ shortlisting + 64-pattern bit-plane Fitch two-pass Zanella reweighting for DNA, 20-state AA, and multi-partition models, full-tree bit-plane Fitch mode `full_fitch = true`, optional focused truncated-Normal heights, UCLN rate coordination, and burn-in patristic recentering `recenter_lorentz_spr!`; see [Lorentz Hyperboloid Ablation](../benchmarks/lorentz-hyperboloid-ablation.md))
- **UnrootedTree operators**: `UnrootedNNIOperator`, `UnrootedLorentzFitchSPROperator` (exact 3×3 split/merge branch-length Jacobian), `BranchLengthScaleOperator`, `UnrootedTreeScaleOperator`.
- **Continuous & Simplex operators**: `ScaleOperator`, `SlideOperator`, `SimplexDirichletOperator`.
- **Adaptive `NUTSOperator`**: Multinomial No-U-Turn Sampler[^hoffman-gelman-2014] with Nesterov dual-averaging step-size adaptation operating jointly over all continuous parameters and `TimeTree` internal heights (via `TimeTreeHeightBijector`) or `UnrootedTree` branch lengths.

# Verification

Every tree operator and the `TimeTreeHeightBijector` Jacobian are verified via prior-only MCMC on $n=3$ tips under `YulePrior(1.0)`, confirming exact recovery of $\mathbb{E}[h_{\text{root}}] = 5/6$, $\mathbb{E}[\text{tree length}] = 2.0$, and uniform $1/3$ rooted topology probabilities.

[^hoffman-gelman-2014]: Hoffman & Gelman (2014), JMLR 15:1593-1623.
[^hohna-2008]: Hohna, Defoin-Platel & Drummond (2008), Systematic Biology 57(5):768-783.
