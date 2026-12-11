---
type: Architecture Decision Record
title: "ADR-003: Pruning Cache & Linear-Time Gradient Memory Layout"
description: Specifies column-major contiguous partial-likelihood tensors, double-buffered O(1) MCMC rollback, log-scaling underflow protection, and O(N) analytical pruning gradients.
tags: [architecture, performance, pruning, gradients]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T16:05:00Z" }
sources:
  - id: ji-2020
    resource: https://doi.org/10.1093/molbev/msaa130
    title: "Gradients Do Grow on Trees: A Linear-Time O(N)-Dimensional Gradient for Statistical Phylogenetics"
    author: "team:beast"
---

# Context

Likelihood evaluation via Felsenstein's pruning algorithm dominates >90% of runtime in phylogenetic ML, MAP, and Bayesian MCMC. Furthermore, HMC/NUTS and L-BFGS require gradients with respect to all $O(N)$ branch lengths or internal node heights; naive finite differences or forward-mode AD across $N$ parameters scale as $O(N^2)$ per gradient evaluation.

# Decision

1. **Site-Pattern Compression**: Compress alignment columns into unique patterns with integer multiplicities `weights::Vector{Int}` (`npatterns <= nsites`), reducing memory and arithmetic proportionally.
2. **Column-Major Tensor Layout**: Store each node's partial likelihoods as a contiguous `Array{Float64, 3}` of shape `(nstates, ncats, npatterns)` so inner state contractions are stride-1 and SIMD-vectorizable.
3. **Double-Buffered Dirty-Node Caching**: Maintain two buffer slots per internal node (`active_slot::Vector{Int}` in `{1, 2}`) and `dirty::BitVector`. Local MCMC proposals flip the slot of dirty ancestors and only recompute those nodes; rejected proposals simply restore the prior slot indices in $O(1)$ time with zero heap allocations.
4. **Underflow Protection**: Track per-node, per-pattern log-scaling factors (`scale_factors`) whenever maximum state likelihood drops below a threshold (or at every internal node for deep trees), adding `sum(weights[p] * total_log_scale[p])` directly to the final log-likelihood.
5. **Linear-Time $O(N)$ Analytical Gradients**: Implement the post-order (downward partial $p_v$) + pre-order (upward partial $q_v$) message-passing algorithm[^ji-2020], yielding exact $\partial \log L / \partial b_e$ for all branches simultaneously in one $O(N)$ sweep, with chain-rule pullbacks to `TimeTree` node heights and molecular clock rates.

# Consequences

- Local tree MCMC moves scale as $O(\log N)$ on balanced trees rather than $O(N)$.
- HMC/NUTS over all internal node heights or branch lengths scales linearly with the number of taxa.
- Kernel dispatch cleanly separates specialized unrolled 4-state DNA loops from batched BLAS/matrix-multiply 20-state AA and 61-state codon kernels, and provides a seam for `KernelAbstractions.jl` GPU extensions.

[^ji-2020]: Ji et al. (2020), Molecular Biology and Evolution 37(10):3047-3060.
