---
type: Algorithm
title: Felsenstein Pruning Engine and Linear-Time O(N) Analytical Gradients
description: Double-buffered dirty-node pruning algorithm, (nstates, npatterns, ncats) BLAS/SIMD contraction layout, thresholded log-scaling, and Ji et al. (2020) linear-time analytical gradients.
tags: [algorithms, pruning, gradients, performance]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T16:40:00Z" }
sources:
  - id: felsenstein-1981
    resource: https://doi.org/10.1007/BF01734359
    title: "Evolutionary trees from DNA sequences: A maximum likelihood approach"
  - id: ji-2020
    resource: https://doi.org/10.1093/molbev/msaa130
    title: "Gradients Do Grow on Trees: A Linear-Time O(N)-Dimensional Gradient for Statistical Phylogenetics"
---

# Memory Layout & Contraction Kernels

Each node stores double-buffered partial likelihood tensors of shape `(nstates, npatterns, ncats)` (refining [ADR-003](../architecture/adr-003-pruning-memory-layout.md)). Because every rate/mixture category slice `partial[:, :, c]` is a contiguous column-major `nstates × npatterns` matrix:

- **4-state DNA/RNA**: Uses an unrolled SIMD loop (`_contract_4!`) over `p in 1:npatterns`.
- **20-state AA & 61-state Codon**: Dispatches directly to OpenBLAS `DGEMM` via zero-copy `mul!(view(msg, :, :, c), view(P, :, :, c), view(child_p, :, :, c))`.

# Incremental Caching & Underflow Protection

- `checkpoint_cache!` / `rollback_cache!` save and restore `active_slot::Vector{Int}` in $O(1)$ time without copying tensor memory.
- Thresholded column rescaling (`_SCALE_THRESHOLD = 1e-30`) adds `log(max_s)` into cumulative per-node `cum_scales` only when a pattern approaches underflow, preventing underflow on deep multi-state trees (e.g., 64+ taxa under 20-state AA or 61-state Codon models) with negligible overhead.

# Linear-Time $O(N)$ Analytical Gradients

Following Ji et al. (2020)[^ji-2020], one post-order downward pass (`partials`, `msg_bufs`, category posteriors $\gamma_{p,c}$) followed by one pre-order upward pass (`up_partials`, parent-side partial $q_v$) yields exact branch-substitution derivatives for all edges simultaneously:

$$\frac{\partial \log L}{\partial s_v} = \sum_{p=1}^{P} w_p \sum_{c=1}^{M} \gamma_{p,c} \, r_c \, \frac{\langle q_v[\cdot, p, c],\, P'_v(r_c s_v) p_v[\cdot, p, c] \rangle}{\langle q_v[\cdot, p, c],\, m_v[\cdot, p, c] \rangle}$$

Because cumulative scaling factors cancel identically between numerator and denominator, the gradient is immune to underflow. Chain-rule pullbacks map $\nabla_s \log L$ directly to `TimeTree` internal node heights (`loglikelihood_and_height_gradient!`) and `StrictClock` / `UncorrelatedRelaxedClock` rates (`clock_rate_gradient`).

# Single-Pass Analytical Substitution-Matrix & RHAS Adjoints

`loglikelihood_and_full_adjoint` extends the single $O(N)$ preorder/postorder pass to accumulate exact analytical partial derivatives with respect to the entire substitution rate matrix $Q$, root equilibrium frequencies $\pi$, and RHAS category rates $r_c$ and weights $w_c$ with **zero extra tree traversals**:

1. For each edge $v$ and category $c$, form the $S \times S$ branch sufficient statistic $H_{v,c} = \tilde{q}_{v,c} \, p_{v,c}^\top$ via a single BLAS `mul!`.
2. Accumulate the Daleckii-Krein Frechet matrix-exponential adjoint $\mathcal{M} \mathrel{+}= (U^\top H_{v,c} U^{-\top}) \odot E(r_c s_v)$, where $E_{ab}(t) = (e^{\lambda_a t} - e^{\lambda_b t}) / (\lambda_a - \lambda_b)$ (and $t e^{\lambda_a t}$ on the diagonal), yielding $\frac{\partial \log L}{\partial Q} = U^{-\top} \mathcal{M} U^\top$.
3. Simultaneously accumulate $\frac{\partial \log L}{\partial r_c} = \sum_v s_v \langle H_{v,c}, P'_v(r_c s_v)\rangle_F$ and root frequency/weight gradients $\frac{\partial \log L}{\partial \pi}, \frac{\partial \log L}{\partial w_c}$.
4. `ContinuousBlockLogDensity` pulls these adjoints back through arbitrary `@phylomodel` deterministic nodes (`GTR`, `HKY85`, `GY94`, `MG94`, `DiscreteGamma`, `GammaInvariant`, `StrictClock`) in microseconds without re-pruning the tree.

[^felsenstein-1981]: Felsenstein (1981), Journal of Molecular Evolution 17:368-376.
[^ji-2020]: Ji et al. (2020), Molecular Biology and Evolution 37(10):3047-3060.
