---
type: Reference
title: Differentiable Structured Coalescent ODE Tree Priors
description: Smooth ForwardDiff-differentiable forward demographic and backward structured coalescent ODEs (:PL2, :MASCOT, :QL) enabling exact gradients w.r.t. TimeTree heights and epidemic parameters for L-BFGS and HMC/NUTS.
tags: [models, treepriors, structured-coalescent, phylodynamics, ode, autodiff]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-11T15:46:00Z" }
sources:
  - id: volz-2012
    resource: https://doi.org/10.1534/genetics.111.134627
    title: "Complex Population Dynamics and the Coalescent Under Neutrality"
  - id: muller-2017
    resource: https://doi.org/10.1093/molbev/msx186
    title: "The Structured Coalescent and Its Approximations"
  - id: phylodynamics-jl
    resource: https://github.com/epirecipes/Phylodynamics.jl
    title: "Phylodynamics.jl: Structured coalescent and phylodynamic inference in Julia"
---

# Differentiable Structured Coalescent ODEs

Structured coalescent tree priors couple two smooth ordinary differential equation (ODE) systems:

1. **Forward demographic ODE** (depends only on epidemiological parameters $\theta$ and initial conditions $u_0$):
   $$\frac{du}{dt} = f_{\text{epi}}(u, \theta, t) \implies \bigl(F(h), G(h), Y(h)\bigr), \quad h = t_{\max} - t \ge 0$$
   Integrated on a fixed-step 4th-order Runge-Kutta (`RK4`) grid in pure type-generic Julia (`solve_demographic_ode`), allowing `ForwardDiff.Dual` numbers to propagate smoothly without adaptive step-size discontinuities into a linearly interpolated `DemographicTrajectory{T}`.

2. **Backward lineage-state & coalescent-hazard ODE** along each inter-event interval $[h_i, h_{i+1}]$ of a rooted `TimeTree`:
   - **`:PL2`** (Volz 2012 / `phydynR` `dPikL1` / `Phylodynamics.jl` default): evolves extant lineage deme probabilities $p_{k,z}(h)$ via the conservative master equation $\dot{p}_{:,z} = R(h, A) p_{:,z}$ and accumulates pairwise coalescent hazard via the $O(m^2)$ Gram identity
     $$\frac{d\Lambda}{dh} = \frac{1}{2} \sum_{k,l} (\phi_{kl} + \phi_{lk}) \left(A_k A_l - \sum_{z \in \mathcal{E}} p_{k,z} p_{l,z}\right).$$
   - **`:MASCOT`** (Müller, Rasmussen & Stadler 2017, Eq. 2): adds exact lineage-specific non-coalescence conditioning directly to $\dot{p}_{k,z}$ while preserving $\sum_k p_{k,z} \equiv 1$ along the ODE trajectory.
   - **`:QL`** (Volz 2012): evolves aggregate $(Q, A, \Lambda)$ in $O(m^2)$ independent of lineage count.
   - At each internal coalescent node $u$ at height $h_u$ with daughters $(c_1, c_2)$, smooth interpolation of $(F(h_u), G(h_u), Y(h_u))$ yields exact `update_alpha0` rate $\lambda_u$ and parent state $p_u$, contributing $\log \lambda_u - \Delta \Lambda$.

## Prior Types & AD Integration

| Type / Function | Parameterization | AD Support |
| :--- | :--- | :--- |
| `IslandStructuredCoalescentPrior(Ne, M; ...)` | Equilibrium $m$-deme $N_e$, backward migration matrix $M$ | Exact `ForwardDiff` w.r.t. `Ne`, `M`, and all `TimeTree` heights; reduces to `ConstantCoalescentPrior` to $< 10^{-10}$ when $m = 1$ |
| `ODEStructuredCoalescentPrior(rhs!, u0, fgy_fn, params; ...)` | Arbitrary user compartmental epidemic ODE (e.g. SEIR, multi-host) | Exact `ForwardDiff` through forward + backward ODEs w.r.t. all `params`, `u0`, and `TimeTree` heights |
| `SIRStructuredCoalescentPrior`, `TwoDemeSIRStructuredCoalescentPrior` | Built-in 1-deme and 2-deme compartmental SIR ODE priors | Exact `ForwardDiff` w.r.t. $(\beta, \gamma, m, I_0)$ and `TimeTree` heights |
| `StructuredCoalescentTrajectoryPrior(traj; ...)` | Precomputed `DemographicTrajectory` (or `Phylodynamics.TFGY` via `to_demographic_trajectory`) | Solves forward ODE once in `Float64`, differentiates all $(N-1)$ heights in one chunked `ForwardDiff` pass |

In `ContinuousBlockLogDensity` ([architecture/dsl-and-bijectors.md](../architecture/dsl-and-bijectors.md)):
- All continuous parameters feeding downstream differentiable priors (without downstream `PhyloCTMC`) are grouped into **one** `ForwardDiff.gradient!` pass so the forward + backward ODEs solve once simultaneously across all $\theta$.
- All `TimeTree` internal heights use `tree_logpdf_and_height_gradient!` (analytical $O(N)$ for `YulePrior` and `ConstantCoalescentPrior`; chunked `ForwardDiff` for `BirthDeathPrior`, `BDSKY`, `Skyline`, `Skygrid`, and all `AbstractStructuredCoalescentPrior`s), eliminating the former $2(N-1)$ finite-difference loop.

## Benchmark Summary (Apple M5 Max, 16 Taxa, 2-Deme 4-State SIR ODE + HKY85 + StrictClock, 24 Dims)

- Primal `logdensity` (100-step SIR RK4 + backward structured coalescent + 500-site DNA pruning): **`0.054 ms`**
- Exact 24-dim AD `logdensity_and_gradient`: **`0.631 ms`** (**3.96× faster** than central FD `2.499 ms`; relative error `4.33e-08`)
- Joint `:NUTS` vs `:MH` on strongly correlated `clock <-> root_h` + epidemic parameters: `:NUTS` achieved **3–4× higher raw ESS** on `root_h` (`55.4` vs `19.6`), `clock` (`72.9` vs `24.6`), and `logjoint` (`47.8` vs `13.7`) in 7× fewer iterations.
