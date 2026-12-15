# [Phylodynamics](@id phylodynamics)

## Coalescent, Skygrid, and Birth-Death Priors

`PhyloInference.jl` includes `ConstantCoalescentPrior`, `CollapsedConstantCoalescentPrior`, `SkylineCoalescentPrior`, `SkygridCoalescentPrior`, `YulePrior`, `BirthDeathPrior`, and `BirthDeathSkylinePrior` (BDSKY). See [Vignette 04](@ref vignettes) for full worked examples.

## Differentiable Structured Coalescent ODE Priors

Native structured coalescent priors (`IslandStructuredCoalescentPrior`, `SIRStructuredCoalescentPrior`, `TwoDemeSIRStructuredCoalescentPrior`, `ODEStructuredCoalescentPrior`, `StructuredCoalescentTrajectoryPrior`) support `:PL2`, `:MASCOT`, and `:QL`, full `ForwardDiff` differentiation, zero-pruning `StructuredCoalescentBlockOperator`, and exact ancestral deme reconstruction via `structured_coalescent_ancestral_states`:

```@example phylodyn
using PhyloInference, ForwardDiff, Printf

tr = read_newick("((A:0.5,B:0.5):1.0,(C:0.5,D:0.5):1.0);"; rooted = true)
p_isl = IslandStructuredCoalescentPrior(
    [2.0, 0.6],
    [0.0 0.05; 0.8 0.0];
    tip_states = [1, 1, 2, 2],
    demes = ["Avian", "Cattle"]
)
anc = structured_coalescent_ancestral_states(p_isl, tr)
@printf("2-deme Island loglik = %.4f | root probs = Avian %.3f, Cattle %.3f\n",
        anc.loglik, anc.root_probs[1], anc.root_probs[2])

g = ForwardDiff.gradient(
    x -> tree_logpdf(IslandStructuredCoalescentPrior(x[1:2], [zero(x[1]) x[3]; x[4] zero(x[1])]; tip_states = [1, 1, 2, 2]), tr),
    [2.0, 0.6, 0.05, 0.8]
)
@printf("Exact AD gradient [dNe1, dNe2, dM12, dM21] = %s\n", string(round.(g; digits = 3)))
```

## `Phylodynamics.jl` Weak-Dependency Extension

`PhyloInference.jl` shares `Phylodynamics.jl`'s exact APE `phylo` node numbering (`1:ntips` tips, `ntips + 1` root, `ntips + 2 : ntotal` internals). Loading both packages activates `PhyloInferencePhylodynamicsExt`:

```julia
using PhyloInference, Phylodynamics

# Convert inferred TimeTree -> Phylodynamics.PhyloTree or DatedTree
pt  = to_phylodynamics_tree(time_tree; tip_states = states)
bdt = to_dated_tree(time_tree; demes = ["Y1", "Y2"], tip_states = states)

# Bridge a Phylodynamics TFGY trajectory into PhyloInference.DemographicTrajectory
traj = to_demographic_trajectory(tfgy)

# Or use Phylodynamics.colik directly inside @phylomodel via StructuredCoalescentPrior

# Or run exact joint sequence + stochastic epidemic MCMC via MGPPrior + dual-DAG delayed acceptance:
#   tree ~ MGPPrior(sir_model, u0, (β=beta, γ=0.3, ψ=0.15, χ=0.05, pop=250.0), orig;
#                   tf=6.0, Np=128, mode=:exact_jump, case_data=cd) => init_tree
#   res  = sample_mgp_mcmc(dag; K=5, scan=:random, mode=:da, n_iter=2000, burnin=400)
#
# For multi-deme models (`n_demes > 1`), `MGPPrior` defaults to `lineage_mode=:discrete`
# when `mode=:exact_jump` (strictly exact King–Lin–Ionides discrete-lineage tracking, immune
# to Boyen–Koller `E → 0` stiff-rate bias). Pass `lineage_mode=:marginal` (or `mode=:hybrid`)
# for lower particle variance on large/homochronous trees with fixed or tightly constrained
# stage-exit rates; `run_rb_pf` automatically warns (`warn_bk=true`) if `:marginal` enters
# the low-compartment Boyen–Koller danger zone (`n_k ≤ 1, ℓ ≥ 2`).
```

See [Vignette 09: MGP Phylodynamics](@ref vignettes) for a complete worked example with `SCMGPSurrogatePrior`, `LBDPExactPrior`, `mgp_importance_diagnostics` (IS²/PSIS), `MCMCChains`, and `PairPlots`, and [Vignette 10: Discrete vs. Marginal MGP](@ref vignettes) for head-to-head benchmarks of `lineage_mode = :discrete` vs. `:marginal` under `mode = :exact_jump`.
