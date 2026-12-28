# PhyloInference.jl Vignettes

Each numbered subdirectory contains a self-contained [Quarto](https://quarto.org) vignette (`.qmd`) and a checked-in GitHub-Flavored Markdown render (`.md`) executed against `PhyloInference.jl` so every vignette can be browsed directly on GitHub or rendered locally to HTML/PDF.

| Vignette | Topic |
|---|---|
| [`01_getting_started`](01_getting_started/01_getting_started.md) | First phylogenetic analysis: `@phylomodel`, ML, MAP, Bayesian `:NUTS`, MCC tree & BEAST export |
| [`02_codon_and_aa_models`](02_codon_and_aa_models/02_codon_and_aa_models.md) | Amino acid (`LG+G4`), codon (`GY94`), mixed DNA+Codon+AA partitions & eigenspace directional ML |
| [`03_molecular_clocks`](03_molecular_clocks/03_molecular_clocks.md) | Heterochronous dating, TempEst `clock_signal_check`, `StrictClock` vs `UCLNClock` relaxed clocks |
| [`04_coalescent_and_skygrid`](04_coalescent_and_skygrid/04_coalescent_and_skygrid.md) | Constant, Rao-Blackwellized Collapsed, GMRF Skygrid (`SkygridBlockOperator`) & serial BDSKY |
| [`05_structured_coalescent`](05_structured_coalescent/05_structured_coalescent.md) | Differentiable Island & epidemic ODE structured coalescent priors, `StructuredCoalescentBlockOperator` & ancestral demes |
| [`06_discrete_phylogeography`](06_discrete_phylogeography/06_discrete_phylogeography.md) | Discrete trait CTMC, BSSVS Bayes factors, GLM phylogeography, ancestral sampling & analytical Van Loan Markov jumps/skyline |
| [`07_continuous_rrw_phylogeography`](07_continuous_rrw_phylogeography/07_continuous_rrw_phylogeography.md) | Continuous Brownian & Cauchy RRW phylogeography, missing/partial tip coordinates & ancestral `(lat, lon)` reconstruction |
| [`08_backends_and_performance`](08_backends_and_performance/08_backends_and_performance.md) | `AutoBackend`, `ExactRepeatBackend`, `Float32Backend`, `warmstart_timetree`, `LorentzSPROperator` & `sample_nrpt` |
| [`09_mgp_phylodynamics`](09_mgp_phylodynamics/09_mgp_phylodynamics.md) | Joint sequence + outbreak reconstruction with `MGPPrior`, `SCMGPSurrogatePrior`, `LBDPExactPrior`, `sample_mgp_mcmc`, prefix-checkpointed PF, `mgp_importance_diagnostics` (IS²/PSIS), `MCMCChains` & `PairPlots` |
| [`10_discrete_vs_marginal_mgp`](10_discrete_vs_marginal_mgp/10_discrete_vs_marginal_mgp.md) | Benchmarking `lineage_mode = :discrete` (Doob-guided exact King–Lin–Ionides), `:adaptive` (selective rare-deme exact/marginal/hybrid), and `:marginal` (Boyen–Koller RB-PF): small-$N$ SEIR oracle, stiff-$\sigma$ ($E \to 0$) boundary, scaling ($n=12$–$59$, $N=100$–$1{,}000$), and joint DA MCMC |
| [`11_integrated_phylodynamics`](11_integrated_phylodynamics/11_integrated_phylodynamics.md) | End-to-end differentiable phylodynamics: `warmstart_phylodynamics`, `MTBDPrior` $O(N)$ tree-HMC & `posterior_branch_jumps`, exact reverse-mode structured-coalescent adjoint, continuum `InfectionAgeCoalescentPrior`, reference-normalized `multifidelity_marginal_likelihood` Bayes factors, `MomentCoalescentPrior` & `structural_tree_ppc` |
| [`12_skyline_mtbd_and_nonmarkovian`](12_skyline_mtbd_and_nonmarkovian/12_skyline_mtbd_and_nonmarkovian.md) | Piecewise-constant Skyline `MTBDPrior`, single-pass reverse-mode full adjoints, 2-slot LRU propagator cache, block-dense preconditioned `NUTSOperator`, non-Markovian `InfectionAgeCoalescentPrior` $(R_0, \text{CV}^2)$ inspection-paradox ridge & BEAST 2.7 empirical benchmarks |
| [`13_catalyst_adjoints_and_ncp_clocks`](13_catalyst_adjoints_and_ncp_clocks/13_catalyst_adjoints_and_ncp_clocks.md) | Symbolic `Catalyst.jl` `@reaction_network` → `ReactionNetworkCoalescentPrior` single-pass RK4 reverse adjoint (`ODESCAdjoint`), automatic non-centered parameterization (NCP) for relaxed clocks inside dense-core `NUTSOperator`, and crown-conditioned smooth Skyline `MTBDPrior` |
| [`14_multichain_and_autocorrelated_clocks`](14_multichain_and_autocorrelated_clocks/14_multichain_and_autocorrelated_clocks.md) | Thread-safe parallel multi-chain `sample_mcmc`, `multi_chain_summary` ($\hat{R}$/ESS), `MCMCChains.Chains(posts)`, tree-structured `AutocorrelatedBMClockPrior` NCP vs. `UCLN` & `StrictClock`, and Event-Slab Semigroup `MTBDPrior` full adjoints |

## Rendering with Quarto

From this directory (requires [Quarto](https://quarto.org) and Julia):

```bash
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
julia --project=. -e 'using PhyloInference'   # warm precompilation cache
quarto render 01_getting_started/01_getting_started.qmd
```

You can also execute and re-render all GFM `.md` files directly from Julia without a Quarto CLI installation:

```bash
julia --project=. render_gfm.jl
```
