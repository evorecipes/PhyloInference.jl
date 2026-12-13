# [Vignettes](@id vignettes)

Eight worked Quarto vignettes live in the package's
[`vignettes/`](https://github.com/evorecipes/PhyloInference.jl/tree/main/vignettes)
directory. Each subdirectory contains an executable Quarto source file (`.qmd`)
along with a rendered GitHub-Flavored Markdown version (`.md`) so every
workflow and its live output can be browsed directly on GitHub or rendered
locally to HTML/PDF via Quarto.

| Vignette | Topic |
|---|---|
| [01_getting_started](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/01_getting_started/01_getting_started.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/01_getting_started/01_getting_started.qmd)) | First phylogenetic analysis: `@phylomodel`, `fit_ml`, `fit_map`, hybrid `:NUTS` MCMC, `summarize_posterior` & RF accuracy |
| [02_codon_and_aa_models](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/02_codon_and_aa_models/02_codon_and_aa_models.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/02_codon_and_aa_models/02_codon_and_aa_models.qmd)) | Protein (`LG+G4`), codon selection (`GY94` with F3x4), mixed DNA+AA partitioned models & eigenspace directional ML |
| [03_molecular_clocks](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/03_molecular_clocks/03_molecular_clocks.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/03_molecular_clocks/03_molecular_clocks.qmd)) | Heterochronous dating: TempEst `clock_signal_check`, `date_unrooted_tree` & `UCLNClock` with `BranchRatePrior` and specialized funnel/crown operators |
| [04_coalescent_and_skygrid](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/04_coalescent_and_skygrid/04_coalescent_and_skygrid.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/04_coalescent_and_skygrid/04_coalescent_and_skygrid.qmd)) | `CollapsedConstantCoalescentPrior` (Rao-Blackwellized $N_e$), GMRF `SkygridCoalescentPrior` (`SkygridBlockOperator`) & serial `BirthDeathSkylinePrior` |
| [05_structured_coalescent](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/05_structured_coalescent/05_structured_coalescent.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/05_structured_coalescent/05_structured_coalescent.qmd)) | Differentiable 3-deme Island & `TwoDemeSIR` ODE structured coalescent priors, `ForwardDiff` AD, `StructuredCoalescentBlockOperator` & `structured_coalescent_ancestral_states` |
| [06_discrete_phylogeography](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/06_discrete_phylogeography/06_discrete_phylogeography.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/06_discrete_phylogeography/06_discrete_phylogeography.qmd)) | Discrete trait CTMC, Lemey et al. (2009) BSSVS Bayes factors, Lemey et al. (2014) `GLMDiscreteTraitModel`, and analytical Van Loan Markov jumps & jump skyline |
| [07_continuous_rrw_phylogeography](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/07_continuous_rrw_phylogeography/07_continuous_rrw_phylogeography.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/07_continuous_rrw_phylogeography/07_continuous_rrw_phylogeography.qmd)) | Continuous Brownian & Lemey et al. (2010) Cauchy RRW phylogeography, missing & partially observed tip coordinates, $O(N)$ ancestral `(lat, lon)` reconstruction & joint MCMC |
| [08_backends_and_performance](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/08_backends_and_performance/08_backends_and_performance.md) ([`.qmd`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/08_backends_and_performance/08_backends_and_performance.qmd)) | `AutoBackend`, `ExactRepeatBackend`, `Float32Backend`, `warmstart_timetree`, bit-plane Fitch `LorentzSPROperator` & `sample_nrpt` parallel tempering |

See [`vignettes/README.md`](https://github.com/evorecipes/PhyloInference.jl/blob/main/vignettes/README.md) for local Quarto rendering and Julia GFM regeneration instructions.
