# [Inference & Samplers](@id inference)

## Maximum Likelihood & MAP (`fit_ml`, `fit_map`)

- Unrooted DNA ($n \ge 80$) and 20-state AA / 61-state Codon ($n \ge 16$) alignments automatically dispatch to the **$O(1)$ eigenspace directional Newton + 4-subtree NNI** engine.
- Pass `use_spr = true` to escape local NNI optima via bit-plane Fitch SPR (`_Gen64FitchCache` supports up to 64 states including AA and Codon).
- Pass `perturbation_rounds = 4` to enable an IQ-TREE-style stochastic NNI perturbation candidate pool.

## Bayesian MCMC (`sample_mcmc`) & Parallel Tempering (`sample_nrpt`)

`default_operators(dag; continuous_sampler = ...)` builds a tailored operator schedule:

- `continuous_sampler = :NUTS`: adaptive multinomial NUTS over continuous parameters & branch lengths/heights + discrete topology moves.
- `continuous_sampler = :MH`: Bactrian & coordinated phylogenetic operators, automatically wiring:
  - `HeightCutoffUpDownOperator` and `HeteroCoordinatedCrownRateOperator` on heterochronous trees,
  - `UCLNStdevRescaleOperator`, `UCLNHyperparameterBlockOperator`, and `UCLNRateSwapOperator` on `UCLNClock` models,
  - `SkygridBlockOperator` on `SkygridCoalescentPrior`,
  - `StructuredCoalescentBlockOperator` on `AbstractStructuredCoalescentPrior`, and
  - `BitFlipOperator` on `BSSVSIndicatorPrior`.
- Opt-in controls: `lorentz_spr = true` (bit-plane Fitch Zanella SPR), `avmvn = true` (adaptive correlated scalar block), and `sample_nrpt` (Non-Reversible Parallel Tempering).

```@example inf
using PhyloInference, Distributions, Random, Printf

rng = MersenneTwister(33)
tr = read_newick("(((A:0.2,B:0.2):0.3,C:0.5):0.4,((D:0.2,E:0.2):0.3,F:0.5):0.4);"; rooted = true)
aln = simulate_alignment(tr, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 250; clock = StrictClock(0.1), rng = rng)

dag = @phylomodel begin
    kappa ~ LogNormal(1.0, 0.5)
    rate  ~ LogNormal(log(0.1), 0.5)
    Ne    ~ LogNormal(0.0, 1.0)
    Q     := HKY85(kappa, [0.25, 0.25, 0.25, 0.25])
    clk   := StrictClock(rate)
    tree  ~ (ConstantCoalescentPrior(Ne) => copy(tr))
    seq   ~ PhyloCTMC(tree, Q; clock = clk)
    clamp!(seq, aln)
end

nrpt = sample_nrpt(dag; n_chains = 3, n_rounds = 20, n_local = 15, burnin_rounds = 5, continuous_sampler = :MH, rng = rng)
@printf("NRPT cold-chain draws: %d | mean logL = %.2f | swap rates = %s\n",
        length(nrpt.posterior.loglikelihood), sum(nrpt.posterior.loglikelihood) / length(nrpt.posterior.loglikelihood),
        string(round.(nrpt.swap_rates; digits = 2)))
```
