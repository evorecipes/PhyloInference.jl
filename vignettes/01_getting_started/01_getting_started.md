# Getting Started with PhyloInference.jl
Simon Frost


## Overview

**PhyloInference.jl** provides a single declarative graphical model DSL (`@phylomodel`) that powers **Maximum Likelihood (ML)**, **Maximum A Posteriori (MAP)**, and **full Bayesian (MCMC + HMC/NUTS)** phylogenetic inference on the exact same model specification.

In this vignette we:

1. Simulate a 10-taxon nucleotide alignment under an $\text{HKY85} + \Gamma_4$ model.
2. Build a declarative `@phylomodel` with `UniformTreePrior` and `PhyloCTMC`.
3. Fit the tree and substitution parameters by `fit_ml` and `fit_map`.
4. Sample the joint posterior with hybrid `:NUTS` + topology moves (`sample_mcmc`).
5. Summarize posterior parameters (`summarize_posterior`), clade credibilities (`clade_credibilities`), and verify RF accuracy against the true tree.

## Setup

``` julia
using PhyloInference
using Distributions
using Random
using Statistics
using Printf

rng = MersenneTwister(2026)
```

## Simulating a Nucleotide Alignment

We construct a 10-taxon unrooted phylogeny and simulate 800 DNA sites under $\text{HKY85}(\kappa = 4.0, \pi = [0.30, 0.20, 0.20, 0.30]) + \Gamma_4(\alpha = 0.6)$.

``` julia
true_nwk = "(((T1:0.08,T2:0.10):0.07,(T3:0.09,T4:0.06):0.08):0.09,((T5:0.11,T6:0.07):0.06,((T7:0.08,T8:0.09):0.05,(T9:0.07,T10:0.10):0.06):0.07):0.08);"
true_tree = read_newick(true_nwk; rooted = false)
true_pi   = [0.30, 0.20, 0.20, 0.30]
true_Q    = HKY85(4.0, true_pi)
true_rm   = DiscreteGamma(0.6, 4)

aln = simulate_alignment(true_tree, true_Q, 800; rate_model = true_rm, clock = NoClock(), rng = rng)
@printf("Alignment: %d taxa, %d sites, %d unique site patterns\n",
        ntaxa(aln), nsites(aln), npatterns(aln))
@printf("True tree length: %.3f substitutions/site\n", tree_length(true_tree))
```

```
Alignment: 10 taxa, 800 sites, 360 unique site patterns
True tree length: 1.410 substitutions/site
```

## Building a `@phylomodel`

We compute a fast Neighbor-Joining starting tree from `bitpacked_distance_matrix(aln)` and declare a graphical model with stochastic priors (`~`), deterministic transformations (`:=`), constants (`<-`), and observed data clamping (`clamp!`).

``` julia
dm = bitpacked_distance_matrix(aln)
nj_tree = neighbor_joining(dm, taxa_names(aln))
emp_pi = empirical_frequencies(aln)

model = @phylomodel begin
    pi    <- emp_pi
    kappa ~ LogNormal(1.0, 0.8)
    alpha ~ Exponential(1.0)
    Q     := HKY85(kappa, pi)
    rhas  := DiscreteGamma(alpha, 4)
    tree  ~ (UniformTreePrior(branch_prior = Exponential(0.1)) => copy(nj_tree))
    seq   ~ PhyloCTMC(tree, Q; rate_model = rhas)
    clamp!(seq, aln)
end

@printf("Initial NJ RF distance to true tree: %d | initial logL: %.2f\n",
        rf_distance(nj_tree, true_tree), loglikelihood(model))
```

```
Initial NJ RF distance to true tree: 0 | initial logL: -4954.93
```

## Maximum Likelihood (`fit_ml`) and MAP (`fit_map`)

The exact same `model` supports both ML and MAP estimation using analytical $O(N)$ pruning gradients and NNI topology search:

``` julia
ml_res  = fit_ml(model)
map_res = fit_map(model)

@printf("ML  fit: logL = %.2f | kappa = %.3f | alpha = %.3f | tree_len = %.3f | RF = %d\n",
        ml_res.loglikelihood, ml_res.params[:kappa], ml_res.params[:alpha],
        tree_length(ml_res.trees[:tree]), rf_distance(ml_res.trees[:tree], true_tree))
@printf("MAP fit: logP = %.2f | kappa = %.3f | alpha = %.3f | tree_len = %.3f | RF = %d\n",
        map_res.logjoint, map_res.params[:kappa], map_res.params[:alpha],
        tree_length(map_res.trees[:tree]), rf_distance(map_res.trees[:tree], true_tree))
```

```
ML  fit: logL = -4925.25 | kappa = 3.742 | alpha = 0.675 | tree_len = 1.485 | RF = 0
MAP fit: logP = -4903.39 | kappa = 3.670 | alpha = 0.674 | tree_len = 1.422 | RF = 0
```

## Full Bayesian Inference (`sample_mcmc`)

Now we sample the joint posterior over `(kappa, alpha, tree)` using hybrid `NUTS` (for continuous parameters and branch lengths) interleaved with exact-Hastings-ratio unrooted NNI topology moves:

``` julia
post = sample_mcmc(
    model;
    n_iter = 1200,
    burnin = 300,
    thin = 2,
    continuous_sampler = :NUTS,
    rng = MersenneTwister(101)
)

summ = summarize_posterior(post)
for k in sort(collect(keys(summ)))
    s = summ[k]
    @printf("%-14s mean = %8.3f  median = %8.3f  95%% HPD = [%8.3f, %8.3f]  ESS = %6.1f\n",
            k, s.mean, s.median, s.hpd95[1], s.hpd95[2], s.ess)
end
```

```
alpha          mean =    0.674  median =    0.668  95% HPD = [   0.551,    0.844]  ESS =  162.9
kappa          mean =    3.776  median =    3.767  95% HPD = [   3.181,    4.290]  ESS =  346.6
logjoint       mean = -4913.515  median = -4913.023  95% HPD = [-4920.179, -4908.216]  ESS =  155.2
loglikelihood  mean = -4934.711  median = -4934.374  95% HPD = [-4941.385, -4929.812]  ESS =  147.6
logprior       mean =   21.197  median =   21.186  95% HPD = [  19.889,   22.978]  ESS =  229.2
tree.length    mean =    1.516  median =    1.520  95% HPD = [   1.362,    1.654]  ESS =  259.0
```

We can also compute split/clade posterior probabilities across the sampled trees and export directly to BEAST/Tracer `.log` and FigTree `.trees` formats (`write_beast_log`, `write_beast_trees`):

``` julia
rf_vals = [rf_distance(tr, true_tree) for tr in post.trees[:tree]]
@printf("Posterior mean RF distance to true tree: %.2f (P(RF == 0) = %.2f)\n",
        mean(rf_vals), mean(rf_vals .== 0))
```

```
Posterior mean RF distance to true tree: 0.00 (P(RF == 0) = 1.00)
```
