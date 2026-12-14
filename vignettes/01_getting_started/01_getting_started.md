# Getting Started with PhyloInference.jl
Simon Frost


## Overview

**PhyloInference.jl** provides a single declarative graphical model DSL (`@phylomodel`) that powers **Maximum Likelihood (ML)**, **Maximum A Posteriori (MAP)**, and **full Bayesian (MCMC + HMC/NUTS)** phylogenetic inference on the exact same model specification.

In this vignette we:

1. Simulate a 10-taxon nucleotide alignment under an $\text{HKY85} + \Gamma_4$ model.
2. Build a declarative `@phylomodel` with `UniformTreePrior` and `PhyloCTMC`.
3. Fit the tree and substitution parameters by `fit_ml` and `fit_map`.
4. Sample the joint posterior with hybrid `:NUTS` + topology moves (`sample_mcmc`).
5. Summarize posterior parameters (`summarize_posterior`), convert multi-chain posteriors into `MCMCChains.Chains` for convergence diagnostics (`summarize`, `hpd`, `autocor`) and publication-grade trace, density, and `PairPlots.jl` corner plots, and verify RF accuracy against the true tree.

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
alpha          mean =    0.674  median =    0.668  95% HPD = [   0.552,    0.826]  ESS =  271.1
kappa          mean =    3.752  median =    3.746  95% HPD = [   3.301,    4.281]  ESS =  339.6
logjoint       mean = -4913.432  median = -4913.292  95% HPD = [-4920.129, -4907.902]  ESS =  140.3
loglikelihood  mean = -4934.777  median = -4934.627  95% HPD = [-4941.666, -4929.336]  ESS =  138.3
logprior       mean =   21.345  median =   21.363  95% HPD = [  19.788,   22.834]  ESS =  311.1
tree.length    mean =    1.503  median =    1.499  95% HPD = [   1.359,    1.648]  ESS =  315.3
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

## Multi-Chain Diagnostics & Plotting with `MCMCChains.jl`

When `MCMCChains.jl` is loaded alongside `PhyloInference.jl`, the lightweight `PhyloInferenceMCMCChainsExt` package extension activates automatically and lets you convert any `PhyloPosterior` (or vector of independent chains) directly into an `MCMCChains.Chains` object. Continuous parameters and tree summary metrics (`tree.length`, and `tree.root_height` for `TimeTree` models) are placed in `:parameters`, while `logprior`, `loglikelihood`, and `logjoint` go into `:internals` and operator acceptance rates are preserved in `chn.info.operator_stats`.

Here we run a second independent NUTS chain, combine both runs into a 2-chain `Chains` object, and compute multi-chain bulk/tail ESS, split-$\hat{R}$, 95% HPD intervals, and lag autocorrelations:

``` julia
using MCMCChains
using CairoMakie
using PairPlots

post2 = sample_mcmc(
    model;
    n_iter = 1200,
    burnin = 300,
    thin = 2,
    continuous_sampler = :NUTS,
    rng = MersenneTwister(102)
)

chn = Chains([post, post2])
show(stdout, MIME("text/plain"), summarize(chn))
println("\n\n95% HPD intervals:")
show(stdout, MIME("text/plain"), hpd(chn; alpha = 0.05))
println("\n\nAutocorrelation at lags 1, 5, 10, 20:")
show(stdout, MIME("text/plain"), autocor(chn; lags = [1, 5, 10, 20]))
println()
```

```


   parameters      mean       std      mcse   ess_bulk   ess_tail      rhat    ⋯
       Symbol   Float64   Float64   Float64    Float64    Float64   Float64    ⋯

        alpha    0.6708    0.0712    0.0028   630.0396   353.4234    1.0015    ⋯
        kappa    3.7631    0.2711    0.0122   505.6526   341.2101    1.0021    ⋯
  tree.length    1.5072    0.0836    0.0036   538.2397   301.3316    1.0056    ⋯

                                                                1 column omitted


95% HPD intervals:
HPD

   parameters     lower     upper
       Symbol   Float64   Float64

        alpha    0.5307    0.7994
        kappa    3.2929    4.2872
  tree.length    1.3608    1.6685



Autocorrelation at lags 1, 5, 10, 20:
Autocorrelation

   parameters     lag 1     lag 5    lag 10    lag 20
       Symbol   Float64   Float64   Float64   Float64

        alpha    0.1619   -0.0409   -0.0196   -0.0190
        kappa    0.2245    0.0481   -0.0469    0.0148
  tree.length    0.2490    0.0320   -0.0267    0.0201
```

### Multi-Chain Trace, Posterior Density, and Autocorrelation Diagnostics

Because `chn` is a standard `MCMCChains.Chains` object (`n_samples × n_vars × n_chains`), it plugs straight into Makie diagnostic plots (or `StatsPlots.plot(chn)` if you use the `Plots.jl` stack) and exposes both `:parameters` and `:internals` (such as `logjoint`):

``` julia
iters = collect(range(chn))
plot_vars = [
    (:kappa, "κ (ts/tv ratio)", 4.0),
    (:alpha, "α (Gamma4 shape)", 0.6),
    (Symbol("tree.length"), "Tree length (subs/site)", tree_length(true_tree)),
    (:logjoint, "log joint (internal)", nothing),
]
chain_cols = (:royalblue, :darkorange)

fig_diag = Figure(size = (920, 760), fontsize = 11)
for (row, (sym, lbl, truth)) in enumerate(plot_vars)
    ax_tr = Axis(fig_diag[row, 1];
        title = row == 1 ? "Multi-Chain Traceplots" : "",
        xlabel = row == length(plot_vars) ? "MCMC iteration" : "",
        ylabel = lbl,
    )
    ax_dn = Axis(fig_diag[row, 2];
        title = row == 1 ? "Posterior Densities" : "",
        xlabel = lbl,
        ylabel = "Density",
    )
    for c in 1:size(chn, 3)
        vals = vec(Array(chn[:, sym, c]))
        lines!(ax_tr, iters, vals; color = (chain_cols[c], 0.8), linewidth = 1.2, label = "Chain $c")
        density!(ax_dn, vals; color = (chain_cols[c], 0.25), strokecolor = chain_cols[c], strokewidth = 1.8, label = "Chain $c")
    end
    if truth !== nothing
        hlines!(ax_tr, [truth]; color = :black, linestyle = :dash, linewidth = 1.3)
        vlines!(ax_dn, [truth]; color = :black, linestyle = :dash, linewidth = 1.3)
    end
    row == 1 && axislegend(ax_tr; position = :rt, framevisible = false, labelsize = 9)
end
fig_diag
```

### Joint Posterior Corner Plot (`PairPlots.jl`)

`PairPlots.jl` accepts `MCMCChains.Chains` directly, rendering marginal histograms/densities, bivariate contours, and ground-truth reference lines in a single call:

``` julia
fig_pair = pairplot(
    chn => (
        PairPlots.Scatter(color = (:royalblue, 0.25), markersize = 4),
        PairPlots.Contour(color = :navy),
        PairPlots.MarginHist(color = (:royalblue, 0.35)),
        PairPlots.MarginDensity(color = :navy, linewidth = 2),
    ),
    PairPlots.Truth(
        (; kappa = 4.0, alpha = 0.6, Symbol("tree.length") => tree_length(true_tree));
        label = "True values",
        color = :crimson,
        linewidth = 1.6,
    ),
)
fig_pair
```
