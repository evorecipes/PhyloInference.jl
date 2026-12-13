# Continuous-Trait Brownian and Relaxed Random Walk (RRW) Phylogeography
Simon Frost


## Overview

`PhyloInference.jl` provides an exact $O(N)$ continuous-trait phylogeography engine supporting both homogeneous **Multivariate Brownian Motion (`BrownianTraitModel`)** and **Lemey et al. (2010) Relaxed Random Walks (`RRWTraitModel`)**:

- **$O(N d^2)$ Kronecker postorder precision pruning** for complete and completely missing tips, plus **$O(N d^3)$ general canonical precision pruning** for arbitrarily partially observed tips (e.g., known latitude, missing longitude).
- **Machine-precision parity** ($|\Delta \log L| \approx 2.5\times 10^{-12}$) with BEAST X `multivariateTraitLikelihood` (`conjugateRootPrior`), plus diffuse/REML flat root priors (`root_prior_precision = 0.0`).
- **Exact `ForwardDiff` AD** with respect to diffusion precision, RRW branch multipliers, and `TimeTree` internal heights.
- **$O(N)$ preorder ancestral reconstruction** (`ancestral_continuous_trait_means` & `sample_ancestral_continuous_traits`).
- Native `@phylomodel` integration via **`PhyloContinuousTrait`**.

## Setup

``` julia
using PhyloInference
using Distributions
using Random
using Statistics
using Printf

rng = MersenneTwister(2032)
```

## 1. Simulating 2D Geographic Dispersal under Cauchy RRW

Along each branch $u$ of length $b_u$ with RRW multiplier $c_u \sim \text{InverseGamma}(0.5, 0.5)$ (Cauchy RRW), geographic coordinates evolve as:

$$
\mathbf{X}_u \mid \mathbf{X}_{\text{pa}(u)} \sim \mathcal{N}\!\left(\mathbf{X}_{\text{pa}(u)},\; (b_u c_u) \mathbf{P}^{-1}\right).
$$

``` julia
nwk16 = "((((T1:0.3,T2:0.3):0.5,(T3:0.4,T4:0.4):0.4):0.7,((T5:0.2,T6:0.2):0.6,(T7:0.5,T8:0.5):0.3):0.7):0.8,(((T9:0.3,T10:0.3):0.4,(T11:0.2,T12:0.2):0.5):0.8,((T13:0.4,T14:0.4):0.3,(T15:0.3,T16:0.3):0.4):0.8):0.8);"
tr16 = read_newick(nwk16; rooted = true)
ntot = ntotal_nodes(tr16); ridx = root_node(tr16)

true_root_xy = [36.0, -101.0] # Central US origin (lat, lon)
true_rrw_rates = [u == ridx ? 1.0 : clamp(rand(rng, LogNormal(-0.18, 0.6)), 0.1, 10.0) for u in 1:ntot]
true_model = RRWTraitModel(2.0, 3.0, 0.35, true_rrw_rates; root_prior_mean = [38.0, -98.0], root_prior_precision = 0.001)

sim = simulate_continuous_traits(tr16, true_model; root_state = true_root_xy, trait_names = ["lat", "lon"], rng = rng)
data_full = sim.data

# Introduce missing & partially missing tip coordinates (tip 2 fully missing, tip 5 missing longitude)
vals_miss = copy(data_full.values)
vals_miss[2, :] .= NaN
vals_miss[5, 2] = NaN
data_miss = ContinuousTraitData(tr16.tip_labels, vals_miss; trait_names = ["lat", "lon"])

@printf("Complete logL = %.4f | Partial-missing logL = %.4f\n",
        continuous_trait_loglikelihood(tr16, data_full, true_model),
        continuous_trait_loglikelihood(tr16, data_miss, true_model))
```

```
Complete logL = -74.6148 | Partial-missing logL = -68.4358
```

## 2. Exact $O(N)$ Ancestral Root & Missing-Tip Reconstruction

`ancestral_continuous_trait_means` returns exact marginal posterior means and covariances at the root, every internal node, and every missing tip in a single $O(N)$ preorder sweep:

``` julia
anc = ancestral_continuous_trait_means(tr16, data_miss, true_model)
@printf("True root coords  : (%.2f, %.2f)\n", true_root_xy[1], true_root_xy[2])
@printf("Reconstructed root: (%.2f ± %.2f, %.2f ± %.2f)\n",
        anc.root_mean[1], sqrt(anc.root_cov[1, 1]),
        anc.root_mean[2], sqrt(anc.root_cov[2, 2]))
@printf("Imputed missing tip 2: (%.2f, %.2f) vs true (%.2f, %.2f)\n",
        anc.means[2, 1], anc.means[2, 2], data_full.values[2, 1], data_full.values[2, 2])
```

```
True root coords  : (36.00, -101.00)
Reconstructed root: (36.94 ± 1.56, -105.22 ± 2.34)
Imputed missing tip 2: (35.24, -108.73) vs true (34.54, -106.86)
```

## 3. Joint Sequence + 2D Cauchy RRW Phylogeography MCMC

Now we combine a sequence alignment (`PhyloCTMC`) and 2D geographic coordinates (`PhyloContinuousTrait`) inside a single `@phylomodel` and jointly infer the phylogeny, molecular clock, diffusion covariance $(\sigma_{\text{lat}}, \sigma_{\text{lon}}, \rho)$, and branch-specific RRW multipliers:

``` julia
aln16 = simulate_alignment(tr16, HKY85(3.5, [0.28, 0.22, 0.22, 0.28]), 500; clock = StrictClock(0.05), rng = rng)

dag_geo = @phylomodel begin
    clock_rate ~ LogNormal(log(0.05), 0.5)
    pop_size   ~ LogNormal(0.0, 1.0)
    sigma_lat  ~ LogNormal(0.7, 0.8)
    sigma_lon  ~ LogNormal(1.0, 0.8)
    rho        ~ Uniform(-0.95, 0.95)
    rrw_rates  ~ (BranchRatePrior(InverseGamma(0.5, 0.5), ntot, ridx) => ones(ntot))
    Q          := HKY85(3.5, empirical_frequencies(aln16))
    clk        := StrictClock(clock_rate)
    tmod       := RRWTraitModel(sigma_lat, sigma_lon, rho, rrw_rates; root_prior_mean = [38.0, -98.0], root_prior_precision = 0.001)
    tree       ~ (ConstantCoalescentPrior(pop_size) => copy(tr16))
    seq        ~ PhyloCTMC(tree, Q; clock = clk)
    coords     ~ PhyloContinuousTrait(tree, tmod)
    clamp!(seq, aln16)
    clamp!(coords, data_miss)
end

post_geo = sample_mcmc(dag_geo; n_iter = 2500, burnin = 600, thin = 5, continuous_sampler = :MH, rng = MersenneTwister(99))

# Sample joint ancestral root coordinates across the posterior
nsamp = length(post_geo.trees[:tree])
root_draws = zeros(nsamp, 2)
for i in 1:nsamp
    tm = RRWTraitModel(
        post_geo.params[:sigma_lat][i], post_geo.params[:sigma_lon][i],
        post_geo.params[:rho][i], post_geo.params[:rrw_rates][i];
        root_prior_mean = [38.0, -98.0], root_prior_precision = 0.001
    )
    X_anc = sample_ancestral_continuous_traits(post_geo.trees[:tree][i], data_miss, tm; rng = rng)
    root_draws[i, :] .= X_anc[root_node(post_geo.trees[:tree][i]), :]
end

@printf("Posterior root location (true %.2f, %.2f):\n", true_root_xy[1], true_root_xy[2])
@printf("  lat = %.2f (95%% CI [%.2f, %.2f])\n",
        mean(root_draws[:, 1]), quantile(root_draws[:, 1], 0.025), quantile(root_draws[:, 1], 0.975))
@printf("  lon = %.2f (95%% CI [%.2f, %.2f])\n",
        mean(root_draws[:, 2]), quantile(root_draws[:, 2], 0.025), quantile(root_draws[:, 2], 0.975))
```

```
Posterior root location (true 36.00, -101.00):
  lat = 37.28 (95% CI [32.61, 41.38])
  lon = -105.58 (95% CI [-113.40, -99.58])
```
