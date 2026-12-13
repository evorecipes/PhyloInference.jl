# Discrete Phylogeography: BSSVS, GLM Rates, and Analytical Markov Jumps
Simon Frost


## Overview

`PhyloInference.jl` provides a complete discrete-trait phylogeography toolkit with machine-precision BEAST X parity:

- **`DiscreteTraitAlphabet`** & **`discrete_trait_alignment`** for arbitrary $K$-state locations or host species.
- Symmetric & asymmetric **`DiscreteTraitModel`**, with Lemey et al. (2009) **BSSVS** (`BSSVSIndicatorPrior`, `BitFlipOperator`, `bssvs_bayes_factors`).
- Lemey et al. (2014) **`GLMDiscreteTraitModel`** linking transition rates to standardized spatial/ecological covariates (`glm_design_matrix`, `standardize_glm_predictors`).
- Exact **`ancestral_state_probabilities`** & **`sample_ancestral_states`**.
- Exact single-`exp(2K × 2K)` Van Loan analytical **`expected_markov_jumps_and_rewards`** and time-binned **`markov_jump_skyline`**.

## Setup

``` julia
using PhyloInference
using Distributions
using Random
using Statistics
using Printf

rng = MersenneTwister(2031)
```

## 1. Asymmetric Discrete Trait CTMC with BSSVS Indicators

We simulate a 3-host (`Avian`, `Cattle`, `OtherMammal`) discrete trait across a 24-taxon dated tree where transmission occurs along two active routes (`Avian → Cattle` and `Cattle → OtherMammal`) and check whether BSSVS recovers them via Bayes factors:

``` julia
# Build a 24-taxon dated tree
leaves = ["T$i" for i in 1:24]
# Balanced 24-taxon rooted tree via UPGMA on random distances
D24 = zeros(24, 24)
for i in 1:24, j in (i+1):24
    d = 0.2 + 1.8 * rand(rng)
    D24[i, j] = d; D24[j, i] = d
end
tr24 = upgma(D24, leaves)

hosts = ["Avian", "Cattle", "OtherMammal"]
trait_alpha = DiscreteTraitAlphabet(hosts)
# 6 directed routes: (1->2), (1->3), (2->1), (2->3), (3->1), (3->2)
true_rates = [2.5, 0.01, 0.01, 2.0, 0.01, 0.01]
true_Q_trait = DiscreteTraitModel(true_rates; alphabet = trait_alpha, symmetric = false)

aln_trait = simulate_alignment(tr24, true_Q_trait, 1; clock = StrictClock(0.8), rng = rng)
aln_seq   = simulate_alignment(tr24, HKY85(3.0, [0.28, 0.22, 0.22, 0.28]), 400; clock = StrictClock(0.05), rng = rng)

bssvs_prior = BSSVSIndicatorPrior(6; poisson_mean = 1.0, min_active = 2)
dag_bssvs = @phylomodel begin
    seq_rate   ~ LogNormal(log(0.05), 0.5)
    trait_rate ~ LogNormal(0.0, 1.0)
    rel_rates  ~ (product_distribution([Gamma(1.0, 1.0) for _ in 1:6]) => ones(6))
    ind        ~ (bssvs_prior => ones(6))
    Q_seq      := HKY85(3.0, empirical_frequencies(aln_seq))
    Q_trait    := DiscreteTraitModel(rel_rates; alphabet = trait_alpha, indicators = ind, symmetric = false)
    clk_seq    := StrictClock(seq_rate)
    clk_trait  := StrictClock(trait_rate)
    tree       ~ (ConstantCoalescentPrior(1.0) => copy(tr24))
    seq        ~ PhyloCTMC(tree, Q_seq; clock = clk_seq)
    host       ~ PhyloCTMC(tree, Q_trait; clock = clk_trait)
    clamp!(seq, aln_seq)
    clamp!(host, aln_trait)
end

post_b = sample_mcmc(dag_bssvs; n_iter = 3000, burnin = 800, thin = 5, continuous_sampler = :MH, rng = MersenneTwister(12))
bfs = bssvs_bayes_factors(post_b.params[:ind], bssvs_prior)

route_names = ["Avian->Cattle", "Avian->Other", "Cattle->Avian", "Cattle->Other", "Other->Avian", "Other->Cattle"]
println("BSSVS Posterior Inclusion Probabilities & Bayes Factors:")
for k in 1:6
    @printf("  %-15s PIP = %.3f  BF = %6.2f\n", route_names[k], bfs.pip[k], bfs.bf[k])
end
```

```
BSSVS Posterior Inclusion Probabilities & Bayes Factors:
  Avian->Cattle   PIP = 0.625  BF =   2.48
  Avian->Other    PIP = 0.818  BF =   6.70
  Cattle->Avian   PIP = 0.486  BF =   1.41
  Cattle->Other   PIP = 0.445  BF =   1.20
  Other->Avian    PIP = 0.000  BF =   0.00
  Other->Cattle   PIP = 0.000  BF =   0.00
```

## 2. Analytical Van Loan Markov Jumps & Jump Skyline

Without running Monte Carlo stochastic mapping, `expected_markov_jumps_and_rewards` and `markov_jump_skyline` compute exact posterior expected transition counts and dwelling times across every branch and time bin using a single $2K \times 2K$ Van Loan block matrix exponential:

``` julia
jmps = expected_markov_jumps_and_rewards(tr24, aln_trait, true_Q_trait, StrictClock(0.8))
@printf("Total expected jumps across tree: %.2f | total dwelling time: %.2f (tree length: %.2f)\n",
        jmps.total_jumps, sum(jmps.rewards_time), tree_length(tr24))

bins = collect(range(0.0, root_height(tr24); length = 5))
sky = markov_jump_skyline(tr24, aln_trait, true_Q_trait, StrictClock(0.8); bin_edges = bins)
@printf("Skyline bin jump totals (sum = %.2f): %s\n",
        sum(sky.jumps_bins), string(round.(vec(sum(sky.jumps_bins; dims = (1, 2))); digits = 2)))
```

```
Total expected jumps across tree: 5.69 | total dwelling time: 7.68 (tree length: 7.68)
Skyline bin jump totals (sum = 5.69): [2.41, 1.68, 1.1, 0.51]
```

## 3. GLM Discrete Phylogeography (`GLMDiscreteTraitModel`)

Under Lemey et al. (2014), log relative transition rates are linear functions of $P$ standardized predictors $\mathbf{X}$ with coefficients $\boldsymbol{\beta}$ and inclusion indicators $\boldsymbol{\delta}$:

$$
\log \lambda_{ij} = \sum_{p=1}^{P} \delta_p \beta_p X_{ij, p}.
$$

``` julia
K = 4
loc_alpha = DiscreteTraitAlphabet(["North", "East", "South", "West"])
# 12 directed pairs: predictor 1 = adjacency (1 if adjacent, 0 if opposite), predictor 2 = log pop ratio
dist_pred = [1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0]
pop_pred  = [0.5, -0.2, 0.1, -0.5, -0.7, -0.4, 0.2, 0.7, 0.3, -0.1, 0.4, -0.3]
X_std = standardize_glm_predictors(hcat(dist_pred, pop_pred))

Q_glm = GLMDiscreteTraitModel(X_std, [-1.2, 0.8]; alphabet = loc_alpha, indicators = [1.0, 1.0], symmetric = false)
@printf("GLMDiscreteTraitModel Q trace = %.3f | states = %d\n",
        sum(abs, rate_matrix(Q_glm)), nstates(alphabet(Q_glm)))
```

```
GLMDiscreteTraitModel Q trace = 17.183 | states = 4
```
