# Heterochronous Dating and Uncorrelated Relaxed Molecular Clocks
Simon Frost


## Overview

Measurably evolving pathogens sampled across time allow joint estimation of the **substitution rate** (molecular clock), **time to the most recent common ancestor (tMRCA)**, and **branch-rate heterogeneity**.

In this vignette we demonstrate:

1. Root-to-tip temporal signal diagnostics (`clock_signal_check`, TempEst-style analytical regression).
2. Automatic dated `TimeTree` initialization (`date_unrooted_tree`).
3. Strict-clock vs. **Uncorrelated LogNormal (`UCLNClock`)** Bayesian phylodynamics with exact $2n-2$ `BranchRatePrior`, zero-pruning hyperparameter updates (`UCLNHyperparameterBlockOperator`), non-centered funnel rescaling (`UCLNStdevRescaleOperator`), and heterochronous crown-rate coordination (`HeteroCoordinatedCrownRateOperator`).

## Setup

``` julia
using PhyloInference
using Distributions
using Random
using Statistics
using Printf

rng = MersenneTwister(2028)
```

## Simulating a Heterochronous Viral Outbreak under UCLN

We construct a 12-taxon serially sampled `TimeTree` spanning 5 years (`2020.0` to `2025.0`, true root height `8.0` years, i.e., `tMRCA = 2017.0`), draw branch rates from $\text{UCLN}(\text{mean} = 0.015, \sigma = 0.35)$, and simulate a 1,200 bp nucleotide alignment.

``` julia
# Build a heterochronous 12-taxon TimeTree with known tip sampling dates
tip_labels_12 = ["V$i" for i in 1:12]
tip_dates_12  = [2020.2, 2020.8, 2021.3, 2021.7, 2022.1, 2022.9,
                 2023.2, 2023.6, 2024.0, 2024.4, 2024.7, 2025.0]
nwk_12 = "((((V1:1.2,V2:0.6):1.5,(V3:1.4,V4:1.0):1.2):1.6,((V5:1.5,V6:0.7):1.4,(V7:1.2,V8:0.8):1.3):1.4):1.5,((V9:1.1,V10:0.7):1.6,(V11:0.9,V12:0.6):1.5):2.5);"
true_tt = read_newick(nwk_12; rooted = true, tip_dates = tip_dates_12)

ntot = ntotal_nodes(true_tt)
ridx = root_node(true_tt)
true_mean = 0.015
true_sd   = 0.35
mu_ln = log(true_mean) - 0.5 * true_sd^2
true_rates = [u == ridx ? 1.0 : rand(rng, LogNormal(mu_ln, true_sd)) for u in 1:ntot]

aln = simulate_alignment(
    true_tt,
    HKY85(4.0, [0.30, 0.20, 0.20, 0.30]),
    1200;
    rate_model = DiscreteGamma(0.8, 4),
    clock = UCLNClock(true_rates, true_mean, true_sd),
    rng = rng
)
@printf("True root height = %.2f yr (tMRCA = %.2f) | alignment: %d × %d (%d patterns)\n",
        root_height(true_tt), true_tt.max_tip_date - root_height(true_tt),
        ntaxa(aln), nsites(aln), npatterns(aln))
```

```
True root height = 5.80 yr (tMRCA = 2019.20) | alignment: 12 × 1200 (151 patterns)
```

## Temporal Signal Check & Dated Tree Initialization

Before running dated Bayesian inference, we reconstruct an unrooted NJ tree, test for clock-like temporal signal with `clock_signal_check`, and produce a strictly valid dated initial `TimeTree` with `date_unrooted_tree`:

``` julia
nj = neighbor_joining(bitpacked_distance_matrix(aln), taxa_names(aln))
qc = clock_signal_check(nj, tip_dates_12)
@printf("TempEst clock signal: R² = %.3f | slope (est. rate) = %.4f subs/site/yr | est. tMRCA = %.2f (%s)\n",
        qc.r2, qc.slope, qc.tmrca_est, string(qc.signal_quality))

init_tt = date_unrooted_tree(nj, tip_dates_12; min_gap = 1e-3)
@printf("Initial dated TimeTree root height = %.2f yr (valid = %s)\n",
        root_height(init_tt), string(is_valid_timetree(init_tt)))
```

```
TempEst clock signal: R² = 0.982 | slope (est. rate) = 0.0097 subs/site/yr | est. tMRCA = 2017.21 (strong)
Initial dated TimeTree root height = 4.80 yr (valid = true)
```

## Bayesian UCLN Relaxed-Clock Inference

Notice how `BranchRatePrior(..., ntot, ridx)` assigns the exact $2n-2$ LogNormal branch-rate prior (skipping the unused root slot, matching BEAST's relaxed-clock prior). `default_operators` automatically wires:

- `HeightCutoffUpDownOperator` (tip-pinning-free heterochronous height/rate moves),
- `HeteroCoordinatedCrownRateOperator` (zero-pruning crown-height + rate compensation),
- `UCLNStdevRescaleOperator` (non-centered z-score-preserving funnel breaker),
- `UCLNHyperparameterBlockOperator` (zero-pruning centered sufficient-statistic `(mean, sd)` updates), and
- `UCLNRateSwapOperator`.

``` julia
emp_pi = empirical_frequencies(aln)
r_init = root_node(init_tt)

dag_ucln = @phylomodel begin
    ucld_mean    ~ LogNormal(log(0.015), 1.0)
    ucld_stdev   ~ Exponential(0.5)
    branch_rates ~ (BranchRatePrior(LogNormal(log(ucld_mean) - 0.5 * ucld_stdev^2, ucld_stdev), ntot, r_init) => fill(0.015, ntot))
    kappa        ~ LogNormal(1.0, 0.8)
    alpha        ~ Exponential(1.0)
    pop_size     ~ LogNormal(1.5, 1.5)
    Q            := HKY85(kappa, emp_pi)
    rhas         := DiscreteGamma(alpha, 4)
    clk          := UCLNClock(branch_rates, ucld_mean, ucld_stdev)
    tree         ~ (ConstantCoalescentPrior(pop_size) => copy(init_tt))
    seq          ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clk, backend = AutoBackend())
    clamp!(seq, aln)
end

ops = default_operators(dag_ucln; continuous_sampler = :MH)
println("Auto-wired UCLN specialized operators:")
for op in ops
    nm = nameof(typeof(op))
    if occursin("UCLN", String(nm)) || occursin("Cutoff", String(nm)) || occursin("Crown", String(nm))
        println("  - ", nm)
    end
end

post = sample_mcmc(dag_ucln; n_iter = 6000, burnin = 1500, thin = 5, operators = ops, rng = MersenneTwister(42))

rh_post = [root_height(tr) for tr in post.trees[:tree]]
tmrca_post = true_tt.max_tip_date .- rh_post
@printf("\nPosterior summary (true mean=%.4f, sd=%.2f, rootH=%.2f, tMRCA=%.2f):\n",
        true_mean, true_sd, root_height(true_tt), true_tt.max_tip_date - root_height(true_tt))
@printf("  ucld_mean  : %.4f (95%% CI [%.4f, %.4f])\n",
        mean(post.params[:ucld_mean]), quantile(post.params[:ucld_mean], 0.025), quantile(post.params[:ucld_mean], 0.975))
@printf("  ucld_stdev : %.3f  (95%% CI [%.3f, %.3f])\n",
        mean(post.params[:ucld_stdev]), quantile(post.params[:ucld_stdev], 0.025), quantile(post.params[:ucld_stdev], 0.975))
@printf("  tMRCA      : %.2f  (95%% CI [%.2f, %.2f])\n",
        mean(tmrca_post), quantile(tmrca_post, 0.025), quantile(tmrca_post, 0.975))
```

```
Auto-wired UCLN specialized operators:
  - HeightCutoffUpDownOperator
  - HeteroCoordinatedCrownRateOperator
  - UCLNStdevRescaleOperator
  - UCLNHyperparameterBlockOperator
  - UCLNRateSwapOperator

Posterior summary (true mean=0.0150, sd=0.35, rootH=5.80, tMRCA=2019.20):
  ucld_mean  : 0.0147 (95% CI [0.0117, 0.0191])
  ucld_stdev : 0.163  (95% CI [0.011, 0.424])
  tMRCA      : 2018.87  (95% CI [2017.81, 2020.16])
```
