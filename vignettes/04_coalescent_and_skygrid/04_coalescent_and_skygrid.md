# Coalescent, Collapsed, GMRF Skygrid, and Birth-Death Skyline Phylodynamics
Simon Frost


## Overview

`PhyloInference.jl` provides a full suite of parametric and nonparametric phylodynamic tree priors:

- **`ConstantCoalescentPrior(Ne)`** and **`CollapsedConstantCoalescentPrior(alpha, beta)`** (analytically integrating out $N_e \sim \text{InvGamma}(\alpha, \beta)$ with exact Rao-Blackwellized posterior recovery via `rao_blackwell_Ne_summary`).
- **`SkygridCoalescentPrior(log_Ne, grid_times; precision = tau)`** (Gill et al. 2013; zero-offset parity with BEAST X `gmrfSkyGridLikelihood`), automatically accelerated by the zero-pruning **`SkygridBlockOperator`** (exact conjugate Gamma Gibbs $\tau \mid \log N_e$ + $O(M)$ tridiagonal Newton-Laplace block update + non-centered precision rescale).
- **`BirthDeathSkylinePrior`** (Stadler et al. 2013 BDSKY) supporting both extant ($\rho > 0$) and purely serial ($\rho = 0$) viral sampling.

## Setup

``` julia
using PhyloInference
using Distributions
using Random
using Statistics
using Printf

rng = MersenneTwister(2029)
```

## 1. Exact Collapsed Coalescent & Rao-Blackwellized $N_e$

When $N_e \sim \text{InverseGamma}(\alpha_0, \beta_0)$, the marginal tree density integrates out $N_e$ in closed form using the coalescent intensity $C(T) = \sum_i \binom{k_i}{2} \Delta t_i$:

$$
p(T) = \frac{\beta_0^{\alpha_0}}{\Gamma(\alpha_0)} \frac{\Gamma(\alpha_0 + n - 1)}{(\beta_0 + C(T))^{\alpha_0 + n - 1}}.
$$

``` julia
nwk = "((((T1:0.3,T2:0.3):0.5,(T3:0.4,T4:0.4):0.4):0.7,((T5:0.2,T6:0.2):0.6,(T7:0.5,T8:0.5):0.3):0.7):0.8,(((T9:0.3,T10:0.3):0.4,(T11:0.2,T12:0.2):0.5):0.8,((T13:0.4,T14:0.4):0.3,(T15:0.3,T16:0.3):0.4):0.8):0.8);"
tt16 = read_newick(nwk; rooted = true)
aln16 = simulate_alignment(tt16, HKY85(3.0, [0.28, 0.22, 0.22, 0.28]), 600; clock = StrictClock(0.05), rng = rng)

coll_prior = CollapsedConstantCoalescentPrior(2.0, 4.0)
dag_coll = @phylomodel begin
    kappa ~ LogNormal(1.0, 0.5)
    rate  ~ LogNormal(log(0.05), 0.5)
    Q     := HKY85(kappa, empirical_frequencies(aln16))
    clk   := StrictClock(rate)
    tree  ~ (coll_prior => copy(tt16))
    seq   ~ PhyloCTMC(tree, Q; clock = clk)
    clamp!(seq, aln16)
end

post_coll = sample_mcmc(dag_coll; n_iter = 2000, burnin = 500, thin = 5, continuous_sampler = :MH, rng = rng)
rb = rao_blackwell_Ne_summary(coll_prior, TimeTree[t for t in post_coll.trees[:tree]]; rng = rng)
@printf("Collapsed Coalescent Rao-Blackwellized Ne: mean = %.3f, sd = %.3f, 95%% CI = [%.3f, %.3f]\n",
        rb.mean, rb.sd, quantile(rb.draws, 0.025), quantile(rb.draws, 0.975))
```

```
Collapsed Coalescent Rao-Blackwellized Ne: mean = 3.574, sd = 2.094, 95% CI = [1.256, 8.816]
```

## 2. GMRF Skygrid Phylodynamics (`SkygridCoalescentPrior` + `SkygridBlockOperator`)

On a `SkygridCoalescentPrior` model, `default_operators` automatically wires `SkygridBlockOperator` to jointly sample `log_Ne` and precision `tau` at zero sequence-pruning cost:

``` julia
grid_t = collect(range(0.0, 2.5; length = 7))[2:end-1] # 5 internal cutoffs -> 6 epochs
M_ep   = length(grid_t) + 1

dag_sg = @phylomodel begin
    tau    ~ Gamma(1.0, 1.0)
    log_Ne ~ (MvNormal(zeros(M_ep), 1.0) => zeros(M_ep))
    kappa  ~ LogNormal(1.0, 0.5)
    rate   ~ LogNormal(log(0.05), 0.5)
    Q      := HKY85(kappa, empirical_frequencies(aln16))
    clk    := StrictClock(rate)
    tree   ~ (SkygridCoalescentPrior(log_Ne, grid_t; precision = tau) => copy(tt16))
    seq    ~ PhyloCTMC(tree, Q; clock = clk)
    clamp!(seq, aln16)
end

ops_sg = default_operators(dag_sg; continuous_sampler = :MH)
@printf("SkygridBlockOperator auto-wired: %s\n", string(any(op -> op isa SkygridBlockOperator, ops_sg)))

post_sg = sample_mcmc(dag_sg; n_iter = 3000, burnin = 800, thin = 5, operators = ops_sg, rng = MersenneTwister(77))
log_ne_mat = reduce(hcat, post_sg.params[:log_Ne])'
for k in 1:M_ep
    @printf("  Epoch %d: median Ne = %6.3f  (95%% CI [%5.3f, %6.3f])\n",
            k, exp(median(log_ne_mat[:, k])),
            exp(quantile(log_ne_mat[:, k], 0.025)), exp(quantile(log_ne_mat[:, k], 0.975)))
end
```

```
SkygridBlockOperator auto-wired: true
  Epoch 1: median Ne =  2.739  (95% CI [0.984,  8.838])
  Epoch 2: median Ne =  1.608  (95% CI [0.572,  4.396])
  Epoch 3: median Ne =  1.003  (95% CI [0.368,  2.608])
  Epoch 4: median Ne =  0.909  (95% CI [0.287,  2.478])
  Epoch 5: median Ne =  0.851  (95% CI [0.304,  3.454])
  Epoch 6: median Ne =  0.780  (95% CI [0.188,  2.838])
```

## 3. Serial Birth-Death Skyline (`BirthDeathSkylinePrior`)

We can also infer piecewise-constant effective reproduction numbers $R_e(t)$ directly under `BirthDeathSkylinePrior`:

``` julia
bdsky = BirthDeathSkylinePrior(
    [1.8, 1.1],  # birth (transmission) rates across 2 intervals
    [0.5, 0.5],  # death (recovery) rates
    [0.1, 0.1],  # serial sampling rates
    [1.2];       # interval change time
    rho = 0.05   # extant sampling fraction at present
)
@printf("BDSKY log-density on 16-taxon tree: %.4f\n", tree_logpdf(bdsky, tt16))
```

```
BDSKY log-density on 16-taxon tree: -34.6362
```
