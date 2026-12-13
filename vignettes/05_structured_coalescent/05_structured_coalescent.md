# Differentiable Structured Coalescent ODEs and Ancestral Deme Reconstruction
Simon Frost


## Overview

`PhyloInference.jl` implements a native, smooth, **`ForwardDiff`-differentiable structured coalescent ODE engine** supporting Volz (2012) `:PL2`, Müller et al. (2017) `:MASCOT`, and `:QL` likelihood approximations across:

- **`IslandStructuredCoalescentPrior(Ne, M; ...)`**: equilibrium multi-deme island models with an exact closed-form 2-deme kernel and an $M_0$-collapsed matrix-exponential 5-point Boole kernel for $D \ge 3$ demes.
- **`SIRStructuredCoalescentPrior` / `TwoDemeSIRStructuredCoalescentPrior` / `ODEStructuredCoalescentPrior`**: arbitrary compartmental epidemic ODEs solved forward in time and integrated backward along the phylogeny.
- **`StructuredCoalescentBlockOperator`**: auto-wired zero-pruning correlated AVMVN block over all scalar and vector demographic/migration parameters.
- **`structured_coalescent_ancestral_states`**: exact internal-node and root deme posterior probabilities in a single backward sweep.

## Setup

``` julia
using PhyloInference
using Distributions
using ForwardDiff
using Random
using Statistics
using Printf

rng = MersenneTwister(2030)
```

## 1. Multi-Deme Island Coalescent & Ancestral Deme Probabilities

Consider a 12-taxon phylogeny sampled across three host demes (`Avian`, `Cattle`, `OtherMammal`), with backward migration rate matrix $M_{l,k}$ (rate a lineage in deme $l$ migrates backward in time to deme $k$):

``` julia
nwk12 = "((((A1:0.2,A2:0.2):0.3,(A3:0.25,A4:0.25):0.25):0.5,((C1:0.15,C2:0.15):0.25,(C3:0.2,C4:0.2):0.2):0.6):0.6,((C5:0.15,M1:0.15):0.3,(M2:0.2,A5:0.2):0.25):0.85);"
tr12 = read_newick(nwk12; rooted = true)
# Deme assignments: 1=Avian, 2=Cattle, 3=OtherMammal
tip_demes = [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 1]
demes = ["Avian", "Cattle", "OtherMammal"]

Ne_true = [2.0, 0.6, 0.5]
M_true  = [0.0 0.05 0.02;
           0.8 0.0  0.05;
           0.6 0.4  0.0]

sc_prior = IslandStructuredCoalescentPrior(Ne_true, M_true; tip_states = tip_demes, demes = demes)
anc = structured_coalescent_ancestral_states(sc_prior, tr12)
@printf("3-deme Island log-density: %.4f\n", anc.loglik)
@printf("Inferred root deme probabilities: Avian = %.3f, Cattle = %.3f, OtherMammal = %.3f\n",
        anc.root_probs[1], anc.root_probs[2], anc.root_probs[3])
```

```
3-deme Island log-density: -15.7734
Inferred root deme probabilities: Avian = 0.944, Cattle = 0.053, OtherMammal = 0.003
```

## 2. Exact `ForwardDiff` Gradients w.r.t. Epidemiological Parameters

Both `IslandStructuredCoalescentPrior` and compartmental epidemic ODEs (`TwoDemeSIRStructuredCoalescentPrior`) are natively differentiable via `ForwardDiff.gradient`:

``` julia
tip_2d = [i <= 6 ? 1 : 2 for i in 1:12]
function sir_loglik(theta)
    p = TwoDemeSIRStructuredCoalescentPrior(
        theta[1], theta[2], 0.15, 0.15;
        m12 = theta[3], m21 = theta[4],
        N1 = 500.0, N2 = 500.0, I1_0 = 5.0, I2_0 = 2.0,
        t0 = -10.0, t1 = 0.0, nsteps = 80,
        tip_states = tip_2d, likelihood = :PL2
    )
    return tree_logpdf(p, tr12)
end

theta0 = [0.45, 0.35, 0.05, 0.02]
g_ad = ForwardDiff.gradient(sir_loglik, theta0)
@printf("TwoDemeSIR loglik = %.4f\n", sir_loglik(theta0))
@printf("Exact AD gradient [d/dbeta11, d/dbeta22, d/dm12, d/dm21] = [%.3f, %.3f, %.3f, %.3f]\n",
        g_ad[1], g_ad[2], g_ad[3], g_ad[4])
```

```
TwoDemeSIR loglik = -50.3308
Exact AD gradient [d/dbeta11, d/dbeta22, d/dm12, d/dm21] = [-47.463, -24.641, 24.060, 12.333]
```

## 3. Joint Sequence + 3-Deme Structured Coalescent MCMC

When a `@phylomodel` uses an `AbstractStructuredCoalescentPrior`, `default_operators` automatically adds the zero-pruning correlated `StructuredCoalescentBlockOperator` over all demographic and migration parameters (`Ne3`, `mig6`):

``` julia
aln12 = simulate_alignment(tr12, HKY85(3.5, [0.28, 0.22, 0.22, 0.28]), 500; clock = StrictClock(0.05), rng = rng)

dag_sc = @phylomodel begin
    Ne3  ~ (product_distribution([LogNormal(0.0, 1.0) for _ in 1:3]) => [1.5, 0.8, 0.8])
    mig6 ~ (product_distribution([Exponential(0.5) for _ in 1:6]) => fill(0.3, 6))
    M3   := [0.0 mig6[1] mig6[2]; mig6[3] 0.0 mig6[4]; mig6[5] mig6[6] 0.0]
    rate ~ LogNormal(log(0.05), 0.5)
    Q    := HKY85(3.5, empirical_frequencies(aln12))
    clk  := StrictClock(rate)
    tree ~ (IslandStructuredCoalescentPrior(Ne3, M3; tip_states = tip_demes, demes = demes) => copy(tr12))
    seq  ~ PhyloCTMC(tree, Q; clock = clk)
    clamp!(seq, aln12)
end

ops_sc = default_operators(dag_sc; continuous_sampler = :MH)
@printf("StructuredCoalescentBlockOperator auto-wired: %s\n",
        string(any(op -> op isa StructuredCoalescentBlockOperator, ops_sc)))

post_sc = sample_mcmc(dag_sc; n_iter = 2500, burnin = 600, thin = 5, operators = ops_sc, rng = MersenneTwister(55))

# Compute posterior mean root deme probabilities across sampled trees
nsamp = length(post_sc.trees[:tree])
root_probs = zeros(nsamp, 3)
for i in 1:nsamp
    ne = post_sc.params[:Ne3][i]
    mg = post_sc.params[:mig6][i]
    Mm = [0.0 mg[1] mg[2]; mg[3] 0.0 mg[4]; mg[5] mg[6] 0.0]
    pr = IslandStructuredCoalescentPrior(ne, Mm; tip_states = tip_demes, demes = demes)
    root_probs[i, :] .= structured_coalescent_ancestral_states(pr, post_sc.trees[:tree][i]).root_probs
end
@printf("Posterior root origin probabilities: Avian = %.3f, Cattle = %.3f, OtherMammal = %.3f\n",
        mean(root_probs[:, 1]), mean(root_probs[:, 2]), mean(root_probs[:, 3]))
```

```
StructuredCoalescentBlockOperator auto-wired: true
Posterior root origin probabilities: Avian = 0.357, Cattle = 0.264, OtherMammal = 0.379
```
