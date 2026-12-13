# Likelihood Backends, Warm-Starting, Lorentz-Fitch SPR, and Parallel Tempering
Simon Frost


## Overview

This vignette demonstrates `PhyloInference.jl`'s performance and exploration controls for large and challenging datasets:

1. **Likelihood backends**: `NativeBackend()`, `ExactRepeatBackend()` (hybrid tiered site-repeat compression + 8-thread SIMD), `AutoBackend()`, `Float32Backend()` (FP32 SIMD/SGEMM with FP64 root accumulation for large AA/Codon supermatrices), and `BeagleBackend()` (when `libhmsbeagle` is available).
2. **Fast dated initialization**: `warmstart_timetree` (analytical-gradient height + rate optimization prior to MCMC).
3. **Non-local topology moves**: `LorentzSPROperator` (bit-plane Fitch Zanella SPR) and `sample_nrpt` (Non-Reversible Parallel Tempering).

## Setup

``` julia
using PhyloInference
using Distributions
using Random
using Statistics
using Printf

rng = MersenneTwister(2033)
```

## 1. Comparing Likelihood Backends (`Native`, `ExactRepeat`, `Float32`)

We simulate a low-divergence 32-taxon viral alignment (`3,000 bp`) where exact site-repeat compression shines, and compare exact log-likelihood parity across `NativeBackend()`, `ExactRepeatBackend()`, and `Float32Backend()`:

``` julia
leaves32 = ["S$i" for i in 1:32]
D32 = zeros(32, 32)
for i in 1:32, j in (i+1):32
    d = 0.02 + 0.15 * rand(rng)
    D32[i, j] = d; D32[j, i] = d
end
tr32 = upgma(D32, leaves32)
Q32  = HKY85(4.0, [0.30, 0.20, 0.20, 0.30])
rm32 = DiscreteGamma(0.5, 4)
clk32 = StrictClock(0.05)

aln32 = simulate_alignment(tr32, Q32, 3000; rate_model = rm32, clock = clk32, rng = rng)

c_nat = make_likelihood_cache(NativeBackend(), aln32, tr32, Q32, rm32)
c_rep = make_likelihood_cache(ExactRepeatBackend(), aln32, tr32, Q32, rm32)
c_f32 = make_likelihood_cache(Float32Backend(), aln32, tr32, Q32, rm32)

ll_nat = tree_loglikelihood!(c_nat, tr32, Q32, rm32, clk32; force_full = true)
ll_rep = tree_loglikelihood!(c_rep, tr32, Q32, rm32, clk32; force_full = true)
ll_f32 = tree_loglikelihood!(c_f32, tr32, Q32, rm32, clk32; force_full = true)

stats = repeat_compression_stats(c_rep)
@printf("NativeBackend      logL = %.8f\n", ll_nat)
@printf("ExactRepeatBackend logL = %.8f (|diff| = %.2e, compression = %.2f×)\n",
        ll_rep, abs(ll_rep - ll_nat), stats.ratio)
@printf("Float32Backend     logL = %.8f (rel_diff = %.2e)\n",
        ll_f32, abs(ll_f32 - ll_nat) / abs(ll_nat))
@printf("libhmsbeagle available on this system: %s\n", string(beagle_available()))
```

```
NativeBackend      logL = -5214.65979697
ExactRepeatBackend logL = -5214.65979697 (|diff| = 0.00e+00, compression = 5.40×)
Float32Backend     logL = -5214.66027864 (rel_diff = 9.24e-08)
libhmsbeagle available on this system: true
```

## 2. Fast Warm-Starting (`warmstart_timetree`) & Non-Local Fitch SPR (`lorentz_spr = true`)

On larger outbreaks, `warmstart_timetree` quickly optimizes initial node heights and substitution parameters before starting MCMC, while `lorentz_spr = true` adds exact-Hastings-ratio bit-plane Fitch SPR moves:

``` julia
# Warm-start a dated TimeTree directly from an alignment and tip dates
tip_dates32 = [2025.0 - tr32.node_heights[i] for i in 1:32]
ws = warmstart_timetree(aln32, tip_dates32; max_rounds = 1, max_lbfgs_iters = 10, polish_iters = 10, rng = MersenneTwister(7))
println("Warm-start result: ", ws)

dag32 = @phylomodel begin
    kappa ~ (LogNormal(1.0, 0.8) => ws.kappa)
    alpha ~ (Exponential(1.0) => ws.alpha)
    rate  ~ (LogNormal(log(0.05), 0.8) => ws.rate)
    Ne    ~ (LogNormal(0.0, 1.0) => ws.Ne)
    Q     := HKY85(kappa, ws.freqs)
    rhas  := DiscreteGamma(alpha, 4)
    clk   := StrictClock(rate)
    tree  ~ (ConstantCoalescentPrior(Ne) => copy(ws.tree))
    seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clk, backend = AutoBackend())
    clamp!(seq, aln32)
end

ops_spr = default_operators(dag32; continuous_sampler = :MH, lorentz_spr = true, lorentz_full_fitch = true)
post32 = sample_mcmc(dag32; n_iter = 1000, burnin = 250, thin = 5, operators = ops_spr, rng = MersenneTwister(7))
@printf("MCMC with Bit-Plane Fitch SPR completed: mean logL = %.2f\n", mean(post32.loglikelihood))
```

```
Warm-start result: WarmStartResult(rate=0.05, Ne=0.001, kappa=4.127, alpha=0.05, dated_ll=-5312.04, elapsed=0.476s)
MCMC with Bit-Plane Fitch SPR completed: mean logL = -5703.55
```

## 3. Non-Reversible Parallel Tempering (`sample_nrpt`)

For multimodal posteriors, `sample_nrpt` runs $K$ tempered chains with even/odd deterministic swap schedules (Syed et al. 2022):

``` julia
tr6 = read_newick("(((A:0.2,B:0.2):0.3,C:0.5):0.4,((D:0.2,E:0.2):0.3,F:0.5):0.4);"; rooted = true)
aln6 = simulate_alignment(tr6, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 250; clock = StrictClock(0.1), rng = rng)

dag6 = @phylomodel begin
    kappa ~ LogNormal(1.0, 0.5)
    rate  ~ LogNormal(log(0.1), 0.5)
    Ne    ~ LogNormal(0.0, 1.0)
    Q     := HKY85(kappa, [0.25, 0.25, 0.25, 0.25])
    clk   := StrictClock(rate)
    tree  ~ (ConstantCoalescentPrior(Ne) => copy(tr6))
    seq   ~ PhyloCTMC(tree, Q; clock = clk)
    clamp!(seq, aln6)
end

nrpt_res = sample_nrpt(dag6; n_chains = 4, n_rounds = 40, n_local = 15, burnin_rounds = 10, thin_rounds = 1, continuous_sampler = :MH, rng = MersenneTwister(8))
@printf("NRPT (4 chains) cold-chain mean logL = %.2f | swap rates = %s | round-trips = %d\n",
        mean(nrpt_res.posterior.loglikelihood), string(round.(nrpt_res.swap_rates; digits = 2)), nrpt_res.round_trips)
```

```
NRPT (4 chains) cold-chain mean logL = -740.89 | swap rates = [0.47, 0.27, 0.13] | round-trips = 1
```
