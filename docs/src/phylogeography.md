# [Phylogeography](@id phylogeography)

`PhyloInference.jl` supports both **discrete-state** and **continuous-coordinate** phylogeography inside `@phylomodel` with machine-precision BEAST X parity.

## Discrete Phylogeography, BSSVS, GLM & Analytical Markov Jumps

```@example phylogeo
using PhyloInference, Random, Printf

rng = MersenneTwister(21)
tr = read_newick("(((A:0.3,B:0.3):0.4,(C:0.3,D:0.3):0.4):0.5,((E:0.3,F:0.3):0.4,(G:0.3,H:0.3):0.4):0.5);"; rooted = true)
alpha_loc = DiscreteTraitAlphabet(["North", "Central", "South"])
Q_loc = DiscreteTraitModel([2.0, 0.1, 0.2, 1.5, 0.1, 0.3]; alphabet = alpha_loc, symmetric = false)
aln_loc = simulate_alignment(tr, Q_loc, 1; clock = StrictClock(0.8), rng = rng)

jmps = expected_markov_jumps_and_rewards(tr, aln_loc, Q_loc, StrictClock(0.8))
@printf("Analytical Van Loan total expected jumps = %.2f | total dwelling time = %.2f\n",
        jmps.total_jumps, sum(jmps.rewards_time))
```

See [Vignette 06](@ref vignettes) for full BSSVS Bayes factors, `GLMDiscreteTraitModel`, and `markov_jump_skyline`.

## Continuous Brownian & Relaxed Random Walk (RRW) Phylogeography

```@example phylogeo
ntot = ntotal_nodes(tr); ridx = root_node(tr)
rrw_model = RRWTraitModel(1.5, 2.0, 0.4, ones(ntot); root_prior_mean = [38.0, -98.0], root_prior_precision = 0.001)
sim = simulate_continuous_traits(tr, rrw_model; root_state = [36.0, -101.0], trait_names = ["lat", "lon"], rng = rng)

# Missing & partially observed tip coordinates are handled natively in O(N)
vals = copy(sim.data.values); vals[2, 2] = NaN
dat_partial = ContinuousTraitData(tr.tip_labels, vals; trait_names = ["lat", "lon"])

anc = ancestral_continuous_trait_means(tr, dat_partial, rrw_model)
@printf("O(N) partial-missing logL = %.3f | root mean = (%.2f, %.2f)\n",
        anc.loglik, anc.root_mean[1], anc.root_mean[2])
```

See [Vignette 07](@ref vignettes) for a full joint sequence + 2D Cauchy RRW MCMC workflow.
