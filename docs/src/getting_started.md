# [Getting Started](@id getting-started)

This guide walks through a complete end-to-end phylogenetic analysis in `PhyloInference.jl` — from simulating (or reading) a sequence alignment through Maximum Likelihood (`fit_ml`), MAP (`fit_map`), and Bayesian hybrid `:NUTS` MCMC (`sample_mcmc`).

## 1. Simulate or Read a Sequence Alignment

Alignments can be loaded with `read_fasta`, `read_phylip`, or `read_nexus_alignment`, or simulated directly from any tree and substitution model:

```@example gs
using PhyloInference, Distributions, Random, Printf

rng = MersenneTwister(42)
true_tr = read_newick("(((A:0.08,B:0.10):0.06,(C:0.09,D:0.07):0.08):0.07,(E:0.11,F:0.09):0.09);"; rooted = false)
aln = simulate_alignment(
    true_tr,
    HKY85(3.5, [0.30, 0.20, 0.20, 0.30]),
    600;
    rate_model = DiscreteGamma(0.7, 4),
    clock = NoClock(),
    rng = rng
)
@printf("Loaded %d taxa, %d sites (%d unique site patterns)\n",
        ntaxa(aln), nsites(aln), npatterns(aln))
```

## 2. Build a `@phylomodel`

We initialize an unrooted Neighbor-Joining starting tree from `bitpacked_distance_matrix(aln)` and declare a graphical model:

```@example gs
nj = neighbor_joining(bitpacked_distance_matrix(aln), taxa_names(aln))
emp_pi = empirical_frequencies(aln)

model = @phylomodel begin
    pi    <- emp_pi
    kappa ~ LogNormal(1.0, 0.8)
    alpha ~ Exponential(1.0)
    Q     := HKY85(kappa, pi)
    rhas  := DiscreteGamma(alpha, 4)
    tree  ~ (UniformTreePrior(branch_prior = Exponential(0.1)) => copy(nj))
    seq   ~ PhyloCTMC(tree, Q; rate_model = rhas)
    clamp!(seq, aln)
end
@printf("Initial log-likelihood: %.2f (RF to true tree = %d)\n",
        loglikelihood(model), rf_distance(nj, true_tr))
```

## 3. Maximum Likelihood (`fit_ml`) & MAP (`fit_map`)

```@example gs
ml_fit  = fit_ml(model)
map_fit = fit_map(model)

@printf("ML  : logL = %.2f | kappa = %.3f | alpha = %.3f | RF = %d\n",
        ml_fit.loglikelihood, ml_fit.params[:kappa], ml_fit.params[:alpha],
        rf_distance(ml_fit.trees[:tree], true_tr))
@printf("MAP : logP = %.2f | kappa = %.3f | alpha = %.3f | RF = %d\n",
        map_fit.logjoint, map_fit.params[:kappa], map_fit.params[:alpha],
        rf_distance(map_fit.trees[:tree], true_tr))
```

## 4. Full Bayesian Inference (`sample_mcmc`) & Diagnostics

```@example gs
post = sample_mcmc(model; n_iter = 600, burnin = 150, thin = 2, continuous_sampler = :NUTS, rng = MersenneTwister(7))
summ = summarize_posterior(post)

for k in ("kappa", "alpha", "tree.length", "loglikelihood")
    s = summ[k]
    @printf("%-14s mean = %8.3f  95%% HPD = [%8.3f, %8.3f]\n",
            k, s.mean, s.hpd95[1], s.hpd95[2])
end
```

For full dated viral outbreaks, relaxed clocks, Skygrid, structured coalescent ODEs, and discrete/continuous phylogeography, see the worked [Vignettes](@ref vignettes).
