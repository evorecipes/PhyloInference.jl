# Phylodynamics.jl Integration

`PhyloInference.jl` shares `Phylodynamics.jl`'s exact APE `phylo` node numbering
(`1:ntips` tips, `ntips + 1` root, `ntips + 2 : ntotal` internals). Loading both
packages activates the `PhyloInferencePhylodynamicsExt` weak-dependency extension:

## Bidirectional Tree Conversion

```julia
using PhyloInference, Phylodynamics

# Convert inferred TimeTree -> Phylodynamics.PhyloTree or DatedTree
pt  = to_phylodynamics_tree(time_tree; tip_states = states)
bdt = to_dated_tree(time_tree; demes = ["Y1", "Y2"], tip_states = states)

# Run downstream Phylodynamics.jl analyses directly
pars = Phylodynamics.parsimony_counts(pt)
mk2  = Phylodynamics.fit_mk2_ml(pt)
anc  = Phylodynamics.ace(bdt, theta, dm)

# Convert simulated Phylodynamics.PhyloTree -> PhyloInference.TimeTree
tt_sim = from_phylodynamics_tree(tree_coal)
aln_sim = simulate_alignment(tt_sim, GTR(er, pi), 1000; clock = StrictClock(1e-3))
```

## Joint Epidemiological & Phylogenetic Inference via `StructuredCoalescentPrior`

```julia
model = @phylomodel begin
    kappa   ~ LogNormal(1.0, 0.5)
    rate    ~ LogNormal(-6.0, 1.0)
    epsilon ~ LogNormal(-4.0, 1.0)
    phi     ~ LogNormal(1.0, 0.5)

    Q     := HKY85(kappa, emp_pi)
    clock := StrictClock(rate)
    theta := Dict("epsilon" => epsilon, "phi" => phi, "psi" => 1.0)

    tree ~ (StructuredCoalescentPrior(dm, theta; demes=["Y1", "Y2"], tip_states=states, likelihood=:PL2) => init_tt)
    seq  ~ PhyloCTMC(tree, Q; clock=clock)
    clamp!(seq, alignment)
end

post = sample_mcmc(model; n_iter=10_000, burnin=2000, continuous_sampler=:MH)
```
