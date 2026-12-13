# [Graphical Model DSL](@id dsl)

`PhyloInference.jl` uses a RevBayes-inspired declarative graphical model macro (`@phylomodel`) that compiles statements into a [`ModelDAG`](@ref).

## Statement Syntax

| Statement | DAG Node Type | Meaning |
|---|---|---|
| `c <- expr` | `ConstantNode` | Fixed data or constant hyperparameter |
| `x ~ Dist(...)` | `StochasticNode` | Random variable auto-initialized from prior |
| `x ~ (Dist(...) => init)` | `StochasticNode` | Random variable with explicit starting value |
| `y := f(x, ...)` | `DeterministicNode` | Pure transformation (parents auto-inferred) |
| `clamp!(node, data)` | Clamped `StochasticNode` | Observed alignment (`SiteAlignment`) or continuous traits (`ContinuousTraitData`) |

## Markov-Blanket Dirty Tracking & Rollback

Changing a stochastic node via `set_value!` marks only its Markov-blanket descendants dirty (stopping at downstream `StochasticNode`s). Pure hyperparameter updates on `UncorrelatedRelaxedClock` skip sequence pruning automatically when `branch_rates` are unchanged.

```@example dsl
using PhyloInference, Distributions, Random, Printf

rng = MersenneTwister(12)
tr = read_newick("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);"; rooted = true)
aln = simulate_alignment(tr, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 200; clock = StrictClock(0.5), rng = rng)

dag = @phylomodel begin
    kappa ~ LogNormal(1.0, 0.5)
    rate  ~ LogNormal(log(0.5), 0.5)
    Ne    ~ LogNormal(0.0, 1.0)
    Q     := HKY85(kappa, [0.25, 0.25, 0.25, 0.25])
    clk   := StrictClock(rate)
    tree  ~ (ConstantCoalescentPrior(Ne) => copy(tr))
    seq   ~ PhyloCTMC(tree, Q; clock = clk)
    clamp!(seq, aln)
end

@printf("logprior = %.3f | loglikelihood = %.3f | logjoint = %.3f\n",
        logprior(dag), loglikelihood(dag), logjoint(dag))

checkpoint!(dag)
set_value!(dag, :kappa, 6.0)
@printf("After kappa -> 6.0: logjoint = %.3f\n", logjoint(dag))
rollback!(dag)
@printf("After rollback!   : logjoint = %.3f (kappa = %.3f)\n", logjoint(dag), dag[:kappa])
```

## Unconstrained Bijectors & `LogDensityProblems.jl`

`compile_continuous_block(dag; include_trees = true)` packs all continuous parameters and internal `TimeTree` heights (via `TimeTreeHeightBijector`) into an unconstrained Euclidean `LogDensityProblems.jl` target with exact analytical gradients:

```@example dsl
using LogDensityProblems

ld = compile_continuous_block(dag; include_trees = true)
θ0 = pack_unconstrained(ld)
val, grad = LogDensityProblems.logdensity_and_gradient(ld, θ0)
@printf("Unconstrained dim = %d | logdensity = %.3f | ||grad|| = %.3f\n",
        LogDensityProblems.dimension(ld), val, sqrt(sum(abs2, grad)))
```
