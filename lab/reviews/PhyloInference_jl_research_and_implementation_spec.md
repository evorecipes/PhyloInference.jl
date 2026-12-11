# PhyloInference.jl
## Research review, mathematical specification and implementation roadmap for scalable Bayesian phylogenetic inference

**Audience:** coding agents, scientific software developers and statistical researchers  
**Status:** proposed design, 11 December 2026  
**Primary language:** Julia  
**Scope:** general Bayesian phylogenetics, dated trees and phylodynamics; exact-target Monte Carlo with optional variational approximations and learned proposals.

## 1. Executive brief and instructions to the implementation agent

Build a modular Julia package, `PhyloInference.jl`, in which a single declarative phylogenetic model can be compiled to multiple inference algorithms. Do not simply translate BEAST into Julia. Combine topology-aware proposals, differentiable continuous parameter blocks, adaptive population-based Monte Carlo, and expressive variational distributions on tree space. Preserve the scientific model and the posterior target when using approximations to accelerate inference. An approximation used as a proposal or delayed-acceptance screen is different from replacing the posterior with a variational approximation; expose that distinction clearly in the API and outputs.

The starting point is a practical implementation for nucleotide alignments, rooted binary time trees, strict clocks, simple relaxed clocks, and coalescent priors. The package should eventually support arbitrary substitution models, partitioned alignments, heterochronous sampling, calibration constraints, birth–death models, structured coalescent approximations, and custom likelihood terms. The initial implementation should not claim compatibility with arbitrary BEAST XML or all BEAST plugins.

Priorities:

1. Implement a correct, testable, differentiable pruning likelihood and explicitly defined tree-space probability measures.
2. Reuse existing Julia implementations where their APIs, licenses, performance and correctness permit; benchmark alternatives before duplicating functionality.
3. Provide a macro-based model declaration that compiles to typed, specialized Julia code. Separate model semantics from the inference controller. Use automatic differentiation (AD), custom differentiation rules, and analytic tree traversals where appropriate.
4. Build strong baseline MCMC, then informed topology proposals, delayed acceptance, non-reversible parallel tempering, adaptive annealed SMC, and conditional SMC/particle Gibbs.
5. Implement subsplit Bayesian networks (SBNs) and conditional clade distributions (CCDs), inspired by Zhang and Matsen. Extend them with normalized conditional distributions over node times, rates, and other parameters. Use these both for standalone variational Bayesian phylogenetics and as exact-target Monte Carlo proposals.
6. Add online inference for new samples, transport maps, Rao–Blackwellization/collapsing, and optional batched GPU execution.
7. Validate mathematical correctness before claiming speed. Report scalar and topology Monte Carlo error, calibration, wall time, hardware cost, and memory. Do not assert a speedup without measured evidence.

This is a design and literature review, not an audited implementation or an exhaustive novelty assessment. API examples below are proposed interfaces, not APIs verified to exist. Pin dependencies and verify cited papers and relevant package releases before implementing. Never silently substitute an approximation for the requested model.

## 2. Target distribution and model semantics

Let `D` be an alignment, `s` sampling times, `C` calibration constraints, `τ` a labeled rooted binary topology, `t` internal node ages (measured backwards from a fixed origin), `r` positive branch-specific rates, `θ` substitution and site-model parameters, and `η` tree-prior/clock hyperparameters. Define

$$
\pi(x\mid D,s,C) \propto L(D\mid\tau,t,r,\theta)\,p(\tau,t\mid s,\eta,C)\,p(r\mid\tau,t,\eta)\,p(\theta,\eta),\quad x=(\tau,t,r,\theta,\eta).
$$

For a branch from parent `u` to child `v`, its calendar duration is $d_v=t_u-t_v>0$ and expected substitutions per site are $b_v=\mu r_v d_v$, with global clock rate $\mu>0$. State conventions must distinguish an absolute branch rate from a dimensionless multiplier. Use a properly scaled rate matrix $Q$ (e.g. stationary expected rate one). The transition matrix for site-rate category $k$ is $P_{vk}=\exp(\rho_k b_v Q)$. If both `μ` and all `r_v` are free, constrain or regularize the scale to avoid nonidentifiability. Absolute times and rates may also be weakly identifiable in the absence of sampling-time variation or calibrations.

### 2.1 Reference measures

Specify the posterior density with respect to counting measure on canonical, unordered-child topologies and Lebesgue measure on valid internal ages and continuous parameters (or a documented alternative). Distinguish ranked histories from unranked topologies: a prior constructed on ranked trees need not induce uniform mass on unranked topologies. Distinguish labeled versus unlabeled and rooted versus unrooted trees. For reversible substitution models, the sequence likelihood alone does not identify a root, but the clock and tree prior can.

Topology changes must define mappings of internal nodes, branch rates and auxiliary variables. If the mapping is not a volume-preserving bijection, include its Jacobian or explicitly derive the corresponding forward/reverse density. A deterministic branch optimization embedded in a proposal is not automatically reversible. Do not treat representations with interchangeable child order as distinct outcomes unless the density accounts for their multiplicity.

Tip ages, monophyly and temporal calibration constraints determine support. For an unconstrained time-tree chart, let $a_v$ be the maximum descendant tip age and set

$$
t_{root}=a_{root}+\exp(z_{root}),\quad t_v=a_v+(t_{pa(v)}-a_v)\sigma(z_v).
$$

Traverse from root to descendants. For a fixed topology with no additional internal calibrations, the map is triangular and

$$
\log|J|=z_{root}+\sum_{v\ne root}\left[\log(t_{pa(v)}-a_v)+\log\sigma(z_v)+\log(1-\sigma(z_v))\right].
$$

Internal calibrations may require tighter recursively propagated bounds, alternative transforms, or constrained sampling. A transform must be bijective onto the intended support (apart from measure-zero boundaries). For topology changes that carry unconstrained coordinates between charts, calculate the target in chart coordinates with the correct Jacobian. Do not add this term twice. Simplex parameters can use a stick-breaking or additive-log-ratio chart; positive quantities use logs. Explicitly handle zero-length branches and polytomies as separate model features, not numerical exceptions silently repaired by clipping.

### 2.2 Pruning likelihood and differentiability

Compress alignment columns into distinct patterns with multiplicities $m_j$ within each partition. For pattern `j` and category `k`, initialize tip partials to indicator vectors for observed states, or ambiguity masks. The partial at an internal node `u` is

$$
F_{ujk}(a)=\prod_{v\in children(u)}\sum_b P_{vk}(a,b)F_{vjk}(b).
$$

The likelihood is

$$
\log L=\sum_j m_j\log\left[\sum_k w_k\sum_a f_a F_{root,j,k}(a)\right],
$$

where `f` is the root-state distribution. Include category-specific scaling factors when combining scaled partials. For missing data, use all-ones masks; for ambiguous observations, use the appropriate subset. Invariant-site mixtures, ascertainment corrections, and nonstationary root distributions must be handled explicitly. Use log-sum-exp or stable rescaling and test long trees and extreme rates. Cache transition matrices, partials and their dependency versions. A topology move should invalidate only affected edges and ancestral paths where possible; rejected proposals must restore a consistent cache.

For $n$ tips, $P$ patterns, $K$ categories and $S$ states, a standard dense traversal costs $O(nPKS^2)$; transition matrix calculations may add separate costs. Differentiate via a postorder forward pass and preorder adjoints. With `P=exp(bQ)`, $\partial P/\partial b=QP=PQ$. If `A_v` is the adjoint of the local transition contraction, accumulate $\partial\log L/\partial b_v$ from the inner product with $QP_v$. Reverse mode computes all branch derivatives in a constant number of tree traversals, rather than doing a traversal per branch. Derivatives with respect to `Q` require the matrix exponential Fréchet derivative, or an equivalent stable analytic method (e.g. block matrix exponential); do not differentiate eigenvectors naively near repeated eigenvalues. Chain rule gives $\partial b_v/\partial t_u=\mu r_v$, $\partial b_v/\partial t_v=-\mu r_v$, and $\partial b_v/\partial\log r_v=b_v$.

Implement independent reference likelihood and high-performance likelihood paths. Initially use Float64 CPU as reference. GPU or approximate sparse calculations must be compared against it. Numerical exactness means agreement to specified tolerance, not bitwise equality across different hardware.

### 2.3 Tree priors and collapse

For a heterochronous coalescent, with `k(t)` extant lineages and effective population size `N_e(t)` in a consistent time scale, the waiting hazard is $\binom{k(t)}{2}/N_e(t)$. The density for a specified pair coalescing involves $1/N_e(t)$; the total event-time density has the combinatorial factor. Use the density appropriate to the chosen labeled-tree measure. Sampling events update lineage counts. Integrate piecewise between sampling, coalescent and demographic change times. Cache sufficient statistics per epoch; distinguish conditioned from unconditioned sampling models.

For an epoch with `m` coalescences and exposure $A=\int\binom{k(t)}2dt$, inverse population size $\lambda$ has likelihood proportional to $\lambda^m e^{-\lambda A}$. With Gamma shape-rate prior `(a,b)`,

$$
p(T\mid a,b)\propto \frac{b^a\Gamma(a+m)}{\Gamma(a)(b+A)^{a+m}},\quad \lambda\mid T\sim\mathrm{Gamma}(a+m,b+A).
$$

This enables collapsed sampling and Rao–Blackwell estimates of inverse population size. For `N_e`, the conditional mean exists only when `a+m>1`. Conditional draws can recover joint posterior output after inference. For skyline grouping, model grouping probabilities and changing epoch boundaries; do not multiply marginal terms as if shared hyperparameters had already been integrated independently. The same principle applies to latent ancestral states (already marginalized by pruning), some migration histories and other conjugate components. Birth–death priors require explicit conditioning on survival, origin, tip sampling and removal processes; do not infer those conventions from the coalescent implementation.

## 3. Existing software and research landscape

BEAST X and BEAST 2 are distinct packages. Modern BEAST X has gradient-based inference, HMC and improved tree computations. BEAST 2 has extensive operator/package support, adaptive operator selection, Bactrian proposals, coordinated relaxed-clock operators, coupled MCMC and BICEPS. BEAGLE accelerates pruning on CPUs and GPUs. Benchmark against modern tuned baselines, not an obsolete random-walk implementation. MrBayes, RevBayes and other software may be useful for unclocked comparisons.

Julia ecosystem candidates (audit functionality, release status, licenses, compatibility, AD, and maintenance; links are discovery entry points):

| Component | Candidate | Proposed use / caution |
|---|---|---|
| Existing phylogenetics | [MCPhylo.jl](https://github.com/erathorn/MCPhylo.jl), [MCPhyloTree.jl](https://github.com/erathorn/MCPhyloTree.jl), [MolecularEvolution.jl](https://github.com/MurrellGroup/MolecularEvolution.jl), [Phylo.jl](https://github.com/EcoJulia/Phylo.jl) | Audit tree formats, likelihoods, proposals, and tests; design adapters, not mandatory dependencies. Verify repository locations. |
| Parallel tempering | [Pigeons.jl](https://github.com/Julia-Tempering/Pigeons.jl) | Reuse NRPT controllers if model/explorer contracts permit; custom topology explorer. |
| Gradient samplers | [AdvancedHMC.jl](https://github.com/TuringLang/AdvancedHMC.jl), [Turing.jl](https://github.com/TuringLang/Turing.jl) | HMC/NUTS on fixed-topology charts; optional PPL interoperability, not automatic topology support. |
| AD | [DifferentiationInterface.jl](https://github.com/JuliaDiff/DifferentiationInterface.jl), [ChainRulesCore.jl](https://github.com/JuliaDiff/ChainRulesCore.jl), [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl), [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl), Zygote.jl | Benchmark backends; mutation and custom rule support differ. Implement analytic rules and avoid assuming rules transfer across backends. |
| Transforms and distributions | Bijectors.jl, Distributions.jl, LogDensityProblems.jl | Continuous coordinates, probability distributions and log-density interfaces. |
| Variational inference | AdvancedVI.jl, Lux.jl, Optimisers.jl, Optim.jl, LogExpFunctions.jl | Training conditional tree distributions and transport maps. Implement topology-specific discrete density separately. |
| GPU | CUDA.jl, KernelAbstractions.jl, optional BEAGLE binding | Batched likelihood and gradient kernels; benchmark GPU dispatch and transfer costs. |
| Parallel and IO | Distributed, Threads, MPI.jl, AbstractMCMC.jl, MCMCChains.jl, Arrow.jl, JLD2.jl, StableRNGs.jl | Parallel controllers, checkpointing, interoperable outputs, reproducible tests. |
| External differentiable tools | [TreeFlow](https://github.com/christiaanjs/treeflow), [torchtree](https://github.com/4ment/torchtree) | Reference fixed-topology differentiable inference and time-tree transforms. |
| Other references | [BEAST X](https://github.com/beast-dev/beast-mcmc), [BEAST 2](https://github.com/CompEvol/beast2), [CoupledMCMC](https://github.com/CompEvol/CoupledMCMC), [BEAGLE](https://github.com/beagle-dev/beagle-lib), [BEAST SMC](https://github.com/beast-dev/beast-smc) | Read implementation and licensing before reuse; use independent numerical comparisons. |

Agent task: create `docs/src/ecosystem_audit.md` with pinned commits, licenses, feature matrix, reproducible minimal examples, benchmarks, gaps and reuse decisions. Prefer small interoperable interfaces over one large mandatory PPL or AD stack. Check whether package name `PhyloInference` is available in Julia General before registration.

## 4. Julia architecture: model compiler, macros and AD

### 4.1 Proposed declarative syntax

```julia
using PhyloInference

# Proposed DSL; not implemented yet
@phylomodel function epidemic_model(aln, tipages)
    μ ~ LogNormal(-7.0, 1.0)
    κ ~ LogNormal(0.0, 0.5)
    π ~ Dirichlet(fill(2.0, 4))
    Ne ~ LogNormal(5.0, 2.0)
    T ~ CoalescentTree(tipages; Ne=Ne)
    @derived Q = HKY(κ, π)
    @derived b = clock_lengths(T, StrictClock(μ))
    @observe aln ~ PhyloAlignment(T, b, Q; site_model=DiscreteGamma(0.7, 4))
end

model = compile(epidemic_model(aln, tipages); ad=:analytic)
result = sample(model, AnnealedSMC(nparticles=256,
    cess=0.8, rejuvenation=KernelMixture(...)); rng=Xoshiro(42))
```

The macro should capture stochastic declarations, observations, deterministic nodes, topology-valued variables, constraints and dependency edges. Lower to an ordinary typed IR (`ModelIR`, `RandomNode`, `DeterministicNode`, `ObservationNode`, `TransformNode`, `TreeSupport`). Topologically sort dependencies, reject cycles and unsupported syntax with actionable error messages. Generate typed callable structs or functions that evaluate `logprior`, `loglikelihood`, and `logdensity` without parsing or reflection inside the hot loop. Use macro hygiene (`esc` only where necessary, gensym locals), avoid global `eval` and world-age pitfalls. Provide a non-macro construction API with equivalent semantics. Allow custom terms with an explicit log-density and dependencies, and optionally AD rules and simulation.

The compiler should infer which terms depend on topology, continuous blocks, or observations, generate invalidation masks and parameter layouts, and provide prior/likelihood separation for tempering. Dependencies that cannot be statically inferred should conservatively invalidate more terms, not return stale values. Support `@macroexpand` and `explain(model)` to inspect lowered IR, dimensions, transforms, and inferred dependencies. Avoid type explosion from specializing on every tree shape; specialize on model structure/state type, store topology in compact arrays. Test static specialization and compilation latency independently from runtime performance.

### 4.2 Proposed package layout

```text
PhyloInference.jl/
  Project.toml
  src/PhyloInference.jl
  src/model/{ir,macro,compile,transforms,dependencies}.jl
  src/trees/{representation,io,moves,charts,calibrations}.jl
  src/likelihood/{reference,pruning,scaling,cache,adjoints,partitions}.jl
  src/models/{substitution,clock,coalescent,birthdeath,site}.jl
  src/inference/{mcmc,hmc,locallybalanced,delayed,tempering,smc,csmc,online}.jl
  src/variational/{ccd,sbn,conditional,elbo,flows,training}.jl
  src/diagnostics/{topology,ess,sbc,evidence}.jl
  ext/{PhyloInferenceCUDAExt,PhyloInferencePigeonsExt,...}.jl
  test/{unit,properties,exactness,simulation,integration}.jl
  benchmark/  docs/  examples/
```

Core interfaces (names provisional):

```julia
abstract type AbstractTreeState end
abstract type AbstractPhyloKernel end
abstract type AbstractTreeDistribution end
abstract type AbstractLikelihoodBackend end

logprior(model, state, workspace)
loglikelihood(model, state, workspace)
logdensity_and_gradient(model, chart, z, workspace)
propose(rng, kernel, model, state, workspace) # proposed state + log Hastings factor
step!(rng, kernel, target, state, workspace)
sample_tree(rng, q::AbstractTreeDistribution)
logpdf(q::AbstractTreeDistribution, tree)
commit!(workspace, proposal)
rollback!(workspace, proposal)
```

A `TemperedTarget` evaluates `logprior + β*loglikelihood`; priors and Jacobians remain untempered for likelihood annealing. Return `-Inf` for invalid states and distinguish support violations from numerical errors. `ProposalRecord` holds forward/reverse log densities or their ratio, log Jacobian if not otherwise included, changed indices, and reversible cache transaction. Document whether log densities are in physical or unconstrained coordinates.

Use an immutable or copy-on-write `TreeState` interface with mutable private workspaces. Store parent indices, children, postorder/preorder traversals, node times and stable tip IDs in compact arrays. Separate topology hash from branch lengths. A particle may share immutable alignment and model data, not mutable cache buffers. Clone state after resampling without aliasing; use explicit RNG per chain/particle. Checkpoint schema version, temperatures, weights, parameters, adaptation and RNG states; rebuild caches safely.

### 4.3 AD and HMC design

Provide a `LogDensityProblems` adapter for a fixed topology chart, with capability declaration and analytic `logdensity_and_gradient`. Expose generic AD via DifferentiationInterface and backend-specific custom rules. A ChainRules `rrule` for `pruning_loglikelihood` can return derivatives of branch lengths and substitution parameters computed by cached adjoints. The rule should handle cotangent scaling, `NoTangent` for non-differentiable topology/alignment metadata, and projections to actual parameter types. Enzyme-specific rules may be needed for mutable kernels. Keep a pure reference implementation for ForwardDiff and finite differences. Differentiate continuous coordinates conditional on topology, not integer tree indices. For topology distribution training, use discrete gradient estimators or marginalization rather than pretending topology is differentiable.

HMC targets $H(z,p)=-\log\pi_z(z)+p^TM^{-1}p/2$, with $p\sim N(0,M)$. Include all transform Jacobians, likelihood temperature and priors. Use leapfrog reversibility and volume preservation; Metropolis correction removes integration error. Offer NUTS through AdvancedHMC where compatible; adapt step size and mass during warm-up, then freeze. Compare diagonal, sparse, low-rank-plus-diagonal or block mass matrices. Joint node-age/rate/demographic blocks may alleviate ridge geometry. Noncentered lognormal relaxed clocks: $\log r_v=\sigma z_v-\sigma^2/2$, $z_v\sim N(0,1)$, if mean-one multipliers are intended. For autocorrelated clocks, derive innovations on tree edges and mappings across topology moves. Riemannian HMC and split dynamics are later experiments, not MVP dependencies. A position-dependent mass requires the correct log determinant and integrator; swapping a metric into ordinary leapfrog is invalid.

## 5. Strong baseline MCMC and informed topology operators

### 5.1 Baseline

Use mixtures of scale/slide operators, Bactrian proposals, NNI, SPR, wide/narrow exchange, subtree slide, and coordinated node-age/rate proposals as appropriate for dated trees. Each proposal has a documented support, reverse move and Hastings factor. For a mixture, either choose a kernel with state-independent probability and apply its invariant transition, or account for state-dependent kernel selection in the proposal ratio. Tune only during warm-up initially. Global adaptation requires conditions such as diminishing adaptation and containment; freeze trained proposals for production. Include exact enumeration tests for small topologies (unrooted binary count `(2n-5)!!`, rooted binary `(2n-3)!!`).

Coordinate clock moves that preserve some `b_v` when ages change. Example: for fixed topology with old/new durations `d_v,d'_v`, let `r'_v=r_v d_v/d'_v`. The mapping and any Jacobian depend on the full proposal and reference measure; in log-rate coordinates the rate shift has unit determinant if the time proposal is independent of the old log rates. A move preserving sequence likelihood still changes clock/tree priors. Do not confuse cancellation of likelihood with unconditional acceptance.

### 5.2 Locally balanced proposals

For neighborhood `N(x)` and base kernel `K`, choose candidate `y` with

$$
q(y\mid x)=K(x,y)g(\widetilde\pi(y)/\widetilde\pi(x))/Z(x),\quad
Z(x)=\sum_{z\in N(x)} K(x,z)g(\widetilde\pi(z)/\widetilde\pi(x)).
$$

Balancing functions satisfy `g(t)=t g(1/t)`; examples `sqrt(t)` and `t/(1+t)`. Use log weights. Metropolis acceptance uses the exact target and actual reverse/forward probabilities. If base kernel is symmetric and surrogate equals target, the ratio reduces to `Z(x)/Z(y)`, but do not assume this generally. On continuous-discrete hybrid proposals, score candidate rearrangements conditional on deterministic or sampled age/rate changes with explicitly evaluable joint densities. Use a symmetric graph or compute the full reverse support. Candidate subsampling is not free: implement multiple-try MH or an auxiliary-variable construction with reverse candidate sets, rather than ignoring selection normalizers.

Candidates: parsimony scores, short alignment subsets, local cached likelihoods, approximate branch optimization, learned score differences. Start with exact enumeration of local NNI choices and then weighted SPR candidates. Check that reverse moves remain possible. Compare wall time including scoring every candidate, not just chosen proposals. Keep uninformed moves to ensure robust exploration. Test score invariance under child ordering and tip renumbering.

### 5.3 Delayed acceptance (DA)

With positive surrogate `\tildeπ` wherever the target has support, propose `y~q(.|x)`. Screen with

$$
\alpha_1=1\wedge \frac{\tilde\pi(y)q(x|y)}{\tilde\pi(x)q(y|x)},\qquad
\alpha_2=1\wedge\frac{\pi(y)\tilde\pi(x)}{\pi(x)\tilde\pi(y)}.
$$

Use two independent uniforms. The product acceptance satisfies detailed balance. Surrogate need not be unbiased, but a stochastic surrogate must be handled with a valid auxiliary-state construction. Do not use a different random alignment subset independently for the reverse ratio and assume validity. A deterministic subset, fixed during production, is an easy first implementation. At temperature β, approximate `logprior+β loglikelihood`, not just an untempered posterior. Cheap priors and validity checks can precede pruning. Multi-stage factorized acceptance is possible using product ratios whose product equals the true MH ratio. DA may reduce acceptance and hence worsen mixing even if likelihood costs decrease.

If full evaluation costs `C`, surrogate costs `c`, and first-stage pass probability is `p`, idealized cost per proposal is `c+pC`. At `c/C=0.03,p=0.15`, likelihood cost falls to 18% (~5.56×), not necessarily 5.56× ESS/s. Record stage pass rates, conditional full acceptance, cost, false screening proxy and topology ESS. Optimize against ESS/s. MAPLE-inspired sparse likelihoods for near-identical sequences and learned random-forest/neural likelihood-delta predictors are candidates; only the exact stage determines the target. Deterministically approximate likelihood is not an unbiased likelihood estimator for pseudo-marginal MH. For a pseudo-marginal method, a nonnegative unbiased estimator of the likelihood itself (not log likelihood) and retention of its randomness on rejection are required.

Multiple-try Metropolis: draw `k` forward candidates from `q(.|x)`, use weights `w(y,x)=π(y)q(x|y)λ(x,y)` for a positive symmetric `λ`; select proportionally. Draw `k-1` reverse candidates from `q(.|y)` and include `x`; accept with the ratio of sums of forward and reverse weights, clipped at one. Evaluate in parallel. Test `k=1` reduces to MH. A naive best-of-k proposal is biased.

## 6. Population Monte Carlo

### 6.1 Non-reversible parallel tempering (NRPT)

Set $\pi_\beta(x)\propto p(x)L(x)^\beta$, `0=β_0<...<β_K=1`. Adjacent replicas `i,j` exchange states with log acceptance ratio

$$
(\beta_j-\beta_i)(\ell(x_i)-\ell(x_j)),\quad \ell=\log L.
$$

Use alternating even/odd disjoint swap schedules (deterministic even–odd communication) after within-temperature updates. The product target is invariant; the replica index motion can be non-reversible/persistent. Track round-trip rates, adjacent swap rates, energy overlap and topology mode transitions, not just cold-chain scalar ESS. Adapt ladder using a communication barrier or acceptance targets during pilot rounds, then freeze for production or use documented valid adaptation. Pigeons.jl is a natural integration candidate. Compare to reversible coupled MCMC and independent chains using equal total compute and wall-time budgets. Tempering a posterior with hard support does not repair disconnected support; ensure each kernel can reach relevant modes. Chains at β=0 must have proper priors.

### 6.2 Adaptive annealed SMC

Initialize `N` independent prior samples (or from a known proposal with appropriate initial importance weights). Intermediate unnormalized density $\gamma_\beta(x)=p(x)L(x)^\beta$. At temperature increment `δ`,

$$
\log u_i=\delta\ell_i,\quad W'_i=\frac{W_i\exp(\delta\ell_i)}{\sum_j W_j\exp(\delta\ell_j)}.
$$

Conditional ESS: $\mathrm{CESS}=N(\sum_iW_i u_i)^2/(\sum_iW_i u_i^2)$. Choose largest `δ` up to `1-β` satisfying `CESS≥ρN` via stable bisection. Ordinary weight ESS is $1/\sum_i(W'_i)^2$. Resample when this drops below a separate threshold; use systematic, stratified or residual resampling and validate offspring expectations. Track ancestry, number of unique topologies and pairwise clade diversity: equal weights after resampling do not imply independent posterior draws. Rejuvenate with MCMC kernels targeting `π_β`; use mixtures of topology and continuous moves. Adapt rejuvenation budget to mixing and cost, ideally from independent pilot data or with a documented adaptive SMC scheme. A minimal controller:

```text
particles ← prior draws; normalized logweights ← -log(N); β ← 0
logZ ← 0
while β < 1:
    choose δ by CESS and remaining temperature
    increments ← δ * current loglikelihoods
    logZ ← logZ + logsumexp(logweights + increments)
    logweights ← normalized(logweights + increments)
    β ← β + δ
    if weight_ESS < threshold: resample, copy states, reset weights
    rejuvenate particles under target(β) in parallel
    refresh likelihoods; record diversity, times, costs, ancestry
return weighted particles, logZ, diagnostics
```

Use exact `δ=1-β` at the end and handle likelihood `-Inf` safely, including `δ=0`. Define behavior if all particles receive zero weight. For fixed schedules and proper unbiased resampling, standard SMC yields an unbiased estimator of the normalizing constant under standard conditions; its logarithm is not unbiased. Adaptive schedule selection from the same particle cloud generally needs separate theoretical treatment; do not promise finite-N unbiased evidence automatically. Offer a pilot schedule frozen across independent evidence runs. Evidence estimates depend on proper normalized priors and likelihood constants. Calibrate errors by repeated independent SMC runs.

### 6.3 CSMC and particle Gibbs

Combinatorial SMC builds a forest of singleton taxa and merges two components at each step (with heterochronous tip introduction or other chronology-aware constraints). Define partial states `s_k`, artificial intermediate targets `γ_k`, forward kernels `M_k`, and backward kernels `L_{k-1}`. General incremental weight:

$$
G_k(s_{k-1},s_k)=\frac{\gamma_k(s_k)L_{k-1}(s_k,s_{k-1})}{\gamma_{k-1}(s_{k-1})M_k(s_{k-1},s_k)}.
$$

Use measures appropriate to forest ages and discrete merges. Multiple merge histories can generate the same final tree; the backward kernel must allocate total mass correctly. Otherwise ranked histories induce unintended multiplicities. Choose merge probabilities using local pruning likelihood, parsimony, coalescent hazards or learned distributions. Intermediate targets may be heuristic if corrected and the terminal marginal is correct; account for tree-prior global terms. Nested CSMC approximates locally optimal merges with auxiliary particles and appropriate weights. Variational CSMC trains proposal parameters to improve evidence bounds and efficiency. Hyperbolic embeddings can parameterize merge proposals but must not replace normalizable densities.

Conditional SMC retains one reference trajectory of a previous complete tree, runs other particles around it and samples a terminal trajectory. Embedded in particle Gibbs this is a Markov kernel on the appropriate extended target, not a generic independent draw from a conditional distribution. Alternate conditional SMC tree updates with continuous HMC/MH. Implement ancestor sampling only with the correct conditional probabilities for the chosen extended state; naive reassignment can break invariance. Monitor early-merge degeneracy; consider blocked conditional SMC for subtrees, backward simulation, bridge proposals and increased particle count. Start on small unclocked models where enumeration is possible before dated and phylodynamic models.

### 6.4 Online SMC

When `m` new taxa arrive, extend particle state `x_n` to `x_{n+m}` with insertion kernel `q(x_{n+m}|x_n)` and backward kernel `B(x_n|x_{n+m})`. Incremental weight is

$$
\frac{\gamma_{n+m}(x_{n+m})B(x_n|x_{n+m})}{\gamma_n(x_n)q(x_{n+m}|x_n)}.
$$

If the old state is deterministically recovered by deleting new tips and contracting edges, `B` is a point mass; include any continuous transformation Jacobian in the correct measure. Use informed attachment-edge and attachment-time proposals and new rate draws. Be alert that the tree prior and alignment may change across data releases: include full density ratios rather than only the new-tip likelihood unless projectivity and factorization justify it. Bridge difficult insertions by tempering the incremental weight; consider batches, local and global topology rejuvenation, and transport of continuous parameters. New tips can alter old clades. Compare against full reruns; never freeze old topology as an implicit approximation unless explicitly requested.

## 7. Variational Bayesian phylogenetics: SBNs, CCDs and flows

This is a central research contribution, inspired by Zhang and Matsen rather than a generic mean-field VI add-on. Tree distributions must be sampleable, normalized, and evaluable at arbitrary supported trees. A tractable `logpdf` enables MH, importance weighting and SMC; a black-box tree generator alone cannot be substituted for it.

### 7.1 Subsplit Bayesian networks (SBN)

Represent a clade as a taxon bitset and a subsplit as a canonical unordered partition `(A,B)` of that clade. Use a stable ordering of bitsets. For a rooted binary tree, factor topology probability into a root subsplit and conditional child subsplits:

$$
q_\phi(\tau)=q_\phi(s_{root})\prod_{v\ne root,\;v\ internal} q_\phi(s_v\mid s_{pa(v)},C_v).
$$

Here `C_v` identifies which parent child clade is being split. Each conditional normalizes over valid splits of that clade; singleton children terminate deterministically. This is one practical rooted SBN factorization; unrooted SBNs require careful rooting conventions and summation over root placements when appropriate. Use dictionaries of observed subsplits and parent-child contexts from pilot trees. A simpler CCD factorization uses `q(s_v|C_v)` and may share more statistics but express less context. Train from weighted posterior samples via weighted counts with Dirichlet smoothing, or maximize an ELBO by learning logits. Implement canonical bitset hashes, stable log-softmax and alias tables for repeated sampling. Differentiate conditional probabilities with respect to logits analytically. Enumerate all rooted trees for small n and check `sum(exp(logpdf))≈1` and empirical frequencies match densities.

A finite observed support may exclude true posterior modes. Build a defensive mixture

$$
q(\tau)= (1-\epsilon)q_{SBN}(\tau)+\epsilon q_{base}(\tau),\quad 0<\epsilon<1,
$$

with `q_base` a known full-support tree distribution (e.g. a recursively split clade procedure with exactly evaluable probability). Respect monophyly/calibration constraints or allow invalid proposals to be rejected with known proposal density. Do not apply undocumented rejection sampling that changes the density normalization. A mixture draw can be scored by log-sum-exp; if selecting a component and using its own independent-MH kernel, document the distinct mixture-of-kernels construction. Full-support global proposals complement local moves. Support expansion and smoothing should be explicit, not a softmax over impossible splits.

### 7.2 Conditional continuous distributions

Use $q_\phi(\tau,z)=q_\phi(\tau)q_\phi(z\mid\tau)$, where `z` is the unconstrained coordinate chart from section 2. For an initial version, conditional diagonal or low-rank Gaussian with parameters indexed by clade/subsplit features and tree context. Extend to autoregressive models or conditional normalizing flows. With $z=f_\phi(\epsilon;\tau)$ and $\epsilon\sim q_0$,

$$
\log q_\phi(z\mid\tau)=\log q_0(\epsilon)-\log|\det D_\epsilon f_\phi(\epsilon;\tau)|.
$$

Choose affine coupling first, then rational-quadratic spline flows if justified. Ensure invertibility, stable inverse and log-Jacobian tests. Use tree message passing (postorder/preorder embeddings) and clade/site features for parameter sharing across topologies. Represent branch/node variables in canonical traversal order, not arbitrary node labels. For tree-size transfer, use shared conditional models over nodes rather than a monolithic fixed-length output. Time-tree charts enforce age ordering. Clock and demographic blocks may require global pooled features and correlated transforms. The density in physical coordinates is `q_z / |J_chart|`; the target density in z is `π_x |J_chart|`. Use one consistent convention. For a joint learned independence proposal across trees, include both topology and conditional continuous terms and any nuisance parameter proposal densities.

### 7.3 ELBO and training

For target `γ(τ,z)=p(D,τ,z)` in chart coordinates,

$$
\mathcal L(\phi)=E_{q_\phi}[\log\gamma(\tau,z)-\log q_\phi(\tau,z)].
$$

The continuous part admits pathwise derivatives through reparameterization. The discrete topology part requires score-function estimators, exact summation for tiny cases, or a valid alternative. For separate topology and continuous parameter blocks, a score-function gradient for topology logits is

$$
E_q[(\log\gamma-\log q-b)\nabla_{\phi_T}\log q_{\phi_T}(\tau)],
$$

with suitable baseline `b` independent of the sampled topology conditional on relevant context; account for shared parameter paths if parameters are not separate. Use leave-one-out baselines, control variates, VIMCO for a multisample objective, and compare variance to exact gradients on tiny trees. A straight-through Gumbel estimator is biased for the discrete ELBO unless explicitly treated as a heuristic. Use stable log weights. Avoid mode-seeking collapse by monitoring topology support, importance ESS, and comparing exclusive KL/ELBO optimization to inclusive KL fitted to weighted posterior samples. For importance-weighted bounds use `logmeanexp(logγ-logq)`; select objectives explicitly and test gradient estimators. A trained VI posterior is approximate; report as such.

### 7.4 Exact-target use of variational proposals

Independence MH draws `y~qφ` and accepts

$$
\alpha=1\wedge\frac{\gamma(y)q_\phi(x)}{\gamma(x)q_\phi(y)}.
$$

Train from pilot MCMC or SMC, then freeze for production. Alternatively use known adaptive algorithms with justified conditions. A learned proposal may lack support or have low acceptance in high dimensions; mix with local exact kernels, use defensive mixtures, and monitor proposal importance-weight dispersion and acceptance. For SMC, fit a transport map `T_β` between successive temperatures. For invertible continuous map conditional on topology,

$$
G(x)=\frac{\gamma_{\beta'}(T(x))|\det DT(x)|}{\gamma_\beta(x)}.
$$

If topology changes, use a stochastic transport kernel with computable forward/backward probabilities or an augmented-space bijection; do not apply continuous Jacobian formulas to discrete splits. Train maps with separate pilot clouds or documented adaptive SMC theory. Compare plain SMC, SBN-only proposals, conditional Gaussian proposals, and flows. Assess whether training costs amortize for repeated analyses or online data, not just final sampling throughput.

## 8. Other advanced methods and hardware

**Probabilistic path HMC:** BHV tree space consists of orthants joined along zero-edge boundaries. A topology-changing HMC method must handle boundary hitting, random choices of adjacent orthants, continuous momenta and reverse path probabilities. Start from Dinh et al.'s probabilistic path HMC. Dated trees add nontrivial age constraints and calibration boundaries; treat as a research track, not a drop-in NUTS feature. Test flux/detailed balance on toy spaces.

**Piecewise deterministic Markov processes:** Zig-Zag, Bouncy Particle and Boomerang samplers can exploit factorized energies `U(z)=sum U_j(z)`. Zig-Zag event rate `λ_ij=max(0,v_i ∂_i U_j)` permits factorwise bounds and subsampling only with correct thinning or event simulation. Tree likelihood changes globally with many coordinates. Derive valid bounds, include refreshment/ergodicity, and measure event rates and rejected thinning draws. Prefer continuous fixed-topology blocks initially; do not assume approximate rates preserve the target.

**GPU and parallelism:** BEAGLE accelerates states/sites/categories within a tree. SMC, NRPT and multiple-try MH expose parallelism across trees. On multi-GPU hardware, benchmark one tree per GPU, several particles per GPU, and batched alternative topology scores. Use compact structure-of-arrays layout, group similar tree sizes/pattern counts, avoid host-device copies inside each proposal, and manage scaling precision. Memory roughly scales as `Nparticles × n × P × K × S × sizeof(T)` before additional buffers; use particle batching, copy-on-write state, or recomputation as needed. Independent particle work can execute asynchronously but global resampling/temperature decisions require consistent weights. Avoid oversubscribing BLAS/Julia threads. Report both GPU-hours and elapsed time. Build reference and optimized benchmarks before committing to custom GPU kernels. If using a BEAGLE FFI, check ownership, thread safety, precision, supported gradients and rejection cache behavior.

**Sparse likelihood:** MAPLE's sparse representation is promising for closely related genomes. Initially use as DA surrogate; a sparse exact backend is only exact if omitted contributions are mathematically accounted for. Test divergence-dependent performance; sparse strategies may be unsuitable for deep trees. Pattern compression is exact only if patterns have identical model/covariate treatment.

## 9. API, reproducibility and interoperability

Support Newick and NEXUS (including rootedness metadata, branch units, and tip IDs), FASTA/PHYLIP alignments, CSV/Arrow parameter summaries, weighted posterior trees, and optional BEAST XML subset import with explicit unsupported-feature errors. Validate duplicate labels, missing tips, ambiguous dates and invalid calibrations. Document date units and coordinate conventions. Offer `simulate(model; rng)`, `logdensity`, `fit_variational`, `sample`, `update_posterior`, `diagnose`, `posterior_predictive`. Return model metadata, sampler settings, warm-up status, approximation flags, normalized weights, log evidence convention, topology sample/weight records, and runtime counters. Do not pass weighted SMC output to unweighted MCMC diagnostics silently. Provide a standard abstract sampler interface and a thin compatibility adapter for other Julia inference ecosystems.

Example intended user workflow:

```julia
q = fit_variational(model, SubsplitVI(conditional=TreeGaussian(),
        defensive=0.05); pilot=pilot, rng=rng)
local_kernel = KernelMixture(InformedNNI(), TimeRateMove(), ContinuousHMC())
kernel = KernelMixture(local_kernel, IndependenceTreeProposal(q))
posterior = sample(model, AnnealedSMC(nparticles=512,
        cess=0.85, resample_ess=0.5, rejuvenation=kernel); rng=rng)
report = diagnose(posterior; topology=true, evidence=true)
```

Expose `DelayedAcceptance(kernel, surrogate)` only when the proposal-density interface supports it. It is not a generic wrapper for arbitrary invariant transitions such as an already-corrected NUTS step. Use a surrogate Hamiltonian proposal with a correctly derived final acceptance if developing surrogate HMC.

## 10. Verification and benchmarking (mandatory)

### 10.1 Unit and property tests

- Tree representation: canonicalization under child swaps, round-trip Newick, parent/child consistency, traversal ordering, all tip labels exactly once, no cycles, age constraints, branch mapping and rollback.
- Likelihood: compare JC69 two-tip analytical values, three/four-tip brute-force ancestral state sums, and independently implemented reference pruning; test ambiguities, gaps, site mixtures, ascertainment, long branches, partitioned patterns and near-zero branches. For stationary reversible models, rerooting an unclocked tree with fixed branch lengths preserves likelihood.
- Gradients: finite-difference central directional tests, ForwardDiff on small pure models, analytic vs backend gradient, chain-rule Jacobians, extreme logits and repeated eigenvalues. Test random directions and parameters in multiple dimensions. Use step-size sweeps and mixed absolute/relative tolerances; do not require relative accuracy for gradients near zero.
- Transform maps: round-trip `forward/inverse`, log-Jacobian compared to numeric Jacobians, calibration support, positive clock rates. HMC leapfrog reversibility, energy scaling, no silent clamping.
- Proposals: enumerate discrete transition matrices for small fixed-time trees; check row sums and `πP=π`; for reversible kernels check pairwise detailed balance. For hybrid moves compare forward/reverse path mappings and Jacobians. Test DA stage products, multiple-try `k=1`, invalid states, cache restoration, and surrogate positive support.
- Coalescent: compare event densities with analytic examples and external software under matching measure; compare collapsed Gamma integral against numerical quadrature; verify conditional simulation and normalization on tiny models.
- Population algorithms: compare Gaussian or discrete toy normalizing constants, CESS limits, resampling offspring expectations, independent RNG streams, no shared mutable state, reproducible checkpoints, and particle ancestry. Compare SMC evidence estimates on a frozen schedule across independent repetitions. Validate CSMC history multiplicities and conditional reference-path handling.
- VI: exact topology normalization and sampling frequencies for tiny trees, score gradients vs finite differences/exact summation, flow inversion and Jacobians, defensive support, independence MH stationary target, transport weight correctness, and invariance to node index renumbering.
- Online: prune inserted taxa to recover old state when intended; test exact small-tree incremental density ratios; compare posterior clade probabilities against full reruns.

### 10.2 Simulation-based calibration and real benchmarks

Simulate under the exact model/prior, then fit with each inference algorithm. For continuous parameters, assess randomized rank histograms and coverage; for trees, use clade indicator calibration and posterior predictive statistics, and compare expected posterior probabilities over repeated simulations. For SMC use independent runs or methods accounting for weights/dependence; do not assume nominal particle count equals ESS. Compare marginal likelihoods with enumeration/quadrature or high-accuracy reference runs. SBC diagnoses implementation and approximate inference under the model, not real-world model adequacy. Include model-misspecification experiments separately.

| Dataset | Purpose |
|---|---|
| 4–8 tips, enumerated topology and simple models | Posterior probabilities, transition exactness |
| Synthetic heterochronous coalescent/epidemic data | Clock/demography and calibration |
| Standard difficult multimodal phylogenetic alignments | Global mode movement and topology ESS |
| Public HIV and influenza alignments | Clock/rate and time-tree difficulty |
| Public closely related SARS-CoV-2 alignment subsets | Sparse likelihood, online insertion, GPU scaling |
| Simulated deep phylogenies and multilocus partitions | Generalization across divergence and sites |
| Incrementally arriving synthetic and public sequences | Sequential updating vs full rerun |

Use public, appropriately licensed data or reproducible simulations; record download provenance, checksums and preprocessing. Suggested scale grid: `n=16,64,256,1024`, plus larger cases where feasible; patterns `100,1000,10000`, clocks strict and relaxed; vary posterior multimodality. Exact small benchmarks precede large experiments. Compare tuned BEAST X/BEAST 2 and package baselines under matching priors, units and likelihood conventions. Include independent chain runs, random seeds, hardware, Julia version, BLAS settings, package commit hashes, wall time including compile/warmup/training, and peak memory. Separate first-call latency from steady-state throughput, and report amortized training cost for repeated inference.

Metrics: bulk/tail scalar ESS per second, topology ESS using validated tree-distance or clade summaries, Monte Carlo SE for clade probabilities, RF-distance trace and mode transition rates, independent-run agreement, credible interval coverage, evidence error/variance, total CPU/GPU hours, number of exact likelihood and gradient evaluations, cost per accepted move, DA filtering, tempering round trips, SMC genealogical diversity and VI importance ESS. For SMC, use replicated estimator variance or appropriate SMC variance estimates in addition to weight ESS. Report failure cases and confidence intervals across replicates. A method delivering more iterations but worse topology estimates is not a success. Pre-register benchmark budgets and compare wall-clock and compute-equivalent settings. No universal 10× or 100× gain is promised; these are hypotheses.

## 11. Staged implementation plan and acceptance gates

| Stage | Deliverables | Acceptance gate |
|---|---|---|
| 0 | Ecosystem audit; design ADRs; package scaffold; CI; tiny datasets | Confirm licenses/name, document measures and pin versions |
| 1 | Tree structures, JC69/HKY/GTR reference pruning, strict clock, coalescent, transforms | Analytic likelihood and prior tests; no cache yet |
| 2 | Macro/model IR, dependency graph, specialized log density, gradient interface | Macro/non-macro equivalence, prior simulation, numerical derivatives |
| 3 | Baseline topology/continuous MCMC and HMC; cache transactions | Enumeration, SBC, cache parity and baseline ESS/s |
| 4 | Locally balanced NNI/SPR, DA, multiple-try MH, NRPT | Invariance tests; compare performance under matched budgets |
| 5 | Annealed SMC, evidence and weighted outputs | Known targets/evidence, particle isolation, reproducible diagnostics |
| 6 | CCD/SBN, conditional Gaussian VI, independence MH | Density normalization, gradient tests, exact correction and mode coverage |
| 7 | Conditional flows, variational/transport SMC, CSMC/particle Gibbs | Stable inverse/Jacobian; corrected weights; small-tree exactness |
| 8 | Online SMC, collapsed priors, optional GPU and BEAGLE backends | Match offline/reference posterior, characterize scaling and cost |
| 9 | Advanced models, path HMC/PDMP experiments, release and documentation | Model-specific validation and reproducible benchmark publication |

Each stage should land as small reviewable PRs with docstrings, tests and an architectural decision record. Maintain a changelog and a machine-readable benchmark manifest. Use CI for fast reference tests, nightly or manually triggered expensive statistical tests, and GPU-specific optional CI where possible. Avoid broad untested generated code. Require a written derivation of every novel transition kernel and a small independent reference implementation before optimizing it. Symbolic checks (e.g. SymPy) and optional Lean formalization can establish algebraic identities or finite-state invariance; they do not establish numerical correctness of GPU kernels or empirical mixing. Prioritize formalizing proposal normalization, detailed balance, coordinate Jacobians, and collapsed coalescent algebra if formal verification is undertaken.

Recommended first publishable experiment: combine topology-aware locally balanced moves and a fixed SBN/CCD global proposal with exact MH corrections, then compare their contribution inside annealed SMC versus ordinary MCMC. Ablate local proposals, delayed acceptance, learned proposals, continuous HMC, and population controllers independently. A second experiment could address online phylodynamics with learned placement proposals and adaptive rejuvenation. Start with a clean baseline rather than building every research feature simultaneously.

## 12. Literature and starting resources

The links below combine the previous review with established foundational work. Treat recent preprints as provisional, and verify exact metadata/DOIs with publisher or Crossref before citing in a manuscript. The following is a starting bibliography, not a claim that every proposed combination is novel.

### Phylogenetics, BEAST and likelihoods

- Felsenstein (1981), Evolutionary trees from DNA sequences: a maximum likelihood approach. *Journal of Molecular Evolution*. https://doi.org/10.1007/BF01734359
- Bouckaert et al. (2019), BEAST 2.5: an advanced software platform for Bayesian evolutionary analysis. *PLoS Computational Biology*. https://doi.org/10.1371/journal.pcbi.1006650
- BEAST X (2025), modern Bayesian phylogenetic inference. https://doi.org/10.1038/s41592-025-02751-x
- Ayres et al. (2012), BEAGLE: an application programming interface and high-performance computing library for statistical phylogenetics. https://doi.org/10.1093/sysbio/syr100
- Scalable Bayesian phylogenetics review: https://pmc.ncbi.nlm.nih.gov/articles/PMC9393558/
- Ji et al., scalable gradient-based inference of phylogenetic time trees: https://academic.oup.com/sysbio/article/72/5/1136/7225327
- Bouckaert et al. (2025), efficient phylodynamic tree proposals, preprint: https://doi.org/10.1101/2025.06.18.660471
- De Maio et al. (2023), pandemic-scale phylogenetic inference (MAPLE): https://doi.org/10.1038/s41588-023-01368-0
- Fourment et al., tree topology ESS and Monte Carlo error literature: search specifically for Magee et al. (2024), *How trustworthy is your tree? Bayesian phylogenetic effective sample size through the lens of Monte Carlo error*. Verify final bibliographic metadata.
- BICEPS, ORC, CoupledMCMC, Bactrian and adaptive operator selection: consult official BEAST 2 package documentation and associated papers; record exact versions in the ecosystem audit.

### Informed Monte Carlo, tempering and continuous inference

- Zanella (2020), Informed proposals for local MCMC in discrete spaces. *JASA*. https://doi.org/10.1080/01621459.2019.1585255
- Christen and Fox (2005), Markov chain Monte Carlo using an approximation. *Journal of Computational and Graphical Statistics*. https://doi.org/10.1198/106186005X76983
- Liu, Liang and Wong (2000), The multiple-try method and local optimization in Metropolis sampling. *JASA*. https://doi.org/10.1080/01621459.2000.10473908
- Syed et al. (2022), Non-reversible parallel tempering: a scalable highly parallel MCMC scheme. https://academic.oup.com/jrsssb/article/84/2/321/7056147
- Hoffman and Gelman (2014), The No-U-Turn Sampler. *JMLR*. https://jmlr.org/papers/v15/hoffman14a.html
- Dinh et al. (2017), Probabilistic path Hamiltonian Monte Carlo. https://proceedings.mlr.press/v70/dinh17a.html
- Girolami and Calderhead (2011), Riemann manifold Langevin and Hamiltonian Monte Carlo methods. https://doi.org/10.1111/j.1467-9868.2010.00765.x
- Andrieu and Roberts (2009), The pseudo-marginal approach for efficient Monte Carlo computations. https://doi.org/10.1214/07-AOS574
- Delayed-acceptance phylogenetic SMC with random forest surrogates (2026 preprint): https://arxiv.org/abs/2605.09506

### SMC, particle MCMC and online inference

- Del Moral, Doucet and Jasra (2006), Sequential Monte Carlo samplers. https://doi.org/10.1111/j.1467-9868.2006.00553.x
- Andrieu, Doucet and Holenstein (2010), Particle Markov chain Monte Carlo methods. https://doi.org/10.1111/j.1467-9868.2009.00736.x
- Lindsten, Jordan and Schön (2014), Particle Gibbs with ancestor sampling. https://jmlr.org/papers/v15/lindsten14a.html
- Wang et al. (2020), annealed SMC for phylogenetic inference. https://academic.oup.com/sysbio/article/69/1/155/5484767
- Bouchard-Côté et al. (2012), particle filtering for phylogenetic trees; Wang et al. (2015), combinatorial SMC for Bayesian phylogenetics; subsequent particle Gibbs and nested/variational CSMC work. Search exact titles and versions before coding.
- Online BEAST SMC implementation: https://github.com/beast-dev/beast-smc

### Variational phylogenetics and learned proposals

- Zhang and Matsen (2018), Generalizing tree probability estimation via Bayesian networks. https://arxiv.org/abs/1805.07834
- Zhang and Matsen (2019), Variational Bayesian phylogenetic inference. https://arxiv.org/abs/1811.02715
- Zhang and Matsen (2024), variational Bayesian phylogenetic inference, *JMLR*. https://www.jmlr.org/beta/papers/v25/22-0348.html
- Rezende and Mohamed (2015), Variational inference with normalizing flows. https://proceedings.mlr.press/v37/rezende15.html
- Mnih and Rezende (2016), Variational inference for Monte Carlo objectives (VIMCO). https://proceedings.mlr.press/v48/mnihb16.html
- Burda, Grosse and Salakhutdinov (2016), Importance weighted autoencoders. https://arxiv.org/abs/1509.00519
- TreeFlow, differentiable phylogenetic modelling: https://doi.org/10.1093/sysbio/syag072 (verify final publication details).
- torchtree: https://github.com/4ment/torchtree
- Search recent literature on variational combinatorial SMC, hyperbolic variational CSMC, conditional clade distributions, subsplit support estimation and normalizing flows on phylogenetic trees. Distinguish established results from ideas proposed here.

## 13. Definition of success

PhyloInference.jl should make it possible to write a scientific model once and compare several validated inference algorithms with minimal changes to the declaration. Its differentiable likelihood and conditional tree distributions should support research into learned proposals that improve statistical efficiency without requiring a learned substitute for the scientific posterior. Its strongest initial claim should be correctness, modularity, and measured performance on clearly defined benchmark regimes. More ambitious claims about scalability, novelty or orders-of-magnitude improvements must follow reproducible experiments.
