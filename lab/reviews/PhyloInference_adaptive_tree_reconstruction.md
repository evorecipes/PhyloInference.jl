# Faster phylogenetic tree reconstruction from sequence data
## Research review and implementation specification for PhyloInference.jl

**Date:** 11 December 2026  
**Audience:** Scientific software engineers, computational phylogeneticists and coding agents  
**Status:** Research proposal and engineering specification; no new algorithm has yet been implemented or benchmarked in this report.

## Executive summary

Modern phylogenetic inference is increasingly limited not just by the cost of evaluating a likelihood, but by the number of distances, topological candidates and likelihood evaluations that must be considered. An unrooted binary tree has only $2n-3$ edges for $n$ leaves, whereas a dense distance matrix contains $n(n-1)/2$ unique entries and the number of labelled binary topologies is $(2n-5)!!$. This discrepancy motivates reconstruction strategies that discover structure without computing or searching unnecessary objects.

This report proposes an **adaptive multiresolution phylogenetic inference framework** for `PhyloInference.jl`, complementing rather than replacing the package's planned Bayesian inference machinery. The primary hypothesis is that runtime can depend on the intrinsic statistical difficulty of resolving a tree, rather than on the number of taxa alone. Begin with inexpensive approximations, query additional evidence only where required, retain alternative resolutions in a compressed representation, and use a conventional likelihood engine to check and refine the result.

The research programme has seven interconnected components:

1. Sparse, adaptive distance and quartet queries rather than a dense matrix.
2. Spectral and algebraic reconstruction for discovering candidate splits directly from sequence information.
3. An acquisition policy that directs computation towards uncertain local resolutions.
4. Multiresolution decomposition, with overlapping anchors and the ability to reopen earlier decisions.
5. Shared-subtree likelihood evaluation and subsplit DAGs for retaining alternatives.
6. Multi-fidelity likelihood screening, dense/sparse likelihood kernels and automatic differentiation.
7. Optional amortised neural proposals, plus variational Bayesian, MCMC and SMC integration.

A **10–100-fold end-to-end acceleration relative to high-quality conventional maximum likelihood on selected suitable regimes** is an aspirational research target, not an empirical prediction. The first engineering target should be much more modest: demonstrate an accuracy-matched speed advantage over the strongest relevant baseline on prespecified datasets, including DIPPER and sparse neighbour joining. A speed advantage over an unoptimised implementation alone is insufficient.

The initial release should focus on aligned DNA, one unrooted tree, reversible nucleotide substitution models, and a robust exact reference likelihood. Clock trees, species trees, amino acids and codons are later extensions. No claim of universal near-linear runtime or exact global optimisation is made.

---

## 1. Scope and inference objectives

Let $X$ be an alignment of $n$ sequences over $L$ sites, $T$ a tree topology, $b$ its non-negative branch lengths, and $\theta$ substitution and rate-heterogeneity parameters.

Distinguish three objectives:

- **Fast point estimation:** a tree with small topological and branch-length error under a specified simulation distribution, without necessarily optimising likelihood.
- **Likelihood inference:** approximate maximisation of $\ell(T,b,\theta;X)=\log p(X\mid T,b,\theta)$ over topology and parameters. A locally optimised solution is not a guarantee of global optimality.
- **Bayesian inference:** approximation or sampling of $p(T,b,\theta\mid X)\propto p(X\mid T,b,\theta)p(T,b,\theta)$, with appropriate calibration and accounting for uncertainty in topology and parameters.

These are different computational tasks. A distance tree may be an excellent initializer but is not a posterior sample; a fast placement method conditional on a fixed backbone is not equivalent to de novo tree reconstruction. A time-calibrated tree additionally needs sampling dates, a clock and an appropriate tree prior. Under reversible models the root is not identifiable from the sequence likelihood alone.

### 1.1 Statistical limitations

Short internal branches, saturation, missing observations, long-branch attraction, lineage-specific composition, heterotachy and discordant gene histories all affect identifiability or statistical power. No faster algorithm can recover information absent from the alignment. For example, a zero-length internal edge does not identify a unique binary resolution. Permit polytomies or explicit alternatives rather than asserting false precision.

For recombination or incomplete lineage sorting, a single-tree model may be misspecified. Treat such datasets as stress tests or extend the estimand to a gene-tree/species-tree model; do not silently reinterpret a concatenation tree as a true genealogy.

### 1.2 Computational accounting

Use $P$ distinct site patterns, $K$ states and $R$ discrete rate categories. Typical costs (assuming dense transition matrices and fixed parameters) are:

| Operation | Time | Memory / comments |
|---|---:|---|
| Read dense alignment | $O(nL)$ | Streaming possible; unavoidable if every character must be read |
| All pairwise distances | $O(n^2L)$ | $O(n^2)$ if stored |
| Classical neighbour joining | $O(n^3)$ | $O(n^2)$; accelerated variants differ |
| One pruning pass | $O(nPK^2R)$ | $O(nPKR)$ if all messages cached |
| All NNI candidates | $2(n-3)$ | Local evaluation can reuse messages |
| All SPR candidates | $O(n^2)$ | Restriction/ranking important |
| Unrooted labelled binary topologies | $(2n-5)!!$ | Combinatorial space, not actual heuristic search cost |

Transition matrix construction, model optimisation, compression, host-device transfers and memory allocation add costs. For $m$ distance queries, a direct implementation costs $O(mL)$, not merely $O(m)$. An $O(n\log n)$ claim about queries is not automatically an end-to-end runtime guarantee. With one million taxa, a dense float64 distance matrix alone needs about 8 TB, whereas 20 million stored undirected distances require about 160 MB for values alone (indices and cache overhead are additional).

---

## 2. Literature review and baseline landscape

The literature below was selectively checked against public source records on 11 December 2026. It is not a systematic review. Published performance numbers describe different tasks, models and hardware; compare only in a controlled benchmark.

| Method | Principal idea | Role in evaluation |
|---|---|---|
| IQ-TREE 3 [1] | Stochastic ML topology search, complex models, optimised pruning | Primary accurate ML baseline |
| RAxML-NG [2] | Optimised ML kernels and rearrangements | Independent ML baseline |
| FastTree / VeryFastTree 4 [3,4] | Approximate ML and efficient starting trees | Fast general-alignment baseline |
| MAPLE / CMAPLE [5,6] | Sparse reference-relative sequence/likelihood representation | Essential for low-divergence data |
| UShER / matOptimize [7,8] | Mutation-annotated trees, parsimony placement and improvement | Incremental low-divergence baseline; not ML |
| Sparse Neighbor Joining [9] | Sparse distance computation and joining | Critical non-neural sparse baseline |
| DIPPER [10] | GPU distance calculations, placement and divide-and-conquer | Critical extreme-scale baseline |
| Spectral Neighbor Joining / STDR [11,12] | Rank structure and spectral divide-and-conquer | Critical spectral baseline |
| Phyloformer [13] | Amortised evolutionary distance prediction | Neural distance baseline |
| NeuralNJ [14] | Learned tree construction | Neural topology baseline |
| Phyloformer 2 [15] | Simulation-based amortised posterior inference | Bayesian amortisation baseline; cited preprint |
| PhyloGFN [16] | Generative flow networks over tree construction | Alternative learned distribution |
| VBPI / sDAG / top pruning [17–19] | Structured topology distributions and shared tree space | Variational and DAG baselines |
| Delphy [20] | Sparse Bayesian outbreak phylodynamics | Bayesian near-real-time baseline |

### 2.1 Recent evidence of scalability

DIPPER reports reconstructing ten million sequences in under seven hours using a single RTX A6000 GPU [10]. This is a major benchmark for distance-based reconstruction; it does not imply that an ML or posterior analysis at the same scale has the same cost. MAPLE reports a 500,000-genome SARS-CoV-2 analysis in 69.4 hours and 8.4 GB on one CPU core [5]. VeryFastTree 4 reports a one-million-taxon alignment processed in 36 hours on one server [4]. Delphy demonstrates large speed improvements for selected outbreak datasets while retaining a Bayesian framework [20]. These are author-reported case studies, not a controlled ranking.

Phyloformer and NeuralNJ demonstrate substantial potential for amortising tree inference across datasets [13,14]. Include training, model loading, inference and any postprocessing in the comparison; speedups reported for specific benchmark configurations should not be extrapolated to arbitrary numbers of taxa.

### 2.2 Prior art and the novelty boundary

The proposed algorithm is not novel merely because it uses sparse distances, spectral clustering, adaptive quartets, divide-and-conquer or subsplit DAGs. Each has prior art. Tree-metric lassos already formalise what can be recovered from subsets of distances [21]. Adaptive quartet search under an independent noisy-oracle model is established [22]. Generalized pruning and top pruning are directly relevant to systematic exploration of tree space [18,19].

The proposed contribution is the **integration of uncertainty-calibrated computational acquisition, sparse spectral/quartet reconstruction, reversible decomposition and statistically checked shared-subtree likelihood refinement**, together with a reproducible analysis of when this actually improves accuracy at equal cost. A stronger novelty claim requires a focused literature search and implementation comparisons. The 2025 sDAG paper is especially important: the authors did not find a major improvement over constructing an sDAG from a short MrBayes run in their tested setting [19]. Treat this negative result as a design constraint.

---

## 3. Sparse adaptive distance reconstruction

### 3.1 Additive tree metrics and quartet constraints

For an ideal additive metric,

$$d_{ij}=\sum_{e\in\operatorname{path}_T(i,j)}b_e.$$

For four leaves $a,b,c,d$, let $s_1=d_{ab}+d_{cd}$, $s_2=d_{ac}+d_{bd}$, $s_3=d_{ad}+d_{bc}$. If the resolved split is $ab\mid cd$ with internal length $t>0$, then

$$s_1<s_2=s_3,\qquad t=(s_2-s_1)/2.$$

Under bounded distance error $|\widehat d_{ij}-d_{ij}|\le\epsilon$, each sum changes by at most $2\epsilon$; $t>2\epsilon$ is sufficient to preserve the smallest sum. This is a local sufficient condition, not a finite-sample universal guarantee. Distances sharing sequences and sites are correlated.

A JC69 corrected distance from the fraction of mismatches $\widehat p$ is

$$\widehat d=-\frac34\log(1-4\widehat p/3).$$

Under independent observed sites, a first-order variance estimate is $\widehat p(1-\widehat p)/[L_{ij}(1-4\widehat p/3)^2]$. This becomes unstable near saturation. Flag saturation, never silently clip it into a highly precise finite estimate. Use pair-specific effective length $L_{ij}$ and missingness metadata. For general reversible models, fit distance under a fixed or estimated substitution model; log-det and model-aware distances are additional options. Composition heterogeneity and rate mixtures can invalidate simple corrections.

### 3.2 Landmark and balanced placement strategy

1. Read/encode the alignment and collapse exact duplicate sequences for point-estimation mode, retaining a label map. For Bayesian dated trees, do not discard duplicate samples because they affect the tree prior and clock.
2. Construct compact sketches or projections for approximate neighbour retrieval. A sketch is not assumed to be an additive distance. For aligned sequences, use shared-site mismatch or random projected one-hot encodings before considering alignment-free k-mers.
3. Choose a diverse set of landmarks using farthest-first or stratified sampling, with a fixed budget and reproducible seed. Avoid a selection scheme that already requires all pair distances.
4. Build an initial backbone with NJ or a stronger small-tree method. Calculate exact model-corrected distances for only this subset.
5. Place new taxa via a balanced centroid or separator decomposition of the backbone. A node query uses three representative leaves in the three incident components and a quartet containing the new leaf. Each answer directs a search into one component or reports ambiguity.
6. If the query is unreliable, acquire additional representatives, switch to a higher-fidelity quartet oracle, or retain multiple candidate placement edges.
7. Rebuild the separator hierarchy as needed; run local corrections and allow backbone edges to change. Avoid irrevocable early placement.

For a fixed candidate edge $(u,v)$ of length $w$, placement position $x\in[0,w]$ measured from $u$ and pendant length $h\ge0$ can be estimated from distances to anchors $a$:

$$\min_{x,h}\sum_a w_a[\widehat d_{za}-h-d_T(a,p(x))]^2.$$

On a tree, $d_T(a,p(x))$ is affine in $x$ for each anchor on either side, so this is a two-variable constrained weighted least-squares problem. Choose anchors on both sides; report ill-conditioning if the data do not identify the position.

### 3.3 Query budget and guarantees

For $m\approx n\log_2 n$ idealized queries, the ratio of all pairs to queried pairs is approximately $(n-1)/(2\log_2 n)$. At $n=100,000$ this is about 3,010, not a runtime speedup. Backbone creation, repeated queries, uncertainty checks, rebuilding, and query costs are omitted from this illustrative ratio.

Brown and Truszkowski [22] establish near-linearithmic quartet inference under a particular probabilistic error model and conditions on the starting tree. Actual quartets from the same MSA have correlated errors, and short-sequence lower bounds constrain distance-only algorithms. Do not transplant independent-query guarantees into real alignments. Implement an exact oracle first, then a noisy synthetic oracle, then a sequence-based oracle and measure degradation separately.

### 3.4 Deliverables

- `DistanceOracle`: on-demand corrected distances, variance proxy, validity flags, effective site count, cache and counters.
- `DistanceGraph`: sparse queried pairs, not an implicit dense matrix.
- `SparseNJ`: faithful baseline implementation or wrapper with clearly documented differences.
- `AdaptivePlacement`: separator traversal, ambiguity handling, re-opening and local refinement.
- Query instrumentation: unique pairs, cache hits, sites processed, bytes read and elapsed time.

Acceptance tests: exact positive additive trees reconstructed up to unrooted equivalence; noisy quartet tests include independent and correlated errors; saturated, missing and identical sequences return explicit statuses; label permutations do not alter identifiable results; empirically measure scaling of query counts and runtime separately.

---

## 4. Spectral multiresolution reconstruction

### 4.1 Rank-one cross-similarity for a tree split

Define $S_{ij}=\exp(-\alpha d_{ij})$ with $\alpha>0$. For a true edge split $A\mid B$, edge length $w$ and endpoints $u,v$,

$$d_{ij}=d(i,u)+w+d(v,j),\quad i\in A,\ j\in B.$$

Hence

$$S_{A,B}=e^{-\alpha w}\,\mathbf u\mathbf v^\top,$$

where $u_i=e^{-\alpha d(i,u)}$ and $v_j=e^{-\alpha d(v,j)}$. The cross-block has rank one. The same property need not hold for a non-edge split, except in degenerate cases. A singleton partition is trivially rank one and must not be treated as strong evidence of an internal edge.

A simple discrepancy is

$$r(A,B)=\frac{\sigma_2(S_{A,B})}{\sigma_1(S_{A,B})+\epsilon},$$

or normalized residual energy $\sum_{k>1}\sigma_k^2/\sum_k\sigma_k^2$. Compare candidate splits only with adequate effective signal: extreme distances can drive an entire block towards zero, and a small residual ratio can be uninformative. $\alpha$ controls dynamic range; choose several scales or derive a model-specific affinity. Under JC69, $1-4p_{ij}/3=e^{-4d_{ij}/3}$, an example of an affinity estimated directly from characters.

Spectral Neighbor Joining [11] and spectral top-down recovery (STDR) [12] provide concrete algorithms and theoretical foundations. Implement or reproduce them before inventing a new spectral method.

### 4.2 Avoid the dense matrix

A matrix-free linear operator is insufficient if each multiplication still evaluates all $n^2$ entries. Evaluate the following alternatives:

- Landmark blocks $C=S_{:,J}$ with $|J|=m\ll n$; approximate $S\approx C W^\dagger C^\top$, $W=S_{J,J}$. Use regularization, numerical rank selection and verify approximation error on held-out pairs. For a true nonnegative tree metric, exponential affinity is positive semidefinite; empirical distances may not preserve that property.
- Sparse local affinity graph with approximate nearest neighbours plus long-range anchors. Missing values must not be interpreted as actual zero similarities when evaluating rank constraints.
- Randomized range finding and Lanczos/Krylov iterations on the approximate operator; perform exact cross-block checks on a small number of shortlisted splits.
- Weighted rank-one factor fitting on queried cross-pairs, $\min_{u,v}\sum_{(i,j)\in\Omega} w_{ij}(S_{ij}-u_i v_j)^2$. Report identifiability/coverage; a disconnected bipartite observation graph cannot constrain a common factorization uniquely.

Test a range of landmark budgets, including $m\propto\log n$ and larger budgets when signal is weak. Storing $C$ costs $O(nm)$; a multiplication costs $O(nm)$ plus small-matrix work. No uniform rank bound is claimed for the full affinity matrix.

### 4.3 Divide, reconstruct, reconcile

Generate a candidate separator using approximate spectral embeddings; choose partitions that are reasonably balanced but retain evidence for the true splits. Reconstruct each region recursively with shared anchor taxa or explicit boundary likelihoods. Reconcile orientation and attachment using quartet/likelihood information. A spectral partition need not be a true tree split: use a held-out rank or quartet test and compare with alternative cuts before committing. If the partition cannot be validated, expand anchors or switch to local ML.

Overlapping decomposition is preferable to merging independent disjoint trees without attachment evidence. Test pectinate trees and rapid radiations, where balanced partitions may not align with biological clades. Use the hierarchy for search even when it is not identical to the inferred tree.

### 4.4 Validation

Test the exact rank-one identity against enumerated trees, perturbation sensitivity, zero internal edges, saturation, uneven sampling and varying $\alpha$. Compare dense SNJ/STDR with approximate variants on identical data. Track queried pair counts and total matrix-vector costs. The primary research question is whether matrix-free acquisition can maintain split recovery at substantially lower total cost, rather than whether an approximate eigensolver is fast in isolation.

---

## 5. Algebraic phylogenetics and adaptive quartets

### 5.1 Site-pattern flattenings

For a quartet of taxa under a single-class $K$-state general Markov process on a tree, estimate the joint distribution tensor $\widehat P_{ijkl}$ from sites. Flatten into a $K^2\times K^2$ matrix for each of the three possible splits. For $ab\mid cd$,

$$F_{(i,j),(k,l)}=\sum_{u,v}M_{A}(i,j\mid u)\,J(u,v)\,M_{B}(k,l\mid v),$$

where $J$ is the joint distribution of the two internal node states. In matrix notation $F=M_A J M_B^\top$, giving rank at most $K$ for the true split. Incorrect flattenings generically have larger rank subject to nondegenerate model parameters [23].

For nucleotide data $K=4$, construct 256 counts, reshape to three $16\times16$ matrices and score

$$s(T)=\sum_{k=5}^{16}\sigma_k(F_T)^2.$$

By Eckart–Young this is the squared Frobenius distance to the best rank-four approximation. Normalize counts to frequencies before comparisons. Zero or nearly equal scores can indicate uncertainty rather than evidence for a particular topology.

SVDQuartets [24] is related but its multispecies coalescent rank constraint and estimand differ from the single-tree rank-four result. Do not apply the single-class threshold to a gamma-rate mixture: with $R$ mixture classes a simple rank bound is $KR$ (capped by $K^2$), which can make a 16-by-16 test vacuous for DNA. Use model-specific invariants, larger leaf sets, explicit quartet likelihood or learned, calibrated scores in that regime.

### 5.2 Three oracle levels

| Oracle | Information | Cost and failure modes |
|---|---|---|
| Four-point distance | Six distances, possibly cached | Fast, loses higher-order information; noisy under saturation |
| Algebraic quartet | Site-pattern tensor and three SVDs | Model-sensitive rank constraints; finite-sample noise |
| Quartet ML | Likelihood and optimised five branches for each of three trees | More expensive; model-aware; short internal branches still ambiguous |

At a contested internal edge, select representatives from its four incident components, choosing several alternative quartets with high expected information. Do not enumerate $\binom n4$ quartets. Use batched histograms on CPU/GPU; benchmark the histogram stage separately from the small-matrix factorization, which may be more efficient on CPU for small batches. Use complete-case site masks initially; assess nonrandom missingness and later implement ambiguity-aware likelihood scoring. Site resampling or block resampling yields uncertainty measures; do not treat overlapping quartets as independent.

### 5.3 Quartet assembly

Maintain a candidate tree or beam and apply local alternatives that improve compatibility with queried quartet evidence. A weighted quartet objective is $\sum_q w_q\mathbf1[T|_q=t_q]$; global optimisation is combinatorial, so use local search or dynamic programming over candidate clades. A quartet vote is not itself a likelihood. Track contradictions and preserve alternative resolutions. Avoid a universal consistency claim for the adaptive heuristic.

### 5.4 Required tests

- Exact tensor calculated by summing internal states matches pruning or enumeration.
- True rank bound holds to numerical tolerance in single-class synthetic data.
- Incorrect split examples generically exceed rank four; star or degenerate examples are included.
- Mixture counterexamples demonstrate why unconditional rank-four scoring is unsafe.
- Relabeling permutes the three scores appropriately.
- Empirical power versus internal branch length and number of sites; compare quartet error, abstention rate and cost with model-aware ML.

---

## 6. Active inference as computational resource allocation

### 6.1 Distinguish acquisition of data from acquisition of computations

The alignment is fixed and already observed; a query reveals a statistic that the algorithm has not computed. A belief over candidate resolutions conditional on queried summaries is a useful decision-making device, but not automatically a Bayesian posterior under the full alignment. Queries that reuse sites or overlap taxa must not be multiplied as independent likelihood factors.

Let $H$ denote a discrete set of plausible local hypotheses, $q_t(h)$ a calibrated or approximate belief after current summaries, and $a$ a proposed computation yielding $Y_a$. Define

$$U(a)=\frac{H(q_t)-\mathbb E_{Y_a\mid\mathcal F_t}[H(q_{t+1})]}{\mathbb E[C(a)\mid\mathcal F_t]}.$$

More generally, use expected reduction in decision risk, for example expected quartet loss, branch-length error or probability of missing a better likelihood move. Model $C$ as measured CPU/GPU time plus memory or transfer constraints, not merely the number of queries.

The exact expected entropy reduction may be more expensive than the computation it selects. Implement cheap heuristics first and reserve simulation-based acquisition for small contested regions.

### 6.2 A concrete acquisition implementation

For each uncertain edge or placement, maintain a distribution over a small set of candidates (e.g. the three NNI resolutions). Estimate uncertainty from quartet bootstrap scores, model-aware local likelihood differences or a neural predictor calibrated on held-out simulations. These scores are proposal beliefs rather than formal posterior probabilities unless their construction justifies that interpretation.

Candidate actions include an additional anchor distance, a new quartet, a larger block of alignment sites, full local likelihood, branch optimisation, reopening a partition or adding a subsplit. Rank actions by estimated benefit per cost. Start with a heuristic priority such as uncertainty × expected topological impact / cost. For a richer version, simulate predictive quartet outcomes under candidate local trees, updating a small hypothesis distribution using joint or conditional summary models.

```
while budget_remaining:
    region = priority_queue.pop()
    actions = enumerate_feasible_queries(region)
    action = argmax(predicted_risk_reduction(action) / predicted_cost(action))
    result = execute(action)
    update_local_evidence_and_candidates(region, result)
    if validated(region): mark_stable_but_reopenable(region)
    if contradictory(region): expand_anchors_or_reopen(region)
    update_priorities_and_cost_model()
return tree, alternatives, diagnostics
```

A global audit should periodically sample supposedly stable regions. Otherwise an overconfident early error receives no subsequent compute. When the budget is exhausted return the best validated candidate and unresolved regions, with the stopping reason. Define deterministic fallback actions if scores are uninformative.

### 6.3 Calibration and stopping rules

On simulations, construct reliability diagrams for local split predictions. Evaluate coverage conditional on branch length, missingness, divergence and tree shape. For likelihood screening, use a prespecified error budget with valid sequential inference only under explicit sampling assumptions (Section 9). Distinguish early heuristic stopping from formal guarantees. Use block resampling if sites are linked and validate on independent datasets; avoid claiming that reuse of selected sites produces independent confirmation.

### 6.4 Experimental comparison

Compare uniform queries, distance-based uncertainty alone, quartet-based uncertainty, information-gain heuristics and risk-per-measured-cost acquisition, each with identical total computation budgets. Record policy overhead. A successful acquisition policy must outperform both random allocation and simpler deterministic prioritisation at the same wall time.

---
## 7. Shared-subtree computation and subsplit DAGs

### 7.1 Exact reference likelihood

For each unique pattern $s$ with multiplicity $w_s$, let $f_{v,s,r}(i)$ denote the conditional likelihood at node $v$ in rate category $r$. At an observed leaf this is an indicator vector of the compatible states. For a binary internal node with children $a,b$,

$$f_v(i)=\left[\sum_j P_{ij}(r b_a)f_a(j)\right]\left[\sum_k P_{ik}(r b_b)f_b(k)\right],\qquad P(t)=e^{Qt}.$$

Suppressing pattern/rate indices for readability, the site likelihood is $L_s=\sum_r \omega_r\sum_i\pi_i f_{root,s,r}(i)$ and $\ell=\sum_s w_s\log L_s$. Here $Q$ is scaled to expected substitution rate one, $\pi$ is the stationary distribution, and rate weights sum to one. Use scaled conditional vectors and log-sum-exp across categories to prevent underflow. For nonstationary or nonreversible models later, retain the correct root distribution and direction.

For an edge separating two sides, compute directional messages once. Under reversibility a local edge likelihood can be written $L_{s,r}(t)=\sum_{ij}\pi_i f_A(i)P_{ij}(rt)f_B(j)$ where the two messages condition on their respective edge endpoint states. The derivative uses $dP(rt)/dt=rQP(rt)$; the second derivative uses $r^2Q^2P(rt)$. Branch optimisation can reuse these messages rather than prune the full tree for every trial length. For topology changes, invalidate exactly the affected directional messages and their dependencies. For NNI, reuse four incident subtree messages; only a small number of local products and transition applications are needed at fixed boundary lengths. For SPR, cost depends on the path and affected boundary messages.

### 7.2 Representation of alternative trees

Root a topology at a designated outgroup or canonical edge for bookkeeping, not as a claim of biological rooting. A subsplit of clade $C$ is an unordered partition $(A,B)$ with $A\cap B=\emptyset$, $A\cup B=C$. Canonicalize child order. A subsplit DAG has directed edges from a parent subsplit to compatible child subsplits refining one side. A complete topology recursively chooses exactly one compatible child refinement for each nonsingleton side.

Example: independent uncertain regions with three resolutions each can encode $3^{20}=3,486,784,401$ combinations without materialising all of them. This advantage is contingent on sharing: a DAG may itself grow exponentially if alternatives are highly dependent or incompatible. A union of compatible DAG edges can also induce additional topologies not explicitly inserted. Record both observed and induced support.

Implement:

- Interned taxon-set representations (bitsets for moderate $n$, sparse/compressed representations at scale).
- Canonical `SubsplitID` and `PCSP` (parent-child subsplit pair) keys; validate that edges refine the correct side and that all nonterminal sides have legal choices.
- Reachability, topology counting using arbitrary-precision integers for small/medium DAGs, sampling, membership, insertion, and budget-aware eviction.
- Dynamic programming of normalized local weights and split marginals; test on small exhaustive topology spaces.
- Cache keys including subtree structure, branch lengths or their version, substitution parameters, rate categories and partition/site block. Clade identity alone is not a valid key for a conditional likelihood vector.

### 7.3 Distinguish exact reuse, generalized pruning and topology marginalization

An sDAG is a representation, not an automatic exact likelihood marginalizer. With topology-specific full-alignment likelihood $p(X\mid T)$ and topology distribution $q(T)$, the desired mixture is

$$p_q(X)=\sum_Tq(T)\prod_s L_s(T)^{w_s}.$$

A construction that independently averages likelihood over topologies at each site gives

$$\prod_s\left[\sum_Tq(T)L_s(T)\right]^{w_s},$$

which is generally different: it permits effectively different topologies at different sites. Generalized pruning [18] uses a topology-marginal composite likelihood; label it appropriately, not as the exact marginal likelihood for a shared topology. Top pruning [19] instead evaluates representative best trees enabled by DAG expansions. Exact subtree caching across an explicit set of candidate trees is a useful first milestone with a clearly defined objective.

Start with ordinary exact Felsenstein pruning across a beam of complete trees, deduplicating equivalent subtrees with matching parameters. Then add sDAG construction and reproduce top/generalized pruning methods. Benchmark against an equivalent budget of conventional local search and a DAG assembled from short MCMC. Report induced support size, memory, number of unique partial calculations and missed high-likelihood trees.

### 7.4 Connections to variational Bayesian phylogenetics

Use a subsplit Bayesian network (SBN) as in Zhang and Matsen [17]. For root subsplit $s_0$ and conditional refinements $s$ with parent context $pa(s)$, a normalized distribution on supported rooted representations has the form

$$q_\phi(T)=q_\phi(s_0)\prod_{s\in T\setminus s_0}q_\phi(s\mid pa(s)).$$

For unrooted targets, use a one-to-one canonical rooting or correctly marginalize/sum over rooted encodings; otherwise topology probability can be double-counted. Extend with positive branch-length distributions, e.g. log-normal or flow-based distributions with parameters shared by splits and local contexts. Let $z=(T,b,\theta)$:

$$\mathcal L(\phi)=\mathbb E_{q_\phi(z)}[\log p(X,z)-\log q_\phi(z)].$$

Continuous branch and model parameters can use reparameterized gradients; discrete topology decisions require score-function gradients, variance reduction, or exact local summation where available. Do not differentiate through a hard topology choice as if it were continuous. Reuse conditional likelihoods and evaluate Rao–Blackwellization of small local alternatives; a per-region conditional sum is exact only under the chosen conditional sampling distribution.

Adaptive reconstruction supplies an initial high-quality DAG, not a guarantee of complete posterior support. Expand via exploratory proposals and diagnostic comparison to exact enumeration/MCMC on small datasets. Reverse-KL VI can underrepresent multimodality, so calibrate split probabilities, branch intervals and uncertainty with simulation-based calibration. For finite restricted support, label the approximation and measure coverage of known high-probability topologies.

---

## 8. Sparse mutation and hybrid likelihood representations

For nearly identical genomes, dense alignment storage is excessive. With 100,000 sequences of 30,000 bases, the dense input has three billion characters. At 30 differences per sequence, a reference-relative encoding has about three million differences, plus missing-data ranges, labels and reference storage. Input parsing, sparse merge cost and likelihood representation still matter.

MAPLE [5] and CMAPLE [6] are strong baselines, not merely inspiration. Reproduce their performance regime before proposing a replacement. Delphy [20] demonstrates the value of sparse mutation-aware data structures for Bayesian time trees. UShER/matOptimize [7,8] provide parsimony-oriented online counterparts.

### 8.1 Proposed multi-reference representation

Maintain a canonical coordinate system and per-clade local reference profiles. A child can store differences relative to a parent reference or another local reference, with an exact conversion path to global coordinates. Distinguish observed ambiguity, gaps and missingness from matching reference states. Re-encoding must preserve the input exactly. Reference changes must invalidate or remap dependent caches, not change the likelihood.

Conditional likelihood vectors need not remain sparse simply because observed sequences are sparse. Use interval/run-length encodings for repeated partial vectors, exact site repeats within subtrees, and fallback to dense blocks when occupancy or approximation error is too high. Many MAPLE-style approximations exploit low divergence; do not call an approximate small-branch transition calculation exact. Provide separate `ExactDensePruning`, `ExactRepeatPruning`, and explicitly named approximate sparse backend implementations. Define error budgets and always confirm accepted ML moves using the configured reference likelihood in the exact mode.

### 8.2 Switching rule

Measure dense and sparse kernel cost as a function of block length, number of exceptions, state count and rate categories. Choose representation per block using a deterministic or profiled threshold with hysteresis to avoid thrashing. A heuristic cost model could compare $c_d PKR$ with $c_s mKR+c_{merge}$ for $m$ sparse runs or exceptions, calibrated on actual hardware. This is an engineering estimate, not a universal complexity formula.

Use an exact dense backend as ground truth. Verify lossless round-tripping, equality across reference changes, invariance under representation switching, and tests containing mixed ambiguity, long missing intervals and dense divergent subclades. Report memory, conversion time, cache hit rate and error relative to dense likelihood.

---

## 9. Multi-fidelity likelihood search and statistically controlled screening

### 9.1 Fidelity ladder

1. Sequence sketches, approximate neighbour graph and sparse distances.
2. Parsimony, quartet and spectral scores to generate/rank candidate moves.
3. Subsampled pattern likelihood differences, holding candidate branch/model parameters fixed during comparison.
4. Full local likelihood with cached boundary messages and branch-length refinement.
5. Joint full-tree likelihood, branch lengths and substitution parameter refinement.

Treat the first levels as prioritisation, not reliable universal upper bounds. A candidate rejected heuristically can contain a genuine improvement; periodically audit rejected moves and allow exploration. For exact likelihood acceptance, evaluate the full objective after the proposed move and compare consistently optimised parameters. Monotonic accepted ML moves do not imply global optimality or that no improving move was screened out.

### 9.2 Unbiased estimation of a log-likelihood difference

For two fully specified candidates, $\Delta\ell=\sum_{s=1}^P w_s\delta_s$, where $\delta_s=\log L_s(T')-\log L_s(T)$. For iid pattern sampling $I_j\sim p_s$ with $p_s>0$ for every positive-weight pattern,

$$\widehat{\Delta\ell}=\frac1m\sum_{j=1}^m\frac{w_{I_j}\delta_{I_j}}{p_{I_j}}.$$

This estimator is unbiased for the fixed log-likelihood difference. Sampling with $p_s=w_s/L$ makes each summand $L\delta_s$. Stratify by variability, pattern frequency or partition; preserve known inclusion probabilities. Use common patterns for both candidates. If the branch lengths are optimized on the sampled patterns, the resulting selected objective difference is not covered by the fixed-candidate unbiasedness argument. Use held-out screening samples or explicitly account for adaptation.

Sequential tests may use confidence sequences or alpha-spending with valid bounds under prespecified conditions. If summands are bounded, Hoeffding-style intervals are possible; arbitrary near-zero likelihoods can violate any assumed uniform bound. For example, if summands lie in $[a,b]$, a fixed-sample radius is $(b-a)\sqrt{\log(2/\alpha)/(2m)}$. Repeated peeking requires time-uniform correction. For a finite population sampled without replacement, use appropriate finite-population concentration. Correlation across biological sites is a separate issue from random subsampling of a fixed observed objective. If conditions fail, revert to heuristic ranking or full computation.

A useful first implementation uses a small stratified pilot, doubles the sample size if the estimated difference is close to zero, and always evaluates full likelihood before acceptance. Measure false-negative screening rate against exhaustive local NNI scans. A 2026 preprint [25] evaluates learned likelihood-change surrogates for delayed-acceptance phylogenetic SMC; compare this with simple subsampling before training a complex model.

### 9.3 Exact-target Bayesian delayed acceptance

An unbiased log-likelihood estimate is not an unbiased likelihood estimate: $\mathbb E[e^{\widehat\ell}]\ne e^\ell$ in general. Do not use the exponential of an unbiased log estimate as a pseudo-marginal likelihood without a justified correction.

For a fixed positive surrogate unnormalized target $\tilde\pi$ and exact target $\pi$, a proposal $q(y\mid x)$ can use

$$\alpha_1(x,y)=\min\left(1,\frac{\tilde\pi(y)q(x\mid y)}{\tilde\pi(x)q(y\mid x)}\right),$$

$$\alpha_2(x,y)=\min\left(1,\frac{\pi(y)\tilde\pi(x)}{\pi(x)\tilde\pi(y)}\right).$$

The product of the stages preserves detailed balance for a fixed valid kernel with appropriate support. Include Jacobians for dimension-changing moves and all Hastings corrections where applicable. A surrogate with zeros at positive-target states may destroy irreducibility. Freeze surrogate training within a sampling run or establish adaptive MCMC conditions; don't silently retrain using the live chain and assume the same proof. Evaluate ESS/second, not merely acceptance rate or number of avoided full likelihood evaluations.

### 9.4 SMC integration

Use a sequence of tempered distributions $\pi_\beta(z)\propto p(z)p(X\mid z)^\beta$ with $0=\beta_0<\dots<\beta_M=1$. Incremental log weights are $(\beta_m-\beta_{m-1})\ell(z)$ for the conventional fixed-state annealing scheme. Adapt the temperature schedule using conditional ESS and resample when necessary; rejuvenate using corrected MCMC including delayed acceptance. Starting from a learned proposal instead of the prior requires initial importance weights and matching support. A separate sequential taxon-addition SMC algorithm needs explicit forward/backward kernels or a defined extended target; do not apply the tempering weight formula unchanged to it.

---

## 10. Amortised neural inference and learned proposals

The neural component should be optional. The non-neural algorithm must be competitive before adding expensive training or dependencies.

### 10.1 Possible model outputs

| Prediction | Purpose | Verification |
|---|---|---|
| Pairwise corrected evolutionary distance and uncertainty | Select distance queries/landmarks | Exact pairwise distance or likelihood |
| Cherry probability | Shortlist joins | Quartet and full local likelihood |
| Three quartet probabilities | Acquisition and local candidates | Algebraic/ML quartet scoring |
| Split/attachment candidates | Reduce topology search | Exact model-based local refinement |
| Branch-length initialization | Reduce optimiser iterations | Likelihood and gradients |
| Likelihood-change surrogate | Early rejection/ranking | Full exact likelihood or delayed acceptance |
| SBN conditional probabilities | Initialize VI or construct proposals | Normalization, support and calibration |

Phyloformer [13] learns distances, NeuralNJ [14] directly constructs trees, Phyloformer 2 [15] approximates a posterior, and PhyloGFN [16] learns tree distributions. Evaluate pretrained models where licensing and model compatibility permit rather than reproducing every architecture from scratch.

### 10.2 Model architecture and training

Start with compact local features: mismatch spectrum, transition/transversion counts, missingness, corrected pair distances, quartet pattern counts, local branch estimates, and embedding differences. A small MLP or gradient-boosted tree is an essential baseline. A quartet network must respect taxon permutation equivariance (permuting taxa induces a permutation of the three logits); a pair model must be symmetric. Use explicit symmetrisation or appropriate invariant/equivariant architecture. A global transformer over taxa with dense attention may reintroduce $O(n^2)$ cost; use local neighborhoods, landmarks or blockwise sparse attention for large $n$.

Generate training datasets under diverse simulation distributions, sampling tree shapes, branch lengths, sequence length, model parameters and missingness. Use synthetic neutral sequences and public benchmark alignments. Split by entire tree and simulation family, not by randomly held-out sites or quartets from the same tree. Reserve evolutionary regimes absent from training to assess out-of-distribution behaviour. For classification use cross-entropy or proper scoring rules with calibration; for distance prediction estimate both central tendency and uncertainty. Evaluate decision utility rather than just prediction accuracy.

Include confidence calibration, coverage, extrapolation detection and fallback. If a neural proposal is used in MCMC, combine it with a positive-weight exploratory kernel or full-support proposal and compute the true proposal probability, including mixtures. For importance sampling, support and density evaluation are essential; a deterministic neural tree is not a valid full-posterior proposal by itself.

### 10.3 Training cost accounting

If training cost is $C_{train}$ and per-dataset conventional and learned costs are $C_{base}$ and $C_{new}$, the break-even number of analyses is approximately $C_{train}/(C_{base}-C_{new})$, assuming $C_{base}>C_{new}$. Include simulator time, tuning and inference overhead. Report both cold-start and amortised performance, along with model size, hardware and reproducible training seeds.

---

## 11. Structured sparse recovery of tree splits

A more speculative alternative is to express the full distance matrix as a positive sum of split metrics:

$$D=\sum_{e\in E(T)}b_e\Delta_e,\qquad \Delta_e(i,j)=\mathbf1[\text{split }e\text{ separates }i,j].$$

For a set of observed pairs $\Omega$, define an implicit design matrix $A_{(i,j),s}=\Delta_s(i,j)$ for a candidate split dictionary $\mathcal S$. Consider

$$\min_{b\ge0}\tfrac12\|W^{1/2}(A b-d_\Omega)\|^2+\lambda\|b\|_1.$$

A positive sparse combination of arbitrary split metrics need not be a tree metric: splits must be pairwise compatible (at least one of the four intersections of their two sides must be empty). The universe of splits is exponential and the measurement matrix is highly structured, so standard compressed-sensing recovery theorems do not automatically apply. The penalty also shrinks branch lengths; refit unpenalized on selected compatible splits. Include pendant splits explicitly and consider different penalties for internal and pendant edges.

### 11.1 Research algorithm

1. Initialize candidate splits using a sparse distance tree, spectral cuts and local quartet evidence.
2. Fit nonnegative weighted least squares or penalized regression over candidates, using matrix-free split indicator multiplication where useful.
3. Propose additional columns that explain residuals. Given residual $r=d-Ab$, an unpenalized candidate has improvement gradient $a_s^\top W r$. Optimizing over all possible cuts is itself difficult and can resemble a signed weighted cut problem. Use spectral or local heuristics; avoid claiming efficient exact pricing.
4. Enforce compatibility using greedy selection with repair, beam search, or mixed-integer optimisation for small candidate sets. For binary selection variables $z_s$, impose $z_s+z_t\le1$ for incompatible pairs and $0\le b_s\le M_sz_s$ with valid finite bounds if using a big-M formulation.
5. Acquire additional pair distances where competing compatible solutions predict substantially different path distances.
6. Refit branches and perform full sequence likelihood refinement.

For a fixed topology, identifiability of all branch lengths from queried distances requires a path-incidence matrix with full column rank. Topology recovery additionally requires separating competing topologies. Tree-metric lasso theory [21] provides stronger relevant prior art than generic sparse regression. Note that its term “lasso” is not the same as L1-penalized regression. Use splits/network methods as comparative literature and consider this project exploratory until it beats direct sparse NJ and spectral reconstruction.

---

## 12. Integrated adaptive multiresolution algorithm

### 12.1 Proposed end-to-end pipeline

```mermaid
flowchart TD
    X[Encoded sequence alignment] --> D[Sparse distance queries and landmarks]
    X --> N[Optional amortised proposals]
    D --> B[Backbone and multiresolution decomposition]
    N --> B
    B --> U[Local uncertainty assessment]
    U -->|Unresolved or conflicting| A[Acquire distances, quartets or likelihoods]
    A --> U
    U -->|Candidate splits| G[Beam or subsplit DAG]
    G --> F[Multi-fidelity likelihood refinement]
    F -->|Contradictions| U
    F --> M[ML point estimate]
    F --> V[VI, MCMC or SMC posterior approximation]
```

Use three user-facing modes:

- `FastTreeEstimate`: sparse reconstruction, optional uncertainty summaries; no claim of likelihood optimisation.
- `AdaptiveML`: candidate construction followed by full likelihood refinement; report objective and stopping rule.
- `AdaptiveBayes`: explicitly specified prior and inference algorithm, support and calibration diagnostics. Use fast reconstruction only for initialization or corrected proposals.

The algorithm should handle easy and difficult subregions differently. Stable regions can remain untouched for many iterations but must be reopenable. The key hypothesis is reduced costly work per resolved split, not a guaranteed subquadratic worst-case runtime. Track memory budgets and allow streaming data, bounded caches, and candidate eviction with logged decisions.

### 12.2 End-to-end pseudocode

```
encode_and_validate(X)
initialize distance oracle, quartet oracle, exact likelihood engine
backbone = sparse_initializer(X, query_budget)
regions = construct_separator_hierarchy(backbone)
beam = {backbone}
repeat until stopping policy or budget:
    update local uncertainty and global audit schedule
    execute selected oracle queries
    propose or reopen splits and placements
    add compatible candidates to beam or DAG
    screen candidate topology moves at low fidelity
    fully evaluate shortlisted moves with exact local likelihood
    accept improvements and invalidate dependent caches
    periodically reoptimize global substitution parameters and branches
    record compute, objective, uncertainty and budget diagnostics
return best full-likelihood tree and supported alternatives
if Bayesian mode:
    use candidates to initialize SBN or corrected MCMC/SMC proposals
    run selected inference method and convergence/calibration diagnostics
```

Always retain the best fully evaluated ML candidate in a separate state; a cheap score must not overwrite it. Deterministic tie breaking, seed management and replayable query decisions are necessary for debugging.

---
## 13. Julia architecture and implementation specification

This is a proposed interface, not a claim about existing `PhyloInference.jl` code. Inspect any existing repository before implementation and adapt names to established conventions. Prefer independently testable modules with explicit mathematical contracts rather than introducing every dependency at once.

### 13.1 Suggested package layout

```text
PhyloInference.jl/
  Project.toml
  src/
    PhyloInference.jl
    alignments/       # dense, bitpacked, reference-relative, pattern tables
    trees/            # compact trees, splits, rooting, NNI, SPR
    models/           # substitution matrices, rate models, priors
    likelihood/       # exact reference, directional cache, repeats, sparse
    distances/        # oracle, graph, sparse NJ, sketches
    quartets/         # four-point, invariants, ML and batched kernels
    spectral/         # dense reference, landmark, Krylov, decomposition
    acquisition/      # uncertainty, costs, policies, query logs
    topologyspace/    # explicit beams, subsplit DAG, SBN
    inference/        # point, ML, VI, MCMC and SMC
    diagnostics/      # objective, topology, posterior, profiling
  ext/                # optional CUDA, neural, external library backends
  test/               # unit, property, integration, exhaustive tests
  benchmark/          # scripts, baseline wrappers, reproducible manifests
  docs/               # method derivations, API, examples, limitations
  formal/             # optional Lean 4 definitions and proofs
```

Use compact integer node IDs and contiguous arrays for hot kernels; a general graph library can support orchestration, but avoid dynamic graph allocations in pruning. Separate topology from edge parameters. Implement immutable snapshots or transaction-style edits with explicit cache invalidation. Use a canonical sorted taxon ordering and reproducible Newick serialization; validate internal degrees, nonnegative lengths and connectivity. Design `Alignment` accessors to support masks, pattern compression and lazy reads without changing the likelihood interface.

### 13.2 Interfaces

```julia
abstract type AbstractDistanceOracle end
abstract type AbstractQuartetOracle end
abstract type AbstractLikelihoodBackend end
abstract type AbstractAcquisitionPolicy end
abstract type AbstractTreeInitializer end
abstract type AbstractTopologySpace end
abstract type AbstractInferenceAlgorithm end

struct DistanceEstimate{F<:AbstractFloat}
    value::F
    variance::F
    effective_sites::Int
    status::Symbol  # :ok, :saturated, :insufficient_sites, ...
end

# Interface sketches; concrete implementations and method signatures may evolve.
# distance!(oracle, i, j) -> DistanceEstimate
# quartet!(oracle, taxa) -> QuartetEvidence
# loglikelihood!(workspace, model, tree) -> Float64
# propose!(policy, state, budget) -> QueryAction
# refine!(algorithm, state, budget) -> InferenceResult
```

```julia
# Proposed user-level API; not yet executable.
model = PhyloModel(alignment;
    substitution = GTR(), rates = DiscreteGamma(4))

algorithm = AdaptiveML(
    initializer = SparseSpectralTree(),
    quartet_oracle = TieredQuartets(),
    acquisition = RiskPerCost(),
    topology_space = SubsplitDAG(),
    likelihood = MultiFidelityPruning(),
    refinement = LocalSPR())

result = infer(model, algorithm;
    backend = CPU(),
    budget = ComputeBudget(max_seconds = 600),
    rng = Random.Xoshiro(42))
```

The result should include a tree, full evaluated log likelihood where applicable, branch/model parameters, supported alternatives, uncertainty type, stopping reason, algorithm configuration, random seed and profiling counters. Provide typed result structures for Bayesian outputs rather than overloading a point-estimate object with ambiguously labelled probabilities.

### 13.3 Exploit Julia's strengths

| Area | Candidate tools / design |
|---|---|
| Sequences | BioSequences.jl, FASTX.jl; custom bit-packed blocks and site-pattern compression |
| Tree interchange | Newick reader/writer, investigate Phylo.jl / PhyloNetworks.jl compatibility |
| Spectral operators | LinearAlgebra, KrylovKit.jl, SparseArrays |
| Neighbour queries | NearestNeighbors.jl, investigate approximate HNSW implementation for high dimension |
| GPU | KernelAbstractions.jl, CUDA.jl; optional Metal backend if supported and benchmarked |
| AD | ChainRulesCore.jl, Enzyme.jl, ForwardDiff.jl, optionally Zygote.jl for pure neural code |
| Optimisation | Optim.jl, Optimization.jl; analytic derivatives for branch updates |
| Neural proposals | Lux.jl and optional model interchange with Python |
| Benchmarking | BenchmarkTools.jl, Profile, reproducible CLI wrappers |
| Formal methods | Lean 4 for small combinatorial identities; executable property tests in Julia |

Candidate dependencies are design choices, not a verified compatibility matrix. Confirm supported Julia versions, licences, maintenance and AD/backend compatibility before adding dependencies. Consider C interfaces to BEAGLE and libpll as independent baselines, with optional extensions. Do not assume arbitrary combinations of AD and GPU packages work.

### 13.4 Macros and model compilation

Use Julia multiple dispatch and a small declarative model syntax, if justified. A macro such as `@phylo_model` could expand a model specification into a typed `PhyloModel`, validate its composition and precompute model-dependent metadata. `@kernel` from KernelAbstractions can express portable likelihood and histogram kernels. Use generated functions or `Val{K}` specialization only for bounded state counts (e.g. K=4), not for every alignment size or topology. Measure compile latency and avoid type explosion.

```julia
# Illustrative DSL, to be implemented only after the ordinary constructors.
@phylo_model begin
    substitution = GTR()
    rates = DiscreteGamma(4)
    topology = UnrootedBinary()
    branch_prior = ExponentialBranches(10.0)
end
```

Prefer plain constructors as the stable API. Do not require macros to use the package. Macro expansion should be hygienic, deterministic and tested with `macroexpand`.

### 13.5 Automatic differentiation and optimisation

Represent positive branch lengths using log or softplus transforms where appropriate, simplex parameters with stable softmax/log-ratio transforms, and GTR exchangeabilities with an identifiable scale convention. Include transform Jacobians in density calculations, not in ordinary ML objectives. Use analytical $QP(t)$ and $Q^2P(t)$ derivatives for scalar branch optimization. For derivatives with respect to $Q$ use Fréchet derivatives of the matrix exponential or validated AD; eigendecomposition differentiation can be unstable at repeated eigenvalues. Test against finite differences across zero/short branches, long branches, repeated eigenvalues and rate mixtures.

Implement a pure, transparent reference path first. Then write custom reverse rules for pruning or use AD on a well-defined mutating kernel only if supported. A reverse pass can accumulate branch derivatives through message passing instead of retaining every intermediate matrix. Verify gradients against independent implementations and benchmark memory. Discrete tree search is external to differentiable branch/model optimization.

### 13.6 Parallel and memory model

- Bit-pack bases (with separate ambiguity masks); use XOR/popcount or SIMD for pair counts.
- Parallelise independent distance and quartet batches; avoid contention in shared caches by per-task buffers or sharded maps.
- Store conditional likelihood blocks in layouts chosen for the CPU vectorization and GPU access patterns; benchmark rather than assume one layout suits both.
- Batch independent local moves or site blocks; avoid one GPU launch per small operation.
- Use float64 reference calculations; mixed precision is optional only after accuracy tests and reliable rescaling.
- Separate Julia compile time, device initialization, data transfer and steady-state time; report cold-start and warm-run timings.
- Design for a laptop CPU first, then CUDA GPU. Multi-GPU execution is a later extension, after profiling whether data, taxa, patterns or candidates are the most useful parallel axis.

---

## 14. Implementation roadmap and gates

The following work packages are ordered to minimise the chance of optimizing a wrong implementation. Each should produce a pull request with tests, documented assumptions, example scripts and machine-readable benchmark data. Do not start deep learning or generalized pruning before exact reference implementations and strong baselines are available.

| Work package | Deliverable | Gate to proceed |
|---|---|---|
| WP0: audit and baseline harness | Repository inventory, pinned tools, datasets, metrics, initial profiles | Baselines executable on a small reproducible fixture; record failures |
| WP1: exact foundation | Tree representation, pattern compression, JC/HKY/GTR, gamma rates, pruning, gradients | Exhaustive tiny-tree tests and independent likelihood agreement |
| WP2: sparse queries | Dense NJ reference, distance oracle, sparse NJ or faithful wrapper, balanced placement | Exact-oracle recovery and empirical query scaling; baseline accuracy comparison |
| WP3: spectral and quartet | Dense spectral baseline, landmark operator, tiered quartet oracle, merge logic | Rank identities, permutation tests, model-mismatch counterexamples, query/cost measurements |
| WP4: adaptive policy | Region queue, uncertainty estimator, cost model, reopen/audit mechanism | Beats uniform/simple heuristic policies at a common compute budget on held-out data |
| WP5: likelihood refinement | Directional caches, NNI/SPR, branch optimization, multi-fidelity screening | Full likelihood agrees with fresh pruning after edits; accepted ML moves monotonic within tolerance |
| WP6: topology space | Explicit beam, subtree cache, sDAG, SBN, top pruning experiments | Enumerated support, normalized probabilities, measured benefit over short-MCMC DAG baseline |
| WP7: hybrid sparse backend | Exact repeat compression, reference-relative representations, optional approximations | Lossless round-trips, exact-mode agreement, speed/memory gains on low-divergence data |
| WP8: Bayesian inference | VI, corrected proposals, delayed acceptance, tempered SMC | Small-tree posterior comparison, SBC, ESS/time and support checks |
| WP9: learned proposals | Compact supervised model and optional external neural baseline | Out-of-distribution and cost-matched gain over non-neural policy |
| WP10: exploratory recovery | Compatible split column generation / sparse recovery | Improvement over sparse distance baselines, or documented negative result |

### 14.1 Minimum viable research prototype

The first publishable experiment need not include every module. Implement WP0–WP5 using an exact CPU likelihood and a modest sparse-query prototype. Compare the adaptive policy with sparse NJ, DIPPER, IQ-TREE, and an otherwise identical non-adaptive search. The scientific question is whether adaptive computational allocation improves the accuracy–runtime Pareto frontier. If it does not, profile and revise the acquisition strategy before adding neural networks or sophisticated DAGs.

For a first engineering target, use a prespecified collection of 100–10,000-taxon simulations and several real alignments. Target a 2-fold improvement at matched error or matched optimized likelihood against a relevant strong baseline; treat this as a project gate, not a universal claim. Then scale to 100,000+ taxa if memory and query complexity justify it. Distinguish the benefit of a faster initializer from the benefit of an entire inference pipeline.

---

## 15. Experimental design and benchmark methodology

### 15.1 Factorial simulation programme

Use a tiered design, not the full Cartesian product at million-taxon scale. Generate independent replicate trees and alignments; pair methods on the exact same replicate. Pilot to estimate uncertainty and choose replicate counts. A suggested starting point is 30 independent replicates per small/medium core cell, fewer for extreme-scale profiling, with explicit uncertainty for the latter. Report failures and censored runs, not only successful cases.

| Factor | Values / regimes |
|---|---|
| Taxa | 20–100 for exact checks; 100, 1k, 10k, 100k, 1M for scaling |
| Alignment length | 100, 1k, 10k, 100k; limit combinations by feasibility |
| Tree shapes | Balanced, pectinate, Yule/birth–death, rapid radiation, heterogeneous sampling |
| Divergence | Very low, moderate, high, saturated; vary internal and terminal lengths separately |
| Substitution | JC69, HKY, GTR; later amino acid and codon |
| Site rates | Constant, discrete gamma, invariant + variable, model mixtures |
| Missing data | 0%, 10%, 30%, 50%; random and structured masks |
| Violations | Nonstationarity, heterotachy, recombination / discordant gene trees as misspecification tests |
| Data encoding | Dense, pattern-compressed, reference-relative, multiple local references |
| Hardware | Single CPU core, fixed multicore budget, one GPU; optionally multiple GPUs |

Use AliSim or an independently checked simulator as well as a simple Julia simulator. Record exact generation parameters and seeds. For misspecified datasets, report both distance to the generating genealogy (where defined) and fit under the analysis model; they need not improve together. For empirical data, avoid calling concatenation ML trees ground truth. Use reference-tree concordance, held-out sites where appropriate, published reference topologies and comparable likelihoods as separate outcomes.

### 15.2 Primary metrics

- Wall time, CPU time, peak resident memory, GPU peak memory, compile/startup overhead, disk I/O and energy where measurable.
- Unrooted normalized Robinson–Foulds distance, quartet distance (sample with error bounds for huge trees), branch score distance and patristic-distance error.
- False positive / false negative splits, stratified by true internal length, rare clades and missingness. Handle zero-length branches and polytomies explicitly.
- Exact log likelihood after reoptimizing all methods under the same substitution model and branch-length procedure; report improvement per unit time.
- Split probability calibration, Brier scores, coverage, posterior topology support, ESS/sec for multiple continuous and discrete summaries, and marginal likelihood checks when meaningful.
- Unique distance and quartet queries, sites processed, conditional likelihood computations, cache hits, rejected candidates, audit discoveries, DAG size and query policy overhead.

### 15.3 Fair comparisons

Fix CPU thread count, GPU type and memory cap. Pin versions and command lines. Clearly separate de novo inference from placement into a supplied tree. Use the same alignment input (or account for alignment/sketch preprocessing). Do not compare nucleotide and amino acid results without matching the data and model. For ML trees from distance methods, include the same downstream branch optimization when comparing likelihood. Report native objective/time as well as common-model refinement time. Run independent stochastic replicates and report median, interquartile range and paired uncertainty intervals. For GPU methods include device synchronization around timers. Neural comparisons must report training cost or pretrained checkpoint provenance.

Plot accuracy against runtime and memory over parameter budgets, and estimate empirical scaling slopes only over the observed regime, with uncertainty. A method is Pareto-dominated if another is at least as accurate and no slower, with at least one strict improvement; use uncertainty-aware comparisons instead of overinterpreting small differences.

### 15.4 Ablation matrix

| Variant | Question answered |
|---|---|
| Dense NJ + local ML | Basic reference pipeline |
| Sparse NJ + identical ML | Value of sparse distances |
| Spectral versus non-spectral initializer | Value of spectral information |
| Uniform versus adaptive queries | Value of computational acquisition |
| Fixed versus reopenable partitions | Cost and value of correcting early errors |
| Distance-only versus algebraic/ML quartets | Value of higher-order sequence information |
| Full likelihood versus screening | Value and false-negative cost of multi-fidelity search |
| No cache versus exact subtree cache | Value of reusable partials |
| Explicit beam versus sDAG | Value and limitations of shared topology representation |
| Dense versus exact repeat/sparse kernels | Value of compressed representations |
| Hand-designed versus learned proposals | Value of amortisation |

Run ablations with matched seeds, budgets and baseline options. Avoid crediting improvements to the adaptive policy if the competing method used an inferior likelihood implementation.

---

## 16. Verification, numerical tests and formalisation

### 16.1 Exact reference tests

For $n=4,5,6$, enumerate the 3, 15 and 105 unrooted binary labelled topologies respectively. For tiny state spaces and very short alignments, independently sum over all ancestral state assignments to verify pruning. Compare optimized likelihoods with independently configured IQ-TREE or RAxML-NG runs, fixing topology and branch/model parameters when verifying a kernel. Verify likelihood equivalence after rerooting under reversible models. Verify ambiguity masks by explicit summation. Confirm pattern multiplicity and rate weights against uncompressed calculation. Check that all-missing site likelihood is one under the ordinary missing-data model.

Suggested initial tolerances: float64 probability sums within $10^{-12}$ on tiny well-conditioned cases; per-site log likelihood discrepancy within $10^{-9}$ on ordinary reference cases; gradients checked with scale-aware relative/absolute tolerances and multiple finite difference steps. Tolerances are provisional engineering targets; adjust only with documented conditioning analysis, not to hide errors.

### 16.2 Property and metamorphic tests

- Taxon permutation and internal ID renumbering preserve the corresponding likelihood and topology equivalence.
- Branch length zero collapses an edge consistently; avoid testing topological uniqueness when the true internal length is zero.
- Cache invalidation after NNI/SPR, rollback and parameter changes yields exactly the same result as fresh recomputation within numerical tolerance.
- Exact sparse-to-dense conversions preserve every observed state and missing mask.
- Every subsplit DAG path strictly refines its parent clade, enumerated samples are legal trees, and supported topology probabilities sum to one.
- Tree metric path-incidence matrix reproduces patristic distances; four-point conditions hold for additive metrics.
- Neural quartet scores permute correctly under relabeling; mixture proposal probabilities include all contributing components.

### 16.3 Bayesian validation

For small trees, compare topology probabilities with exact enumeration under fixed parameters, and numerical integration or sufficiently long independent MCMC when integrating continuous parameters. Test delayed acceptance on a finite topology state space by constructing its transition matrix and verifying detailed balance numerically. Test SMC weights against tractable toy targets and repeated evidence estimates. Run simulation-based calibration over independently sampled priors and data, using ranks for continuous parameters, randomized handling of ties and proper coverage metrics for discrete split events. Compare VI, MCMC, SMC and amortised posterior approximations using matched computational budgets. Report restricted support separately from optimisation convergence.

### 16.4 Lean 4 candidates

Formalise the small exact statements where feasible, with assumptions made explicit:

1. Path decomposition and additive distance four-point identities.
2. Rank-at-most-one factorization of an exponential cross-split affinity.
3. Rank bound for a quartet flattening via a matrix product.
4. Pairwise split compatibility and well-founded subsplit refinement.
5. Normalization of recursively chosen subsplit probabilities under complete legal support.
6. Equality of exact cached and uncached pruning recurrences under valid keys.
7. Delayed-acceptance detailed balance for positive discrete targets/proposals.

Do not equate a proof of an abstract identity with verification of a floating-point Julia kernel. Couple proofs with property tests. Treat Lean development as optional, not a blocker for the numerical prototype. Record whether each theorem is proved, tested or conjectural; avoid `sorry` in claimed completed proofs.

---

## 17. Research priorities, risks and falsifiable success criteria

| Priority | Direction | Potential / principal risk |
|---|---|---|
| 1 | Uncertainty-guided sparse reconstruction | High potential; acquisition overhead and correlated errors may erase gains |
| 2 | Matrix-free spectral + tiered quartet inference | High potential; noisy affinity and landmark bias may fail at short internal branches |
| 3 | Cached likelihood and multi-fidelity refinement | High practical value; strong existing implementations leave less room |
| 4 | Subsplit DAG + SBN integration | Particularly valuable for Bayesian inference; support size and composite likelihood distinctions |
| 5 | Multi-reference hybrid likelihoods | High for sparse observations; partials may become dense |
| 6 | Amortised proposals | High for repeated datasets; distribution shift, training cost and support |
| 7 | Compatible sparse split recovery | Exploratory; candidate discovery may be harder than conventional tree search |

The following numbers are illustrative hypotheses from the initial review, **not benchmark results or expected universal gains**. Each needs its own cost denominator and matched quality comparison: sparse distance queries (10–100x on selected workloads), topology discovery with spectral/quartet search (5–50x), neural amortisation (10–100x per repeated analysis after training), shared subtree evaluation (2–50x), likelihood screening (2–20x), sparse mutation kernels (10–1,000x in favourable low-divergence settings), and hardware acceleration (2–30x for specific kernels). These overlap and must not be multiplied. In particular, existing tools already exploit some of these techniques, so the incremental advantage over the fastest competitor can be much smaller or negative.

A credible result is a replicated improvement in one or more prespecified regimes with acceptable accuracy, transparent failures and comparison with the strongest relevant baselines. The proposal should be considered unsuccessful in a regime if it is Pareto-dominated by existing methods, if uncertainty is systematically overconfident, or if runtime improves only by abandoning the stated inference objective. Negative results on spectral approximations, DAG growth or policy overhead are themselves informative and should be documented.

The longer-term goal is a package in which phylogenetic inference is expressed as a collection of composable statistical queries, graph structures, exact numerical kernels and inference algorithms. The same infrastructure can initialize a fast point estimate, optimize an ML tree, or generate well-defined Bayesian proposals without confusing those objectives.

---

## 18. References and software resources

Numbered references correspond to the citations in the report. DOI links are used where known; preprint and software links are explicitly labelled. Several foundational entries are standard background references; the latest literature review was selective, not exhaustive.

1. Wong TKF et al. (2026). IQ-TREE 3: Phylogenomic inference software using complex evolutionary models. *Molecular Biology and Evolution*, 43, msag117. https://doi.org/10.1093/molbev/msag117 — https://github.com/iqtree/iqtree3
2. Kozlov AM et al. (2019). RAxML-NG: a fast, scalable and user-friendly tool for maximum likelihood phylogenetic inference. *Bioinformatics*, 35, 4453–4455. https://doi.org/10.1093/bioinformatics/btz305 — https://github.com/amkozlov/raxml-ng
3. Price MN, Dehal PS, Arkin AP (2010). FastTree 2 – Approximately maximum-likelihood trees for large alignments. *PLoS ONE*, 5, e9490. https://doi.org/10.1371/journal.pone.0009490
4. Efficient phylogenetic tree inference for massive taxonomic datasets: harnessing the power of a server to analyze 1 million taxa (2024). VeryFastTree 4. https://pmc.ncbi.nlm.nih.gov/articles/PMC11308190/ — https://github.com/citiususc/veryfasttree
5. De Maio N et al. (2023). Maximum likelihood pandemic-scale phylogenetics. *Nature Genetics*. https://doi.org/10.1038/s41588-023-01368-0 — MAPLE: https://github.com/NicolaDM/MAPLE
6. Ly-Trong N, Bielow C, De Maio N, Minh BQ (2024). CMAPLE: Efficient phylogenetic inference in the pandemic era. *Molecular Biology and Evolution*, 41, msae134. https://doi.org/10.1093/molbev/msae134 — https://github.com/iqtree/cmaple
7. Turakhia Y et al. (2021). Ultrafast Sample placement on Existing tRees (UShER) enables real-time phylogenetics for the SARS-CoV-2 pandemic. *Nature Genetics*. https://doi.org/10.1038/s41588-021-00862-7 — https://github.com/yatisht/usher
8. matOptimize: a parallel tree optimization method enables online phylogenetics for SARS-CoV-2 (2022). *Bioinformatics*, 38, 3734–3740. https://doi.org/10.1093/bioinformatics/btac401
9. Sparse Neighbor Joining: rapid phylogenetic inference using a sparse distance matrix (2024). *Bioinformatics*, 40, btae701. https://doi.org/10.1093/bioinformatics/btae701 — https://github.com/kurtsemih/SNJ
10. Ultrafast and ultralarge distance-based phylogenetics using DIPPER (2026). *Nature Computational Science*. https://doi.org/10.1038/s43588-026-01015-8 — archived software https://zenodo.org/records/19586238
11. Spectral Neighbor Joining for Reconstruction of Latent Tree Models (2021). *SIAM Journal on Mathematics of Data Science*. https://doi.org/10.1137/20M1365715 — https://pmc.ncbi.nlm.nih.gov/articles/PMC8194222/
12. Spectral top-down recovery of latent tree models (2023). *Royal Society Open Science*. https://pmc.ncbi.nlm.nih.gov/articles/PMC10431953/
13. Nesterenko L et al. (2025). Phyloformer: Fast, accurate, and versatile phylogenetic reconstruction with deep neural networks. *Molecular Biology and Evolution*, 42, msaf051. https://doi.org/10.1093/molbev/msaf051
14. Accurate and efficient phylogenetic inference through end-to-end deep learning (2025). NeuralNJ. *Molecular Biology and Evolution*, 42, msaf260. https://doi.org/10.1093/molbev/msaf260
15. Likelihood-free inference of phylogenetic tree posterior distributions. Phyloformer 2 (preprint, 2025). https://arxiv.org/abs/2510.12976
16. PhyloGFN: Phylogenetic inference with generative flow networks (ICLR 2024). https://arxiv.org/abs/2310.08774 — https://github.com/zmy1116/phylogfn
17. Zhang C, Matsen FA IV (2024). A variational approach to Bayesian phylogenetic inference. *Journal of Machine Learning Research*, 25(145), 1–56. https://www.jmlr.org/papers/v25/22-0348.html — https://github.com/zcrabbit/vbpi-torch
18. A topology-marginal composite likelihood via a generalized phylogenetic pruning algorithm (2023). *Algorithms for Molecular Biology*. https://doi.org/10.1186/s13015-023-00235-1
19. Finding high posterior density phylogenies by systematically extending a directed acyclic graph (2025). *Algorithms for Molecular Biology*. https://pmc.ncbi.nlm.nih.gov/articles/PMC11869616/ (published version; see also the 2024 preprint).
20. Scalable near-real-time Bayesian phylogenetics for outbreaks with Delphy (2026). *Nature*. https://doi.org/10.1038/s41586-026-11012-6
21. Dress AWM, Huber KT, Steel M (2012). ‘Lassoing’ a phylogenetic tree I: basic properties, shellings, and covers. *Journal of Mathematical Biology*, 65, 77–105. https://pubmed.ncbi.nlm.nih.gov/21735253/ — https://arxiv.org/abs/1102.0309
22. Truszkowski J, Hao Y, Brown DG (2012). Towards a practical O(n log n) phylogeny algorithm. *Algorithms for Molecular Biology*, 7, 32. https://doi.org/10.1186/1748-7188-7-32 — https://pmc.ncbi.nlm.nih.gov/articles/PMC3561654/
23. Allman ES, Rhodes JA (2008). Phylogenetic ideals and varieties for the general Markov model. *Advances in Applied Mathematics*, 40, 127–148. https://doi.org/10.1016/j.aam.2006.10.002
24. Chifman J, Kubatko L (2014). Quartet inference from SNP data under the coalescent model. *Bioinformatics*, 30, 3317–3324. https://doi.org/10.1093/bioinformatics/btu530 — https://www.asc.ohio-state.edu/kubatko.2/software/SVDquartets/
25. Accelerating Bayesian phylogenetic inference via delayed acceptance sequential Monte Carlo with random forest surrogates (2026 preprint). https://arxiv.org/abs/2605.09506

### Additional foundational and engineering reading

- Felsenstein J (1981). Evolutionary trees from DNA sequences: a maximum likelihood approach. *Journal of Molecular Evolution*, 17, 368–376. https://doi.org/10.1007/BF01734359
- Saitou N, Nei M (1987). The neighbor-joining method: a new method for reconstructing phylogenetic trees. *Molecular Biology and Evolution*, 4, 406–425. https://doi.org/10.1093/oxfordjournals.molbev.a040454
- Atteson K (1999). The performance of neighbor-joining methods of phylogenetic reconstruction. *Algorithmica*, 25, 251–278. https://doi.org/10.1007/PL00008277
- Brown DG, Truszkowski J. Fast error-tolerant quartet phylogeny algorithms. https://arxiv.org/abs/1010.1866
- BEAGLE likelihood library: https://github.com/beagle-dev/beagle-lib
- libpll likelihood library: https://github.com/xflouris/libpll-2
- IQ-TREE / AliSim simulation documentation: https://iqtree.github.io/doc/
- Julia numerical ecosystem: https://julialang.org/ ; https://github.com/JuliaGPU/KernelAbstractions.jl ; https://enzyme.mit.edu/julia/ ; https://lux.csail.mit.edu/

---

## 19. Handoff instructions for the coding agent

Start by reading this report and the target repository, then produce a short inventory of what already exists. Do not overwrite working APIs or duplicate the existing Bayesian inference stack. Implement WP0 and WP1 before developing the adaptive method. For each work package, identify the mathematical contract, create failing correctness tests first, implement the simplest reference version, compare against an independent baseline, then profile and optimize. Keep a dated lab notebook of commands, seeds, results, failed experiments and design choices. Commit reproducible benchmark scripts, not just plots or summary claims. Mark all speculative modules experimental, and do not assert novelty, exactness, posterior validity or speedups without the corresponding evidence. The first milestone is a reproducible sparse-query and likelihood-refinement benchmark demonstrating whether computational acquisition is worth pursuing.
