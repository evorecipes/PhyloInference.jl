# Joint Phylogenetic & Stochastic Epidemic Inference with MGP Priors
Simon Frost


## Overview

**PhyloInference.jl** and **Phylodynamics.jl** cooperate via the `PhyloInferencePhylodynamicsExt` package extension to perform **joint Bayesian phylogenetic reconstruction** under a forward-in-time **Marginal Genealogy Process (MGP)** epidemic prior:

$$p(\mathcal T, \theta_{\text{seq}}, \theta_{\text{epi}}, t_0 \mid D, Y) \propto p(D \mid \mathcal T, \theta_{\text{seq}})\, p_{\text{MGP}}(\mathcal T, Y \mid \theta_{\text{epi}}, t_0)\, p(\theta),$$

where $D$ is a multiple sequence alignment, $\mathcal T$ is a heterochronous dated phylogeny, $Y$ denotes optional epidemiological observations (`CaseCountData` / `RhoSamplePulse`), and $p_{\text{MGP}}$ is evaluated unbiasedly by a Rao–Blackwellized particle filter (`Phylodynamics.run_rb_pf`).

To make joint inference both **exact** and **fast**, `PhyloInference.jl` uses a dual-DAG multi-step **Delayed-Acceptance Pseudo-Marginal MCMC** (`sample_mgp_mcmc`):

1. **PF-free outer conditional block:** pure sequence/clock moves — and for single-deme ($m=1$) untyped MGP models, fixed-height topology moves (`NarrowExchangeOperator`, `WideExchangeOperator`, `FixedNodeHeightSPROperator`) — leave the MGP density strictly invariant and run outside the particle filter.
2. **Stage 1 ($K$ reversible surrogate steps):** a separate working `ModelDAG` executes $K$ strictly reversible MH transitions (`:random`, `:palindromic`, or `:symmetric_sweep`) targeting `PhyloCTMC` plus the fast deterministic Volz structured-coalescent MGP surrogate (`SCMGPSurrogatePrior`, including deterministic `case_data` and `rho_pulses` terms and memoized ODE integration).
3. **Stage 2 (prefix-checkpointed exact PF correction):** a single deterministic seeded particle filter (`pf_loglik_prefix!` with `mode = :exact_jump`) evaluates the Stage-1 endpoint, reusing unchanged prefix snapshots on tree-height moves and accepting with the exact Christen–Fox ratio (in which `PhyloCTMC` and parameter priors cancel completely).

In this vignette we:

1. Construct a heterochronous outbreak phylogeny, simulate a DNA alignment and epidemiological case counts.
2. Run a fast `SCMGPSurrogatePrior` pass and gate surrogate quality with IS² / PSIS Pareto-$\hat k$ diagnostics (`mgp_importance_diagnostics`).
3. Sample two independent exact joint posterior chains using `sample_mgp_mcmc` (dual-DAG delayed acceptance with prefix-checkpointed PF).
4. Inspect convergence and posteriors using `MCMCChains.jl`, `CairoMakie.jl`, and `PairPlots.jl`, comparing the surrogate and exact DA posteriors.
5. Demonstrate exact analytical `LBDPExactPrior` and Anderson (2007) exact-jump MNRM Common Random Numbers (`ExactJumpCRNNoise`).

## Setup

``` julia
using PhyloInference
using Phylodynamics
using Distributions
using MCMCChains
using CairoMakie
using PairPlots
using Random
using Statistics
using Printf

rng = MersenneTwister(2026)
```

## Simulating an Outbreak Genealogy, Alignment, and Case Counts

We build an 8-tip heterochronous outbreak phylogeny on calendar window $[t_0 = 0.0, t_f = 6.0]$ (true origin age $6.0$ before fixed surveillance horizon $t_f = 6.0$, root at $t_{\text{root}} = 1.0$, latest sample at $t = 5.6$), simulate a 400-site DNA alignment under $\text{HKY85}(\kappa = 3.0) + \text{StrictClock}(r = 0.04)$, and pair it with binned Poisson incidence counts.

``` julia
true_nwk = "(((T1:0.7,T2:1.2):0.5,(T3:1.1,T4:1.8):0.7):0.6,((T5:0.9,T6:1.6):0.8,(T7:1.5,T8:2.4):1.4):0.8);"
true_tree = read_newick(true_nwk; rooted = true)
true_tree.max_tip_date = 5.6
for i in 1:ntips(true_tree)
    true_tree.tip_dates[i] = true_tree.max_tip_date - true_tree.node_heights[i]
end

tf_fixed   = 6.0
true_orig  = 6.0
true_kappa = 3.0
true_rate  = 0.04
true_beta  = 1.2
true_gamma = 0.30
true_psi   = 0.15
true_chi   = 0.05
pop_N      = 250.0
freqs      = [0.28, 0.22, 0.24, 0.26]

aln = simulate_alignment(
    true_tree,
    HKY85(true_kappa, freqs),
    400;
    clock = StrictClock(true_rate),
    rng = rng,
)

# Deterministic SIR incidence expectations used to draw synthetic Poisson case counts
sir = make_sir_model()
u0_sir = pack_state(sir, (S = pop_N - 1.0, I = 1.0, R = 0.0))
case_edges = [1.5, 3.0, 4.5, 5.5]
case_counts = [5, 16, 28]
case_data = CaseCountData(
    case_edges, case_counts;
    reporting_rate = 0.5,
    obs_model = :poisson,
    count_role = ROLE_TRANSMISSION,
)

@printf("Tips: %d | Root height: %.3f | Tree length: %.3f | Sites: %d\n",
        ntips(true_tree), root_height(true_tree), tree_length(true_tree), nsites(aln))
```

```
Tips: 8 | Root height: 4.600 | Tree length: 16.000 | Sites: 400
```

## Building the Joint `@phylomodel` with `MGPPrior`

Notice that `orig` is the explicit epidemic origin age before the fixed surveillance horizon `tf = 6.0` (never coupled to `t_root`), and `use_prefix_checkpoint = true` enables exact per-event-seeded prefix checkpointing inside Stage 2:

``` julia
init_tree = copy(true_tree)
# Perturb internal heights slightly so MCMC starts away from the exact truth
for u in (ntips(init_tree) + 1):ntotal_nodes(init_tree)
    lo = maximum(init_tree.node_heights[c] for c in init_tree.children[u])
    hi = init_tree.parent[u] == 0 ? init_tree.node_heights[u] + 0.3 : init_tree.node_heights[init_tree.parent[u]]
    init_tree.node_heights[u] = clamp(init_tree.node_heights[u] * 1.05, lo + 0.05, hi - 0.05)
end
sync_branch_lengths!(init_tree)

dag = @phylomodel begin
    beta  ~ LogNormal(log(1.1), 0.35)
    orig  ~ Uniform(4.8, 7.5)
    kappa ~ LogNormal(log(2.5), 0.40)
    rate  ~ LogNormal(log(0.04), 0.35)
    tree  ~ MGPPrior(
        sir, u0_sir,
        (β = beta, γ = true_gamma, ψ = true_psi, χ = true_chi, pop = pop_N),
        orig;
        tf = tf_fixed,
        Np = 128,
        mode = :exact_jump,
        use_prefix_checkpoint = true,
        case_data = case_data,
    ) => init_tree
    seq   ~ PhyloCTMC(tree, HKY85(kappa, freqs); clock = StrictClock(rate))
    clamp!(seq, aln)
end
```

## Stage 1 Surrogate Run & IS² / PSIS Diagnostics (`mgp_importance_diagnostics`)

Before committing to a full particle-filter run, we run a fast deterministic surrogate chain (`mode = :surrogate`) and evaluate the log-likelihood discrepancy $\Delta_i = \log \hat L_2(x_i, u_i) - \log \tilde p_{\text{SC}}(x_i)$ to estimate $\hat\tau^2$, Kish ESS, and PSIS Pareto $\hat k$:

``` julia
res_surr = sample_mgp_mcmc(
    dag;
    mode = :surrogate,
    n_iter = 1500,
    burnin = 300,
    thin = 3,
    rng = MersenneTwister(101),
)

is_diag = mgp_importance_diagnostics(
    res_surr.posterior, dag;
    max_draws = 80,
    rng = MersenneTwister(102),
)

@printf("Surrogate IS^2 diagnostics: tau^2 = %.3f | ESS = %.1f / %d | Pareto k̂ = %.3f | failed = %d | recommendation = :%s\n",
        is_diag.tau2, is_diag.ess, length(is_diag.deltas), is_diag.pareto_k, is_diag.n_failed, is_diag.recommendation)
```

```
Surrogate IS^2 diagnostics: tau^2 = 0.460 | ESS = 42.2 / 80 | Pareto k̂ = -0.762 | failed = 0 | recommendation = :reweighting_ok
```

## Exact Joint Posterior via Dual-DAG Delayed Acceptance (`sample_mgp_mcmc`)

Now we run two independent chains of exact $K$-step delayed acceptance (`mode = :da`, `K = 5`, fixed-weight random scan) targeting the exact joint posterior under `run_rb_pf(mode = :exact_jump)`:

``` julia
res_da1 = sample_mgp_mcmc(
    dag;
    K = 10,
    scan = :random,
    mode = :da,
    n_iter = 1600,
    burnin = 400,
    thin = 3,
    rng = MersenneTwister(201),
)

res_da2 = sample_mgp_mcmc(
    dag;
    K = 10,
    scan = :random,
    mode = :da,
    n_iter = 1600,
    burnin = 400,
    thin = 3,
    rng = MersenneTwister(202),
)

println("Chain 1: ", res_da1.diagnostics)
println("Chain 2: ", res_da2.diagnostics)
@printf("Chain 1 PF-free outer moves: %d proposed (%d accepted)\n",
        res_da1.diagnostics.free_moves_proposed, res_da1.diagnostics.free_moves_accepted)
```

```
Chain 1: MGPDADiagnostics(mode=:da, K=10, scan=:random, stage2_acc=56.2% (622/1107, skipped=93))
Chain 2: MGPDADiagnostics(mode=:da, K=10, scan=:random, stage2_acc=48.5% (554/1143, skipped=57))
Chain 1 PF-free outer moves: 2400 proposed (44 accepted)
```

## Multi-Chain `MCMCChains` Diagnostics & Visual Comparison

Both `res_da1.posterior` and `res_da2.posterior` are standard `PhyloPosterior` objects and convert directly into `MCMCChains.Chains`:

``` julia
chn_da   = Chains([res_da1.posterior, res_da2.posterior])
chn_surr = Chains(res_surr.posterior)

show(stdout, MIME("text/plain"), summarize(chn_da))
println("\n\n95% HPD intervals (exact DA-PF):")
show(stdout, MIME("text/plain"), hpd(chn_da; alpha = 0.05))
println()
```

```


        parameters      mean       std      mcse   ess_bulk   ess_tail      rh ⋯
            Symbol   Float64   Float64   Float64    Float64    Float64   Float ⋯

              beta    1.2348    0.0997    0.0187    32.7652    23.6777    1.09 ⋯
             kappa    2.6762    0.3633    0.0215   300.8556   251.7908    1.01 ⋯
              orig    5.6146    0.5779    0.2710     5.2104    28.2354    1.31 ⋯
              rate    0.0426    0.0062    0.0020     8.6462    27.0054    1.17 ⋯
       tree.length   14.7750    2.0106    0.7904     7.5708    27.2947    1.21 ⋯
  tree.root_height    4.4306    0.4011    0.1598     7.2316    43.9712    1.22 ⋯

                                                               2 columns omitted


95% HPD intervals (exact DA-PF):
HPD

        parameters     lower     upper
            Symbol   Float64   Float64

              beta    0.9893    1.3970
             kappa    2.0152    3.3859
              orig    4.8018    6.4796
              rate    0.0316    0.0545
       tree.length   11.6023   19.3293
  tree.root_height    3.8179    5.3023
```

### Traceplots and Surrogate vs. Exact DA Posterior Densities

``` julia
iters_da = collect(range(chn_da))
plot_vars = [
    (:beta, "β (transmission rate)", true_beta),
    (:orig, "Origin age (before tf)", true_orig),
    (:kappa, "κ (HKY85 ts/tv)", true_kappa),
    (:rate, "Clock rate (subs/site/yr)", true_rate),
    (Symbol("tree.root_height"), "Root height", root_height(true_tree)),
]
chain_cols = (:royalblue, :darkorange)

fig_diag = Figure(size = (940, 920), fontsize = 11)
for (row, (sym, lbl, truth)) in enumerate(plot_vars)
    ax_tr = Axis(fig_diag[row, 1];
        title = row == 1 ? "Exact DA-PF Multi-Chain Traceplots" : "",
        xlabel = row == length(plot_vars) ? "Outer DA iteration" : "",
        ylabel = lbl,
    )
    ax_dn = Axis(fig_diag[row, 2];
        title = row == 1 ? "Posterior Densities (DA-PF vs. SC Surrogate)" : "",
        xlabel = lbl,
        ylabel = "Density",
    )
    for c in 1:size(chn_da, 3)
        vals = vec(Array(chn_da[:, sym, c]))
        lines!(ax_tr, iters_da, vals; color = (chain_cols[c], 0.8), linewidth = 1.2, label = "DA Chain $c")
        density!(ax_dn, vals; color = (chain_cols[c], 0.22), strokecolor = chain_cols[c], strokewidth = 1.8, label = "DA Chain $c")
    end
    surr_vals = vec(Array(chn_surr[:, sym, 1]))
    density!(ax_dn, surr_vals; color = (:gray45, 0.12), strokecolor = :gray35, strokewidth = 1.6, linestyle = :dash, label = "SC Surrogate")
    hlines!(ax_tr, [truth]; color = :crimson, linestyle = :dash, linewidth = 1.3)
    vlines!(ax_dn, [truth]; color = :crimson, linestyle = :dash, linewidth = 1.3, label = "Truth")
    if row == 1
        axislegend(ax_tr; position = :rt, framevisible = false, labelsize = 9)
        axislegend(ax_dn; position = :rt, framevisible = false, labelsize = 9)
    end
end
fig_diag
```

### Joint Posterior Corner Plot (`PairPlots.jl`)

``` julia
fig_pair = pairplot(
    chn_da => (
        PairPlots.Scatter(color = (:royalblue, 0.25), markersize = 4),
        PairPlots.Contour(color = :navy),
        PairPlots.MarginHist(color = (:royalblue, 0.35)),
        PairPlots.MarginDensity(color = :navy, linewidth = 2),
    ),
    PairPlots.Truth(
        (; beta = true_beta, orig = true_orig, kappa = true_kappa, rate = true_rate,
         Symbol("tree.root_height") => root_height(true_tree));
        label = "True values",
        color = :crimson,
        linewidth = 1.6,
    ),
)
fig_pair
```

## Analytical `LBDPExactPrior` & Exact-Jump MNRM Common Random Numbers

For linear birth–death–sampling models (`λ, μ, ψ, χ` with explicit initial infected count `n0`), `LBDPExactPrior` evaluates the exact analytical MGP log-likelihood with zero Monte Carlo noise — ideal both for production LBDP inference and as a ground-truth oracle for validating particle-filter samplers. For fixed-tree exact-jump CPM proposals, `ExactJumpCRNNoise` couples reaction waiting times via Anderson's (2007) Modified Next Reaction Method:

``` julia
lbdp = make_lbdp_model()
u0_l = pack_state(lbdp, (I = 1.0,))
pv_1 = pack_params(lbdp, (λ = 0.90, μ = 0.30, ψ = 0.20, χ = 0.10))
pv_2 = pack_params(lbdp, (λ = 0.93, μ = 0.30, ψ = 0.20, χ = 0.10))

ll_lbdp = tree_logpdf(LBDPExactPrior(0.90, 0.30, 0.20, 0.10, true_orig; tf = tf_fixed, n0 = 1), true_tree)
mgp_tr  = Phylodynamics.mgp_tree(true_tree; t0 = tf_fixed - true_orig, tf = tf_fixed, root_stem = true)

rng_crn = MersenneTwister(303)
ws_crn = RBParticleFilterWorkspace(lbdp, mgp_tr, 128)
ratios = Float64[]; v1 = Float64[]; v2 = Float64[]
for rep in 1:40
    c1 = ExactJumpCRNNoise(128, length(mgp_tr.events), length(lbdp.reactions); max_jumps = 16, rng = rng_crn)
    c2 = propose_correlated_ssa_noise(c1, 0.98, rng_crn)
    r1 = run_rb_pf(lbdp, mgp_tr, u0_l, pv_1; Np = 128, mode = :exact_jump, ssa_crn = c1, workspace = ws_crn, rng = MersenneTwister(rep))
    r2 = run_rb_pf(lbdp, mgp_tr, u0_l, pv_2; Np = 128, mode = :exact_jump, ssa_crn = c2, workspace = ws_crn, rng = MersenneTwister(rep + 10_000))
    push!(ratios, isfinite(r1.loglik) ? exp(r1.loglik - ll_lbdp) : 0.0)
    if isfinite(r1.loglik) && isfinite(r2.loglik)
        push!(v1, r1.loglik); push!(v2, r2.loglik)
    end
end

@printf("LBDPExactPrior log-density = %.4f\n", ll_lbdp)
@printf("Exact-Jump MNRM CRN: mean(L̂/L) = %.3f ± %.3f | Corr(ρ = 0.98) = %.3f\n",
        mean(ratios), std(ratios) / sqrt(length(ratios)), cor(v1, v2))
```

```
LBDPExactPrior log-density = -24.1695
Exact-Jump MNRM CRN: mean(L̂/L) = 0.873 ± 0.088 | Corr(ρ = 0.98) = 0.488
```
