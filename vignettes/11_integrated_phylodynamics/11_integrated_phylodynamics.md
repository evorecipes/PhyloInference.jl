# Integrated Differentiable Phylodynamics: Warm-Starts, MTBD HMC, Reverse-Mode Adjoints, Infection-Age PDEs & Multi-Fidelity Model Comparison
Simon Frost


## Overview

Version `0.5.0` of **PhyloInference.jl** and `0.4.1` of **Phylodynamics.jl** deepen the `PhyloInferencePhylodynamicsExt` bridge into an end-to-end differentiable phylodynamics platform spanning fast warm-starting, exact analytical/reverse-mode tree gradients, continuum infection-age PDE priors, multi-fidelity marginal likelihoods, and mechanistic structural posterior predictive checks.

In this vignette we walk through five integrated workflows in a single reproducible pipeline:

1. **Unified warm-start (`warmstart_phylodynamics`)**: date an unrooted phylogeny with `treedater_date` / `lsd_date` and obtain an immediate Laplace epidemiological warm-start (`sc_mgp_laplace_fit`).
2. **Differentiable multi-type birth-death (`MTBDPrior`) with exact $O(N)$ tree-HMC gradients**: construct a general 2-deme cross-transmission birth-death prior (`lambda`, `Q`, `mu`, `psi`, `rho`), verify exact analytical post-order/pre-order node-height gradients, sample jointly with `NUTSOperator` + `MCMCChains`, and map posterior expected and stochastic-mapped lineage jumps onto the MCC tree (`posterior_branch_jumps`).
3. **Exact reverse-mode structured-coalescent adjoint (`structured_coalescent_reverse_adjoint!`)**: benchmark exact discrete-time RK4 node-height and demographic trajectory VJPs against chunked `ForwardDiff` up to $N = 150$ tips.
4. **Continuum infection-age PDE coalescent (`InfectionAgeCoalescentPrior`)**: compare differentiable `LogNormal`, `Weibull`, and `Gamma` non-Markovian generation-interval kernels with exact `ForwardDiff` parameter gradients and reverse-mode height gradients.
5. **Multi-fidelity thermodynamic Bayes factors (`multifidelity_marginal_likelihood`, `log_bayes_factor`) & structural tree PPC (`structural_tree_ppc`, `MomentCoalescentPrior`)**: bridge reference-normalized surrogate stepping-stone evidence to exact particle-filter evidence via `:is2_psis` and `:annealed_pf`, and check tree-shape goodness-of-fit with multi-time Mahalanobis $z$-scores and Newman cherry assortativity.

## Setup

``` julia
using PhyloInference
using Phylodynamics
using Distributions
using ForwardDiff
using LinearAlgebra
using MCMCChains
using CairoMakie
using Printf
using Random
using Statistics

rng = MersenneTwister(2026)
```

## 1. Unified Warm-Start: Molecular Clock Dating + Epidemiological Laplace Fit

We start with a 12-tip heterochronous outbreak phylogeny spanning $t \in [0, 6]$ across two demes (`"D1"`, `"D2"`), simulate a 400-site DNA alignment under $\text{HKY85}(\kappa = 3.0) + \text{StrictClock}(r = 0.04)$, and run `warmstart_phylodynamics` directly from an unrooted tree topology and tip sampling dates.

``` julia
true_nwk = "((((T1:0.5,T2:0.9):0.6,(T3:0.8,T4:1.3):0.5):0.7,((T5:0.6,T6:1.1):0.7,(T7:1.0,T8:1.5):0.6):0.8):0.9,((T9:0.9,T10:1.4):1.1,(T11:1.2,T12:1.9):0.9):1.1);"
true_tree = read_newick(true_nwk; rooted = true)
true_tree.max_tip_date = 6.0
for i in 1:ntips(true_tree)
    true_tree.tip_dates[i] = true_tree.max_tip_date - true_tree.node_heights[i]
end

tip_states = [1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2]
demes = ["D1", "D2"]
for i in 1:ntips(true_tree)
    true_tree.node_metadata[i]["type"] = demes[tip_states[i]]
end

aln = simulate_alignment(
    true_tree,
    HKY85(3.0, [0.28, 0.22, 0.24, 0.26]),
    400;
    clock = StrictClock(0.04),
    rng = rng,
)

# Start from an unrooted tree with branch lengths proportional to substitutions
ut_init = read_newick(write_newick(true_tree); rooted = false)
ut_init.branch_length .*= 0.04

ws = warmstart_phylodynamics(
    ut_init,
    true_tree.tip_dates;
    method = :treedater,
    seq_length = nsites(aln),
)

@printf("True root height     : %.3f\n", root_height(true_tree))
@printf("Warmstart root height: %.3f\n", root_height(ws.timetree))
@printf("True clock rate      : %.4f subs/site/time\n", 0.04)
@printf("Warmstart clock rate : %.4f subs/site/time\n", ws.clock_rate)
```

```
True root height     : 3.900
Warmstart root height: 3.900
True clock rate      : 0.0400 subs/site/time
Warmstart clock rate : 0.0400 subs/site/time
```

## 2. Differentiable `MTBDPrior`, Exact $O(N)$ Height Gradients & Posterior Branch Jumps

`MTBDPrior` models a general multi-type birth-death-sampling process with an arbitrary cross-deme transmission matrix $\Lambda = [\lambda_{ij}]$, migration generator $Q$, removal rates $\mu$, serial sampling rates $\psi$, and contemporaneous sampling fractions $\rho$. Both `MTBDPrior` and `SAASIPrior` implement exact $O(N)$ post-order + pre-order analytical adjoint node-height gradients (`supports_tree_hmc = true`) alongside full `ForwardDiff` parameter differentiation (`supports_ad_params = true`).

``` julia
Q_mtbd = [-0.20 0.20; 0.30 -0.30]
lam_mtbd = [1.25 0.22; 0.14 0.95]
mu_mtbd = [0.45, 0.40]
psi_mtbd = [0.18, 0.15]
rho_mtbd = [0.05, 0.05]

p_mtbd = MTBDPrior(
    demes, lam_mtbd, Q_mtbd, mu_mtbd, psi_mtbd;
    rho = rho_mtbd, tip_states = tip_states, condition_survival = true,
)

# Verify exact O(N) analytical node-height gradient against central finite differences
nt = ntips(true_tree)
ntot = ntotal_nodes(true_tree)
gh_analytic = zeros(Float64, ntot)
ll_mtbd = tree_logpdf_and_height_gradient!(gh_analytic, p_mtbd, true_tree)

eps_fd = 1e-6
gh_fd = zeros(Float64, ntot)
for u in (nt + 1):ntot
    tr_p = copy(true_tree); tr_p.node_heights[u] += eps_fd; sync_branch_lengths!(tr_p)
    tr_m = copy(true_tree); tr_m.node_heights[u] -= eps_fd; sync_branch_lengths!(tr_m)
    gh_fd[u] = (tree_logpdf(p_mtbd, tr_p) - tree_logpdf(p_mtbd, tr_m)) / (2 * eps_fd)
end
max_h_err = maximum(abs.(gh_analytic[(nt + 1):end] .- gh_fd[(nt + 1):end]))

# Verify ForwardDiff parameter gradient w.r.t. within-deme birth rate lambda[1,1]
g_lam11 = ForwardDiff.derivative(
    x -> tree_logpdf(
        MTBDPrior(demes, [x 0.22; 0.14 0.95], Q_mtbd, mu_mtbd, psi_mtbd;
                  rho = rho_mtbd, tip_states = tip_states, condition_survival = true),
        true_tree,
    ),
    1.25,
)

@printf("MTBDPrior log-density          : %.4f\n", ll_mtbd)
@printf("Max |O(N) analytic - FD| grad  : %.3e\n", max_h_err)
@printf("d log p / d lambda[1,1] (AD)   : %.4f\n", g_lam11)
```

```
MTBDPrior log-density          : -35.1790
Max |O(N) analytic - FD| grad  : 1.020e-08
d log p / d lambda[1,1] (AD)   : -1.4627
```

Now we run a short joint Bayesian MCMC over both `lambda1` and `tree` node heights using `NUTSOperator` (which automatically leverages our $O(N)$ MTBD height gradients), summarize with `MCMCChains`, and compute posterior Van Loan expected lineage jumps and Hobolth–Stone stochastic maps onto the MCC tree via `posterior_branch_jumps`.

``` julia
dag_mtbd = @phylomodel begin
    lam1 ~ LogNormal(log(1.2), 0.35)
    lam2 ~ LogNormal(log(0.95), 0.35)
    rate ~ LogNormal(log(0.04), 0.35)
    tree ~ MTBDPrior(
        demes, [lam1 0.22; 0.14 lam2], Q_mtbd, mu_mtbd, psi_mtbd;
        rho = rho_mtbd, tip_states = tip_states, condition_survival = true,
    ) => copy(true_tree)
    seq ~ PhyloCTMC(tree, HKY85(3.0, [0.28, 0.22, 0.24, 0.26]); clock = StrictClock(rate))
end
set_value!(dag_mtbd, :lam1, 1.2)
set_value!(dag_mtbd, :lam2, 0.95)
set_value!(dag_mtbd, :rate, 0.04)
clamp!(dag_mtbd, :seq, aln)
evaluate!(dag_mtbd; force_full = true)

post_mtbd = sample_mcmc(
    dag_mtbd;
    n_iter = 250,
    burnin = 80,
    thin = 2,
    continuous_sampler = :NUTS,
    include_topology = false,
    rng = MersenneTwister(2027),
)

chn_mtbd = Chains(post_mtbd)
@printf("MTBD joint NUTS draws: %d | lam1 = %.3f ± %.3f | lam2 = %.3f ± %.3f | rate = %.4f ± %.4f\n",
        size(chn_mtbd, 1),
        mean(Array(chn_mtbd[:lam1])), std(Array(chn_mtbd[:lam1])),
        mean(Array(chn_mtbd[:lam2])), std(Array(chn_mtbd[:lam2])),
        mean(Array(chn_mtbd[:rate])), std(Array(chn_mtbd[:rate])))

# Map posterior Van Loan expected jumps & Hobolth-Stone stochastic maps onto the posterior & MCC tree
F_eq = [18.0 2.5; 1.8 14.0]
G_eq = [0.0 3.0; 4.2 0.0]
Y_eq = [30.0, 22.0]
tfgy_2d = TFGY(
    [6.0, 0.0], [F_eq, F_eq], [G_eq, G_eq], [Y_eq, Y_eq],
    [[0.0, 0.0], [0.0, 0.0]], demes,
)

jumps = posterior_branch_jumps(
    post_mtbd, tfgy_2d;
    tip_states = tip_states,
    likelihood = :SC,
    max_draws = 25,
    n_stochastic_maps = 4,
    rng = MersenneTwister(2028),
)

@printf("Posterior expected jumps D1 -> D2: %.2f ± %.2f\n",
        jumps.total_jumps_mean[1, 2], jumps.total_jumps_sd[1, 2])
@printf("Posterior expected jumps D2 -> D1: %.2f ± %.2f\n",
        jumps.total_jumps_mean[2, 1], jumps.total_jumps_sd[2, 1])
@printf("Posterior root state probs [D1, D2]: [%.3f, %.3f]\n",
        jumps.root_probs_mean[1], jumps.root_probs_mean[2])
@printf("Stochastic map draws collected     : %d\n", length(jumps.stochastic_map_draws))
```

```
MTBD joint NUTS draws: 85 | lam1 = 1.285 ± 0.270 | lam2 = 1.188 ± 0.356 | rate = 0.0511 ± 0.0068
Posterior expected jumps D1 -> D2: 1.76 ± 0.14
Posterior expected jumps D2 -> D1: 1.84 ± 0.14
Posterior root state probs [D1, D2]: [0.470, 0.530]
Stochastic map draws collected     : 88
```

## 3. Exact Reverse-Mode Structured-Coalescent Adjoint Scaling

Previously, computing structured-coalescent node-height gradients for tree-HMC via chunked `ForwardDiff` incurred an extra $O(N / C)$ sweep multiplier over all internal heights (scaling cubically in $N$ for contemporaneous trees). `structured_coalescent_reverse_adjoint!` differentiates the discrete RK4 structured-coalescent integrator in reverse mode in a single forward + backward sweep (supporting `:PL2`, `:MASCOT`, `:SC`, and `:PL1`, plus independent demographic trajectory grid VJPs `traj_F_bar`, `traj_G_bar`, `traj_Y_bar`).

``` julia
ns_bench = [20, 50, 100, 150]
ms_adj_vec = Float64[]
ms_fd_vec = Float64[]
err_vec = Float64[]

for nt_b in ns_bench
    r_b = MersenneTwister(5000 + nt_b)
    D_b = zeros(nt_b, nt_b)
    for i in 1:nt_b, j in (i + 1):nt_b
        D_b[i, j] = D_b[j, i] = 0.25 + 2.0 * rand(r_b)
    end
    tr_b = upgma(D_b, ["T$i" for i in 1:nt_b])
    m_b = 3
    S_b = zeros(Float64, nt_b, m_b)
    for i in 1:nt_b; S_b[i, mod1(i, m_b)] = 1.0; end

    rh_b = root_height(tr_b)
    ts_b = collect(range(0.0, rh_b + 1.5; length = 40))
    Im3 = Matrix{Float64}(I, m_b, m_b)
    Off3 = ones(m_b, m_b) .- Im3
    traj_b = DemographicTrajectory(
        ts_b,
        [Im3 .* (1.8 + 0.2 * sin(t)) .+ 0.08 .* Off3 for t in ts_b],
        [0.15 .* Off3 for _ in ts_b],
        [[40.0 + 8.0 * cos(0.5 * t), 35.0, 30.0] for t in ts_b],
    )

    h_tips_b = tr_b.node_heights[1:nt_b]
    h_int_b = tr_b.node_heights[(nt_b + 1):(2 * nt_b - 1)]
    f_fd_b(hi) = structured_coalescent_logpdf(
        vcat(eltype(hi).(h_tips_b), hi), tr_b, S_b, traj_b;
        likelihood = :PL2, min_substeps = 2,
    )

    g_adj_b = zeros(Float64, 2 * nt_b - 1)
    structured_coalescent_reverse_adjoint!(g_adj_b, tr_b, S_b, traj_b; likelihood = :PL2, min_substeps = 2)
    g_fd_b = ForwardDiff.gradient(f_fd_b, h_int_b)
    push!(err_vec, maximum(abs.(g_adj_b[(nt_b + 1):end] .- g_fd_b)))

    nrep_a = nt_b <= 50 ? 60 : 20
    t_a = @elapsed for _ in 1:nrep_a
        fill!(g_adj_b, 0.0)
        structured_coalescent_reverse_adjoint!(g_adj_b, tr_b, S_b, traj_b; likelihood = :PL2, min_substeps = 2)
    end
    nrep_f = nt_b <= 50 ? 10 : 3
    t_f = @elapsed for _ in 1:nrep_f
        ForwardDiff.gradient(f_fd_b, h_int_b)
    end
    push!(ms_adj_vec, 1000.0 * t_a / nrep_a)
    push!(ms_fd_vec, 1000.0 * t_f / nrep_f)
end

println("Tips (N) | Adjoint (ms) | ForwardDiff (ms) | Speedup | Max |grad err|")
println("---------|--------------|------------------|---------|---------------")
for k in eachindex(ns_bench)
    @printf("%8d | %12.3f | %16.3f | %6.1fx | %13.2e\n",
            ns_bench[k], ms_adj_vec[k], ms_fd_vec[k], ms_fd_vec[k] / ms_adj_vec[k], err_vec[k])
end
```

```
Tips (N) | Adjoint (ms) | ForwardDiff (ms) | Speedup | Max |grad err|
---------|--------------|------------------|---------|---------------
      20 |        0.152 |            0.232 |    1.5x |      3.53e-15
      50 |        0.410 |            2.745 |    6.7x |      5.19e-15
     100 |        1.563 |           19.587 |   12.5x |      1.10e-14
     150 |        4.591 |           74.382 |   16.2x |      1.24e-14
```

``` julia
fig1 = Figure(size = (920, 360))
ax1 = Axis(
    fig1[1, 1];
    title = "Structured-Coalescent Height Gradient Scaling (m = 3)",
    xlabel = "Number of tips (N)",
    ylabel = "Time per gradient (ms)",
    yscale = log10,
)
lines!(ax1, ns_bench, ms_fd_vec; color = :firebrick, linewidth = 2.5, label = "Chunked ForwardDiff")
scatter!(ax1, ns_bench, ms_fd_vec; color = :firebrick, markersize = 8)
lines!(ax1, ns_bench, ms_adj_vec; color = :steelblue, linewidth = 2.5, label = "Reverse-Mode Adjoint")
scatter!(ax1, ns_bench, ms_adj_vec; color = :steelblue, markersize = 8)
axislegend(ax1; position = :lt)

ax2 = Axis(
    fig1[1, 2];
    title = "MTBD Joint NUTS Posterior (lam1 vs lam2)",
    xlabel = "λ₁₁ (Deme 1 birth rate)",
    ylabel = "λ₂₂ (Deme 2 birth rate)",
)
scatter!(ax2, vec(Array(chn_mtbd[:lam1])), vec(Array(chn_mtbd[:lam2]));
         color = (:steelblue, 0.55), markersize = 7, label = "NUTS draws")
scatter!(ax2, [1.25], [0.95]; color = :firebrick, marker = :star5, markersize = 15, label = "True (1.25, 0.95)")
axislegend(ax2; position = :rt)
fig1
```

## 4. Differentiable Continuum Infection-Age PDE Coalescent (`InfectionAgeCoalescentPrior`)

Standard Markovian compartmental models assume exponentially distributed infectious periods ($\text{CV}^2 = 1$). `InfectionAgeCoalescentPrior` solves the continuum McKendrick–von Foerster infection-age PDE via `solve_infection_age_tfgy` using `ForwardDiff.Dual`-generic infectiousness kernels (`kernel_lognormal`, `kernel_weibull`, `kernel_gamma`), providing exact parameter gradients with respect to $(\beta_0, \bar{\tau}, \text{CV}^2)$ and exact $O(N)$ tree-height gradients.

``` julia
beta_grid = collect(range(1.2, 2.6; length = 15))
kernels = [
    ("LogNormal (CV²=0.4)", kernel_lognormal, :steelblue),
    ("Weibull (CV²=0.4)", kernel_weibull, :darkorange),
    ("Gamma (CV²=0.4)", kernel_gamma, :seagreen),
]

ll_profiles = Dict{String, Vector{Float64}}()
println("Kernel               | ll(β₀=1.8) | ∂ll/∂β₀    | ∂ll/∂mean  | ∂ll/∂CV²")
println("---------------------|------------|------------|------------|----------")
for (label, kfn, _) in kernels
    f_ia(v) = tree_logpdf(
        InfectionAgeCoalescentPrior(
            kfn(v[2], v[3]), v[1], 2000.0;
            I0 = 5.0, t0 = 0.0, h = 0.1, n_age_bins = 2, res = 80, likelihood = :SC,
        ),
        true_tree,
    )
    ll0 = f_ia([1.8, 1.5, 0.4])
    g0 = ForwardDiff.gradient(f_ia, [1.8, 1.5, 0.4])
    @printf("%-20s | %10.3f | %10.4f | %10.4f | %9.4f\n", label, ll0, g0[1], g0[2], g0[3])
    ll_profiles[label] = [f_ia([b, 1.5, 0.4]) for b in beta_grid]
end

fig2 = Figure(size = (720, 360))
ax_ia = Axis(
    fig2[1, 1];
    title = "Continuum Infection-Age PDE Coalescent Profile Likelihood",
    xlabel = "Transmission rate β₀",
    ylabel = "Log coalescent density",
)
for (label, _, col) in kernels
    lines!(ax_ia, beta_grid, ll_profiles[label]; color = col, linewidth = 2.5, label = label)
end
axislegend(ax_ia; position = :rb)
fig2
```

```
Kernel               | ll(β₀=1.8) | ∂ll/∂β₀    | ∂ll/∂mean  | ∂ll/∂CV²
---------------------|------------|------------|------------|----------
LogNormal (CV²=0.4)  |    -59.776 |   -32.8255 |   -18.1644 |   13.1279
Weibull (CV²=0.4)    |    -57.642 |   -32.2932 |   -17.1874 |   18.3721
Gamma (CV²=0.4)      |    -58.392 |   -32.5286 |   -17.6123 |   18.2773
```

## 5. Multi-Fidelity Thermodynamic Evidence & Structural Tree PPC

### Multi-Fidelity Marginal Likelihoods (`multifidelity_marginal_likelihood`)

Direct thermodynamic integration over particle-filter targets is expensive because each power-posterior stone requires exact PF evaluations. `multifidelity_marginal_likelihood` decomposes the marginal likelihood into:

$$\log Z_{\text{exact}} = \underbrace{\log Z_{\text{surr}}}_{\text{fast deterministic stepping-stone}} + \underbrace{\log \mathbb{E}_{\pi_{\text{surr}}}\!\left[\frac{\hat{p}_{\text{MGP}}(\mathcal{T} \mid \theta)}{p_{\text{surr}}(\mathcal{T} \mid \theta)}\right]}_{\text{exact PF bridge } (:is2\_psis \text{ or } :annealed\_pf)}.$$

We compare two linear birth-death-sampling hypotheses ($H_1$: moderate turnover $\mu = 0.4$ vs. $H_2$: rapid turnover $\mu = 1.1$) and compute the exact multi-fidelity `log_bayes_factor`.

``` julia
lbdp = make_lbdp_model()
function build_lbdp_dag(mu_fixed::Float64)
    dag = @phylomodel begin
        lam ~ LogNormal(log(1.2), 0.30)
        tree ~ MGPPrior(
            lbdp, (I = 2.0,), (λ = lam, μ = mu_fixed, ψ = 0.15, χ = 0.25), 6.8;
            tf = 6.8, exact_oracle = :lbdp, n0 = 2, warn_bk = false,
        ) => copy(true_tree)
        seq ~ PhyloCTMC(tree, HKY85(3.0, [0.28, 0.22, 0.24, 0.26]); clock = StrictClock(0.04))
    end
    set_value!(dag, :lam, 1.2)
    clamp!(dag, :seq, aln)
    evaluate!(dag; force_full = true)
    return dag
end

dag_h1 = build_lbdp_dag(0.4)
dag_h2 = build_lbdp_dag(1.1)

ref_q = ConstantCoalescentPrior(1.0)
mf_h1_is = multifidelity_marginal_likelihood(
    dag_h1;
    n_stones = 4, burnin_global = 15, burnin_stone = 20, n_iter_stone = 40,
    bridge_method = :is2_psis, max_is_draws = 25,
    reference_tree_prior = ref_q,
    include_topology = false, n_boot = 40, rng = MersenneTwister(701),
)
mf_h1_ann = multifidelity_marginal_likelihood(
    dag_h1;
    n_stones = 4, burnin_global = 15, burnin_stone = 20, n_iter_stone = 40,
    bridge_method = :annealed_pf, n_bridge_stones = 4,
    burnin_bridge = 25, n_iter_bridge = 40, K_da = 2,
    reference_tree_prior = ref_q,
    include_topology = false, n_boot = 40, rng = MersenneTwister(702),
)
mf_h2_is = multifidelity_marginal_likelihood(
    dag_h2;
    n_stones = 4, burnin_global = 15, burnin_stone = 20, n_iter_stone = 40,
    bridge_method = :is2_psis, max_is_draws = 25,
    reference_tree_prior = ref_q,
    include_topology = false, n_boot = 40, rng = MersenneTwister(703),
)

lbf_12 = log_bayes_factor(mf_h1_is, mf_h2_is)

@printf("H1 (μ=0.4, :is2_psis)    : log Z_surr = %.2f | log bridge = %+.2f | log Z_exact = %.2f ± %.2f (k̂ = %.2f)\n",
        mf_h1_is.log_z_surr, mf_h1_is.log_bridge, mf_h1_is.log_z_exact, mf_h1_is.se_exact, mf_h1_is.pareto_k)
@printf("H1 (μ=0.4, :annealed_pf) : log Z_surr = %.2f | log bridge = %+.2f | log Z_exact = %.2f ± %.2f\n",
        mf_h1_ann.log_z_surr, mf_h1_ann.log_bridge, mf_h1_ann.log_z_exact, mf_h1_ann.se_exact)
@printf("H2 (μ=1.1, :is2_psis)    : log Z_surr = %.2f | log bridge = %+.2f | log Z_exact = %.2f ± %.2f (k̂ = %.2f)\n",
        mf_h2_is.log_z_surr, mf_h2_is.log_bridge, mf_h2_is.log_z_exact, mf_h2_is.se_exact, mf_h2_is.pareto_k)
@printf("log Bayes Factor (H1 vs H2): %+.2f\n", lbf_12)
```

```
H1 (μ=0.4, :is2_psis)    : log Z_surr = -2112.20 | log bridge = -0.91 | log Z_exact = -2113.10 ± 1.50 (k̂ = -0.45)
H1 (μ=0.4, :annealed_pf) : log Z_surr = -2105.44 | log bridge = -0.43 | log Z_exact = -2105.87 ± 1.82
H2 (μ=1.1, :is2_psis)    : log Z_surr = -2125.33 | log bridge = -0.06 | log Z_exact = -2125.39 ± 7.17 (k̂ = -0.59)
log Bayes Factor (H1 vs H2): +12.29
```

### Structural Tree Posterior Predictive Check (`structural_tree_ppc`) & $O(1)$-in-$N$ `MomentCoalescentPrior`

Finally, we check mechanistic tree-shape goodness-of-fit via `structural_tree_ppc` (multi-time Mahalanobis statistic across lineage counts `A_tot`, branch lengths `B_tot`, and cherry counts `C_tot`, plus Newman cherry assortativity) and verify `ForwardDiff` differentiation of the $O(1)$-in-$N$ `MomentCoalescentPrior`.

``` julia
ppc = structural_tree_ppc(true_tree, tfgy_2d; tip_states = tip_states, closure = :NB2)

# O(1)-in-N MomentCoalescentPrior ForwardDiff derivative w.r.t. Deme 1 effective size
function moment_ll(Ne1)
    T = typeof(Ne1)
    Fm = T[0.6 * Ne1 T(2.5); T(1.8) T(14.0)]
    Gm = T[zero(T) T(3.0); T(4.2) zero(T)]
    Ym = T[Ne1, T(22.0)]
    tf = TFGY{T}([6.0, 0.0], [Fm, Fm], [Gm, Gm], [Ym, Ym], [zeros(T, 2), zeros(T, 2)], demes)
    return tree_logpdf(MomentCoalescentPrior(tf; tip_states = tip_states, closure = :NB2, npoints = 51), true_tree)
end
ll_mom = moment_ll(30.0)
g_mom = ForwardDiff.derivative(moment_ll, 30.0)

@printf("Structural PPC Mahalanobis χ² = %.2f (df = %d, p = %.3f)\n",
        ppc.stat_mean, ppc.df, ppc.pvalue_mean)
@printf("Observed cherry assortativity r = %.3f (predicted = %.3f ± %.3f, z = %.2f)\n",
        ppc.obs_assortativity, ppc.pred_assortativity_mean, ppc.pred_assortativity_sd, ppc.assortativity_z)
@printf("MomentCoalescentPrior(Ne1=30): ll = %.3f, d(ll)/d(Ne1) = %.4f\n", ll_mom, g_mom)

fig3 = Figure(size = (920, 360))
ax_bf = Axis(
    fig3[1, 1];
    title = "Multi-Fidelity Log Marginal Likelihoods",
    xticks = (1:3, ["H1 (:is2_psis)", "H1 (:annealed_pf)", "H2 (:is2_psis)"]),
    ylabel = "log Z_exact",
)
vals_z = [mf_h1_is.log_z_exact, mf_h1_ann.log_z_exact, mf_h2_is.log_z_exact]
errs_z = [mf_h1_is.se_exact, mf_h1_ann.se_exact, mf_h2_is.se_exact]
barplot!(ax_bf, 1:3, vals_z; color = [:steelblue, :teal, :coral])
errorbars!(ax_bf, 1:3, vals_z, errs_z; color = :black, whiskerwidth = 10)

ax_z = Axis(
    fig3[1, 2];
    title = "Structural Tree PPC Standardized Residuals (z)",
    ylabel = "z-score",
    xticks = (1:length(ppc.names), ppc.names),
    xticklabelrotation = pi / 4,
)
hlines!(ax_z, [0.0]; color = :black, linestyle = :solid)
hlines!(ax_z, [-1.96, 1.96]; color = :gray, linestyle = :dash)
barplot!(ax_z, 1:length(ppc.z_scores_mean), ppc.z_scores_mean; color = :steelblue)
fig3
```

```
Structural PPC Mahalanobis χ² = 65.80 (df = 12, p = 0.000)
Observed cherry assortativity r = 1.000 (predicted = 0.143 ± 0.598, z = 1.43)
MomentCoalescentPrior(Ne1=30): ll = -32.911, d(ll)/d(Ne1) = -0.4701
```

## Summary

- **`warmstart_phylodynamics`** links fast molecular-clock dating (`treedater_date` / `lsd_date`) and Laplace epidemiological initialization directly to `TimeTree`.
- **`MTBDPrior` / `SAASIPrior`** and **`structured_coalescent_reverse_adjoint!`** deliver exact analytical/reverse-mode tree-height gradients (over $15\times$ faster than chunked `ForwardDiff` at $N = 150$) enabling efficient joint tree-HMC (`NUTSOperator`) and posterior Van Loan / Hobolth–Stone lineage jump mapping (`posterior_branch_jumps`).
- **`InfectionAgeCoalescentPrior`** brings non-Markovian continuum generation-interval PDEs into the same `ForwardDiff` + reverse-mode gradient ecosystem.
- **`multifidelity_marginal_likelihood`**, **`MomentCoalescentPrior`**, and **`structural_tree_ppc`** close the Bayesian workflow with exact multi-fidelity Bayes factors and mechanistic tree-shape model checking.
