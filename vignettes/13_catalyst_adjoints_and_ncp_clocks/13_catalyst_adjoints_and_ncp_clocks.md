# Symbolic Catalyst Reaction-Network Adjoints, Non-Centered Relaxed Clocks & Crown-Conditioned Skyline MTBD
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [1. Symbolic Catalyst `@reaction_network` with Single-Pass
  `ODESCAdjoint`
  NUTS](#1-symbolic-catalyst-reaction_network-with-single-pass-odescadjoint-nuts)
- [2. Automatic Non-Centered Parameterization (NCP) for Relaxed Clocks
  in
  `NUTSOperator`](#2-automatic-non-centered-parameterization-ncp-for-relaxed-clocks-in-nutsoperator)
- [3. Smooth Skyline `MTBDPrior` with Crown-Split Survival
  Conditioning + NCP Relaxed
  Clock](#3-smooth-skyline-mtbdprior-with-crown-split-survival-conditioning--ncp-relaxed-clock)

## Overview

Releases **`PhyloInference v0.5.5`** and **`Phylodynamics v0.4.6`**
introduce three major differentiable-phylodynamics capabilities:

1.  **Symbolic `Catalyst.jl` `@reaction_network` → Single-Pass Discrete
    RK4 Reverse Adjoint (`ReactionNetworkCoalescentPrior` /
    `ODESCAdjoint`)**: Write any nonlinear compartmental epidemic model
    symbolically as a Catalyst `@reaction_network`;
    `compile_reaction_network_ode` compiles it into
    zero-symbolic-overhead `ForwardDiff.Dual`-compatible
    `(ode_rhs!, fgy_fn)` kernels, and `ODESCAdjoint` backpropagates
    through both the structured coalescent and all four RK4 stages in a
    single reverse pass—matching exact `ForwardDiff` to $\sim 10^{-14}$
    with $O(N)$ scaling.
2.  **Automatic Non-Centered Parameterization (NCP) for Relaxed
    Molecular Clocks (`ncp_branch_rates = true`)**: Hierarchical
    `BranchRatePrior{<:LogNormal}` nodes inside
    `ContinuousBlockLogDensity` and `NUTSOperator` automatically
    reparameterize to standard-normal coordinates
    $z_u = (\log r_u - \mu)/\sigma$, achieving exact analytical
    cancellation of the prior + Jacobian
    ($\log p(r_u \mid \mu, \sigma) + \log|\partial r_u/\partial z_u| = -\tfrac{1}{2}\log(2\pi) - \tfrac{1}{2} z_u^2$),
    true $O(N)$ analytical branch-rate gradients, and eliminating the
    centered Neal funnel on `(mean_r, sd_r, branch_rates)`—delivering a
    `6.4×` `Min ESS/s` speedup (`18×` on `mean_r`, `6.9×` on `sd_r`) on
    the 303-dim Ebola Makona (`N=100`, 18,996 bp) UCLN benchmark.
3.  **Dimensionless MTBD Stiffness Guards & Explicit Crown-Split
    Survival Conditioning (`condition_crown_survival = true`)**:
    Time-unit-invariant stiffness guards and exact single-pass
    reverse-mode adjoints for two-daughter crown survival conditioning
    across constant and smooth Skyline `MTBDPrior`, jointly coupled with
    NCP relaxed molecular clocks.

## Setup

``` julia
using PhyloInference
using Phylodynamics
using Phylodynamics.Catalyst
using Distributions
using ForwardDiff
using LinearAlgebra
using MCMCChains
using CairoMakie
using Printf
using Random
using Statistics

const LDP = PhyloInference.LogDensityProblems
rng = MersenneTwister(20261227)

function make_hetero_tree(nt::Int; seed::Int = 42, target_rh::Float64 = 1.4, max_date::Float64 = 2.0)
    r = MersenneTwister(seed)
    labels = ["T$i" for i in 1:nt]
    D = zeros(nt, nt)
    for i in 1:nt, j in (i+1):nt
        d = 0.15 + 0.85 * rand(r)
        D[i, j] = D[j, i] = d
    end
    u_tree = upgma(D, labels)
    h = copy(u_tree.node_heights) .* (target_rh / maximum(u_tree.node_heights))
    for i in 1:nt
        par = u_tree.parent[i]
        h[i] = max(0.0, rand(r) * 0.25 * (h[par] - h[i]))
    end
    h .-= minimum(h[1:nt])
    tdates = [max_date - h[i] for i in 1:nt]
    tt = TimeTree(
        nt, u_tree.ninternal, copy(u_tree.tip_labels),
        copy(u_tree.parent), [copy(c) for c in u_tree.children],
        tdates, max_date, h, zeros(length(h)),
        [Dict{String, Any}() for _ in 1:length(h)], trues(length(h))
    )
    sync_branch_lengths!(tt)
    return tt
end
```

    make_hetero_tree (generic function with 1 method)

## 1. Symbolic Catalyst `@reaction_network` with Single-Pass `ODESCAdjoint` NUTS

Consider a two-host zoonotic spillover SIR system with
reservoir-to-reservoir transmission ($\beta_1$), human-to-human
transmission ($\beta_2$), unidirectional animal-to-human spillover
($\varepsilon_{\text{sp}}$), and host-specific recoveries
($\gamma_1, \gamma_2$):

$$\begin{aligned}
S_1 + I_1 &\xrightarrow{\beta_1} 2 I_1, & S_2 + I_2 &\xrightarrow{\beta_2} 2 I_2, & S_2 + I_1 &\xrightarrow{\varepsilon_{\text{sp}}} I_1 + I_2, \\
I_1 &\xrightarrow{\gamma_1} R_1, & I_2 &\xrightarrow{\gamma_2} R_2.
\end{aligned}$$

Passing the symbolic `Catalyst.ReactionSystem` directly to
`ReactionNetworkCoalescentPrior` inside `@phylomodel` automatically
compiles the stoichiometry and mass-action rate laws once, caches the
compiled kernels, and activates `ODESCAdjoint` for single-pass
reverse-mode differentiation through both the Volz/MASCOT structured
coalescent and the 4-stage RK4 demographic integrator.

``` julia
rn_spillover = @reaction_network begin
    beta1,  S1 + I1 --> 2I1
    beta2,  S2 + I2 --> 2I2
    eps_sp, S2 + I1 --> I1 + I2
    gamma1, I1 --> R1
    gamma2, I2 --> R2
end

sp_all = Catalyst.species(rn_spillover)
find_sp(nm::String) = sp_all[findfirst(s -> startswith(string(s), nm * "(") || string(s) == nm, sp_all)]
inf_sp = [find_sp("I1"), find_sp("I2")]

compiled = compile_reaction_network_ode(rn_spillover, inf_sp)
println("Compiled species : ", compiled.species_names)
println("Compiled params  : ", compiled.param_names)
println("Infected demes   : ", compiled.demes)

u0_map = Dict(:S1 => 990.0, :I1 => 10.0, :S2 => 1000.0, :I2 => 1.0, :R1 => 0.0, :R2 => 0.0)
u0_vec = Float64[u0_map[s] for s in compiled.species_names]

# Build a 20-tip heterochronous 2-host tree and simulate a 600 bp HKY85 alignment
nt_rn = 20
tr_rn = make_hetero_tree(nt_rn; seed = 42, target_rh = 1.4, max_date = 2.0)
ts_rn = Int[isodd(i) ? 1 : 2 for i in 1:nt_rn]
aln_rn = simulate_alignment(tr_rn, HKY85(4.0, [0.25, 0.25, 0.25, 0.25]), 600;
                            clock = StrictClock(0.05), rng = MersenneTwister(42))

dag_rn = @phylomodel begin
    kappa  ~ LogNormal(log(4.0), 0.5)
    rate   ~ LogNormal(log(0.05), 0.5)
    beta1  ~ LogNormal(log(0.0045), 0.4)
    beta2  ~ LogNormal(log(0.0025), 0.4)
    eps_sp ~ LogNormal(log(0.0004), 0.5)
    gamma1 ~ LogNormal(log(1.0), 0.3)
    gamma2 ~ LogNormal(log(1.0), 0.3)
    tree   ~ ReactionNetworkCoalescentPrior(
        rn_spillover, inf_sp, u0_vec,
        (beta1 = beta1, beta2 = beta2, eps_sp = eps_sp, gamma1 = gamma1, gamma2 = gamma2);
        tip_states = ts_rn, t0 = 0.0, t1 = 2.0, nsteps = 80, likelihood = :PL2, min_substeps = 2
    ) => copy(tr_rn)
    seq    ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
end

set_value!(dag_rn, :kappa, 4.0); set_value!(dag_rn, :rate, 0.05)
set_value!(dag_rn, :beta1, 0.0045); set_value!(dag_rn, :beta2, 0.0025)
set_value!(dag_rn, :eps_sp, 0.0004); set_value!(dag_rn, :gamma1, 1.0); set_value!(dag_rn, :gamma2, 1.0)
clamp!(dag_rn, :seq, aln_rn)
evaluate!(dag_rn; force_full = true)

# Verify exact single-pass ODESCAdjoint parameter gradients vs ForwardDiff
pv0 = [0.0045, 0.0025, 0.0004, 1.0, 1.0]
tp_rn = dag_rn.nodes[:tree].dist_fn(dag_rn)
gh_rn = zeros(ntotal_nodes(tr_rn))
ll_adj, adj_rn = PhyloInference.tree_logpdf_and_full_adjoint!(gh_rn, tp_rn, tr_rn)
g_adj_p = ForwardDiff.gradient(pv0) do pv
    pr = ReactionNetworkCoalescentPrior(
        compiled, u0_vec,
        (beta1 = pv[1], beta2 = pv[2], eps_sp = pv[3], gamma1 = pv[4], gamma2 = pv[5]);
        tip_states = ts_rn, t0 = 0.0, t1 = 2.0, nsteps = 80, likelihood = :PL2, min_substeps = 2
    )
    PhyloInference.tree_prior_adjoint_surrogate(adj_rn, pr)
end
g_fd_p = ForwardDiff.gradient(pv0) do pv
    pr = ReactionNetworkCoalescentPrior(
        compiled, u0_vec,
        (beta1 = pv[1], beta2 = pv[2], eps_sp = pv[3], gamma1 = pv[4], gamma2 = pv[5]);
        tip_states = ts_rn, t0 = 0.0, t1 = 2.0, nsteps = 80, likelihood = :PL2, min_substeps = 2
    )
    tree_logpdf(pr, tr_rn)
end
rel_err_rn = maximum(abs.(g_adj_p .- g_fd_p) ./ max.(1.0, abs.(g_fd_p)))
@printf("Single-pass ODESCAdjoint vs ForwardDiff max rel err = %.2e\n", rel_err_rn)

# Run live dense-core NUTSOperator across all 26 dims (7 parameters + 19 internal heights)
op_rn = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                     max_depth = 4, step_size = 0.02, target_accept = 0.85,
                     adapt_mass = true, dense_core = true, weight = 20.0)
t_rn = @elapsed post_rn = sample_mcmc(dag_rn; operators = [op_rn], n_iter = 260, burnin = 80, thin = 1, rng = MersenneTwister(101))
@printf("Catalyst ODESCAdjoint NUTS (180 draws, 26 dims) in %.2fs:\n", t_rn)
for sym in (:beta1, :beta2, :eps_sp, :gamma1, :gamma2, :rate)
    v = Float64.(post_rn.params[sym])
    e = Float64(MCMCChains.MCMCDiagnosticTools.ess(reshape(v, :, 1)))
    @printf("  %-8s = %.5f ± %.5f (ESS = %5.0f)\n", sym, mean(v), std(v), e)
end
```

    Compiled species : [:S1, :I1, :S2, :I2, :R1, :R2]
    Compiled params  : [:beta1, :beta2, :eps_sp, :gamma1, :gamma2]
    Infected demes   : ["I1", "I2"]
    Single-pass ODESCAdjoint vs ForwardDiff max rel err = 9.75e-15
    Catalyst ODESCAdjoint NUTS (180 draws, 26 dims) in 13.28s:
      beta1    = 0.00301 ± 0.00054 (ESS =   104)
      beta2    = 0.00188 ± 0.00060 (ESS =    41)
      eps_sp   = 0.00046 ± 0.00023 (ESS =   104)
      gamma1   = 1.12450 ± 0.32404 (ESS =    88)
      gamma2   = 1.11588 ± 0.34499 (ESS =    95)
      rate     = 0.02492 ± 0.00289 (ESS =    82)

``` julia
fig_rn = Figure(size = (880, 340))
ax1 = Axis(fig_rn[1, 1], xlabel = "Reservoir transmission β₁", ylabel = "Spillover rate ε_sp",
           title = "Joint Catalyst Spillover Posterior (ODESCAdjoint NUTS)")
scatter!(ax1, Float64.(post_rn.params[:beta1]), Float64.(post_rn.params[:eps_sp]);
         color = (:steelblue, 0.55), markersize = 7)

ax2 = Axis(fig_rn[1, 2], xlabel = "Iteration (post-burnin)", ylabel = "Log-joint density",
           title = "Trace of 26-dim Catalyst Spillover NUTS")
lines!(ax2, Float64.(post_rn.logjoint); color = :darkorange, linewidth = 1.4)
fig_rn
```

<img
src="13_catalyst_adjoints_and_ncp_clocks_files/figure-commonmark/cell-4-output-1.png"
width="880" height="340" />

## 2. Automatic Non-Centered Parameterization (NCP) for Relaxed Clocks in `NUTSOperator`

Under a hierarchical uncorrelated lognormal (UCLN) clock
$r_u \sim \mathrm{LogNormal}(\mu, \sigma)$ with
$\mu = \log(\text{mean\_r}) - \tfrac{1}{2}\sigma^2$, the centered
parameterization $y_u = \log r_u$ creates a steep Neal funnel whenever
$\sigma$ (`sd_r`) is small. Setting `ncp_branch_rates = true` (the
default in `compile_continuous_block` and `NUTSOperator`) automatically
reparameterizes `BranchRatePrior{<:LogNormal}` nodes to standard-normal
coordinates $z_u = (\log r_u - \mu)/\sigma$, so:

$$\log p(r_u \mid \mu, \sigma) + \log\left|\frac{\partial r_u}{\partial z_u}\right| = -\frac{1}{2}\log(2\pi) - \frac{1}{2} z_u^2,$$

completely decoupling the prior + Jacobian from $(\mu, \sigma)$ while
preserving exact $O(N)$ analytical branch-rate gradients and a
low-dimensional dense core (`core_idx` keeps hyperparameters and root
height dense while leaving the $2n - 2$ unit-normal $z_u$ coordinates
diagonal).

``` julia
nt_u = 20
tr_u = make_hetero_tree(nt_u; seed = 77, target_rh = 1.5, max_date = 2.0)
ntot_u = ntotal_nodes(tr_u)
r_idx_u = root_node(tr_u)
rng_u = MersenneTwister(77)
true_sd = 0.25
true_mean = 0.04
true_mu = log(true_mean) - 0.5 * true_sd^2
true_rates = [u == r_idx_u ? 1.0 : rand(rng_u, LogNormal(true_mu, true_sd)) for u in 1:ntot_u]
aln_u = simulate_alignment(tr_u, HKY85(3.5, [0.25, 0.25, 0.25, 0.25]), 400;
                           clock = UncorrelatedRelaxedClock(true_rates, LogNormal(true_mu, true_sd)),
                           rng = rng_u)

function build_ucln_demo()
    init_r = fill(0.04, ntot_u); init_r[r_idx_u] = 1.0
    d = @phylomodel begin
        kappa    ~ LogNormal(log(3.5), 0.5)
        mean_r   ~ LogNormal(log(0.04), 0.5)
        sd_r     ~ LogNormal(log(0.25), 0.5)
        Ne       ~ LogNormal(log(2.0), 0.5)
        tree     ~ ConstantCoalescentPrior(Ne) => copy(tr_u)
        br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot_u, r_idx_u) => copy(init_r)
        seq      ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                             clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
    end
    set_value!(d, :kappa, 3.5); set_value!(d, :mean_r, 0.04)
    set_value!(d, :sd_r, 0.25); set_value!(d, :Ne, 2.0)
    clamp!(d, :seq, aln_u); evaluate!(d; force_full = true)
    return d
end

# Verify exact O(N) analytical NCP gradients vs central FD across all 61 dims
dag_chk = build_ucln_demo()
ldp_ncp = PhyloInference.compile_continuous_block(dag_chk; include_trees = true, ncp_branch_rates = true)
z_chk = PhyloInference.pack_unconstrained(ldp_ncp)
_, g_ncp = LDP.logdensity_and_gradient(ldp_ncp, z_chk)
g_cfd = similar(z_chk)
for i in eachindex(z_chk)
    zp = copy(z_chk); zp[i] += 1e-6; zm = copy(z_chk); zm[i] -= 1e-6
    g_cfd[i] = (LDP.logdensity(ldp_ncp, zp) - LDP.logdensity(ldp_ncp, zm)) / 2e-6
end
@printf("NCP UCLN (%d dims, dense core = %d): max rel grad err vs central FD = %.2e\n",
        length(z_chk), length(PhyloInference._extract_core_indices(ldp_ncp, 24)),
        maximum(abs.(g_ncp .- g_cfd) ./ max.(1.0, abs.(g_cfd))))

# Head-to-head Centered vs NCP Dense-Core NUTS
d_cen = build_ucln_demo()
op_cen = NUTSOperator(max_depth = 4, step_size = 0.02, target_accept = 0.85,
                      adapt_mass = true, dense_core = true, ncp_branch_rates = false, weight = 20.0)
t_cen = @elapsed post_cen = sample_mcmc(d_cen; operators = [op_cen], n_iter = 350, burnin = 100, thin = 1, rng = MersenneTwister(202))

d_ncp = build_ucln_demo()
op_ncp = NUTSOperator(max_depth = 4, step_size = 0.02, target_accept = 0.85,
                      adapt_mass = true, dense_core = true, ncp_branch_rates = true, weight = 20.0)
t_ncp = @elapsed post_ncp = sample_mcmc(d_ncp; operators = [op_ncp], n_iter = 350, burnin = 100, thin = 1, rng = MersenneTwister(202))

ess1(v) = Float64(MCMCChains.MCMCDiagnosticTools.ess(reshape(Float64.(v), :, 1)))
@printf("Centered NUTS (%.2fs): mean_r = %.4f (ESS=%4.0f) | sd_r = %.3f ± %.3f (ESS=%4.0f)\n",
        t_cen, mean(post_cen.params[:mean_r]), ess1(post_cen.params[:mean_r]),
        mean(post_cen.params[:sd_r]), std(post_cen.params[:sd_r]), ess1(post_cen.params[:sd_r]))
@printf("NCP NUTS      (%.2fs): mean_r = %.4f (ESS=%4.0f) | sd_r = %.3f ± %.3f (ESS=%4.0f)\n",
        t_ncp, mean(post_ncp.params[:mean_r]), ess1(post_ncp.params[:mean_r]),
        mean(post_ncp.params[:sd_r]), std(post_ncp.params[:sd_r]), ess1(post_ncp.params[:sd_r]))
```

    NCP UCLN (61 dims, dense core = 5): max rel grad err vs central FD = 1.09e-06
    Centered NUTS (0.40s): mean_r = 0.0695 (ESS=  26) | sd_r = 0.306 ± 0.088 (ESS=  32)
    NCP NUTS      (0.44s): mean_r = 0.0613 (ESS= 171) | sd_r = 0.293 ± 0.099 (ESS=  65)

``` julia
fig_ncp = Figure(size = (880, 340))
ax1 = Axis(fig_ncp[1, 1], xlabel = "Iteration (post-burnin)", ylabel = "Clock log-SD (sd_r)",
           title = "Centered vs NCP NUTS Mixing on Relaxed-Clock Funnel")
lines!(ax1, Float64.(post_cen.params[:sd_r]); color = (:crimson, 0.7), linewidth = 1.4, label = "Centered (ncp=false)")
lines!(ax1, Float64.(post_ncp.params[:sd_r]); color = (:teal, 0.85), linewidth = 1.4, label = "NCP (ncp=true)")
axislegend(ax1; position = :rt)

# Compare centered (log r_1, log sd_r) funnel vs non-centered (z_1, log sd_r) geometry
br_ncp_1 = [log(v[1]) for v in post_ncp.params[:br_rates]]
sd_ncp = Float64.(post_ncp.params[:sd_r])
mr_ncp = Float64.(post_ncp.params[:mean_r])
z1_ncp = (br_ncp_1 .- (log.(mr_ncp) .- 0.5 .* sd_ncp .^ 2)) ./ sd_ncp

ax2 = Axis(fig_ncp[1, 2], xlabel = "Standardized branch coordinate z₁", ylabel = "log(sd_r)",
           title = "Decorrelated Non-Centered Geometry")
scatter!(ax2, z1_ncp, log.(sd_ncp); color = (:teal, 0.55), markersize = 7)
fig_ncp
```

<img
src="13_catalyst_adjoints_and_ncp_clocks_files/figure-commonmark/cell-6-output-1.png"
width="880" height="340" />

## 3. Smooth Skyline `MTBDPrior` with Crown-Split Survival Conditioning + NCP Relaxed Clock

Finally, we combine all three upgrades in a single `@phylomodel`: a
2-epoch smooth Skyline `MTBDPrior` (`transition_width = 0.08`) with
explicit two-daughter crown-split survival conditioning
(`condition_crown_survival = true`, dividing the crown likelihood by
$\sum_i \pi_i \sum_{j,k} \frac{\lambda_{ij} + \lambda_{ik}}{2}(1 - E_j(h_{\text{root}}))(1 - E_k(h_{\text{root}}))$),
coupled jointly to an NCP `UncorrelatedRelaxedClock`.

``` julia
tr_mt = make_hetero_tree(10; seed = 303, target_rh = 1.3, max_date = 2.0)
ts_mt = Int[isodd(i) ? 1 : 2 for i in 1:10]
ntot_mt = ntotal_nodes(tr_mt)
r_idx_mt = root_node(tr_mt)
aln_mt = simulate_alignment(tr_mt, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 400;
                            clock = StrictClock(0.05), rng = MersenneTwister(303))
init_r_mt = fill(0.05, ntot_mt); init_r_mt[r_idx_mt] = 1.0

dag_mt = @phylomodel begin
    kappa    ~ LogNormal(log(3.0), 0.5)
    mean_r   ~ LogNormal(log(0.05), 0.5)
    sd_r     ~ LogNormal(log(0.25), 0.4)
    lam1     ~ LogNormal(log(2.2), 0.4)
    lam2     ~ LogNormal(log(1.4), 0.4)
    tree     ~ MTBDPrior(
        ["D1", "D2"],
        [[lam1 0.15; 0.10 lam1], [lam2 0.10; 0.10 lam2]],
        [-0.2 0.2; 0.2 -0.2], [0.7, 0.7], [0.25, 0.25];
        change_times = [0.65], rho = [0.1, 0.1], tip_states = ts_mt,
        condition_crown_survival = true, transition_width = 0.08
    ) => copy(tr_mt)
    br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot_mt, r_idx_mt) => copy(init_r_mt)
    seq      ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                         clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
end
set_value!(dag_mt, :kappa, 3.0); set_value!(dag_mt, :mean_r, 0.05); set_value!(dag_mt, :sd_r, 0.25)
set_value!(dag_mt, :lam1, 2.2); set_value!(dag_mt, :lam2, 1.4)
clamp!(dag_mt, :seq, aln_mt); evaluate!(dag_mt; force_full = true)

ldp_mt = PhyloInference.compile_continuous_block(dag_mt; include_trees = true, ncp_branch_rates = true)
z_mt = PhyloInference.pack_unconstrained(ldp_mt)
_, g_mt = LDP.logdensity_and_gradient(ldp_mt, z_mt)
g_mt_cfd = similar(z_mt)
for i in eachindex(z_mt)
    zp = copy(z_mt); zp[i] += 1e-6; zm = copy(z_mt); zm[i] -= 1e-6
    g_mt_cfd[i] = (LDP.logdensity(ldp_mt, zp) - LDP.logdensity(ldp_mt, zm)) / 2e-6
end
@printf("Crown-Survival Smooth Skyline MTBD + NCP UCLN (%d dims): max rel grad err = %.2e\n",
        length(z_mt), maximum(abs.(g_mt .- g_mt_cfd) ./ max.(1.0, abs.(g_mt_cfd))))

op_mt = NUTSOperator(max_depth = 4, step_size = 0.02, target_accept = 0.85,
                     adapt_mass = true, dense_core = true, ncp_branch_rates = true, weight = 20.0)
t_mt = @elapsed post_mt = sample_mcmc(dag_mt; operators = [op_mt], n_iter = 180, burnin = 60, thin = 1, rng = MersenneTwister(304))
@printf("Live NUTS (120 draws, %d dims) in %.2fs | lam1=%.2f±%.2f | lam2=%.2f±%.2f | sd_r=%.2f±%.2f\n",
        length(z_mt), t_mt,
        mean(post_mt.params[:lam1]), std(post_mt.params[:lam1]),
        mean(post_mt.params[:lam2]), std(post_mt.params[:lam2]),
        mean(post_mt.params[:sd_r]), std(post_mt.params[:sd_r]))
```

    Crown-Survival Smooth Skyline MTBD + NCP UCLN (32 dims): max rel grad err = 6.34e-07
    Live NUTS (120 draws, 32 dims) in 6.81s | lam1=3.18±0.82 | lam2=1.90±0.59 | sd_r=0.27±0.10
