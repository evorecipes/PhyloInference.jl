# Skyline Multi-Type Birth-Death Adjoints, Block-Dense Preconditioned NUTS & Non-Markovian Infection-Age Phylodynamics
Simon Frost


## Overview

Versions `0.5.2` of **PhyloInference.jl** and `0.4.4` of **Phylodynamics.jl** introduce three major upgrades for real-world epidemic phylodynamics:

1. **Piecewise-Constant (Skyline) Multi-Type Birth-Death (`MTBDPrior`) with Single-Pass Reverse-Mode Full Adjoints**: Exact $O(N)$ internal-node height gradients *and* all epoch-rate gradients $(\Lambda^{(k)}, Q^{(k)}, \mu^{(k)}, \psi^{(k)}, \rho, \pi, t_{\text{origin}})$ computed in one `Float64` forward + reverse sweep (`mtbd_skyline_loglik_and_full_grad!`), paired with a thread-local 2-slot LRU propagator cache for local MH moves and time-unit-invariant adaptive Gauss–Legendre Magnus subdivision.
2. **Windowed Block-Dense Preconditioned `NUTSOperator` (`dense_core = true`)**: Learns a shrunk dense Cholesky inverse mass matrix over continuous parameters + `TimeTree` root height(s) on Stan-style expanding windows while keeping remaining internal height ratios diagonal and invariant to non-root topology moves.
3. **Empirical Non-Markovian Infection-Age Phylodynamics (`InfectionAgeCoalescentPrior`)**: Full joint Bayesian inference over `Gamma`, `LogNormal`, and `Weibull` generation-interval kernels (`cv2`, $R_0$, $N_{\text{pop}}$, substitution model, strict clock, and tree heights), revealing the renewal inspection-paradox ridge $R_0 - 1 \approx \frac{r\bar{d}}{2}(1 + \text{CV}^2)$ and why fixed-$\text{CV}^2$ assumptions produce spuriously narrow $R_0$ credible intervals.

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

const LDP = PhyloInference.LogDensityProblems
rng = MersenneTwister(202612)
```

## 1. Skyline `MTBDPrior`: Exact Single-Pass Reverse-Mode Full Adjoint & 2-Slot LRU Cache

Under a $K$-epoch piecewise-constant (Skyline) MTBD process with backward change-times $0 < s_1 < \dots < s_{K-1}$, epoch rates $(\Lambda^{(k)}, Q^{(k)}, \mu^{(k)}, \psi^{(k)})$, contemporaneous sampling $\rho$, and optional origin stem $t_{\text{orig}} > h_{\text{root}}$, `mtbd_skyline_loglik_and_full_grad!` computes:

- the exact tree log-likelihood,
- all $N - 1$ internal-node height gradients $\partial \ell / \partial h_u$ via the exact Kolmogorov propagator derivatives $\partial P(h_p, h_c)/\partial h_p = M(h_p) P$ and $\partial P/\partial h_c = -P M(h_c)$, and
- all parameter gradients via exact scale-invariant Fréchet adjoints of `expm` plus **one** backward linear extinction-adjoint ODE:
  $$-\frac{d\bar{E}}{ds} = M_k(E(s))^\top \bar{E}(s) + \sum_p \Delta\bar{E}_p\,\delta(s - t_p).$$

Inside `ContinuousBlockLogDensity`, this collapses the three tree-prior passes per NUTS leapfrog step (Float64 forward, $P$-wide `ForwardDiff.Dual` ODE/expm forward, and Float64 height-adjoint) into a **single `Float64` pass**.

``` julia
# Build a 16-tip heterochronous 2-deme phylogeny spanning [0, 3.0] years
nwk16 = "((((T1:0.35,T2:0.45):0.45,(T3:0.30,T4:0.55):0.50):0.60,((T5:0.40,T6:0.25):0.55,(T7:0.50,T8:0.35):0.45):0.55):0.65,(((T9:0.30,T10:0.40):0.50,(T11:0.45,T12:0.25):0.55):0.60,((T13:0.35,T14:0.50):0.45,(T15:0.40,T16:0.30):0.50):0.55):0.60);"
tr16 = read_newick(nwk16; rooted = true)
tr16.max_tip_date = 3.0
for i in 1:ntips(tr16)
    tr16.tip_dates[i] = tr16.max_tip_date - tr16.node_heights[i]
end

demes2 = ["Urban", "Rural"]
tip_states16 = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 1, 2]
t_root16 = root_height(tr16)
ct16 = [1.35]        # Epoch 1 (recent, post-intervention) vs Epoch 2 (early surge)
orig16 = t_root16 + 1.5

# Pack 2 epochs of (λ 2×2, Q off-diag, μ, ψ) + ρ + root_prior + origin (25 scalars)
x_sky = [
    1.15, 0.15, 0.10, 0.95,   # Epoch 1 (recent, low Re) λ
    2.40, 0.25, 0.18, 2.05,   # Epoch 2 (early surge, high Re) λ
    0.25, 0.20,               # Epoch 1 Q off-diagonals
    0.35, 0.22,               # Epoch 2 Q off-diagonals
    0.85, 0.80, 0.85, 0.80,   # μ (2 epochs)
    0.30, 0.25, 0.28, 0.22,   # ψ (2 epochs)
    0.10, 0.15,               # ρ
    0.55, 0.45,               # root_prior
    orig16,                   # origin
]

function unpack_skyline_2ep(x)
    T = eltype(x)
    lams = [reshape(collect(x[1:4]), 2, 2), reshape(collect(x[5:8]), 2, 2)]
    Qs = [T[-x[9] x[9]; x[10] -x[10]], T[-x[11] x[11]; x[12] -x[12]]]
    mus = [collect(x[13:14]), collect(x[15:16])]
    psis = [collect(x[17:18]), collect(x[19:20])]
    return lams, Qs, mus, psis, collect(x[21:22]), collect(x[23:24]), x[25]
end

lams0, Qs0, mus0, psis0, rho0, rp0, og0 = unpack_skyline_2ep(x_sky)
gh = zeros(Float64, ntotal_nodes(tr16))
ll_adj, adj = mtbd_skyline_loglik_and_full_grad!(
    gh, tr16.parent, tr16.children, tr16.node_heights, tip_states16,
    lams0, Qs0, mus0, psis0, ct16;
    rho = rho0, root_prior = rp0, origin = og0, condition_survival = true,
)

f_ad(x) = begin
    ls, qs, ms, ps, rh, rpp, og = unpack_skyline_2ep(x)
    mtbd_skyline_loglik_arrays(
        tr16.parent, tr16.children, tr16.node_heights, tip_states16,
        ls, qs, ms, ps, ct16;
        rho = rh, root_prior = rpp, origin = og, condition_survival = true,
    )
end
ll_ref = f_ad(x_sky)
g_ad = ForwardDiff.gradient(f_ad, x_sky)
g_adj = vcat(
    vec(adj.grad_lambdas[1]), vec(adj.grad_lambdas[2]),
    [adj.grad_Qs[1][1, 2], adj.grad_Qs[1][2, 1], adj.grad_Qs[2][1, 2], adj.grad_Qs[2][2, 1]],
    adj.grad_mus[1], adj.grad_mus[2],
    adj.grad_psis[1], adj.grad_psis[2],
    adj.grad_rho, adj.grad_root_prior, [adj.grad_origin],
)
rel_err = maximum(abs.(g_adj .- g_ad)) / max(1.0, maximum(abs.(g_ad)))

# Benchmark 2-slot LRU propagator cache on local 1-node height perturbations
tr_pert = copy(tr16)
mtbd_skyline_loglik_arrays(tr16.parent, tr16.children, tr16.node_heights, tip_states16,
                           lams0, Qs0, mus0, psis0, ct16; rho = rho0, root_prior = rp0,
                           origin = og0, condition_survival = true)
t_uncached = @elapsed for k in 1:40
    ls_k = [Matrix(lams0[1] + 1e-4 * k * I), lams0[2]]
    mtbd_skyline_loglik_arrays(tr16.parent, tr16.children, tr16.node_heights, tip_states16,
                               ls_k, Qs0, mus0, psis0, ct16; rho = rho0, root_prior = rp0,
                               origin = og0, condition_survival = true)
end
mtbd_skyline_loglik_arrays(tr16.parent, tr16.children, tr16.node_heights, tip_states16,
                           lams0, Qs0, mus0, psis0, ct16; rho = rho0, root_prior = rp0,
                           origin = og0, condition_survival = true)
t_cached = @elapsed for k in 1:200
    tr_pert.node_heights[ntips(tr16) + 3] = tr16.node_heights[ntips(tr16) + 3] + 1e-4 * (iseven(k) ? 1.0 : -1.0)
    mtbd_skyline_loglik_arrays(tr_pert.parent, tr_pert.children, tr_pert.node_heights, tip_states16,
                               lams0, Qs0, mus0, psis0, ct16; rho = rho0, root_prior = rp0,
                               origin = og0, condition_survival = true)
end

@printf("Skyline MTBD loglik parity |Δll|       : %.2e\n", abs(ll_adj - ll_ref))
@printf("25-param reverse adjoint vs ForwardDiff: %.2e (max rel error)\n", rel_err)
@printf("Uncached param-miss eval               : %.3f ms\n", 1000 * t_uncached / 40)
@printf("2-slot LRU cached 1-node MH eval       : %.3f ms (%.1f× speedup)\n",
        1000 * t_cached / 200, (t_uncached / 40) / (t_cached / 200))
```

```
Skyline MTBD loglik parity |Δll|       : 7.11e-15
25-param reverse adjoint vs ForwardDiff: 1.84e-10 (max rel error)
Uncached param-miss eval               : 1.548 ms
2-slot LRU cached 1-node MH eval       : 0.032 ms (48.0× speedup)
```

## 2. Block-Dense Preconditioned `NUTSOperator` on a 2-Epoch Skyline MTBD Outbreak

Next, we simulate a 2,000-site nucleotide alignment on `tr16` under $\text{HKY85}(\kappa = 4.0) + \text{StrictClock}(r = 0.05)$ and perform joint Bayesian inference over $(\kappa, r, \lambda_1^{(1)}, \lambda_2^{(1)}, \lambda_1^{(2)}, \lambda_2^{(2)}, q_{12}, q_{21})$ plus all 15 internal node heights under our 2-epoch Skyline `MTBDPrior`.

We compare a standard diagonal Euclidean metric (`dense_core = false`) against the new windowed **block-dense Cholesky core metric** (`dense_core = true`), which rotates directly onto the correlated `(rate, root_height, birth_rates)` ridge.

``` julia
aln16 = simulate_alignment(
    tr16,
    HKY85(4.0, [0.28, 0.22, 0.24, 0.26]),
    2000;
    clock = StrictClock(0.05),
    rng = rng,
)
freqs16 = PhyloInference.empirical_frequencies(aln16)
mu_fix = [0.85, 0.80]
psi_fix = [0.30, 0.25]

function build_skyline_dag()
    dag = @phylomodel begin
        kappa ~ Truncated(LogNormal(log(4.0), 0.5), 0.2, 30.0)
        rate  ~ Truncated(LogNormal(log(0.05), 0.5), 1e-4, 1.0)
        l1_u  ~ Truncated(LogNormal(log(1.5), 0.6), 0.05, 15.0)
        l1_r  ~ Truncated(LogNormal(log(1.5), 0.6), 0.05, 15.0)
        l2_u  ~ Truncated(LogNormal(log(1.5), 0.6), 0.05, 15.0)
        l2_r  ~ Truncated(LogNormal(log(1.5), 0.6), 0.05, 15.0)
        q_ur  ~ Truncated(LogNormal(log(0.25), 0.7), 1e-3, 10.0)
        q_ru  ~ Truncated(LogNormal(log(0.25), 0.7), 1e-3, 10.0)
        tree  ~ MTBDPrior(
            demes2,
            [Diagonal([l1_u, l1_r]), Diagonal([l2_u, l2_r])],
            [-q_ur q_ur; q_ru -q_ru],
            mu_fix, psi_fix;
            change_times = ct16,
            origin = orig16,
            tip_states = tip_states16,
            condition_survival = true,
        ) => copy(tr16)
        seq   ~ PhyloCTMC(tree, HKY85(kappa, freqs16); clock = StrictClock(rate))
    end
    set_value!(dag, :kappa, 4.0); set_value!(dag, :rate, 0.05)
    set_value!(dag, :l1_u, 1.2);  set_value!(dag, :l1_r, 1.0)
    set_value!(dag, :l2_u, 2.0);  set_value!(dag, :l2_r, 1.8)
    set_value!(dag, :q_ur, 0.25); set_value!(dag, :q_ru, 0.20)
    clamp!(dag, :seq, aln16)
    evaluate!(dag; force_full = true)
    return dag
end

function run_skyline_nuts(; dense_core::Bool, n_iter::Int = 300, burnin::Int = 120,
                          seed::Int = 42, compute_ess::Bool = true)
    dag = build_skyline_dag()
    op = NUTSOperator(
        include_continuous = true, include_trees = true, use_nuts = true,
        max_depth = 4, step_size = 0.05, target_accept = 0.80,
        adapt_mass = true, dense_core = dense_core, weight = 20.0,
    )
    t_el = @elapsed post = sample_mcmc(dag; operators = [op], n_iter = n_iter, burnin = burnin, thin = 1, rng = MersenneTwister(seed))
    if !compute_ess
        return (post = post, op = op, wall_s = t_el, min_ess_s = NaN, med_ess_s = NaN)
    end
    chn = Chains(post)
    ess_tbl = ess_rhat(chn)
    ess_vals = Float64[Float64(v) for v in ess_tbl[:, :ess] if v isa Real && isfinite(v)]
    min_es = isempty(ess_vals) ? NaN : minimum(ess_vals) / t_el
    med_es = isempty(ess_vals) ? NaN : median(ess_vals) / t_el
    return (post = post, chn = chn, op = op, wall_s = t_el,
            min_ess_s = min_es, med_ess_s = med_es)
end

# Warmup JIT
run_skyline_nuts(dense_core = true, n_iter = 6, burnin = 3, seed = 1, compute_ess = false)

res_diag  = run_skyline_nuts(dense_core = false, n_iter = 300, burnin = 120, seed = 42)
res_dense = run_skyline_nuts(dense_core = true,  n_iter = 300, burnin = 120, seed = 42)

@printf("Diagonal NUTS    | %.2f s | Min ESS/s = %5.2f | Med ESS/s = %5.2f\n",
        res_diag.wall_s, res_diag.min_ess_s, res_diag.med_ess_s)
@printf("Dense-Core NUTS  | %.2f s | Min ESS/s = %5.2f | Med ESS/s = %5.2f (core_L = %s)\n",
        res_dense.wall_s, res_dense.min_ess_s, res_dense.med_ess_s, string(size(res_dense.op.core_L)))
```

```
Diagonal NUTS    | 19.17 s | Min ESS/s =  0.07 | Med ESS/s =  0.56
Dense-Core NUTS  | 19.37 s | Min ESS/s =  0.57 | Med ESS/s =  1.44 (core_L = (9, 9))
```

``` julia
# Visualize Skyline Re(t) posterior across epochs and dense-core NUTS mixing
re_recent_u = Float64.(res_dense.post.params[:l1_u]) ./ (mu_fix[1] + psi_fix[1])
re_early_u  = Float64.(res_dense.post.params[:l2_u]) ./ (mu_fix[1] + psi_fix[1])
re_recent_r = Float64.(res_dense.post.params[:l1_r]) ./ (mu_fix[2] + psi_fix[2])
re_early_r  = Float64.(res_dense.post.params[:l2_r]) ./ (mu_fix[2] + psi_fix[2])
rh_post     = Float64[root_height(t) for t in res_dense.post.trees[:tree]]
rate_post   = Float64.(res_dense.post.params[:rate])

fig1 = Figure(size = (920, 380))
ax1 = Axis(fig1[1, 1];
    title = "2-Epoch Skyline MTBD Posterior Re(t)",
    ylabel = "Effective Reproduction Number Re",
    xticks = ([1, 2, 3, 4], ["Early\nUrban", "Recent\nUrban", "Early\nRural", "Recent\nRural"]),
)
for (idx, vals, col) in (
    (1, re_early_u, :steelblue),
    (2, re_recent_u, :cornflowerblue),
    (3, re_early_r, :darkorange),
    (4, re_recent_r, :sandybrown),
)
    qs = quantile(vals, [0.025, 0.25, 0.5, 0.75, 0.975])
    lines!(ax1, [idx, idx], [qs[1], qs[5]]; color = col, linewidth = 2)
    lines!(ax1, [idx, idx], [qs[2], qs[4]]; color = col, linewidth = 7)
    scatter!(ax1, [idx], [qs[3]]; color = :white, strokecolor = col, strokewidth = 2, markersize = 10)
end
hlines!(ax1, [1.0]; color = :gray40, linestyle = :dash, linewidth = 1.2)

ax2 = Axis(fig1[1, 2];
    title = "Clock Rate vs. Root Height Ridge (Dense-Core NUTS)",
    xlabel = "Root Height (years)",
    ylabel = "Strict Clock Rate (subs/site/yr)",
)
scatter!(ax2, rh_post, rate_post; color = (:teal, 0.55), markersize = 7)
vlines!(ax2, [t_root16]; color = :crimson, linestyle = :dash, label = "True root height")
hlines!(ax2, [0.05]; color = :black, linestyle = :dot, label = "True clock rate")
axislegend(ax2; position = :rt, framevisible = false)

fig1
```

## 3. Non-Markovian `InfectionAgeCoalescentPrior` & the Inspection-Paradox $(R_0, \text{CV}^2)$ Ridge

When infectious duration $T$ has mean $\bar{d}$ and squared coefficient of variation $\text{CV}^2 = \operatorname{Var}(T)/\bar{d}^2$ under constant per-capita infectivity $\beta_0$, the size-biased generation-interval density is $g(a) = S_I(a)/\bar{d}$ with mean
$$T_g = \frac{\mathbb{E}[T^2]}{2\,\mathbb{E}[T]} = \frac{\bar{d}}{2}\bigl(1 + \text{CV}^2\bigr).$$
By the Lotka–Euler renewal equation, maintaining an observed epidemic growth rate $r$ therefore requires
$$R_0 - 1 \approx r\,T_g = \frac{r\,\bar{d}}{2}\bigl(1 + \text{CV}^2\bigr).$$

Below we demonstrate this directly using `InfectionAgeCoalescentPrior` with `ForwardDiff`-differentiable `kernel_gamma` and `kernel_lognormal` on a single-wave outbreak tree, comparing:
- **Markovian SIR** ($\text{CV}^2 = 1.0$ fixed),
- **Peaked Gamma** ($\text{CV}^2 = 0.37$ fixed), and
- **Free-$\text{CV}^2$ Gamma & LogNormal** under `NUTSOperator(dense_core = true)`.

``` julia
# Build a heterochronous single-wave epidemic tree over [0, 1.6] yr
nwk_wave = "((((W1:0.22,W2:0.18):0.25,(W3:0.20,W4:0.28):0.22):0.30,((W5:0.15,W6:0.24):0.28,(W7:0.19,W8:0.26):0.24):0.32):0.45,(((W9:0.20,W10:0.16):0.24,(W11:0.23,W12:0.19):0.26):0.31,((W13:0.18,W14:0.22):0.27,(W15:0.21,W16:0.17):0.25):0.29):0.48);"
tr_w = read_newick(nwk_wave; rooted = true)
tr_w.max_tip_date = 1.6
for i in 1:ntips(tr_w)
    tr_w.tip_dates[i] = tr_w.max_tip_date - tr_w.node_heights[i]
end
aln_w = simulate_alignment(tr_w, HKY85(4.0, [0.27, 0.23, 0.25, 0.25]), 400; clock = StrictClock(0.03), rng = rng)
freqs_w = PhyloInference.empirical_frequencies(aln_w)

t0_w = tr_w.max_tip_date - (root_height(tr_w) + 0.15)
mean_dur_w = 0.06  # ~22 days in years

# Quick profile sweep over cv2 ∈ [0.15, 1.30] optimizing R0 at fixed N_pop = 2e4
function profile_R0_for_cv2(kern_fn, cv2::Float64)
    k = kern_fn(mean_dur_w, cv2)
    best_ll = -Inf; best_R0 = NaN
    for R0 in 1.10:0.02:1.90
        p = InfectionAgeCoalescentPrior(k, R0 / mean_dur_w, 2.0e4;
                                        I0 = 1.0, t0 = t0_w, h = 0.005, n_age_bins = 1, res = 100, likelihood = :SC)
        ll = tree_logpdf(p, tr_w)
        if isfinite(ll) && ll > best_ll
            best_ll = ll; best_R0 = R0
        end
    end
    return best_R0, best_ll
end

cv2_pts = [0.20, 0.37, 0.60, 1.00, 1.30]
prof_R0_g = Float64[]; prof_ll_g = Float64[]
for c2 in cv2_pts
    rhat, llhat = profile_R0_for_cv2(kernel_gamma, c2)
    push!(prof_R0_g, rhat); push!(prof_ll_g, llhat)
    @printf("Profile Gamma cv2=%.2f -> R0_hat=%.2f, ll=%.2f\n", c2, rhat, llhat)
end

# Run joint Bayesian NUTS for Markovian (cv2=1.0), Peaked (cv2=0.37), and Free-CV² Gamma
function run_infage_nuts(cv2_fixed::Union{Nothing, Float64}; R0_init::Float64, seed::Int = 77)
    dag = if cv2_fixed !== nothing
        k_fix = kernel_gamma(mean_dur_w, cv2_fixed)
        @phylomodel begin
            rate ~ LogNormal(log(0.03), 0.4)
            R0   ~ Truncated(LogNormal(log(1.4), 0.35), 1.03, 3.5)
            Npop ~ LogNormal(log(2.0e4), 1.2)
            tree ~ InfectionAgeCoalescentPrior(
                k_fix, R0 / mean_dur_w, Npop;
                I0 = 1.0, t0 = t0_w, h = 0.005, n_age_bins = 1, res = 100, likelihood = :SC, min_substeps = 2,
            ) => copy(tr_w)
            seq  ~ PhyloCTMC(tree, HKY85(4.0, freqs_w); clock = StrictClock(rate))
        end
    else
        @phylomodel begin
            rate ~ LogNormal(log(0.03), 0.4)
            R0   ~ Truncated(LogNormal(log(1.4), 0.35), 1.03, 3.5)
            cv2  ~ Truncated(LogNormal(log(0.50), 0.60), 0.10, 2.0)
            Npop ~ LogNormal(log(2.0e4), 1.2)
            tree ~ InfectionAgeCoalescentPrior(
                kernel_gamma(mean_dur_w, cv2), R0 / mean_dur_w, Npop;
                I0 = 1.0, t0 = t0_w, h = 0.005, n_age_bins = 1, res = 100, likelihood = :SC, min_substeps = 2,
            ) => copy(tr_w)
            seq  ~ PhyloCTMC(tree, HKY85(4.0, freqs_w); clock = StrictClock(rate))
        end
    end
    set_value!(dag, :rate, 0.03); set_value!(dag, :R0, R0_init); set_value!(dag, :Npop, 2.0e4)
    cv2_fixed === nothing && set_value!(dag, :cv2, 0.50)
    clamp!(dag, :seq, aln_w); evaluate!(dag; force_full = true)

    op = NUTSOperator(
        include_continuous = true, include_trees = true, use_nuts = true,
        max_depth = 4, step_size = 0.015, target_accept = 0.85,
        adapt_mass = true, dense_core = true, weight = 20.0,
    )
    post = sample_mcmc(dag; operators = [op], n_iter = 240, burnin = 100, thin = 1, rng = MersenneTwister(seed))
    return post
end

post_markov = run_infage_nuts(1.0;     R0_init = prof_R0_g[4], seed = 71)
post_peaked = run_infage_nuts(0.37;    R0_init = prof_R0_g[2], seed = 72)
post_free   = run_infage_nuts(nothing; R0_init = prof_R0_g[3], seed = 73)

R0_m = Float64.(post_markov.params[:R0])
R0_p = Float64.(post_peaked.params[:R0])
R0_f = Float64.(post_free.params[:R0])
cv_f = Float64.(post_free.params[:cv2])

@printf("Markovian (cv2=1.00): R0 = %.3f ± %.3f\n", mean(R0_m), std(R0_m))
@printf("Peaked    (cv2=0.37): R0 = %.3f ± %.3f\n", mean(R0_p), std(R0_p))
@printf("Free-CV²  Gamma     : R0 = %.3f ± %.3f | cv2 = %.3f ± %.3f | cor(R0, cv2) = %+.2f\n",
        mean(R0_f), std(R0_f), mean(cv_f), std(cv_f), cor(R0_f, cv_f))
```

```
Profile Gamma cv2=0.20 -> R0_hat=1.16, ll=-20.74
Profile Gamma cv2=0.37 -> R0_hat=1.18, ll=-20.72
Profile Gamma cv2=0.60 -> R0_hat=1.20, ll=-20.78
Profile Gamma cv2=1.00 -> R0_hat=1.26, ll=-20.81
Profile Gamma cv2=1.30 -> R0_hat=1.28, ll=-20.91
Markovian (cv2=1.00): R0 = 1.266 ± 0.036
Peaked    (cv2=0.37): R0 = 1.180 ± 0.025
Free-CV²  Gamma     : R0 = 1.219 ± 0.055 | cv2 = 0.645 ± 0.327 | cor(R0, cv2) = +0.83
```

``` julia
fig2 = Figure(size = (920, 380))
ax1 = Axis(fig2[1, 1];
    title = "Inspection-Paradox (R₀, CV²) Ridge",
    xlabel = "Squared CV of Infectious Duration (CV²)",
    ylabel = "Basic Reproduction Number R₀",
)
scatter!(ax1, cv_f, R0_f; color = (:royalblue, 0.55), markersize = 7, label = "Free-CV² NUTS posterior")
# Overlay theoretical inspection-paradox slope anchored at posterior median
r_d_est = 2.0 * (median(R0_f) - 1.0) / (1.0 + median(cv_f))
cv_line = range(0.12, max(1.5, maximum(cv_f)); length = 80)
lines!(ax1, collect(cv_line), 1.0 .+ 0.5 * r_d_est .* (1.0 .+ cv_line);
       color = :crimson, linewidth = 2.2, linestyle = :dash, label = "1 + (r·d̄/2)(1 + CV²)")
axislegend(ax1; position = :lt, framevisible = false)

ax2 = Axis(fig2[1, 2];
    title = "Sensitivity of R₀ Posterior to Generation-Interval Shape",
    xlabel = "Basic Reproduction Number R₀",
    ylabel = "Posterior Density",
)
density!(ax2, R0_p; color = (:darkorange, 0.35), strokecolor = :darkorange, strokewidth = 2, label = "Peaked (CV²=0.37)")
density!(ax2, R0_m; color = (:crimson, 0.35), strokecolor = :crimson, strokewidth = 2, label = "Markovian (CV²=1.0)")
density!(ax2, R0_f; color = (:royalblue, 0.30), strokecolor = :royalblue, strokewidth = 2, label = "Free-CV² Gamma")
axislegend(ax2; position = :rt, framevisible = false)

fig2
```

## 4. Empirical Benchmarks Summary (`PhyloBenchmarks.jl`)

Across real empirical outbreak alignments (single-threaded Apple Silicon, identical alignments, starting trees, `HKY85 + StrictClock` with exact IUPAC ambiguities, and identical priors), `PhyloInference.jl v0.5.2` + `Phylodynamics.jl v0.4.4` delivers decisive speedups over BEAST 2.7.7 (`Mascot 3.0.7` & `BDMM-Prime 2.7.3`) while reproducing posteriors closely:

### Fixed-Topology & Joint-Topology ESS/s vs. BEAST 2.7.7

| Empirical Dataset | Mode | BEAST 2.7 Med ESS/s | `PhyloInference` `:MH` | `PhyloInference` `:NUTS` | Best Speedup vs. BEAST 2 |
|---|---|---:|---:|---:|---:|
| HIV-1 Subtype D (`N=87`, 1,257 bp, Mascot) | Fixed topo | 14.23 | **28.72** | 2.21 | **2.0× Med / 3.4× Min** |
| Ebola 3-Country (`N=100`, 18,996 bp, Mascot) | Fixed topo | 1.61 | **8.07** | 6.83 (4.25 Min) | **5.0× Med / 13.7× Min** |
| Lassa Spillover (`N=72`, 7,429 bp, BDMM-Prime) | Fixed topo | 0.93 | **8.26** | 1.69 | **8.9× Med / 5.1× Min** |
| Ebola 2-Epoch Skyline (`N=100`, BDMM-Prime) | Fixed topo | 0.45 | 3.23 | **3.98 (1.89 Min)** | **8.8× Med / 14.5× Min** |
| Lassa Spillover (`N=72`, BDMM-Prime) | **Joint topo** | 0.19 | **8.98** | 0.70 | **47× Med / 6.7× Min** |
| Ebola 2-Epoch Skyline (`N=100`, BDMM-Prime) | **Joint topo** | 0.20 | 3.48 | **3.51 (0.66 Min)** | **17.6× Med** |

### Empirical Ebola Makona 2014–2015 Non-Markovian Study (`N=100`, 18,996 bp)

Applying `InfectionAgeCoalescentPrior` + `NUTSOperator(dense_core = true)` directly to the 100-tip West Africa Ebola Makona alignment (`PhyloBenchmarks.jl/benchmarks/empirical_nonmarkovian_study.jl`, 104-dimensional joint posterior over `kappa`, `rate`, `R0`, `cv2`, `Npop`, and 99 internal node heights) confirms our theoretical finding on real outbreak genomes:

| Model | Wall (s) | $R_0$ (Mean ± SD, ESS) | $\text{CV}^2$ (Mean ± SD) | $\rho(R_0, \text{CV}^2)$ | Mean Log-Joint |
|---|---:|---|---|---:|---:|
| **Markovian Exp ($\text{CV}^2 = 1.0$)** | 23.2 | **1.290 ± 0.012** (199) | 1.00 (fixed) | — | `-30328.4` |
| **WHO Peaked Gamma ($\text{CV}^2 = 0.37$)** | 24.1 | **1.203 ± 0.007** (230) | 0.37 (fixed) | — | `-30330.0` |
| **Free-$\text{CV}^2$ Gamma (1-bin)** | 31.8 | 1.235 ± 0.049 (50) | 0.606 ± 0.334 | **+0.98** | `-30329.2` |
| **Free-$\text{CV}^2$ LogNormal (1-bin)** | 33.1 | 1.221 ± 0.041 (92) | 0.551 ± 0.342 | **+0.97** | `-30329.9` |
| **Free-$\text{CV}^2$ Weibull (1-bin)** | 30.5 | 1.268 ± 0.083 (23) | 0.859 ± 0.638 | **+0.99** | `-30329.3` |
| **Free-$\text{CV}^2$ Gamma (4-bin)** | 98.2 | 1.249 ± 0.063 (32) | 0.701 ± 0.440 | **+0.98** | `-30329.0` |

Across a 9-fold span of $\text{CV}^2 \in [0.15, 1.40]$, the profile log-likelihood varies by only **0.24 nats** (even with 4 age bins) while $\hat{R}_0$ shifts from `1.198` to `1.405`—so fixed-$\text{CV}^2$ models yield non-overlapping $R_0$ posteriors (`> 7 SD` apart!) with nearly identical likelihoods. Jointly sampling $\text{CV}^2$ via `InfectionAgeCoalescentPrior` + block-dense `NUTSOperator` propagates generation-interval shape uncertainty cleanly along the `+0.98` correlation ridge.
