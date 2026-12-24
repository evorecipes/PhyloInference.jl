# Empirical Non-Markovian Outbreak Study (`InfectionAgeCoalescentPrior` + `NUTSOperator`)

**Date**: 2026-12-23  
**Packages**: `PhyloInference.jl v0.5.2`, `Phylodynamics.jl v0.4.4`, `PhyloBenchmarks.jl`  
**Script**: `evorecipes/PhyloBenchmarks.jl/benchmarks/empirical_nonmarkovian_study.jl`  
**Outputs**: `results_empirical_nonmarkovian.md`, `results_empirical_nonmarkovian.csv`

## Question

Do real empirical viral alignments distinguish peaked non-Markovian generation intervals ($\text{CV}^2 < 1$) from Markovian exponential dynamics ($\text{CV}^2 = 1$), and how sensitive is inferred $R_0$ to generation-interval shape under joint Bayesian sequence + tree-height + McKendrick–von Foerster PDE inference?

## Key Findings

1. **Strong Inspection-Paradox Ridge on Both Ebola Makona (`N=100`, 18,996 bp) and Dengue (`N=175`, 10,506 bp)**:
   Under constant per-capita infectivity $\beta_0$ over an infectious duration $T$ with mean $\bar{d}$ and squared CV $\text{CV}^2$, the size-biased generation-interval density $g(a) = S_I(a)/\bar{d}$ has mean $T_g = \frac{\bar{d}}{2}(1 + \text{CV}^2)$, yielding $R_0 - 1 \approx \frac{r\bar{d}}{2}(1 + \text{CV}^2)$.
   - On **Ebola Makona**, profile log-likelihood across a 9-fold span $\text{CV}^2 \in [0.15, 1.40]$ varies by only **0.24 nats** (`-205.91` to `-205.67`; 4-bin `-206.02` to `-205.69`), while $\hat{R}_0$ shifts from `1.198` to `1.405` (exact linear scaling with $1 + \text{CV}^2$ to 3 significant digits).
   - On **Dengue**, Gamma profile log-likelihood across $\text{CV}^2 \in [0.15, 1.00]$ varies by `0.87` nats (`-693.66` to `-692.79`) while $\hat{R}_0 - 1$ shifts +74% (`0.053` → `0.092`).

2. **Full 104-Dim Joint Bayesian NUTS on Ebola Makona (`HKY85 + StrictClock + 99 heights + InfectionAgeCoalescentPrior`, 320 iters / 120 burnin)**:
   - Fixing $\text{CV}^2 = 1.0$ (Markovian) yields $R_0 = 1.290 \pm 0.012$ (`ESS = 199`, 23.2 s).
   - Fixing $\text{CV}^2 = 0.37$ (WHO 2014 SI 15.3 ± 9.3 d) yields $R_0 = 1.203 \pm 0.007$ (`ESS = 230`, 24.1 s) — separated by **> 7 posterior SD** despite indistinguishable log-joint (`-30328.4` vs `-30330.0`).
   - Jointly sampling `cv2` with `NUTSOperator(step_size = 0.01, target_accept = 0.85, dense_core = true)` converges cleanly in 30–33 s (1-bin) / 98 s (4-bin) across `Gamma` (`R0 = 1.235 ± 0.049`, `cor(R0, cv2) = +0.98`), `LogNormal` (`1.221 ± 0.041`, `+0.97`), `Weibull` (`1.268 ± 0.083`, `+0.99`), and 4-bin `Gamma` (`1.249 ± 0.063`, `+0.98`), propagating shape uncertainty honestly rather than hiding it behind an arbitrary fixed-$\text{CV}^2$ assumption.

3. **Practical Initialization Note**:
   - Initializing a peaked-kernel chain at the Markovian MLE ($R_0 = 1.339$ for $\text{CV}^2 = 0.37$) places the trajectory on the early-extinction cliff ($\Delta\ell \approx -330$), stalling dual averaging at default `step_size = 0.05`. Initializing each kernel from its own profile MLE with `step_size = 0.01, target_accept = 0.85, dense_core = true` eliminates stalls completely.
