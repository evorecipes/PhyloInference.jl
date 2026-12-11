---
type: Reference
title: Substitution Models, RHAS, Clocks, and Tree Priors
description: Mathematical specifications and normalization invariants for nucleotide, codon, amino acid, mixture, site-rate, molecular clock, and coalescent/birth-death tree prior models.
tags: [models, substitution, codon, amino-acid, rhas, clocks, treepriors]
status: stable
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T16:25:00Z" }
sources:
  - id: yang-1994
    resource: https://doi.org/10.1007/BF00160154
    title: "Maximum likelihood phylogenetic estimation from DNA sequences with variable rates over sites: Approximate methods"
  - id: le-gascuel-2008
    resource: https://doi.org/10.1093/molbev/msn067
    title: "An Improved General Amino Acid Replacement Matrix"
  - id: stadler-2013
    resource: https://doi.org/10.1073/pnas.1207965110
    title: "Birth-death skyline plot reveals temporal changes of epidemic spread in HIV and hepatitis C virus (HCV)"
---

# Substitution Models

All reversible substitution models satisfy detailed balance ($\pi_i Q_{ij} = \pi_j Q_{ji}$), zero row sums ($\sum_j Q_{ij} = 0$), and unit expected substitution rate normalization ($-\sum_i \pi_i Q_{ii} = 1$). General reversible models (`GTR`, `MG94`, `GY94`, `EmpiricalCodonModel`, `LG`, `WAG`, `JTT`, `Dayhoff`, `GTR_AA`) are diagonalized via the symmetric similarity transform $A = \Pi^{1/2} Q \Pi^{-1/2} = V \Lambda V^\top$, guaranteeing real eigenvalues and orthogonal eigenvectors.

| Family | Models | Acceleration |
| :--- | :--- | :--- |
| Nucleotide (4-state) | `JC69`, `K80`, `F81`, `HKY85`, `TN93`, `GTR` | Exact closed-form $P(t)$ & $P'(t)$ for `JC69`–`TN93`; unrolled 4-state eigen for `GTR` |
| Codon (60–62 sense states) | `MG94` (F1x4/F3x4), `GY94`, `EmpiricalCodonModel` (`ECM_default`) | Configurable NCBI `GeneticCode`; $\omega = dN/dS$, $\kappa$ |
| Amino Acid (20-state) | `LG`[^le-gascuel-2008], `WAG`, `JTT`, `Dayhoff`, `PoissonAA`, `GTR_AA` | Canonical `ARNDCQEGHILKMFPSTWYV` order; supports `+F` overrides |
| Mixtures | `MixtureSubstitutionModel` | Arbitrary weighted mixtures of substitution matrices / profiles |

# Rate Heterogeneity Across Sites (RHAS)

- `UniformRates`: 1 category, rate `1.0`.
- `DiscreteGamma(alpha, ncat)` (`+G`): Yang (1994)[^yang-1994] exact conditional category means via incomplete gamma quantiles; mean rate equals `1.0`.
- `InvariantSites(pinv)` (`+I`) and `GammaInvariant(alpha, pinv, ncat)` (`+I+G`): category 1 has rate `0.0` (weight `pinv`), variable categories scaled so overall mean rate equals `1.0`.
- `FreeRate(rates, weights)` (`+R`): unconstrained $K$-category mixture normalized to mean rate `1.0`.

# Molecular Clocks

- `NoClock` (for `UnrootedTree`), `StrictClock(rate)`, `UncorrelatedRelaxedClock` (`UCLNClock`, `UCEDClock`), and `LocalClock(base_rate, clade_multipliers)`.

# Tree Priors

- **Unrooted**: `UniformTreePrior` (optional i.i.d. branch-length prior).
- **Birth-Death**: `YulePrior`, `BirthDeathPrior` (Stadler 2009/2010), and `BirthDeathSkylinePrior` (BDSKY)[^stadler-2013].
- **Coalescent**: `ConstantCoalescentPrior`, `SkylineCoalescentPrior` (BSP), and `SkygridCoalescentPrior` (piecewise-constant grid + first-order GMRF smoothing), all supporting both homochronous and heterochronous tip dates.
- **Structured Coalescent Hook**: `AbstractStructuredCoalescentPrior` implemented in `PhyloInferencePhylodynamicsExt` (see [ADR-002](../architecture/adr-002-phylodynamics-integration.md)).

[^yang-1994]: Yang (1994), Journal of Molecular Evolution 39:306-314.
[^le-gascuel-2008]: Le & Gascuel (2008), Molecular Biology and Evolution 25(7):1307-1320.
[^stadler-2013]: Stadler et al. (2013), PNAS 110(1):228-233.
