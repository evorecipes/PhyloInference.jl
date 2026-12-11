---
type: Attested Computation
title: Full PhyloInference.jl Test & OKF Verification Suite
description: Sanctioned Julia test command verifying Phases 1-6, exact CTMC invariants, O(N) gradients, Yule Hastings ratios, and OKF v0.3 wiki conformance.
tags: [validation, tests, attested]
status: stable
runtime: julia
executor:
  resource: /references/validate_okf.jl
  receipt: [exit_code, passed_count, failed_count]
attester:
  resource: /references/attest_suite.jl
generated: { by: antigravity/gemini-4-neon, at: "2026-12-10T17:22:00Z" }
verified: { by: "process:julia-pkg-test", at: "2026-12-10T17:23:00Z" }
---

# Computation

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Runs the complete unit, analytical invariant, finite-difference gradient, Yule prior-only MCMC Hastings-ratio, ML/MAP/NUTS recovery, extension syntax, and OKF v0.3 conformance test suites.
