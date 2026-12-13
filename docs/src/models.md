# [Models & Likelihood Backends](@id models)

## Substitution Models & Alphabets

`PhyloInference.jl` supports four sequence alphabets (`DNAAlphabet`, `RNAAlphabet`, `AAAlphabet`, `CodonAlphabet`) plus arbitrary discrete trait alphabets (`DiscreteTraitAlphabet`):

```@example models
using PhyloInference, Printf

q_dna = GTR([1.0, 4.0, 1.0, 1.0, 4.0, 1.0], [0.30, 0.20, 0.20, 0.30])
q_aa  = LG()
q_cod = GY94(0.3, 3.0)
q_mix = MixtureSubstitutionModel([JC69(), HKY85(4.0, [0.3, 0.2, 0.2, 0.3])], [0.5, 0.5])

for (name, m) in (("GTR (DNA)", q_dna), ("LG (AA)", q_aa), ("GY94 (Codon)", q_cod), ("Mixture", q_mix))
    @printf("%-14s nstates = %2d\n", name, nstates(alphabet(m)))
end
```

## Rate Heterogeneity (RHAS) & Molecular Clocks

Combine any substitution model with `UniformRates()`, `DiscreteGamma(alpha, 4)` (`method = :mean` or `:median`), `InvariantSites(pinv)`, `GammaInvariant(alpha, pinv, 4)`, or `FreeRate(rates, weights)`, and any clock (`NoClock`, `StrictClock`, `UCLNClock`, `UCEDClock`, `LocalClock`):

```@example models
rm_g4 = DiscreteGamma(0.5, 4; method = :median)
@printf("Gamma4 median rates: %s\n", string(round.(category_rates(rm_g4); digits = 3)))
```

## Likelihood Backends

Pass `backend = ...` to `PhyloCTMC(...)`:

| Backend | Best For | Key Property |
|---|---|---|
| `AutoBackend()` | Default general use | Automatically picks `ExactRepeatBackend()` vs `NativeBackend()` |
| `NativeBackend()` | Medium/large alignments & all gradients/ML | Double-buffered FP64 cache with lazy adjoint buffers (`3.1×–3.4×` lower RAM) |
| `ExactRepeatBackend()` | Large low-divergence viral outbreaks (`n = 50..1,600+`) | Hybrid tiered site-repeat compression + 8-thread SIMD near root |
| `Float32Backend()` | Large 20-state AA & 61-state Codon supermatrices | Pure-FP32 SIMD/SGEMM with FP64 root accumulation (`3.3×–5.4×` lower RAM) |
| `BeagleBackend()` | Optional `libhmsbeagle` v4 CPU/GPU comparison | Direct `Libdl`/`ccall` C-API wrapper (`beagle_available()`) |

```@example models
using Random

rng = MersenneTwister(101)
tr = read_newick("(((A:0.05,B:0.05):0.05,(C:0.05,D:0.05):0.05):0.05,((E:0.05,F:0.05):0.05,(G:0.05,H:0.05):0.05):0.05);"; rooted = true)
aln = simulate_alignment(tr, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 1000; clock = StrictClock(0.2), rng = rng)

Q_b = HKY85(3.0, [0.25, 0.25, 0.25, 0.25])
rm_b = UniformRates()
clk_b = StrictClock(0.2)

ll_nat = tree_loglikelihood!(make_likelihood_cache(NativeBackend(), aln, tr, Q_b, rm_b), tr, Q_b, rm_b, clk_b; force_full = true)
ll_rep = tree_loglikelihood!(make_likelihood_cache(ExactRepeatBackend(), aln, tr, Q_b, rm_b), tr, Q_b, rm_b, clk_b; force_full = true)
ll_f32 = tree_loglikelihood!(make_likelihood_cache(Float32Backend(), aln, tr, Q_b, rm_b), tr, Q_b, rm_b, clk_b; force_full = true)

@printf("Native      : %.8f\nExactRepeat : %.8f (|diff| = %.2e)\nFloat32     : %.8f (rel_diff = %.2e)\n",
        ll_nat, ll_rep, abs(ll_rep - ll_nat), ll_f32, abs(ll_f32 - ll_nat) / abs(ll_nat))
```
