using LinearAlgebra
using Distributions

function verify_ctmc_invariants(m::AbstractSubstitutionModel; name::String = string(typeof(m)))
    ns = nstates(m)
    pi = frequencies(m)
    Q = rate_matrix(m)

    # 1. Stationary frequencies valid
    @test length(pi) == ns
    @test all(>(0.0), pi)
    @test isapprox(sum(pi), 1.0; atol=1e-10)

    # 2. Row sums of Q are 0, off-diagonals >= 0
    @test all(i -> isapprox(sum(Q[i, :]), 0.0; atol=1e-10), 1:ns)
    @test all(i -> all(j -> i == j || Q[i, j] >= -1e-14, 1:ns), 1:ns)

    # 3. Unit rate normalization: -sum(pi_i * Q_ii) == 1.0
    @test isapprox(-sum(pi[i] * Q[i, i] for i in 1:ns), 1.0; atol=1e-10)

    # 4. Detailed balance: pi_i Q_ij == pi_j Q_ji
    max_db_err = maximum(abs(pi[i] * Q[i, j] - pi[j] * Q[j, i]) for i in 1:ns, j in 1:ns)
    @test max_db_err < 1e-10

    # 5. Semigroup property P(t1) * P(t2) == P(t1 + t2) & row-stochasticity
    t1, t2 = 0.13, 0.27
    P1 = transition_matrix(m, t1)
    P2 = transition_matrix(m, t2)
    P12 = transition_matrix(m, t1 + t2)
    @test all(x -> x >= -1e-12, P1)
    @test all(i -> isapprox(sum(P1[i, :]), 1.0; atol=1e-10), 1:ns)
    @test isapprox(P1 * P2, P12; atol=1e-9)

    # 6. Exact transition derivative P'(t) == Q * P(t) == central finite difference
    P = Matrix{Float64}(undef, ns, ns)
    dP = Matrix{Float64}(undef, ns, ns)
    transition_and_derivative!(P, dP, m, 0.25)
    @test isapprox(dP, Q * P; atol=1e-9)
    eps_t = 1e-6
    dP_fd = (transition_matrix(m, 0.25 + eps_t) - transition_matrix(m, 0.25 - eps_t)) / (2 * eps_t)
    @test isapprox(dP, dP_fd; atol=1e-7)

    # 7. Exact agreement with matrix exponential exp(Q * t)
    @test isapprox(P, exp(Q * 0.25); atol=1e-9)
end

@testset "Phase 2: Substitution Models, RHAS, Clocks & Tree Priors" begin
    @testset "Nucleotide Models (JC69, K80, F81, HKY85, TN93, GTR)" begin
        verify_ctmc_invariants(JC69())
        verify_ctmc_invariants(K80(2.5))
        verify_ctmc_invariants(F81([0.3, 0.2, 0.2, 0.3]))
        verify_ctmc_invariants(HKY85(3.2, [0.32, 0.18, 0.22, 0.28]))
        verify_ctmc_invariants(TN93(4.0, 2.5, [0.32, 0.18, 0.22, 0.28]))
        verify_ctmc_invariants(GTR([1.0, 4.0, 1.2, 0.8, 3.5, 1.0], [0.3, 0.2, 0.25, 0.25]))

        # Nested model equivalences: HKY85(kappa, pi) == GTR([1, kappa, 1, 1, kappa, 1], pi)
        pi = [0.3, 0.2, 0.22, 0.28]
        hky = HKY85(3.5, pi)
        gtr_eq = GTR([1.0, 3.5, 1.0, 1.0, 3.5, 1.0], pi)
        @test isapprox(transition_matrix(hky, 0.4), transition_matrix(gtr_eq, 0.4); atol=1e-11)
    end

    @testset "Codon Models (MG94, GY94, EmpiricalCodonModel)" begin
        verify_ctmc_invariants(MG94(0.35, 2.5, [0.3, 0.2, 0.25, 0.25]))
        # F3x4 position-specific MG94
        f3x4 = [0.3 0.2 0.3 0.2; 0.25 0.25 0.2 0.3; 0.15 0.35 0.35 0.15]
        verify_ctmc_invariants(MG94(1.4, 3.0, f3x4))
        verify_ctmc_invariants(GY94(0.5, 2.0))
        verify_ctmc_invariants(ECM_default(omega=0.6, kappa=2.2))

        # Vertebrate mitochondrial genetic code (60 sense codons)
        mt_alpha = CodonAlphabet(VERTEBRATE_MITOCHONDRIAL_CODE)
        verify_ctmc_invariants(GY94(0.2, 4.0; alphabet=mt_alpha))
    end

    @testset "Amino Acid Models (LG, WAG, JTT, Dayhoff, PoissonAA, GTR_AA)" begin
        verify_ctmc_invariants(LG())
        verify_ctmc_invariants(WAG())
        verify_ctmc_invariants(JTT())
        verify_ctmc_invariants(Dayhoff())
        verify_ctmc_invariants(PoissonAA())
        # LG+F with custom frequencies
        custom_f = normalize(collect(1.0:20.0), 1)
        verify_ctmc_invariants(LG(custom_f))
        verify_ctmc_invariants(GTR_AA(ones(190), custom_f))
    end

    @testset "Mixture Substitution Models" begin
        c1 = GY94(0.1, 2.0)
        c2 = GY94(1.0, 2.0)
        c3 = GY94(3.5, 2.0)
        mix = MixtureSubstitutionModel([c1, c2, c3], [0.5, 0.3, 0.2])
        @test ncomponents(mix) == 3
        @test nstates(mix) == 61
        @test isapprox(sum(mix.weights), 1.0; atol=1e-12)
    end

    @testset "RHAS Models (+G, +I, +I+G, +R)" begin
        u = UniformRates()
        @test ncategories(u) == 1 && category_rates(u) == [1.0]

        dg = DiscreteGamma(0.5, 4)
        @test ncategories(dg) == 4
        @test isapprox(dot(category_weights(dg), category_rates(dg)), 1.0; atol=1e-10)
        @test issorted(category_rates(dg))

        dg_med = DiscreteGamma(0.5, 4; method=:median)
        @test isapprox(dot(category_weights(dg_med), category_rates(dg_med)), 1.0; atol=1e-10)

        inv_m = InvariantSites(0.3)
        @test ncategories(inv_m) == 2
        @test category_rates(inv_m)[1] == 0.0
        @test isapprox(dot(category_weights(inv_m), category_rates(inv_m)), 1.0; atol=1e-12)

        gi = GammaInvariant(0.8, 0.25, 4)
        @test ncategories(gi) == 5
        @test category_rates(gi)[1] == 0.0
        @test isapprox(sum(category_weights(gi)), 1.0; atol=1e-12)
        @test isapprox(dot(category_weights(gi), category_rates(gi)), 1.0; atol=1e-10)

        fr = FreeRate([0.1, 1.0, 5.0], [0.5, 0.3, 0.2])
        @test ncategories(fr) == 3
        @test isapprox(dot(category_weights(fr), category_rates(fr)), 1.0; atol=1e-12)
    end

    @testset "Molecular Clocks" begin
        tt = read_newick("((A:1.0,B:1.0):2.0,(C:1.5,D:1.5):1.5);"; rooted=true)
        sc = StrictClock(0.01)
        subs = branch_substitutions(sc, tt)
        @test isapprox(subs[1], 0.01; atol=1e-12)
        @test subs[root_node(tt)] == 0.0

        ntot = ntotal_nodes(tt)
        ucln = UCLNClock(fill(0.01, ntot), 0.01, 0.5)
        @test isfinite(clock_logprior(ucln, tt))
        @test isapprox(branch_substitutions(ucln, tt)[1], 0.01; atol=1e-12)

        lc = LocalClock(0.01, Dict(tt.children[root_node(tt)][1] => 2.0))
        lc_rates = effective_branch_rates(lc, tt)
        c1 = tt.children[root_node(tt)][1]
        @test isapprox(lc_rates[c1], 0.02; atol=1e-12)
        @test isapprox(lc_rates[tt.children[c1][1]], 0.02; atol=1e-12)
    end

    @testset "Tree Priors (Yule, BD, BDSKY, Constant/Skyline/Skygrid Coalescent)" begin
        # 4-tip ultrametric tree: cherries at h=1.0 and h=1.5, root at h=3.0
        tt = read_newick("((A:1.0,B:1.0):2.0,(C:1.5,D:1.5):1.5);"; rooted=true)

        # Yule exact formula
        lam = 0.7
        yp = YulePrior(lam)
        @test isapprox(tree_logpdf(yp, tt), 3 * log(lam) - lam * tree_length(tt); atol=1e-12)

        # BirthDeath reduces to Yule (up to conditioning) when mu=0, psi=0, rho=1
        bd_yule = BirthDeathPrior(lam, 0.0; rho=1.0, condition_on_root=false)
        @test isapprox(tree_logpdf(bd_yule, tt), tree_logpdf(yp, tt); atol=1e-10)

        # General BirthDeath & BDSKY finite & consistent when BDSKY has constant rates
        bd = BirthDeathPrior(0.8, 0.3; rho=0.5, condition_on_root=false)
        bdsky_const = BirthDeathSkylinePrior([0.8, 0.8], [0.3, 0.3], [0.0, 0.0], [1.2]; rho=0.5)
        @test isfinite(tree_logpdf(bd, tt))
        @test isapprox(tree_logpdf(bd, tt), tree_logpdf(bdsky_const, tt); atol=1e-9)

        # Constant coalescent exact analytical check:
        # [0, 1.0]: k=4 (C(4,2)=6, dt=1.0)
        # [1.0, 1.5]: k=3 (C(3,2)=3, dt=0.5)
        # [1.5, 3.0]: k=2 (C(2,2)=1, dt=1.5)
        # Total coalescent rate integral = 6*1.0 + 3*0.5 + 1*1.5 = 9.0
        Ne = 2.5
        cc = ConstantCoalescentPrior(Ne)
        expected_cc = -3 * log(Ne) - 9.0 / Ne
        @test isapprox(tree_logpdf(cc, tt), expected_cc; atol=1e-12)

        # Skyline with constant Ne equals ConstantCoalescent
        sky = SkylineCoalescentPrior([Ne, Ne], [1, 2])
        @test isapprox(tree_logpdf(sky, tt), expected_cc; atol=1e-12)

        # Skygrid with constant log_Ne (without GMRF) equals ConstantCoalescent
        sg = SkygridCoalescentPrior(fill(log(Ne), 3), [0.8, 2.0]; include_gmrf_prior=false)
        @test isapprox(tree_logpdf(sg, tt), expected_cc; atol=1e-12)

        # Heterochronous coalescent test
        tt_het = read_newick("((tip1[&time=10.0]:2.0,tip2[&time=12.0]:4.0):3.0,tip3[&time=11.0]:6.0);"; rooted=true)
        @test isfinite(tree_logpdf(ConstantCoalescentPrior(5.0), tt_het))
    end
end
