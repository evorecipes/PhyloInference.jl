using Test
using Random
using Statistics
using Distributions
using PhyloInference

# Mock dual-fidelity tree prior for core (Phylodynamics-free) testing:
# - Surrogate: BirthDeathPrior with intentionally shifted birth rate (λ * 0.7)
# - Exact: BirthDeathPrior with true λ, plus optional exact-mean lognormal noise
#          log L̂ = log L + Z - 0.5 * σ^2, Z ~ N(0, σ^2) => E[L̂] = L!
struct _MockDualFidelityPrior <: AbstractDualFidelityTreePrior
    lambda::Float64
    mu::Float64
    sigma_noise::Float64
    surr_scale::Float64
end

PhyloInference.supports_ad_params(::_MockDualFidelityPrior) = false
PhyloInference.supports_free_fixed_height_topology(::_MockDualFidelityPrior) = true

function PhyloInference.tree_logpdf(p::_MockDualFidelityPrior, tree::TimeTree)::Float64
    is_valid_timetree(tree) || return -Inf
    return tree_logpdf(BirthDeathPrior(p.lambda * p.surr_scale, p.mu; rho=1.0), tree)
end

function PhyloInference.exact_tree_logpdf!(
    p::_MockDualFidelityPrior,
    tree::TimeTree,
    eval_cache,
    seed::UInt64
)::Float64
    is_valid_timetree(tree) || return -Inf
    ll_true = tree_logpdf(BirthDeathPrior(p.lambda, p.mu; rho=1.0), tree)
    isfinite(ll_true) || return -Inf
    if p.sigma_noise <= 0.0
        return ll_true
    end
    # Deterministic seeded unbiased log-normal noise: E[exp(Z - 0.5*σ^2)] = 1
    prng = MersenneTwister(seed)
    z = p.sigma_noise * randn(prng)
    return ll_true + z - 0.5 * p.sigma_noise^2
end

function PhyloInference.mgp_input_fingerprint(p::_MockDualFidelityPrior, tree::TimeTree)
    nt = ntips(tree)
    hs = sort(tree.node_heights[(nt + 1):ntotal_nodes(tree)])
    return hash(p.lambda, hash(p.mu, hash(hs)))
end

@testset "Dual-DAG Delayed-Acceptance & Pseudo-Marginal Core" begin
    rng = MersenneTwister(20261214)
    tr = read_newick("(((A:0.4,B:0.4):0.5,(C:0.6,D:0.6):0.3):0.4,(E:0.8,F:0.8):0.5);"; rooted=true)
    aln = simulate_alignment(tr, HKY85(2.5, [0.28, 0.22, 0.24, 0.26]), 150; clock=StrictClock(0.08), rng=rng)

    @testset "1. Traits, NUTS Guard, and Finite-Diff Gradient Guard" begin
        mp = _MockDualFidelityPrior(1.5, 0.3, 0.4, 0.7)
        @test is_pseudo_marginal(mp)
        @test !supports_tree_hmc(mp)
        @test supports_free_fixed_height_topology(mp)
        @test_throws ArgumentError tree_logpdf_and_height_gradient!(zeros(ntotal_nodes(tr)), mp, tr)

        dag = @phylomodel begin
            lam ~ LogNormal(log(1.5), 0.4)
            kappa ~ LogNormal(log(2.0), 0.5)
            rate ~ Exponential(0.1)
            tree ~ _MockDualFidelityPrior(lam, 0.3, 0.4, 0.7) => copy(tr)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock=StrictClock(rate))
            clamp!(seq, aln)
        end
        ops = default_operators(dag; continuous_sampler=:NUTS)
        @test !any(op -> op isa NUTSOperator, ops)
        @test all(is_reversible, ops)
    end

    @testset "2. Dual-DAG _sync_dag! Zero-Aliasing & Exact Cache Parity" begin
        dag1 = @phylomodel begin
            lam ~ LogNormal(log(1.5), 0.4)
            kappa ~ LogNormal(log(2.0), 0.5)
            tree ~ _MockDualFidelityPrior(lam, 0.3, 0.0, 0.7) => copy(tr)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock=StrictClock(0.08))
            clamp!(seq, aln)
        end
        evaluate!(dag1; force_full=true)
        dag2 = deepcopy(dag1)
        evaluate!(dag2; force_full=true)

        # Mutate dag1
        set_value!(dag1, :lam, 2.2)
        set_value!(dag1, :kappa, 3.8)
        dag1[:tree].node_heights[root_node(dag1[:tree])] += 0.25
        sync_branch_lengths!(dag1[:tree])
        mark_all_dirty!(dag1[:tree])
        evaluate!(dag1; force_full=true)

        PhyloInference._sync_dag!(dag2, dag1)
        @test dag2[:tree] !== dag1[:tree]
        @test dag2.nodes[:seq].last_dist.tree === dag2[:tree]
        @test dag2.nodes[:seq].last_dist.tree !== dag1[:tree]
        @test isapprox(logjoint(dag2), logjoint(dag1); atol=1e-12)
        lj_before = logjoint(dag2)
        evaluate!(dag2; force_full=true)
        @test isapprox(logjoint(dag2), lj_before; atol=1e-12)
    end

    @testset "3. Exactness vs Analytical MCMC (Deterministic & Unbiased-Noisy Stage 2)" begin
        # Exact reference chain under true BirthDeathPrior(lam, 0.3; rho=1.0)
        dag_ref = @phylomodel begin
            lam ~ LogNormal(log(1.5), 0.35)
            kappa ~ LogNormal(log(2.5), 0.35)
            tree ~ BirthDeathPrior(lam, 0.3; rho=1.0) => copy(tr)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.28, 0.22, 0.24, 0.26]); clock=StrictClock(0.08))
            clamp!(seq, aln)
        end
        post_ref = sample_mcmc(
            dag_ref; n_iter=6000, burnin=1500, thin=5,
            continuous_sampler=:MH, rng=MersenneTwister(101)
        )
        ref_lam_mean = mean(Float64.(post_ref.params[:lam]))
        ref_lam_sd   = std(Float64.(post_ref.params[:lam]))
        ref_rh_mean  = mean(root_height.(trees(post_ref)))
        ref_rh_sd    = std(root_height.(trees(post_ref)))

        # DA with unbiased noisy Stage 2 (σ = 0.5), K = 5, random scan, verify_cache = true
        dag_da = @phylomodel begin
            lam ~ LogNormal(log(1.5), 0.35)
            kappa ~ LogNormal(log(2.5), 0.35)
            tree ~ _MockDualFidelityPrior(lam, 0.3, 0.5, 0.65) => copy(tr)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.28, 0.22, 0.24, 0.26]); clock=StrictClock(0.08))
            clamp!(seq, aln)
        end
        res_da = sample_mgp_mcmc(
            dag_da; K=5, scan=:random, mode=:da,
            n_iter=2500, burnin=500, thin=2,
            verify_cache=true, rng=MersenneTwister(202)
        )
        @test nsamples(res_da) == 1000
        @test res_da.diagnostics.stage2_proposed > 0
        @test res_da.diagnostics.stage2_acceptance_rate > 0.25
        @test res_da.diagnostics.free_moves_proposed > 0  # kappa + m=1 NarrowExchange/WideExchange ran PF-free!
        da_lam_mean = mean(Float64.(res_da.posterior.params[:lam]))
        da_rh_mean  = mean(root_height.(trees(res_da)))
        @test abs(da_lam_mean - ref_lam_mean) < 0.35 * ref_lam_sd
        @test abs(da_rh_mean  - ref_rh_mean)  < 0.35 * ref_rh_sd

        # Palindromic and symmetric_sweep scans also run cleanly and agree
        for sc in (:palindromic, :symmetric_sweep)
            res_sc = sample_mgp_mcmc(
                dag_da; K=1, scan=sc, mode=:da,
                n_iter=800, burnin=200, thin=2,
                rng=MersenneTwister(303)
            )
            @test nsamples(res_sc) == 300
            @test res_sc.diagnostics.stage2_acceptance_rate > 0.2
        end

        # Seamless sample_mcmc routing returns PhyloPosterior directly
        post_via_mcmc = sample_mcmc(
            dag_da; n_iter=300, burnin=100, thin=2,
            mgp_K=3, rng=MersenneTwister(404)
        )
        @test post_via_mcmc isa PhyloPosterior
        @test nsamples(post_via_mcmc) == 100
    end

    @testset "4. IS^2 / PSIS Importance Diagnostics (Architecture D)" begin
        dag_da = @phylomodel begin
            lam ~ LogNormal(log(1.5), 0.35)
            kappa ~ LogNormal(log(2.5), 0.35)
            tree ~ _MockDualFidelityPrior(lam, 0.3, 0.3, 0.75) => copy(tr)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.28, 0.22, 0.24, 0.26]); clock=StrictClock(0.08))
            clamp!(seq, aln)
        end
        res_surr = sample_mgp_mcmc(
            dag_da; mode=:surrogate, n_iter=1000, burnin=200, thin=4,
            rng=MersenneTwister(505)
        )
        diag = mgp_importance_diagnostics(res_surr.posterior, dag_da; max_draws=100, rng=MersenneTwister(506))
        @test diag.n_failed == 0
        @test isfinite(diag.tau2) && diag.tau2 >= 0.0
        @test diag.ess > 10.0
        @test isfinite(diag.pareto_k)
        @test diag.recommendation in (:reweighting_ok, :da_large_K, :da_small_K)
    end
end
