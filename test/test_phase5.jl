using Random
using Statistics
using Distributions

@testset "Phase 5: ML, MAP, MCMC+NUTS Hybrid & Hastings-Ratio Validation" begin
    @testset "ML Topology & Parameter Recovery (Unrooted HKY85 DNA)" begin
        rng = MersenneTwister(301)
        true_tree = read_newick("((A:0.08,B:0.09):0.15,(C:0.07,D:0.10):0.14,E:0.12);"; rooted=false)
        true_kappa = 4.0
        true_pi = [0.3, 0.2, 0.22, 0.28]
        aln = simulate_alignment(true_tree, HKY85(true_kappa, true_pi), 800; rng=rng)

        # Start from a WRONG topology ((A,C),(B,D),E) and wrong kappa=1.0!
        wrong_tree = read_newick("((A:0.1,C:0.1):0.1,(B:0.1,D:0.1):0.1,E:0.1);"; rooted=false)
        @test rf_distance(wrong_tree, true_tree) > 0

        emp_pi = empirical_frequencies(aln)
        model = @phylomodel begin
            pi <- emp_pi
            kappa ~ LogNormal(0.0, 1.0)
            Q := HKY85(kappa, pi)
            tree ~ (UniformTreePrior(branch_prior=Exponential(0.1)) => wrong_tree)
            seq ~ PhyloCTMC(tree, Q)
            clamp!(seq, aln)
        end

        res = fit_ml(model; optimize_topology=true, max_rounds=8)
        @test res.mode == :ML
        @test isfinite(res.loglikelihood)
        @test rf_distance(res.trees[:tree], true_tree) == 0 # exact topology recovered!
        @test abs(res.params[:kappa] - true_kappa) < 1.2   # kappa close to 4.0
        @test abs(tree_length(res.trees[:tree]) - tree_length(true_tree)) < 0.15
    end

    @testset "ML Codon dN/dS (GY94 omega) & Mixed DNA+AA Partitioned Recovery" begin
        rng = MersenneTwister(302)
        true_tree = read_newick("((A:0.12,B:0.10):0.15,(C:0.11,D:0.13):0.14);"; rooted=false)
        true_omega = 0.25
        true_kappa = 3.0
        aln_cod = simulate_alignment(true_tree, GY94(true_omega, true_kappa), 150; rng=rng)
        aln_aa  = simulate_alignment(true_tree, LG(), 120; rng=rng)

        init_tr = neighbor_joining(aln_aa)
        model = @phylomodel begin
            omega ~ LogNormal(0.0, 1.0)
            kappa ~ LogNormal(0.0, 1.0)
            Q_cod := GY94(omega, kappa)
            Q_aa  := LG()
            tree  ~ (UniformTreePrior() => init_tr)
            seq_cod ~ PhyloCTMC(tree, Q_cod)
            seq_aa  ~ PhyloCTMC(tree, Q_aa)
            clamp!(seq_cod, aln_cod)
            clamp!(seq_aa,  aln_aa)
        end

        res = fit_ml(model; optimize_topology=true, max_rounds=4, max_lbfgs_iters=40)
        @test isfinite(res.loglikelihood)
        @test 0.05 < res.params[:omega] < 0.7  # clearly identifies purifying selection ω ≈ 0.25
        @test 1.2 < res.params[:kappa] < 6.0
    end

    @testset "MAP Estimation on Dated Heterochronous TimeTree" begin
        rng = MersenneTwister(303)
        true_tt = read_newick("((A[&time=10.0]:0.5,B[&time=10.5]:1.0):0.5,(C[&time=11.0]:1.2,D[&time=11.0]:1.2):0.8);"; rooted=true)
        true_rate = 0.15
        aln = simulate_alignment(true_tt, JC69(), 500; clock=StrictClock(true_rate), rng=rng)

        init_tt = read_newick("((A[&time=10.0]:1.5,B[&time=10.5]:2.0):1.0,(C[&time=11.0]:2.0,D[&time=11.0]:2.0):1.0);"; rooted=true)
        model = @phylomodel begin
            rate  ~ LogNormal(log(0.15), 0.5)
            Ne    ~ LogNormal(log(2.0), 0.5)
            Q     := JC69()
            clock := StrictClock(rate)
            tree  ~ (ConstantCoalescentPrior(Ne) => init_tt)
            seq   ~ PhyloCTMC(tree, Q; clock=clock)
            clamp!(seq, aln)
        end

        lj_init = logjoint(model)
        res = fit_map(model; optimize_topology=false, max_rounds=5)
        @test res.mode == :MAP
        @test res.logjoint > lj_init + 5.0
        @test is_valid_timetree(res.trees[:tree])
        @test abs(res.params[:rate] - true_rate) < 0.08
    end

    @testset "Exact Prior-Only MCMC Hastings Ratio Verification (Yule n=3)" begin
        # Exact analytical Yule(λ=1.0) on n=3 homochronous tips:
        # h1 ~ Exp(3) (mean 1/3), h2 - h1 ~ Exp(2) (mean 1/2) => E[root_height] = 5/6 ≈ 0.83333
        # Exact E[tree_length] = E[2*h2 + h1] = E[2*(h2-h1) + 3*h1] = 2*(1/2) + 3*(1/3) = 2.0!
        # And all 3 rooted topologies are equally likely (1/3 each)!
        rng = MersenneTwister(304)
        init_tt = read_newick("((A:0.4,B:0.4):0.5,C:0.9);"; rooted=true)

        # 1. Verify ALL BEAST-style tree operators (:MH) against exact analytical Yule moments!
        model_mh = @phylomodel begin
            tree ~ (YulePrior(1.0) => init_tt)
        end
        post_mh = sample_mcmc(model_mh; n_iter=12_000, burnin=2_000, thin=2, continuous_sampler=:MH, rng=rng)
        rhs = [root_height(tr) for tr in post_mh.trees[:tree]]
        tls = [tree_length(tr) for tr in post_mh.trees[:tree]]
        @test isapprox(mean(rhs), 5.0 / 6.0; atol=0.08)
        @test isapprox(mean(tls), 2.0; atol=0.15)
        # Check all 3 rooted cherry clades appear near 1/3 frequency
        creds = clade_credibilities(TimeTree[tr for tr in post_mh.trees[:tree]])
        cherry_probs = [v for (k, v) in creds if length(k) == 2]
        @test length(cherry_probs) == 3
        @test all(p -> 0.22 < p < 0.45, cherry_probs)

        # 2. Verify NUTS + TimeTreeHeightBijector Jacobian against exact analytical Yule moments!
        model_nuts = @phylomodel begin
            tree ~ (YulePrior(1.0) => init_tt)
        end
        post_nuts = sample_mcmc(model_nuts; n_iter=1_200, burnin=300, thin=1, continuous_sampler=:NUTS, include_topology=true, nuts_max_depth=4, rng=MersenneTwister(305))
        rhs_n = [root_height(tr) for tr in post_nuts.trees[:tree]]
        tls_n = [tree_length(tr) for tr in post_nuts.trees[:tree]]
        @test isapprox(mean(rhs_n), 5.0 / 6.0; atol=0.15)
        @test isapprox(mean(tls_n), 2.0; atol=0.25)
    end

    @testset "Full Bayesian MCMC + NUTS Hybrid Inference, MCC Tree & BEAST Export" begin
        rng = MersenneTwister(306)
        true_tt = read_newick("((A[&time=10.0]:0.5,B[&time=10.5]:1.0):0.5,(C[&time=11.0]:1.2,D[&time=11.0]:1.2):0.8);"; rooted=true)
        true_kappa = 3.0
        true_rate = 0.12
        aln = simulate_alignment(true_tt, HKY85(true_kappa, [0.25, 0.25, 0.25, 0.25]), 400; clock=StrictClock(true_rate), rng=rng)

        model = @phylomodel begin
            pi    <- [0.25, 0.25, 0.25, 0.25]
            kappa ~ LogNormal(1.0, 0.6)
            rate  ~ LogNormal(log(0.12), 0.5)
            Ne    ~ LogNormal(log(2.0), 0.6)
            Q     := HKY85(kappa, pi)
            clock := StrictClock(rate)
            tree  ~ (ConstantCoalescentPrior(Ne) => copy(true_tt))
            seq   ~ PhyloCTMC(tree, Q; clock=clock)
            clamp!(seq, aln)
        end

        post = sample_mcmc(model; n_iter=350, burnin=100, thin=2, continuous_sampler=:NUTS, nuts_max_depth=4, rng=rng)
        @test nsamples(post) == 125
        summ = summarize_posterior(post)
        @test haskey(summ, "kappa")
        @test haskey(summ, "rate")
        @test haskey(summ, "tree.root_height")
        @test 1.0 < summ["kappa"].mean < 8.0
        @test 0.04 < summ["rate"].mean < 0.35

        # Also verify :NUTS_TREE hybrid (NUTS on tree heights + auto-tuned MH on scalars)
        post_nt = sample_mcmc(model; n_iter=350, burnin=100, thin=2, continuous_sampler=:NUTS_TREE, nuts_max_depth=4, rng=MersenneTwister(307))
        @test nsamples(post_nt) == 125
        summ_nt = summarize_posterior(post_nt)
        @test 1.0 < summ_nt["kappa"].mean < 8.0
        @test 0.04 < summ_nt["rate"].mean < 0.35

        # MCC summary tree & BEAST .log / .trees export
        mcc = mcc_tree(TimeTree[tr for tr in post.trees[:tree]])
        @test is_valid_timetree(mcc)
        @test haskey(mcc.node_metadata[root_node(mcc)], "posterior")
        @test mcc.node_metadata[root_node(mcc)]["posterior"] == 1.0

        mktempdir() do dir
            log_path = joinpath(dir, "run.log")
            trees_path = joinpath(dir, "run.trees")
            write_beast_log(log_path, post)
            write_beast_trees(trees_path, post)
            @test isfile(log_path) && length(readlines(log_path)) == nsamples(post) + 1
            @test isfile(trees_path) && occursin("Begin trees;", read(trees_path, String))
        end
    end
end
