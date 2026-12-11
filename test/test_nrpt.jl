using Test
using Random
using Statistics
using Distributions
using PhyloInference

@testset "Mechanism M5: Non-Reversible Parallel Tempering (NRPT)" begin
    @testset "Exact 3-Topology Unrooted Enumeration & Round-Trip Telemetry" begin
        taxa = ["A", "B", "C", "D"]
        # Sharper conflicting modes to exercise tempering swaps!
        seqs = [
            "AAAAAAAA" * "AAAAA" * "AAA" * repeat("A", 30),
            "AAAAAAAA" * "CCCCC" * "CCC" * repeat("A", 30),
            "CCCCCCCC" * "AAAAA" * "CCC" * repeat("A", 30),
            "CCCCCCCC" * "CCCCC" * "AAA" * repeat("A", 30),
        ]
        aln = SiteAlignment(taxa, seqs, DNAAlphabet())
        t_ab = read_newick("((A:0.15,B:0.15):0.10,C:0.15,D:0.15);"; rooted=false)
        t_ac = read_newick("((A:0.15,C:0.15):0.10,B:0.15,D:0.15);"; rooted=false)
        t_ad = read_newick("((A:0.15,D:0.15):0.10,B:0.15,C:0.15);"; rooted=false)

        lls = [tree_loglikelihood(aln, t, JC69()) for t in (t_ab, t_ac, t_ad)]
        m = maximum(lls)
        probs_exact = exp.(lls .- m) ./ sum(exp.(lls .- m))

        function topo_key(tr::UnrootedTree)
            for bp in bipartitions(tr)
                length(bp) == 2 && return sort(collect(bp))
            end
            return String[]
        end
        k_ab, k_ac, k_ad = topo_key(t_ab), topo_key(t_ac), topo_key(t_ad)

        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(branch_prior=nothing); init=copy(t_ad))
        add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69()))
        clamp!(dag, :seq, aln)

        res = sample_nrpt(
            dag;
            n_chains = 4,
            n_rounds = 1200,
            n_local = 10,
            burnin_rounds = 200,
            thin_rounds = 1,
            beta_min = 0.05,
            adapt_ladder = true,
            operators_fn = _ -> AbstractPhyloOperator[UnrootedNNIOperator(:tree; weight=1.0)],
            parallel = true,
            rng = MersenneTwister(501)
        )

        @test length(res.betas) == 4
        @test res.betas[end] == 1.0
        @test issorted(res.betas)
        @test res.round_trips > 5
        @test all(sr -> 0.1 < sr <= 1.0, res.swap_rates)

        post = res.posterior
        c_ab = count(t -> topo_key(t) == k_ab, post.trees[:tree]) / nsamples(post)
        c_ac = count(t -> topo_key(t) == k_ac, post.trees[:tree]) / nsamples(post)
        c_ad = count(t -> topo_key(t) == k_ad, post.trees[:tree]) / nsamples(post)
        @test abs(c_ab - probs_exact[1]) < 0.03
        @test abs(c_ac - probs_exact[2]) < 0.03
        @test abs(c_ad - probs_exact[3]) < 0.03
    end

    @testset "Rooted TimeTree Full Joint Posterior Parity vs Standard MCMC" begin
        rng = MersenneTwister(502)
        tr_true = read_newick("((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);"; rooted=true)
        aln = simulate_alignment(tr_true, JC69(), 250; clock=StrictClock(0.25), rng=rng)

        function build_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.25), 0.4); init=0.25)
            add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(0.5), 0.4); init=0.5)
            add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
            add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=copy(tr_true))
            add_stochastic!(dag, :seq, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock=d[:clock]))
            clamp!(dag, :seq, aln)
            return dag
        end

        p_base = sample_mcmc(build_dag(); n_iter=25_000, burnin=4_000, thin=5, continuous_sampler=:MH, rng=MersenneTwister(51))
        res_nrpt = sample_nrpt(build_dag(); n_chains=4, n_rounds=900, n_local=20, burnin_rounds=200, thin_rounds=1, beta_min=0.1, continuous_sampler=:MH, parallel=true, rng=MersenneTwister(52))

        @test res_nrpt.round_trips > 5
        r1, r2 = Float64.(p_base.params[:rate]), Float64.(res_nrpt.posterior.params[:rate])
        h1, h2 = root_height.(p_base.trees[:tree]), root_height.(res_nrpt.posterior.trees[:tree])
        @test abs(mean(r1) - mean(r2)) / std(r1) < 0.20
        @test abs(mean(h1) - mean(h2)) / std(h1) < 0.20
    end
end
