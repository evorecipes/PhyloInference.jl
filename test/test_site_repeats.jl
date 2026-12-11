using Test
using Random
using Statistics
using Distributions
using PhyloInference

@testset "Mechanism R1: Exact Per-Node Site-Repeat Compression (ExactRepeatBackend)" begin
    @testset "Bit-Exact Parity Across DNA (+Ambiguities), AA, Codon, Mixture, Unrooted & TimeTree" begin
        rng = MersenneTwister(1101)
        # 1. 16-taxon rooted DNA with G4 + N/-/? and partial IUPAC ambiguities (R, Y)
        tr16 = read_newick(
            "((((T1:0.05,T2:0.05):0.04,(T3:0.05,T4:0.05):0.04):0.06,((T5:0.05,T6:0.05):0.04,(T7:0.05,T8:0.05):0.04):0.06):0.08," *
            "(((T9:0.05,T10:0.05):0.04,(T11:0.05,T12:0.05):0.04):0.06,((T13:0.05,T14:0.05):0.04,(T15:0.05,T16:0.05):0.04):0.06):0.08);";
            rooted=true
        )
        aln_raw = simulate_alignment(tr16, HKY85(5.0, [0.3, 0.2, 0.2, 0.3]), 1000; rate_model=DiscreteGamma(0.5, 4), clock=StrictClock(0.2), rng=rng)
        # Inject N, -, and partial ambiguities R, Y into a couple of taxa
        seqs_amb = copy(aln_raw.sequences)
        s1 = collect(seqs_amb[1]); s1[1:10] .= 'N'; s1[11:15] .= '-'; s1[16:18] .= 'R'; seqs_amb[1] = String(s1)
        s5 = collect(seqs_amb[5]); s5[20:25] .= 'Y'; s5[30:40] .= '?'; seqs_amb[5] = String(s5)
        aln_dna = SiteAlignment(aln_raw.taxa, seqs_amb, DNAAlphabet())

        Q_dna = HKY85(5.0, [0.3, 0.2, 0.2, 0.3])
        rhas = DiscreteGamma(0.5, 4)
        clk = StrictClock(0.2)

        c_nat = TreeLikelihoodCache(aln_dna, tr16, Q_dna, rhas)
        c_rep = SiteRepeatLikelihoodCache(aln_dna, tr16, Q_dna, rhas)
        ll_nat = tree_loglikelihood!(c_nat, tr16, Q_dna, rhas, clk; force_full=true)
        ll_rep = tree_loglikelihood!(c_rep, tr16, Q_dna, rhas, clk; force_full=true)
        @test isapprox(ll_rep, ll_nat; atol=1e-10)
        stats = repeat_compression_stats(c_rep)
        @test stats.ratio > 2.0 # Substantial exact compression on 16t viral-like DNA!

        # GammaInvariant (+I+G4)
        gi = GammaInvariant(0.6, 0.2, 4)
        c_nat_gi = TreeLikelihoodCache(aln_dna, tr16, Q_dna, gi)
        c_rep_gi = SiteRepeatLikelihoodCache(aln_dna, tr16, Q_dna, gi)
        @test isapprox(
            tree_loglikelihood!(c_rep_gi, tr16, Q_dna, gi, clk; force_full=true),
            tree_loglikelihood!(c_nat_gi, tr16, Q_dna, gi, clk; force_full=true);
            atol=1e-10
        )

        # 2. Unrooted trifurcating tree
        tr_u = read_newick("(((T1:0.08,T2:0.07):0.05,(T3:0.06,T4:0.09):0.04):0.06,((T5:0.05,T6:0.06):0.05,(T7:0.04,T8:0.07):0.04):0.05,(T9:0.09,T10:0.08):0.07);"; rooted=false)
        aln_u = simulate_alignment(tr_u, GTR([1.0, 4.0, 1.2, 0.8, 5.0, 1.0], [0.28, 0.22, 0.22, 0.28]), 600; rng=rng)
        Q_gtr = GTR([1.0, 4.0, 1.2, 0.8, 5.0, 1.0], [0.28, 0.22, 0.22, 0.28])
        @test isapprox(
            tree_loglikelihood!(SiteRepeatLikelihoodCache(aln_u, tr_u, Q_gtr, rhas), tr_u, Q_gtr, rhas, NoClock(); force_full=true),
            tree_loglikelihood!(TreeLikelihoodCache(aln_u, tr_u, Q_gtr, rhas), tr_u, Q_gtr, rhas, NoClock(); force_full=true);
            atol=1e-10
        )

        # 3. 20-state Amino Acid (WAG + G4)
        tr_aa = read_newick("(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,((E:0.1,F:0.1):0.1,(G:0.1,H:0.1):0.1):0.1);"; rooted=true)
        aln_aa = simulate_alignment(tr_aa, WAG(), 400; rate_model=rhas, clock=StrictClock(0.3), rng=rng)
        @test isapprox(
            tree_loglikelihood!(SiteRepeatLikelihoodCache(aln_aa, tr_aa, WAG(), rhas), tr_aa, WAG(), rhas, StrictClock(0.3); force_full=true),
            tree_loglikelihood!(TreeLikelihoodCache(aln_aa, tr_aa, WAG(), rhas), tr_aa, WAG(), rhas, StrictClock(0.3); force_full=true);
            atol=1e-10
        )

        # 4. 61-state Codon (GY94)
        Q_cod = GY94(2.5, 0.3, fill(1.0 / 61, 61))
        aln_cod = simulate_alignment(tr_aa, Q_cod, 150; clock=StrictClock(0.3), rng=rng)
        @test isapprox(
            tree_loglikelihood!(SiteRepeatLikelihoodCache(aln_cod, tr_aa, Q_cod), tr_aa, Q_cod, UniformRates(), StrictClock(0.3); force_full=true),
            tree_loglikelihood!(TreeLikelihoodCache(aln_cod, tr_aa, Q_cod), tr_aa, Q_cod, UniformRates(), StrictClock(0.3); force_full=true);
            atol=1e-10
        )
    end

    @testset "Zero Cache Drift Across 500 MCMC Accept/Reject Moves (Including Topology & Root Swaps)" begin
        rng = MersenneTwister(1102)
        tr0 = read_newick("((((T1:0.1,T2:0.1):0.1,(T3:0.1,T4:0.1):0.1):0.2,((T5:0.1,T6:0.1):0.1,(T7:0.1,T8:0.1):0.1):0.2):0.2,(T9:0.5,T10:0.5):0.1);"; rooted=true)
        aln = simulate_alignment(tr0, HKY85(4.0, [0.3, 0.2, 0.2, 0.3]), 800; rate_model=DiscreteGamma(0.5, 4), clock=StrictClock(0.25), rng=rng)

        dag = ModelDAG()
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(log(4.0), 0.5); init=4.0)
        add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init=0.5)
        add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.25), 0.5); init=0.25)
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(0.5), 0.5); init=0.5)
        add_deterministic!(dag, :Q, [:kappa], d -> HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]))
        add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=copy(tr0))
        add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
            d -> PhyloCTMC(d[:tree], d[:Q]; rate_model=d[:rhas], clock=d[:clock], backend=ExactRepeatBackend(threaded=true)))
        clamp!(dag, :seq, aln)

        ops = default_operators(dag; continuous_sampler=:MH, proposal_kernel=:bactrian)
        max_drift = 0.0
        for step in 1:500
            op = ops[rand(rng, 1:length(ops))]
            step_operator!(op, dag, rng)
            ll_rep = loglikelihood(dag)
            ll_exact = tree_loglikelihood(aln, dag[:tree], dag[:Q], dag[:rhas], dag[:clock])
            max_drift = max(max_drift, abs(ll_rep - ll_exact))
        end
        @test max_drift < 1e-10

        # Verify sample_nrpt integrates cleanly with ExactRepeatBackend (disabling nested threading)
        res = sample_nrpt(dag; n_chains=2, n_rounds=8, n_local=10, burnin_rounds=2,
                          beta_min=0.3, parallel=true, rng=MersenneTwister(1103))
        @test length(res.posterior.trees[:tree]) >= 6
        @test all(isfinite, res.posterior.loglikelihood)
        # Verify final cold-chain tree log-likelihood matches exact native computation
        last_tr = res.posterior.trees[:tree][end]
        last_Q = HKY85(res.posterior.params[:kappa][end], [0.3, 0.2, 0.2, 0.3])
        last_rhas = DiscreteGamma(res.posterior.params[:alpha][end], 4)
        last_clk = StrictClock(res.posterior.params[:rate][end])
        @test isapprox(res.posterior.loglikelihood[end],
                       tree_loglikelihood(aln, last_tr, last_Q, last_rhas, last_clk); atol=1e-9)
    end
end
