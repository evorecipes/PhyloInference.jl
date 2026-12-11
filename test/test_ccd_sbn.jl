using Test
using Random
using Statistics
using Distributions
using PhyloInference

@testset "Mechanism M6: Rooted CCD / SBN Defensive Independence Proposal" begin
    @testset "Exact Normalization Across All 15 Rooted 4-Taxon Topologies & Density Parity" begin
        taxa = ["A", "B", "C", "D"]
        # Build all 15 distinct unranked rooted 4-taxon topologies (12 caterpillar + 3 balanced)
        topo_15 = TimeTree[]
        # 12 caterpillars: (((a,b),c),d) for each unordered {a,b} (6) x choice of c (2)
        for a in 1:4, b in (a + 1):4
            rest = [k for k in 1:4 if k != a && k != b]
            push!(topo_15, read_newick("((($(taxa[a]):0.2,$(taxa[b]):0.2):0.3,$(taxa[rest[1]]):0.5):0.5,$(taxa[rest[2]]):1.0);"; rooted=true))
            push!(topo_15, read_newick("((($(taxa[a]):0.2,$(taxa[b]):0.2):0.3,$(taxa[rest[2]]):0.5):0.5,$(taxa[rest[1]]):1.0);"; rooted=true))
        end
        # 3 balanced: ((A,B),(C,D)), ((A,C),(B,D)), ((A,D),(B,C))
        push!(topo_15, read_newick("((A:0.3,B:0.3):0.7,(C:0.4,D:0.4):0.6);"; rooted=true))
        push!(topo_15, read_newick("((A:0.3,C:0.3):0.7,(B:0.4,D:0.4):0.6);"; rooted=true))
        push!(topo_15, read_newick("((A:0.3,D:0.3):0.7,(B:0.4,C:0.4):0.6);"; rooted=true))
        @test length(topo_15) == 15

        # Fit CCD on a weighted subset containing all 15 topologies (non-uniform weights!)
        pilot = vcat(topo_15, topo_15[1:5], topo_15[13:15], topo_15[13:15])
        ccd = fit_ccd(pilot; pseudocount=0.0, height_scale=1.2)

        # Exact normalization: sum_{tau in T_4} exp(ccd_topology_logpdf(ccd, tau)) == 1.0!
        probs = [exp(ccd_topology_logpdf(ccd, t)) for t in topo_15]
        @test isapprox(sum(probs), 1.0; atol=1e-12)

        # Sampled trees' returned logpdf MUST match ccd_logpdf(ccd, tr) identically (to 1e-12),
        # AND invariance under tip-label permutation!
        rng = MersenneTwister(601)
        template_reordered = read_newick("((D:0.3,C:0.3):0.7,(B:0.4,A:0.4):0.6);"; rooted=true)
        # Verify empirical sampling frequencies match exp(ccd_topology_logpdf)
        topo_keys = [Set(keys(clade_credibilities([t]))) for t in topo_15]
        key_to_idx = Dict(k => i for (i, k) in enumerate(topo_keys))
        counts = zeros(Int, 15)
        n_draws = 15_000
        for _ in 1:n_draws
            tr_s, lq_s = sample_ccd_tree(ccd, template_reordered, rng)
            @test is_valid_timetree(tr_s)
            @test isapprox(lq_s, ccd_logpdf(ccd, tr_s); atol=1e-11)
            k = Set(keys(clade_credibilities([tr_s])))
            counts[key_to_idx[k]] += 1
        end
        emp_probs = counts ./ n_draws
        @test maximum(abs.(emp_probs .- probs)) < 0.015
    end

    @testset "Exact Stationary Target Invariance: CCD Defensive Independence MH + Local Moves" begin
        taxa = ["A", "B", "C", "D"]
        seqs = [
            "AAA" * "AA" * "A" * repeat("A", 30),
            "AAA" * "CC" * "C" * repeat("A", 30),
            "CCC" * "AA" * "C" * repeat("A", 30),
            "CCC" * "CC" * "A" * repeat("A", 30),
        ]
        aln = SiteAlignment(taxa, seqs, DNAAlphabet())
        t0 = read_newick("((A:0.3,B:0.3):0.5,(C:0.4,D:0.4):0.4);"; rooted=true)

        function build_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.25), 0.35); init=0.25)
            add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(0.6), 0.35); init=0.6)
            add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
            add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=copy(t0))
            add_stochastic!(dag, :seq, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock=d[:clock]))
            clamp!(dag, :seq, aln)
            return dag
        end

        # Reference baseline chain
        p_base = sample_mcmc(build_dag(); n_iter=35_000, burnin=5_000, thin=5, continuous_sampler=:MH, rng=MersenneTwister(61))

        # Fit CCD from a short pilot run (intentionally partial support to test defensive out-of-support handling!)
        p_pilot = sample_mcmc(build_dag(); n_iter=4_000, burnin=1_000, thin=10, continuous_sampler=:MH, rng=MersenneTwister(62))
        ccd = fit_ccd(TimeTree[t for t in p_pilot.trees[:tree]]; height_scale=1.3)

        d_ccd = build_dag()
        ops_ccd = default_operators(d_ccd; continuous_sampler=:MH)
        ccd_op = CCDTopologyOperator(:tree, ccd; weight=15.0)
        push!(ops_ccd, ccd_op)
        p_ccd = sample_mcmc(d_ccd; n_iter=35_000, burnin=5_000, thin=5, operators=ops_ccd, rng=MersenneTwister(63))

        # CCD operator must have meaningful acceptance rate!
        @test acceptance_rate(ccd_op.stats) > 0.05

        # Posterior parity on both clade credibilities AND continuous parameters!
        cc1 = clade_credibilities(TimeTree[t for t in p_base.trees[:tree]])
        cc2 = clade_credibilities(TimeTree[t for t in p_ccd.trees[:tree]])
        max_cc_err = maximum(abs(get(cc1, c, 0.0) - get(cc2, c, 0.0)) for c in union(keys(cc1), keys(cc2)))
        @test max_cc_err < 0.035

        r1, r2 = Float64.(p_base.params[:rate]), Float64.(p_ccd.params[:rate])
        h1, h2 = root_height.(p_base.trees[:tree]), root_height.(p_ccd.trees[:tree])
        @test abs(mean(r1) - mean(r2)) / std(r1) < 0.18
        @test abs(mean(h1) - mean(h2)) / std(h1) < 0.18
    end
end
