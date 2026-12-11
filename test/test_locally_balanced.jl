using Test
using Random
using Statistics
using Distributions
using PhyloInference

@testset "Mechanism M3: Zanella Locally Balanced Topology Proposals" begin
    @testset "Exact 3-Topology Unrooted Enumeration (Parsimony & Exact Local)" begin
        # 4-taxon ambiguous alignment with non-trivial posterior across all 3 unrooted topologies
        taxa = ["A", "B", "C", "D"]
        # 10 informative sites: 5 support (AB|CD), 3 support (AC|BD), 2 support (AD|BC) + 30 constant sites
        seqs = [
            "AAAAA" * "AAA" * "AA" * repeat("A", 30),
            "AAAAA" * "CCC" * "CC" * repeat("A", 30),
            "CCCCC" * "AAA" * "CC" * repeat("A", 30),
            "CCCCC" * "CCC" * "AA" * repeat("A", 30),
        ]
        aln = SiteAlignment(taxa, seqs, DNAAlphabet())
        # Fixed identical branch lengths so exact posterior over the 3 topologies is closed-form!
        t_ab = read_newick("((A:0.15,B:0.15):0.10,C:0.15,D:0.15);"; rooted=false)
        t_ac = read_newick("((A:0.15,C:0.15):0.10,B:0.15,D:0.15);"; rooted=false)
        t_ad = read_newick("((A:0.15,D:0.15):0.10,B:0.15,C:0.15);"; rooted=false)

        lls = [tree_loglikelihood(aln, t, JC69()) for t in (t_ab, t_ac, t_ad)]
        m = maximum(lls)
        probs_exact = exp.(lls .- m) ./ sum(exp.(lls .- m))

        # Verify Fitch parsimony ordering matches exact likelihood ordering
        s_ab = fitch_parsimony_score!(build_fitch_cache(aln, t_ab), t_ab)
        s_ac = fitch_parsimony_score!(build_fitch_cache(aln, t_ac), t_ac)
        s_ad = fitch_parsimony_score!(build_fitch_cache(aln, t_ad), t_ad)
        @test s_ab < s_ac
        @test s_ac < s_ad

        function topo_key(tr::UnrootedTree)
            bps = bipartitions(tr)
            # Identify which tip is paired with A in the sole non-trivial split
            for bp in bps
                if length(bp) == 2
                    return sort(collect(bp))
                end
            end
            return String[]
        end
        k_ab, k_ac, k_ad = topo_key(t_ab), topo_key(t_ac), topo_key(t_ad)

        for surr in (:parsimony, :exact_local)
            dag = ModelDAG()
            add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(branch_prior=nothing); init=copy(t_ad))
            add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69()))
            clamp!(dag, :seq, aln)
            op = InformedUnrootedNNIOperator(:tree; surrogate=surr, beta=1.0, weight=1.0)
            post = sample_mcmc(dag; n_iter=30_000, burnin=2_000, thin=2, operators=AbstractPhyloOperator[op], rng=MersenneTwister(surr == :parsimony ? 101 : 102))

            c_ab = count(t -> topo_key(t) == k_ab, post.trees[:tree]) / nsamples(post)
            c_ac = count(t -> topo_key(t) == k_ac, post.trees[:tree]) / nsamples(post)
            c_ad = count(t -> topo_key(t) == k_ad, post.trees[:tree]) / nsamples(post)
            @test abs(c_ab - probs_exact[1]) < 0.025
            @test abs(c_ac - probs_exact[2]) < 0.025
            @test abs(c_ad - probs_exact[3]) < 0.025
        end
    end

    @testset "Exact 4-Taxon 18-Ranked-History Rooted Enumeration (TimeTree)" begin
        taxa = ["A", "B", "C", "D"]
        seqs = [
            "AAA" * "AA" * "A" * repeat("A", 20),
            "AAA" * "CC" * "C" * repeat("A", 20),
            "CCC" * "AA" * "C" * repeat("A", 20),
            "CCC" * "CC" * "A" * repeat("A", 20),
        ]
        aln = SiteAlignment(taxa, seqs, DNAAlphabet())
        # Enumerate all 18 labeled ranked histories with internal heights (0.2, 0.5, 1.0)
        trees = TimeTree[]
        for a in 1:4, b in (a + 1):4
            rest = [k for k in 1:4 if k != a && k != b]
            push!(trees, read_newick("((($(taxa[a]):0.2,$(taxa[b]):0.2):0.3,$(taxa[rest[1]]):0.5):0.5,$(taxa[rest[2]]):1.0);"; rooted=true))
            push!(trees, read_newick("((($(taxa[a]):0.2,$(taxa[b]):0.2):0.3,$(taxa[rest[2]]):0.5):0.5,$(taxa[rest[1]]):1.0);"; rooted=true))
            push!(trees, read_newick("(($(taxa[a]):0.2,$(taxa[b]):0.2):0.8,($(taxa[rest[1]]):0.5,$(taxa[rest[2]]):0.5):0.5);"; rooted=true))
        end
        lls = [tree_loglikelihood(aln, t, JC69(), UniformRates(), StrictClock(0.25)) for t in trees]
        m = maximum(lls)
        ws = exp.(lls .- m) ./ sum(exp.(lls .- m))
        exact_cc = Dict{BitSet, Float64}()
        for (t, w) in zip(trees, ws), c in keys(clade_credibilities([t]))
            exact_cc[c] = get(exact_cc, c, 0.0) + w
        end
        t0 = copy(trees[1])

        function run_rooted(op_ctor, seed)
            dag = ModelDAG()
            add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(1.0); init=copy(t0))
            add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], JC69(); clock=StrictClock(0.25)))
            clamp!(dag, :seq, aln)
            op = op_ctor(:tree)
            return sample_mcmc(dag; n_iter=60_000, burnin=3_000, thin=2, operators=AbstractPhyloOperator[op], rng=MersenneTwister(seed))
        end

        p_base = run_rooted(tn -> NarrowExchangeOperator(tn; weight=1.0), 201)
        p_pars = run_rooted(tn -> InformedNarrowExchangeOperator(tn; surrogate=:parsimony, beta=1.0, weight=1.0), 202)
        p_exac = run_rooted(tn -> InformedNarrowExchangeOperator(tn; surrogate=:exact_local, beta=1.0, weight=1.0), 203)

        cc_pars = clade_credibilities(TimeTree[t for t in p_pars.trees[:tree]])
        cc_exac = clade_credibilities(TimeTree[t for t in p_exac.trees[:tree]])

        all_clades = union(keys(exact_cc), keys(cc_pars), keys(cc_exac))
        max_err_pars = maximum(abs(get(exact_cc, c, 0.0) - get(cc_pars, c, 0.0)) for c in all_clades)
        max_err_exac = maximum(abs(get(exact_cc, c, 0.0) - get(cc_exac, c, 0.0)) for c in all_clades)

        @test max_err_pars < 0.025
        @test max_err_exac < 0.025
        @test acceptance_rate(p_exac.operator_stats[1][2]) > acceptance_rate(p_base.operator_stats[1][2])
    end
end
