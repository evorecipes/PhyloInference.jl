using Test
using PhyloInference
using Distributions
using ForwardDiff
using LinearAlgebra
using Random
using Statistics

const RB_FIX = joinpath(@__DIR__, "fixtures", "revbayes")

@testset "RevBayes Development Mirror Suite" begin

    # ==========================================================================
    # 1. Substitution, ASRV, Mixtures & Ascertainment Bias (test_likelihood, test_Mk, test_MkError, test_mixtures)
    # ==========================================================================
    @testset "test_likelihood & test_Mk: Ascertainment Bias & ASRV Commutativity" begin
        tr5 = read_newick("((A:0.1,B:0.2):0.05,C:0.3,(D:0.15,E:0.25):0.1);"; rooted = false)

        # binary_coding.Rev: exact 14-digit RevBayes golden value (-24.619427523102)
        aln_bin = read_nexus_alignment(joinpath(RB_FIX, "binary_coding.nex"))
        Q_bin = FreeBinary([0.3, 0.7]; rescaled = true)
        ll_str = ascertainment_loglikelihood(aln_bin, tr5, Q_bin; coding = "noabsencesites|nosingletonpresence")
        ll_vec = ascertainment_loglikelihood(aln_bin, tr5, Q_bin; coding = ["noabsencesites", "nosingletonpresence"])
        @test isapprox(ll_str, -24.619427523102; atol = 1e-9)
        @test ll_str == ll_vec

        # PhyloCTMC DAG integration with coding
        dag_bin = @phylomodel begin
            r01 ~ Beta(2.0, 2.0) => 0.3
            seq ~ PhyloCTMC(tr5, FreeBinary([r01, 1.0 - r01]; rescaled = true);
                            clock = NoClock(), coding = ["noabsencesites", "nosingletonpresence"])
            clamp!(seq, aln_bin)
        end
        evaluate!(dag_bin)
        @test isapprox(loglikelihood(dag_bin), -24.619427523102; atol = 1e-9)

        # mixture_order.Rev: primates.tree + primates_cytb.nex JC+G4+I (-22563.026146951)
        tr_prim = read_nexus_trees(joinpath(RB_FIX, "primates.tree"); rooted = true)[1]
        aln_prim = read_nexus_alignment(joinpath(RB_FIX, "primates_cytb.nex"))
        ll_gi = tree_loglikelihood(aln_prim, tr_prim, JC69(), GammaInvariant(1.0, 0.1, 4), NoClock())
        @test isapprox(ll_gi, -22563.026146951; rtol = 1e-9)

        # test_Mk/informative.Rev: 5-state parsimony-informative + missing data (-44.4250033422)
        aln_k5 = read_nexus_alignment(joinpath(RB_FIX, "informative_k5.nex"))
        ll_k5 = ascertainment_loglikelihood(aln_k5, tr5, Mk(5); coding = :informative)
        @test isapprox(ll_k5, -44.4250033422; atol = 1e-8)

        # Exhaustive pattern normalization sum-to-1 identity on informative_k5_all.nex
        aln_k5_all = read_nexus_alignment(joinpath(RB_FIX, "informative_k5_all.nex"))
        sll_all = site_loglikelihoods(aln_k5_all, tr5, Mk(5); coding = :informative)
        ll_k5_all = ascertainment_loglikelihood(aln_k5_all, tr5, Mk(5); coding = :informative)
        expected_all = sum(sll_all) - length(sll_all) * log(sum(exp.(sll_all)))
        @test isapprox(ll_k5_all, expected_all; atol = 1e-8)

        # Mkv variable coding & OrderedRateMatrix(4)
        ll_mkv = ascertainment_loglikelihood(aln_k5, tr5, Mk(5); coding = :variable)
        @test isfinite(ll_mkv) && ll_mkv > tree_loglikelihood(aln_k5, tr5, Mk(5), UniformRates(), NoClock())
        Q_ord = OrderedRateMatrix(4; lambda = 1.2, mu = 0.8)
        @test size(rate_matrix(Q_ord)) == (4, 4)
        @test rate_matrix(Q_ord)[1, 3] == 0.0 && rate_matrix(Q_ord)[1, 2] > 0.0

        # test_MkError: tip observation error modifies likelihood smoothly and equals eps=0 at 0
        ll_err0 = ascertainment_loglikelihood(aln_bin, tr5, Q_bin; observation_error_prob = 0.0)
        ll_raw  = tree_loglikelihood(aln_bin, tr5, Q_bin, UniformRates(), NoClock())
        @test isapprox(ll_err0, ll_raw; atol = 1e-12)
        ll_err = ascertainment_loglikelihood(aln_bin, tr5, Q_bin;
                                             observation_error_prob = 0.05,
                                             observation_error_freqs = [0.5, 0.5])
        @test isfinite(ll_err) && ll_err != ll_raw
    end

    @testset "Non-Reversible UNREST/FreeK, Root Frequencies, Mixtures & Multi-Site Ancestral" begin
        tr_r1 = read_newick(TimeTree, "((A:0.3,B:0.3):0.5,(C:0.4,D:0.4):0.4);")
        tr_r2 = read_newick(TimeTree, "(A:0.6,(B:0.3,(C:0.2,D:0.2):0.1):0.3);")
        aln4 = simulate_alignment(tr_r1, HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), 120;
                                  clock = StrictClock(0.5), rng = MersenneTwister(17))
        # Non-reversible UNREST model
        rates12 = [0.5, 2.1, 0.3, 0.8, 0.4, 1.9, 2.5, 0.6, 0.4, 0.2, 1.7, 0.9]
        m_unrest = UNREST(rates12; rescaled = true)
        Q_u = rate_matrix(m_unrest)
        @test all(i -> isapprox(sum(Q_u[i, :]), 0.0; atol = 1e-12), 1:4)
        pi_u = frequencies(m_unrest)
        @test isapprox(sum(pi_u), 1.0; atol = 1e-12)
        @test maximum(abs.(Q_u' * pi_u)) < 1e-10

        # Custom root frequencies produce different likelihood than stationary pi
        ll_stat = ascertainment_loglikelihood(aln4, tr_r1, m_unrest, UniformRates(), StrictClock(0.5))
        ll_cust = ascertainment_loglikelihood(aln4, tr_r1, m_unrest, UniformRates(), StrictClock(0.5);
                                              root_frequencies = [0.7, 0.1, 0.1, 0.1])
        @test isfinite(ll_stat) && isfinite(ll_cust) && ll_stat != ll_cust

        # MixtureSubstitutionModel root-only weight invalidation preserves exact likelihood
        mix1 = MixtureSubstitutionModel([JC69(), HKY85(4.0, [0.3, 0.2, 0.2, 0.3])], [0.3, 0.7])
        mix2 = MixtureSubstitutionModel([JC69(), HKY85(4.0, [0.3, 0.2, 0.2, 0.3])], [0.8, 0.2])
        c_mix = TreeLikelihoodCache(aln4, tr_r1, mix1, UniformRates())
        ll_m1 = tree_loglikelihood!(c_mix, tr_r1, mix1, UniformRates(), StrictClock(0.5))
        ll_m2_inc = tree_loglikelihood!(c_mix, tr_r1, mix2, UniformRates(), StrictClock(0.5))
        ll_m2_ref = tree_loglikelihood(aln4, tr_r1, mix2, UniformRates(), StrictClock(0.5))
        @test isapprox(ll_m2_inc, ll_m2_ref; atol = 1e-12) && ll_m1 != ll_m2_ref

        # Generalized multi-site ancestral state probabilities & sampling with RHAS
        anc_p = ancestral_state_probabilities(tr_r1, aln4, HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), StrictClock(0.5);
                                              rate_model = DiscreteGamma(0.7, 4), site = 3)
        @test size(anc_p) == (4, ntotal_nodes(tr_r1))
        @test all(u -> isapprox(sum(anc_p[:, u]), 1.0; atol = 1e-10), 1:ntotal_nodes(tr_r1))
        anc_s = sample_ancestral_states(tr_r1, aln4, mix1, StrictClock(0.5); site = 5, rng = MersenneTwister(5))
        @test length(anc_s) == ntotal_nodes(tr_r1) && all(s -> 1 <= s <= 4, anc_s)
    end

    # ==========================================================================
    # 2. Tree Priors: BDP, EBD, FBD (Sampled Ancestors), HSMRF, Topology Prob
    # ==========================================================================
    @testset "test_BDP*, test_EBD, test_FBD, test_HSMRF_BDP & test_topologyProb" begin
        tr_prim = read_nexus_trees(joinpath(RB_FIX, "primates.tree"); rooted = true)[1]

        # Exact 14-digit RevBayes 1.5.0-preview golden log-densities
        @test isapprox(tree_logpdf(RevBirthDeathPrior(0.05, 0.02; rho = 1.0, condition = :survival), tr_prim),
                       -139.926593386701; atol = 1e-7)
        @test isapprox(tree_logpdf(RevBirthDeathPrior(0.05, 0.02; rho = 23/450, condition = :nTaxa), tr_prim),
                       -133.221610718040; atol = 1e-7)
        @test isapprox(tree_logpdf(RevBirthDeathPrior(0.05, 0.02; rho = 1.0, condition = :time), tr_prim),
                       -140.870111393254; atol = 1e-7)
        @test isapprox(tree_logpdf(EpisodicBirthDeathPrior([0.06, 0.04, 0.05], [0.01, 0.02, 0.015], [20.0, 45.0];
                                                           rho = 0.8, condition = :survival), tr_prim),
                       -142.649330222902; atol = 1e-7)

        # Constant-rate EBD reduces identically to RevBirthDeathPrior
        @test isapprox(tree_logpdf(EpisodicBirthDeathPrior([0.05, 0.05], [0.02, 0.02], [30.0]; rho = 0.5, condition = :survival), tr_prim),
                       tree_logpdf(RevBirthDeathPrior(0.05, 0.02; rho = 0.5, condition = :survival), tr_prim); atol = 1e-10)

        # test_topologyProb: 6-taxon unrooted topology (-log(105)) + Exp(10) branches = 0.1 (7.06930548)
        @test isapprox(unrooted_topology_logpdf(6), -log(105.0); atol = 1e-12)
        tr6 = read_newick("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1,(E:0.1,F:0.1):0.1);"; rooted = false)
        lp_br = tree_logpdf(UniformTreePrior(Exponential(0.1)), tr6) # mean 0.1 == rate 10.0 in Distributions.jl!
        @test isapprox(unrooted_topology_logpdf(6) + lp_br, 7.06930548; atol = 1e-6)

        # FBD with sampled ancestors + FBD_no_degree_3_nodes (rho = 0, SA at root!) + CollapseExpand/TipSlide moves
        tr_sa = read_newick(TimeTree, "((A:0.0,B:1.0):1.0,C:2.0);";
                            tip_dates = Dict("A" => 1.0, "B" => 2.0, "C" => 2.0), min_branch_length = 0.0)
        @test is_sampled_ancestor(tr_sa, findfirst(==("A"), tip_labels(tr_sa)))
        @test n_sampled_ancestors(tr_sa) == 1
        fbd = FossilizedBirthDeathPrior(3.0, 0.5, 0.2, 0.1; r = 0.0, rho = 1.0, condition = :survival)
        @test isfinite(tree_logpdf(fbd, tr_sa))
        # Pathological extinct tree with sampled ancestor at the root (FBD_no_degree_3_nodes, rho = 0)
        tr_ext = read_newick(TimeTree, "(F1:0.0,F2:1.0);";
                             tip_dates = Dict("F1" => 0.0, "F2" => 1.0), min_branch_length = 0.0)
        offset_heights!(tr_ext, 1.0) # F2 at age 1.0, F1 (SA at root!) at age 2.0
        fbd_ext = FossilizedBirthDeathPrior(3.5, 0.4, 0.2, 0.15; r = 0.0, rho = 0.0, condition = :time)
        @test isfinite(tree_logpdf(fbd_ext, tr_ext))

        # Test FBD MCMC operators (CollapseExpand + FossilTipTimeSlide)
        tr_fbd_mcmc = read_newick(TimeTree, "(((F1:0.3,B:1.3):0.7,C:2.0):0.5,D:2.5);";
                                  tip_dates = Dict("F1" => 1.5, "B" => 2.5, "C" => 2.5, "D" => 2.5), min_branch_length = 0.0)
        dag_fbd = @phylomodel begin
            tree ~ FossilizedBirthDeathPrior(4.0, 0.5, 0.2, 0.15; r = 0.0, rho = 1.0) => copy(tr_fbd_mcmc)
        end
        evaluate!(dag_fbd)
        ops_fbd = AbstractPhyloOperator[
            CollapseExpandFossilBranchOperator(:tree; weight = 2.0),
            FossilTipTimeSlideOperator(:tree, Dict("F1" => (0.5, 1.8)); weight = 2.0)
        ]
        post_fbd = sample_mcmc(dag_fbd; operators = ops_fbd, n_iter = 100, burnin = 10, thin = 2, rng = MersenneTwister(42))
        @test nsamples(post_fbd) == 45
        @test all(isfinite, post_fbd.logprior)

        # HSMRFPrior (order 1 & 2) + GMRFOrder2Prior + HSMRFHyperpriorGibbsOperator + EllipticalSliceOperator
        h1 = HSMRFPrior(0.1, ones(5); order = 1)
        h2 = HSMRFPrior(0.1, ones(4); order = 2)
        g2 = GMRFOrder2Prior(10.0, 6)
        @test isfinite(logpdf(h1, zeros(6))) && isfinite(logpdf(h2, zeros(6))) && isfinite(logpdf(g2, zeros(6)))
        dag_hs = @phylomodel begin
            gscale ~ truncated(Cauchy(0.0, 0.05), 0.0, Inf) => 0.1
            lscale ~ product_distribution(fill(truncated(Cauchy(0.0, 1.0), 0.0, Inf), 5)) => ones(5)
            field  ~ HSMRFPrior(gscale, lscale; order = 1) => zeros(6)
        end
        evaluate!(dag_hs)
        ops_hs = AbstractPhyloOperator[
            HSMRFHyperpriorGibbsOperator(:field, :gscale, :lscale; zeta = 0.05),
            EllipticalSliceOperator(:field)
        ]
        post_hs = sample_mcmc(dag_hs; operators = ops_hs, n_iter = 40, burnin = 10, thin = 2, rng = MersenneTwister(9))
        @test nsamples(post_hs) == 15
        @test ops_hs[1].stats.accepted == ops_hs[1].stats.proposed
        @test ops_hs[2].stats.accepted > 0
    end

    # ==========================================================================
    # 3. Continuous Traits (test_BM, test_OU_pruning, test_mvBM) & Autocorrelated Clock
    # ==========================================================================
    @testset "test_BM, test_OU_pruning, ConjugateInverseWishart & AutocorrelatedBMClock" begin
        tr_d = read_nexus_trees(joinpath(RB_FIX, "Drosophila.tre"); rooted = true)[1]
        tr_dp = read_nexus_trees(joinpath(RB_FIX, "Drosophila_pruned.tre"); rooted = true)[1]
        obs_names = tip_labels(tr_dp)
        full_names = tip_labels(tr_d)
        vmap = Dict(obs_names[1] => 1.2, obs_names[2] => 2.5, obs_names[3] => -0.8)
        cd_full = ContinuousTraitData(full_names, reshape([get(vmap, t, NaN) for t in full_names], :, 1))
        cd_prun = ContinuousTraitData(obs_names, reshape([vmap[t] for t in obs_names], :, 1))

        # Exact missing-tip marginalization == pruned-tree likelihood for BM and OU!
        bm = BrownianTraitModel(reshape([1.0], 1, 1); root_prior_precision = 0.0)
        @test isapprox(continuous_trait_loglikelihood(tr_d, cd_full, bm),
                       continuous_trait_loglikelihood(tr_dp, cd_prun, bm); atol = 1e-10)

        ou_fix = OUTraitModel(1.5, 0.4, 0.8; root_state = 0.8, root_mode = :fixed)
        ou_st  = OUTraitModel(1.5, 0.4, 0.8; root_mode = :stationary)
        @test isapprox(continuous_trait_loglikelihood(tr_d, cd_full, ou_fix),
                       continuous_trait_loglikelihood(tr_dp, cd_prun, ou_fix); atol = 1e-10)
        @test isapprox(continuous_trait_loglikelihood(tr_d, cd_full, ou_st),
                       continuous_trait_loglikelihood(tr_dp, cd_prun, ou_st); atol = 1e-10)

        # OU -> BM smooth limit as alpha -> 0 (matches BrownianTraitModel fixed root!)
        ou_bm_lim = OUTraitModel(2.0, 1e-9, 0.5; root_state = 0.5, root_mode = :fixed)
        # Check against exact MVN covariance matrix on tr_dp
        nt3 = ntips(tr_dp)
        C = zeros(nt3, nt3)
        for i in 1:nt3, j in 1:nt3
            # shared path from root = root_height - height(mrca(i, j))
            if i == j
                C[i, j] = 4.0 * root_height(tr_dp)
            else
                # ancestors of i
                ai = Set{Int}(); u = i
                while u != 0; push!(ai, u); u = tr_dp.parent[u]; end
                u = j
                while !(u in ai); u = tr_dp.parent[u]; end
                C[i, j] = 4.0 * (root_height(tr_dp) - tr_dp.node_heights[u])
            end
        end
        y3 = [vmap[t] for t in tip_labels(tr_dp)]
        @test isapprox(continuous_trait_loglikelihood(tr_dp, cd_prun, ou_bm_lim),
                       logpdf(MvNormal(fill(0.5, nt3), C), y3); atol = 1e-6)

        # ForwardDiff gradient through OUTraitModel
        g_ou = ForwardDiff.gradient(
            p -> continuous_trait_loglikelihood(tr_d, cd_full, OUTraitModel(exp(p[1]), exp(p[2]), p[3])),
            [log(1.5), log(0.4), 0.8]
        )
        @test all(isfinite, g_ou)

        # ConjugateInverseWishartOperator on 2D Brownian traits
        sim2 = simulate_continuous_traits(tr_d, BrownianTraitModel([1.0 0.3; 0.3 1.0]); rng = MersenneTwister(21))
        dag_iw = @phylomodel begin
            Sigma ~ InverseWishart(4.0, Matrix{Float64}(I, 2, 2)) => Matrix{Float64}(I, 2, 2)
            traits ~ PhyloContinuousTrait(tr_d, BrownianTraitModel(inv(Sigma); root_prior_precision = 0.0))
            clamp!(traits, sim2.data)
        end
        evaluate!(dag_iw)
        op_iw = ConjugateInverseWishartOperator(:Sigma, :traits, 4.0, Matrix{Float64}(I, 2, 2))
        @test step_operator!(op_iw, dag_iw, MersenneTwister(22))
        @test isposdef(dag_iw[:Sigma])

        # AutocorrelatedBMClock + RateAgeBetaShiftOperator
        ntot_d = ntotal_nodes(tr_d)
        aclk = AutocorrelatedBMClock(0.01, fill(0.01, ntot_d), 0.2)
        @test isfinite(clock_logprior(aclk, tr_d))
        g_aclk = ForwardDiff.gradient(p -> clock_logprior(AutocorrelatedBMClock(exp(p[1]), fill(0.01, ntot_d), exp(p[2])), tr_d), [log(0.01), log(0.2)])
        @test all(isfinite, g_aclk)
    end

    # ==========================================================================
    # 4. Constraints, Trees, Newick & Summarization (test_constraints, test_trees,
    #    test_pruning, test_reroot, test_newick, test_summarizeTreeTrace)
    # ==========================================================================
    @testset "Constraints, Tree Utilities, Newick Edge Cases & Summarization" begin
        tr_c = read_newick(TimeTree, "(((A:1.0,B:1.0):1.0,C:2.0):1.0,(D:1.5,E:1.5):1.5);")
        @test satisfies_constraint(tr_c, CladeConstraint(["A", "B"]))
        @test !satisfies_constraint(tr_c, CladeConstraint(["A", "B"]; negative = true))
        @test !satisfies_constraint(tr_c, CladeConstraint(["A", "D"]))
        @test satisfies_constraint(tr_c, CladeConstraint(["A", "D"]; negative = true))

        # BackboneConstraint (incomplete & multifurcating)
        bb = read_newick("((A:1,B:1):1,C:1,D:1);"; rooted = false)
        @test satisfies_constraint(tr_c, BackboneConstraint(bb))
        bb_bad = read_newick("((A:1,D:1):1,B:1,C:1);"; rooted = false)
        @test !satisfies_constraint(tr_c, BackboneConstraint(bb_bad))

        # SoftBoundUniform continuity across both boundaries (test_math/soft_bound_uniform.Rev)
        sbu = SoftBoundUniform(2.0, 5.0; p = 0.025)
        @test isapprox(logpdf(sbu, 2.0 - 1e-8), logpdf(sbu, 2.0 + 1e-8); atol = 1e-6)
        @test isapprox(logpdf(sbu, 5.0 - 1e-8), logpdf(sbu, 5.0 + 1e-8); atol = 1e-6)

        # ConstrainedTreePrior enforces negative clade constraint during MCMC
        ctp = ConstrainedTreePrior(YulePrior(0.5), [CladeConstraint(["A", "B"]),
                                                    CladeConstraint(["A", "D"]; negative = true),
                                                    MRCAPrior(["A", "B"], sbu)])
        @test isfinite(tree_logpdf(ctp, tr_c))
        ctp_viol = ConstrainedTreePrior(YulePrior(0.5), CladeConstraint(["A", "D"]))
        @test tree_logpdf(ctp_viol, tr_c) == -Inf

        # offset_heights!, prune_tree, reroot_tree
        tr_off = copy(tr_c)
        tl0 = tree_length(tr_off)
        offset_heights!(tr_off, 12.5)
        @test isapprox(tree_length(tr_off), tl0; atol = 1e-12)
        tr_pr = prune_tree(tr_c, ["B", "E"])
        @test Set(tip_labels(tr_pr)) == Set(["A", "C", "D"])
        tr_rr_bi = reroot_tree(tr_c, "C"; bifurcating = true)
        @test length(tr_rr_bi.children[root_node(tr_rr_bi)]) == 2
        @test rf_distance(tr_c, tr_rr_bi) == 0
        tr_rr_tri = reroot_tree(tr_c, ["D", "E"]; bifurcating = false)
        @test length(tr_rr_tri.children[root_node(tr_rr_tri)]) == 3
        @test rf_distance(tr_c, tr_rr_tri) == 0

        # test_newick: quoted names, escaped '', nested [&x[1,A]=2] comments, malformed rejection
        tr_q = read_newick("('taxon A':0.1,'O''Brien'[&x[1,A]=2]:0.2,(C:0.3,D:0.4)[&HPD={1,2}]:0.1);"; rooted = false)
        @test "taxon A" in tip_labels(tr_q) && "O'Brien" in tip_labels(tr_q)
        @test_throws ErrorException read_newick("((A:0.1,B:0.2):0.1,C:0.2)")      # missing ';'
        @test_throws ErrorException read_newick("((A::0.1,B:0.2):0.1,C:0.2);")    # double colon
        @test_throws ErrorException read_newick("((A:0.1,B:0.2):0.1,C:0.2));")    # unmatched ')'

        # test_summarizeTreeTrace: unrooted MAP invariance to tip ordering & MR consensus
        t_a = read_newick("((A:0.1,B:0.2):0.3,(C:0.1,D:0.2):0.3,E:0.4);"; rooted = false)
        t_b = read_newick("((B:0.15,A:0.25):0.3,E:0.4,(D:0.15,C:0.25):0.3);"; rooted = false)
        t_c = read_newick("((A:0.1,C:0.2):0.3,(B:0.1,D:0.2):0.3,E:0.4);"; rooted = false)
        mres = map_tree([t_a, t_b, t_c])
        @test mres.count == 2 && isapprox(mres.posterior_prob, 2 / 3)
        @test rf_distance(mres.tree, t_a) == 0
        mrc = mr_consensus_tree([t_a, t_b, t_c]; cutoff = 0.5)
        @test length(mrc.splits) == 2 && all(p -> isapprox(p, 2 / 3), mrc.probabilities)
    end

    # ==========================================================================
    # 5. DAG Stress, Transforms, Stepping-Stone, LOO/WAIC/CPO, PPS, Slice, Checkpointing & Stopping
    # ==========================================================================
    @testset "DAG Stress, Stepping-Stone, LOO/WAIC/CPO, PPS, Operators, Checkpointing & Stopping" begin
        # test_transforms/likelihood.Rev: Jacobian-adjusted density invariance (-2.112086)
        @test isapprox(logpdf(Normal(1.0, 2.0), -1.0), -2.112086; atol = 1e-5)
        @test isapprox(logpdf(Normal(0.0, 1.0), (-1.0 - 1.0) / 2.0) - log(2.0), -2.112086; atol = 1e-5)

        # test_DAG/mcmc_large_normal_model.Rev: 15,000-node DAG stress check (no stack overflow!)
        big_dag = ModelDAG()
        for i in 1:15_000
            add_stochastic!(big_dag, Symbol(:x_, i), Symbol[], _ -> Normal(0.0, 1.0); init = 0.0)
        end
        evaluate!(big_dag)
        @test isapprox(logprior(big_dag), 15_000 * logpdf(Normal(0.0, 1.0), 0.0); atol = 1e-8)

        # test_steppingstone/ML_bootstrapped_std_error.Rev on plesio_plio.out
        pp = read_power_posterior_file(joinpath(RB_FIX, "plesio_plio.out"))
        ss = stepping_stone_marginal_likelihood(pp.betas, pp.stone_logliks; n_boot = 200, rng = MersenneTwister(42))
        ps = path_sampling_marginal_likelihood(pp.betas, pp.stone_logliks; n_boot = 200, rng = MersenneTwister(42))
        @test isapprox(ss.log_marginal, -9217.906; atol = 0.01)
        @test isapprox(ps.log_marginal, -9217.769; atol = 0.01)
        @test 0.5 < ss.se < 3.0 && 0.5 < ps.se < 3.0

        # test_mvSlice/slice_degenerate.Rev
        dag_sl = @phylomodel begin
            x ~ Normal(0.0, 1e-100) => 0.0
        end
        evaluate!(dag_sl)
        post_sl = sample_mcmc(dag_sl; operators = [SliceOperator(:x; window = 1e100, max_shrink = 200)],
                              n_iter = 20, burnin = 0, thin = 1, rng = MersenneTwister(7))
        @test all(==(0.0), post_sl.params[:x])

        # Full phylogenetic workflow: verify_cache, ignore_data, SubtreeScale, FNPR, Checkpointing,
        # StoppingRules, PowerPosterior, WAIC, CPO, PSIS-LOO, and PPS
        tr = read_newick(TimeTree, "(((A:0.8,B:0.8):0.7,C:1.5):0.5,(D:1.2,E:1.2):0.8);")
        aln = simulate_alignment(tr, HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), 150;
                                 clock = StrictClock(0.25), rng = MersenneTwister(99))
        function make_phylo_dag()
            d = @phylomodel begin
                kappa ~ LogNormal(1.0, 0.5) => 2.5
                rate  ~ Exponential(1.0) => 0.25
                theta ~ LogNormal(0.0, 1.0) => 1.0
                tree  ~ ConstantCoalescentPrior(theta) => copy(tr)
                seq   ~ PhyloCTMC(tree, HKY85(kappa, [0.3, 0.2, 0.2, 0.3]); clock = StrictClock(rate))
                clamp!(seq, aln)
            end
            evaluate!(d)
            return d
        end

        # verify_cache = true across SubtreeScale + FixedNodeHeightSPR + Slice + default MH
        d_vc = make_phylo_dag()
        ops_vc = vcat(default_operators(d_vc; continuous_sampler = :MH),
                      AbstractPhyloOperator[SubtreeScaleOperator(:tree), FixedNodeHeightSPROperator(:tree),
                                            SliceOperator(:kappa; lower = 0.05, upper = 50.0)])
        p_vc = sample_mcmc(d_vc; operators = ops_vc, n_iter = 80, burnin = 20, thin = 2,
                           verify_cache = true, rng = MersenneTwister(101))
        @test nsamples(p_vc) == 30

        # ignore_data = true skips likelihood cleanly and restores likelihood_beta
        d_ig = make_phylo_dag()
        p_ig = sample_mcmc(d_ig; n_iter = 50, burnin = 10, thin = 2, continuous_sampler = :MH,
                           ignore_data = true, rng = MersenneTwister(102))
        @test d_ig.likelihood_beta == 1.0
        @test all(==(0.0), p_ig.loglikelihood)

        # Bit-exact checkpointing & resume
        ckpt = tempname() * ".jls"
        d1 = make_phylo_dag(); o1 = default_operators(d1; continuous_sampler = :MH)
        p_full = sample_mcmc(d1; operators = o1, n_iter = 160, burnin = 40, thin = 4, rng = MersenneTwister(202))
        d2 = make_phylo_dag(); o2 = default_operators(d2; continuous_sampler = :MH)
        sample_mcmc(d2; operators = o2, n_iter = 100, burnin = 40, thin = 4,
                    checkpoint_file = ckpt, checkpoint_every = 50, rng = MersenneTwister(202))
        d3 = make_phylo_dag(); o3 = default_operators(d3; continuous_sampler = :MH)
        p_res = sample_mcmc(d3; operators = o3, n_iter = 160, burnin = 40, thin = 4,
                            resume_from = ckpt, rng = MersenneTwister(999))
        @test p_res.iterations == p_full.iterations && p_res.logjoint == p_full.logjoint
        rm(ckpt; force = true)

        # Stopping rule (MaxTimeRule)
        d_st = make_phylo_dag()
        p_st = sample_mcmc(d_st; n_iter = 100_000, burnin = 10, thin = 2, continuous_sampler = :MH,
                           stopping_rules = [MaxTimeRule(0.05; check_every = 20)], rng = MersenneTwister(303))
        @test length(p_st.iterations) < 50_000

        # WAIC, CPO, PSIS-LOO, PPS, PowerPosterior
        ll_mat = site_loglikelihood_matrix(d1, p_full; node = :seq)
        w = waic(ll_mat); c = cpo(ll_mat); lo = psis_loo(ll_mat)
        @test isfinite(w.waic) && isfinite(c.lpml) && isfinite(lo.looic)
        pps = posterior_predictive_simulation(d1, p_full; node = :seq, n_reps = 10, rng = MersenneTwister(404))
        @test 0.0 <= pps.p_two_sided[:multinomial_loglik] <= 1.0
        pp_live = power_posterior(make_phylo_dag(); n_stones = 4, burnin_global = 20, burnin_stone = 15,
                                  n_iter_stone = 30, thin = 2, rng = MersenneTwister(505))
        @test isfinite(stepping_stone_marginal_likelihood(pp_live; n_boot = 20).log_marginal)
        @test isfinite(path_sampling_marginal_likelihood(pp_live; n_boot = 20).log_marginal)
    end
end
