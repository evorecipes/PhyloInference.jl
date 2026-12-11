using Random

@testset "Phase 3: Pruning Likelihood, O(N) Analytical Gradients & Simulator" begin
    @testset "Exact 2-Taxon & 3-Taxon Analytical Likelihood Verification" begin
        # 2-taxon JC69 tree with branch sum t = 0.3
        # Exact site probability: same = (1/4)*(1/4 + 3/4*exp(-4t/3)), diff = (1/4)*(1/4 - 1/4*exp(-4t/3))
        t_tot = 0.3
        tr2 = read_newick("(A:0.1,B:0.2);"; rooted=true)
        aln2 = SiteAlignment(["A", "B"], ["ACGTACGT", "ACGAACGT"], DNAAlphabet())
        # 7 matching sites, 1 differing site
        ll = tree_loglikelihood(aln2, tr2, JC69())
        e = exp(-4.0 * t_tot / 3.0)
        p_same = 0.25 * (0.25 + 0.75 * e)
        p_diff = 0.25 * (0.25 - 0.25 * e)
        expected_ll = 7 * log(p_same) + 1 * log(p_diff)
        @test isapprox(ll, expected_ll; atol=1e-12)

        # Pulley Principle (reversibility): moving root position on reversible model leaves loglik invariant!
        tr2_shifted = read_newick("(A:0.25,B:0.05);"; rooted=true)
        @test isapprox(tree_loglikelihood(aln2, tr2_shifted, HKY85(3.0, [0.3, 0.2, 0.25, 0.25])),
                       tree_loglikelihood(aln2, tr2, HKY85(3.0, [0.3, 0.2, 0.25, 0.25])); atol=1e-12)
    end

    @testset "Incremental Dirty-Node Cache & O(1) Rollback Invariance" begin
        rng = MersenneTwister(123)
        tt = read_newick("(((A:0.1,B:0.1):0.15,(C:0.12,D:0.12):0.13):0.2,(E:0.2,F:0.2):0.25);"; rooted=true)
        sub = GTR([1.0, 3.5, 0.9, 1.2, 4.0, 1.0], [0.3, 0.2, 0.22, 0.28])
        rhas = DiscreteGamma(0.7, 4)
        clk = StrictClock(1.2)
        aln = simulate_alignment(tt, sub, 300; rate_model=rhas, clock=clk, rng=rng)

        cache = TreeLikelihoodCache(aln, tt, sub, rhas)
        ll_full0 = tree_loglikelihood!(cache, tt, sub, rhas, clk; force_full=true)
        @test isfinite(ll_full0)

        # Checkpoint, perturb one internal node height, mark dirty to root, evaluate incrementally
        tt_backup = copy(tt)
        checkpoint_cache!(cache)
        node_u = tt.parent[1]
        tt.node_heights[node_u] += 0.03
        sync_branch_lengths!(tt)
        mark_dirty_to_root!(tt, node_u)

        ll_inc = tree_loglikelihood!(cache, tt, sub, rhas, clk; force_full=false)
        ll_ref = tree_loglikelihood(aln, tt, sub, rhas, clk)
        @test isapprox(ll_inc, ll_ref; atol=1e-12)

        # Rollback must restore exact previous loglik and state!
        copy_into!(tt, tt_backup)
        rollback_cache!(cache)
        @test cache.last_loglik == ll_full0
        # Subsequent incremental evaluation on another branch still matches full recomputation
        node_v = tt.parent[5]
        tt.node_heights[node_v] += 0.02
        sync_branch_lengths!(tt)
        mark_dirty_to_root!(tt, node_v)
        ll_inc2 = tree_loglikelihood!(cache, tt, sub, rhas, clk; force_full=false)
        ll_ref2 = tree_loglikelihood(aln, tt, sub, rhas, clk)
        @test isapprox(ll_inc2, ll_ref2; atol=1e-12)
    end

    @testset "Linear-Time O(N) Analytical Gradients vs Finite Differences" begin
        rng = MersenneTwister(456)
        eps_fd = 1e-6

        # 1. Unrooted DNA GTR + G4 + I
        ut = read_newick("((A:0.08,B:0.11):0.07,(C:0.09,D:0.14):0.06,E:0.15);"; rooted=false)
        sub_dna = GTR([1.0, 3.2, 0.8, 1.1, 3.8, 1.0], [0.28, 0.22, 0.24, 0.26])
        rhas_dna = GammaInvariant(0.6, 0.15, 4)
        aln_dna = simulate_alignment(ut, sub_dna, 250; rate_model=rhas_dna, rng=rng)

        cache_dna = TreeLikelihoodCache(aln_dna, ut, sub_dna, rhas_dna)
        grad_b = zeros(ntotal_nodes(ut))
        ll = loglikelihood_and_branch_gradient!(grad_b, cache_dna, ut, sub_dna, rhas_dna, NoClock())
        @test isfinite(ll)
        for v in 1:ntotal_nodes(ut)
            v == root_node(ut) && continue
            ut_p = copy(ut); ut_p.branch_length[v] += eps_fd
            ut_m = copy(ut); ut_m.branch_length[v] -= eps_fd
            fd = (tree_loglikelihood(aln_dna, ut_p, sub_dna, rhas_dna) -
                  tree_loglikelihood(aln_dna, ut_m, sub_dna, rhas_dna)) / (2 * eps_fd)
            @test isapprox(grad_b[v], fd; rtol=1e-5, atol=1e-6)
        end

        # 2. TimeTree Node-Height & StrictClock Gradients (Heterochronous + Codon GY94 + Mixture)
        tt = read_newick("((A[&time=10.0]:0.4,B[&time=10.5]:0.9):0.6,(C[&time=11.0]:1.2,D[&time=11.0]:1.2):0.8);"; rooted=true)
        sub_cod = MixtureSubstitutionModel([GY94(0.2, 2.5), GY94(1.8, 2.5)], [0.7, 0.3])
        clk = StrictClock(0.35)
        aln_cod = simulate_alignment(tt, sub_cod, 60; clock=clk, rng=rng)

        cache_cod = TreeLikelihoodCache(aln_cod, tt, sub_cod, UniformRates())
        grad_h = zeros(ntotal_nodes(tt))
        ll_c, grad_s = loglikelihood_and_height_gradient!(grad_h, cache_cod, tt, sub_cod, UniformRates(), clk)
        @test isfinite(ll_c)
        for u in (ntips(tt) + 1):ntotal_nodes(tt)
            tt_p = copy(tt); tt_p.node_heights[u] += eps_fd; sync_branch_lengths!(tt_p)
            tt_m = copy(tt); tt_m.node_heights[u] -= eps_fd; sync_branch_lengths!(tt_m)
            fd = (tree_loglikelihood(aln_cod, tt_p, sub_cod, UniformRates(), clk) -
                  tree_loglikelihood(aln_cod, tt_m, sub_cod, UniformRates(), clk)) / (2 * eps_fd)
            @test isapprox(grad_h[u], fd; rtol=1e-5, atol=1e-6)
        end
        # Clock rate gradient
        g_rate = clock_rate_gradient(grad_s, clk, tt)
        fd_rate = (tree_loglikelihood(aln_cod, tt, sub_cod, UniformRates(), StrictClock(clk.rate + eps_fd)) -
                   tree_loglikelihood(aln_cod, tt, sub_cod, UniformRates(), StrictClock(clk.rate - eps_fd))) / (2 * eps_fd)
        @test isapprox(g_rate, fd_rate; rtol=1e-5, atol=1e-6)

        # 3. 20-state Amino Acid LG + G4 gradients
        sub_aa = LG()
        rhas_aa = DiscreteGamma(1.2, 4)
        aln_aa = simulate_alignment(ut, sub_aa, 120; rate_model=rhas_aa, rng=rng)
        cache_aa = TreeLikelihoodCache(aln_aa, ut, sub_aa, rhas_aa)
        grad_aa = zeros(ntotal_nodes(ut))
        loglikelihood_and_branch_gradient!(grad_aa, cache_aa, ut, sub_aa, rhas_aa, NoClock())
        for v in 1:ntotal_nodes(ut)
            v == root_node(ut) && continue
            ut_p = copy(ut); ut_p.branch_length[v] += eps_fd
            ut_m = copy(ut); ut_m.branch_length[v] -= eps_fd
            fd = (tree_loglikelihood(aln_aa, ut_p, sub_aa, rhas_aa) -
                  tree_loglikelihood(aln_aa, ut_m, sub_aa, rhas_aa)) / (2 * eps_fd)
            @test isapprox(grad_aa[v], fd; rtol=1e-5, atol=1e-6)
        end

        # 4. Mixed-datatype PartitionedAlignment (DNA + Codon + AA sharing tree)
        aln_cod_u = simulate_alignment(ut, GY94(0.4, 2.0), 40; rng=rng)
        pa = PartitionedAlignment(["dna" => aln_dna, "codon" => aln_cod_u, "aa" => aln_aa])
        ll_part = partitioned_loglikelihood(pa, ut, [sub_dna, GY94(0.4, 2.0), sub_aa], [rhas_dna, UniformRates(), rhas_aa])
        ll_sum = tree_loglikelihood(aln_dna, ut, sub_dna, rhas_dna) +
                 tree_loglikelihood(aln_cod_u, ut, GY94(0.4, 2.0)) +
                 tree_loglikelihood(aln_aa, ut, sub_aa, rhas_aa)
        @test isapprox(ll_part, ll_sum; atol=1e-11)
    end

    @testset "Deep Tree Underflow Protection" begin
        # 64-tip tree where unscaled partial likelihoods would underflow Float64 (~1e-308)
        rng = MersenneTwister(789)
        function make_balanced(n::Int, bl::Float64)
            names = ["t$i" for i in 1:n]
            while length(names) > 1
                next_l = String[]
                for i in 1:2:length(names)
                    push!(next_l, "($(names[i]):$bl,$(names[i+1]):$bl)")
                end
                names = next_l
            end
            return read_newick(names[1] * ";"; rooted=true)
        end
        tt64 = make_balanced(64, 0.15)
        aln64 = simulate_alignment(tt64, LG(), 40; rng=rng) # 20-state AA underflows fast without scaling!
        ll64 = tree_loglikelihood(aln64, tt64, LG())
        @test isfinite(ll64)
        @test ll64 < 0.0
    end
end
