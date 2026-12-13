using Test
using Random
using Distributions
using PhyloInference

function _make_test_timetree(nt::Int; seed::Int = 55)
    rng = MersenneTwister(seed)
    labels = ["T$i" for i in 1:nt]
    D = zeros(nt, nt)
    for i in 1:nt, j in (i+1):nt
        d = 0.2 + 1.5 * rand(rng)
        D[i, j] = D[j, i] = d
    end
    return upgma(D, labels)
end

@testset "Fused Native Kernels, Multi-Threading & libhmsbeagle Backend" begin
    @testset "1. Native Fused & Threaded Parity Across DNA, AA, Codon, Ambiguities & Rollback" begin
        rng = MersenneTwister(123)
        tt = _make_test_timetree(32; seed = 55)
        ut = neighbor_joining(simulate_alignment(tt, GTR([1.0, 4.0, 1.2, 0.8, 4.5, 1.0], [0.3, 0.2, 0.2, 0.3]), 600; rng = rng))

        # DNA GTR+G4 (rooted TimeTree & unrooted trifurcating UnrootedTree)
        Q_dna = GTR([1.2, 4.0, 0.9, 1.1, 5.0, 1.0], [0.28, 0.22, 0.23, 0.27])
        rm4 = DiscreteGamma(0.8, 4)
        aln_dna = simulate_alignment(tt, Q_dna, 1200; rate_model = rm4, clock = StrictClock(0.1), rng = rng)

        c_seq = TreeLikelihoodCache(aln_dna, tt, Q_dna, rm4; threaded = false)
        c_thr = TreeLikelihoodCache(aln_dna, tt, Q_dna, rm4; threaded = true)
        ll_seq = tree_loglikelihood!(c_seq, tt, Q_dna, rm4, StrictClock(0.1); force_full = true)
        ll_thr = tree_loglikelihood!(c_thr, tt, Q_dna, rm4, StrictClock(0.1); force_full = true)
        ll_msg = tree_loglikelihood!(c_seq, tt, Q_dna, rm4, StrictClock(0.1); force_full = true, populate_msgs = true)
        @test isfinite(ll_seq)
        @test isapprox(ll_seq, ll_thr; atol = 1e-11, rtol = 1e-12)
        @test isapprox(ll_seq, ll_msg; atol = 1e-11, rtol = 1e-12)

        # Verify dirty-node incremental update + O(1) rollback matches full evaluation
        checkpoint_cache!(c_thr)
        tt_copy = deepcopy(tt)
        u_mod = ntips(tt) + 3
        p_mod = tt.parent[u_mod]
        h_lo = maximum(tt.node_heights[c] for c in tt.children[u_mod])
        h_hi = tt.node_heights[p_mod]
        tt.node_heights[u_mod] = 0.5 * (h_lo + h_hi)
        sync_branch_lengths!(tt)
        mark_dirty_to_root!(tt, u_mod)
        ll_inc = tree_loglikelihood!(c_thr, tt, Q_dna, rm4, StrictClock(0.1); force_full = false)
        ll_full = tree_loglikelihood!(c_seq, tt, Q_dna, rm4, StrictClock(0.1); force_full = true)
        @test isapprox(ll_inc, ll_full; atol = 1e-11, rtol = 1e-12)
        rollback_cache!(c_thr)
        copy_into!(tt, tt_copy)
        @test c_thr.last_loglik == ll_thr
        @test isapprox(c_thr.last_loglik, ll_seq; atol = 1e-11, rtol = 1e-12)

        # Unrooted trifurcating tree
        cu_seq = TreeLikelihoodCache(aln_dna, ut, Q_dna, rm4; threaded = false)
        cu_thr = TreeLikelihoodCache(aln_dna, ut, Q_dna, rm4; threaded = true)
        llu1 = tree_loglikelihood!(cu_seq, ut, Q_dna, rm4, NoClock(); force_full = true)
        llu2 = tree_loglikelihood!(cu_thr, ut, Q_dna, rm4, NoClock(); force_full = true)
        @test isapprox(llu1, llu2; atol = 1e-11, rtol = 1e-12)

        # Ambiguous DNA sites: 'N'/'-' stay compact via padded column ns+1; partial IUPAC ('R','Y') falls back to partials
        seqs_amb = copy(aln_dna.sequences)
        seqs_amb[1] = "RYNNN-" * seqs_amb[1][7:end]
        seqs_amb[2] = "NNN---" * seqs_amb[2][7:end]
        aln_amb = SiteAlignment(aln_dna.taxa, seqs_amb, DNAAlphabet())
        ca1 = TreeLikelihoodCache(aln_amb, tt, Q_dna, rm4; threaded = false)
        ca2 = TreeLikelihoodCache(aln_amb, tt, Q_dna, rm4; threaded = true)
        @test !ca1.tip_is_compact[1]
        @test ca1.tip_is_compact[2]
        @test ca1.tip_is_compact[3]
        @test isapprox(
            tree_loglikelihood!(ca1, tt, Q_dna, rm4, StrictClock(0.1); force_full = true),
            tree_loglikelihood!(ca2, tt, Q_dna, rm4, StrictClock(0.1); force_full = true);
            atol = 1e-11, rtol = 1e-12
        )

        # 20-state Amino Acid WAG + G4
        Q_aa = WAG()
        aln_aa = simulate_alignment(tt, Q_aa, 500; rate_model = rm4, clock = StrictClock(0.1), rng = rng)
        caa1 = TreeLikelihoodCache(aln_aa, tt, Q_aa, rm4; threaded = false)
        caa2 = TreeLikelihoodCache(aln_aa, tt, Q_aa, rm4; threaded = true)
        ll_aa1 = tree_loglikelihood!(caa1, tt, Q_aa, rm4, StrictClock(0.1); force_full = true)
        ll_aa2 = tree_loglikelihood!(caa2, tt, Q_aa, rm4, StrictClock(0.1); force_full = true)
        @test isfinite(ll_aa1)
        @test isapprox(ll_aa1, ll_aa2; atol = 1e-10, rtol = 1e-11)

        # 61-state Codon GY94
        tt8 = _make_test_timetree(8; seed = 77)
        Q_cod = GY94(0.4, 2.5)
        aln_cod = simulate_alignment(tt8, Q_cod, 150; clock = StrictClock(0.1), rng = rng)
        cc1 = TreeLikelihoodCache(aln_cod, tt8, Q_cod, UniformRates(); threaded = false)
        cc2 = TreeLikelihoodCache(aln_cod, tt8, Q_cod, UniformRates(); threaded = true)
        @test isapprox(
            tree_loglikelihood!(cc1, tt8, Q_cod, UniformRates(), StrictClock(0.1); force_full = true),
            tree_loglikelihood!(cc2, tt8, Q_cod, UniformRates(), StrictClock(0.1); force_full = true);
            atol = 1e-10
        )
    end

    @testset "2. libhmsbeagle Backend Parity, O(1) Rollback, Multi-Thread & GPU" begin
        if !beagle_available()
            @info "libhmsbeagle not installed on this host — skipping live BEAGLE backend tests"
            @test !beagle_available()
        else
            ver = beagle_version()
            res = beagle_resources()
            @test !isempty(ver)
            @test !isempty(res)

            rng = MersenneTwister(456)
            tt = _make_test_timetree(20; seed = 88)
            Q_dna = GTR([1.2, 4.0, 0.9, 1.1, 5.0, 1.0], [0.28, 0.22, 0.23, 0.27])
            rm4 = DiscreteGamma(0.8, 4)
            clk = StrictClock(0.1)
            aln_dna = simulate_alignment(tt, Q_dna, 1000; rate_model = rm4, clock = clk, rng = rng)

            # Native reference
            cn = TreeLikelihoodCache(aln_dna, tt, Q_dna, rm4)
            ll_nat = tree_loglikelihood!(cn, tt, Q_dna, rm4, clk; force_full = true)

            # BEAGLE CPU SSE 1t & 4t (double precision)
            for nthr in (1, 4)
                cb = BeagleTreeLikelihoodCache(aln_dna, tt, Q_dna, rm4;
                    backend = BeagleBackend(resource = :cpu, sse = true, threads = nthr, precision = :double))
                ll_b = tree_loglikelihood!(cb, tt, Q_dna, rm4, clk; force_full = true)
                @test isapprox(ll_b, ll_nat; rtol = 1e-9, atol = 1e-7)

                # Test incremental dirty-node update & O(1) rollback inside BEAGLE!
                checkpoint_cache!(cb)
                tt_saved = deepcopy(tt)
                u_mod = ntips(tt) + 2
                h_lo = maximum(tt.node_heights[c] for c in tt.children[u_mod])
                h_hi = tt.node_heights[tt.parent[u_mod]]
                tt.node_heights[u_mod] = 0.5 * (h_lo + h_hi)
                sync_branch_lengths!(tt)
                mark_dirty_to_root!(tt, u_mod)
                ll_b_inc = tree_loglikelihood!(cb, tt, Q_dna, rm4, clk; force_full = false)
                ll_n_new = tree_loglikelihood!(cn, tt, Q_dna, rm4, clk; force_full = true)
                @test isapprox(ll_b_inc, ll_n_new; rtol = 1e-9, atol = 1e-7)

                rollback_cache!(cb)
                copy_into!(tt, tt_saved)
                @test isapprox(cb.last_loglik, ll_b; atol = 1e-10)
            end

            # Unrooted trifurcating tree on BEAGLE
            ut = neighbor_joining(aln_dna)
            cun = TreeLikelihoodCache(aln_dna, ut, Q_dna, rm4)
            cub = BeagleTreeLikelihoodCache(aln_dna, ut, Q_dna, rm4; backend = BeagleBackend(resource = :cpu, sse = true))
            @test isapprox(
                tree_loglikelihood!(cub, ut, Q_dna, rm4, NoClock(); force_full = true),
                tree_loglikelihood!(cun, ut, Q_dna, rm4, NoClock(); force_full = true);
                rtol = 1e-9, atol = 1e-7
            )

            # 20-state Amino Acid WAG+G4 on BEAGLE CPU SSE
            Q_aa = WAG()
            aln_aa = simulate_alignment(tt, Q_aa, 400; rate_model = rm4, clock = clk, rng = rng)
            caa_n = TreeLikelihoodCache(aln_aa, tt, Q_aa, rm4)
            caa_b = BeagleTreeLikelihoodCache(aln_aa, tt, Q_aa, rm4; backend = BeagleBackend(resource = :cpu, sse = true))
            ll_aa_n = tree_loglikelihood!(caa_n, tt, Q_aa, rm4, clk; force_full = true)
            ll_aa_b = tree_loglikelihood!(caa_b, tt, Q_aa, rm4, clk; force_full = true)
            @test isapprox(ll_aa_b, ll_aa_n; rtol = 1e-9, atol = 1e-7)

            # GPU OpenCL (if GPU resource detected)
            has_gpu = any(r -> (r.support_flags & (Int64(1) << 16)) != 0, res)
            if has_gpu
                caa_gpu = BeagleTreeLikelihoodCache(aln_aa, tt, Q_aa, rm4;
                    backend = BeagleBackend(resource = :gpu, precision = :single))
                ll_aa_gpu = tree_loglikelihood!(caa_gpu, tt, Q_aa, rm4, clk; force_full = true)
                @test isapprox(ll_aa_gpu, ll_aa_n; rtol = 1e-4, atol = 5e-1)
            end

            # 61-state Codon GY94 on BEAGLE CPU
            tt8 = _make_test_timetree(8; seed = 99)
            Q_cod = GY94(0.4, 2.5)
            aln_cod = simulate_alignment(tt8, Q_cod, 120; clock = clk, rng = rng)
            cc_n = TreeLikelihoodCache(aln_cod, tt8, Q_cod, UniformRates())
            cc_b = BeagleTreeLikelihoodCache(aln_cod, tt8, Q_cod, UniformRates(); backend = BeagleBackend(resource = :cpu, sse = true))
            @test isapprox(
                tree_loglikelihood!(cc_b, tt8, Q_cod, UniformRates(), clk; force_full = true),
                tree_loglikelihood!(cc_n, tt8, Q_cod, UniformRates(), clk; force_full = true);
                rtol = 1e-9, atol = 1e-7
            )

            # End-to-end @phylomodel + BeagleBackend + sample_mcmc(:MH & :NUTS) + fit_map
            emp_pi = empirical_frequencies(aln_dna; pseudocount = 0.0)
            dag_b = @phylomodel begin
                pi <- emp_pi
                kappa ~ (LogNormal(1.0, 0.5) => 3.0)
                alpha ~ (Exponential(1.0) => 0.8)
                rate  ~ (LogNormal(log(0.1), 0.5) => 0.1)
                Ne    ~ (LogNormal(log(1.0), 0.5) => 1.0)
                Q     := HKY85(kappa, pi)
                rhas  := DiscreteGamma(alpha, 4)
                clock := StrictClock(rate)
                tree  ~ (ConstantCoalescentPrior(Ne) => deepcopy(tt))
                seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock,
                                  backend = BeagleBackend(resource = :cpu, sse = true, threads = 2))
                clamp!(seq, aln_dna)
            end
            @test dag_b.nodes[:seq].cache isa BeagleTreeLikelihoodCache
            @test isfinite(logjoint(dag_b))
            post_mh = sample_mcmc(dag_b; n_iter = 60, burnin = 10, thin = 2, continuous_sampler = :MH, rng = MersenneTwister(1))
            @test nsamples(post_mh) == 25
            @test all(isfinite, post_mh.logjoint)
            post_nuts = sample_mcmc(dag_b; n_iter = 15, burnin = 5, thin = 1, continuous_sampler = :NUTS, nuts_max_depth = 3, rng = MersenneTwister(2))
            @test nsamples(post_nuts) == 10
            @test all(isfinite, post_nuts.logjoint)
        end
    end
end
