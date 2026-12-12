using Test
using PhyloInference
using Distributions
using Random
using Statistics

@testset "G1–G3 Optimizations: Zero-Copy Repeat Cache, AVMVN Block, & Incremental Fitch Cache" begin
    @testset "G1: SiteRepeatLikelihoodCache zero-copy rmap_slot, 1-log scaled root, & AutoBackend" begin
        rng = MersenneTwister(202601)
        # 24-taxon tree with deep divergence to exercise underflow rescaling (any_scaled = true)
        tr0 = read_newick(
            "(((((t1:0.2,t2:0.2):0.3,(t3:0.25,t4:0.25):0.25):0.4,((t5:0.15,t6:0.15):0.35,(t7:0.2,t8:0.2):0.3):0.4):0.5," *
            "(((t9:0.2,t10:0.2):0.3,(t11:0.25,t12:0.25):0.25):0.4,((t13:0.15,t14:0.15):0.35,(t15:0.2,t16:0.2):0.3):0.4):0.5):0.6," *
            "(((t17:0.2,t18:0.2):0.3,(t19:0.25,t20:0.25):0.25):0.5,((t21:0.15,t22:0.15):0.35,(t23:0.2,t24:0.2):0.3):0.5):0.9);";
            rooted = true
        )
        sub0 = HKY85(6.0, [0.3, 0.2, 0.2, 0.3])
        aln = simulate_alignment(tr0, sub0, 1200;
            rate_model = GammaInvariant(0.4, 0.35, 4; method = :median),
            clock = StrictClock(1.0), rng = rng)

        for rm in (DiscreteGamma(0.35, 4; method = :median), GammaInvariant(0.4, 0.35, 4; method = :median))
            tr_n = copy(tr0)
            tr_r = copy(tr0)
            clk = StrictClock(1.0)
            cn = make_likelihood_cache(NativeBackend(threaded = true), aln, tr_n, sub0, rm)
            cr = make_likelihood_cache(ExactRepeatBackend(threaded = true), aln, tr_r, sub0, rm)
            lln0 = tree_loglikelihood!(cn, tr_n, sub0, rm, clk; force_full = true)
            llr0 = tree_loglikelihood!(cr, tr_r, sub0, rm, clk; force_full = true)
            @test abs(lln0 - llr0) < 1e-10

            # Verify zero-copy rmap_slot reuse on fixed-topology moves
            r_init_slots = copy(cr.rmap_slot)
            r_init_sig = cr.root_weights_sig
            @test r_init_sig != UInt64(0)

            nt = ntips(tr_n); ntot = ntotal_nodes(tr_n)
            sub = sub0
            max_diff = abs(lln0 - llr0)
            for step in 1:120
                mv = step % 3
                checkpoint_cache!(cn); checkpoint_cache!(cr)
                if mv == 0
                    sub = HKY85(2.0 + 10.0 * rand(rng), [0.3, 0.2, 0.2, 0.3])
                    mark_all_dirty!(tr_n); mark_all_dirty!(tr_r)
                    lln = tree_loglikelihood!(cn, tr_n, sub, rm, clk)
                    llr = tree_loglikelihood!(cr, tr_r, sub, rm, clk)
                    max_diff = max(max_diff, abs(lln - llr))
                    if step == 3
                        # Fixed-topology move must NOT alter rmap_slot or root_weights_sig!
                        @test cr.rmap_slot == r_init_slots
                        @test cr.root_weights_sig == r_init_sig
                    end
                elseif mv == 1
                    u = rand(rng, (nt + 1):ntot)
                    old_h = tr_n.node_heights[u]
                    lo = max(tr_n.node_heights[tr_n.children[u][1]], tr_n.node_heights[tr_n.children[u][2]])
                    hi = tr_n.parent[u] == 0 ? old_h * 1.4 : tr_n.node_heights[tr_n.parent[u]]
                    new_h = lo + (0.15 + 0.7 * rand(rng)) * (hi - lo)
                    for t in (tr_n, tr_r)
                        t.node_heights[u] = new_h
                        sync_branch_lengths!(t)
                        mark_dirty_to_root!(t, u)
                    end
                    lln = tree_loglikelihood!(cn, tr_n, sub, rm, clk)
                    llr = tree_loglikelihood!(cr, tr_r, sub, rm, clk)
                    max_diff = max(max_diff, abs(lln - llr))
                    if rand(rng) < 0.5
                        for t in (tr_n, tr_r)
                            t.node_heights[u] = old_h
                            sync_branch_lengths!(t)
                            clear_dirty!(t)
                        end
                        rollback_cache!(cn); rollback_cache!(cr)
                    end
                else
                    u = rand(rng, 1:ntot)
                    p = tr_n.parent[u]; p == 0 && continue
                    gp = tr_n.parent[p]; gp == 0 && continue
                    ch_gp = tr_n.children[gp]
                    uncle = ch_gp[1] == p ? ch_gp[2] : ch_gp[1]
                    tr_n.node_heights[uncle] >= tr_n.node_heights[p] && continue
                    for t in (tr_n, tr_r)
                        t.children[p][1] == u ? (t.children[p][1] = uncle) : (t.children[p][2] = uncle)
                        t.children[gp][1] == uncle ? (t.children[gp][1] = u) : (t.children[gp][2] = u)
                        t.parent[uncle] = p; t.parent[u] = gp
                        sync_branch_lengths!(t)
                        mark_dirty_to_root!(t, p)
                    end
                    lln = tree_loglikelihood!(cn, tr_n, sub, rm, clk)
                    llr = tree_loglikelihood!(cr, tr_r, sub, rm, clk)
                    max_diff = max(max_diff, abs(lln - llr))
                    if rand(rng) < 0.5
                        for t in (tr_n, tr_r)
                            t.children[p][1] == uncle ? (t.children[p][1] = u) : (t.children[p][2] = u)
                            t.children[gp][1] == u ? (t.children[gp][1] = uncle) : (t.children[gp][2] = uncle)
                            t.parent[u] = p; t.parent[uncle] = gp
                            sync_branch_lengths!(t)
                            clear_dirty!(t)
                        end
                        rollback_cache!(cn); rollback_cache!(cr)
                    end
                end
            end
            @test max_diff < 1e-10
        end

        # AutoBackend returns a valid exact likelihood cache matching NativeBackend
        c_auto = make_likelihood_cache(AutoBackend(threaded = true), aln, tr0, sub0, DiscreteGamma(0.35, 4))
        @test c_auto isa AbstractLikelihoodCache
        ll_auto = tree_loglikelihood!(c_auto, copy(tr0), sub0, DiscreteGamma(0.35, 4), StrictClock(1.0); force_full = true)
        ll_ref = tree_loglikelihood(aln, copy(tr0), sub0, DiscreteGamma(0.35, 4), StrictClock(1.0))
        @test abs(ll_auto - ll_ref) < 1e-10
    end

    @testset "G2: AVMVNOperator & SlideOperator Open-Support Bounds Guard" begin
        rng_sim = MersenneTwister(202602)
        tr_true = read_newick("((A:0.05,B:0.05):0.05,(C:0.04,D:0.06):0.04);"; rooted = true)
        aln = simulate_alignment(tr_true, HKY85(6.0, [0.3, 0.2, 0.2, 0.3]), 400;
            rate_model = GammaInvariant(0.5, 0.3, 4; method = :median),
            clock = StrictClock(1.0), rng = rng_sim)

        function make_dag(tr_init)
            dag = ModelDAG()
            add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(1.0, 0.8); init = 4.0)
            add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init = 0.8)
            add_stochastic!(dag, :pinv,  Symbol[], _ -> Beta(2.0, 2.0); init = 0.25)
            add_stochastic!(dag, :rate,  Symbol[], _ -> LogNormal(0.0, 0.5); init = 1.0)
            add_stochastic!(dag, :Ne,    Symbol[], _ -> LogNormal(-2.0, 1.0); init = 0.1)
            add_stochastic!(dag, :tree,  [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = copy(tr_init))
            add_deterministic!(dag, :Q,   [:kappa], d -> HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]))
            add_deterministic!(dag, :rm,  [:alpha, :pinv], d -> GammaInvariant(d[:alpha], d[:pinv], 4; method = :median))
            add_deterministic!(dag, :clk, [:rate], d -> StrictClock(d[:rate]))
            add_stochastic!(dag, :seq, [:tree, :Q, :rm, :clk],
                d -> PhyloCTMC(d[:tree], d[:Q]; rate_model = d[:rm], clock = d[:clk], backend = NativeBackend(threaded = false));
                init = aln, fixed = true)
            evaluate!(dag; force_full = true)
            return dag
        end

        tr0 = upgma(aln)
        # Verify SlideOperator and BactrianSlideOperator safely reject out-of-bounds pinv proposals
        dag_bnd = make_dag(tr0)
        set_value!(dag_bnd, :pinv, 0.01)
        evaluate!(dag_bnd; force_full = true)
        op_bs = BactrianSlideOperator(:pinv; width = 0.5)
        op_s  = SlideOperator(:pinv; width = 0.5)
        for _ in 1:50
            step_operator!(op_bs, dag_bnd, rng_sim)
            step_operator!(op_s, dag_bnd, rng_sim)
            @test 0.0 < dag_bnd[:pinv] < 1.0
        end

        # Verify AVMVNOperator adaptation, post-burn-in freeze, and exact posterior parity
        dag_ref = make_dag(tr0)
        dag_av  = make_dag(tr0)
        ops_ref = default_operators(dag_ref; continuous_sampler = :MH, avmvn = false)
        ops_av  = default_operators(dag_av;  continuous_sampler = :MH, avmvn = true, avmvn_tree = true, avmvn_weight = 12.0)

        av_op = first(op for op in ops_av if op isa AVMVNOperator)
        @test av_op.adapt == true
        @test av_op.tree_name == :tree

        post_ref = sample_mcmc(dag_ref; n_iter = 30_000, burnin = 6_000, thin = 15, operators = ops_ref, rng = MersenneTwister(11))
        post_av  = sample_mcmc(dag_av;  n_iter = 30_000, burnin = 6_000, thin = 15, operators = ops_av,  rng = MersenneTwister(12))

        @test av_op.adapt == false
        @test av_op.n_obs >= av_op.warmup_n
        @test 0.05 < acceptance_rate(av_op.stats) < 0.70

        for nm in (:kappa, :rate, :Ne)
            v1 = Float64.(post_ref.params[nm])
            v2 = Float64.(post_av.params[nm])
            @test abs(mean(v1) - mean(v2)) / std(v1) < 0.15
        end
        t1 = TimeTree[t for t in post_ref.trees[:tree]]
        t2 = TimeTree[t for t in post_av.trees[:tree]]
        cc1 = clade_credibilities(t1)
        cc2 = clade_credibilities(t2)
        for k in union(keys(cc1), keys(cc2))
            @test abs(get(cc1, k, 0.0) - get(cc2, k, 0.0)) < 0.03
        end
    end

    @testset "G3: Incremental BitPlaneFitchCache Sparse Overlay & Popcount Exactness" begin
        rng = MersenneTwister(202603)
        tr = read_newick(
            "((((t1:0.1,t2:0.1):0.1,(t3:0.12,t4:0.12):0.08):0.15,((t5:0.08,t6:0.08):0.12,(t7:0.1,t8:0.1):0.1):0.15):0.2," *
            "(((t9:0.1,t10:0.1):0.1,(t11:0.12,t12:0.12):0.08):0.15,((t13:0.08,t14:0.08):0.12,(t15:0.1,t16:0.1):0.1):0.15):0.2);";
            rooted = true
        )
        aln = simulate_alignment(tr, HKY85(4.0, [0.3, 0.2, 0.2, 0.3]), 500;
            rate_model = DiscreteGamma(0.5, 4), clock = StrictClock(1.0), rng = rng)

        fc_inc = PhyloInference.build_bitplane_fitch_cache(aln, tr)
        fc_ref = PhyloInference.build_bitplane_fitch_cache(aln, tr)
        nt = ntips(tr); ntot = ntotal_nodes(tr)

        max_diff = 0.0
        for step in 1:80
            # Mutate topology periodically to test incremental unpruned resync
            if step % 3 == 0
                for _ in 1:15
                    x = rand(rng, 1:ntot)
                    px = tr.parent[x]; px == 0 && continue
                    gpx = tr.parent[px]; gpx == 0 && continue
                    ch_g = tr.children[gpx]
                    unc = ch_g[1] == px ? ch_g[2] : ch_g[1]
                    tr.node_heights[unc] >= tr.node_heights[px] && continue
                    tr.children[px][1] == x ? (tr.children[px][1] = unc) : (tr.children[px][2] = unc)
                    tr.children[gpx][1] == unc ? (tr.children[gpx][1] = x) : (tr.children[gpx][2] = x)
                    tr.parent[unc] = px; tr.parent[x] = gpx
                    break
                end
            end
            r = root_node(tr)
            u = (step % 5 == 0) ? tr.children[r][rand(rng, 1:2)] : begin
                k = rand(rng, 1:(ntot - 1)); k >= r ? k + 1 : k
            end
            p = tr.parent[u]; s = sibling(tr, u); rp = (p == r) ? s : r

            PhyloInference._fitch_prepare_pruned!(fc_inc, tr, u, p, s, rp)
            PhyloInference._bitplane_fitch_down!(fc_ref, tr, u, 0, 0)
            PhyloInference._bitplane_fitch_down!(fc_ref, tr, rp, p, s)
            PhyloInference._bitplane_fitch_up!(fc_ref, tr, rp, p, s)

            in_p = falses(ntot); in_p[p] = true
            stk = [u]
            while !isempty(stk)
                w = pop!(stk); in_p[w] = true
                w > nt && append!(stk, tr.children[w])
            end
            for v in 1:ntot
                in_p[v] && continue
                d1 = PhyloInference._bitplane_fitch_attach_delta(fc_inc, u, v, v == rp)
                d2 = PhyloInference._bitplane_fitch_attach_delta(fc_ref, u, v, v == rp)
                max_diff = max(max_diff, abs(d1 - d2))
            end
        end
        @test max_diff == 0.0
    end
end
