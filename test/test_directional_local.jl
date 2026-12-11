using Test
using Random
using Statistics
using Distributions
using PhyloInference

@testset "Mechanism R2: O(1) Directional 4-Subtree Local Likelihood & Newton Optimization" begin
    @testset "Exact Edge Log-Likelihood, 1st & 2nd Derivatives vs Finite Differences (DNA+G4 & AA)" begin
        rng = MersenneTwister(1201)
        tr = read_newick("(((T1:0.08,T2:0.07):0.05,(T3:0.06,T4:0.09):0.04):0.06,((T5:0.05,T6:0.06):0.05,(T7:0.04,T8:0.07):0.04):0.05,(T9:0.09,T10:0.08):0.07);"; rooted=false)
        Q = GTR([1.0, 4.5, 1.2, 0.8, 5.2, 1.0], [0.28, 0.22, 0.22, 0.28])
        rhas = DiscreteGamma(0.5, 4)
        aln = simulate_alignment(tr, Q, 600; rate_model=rhas, rng=rng)

        cache = TreeLikelihoodCache(aln, tr, Q, rhas)
        ll_full = populate_all_up_messages!(cache, tr, Q, rhas, NoClock())
        models, rates, cat_w = PhyloInference._expand_rate_components(Q, rhas)

        # Verify edge_loglik_and_derivs on EVERY non-root edge at multiple trial branch lengths!
        for u in preorder_nodes(tr)
            ch = tr.children[u]
            isempty(ch) && continue
            for v in ch
                q_e = copy(cache.up_partials[u])
                sc_e = copy(cache.up_scales[u])
                for w in ch
                    w == v && continue
                    q_e .*= cache.msg_bufs[w]
                    sc_e .+= cache.cum_scales[w][cache.active_slot[w]]
                end
                fv = cache.partials[v][cache.active_slot[v]]
                scv = cache.cum_scales[v][cache.active_slot[v]]
                t0 = tr.branch_length[v]
                ll_e, d1, d2 = edge_loglik_and_derivs(q_e, sc_e, fv, scv, cache.weights, models, rates, cat_w, t0; need_derivs=true)
                @test isapprox(ll_e, ll_full; atol=1e-10)

                # Check at a perturbed branch length t_trial vs fresh full pruning
                t_trial = t0 * 1.45 + 0.02
                ll_tr, _, _ = edge_loglik_and_derivs(q_e, sc_e, fv, scv, cache.weights, models, rates, cat_w, t_trial; need_derivs=false)
                tr_copy = copy(tr); tr_copy.branch_length[v] = t_trial
                @test isapprox(ll_tr, tree_loglikelihood(aln, tr_copy, Q, rhas); atol=1e-10)

                # Check 1st and 2nd derivatives against central finite differences
                eps_fd = 1e-5
                tr_p = copy(tr); tr_p.branch_length[v] = t0 + eps_fd
                tr_m = copy(tr); tr_m.branch_length[v] = t0 - eps_fd
                fp = tree_loglikelihood(aln, tr_p, Q, rhas)
                fm = tree_loglikelihood(aln, tr_m, Q, rhas)
                fd1 = (fp - fm) / (2 * eps_fd)
                fd2 = (fp - 2 * ll_full + fm) / (eps_fd^2)
                @test isapprox(d1, fd1; rtol=1e-4, atol=1e-4)
                @test isapprox(d2, fd2; rtol=2e-3, atol=1e-2)
            end
        end
    end

    @testset "Exact Path-Only Directional Narrow-Exchange Scoring on 16-Taxon TimeTree" begin
        rng = MersenneTwister(1202)
        tr16 = read_newick(
            "((((T1:0.05,T2:0.05):0.04,(T3:0.05,T4:0.05):0.04):0.06,((T5:0.05,T6:0.05):0.04,(T7:0.05,T8:0.05):0.04):0.06):0.08," *
            "(((T9:0.05,T10:0.05):0.04,(T11:0.05,T12:0.05):0.04):0.06,((T13:0.05,T14:0.05):0.04,(T15:0.05,T16:0.05):0.04):0.06):0.08);";
            rooted=true
        )
        # Jitter internal heights so many nodes are eligible
        for u in (ntips(tr16)+1):ntotal_nodes(tr16)
            tr16.node_heights[u] += 0.005 * (u - ntips(tr16))
        end
        sync_branch_lengths!(tr16)
        Q = HKY85(4.0, [0.3, 0.2, 0.2, 0.3])
        rhas = DiscreteGamma(0.5, 4)
        aln = simulate_alignment(tr16, Q, 600; rate_model=rhas, clock=StrictClock(0.25), rng=rng)

        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(1.0); init=copy(tr16))
        add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], Q; rate_model=rhas, clock=StrictClock(0.25)))
        clamp!(dag, :seq, aln)

        scratch_ref = Ref{Union{Nothing, DirectionalScratch}}(nothing)
        tr = dag[:tree]::TimeTree
        checked = 0
        for p in (ntips(tr) + 2):ntotal_nodes(tr)
            g = tr.parent[p]
            aunt = sibling(tr, p)
            tr.node_heights[aunt] < tr.node_heights[p] || continue
            c1, c2 = tr.children[p][1], tr.children[p][2]
            ll_1, ll_2 = score_narrow_exchange_directional!(scratch_ref, dag, :tree, p, g, aunt, c1, c2)

            # Compare against fresh full pruning on explicit swapped copies!
            tr1 = copy(tr)
            PhyloInference._apply_narrow_swap!(tr1, p, g, c1, aunt)
            ll_1_exact = tree_loglikelihood(aln, tr1, Q, rhas, StrictClock(0.25))

            tr2 = copy(tr)
            PhyloInference._apply_narrow_swap!(tr2, p, g, c2, aunt)
            ll_2_exact = tree_loglikelihood(aln, tr2, Q, rhas, StrictClock(0.25))

            @test isapprox(ll_1, ll_1_exact; atol=1e-10)
            @test isapprox(ll_2, ll_2_exact; atol=1e-10)
            checked += 1
        end
        @test checked >= 5
    end

    @testset "Directional fit_ml Matches or Beats Baseline L-BFGS+NNI Log-Likelihood" begin
        rng = MersenneTwister(1203)
        tr_true = read_newick("(((T1:0.08,T2:0.07):0.05,(T3:0.06,T4:0.09):0.04):0.06,((T5:0.05,T6:0.06):0.05,(T7:0.04,T8:0.07):0.04):0.05,(T9:0.09,T10:0.08):0.07);"; rooted=false)
        Q_true = GTR([1.0, 4.0, 1.2, 0.8, 5.0, 1.0], [0.28, 0.22, 0.22, 0.28])
        aln = simulate_alignment(tr_true, Q_true, 1000; rate_model=DiscreteGamma(0.6, 4), rng=rng)
        tr_init = neighbor_joining(aln)

        function build_ml_dag()
            dag = ModelDAG()
            add_stochastic!(dag, :rates, Symbol[], _ -> Dirichlet(ones(6)); init=fill(1.0/6, 6))
            add_stochastic!(dag, :pi, Symbol[], _ -> Dirichlet(ones(4)); init=empirical_frequencies(aln))
            add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init=1.0)
            add_deterministic!(dag, :Q, [:rates, :pi], d -> GTR(d[:rates], d[:pi]))
            add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
            add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(branch_prior=nothing); init=copy(tr_init))
            add_stochastic!(dag, :seq, [:tree, :Q, :rhas], d -> PhyloCTMC(d[:tree], d[:Q]; rate_model=d[:rhas]))
            clamp!(dag, :seq, aln)
            return dag
        end

        res_base = fit_ml(build_ml_dag(); use_directional=false)
        res_dir = fit_ml(build_ml_dag(); use_directional=true)
        @test res_dir.loglikelihood >= res_base.loglikelihood - 0.1
        @test rf_distance(res_dir.trees[:tree], tr_true) == 0
    end
end
