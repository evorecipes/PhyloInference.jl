using Test
using PhyloInference
using Distributions
using ForwardDiff
using Random
using Statistics

@testset "H1-H4 Experiments: Hybrid Tiered Cache, UCLN NCP, Warm-Start, Clock QC & Serial BDSKY" begin

    @testset "H1: Hybrid tiered SiteRepeatLikelihoodCache exactness & IUPAC partials" begin
        rng = MersenneTwister(1234)
        nt = 36
        # Simulate high-pattern DNA alignment (>= 1,024 patterns) with partial IUPAC ambiguities
        labels = ["T$i" for i in 1:nt]
        D = [i == j ? 0.0 : 0.04 + 0.01 * abs(i - j) / nt for i in 1:nt, j in 1:nt]
        tr_u = neighbor_joining(D, labels)
        dates = collect(range(2015.0, 2024.0; length = nt))
        tr0 = date_unrooted_tree(tr_u, dates)

        sub0 = HKY85(4.5, [0.28, 0.22, 0.23, 0.27])
        rm0  = GammaInvariant(0.65, 0.35, 4; method = :median, normalize_mean = true)
        clk0 = StrictClock(0.015)
        aln_raw = simulate_alignment(tr0, sub0, 2200; rate_model = rm0, clock = clk0, rng = rng)

        # Inject partial IUPAC ambiguities (R, Y, M, K) into several tips to exercise _hybrid_contract_dna4_partial!
        seqs = copy(aln_raw.sequences)
        for idx in (1, 5, 17, 29)
            chars = collect(seqs[idx])
            chars[10] = 'R'; chars[55] = 'Y'; chars[120] = 'M'; chars[300] = 'K'
            seqs[idx] = String(chars)
        end
        aln = SiteAlignment(aln_raw.taxa, seqs, DNAAlphabet())
        @test npatterns(aln) >= 1024

        c_nat = make_likelihood_cache(NativeBackend(threaded = true), aln, tr0, sub0, rm0)
        c_hyb = make_likelihood_cache(ExactRepeatBackend(threaded = true), aln, tr0, sub0, rm0)
        c_aut = make_likelihood_cache(AutoBackend(threaded = true), aln, tr0, sub0, rm0)
        @test c_aut isa SiteRepeatLikelihoodCache

        ll_nat0 = tree_loglikelihood!(c_nat, tr0, sub0, rm0, clk0; force_full = true)
        ll_hyb0 = tree_loglikelihood!(c_hyb, tr0, sub0, rm0, clk0; force_full = true)
        ll_aut0 = tree_loglikelihood!(c_aut, tr0, sub0, rm0, clk0; force_full = true)
        @test abs(ll_nat0 - ll_hyb0) < 1e-8
        @test abs(ll_nat0 - ll_aut0) < 1e-8

        # Test 80 mixed height moves, Narrow Exchange moves, model updates, and rollbacks
        tr_n = copy(tr0); tr_h = copy(tr0)
        ntot = ntotal_nodes(tr0)
        max_diff = 0.0
        for step in 1:80
            checkpoint_cache!(c_nat); checkpoint_cache!(c_hyb)
            saved_n = copy(tr_n); saved_h = copy(tr_h)
            if step % 3 == 0
                # Random internal height perturbation
                u = rand(rng, (nt + 1):ntot)
                lo = max(tr_n.node_heights[tr_n.children[u][1]], tr_n.node_heights[tr_n.children[u][2]])
                hi = tr_n.parent[u] == 0 ? tr_n.node_heights[u] * 1.4 : tr_n.node_heights[tr_n.parent[u]]
                nh = lo + rand(rng) * (hi - lo)
                for t in (tr_n, tr_h)
                    t.node_heights[u] = nh
                    sync_branch_lengths!(t)
                    mark_dirty_to_root!(t, u)
                end
            elseif step % 3 == 1
                # Narrow exchange if valid
                cands = [p for p in (nt + 1):ntot if tr_n.parent[p] != 0 &&
                         tr_n.node_heights[sibling(tr_n, p)] < tr_n.node_heights[p]]
                if !isempty(cands)
                    p = rand(rng, cands)
                    g = tr_n.parent[p]
                    aunt = sibling(tr_n, p)
                    c = rand(rng, tr_n.children[p])
                    for t in (tr_n, tr_h)
                        idx_c = findfirst(==(c), t.children[p]); t.children[p][idx_c] = aunt
                        idx_a = findfirst(==(aunt), t.children[g]); t.children[g][idx_a] = c
                        t.parent[aunt] = p; t.parent[c] = g
                        sync_branch_lengths!(t)
                        mark_dirty_to_root!(t, p); mark_dirty_to_root!(t, g)
                    end
                end
            else
                # Model parameter update (force_full)
                sub0 = HKY85(2.0 + 4.0 * rand(rng), [0.28, 0.22, 0.23, 0.27])
            end
            ff = (step % 3 == 2)
            ln = tree_loglikelihood!(c_nat, tr_n, sub0, rm0, clk0; force_full = ff)
            lh = tree_loglikelihood!(c_hyb, tr_h, sub0, rm0, clk0; force_full = ff)
            max_diff = max(max_diff, abs(ln - lh))
            if step % 2 == 0
                rollback_cache!(c_nat); rollback_cache!(c_hyb)
                tr_n = saved_n; tr_h = saved_h
            end
        end
        @test max_diff < 1e-8
    end

    @testset "H2: BranchRatePrior & UCLNStdevRescaleOperator exactness" begin
        rng = MersenneTwister(42)
        td_map = Dict("A" => 2020.0, "B" => 2021.0, "C" => 2020.5, "D" => 2019.5)
        tr0 = read_newick("((A:1.5,B:0.5):2.0,(C:1.0,D:2.0):1.5);"; rooted = true, tip_dates = td_map)
        ntot = ntotal_nodes(tr0); r_idx = root_node(tr0)

        # 1. BranchRatePrior skips root slot and matches sum of 2n - 2 active branches
        sd0 = 0.4; mn0 = 0.01; mu0 = log(mn0) - 0.5 * sd0^2
        brp = BranchRatePrior(LogNormal(mu0, sd0), ntot, r_idx)
        rates = [0.008, 0.012, 0.009, 0.011, 999.0, 0.010, 0.007]
        rates[r_idx] = 1e6 # changing root slot must not affect logpdf!
        lp1 = logpdf(brp, rates)
        rates2 = copy(rates); rates2[r_idx] = 1e-6
        lp2 = logpdf(brp, rates2)
        @test lp1 == lp2
        expected_lp = sum(logpdf(LogNormal(mu0, sd0), rates[k]) for k in 1:ntot if k != r_idx)
        @test isapprox(lp1, expected_lp; atol = 1e-13)

        # 2. Exact ForwardDiff Jacobian and exact prior-ratio cancellation of UCLNStdevRescaleOperator
        active = [k for k in 1:ntot if k != r_idx]
        m_act = length(active)
        u_step = 0.23
        function map_fn(x)
            sd = x[1]
            rs = x[2:end]
            sd_new = sd * exp(u_step)
            mu_old = log(mn0) - 0.5 * sd * sd
            mu_new = log(mn0) - 0.5 * sd_new * sd_new
            ratio = sd_new / sd
            rs_new = [exp(mu_new + ratio * (log(r) - mu_old)) for r in rs]
            return vcat(sd_new, rs_new)
        end
        x0 = vcat(sd0, rates[active])
        J = ForwardDiff.jacobian(map_fn, x0)
        fd_logdet = log(abs(det(J)))
        x1 = map_fn(x0)
        analytic_log_hr = (m_act + 1) * u_step + sum(log(x1[1 + i]) - log(x0[1 + i]) for i in 1:m_act)
        @test abs(fd_logdet - analytic_log_hr) < 1e-12

        # Prior + Jacobian cancellation for branch rates under z-score preserving rescale!
        d_old = BranchRatePrior(LogNormal(log(mn0) - 0.5 * sd0^2, sd0), ntot, r_idx)
        d_new = BranchRatePrior(LogNormal(log(mn0) - 0.5 * x1[1]^2, x1[1]), ntot, r_idx)
        r_new_full = copy(rates); r_new_full[active] .= x1[2:end]
        prior_diff = logpdf(d_new, r_new_full) - logpdf(d_old, rates)
        # Note: (log_hr - u_step) is the Jacobian of the branch_rates block at fixed sd_new!
        @test abs(prior_diff + (m_act * u_step + sum(log(x1[1 + i]) - log(x0[1 + i]) for i in 1:m_act))) < 1e-12

        # 3. Auto-wiring in default_operators & prior-only MCMC exactness check
        dag = ModelDAG()
        add_stochastic!(dag, :ucld_mean, Symbol[], _ -> LogNormal(log(0.01), 0.5); init = 0.01)
        add_stochastic!(dag, :ucld_stdev, Symbol[], _ -> Exponential(0.5); init = 0.4)
        add_stochastic!(dag, :tree, Symbol[], _ -> ConstantCoalescentPrior(2.0); init = copy(tr0))
        add_stochastic!(dag, :branch_rates, [:ucld_mean, :ucld_stdev],
            x -> BranchRatePrior(LogNormal(log(x[:ucld_mean]) - 0.5 * x[:ucld_stdev]^2, x[:ucld_stdev]), ntot, r_idx);
            init = fill(0.01, ntot))
        add_deterministic!(dag, :clock, [:branch_rates, :ucld_mean, :ucld_stdev],
            x -> UncorrelatedRelaxedClock(x[:branch_rates], LogNormal(log(x[:ucld_mean]) - 0.5 * x[:ucld_stdev]^2, x[:ucld_stdev])))
        add_deterministic!(dag, :Q, Symbol[], _ -> JC69())
        add_deterministic!(dag, :rhas, Symbol[], _ -> UniformRates())
        add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
            x -> PhyloCTMC(x[:tree], x[:Q]; rate_model = x[:rhas], clock = x[:clock]))
        # All-missing 1-site alignment => constant 0.0 log-likelihood (exact prior-only target!)
        clamp!(dag, :seq, SiteAlignment(tr0.tip_labels, fill("N", ntips(tr0)), DNAAlphabet()))
        evaluate!(dag; force_full = true)
        @test abs(loglikelihood(dag)) < 1e-12
        ops = default_operators(dag; continuous_sampler = :MH, include_topology = false)
        @test any(op -> op isa UCLNStdevRescaleOperator, ops)

        post = sample_mcmc(dag; n_iter = 60_000, burnin = 10_000, thin = 10, operators = ops, rng = MersenneTwister(99))
        mn_s = Float64.(post.params[:ucld_mean]); sd_s = Float64.(post.params[:ucld_stdev])
        @test abs(mean(mn_s) - mean(LogNormal(log(0.01), 0.5))) < 0.002
        @test abs(mean(sd_s) - 0.5) < 0.08
    end

    @testset "H3: warmstart_timetree across DNA, AA, and Codon alignments" begin
        rng = MersenneTwister(77)
        td_map = Dict("A" => 2018.0, "B" => 2019.0, "C" => 2020.0, "D" => 2021.0, "E" => 2022.0, "F" => 2023.0)
        tr_true = read_newick("(((A:2.0,B:1.0):1.5,(C:1.5,D:0.5):1.0):1.0,(E:1.5,F:0.5):2.5);"; rooted = true, tip_dates = td_map)

        # DNA warmstart
        aln_dna = simulate_alignment(tr_true, HKY85(5.0, [0.3, 0.2, 0.2, 0.3]), 400;
            rate_model = DiscreteGamma(0.7, 4; method = :median), clock = StrictClock(0.02), rng = rng)
        dts_dna = [td_map[t] for t in aln_dna.taxa]
        ws_dna = warmstart_timetree(aln_dna, dts_dna; rng = MersenneTwister(1))
        @test ws_dna isa WarmStartResult
        @test isfinite(ws_dna.dated_loglik) && isfinite(ws_dna.ml_loglik)
        @test ws_dna.rate > 0.0 && ws_dna.Ne > 0.0 && ws_dna.kappa > 0.0 && ws_dna.alpha > 0.0
        @test ntips(ws_dna.tree) == 6

        # AA warmstart
        aln_aa = simulate_alignment(tr_true, LG(), 150;
            rate_model = DiscreteGamma(0.8, 4; method = :median), clock = StrictClock(0.03), rng = rng)
        dts_aa = [td_map[t] for t in aln_aa.taxa]
        ws_aa = warmstart_timetree(aln_aa, dts_aa; max_rounds = 1, polish_iters = 5, rng = MersenneTwister(2))
        @test isfinite(ws_aa.dated_loglik) && ws_aa.rate > 0.0

        # Codon warmstart
        ep_c = fill(1.0 / 61.0, 61)
        aln_cod = simulate_alignment(tr_true, GY94(0.3, 4.0, ep_c), 80;
            rate_model = UniformRates(), clock = StrictClock(0.03), rng = rng)
        dts_cod = [td_map[t] for t in aln_cod.taxa]
        ws_cod = warmstart_timetree(aln_cod, dts_cod; max_rounds = 1, max_lbfgs_iters = 5, polish_iters = 5, rng = MersenneTwister(3))
        @test isfinite(ws_cod.dated_loglik) && ws_cod.rate > 0.0
    end

    @testset "H4: clock_signal_check & purely serial BirthDeathSkylinePrior" begin
        dates = collect(range(2000.0, 2020.0; length = 20))
        labels = ["T$i" for i in 1:20]
        true_rate = 2.0e-3
        D = zeros(20, 20)
        for i in 1:20, j in 1:20
            i == j && continue
            clade_sep = ((i <= 10) != (j <= 10)) ? 0.004 : 0.0
            D[i, j] = 0.01 + clade_sep + true_rate * ((dates[i] - 2000.0) + (dates[j] - 2000.0))
        end
        ut = neighbor_joining(D, labels)
        rep = clock_signal_check(ut, dates)
        @test rep isa ClockSignalReport
        @test rep.signal_quality == :strong
        @test abs(rep.slope - true_rate) / true_rate < 1e-4
        @test rep.r2 > 0.999999
        @test isempty(rep.outlier_indices)

        # Injected molecular-clock outlier detection (internal-edge rooting cannot mask tip outlier)
        ut_out = copy(ut)
        ut_out.branch_length[7] += 0.05
        rep_out = clock_signal_check(ut_out, dates)
        @test 7 in rep_out.outlier_indices
        @test "T7" in rep_out.outlier_taxa

        # Purely serial BirthDeathSkylinePrior (rho == 0.0, psi > 0) with latest tip at h == 0.0
        tr_ser = date_unrooted_tree(ut, dates)
        bdsky_ser = BirthDeathSkylinePrior([2.0, 1.5], [1.0, 1.0], [0.2, 0.2], [10.0]; rho = 0.0)
        lp_ser = tree_logpdf(bdsky_ser, tr_ser.node_heights, tr_ser)
        @test isfinite(lp_ser)
        # ForwardDiff gradient w.r.t. birth_rates must be finite
        g = ForwardDiff.gradient(br -> tree_logpdf(BirthDeathSkylinePrior(br, [1.0, 1.0], [0.2, 0.2], [10.0]; rho = 0.0), tr_ser.node_heights, tr_ser), [2.0, 1.5])
        @test all(isfinite, g)
    end

end
