using Test
using PhyloInference
using Distributions
using ForwardDiff
using LinearAlgebra
using Random
using Statistics

@testset "J1–J5 Experiments (Skygrid Gibbs, UCLN Joint H/R, ML Perturb Pool, Float32, Phylogeography)" begin

    @testset "J1: SkygridBlockOperator Conjugate Gamma Gibbs & O(M) Tridiagonal Cholesky" begin
        rng = MersenneTwister(101)
        tr = read_newick("(((A:0.8,B:0.9):1.1,(C:0.7,D:1.2):0.8):1.5,((E:0.6,F:1.0):1.0,(G:0.5,H:0.9):1.1):1.4);"; rooted = true)
        M = 6
        gt = [k * 3.0 / (M - 1) for k in 1:(M - 1)]

        # 1. Conjugate detection & safe rejection when tau has extra stochastic descendant
        dag = ModelDAG()
        add_constant!(dag, :gt, gt)
        add_stochastic!(dag, :tau, Symbol[], d -> Gamma(2.0, 1.5); init = 1.0)
        add_stochastic!(dag, :log_Ne, Symbol[], d -> product_distribution(fill(Normal(0.0, 3.0), M)); init = zeros(M))
        add_stochastic!(dag, :tree, [:log_Ne, :gt, :tau], d -> SkygridCoalescentPrior(d[:log_Ne], d[:gt]; precision = d[:tau]); init = deepcopy(tr))
        evaluate!(dag; force_full = true)

        op = SkygridBlockOperator(:tree, :log_Ne, :tau; weight = 12.0)
        ok, a0, b0 = PhyloInference._skygrid_can_gibbs_tau(op, dag)
        @test ok
        @test a0 ≈ 2.0
        @test b0 ≈ 1.0 / 1.5

        # Non-Gamma (LogNormal) prior must safely disable conjugate Gibbs
        dag_ln = ModelDAG()
        add_constant!(dag_ln, :gt, gt)
        add_stochastic!(dag_ln, :tau, Symbol[], d -> LogNormal(0.0, 1.0); init = 1.0)
        add_stochastic!(dag_ln, :log_Ne, Symbol[], d -> product_distribution(fill(Normal(0.0, 3.0), M)); init = zeros(M))
        add_stochastic!(dag_ln, :tree, [:log_Ne, :gt, :tau], d -> SkygridCoalescentPrior(d[:log_Ne], d[:gt]; precision = d[:tau]); init = deepcopy(tr))
        evaluate!(dag_ln; force_full = true)
        @test !first(PhyloInference._skygrid_can_gibbs_tau(op, dag_ln))

        # 2. Exact Gibbs conditional distribution check: draw 4,000 samples of tau | fixed log_Ne
        x_fixed = [0.2, -0.3, 0.5, 0.1, -0.4, 0.2]
        set_value!(dag, :log_Ne, x_fixed)
        evaluate!(dag; force_full = true)
        quad = sum((x_fixed[m+1] - x_fixed[m])^2 for m in 1:(M-1))
        a_post = 2.0 + 0.5 * (M - 1)
        b_post = 1.0 / 1.5 + 0.5 * quad
        draws = Float64[]
        for _ in 1:4000
            @test PhyloInference._skygrid_gibbs_tau!(op, dag, rng)
            push!(draws, dag[:tau])
        end
        @test abs(mean(draws) - a_post / b_post) < 0.15
        @test abs(std(draws) - sqrt(a_post) / b_post) < 0.15

        # 3. Full joint (tau, log_Ne) MCMC parity vs pure MH on M=6 fixed-tree Skygrid
        ops_blk = AbstractPhyloOperator[SkygridBlockOperator(:tree, :log_Ne, :tau; weight = 12.0)]
        post_blk = sample_mcmc(deepcopy(dag); n_iter = 6000, burnin = 1000, thin = 2, operators = ops_blk, rng = MersenneTwister(11))
        ops_mh = AbstractPhyloOperator[BactrianVectorSlideOperator(:log_Ne; weight = 12.0), BactrianScaleOperator(:tau; weight = 4.0)]
        post_mh = sample_mcmc(deepcopy(dag); n_iter = 12000, burnin = 2000, thin = 4, operators = ops_mh, rng = MersenneTwister(22))
        @test abs(mean(Float64.(post_blk.params[:tau])) - mean(Float64.(post_mh.params[:tau]))) < 0.35
        @test all(isfinite, post_blk.logjoint)
    end

    @testset "J2: CoordinatedSubtreeRateOperator & UCLNJointHeightRateHMCOperator Exactness" begin
        rng = MersenneTwister(202)
        tr = read_newick("(((A:1.21,B:0.93):1.52,(C:1.14,D:0.83):1.47):1.85,((E:0.72,F:1.31):1.23,(G:0.54,H:0.91):1.17):2.06);"; rooted = true)
        nt = ntips(tr); ntot = ntotal_nodes(tr); r_idx = root_node(tr)
        sim_rates = [0.05 * exp(0.25 * randn(rng)) for _ in 1:ntot]
        aln = simulate_alignment(tr, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), 300;
            rate_model = DiscreteGamma(0.8, 4), clock = UCLNClock(sim_rates, 0.05, 0.3), rng = rng)

        # J2a ForwardDiff Jacobian parity across all internal nodes
        max_jac_err = 0.0
        for u in (nt + 1):ntot
            sub_int = Int[u]
            idx = 1
            while idx <= length(sub_int)
                v = sub_int[idx]; idx += 1
                for ch in tr.children[v]
                    ch > nt && push!(sub_int, ch)
                end
            end
            w = 0.03; c = exp(w)
            valid = true
            if u != r_idx && c * tr.node_heights[u] >= tr.node_heights[tr.parent[u]]; valid = false; end
            for v in sub_int, ch in tr.children[v]
                if ch <= nt && c * tr.node_heights[v] <= tr.node_heights[ch]; valid = false; end
            end
            valid || continue
            r_chg = Int[]
            u != r_idx && push!(r_chg, u)
            for v in sub_int, ch in tr.children[v]; push!(r_chg, ch); end
            x0 = vcat([tr.node_heights[v] for v in sub_int], [sim_rates[k] for k in r_chg])
            h_map = Dict(v => i for (i, v) in enumerate(sub_int))
            function T_w(x)
                ns = length(sub_int); y = similar(x)
                for i in 1:ns; y[i] = c * x[i]; end
                for (j, k) in enumerate(r_chg)
                    rk = x[ns + j]
                    if k == u && u != r_idx
                        hp = tr.node_heights[tr.parent[u]]
                        y[ns + j] = rk * ((hp - x[h_map[u]]) / (hp - y[h_map[u]]))
                    elseif k > nt
                        y[ns + j] = rk / c
                    else
                        pv = tr.parent[k]
                        y[ns + j] = rk * ((x[h_map[pv]] - tr.node_heights[k]) / (y[h_map[pv]] - tr.node_heights[k]))
                    end
                end
                return y
            end
            fd_ld = log(abs(det(ForwardDiff.jacobian(T_w, x0))))
            an_ld = length(sub_int) * w
            if u != r_idx
                hp = tr.node_heights[tr.parent[u]]
                an_ld += log((hp - tr.node_heights[u]) / (hp - c * tr.node_heights[u]))
            end
            for v in sub_int, ch in tr.children[v]
                if ch > nt
                    an_ld -= w
                else
                    an_ld += log((tr.node_heights[v] - tr.node_heights[ch]) / (c * tr.node_heights[v] - tr.node_heights[ch]))
                end
            end
            max_jac_err = max(max_jac_err, abs(fd_ld - an_ld))
        end
        @test max_jac_err < 1e-12

        # Build UCLN DAG for J2a zero-pruning & J2b gradient/density exactness
        dag = ModelDAG()
        add_stochastic!(dag, :kappa, Symbol[], d -> LogNormal(0.5, 1.0); init = 2.5)
        add_stochastic!(dag, :freqs, Symbol[], d -> Dirichlet([2.0, 2.0, 2.0, 2.0]); init = [0.3, 0.2, 0.2, 0.3])
        add_stochastic!(dag, :alpha, Symbol[], d -> Exponential(1.0); init = 0.8)
        add_stochastic!(dag, :Ne, Symbol[], d -> LogNormal(1.0, 1.0); init = 2.0)
        add_stochastic!(dag, :ucld_mean, Symbol[], d -> LogNormal(-3.0, 1.0); init = 0.05)
        add_stochastic!(dag, :ucld_stdev, Symbol[], d -> Exponential(0.5); init = 0.35)
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(tr))
        add_stochastic!(dag, :branch_rates, [:ucld_mean, :ucld_stdev],
            d -> BranchRatePrior(LogNormal(log(d[:ucld_mean]) - 0.5*d[:ucld_stdev]^2, d[:ucld_stdev]), ntot, r_idx);
            init = copy(sim_rates))
        add_deterministic!(dag, :sub_model, [:kappa, :freqs], d -> HKY85(d[:kappa], d[:freqs]))
        add_deterministic!(dag, :rate_model, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_deterministic!(dag, :clock, [:branch_rates, :ucld_mean, :ucld_stdev], d -> UCLNClock(d[:branch_rates], d[:ucld_mean], d[:ucld_stdev]))
        add_stochastic!(dag, :aln, [:tree, :sub_model, :rate_model, :clock],
            d -> PhyloCTMC(d[:tree], d[:sub_model]; rate_model = d[:rate_model], clock = d[:clock], backend = NativeBackend()); init = aln)
        clamp!(dag, :aln, aln)
        evaluate!(dag; force_full = true)

        # J2a zero-pruning likelihood invariance check after accepted moves
        op_sub = CoordinatedSubtreeRateOperator(:tree, :branch_rates; delta = 0.15, weight = 8.0)
        ll_before = loglikelihood(dag)
        for _ in 1:30
            step_operator!(op_sub, dag, rng)
        end
        ll_cached = loglikelihood(dag)
        evaluate!(dag; force_full = true)
        @test abs(ll_cached - loglikelihood(dag)) < 1e-11
        @test abs(ll_before - loglikelihood(dag)) < 1e-11

        # J2b finite-difference gradient & exact density parity
        tr0 = dag[:tree]::TimeTree
        bj = PhyloInference.TimeTreeHeightBijector(tr0)
        ni = bj.ninternal
        active = [k for k in 1:ntot if k != r_idx]
        m_act = length(active); dim = ni + 2 + m_act
        q = zeros(dim)
        PhyloInference.encode_heights!(q, 1, bj, tr0)
        m0 = dag[:ucld_mean]; s0 = dag[:ucld_stdev]; mu0 = log(m0) - 0.5*s0^2
        r_cur = copy(dag[:branch_rates])
        q[ni + 1] = log(m0); q[ni + 2] = log(s0)
        for i in 1:m_act; q[ni + 2 + i] = (log(r_cur[active[i]]) - mu0) / s0; end
        g = zeros(dim)
        ctmc = [dag.nodes[:aln]]
        tp = dag.nodes[:tree].last_dist; md = dag.nodes[:ucld_mean].last_dist; sd = dag.nodes[:ucld_stdev].last_dist
        lp_eval(qv) = PhyloInference._ucln_joint_hr_lp_and_grad!(similar(g), qv, bj, active, r_idx, deepcopy(tr0), tp, r_cur, copy(r_cur), zeros(ntot), zeros(ntot), md, sd, ctmc)
        lp0 = PhyloInference._ucln_joint_hr_lp_and_grad!(g, q, bj, active, r_idx, deepcopy(tr0), tp, r_cur, copy(r_cur), zeros(ntot), zeros(ntot), md, sd, ctmc)
        h_fd = 1e-6
        max_rel = 0.0
        for i in 1:dim
            qp = copy(q); qp[i] += h_fd; qm = copy(q); qm[i] -= h_fd
            g_fd = (lp_eval(qp) - lp_eval(qm)) / (2 * h_fd)
            max_rel = max(max_rel, abs(g[i] - g_fd) / max(1.0, abs(g_fd)))
        end
        @test max_rel < 1e-4

        # default_operators wiring check
        ops_def = default_operators(dag; continuous_sampler = :MH, include_topology = false)
        @test any(o -> o isa CoordinatedSubtreeRateOperator, ops_def)
        @test !any(o -> o isa UCLNJointHeightRateHMCOperator, ops_def)
        ops_jhmc = default_operators(dag; continuous_sampler = :MH, include_topology = false, ucln_joint_hmc = true)
        @test any(o -> o isa UCLNJointHeightRateHMCOperator, ops_jhmc)

        # Smoke test stepping UCLNJointHeightRateHMCOperator
        op_jhmc = UCLNJointHeightRateHMCOperator(:tree, :branch_rates, :ucld_mean, :ucld_stdev; n_leapfrog = 3, step_size = 0.08)
        for _ in 1:5
            step_operator!(op_jhmc, dag, rng)
        end
        @test isfinite(logjoint(dag))
    end

    @testset "J3: fit_ml Safe min_alpha Floor & Opt-In Perturbation Pool Monotonicity" begin
        rng = MersenneTwister(303)
        tr_true = read_newick("((((A:0.08,B:0.07):0.06,(C:0.09,D:0.06):0.05):0.07,(E:0.10,F:0.08):0.06):0.05,(G:0.09,H:0.07):0.08);"; rooted = false)
        aln = simulate_alignment(tr_true, HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), 250; rate_model = DiscreteGamma(0.015, 4), rng = rng)
        tr0 = neighbor_joining(pairwise_distances(aln), aln.taxa)
        dag = ModelDAG()
        add_stochastic!(dag, :kappa, Symbol[], d -> LogNormal(0.5, 1.0); init = 2.0)
        add_stochastic!(dag, :alpha, Symbol[], d -> Exponential(1.0); init = 0.5)
        add_stochastic!(dag, :tree, Symbol[], d -> UniformTreePrior(); init = tr0)
        add_deterministic!(dag, :sub_model, [:kappa], d -> HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]))
        add_deterministic!(dag, :rate_model, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_stochastic!(dag, :aln, [:tree, :sub_model, :rate_model], d -> PhyloCTMC(d[:tree], d[:sub_model]; rate_model = d[:rate_model]); init = aln)
        clamp!(dag, :aln, aln)

        r_base = fit_ml(dag; max_rounds = 4, max_lbfgs_iters = 30, perturbation_rounds = 0, min_alpha = 0.02)
        r_pert = fit_ml(dag; max_rounds = 4, max_lbfgs_iters = 30, perturbation_rounds = 4, perturbation_frac = 0.35, candidate_pool = 3, min_alpha = 0.02, rng = MersenneTwister(9))
        @test r_base.params[:alpha] >= 0.019
        @test r_pert.params[:alpha] >= 0.019
        @test r_pert.loglikelihood >= r_base.loglikelihood - 1e-2
    end

    @testset "J4: Float32Backend Exactness, Scaling Protection & Rollback" begin
        rng = MersenneTwister(404)
        # DNA + deep-tree scaling protection + dirty/rollback
        tr = read_newick("(((A:0.6,B:0.5):0.7,(C:0.5,D:0.6):0.6):0.8,((E:0.5,F:0.6):0.7,(G:0.6,H:0.5):0.6):0.8);"; rooted = true)
        sub_dna = HKY85(2.5, [0.28, 0.22, 0.22, 0.28])
        rm_g4 = DiscreteGamma(0.5, 4)
        aln_dna = simulate_alignment(tr, sub_dna, 400; rate_model = rm_g4, rng = rng)

        c64 = make_likelihood_cache(NativeBackend(), aln_dna, tr, sub_dna, rm_g4)
        c32 = make_likelihood_cache(Float32Backend(), aln_dna, tr, sub_dna, rm_g4)
        ll64 = tree_loglikelihood!(c64, tr, sub_dna, rm_g4; force_full = true)
        ll32 = tree_loglikelihood!(c32, tr, sub_dna, rm_g4; force_full = true)
        @test isfinite(ll32)
        @test abs(ll32 - ll64) / abs(ll64) < 1e-5

        # Incremental dirty update & O(1) rollback
        checkpoint_cache!(c32)
        h_sv = copy(tr.node_heights)
        tr.node_heights[10] += 0.1
        sync_branch_lengths!(tr); mark_dirty_to_root!(tr, 10)
        ll_inc = tree_loglikelihood!(c32, tr, sub_dna, rm_g4; force_full = false)
        ll_full = tree_loglikelihood!(c32, tr, sub_dna, rm_g4; force_full = true)
        @test abs(ll_inc - ll_full) < 1e-5
        rollback_cache!(c32)
        copyto!(tr.node_heights, h_sv); sync_branch_lengths!(tr); clear_dirty!(tr)
        @test c32.last_loglik == ll32

        # AA (20-state) & Codon (61-state) parity
        aln_aa = simulate_alignment(tr, LG(), 120; rate_model = rm_g4, rng = rng)
        ll64_aa = tree_loglikelihood!(make_likelihood_cache(NativeBackend(), aln_aa, tr, LG(), rm_g4), tr, LG(), rm_g4; force_full = true)
        ll32_aa = tree_loglikelihood!(make_likelihood_cache(Float32Backend(), aln_aa, tr, LG(), rm_g4), tr, LG(), rm_g4; force_full = true)
        @test abs(ll32_aa - ll64_aa) / abs(ll64_aa) < 1e-5

        gy = GY94(0.3, 3.0, fill(1.0 / 61.0, 61))
        aln_cod = simulate_alignment(tr, gy, 80; rate_model = UniformRates(), rng = rng)
        ll64_cod = tree_loglikelihood!(make_likelihood_cache(NativeBackend(), aln_cod, tr, gy, UniformRates()), tr, gy, UniformRates(); force_full = true)
        ll32_cod = tree_loglikelihood!(make_likelihood_cache(Float32Backend(), aln_cod, tr, gy, UniformRates()), tr, gy, UniformRates(); force_full = true)
        @test abs(ll32_cod - ll64_cod) / abs(ll64_cod) < 1e-5

        # Gradient delegation fallback works cleanly
        gs64 = zeros(ntotal_nodes(tr)); gs32 = zeros(ntotal_nodes(tr))
        gll64 = loglikelihood_and_branch_gradient!(gs64, c64, tr, sub_dna, rm_g4)
        gll32 = loglikelihood_and_branch_gradient!(gs32, c32, tr, sub_dna, rm_g4)
        @test abs(gll32 - gll64) < 1e-10
        @test maximum(abs.(gs32 .- gs64)) < 1e-10
    end

    @testset "J5: DiscreteTraitAlphabet, DiscreteTraitModel (Sym/Asym) & Ancestral Reconstruction" begin
        rng = MersenneTwister(505)
        tr = read_newick("(((T1:0.5,T2:0.5):0.5,(T3:0.4,T4:0.4):0.6):0.8,((T5:0.6,T6:0.6):0.5,(T7:0.3,T8:0.3):0.8):0.7);"; rooted = true)
        taxa = ["T$i" for i in 1:8]
        traits = ["Avian", "Avian", "Cattle", "Cattle", "Avian", "OtherMammal", "Cattle", "?"]
        alpha3 = DiscreteTraitAlphabet(["Avian", "Cattle", "OtherMammal"])
        @test nstates(alpha3) == 3
        @test symbols(alpha3) == ["Avian", "Cattle", "OtherMammal"]
        @test state_index(alpha3, "Cattle") == 2
        @test state_index(alpha3, "?") == 0

        aln = discrete_trait_alignment(taxa, traits, alpha3)
        @test ntaxa(aln) == 8 && nsites(aln) == 1 && npatterns(aln) == 1
        @test aln.patterns.tip_partials[8][:, 1] == [1.0, 1.0, 1.0] # missing tip

        # Binary (K=2) reversible model regression test (verifying ns == 4 bugfix!)
        alpha2 = DiscreteTraitAlphabet(["A", "B"])
        m2 = DiscreteTraitModel([1.5], [0.4, 0.6]; alphabet = alpha2, symmetric = true)
        P2 = transition_matrix(m2, 0.5)
        @test size(P2) == (2, 2) && all(i -> isapprox(sum(P2[i, :]), 1.0; atol = 1e-12), 1:2)

        # Symmetric 3-state (exact BEAST X 10.6.0 reference: -7.3124961963)
        m_sym = DiscreteTraitModel([1.8, 0.6, 2.3], [0.5, 0.3, 0.2]; alphabet = alpha3, symmetric = true, normalize = true)
        @test isapprox(-sum(frequencies(m_sym) .* diag(rate_matrix(m_sym))), 1.0; atol = 1e-12)
        ll_sym = tree_loglikelihood(aln, tr, m_sym, UniformRates(), StrictClock(0.75))
        @test abs(ll_sym - (-7.3124961963)) < 1e-8

        # Asymmetric 3-state (exact BEAST X 10.6.0 reference: -8.4965791080)
        m_asym = DiscreteTraitModel([2.1, 0.7, 0.4, 1.5, 0.3, 0.9], fill(1/3, 3); alphabet = alpha3, symmetric = false, normalize = true)
        @test isapprox(-sum(frequencies(m_asym) .* diag(rate_matrix(m_asym))), 1.0; atol = 1e-12)
        ll_asym = tree_loglikelihood(aln, tr, m_asym, UniformRates(), StrictClock(0.75))
        @test abs(ll_asym - (-8.4965791080)) < 1e-8

        # Transition derivative finite-difference check for asymmetric model
        P_a = Matrix{Float64}(undef, 3, 3); dP_a = Matrix{Float64}(undef, 3, 3)
        transition_and_derivative!(P_a, dP_a, m_asym, 0.4)
        dP_fd = (transition_matrix(m_asym, 0.4 + 1e-6) .- transition_matrix(m_asym, 0.4 - 1e-6)) ./ 2e-6
        @test maximum(abs.(dP_a .- dP_fd)) < 1e-6

        # Ancestral marginal probabilities & Monte Carlo joint sampling parity
        post_mat = ancestral_state_probabilities(tr, aln, m_sym, StrictClock(0.75))
        @test size(post_mat) == (3, ntotal_nodes(tr))
        @test all(u -> isapprox(sum(post_mat[:, u]), 1.0; atol = 1e-12), 1:ntotal_nodes(tr))
        @test post_mat[1, 1] == 1.0 && post_mat[2, 3] == 1.0
        @test all(s -> post_mat[s, 8] > 0.0, 1:3)
        counts = zeros(3, ntotal_nodes(tr))
        for _ in 1:6000
            st = sample_ancestral_states(tr, aln, m_sym, StrictClock(0.75); rng = rng)
            for u in 1:ntotal_nodes(tr); counts[st[u], u] += 1.0; end
        end
        @test maximum(abs.(counts ./ 6000 .- post_mat)) < 0.03

        # Joint linked-tree DNA + DiscreteTrait MCMC smoke test
        aln_dna = simulate_alignment(tr, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), 100; clock = StrictClock(0.1), rng = rng)
        dag_j = ModelDAG()
        add_stochastic!(dag_j, :Ne, Symbol[], d -> LogNormal(0.0, 1.0); init = 1.0)
        add_stochastic!(dag_j, :rate, Symbol[], d -> Exponential(0.5); init = 0.1)
        add_stochastic!(dag_j, :trait_rate, Symbol[], d -> Exponential(1.0); init = 0.5)
        add_stochastic!(dag_j, :trait_rel, Symbol[], d -> product_distribution(fill(Gamma(1.0, 1.0), 3)); init = [1.0, 1.0, 1.0])
        add_stochastic!(dag_j, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(tr))
        add_deterministic!(dag_j, :clk, [:rate], d -> StrictClock(d[:rate]))
        add_deterministic!(dag_j, :tm, [:trait_rel], d -> DiscreteTraitModel(d[:trait_rel]; alphabet = alpha3, symmetric = true))
        add_deterministic!(dag_j, :tclk, [:trait_rate], d -> StrictClock(d[:trait_rate]))
        add_stochastic!(dag_j, :seq, [:tree, :clk], d -> PhyloCTMC(d[:tree], HKY85(2.5, [0.3,0.2,0.2,0.3]); clock = d[:clk]); init = aln_dna)
        add_stochastic!(dag_j, :trait, [:tree, :tm, :tclk], d -> PhyloCTMC(d[:tree], d[:tm]; clock = d[:tclk]); init = aln)
        clamp!(dag_j, :seq, aln_dna); clamp!(dag_j, :trait, aln)
        evaluate!(dag_j; force_full = true)
        post_j = sample_mcmc(dag_j; n_iter = 200, burnin = 50, thin = 10, continuous_sampler = :MH, include_topology = true, rng = rng)
        @test all(isfinite, post_j.logjoint) && nsamples(post_j) > 0
    end

end
