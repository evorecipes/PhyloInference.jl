using Test
using Random
using Statistics
using LinearAlgebra
using Distributions
using ForwardDiff
using MCMCDiagnosticTools
using PhyloInference

@testset "K1–K5 Experiments" begin

    @testset "K1: BSSVS + Analytical Van Loan Markov Jumps & Rewards" begin
        rng = MersenneTwister(2026)
        tr = read_newick("(((T1:1.0,T2:1.2):0.8,(T3:0.7,T4:0.9):1.1):0.9,(T5:0.6,T6:1.3):1.0);"; rooted = true)
        alpha = DiscreteTraitAlphabet(["A", "B", "C"])
        aln = discrete_trait_alignment(["T1", "T2", "T3", "T4", "T5", "T6"], ["A", "A", "B", "C", "B", "C"], alpha)
        clk = StrictClock(0.35)

        # 1. Exact Van Loan sum-rule on symmetric & asymmetric reducible sink BSSVS models
        for (sym, rates, inds) in [
            (true,  [1.2, 0.5, 0.8], ones(3)),
            (false, [1.5, 0.0, 0.9, 0.6, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]), # C is absorbing sink!
        ]
            tm = DiscreteTraitModel(rates, fill(1/3, 3); alphabet = alpha, symmetric = sym, indicators = inds)
            res = expected_markov_jumps_and_rewards(tr, aln, tm, clk)
            @test size(res.jumps) == (3, 3)
            @test length(res.rewards_time) == 3
            @test abs(sum(res.rewards_time) - tree_length(tr)) < 1e-12
            @test all(res.jumps .>= -1e-12)
            @test all(res.rewards_time .>= -1e-12)
            for i in 1:3
                @test res.jumps[i, i] == 0.0
            end
            if !sym
                # Disabled transitions must have zero expected jumps
                @test res.jumps[1, 3] == 0.0
                @test res.jumps[3, 1] == 0.0
                @test res.jumps[3, 2] == 0.0
            end
        end

        # 2. Exact 63-state BSSVS enumeration vs BitFlipOperator MCMC
        prior = BSSVSIndicatorPrior(6; poisson_mean = log(2.0), offset = 2, min_active = 1)
        @test logpdf(prior, zeros(6)) == -Inf
        @test isfinite(logpdf(prior, ones(6)))
        fixed_rates = [1.5, 0.4, 1.2, 0.8, 0.3, 1.0]
        logws = Float64[]
        masks = Vector{Vector{Float64}}()
        for mask in 1:63
            ind = Float64[(mask >> (j - 1)) & 1 for j in 1:6]
            tm = DiscreteTraitModel(fixed_rates, fill(1/3, 3); alphabet = alpha, symmetric = false, indicators = ind)
            ll = tree_loglikelihood(aln, tr, tm, UniformRates(), clk)
            lp = logpdf(prior, ind)
            push!(logws, ll + lp)
            push!(masks, ind)
        end
        mw = maximum(logws)
        ws = exp.(logws .- mw); ws ./= sum(ws)
        pip_exact = [sum(ws[k] * masks[k][j] for k in eachindex(ws)) for j in 1:6]

        dag = ModelDAG()
        add_constant!(dag, :tree, tr)
        add_constant!(dag, :rates, fixed_rates)
        add_stochastic!(dag, :indicators, Symbol[], d -> prior; init = ones(6))
        add_deterministic!(dag, :tm, [:rates, :indicators],
            d -> DiscreteTraitModel(d[:rates], fill(1/3, 3); alphabet = alpha, symmetric = false, indicators = d[:indicators]))
        add_stochastic!(dag, :trait, [:tree, :tm], d -> PhyloCTMC(d[:tree], d[:tm]; clock = clk); init = aln)
        clamp!(dag, :trait, aln); evaluate!(dag; force_full = true)
        ops = default_operators(dag; continuous_sampler = :MH, include_topology = false)
        @test any(o -> o isa BitFlipOperator, ops)
        post = sample_mcmc(dag; n_iter = 16_000, burnin = 2_000, thin = 2, operators = ops, rng = rng)
        bf = bssvs_bayes_factors(post.params[:indicators], prior)
        @test maximum(abs.(bf.pip .- pip_exact)) < 0.03
        @test length(bf.bf) == 6 && all(x -> x >= 0.0, bf.bf)
    end

    @testset "K2: Generalized <=64-State AA & Codon Fitch-Guided Unrooted SPR" begin
        rng = MersenneTwister(2027)
        tr_true = read_newick("((((A:0.09,B:0.08):0.07,(C:0.10,D:0.06):0.05):0.08,(E:0.11,F:0.07):0.06):0.05,(G:0.09,H:0.08):0.07);"; rooted = false)

        # 20-state Amino Acid (LG + G4)
        sm_aa = LG()
        rm_aa = DiscreteGamma(0.8, 4)
        aln_aa = simulate_alignment(tr_true, sm_aa, 120; rate_model = rm_aa, rng = rng)
        tr_init_aa = neighbor_joining(pairwise_distances(aln_aa), aln_aa.taxa)
        ll0_aa = tree_loglikelihood(aln_aa, tr_init_aa, sm_aa, rm_aa)
        dag_aa = ModelDAG()
        add_stochastic!(dag_aa, :alpha, Symbol[], d -> Exponential(1.0); init = 0.8)
        add_stochastic!(dag_aa, :tree, Symbol[], d -> UniformTreePrior(); init = deepcopy(tr_init_aa))
        add_deterministic!(dag_aa, :rm, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_stochastic!(dag_aa, :aln, [:tree, :rm], d -> PhyloCTMC(d[:tree], sm_aa; rate_model = d[:rm]); init = aln_aa)
        clamp!(dag_aa, :aln, aln_aa)
        res_aa = fit_ml(dag_aa; max_rounds = 3, max_lbfgs_iters = 25, use_spr = true)
        @test res_aa.loglikelihood >= ll0_aa - 1e-4
        @test abs(res_aa.loglikelihood - tree_loglikelihood(aln_aa, res_aa.trees[:tree], sm_aa, DiscreteGamma(res_aa.params[:alpha], 4))) < 1e-6

        # 61-state Codon (GY94)
        sm_cod = GY94(0.35, 2.5, fill(1.0 / 61.0, 61))
        aln_cod = simulate_alignment(tr_true, sm_cod, 80; rate_model = UniformRates(), rng = rng)
        tr_init_cod = neighbor_joining(pairwise_distances(aln_cod), aln_cod.taxa)
        ll0_cod = tree_loglikelihood(aln_cod, tr_init_cod, sm_cod, UniformRates())
        dag_cod = ModelDAG()
        add_stochastic!(dag_cod, :omega, Symbol[], d -> LogNormal(-1.0, 1.0); init = 0.35)
        add_stochastic!(dag_cod, :kappa, Symbol[], d -> LogNormal(0.5, 1.0); init = 2.5)
        add_stochastic!(dag_cod, :tree, Symbol[], d -> UniformTreePrior(); init = deepcopy(tr_init_cod))
        add_deterministic!(dag_cod, :sm, [:omega, :kappa], d -> GY94(d[:omega], d[:kappa], fill(1.0 / 61.0, 61)))
        add_stochastic!(dag_cod, :aln, [:tree, :sm], d -> PhyloCTMC(d[:tree], d[:sm]; rate_model = UniformRates()); init = aln_cod)
        clamp!(dag_cod, :aln, aln_cod)
        res_cod = fit_ml(dag_cod; max_rounds = 3, max_lbfgs_iters = 25, use_spr = true)
        @test res_cod.loglikelihood >= ll0_cod - 1e-4
        @test abs(res_cod.loglikelihood - tree_loglikelihood(aln_cod, res_cod.trees[:tree], GY94(res_cod.params[:omega], res_cod.params[:kappa], fill(1.0 / 61.0, 61)), UniformRates())) < 1e-6
    end

    @testset "K3: Float32Backend Per-Node Scaling & Zero DNA4 msg_bufs" begin
        rng = MersenneTwister(2028)
        tr = read_newick("(((A:0.6,B:0.5):0.7,(C:0.5,D:0.6):0.6):0.8,((E:0.5,F:0.6):0.7,(G:0.6,H:0.5):0.6):0.8);"; rooted = true)
        for (lbl, sm, rm, ns_exp) in [
            ("DNA4", HKY85(3.0, [0.3, 0.2, 0.2, 0.3]), DiscreteGamma(0.7, 4), 4),
            ("AA20", LG(), DiscreteGamma(0.8, 4), 20),
            ("Codon61", GY94(0.4, 2.0, fill(1.0 / 61.0, 61)), UniformRates(), 61),
        ]
            aln = simulate_alignment(tr, sm, 120; rate_model = rm, rng = rng)
            c64 = make_likelihood_cache(NativeBackend(), aln, tr, sm, rm)
            c32 = make_likelihood_cache(Float32Backend(), aln, tr, sm, rm)
            if ns_exp == 4
                @test all(isempty, c32.msg_bufs)
            end
            ll64 = tree_loglikelihood!(c64, tr, sm, rm; force_full = true)
            ll32 = tree_loglikelihood!(c32, tr, sm, rm; force_full = true)
            @test isfinite(ll32)
            @test abs(ll32 - ll64) / max(1.0, abs(ll64)) < 1e-5

            # Incremental dirty + O(1) rollback exact parity (including per-node node_scaled buffers)
            checkpoint_cache!(c32)
            h_sv = copy(tr.node_heights)
            tr.node_heights[10] += 0.1
            sync_branch_lengths!(tr); mark_dirty_to_root!(tr, 10)
            ll_inc = tree_loglikelihood!(c32, tr, sm, rm; force_full = false)
            ll_full = tree_loglikelihood!(c32, tr, sm, rm; force_full = true)
            @test abs(ll_inc - ll_full) < 1e-5
            rollback_cache!(c32)
            copyto!(tr.node_heights, h_sv); sync_branch_lengths!(tr); clear_dirty!(tr)
            @test c32.last_loglik == ll32
        end
    end

    @testset "K4: HeightCutoffUpDownOperator & Heterochronous Auto-Wiring" begin
        # 1. Exact ForwardDiff Jacobian parity (including opt-in log_up_names)
        h_cut = 2.0
        x0 = [2.5, 3.2, 4.5, 0.01, 5.0, 0.2, -0.1, 0.4, 0.1]
        u = 0.17
        function T_k4(x)
            y = similar(x)
            c = exp(u); ic = exp(-u)
            for i in 1:3; y[i] = h_cut + c * (x[i] - h_cut); end
            y[4] = x[4] * ic
            y[5] = x[5] * c
            for i in 6:9; y[i] = x[i] + u; end
            return y
        end
        fd_ld = log(abs(det(ForwardDiff.jacobian(T_k4, x0))))
        an_ld = (3 + 1 - 1) * u
        @test abs(fd_ld - an_ld) < 1e-12

        # 2. Auto-wiring: present on heterochronous trees, absent on isochronous, no Skygrid log_Ne shift
        rng = MersenneTwister(2029)
        tr_het = read_newick("(((T1:1.2,T2:0.9):1.5,(T3:0.5,T4:0.4):2.2):1.8,(T5:1.1,T6:0.7):3.4);"; rooted = true)
        tr_iso = read_newick("(((T1:1.0,T2:1.0):1.0,(T3:1.0,T4:1.0):1.0):1.0,(T5:1.5,T6:1.5):1.5);"; rooted = true)
        aln_het = simulate_alignment(tr_het, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), 200; clock = StrictClock(0.05), rng = rng)
        aln_iso = simulate_alignment(tr_iso, HKY85(2.5, [0.3, 0.2, 0.2, 0.3]), 200; clock = StrictClock(0.05), rng = rng)

        function build_sg_dag(tr, aln)
            dag = ModelDAG()
            add_constant!(dag, :gt, [1.5, 3.0, 4.5])
            add_stochastic!(dag, :kappa, Symbol[], d -> LogNormal(0.5, 1.0); init = 2.0)
            add_stochastic!(dag, :clock_rate, Symbol[], d -> LogNormal(-3.0, 1.0); init = 0.05)
            add_stochastic!(dag, :tau, Symbol[], d -> Gamma(1.0, 1.0); init = 1.0)
            add_stochastic!(dag, :log_Ne, Symbol[], d -> product_distribution(fill(Normal(0.0, 3.0), 4)); init = zeros(4))
            add_stochastic!(dag, :tree, [:log_Ne, :gt, :tau], d -> SkygridCoalescentPrior(d[:log_Ne], d[:gt]; precision = d[:tau]); init = deepcopy(tr))
            add_deterministic!(dag, :sm, [:kappa], d -> HKY85(d[:kappa], [0.3, 0.2, 0.2, 0.3]))
            add_deterministic!(dag, :clk, [:clock_rate], d -> StrictClock(d[:clock_rate]))
            add_stochastic!(dag, :aln, [:tree, :sm, :clk], d -> PhyloCTMC(d[:tree], d[:sm]; clock = d[:clk]); init = aln)
            clamp!(dag, :aln, aln); evaluate!(dag; force_full = true)
            return dag
        end

        ops_het = default_operators(build_sg_dag(tr_het, aln_het); continuous_sampler = :MH, include_topology = false)
        ops_iso = default_operators(build_sg_dag(tr_iso, aln_iso); continuous_sampler = :MH, include_topology = false)
        cut_ops = filter(o -> o isa HeightCutoffUpDownOperator, ops_het)
        @test length(cut_ops) == 1
        @test cut_ops[1].log_up_names == [:log_Ne]
        @test cut_ops[1].log_up_indices[:log_Ne] == [2, 3, 4] # epochs >= h_cut (L3b)
        @test !any(o -> o isa HeightCutoffUpDownOperator, ops_iso)

        # 3. 6-taxon heterochronous Skygrid posterior parity (with vs without HeightCutoffUpDownOperator)
        d0 = build_sg_dag(tr_het, aln_het)
        ops0 = filter(o -> !(o isa HeightCutoffUpDownOperator), default_operators(d0; continuous_sampler = :MH, include_topology = false))
        p0 = sample_mcmc(d0; n_iter = 25_000, burnin = 5_000, thin = 5, operators = ops0, rng = MersenneTwister(11))
        d1 = build_sg_dag(tr_het, aln_het)
        ops1 = default_operators(d1; continuous_sampler = :MH, include_topology = false)
        p1 = sample_mcmc(d1; n_iter = 25_000, burnin = 5_000, thin = 5, operators = ops1, rng = MersenneTwister(22))
        rh0 = [root_height(t) for t in p0.trees[:tree]]; rh1 = [root_height(t) for t in p1.trees[:tree]]
        z_rh = abs(mean(rh1) - mean(rh0)) / sqrt(var(rh1) / max(ess(rh1), 1.0) + var(rh0) / max(ess(rh0), 1.0))
        @test z_rh < 3.0
    end

    @testset "K5: Specialized 2-Deme Structured Coalescent Kernels" begin
        tr = read_newick("(((T1:1.2,T2:0.9):1.5,(T3:0.5,T4:0.4):2.2):1.8,((T5:1.1,T6:0.7):1.4,(T7:0.8,T8:0.3):1.9):1.2);"; rooted = true)
        tip_st = [1, 1, 2, 2, 1, 2, 2, 1]

        # 1. Constant 2-Deme Island (:PL2 exact analytical & :MASCOT scalar RK4)
        for (Ne0, M0, ts_case) in [
            ([3.5, 1.8], [0.0 0.7; 0.25 0.0], tip_st),
            ([2.0, 5.0], [0.0 3.2; 1.8 0.0], tip_st),
            ([3.5, 1.8], [0.0 1e-14; 1e-14 0.0], fill(1, 8)),
        ]
            Sc = zeros(8, 2); for i in 1:8; Sc[i, ts_case[i]] = 1.0; end
            p_isl = IslandStructuredCoalescentPrior(Ne0, M0; tip_states = ts_case, likelihood = :PL2)
            traj = demographic_trajectory(p_isl, tr)

            ll_fast = tree_logpdf(p_isl, tr)
            ll_ref = structured_coalescent_logpdf(tr.node_heights, tr, Sc, traj; likelihood = :PL2, min_substeps = 64, enforce_pop_bound = false, use_2deme_fast = false)
            @test abs(ll_fast - ll_ref) < 1e-9

            # Parameter ForwardDiff AD parity
            x0 = [Ne0[1], Ne0[2], M0[1, 2], M0[2, 1]]
            gf = ForwardDiff.gradient(x -> tree_logpdf(IslandStructuredCoalescentPrior(x[1:2], [zero(x[1]) x[3]; x[4] zero(x[1])]; tip_states = ts_case, likelihood = :PL2), tr), x0)
            gr = ForwardDiff.gradient(x -> begin
                pp = IslandStructuredCoalescentPrior(x[1:2], [zero(x[1]) x[3]; x[4] zero(x[1])]; tip_states = ts_case, likelihood = :PL2)
                structured_coalescent_logpdf(tr.node_heights, tr, Sc, demographic_trajectory(pp, tr); likelihood = :PL2, min_substeps = 64, enforce_pop_bound = false, use_2deme_fast = false)
            end, x0)
            @test maximum(abs.(gf .- gr)) < 1e-8

            # Height ForwardDiff AD parity
            nt = ntips(tr)
            hi0 = tr.node_heights[(nt+1):end]
            ghf = ForwardDiff.gradient(hi -> tree_logpdf(p_isl, vcat(tr.node_heights[1:nt], hi), tr), hi0)
            ghr = ForwardDiff.gradient(hi -> structured_coalescent_logpdf(vcat(tr.node_heights[1:nt], hi), tr, Sc, traj; likelihood = :PL2, min_substeps = 64, enforce_pop_bound = false, use_2deme_fast = false), hi0)
            @test maximum(abs.(ghf .- ghr)) < 1e-8

            # :MASCOT scalar RK4 exact machine-precision parity
            ll_mf = structured_coalescent_logpdf(tr.node_heights, tr, Sc, traj; likelihood = :MASCOT, min_substeps = 4, enforce_pop_bound = false, use_2deme_fast = true)
            ll_mr = structured_coalescent_logpdf(tr.node_heights, tr, Sc, traj; likelihood = :MASCOT, min_substeps = 4, enforce_pop_bound = false, use_2deme_fast = false)
            @test abs(ll_mf - ll_mr) < 1e-12
        end

        # 2. Time-varying TwoDemeSIR (:PL2 & :MASCOT primal + ForwardDiff AD parity)
        S = zeros(8, 2); for i in 1:8; S[i, tip_st[i]] = 1.0; end
        x0 = [0.45, 0.35, 0.08, 0.04, 0.15, 0.18, 0.05, 0.03]
        for lik in (:PL2, :MASCOT)
            p_sir = TwoDemeSIRStructuredCoalescentPrior(x0[1], x0[2], x0[5], x0[6];
                beta12 = x0[3], beta21 = x0[4], m12 = x0[7], m21 = x0[8],
                N1 = 500.0, N2 = 400.0, I1_0 = 2.0, I2_0 = 2.0, t0 = 0.0, t1 = 15.0,
                tip_states = tip_st, nsteps = 60, likelihood = lik)
            traj = demographic_trajectory(p_sir, tr)
            ll_f = structured_coalescent_logpdf(tr.node_heights, tr, S, traj; likelihood = lik, enforce_pop_bound = true, use_2deme_fast = true)
            ll_r = structured_coalescent_logpdf(tr.node_heights, tr, S, traj; likelihood = lik, enforce_pop_bound = true, use_2deme_fast = false)
            @test abs(ll_f - ll_r) < 1e-12

            gf = ForwardDiff.gradient(x -> begin
                pp = TwoDemeSIRStructuredCoalescentPrior(x[1], x[2], x[5], x[6];
                    beta12 = x[3], beta21 = x[4], m12 = x[7], m21 = x[8],
                    N1 = 500.0, N2 = 400.0, I1_0 = 2.0, I2_0 = 2.0, t0 = 0.0, t1 = 15.0,
                    tip_states = tip_st, nsteps = 60, likelihood = lik)
                structured_coalescent_logpdf(tr.node_heights, tr, S, demographic_trajectory(pp, tr); likelihood = lik, enforce_pop_bound = true, use_2deme_fast = true)
            end, x0)
            gr = ForwardDiff.gradient(x -> begin
                pp = TwoDemeSIRStructuredCoalescentPrior(x[1], x[2], x[5], x[6];
                    beta12 = x[3], beta21 = x[4], m12 = x[7], m21 = x[8],
                    N1 = 500.0, N2 = 400.0, I1_0 = 2.0, I2_0 = 2.0, t0 = 0.0, t1 = 15.0,
                    tip_states = tip_st, nsteps = 60, likelihood = lik)
                structured_coalescent_logpdf(tr.node_heights, tr, S, demographic_trajectory(pp, tr); likelihood = lik, enforce_pop_bound = true, use_2deme_fast = false)
            end, x0)
            @test maximum(abs.(gf .- gr)) < 1e-12
        end
    end

end
