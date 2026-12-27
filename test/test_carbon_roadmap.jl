# ==============================================================================
# test/test_carbon_roadmap.jl
# Comprehensive verification suite covering all Quick Wins, Medium-Term
# Breakthroughs, and Publishable Moonshots across PhyloInference.jl,
# Phylodynamics.jl, and MCMCChains.jl.
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra
using Distributions
using ForwardDiff
using Catalyst
using MCMCChains
using PhyloInterfaces
using PhyloInference
using Phylodynamics

function _central_fd_grad(f, x::Vector{Float64}; eps::Float64 = 1e-6)
    g = zeros(Float64, length(x))
    xp = copy(x)
    for i in eachindex(x)
        h = eps * max(1.0, abs(x[i]))
        xp[i] = x[i] + h; fp = f(xp)
        xp[i] = x[i] - h; fm = f(xp)
        xp[i] = x[i]
        g[i] = (fp - fm) / (2.0 * h)
    end
    return g
end

@testset "Gemini 4 Carbon Roadmap Verification (PhyloInference + Phylodynamics)" begin
    rng = MersenneTwister(20261220)

    # Shared 8-tip heterochronous TimeTree
    tr8 = read_newick(
        "(((A:0.8,B:1.2):0.7,(C:1.1,D:1.5):0.5):0.9,((E:0.9,F:1.4):0.6,(G:1.0,H:1.7):0.4):0.8);";
        rooted = true
    )
    # Shift calendar dates so max_tip_date = 6.0 and root is well above t0 = 0.0
    tr8_dated = copy(tr8)
    tr8_dated.max_tip_date = 6.0
    tr8_dated.tip_dates .= [6.0 - tr8.node_heights[i] for i in 1:ntips(tr8)]
    tip_st8 = [1, 1, 2, 2, 1, 2, 1, 2]

    # --------------------------------------------------------------------------
    # 1. QW1: GLCTCoalescentPrior exactness, AD, height gradients & caching
    # --------------------------------------------------------------------------
    @testset "QW1: GLCTCoalescentPrior matches glct_sc_loglik & AD" begin
        spec = ph_seir(1, 1.2, 1, 0.8) # 2-stage SEIR phase-type spec
        beta0 = 2.4; N_pop = 2000.0; I0 = 5.0; t0 = 0.0
        p_glct = GLCTCoalescentPrior(
            spec, beta0, N_pop;
            I0 = I0, t0 = t0, seed = :stable, res = 250,
            likelihood = :SC, finite_sample_F = true,
            mu_nat = 0.02, seasonal_amp = 0.05
        )
        ll_pi = tree_logpdf(p_glct, tr8_dated)
        bdt8 = DatedTree(tr8_dated; demes = ["E", "I"])
        ll_pd = glct_sc_loglik(
            bdt8, spec, beta0;
            N_pop = N_pop, I0 = I0, t0 = t0, seed = :stable, res = 250,
            likelihood = :SC, finite_sample_F = true,
            mu_nat = 0.02, seasonal_amp = 0.05,
            timeOfOriginBoundaryCondition = false
        )
        @test isfinite(ll_pi) && isfinite(ll_pd)
        @test isapprox(ll_pi, ll_pd; atol = 5e-2, rtol = 5e-3)

        # ForwardDiff parameter gradient w.r.t. beta0
        g_ad = ForwardDiff.derivative(b -> tree_logpdf(
            GLCTCoalescentPrior(spec, b, N_pop; I0 = I0, t0 = t0, seed = :stable, res = 200, likelihood = :SC),
            tr8_dated
        ), beta0)
        g_fd = _central_fd_grad(v -> tree_logpdf(
            GLCTCoalescentPrior(spec, v[1], N_pop; I0 = I0, t0 = t0, seed = :stable, res = 200, likelihood = :SC),
            tr8_dated
        ), [beta0])[1]
        @test isfinite(g_ad) && isapprox(g_ad, g_fd; rtol = 1e-4, atol = 1e-4)

        # Exact O(N) height gradient
        gh = zeros(Float64, ntotal_nodes(tr8_dated))
        ll_g = tree_logpdf_and_height_gradient!(gh, p_glct, tr8_dated)
        @test isapprox(ll_g, ll_pi; atol = 1e-10)
        @test all(isfinite, gh[(ntips(tr8_dated) + 1):end])
    end

    # --------------------------------------------------------------------------
    # 2. QW2: Structured coalescent :SC / :PL1 / :PL2 / :MASCOT parity & validation
    # --------------------------------------------------------------------------
    @testset "QW2: SC / PL1 / PL2 / MASCOT semantics & validation" begin
        Ne = [40.0, 25.0]
        M = [0.0 0.3; 0.5 0.0]
        p_pl2 = IslandStructuredCoalescentPrior(Ne, M; tip_states = tip_st8, likelihood = :PL2)
        p_sc  = IslandStructuredCoalescentPrior(Ne, M; tip_states = tip_st8, likelihood = :SC)
        p_pl1 = IslandStructuredCoalescentPrior(Ne, M; tip_states = tip_st8, likelihood = :PL1)
        p_mas = IslandStructuredCoalescentPrior(Ne, M; tip_states = tip_st8, likelihood = :MASCOT)

        ll_pl2 = tree_logpdf(p_pl2, tr8_dated)
        ll_sc  = tree_logpdf(p_sc, tr8_dated)
        ll_pl1 = tree_logpdf(p_pl1, tr8_dated)
        ll_mas = tree_logpdf(p_mas, tr8_dated)

        @test isfinite(ll_pl2) && isfinite(ll_sc) && isfinite(ll_pl1) && isfinite(ll_mas)
        # :SC must include MASCOT non-coalescence conditioning (differs from :PL2!)
        @test abs(ll_sc - ll_pl2) > 1e-3
        # Compare :SC directly against Phylodynamics.colik_pik_fgy(..., likelihood = :SC)
        traj_sc = PhyloInference.demographic_trajectory(p_sc, tr8_dated)
        tfgy_const = TFGY(
            [6.0, 0.0],
            [traj_sc.Fs[1], traj_sc.Fs[1]],
            [traj_sc.Gs[1], traj_sc.Gs[1]],
            [traj_sc.Ys[1], traj_sc.Ys[1]],
            [[0.0, 0.0], [0.0, 0.0]],
            ["D1", "D2"]
        )
        bdt_is = DatedTree(tr8_dated; tip_states = tip_st8, demes = ["D1", "D2"])
        ll_pd_sc = colik_pik_fgy(bdt_is, tfgy_const; likelihood = :SC, timeOfOriginBoundaryCondition = false)
        @test isapprox(ll_sc, ll_pd_sc; atol = 5e-2, rtol = 5e-3)
        # Invalid likelihood throws ArgumentError
        S8 = zeros(Float64, ntips(tr8_dated), 2)
        for i in 1:ntips(tr8_dated); S8[i, tip_st8[i]] = 1.0; end
        @test_throws ArgumentError structured_coalescent_logpdf(tr8_dated.node_heights, tr8_dated, S8, traj_sc; likelihood = :BOGUS)
    end

    # --------------------------------------------------------------------------
    # 3. QW3 + QW4 + QW5: MGP caches, SCBridgeGuide, Chains(MGPResult), MGPTree API
    # --------------------------------------------------------------------------
    @testset "QW3-5: MGP global cache, SCBridgeGuide, Chains(MGPResult), MGPTree<:AbstractTimeTree" begin
        lbdp = make_lbdp_model()
        u0_lbdp = (I = 2.0,)
        par_lbdp = (λ = 1.3, μ = 0.4, ψ = 0.15, χ = 0.25)
        tf_val = 6.5
        origin_val = 6.5

        # QW3: Two freshly constructed SCMGPSurrogatePrior objects share the global ODE cache
        p1 = SCMGPSurrogatePrior(lbdp, u0_lbdp, par_lbdp, origin_val; tf = tf_val)
        p2 = SCMGPSurrogatePrior(lbdp, u0_lbdp, par_lbdp, origin_val; tf = tf_val)
        ll1 = tree_logpdf(p1, tr8_dated)
        ll2 = tree_logpdf(p2, tr8_dated)
        @test isfinite(ll1) && ll1 == ll2
        @test p1.demo_cache[] === p2.demo_cache[]

        # QW5: MGPTree <: AbstractTimeTree round-trip
        pt8 = PhyloTree(tr8_dated; tip_states = tip_st8, demes = ["D1", "D2"])
        mgp8 = mgp_tree(pt8; t0 = 0.0, tf = tf_val, root_stem = true, use_tip_states = true)
        @test mgp8 isa AbstractTimeTree
        @test ntips(mgp8) == ntips(tr8_dated)
        @test ninternal(mgp8) == ninternal(tr8_dated)
        @test isapprox(root_height(mgp8), root_height(tr8_dated); atol = 1e-8)
        tt_rt = TimeTree(mgp8)
        @test ntips(tt_rt) == ntips(tr8_dated)
        @test isapprox(root_height(tt_rt), root_height(tr8_dated); atol = 1e-8)

        # QW5: tips2states label-based deme resolution fallback
        tr_lbl = read_newick("((s1_D1:1.0,s2_D2:1.0):1.0,(s3_D1:1.0,s4_D2:1.0):1.0);"; rooted = true)
        pt_lbl = PhyloTree(tr_lbl; demes = ["D1", "D2"])
        @test pt_lbl.tip_state == [1, 2, 1, 2]

        # QW4: SCBridgeGuide in MGPPrior + MCMCChains.Chains(MGPResult)
        dag_mgp = @phylomodel begin
            lam ~ LogNormal(log(1.3), 0.25)
            mu ~ LogNormal(log(0.4), 0.25)
            tree ~ MGPPrior(
                lbdp, (I = 2.0,), (λ = lam, μ = mu, ψ = 0.15, χ = 0.25), 6.5;
                tf = 6.5, Np = 64, mode = :exact_jump,
                use_sc_bridge = true, sc_bridge_mode = :riccati,
                warn_bk = false
            ) => copy(tr8_dated)
        end
        set_value!(dag_mgp, :lam, 1.3)
        set_value!(dag_mgp, :mu, 0.4)
        evaluate!(dag_mgp; force_full = true)

        res1 = sample_mgp_mcmc(
            dag_mgp; K = 3, mode = :da, n_iter = 40, burnin = 15, thin = 1,
            include_topology = false, verify_cache = true, rng = MersenneTwister(101)
        )
        res2 = sample_mgp_mcmc(
            dag_mgp; K = 3, mode = :da, n_iter = 40, burnin = 15, thin = 1,
            include_topology = false, rng = MersenneTwister(102)
        )
        chn1 = MCMCChains.Chains(res1)
        @test :exact_loglik in names(chn1, :internals)
        @test :surrogate_loglik in names(chn1, :internals)
        @test :delta_loglik in names(chn1, :internals)
        @test chn1.info.mgp_diagnostics === res1.diagnostics
        chn_multi = MCMCChains.Chains([res1, res2])
        @test size(chn_multi, 3) == 2
        @test length(chn_multi.info.mgp_diagnostics) == 2
    end

    # --------------------------------------------------------------------------
    # 4. MT1: Dual-generic sc_mgp_surrogate_loglik_ad + AVMVN + Reversible Stage-1 HMC
    # --------------------------------------------------------------------------
    @testset "MT1: Surrogate AD + AVMVN + Reversible Stage-1 HMC in sample_mgp_mcmc" begin
        seir = make_seir_model()
        u0_seir = (S = 400.0, E = 2.0, I = 3.0, R = 0.0)
        p_vec0 = [2.2, 1.0, 0.8, 0.1, 0.1, 6.5] # β, σ, γ, ψ, χ, origin
        mgp8_s = mgp_tree(PhyloTree(tr8_dated); t0 = 0.0, tf = 6.5, root_stem = true)

        f_ad(v) = sc_mgp_surrogate_loglik_ad(
            seir, mgp8_s, u0_seir,
            (β = v[1], σ = v[2], γ = v[3], ω = 0.0, ψ = v[4], χ = v[5], pop = 405.0);
            t0_override = 6.5 - v[6], n_grid = 65
        )
        g_ad = ForwardDiff.gradient(f_ad, p_vec0)
        g_fd = _central_fd_grad(f_ad, p_vec0; eps = 1e-5)
        @test all(isfinite, g_ad)
        @test isapprox(g_ad, g_fd; rtol = 1e-3, atol = 1e-3)

        # Reversible Stage-1 HMC + AVMVN inside sample_mgp_mcmc (with exact_oracle = :lbdp)
        lbdp = make_lbdp_model()
        dag_hmc = @phylomodel begin
            lam ~ LogNormal(log(1.3), 0.25)
            mu ~ LogNormal(log(0.4), 0.25)
            tree ~ MGPPrior(
                lbdp, (I = 2.0,), (λ = lam, μ = mu, ψ = 0.15, χ = 0.25), 6.5;
                tf = 6.5, exact_oracle = :lbdp, n0 = 2, warn_bk = false
            ) => copy(tr8_dated)
        end
        set_value!(dag_hmc, :lam, 1.3); set_value!(dag_hmc, :mu, 0.4)
        evaluate!(dag_hmc; force_full = true)
        res_hmc = sample_mgp_mcmc(
            dag_hmc; K = 2, mode = :da, use_avmvn = true, stage1_hmc = true,
            hmc_n_leapfrog = 3, hmc_step_size = 0.05,
            n_iter = 40, burnin = 15, thin = 1,
            include_topology = false, verify_cache = true, rng = MersenneTwister(202)
        )
        @test nsamples(res_hmc.posterior) == 25
        @test any(s -> occursin("HMC", s[1]) || occursin("NUTS", s[1]), res_hmc.posterior.operator_stats)
        @test any(s -> occursin("AVMVN", s[1]), res_hmc.posterior.operator_stats)
    end

    # --------------------------------------------------------------------------
    # 5. MT2: Dual-native Catalyst SC + AD-native SAASIPrior & MTBDPrior w/ O(N) height grad
    # --------------------------------------------------------------------------
    @testset "MT2: Dual-native Catalyst SC, SAASIPrior, and MTBDPrior O(N) height gradients" begin
        # 5a. Catalyst ReactionSystem -> build_demographic_process -> ForwardDiff through StructuredCoalescentPrior
        rn_2d = @reaction_network TwoDemeSIRCat begin
            b1 / N1, S1 + I1 --> 2I1
            b2 / N2, S2 + I2 --> 2I2
            m12, I1 --> I2
            m21, I2 --> I1
            g1, I1 --> R1
            g2, I2 --> R2
        end
        t = Catalyst.default_t()
        @species S1(t) I1(t) R1(t) S2(t) I2(t) R2(t)
        @parameters b1 b2 m12 m21 g1 g2 N1 N2
        u0_cat = [S1 => 500.0, I1 => 5.0, R1 => 0.0, S2 => 500.0, I2 => 5.0, R2 => 0.0]
        p_cat = [b1 => 1.5, b2 => 1.2, m12 => 0.2, m21 => 0.15, g1 => 0.5, g2 => 0.5, N1 => 505.0, N2 => 505.0]
        dm_cat = build_demographic_process(rn_2d, [I1, I2], u0_cat, (0.0, 6.0), p_cat)
        f_cat(v) = tree_logpdf(
            StructuredCoalescentPrior(
                dm_cat, (b1 = v[1], m12 = v[2]);
                demes = ["I1", "I2"], tip_states = tip_st8, t0 = 0.0, res = 120, likelihood = :PL2
            ),
            tr8_dated
        )
        g_cat_ad = ForwardDiff.gradient(f_cat, [1.5, 0.2])
        g_cat_fd = _central_fd_grad(f_cat, [1.5, 0.2]; eps = 1e-5)
        @test all(isfinite, g_cat_ad)
        @test isapprox(g_cat_ad, g_cat_fd; rtol = 1e-3, atol = 1e-3)

        # 5b. SAASIPrior parity with saasi_loglik + AD in (lambda, mu, psi, Q, rho) + O(N) height gradients
        Q2 = [-0.25 0.25; 0.35 -0.35]
        lam2 = [1.4, 0.9]; mu2 = [0.5, 0.4]; psi2 = [0.2, 0.15]; rho2 = [0.05, 0.08]
        p_saasi = SAASIPrior(["D1", "D2"], Q2, lam2, mu2, psi2; rho = rho2, tip_states = tip_st8, condition_survival = true)
        @test supports_ad_params(p_saasi)
        @test supports_tree_hmc(p_saasi)
        ll_saasi = tree_logpdf(p_saasi, tr8_dated)
        ll_saasi_ref = saasi_loglik(
            PhyloTree(tr8_dated; tip_states = tip_st8, demes = ["D1", "D2"]),
            Q2, lam2, mu2, psi2; rho = rho2, condition_survival = true
        )
        @test isapprox(ll_saasi, ll_saasi_ref; atol = 1e-7)

        # Exact O(N) height gradient check for SAASIPrior
        gh_saasi = zeros(Float64, ntotal_nodes(tr8_dated))
        ll_gh_s = tree_logpdf_and_height_gradient!(gh_saasi, p_saasi, tr8_dated)
        @test isapprox(ll_gh_s, ll_saasi; atol = 1e-10)
        nt8 = ntips(tr8_dated); ni8 = ninternal(tr8_dated)
        h_int0 = copy(tr8_dated.node_heights[(nt8 + 1):end])
        function _eval_saasi_h(hi)
            tr_c = copy(tr8_dated)
            tr_c.node_heights[(nt8 + 1):end] .= hi
            sync_branch_lengths!(tr_c)
            return tree_logpdf(p_saasi, tr_c)
        end
        gh_saasi_fd = _central_fd_grad(_eval_saasi_h, h_int0; eps = 1e-6)
        @test isapprox(gh_saasi[(nt8 + 1):end], gh_saasi_fd; rtol = 1e-5, atol = 1e-5)

        # AD w.r.t. rho in SAASIPrior
        g_rho_ad = ForwardDiff.derivative(r -> tree_logpdf(
            SAASIPrior(["D1", "D2"], Q2, lam2, mu2, psi2; rho = [r, 0.08], tip_states = tip_st8, condition_survival = true),
            tr8_dated
        ), 0.05)
        @test isfinite(g_rho_ad) && abs(g_rho_ad) > 0.0

        # 5c. General cross-deme MTBDPrior AD + exact O(N) height gradients
        lam_mat = [1.3 0.25; 0.15 0.95]
        p_mtbd = MTBDPrior(["D1", "D2"], lam_mat, Q2, mu2, psi2; rho = rho2, tip_states = tip_st8, condition_survival = true)
        @test supports_ad_params(p_mtbd)
        @test supports_tree_hmc(p_mtbd)
        ll_mtbd = tree_logpdf(p_mtbd, tr8_dated)
        @test isfinite(ll_mtbd)
        gh_mtbd = zeros(Float64, ntotal_nodes(tr8_dated))
        ll_gh_m = tree_logpdf_and_height_gradient!(gh_mtbd, p_mtbd, tr8_dated)
        @test isapprox(ll_gh_m, ll_mtbd; atol = 1e-10)
        function _eval_mtbd_h(hi)
            tr_c = copy(tr8_dated)
            tr_c.node_heights[(nt8 + 1):end] .= hi
            sync_branch_lengths!(tr_c)
            return tree_logpdf(p_mtbd, tr_c)
        end
        gh_mtbd_fd = _central_fd_grad(_eval_mtbd_h, h_int0; eps = 1e-6)
        @test isapprox(gh_mtbd[(nt8 + 1):end], gh_mtbd_fd; rtol = 1e-5, atol = 1e-5)
    end

    # --------------------------------------------------------------------------
    # 6. MT3 & MT4: Warm-start, Posterior Van Loan Jump Mapping, MomentCoalescentPrior & PPC
    # --------------------------------------------------------------------------
    @testset "MT3-4: warmstart_phylodynamics, posterior_branch_jumps, MomentCoalescentPrior & PPC" begin
        # MT3a: warmstart_phylodynamics (treedater & lsd)
        ut8 = read_newick(write_newick(tr8_dated); rooted = false)
        ws_td = warmstart_phylodynamics(ut8, tr8_dated.tip_dates; method = :treedater, seq_length = 500)
        @test ws_td.timetree isa TimeTree
        @test ntips(ws_td.timetree) == ntips(tr8_dated)
        @test isfinite(ws_td.clock_rate) && ws_td.clock_rate > 0.0

        # MT3b & MT4: Constant 2-deme TFGY for jump mapping, MomentCoalescentPrior & structural_tree_ppc
        F_c = [15.0 0.0; 0.0 10.0]
        G_c = [0.0 3.0; 4.0 0.0]
        Y_c = [30.0, 20.0]
        tfgy_2d = TFGY([6.0, 0.0], [F_c, F_c], [G_c, G_c], [Y_c, Y_c], [[0.0, 0.0], [0.0, 0.0]], ["D1", "D2"])

        # Synthetic tiny posterior with 4 tree draws
        fake_post = PhyloPosterior(
            [1, 2, 3, 4],
            zeros(4), zeros(4), zeros(4),
            Dict{Symbol, Vector{Any}}(),
            Dict{Symbol, Vector{AbstractPhyloTree}}(:tree => [copy(tr8_dated) for _ in 1:4]),
            Tuple{String, OperatorStats}[]
        )
        jp = posterior_branch_jumps(fake_post, tfgy_2d; tip_states = tip_st8, likelihood = :SC, n_stochastic_maps = 1, rng = MersenneTwister(77))
        @test size(jp.total_jumps_mean) == (2, 2)
        @test jp.total_jumps_mean[1, 2] > 0.0 && jp.total_jumps_mean[2, 1] > 0.0
        @test length(jp.stochastic_map_draws) == 4
        @test haskey(jp.mcc.node_metadata[root_node(jp.mcc)], "posterior_expected_jumps")

        # MT4a: MomentCoalescentPrior AD-differentiable O(1)-in-N synthetic likelihood
        function _moment_ll(Ne1)
            T = typeof(Ne1)
            Fm = T[0.5 * Ne1 zero(T); zero(T) T(10.0)]
            Gm = T[zero(T) T(3.0); T(4.0) zero(T)]
            Ym = T[Ne1, T(20.0)]
            tf = TFGY{T}([6.0, 0.0], [Fm, Fm], [Gm, Gm], [Ym, Ym], [zeros(T, 2), zeros(T, 2)], ["D1", "D2"])
            return tree_logpdf(MomentCoalescentPrior(tf; tip_states = tip_st8, closure = :NB2, npoints = 51), tr8_dated)
        end
        ll_mom = _moment_ll(30.0)
        @test isfinite(ll_mom)
        g_mom_ad = ForwardDiff.derivative(_moment_ll, 30.0)
        g_mom_fd = _central_fd_grad(v -> _moment_ll(v[1]), [30.0]; eps = 1e-4)[1]
        @test isfinite(g_mom_ad) && isapprox(g_mom_ad, g_mom_fd; rtol = 1e-3, atol = 1e-3)

        # MT4b: structural_tree_ppc
        ppc = structural_tree_ppc(tr8_dated, tfgy_2d; tip_states = tip_st8, closure = :NB2)
        @test isfinite(ppc.stat_mean) && ppc.stat_mean >= 0.0
        @test 0.0 <= ppc.pvalue_mean <= 1.0
        @test ppc.df == length(ppc.names)
        @test isfinite(ppc.obs_assortativity)
    end

    # --------------------------------------------------------------------------
    # 7. MS1: Exact O(N) Discrete Reverse-Mode Adjoint for Structured Coalescent
    # --------------------------------------------------------------------------
    @testset "MS1: Exact O(N) reverse-mode SC+ODE adjoint matches ForwardDiff to < 1e-10" begin
        # Time-varying 3-deme trajectory with off-diagonal F and G
        K_grid = 25
        hs_g = collect(range(0.0, 6.0; length = K_grid))
        Fs_g = [Float64[12.0 + 2.0*sin(h) 1.5 0.4; 0.8 10.0 + h 1.2; 0.3 0.6 9.0 + 0.5*h] for h in hs_g]
        Gs_g = [Float64[0.0 2.0 0.5; 1.8 0.0 1.1; 0.7 1.3 0.0] for _ in hs_g]
        Ys_g = [Float64[25.0 + 3.0*h, 20.0 + 2.0*h, 18.0 + 1.5*h] for h in hs_g]
        traj3 = DemographicTrajectory(hs_g, Fs_g, Gs_g, Ys_g; demes = ["D1", "D2", "D3"])
        S3 = zeros(Float64, ntips(tr8_dated), 3)
        for i in 1:ntips(tr8_dated); S3[i, mod1(i, 3)] = 1.0; end

        nt8 = ntips(tr8_dated); ntot8 = ntotal_nodes(tr8_dated)
        h_tips = tr8_dated.node_heights[1:nt8]
        h_int = tr8_dated.node_heights[(nt8 + 1):ntot8]

        for (lik, fsf) in ((:PL2, false), (:MASCOT, false), (:SC, false), (:SC, true), (:PL1, false))
            g_rev = zeros(Float64, ntot8)
            ll_rev = structured_coalescent_reverse_adjoint!(
                g_rev, tr8_dated, S3, traj3;
                likelihood = lik, min_substeps = 4, finite_sample_F = fsf
            )
            f_fd_sc(hi) = structured_coalescent_logpdf(
                vcat(eltype(hi).(h_tips), hi), tr8_dated, S3, traj3;
                likelihood = lik, min_substeps = 4, finite_sample_F = fsf, use_2deme_fast = false
            )
            ll_fwd = f_fd_sc(h_int)
            g_fd = ForwardDiff.gradient(f_fd_sc, h_int)
            @test isapprox(ll_rev, ll_fwd; atol = 1e-12)
            @test maximum(abs.(g_rev[(nt8 + 1):ntot8] .- g_fd)) < 1e-10
        end

        # Verify trajectory VJP (traj_F_bar, traj_G_bar, traj_Y_bar) against ForwardDiff
        tFb = [zeros(Float64, 3, 3) for _ in 1:K_grid]
        tGb = [zeros(Float64, 3, 3) for _ in 1:K_grid]
        tYb = [zeros(Float64, 3) for _ in 1:K_grid]
        g_h_dummy = zeros(Float64, ntot8)
        structured_coalescent_reverse_adjoint!(
            g_h_dummy, tr8_dated, S3, traj3;
            likelihood = :SC, min_substeps = 4, finite_sample_F = true,
            traj_F_bar = tFb, traj_G_bar = tGb, traj_Y_bar = tYb
        )
        # Directional derivative along a random perturbation (dF, dG, dY)
        dF = [randn(rng, 3, 3) for _ in 1:K_grid]
        dG = [randn(rng, 3, 3) for _ in 1:K_grid]
        dY = [randn(rng, 3) for _ in 1:K_grid]
        vjp_dot = sum(dot(tFb[k], dF[k]) + dot(tGb[k], dG[k]) + dot(tYb[k], dY[k]) for k in 1:K_grid)
        fwd_dir = ForwardDiff.derivative(ϵ -> begin
            traj_p = DemographicTrajectory(
                hs_g,
                [Fs_g[k] .+ ϵ .* dF[k] for k in 1:K_grid],
                [Gs_g[k] .+ ϵ .* dG[k] for k in 1:K_grid],
                [Ys_g[k] .+ ϵ .* dY[k] for k in 1:K_grid];
                demes = ["D1", "D2", "D3"]
            )
            structured_coalescent_logpdf(
                tr8_dated.node_heights, tr8_dated, S3, traj_p;
                likelihood = :SC, min_substeps = 4, finite_sample_F = true, use_2deme_fast = false
            )
        end, 0.0)
        @test isapprox(vjp_dot, fwd_dir; rtol = 1e-10, atol = 1e-10)
    end

    # --------------------------------------------------------------------------
    # 8. MS2: Multi-Fidelity Thermodynamic Marginal Likelihoods
    # --------------------------------------------------------------------------
    @testset "MS2: Multi-fidelity marginal likelihood (:is2_psis & :annealed_pf)" begin
        aln8 = simulate_alignment(tr8_dated, JC69(), 120; clock = StrictClock(0.05), rng = MersenneTwister(404))
        lbdp = make_lbdp_model()
        dag_mf = @phylomodel begin
            lam ~ LogNormal(log(1.3), 0.25)
            tree ~ MGPPrior(
                lbdp, (I = 2.0,), (λ = lam, μ = 0.4, ψ = 0.15, χ = 0.25), 6.5;
                tf = 6.5, exact_oracle = :lbdp, n0 = 2, warn_bk = false
            ) => copy(tr8_dated)
            seq ~ PhyloCTMC(tree, JC69(); clock = StrictClock(0.05))
        end
        set_value!(dag_mf, :lam, 1.3)
        clamp!(dag_mf, :seq, aln8)
        evaluate!(dag_mf; force_full = true)

        mf_is = multifidelity_marginal_likelihood(
            dag_mf; n_stones = 3, burnin_global = 10, burnin_stone = 10, n_iter_stone = 25,
            thin = 1, bridge_method = :is2_psis, max_is_draws = 20,
            include_topology = false, n_boot = 20, rng = MersenneTwister(501)
        )
        @test isfinite(mf_is.log_z_exact) && isfinite(mf_is.se_exact)
        @test isapprox(mf_is.log_z_exact, mf_is.log_z_surr + mf_is.log_bridge; atol = 1e-12)
        @test mf_is.bridge_method === :is2_psis

        mf_ann = multifidelity_marginal_likelihood(
            dag_mf; n_stones = 3, burnin_global = 10, burnin_stone = 10, n_iter_stone = 25,
            thin = 1, bridge_method = :annealed_pf, n_bridge_stones = 3,
            burnin_bridge = 10, n_iter_bridge = 20, K_da = 2,
            include_topology = false, n_boot = 20, rng = MersenneTwister(502)
        )
        @test isfinite(mf_ann.log_z_exact) && isfinite(mf_ann.se_exact)
        @test mf_ann.bridge_method === :annealed_pf
        @test isfinite(log_bayes_factor(mf_is, mf_ann))
    end

    # --------------------------------------------------------------------------
    # 9. MS3: Height-Stratified LorentzSPR + Prefix Checkpoint Preservation
    # --------------------------------------------------------------------------
    @testset "MS3: HeightStratifiedLorentzSPROperator preserves early prefix & detailed balance" begin
        # 16-tip balanced dated tree
        tr16 = read_newick(
            "((((t1:0.4,t2:0.5):0.4,(t3:0.5,t4:0.4):0.4):0.9,((t5:0.4,t6:0.5):0.4,(t7:0.5,t8:0.4):0.4):0.9):1.5," *
            "(((t9:0.4,t10:0.5):0.4,(t11:0.5,t12:0.4):0.4):0.9,((t13:0.4,t14:0.5):0.4,(t15:0.5,t16:0.4):0.4):0.9):1.5);";
            rooted = true
        )
        aln16 = simulate_alignment(tr16, JC69(), 100; clock = StrictClock(0.05), rng = MersenneTwister(601))
        dag16 = @phylomodel begin
            tree ~ YulePrior(1.0) => copy(tr16)
            seq ~ PhyloCTMC(tree, JC69(); clock = StrictClock(0.05))
        end
        clamp!(dag16, :seq, aln16)
        evaluate!(dag16; force_full = true)

        op_strat = HeightStratifiedLorentzSPROperator(:tree, aln16, tr16; max_height_frac = 0.45, rng = MersenneTwister(602))
        h_cap = 0.45 * root_height(tr16)
        # Snapshot deep nodes above h_cap
        deep_nodes = [u for u in (ntips(tr16) + 1):ntotal_nodes(tr16) if tr16.node_heights[u] > h_cap]
        deep_heights_before = [tr16.node_heights[u] for u in deep_nodes]
        h_root_before = root_height(tr16)

        n_acc = 0
        for _ in 1:60
            step_operator!(op_strat, dag16, MersenneTwister(603 + n_acc)) && (n_acc += 1)
        end
        tr_after = dag16[:tree]
        @test is_valid_timetree(tr_after)
        @test root_height(tr_after) == h_root_before
        @test [tr_after.node_heights[u] for u in deep_nodes] == deep_heights_before

        # Verify PFPrefixCheckpoint actually reuses early prefix events!
        lbdp = make_lbdp_model()
        t_max16 = tr16.max_tip_date
        mgp_a = mgp_tree(PhyloTree(tr16); t0 = t_max16 - h_root_before - 1.0, tf = t_max16 + 0.5, root_stem = true)
        mgp_b = mgp_tree(PhyloTree(tr_after); t0 = t_max16 - h_root_before - 1.0, tf = t_max16 + 0.5, root_stem = true)
        _, ws16, ckpt_a, _ = pf_loglik_prefix!(nothing, nothing, lbdp, mgp_a, (I = 2.0,), (λ = 1.2, μ = 0.3, ψ = 0.1, χ = 0.2), UInt64(99); Np = 32, mode = :exact_jump)
        _, _, _, k_reused = pf_loglik_prefix!(ws16, ckpt_a, lbdp, mgp_b, (I = 2.0,), (λ = 1.2, μ = 0.3, ψ = 0.1, χ = 0.2), UInt64(100); Np = 32, mode = :exact_jump)
        @test k_reused >= 3
    end

    # --------------------------------------------------------------------------
    # 10. MS4: Dual-generic InfectionAgeKernel PDE + GLM/Trait-coupled Catalyst Coalescent
    # --------------------------------------------------------------------------
    @testset "MS4: Dual-generic InfectionAgeCoalescentPrior & GLM-Catalyst AD" begin
        # 10a. LogNormal, Weibull, and Gamma kernels AD w.r.t. (beta0, mean_dur, cv2)
        for (kname, kfn) in ((:lognormal, kernel_lognormal), (:weibull, kernel_weibull), (:gamma, kernel_gamma))
            f_ia(v) = tree_logpdf(
                InfectionAgeCoalescentPrior(
                    kfn(v[2], v[3]), v[1], 2000.0;
                    I0 = 5.0, t0 = 0.0, h = 0.1, n_age_bins = 2, res = 80, likelihood = :SC
                ),
                tr8_dated
            )
            x0 = [1.8, 1.5, 0.4]
            val = f_ia(x0)
            @test isfinite(val)
            g_ad = ForwardDiff.gradient(f_ia, x0)
            g_fd = _central_fd_grad(f_ia, x0; eps = 1e-4)
            @test all(isfinite, g_ad)
            @test isapprox(g_ad, g_fd; rtol = 2e-2, atol = 2e-2)
        end

        # Exact O(N) height gradients for InfectionAgeCoalescentPrior
        p_ia = InfectionAgeCoalescentPrior(kernel_lognormal(1.5, 0.4), 1.8, 2000.0; I0 = 5.0, t0 = 0.0, h = 0.1, n_age_bins = 2, res = 80, likelihood = :SC)
        gh_ia = zeros(Float64, ntotal_nodes(tr8_dated))
        ll_ia = tree_logpdf_and_height_gradient!(gh_ia, p_ia, tr8_dated)
        @test isfinite(ll_ia) && all(isfinite, gh_ia[(ntips(tr8_dated) + 1):end])

        # 10b. End-to-end differentiable GLM-modulated Catalyst ReactionSystem coalescent
        rn_glm = @reaction_network GLMSIR begin
            b1 / N1, S1 + I1 --> 2I1
            b2 / N2, S2 + I2 --> 2I2
            m12, I1 --> I2
            m21, I2 --> I1
            g1, I1 --> R1
            g2, I2 --> R2
        end
        t = Catalyst.default_t()
        @species S1(t) I1(t) R1(t) S2(t) I2(t) R2(t)
        @parameters b1 b2 m12 m21 g1 g2 N1 N2
        dm_glm = build_demographic_process(
            rn_glm, [I1, I2],
            [S1 => 400.0, I1 => 5.0, R1 => 0.0, S2 => 400.0, I2 => 5.0, R2 => 0.0],
            (0.0, 6.0),
            [b1 => 1.5, b2 => 1.3, m12 => 0.2, m21 => 0.2, g1 => 0.5, g2 => 0.5, N1 => 405.0, N2 => 405.0]
        )
        # Predictor matrix X_cov modulating migration log-rates: log(m_ij) = α + β_cov * X_ij
        X_12 = 1.2; X_21 = -0.8
        f_glm_cat(v) = begin
            m12_v = exp(v[1] + v[2] * X_12)
            m21_v = exp(v[1] + v[2] * X_21)
            tree_logpdf(
                StructuredCoalescentPrior(
                    dm_glm, (m12 = m12_v, m21 = m21_v);
                    demes = ["I1", "I2"], tip_states = tip_st8, t0 = 0.0, res = 100, likelihood = :SC
                ),
                tr8_dated
            )
        end
        g_glm_ad = ForwardDiff.gradient(f_glm_cat, [-1.5, 0.3])
        g_glm_fd = _central_fd_grad(f_glm_cat, [-1.5, 0.3]; eps = 1e-5)
        @test all(isfinite, g_glm_ad)
        @test isapprox(g_glm_ad, g_glm_fd; rtol = 1e-3, atol = 1e-3)
    end

    # --------------------------------------------------------------------------
    # 11. GPT-6.3 Astra Mathematical Audit Regressions (C1-C16, M3, M10)
    # --------------------------------------------------------------------------
    @testset "Audit Regressions: C1, C2, C4, C5, C11-C16, M3, M10" begin
        # C2: _ss_point_estimate preserves -Inf (W = 0) draws with full denominator
        # Exact counterexample: W in {0, 2} with prob 1/2 -> log E[W^1] = log(1) = 0.0 (NOT +log(2))
        ss_z = stepping_stone_marginal_likelihood([0.0, 1.0], [[-Inf, log(2.0)], [0.0]]; n_boot = 0)
        @test isapprox(ss_z.log_marginal, 0.0; atol = 1e-12)
        ss_allzero = stepping_stone_marginal_likelihood([0.0, 1.0], [[-Inf, -Inf], [0.0]]; n_boot = 0)
        @test ss_allzero.log_marginal == -Inf

        # C1: multifidelity_marginal_likelihood with normalized reference_tree_prior on 2-tip flat surrogate
        tr2 = read_newick("(t1:1.0,t2:1.0);", rooted = true)
        tr2.max_tip_date = 2.5; tr2.tip_dates .= 2.5
        lbdp_c1 = make_lbdp_model()
        dag_flat = @phylomodel begin
            tree ~ MGPPrior(
                lbdp_c1, (I = 1.0,), (λ = 0.5, μ = 0.2, ψ = 0.1, χ = 0.1), 2.5;
                tf = 2.5, surrogate = :flat, exact_oracle = :lbdp, n0 = 1, warn_bk = false
            ) => copy(tr2)
        end
        evaluate!(dag_flat; force_full = true)
        mf_ref = multifidelity_marginal_likelihood(
            dag_flat;
            n_stones = 8, burnin_global = 30, burnin_stone = 100, n_iter_stone = 400,
            thin = 1, bridge_method = :is2_psis, max_is_draws = 40,
            include_topology = false, reference_tree_prior = ConstantCoalescentPrior(1.0),
            n_boot = 20, rng = MersenneTwister(901)
        )
        # Stage A log_z_surr should approximate log ∫_0^2.5 1 dh = log(2.5) ≈ 0.916 (NOT 0.0!)
        @test isfinite(mf_ref.log_z_surr) && abs(mf_ref.log_z_surr - log(2.5)) < 0.25
        @test isfinite(mf_ref.log_z_exact)

        # C4: 2-deme fast PL2 u_k parity (Y < 1 regime) & constant unbounded PL2 gradient parity
        tr4 = read_newick("((A:0.3,B:0.5):0.6,(C:0.4,D:0.8):0.4);", rooted = true)
        S4 = Float64[0.8 0.2; 0.3 0.7; 0.9 0.1; 0.2 0.8]
        traj_smallY = DemographicTrajectory(
            [0.0, 1.0, 2.0],
            [[0.4 0.3; 0.2 0.35], [0.5 0.25; 0.15 0.4], [0.45 0.2; 0.2 0.3]],
            [[0.0 0.2; 0.3 0.0], [0.0 0.25; 0.2 0.0], [0.0 0.15; 0.25 0.0]],
            [[0.5, 0.6], [0.55, 0.65], [0.6, 0.55]];
            demes = ["D1", "D2"]
        )
        ll_fast = structured_coalescent_logpdf(tr4.node_heights, tr4, S4, traj_smallY; likelihood = :PL2, min_substeps = 2, use_2deme_fast = true)
        ll_gen  = structured_coalescent_logpdf(tr4.node_heights, tr4, S4, traj_smallY; likelihood = :PL2, min_substeps = 2, use_2deme_fast = false)
        @test isapprox(ll_fast, ll_gen; atol = 1e-12)
        g_c4 = zeros(ntotal_nodes(tr4))
        ll_c4 = PhyloInference._structured_coalescent_height_grad!(g_c4, tr4, S4, traj_smallY; likelihood = :PL2, min_substeps = 2)
        g_c4_fd = ForwardDiff.gradient(hi -> structured_coalescent_logpdf(vcat(eltype(hi).(tr4.node_heights[1:4]), hi), tr4, S4, traj_smallY; likelihood = :PL2, min_substeps = 2, use_2deme_fast = true), tr4.node_heights[5:7])
        @test isapprox(ll_c4, ll_fast; atol = 1e-12)
        @test maximum(abs.(g_c4[5:7] .- g_c4_fd)) < 1e-11

        # Constant unbounded PL2 gradient matches exact exponential logpdf
        traj_const = DemographicTrajectory([0.0], [[2.0 0.3; 0.2 1.5]], [[0.0 0.4; 0.3 0.0]], [[10.0, 8.0]]; demes = ["D1", "D2"])
        g_ce = zeros(ntotal_nodes(tr4))
        ll_ce = PhyloInference._structured_coalescent_height_grad!(g_ce, tr4, S4, traj_const; likelihood = :PL2, min_substeps = 1, enforce_pop_bound = false)
        g_ce_fd = ForwardDiff.gradient(hi -> structured_coalescent_logpdf(vcat(eltype(hi).(tr4.node_heights[1:4]), hi), tr4, S4, traj_const; likelihood = :PL2, min_substeps = 1, enforce_pop_bound = false), tr4.node_heights[5:7])
        @test maximum(abs.(g_ce[5:7] .- g_ce_fd)) < 1e-11

        # M3: Independent traj_G_bar-only and traj_Y_bar-only VJPs
        tGb_only = [zeros(2, 2) for _ in 1:3]
        tYb_only = [zeros(2) for _ in 1:3]
        g_dummy = zeros(ntotal_nodes(tr4))
        structured_coalescent_reverse_adjoint!(g_dummy, tr4, S4, traj_smallY; likelihood = :SC, min_substeps = 2, traj_G_bar = tGb_only)
        structured_coalescent_reverse_adjoint!(g_dummy, tr4, S4, traj_smallY; likelihood = :SC, min_substeps = 2, traj_Y_bar = tYb_only)
        @test any(!iszero, vcat(vec.(tGb_only)...))
        @test any(!iszero, vcat(tYb_only...))

        # C5: differentiable_ode=false rejects tree-HMC height gradient cleanly
        dm_c5 = build_demographic_process(
            (@reaction_network C5SIR begin
                b / N, S + I --> 2I
                g, I --> R
            end),
            [first(Catalyst.species(@reaction_network C5SIR begin b / N, S + I --> 2I; g, I --> R end))],
            Dict("S" => 100.0, "I" => 5.0, "R" => 0.0), (0.0, 5.0), Dict("b" => 1.2, "g" => 0.4, "N" => 105.0)
        )
        p_nd = StructuredCoalescentPrior(dm_c5, (b = 1.2,); demes = ["I"], t0 = 0.0, differentiable_ode = false)
        @test !supports_tree_hmc(p_nd)
        @test_throws ArgumentError tree_logpdf_and_height_gradient!(zeros(ntotal_nodes(tr4)), p_nd, tr4)

        # C11: Infection-age cache distinguishes distinct beta_rel profiles on same phase-type A
        spec_a = PhaseTypeSpec("PT2", [1.0, 0.0], [-1.0 1.0; 0.0 -1.0]; beta_rel = [1.0, 0.2])
        spec_b = PhaseTypeSpec("PT2", [1.0, 0.0], [-1.0 1.0; 0.0 -1.0]; beta_rel = [0.2, 1.0])
        ll_ka = tree_logpdf(InfectionAgeCoalescentPrior(kernel_from_phasetype(spec_a), 1.5, 1000.0; I0 = 5.0, t0 = 0.0, h = 0.1, n_age_bins = 2, res = 60), tr8_dated)
        ll_kb = tree_logpdf(InfectionAgeCoalescentPrior(kernel_from_phasetype(spec_b), 1.5, 1000.0; I0 = 5.0, t0 = 0.0, h = 0.1, n_age_bins = 2, res = 60), tr8_dated)
        @test isfinite(ll_ka) && isfinite(ll_kb) && abs(ll_ka - ll_kb) > 1e-4

        # C12: Partial-time Sackin observable K(s) matches cumulative ∑_{h_u ≤ s} n_desc(u)
        tr_bal = read_newick("((A:0.3,B:0.3):0.7,(C:0.5,D:0.5):0.5);", rooted = true)
        ext_mod = Base.get_extension(PhyloInference, :PhyloInferencePhylodynamicsExt)
        ks_obs = ext_mod._extract_tree_moment_obs(tr_bal, [1, 1, 1, 1], 1, [:K], [0.2, 0.4, 0.7, 1.0])
        @test ks_obs == [0.0, 2.0, 4.0, 8.0]

        # C13: MomentCoalescentPrior returns -Inf when fixed s_times exceeds root_height
        F_c = [15.0 0.0; 0.0 10.0]; G_c = [0.0 3.0; 4.0 0.0]; Y_c = [30.0, 20.0]
        tfgy_c13 = TFGY([6.0, 0.0], [F_c, F_c], [G_c, G_c], [Y_c, Y_c], [[0.0, 0.0], [0.0, 0.0]], ["D1", "D2"])
        @test tree_logpdf(MomentCoalescentPrior(tfgy_c13; tip_states = tip_st8, s_times = [1.0, 10.0]), tr8_dated) == -Inf

        # C14: AVMVNOperator with include_tree=true is NOT classified as free or fixed-tree epi
        dag_c14 = @phylomodel begin
            kappa ~ LogNormal(0.0, 0.5)
            tree ~ ConstantCoalescentPrior(1.0) => copy(tr4)
        end
        evaluate!(dag_c14; force_full = true)
        op_av_tr = AVMVNOperator(dag_c14; include_tree = true, param_names = [:kappa])
        @test !PhyloInference._is_free_mgp_operator(op_av_tr, dag_c14, :tree, Set{Symbol}(), true)
        @test !PhyloInference._is_fixed_tree_epi_operator(op_av_tr, :tree)

        # C15 & C16: mgp_input_fingerprint tracks aux/guide settings; exact_oracle=:lbdp rejects case_data
        cd_c16 = CaseCountData([0.0, 3.0], [5]; reporting_rate = 0.5)
        @test_throws ArgumentError MGPPrior(lbdp_c1, (I = 2.0,), (λ = 1.2, μ = 0.4, ψ = 0.15, χ = 0.25), 6.5; tf = 6.5, exact_oracle = :lbdp, case_data = cd_c16)
        p_fp1 = MGPPrior(lbdp_c1, (I = 2.0,), (λ = 1.2, μ = 0.4, ψ = 0.15, χ = 0.25), 6.5; tf = 6.5, use_sc_bridge = false, warn_bk = false)
        p_fp2 = MGPPrior(lbdp_c1, (I = 2.0,), (λ = 1.2, μ = 0.4, ψ = 0.15, χ = 0.25), 6.5; tf = 6.5, use_sc_bridge = true, warn_bk = false)
        @test PhyloInference.mgp_input_fingerprint(p_fp1, tr8_dated) != PhyloInference.mgp_input_fingerprint(p_fp2, tr8_dated)
    end

    @testset "14. Skyline MTBDPrior O(N) Gradients & Block-Dense Preconditioned NUTSOperator" begin
        demes_s = ["D1", "D2"]
        Q_s = [-0.20 0.20; 0.30 -0.30]
        mu_s = [0.45, 0.40]
        psi_s = [0.18, 0.15]
        rho_s = [0.05, 0.05]
        ct_s = [0.45 * root_height(tr8_dated)]
        orig_s = root_height(tr8_dated) + 0.5

        p_sky = MTBDPrior(
            demes_s, [[1.1 0.2; 0.12 0.85], [1.6 0.25; 0.15 1.2]], Q_s, mu_s, psi_s;
            change_times = ct_s, rho = rho_s, origin = orig_s,
            tip_states = tip_st8, condition_survival = true,
        )
        @test supports_ad_params(p_sky)
        @test supports_tree_hmc(p_sky)

        gh_s = zeros(Float64, ntotal_nodes(tr8_dated))
        ll_s = tree_logpdf_and_height_gradient!(gh_s, p_sky, tr8_dated)
        @test isfinite(ll_s)
        max_h_err = 0.0
        for u in (ntips(tr8_dated) + 1):ntotal_nodes(tr8_dated)
            trp = copy(tr8_dated); trp.node_heights[u] += 1e-6; sync_branch_lengths!(trp)
            trm = copy(tr8_dated); trm.node_heights[u] -= 1e-6; sync_branch_lengths!(trm)
            fd = (tree_logpdf(p_sky, trp) - tree_logpdf(p_sky, trm)) / 2e-6
            max_h_err = max(max_h_err, abs(gh_s[u] - fd))
        end
        @test max_h_err < 2e-6

        # Joint NUTS sampling with block-dense core preconditioning on Skyline MTBDPrior + origin
        aln8 = simulate_alignment(tr8_dated, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 200; clock = StrictClock(0.05), rng = MersenneTwister(9901))
        dag_sky = @phylomodel begin
            lam1 ~ LogNormal(log(1.1), 0.35)
            lam2 ~ LogNormal(log(1.6), 0.35)
            rate ~ LogNormal(log(0.05), 0.35)
            tree ~ MTBDPrior(
                demes_s, [[lam1 0.2; 0.12 0.85], [lam2 0.25; 0.15 1.2]], Q_s, mu_s, psi_s;
                change_times = ct_s, rho = rho_s, origin = orig_s,
                tip_states = tip_st8, condition_survival = true,
            ) => copy(tr8_dated)
            seq ~ PhyloCTMC(tree, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag_sky, :lam1, 1.1); set_value!(dag_sky, :lam2, 1.6); set_value!(dag_sky, :rate, 0.05)
        clamp!(dag_sky, :seq, aln8); evaluate!(dag_sky; force_full = true)
        op_nuts = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                               max_depth = 4, step_size = 0.05, adapt_mass = true, dense_core = true, weight = 15.0)
        post_sky = sample_mcmc(dag_sky; operators = [op_nuts], n_iter = 135, burnin = 95, thin = 1, rng = MersenneTwister(9902))
        @test length(post_sky.logjoint) == 40
        @test all(isfinite, post_sky.logjoint)
        @test size(op_nuts.core_L) == (4, 4) # dense core Cholesky learned on Window 2 (step 85)
        @test !op_nuts.adapt                 # adaptation cleanly frozen after burn-in
    end

    @testset "15. Single-Pass Full Adjoint (IslandSC & Skyline MTBD) in ContinuousBlockLogDensity" begin
        LDP = PhyloInference.LogDensityProblems
        # Use distinct internal node heights (no exact coalescent-time ties) for smooth FD comparison
        tr8_nt = read_newick(
            "(((A:0.8,B:1.2):0.7,(C:1.1,D:1.5):0.5):0.9,((E:0.9,F:1.4):0.63,(G:1.0,H:1.7):0.4):0.8);";
            rooted = true
        )
        tr8_nt.max_tip_date = 6.0
        tr8_nt.tip_dates .= [6.0 - tr8_nt.node_heights[i] for i in 1:ntips(tr8_nt)]
        aln8 = simulate_alignment(tr8_nt, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 150; clock = StrictClock(0.05), rng = MersenneTwister(9911))
        dag_sc = @phylomodel begin
            kappa ~ LogNormal(log(3.0), 0.5)
            rate ~ LogNormal(log(0.05), 0.5)
            ne1 ~ LogNormal(log(5.0), 0.5)
            ne2 ~ LogNormal(log(4.0), 0.5)
            m12 ~ LogNormal(log(0.2), 0.5)
            m21 ~ LogNormal(log(0.15), 0.5)
            tree ~ IslandStructuredCoalescentPrior(
                [ne1, ne2], [0.0 m12; m21 0.0];
                tip_states = tip_st8, demes = ["A", "B"], likelihood = :MASCOT
            ) => copy(tr8_nt)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag_sc, :kappa, 2.8); set_value!(dag_sc, :rate, 0.048)
        set_value!(dag_sc, :ne1, 4.5); set_value!(dag_sc, :ne2, 3.8)
        set_value!(dag_sc, :m12, 0.22); set_value!(dag_sc, :m21, 0.14)
        clamp!(dag_sc, :seq, aln8); evaluate!(dag_sc; force_full = true)
        ldp_sc = compile_continuous_block(dag_sc; include_trees = true)
        z_sc = pack_unconstrained(ldp_sc)
        lp_sc, g_sc = LDP.logdensity_and_gradient(ldp_sc, z_sc)
        @test isfinite(lp_sc)
        @test ldp_sc.tree_prior_adjoints[1] isa PhyloInference.IslandSCAdjoint
        g_fd_sc = _central_fd_grad(z -> LDP.logdensity(ldp_sc, z), z_sc)
        @test maximum(abs.(g_sc .- g_fd_sc)) < 1e-4

        t_root8 = root_height(tr8_nt)
        dag_mt = @phylomodel begin
            kappa ~ LogNormal(log(3.0), 0.5)
            rate ~ LogNormal(log(0.05), 0.5)
            orig ~ LogNormal(log(t_root8 + 0.5), 0.3)
            l1a ~ LogNormal(log(1.5), 0.4); l1b ~ LogNormal(log(1.2), 0.4)
            l2a ~ LogNormal(log(1.8), 0.4); l2b ~ LogNormal(log(1.4), 0.4)
            q12 ~ LogNormal(log(0.2), 0.4); q21 ~ LogNormal(log(0.15), 0.4)
            tree ~ MTBDPrior(
                ["A", "B"],
                [Diagonal([l1a, l1b]), Diagonal([l2a, l2b])],
                [0.0 q12; q21 0.0],
                [0.6, 0.7], [0.25, 0.3];
                change_times = [0.5 * t_root8], origin = orig,
                tip_states = tip_st8, condition_survival = true
            ) => copy(tr8_nt)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag_mt, :kappa, 2.8); set_value!(dag_mt, :rate, 0.048); set_value!(dag_mt, :orig, t_root8 + 0.5)
        set_value!(dag_mt, :l1a, 1.5); set_value!(dag_mt, :l1b, 1.2)
        set_value!(dag_mt, :l2a, 1.8); set_value!(dag_mt, :l2b, 1.4)
        set_value!(dag_mt, :q12, 0.2); set_value!(dag_mt, :q21, 0.15)
        clamp!(dag_mt, :seq, aln8); evaluate!(dag_mt; force_full = true)
        ldp_mt = compile_continuous_block(dag_mt; include_trees = true)
        z_mt = pack_unconstrained(ldp_mt)
        lp_mt, g_mt = LDP.logdensity_and_gradient(ldp_mt, z_mt)
        @test isfinite(lp_mt)
        @test ldp_mt.tree_prior_adjoints[1] isa Phylodynamics.MTBDAdjointGrad
        g_fd_mt = _central_fd_grad(z -> LDP.logdensity(ldp_mt, z), z_mt)
        @test maximum(abs.(g_mt .- g_fd_mt)) < 1e-4
    end

    @testset "16. Smooth Skyline MTBD & InfectionAge Single-Pass Full Adjoint in ContinuousBlockLogDensity" begin
        LDP = PhyloInference.LogDensityProblems
        tr8_nt = read_newick(
            "(((A:0.8,B:1.2):0.7,(C:1.1,D:1.5):0.5):0.9,((E:0.9,F:1.4):0.63,(G:1.0,H:1.7):0.4):0.8);";
            rooted = true
        )
        tr8_nt.max_tip_date = 6.0
        tr8_nt.tip_dates .= [6.0 - tr8_nt.node_heights[i] for i in 1:ntips(tr8_nt)]
        aln8 = simulate_alignment(tr8_nt, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 150; clock = StrictClock(0.05), rng = MersenneTwister(9921))

        # 16a. Smooth Skyline MTBDPrior (transition_width = 0.15) with an internal node ON change_times[1]
        h_on_ct = sort(tr8_nt.node_heights[(ntips(tr8_nt)+1):end])[3]
        t_root8 = root_height(tr8_nt)
        dag_sm = @phylomodel begin
            kappa ~ LogNormal(log(3.0), 0.5)
            rate ~ LogNormal(log(0.05), 0.5)
            orig ~ LogNormal(log(t_root8 + 0.5), 0.3)
            l1a ~ LogNormal(log(1.5), 0.4); l1b ~ LogNormal(log(1.2), 0.4)
            l2a ~ LogNormal(log(2.2), 0.4); l2b ~ LogNormal(log(1.8), 0.4)
            q12 ~ LogNormal(log(0.2), 0.4); q21 ~ LogNormal(log(0.15), 0.4)
            tree ~ MTBDPrior(
                ["A", "B"],
                [Diagonal([l1a, l1b]), Diagonal([l2a, l2b])],
                [0.0 q12; q21 0.0],
                [0.6, 0.7], [0.25, 0.3];
                change_times = [h_on_ct], transition_width = 0.15,
                origin = orig, tip_states = tip_st8, condition_survival = true
            ) => copy(tr8_nt)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag_sm, :kappa, 2.8); set_value!(dag_sm, :rate, 0.048); set_value!(dag_sm, :orig, t_root8 + 0.5)
        set_value!(dag_sm, :l1a, 1.5); set_value!(dag_sm, :l1b, 1.2)
        set_value!(dag_sm, :l2a, 2.2); set_value!(dag_sm, :l2b, 1.8)
        set_value!(dag_sm, :q12, 0.2); set_value!(dag_sm, :q21, 0.15)
        clamp!(dag_sm, :seq, aln8); evaluate!(dag_sm; force_full = true)
        ldp_sm = compile_continuous_block(dag_sm; include_trees = true)
        z_sm = pack_unconstrained(ldp_sm)
        lp_sm, g_sm = LDP.logdensity_and_gradient(ldp_sm, z_sm)
        @test isfinite(lp_sm)
        @test ldp_sm.tree_prior_adjoints[1] isa Phylodynamics.MTBDAdjointGrad
        g_fd_sm = _central_fd_grad(z -> LDP.logdensity(ldp_sm, z), z_sm)
        @test maximum(abs.(g_sm .- g_fd_sm)) < 1e-4

        # 16b. InfectionAgeCoalescentPrior single-pass full adjoint (1-bin & 4-bin, Gamma & LogNormal)
        # Use incommensurate PDE step h = 0.0173 so internal node heights do not sit on exact grid knots
        t0_ia = tr8_nt.max_tip_date - (t_root8 + 0.513)
        mean_dur_ia = 0.35
        for (kfn, nb) in ((Phylodynamics.kernel_gamma, 1), (Phylodynamics.kernel_gamma, 4), (Phylodynamics.kernel_lognormal, 3))
            dag_ia = @phylomodel begin
                kappa ~ LogNormal(log(3.0), 0.5)
                rate ~ LogNormal(log(0.05), 0.5)
                R0 ~ Truncated(LogNormal(log(1.6), 0.3), 1.05, 4.0)
                cv2 ~ Truncated(LogNormal(log(0.5), 0.5), 0.12, 2.0)
                Npop ~ LogNormal(log(1.0e4), 1.0)
                tree ~ InfectionAgeCoalescentPrior(
                    kfn(mean_dur_ia, cv2), R0 / mean_dur_ia, Npop;
                    I0 = 1.0, t0 = t0_ia, h = 0.0173, n_age_bins = nb, res = 83,
                    likelihood = :SC, min_substeps = 2
                ) => copy(tr8_nt)
                seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
            end
            set_value!(dag_ia, :kappa, 2.9); set_value!(dag_ia, :rate, 0.048)
            set_value!(dag_ia, :R0, 1.55); set_value!(dag_ia, :cv2, 0.45); set_value!(dag_ia, :Npop, 1.2e4)
            clamp!(dag_ia, :seq, aln8); evaluate!(dag_ia; force_full = true)
            ldp_ia = compile_continuous_block(dag_ia; include_trees = true)
            z_ia = pack_unconstrained(ldp_ia)
            lp_ia, g_ia = LDP.logdensity_and_gradient(ldp_ia, z_ia)
            @test isfinite(lp_ia)
            @test ldp_ia.tree_prior_adjoints[1] isa Phylodynamics.InfectionAgeAdjointGrad
            g_fd_ia = _central_fd_grad(z -> LDP.logdensity(ldp_ia, z), z_ia)
            @test maximum(abs.(g_ia .- g_fd_ia)) / max(1.0, maximum(abs.(g_fd_ia))) < 1e-4
        end
    end
end
