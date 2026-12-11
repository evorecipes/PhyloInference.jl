#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ablation/run_lorentz_ablation.jl
# Controlled Ablation Study for Lorentz Hyperboloid Tree Representations:
#   - H1: Exact Hyperbolic-Guided Non-Local SPR (`LorentzSPROperator`)
#   - H2: Differentiable Lorentz Soft-Tree & STE ML (`fit_ml_lorentz_soft`, `fit_ml_lorentz_ste`)
#   - H3: Exact Auxiliary-Variable Lorentz-Coupled HMC (`LorentzBridgeHMCOperator`)
#
# Evaluates H1, H2, H3 individually and in combination under strict equal
# wall-clock budgets across:
#   Suite 1: multimodal12 (bimodal topology posterior — CladeRMS & TopoESS/s)
#   Suite 2: ucln20       (20-taxon relaxed clock — z-RMSE, CladeRMS & ESS/s)
#   Suite 3: ebov100      (100 real Ebola genomes — z-RMSE, tMRCA & ESS/s)
#   Suite 4: H2 ML        (multimodal12, sim32 GTR+G4, ebov100 HKY+G4)
#
# Run with: julia -t 8 --project=.worktrees/lorentz-combo benchmarks/ablation/run_lorentz_ablation.jl
# ==============================================================================

include(joinpath(@__DIR__, "suites.jl"))

const SEEDS = [101, 202, 303]

function extract_vecs_mm12(post::PhyloPosterior)
    return [
        Float64[root_height(t) for t in post.trees[:tree]],
        Float64.(post.params[:rate]),
        Float64.(post.params[:kappa]),
        Float64.(post.params[:Ne]),
    ]
end

function extract_vecs_ucln20(post::PhyloPosterior)
    return [
        Float64[root_height(t) for t in post.trees[:tree]],
        Float64.(post.params[:ucln_mean]),
        Float64.(post.params[:kappa]),
        Float64.(post.params[:Ne]),
    ]
end

function extract_vecs_ebov(post::PhyloPosterior, max_d::Float64)
    return [
        Float64[max_d - root_height(t) for t in post.trees[:tree]],
        Float64.(post.params[:rate]),
        Float64.(post.params[:kappa]),
        Float64.(post.params[:alpha]),
        Float64.(post.params[:Ne]),
    ]
end

function summarize_reps(reps, ref_means::Vector{Float64}, ref_sds::Vector{Float64})
    k = length(ref_means)
    z_rmses = [sqrt(mean(((r.means[i] - ref_means[i]) / ref_sds[i])^2 for r in reps)) for i in 1:k]
    return (
        z_rmse     = mean(z_rmses),
        sd_rel     = 100.0 * mean(sqrt(mean(((r.sds[i] - ref_sds[i]) / ref_sds[i])^2 for r in reps)) for i in 1:k),
        min_ess_s  = mean(r.min_ess_s for r in reps),
        med_ess_s  = mean(r.med_ess_s for r in reps),
        clade_rms  = mean(r.clade_rms for r in reps),
        topo_ess_s = mean(r.topo_ess_s for r in reps),
        steps_s    = mean(r.steps_s for r in reps),
        tmrca_d    = 365.25 * sqrt(mean((r.means[1] - ref_means[1])^2 for r in reps)),
        clk_err    = 100.0 * sqrt(mean(((r.means[2] - ref_means[2]) / ref_means[2])^2 for r in reps)),
    )
end

function run_suite_mm12()
    println("\n" * "="^118)
    println("SUITE 1: Multimodal 12-Taxon Topology Posterior (`multimodal12`, Equal 4.0 s × 3 seeds)")
    println("="^118)
    suite = load_suite_multimodal12()
    ref = deserialize(joinpath(ABL_DIR, "ref_multimodal12.jls"))

    # Warmup
    let
        d = build_multimodal12_dag(suite, MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, weight = 12.0))
        push!(ops, LorentzBridgeHMCOperator(:tree; dim = 3, step_size = 0.04, n_leapfrog = 4, weight = 4.0))
        run_timed_mcmc(d, ops; budget_s = 0.25, sample_every = 10, rng = MersenneTwister(1))
        sample_nrpt(d; n_chains = 4, n_rounds = 4, n_local = 10, burnin_rounds = 1, beta_min = 0.1, parallel = true, rng = MersenneTwister(1))
    end

    @printf("%-38s | %7s | %8s | %9s | %7s | %12s | %8s | %s\n",
            "Configuration (multimodal12, 4.0 s)", "z-RMSE", "CladeRMS", "TopoESS/s", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)

    configs = [
        ("Base (M1 Bactrian :MH)",              :base),
        ("H1-ctrl (Uniform SPR, beta=0.0)",     :h1_beta0),
        ("H1 (LorentzSPR, beta=2.5)",           :h1_beta25),
        ("H1 (LorentzSPR, beta=5.0)",           :h1_beta50),
        ("H3 (LorentzBridgeHMC, w=3)",          :h3),
        ("Combo H1 + H3",                       :h1_h3),
        ("M5 NRPT (4 chains)",                  :nrpt),
        ("Combo H1 + M5 NRPT (4 chains)",       :h1_nrpt),
    ]

    budget = 4.0
    for (lbl, mode) in configs
        reps = Any[]
        acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0_ns = time_ns()
            d = build_multimodal12_dag(suite, rng)
            if mode == :nrpt || mode == :h1_nrpt
                ops_fn = dg -> begin
                    os = default_operators(dg; continuous_sampler = :MH, proposal_kernel = :bactrian)
                    if mode == :h1_nrpt
                        push!(os, LorentzSPROperator(:tree, suite.aln, dg[:tree]; dim = 4, beta = 2.5, weight = 14.0, rng = MersenneTwister(sd)))
                    end
                    return os
                end
                # Calibrate rounds to fill 4.0 s cleanly
                t_p0 = time_ns()
                sample_nrpt(d; n_chains = 4, n_rounds = 20, n_local = 25, burnin_rounds = 4, beta_min = 0.10,
                            operators_fn = ops_fn, parallel = true, rng = MersenneTwister(sd + 1000))
                p_s = (time_ns() - t_p0) / 1e9
                n_r = clamp(round(Int, 20 * budget / max(p_s, 1e-3)), 80, 4000)
                t_run0 = time_ns()
                res = sample_nrpt(d; n_chains = 4, n_rounds = n_r, n_local = 25, burnin_rounds = round(Int, 0.25 * n_r),
                                  beta_min = 0.10, operators_fn = ops_fn, parallel = true, rng = MersenneTwister(sd))
                w = (time_ns() - t_run0) / 1e9
                post = res.posterior
                vecs = extract_vecs_mm12(post)
                es = safe_ess.(vecs)
                cm = compute_clade_metrics(TimeTree[t for t in post.trees[:tree]], ref.ref_cc, w)
                push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                             clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = (4 * n_r * 25) / w))
                acc_note = @sprintf("RT=%d", res.round_trips)
            else
                ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
                op_track = nothing
                if mode == :h1_beta0
                    op_track = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 0.0, weight = 14.0, rng = MersenneTwister(sd))
                    push!(ops, op_track)
                elseif mode == :h1_beta25
                    op_track = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, weight = 14.0, rng = MersenneTwister(sd))
                    push!(ops, op_track)
                elseif mode == :h1_beta50
                    op_track = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 5.0, weight = 14.0, rng = MersenneTwister(sd))
                    push!(ops, op_track)
                elseif mode == :h3
                    op_track = LorentzBridgeHMCOperator(:tree; dim = 3, sigma0 = 0.7, step_size = 0.04, n_leapfrog = 4, beta_jump = 1.5, weight = 3.0)
                    push!(ops, op_track)
                elseif mode == :h1_h3
                    op1 = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, weight = 14.0, rng = MersenneTwister(sd))
                    op_track = LorentzBridgeHMCOperator(:tree; dim = 3, sigma0 = 0.7, step_size = 0.04, n_leapfrog = 4, beta_jump = 1.5, weight = 3.0)
                    push!(ops, op1); push!(ops, op_track)
                end
                post, n_st, w = run_timed_mcmc(d, ops; budget_s = budget, burnin_frac = 0.25, sample_every = 25, rng = rng, start_time_ns = t0_ns)
                vecs = extract_vecs_mm12(post)
                es = safe_ess.(vecs)
                cm = compute_clade_metrics(TimeTree[t for t in post.trees[:tree]], ref.ref_cc, w)
                push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                             clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = n_st / w))
                if op_track isa LorentzSPROperator
                    acc_note = @sprintf("SPR=%.1f%%", 100.0 * acceptance_rate(op_track.stats))
                elseif op_track isa LorentzBridgeHMCOperator
                    acc_note = @sprintf("H=%.0f%%/J=%.1f%%",
                        100.0 * op_track.hmc_accepted / max(op_track.hmc_proposed, 1),
                        100.0 * op_track.jump_accepted / max(op_track.jump_proposed, 1))
                end
            end
        end
        s = summarize_reps(reps, ref.ref_means, ref.ref_sds)
        @printf("%-38s | %7.3f | %8.4f | %9.1f | %6.1f%% | %5.1f / %5.1f | %8.0f | %s\n",
                lbl, s.z_rmse, s.clade_rms, s.topo_ess_s, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

function run_suite_ucln20()
    println("\n" * "="^118)
    println("SUITE 2: 20-Taxon Relaxed Clock (`ucln20`, Equal 5.0 s × 3 seeds)")
    println("="^118)
    suite = load_suite_ucln20()
    ref = deserialize(joinpath(ABL_DIR, "ref_ucln20.jls"))

    @printf("%-38s | %7s | %8s | %9s | %7s | %12s | %8s | %s\n",
            "Configuration (ucln20, 5.0 s)", "z-RMSE", "CladeRMS", "TopoESS/s", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)

    configs = [
        ("Base (M1 Bactrian + Coord)",          :base),
        ("H1-ctrl (Uniform SPR, beta=0.0)",     :h1_beta0),
        ("H1 (LorentzSPR, beta=2.5)",           :h1_beta25),
        ("H3 (LorentzBridgeHMC, w=2)",          :h3),
        ("Combo H1 + H3",                       :h1_h3),
    ]
    budget = 5.0
    for (lbl, mode) in configs
        reps = Any[]
        acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0_ns = time_ns()
            d = build_ucln20_dag(suite, rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op_track = nothing
            if mode == :h1_beta0
                op_track = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 0.0, weight = 12.0, rng = MersenneTwister(sd))
                push!(ops, op_track)
            elseif mode == :h1_beta25
                op_track = LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, weight = 12.0, rng = MersenneTwister(sd))
                push!(ops, op_track)
            elseif mode == :h3
                op_track = LorentzBridgeHMCOperator(:tree; dim = 3, sigma0 = 0.7, step_size = 0.03, n_leapfrog = 3, beta_jump = 1.5, weight = 2.0)
                push!(ops, op_track)
            elseif mode == :h1_h3
                push!(ops, LorentzSPROperator(:tree, suite.aln, d[:tree]; dim = 4, beta = 2.5, weight = 12.0, rng = MersenneTwister(sd)))
                op_track = LorentzBridgeHMCOperator(:tree; dim = 3, sigma0 = 0.7, step_size = 0.03, n_leapfrog = 3, beta_jump = 1.5, weight = 2.0)
                push!(ops, op_track)
            end
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = budget, burnin_frac = 0.25, sample_every = 25, rng = rng, start_time_ns = t0_ns)
            vecs = extract_vecs_ucln20(post)
            es = safe_ess.(vecs)
            cm = compute_clade_metrics(TimeTree[t for t in post.trees[:tree]], ref.ref_cc, w)
            push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                         clade_rms = cm.clade_rmse, topo_ess_s = cm.topo_ess_s, steps_s = n_st / w))
            if op_track isa LorentzSPROperator
                acc_note = @sprintf("SPR=%.1f%%", 100.0 * acceptance_rate(op_track.stats))
            elseif op_track isa LorentzBridgeHMCOperator
                acc_note = @sprintf("H=%.0f%%/J=%.1f%%",
                    100.0 * op_track.hmc_accepted / max(op_track.hmc_proposed, 1),
                    100.0 * op_track.jump_accepted / max(op_track.jump_proposed, 1))
            end
        end
        s = summarize_reps(reps, ref.ref_means, ref.ref_sds)
        @printf("%-38s | %7.3f | %8.4f | %9.1f | %6.1f%% | %5.1f / %5.1f | %8.0f | %s\n",
                lbl, s.z_rmse, s.clade_rms, s.topo_ess_s, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

function run_suite_ebov100()
    println("\n" * "="^118)
    println("SUITE 3: 100 Real West African Ebola Genomes (`ebov100`, Equal 8.0 s × 3 seeds, 8t, AdaptPlace+Date init)")
    println("="^118)
    suite = load_suite_ebov100()
    # Replace UPGMA init with our promoted R3 AdaptPlace+Date init
    aln100 = suite.aln; dates100 = suite.dates; max_d = suite.max_date; emp100 = suite.emp_pi

    function make_ebov_dag(rng; backend = NativeBackend(threaded = true))
        tr0 = date_unrooted_tree(adaptive_placement_tree(aln100; rng = rng), dates100)
        k0 = clamp(exp(2.0 + 0.3 * randn(rng)), 2.0, 30.0)
        a0 = clamp(0.5 * exp(0.3 * randn(rng)), 0.05, 2.0)
        r0 = clamp(0.0012 * exp(0.3 * randn(rng)), 3e-4, 4e-3)
        n0 = clamp(1.5 * exp(0.3 * randn(rng)), 0.3, 10.0)
        sc = clamp(exp(0.15 * randn(rng)), 0.8, 1.3)
        for u in postorder_nodes(tr0)
            is_tip(tr0, u) && continue
            tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
                maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.005)
        end
        sync_branch_lengths!(tr0)
        dag = ModelDAG()
        add_constant!(dag, :pi, emp100)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init = k0)
        add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init = a0)
        add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.0012), 0.75); init = r0)
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(1.5), 1.0); init = n0)
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = tr0)
        add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
            d -> PhyloCTMC(d[:tree], d[:Q]; rate_model = d[:rhas], clock = d[:clock], backend = backend))
        clamp!(dag, :seq, aln100)
        return dag
    end

    # Warmup
    let
        d = make_ebov_dag(MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
        push!(ops, LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, weight = 15.0))
        run_timed_mcmc(d, ops; budget_s = 0.4, sample_every = 50, rng = MersenneTwister(1))
    end

    @printf("%-40s | %7s | %8s | %7s | %7s | %12s | %8s | %s\n",
            "Configuration (ebov100, 8.0 s)", "z-RMSE", "tMRCA", "ClkErr", "SD Rel", "Min/Med ESS/s", "Steps/s", "Op Acc%")
    println("-"^118)

    budget = 8.0
    for (lbl, mode) in [
        ("Base (M1 + Native 8t)",              :base),
        ("H1-ctrl (Uniform SPR, beta=0.0)",    :h1_b0),
        ("H1 (LorentzSPR, beta=2.5, w=15)",    :h1_b25),
        ("H1 (LorentzSPR, beta=6.0, w=15)",    :h1_b60),
        ("H3 (LorentzBridgeHMC, w=1)",         :h3),
    ]
        reps = Any[]
        acc_note = "-"
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0_ns = time_ns()
            d = make_ebov_dag(rng)
            ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian)
            op_track = nothing
            if mode == :h1_b0
                op_track = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 0.0, weight = 15.0, rng = MersenneTwister(sd))
                push!(ops, op_track)
            elseif mode == :h1_b25
                op_track = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 2.5, weight = 15.0, rng = MersenneTwister(sd))
                push!(ops, op_track)
            elseif mode == :h1_b60
                op_track = LorentzSPROperator(:tree, aln100, d[:tree]; dim = 4, beta = 6.0, weight = 15.0, rng = MersenneTwister(sd))
                push!(ops, op_track)
            elseif mode == :h3
                op_track = LorentzBridgeHMCOperator(:tree; dim = 3, sigma0 = 0.5, step_size = 0.015, n_leapfrog = 3, beta_jump = 1.5, weight = 1.0)
                push!(ops, op_track)
            end
            post, n_st, w = run_timed_mcmc(d, ops; budget_s = budget, burnin_frac = 0.30, sample_every = 150, rng = rng, start_time_ns = t0_ns)
            vecs = extract_vecs_ebov(post, max_d)
            es = safe_ess.(vecs)
            push!(reps, (means = mean.(vecs), sds = std.(vecs), min_ess_s = minimum(es) / w, med_ess_s = median(es) / w,
                         clade_rms = 0.0, topo_ess_s = 0.0, steps_s = n_st / w))
            if op_track isa LorentzSPROperator
                acc_note = @sprintf("SPR=%.1f%%", 100.0 * acceptance_rate(op_track.stats))
            elseif op_track isa LorentzBridgeHMCOperator
                acc_note = @sprintf("H=%.0f%%/J=%.1f%%",
                    100.0 * op_track.hmc_accepted / max(op_track.hmc_proposed, 1),
                    100.0 * op_track.jump_accepted / max(op_track.jump_proposed, 1))
            end
        end
        s = summarize_reps(reps, suite.ref_means, suite.ref_sds)
        @printf("%-40s | %7.3f | %6.1f d | %6.2f%% | %6.1f%% | %5.2f / %5.2f | %8.0f | %s\n",
                lbl, s.z_rmse, s.tmrca_d, s.clk_err, s.sd_rel, s.min_ess_s, s.med_ess_s, s.steps_s, acc_note)
    end
end

function run_suite_h2_ml()
    println("\n" * "="^118)
    println("SUITE 4: Experiment H2 — Differentiable Lorentz ML (`fit_ml_lorentz_soft` & `fit_ml_lorentz_ste`) vs `fit_ml`")
    println("="^118)
    @printf("%-22s | %-34s | %8s | %12s | %6s\n", "Dataset", "ML Method", "Wall (s)", "Final logL", "RF")
    println("-"^95)

    # 1. multimodal12 (hard bimodal 12t)
    s_mm = load_suite_multimodal12()
    Q_mm = HKY85(3.0, s_mm.emp_pi)
    function run_std_ml(aln, Q, rm; dir = nothing)
        tr0 = neighbor_joining(aln)
        dag = ModelDAG()
        add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(; branch_prior = nothing); init = tr0)
        add_stochastic!(dag, :seq, [:tree], d -> PhyloCTMC(d[:tree], Q; rate_model = rm, clock = NoClock()))
        clamp!(dag, :seq, aln)
        t0 = time_ns()
        res = fit_ml(dag; optimize_topology = true, use_directional = dir, max_rounds = 15, max_lbfgs_iters = 60)
        return (tree = res.dag[:tree], ll = loglikelihood(res.dag), wall = (time_ns() - t0) / 1e9)
    end
    # Warmup
    run_std_ml(s_mm.aln, Q_mm, UniformRates())
    fit_ml_lorentz_soft(s_mm.aln, Q_mm, UniformRates(); dim = 4, tau_schedule = (0.4,), max_iters_per_tau = 5, polish_ml = false)
    fit_ml_lorentz_ste(s_mm.aln, Q_mm, UniformRates(); dim = 4, n_steps = 5, polish_ml = false)

    r_std = run_std_ml(s_mm.aln, Q_mm, UniformRates())
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "multimodal12 (12t)", "Standard fit_ml (NJ + Adjoint)", r_std.wall, r_std.ll, "-")
    t0 = time_ns(); r_s0 = fit_ml_lorentz_soft(s_mm.aln, Q_mm, UniformRates(); dim = 4, tau_schedule = (0.5, 0.15, 0.05), max_iters_per_tau = 20, polish_ml = false); w_s0 = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "multimodal12 (12t)", "H2 fit_ml_lorentz_soft (no polish)", w_s0, r_s0.loglikelihood, "-")
    t0 = time_ns(); r_sp = fit_ml_lorentz_soft(s_mm.aln, Q_mm, UniformRates(); dim = 4, tau_schedule = (0.5, 0.15, 0.05), max_iters_per_tau = 20, polish_ml = true); w_sp = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "multimodal12 (12t)", "H2 fit_ml_lorentz_soft (+polish)", w_sp, r_sp.loglikelihood, "-")
    t0 = time_ns(); r_e0 = fit_ml_lorentz_ste(s_mm.aln, Q_mm, UniformRates(); dim = 4, n_steps = 30, lr = 0.08, polish_ml = false); w_e0 = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "multimodal12 (12t)", "H2 fit_ml_lorentz_ste (no polish)", w_e0, r_e0.loglikelihood, "-")
    t0 = time_ns(); r_ep = fit_ml_lorentz_ste(s_mm.aln, Q_mm, UniformRates(); dim = 4, n_steps = 30, lr = 0.08, polish_ml = true); w_ep = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "multimodal12 (12t)", "H2 fit_ml_lorentz_ste (+polish)", w_ep, r_ep.loglikelihood, "-")

    # 2. sim32 (32 taxa × 2,000 bp GTR+G4)
    rng32 = MersenneTwister(3232)
    tr32 = _simulate_coalescent_tree(32, collect(range(2020.0, 2024.0; length = 32)), 2.0, rng32)
    Q32 = GTR([1.0, 4.0, 1.5, 0.8, 5.0, 1.0], [0.3, 0.2, 0.2, 0.3])
    rm32 = DiscreteGamma(0.6, 4)
    aln32 = simulate_alignment(tr32, Q32, 2000; rate_model = rm32, clock = StrictClock(0.05), rng = rng32)
    r32_std = run_std_ml(aln32, Q32, rm32)
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6d\n", "sim32 (GTR+G4, 2kb)", "Standard fit_ml (NJ + Adjoint)", r32_std.wall, r32_std.ll, rf_distance(r32_std.tree, tr32))
    t0 = time_ns(); r32_e0 = fit_ml_lorentz_ste(aln32, Q32, rm32; dim = 6, n_steps = 25, lr = 0.06, polish_ml = false); w32_e0 = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6d\n", "sim32 (GTR+G4, 2kb)", "H2 fit_ml_lorentz_ste (no polish)", w32_e0, r32_e0.loglikelihood, rf_distance(r32_e0.tree, tr32))
    t0 = time_ns(); r32_ep = fit_ml_lorentz_ste(aln32, Q32, rm32; dim = 6, n_steps = 25, lr = 0.06, polish_ml = true); w32_ep = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6d\n", "sim32 (GTR+G4, 2kb)", "H2 fit_ml_lorentz_ste (+polish)", w32_ep, r32_ep.loglikelihood, rf_distance(r32_ep.tree, tr32))

    # 3. ebov100 (100 Ebola genomes HKY85+G4)
    s_eb = load_suite_ebov100()
    Q_eb = HKY85(10.0, s_eb.emp_pi)
    rm_eb = DiscreteGamma(0.5, 4)
    r_eb_dir = run_std_ml(s_eb.aln, Q_eb, rm_eb; dir = true)
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "ebov100 (HKY+G4)", "fit_ml (R2 Directional Newton)", r_eb_dir.wall, r_eb_dir.ll, "-")
    t0 = time_ns(); r_eb_e0 = fit_ml_lorentz_ste(s_eb.aln, Q_eb, rm_eb; dim = 6, n_steps = 20, lr = 0.06, polish_ml = false); w_eb_e0 = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "ebov100 (HKY+G4)", "H2 fit_ml_lorentz_ste (no polish)", w_eb_e0, r_eb_e0.loglikelihood, "-")
    t0 = time_ns(); r_eb_ep = fit_ml_lorentz_ste(s_eb.aln, Q_eb, rm_eb; dim = 6, n_steps = 20, lr = 0.06, polish_ml = true); w_eb_ep = (time_ns() - t0) / 1e9
    @printf("%-22s | %-34s | %7.3fs | %12.3f | %6s\n", "ebov100 (HKY+G4)", "H2 fit_ml_lorentz_ste (+polish)", w_eb_ep, r_eb_ep.loglikelihood, "-")
end

function main()
    println("="^118)
    println("LORENTZ HYPERBOLOID TREE REPRESENTATIONS ABLATION STUDY (H1: LorentzSPR | H2: Diff-ML | H3: Bridge-HMC)")
    println("Julia Threads = $(Threads.nthreads()) | 3 Independent Seeds per MCMC Configuration")
    println("="^118)
    run_suite_mm12()
    run_suite_ucln20()
    run_suite_ebov100()
    run_suite_h2_ml()
end

main()
