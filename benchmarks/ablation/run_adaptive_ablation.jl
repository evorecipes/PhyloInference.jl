#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ablation/run_adaptive_ablation.jl
# Controlled Isolated & Combined Ablation Benchmark for Adaptive Tree
# Reconstruction Mechanisms R1, R2, and R3:
#   - R1: Exact Per-Node Site-Repeat Compression (ExactRepeatBackend)
#   - R2: O(1) Directional 4-Subtree Local Likelihood + Newton ML & Path-Only LB
#   - R3: BitPackedDNA + SparseDistanceOracle + AdaptivePlacement + LandmarkSpectral
#   - Combined: R1 + R2 + R3 end-to-end on real 100- & 1,610-genome Ebola!
#
# Run with:
#   julia -t 8 --project=.worktrees/adaptive-combo benchmarks/ablation/run_adaptive_ablation.jl
# ==============================================================================

include(joinpath(@__DIR__, "suites.jl"))

const SEEDS = [101, 202, 303]

function summarize_scalar_metrics(vecs::Vector{Vector{Float64}}, ref_means::Vector{Float64}, ref_sds::Vector{Float64}, wall_s::Float64)
    z_errs = [(mean(v) - m) / s for (v, m, s) in zip(vecs, ref_means, ref_sds)]
    sd_errs = [abs(std(v) - s) / s for (v, s) in zip(vecs, ref_sds)]
    ess_s = [safe_ess(v) / max(wall_s, 1e-6) for v in vecs]
    return (
        z_rmse = sqrt(mean(z * z for z in z_errs)),
        z_errs = z_errs,
        sd_rel = mean(sd_errs),
        min_ess_s = minimum(ess_s),
        med_ess_s = median(ess_s),
        ess_s = ess_s
    )
end

function extract_ebov_vecs(post::PhyloPosterior, suite; collapsed_prior = nothing)
    trees = TimeTree[t for t in post.trees[:tree]]
    tmrca = suite.max_date .- root_height.(trees)
    rate = Float64.(post.params[:rate])
    kappa = Float64.(post.params[:kappa])
    alpha = Float64.(post.params[:alpha])
    ne = if collapsed_prior !== nothing
        rb = rao_blackwell_Ne_summary(collapsed_prior, trees; rng=MersenneTwister(999))
        rb.draws
    else
        Float64.(post.params[:Ne])
    end
    return [tmrca, rate, kappa, alpha, ne]
end

function get_or_build_ebov_ig_ref(suite)
    ref_path = joinpath(ABL_DIR, "ref_ebov100_ig.jls")
    isfile(ref_path) && return deserialize(ref_path)
    d = build_ebov100_dag(suite, MersenneTwister(9001); ne_prior=:collapsed, ig_alpha=2.0, ig_beta=3.0)
    ops = default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian)
    post = sample_mcmc(d; n_iter=180_000, burnin=45_000, thin=90, operators=ops, rng=MersenneTwister(9001))
    cp = CollapsedConstantCoalescentPrior(2.0, 3.0)
    vecs = extract_ebov_vecs(post, suite; collapsed_prior=cp)
    ref = (ref_means = [mean(v) for v in vecs], ref_sds = [std(v) for v in vecs])
    serialize(ref_path, ref)
    return ref
end

function read_nexus_tree_str(path::String)
    for l in eachline(path)
        s = strip(l)
        if startswith(lowercase(s), "tree ")
            eq = findfirst(==('='), s)
            raw = strip(s[(eq + 1):end])
            clean = replace(raw, r"\[[^\]]*\]" => "")
            clean = replace(clean, "'" => "")
            return strip(clean)
        end
    end
    error("No tree line found in $path")
end

function load_ebov1610_mcc(aln1610::SiteAlignment)
    nwk = read_nexus_tree_str(joinpath(EBOV_DIR, "Makona_1610.MCC.tree"))
    dates = Dict(l => parse_ebov_date(l) for l in aln1610.taxa)
    tt = read_newick(nwk; rooted=true, tip_dates=dates)
    return tt
end

# ------------------------------------------------------------------------------
# Experiment R1: Exact Per-Node Site-Repeat Pruning (Microbench + End-to-End MCMC)
# ------------------------------------------------------------------------------

function bench_r1_site_repeats()
    println("\n" * "="^116)
    println("EXPERIMENT R1: Exact Per-Node Site-Repeat Pruning (ExactRepeatBackend vs NativeBackend vs BeagleBackend) | Threads = $(Threads.nthreads())")
    println("="^116)

    # Load real 1,610-genome Ebola + 100-genome Ebola + synthetic 64t DNA & 32t AA
    aln1610 = read_fasta(joinpath(EBOV_DIR, "Makona_1610.fasta"), DNAAlphabet())
    mcc1610 = load_ebov1610_mcc(aln1610)
    # Sync MCC tip dates / heights cleanly
    emp1610 = empirical_frequencies(aln1610; pseudocount=0.0)
    Q1610 = HKY85(12.0, emp1610)
    rhas4 = DiscreteGamma(0.15, 4)
    clk1610 = StrictClock(0.001)

    suite100 = load_suite_ebov100()
    Q100 = HKY85(12.0, suite100.emp_pi)

    rng = MersenneTwister(42)
    # 64t DNA (moderate divergence)
    taxa64 = ["T$i" for i in 1:64]
    function bal_tt(ids, depth)
        length(ids) == 1 && return "$(ids[1]):$(round(0.05 * depth, digits=4))"
        m = div(length(ids), 2)
        return "($(bal_tt(ids[1:m], depth-1)),$(bal_tt(ids[(m+1):end], depth-1))):0.05"
    end
    tr64 = read_newick("($(bal_tt(taxa64[1:32], 6)),$(bal_tt(taxa64[33:64], 6)));"; rooted=true)
    aln64 = simulate_alignment(tr64, HKY85(4.0, [0.3, 0.2, 0.2, 0.3]), 1500; rate_model=DiscreteGamma(0.5, 4), clock=StrictClock(0.3), rng=rng)
    Q64 = HKY85(4.0, [0.3, 0.2, 0.2, 0.3])

    # 32t AA (WAG + G4)
    taxa32 = ["A$i" for i in 1:32]
    tr32 = read_newick("($(bal_tt(taxa32[1:16], 5)),$(bal_tt(taxa32[17:32], 5)));"; rooted=true)
    aln32 = simulate_alignment(tr32, WAG(), 600; rate_model=DiscreteGamma(0.6, 4), clock=StrictClock(0.35), rng=rng)

    datasets = [
        ("Ebola 1,610t × 18,996bp (7,930 pat)", aln1610, mcc1610, Q1610, rhas4, clk1610, 5, 30),
        ("Ebola   100t × 18,996bp (  463 pat)", suite100.aln, suite100.init_tree, Q100, rhas4, clk1610, 20, 100),
        ("Sim DNA  64t ×  1,500bp",            aln64, tr64, Q64, DiscreteGamma(0.5, 4), StrictClock(0.3), 20, 100),
        ("Sim AA   32t ×    600aa (WAG+G4)",   aln32, tr32, WAG(), DiscreteGamma(0.6, 4), StrictClock(0.35), 10, 60),
    ]

    println("\n--- R1.1 Pure Pruning Speed (Full vs Fixed-Topo vs 1-Node Dirty) ---")
    @printf("%-36s | %5s | %9s | %9s | %9s | %9s | %12s | %12s | %7s\n",
        "Dataset", "Comp×", "Nat-8t F", "Rep-8t F", "Nat-1t F", "Rep-1t F", "1N 8t(N/R)", "1N 1t(N/R)", "MaxDiff")
    println("-"^116)

    for (label, aln, tr_in, Q, rm, clk, nfull, n1n) in datasets
        tr = copy(tr_in)
        c_nat8 = TreeLikelihoodCache(aln, tr, Q, rm; threaded=true)
        c_nat1 = TreeLikelihoodCache(aln, tr, Q, rm; threaded=false)
        c_rep8 = SiteRepeatLikelihoodCache(aln, tr, Q, rm; threaded=true)
        c_rep1 = SiteRepeatLikelihoodCache(aln, tr, Q, rm; threaded=false)

        # Warmup + exact parity check
        ll_n = tree_loglikelihood!(c_nat8, tr, Q, rm, clk; force_full=true)
        ll_r = tree_loglikelihood!(c_rep8, tr, Q, rm, clk; force_full=true)
        tree_loglikelihood!(c_nat1, tr, Q, rm, clk; force_full=true)
        tree_loglikelihood!(c_rep1, tr, Q, rm, clk; force_full=true)
        diff = abs(ll_n - ll_r)
        comp = repeat_compression_stats(c_rep8).ratio

        # Full fixed-topology re-evaluation (models/scales changing, repeat map already cached!)
        t_n8 = (@elapsed for _ in 1:nfull; tree_loglikelihood!(c_nat8, tr, Q, rm, clk; force_full=true); end) / nfull * 1000
        t_r8 = (@elapsed for _ in 1:nfull; tree_loglikelihood!(c_rep8, tr, Q, rm, clk; force_full=true); end) / nfull * 1000
        t_n1 = (@elapsed for _ in 1:nfull; tree_loglikelihood!(c_nat1, tr, Q, rm, clk; force_full=true); end) / nfull * 1000
        t_r1 = (@elapsed for _ in 1:nfull; tree_loglikelihood!(c_rep1, tr, Q, rm, clk; force_full=true); end) / nfull * 1000

        # 1-node dirty move (typical non-root internal node mid-tree)
        u_test = ntips(tr) + max(2, div(ninternal(tr), 2))
        t_n8_1n = (@elapsed for _ in 1:n1n
            mark_dirty_to_root!(tr, u_test)
            tree_loglikelihood!(c_nat8, tr, Q, rm, clk; force_full=false)
        end) / n1n * 1000
        t_r8_1n = (@elapsed for _ in 1:n1n
            mark_dirty_to_root!(tr, u_test)
            tree_loglikelihood!(c_rep8, tr, Q, rm, clk; force_full=false)
        end) / n1n * 1000
        t_n1_1n = (@elapsed for _ in 1:n1n
            mark_dirty_to_root!(tr, u_test)
            tree_loglikelihood!(c_nat1, tr, Q, rm, clk; force_full=false)
        end) / n1n * 1000
        t_r1_1n = (@elapsed for _ in 1:n1n
            mark_dirty_to_root!(tr, u_test)
            tree_loglikelihood!(c_rep1, tr, Q, rm, clk; force_full=false)
        end) / n1n * 1000

        @printf("%-36s | %4.1f× | %7.2fms | %7.2fms | %7.2fms | %7.2fms | %6.3f/%5.3f | %6.3f/%5.3f | %7.1e\n",
            label, comp, t_n8, t_r8, t_n1, t_r1, t_n8_1n, t_r8_1n, t_n1_1n, t_r1_1n, diff)
    end

    # R1.2 End-to-End 1,610-Genome Ebola MCMC Throughput (2,000 states, Native 8t vs ExactRepeat 8t & 1t)
    println("\n--- R1.2 Full 1,610-Genome Ebola End-to-End MCMC Throughput (2,000 states, :MH + Bactrian) ---")
    function build_1610_dag(backend)
        dag = ModelDAG()
        add_constant!(dag, :pi, emp1610)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init=12.0)
        add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init=0.15)
        add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.001), 0.75); init=0.001)
        add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(2.0), 1.0); init=2.0)
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=copy(mcc1610))
        add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
            d -> PhyloCTMC(d[:tree], d[:Q]; rate_model=d[:rhas], clock=d[:clock], backend=backend))
        clamp!(dag, :seq, aln1610)
        return dag
    end

    for (bname, bobj) in [
        ("NativeBackend (8t)",      NativeBackend(threaded=true)),
        ("ExactRepeatBackend (8t)", ExactRepeatBackend(threaded=true)),
        ("NativeBackend (1t)",      NativeBackend(threaded=false)),
        ("ExactRepeatBackend (1t)", ExactRepeatBackend(threaded=false)),
    ]
        d = build_1610_dag(bobj)
        # Warmup 50 steps
        sample_mcmc(d; n_iter=50, burnin=10, thin=10, continuous_sampler=:MH, rng=MersenneTwister(1))
        d2 = build_1610_dag(bobj)
        t_el = @elapsed sample_mcmc(d2; n_iter=2000, burnin=200, thin=50, continuous_sampler=:MH, rng=MersenneTwister(42))
        sps = 2000.0 / t_el
        hrs_1m = 1e6 / sps / 3600.0
        @printf("  %-26s : %6.2f s | %7.1f states/s | %5.2f hrs / 1M states\n", bname, t_el, sps, hrs_1m)
    end
end

# ------------------------------------------------------------------------------
# Experiment R2: Directional 4-Subtree Local Likelihood (fit_ml & MCMC M3b)
# ------------------------------------------------------------------------------

function bench_r2_directional()
    println("\n" * "="^116)
    println("EXPERIMENT R2: O(1) Directional 4-Subtree Local Likelihood & Newton Optimization | Threads = $(Threads.nthreads())")
    println("="^116)

    rng = MersenneTwister(2201)
    function rand_unrooted(n, rng)
        taxa = ["T$i" for i in 1:n]
        function rec(ids)
            length(ids) == 1 && return "$(ids[1]):$(round(0.02 + 0.06*rand(rng), digits=4))"
            m = div(length(ids), 2)
            return "($(rec(ids[1:m])),$(rec(ids[(m+1):end]))):$(round(0.02 + 0.05*rand(rng), digits=4))"
        end
        a = div(n, 3); b = div(2*n, 3)
        return read_newick("($(rec(taxa[1:a])),$(rec(taxa[(a+1):b])),$(rec(taxa[(b+1):n])));"; rooted=false)
    end

    # R2.1 fit_ml head-to-head: Baseline (L-BFGS + root-pruned NNI) vs Directional (Newton + O(1) 4-subtree NNI)
    println("\n--- R2.1 fit_ml Speed & Accuracy (Baseline vs R2 Directional) ---")
    @printf("%-32s | %9s | %9s | %7s | %11s | %11s | %6s | %6s\n",
        "ML Benchmark", "Base Wall", "Dir Wall", "Speedup", "Base logL", "Dir logL", "BaseRF", "DirRF")
    println("-"^116)

    ml_cases = [
        ("32t DNA GTR+G4 (1,000 bp)", 32, 1000, :gtr),
        ("64t DNA HKY85+G4 (1,000 bp)", 64, 1000, :hky),
    ]
    for (label, n, L, mod) in ml_cases
        tr_true = rand_unrooted(n, rng)
        Q_true = mod == :gtr ? GTR([1.0, 4.0, 1.2, 0.8, 5.0, 1.0], [0.28, 0.22, 0.22, 0.28]) : HKY85(4.5, [0.3, 0.2, 0.2, 0.3])
        aln = simulate_alignment(tr_true, Q_true, L; rate_model=DiscreteGamma(0.6, 4), rng=rng)
        tr_init = neighbor_joining(aln)
        emp = empirical_frequencies(aln)

        function mk_dag()
            dag = ModelDAG()
            if mod == :gtr
                add_stochastic!(dag, :rates, Symbol[], _ -> Dirichlet(ones(6)); init=fill(1.0/6, 6))
                add_stochastic!(dag, :pi, Symbol[], _ -> Dirichlet(ones(4)); init=copy(emp))
                add_deterministic!(dag, :Q, [:rates, :pi], d -> GTR(d[:rates], d[:pi]))
            else
                add_constant!(dag, :pi, emp)
                add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(log(3.0), 1.0); init=2.5)
                add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
            end
            add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init=1.0)
            add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
            add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(branch_prior=nothing); init=copy(tr_init))
            add_stochastic!(dag, :seq, [:tree, :Q, :rhas], d -> PhyloCTMC(d[:tree], d[:Q]; rate_model=d[:rhas]))
            clamp!(dag, :seq, aln)
            return dag
        end

        # Warmup
        fit_ml(mk_dag(); use_directional=false, max_rounds=1, max_lbfgs_iters=5)
        fit_ml(mk_dag(); use_directional=true, max_rounds=1, max_lbfgs_iters=5)

        t_b = @elapsed rb = fit_ml(mk_dag(); use_directional=false, max_rounds=6)
        t_d = @elapsed rd = fit_ml(mk_dag(); use_directional=true, max_rounds=6)
        @printf("%-32s | %7.3f s | %7.3f s | %6.2f× | %11.2f | %11.2f | %6d | %6d\n",
            label, t_b, t_d, t_b / t_d, rb.loglikelihood, rd.loglikelihood,
            rf_distance(rb.trees[:tree], tr_true), rf_distance(rd.trees[:tree], tr_true))
    end

    # Real 100-genome Ebola unrooted ML!
    suite100 = load_suite_ebov100()
    tr_nj100 = neighbor_joining(bitpacked_distance_matrix(suite100.aln; model=:jc69), suite100.aln.taxa)
    function mk_ebov_ml()
        dag = ModelDAG()
        add_constant!(dag, :pi, suite100.emp_pi)
        add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init=10.0)
        add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init=0.3)
        add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
        add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
        add_stochastic!(dag, :tree, Symbol[], _ -> UniformTreePrior(branch_prior=nothing); init=copy(tr_nj100))
        add_stochastic!(dag, :seq, [:tree, :Q, :rhas], d -> PhyloCTMC(d[:tree], d[:Q]; rate_model=d[:rhas]))
        clamp!(dag, :seq, suite100.aln)
        return dag
    end
    t_b100 = @elapsed rb100 = fit_ml(mk_ebov_ml(); use_directional=false, max_rounds=5)
    t_d100 = @elapsed rd100 = fit_ml(mk_ebov_ml(); use_directional=true, max_rounds=5)
    @printf("%-32s | %7.3f s | %7.3f s | %6.2f× | %11.2f | %11.2f | %6s | %6s\n",
        "100 Ebola HKY85+G4 (18,996 bp)", t_b100, t_d100, t_b100 / t_d100, rb100.loglikelihood, rd100.loglikelihood, "-", "-")

    # R2.2 Path-Only Directional InformedNarrowExchange(:exact_local) vs Old Rollback in MCMC (100 Ebola genomes, 8s × 3 seeds)
    println("\n--- R2.2 MCMC Locally Balanced Narrow Exchange: Generic Rollback vs R2 Path-Only Directional (100 Ebola, 8.0s × 3 seeds) ---")
    @printf("%-34s | %7s | %8s | %7s | %8s | %8s | %8s\n",
        "Configuration", "z-RMSE", "tMRCA(d)", "SD Rel%", "MinESS/s", "MedESS/s", "Steps/s")
    println("-"^95)

    for (label, mode) in [
        ("M1 Bactrian (Standard Narrow)", :std_narrow),
        ("M1 + M3b (Old Rollback LB)",    :lb_old),
        ("M1 + M3b (R2 Directional LB)",  :lb_dir),
    ]
        zl = Float64[]; tml = Float64[]; sdl = Float64[]; mine = Float64[]; mede = Float64[]; spsl = Float64[]
        for seed in SEEDS
            r = MersenneTwister(seed)
            d = build_ebov100_dag(suite100, r)
            ops = if mode == :std_narrow
                default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=false)
            elseif mode == :lb_old
                o = default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local)
                for op in o; op isa InformedNarrowExchangeOperator && (op.use_directional = false); end
                o
            else
                default_operators(d; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=true, lb_surrogate=:exact_local)
            end
            post, st, ws = run_timed_mcmc(d, ops; budget_s=8.0, sample_every=40, rng=r)
            vecs = extract_ebov_vecs(post, suite100)
            sm = summarize_scalar_metrics(vecs, suite100.ref_means, suite100.ref_sds, ws)
            push!(zl, sm.z_rmse); push!(tml, abs(mean(vecs[1]) - suite100.ref_means[1]) * 365.25)
            push!(sdl, 100 * sm.sd_rel); push!(mine, sm.min_ess_s); push!(mede, sm.med_ess_s); push!(spsl, st / ws)
        end
        @printf("%-34s | %7.3f | %6.1f d | %6.1f%% | %8.2f | %8.2f | %8.0f\n",
            label, mean(zl), mean(tml), mean(sdl), mean(mine), mean(mede), mean(spsl))
    end
end

# ------------------------------------------------------------------------------
# Experiment R3: BitPacked DNA + Sparse Adaptive Placement + Landmark Spectral
#                AND Combined R1 + R2 + R3 End-to-End Ebola MCMC Ablation!
# ------------------------------------------------------------------------------

function bench_r3_sparse_and_combined()
    println("\n" * "="^116)
    println("EXPERIMENT R3: BitPacked DNA, Sparse Adaptive Placement & Landmark Spectral Initializers | Threads = $(Threads.nthreads())")
    println("="^116)

    # R3.1 Scaling & Accuracy on 100 Ebola, 1,610 Ebola, and 1,000 simulated taxa
    aln1610 = read_fasta(joinpath(EBOV_DIR, "Makona_1610.fasta"), DNAAlphabet())
    mcc1610 = load_ebov1610_mcc(aln1610)
    # Convert MCC TimeTree to UnrootedTree splits via bipartitions for RF comparison
    suite100 = load_suite_ebov100()

    # Simulated 500-taxon DNA alignment (2,000 bp) with known exact ground truth!
    rng_s = MersenneTwister(3301)
    n_sim = 500
    taxa_s = [@sprintf("S%04d", i) for i in 1:n_sim]
    function bal_unr(ids, rng)
        length(ids) == 1 && return "$(ids[1]):$(round(0.015 + 0.03*rand(rng), digits=4))"
        m = div(length(ids), 2)
        return "($(bal_unr(ids[1:m], rng)),$(bal_unr(ids[(m+1):end], rng))):$(round(0.015 + 0.025*rand(rng), digits=4))"
    end
    tr_sim500 = read_newick("($(bal_unr(taxa_s[1:166], rng_s)),$(bal_unr(taxa_s[167:333], rng_s)),$(bal_unr(taxa_s[334:500], rng_s)));"; rooted=false)
    aln_sim500 = simulate_alignment(tr_sim500, HKY85(4.0, [0.3, 0.2, 0.2, 0.3]), 2000; rng=rng_s)

    println("\n--- R3.1 Tree Initializer Wall Time, Query Efficiency & Topological Accuracy ---")
    @printf("%-28s | %-22s | %8s | %10s | %7s | %8s\n",
        "Dataset", "Initializer", "Wall", "Pairs Qry", "%Pairs", "NormRF")
    println("-"^102)

    # Warmup R3
    adaptive_placement_tree(suite100.aln; rng=MersenneTwister(1))
    landmark_spectral_tree(suite100.aln; rng=MersenneTwister(1))

    for (dlabel, aln, ref_tr, run_char_nj) in [
        ("Sim 500t × 2,000 bp",       aln_sim500,   tr_sim500, true),
        ("Ebola 100t × 18,996 bp",    suite100.aln, nothing,   true),
        ("Ebola 1,610t × 18,996 bp",  aln1610,      nothing,   false), # char-by-char NJ on 1610×19kb takes >15s; test BitPacked vs Sparse!
    ]
        n = ntaxa(aln)
        all_pairs = div(n * (n - 1), 2)
        max_rf = 2 * (n - 3)
        ref_nj = nothing

        if run_char_nj
            t_ch = @elapsed tr_ch = neighbor_joining(aln)
            ref_nj = tr_ch
            nrf = ref_tr !== nothing ? rf_distance(tr_ch, ref_tr) / max_rf : 0.0
            @printf("%-28s | %-22s | %7.3fs | %10d | %6.1f%% | %8.4f\n",
                dlabel, "Char Dense NJ (base)", t_ch, all_pairs, 100.0, nrf)
        end

        t_bp = @elapsed begin
            D_bp = bitpacked_distance_matrix(aln; model=:jc69)
            tr_bp = neighbor_joining(D_bp, aln.taxa)
        end
        ref_use = ref_tr !== nothing ? ref_tr : tr_bp
        nrf_bp = rf_distance(tr_bp, ref_use) / max_rf
        @printf("%-28s | %-22s | %7.3fs | %10d | %6.1f%% | %8.4f\n",
            dlabel, "BitPacked Dense NJ", t_bp, all_pairs, 100.0, nrf_bp)

        t_ap = @elapsed begin
            o_ap = SparseDistanceOracle(aln; model=:jc69)
            tr_ap = adaptive_placement_tree(o_ap; rng=MersenneTwister(101))
        end
        nrf_ap = rf_distance(tr_ap, ref_use) / max_rf
        @printf("%-28s | %-22s | %7.3fs | %10d | %6.1f%% | %8.4f\n",
            dlabel, "R3 AdaptivePlacement", t_ap, o_ap.unique_pairs, 100.0 * o_ap.unique_pairs / all_pairs, nrf_ap)

        t_sp = @elapsed begin
            o_sp = SparseDistanceOracle(aln; model=:jc69)
            tr_sp = landmark_spectral_tree(o_sp; rng=MersenneTwister(101))
        end
        nrf_sp = rf_distance(tr_sp, ref_use) / max_rf
        @printf("%-28s | %-22s | %7.3fs | %10d | %6.1f%% | %8.4f\n",
            dlabel, "R3 LandmarkSpectral", t_sp, o_sp.unique_pairs, 100.0 * o_sp.unique_pairs / all_pairs, nrf_sp)
        println("-"^102)
    end

    # R3.2 Combined End-to-End 8.0s Ebola 100-Genome MCMC Ablation:
    # Compare Base (UPGMA + Native) vs R1 (ExactRepeat) vs R3 (AdaptivePlacement+Date init) vs R1+R3 vs R1+R2+R3!
    # Crucially, initialization time is counted STRICTLY INSIDE the 8.0s budget!
    println("\n--- R3.2 Combined End-to-End 100-Genome Ebola MCMC (8.0 s TOTAL including Tree Init! × 3 seeds, 8t) ---")
    @printf("%-34s | %6s | %7s | %8s | %7s | %7s | %8s | %8s | %8s\n",
        "Configuration (M1+M2 Base)", "Init", "z-RMSE", "tMRCA(d)", "ClkErr%", "SD Rel%", "MinESS/s", "MedESS/s", "Steps/s")
    println("-"^116)

    ref_ig = get_or_build_ebov_ig_ref(suite100)
    cp = CollapsedConstantCoalescentPrior(2.0, 3.0)

    combos = [
        ("Base: UPGMA + Native (M1+M2)",   :upgma,   :native, false),
        ("R1: UPGMA + ExactRepeat",        :upgma,   :repeat, false),
        ("R3: AdaptPlace+Date + Native",   :sparse,  :native, false),
        ("Combo R1+R3 (Repeat+AdaptInit)", :sparse,  :repeat, false),
        ("Combo R2+R3 (DirLB+AdaptInit)",  :sparse,  :native, true),
    ]

    for (label, init_mode, backend_mode, use_lb) in combos
        il = Float64[]; zl = Float64[]; tml = Float64[]; ckl = Float64[]; sdl = Float64[]
        mine = Float64[]; mede = Float64[]; spsl = Float64[]
        for seed in SEEDS
            r = MersenneTwister(seed)
            t0 = time_ns()
            tr_init = if init_mode == :upgma
                tt = upgma(suite100.aln; tip_dates=suite100.dates)
                sc0 = 1.8 / max(root_height(tt), 1e-4)
                for u in (ntips(tt)+1):ntotal_nodes(tt)
                    tt.node_heights[u] = max(tt.node_heights[u] * sc0,
                        maximum(tt.node_heights[c] for c in tt.children[u]) + 0.01)
                end
                sync_branch_lengths!(tt)
                tt
            else
                u_tr = adaptive_placement_tree(suite100.aln; model=:jc69, rng=r)
                date_unrooted_tree(u_tr, suite100.dates; min_gap=0.005)
            end
            t_init = (time_ns() - t0) / 1e9

            # Build DAG with randomized scalar starting points and selected backend
            k0 = clamp(exp(2.0 + 0.3 * randn(r)), 2.0, 30.0)
            a0 = clamp(0.5 * exp(0.3 * randn(r)), 0.05, 2.0)
            r0 = clamp(0.0012 * exp(0.3 * randn(r)), 3e-4, 4e-3)
            bk = backend_mode == :repeat ? ExactRepeatBackend(threaded=true) : NativeBackend(threaded=true)

            dag = ModelDAG()
            add_constant!(dag, :pi, suite100.emp_pi)
            add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(2.0, 1.0); init=k0)
            add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init=a0)
            add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(0.0012), 0.75); init=r0)
            add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
            add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
            add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
            add_stochastic!(dag, :tree, Symbol[], _ -> CollapsedConstantCoalescentPrior(2.0, 3.0); init=tr_init)
            add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
                d -> PhyloCTMC(d[:tree], d[:Q]; rate_model=d[:rhas], clock=d[:clock], backend=bk))
            clamp!(dag, :seq, suite100.aln)

            ops = default_operators(dag; continuous_sampler=:MH, proposal_kernel=:bactrian, locally_balanced=use_lb, lb_surrogate=:exact_local)
            post, st, ws = run_timed_mcmc(dag, ops; budget_s=8.0, sample_every=40, rng=r, start_time_ns=t0)
            vecs = extract_ebov_vecs(post, suite100; collapsed_prior=cp)
            sm = summarize_scalar_metrics(vecs, ref_ig.ref_means, ref_ig.ref_sds, ws)
            push!(il, t_init); push!(zl, sm.z_rmse); push!(tml, abs(mean(vecs[1]) - ref_ig.ref_means[1]) * 365.25)
            push!(ckl, 100 * abs(mean(vecs[2]) - ref_ig.ref_means[2]) / ref_ig.ref_means[2])
            push!(sdl, 100 * sm.sd_rel); push!(mine, sm.min_ess_s); push!(mede, sm.med_ess_s); push!(spsl, st / ws)
        end
        @printf("%-34s | %5.2fs | %7.3f | %6.1f d | %6.2f%% | %6.1f%% | %8.2f | %8.2f | %8.0f\n",
            label, mean(il), mean(zl), mean(tml), mean(ckl), mean(sdl), mean(mine), mean(mede), mean(spsl))
    end
end

function main()
    target = isempty(ARGS) ? "all" : ARGS[1]
    if target in ("all", "r1")
        bench_r1_site_repeats()
    end
    if target in ("all", "r2")
        bench_r2_directional()
    end
    if target in ("all", "r3")
        bench_r3_sparse_and_combined()
    end
end

main()
