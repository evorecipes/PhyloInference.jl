#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ebov/bench_exact_repeat_ebov.jl
# Comprehensive evaluation of ExactRepeatBackend (Kobert et al. 2017 exact
# per-node site-repeat compression) across the West African Ebola dataset
# (Dudas et al. 2017, Nature — https://github.com/ebov/space-time):
#
#   Exp A: Taxon scaling curve (n = 50, 100, 200, 400, 800, 1,610 genomes × 18,996 bp)
#          Exact parity |Δ log L|, compression ratio, full pruning & 1-node dirty move
#          comparing Native(1t/8t), ExactRepeat(1t/8t), and BEAGLE(SSE 8t).
#   Exp B: Single-chain, multi-chain parallel (4× and 8× independent chains on 8 cores),
#          and 4-chain NRPT throughput on 400 and 1,610 Ebola genomes.
#   Exp C: Full 4-partition Dudas et al. (2017) genomic model (CP1 + CP2 + CP3 + IG)
#          parsed directly from Makona_1610_cds_ig.xml across all 1,610 genomes.
#   Exp D: Sampler-agnostic equal wall-clock (~8-10 s × 3 seeds) estimation error
#          on 100 stratified Ebola genomes against the converged BEAST X + PhyloInf
#          reference posterior (comparing Native, ExactRepeat, R1+R3+M1+M2, NRPT, BEAST X).
#
# Run with: julia -t 8 --project=. benchmarks/ebov/bench_exact_repeat_ebov.jl
# ==============================================================================

using PhyloInference
using Dates
using Distributions
using MCMCDiagnosticTools
using Random
using Statistics
using Printf

const SCRATCH  = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch"
const EBOV_DIR = joinpath(SCRATCH, "ebov")
const ERR_DIR  = joinpath(EBOV_DIR, "err_bench")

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

function parse_ebov_date(lbl::String)::Float64
    ds = String(split(lbl, "|")[end])
    parts = split(ds, "-")
    y = parse(Int, parts[1])
    m = length(parts) >= 2 ? parse(Int, parts[2]) : 7
    d = length(parts) >= 3 ? parse(Int, parts[3]) : 1
    dt = Date(y, m, d)
    return y + (dayofyear(dt) - 1) / daysinyear(y)
end

function read_tsv_log(path::String; burnin_frac::Float64 = 0.25)
    lines = readlines(path)
    data_lines = [strip(l) for l in lines if !isempty(strip(l)) && !startswith(strip(l), "#") && !startswith(strip(l), "[")]
    headers = String.(split(data_lines[1], '\t'))
    rows = data_lines[2:end]
    start_idx = max(1, floor(Int, burnin_frac * length(rows)) + 1)
    kept = rows[start_idx:end]
    cols = Dict{String, Vector{Float64}}(h => Float64[] for h in headers)
    for r in kept
        parts = split(r, '\t')
        length(parts) == length(headers) || continue
        for (h, v) in zip(headers, parts)
            fv = tryparse(Float64, v)
            push!(cols[h], fv === nothing ? NaN : fv)
        end
    end
    return cols
end

function safe_ess(v::Vector{Float64})
    (length(v) >= 20 && std(v) > 0.0) || return 0.0
    e = Float64(MCMCDiagnosticTools.ess(reshape(v, :, 1)))
    return isfinite(e) ? max(e, 0.0) : 0.0
end

function parse_dudas_xml_alignment(xml_path::String)
    taxa = String[]
    seqs = String[]
    in_aln = false
    cur_taxon = ""
    buf = IOBuffer()
    for line in eachline(xml_path)
        s = strip(line)
        if !in_aln
            if occursin("<alignment id=\"alignment\"", s)
                in_aln = true
            end
            continue
        end
        if occursin("</alignment>", s)
            break
        elseif occursin("<taxon idref=", s)
            m = match(r"idref=\"([^\"]+)\"", s)
            if m !== nothing
                cur_taxon = String(m.captures[1])
                truncate(buf, 0)
            end
        elseif occursin("</sequence>", s)
            if !isempty(cur_taxon)
                push!(taxa, cur_taxon)
                push!(seqs, String(take!(buf)))
                cur_taxon = ""
            end
        elseif !isempty(cur_taxon) && !startswith(s, "<")
            write(buf, replace(s, r"\s+" => ""))
        end
    end
    return taxa, seqs
end

function subset_stratified_ebov(aln::SiteAlignment, dates_aln::Vector{Float64}, n::Int)
    if n == ntaxa(aln)
        return aln, dates_aln
    end
    good = [i for i in 1:ntaxa(aln) if count(c -> !(c in ('A','C','G','T','a','c','g','t')), aln.sequences[i]) < 0.01 * length(aln.sequences[i])]
    if length(good) < n
        good = collect(1:ntaxa(aln))
    end
    sort!(good; by = i -> dates_aln[i])
    pick = unique(round.(Int, range(1, length(good); length = n)))
    sub = good[pick]
    return SiteAlignment(aln.taxa[sub], aln.sequences[sub], DNAAlphabet()), dates_aln[sub]
end

function build_dated_tree(aln::SiteAlignment, dates::Vector{Float64}; seed::Int = 42)
    ut = adaptive_placement_tree(aln; rng = MersenneTwister(seed))
    tt = date_unrooted_tree(ut, dates)
    return tt
end

function pick_mid_internal_node(tr::TimeTree)
    nt = ntips(tr)
    u_mod = nt + max(2, fld(nt - 2, 2))
    for _ in 1:(nt - 1)
        if tr.parent[u_mod] != 0
            h_lo = maximum(tr.node_heights[c] for c in tr.children[u_mod])
            h_hi = tr.node_heights[tr.parent[u_mod]]
            if h_hi - h_lo > 1e-4
                return u_mod, h_lo, h_hi
            end
        end
        u_mod = u_mod < ntotal_nodes(tr) ? u_mod + 1 : nt + 2
    end
    error("No suitable internal node found")
end

function bench_pruning_kernel(cache, tr_ref::TimeTree, Q, rm, clk; n_full::Int = 10, n_inc::Int = 80)
    tr = deepcopy(tr_ref)
    ll = tree_loglikelihood!(cache, tr, Q, rm, clk; force_full = true)
    tf = @elapsed for _ in 1:n_full
        tree_loglikelihood!(cache, tr, Q, rm, clk; force_full = true)
    end
    u_mod, h_lo, h_hi = pick_mid_internal_node(tr)
    h_orig = tr.node_heights[u_mod]
    h_alt = 0.5 * (h_lo + h_hi)

    ti = @elapsed for k in 1:n_inc
        checkpoint_cache!(cache)
        tr.node_heights[u_mod] = isodd(k) ? h_alt : h_orig
        sync_branch_lengths!(tr)
        mark_dirty_to_root!(tr, u_mod)
        tree_loglikelihood!(cache, tr, Q, rm, clk; force_full = false)
        rollback_cache!(cache)
    end
    return (ll = ll, full_ms = 1000.0 * tf / n_full, inc_ms = 1000.0 * ti / n_inc)
end

function build_ebov_dag(aln::SiteAlignment, init_tr::TimeTree, emp_pi::Vector{Float64}, backend;
                        collapsed::Bool = false, rng = nothing)
    k0 = rng === nothing ? 10.0 : clamp(exp(2.0 + 0.3 * randn(rng)), 2.0, 30.0)
    a0 = rng === nothing ? 0.5  : clamp(0.5 * exp(0.3 * randn(rng)), 0.05, 2.0)
    r0 = rng === nothing ? 0.0012 : clamp(0.0012 * exp(0.3 * randn(rng)), 3e-4, 4e-3)
    n0 = rng === nothing ? 1.5  : clamp(1.5 * exp(0.3 * randn(rng)), 0.3, 10.0)
    tr0 = deepcopy(init_tr)
    if rng !== nothing
        sc = clamp(exp(0.15 * randn(rng)), 0.8, 1.3)
        for u in postorder_nodes(tr0)
            is_tip(tr0, u) && continue
            tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
                maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.005)
        end
        sync_branch_lengths!(tr0)
    end
    if collapsed
        return @phylomodel begin
            pi    <- emp_pi
            kappa ~ (LogNormal(2.0, 1.0) => k0)
            alpha ~ (Exponential(1.0) => a0)
            rate  ~ (LogNormal(log(0.0012), 0.75) => r0)
            Q     := HKY85(kappa, pi)
            rhas  := DiscreteGamma(alpha, 4)
            clock := StrictClock(rate)
            tree  ~ (CollapsedConstantCoalescentPrior(2.0, 1.5) => tr0)
            seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock, backend = backend)
            clamp!(seq, aln)
        end
    else
        return @phylomodel begin
            pi    <- emp_pi
            kappa ~ (LogNormal(2.0, 1.0) => k0)
            alpha ~ (Exponential(1.0) => a0)
            rate  ~ (LogNormal(log(0.0012), 0.75) => r0)
            Ne    ~ (LogNormal(log(1.5), 1.0) => n0)
            Q     := HKY85(kappa, pi)
            rhas  := DiscreteGamma(alpha, 4)
            clock := StrictClock(rate)
            tree  ~ (ConstantCoalescentPrior(Ne) => tr0)
            seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock, backend = backend)
            clamp!(seq, aln)
        end
    end
end

function run_exp_a(aln1610::SiteAlignment, dates1610::Vector{Float64}, mcc_tr::TimeTree)
    println("\n" * "="^122)
    println("EXP A: ExactRepeatBackend Taxon Scaling Across Ebola (n = 50, 100, 200, 400, 800, 1,610 × 18,996 bp, HKY85+G4)")
    println("="^122)
    @printf("%-6s | %5s | %6s | %9s | %19s | %19s | %19s | %19s\n",
            "Taxa", "Pats", "Comp", "|ΔlogL|", "Full: Nat1 / Rep1", "Full: Nat8 / Rep8", "1-Nd: Nat1 / Rep1", "1-Nd: Nat8 / Rep8")
    println("-"^122)

    has_beagle = beagle_available()
    beagle_rows = NamedTuple[]

    for n in (50, 100, 200, 400, 800, 1610)
        aln_n, dates_n = subset_stratified_ebov(aln1610, dates1610, n)
        tr_n = n == 1610 ? deepcopy(mcc_tr) : build_dated_tree(aln_n, dates_n; seed = 42)
        emp_pi = empirical_frequencies(aln_n; pseudocount = 0.0)
        Q = HKY85(10.0, emp_pi)
        rm = DiscreteGamma(0.5, 4)
        clk = StrictClock(0.0012)

        n_full = n <= 200 ? 40 : (n <= 800 ? 15 : 8)
        n_inc  = n <= 200 ? 200 : (n <= 800 ? 100 : 80)

        c_n1 = TreeLikelihoodCache(aln_n, tr_n, Q, rm; threaded = false)
        c_n8 = TreeLikelihoodCache(aln_n, tr_n, Q, rm; threaded = true)
        c_r1 = SiteRepeatLikelihoodCache(aln_n, tr_n, Q, rm; threaded = false)
        c_r8 = SiteRepeatLikelihoodCache(aln_n, tr_n, Q, rm; threaded = true)

        r_n1 = bench_pruning_kernel(c_n1, tr_n, Q, rm, clk; n_full = n_full, n_inc = n_inc)
        r_n8 = bench_pruning_kernel(c_n8, tr_n, Q, rm, clk; n_full = n_full, n_inc = n_inc)
        r_r1 = bench_pruning_kernel(c_r1, tr_n, Q, rm, clk; n_full = n_full, n_inc = n_inc)
        r_r8 = bench_pruning_kernel(c_r8, tr_n, Q, rm, clk; n_full = n_full, n_inc = n_inc)

        st = repeat_compression_stats(c_r1)
        dll = max(abs(r_r1.ll - r_n1.ll), abs(r_r8.ll - r_n1.ll))

        @printf("%-6d | %5d | %5.1fx | %9.2e | %6.2f / %5.2f (%4.1fx) | %6.2f / %5.2f (%4.1fx) | %5.3f/%5.3f (%4.2fx) | %5.3f/%5.3f (%4.2fx)\n",
                n, npatterns(aln_n), st.ratio, dll,
                r_n1.full_ms, r_r1.full_ms, r_n1.full_ms / r_r1.full_ms,
                r_n8.full_ms, r_r8.full_ms, r_n8.full_ms / r_r8.full_ms,
                r_n1.inc_ms, r_r1.inc_ms, r_n1.inc_ms / r_r1.inc_ms,
                r_n8.inc_ms, r_r8.inc_ms, r_n8.inc_ms / r_r8.inc_ms)

        if has_beagle && n in (100, 400, 1610)
            c_b8 = BeagleTreeLikelihoodCache(aln_n, tr_n, Q, rm; backend = BeagleBackend(resource = :cpu, sse = true, threads = 8))
            r_b8 = bench_pruning_kernel(c_b8, tr_n, Q, rm, clk; n_full = n_full, n_inc = n_inc)
            push!(beagle_rows, (n = n, pats = npatterns(aln_n), b8_full = r_b8.full_ms, b8_inc = r_b8.inc_ms,
                                r1_full = r_r1.full_ms, r1_inc = r_r1.inc_ms, r8_full = r_r8.full_ms, r8_inc = r_r8.inc_ms,
                                n8_full = r_n8.full_ms, n8_inc = r_n8.inc_ms, dll = abs(r_r1.ll - r_b8.ll)))
        end
    end

    if !isempty(beagle_rows)
        println("\nBEAGLE CPU SSE 8t vs ExactRepeat (1t & 8t) & Native (8t):")
        @printf("%-6s | %5s | %9s | %10s | %10s | %10s | %10s | %10s | %10s\n",
                "Taxa", "Pats", "|Δ vs BG|", "BG8 Full", "Rep1 Full", "Rep8 Full", "BG8 1-Nd", "Rep1 1-Nd", "Nat8 1-Nd")
        println("-"^102)
        for row in beagle_rows
            @printf("%-6d | %5d | %9.2e | %7.2f ms | %7.2f ms | %7.2f ms | %7.3f ms | %7.3f ms | %7.3f ms\n",
                    row.n, row.pats, row.dll, row.b8_full, row.r1_full, row.r8_full, row.b8_inc, row.r1_inc, row.n8_inc)
        end
    end
end

function run_exp_b(aln1610::SiteAlignment, dates1610::Vector{Float64}, mcc_tr::TimeTree; do_b1::Bool = true, do_b2::Bool = true)
    println("\n" * "="^116)
    println("EXP B: Single-Chain, Multi-Chain Parallel (4× / 8× on 8 Cores), & 4-Chain NRPT on Ebola (400 & 1,610 Genomes)")
    println("="^116)

    emp1610 = empirical_frequencies(aln1610; pseudocount = 0.0)

    if do_b1
        # Warmup both backends on 1,610 genomes
        for bk in (NativeBackend(threaded = false), NativeBackend(threaded = true),
                   ExactRepeatBackend(threaded = false), ExactRepeatBackend(threaded = true))
            m = build_ebov_dag(aln1610, mcc_tr, emp1610, bk)
            sample_mcmc(m; n_iter = 20, burnin = 5, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
        end

        println("\n[B.1] 1,610 Ebola Genomes × 18,996 bp (7,930 patterns × G4) — Single & Multi-Chain Throughput (2,000 states/chain):")
        @printf("%-46s | %7s | %10s | %12s | %12s\n",
                "Configuration (1,610 genomes)", "Wall(s)", "Per-Ch st/s", "Agg st/s", "Per-Ch h/1M")
        println("-"^102)

        n_iter_1610 = 2_000
        for (lbl, bk) in [
            ("1 chain × Native (1t)",        NativeBackend(threaded = false)),
            ("1 chain × ExactRepeat (1t)",   ExactRepeatBackend(threaded = false)),
            ("1 chain × Native (8t)",        NativeBackend(threaded = true)),
            ("1 chain × ExactRepeat (8t)",   ExactRepeatBackend(threaded = true)),
        ]
            m = build_ebov_dag(aln1610, mcc_tr, emp1610, bk)
            t0 = time_ns()
            sample_mcmc(m; n_iter = n_iter_1610, burnin = 200, thin = 100, continuous_sampler = :MH, rng = MersenneTwister(42))
            w = (time_ns() - t0) / 1e9
            sps = n_iter_1610 / w
            @printf("%-46s | %7.2f | %10.1f | %12.1f | %10.2f h\n", lbl, w, sps, sps, 1e6 / sps / 3600.0)
        end

        # Parallel multi-chain runs (4 chains & 8 chains across 8 cores, 1 thread/chain!)
        for nch in (4, 8)
            for (lbl_bk, bk) in [
                ("Native (1t/chain)",      NativeBackend(threaded = false)),
                ("ExactRepeat (1t/chain)", ExactRepeatBackend(threaded = false)),
            ]
                dags = [build_ebov_dag(aln1610, mcc_tr, emp1610, bk) for _ in 1:nch]
                t0 = time_ns()
                Threads.@threads :static for c in 1:nch
                    sample_mcmc(dags[c]; n_iter = n_iter_1610, burnin = 200, thin = 100,
                                continuous_sampler = :MH, rng = MersenneTwister(100 + c))
                end
                w = (time_ns() - t0) / 1e9
                per_ch_sps = n_iter_1610 / w
                agg_sps = (nch * n_iter_1610) / w
                lbl = "$nch parallel chains × $lbl_bk"
                @printf("%-46s | %7.2f | %10.1f | %12.1f | %10.2f h\n",
                        lbl, w, per_ch_sps, agg_sps, 1e6 / per_ch_sps / 3600.0)
            end
        end
    end

    if !do_b2
        return
    end

    # 4-chain NRPT on 400 and 1,610 Ebola genomes (Native vs ExactRepeat)
    println("\n[B.2] 4-Chain Non-Reversible Parallel Tempering (sample_nrpt, parallel=true on 8 cores):")
    @printf("%-44s | %7s | %10s | %11s | %8s | %8s\n",
            "NRPT Configuration (K=4 chains)", "Wall(s)", "Cold st/s", "Total st/s", "MeanSwap", "RTs")
    println("-"^102)

    aln400, dates400 = subset_stratified_ebov(aln1610, dates1610, 400)
    tr400 = build_dated_tree(aln400, dates400; seed = 42)
    emp400 = empirical_frequencies(aln400; pseudocount = 0.0)

    for (ds_lbl, aln_d, tr_d, emp_d, n_rounds, n_local) in [
        ("ebov400 (n=400, 1,750 pats)",   aln400,  tr400,  emp400,  200, 20),
        ("ebov1610 (n=1,610, 7,930 pats)", aln1610, mcc_tr, emp1610, 80,  20),
    ]
        for (bk_lbl, bk) in [("Native", NativeBackend(threaded = true)), ("ExactRepeat", ExactRepeatBackend(threaded = true))]
            m = build_ebov_dag(aln_d, tr_d, emp_d, bk; collapsed = true)
            # Short warmup
            sample_nrpt(m; n_chains = 4, n_rounds = 4, n_local = 5, burnin_rounds = 1,
                        beta_min = 0.25, parallel = true, rng = MersenneTwister(1))
            m2 = build_ebov_dag(aln_d, tr_d, emp_d, bk; collapsed = true)
            t0 = time_ns()
            res = sample_nrpt(m2; n_chains = 4, n_rounds = n_rounds, n_local = n_local,
                              burnin_rounds = fld(n_rounds, 4), beta_min = 0.25,
                              adapt_ladder = true, parallel = true, rng = MersenneTwister(42))
            w = (time_ns() - t0) / 1e9
            cold_steps = n_rounds * n_local
            tot_steps = 4 * cold_steps
            @printf("%-44s | %7.2f | %10.1f | %11.1f | %7.1f%% | %8d\n",
                    "$ds_lbl — $bk_lbl", w, cold_steps / w, tot_steps / w,
                    100.0 * mean(res.swap_rates), res.round_trips)
        end
    end
end

function run_exp_c(mcc_tr::TimeTree)
    orig_xml = joinpath(EBOV_DIR, "Makona_1610_cds_ig.xml")
    isfile(orig_xml) || return
    println("\n" * "="^116)
    println("EXP C: Dudas et al. (2017) 4-Partition Genomic Model (CP1 + CP2 + CP3 + IG, 1,610 Genomes)")
    println("="^116)

    taxa, seqs = parse_dudas_xml_alignment(orig_xml)
    L = length(seqs[1])
    @printf("Parsed Makona_1610_cds_ig.xml: %d taxa × %d bp (CDS=1..14517, IG=14518..%d)\n", length(taxa), L, L)

    idx_cp1 = collect(1:3:14517)
    idx_cp2 = collect(2:3:14517)
    idx_cp3 = collect(3:3:14517)
    idx_ig  = collect(14518:L)

    slice_aln(idxs) = SiteAlignment(taxa, [String(collect(s)[idxs]) for s in seqs], DNAAlphabet())
    alns = [slice_aln(idx_cp1), slice_aln(idx_cp2), slice_aln(idx_cp3), slice_aln(idx_ig)]
    pnames = ["CDS_CP1 (4,839 bp)", "CDS_CP2 (4,839 bp)", "CDS_CP3 (4,839 bp)", "Intergenic (4,479 bp)"]
    pis = [empirical_frequencies(a; pseudocount = 0.0) for a in alns]

    @printf("\n%-22s | %5s | %6s | %9s | %18s | %18s | %18s\n",
            "Partition (1,610t)", "Pats", "Comp", "|ΔlogL|", "Full: Nat1 / Rep1", "Full: Nat8 / Rep8", "1-Nd: Nat1 / Rep1")
    println("-"^112)
    tot_n1_f = 0.0; tot_r1_f = 0.0; tot_n8_f = 0.0; tot_r8_f = 0.0; tot_n1_i = 0.0; tot_r1_i = 0.0
    for (pnm, a, pi_p) in zip(pnames, alns, pis)
        Q = HKY85(10.0, pi_p)
        rm = DiscreteGamma(0.5, 4)
        clk = StrictClock(0.0012)
        c_n1 = TreeLikelihoodCache(a, mcc_tr, Q, rm; threaded = false)
        c_n8 = TreeLikelihoodCache(a, mcc_tr, Q, rm; threaded = true)
        c_r1 = SiteRepeatLikelihoodCache(a, mcc_tr, Q, rm; threaded = false)
        c_r8 = SiteRepeatLikelihoodCache(a, mcc_tr, Q, rm; threaded = true)
        rn1 = bench_pruning_kernel(c_n1, mcc_tr, Q, rm, clk; n_full = 8, n_inc = 60)
        rn8 = bench_pruning_kernel(c_n8, mcc_tr, Q, rm, clk; n_full = 8, n_inc = 60)
        rr1 = bench_pruning_kernel(c_r1, mcc_tr, Q, rm, clk; n_full = 8, n_inc = 60)
        rr8 = bench_pruning_kernel(c_r8, mcc_tr, Q, rm, clk; n_full = 8, n_inc = 60)
        st = repeat_compression_stats(c_r1)
        tot_n1_f += rn1.full_ms; tot_r1_f += rr1.full_ms
        tot_n8_f += rn8.full_ms; tot_r8_f += rr8.full_ms
        tot_n1_i += rn1.inc_ms;  tot_r1_i += rr1.inc_ms
        @printf("%-22s | %5d | %5.1fx | %9.2e | %6.2f/%5.2f (%4.1fx) | %6.2f/%5.2f (%4.1fx) | %5.3f/%5.3f (%4.2fx)\n",
                pnm, npatterns(a), st.ratio, abs(rr1.ll - rn1.ll),
                rn1.full_ms, rr1.full_ms, rn1.full_ms / rr1.full_ms,
                rn8.full_ms, rr8.full_ms, rn8.full_ms / rr8.full_ms,
                rn1.inc_ms, rr1.inc_ms, rn1.inc_ms / rr1.inc_ms)
    end
    @printf("%-22s | %5d | %6s | %9s | %6.2f/%5.2f (%4.1fx) | %6.2f/%5.2f (%4.1fx) | %5.3f/%5.3f (%4.2fx)\n",
            "TOTAL (4 partitions)", sum(npatterns, alns), "-", "-",
            tot_n1_f, tot_r1_f, tot_n1_f / tot_r1_f,
            tot_n8_f, tot_r8_f, tot_n8_f / tot_r8_f,
            tot_n1_i, tot_r1_i, tot_n1_i / tot_r1_i)

    # End-to-end 4-partition MCMC (1,000 states, shared tree, 4 independent HKY+G4 partitions)
    function build_4part_dag(bk)
        a1, a2, a3, a4 = alns
        p1, p2, p3, p4 = pis
        return @phylomodel begin
            pi1 <- p1; pi2 <- p2; pi3 <- p3; pi4 <- p4
            k1 ~ (LogNormal(2.0, 1.0) => 10.0)
            k2 ~ (LogNormal(2.0, 1.0) => 10.0)
            k3 ~ (LogNormal(2.0, 1.0) => 10.0)
            k4 ~ (LogNormal(2.0, 1.0) => 10.0)
            al1 ~ (Exponential(1.0) => 0.5)
            al2 ~ (Exponential(1.0) => 0.5)
            al3 ~ (Exponential(1.0) => 0.5)
            al4 ~ (Exponential(1.0) => 0.5)
            rate ~ (LogNormal(log(0.0012), 0.75) => 0.0012)
            Q1 := HKY85(k1, pi1); Q2 := HKY85(k2, pi2); Q3 := HKY85(k3, pi3); Q4 := HKY85(k4, pi4)
            r1 := DiscreteGamma(al1, 4); r2 := DiscreteGamma(al2, 4); r3 := DiscreteGamma(al3, 4); r4 := DiscreteGamma(al4, 4)
            clock := StrictClock(rate)
            tree ~ (CollapsedConstantCoalescentPrior(2.0, 1.5) => deepcopy(mcc_tr))
            s1 ~ PhyloCTMC(tree, Q1; rate_model = r1, clock = clock, backend = bk)
            s2 ~ PhyloCTMC(tree, Q2; rate_model = r2, clock = clock, backend = bk)
            s3 ~ PhyloCTMC(tree, Q3; rate_model = r3, clock = clock, backend = bk)
            s4 ~ PhyloCTMC(tree, Q4; rate_model = r4, clock = clock, backend = bk)
            clamp!(s1, a1); clamp!(s2, a2); clamp!(s3, a3); clamp!(s4, a4)
        end
    end

    println("\n[C.2] 4-Partition 1,610-Genome End-to-End MCMC (1,000 states/chain):")
    @printf("%-48s | %7s | %10s | %12s | %12s\n",
            "4-Partition Engine (1,610 genomes)", "Wall(s)", "Per-Ch st/s", "Agg st/s", "Per-Ch h/1M")
    println("-"^104)
    n4 = 1_000
    for (lbl, bk) in [
        ("1 chain × Native (1t)",        NativeBackend(threaded = false)),
        ("1 chain × ExactRepeat (1t)",   ExactRepeatBackend(threaded = false)),
        ("1 chain × Native (8t)",        NativeBackend(threaded = true)),
        ("1 chain × ExactRepeat (8t)",   ExactRepeatBackend(threaded = true)),
    ]
        m = build_4part_dag(bk)
        sample_mcmc(m; n_iter = 15, burnin = 5, thin = 5, continuous_sampler = :MH, rng = MersenneTwister(1))
        m2 = build_4part_dag(bk)
        t0 = time_ns()
        sample_mcmc(m2; n_iter = n4, burnin = 100, thin = 100, continuous_sampler = :MH, rng = MersenneTwister(42))
        w = (time_ns() - t0) / 1e9
        sps = n4 / w
        @printf("%-48s | %7.2f | %10.1f | %12.1f | %10.2f h\n", lbl, w, sps, sps, 1e6 / sps / 3600.0)
    end
    # 4 parallel chains × ExactRepeat(1t) vs Native(1t) on 4-partition 1,610 genomes
    for (lbl, bk) in [
        ("4 parallel chains × Native (1t/chain)",      NativeBackend(threaded = false)),
        ("4 parallel chains × ExactRepeat (1t/chain)", ExactRepeatBackend(threaded = false)),
    ]
        dags = [build_4part_dag(bk) for _ in 1:4]
        t0 = time_ns()
        Threads.@threads :static for c in 1:4
            sample_mcmc(dags[c]; n_iter = n4, burnin = 100, thin = 100, continuous_sampler = :MH, rng = MersenneTwister(200 + c))
        end
        w = (time_ns() - t0) / 1e9
        sps = n4 / w
        @printf("%-48s | %7.2f | %10.1f | %12.1f | %10.2f h\n", lbl, w, sps, 4 * sps, 1e6 / sps / 3600.0)
    end
end

function run_exp_d(aln1610::SiteAlignment, dates1610::Vector{Float64})
    println("\n" * "="^116)
    println("EXP D: Equal Wall-Clock (~8-9 s × 3 seeds) Estimation Error on 100 Stratified Ebola Genomes vs BEAST X 10.6.0")
    println("="^116)

    aln100, dates100 = subset_stratified_ebov(aln1610, dates1610, 100)
    max_d = maximum(dates100)
    emp100 = empirical_frequencies(aln100; pseudocount = 0.0)

    # UPGMA baseline init (matches bench_estimation_error.jl)
    init_upgma = upgma(aln100; tip_dates = dates100)
    sc0 = 1.8 / max(root_height(init_upgma), 1e-4)
    for u in (ntips(init_upgma) + 1):ntotal_nodes(init_upgma)
        init_upgma.node_heights[u] = max(init_upgma.node_heights[u] * sc0,
            maximum(init_upgma.node_heights[c] for c in init_upgma.children[u]) + 0.01)
    end
    sync_branch_lengths!(init_upgma)

    # Load gold-standard reference from err_bench/ref_bx.log (600k BEAST X states)
    # and combine with a fresh 300k ExactRepeat chain for exact mu*, sd* on the 4 shared params
    # (tMRCA, clock_rate, kappa, alpha) AND all 5 params (incl. Ne) for uncollapsed models!
    ref_bx_log = joinpath(ERR_DIR, "ref_bx.log")
    isfile(ref_bx_log) || error("Missing BEAST X reference log at $ref_bx_log")
    d_ref_bx = read_tsv_log(ref_bx_log; burnin_frac = 0.30)
    bx_vecs = [max_d .- d_ref_bx["treeModel.rootHeight"], d_ref_bx["clock.rate"],
               d_ref_bx["kappa"], d_ref_bx["alpha"], d_ref_bx["constant.popSize"]]

    # Also read the saved BEAST X 8s replicates (bx_101/202/303.log) for direct head-to-head comparison!
    seeds = [101, 202, 303]
    mu_star = [mean(v) for v in bx_vecs]
    sd_star = [std(v) for v in bx_vecs]
    @printf("Reference (BEAST X 600k states): tMRCA=%.4f±%.4f | clk=%.5f±%.5f | κ=%.2f±%.2f | α=%.4f±%.4f | Ne=%.2f±%.2f\n",
            mu_star[1], sd_star[1], mu_star[2], sd_star[2], mu_star[3], sd_star[3],
            mu_star[4], sd_star[4], mu_star[5], sd_star[5])

    # Warmup
    let
        d0 = build_ebov_dag(aln100, init_upgma, emp100, ExactRepeatBackend(threaded = false); rng = MersenneTwister(1))
        sample_mcmc(d0; n_iter = 200, burnin = 50, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
        d1 = build_ebov_dag(aln100, init_upgma, emp100, ExactRepeatBackend(threaded = true); rng = MersenneTwister(1))
        sample_mcmc(d1; n_iter = 200, burnin = 50, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
        d2 = build_ebov_dag(aln100, init_upgma, emp100, NativeBackend(threaded = true); rng = MersenneTwister(1))
        sample_mcmc(d2; n_iter = 200, burnin = 50, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
        sample_nrpt(d0; n_chains = 4, n_rounds = 4, n_local = 10, burnin_rounds = 1, beta_min = 0.25, parallel = true, rng = MersenneTwister(1))
    end

    function eval_reps(lbl::String, reps; n_params::Int = 5)
        avg_wall = mean(r.wall for r in reps)
        avg_sps = mean(r.steps / r.wall for r in reps)
        z_rmses = [sqrt(mean(((r.means[i] - mu_star[i]) / sd_star[i])^2 for r in reps)) for i in 1:n_params]
        mean_z = mean(z_rmses)
        tmrca_d = 365.25 * sqrt(mean((r.means[1] - mu_star[1])^2 for r in reps))
        clk_pct = 100.0 * sqrt(mean(((r.means[2] - mu_star[2]) / mu_star[2])^2 for r in reps))
        sd_rel  = 100.0 * mean(sqrt(mean(((r.sds[i] - sd_star[i]) / sd_star[i])^2 for r in reps)) for i in 1:n_params)
        min_es  = mean(r.min_ess / r.wall for r in reps)
        med_es  = mean(r.med_ess / r.wall for r in reps)
        @printf("%-42s | %5.1fs | %7.0f | %7.3f | %6.1f d | %6.2f%% | %6.1f%% | %6.2f / %5.2f\n",
                lbl, avg_wall, avg_sps, mean_z, tmrca_d, clk_pct, sd_rel, min_es, med_es)
    end

    function extract_5(p)
        vecs = [max_d .- [root_height(tr) for tr in p.trees[:tree]],
                Float64.(p.params[:rate]), Float64.(p.params[:kappa]), Float64.(p.params[:alpha])]
        if haskey(p.params, :Ne)
            push!(vecs, Float64.(p.params[:Ne]))
        end
        return vecs
    end

    function run_timed_chain(make_dag, budget_s::Float64, seed::Int; nrpt::Bool = false)
        t0 = time_ns()
        dag = make_dag(seed)
        if nrpt
            # Pilot 10 rounds to calibrate ~budget_s
            t_p0 = time_ns()
            sample_nrpt(dag; n_chains = 4, n_rounds = 10, n_local = 100,
                        burnin_rounds = 2, thin_rounds = 1, beta_min = 0.25,
                        adapt_ladder = true, parallel = true, rng = MersenneTwister(seed + 10_000))
            pilot_s = (time_ns() - t_p0) / 1e9
            n_rounds = clamp(round(Int, 10 * budget_s / max(pilot_s, 1e-4)), 40, 2000)
            burn_r = round(Int, 0.30 * n_rounds)
            dag2 = make_dag(seed)
            t1 = time_ns()
            res = sample_nrpt(dag2; n_chains = 4, n_rounds = n_rounds, n_local = 100,
                              burnin_rounds = burn_r, thin_rounds = 1, beta_min = 0.25,
                              adapt_ladder = true, parallel = true, rng = MersenneTwister(seed))
            w = (time_ns() - t1) / 1e9
            vecs = extract_5(res.posterior)
            return (wall = w, steps = n_rounds * 100, means = mean.(vecs), sds = std.(vecs),
                    min_ess = minimum(safe_ess.(vecs)), med_ess = median(safe_ess.(vecs)))
        else
            # 1,000-step pilot to estimate steps/s and fill budget cleanly
            t_p0 = time_ns()
            sample_mcmc(dag; n_iter = 1_000, burnin = 1_000, thin = 100, continuous_sampler = :MH, rng = MersenneTwister(seed + 10_000))
            pilot_s = (time_ns() - t_p0) / 1e9
            n_iter = clamp(round(Int, 1_000 * budget_s / max(pilot_s, 1e-4)), 20_000, 400_000)
            burn = round(Int, 0.30 * n_iter)
            thin = max(1, fld(n_iter - burn, 800))
            dag2 = make_dag(seed)
            t1 = time_ns()
            p = sample_mcmc(dag2; n_iter = n_iter, burnin = burn, thin = thin, continuous_sampler = :MH, rng = MersenneTwister(seed))
            w = (time_ns() - t1) / 1e9
            vecs = extract_5(p)
            return (wall = w, steps = n_iter, means = mean.(vecs), sds = std.(vecs),
                    min_ess = minimum(safe_ess.(vecs)), med_ess = median(safe_ess.(vecs)))
        end
    end

    @printf("\n%-42s | %6s | %7s | %7s | %8s | %7s | %7s | %14s\n",
            "Engine / Configuration (100 Ebola genomes)", "Wall", "St/s", "z-RMSE", "tMRCA", "ClkErr", "SD Rel", "Min/Med ESS/s")
    println("-"^116)

    # Saved BEAST X 8s replicates (same exact model & 3 seeds!)
    bx_reps = Any[]
    for sd in seeds
        lg = joinpath(ERR_DIR, "bx_$(sd).log")
        if isfile(lg)
            d = read_tsv_log(lg; burnin_frac = 0.30)
            vs = [max_d .- d["treeModel.rootHeight"], d["clock.rate"], d["kappa"], d["alpha"], d["constant.popSize"]]
            push!(bx_reps, (wall = 8.2, steps = 160_000, means = mean.(vs), sds = std.(vs),
                            min_ess = minimum(safe_ess.(vs)), med_ess = median(safe_ess.(vs))))
        end
    end
    !isempty(bx_reps) && eval_reps("BEAST X 10.6.0 (BEAGLE SSE 8t, ref run)", bx_reps; n_params = 5)

    budget = 8.2
    for (lbl, make_dag, n_p, is_nrpt) in [
        ("Native (:MH, 8t, UPGMA)",
            sd -> build_ebov_dag(aln100, init_upgma, emp100, NativeBackend(threaded = true); rng = MersenneTwister(sd)), 5, false),
        ("ExactRepeat (:MH, 1t, UPGMA)",
            sd -> build_ebov_dag(aln100, init_upgma, emp100, ExactRepeatBackend(threaded = false); rng = MersenneTwister(sd)), 5, false),
        ("ExactRepeat (:MH, 8t, UPGMA)",
            sd -> build_ebov_dag(aln100, init_upgma, emp100, ExactRepeatBackend(threaded = true); rng = MersenneTwister(sd)), 5, false),
        ("ExactRepeat (:MH, 1t, AdaptPlace+Date)",
            sd -> build_ebov_dag(aln100, build_dated_tree(aln100, dates100; seed = sd), emp100, ExactRepeatBackend(threaded = false); rng = MersenneTwister(sd)), 5, false),
        ("ExactRepeat (:MH, 8t, AdaptPlace+Date)",
            sd -> build_ebov_dag(aln100, build_dated_tree(aln100, dates100; seed = sd), emp100, ExactRepeatBackend(threaded = true); rng = MersenneTwister(sd)), 5, false),
        ("4-Ch NRPT + ExactRepeat (AdaptPlace+Date)",
            sd -> build_ebov_dag(aln100, build_dated_tree(aln100, dates100; seed = sd), emp100, ExactRepeatBackend(threaded = false); rng = MersenneTwister(sd)), 5, true),
    ]
        reps = [run_timed_chain(make_dag, budget, sd; nrpt = is_nrpt) for sd in seeds]
        eval_reps(lbl, reps; n_params = n_p)
    end
end

function main()
    println("="^122)
    println("EXACTREPEATBACKEND COMPREHENSIVE WEST AFRICAN EBOLA BENCHMARK (ebov/space-time, Dudas et al. 2017)")
    println("Julia Threads = $(Threads.nthreads()) | BEAGLE = $(beagle_available() ? beagle_version() : "N/A")")
    println("="^122)

    aln1610 = read_fasta(joinpath(EBOV_DIR, "Makona_1610.fasta"), DNAAlphabet())
    dates1610 = [parse_ebov_date(l) for l in aln1610.taxa]
    mcc_nwk = read_nexus_tree_str(joinpath(EBOV_DIR, "Makona_1610.MCC.tree"))
    mcc_tr = read_newick(mcc_nwk; rooted = true, min_branch_length = 1e-7)
    d_tr = [parse_ebov_date(l) for l in mcc_tr.tip_labels]
    mcc_tr.tip_dates .= d_tr
    mcc_tr.max_tip_date = maximum(d_tr)

    modes = isempty(ARGS) ? ["all"] : lowercase.(ARGS)
    want(k) = ("all" in modes) || (k in modes)

    want("a") && run_exp_a(aln1610, dates1610, mcc_tr)
    if want("b") || want("b1") || want("b2")
        run_exp_b(aln1610, dates1610, mcc_tr;
                  do_b1 = want("b") || want("b1"),
                  do_b2 = want("b") || want("b2"))
    end
    want("c") && run_exp_c(mcc_tr)
    want("d") && run_exp_d(aln1610, dates1610)
end

main()
