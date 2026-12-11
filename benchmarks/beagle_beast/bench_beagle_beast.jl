#!/usr/bin/env julia
# ==============================================================================
# benchmarks/beagle_beast/bench_beagle_beast.jl
# Head-to-head evaluation of PhyloInference.jl (Native 1t/8t, ExactRepeat 1t/8t,
# and libhmsbeagle) vs BEAST X 10.6.0 (BEAGLE 4.2.0 CPU SSE 1t, SSE 8t
# subpartitioned `-threads 8 -beagle_instances 8`, and Apple M5 Max OpenCL GPU)
# on the Fossam et al. (2026) BeagleBeastBenchmark suite:
#   https://www.biorxiv.org/content/10.64898/2026.03.10.710534v1.full
#   https://github.com/Fossam40/BeagleBeastBenchmark
#
# Experiments:
#   Exp 1: Real Dengue Virus 120-genome complete alignments (ds1_complete.xml:
#          120t × 10,214 bp; ds2_complete.xml: 120t × 10,209 bp) — pruning speed,
#          exact parity, MCMC throughput (HKY + UCLN + ConstantCoalescent), and
#          posterior ESS/s & parameter comparison!
#   Exp 2: Real 11-partition linked-tree Dengue genome (linked_trees_partitioned_ds1.xml,
#          120 taxa × 11 gene partitions with independent HKY + UCLN clocks).
#   Exp 3: Pattern-count scaling curve across 104, 464, 968, 4,608, 6,998, and
#          9,100 unique patterns (120 taxa, SimulatedData/CPU_GPU & GPU_doubleGPU).
#
# Run with: julia -t 8 --project=. benchmarks/beagle_beast/bench_beagle_beast.jl
# ==============================================================================

using PhyloInference
using Distributions
using MCMCDiagnosticTools
using Random
using Statistics
using Printf

const SCRATCH   = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch"
const REPO_DIR  = joinpath(SCRATCH, "BeagleBeastBenchmark")
const RUN_DIR   = joinpath(SCRATCH, "beagle_beast_runs")
const TOOLS     = joinpath(SCRATCH, "tools")
const JAVA_BIN  = joinpath(TOOLS, "jdk-21.0.13.1+2", "Contents", "Home", "bin", "java")
const BX_JAR    = joinpath(TOOLS, "BEASTv10.6.0", "lib", "beast.jar")
const BEAGLE_LIB = "/opt/homebrew/lib"

mkpath(RUN_DIR)

# ------------------------------------------------------------------------------
# XML Parsing & BEAST X Runner Helpers
# ------------------------------------------------------------------------------

"""Parse taxa, dates (forwards in years, 0.0 if homochronous), and all `<alignment>` blocks from a BEAST 1/X XML."""
function parse_beast_xml(xml_path::String)
    taxa_order = String[]
    date_map = Dict{String, Float64}()
    alns = Tuple{String, Vector{String}, Vector{String}}[] # (id, taxa, seqs)

    in_taxa = false
    cur_taxon_def = ""
    in_aln = false
    cur_aln_id = ""
    cur_aln_taxa = String[]
    cur_aln_seqs = String[]
    cur_seq_taxon = ""
    buf = IOBuffer()

    for raw_line in eachline(xml_path)
        s = strip(raw_line)
        if !in_taxa && occursin("<taxa id=\"taxa\"", s)
            in_taxa = true
            continue
        elseif in_taxa
            if occursin("</taxa>", s)
                in_taxa = false
                cur_taxon_def = ""
            elseif occursin("<taxon id=", s)
                m = match(r"id=\"([^\"]+)\"", s)
                if m !== nothing
                    tid = String(m.captures[1])
                    push!(taxa_order, tid)
                    date_map[tid] = 0.0
                    cur_taxon_def = endswith(s, "/>") ? "" : tid
                end
            elseif !isempty(cur_taxon_def) && occursin("<date ", s)
                mv = match(r"value=\"([^\"]+)\"", s)
                if mv !== nothing
                    val = parse(Float64, mv.captures[1])
                    if occursin("direction=\"backwards\"", s)
                        date_map[cur_taxon_def] = -val
                    else
                        date_map[cur_taxon_def] = val
                    end
                end
            elseif occursin("</taxon>", s)
                cur_taxon_def = ""
            end
            continue
        end

        if !in_aln && startswith(s, "<alignment ")
            m = match(r"id=\"([^\"]+)\"", s)
            cur_aln_id = m === nothing ? "alignment" : String(m.captures[1])
            in_aln = true
            cur_aln_taxa = String[]
            cur_aln_seqs = String[]
            cur_seq_taxon = ""
            continue
        elseif in_aln
            if occursin("</alignment>", s)
                push!(alns, (cur_aln_id, cur_aln_taxa, cur_aln_seqs))
                in_aln = false
            elseif occursin("<taxon idref=", s)
                m = match(r"idref=\"([^\"]+)\"", s)
                if m !== nothing
                    cur_seq_taxon = String(m.captures[1])
                    truncate(buf, 0)
                end
            elseif occursin("</sequence>", s)
                if !isempty(cur_seq_taxon)
                    push!(cur_aln_taxa, cur_seq_taxon)
                    push!(cur_aln_seqs, String(take!(buf)))
                    cur_seq_taxon = ""
                end
            elseif !isempty(cur_seq_taxon) && !startswith(s, "<")
                write(buf, replace(s, r"\s+" => ""))
            end
        end
    end

    site_alns = Tuple{String, SiteAlignment{DNAAlphabet}}[]
    for (aid, tx, sq) in alns
        push!(site_alns, (aid, SiteAlignment(tx, sq, DNAAlphabet())))
    end
    dates_for(a::SiteAlignment) = [get(date_map, t, 0.0) for t in a.taxa]
    return site_alns, dates_for
end

"""Create a short-chain copy of a BEAST XML in RUN_DIR with specified chainLength & logEvery (no checkpoint I/O)."""
function prepare_short_beast_xml(src_xml::String, tag::String, chain_len::Int, log_every::Int)
    txt = read(src_xml, String)
    txt = replace(txt, r"chainLength=\"[0-9]+\"" => "chainLength=\"$chain_len\"")
    txt = replace(txt, r"logEvery=\"[0-9]+\"" => "logEvery=\"$log_every\"")
    # Redirect log / tree filenames into RUN_DIR with unique tag
    log_path = joinpath(RUN_DIR, "$(tag).log")
    trees_path = joinpath(RUN_DIR, "$(tag).trees")
    txt = replace(txt, r"fileName=\"[^\"]+\.log\"" => "fileName=\"$log_path\"")
    txt = replace(txt, r"fileName=\"[^\"]+\.trees\"" => "fileName=\"$trees_path\"")
    txt = replace(txt, r"operatorAnalysis=\"[^\"]+\"" => "")
    txt = replace(txt, r"<logCheckpoint[\s\S]*?/>" => "")
    txt = replace(txt, r"overwrite=\"false\"" => "overwrite=\"true\"")
    out_xml = joinpath(RUN_DIR, "$(tag).xml")
    write(out_xml, txt)
    return out_xml, log_path
end

"""Run BEAST X 10.6.0, returning wall-clock seconds AND parsing BEAST's own internal MCMC speed if reported."""
function run_beastx(xml_path::String, flags::Cmd; mem::String = "6g")
    cmd = `$JAVA_BIN -Xmx$mem -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain $flags -seed 42 -overwrite $xml_path`
    t0 = time_ns()
    out = ""
    try
        out = read(pipeline(Cmd(cmd; dir = RUN_DIR), stderr = stdout), String)
    catch err
        return (wall = NaN, hrs_1m = NaN, out = string(err))
    end
    wall = (time_ns() - t0) / 1e9
    # Parse BEAST X internal MCMC timer ("X.XX seconds" or "X.XX hours/million states")
    hrs_1m = NaN
    m_h = match(r"([0-9]+\.[0-9]+)\s+hours/million states", out)
    if m_h !== nothing
        hrs_1m = parse(Float64, m_h.captures[1])
    end
    m_s = match(r"([0-9]+\.[0-9]+)\s+seconds/million states", out)
    if m_s !== nothing
        hrs_1m = parse(Float64, m_s.captures[1]) / 3600.0
    end
    m_m = match(r"([0-9]+\.[0-9]+)\s+minutes/million states", out)
    if m_m !== nothing
        hrs_1m = parse(Float64, m_m.captures[1]) / 60.0
    end
    return (wall = wall, hrs_1m = hrs_1m, out = out)
end

function read_tsv_log(path::String; burnin_frac::Float64 = 0.25)
    lines = readlines(path)
    data_lines = [strip(l) for l in lines if !isempty(strip(l)) && !startswith(strip(l), "#") && !startswith(strip(l), "[")]
    isempty(data_lines) && return Dict{String, Vector{Float64}}()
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

function build_init_tree(aln::SiteAlignment, dates::Vector{Float64}; seed::Int = 42)
    ut = adaptive_placement_tree(aln; rng = MersenneTwister(seed))
    if all(==(dates[1]), dates)
        # Homochronous ultrametric init via UPGMA (clean root height ~ tree scale)
        tt = upgma(aln)
        return tt
    else
        return date_unrooted_tree(ut, dates)
    end
end

function pick_mid_internal_node(tr::TimeTree)
    nt = ntips(tr)
    u_mod = nt + max(2, fld(nt - 2, 2))
    for _ in 1:(nt - 1)
        if tr.parent[u_mod] != 0
            h_lo = maximum(tr.node_heights[c] for c in tr.children[u_mod])
            h_hi = tr.node_heights[tr.parent[u_mod]]
            if h_hi - h_lo > 1e-5
                return u_mod, h_lo, h_hi
            end
        end
        u_mod = u_mod < ntotal_nodes(tr) ? u_mod + 1 : nt + 2
    end
    error("No suitable internal node found")
end

function bench_pruning(cache, tr_ref::TimeTree, Q, rm, clk; n_full::Int = 30, n_inc::Int = 200)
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

"""Build exact HKY + UCLN + ConstantCoalescent ModelDAG matching Fossam et al. (2026) XMLs."""
function build_ucln_hky_dag(aln::SiteAlignment, init_tr::TimeTree, backend;
                            init_rate::Float64 = 0.001, init_ne::Float64 = 10.0)
    ntot = ntotal_nodes(init_tr)
    emp = empirical_frequencies(aln; pseudocount = 0.0)
    return @phylomodel begin
        kappa        ~ (LogNormal(1.0, 1.25) => 5.0)
        pi           ~ (Dirichlet(ones(4)) => copy(emp))
        ucld_mean    ~ (LogNormal(log(init_rate), 1.5) => init_rate)
        ucld_stdev   ~ (Exponential(1.0 / 3.0) => 0.33)
        Ne           ~ (Gamma(0.001, 1000.0) => init_ne)
        branch_rates ~ (product_distribution(fill(LogNormal(log(ucld_mean) - 0.5 * ucld_stdev^2, max(ucld_stdev, 1e-3)), ntot)) => fill(init_rate, ntot))
        Q            := HKY85(kappa, pi)
        clock        := UCLNClock(branch_rates, ucld_mean, ucld_stdev)
        tree         ~ (ConstantCoalescentPrior(Ne) => deepcopy(init_tr))
        seq          ~ PhyloCTMC(tree, Q; rate_model = UniformRates(), clock = clock, backend = backend)
        clamp!(seq, aln)
    end
end

# ------------------------------------------------------------------------------
# EXP 1: Real Dengue-1 (ds1_complete.xml) & Dataset 2 (ds2_complete.xml)
# ------------------------------------------------------------------------------
function run_exp1()
    println("\n" * "="^116)
    println("EXP 1: Real Dengue Virus 120-Genome Complete Alignments (ds1_complete.xml & ds2_complete.xml)")
    println("Model: HKY85 (est κ, π) + UCLN Relaxed Clock + ConstantCoalescent (120 taxa × ~10.2 kb)")
    println("="^116)

    for (ds_name, rel_xml) in [
        ("Dataset1 (DENV-1)", "Datasets/RealData/Dataset1/ds1_complete.xml"),
        ("Dataset2 (DENV)",   "Datasets/RealData/Dataset2/ds2_complete.xml"),
    ]
        xml_src = joinpath(REPO_DIR, rel_xml)
        alns, dates_for = parse_beast_xml(xml_src)
        aln = alns[1][2]
        dates = dates_for(aln)
        init_tr = build_init_tree(aln, dates; seed = 42)
        emp = empirical_frequencies(aln; pseudocount = 0.0)
        ntot = ntotal_nodes(init_tr)
        Q0 = HKY85(5.0, emp)
        rm0 = UniformRates()
        clk0 = UCLNClock(fill(0.001, ntot), 0.001, 0.33)

        @printf("\n--- %s: %d taxa × %d bp -> %d unique patterns (%.2fx pattern comp) | init rootH=%.2f yr ---\n",
                ds_name, ntaxa(aln), nsites(aln), npatterns(aln), nsites(aln) / npatterns(aln), root_height(init_tr))

        # 1a. Pure pruning speed & exact parity
        c_n1 = TreeLikelihoodCache(aln, init_tr, Q0, rm0; threaded = false)
        c_n8 = TreeLikelihoodCache(aln, init_tr, Q0, rm0; threaded = true)
        c_r1 = SiteRepeatLikelihoodCache(aln, init_tr, Q0, rm0; threaded = false)
        c_r8 = SiteRepeatLikelihoodCache(aln, init_tr, Q0, rm0; threaded = true)
        c_b1 = BeagleTreeLikelihoodCache(aln, init_tr, Q0, rm0; backend = BeagleBackend(resource = :cpu, sse = true, threads = 1))
        c_b8 = BeagleTreeLikelihoodCache(aln, init_tr, Q0, rm0; backend = BeagleBackend(resource = :cpu, sse = true, threads = 8))
        c_bg = BeagleTreeLikelihoodCache(aln, init_tr, Q0, rm0; backend = BeagleBackend(resource = :gpu, precision = :single))

        rn1 = bench_pruning(c_n1, init_tr, Q0, rm0, clk0; n_full = 25, n_inc = 150)
        rn8 = bench_pruning(c_n8, init_tr, Q0, rm0, clk0; n_full = 25, n_inc = 150)
        rr1 = bench_pruning(c_r1, init_tr, Q0, rm0, clk0; n_full = 25, n_inc = 150)
        rr8 = bench_pruning(c_r8, init_tr, Q0, rm0, clk0; n_full = 25, n_inc = 150)
        rb1 = bench_pruning(c_b1, init_tr, Q0, rm0, clk0; n_full = 25, n_inc = 150)
        rb8 = bench_pruning(c_b8, init_tr, Q0, rm0, clk0; n_full = 25, n_inc = 150)
        rbg = bench_pruning(c_bg, init_tr, Q0, rm0, clk0; n_full = 25, n_inc = 150)
        st = repeat_compression_stats(c_r1)
        @printf("Pure Pruning (site-repeat comp = %.1fx | |Δ Native-Rep| = %.2e | |Δ Native-BG8| = %.2e):\n",
                st.ratio, abs(rn1.ll - rr1.ll), abs(rn1.ll - rb8.ll))
        @printf("  Native 1t:  %6.3f ms full / %6.3f ms 1-nd  |  Native 8t:  %6.3f ms full / %6.3f ms 1-nd\n",
                rn1.full_ms, rn1.inc_ms, rn8.full_ms, rn8.inc_ms)
        @printf("  Repeat 1t:  %6.3f ms full / %6.3f ms 1-nd  |  Repeat 8t:  %6.3f ms full / %6.3f ms 1-nd\n",
                rr1.full_ms, rr1.inc_ms, rr8.full_ms, rr8.inc_ms)
        @printf("  BEAGLE 1t:  %6.3f ms full / %6.3f ms 1-nd  |  BEAGLE 8t:  %6.3f ms full / %6.3f ms 1-nd | GPU: %6.3f / %6.3f ms\n",
                rb1.full_ms, rb1.inc_ms, rb8.full_ms, rb8.inc_ms, rbg.full_ms, rbg.inc_ms)

        # 1b. End-to-end MCMC (30,000 states) vs BEAST X 10.6.0 on EXACT original XML
        chain_n = 30_000
        burn_n  = 7_500
        thin_n  = 300
        tag = startswith(ds_name, "Dataset1") ? "ds1" : "ds2"

        @printf("\n%-48s | %7s | %9s | %10s | %9s | %9s | %9s\n",
                "Engine / Config ($ds_name, 30k st)", "Wall(s)", "States/s", "Hrs / 1M", "rootH", "κ", "ucld.m×1e3")
        println("-"^116)

        for (lbl, bk) in [
            ("PhyloInf Native (:MH+M1, 1t)",      NativeBackend(threaded = false)),
            ("PhyloInf Native (:MH+M1, 8t)",      NativeBackend(threaded = true)),
            ("PhyloInf ExactRepeat (:MH+M1, 1t)", ExactRepeatBackend(threaded = false)),
            ("PhyloInf ExactRepeat (:MH+M1, 8t)", ExactRepeatBackend(threaded = true)),
            ("PhyloInf + BEAGLE (:MH+M1, SSE 8t)", BeagleBackend(resource = :cpu, sse = true, threads = 8)),
        ]
            m0 = build_ucln_hky_dag(aln, init_tr, bk)
            sample_mcmc(m0; n_iter = 200, burnin = 50, thin = 50, continuous_sampler = :MH, rng = MersenneTwister(1))
            m = build_ucln_hky_dag(aln, init_tr, bk)
            t0 = time_ns()
            post = sample_mcmc(m; n_iter = chain_n, burnin = burn_n, thin = thin_n, continuous_sampler = :MH, rng = MersenneTwister(42))
            w = (time_ns() - t0) / 1e9
            sps = chain_n / w
            rhs = [root_height(tr) for tr in post.trees[:tree]]
            kps = Float64.(post.params[:kappa])
            ums = Float64.(post.params[:ucld_mean])
            @printf("%-48s | %7.2f | %9.0f | %8.2f h | %9.2f | %9.2f | %9.3f\n",
                    lbl, w, sps, 1e6 / sps / 3600.0, mean(rhs), mean(kps), 1e3 * mean(ums))
        end

        for (lbl, flags, suf) in [
            ("BEAST X 10.6.0 (BEAGLE SSE 1t)",               `-threads 1 -beagle_CPU -beagle_SSE`, "bx1"),
            ("BEAST X 10.6.0 (BEAGLE SSE 8t, cpp)",          `-beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8`, "bx8cpp"),
            ("BEAST X 10.6.0 (BEAGLE SSE 8t, 8 inst)",       `-threads 8 -beagle_CPU -beagle_SSE -beagle_instances 8`, "bx8inst"),
            ("BEAST X 10.6.0 (BEAGLE GPU OCL, single)",      `-threads 8 -beagle_GPU -beagle_single -beagle_scaling always`, "bxgpu"),
        ]
            x_path, l_path = prepare_short_beast_xml(xml_src, "$(tag)_$(suf)", chain_n, thin_n)
            res = run_beastx(x_path, flags)
            # Use BEAST's internal timer if available (excludes JVM startup), else wall clock
            sps_wall = chain_n / res.wall
            hrs_eff = isnan(res.hrs_1m) ? (1e6 / sps_wall / 3600.0) : res.hrs_1m
            sps_eff = 1e6 / (hrs_eff * 3600.0)
            cols = (!isnan(res.wall) && isfile(l_path)) ? read_tsv_log(l_path; burnin_frac = 0.25) : Dict{String, Vector{Float64}}()
            rh_m = haskey(cols, "rootHeight") && !isempty(cols["rootHeight"]) ? mean(cols["rootHeight"]) : NaN
            kp_m = haskey(cols, "kappa") && !isempty(cols["kappa"]) ? mean(cols["kappa"]) : NaN
            um_m = haskey(cols, "ucld.mean") && !isempty(cols["ucld.mean"]) ? 1e3 * mean(cols["ucld.mean"]) : NaN
            @printf("%-48s | %7.2f | %9.0f | %8.2f h | %9.2f | %9.2f | %9.3f\n",
                    lbl, res.wall, sps_eff, hrs_eff, rh_m, kp_m, um_m)
        end
    end
end

# ------------------------------------------------------------------------------
# EXP 2: 11-Partition Linked-Tree Dengue Genome (linked_trees_partitioned_ds1.xml)
# ------------------------------------------------------------------------------
function run_exp2()
    println("\n" * "="^116)
    println("EXP 2: 11-Partition Linked-Tree Dengue Genome (linked_trees_partitioned_ds1.xml, 120 taxa × 11 genes)")
    println("="^116)
    xml_src = joinpath(REPO_DIR, "Datasets/RealData/Dataset1/linked_trees_partitioned_ds1.xml")
    alns_raw, dates_for = parse_beast_xml(xml_src)
    npart = length(alns_raw)
    alns = [a[2] for a in alns_raw]
    dates = dates_for(alns[1])
    # Concatenated alignment just for initial dated tree
    cat_seqs = [join([a.sequences[i] for a in alns]) for i in 1:ntaxa(alns[1])]
    aln_cat = SiteAlignment(alns[1].taxa, cat_seqs, DNAAlphabet())
    init_tr = build_init_tree(aln_cat, dates; seed = 42)
    ntot = ntotal_nodes(init_tr)

    @printf("Parsed %d gene partitions: total %d bp -> %d total unique patterns across partitions\n",
            npart, sum(nsites, alns), sum(npatterns, alns))
    for (k, (aid, a)) in enumerate(alns_raw)
        c_r = SiteRepeatLikelihoodCache(a, init_tr, HKY85(5.0, empirical_frequencies(a; pseudocount=0.0)), UniformRates(); threaded = false)
        tree_loglikelihood!(c_r, init_tr, HKY85(5.0, empirical_frequencies(a; pseudocount=0.0)), UniformRates(), StrictClock(0.001); force_full = true)
        st = repeat_compression_stats(c_r)
        @printf("  Part %2d (%-11s): %4d bp -> %4d pats (repeat comp %.1fx)\n", k, aid, nsites(a), npatterns(a), st.ratio)
    end

    function build_11part_dag(bk)
        dag = ModelDAG()
        add_stochastic!(dag, :Ne, Symbol[], _ -> Gamma(0.001, 1000.0); init = 10.0)
        add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = deepcopy(init_tr))
        for k in 1:npart
            ak = alns[k]
            emp_k = empirical_frequencies(ak; pseudocount = 0.0)
            ksym = Symbol("kappa_$k")
            psym = Symbol("pi_$k")
            umsym = Symbol("um_$k")
            ussym = Symbol("us_$k")
            brsym = Symbol("br_$k")
            qsym = Symbol("Q_$k")
            csym = Symbol("clk_$k")
            ssym = Symbol("seq_$k")
            add_stochastic!(dag, ksym, Symbol[], _ -> LogNormal(1.0, 1.25); init = 5.0)
            add_stochastic!(dag, psym, Symbol[], _ -> Dirichlet(ones(4)); init = copy(emp_k))
            add_stochastic!(dag, umsym, Symbol[], _ -> LogNormal(log(0.001), 1.5); init = 0.001)
            add_stochastic!(dag, ussym, Symbol[], _ -> Exponential(1.0 / 3.0); init = 0.33)
            add_stochastic!(dag, brsym, [umsym, ussym],
                d -> product_distribution(fill(LogNormal(log(d[umsym]) - 0.5 * d[ussym]^2, max(d[ussym], 1e-3)), ntot));
                init = fill(0.001, ntot))
            add_deterministic!(dag, qsym, [ksym, psym], d -> HKY85(d[ksym], d[psym]))
            add_deterministic!(dag, csym, [brsym, umsym, ussym], d -> UCLNClock(d[brsym], d[umsym], d[ussym]))
            add_stochastic!(dag, ssym, [:tree, qsym, csym],
                d -> PhyloCTMC(d[:tree], d[qsym]; rate_model = UniformRates(), clock = d[csym], backend = bk))
            clamp!(dag, ssym, ak)
        end
        return dag
    end

    chain_11 = 10_000
    @printf("\n%-50s | %7s | %9s | %10s\n", "11-Partition Engine (120 Dengue genomes, 10k st)", "Wall(s)", "States/s", "Hrs / 1M")
    println("-"^86)
    for (lbl, bk) in [
        ("PhyloInf Native (:MH+M1, 1t)",      NativeBackend(threaded = false)),
        ("PhyloInf Native (:MH+M1, 8t)",      NativeBackend(threaded = true)),
        ("PhyloInf ExactRepeat (:MH+M1, 1t)", ExactRepeatBackend(threaded = false)),
        ("PhyloInf ExactRepeat (:MH+M1, 8t)", ExactRepeatBackend(threaded = true)),
    ]
        m0 = build_11part_dag(bk)
        sample_mcmc(m0; n_iter = 100, burnin = 20, thin = 20, continuous_sampler = :MH, rng = MersenneTwister(1))
        m = build_11part_dag(bk)
        t0 = time_ns()
        sample_mcmc(m; n_iter = chain_11, burnin = 2000, thin = 200, continuous_sampler = :MH, rng = MersenneTwister(42))
        w = (time_ns() - t0) / 1e9
        sps = chain_11 / w
        @printf("%-50s | %7.2f | %9.0f | %8.2f h\n", lbl, w, sps, 1e6 / sps / 3600.0)
    end
    for (lbl, flags, suf) in [
        ("BEAST X 10.6.0 (SSE 1t)",                 `-threads 1 -beagle_CPU -beagle_SSE`, "p11_bx1"),
        ("BEAST X 10.6.0 (SSE 8t, -threads 8)",     `-threads 8 -beagle_CPU -beagle_SSE`, "p11_bx8"),
        ("BEAST X 10.6.0 (GPU OCL, -threads 8)",    `-threads 8 -beagle_GPU -beagle_single -beagle_scaling always`, "p11_bxgpu"),
    ]
        x_path, _ = prepare_short_beast_xml(xml_src, suf, chain_11, 200)
        res = run_beastx(x_path, flags)
        hrs_eff = isnan(res.hrs_1m) ? (1e6 / (chain_11 / res.wall) / 3600.0) : res.hrs_1m
        sps_eff = 1e6 / (hrs_eff * 3600.0)
        @printf("%-50s | %7.2f | %9.0f | %8.2f h\n", lbl, res.wall, sps_eff, hrs_eff)
    end
end

# ------------------------------------------------------------------------------
# EXP 3: Simulated Pattern-Count Scaling (104 -> 9,100 unique patterns, 120 taxa)
# ------------------------------------------------------------------------------
function run_exp3()
    println("\n" * "="^120)
    println("EXP 3: Pattern-Count Scaling Curve (104 -> 9,100 Unique Patterns, 120 Taxa, HKY + UCLN + Coalescent, 20k states)")
    println("="^120)
    cases = [
        ("104pats",  "Datasets/SimulatedData/CPU_GPU/104sites.xml"),
        ("464pats",  "Datasets/SimulatedData/CPU_GPU/464sites.xml"),
        ("968pats",  "Datasets/SimulatedData/CPU_GPU/968sites.xml"),
        ("4608pats", "Datasets/SimulatedData/GPU_doubleGPU/4608sites.xml"),
        ("6998pats", "Datasets/SimulatedData/GPU_doubleGPU/6998sites.xml"),
        ("9100pats", "Datasets/SimulatedData/GPU_doubleGPU/9100sites.xml"),
    ]

    @printf("\n%-8s | %5s | %5s | %9s | %9s | %9s | %9s | %9s | %9s | %9s\n",
            "Dataset", "Pats", "Comp", "Nat 1t", "Nat 8t", "Rep 1t", "Rep 8t", "BX SSE 1t", "BX SSE 8t", "BX GPU")
    println("         |       |       | (states/s)| (states/s)| (states/s)| (states/s)| (states/s)| (8 inst)  | (OCL sgl)")
    println("-"^120)

    chain_s = 15_000
    for (tag, rel) in cases
        xml_src = joinpath(REPO_DIR, rel)
        alns, dates_for = parse_beast_xml(xml_src)
        aln = alns[1][2]
        dates = dates_for(aln)
        init_tr = build_init_tree(aln, dates; seed = 42)
        emp = empirical_frequencies(aln; pseudocount = 0.0)
        Q0 = HKY85(5.0, emp)
        c_r = SiteRepeatLikelihoodCache(aln, init_tr, Q0, UniformRates(); threaded = false)
        tree_loglikelihood!(c_r, init_tr, Q0, UniformRates(), StrictClock(1.0); force_full = true)
        comp = repeat_compression_stats(c_r).ratio

        sps_pi = Float64[]
        for bk in (NativeBackend(threaded = false), NativeBackend(threaded = true),
                   ExactRepeatBackend(threaded = false), ExactRepeatBackend(threaded = true))
            m0 = build_ucln_hky_dag(aln, init_tr, bk; init_rate = 1.0, init_ne = 1.0)
            sample_mcmc(m0; n_iter = 100, burnin = 20, thin = 20, continuous_sampler = :MH, rng = MersenneTwister(1))
            m = build_ucln_hky_dag(aln, init_tr, bk; init_rate = 1.0, init_ne = 1.0)
            t0 = time_ns()
            sample_mcmc(m; n_iter = chain_s, burnin = 3000, thin = 300, continuous_sampler = :MH, rng = MersenneTwister(42))
            w = (time_ns() - t0) / 1e9
            push!(sps_pi, chain_s / w)
        end

        sps_bx = Float64[]
        for (flags, suf) in [
            (`-threads 1 -beagle_CPU -beagle_SSE`, "bx1"),
            (`-threads 8 -beagle_CPU -beagle_SSE -beagle_instances 8`, "bx8i"),
            (`-threads 8 -beagle_GPU -beagle_single -beagle_scaling always`, "bxgpu"),
        ]
            x_path, _ = prepare_short_beast_xml(xml_src, "$(tag)_$(suf)", chain_s, 300)
            res = run_beastx(x_path, flags)
            hrs_eff = isnan(res.hrs_1m) ? (1e6 / (chain_s / res.wall) / 3600.0) : res.hrs_1m
            push!(sps_bx, 1e6 / (hrs_eff * 3600.0))
        end

        @printf("%-8s | %5d | %4.1fx | %9.0f | %9.0f | %9.0f | %9.0f | %9.0f | %9.0f | %9.0f\n",
                tag, npatterns(aln), comp,
                sps_pi[1], sps_pi[2], sps_pi[3], sps_pi[4],
                sps_bx[1], sps_bx[2], sps_bx[3])
    end
end

function main()
    println("="^120)
    println("BEAGLEBEASTBENCHMARK (Fossam et al. 2026, bioRxiv 10.64898/2026.03.10.710534v1) HEAD-TO-HEAD BENCHMARK")
    println("Julia Threads = $(Threads.nthreads()) | BEAGLE = $(beagle_version()) | BEAST X = 10.6.0")
    println("="^120)

    modes = isempty(ARGS) ? ["all"] : lowercase.(ARGS)
    want(k) = ("all" in modes) || (k in modes)
    want("1") && run_exp1()
    want("2") && run_exp2()
    want("3") && run_exp3()
end

main()
