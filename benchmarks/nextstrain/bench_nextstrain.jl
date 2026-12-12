using PhyloInference, Distributions, MCMCDiagnosticTools, Random, Statistics, Printf

const NS_ROOT = @__DIR__
const DATA_DIR = joinpath(NS_ROOT, "data")
const MANIFEST = joinpath(NS_ROOT, "manifest.tsv")
const OUT_DIR = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/nextstrain_bench"
mkpath(OUT_DIR)

const TOOLS = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/tools"
const JAVA = joinpath(TOOLS, "jdk-21.0.13.1+2", "Contents", "Home", "bin", "java")
const BX_JAR = joinpath(TOOLS, "BEASTv10.6.0", "lib", "beast.jar")
const BEAGLE_LIB = "/opt/homebrew/lib"

safe_ess(v) = (length(v) >= 20 && std(v) > 1e-15) ? max(0.0, Float64(MCMCDiagnosticTools.ess(reshape(collect(v), :, 1)))) : 0.0

function load_nextstrain_dataset(name::String)
    d = joinpath(DATA_DIR, name)
    aln = read_fasta(joinpath(d, "aligned.fasta"), DNAAlphabet())
    dmap = Dict{String, Float64}()
    for l in readlines(joinpath(d, "dates.tsv"))[2:end]
        ps = split(l, "\t")
        length(ps) >= 2 && (dmap[ps[1]] = parse(Float64, ps[2]))
    end
    dts = Float64[dmap[t] for t in aln.taxa]
    return aln, dts
end

function set_h!(tr::TimeTree, u::Int, h::Float64)
    tr.node_heights[u] = h
    for c in tr.children[u]; tr.branch_length[c] = h - tr.node_heights[c]; end
    p = tr.parent[u]
    p != 0 && (tr.branch_length[u] = tr.node_heights[p] - h)
    mark_dirty_to_root!(tr, u)
end

function read_tsv_log(path; burnin_frac = 0.30)
    ls = [strip(l) for l in readlines(path) if !isempty(strip(l)) && !startswith(strip(l), "#") && !startswith(strip(l), "[")]
    hs = String.(split(ls[1], "\t")); rows = ls[2:end]
    kept = rows[max(1, floor(Int, burnin_frac * length(rows)) + 1):end]
    cols = Dict(h => Float64[] for h in hs)
    for r in kept
        ps = split(r, "\t"); length(ps) == length(hs) || continue
        for (h, v) in zip(hs, ps); fv = tryparse(Float64, v); push!(cols[h], fv === nothing ? NaN : fv); end
    end
    return cols
end

function build_strict_dag(aln, tr_init, pi_emp, ne_med, backend)
    d = ModelDAG()
    add_constant!(d, :pi, pi_emp)
    add_stochastic!(d, :kappa, Symbol[], _ -> LogNormal(log(5.0), 1.0); init = 5.0)
    add_stochastic!(d, :alpha, Symbol[], _ -> Exponential(1.0); init = 0.5)
    add_stochastic!(d, :rate,  Symbol[], _ -> LogNormal(log(0.001), 1.5); init = 0.001)
    add_stochastic!(d, :Ne,    Symbol[], _ -> LogNormal(log(ne_med), 1.5); init = ne_med)
    add_deterministic!(d, :Q, [:kappa, :pi], x -> HKY85(x[:kappa], x[:pi]))
    add_deterministic!(d, :rhas, [:alpha], x -> DiscreteGamma(x[:alpha], 4; method = :median))
    add_deterministic!(d, :clock, [:rate], x -> StrictClock(x[:rate]))
    add_stochastic!(d, :tree, [:Ne], x -> ConstantCoalescentPrior(x[:Ne]); init = copy(tr_init))
    add_stochastic!(d, :seq, [:tree, :Q, :rhas, :clock],
        x -> PhyloCTMC(x[:tree], x[:Q]; rate_model = x[:rhas], clock = x[:clock], backend = backend))
    clamp!(d, :seq, aln)
    evaluate!(d; force_full = true)
    return d
end

function bench_pruning(bk, aln, tr0, sub, rm, clk)
    tr = copy(tr0)
    c = make_likelihood_cache(bk, aln, tr, sub, rm)
    ll = tree_loglikelihood!(c, tr, sub, rm, clk; force_full = true)
    ratio = c isa SiteRepeatLikelihoodCache ? repeat_compression_stats(c).ratio : 1.0
    # Time full-tree pruning
    nff = npatterns(aln) > 3000 ? 30 : 120
    t0 = time_ns()
    for _ in 1:nff
        tree_loglikelihood!(c, tr, sub, rm, clk; force_full = true)
    end
    t_ff = (time_ns() - t0) / (nff * 1e3)
    # Time 1-node height move (50% accept, 50% rollback)
    rng = MersenneTwister(42)
    nt = ntips(tr); ntot = ntotal_nodes(tr)
    nh = npatterns(aln) > 3000 ? 400 : 1200
    t0 = time_ns()
    for i in 1:nh
        u = rand(rng, (nt + 1):ntot)
        old_h = tr.node_heights[u]
        lo = max(tr.node_heights[tr.children[u][1]], tr.node_heights[tr.children[u][2]])
        hi = tr.parent[u] == 0 ? old_h * 1.4 : tr.node_heights[tr.parent[u]]
        new_h = lo + 0.5 * (hi - lo) + 0.001 * (hi - lo) * ((i % 2 == 0) ? 1 : -1)
        checkpoint_cache!(c)
        set_h!(tr, u, new_h)
        tree_loglikelihood!(c, tr, sub, rm, clk)
        set_h!(tr, u, old_h)
        if i % 2 == 0
            rollback_cache!(c); clear_dirty!(tr)
        else
            tree_loglikelihood!(c, tr, sub, rm, clk)
        end
    end
    t_1h = (time_ns() - t0) / (nh * 1e3)
    return (ll = ll, t_ff = t_ff, t_1h = t_1h, ratio = ratio, cname = string(typeof(c).name.name))
end

function run_stage1_all_pathogens()
    rows = [split(l, "\t") for l in readlines(MANIFEST)[2:end] if !isempty(strip(l))]
    println("\n" * "="^146)
    println("STAGE 1: NEXTSTRAIN PATHOGEN BENCHMARK SUITE ($(length(rows)) REAL VIRAL ALIGNMENTS, Apple M5 Max, threads=$(Threads.nthreads()))")
    println("="^146)
    @printf("%-15s | %4s | %7s | %5s | %5s | %8s | %8s | %8s | %8s | %-6s | %8s | %6s | %10s | %11s | %8s\n",
        "Pathogen", "Taxa", "Sites", "Pats", "RepX", "Nat_ff", "Rep_ff", "Nat_1h", "Rep_1h", "Auto", "MCMC st/s", "SPR%", "Mean logL", "tMRCA±SD", "Rate")
    println("-"^146)

    for r in rows
        nm = String(r[1])
        aln, dts = load_nextstrain_dataset(nm)
        max_d = maximum(dts); span = max(max_d - minimum(dts), 1.0)
        pi_emp = empirical_frequencies(aln; pseudocount = 0.0)
        ut = adaptive_placement_tree(aln; rng = MersenneTwister(42))
        tr_init = date_unrooted_tree(ut, dts)
        sub = HKY85(5.0, pi_emp)
        rm = DiscreteGamma(0.5, 4; method = :median)
        clk = StrictClock(1e-3)

        bn = bench_pruning(NativeBackend(threaded = true), aln, tr_init, sub, rm, clk)
        br = bench_pruning(ExactRepeatBackend(threaded = true), aln, tr_init, sub, rm, clk)
        ba = bench_pruning(AutoBackend(threaded = true), aln, tr_init, sub, rm, clk)
        diff_nr = abs(bn.ll - br.ll)
        diff_na = abs(bn.ll - ba.ll)
        if !(diff_nr < 1e-8 && diff_na < 1e-8)
            @printf("  WARNING EXACTNESS DIFF on %s: |Nat-Rep|=%.3e |Nat-Auto|=%.3e\n", nm, diff_nr, diff_na)
        end

        # 6-second timed MCMC under AutoBackend + Bactrian + CachedFitch SPR (w=0.08*nt)
        ne_med = max(2.0, 0.5 * span)
        d = build_strict_dag(aln, tr_init, pi_emp, ne_med, AutoBackend(threaded = true))
        nt = ntaxa(aln)
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian,
                                lorentz_spr = true, lorentz_full_fitch = true, lorentz_weight = 0.08 * nt)
        # Short pilot to calibrate ~6s wall-clock step count
        dw = deepcopy(d)
        opw = default_operators(dw; continuous_sampler = :MH, proposal_kernel = :bactrian,
                                lorentz_spr = true, lorentz_full_fitch = true, lorentz_weight = 0.08 * nt)
        t_p0 = time_ns()
        sample_mcmc(dw; n_iter = 400, burnin = 100, thin = 100, operators = opw, rng = MersenneTwister(1))
        dt_p = (time_ns() - t_p0) / 1e9
        n_steps = clamp(round(Int, 6.0 * 400 / max(dt_p, 0.01)), 4_000, 120_000)
        burn = round(Int, 0.30 * n_steps)
        thin = max(20, div(n_steps - burn, 300))

        t0 = time_ns()
        post = sample_mcmc(d; n_iter = n_steps, burnin = burn, thin = thin, operators = ops, rng = MersenneTwister(101))
        ws = (time_ns() - t0) / 1e9
        tmrca = max_d .- Float64[root_height(t) for t in post.trees[:tree]]
        rt = Float64.(post.params[:rate])
        spr_acc = 0.0
        for (onm, ost) in post.operator_stats
            occursin("Lorentz", onm) && (spr_acc = 100.0 * acceptance_rate(ost))
        end
        auto_lbl = ba.cname == "TreeLikelihoodCache" ? "Native" : "Repeat"
        @printf("%-15s | %4d | %7d | %5d | %4.1fx | %6.0fus | %6.0fus | %6.0fus | %6.0fus | %-6s | %8.0f | %5.1f%% | %10.1f | %7.1f±%4.1f | %8.2e\n",
            nm, nt, nsites(aln), npatterns(aln), br.ratio, bn.t_ff, br.t_ff, bn.t_1h, br.t_1h,
            auto_lbl, n_steps / ws, spr_acc, mean(post.loglikelihood), mean(tmrca), std(tmrca), mean(rt))
    end
end

function run_stage2_vs_beastx()
    selected = [
        ("flu_h5n1_ha", 100_000, 5.0),
        ("rubella",     100_000, 20.0),
        ("dengue1",      60_000, 20.0),
        ("rsv_a",        60_000, 10.0),
        ("sars_cov_2",   60_000, 5.0),
        ("mpox",         40_000, 5.0),
    ]
    println("\n" * "="^134)
    println("STAGE 2: HEAD-TO-HEAD NEXTSTRAIN PATHOGENS — PhyloInference.jl (AutoBackend 8t) vs BEAST X 10.6.0 (BEAGLE SSE)")
    println("="^134)
    @printf("%-13s | %-28s | %6s | %7s | %10s | %10s | %9s | %6s | %6s | %5s | %6s | %6s\n",
        "Pathogen", "Engine", "Wall", "st/s", "Mean logL", "tMRCA±SD", "Rate", "kappa", "alpha", "MinE", "MinE/s", "MedE/s")
    println("-"^134)

    for (nm, n_steps, ne_med) in selected
        isdir(joinpath(DATA_DIR, nm)) || continue
        aln, dts = load_nextstrain_dataset(nm)
        max_d = maximum(dts)
        pi_emp = empirical_frequencies(aln; pseudocount = 0.0)
        ut = adaptive_placement_tree(aln; rng = MersenneTwister(42))
        tr_init = date_unrooted_tree(ut, dts)
        nwk = write_newick(tr_init)
        pi_str = join([@sprintf("%.10f", p) for p in pi_emp], " ")
        nt = ntaxa(aln)
        burn = round(Int, 0.30 * n_steps)
        thin = max(50, div(n_steps, 600))

        # Write BEAST X XML
        function write_bx(xml_path, log_path, steps, log_ev)
            w_unif = max(30, round(Int, 0.4 * nt))
            w_slide = max(15, round(Int, 0.25 * nt))
            w_narr = max(15, round(Int, 0.25 * nt))
            open(xml_path, "w") do io
                println(io, "<?xml version=\"1.0\"?><beast version=\"10.6.0\"><taxa id=\"taxa\">")
                for (t, dt) in zip(aln.taxa, dts); @printf(io, "<taxon id=\"%s\"><date value=\"%.10f\" direction=\"forwards\" units=\"years\"/></taxon>\n", t, dt); end
                println(io, "</taxa><alignment id=\"aln\" dataType=\"nucleotide\">")
                for (i, t) in enumerate(aln.taxa); println(io, "<sequence><taxon idref=\"$t\"/>$(aln.sequences[i])</sequence>"); end
                println(io, """</alignment>
                <patterns id="patterns" from="1" strip="false"><alignment idref="aln"/></patterns>
                <constantSize id="constant" units="years"><populationSize><parameter id="Ne" value="$ne_med" lower="0.0"/></populationSize></constantSize>
                <newick id="startingTree">$nwk</newick>
                <treeModel id="treeModel"><tree idref="startingTree"/>
                  <rootHeight><parameter id="rh"/></rootHeight>
                  <nodeHeights internalNodes="true"><parameter id="ih"/></nodeHeights>
                  <nodeHeights internalNodes="true" rootNode="true"><parameter id="aih"/></nodeHeights>
                </treeModel>
                <coalescentLikelihood id="coalescent"><model><constantSize idref="constant"/></model><populationTree><treeModel idref="treeModel"/></populationTree></coalescentLikelihood>
                <strictClockBranchRates id="br"><rate><parameter id="rate" value="0.001" lower="0.0"/></rate></strictClockBranchRates>
                <HKYModel id="hky"><frequencies><frequencyModel dataType="nucleotide"><frequencies><parameter id="f" value="$pi_str"/></frequencies></frequencyModel></frequencies><kappa><parameter id="kappa" value="5.0" lower="0.0"/></kappa></HKYModel>
                <siteModel id="sm"><substitutionModel><HKYModel idref="hky"/></substitutionModel><gammaShape gammaCategories="4"><parameter id="alpha" value="0.5" lower="0.0"/></gammaShape></siteModel>
                <treeLikelihood id="tl" useAmbiguities="true"><patterns idref="patterns"/><treeModel idref="treeModel"/><siteModel idref="sm"/><strictClockBranchRates idref="br"/></treeLikelihood>
                <operators id="ops" optimizationSchedule="default">
                  <scaleOperator scaleFactor="0.75" weight="2"><parameter idref="kappa"/></scaleOperator>
                  <scaleOperator scaleFactor="0.75" weight="2"><parameter idref="alpha"/></scaleOperator>
                  <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="rate"/></scaleOperator>
                  <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="Ne"/></scaleOperator>
                  <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="rh"/></scaleOperator>
                  <uniformOperator weight="$w_unif"><parameter idref="ih"/></uniformOperator>
                  <subtreeSlide size="1.0" gaussian="true" weight="$w_slide"><treeModel idref="treeModel"/></subtreeSlide>
                  <narrowExchange weight="$w_narr"><treeModel idref="treeModel"/></narrowExchange>
                  <wideExchange weight="3"><treeModel idref="treeModel"/></wideExchange>
                  <wilsonBalding weight="3"><treeModel idref="treeModel"/></wilsonBalding>
                  <upDownOperator scaleFactor="0.75" weight="6"><up><parameter idref="rate"/></up><down><parameter idref="aih"/></down></upDownOperator>
                </operators>
                <mcmc id="mcmc" chainLength="$steps" autoOptimize="true"><joint id="joint"><prior id="prior">
                  <logNormalPrior mean="$(log(5.0))" stdev="1.0" offset="0.0" meanInRealSpace="false"><parameter idref="kappa"/></logNormalPrior>
                  <exponentialPrior mean="1.0" offset="0.0"><parameter idref="alpha"/></exponentialPrior>
                  <logNormalPrior mean="$(log(0.001))" stdev="1.5" offset="0.0" meanInRealSpace="false"><parameter idref="rate"/></logNormalPrior>
                  <logNormalPrior mean="$(log(ne_med))" stdev="1.5" offset="0.0" meanInRealSpace="false"><parameter idref="Ne"/></logNormalPrior>
                  <coalescentLikelihood idref="coalescent"/>
                </prior><likelihood id="likelihood"><treeLikelihood idref="tl"/></likelihood></joint>
                <operators idref="ops"/>
                <log id="fl" logEvery="$log_ev" fileName="$log_path" overwrite="true"><joint idref="joint"/><prior idref="prior"/><likelihood idref="likelihood"/><parameter idref="rh"/><parameter idref="kappa"/><parameter idref="alpha"/><parameter idref="rate"/><parameter idref="Ne"/></log>
                </mcmc></beast>""")
            end
        end

        # 1. Fixed-state parity check
        xml0 = joinpath(OUT_DIR, "bx_$(nm)_0.xml"); log0 = joinpath(OUT_DIR, "bx_$(nm)_0.log")
        write_bx(xml0, log0, 0, 1)
        run(pipeline(Cmd(`$JAVA -Djava.library.path=$BEAGLE_LIB -jar $BX_JAR -beagle_SSE -overwrite -seed 101 $xml0`; dir = OUT_DIR), stdout = devnull, stderr = devnull))
        c0 = read_tsv_log(log0; burnin_frac = 0.0)
        d0 = build_strict_dag(aln, tr_init, pi_emp, ne_med, AutoBackend(threaded = true))
        @printf("  [%s parity] PhyloInf jt=%.4f vs BEAST X jt=%.4f  |diff|=%.3e\n",
            nm, logjoint(d0), c0["joint"][1], abs(logjoint(d0) - c0["joint"][1]))

        # 2. PhyloInference.jl (AutoBackend 8t + CachedFitch SPR w=0.08*nt)
        d = build_strict_dag(aln, tr_init, pi_emp, ne_med, AutoBackend(threaded = true))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian,
                                lorentz_spr = true, lorentz_full_fitch = true, lorentz_weight = 0.08 * nt)
        t0 = time_ns()
        post = sample_mcmc(d; n_iter = n_steps, burnin = burn, thin = thin, operators = ops, rng = MersenneTwister(101))
        ws = (time_ns() - t0) / 1e9
        tmrca = max_d .- Float64[root_height(t) for t in post.trees[:tree]]
        rt = Float64.(post.params[:rate]); kp = Float64.(post.params[:kappa]); al = Float64.(post.params[:alpha]); ne = Float64.(post.params[:Ne])
        es = safe_ess.([tmrca, rt, kp, al, ne])
        @printf("%-13s | %-28s | %5.1fs | %7.0f | %10.1f | %6.1f±%3.1f | %9.2e | %6.2f | %6.3f | %5.0f | %6.2f | %6.2f\n",
            nm, "PhyloInf Auto 8t + SPR", ws, n_steps / ws, mean(post.loglikelihood), mean(tmrca), std(tmrca),
            mean(rt), mean(kp), mean(al), minimum(es), minimum(es) / ws, median(es) / ws)

        # 3. BEAST X 10.6.0 (BEAGLE SSE)
        xml_r = joinpath(OUT_DIR, "bx_$(nm)_run.xml"); log_r = joinpath(OUT_DIR, "bx_$(nm)_run.log")
        write_bx(xml_r, log_r, n_steps, thin)
        t0 = time_ns()
        run(pipeline(Cmd(`$JAVA -Djava.library.path=$BEAGLE_LIB -jar $BX_JAR -beagle_SSE -overwrite -seed 101 $xml_r`; dir = OUT_DIR), stdout = devnull, stderr = devnull))
        ws_b = (time_ns() - t0) / 1e9
        cb = read_tsv_log(log_r; burnin_frac = 0.30)
        tmrca_b = max_d .- cb["rh"]; rt_b = cb["rate"]; kp_b = cb["kappa"]; al_b = cb["alpha"]; ne_b = cb["Ne"]
        es_b = safe_ess.([tmrca_b, rt_b, kp_b, al_b, ne_b])
        @printf("%-13s | %-28s | %5.1fs | %7.0f | %10.1f | %6.1f±%3.1f | %9.2e | %6.2f | %6.3f | %5.0f | %6.2f | %6.2f\n",
            nm, "BEAST X 10.6.0 (BEAGLE SSE)", ws_b, n_steps / ws_b, mean(cb["likelihood"]), mean(tmrca_b), std(tmrca_b),
            mean(rt_b), mean(kp_b), mean(al_b), minimum(es_b), minimum(es_b) / ws_b, median(es_b) / ws_b)
    end
end

run_stage1_all_pathogens()
run_stage2_vs_beastx()
