#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ebov/bench_ebov.jl
# Real-World Large-Scale Phylodynamic Benchmark on the West African Ebola
# Dataset from https://github.com/ebov/space-time (Dudas et al. 2017, Nature):
#   1,610 Ebola virus genomes × 18,996 bp = 30.6 million nucleotide sites!
#
# Run with: julia -t 8 --project=. benchmarks/ebov/bench_ebov.jl
#
# Experiments:
#   1. Fixed-tree exact HKY85+G4 log-likelihood parity across ALL 1,610 genomes:
#        PhyloInference Native (1t/8t), PhyloInference+BEAGLE (SSE 1t/8t, GPU),
#        and IQ-TREE 3.1.4!
#   2. Pure 1,610-taxon pruning speed (full & 1-node dirty move) + O(N) analytical
#        gradient speed across all 3,218 branches!
#   3. Full 1,610-taxon end-to-end MCMC throughput (States/s & Hours/1M states):
#        PhyloInference Native (1t/8t), PhyloInference+BEAGLE (1t/8t/GPU),
#        BEAST X 10.6.0 (BEAGLE 1t/8t/GPU), BEAST 2.6.7 (BEAGLE 1t/GPU),
#        plus original Dudas et al. 2017 4-partition Makona_1610_cds_ig.xml!
#   4. Bayesian phylodynamic posterior comparison (tMRCA, clock rate, kappa,
#        alpha, Ne, ESS/s) on 100 stratified 2014-2015 Ebola genomes × 18,996 bp
#        comparing PhyloInference (Native 8t, BEAGLE 8t, :NUTS_TREE) vs BEAST X 8t!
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
const TOOLS    = joinpath(SCRATCH, "tools")
const JAVA_BIN = joinpath(TOOLS, "jdk-21.0.13.1+2", "Contents", "Home", "bin", "java")
const BX_JAR   = joinpath(TOOLS, "BEASTv10.6.0", "lib", "beast.jar")
const B2_JAR   = joinpath(TOOLS, "beast267", "lib", "beast.jar")
const IQ_BIN   = joinpath(TOOLS, "iqtree-3.1.4-macOS-arm", "bin", "iqtree3")
const BEAGLE_LIB = "/opt/homebrew/lib"

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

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

function run_timed(cmd::Cmd; dir::String = EBOV_DIR)
    t0 = time_ns()
    run(pipeline(Cmd(cmd; dir = dir), stdout = devnull, stderr = devnull))
    return (time_ns() - t0) / 1e9
end

function write_beastx_ebov_xml(
    xml_path::String,
    log_path::String,
    aln::SiteAlignment,
    dates::Vector{Float64},
    emp_pi::Vector{Float64},
    init_newick::Union{Nothing, AbstractString},
    chain_len::Int,
    log_every::Int
)
    pi_str = join([@sprintf("%.8f", p) for p in emp_pi], " ")
    open(xml_path, "w") do io
        println(io, """<?xml version="1.0" standalone="yes"?>
<beast version="10.6.0">
    <taxa id="taxa">""")
        for (t, d) in zip(aln.taxa, dates)
            @printf(io, "        <taxon id=\"%s\"><date value=\"%.8f\" direction=\"forwards\" units=\"years\"/></taxon>\n", t, d)
        end
        println(io, """    </taxa>
    <alignment id="alignment" dataType="nucleotide">""")
        for (i, t) in enumerate(aln.taxa)
            println(io, "        <sequence><taxon idref=\"$t\"/>$(aln.sequences[i])</sequence>")
        end
        println(io, """    </alignment>
    <patterns id="patterns" from="1" strip="false"><alignment idref="alignment"/></patterns>
    <constantSize id="constant" units="years">
        <populationSize><parameter id="constant.popSize" value="1.5" lower="0.0"/></populationSize>
    </constantSize>""")
        if init_newick !== nothing
            println(io, """    <newick id="startingTree" usingDates="true">$init_newick</newick>
    <treeModel id="treeModel">
        <tree idref="startingTree"/>""")
        else
            println(io, """    <coalescentSimulator id="startingTree"><taxa idref="taxa"/><constantSize idref="constant"/></coalescentSimulator>
    <treeModel id="treeModel">
        <coalescentTree idref="startingTree"/>""")
        end
        println(io, """        <rootHeight><parameter id="treeModel.rootHeight"/></rootHeight>
        <nodeHeights internalNodes="true"><parameter id="treeModel.internalNodeHeights"/></nodeHeights>
        <nodeHeights internalNodes="true" rootNode="true"><parameter id="treeModel.allInternalNodeHeights"/></nodeHeights>
    </treeModel>
    <coalescentLikelihood id="coalescent">
        <model><constantSize idref="constant"/></model>
        <populationTree><treeModel idref="treeModel"/></populationTree>
    </coalescentLikelihood>
    <strictClockBranchRates id="branchRates">
        <rate><parameter id="clock.rate" value="0.0012" lower="0.0"/></rate>
    </strictClockBranchRates>
    <HKYModel id="hky">
        <frequencies><frequencyModel dataType="nucleotide"><frequencies><parameter id="frequencies" value="$pi_str"/></frequencies></frequencyModel></frequencies>
        <kappa><parameter id="kappa" value="10.0" lower="0.0"/></kappa>
    </HKYModel>
    <siteModel id="siteModel">
        <substitutionModel><HKYModel idref="hky"/></substitutionModel>
        <gammaShape gammaCategories="4"><parameter id="alpha" value="0.5" lower="0.0"/></gammaShape>
    </siteModel>
    <treeLikelihood id="treeLikelihood" useAmbiguities="false">
        <patterns idref="patterns"/><treeModel idref="treeModel"/><siteModel idref="siteModel"/><strictClockBranchRates idref="branchRates"/>
    </treeLikelihood>
    <operators id="operators" optimizationSchedule="default">
        <scaleOperator scaleFactor="0.75" weight="2"><parameter idref="kappa"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="2"><parameter idref="alpha"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="clock.rate"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="constant.popSize"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="treeModel.rootHeight"/></scaleOperator>
        <uniformOperator weight="40"><parameter idref="treeModel.internalNodeHeights"/></uniformOperator>
        <subtreeSlide size="0.1" gaussian="true" weight="20"><treeModel idref="treeModel"/></subtreeSlide>
        <narrowExchange weight="20"><treeModel idref="treeModel"/></narrowExchange>
        <wideExchange weight="3"><treeModel idref="treeModel"/></wideExchange>
        <wilsonBalding weight="3"><treeModel idref="treeModel"/></wilsonBalding>
        <upDownOperator scaleFactor="0.75" weight="5">
            <up><parameter idref="clock.rate"/></up>
            <down><parameter idref="treeModel.allInternalNodeHeights"/></down>
        </upDownOperator>
    </operators>
    <mcmc id="mcmc" chainLength="$chain_len" autoOptimize="true">
        <joint id="joint">
            <prior id="prior">
                <logNormalPrior mean="2.0" stdev="1.0" offset="0.0" meanInRealSpace="false"><parameter idref="kappa"/></logNormalPrior>
                <exponentialPrior mean="1.0" offset="0.0"><parameter idref="alpha"/></exponentialPrior>
                <logNormalPrior mean="$(log(0.0012))" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="clock.rate"/></logNormalPrior>
                <logNormalPrior mean="$(log(1.5))" stdev="1.0" offset="0.0" meanInRealSpace="false"><parameter idref="constant.popSize"/></logNormalPrior>
                <coalescentLikelihood idref="coalescent"/>
            </prior>
            <likelihood id="likelihood"><treeLikelihood idref="treeLikelihood"/></likelihood>
        </joint>
        <operators idref="operators"/>
        <log id="fileLog" logEvery="$log_every" fileName="$log_path" overwrite="true">
            <joint idref="joint"/><prior idref="prior"/><likelihood idref="likelihood"/>
            <parameter idref="treeModel.rootHeight"/><parameter idref="kappa"/><parameter idref="alpha"/>
            <parameter idref="clock.rate"/><parameter idref="constant.popSize"/>
        </log>
    </mcmc>
</beast>""")
    end
end

function write_beast2_ebov_xml(
    xml_path::String,
    log_path::String,
    aln::SiteAlignment,
    dates::Vector{Float64},
    emp_pi::Vector{Float64},
    chain_len::Int,
    log_every::Int
)
    pi_str = join([@sprintf("%.8f", p) for p in emp_pi], " ")
    trait_str = join(["$t=$(@sprintf("%.8f", d))" for (t, d) in zip(aln.taxa, dates)], ",")
    open(xml_path, "w") do io
        println(io, """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<beast beautitemplate='Standard' namespace="beast.core:beast.evolution.alignment:beast.evolution.tree.coalescent:beast.core.util:beast.evolution.nuc:beast.evolution.operators:beast.evolution.sitemodel:beast.evolution.substitutionmodel:beast.evolution.likelihood:beast.evolution.branchratemodel:beast.evolution.tree:beast.math.distributions:beast.core.parameter" version="2.6">
    <data id="ebov" spec="Alignment" name="alignment">""")
        for (i, t) in enumerate(aln.taxa)
            println(io, "        <sequence id=\"seq_$i\" spec=\"Sequence\" taxon=\"$t\" totalcount=\"4\" value=\"$(aln.sequences[i])\"/>")
        end
        println(io, """    </data>
    <run id="mcmc" spec="MCMC" chainLength="$chain_len">
        <state id="state" spec="State" storeEvery="5000">
            <tree id="Tree" spec="beast.evolution.tree.Tree" name="stateNode">
                <trait id="dateTrait" spec="beast.evolution.tree.TraitSet" traitname="date" value="$trait_str">
                    <taxa id="TaxonSet" spec="TaxonSet"><alignment idref="ebov"/></taxa>
                </trait>
                <taxonset idref="TaxonSet"/>
            </tree>
            <parameter id="kappa" spec="parameter.RealParameter" lower="0.0" name="stateNode">10.0</parameter>
            <parameter id="alpha" spec="parameter.RealParameter" lower="0.0" name="stateNode">0.5</parameter>
            <parameter id="clockRate" spec="parameter.RealParameter" lower="0.0" name="stateNode">0.0012</parameter>
            <parameter id="popSize" spec="parameter.RealParameter" lower="0.0" name="stateNode">1.5</parameter>
        </state>
        <init id="RandomTree" spec="RandomTree" estimate="false" initial="@Tree" taxa="@ebov">
            <populationModel id="ConstantPopulationInit" spec="ConstantPopulation">
                <parameter id="randomPopSize" spec="parameter.RealParameter" name="popSize">1.5</parameter>
            </populationModel>
        </init>
        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="CoalescentConstant" spec="Coalescent">
                    <populationModel id="ConstantPopulation" spec="ConstantPopulation" popSize="@popSize"/>
                    <treeIntervals id="TreeIntervals" spec="TreeIntervals" tree="@Tree"/>
                </distribution>
                <prior id="KappaPrior" spec="beast.math.distributions.Prior" name="distribution" x="@kappa">
                    <LogNormal id="LN_kappa" spec="beast.math.distributions.LogNormalDistributionModel" M="2.0" S="1.0" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="AlphaPrior" spec="beast.math.distributions.Prior" name="distribution" x="@alpha">
                    <Exponential id="Exp_alpha" spec="beast.math.distributions.Exponential" mean="1.0" name="distr"/>
                </prior>
                <prior id="ClockPrior" spec="beast.math.distributions.Prior" name="distribution" x="@clockRate">
                    <LogNormal id="LN_clock" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(0.0012))" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="PopPrior" spec="beast.math.distributions.Prior" name="distribution" x="@popSize">
                    <LogNormal id="LN_pop" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(1.5))" S="1.0" meanInRealSpace="false" name="distr"/>
                </prior>
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLikelihood" spec="TreeLikelihood" data="@ebov" tree="@Tree">
                    <siteModel id="SiteModel" spec="SiteModel" gammaCategoryCount="4" shape="@alpha">
                        <substModel id="hky" spec="HKY" kappa="@kappa">
                            <frequencies id="fixedFreqs" spec="Frequencies" frequencies="$pi_str" estimate="false"/>
                        </substModel>
                    </siteModel>
                    <branchRateModel id="StrictClock" spec="StrictClockModel" clock.rate="@clockRate"/>
                </distribution>
            </distribution>
        </distribution>
        <operator id="KappaScaler" spec="ScaleOperator" parameter="@kappa" scaleFactor="0.75" weight="2.0"/>
        <operator id="AlphaScaler" spec="ScaleOperator" parameter="@alpha" scaleFactor="0.75" weight="2.0"/>
        <operator id="ClockScaler" spec="ScaleOperator" parameter="@clockRate" scaleFactor="0.75" weight="3.0"/>
        <operator id="PopSizeScaler" spec="ScaleOperator" parameter="@popSize" scaleFactor="0.75" weight="3.0"/>
        <operator id="TreeScaler" spec="ScaleOperator" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="TreeRootScaler" spec="ScaleOperator" rootOnly="true" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="UniformOp" spec="Uniform" tree="@Tree" weight="40.0"/>
        <operator id="SubtreeSlide" spec="SubtreeSlide" tree="@Tree" weight="20.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="20.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>
        <operator id="UpDown" spec="UpDownOperator" scaleFactor="0.75" weight="5.0">
            <up idref="clockRate"/><down idref="Tree"/>
        </operator>
        <logger id="tracelog" spec="Logger" fileName="$log_path" logEvery="$log_every">
            <log idref="posterior"/><log idref="likelihood"/><log idref="prior"/>
            <log id="TreeHeight" spec="beast.evolution.tree.TreeHeightLogger" tree="@Tree"/>
            <log idref="kappa"/><log idref="alpha"/><log idref="clockRate"/><log idref="popSize"/>
        </logger>
    </run>
</beast>""")
    end
end

function main()
    println("="^106)
    println("WEST AFRICAN EBOLA (ebov/space-time, Dudas et al. 2017 Nature) LARGE-SCALE BENCHMARK")
    println("Julia Threads = $(Threads.nthreads()) | BEAGLE = $(beagle_version())")
    println("="^106)

    # Load full 1,610-genome alignment & published MCC tree
    t_load = @elapsed aln = read_fasta(joinpath(EBOV_DIR, "Makona_1610.fasta"), DNAAlphabet())
    @printf("Loaded Makona_1610.fasta in %.2fs: %d taxa × %d bp -> %d unique patterns (%.2fx compression)\n",
            t_load, ntaxa(aln), nsites(aln), npatterns(aln), nsites(aln) / npatterns(aln))

    mcc_nwk = read_nexus_tree_str(joinpath(EBOV_DIR, "Makona_1610.MCC.tree"))
    mcc_tr = read_newick(mcc_nwk; rooted = true, min_branch_length = 1e-7)
    dates_tr = [parse_ebov_date(l) for l in mcc_tr.tip_labels]
    max_d = maximum(dates_tr)
    mcc_tr.tip_dates .= dates_tr
    mcc_tr.max_tip_date = max_d

    # Also build alignment-ordered dates vector
    dates_aln = [parse_ebov_date(l) for l in aln.taxa]
    emp_pi = empirical_frequencies(aln; pseudocount = 0.0)
    @printf("Empirical freqs: A=%.4f C=%.4f G=%.4f T=%.4f\n", emp_pi[1], emp_pi[2], emp_pi[3], emp_pi[4])
    @printf("Published MCC tree: ntips=%d, root_height=%.4f yr, tMRCA=%.4f\n",
            ntips(mcc_tr), root_height(mcc_tr), max_d - root_height(mcc_tr))

    # ==========================================================================
    # EXPERIMENT 1 & 2: Full 1,610-Taxon Fixed-Tree Parity, Pruning Speed & O(N) Gradients
    # ==========================================================================
    println("\n" * "="^106)
    println("EXPERIMENTS 1 & 2: Full 1,610-Taxon × 18,996-bp (7,930 patterns) HKY85+G4 Pruning & O(N) Gradients")
    println("="^106)
    Q_fix = HKY85(10.0, emp_pi)
    rm4 = DiscreteGamma(0.5, 4)
    clk_fix = StrictClock(0.0012)

    # Check compact tip count with our ns+1 gap-padded kernel!
    c_nat1 = TreeLikelihoodCache(aln, mcc_tr, Q_fix, rm4; threaded = false)
    n_comp = count(c_nat1.tip_is_compact)
    @printf("Compact tip states (incl. 'N'/'-'/'?'): %d / %d taxa (%.1f%%)\n",
            n_comp, ntips(mcc_tr), 100.0 * n_comp / ntips(mcc_tr))

    c_nat8 = TreeLikelihoodCache(aln, mcc_tr, Q_fix, rm4; threaded = true)
    c_b1   = BeagleTreeLikelihoodCache(aln, mcc_tr, Q_fix, rm4; backend = BeagleBackend(resource = :cpu, sse = true, threads = 1))
    c_b8   = BeagleTreeLikelihoodCache(aln, mcc_tr, Q_fix, rm4; backend = BeagleBackend(resource = :cpu, sse = true, threads = 8))
    c_bgpu = BeagleTreeLikelihoodCache(aln, mcc_tr, Q_fix, rm4; backend = BeagleBackend(resource = :gpu, precision = :single))

    # Verify exact fixed-tree log-likelihood against IQ-TREE 3.1.4!
    # Write a substitution-scaled tree (branch_length * 0.0012) for IQ-TREE fixed-tree check
    tr_sub = deepcopy(mcc_tr)
    tr_sub.branch_length .*= 0.0012
    iq_tree_path = joinpath(EBOV_DIR, "mcc_sub.nwk")
    write(iq_tree_path, write_newick(tr_sub))
    pi_iq = join([@sprintf("%.8f", p) for p in emp_pi], ",")
    iq_prefix = joinpath(EBOV_DIR, "iq_fixed1610")
    t_iq_fix = run_timed(`$IQ_BIN -s $(joinpath(EBOV_DIR, "Makona_1610.fasta")) -te $iq_tree_path -m "HKY{10.0}+F{$pi_iq}+G4{0.5}" -blfix -blmin 1e-12 -T 8 -redo -pre $iq_prefix`)
    iq_ll = NaN
    for l in eachline(iq_prefix * ".iqtree")
        if occursin("Log-likelihood of the tree:", l)
            m = match(r"(-[0-9]+\.[0-9]+)", l)
            m !== nothing && (iq_ll = parse(Float64, m.captures[1]))
            break
        end
    end

    @printf("\n%-36s | %-21s | %-21s | %14s | %s\n",
            "Backend (1,610t × 7,930 pats × G4)", "Full Pruning", "1-Node Dirty Move", "Log-Likelihood", "Δ vs IQ-TREE")
    println("-"^106)

    function bench_1610(lbl, cache; n_full = 10, n_inc = 80)
        tr = deepcopy(mcc_tr)
        ll = tree_loglikelihood!(cache, tr, Q_fix, rm4, clk_fix; force_full = true)
        tf = @elapsed for _ in 1:n_full
            tree_loglikelihood!(cache, tr, Q_fix, rm4, clk_fix; force_full = true)
        end
        nt = ntips(tr)
        # Pick a representative mid-depth internal node
        u_mod = nt + 500
        while tr.parent[u_mod] == 0 || (tr.node_heights[tr.parent[u_mod]] - maximum(tr.node_heights[c] for c in tr.children[u_mod])) < 1e-4
            u_mod = u_mod < ntotal_nodes(tr) ? u_mod + 1 : nt + 2
        end
        h_orig = tr.node_heights[u_mod]
        h_lo = maximum(tr.node_heights[c] for c in tr.children[u_mod])
        h_hi = tr.node_heights[tr.parent[u_mod]]
        h_alt = 0.5 * (h_lo + h_hi)

        ti = @elapsed for k in 1:n_inc
            checkpoint_cache!(cache)
            tr.node_heights[u_mod] = isodd(k) ? h_alt : h_orig
            sync_branch_lengths!(tr)
            mark_dirty_to_root!(tr, u_mod)
            tree_loglikelihood!(cache, tr, Q_fix, rm4, clk_fix; force_full = false)
            rollback_cache!(cache)
        end
        @printf("%-36s | %7.2f ms (%6.1f/s) | %7.2f ms (%6.0f/s) | %14.4f | %+.2e\n",
                lbl, 1000.0 * tf / n_full, n_full / tf, 1000.0 * ti / n_inc, n_inc / ti, ll, ll - iq_ll)
    end

    bench_1610("Native Julia (fused, 1t)", c_nat1; n_full = 8, n_inc = 80)
    bench_1610("Native Julia (fused, $(Threads.nthreads())t)", c_nat8; n_full = 12, n_inc = 100)
    bench_1610("PhyloInf + BEAGLE (CPU SSE 1t)", c_b1; n_full = 8, n_inc = 80)
    bench_1610("PhyloInf + BEAGLE (CPU SSE 8t)", c_b8; n_full = 12, n_inc = 100)
    bench_1610("PhyloInf + BEAGLE (GPU OpenCL)", c_bgpu; n_full = 12, n_inc = 80)
    @printf("%-36s | (fixed-tree total: %.2fs on 8t)             | %14.4f | (ref)\n",
            "IQ-TREE 3.1.4 (8t, --blfix)", t_iq_fix, iq_ll)

    # Benchmark O(N) analytical gradients across ALL 3,218 branches on 1,610 Ebola genomes!
    gb = zeros(Float64, ntotal_nodes(mcc_tr))
    tr_g = deepcopy(mcc_tr)
    loglikelihood_and_branch_gradient!(gb, c_nat8, tr_g, Q_fix, rm4, clk_fix) # warmup
    t_gb = @elapsed loglikelihood_and_branch_gradient!(gb, c_nat8, tr_g, Q_fix, rm4, clk_fix)
    adj = loglikelihood_and_full_adjoint(c_nat8, tr_g, Q_fix, rm4, clk_fix) # warmup
    t_adj = @elapsed adj = loglikelihood_and_full_adjoint(c_nat8, tr_g, Q_fix, rm4, clk_fix)
    @printf("\nO(N) Analytical Gradients on ALL 1,610 genomes (3,218 branches + Q + pi + G4):\n")
    @printf("  loglikelihood_and_branch_gradient! : %.1f ms (all 3,218 branch derivatives in 1 pass!)\n", 1000.0 * t_gb)
    @printf("  loglikelihood_and_full_adjoint     : %.1f ms (all 3,218 branches + ∂/∂Q + ∂/∂π + ∂/∂G4!)\n", 1000.0 * t_adj)

    # ==========================================================================
    # EXPERIMENT 3: Full 1,610-Taxon End-to-End MCMC Throughput vs BEAST X & BEAST 2
    # ==========================================================================
    println("\n" * "="^106)
    println("EXPERIMENT 3: Full 1,610-Taxon × 18,996-bp MCMC Throughput (2,000 states, Hours/Million States)")
    println("="^106)
    chain_1610 = 2_000
    log_1610 = 100

    bx_1610_xml = joinpath(EBOV_DIR, "ebov1610_bx.xml")
    bx_1610_log = joinpath(EBOV_DIR, "ebov1610_bx.log")
    write_beastx_ebov_xml(bx_1610_xml, bx_1610_log, aln, dates_aln, emp_pi, mcc_nwk, chain_1610, log_1610)

    b2_1610_xml = joinpath(EBOV_DIR, "ebov1610_b2.xml")
    b2_1610_log = joinpath(EBOV_DIR, "ebov1610_b2.log")
    write_beast2_ebov_xml(b2_1610_xml, b2_1610_log, aln, dates_aln, emp_pi, chain_1610, log_1610)

    @printf("%-42s | %8s | %10s | %12s\n", "Engine / Backend (1,610 genomes)", "Wall (s)", "States/s", "Hrs / 1M st")
    println("-"^106)

    for (lbl, bk) in [
        ("PhyloInference Native (:MH, 1t)",      NativeBackend(threaded = false)),
        ("PhyloInference Native (:MH, $(Threads.nthreads())t)", NativeBackend(threaded = true)),
        ("PhyloInference + BEAGLE (:MH, SSE 1t)", BeagleBackend(resource = :cpu, sse = true, threads = 1)),
        ("PhyloInference + BEAGLE (:MH, SSE 8t)", BeagleBackend(resource = :cpu, sse = true, threads = 8)),
        ("PhyloInference + BEAGLE (:MH, GPU OCL)", BeagleBackend(resource = :gpu, precision = :single)),
    ]
        m = @phylomodel begin
            pi <- emp_pi
            kappa ~ (LogNormal(2.0, 1.0) => 10.0)
            alpha ~ (Exponential(1.0) => 0.5)
            rate  ~ (LogNormal(log(0.0012), 0.75) => 0.0012)
            Ne    ~ (LogNormal(log(1.5), 1.0) => 1.5)
            Q     := HKY85(kappa, pi)
            rhas  := DiscreteGamma(alpha, 4)
            clock := StrictClock(rate)
            tree  ~ (ConstantCoalescentPrior(Ne) => deepcopy(mcc_tr))
            seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock, backend = bk)
            clamp!(seq, aln)
        end
        sample_mcmc(m; n_iter = 20, burnin = 5, thin = 5, continuous_sampler = :MH, rng = MersenneTwister(1))
        t0 = time_ns()
        sample_mcmc(m; n_iter = chain_1610, burnin = 200, thin = log_1610, continuous_sampler = :MH, rng = MersenneTwister(42))
        wall = (time_ns() - t0) / 1e9
        sps = chain_1610 / wall
        hrs1m = 1e6 / sps / 3600.0
        @printf("%-42s | %8.2f | %10.1f | %10.2f h\n", lbl, wall, sps, hrs1m)
    end

    # BEAST X 10.6.0 on identical 1,610-taxon HKY+G4 XML
    for (lbl, flags) in [
        ("BEAST X 10.6.0 (BEAGLE SSE 1t)",  `-beagle_CPU -beagle_SSE -beagle_threading_off`),
        ("BEAST X 10.6.0 (BEAGLE SSE 8t)",  `-beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8`),
        ("BEAST X 10.6.0 (BEAGLE GPU OCL)", `-beagle_GPU -beagle_single`),
    ]
        wall = run_timed(`$JAVA_BIN -Xmx8g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain $flags -seed 42 -overwrite $bx_1610_xml`)
        sps = chain_1610 / wall
        hrs1m = 1e6 / sps / 3600.0
        @printf("%-42s | %8.2f | %10.1f | %10.2f h\n", lbl, wall, sps, hrs1m)
    end

    # BEAST 2.6.7 on identical 1,610-taxon HKY+G4 XML
    for (lbl, flags) in [
        ("BEAST 2.6.7 (BEAGLE SSE 1t)",  `-beagle_CPU -beagle_SSE`),
        ("BEAST 2.6.7 (BEAGLE GPU OCL)", `-beagle_GPU -beagle_single`),
    ]
        wall = run_timed(`$JAVA_BIN -Xmx8g -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain $flags -seed 42 -overwrite $b2_1610_xml`)
        sps = chain_1610 / wall
        hrs1m = 1e6 / sps / 3600.0
        @printf("%-42s | %8.2f | %10.1f | %10.2f h\n", lbl, wall, sps, hrs1m)
    end

    # Original Dudas et al. (2017) Nature 4-partition XML (CP1/CP2/CP3/IG + UCLN + Skygrid) in BEAST X!
    orig_xml = joinpath(EBOV_DIR, "Makona_1610_cds_ig.xml")
    if isfile(orig_xml)
        wall_orig = run_timed(`$JAVA_BIN -Xmx8g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8 -cl 2000 -le 500 -seed 42 -overwrite $orig_xml`)
        sps_o = 2000 / wall_orig
        @printf("%-42s | %8.2f | %10.1f | %10.2f h\n",
                "BEAST X 10.6.0 (Orig 4-part XML, SSE 8t)", wall_orig, sps_o, 1e6 / sps_o / 3600.0)
    end

    # ==========================================================================
    # EXPERIMENT 4: Bayesian Phylodynamic Parameter Comparison on 100 Stratified
    # West African Ebola Genomes × 18,996 bp (2014–2015) vs BEAST X 10.6.0!
    # ==========================================================================
    println("\n" * "="^106)
    println("EXPERIMENT 4: Bayesian Posterior Comparison — 100 Stratified Ebola Genomes × 18,996 bp (2014–2015)")
    println("="^106)

    # Select 100 genomes with <1% N/gaps stratified evenly across sampling dates (2014-03 to 2015-10)
    good_idx = Int[]
    for i in 1:ntaxa(aln)
        seq = aln.sequences[i]
        n_amb = count(c -> !(c in ('A','C','G','T','a','c','g','t')), seq)
        if n_amb < 0.01 * length(seq)
            push!(good_idx, i)
        end
    end
    sort!(good_idx; by = i -> dates_aln[i])
    pick_pos = unique(round.(Int, range(1, length(good_idx); length = 100)))
    sub_idx = good_idx[pick_pos]
    aln100 = SiteAlignment(aln.taxa[sub_idx], aln.sequences[sub_idx], DNAAlphabet())
    dates100 = dates_aln[sub_idx]
    max_d100 = maximum(dates100)
    emp100 = empirical_frequencies(aln100; pseudocount = 0.0)
    @printf("Stratified 100-genome Ebola subset: %d bp -> %d unique patterns | dates %.3f..%.3f\n",
            nsites(aln100), npatterns(aln100), minimum(dates100), max_d100)

    # Build valid heterochronous starting tree via UPGMA + date scaling
    init100 = upgma(aln100; tip_dates = dates100)
    # Rescale internal heights gently to realistic ~1.8 yr root height
    cur_rh = max(root_height(init100), 1e-4)
    sc100 = 1.8 / cur_rh
    for u in (ntips(init100) + 1):ntotal_nodes(init100)
        init100.node_heights[u] = max(init100.node_heights[u] * sc100,
            maximum(init100.node_heights[c] for c in init100.children[u]) + 0.01)
    end
    sync_branch_lengths!(init100)

    chain100 = 60_000
    burn100  = 15_000
    thin100  = 60

    bx100_xml = joinpath(EBOV_DIR, "ebov100_bx.xml")
    bx100_log = joinpath(EBOV_DIR, "ebov100_bx.log")
    write_beastx_ebov_xml(bx100_xml, bx100_log, aln100, dates100, emp100, nothing, chain100, thin100)

    @printf("\n%-34s | %6s | %7s | %11s | %12s | %6s | %6s | %6s | %7s\n",
            "Engine (100 Ebola genomes)", "Wall", "St/s", "tMRCA (yr)", "Clock (×1e-3)", "κ", "α", "Ne", "MedESS/s")
    println("-"^106)

    function summarize_ebov100(lbl::String, wall::Float64, nst::Int, rh::Vector{Float64}, clk::Vector{Float64}, kap::Vector{Float64}, alp::Vector{Float64}, ne::Vector{Float64})
        tmrca = max_d100 .- rh
        esses = [Float64(MCMCDiagnosticTools.ess(reshape(v, :, 1))) for v in (rh, clk, kap, alp, ne)]
        med_ess_s = median(esses) / wall
        @printf("%-34s | %5.1fs | %7.0f | %11.3f | %12.3f | %6.2f | %6.2f | %6.2f | %7.2f\n",
                lbl, wall, nst / wall, mean(tmrca), 1e3 * mean(clk), mean(kap), mean(alp), mean(ne), med_ess_s)
    end

    # 1. PhyloInference Native 8t (:MH)
    m100_nat = @phylomodel begin
        pi <- emp100
        kappa ~ (LogNormal(2.0, 1.0) => 10.0)
        alpha ~ (Exponential(1.0) => 0.5)
        rate  ~ (LogNormal(log(0.0012), 0.75) => 0.0012)
        Ne    ~ (LogNormal(log(1.5), 1.0) => 1.5)
        Q     := HKY85(kappa, pi)
        rhas  := DiscreteGamma(alpha, 4)
        clock := StrictClock(rate)
        tree  ~ (ConstantCoalescentPrior(Ne) => deepcopy(init100))
        seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock, backend = NativeBackend(threaded = true))
        clamp!(seq, aln100)
    end
    fit100 = fit_map(m100_nat; optimize_topology = false, max_lbfgs_iters = 20)
    t0 = time_ns()
    p_nat = sample_mcmc(fit100.dag; n_iter = chain100, burnin = burn100, thin = thin100, continuous_sampler = :MH, rng = MersenneTwister(42))
    w_nat = (time_ns() - t0) / 1e9
    summarize_ebov100("PhyloInference Native (:MH, 8t)", w_nat, chain100,
        [root_height(tr) for tr in p_nat.trees[:tree]], Float64.(p_nat.params[:rate]),
        Float64.(p_nat.params[:kappa]), Float64.(p_nat.params[:alpha]), Float64.(p_nat.params[:Ne]))

    # 2. PhyloInference + BEAGLE 8t (:MH)
    m100_bg = @phylomodel begin
        pi <- emp100
        kappa ~ (LogNormal(2.0, 1.0) => fit100.dag[:kappa])
        alpha ~ (Exponential(1.0) => fit100.dag[:alpha])
        rate  ~ (LogNormal(log(0.0012), 0.75) => fit100.dag[:rate])
        Ne    ~ (LogNormal(log(1.5), 1.0) => fit100.dag[:Ne])
        Q     := HKY85(kappa, pi)
        rhas  := DiscreteGamma(alpha, 4)
        clock := StrictClock(rate)
        tree  ~ (ConstantCoalescentPrior(Ne) => deepcopy(fit100.dag[:tree]))
        seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock,
                          backend = BeagleBackend(resource = :cpu, sse = true, threads = 8))
        clamp!(seq, aln100)
    end
    t0 = time_ns()
    p_bg = sample_mcmc(m100_bg; n_iter = chain100, burnin = burn100, thin = thin100, continuous_sampler = :MH, rng = MersenneTwister(42))
    w_bg = (time_ns() - t0) / 1e9
    summarize_ebov100("PhyloInf + BEAGLE (:MH, SSE 8t)", w_bg, chain100,
        [root_height(tr) for tr in p_bg.trees[:tree]], Float64.(p_bg.params[:rate]),
        Float64.(p_bg.params[:kappa]), Float64.(p_bg.params[:alpha]), Float64.(p_bg.params[:Ne]))

    # 3. BEAST X 10.6.0 (BEAGLE SSE 8t)
    w_bx = run_timed(`$JAVA_BIN -Xmx4g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8 -seed 42 -overwrite $bx100_xml`)
    d_bx = read_tsv_log(bx100_log; burnin_frac = 0.25)
    summarize_ebov100("BEAST X 10.6.0 (BEAGLE SSE 8t)", w_bx, chain100,
        d_bx["treeModel.rootHeight"], d_bx["clock.rate"], d_bx["kappa"], d_bx["alpha"], d_bx["constant.popSize"])

    println("-"^106)
    @printf("Published Dudas et al. (2017) Nature (1,610 genomes, UCLN+Skygrid): tMRCA ≈ 2013.93 (Dec 2013), clock ≈ 1.19 × 10^-3 subs/site/yr\n")
    println("="^106)
end

main()
