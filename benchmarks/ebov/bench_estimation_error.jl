#!/usr/bin/env julia
# ==============================================================================
# benchmarks/ebov/bench_estimation_error.jl
# Sampler-Agnostic Equal Wall-Clock Budget Estimation Error Benchmark
# on 100 Stratified West African Ebola Genomes × 18,996 bp (2014–2015).
#
# Because a "step" differs dramatically across engines (1 single proposal in
# BEAST/PhyloInference :MH vs ~70 weighted moves per generation in RevBayes
# vs multi-leapfrog trajectory in NUTS), we evaluate EVERY engine on the exact
# same ~10-second wall-clock budget (3 independent replicates each) against a
# long converged gold-standard reference posterior (500,000 BEAST X states,
# cross-checked with 500,000 PhyloInference states), measuring:
#   - Standardized Posterior Mean RMSE: z-RMSE = sqrt(mean(((μ̂ - μ*) / σ*)^2))
#   - Physical Error: tMRCA RMSE (in days) & Clock Rate relative RMSE (%)
#   - Wall-clock Min & Median ESS achieved in the same ~10s budget!
#
# Run with: julia -t 8 --project=. benchmarks/ebov/bench_estimation_error.jl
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
const TOOLS    = joinpath(SCRATCH, "tools")
const JAVA_BIN = joinpath(TOOLS, "jdk-21.0.13.1+2", "Contents", "Home", "bin", "java")
const BX_JAR   = joinpath(TOOLS, "BEASTv10.6.0", "lib", "beast.jar")
const B2_JAR   = joinpath(TOOLS, "beast267", "lib", "beast.jar")
const RB_BIN   = joinpath(TOOLS, "revbayes-v1.4.2", "bin", "rb")
const BEAGLE_LIB = "/opt/homebrew/lib"

mkpath(ERR_DIR)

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

function run_timed(cmd::Cmd; dir::String = ERR_DIR)
    t0 = time_ns()
    run(pipeline(Cmd(cmd; dir = dir), stdout = devnull, stderr = devnull))
    return (time_ns() - t0) / 1e9
end

function write_beastx_xml(xml_path, log_path, aln, dates, emp_pi, chain_len, log_every)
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
    </constantSize>
    <coalescentSimulator id="startingTree"><taxa idref="taxa"/><constantSize idref="constant"/></coalescentSimulator>
    <treeModel id="treeModel">
        <coalescentTree idref="startingTree"/>
        <rootHeight><parameter id="treeModel.rootHeight"/></rootHeight>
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

function write_beast2_xml(xml_path, log_path, aln, dates, emp_pi, chain_len, log_every)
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

function write_revbayes_files(aln, dates, emp_pi, seed::Int, burn_gen::Int, run_gen::Int, log_path::String, rev_path::String)
    nex_path = joinpath(ERR_DIR, "ebov100.nex")
    tsv_path = joinpath(ERR_DIR, "ebov100_taxa.tsv")
    # Clean taxon labels for NEXUS/RevBayes (replace '|' with '_')
    clean_taxa = [replace(t, "|" => "_") for t in aln.taxa]
    if !isfile(nex_path)
        open(nex_path, "w") do io
            println(io, "#NEXUS\nBEGIN DATA;\n  DIMENSIONS NTAX=$(ntaxa(aln)) NCHAR=$(nsites(aln));")
            println(io, "  FORMAT DATATYPE=DNA GAP=- MISSING=?;\n  MATRIX")
            for (i, t) in enumerate(clean_taxa)
                println(io, "    ", t, " ", aln.sequences[i])
            end
            println(io, "  ;\nEND;")
        end
        max_d = maximum(dates)
        open(tsv_path, "w") do io
            println(io, "taxon\tage")
            for (t, d) in zip(clean_taxa, dates)
                @printf(io, "%s\t%.8f\n", t, max_d - d)
            end
        end
    end
    open(rev_path, "w") do io
        println(io, """seed($seed)
taxa <- readTaxonData("$tsv_path")
data <- readDiscreteCharacterData("$nex_path")
pi <- simplex($(join([@sprintf("%.8f", p) for p in emp_pi], ", ")))
kappa ~ dnLognormal(2.0, 1.0)
alpha ~ dnExponential(1.0)
Q := fnHKY(kappa, pi)
sr := fnDiscretizeGamma(alpha, alpha, 4)
clock_rate ~ dnLognormal(ln(0.0012), 0.75)
Ne ~ dnLognormal(ln(1.5), 1.0)
psi ~ dnCoalescent(theta=Ne, taxa=taxa)
root_age := psi.rootAge()
seq ~ dnPhyloCTMC(tree=psi, Q=Q, siteRates=sr, branchRates=clock_rate, type="DNA")
seq.clamp(data)
mymodel = model(psi)
moves = VectorMoves()
moves.append( mvScale(kappa, weight=2.0) )
moves.append( mvScale(alpha, weight=2.0) )
moves.append( mvScale(clock_rate, weight=3.0) )
moves.append( mvScale(Ne, weight=3.0) )
moves.append( mvNarrow(psi, weight=20.0) )
moves.append( mvSubtreeScale(psi, weight=15.0) )
moves.append( mvNodeTimeSlideUniform(psi, weight=35.0) )
moves.append( mvTreeScale(psi, weight=3.0) )
moves.append( mvUpDownScale(weight=5.0) )
moves[moves.size()].addVariable(psi, up=true)
moves[moves.size()].addVariable(clock_rate, up=false)
monitors = VectorMonitors()
monitors.append( mnModel(filename="$log_path", printgen=2) )
mymcmc = mcmc(mymodel, monitors, moves)
mymcmc.burnin(generations=$burn_gen, tuningInterval=50)
mymcmc.run(generations=$run_gen)
q()""")
    end
end

function build_ebov100_dag(aln100, init_tt, emp100, backend, rng)
    # Randomize initial scalar params around prior (fair vs BEAST/RevBayes random init!)
    k0 = clamp(exp(2.0 + 0.3 * randn(rng)), 2.0, 30.0)
    a0 = clamp(0.5 * exp(0.3 * randn(rng)), 0.05, 2.0)
    r0 = clamp(0.0012 * exp(0.3 * randn(rng)), 3e-4, 4e-3)
    n0 = clamp(1.5 * exp(0.3 * randn(rng)), 0.3, 10.0)
    tr0 = deepcopy(init_tt)
    sc = clamp(exp(0.15 * randn(rng)), 0.8, 1.3)
    for u in (ntips(tr0)+1):ntotal_nodes(tr0)
        tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
            maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.005)
    end
    sync_branch_lengths!(tr0)
    return @phylomodel begin
        pi    <- emp100
        kappa ~ (LogNormal(2.0, 1.0) => k0)
        alpha ~ (Exponential(1.0) => a0)
        rate  ~ (LogNormal(log(0.0012), 0.75) => r0)
        Ne    ~ (LogNormal(log(1.5), 1.0) => n0)
        Q     := HKY85(kappa, pi)
        rhas  := DiscreteGamma(alpha, 4)
        clock := StrictClock(rate)
        tree  ~ (ConstantCoalescentPrior(Ne) => tr0)
        seq   ~ PhyloCTMC(tree, Q; rate_model = rhas, clock = clock, backend = backend)
        clamp!(seq, aln100)
    end
end

function safe_ess(v::Vector{Float64})
    (length(v) >= 20 && std(v) > 0.0) || return 0.0
    e = Float64(MCMCDiagnosticTools.ess(reshape(v, :, 1)))
    return isfinite(e) ? max(e, 0.0) : 0.0
end

function main()
    println("="^112)
    println("SAMPLER-AGNOSTIC EQUAL WALL-CLOCK (~10s) ESTIMATION ERROR BENCHMARK")
    println("Dataset: 100 Stratified West African Ebola Genomes × 18,996 bp (ebov/space-time, 2014–2015)")
    println("Julia Threads = $(Threads.nthreads()) | BEAGLE = $(beagle_version())")
    println("="^112)

    aln = read_fasta(joinpath(EBOV_DIR, "Makona_1610.fasta"), DNAAlphabet())
    dates_aln = [parse_ebov_date(l) for l in aln.taxa]
    good = [i for i in 1:ntaxa(aln) if count(c -> !(c in ('A','C','G','T','a','c','g','t')), aln.sequences[i]) < 0.01 * length(aln.sequences[i])]
    sort!(good; by = i -> dates_aln[i])
    sub = good[unique(round.(Int, range(1, length(good); length = 100)))]
    aln100 = SiteAlignment(aln.taxa[sub], aln.sequences[sub], DNAAlphabet())
    dates100 = dates_aln[sub]
    max_d = maximum(dates100)
    emp100 = empirical_frequencies(aln100; pseudocount = 0.0)

    init_tt = upgma(aln100; tip_dates = dates100)
    sc0 = 1.8 / max(root_height(init_tt), 1e-4)
    for u in (ntips(init_tt)+1):ntotal_nodes(init_tt)
        init_tt.node_heights[u] = max(init_tt.node_heights[u] * sc0,
            maximum(init_tt.node_heights[c] for c in init_tt.children[u]) + 0.01)
    end
    sync_branch_lengths!(init_tt)

    # JIT warmup for PhyloInference Native & BEAGLE & NUTS_TREE
    let
        d0 = build_ebov100_dag(aln100, init_tt, emp100, NativeBackend(threaded = true), MersenneTwister(1))
        sample_mcmc(d0; n_iter = 200, burnin = 50, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
        sample_mcmc(d0; n_iter = 40, burnin = 10, thin = 2, continuous_sampler = :NUTS_TREE, nuts_max_depth = 4, rng = MersenneTwister(1))
        d1 = build_ebov100_dag(aln100, init_tt, emp100, BeagleBackend(resource = :cpu, sse = true, threads = 8), MersenneTwister(1))
        sample_mcmc(d1; n_iter = 200, burnin = 50, thin = 10, continuous_sampler = :MH, rng = MersenneTwister(1))
    end

    # ==========================================================================
    # STEP 1: Gold-Standard Converged Reference Posterior (600,000 states × 2 engines!)
    # ==========================================================================
    println("\n[Step 1] Computing Gold-Standard Reference Posterior (600,000 BEAST X states + 600,000 PhyloInference states)...")
    ref_bx_xml = joinpath(ERR_DIR, "ref_bx.xml")
    ref_bx_log = joinpath(ERR_DIR, "ref_bx.log")
    write_beastx_xml(ref_bx_xml, ref_bx_log, aln100, dates100, emp100, 600_000, 300)
    t_ref_bx = run_timed(`$JAVA_BIN -Xmx4g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8 -seed 1001 -overwrite $ref_bx_xml`)
    d_ref_bx = read_tsv_log(ref_bx_log; burnin_frac = 0.30)

    ref_pi_dag = build_ebov100_dag(aln100, init_tt, emp100, NativeBackend(threaded = true), MersenneTwister(1001))
    t_ref_pi = @elapsed p_ref_pi = sample_mcmc(ref_pi_dag; n_iter = 600_000, burnin = 180_000, thin = 300, continuous_sampler = :MH, rng = MersenneTwister(1001))

    ref_bx_vecs = [max_d .- d_ref_bx["treeModel.rootHeight"], d_ref_bx["clock.rate"], d_ref_bx["kappa"], d_ref_bx["alpha"], d_ref_bx["constant.popSize"]]
    ref_pi_vecs = [max_d .- [root_height(tr) for tr in p_ref_pi.trees[:tree]], Float64.(p_ref_pi.params[:rate]), Float64.(p_ref_pi.params[:kappa]), Float64.(p_ref_pi.params[:alpha]), Float64.(p_ref_pi.params[:Ne])]

    # Combine both converged independent 600k chains (1.2M total states!) as ultra-clean reference (μ*, σ*)
    pnames = ["tMRCA", "clock_rate", "kappa", "alpha", "Ne"]
    mu_star = [mean(vcat(ref_bx_vecs[i], ref_pi_vecs[i])) for i in 1:5]
    sd_star = [std(vcat(ref_bx_vecs[i], ref_pi_vecs[i])) for i in 1:5]

    @printf("  Reference BEAST X (600k, %.1fs) vs PhyloInference (600k, %.1fs):\n", t_ref_bx, t_ref_pi)
    for i in 1:5
        @printf("    %-10s | BEAST X = %10.5f (ESS=%5.0f) | PhyloInf = %10.5f (ESS=%5.0f) | Ref μ*=%10.5f ± %.5f\n",
                pnames[i], mean(ref_bx_vecs[i]), safe_ess(ref_bx_vecs[i]),
                mean(ref_pi_vecs[i]), safe_ess(ref_pi_vecs[i]), mu_star[i], sd_star[i])
    end

    # ==========================================================================
    # STEP 2: Equal Wall-Clock Budget (~10s per replicate × 3 independent seeds!)
    # ==========================================================================
    println("\n[Step 2] Running Equal Wall-Clock (~10s/chain × 3 seeds) Estimation Error Comparison...")
    seeds = [101, 202, 303]

    # Store per-engine replicate metrics: (wall, means_5, sds_5, min_ess, med_ess)
    results = Dict{String, Vector{Any}}()

    function record_rep!(eng::String, wall::Float64, vecs::Vector{Vector{Float64}})
        ms = [mean(v) for v in vecs]
        ss = [std(v) for v in vecs]
        es = [safe_ess(v) for v in vecs]
        push!(get!(results, eng, Any[]), (wall = wall, means = ms, sds = ss, min_ess = minimum(es), med_ess = median(es)))
    end

    # 1. PhyloInference Native (:MH, 8t) — 150,000 states (~9.5s)
    for sd in seeds
        d = build_ebov100_dag(aln100, init_tt, emp100, NativeBackend(threaded = true), MersenneTwister(sd))
        t0 = time_ns()
        p = sample_mcmc(d; n_iter = 150_000, burnin = 45_000, thin = 150, continuous_sampler = :MH, rng = MersenneTwister(sd))
        w = (time_ns() - t0) / 1e9
        record_rep!("PhyloInference Native (:MH, 8t)", w, [
            max_d .- [root_height(tr) for tr in p.trees[:tree]],
            Float64.(p.params[:rate]), Float64.(p.params[:kappa]), Float64.(p.params[:alpha]), Float64.(p.params[:Ne])
        ])
    end

    # 2. PhyloInference + BEAGLE (:MH, SSE 8t) — 100,000 states (~10s)
    for sd in seeds
        d = build_ebov100_dag(aln100, init_tt, emp100, BeagleBackend(resource = :cpu, sse = true, threads = 8), MersenneTwister(sd))
        t0 = time_ns()
        p = sample_mcmc(d; n_iter = 100_000, burnin = 30_000, thin = 100, continuous_sampler = :MH, rng = MersenneTwister(sd))
        w = (time_ns() - t0) / 1e9
        record_rep!("PhyloInf + BEAGLE (:MH, SSE 8t)", w, [
            max_d .- [root_height(tr) for tr in p.trees[:tree]],
            Float64.(p.params[:rate]), Float64.(p.params[:kappa]), Float64.(p.params[:alpha]), Float64.(p.params[:Ne])
        ])
    end

    # 3. PhyloInference Native (:NUTS_TREE, 8t) — 6,000 iters (~10s)
    for sd in seeds
        d = build_ebov100_dag(aln100, init_tt, emp100, NativeBackend(threaded = true), MersenneTwister(sd))
        t0 = time_ns()
        p = sample_mcmc(d; n_iter = 5_000, burnin = 1_500, thin = 5, continuous_sampler = :NUTS_TREE, nuts_max_depth = 4, rng = MersenneTwister(sd))
        w = (time_ns() - t0) / 1e9
        record_rep!("PhyloInference Native (:NUTS_TREE)", w, [
            max_d .- [root_height(tr) for tr in p.trees[:tree]],
            Float64.(p.params[:rate]), Float64.(p.params[:kappa]), Float64.(p.params[:alpha]), Float64.(p.params[:Ne])
        ])
    end

    # 4. BEAST X 10.6.0 (BEAGLE SSE 8t) — 160,000 states (~10s)
    for sd in seeds
        xml = joinpath(ERR_DIR, "bx_$(sd).xml")
        lg  = joinpath(ERR_DIR, "bx_$(sd).log")
        write_beastx_xml(xml, lg, aln100, dates100, emp100, 160_000, 160)
        w = run_timed(`$JAVA_BIN -Xmx4g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8 -seed $sd -overwrite $xml`)
        d = read_tsv_log(lg; burnin_frac = 0.30)
        record_rep!("BEAST X 10.6.0 (BEAGLE SSE 8t)", w, [
            max_d .- d["treeModel.rootHeight"], d["clock.rate"], d["kappa"], d["alpha"], d["constant.popSize"]
        ])
    end

    # 5. BEAST 2.6.7 (BEAGLE SSE 1t) — 110,000 states (~10s)
    for sd in seeds
        xml = joinpath(ERR_DIR, "b2_$(sd).xml")
        lg  = joinpath(ERR_DIR, "b2_$(sd).log")
        write_beast2_xml(xml, lg, aln100, dates100, emp100, 110_000, 110)
        w = run_timed(`$JAVA_BIN -Xmx4g -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain -beagle_CPU -beagle_SSE -seed $sd -overwrite $xml`)
        d = read_tsv_log(lg; burnin_frac = 0.30)
        record_rep!("BEAST 2.6.7 (BEAGLE SSE 1t)", w, [
            max_d .- d["TreeHeight"], d["clockRate"], d["kappa"], d["alpha"], d["popSize"]
        ])
    end

    # 6. RevBayes 1.4.2 (native C++, 1t) — 150 burnin + 450 gens (~10s; ~88 moves/gen ≈ 53k moves)
    for sd in seeds
        rev = joinpath(ERR_DIR, "rb_$(sd).Rev")
        lg  = joinpath(ERR_DIR, "rb_$(sd).log")
        write_revbayes_files(aln100, dates100, emp100, sd, 150, 450, lg, rev)
        w = run_timed(`$RB_BIN $rev`)
        d = read_tsv_log(lg; burnin_frac = 0.0)
        record_rep!("RevBayes 1.4.2 (native C++, 1t)", w, [
            max_d .- d["root_age"], d["clock_rate"], d["kappa"], d["alpha"], d["Ne"]
        ])
    end

    # ==========================================================================
    # Summary Table: Standardized Posterior Mean Error (z-RMSE), Physical Errors & ESS/s
    # ==========================================================================
    println("\n" * "="^112)
    println("EQUAL WALL-CLOCK (~10s) ESTIMATION ERROR SUMMARY (3 Independent Replicates vs 1.2M-State Reference)")
    println("z-RMSE = sqrt(mean(((μ̂ - μ*) / σ*)^2)) in units of posterior SD σ* (LOWER IS BETTER!)")
    println("="^112)
    @printf("%-34s | %6s | %9s | %10s | %10s | %9s | %8s | %8s\n",
            "Engine / Sampler", "Wall", "Mean zRMSE", "tMRCA Err", "Clock Err", "SD RelErr", "MinESS/s", "MedESS/s")
    println("-"^112)

    order_eng = [
        "PhyloInference Native (:MH, 8t)",
        "PhyloInf + BEAGLE (:MH, SSE 8t)",
        "PhyloInference Native (:NUTS_TREE)",
        "BEAST X 10.6.0 (BEAGLE SSE 8t)",
        "BEAST 2.6.7 (BEAGLE SSE 1t)",
        "RevBayes 1.4.2 (native C++, 1t)",
    ]
    for eng in order_eng
        reps = results[eng]
        avg_wall = mean(r.wall for r in reps)
        # z-RMSE per parameter across replicates
        z_rmses = [sqrt(mean(((r.means[i] - mu_star[i]) / sd_star[i])^2 for r in reps)) for i in 1:5]
        mean_zrmse = mean(z_rmses)
        tmrca_days = 365.25 * sqrt(mean((r.means[1] - mu_star[1])^2 for r in reps))
        clk_pct    = 100.0 * sqrt(mean(((r.means[2] - mu_star[2]) / mu_star[2])^2 for r in reps))
        sd_rel     = 100.0 * mean(sqrt(mean(((r.sds[i] - sd_star[i]) / sd_star[i])^2 for r in reps)) for i in 1:5)
        min_ess_s  = mean(r.min_ess / r.wall for r in reps)
        med_ess_s  = mean(r.med_ess / r.wall for r in reps)
        @printf("%-34s | %5.1fs | %9.3f | %7.1f d  | %8.2f%% | %7.1f%%  | %8.2f | %8.2f\n",
                eng, avg_wall, mean_zrmse, tmrca_days, clk_pct, sd_rel, min_ess_s, med_ess_s)
    end
    println("="^112)
end

main()
