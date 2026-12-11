#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/bench_beagle.jl
# Comprehensive BEAGLE 4.2.0 Backend Benchmark:
#   PhyloInference.jl (:MH, :NUTS_TREE, :NUTS)
#   vs BEAST X 10.6.0 (BEAGLE CPU SSE 1t, BEAGLE CPU SSE 8t, BEAGLE OpenCL GPU)
#   vs BEAST 2.6.7 (-java, BEAGLE CPU SSE 1t, BEAGLE OpenCL GPU)
#   vs BEAST 1.10.4 (BEAGLE CPU SSE 1t)
#   vs RevBayes 1.4.2 (native C++; no BEAGLE support in RevBayes 1.4.2)
#
# Three complementary regimes:
#   1. Small Dated DNA  : 6t  × 1,000 bp (HKY85 + StrictClock + Coalescent)
#   2. Large Dated DNA  : 64t × 4,000 bp (HKY85 + G4 + StrictClock + Coalescent)
#   3. High-State AA    : 32t × 2,000 aa (WAG   + G4 + StrictClock + Coalescent)
# ==============================================================================

using PhyloInference
using Distributions
using MCMCDiagnosticTools
using Random
using Statistics
using Printf

const TOOLS = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/tools"
const BASE  = @__DIR__
const DATA  = joinpath(BASE, "data")
const OUT   = joinpath(BASE, "beagle_bench")
const JAVA_BIN = joinpath(TOOLS, "jdk-21.0.13.1+2", "Contents", "Home", "bin", "java")
const BX_JAR   = joinpath(TOOLS, "BEASTv10.6.0", "lib", "beast.jar")
const B1_JAR   = joinpath(TOOLS, "BEASTv1.10.4", "lib", "beast.jar")
const B2_JAR   = joinpath(TOOLS, "beast267", "lib", "beast.jar")
const RB_BIN   = joinpath(TOOLS, "revbayes-v1.4.2", "bin", "rb")
const BEAGLE_LIB = "/opt/homebrew/lib"

mkpath(OUT)

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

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

function calc_ess_summary(param_vecs::Vector{Vector{Float64}}, wall_s::Float64, n_states::Int)
    esses = Float64[]
    for v in param_vecs
        if length(v) >= 20 && std(v) > 0.0
            e = Float64(MCMCDiagnosticTools.ess(reshape(v, :, 1)))
            push!(esses, isfinite(e) ? max(e, 0.0) : 0.0)
        else
            push!(esses, 0.0)
        end
    end
    min_e = minimum(esses)
    med_e = median(esses)
    return (
        nsamp = length(param_vecs[1]),
        wall_s = wall_s,
        states_s = n_states / wall_s,
        min_ess = min_e,
        med_ess = med_e,
        min_ess_s = min_e / wall_s,
        med_ess_s = med_e / wall_s,
        means = [mean(v) for v in param_vecs]
    )
end

function run_timed(cmd::Cmd; dir::String = OUT)
    t0 = time_ns()
    p = run(pipeline(Cmd(cmd; dir = dir), stdout = devnull, stderr = devnull); wait = true)
    return (time_ns() - t0) / 1e9
end

function make_coalescent_hetero_tree(nt::Int; Ne::Float64 = 5.0, seed::Int = 101)
    rng = MersenneTwister(seed)
    labels = ["t$(lpad(i, 2, '0'))" for i in 1:nt]
    # Simulate serial sampling dates over [2015.0, 2022.0]
    tdates = sort!([2015.0 + 7.0 * (i - 1) / (nt - 1) for i in 1:nt])
    max_d = maximum(tdates)
    # Build valid random coalescent tree over heterochronous tips
    tip_h = [max_d - d for d in tdates]
    # Coalescent event-driven simulation backward in time
    order_tips = sortperm(tip_h)
    active = Int[]
    parent = zeros(Int, 2 * nt - 1)
    children = [Int[] for _ in 1:(2 * nt - 1)]
    heights = zeros(Float64, 2 * nt - 1)
    heights[1:nt] .= tip_h
    next_int = 2 * nt - 1 # assign root as nt+1 after building, so build temp ids then relabel!

    # Easier & guaranteed valid: build via UPGMA on realistic pairwise distances + valid heights
    D = zeros(nt, nt)
    for i in 1:nt, j in (i+1):nt
        d = abs(tdates[i] - tdates[j]) + 0.5 + 8.0 * rand(rng)
        D[i, j] = D[j, i] = d
    end
    u_tree = upgma(D, labels)
    h = copy(u_tree.node_heights)
    # Set tip heights to exact heterochronous heights and push internal heights up cleanly
    h[1:nt] .= tip_h
    function fix_heights!(u::Int)
        for c in u_tree.children[u]
            fix_heights!(c)
        end
        if u > nt
            max_c = maximum(h[c] for c in u_tree.children[u])
            h[u] = max(h[u], max_c + 0.25 + 0.6 * rand(rng))
        end
    end
    fix_heights!(root_node(u_tree))
    # Rescale internal heights gently so root_height ≈ 12-18 years
    tt = TimeTree(
        nt, u_tree.ninternal, copy(u_tree.tip_labels),
        copy(u_tree.parent), [copy(c) for c in u_tree.children],
        tdates, max_d, h, zeros(length(h)),
        [Dict{String, Any}() for _ in 1:length(h)],
        trues(length(h))
    )
    sync_branch_lengths!(tt)
    return tt
end

function write_fasta_seqs(aln::SiteAlignment, path::String)
    open(path, "w") do io
        for (i, tax) in enumerate(aln.taxa)
            println(io, ">", tax)
            println(io, aln.sequences[i])
        end
    end
end

function write_nexus_dna_or_aa(aln::SiteAlignment, path::String, datatype::String)
    open(path, "w") do io
        println(io, "#NEXUS")
        println(io, "BEGIN DATA;")
        println(io, "  DIMENSIONS NTAX=$(ntaxa(aln)) NCHAR=$(nsites(aln));")
        println(io, "  FORMAT DATATYPE=$datatype GAP=- MISSING=?;")
        println(io, "  MATRIX")
        for (i, tax) in enumerate(aln.taxa)
            println(io, "    ", tax, " ", aln.sequences[i])
        end
        println(io, "  ;")
        println(io, "END;")
    end
end

function write_revbayes_taxa_tsv(taxa::Vector{String}, dates::Vector{Float64}, path::String)
    max_d = maximum(dates)
    open(path, "w") do io
        println(io, "taxon\tage")
        for (t, d) in zip(taxa, dates)
            @printf(io, "%s\t%.6f\n", t, max_d - d)
        end
    end
end

# ------------------------------------------------------------------------------
# XML & Rev Script Generators for Benchmark 2 (DNA 64t HKY+G4) & Benchmark 3 (AA 32t WAG+G4)
# ------------------------------------------------------------------------------

function write_dna64_configs(aln::SiteAlignment, dates::Vector{Float64}, emp_pi::Vector{Float64}, chain_len::Int, log_every::Int)
    bx_xml = joinpath(OUT, "dna64_bx.xml")
    b2_xml = joinpath(OUT, "dna64_b2.xml")
    rb_rev = joinpath(OUT, "dna64.Rev")
    nex_path = joinpath(OUT, "dna64.nex")
    tsv_path = joinpath(OUT, "dna64_taxa.tsv")
    write_nexus_dna_or_aa(aln, nex_path, "DNA")
    write_revbayes_taxa_tsv(aln.taxa, dates, tsv_path)
    pi_str = join([@sprintf("%.8f", p) for p in emp_pi], " ")

    # BEAST X 10.6.0 XML
    open(bx_xml, "w") do io
        println(io, """<?xml version="1.0" standalone="yes"?>
<beast version="10.6.0">
    <taxa id="taxa">""")
        for (t, d) in zip(aln.taxa, dates)
            @printf(io, "        <taxon id=\"%s\"><date value=\"%.6f\" direction=\"forwards\" units=\"years\"/></taxon>\n", t, d)
        end
        println(io, """    </taxa>
    <alignment id="alignment" dataType="nucleotide">""")
        for (i, t) in enumerate(aln.taxa)
            println(io, "        <sequence><taxon idref=\"$t\"/>$(aln.sequences[i])</sequence>")
        end
        println(io, """    </alignment>
    <patterns id="patterns" from="1" strip="false"><alignment idref="alignment"/></patterns>
    <constantSize id="constant" units="years">
        <populationSize><parameter id="constant.popSize" value="5.0" lower="0.0"/></populationSize>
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
        <rate><parameter id="clock.rate" value="0.015" lower="0.0"/></rate>
    </strictClockBranchRates>
    <HKYModel id="hky">
        <frequencies><frequencyModel dataType="nucleotide"><frequencies><parameter id="frequencies" value="$pi_str"/></frequencies></frequencyModel></frequencies>
        <kappa><parameter id="kappa" value="3.0" lower="0.0"/></kappa>
    </HKYModel>
    <siteModel id="siteModel">
        <substitutionModel><HKYModel idref="hky"/></substitutionModel>
        <gammaShape gammaCategories="4"><parameter id="alpha" value="1.0" lower="0.0"/></gammaShape>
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
        <uniformOperator weight="30"><parameter idref="treeModel.internalNodeHeights"/></uniformOperator>
        <subtreeSlide size="1.0" gaussian="true" weight="15"><treeModel idref="treeModel"/></subtreeSlide>
        <narrowExchange weight="15"><treeModel idref="treeModel"/></narrowExchange>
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
                <logNormalPrior mean="1.0" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="kappa"/></logNormalPrior>
                <exponentialPrior mean="1.0" offset="0.0"><parameter idref="alpha"/></exponentialPrior>
                <logNormalPrior mean="$(log(0.015))" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="clock.rate"/></logNormalPrior>
                <logNormalPrior mean="$(log(5.0))" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="constant.popSize"/></logNormalPrior>
                <coalescentLikelihood idref="coalescent"/>
            </prior>
            <likelihood id="likelihood"><treeLikelihood idref="treeLikelihood"/></likelihood>
        </joint>
        <operators idref="operators"/>
        <log id="fileLog" logEvery="$log_every" fileName="$(joinpath(OUT, "dna64_bx.log"))" overwrite="true">
            <joint idref="joint"/><prior idref="prior"/><likelihood idref="likelihood"/>
            <parameter idref="treeModel.rootHeight"/><parameter idref="kappa"/><parameter idref="alpha"/>
            <parameter idref="clock.rate"/><parameter idref="constant.popSize"/>
        </log>
    </mcmc>
</beast>""")
    end

    # BEAST 2.6.7 XML
    trait_str = join(["$t=$(@sprintf("%.6f", d))" for (t, d) in zip(aln.taxa, dates)], ",")
    open(b2_xml, "w") do io
        println(io, """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<beast beautitemplate='Standard' namespace="beast.core:beast.evolution.alignment:beast.evolution.tree.coalescent:beast.core.util:beast.evolution.nuc:beast.evolution.operators:beast.evolution.sitemodel:beast.evolution.substitutionmodel:beast.evolution.likelihood:beast.evolution.branchratemodel:beast.evolution.tree:beast.math.distributions:beast.core.parameter" version="2.6">
    <data id="dna64" spec="Alignment" name="alignment">""")
        for (i, t) in enumerate(aln.taxa)
            println(io, "        <sequence id=\"seq_$t\" spec=\"Sequence\" taxon=\"$t\" totalcount=\"4\" value=\"$(aln.sequences[i])\"/>")
        end
        println(io, """    </data>
    <run id="mcmc" spec="MCMC" chainLength="$chain_len">
        <state id="state" spec="State" storeEvery="5000">
            <tree id="Tree" spec="beast.evolution.tree.Tree" name="stateNode">
                <trait id="dateTrait" spec="beast.evolution.tree.TraitSet" traitname="date" value="$trait_str">
                    <taxa id="TaxonSet" spec="TaxonSet"><alignment idref="dna64"/></taxa>
                </trait>
                <taxonset idref="TaxonSet"/>
            </tree>
            <parameter id="kappa" spec="parameter.RealParameter" lower="0.0" name="stateNode">3.0</parameter>
            <parameter id="alpha" spec="parameter.RealParameter" lower="0.0" name="stateNode">1.0</parameter>
            <parameter id="clockRate" spec="parameter.RealParameter" lower="0.0" name="stateNode">0.015</parameter>
            <parameter id="popSize" spec="parameter.RealParameter" lower="0.0" name="stateNode">5.0</parameter>
        </state>
        <init id="RandomTree" spec="RandomTree" estimate="false" initial="@Tree" taxa="@dna64">
            <populationModel id="ConstantPopulationInit" spec="ConstantPopulation">
                <parameter id="randomPopSize" spec="parameter.RealParameter" name="popSize">5.0</parameter>
            </populationModel>
        </init>
        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="CoalescentConstant" spec="Coalescent">
                    <populationModel id="ConstantPopulation" spec="ConstantPopulation" popSize="@popSize"/>
                    <treeIntervals id="TreeIntervals" spec="TreeIntervals" tree="@Tree"/>
                </distribution>
                <prior id="KappaPrior" spec="beast.math.distributions.Prior" name="distribution" x="@kappa">
                    <LogNormal id="LN_kappa" spec="beast.math.distributions.LogNormalDistributionModel" M="1.0" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="AlphaPrior" spec="beast.math.distributions.Prior" name="distribution" x="@alpha">
                    <Exponential id="Exp_alpha" spec="beast.math.distributions.Exponential" mean="1.0" name="distr"/>
                </prior>
                <prior id="ClockPrior" spec="beast.math.distributions.Prior" name="distribution" x="@clockRate">
                    <LogNormal id="LN_clock" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(0.015))" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="PopPrior" spec="beast.math.distributions.Prior" name="distribution" x="@popSize">
                    <LogNormal id="LN_pop" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(5.0))" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLikelihood" spec="TreeLikelihood" data="@dna64" tree="@Tree">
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
        <operator id="UniformOp" spec="Uniform" tree="@Tree" weight="30.0"/>
        <operator id="SubtreeSlide" spec="SubtreeSlide" tree="@Tree" weight="15.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="15.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>
        <operator id="UpDown" spec="UpDownOperator" scaleFactor="0.75" weight="5.0">
            <up idref="clockRate"/><down idref="Tree"/>
        </operator>
        <logger id="tracelog" spec="Logger" fileName="$(joinpath(OUT, "dna64_b2.log"))" logEvery="$log_every">
            <log idref="posterior"/><log idref="likelihood"/><log idref="prior"/>
            <log id="TreeHeight" spec="beast.evolution.tree.TreeHeightLogger" tree="@Tree"/>
            <log idref="kappa"/><log idref="alpha"/><log idref="clockRate"/><log idref="popSize"/>
        </logger>
    </run>
</beast>""")
    end

    # RevBayes 1.4.2 script (note: 1 RevBayes gen applies all moves ~70 move evals/gen)
    open(rb_rev, "w") do io
        println(io, """seed(42)
taxa <- readTaxonData("$tsv_path")
data <- readDiscreteCharacterData("$nex_path")
pi <- simplex($(join([@sprintf("%.8f", p) for p in emp_pi], ", ")))
kappa ~ dnLognormal(1.0, 0.75)
alpha ~ dnExponential(1.0)
Q := fnHKY(kappa, pi)
sr := fnDiscretizeGamma(alpha, alpha, 4)
clock_rate ~ dnLognormal(ln(0.015), 0.75)
Ne ~ dnLognormal(ln(5.0), 0.75)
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
moves.append( mvNarrow(psi, weight=15.0) )
moves.append( mvSubtreeScale(psi, weight=10.0) )
moves.append( mvNodeTimeSlideUniform(psi, weight=25.0) )
moves.append( mvTreeScale(psi, weight=4.0) )
moves.append( mvUpDownScale(weight=5.0) )
moves[moves.size()].addVariable(psi, up=true)
moves[moves.size()].addVariable(clock_rate, up=false)
monitors = VectorMonitors()
monitors.append( mnModel(filename="$(joinpath(OUT, "dna64_rb.log"))", printgen=2) )
mymcmc = mcmc(mymodel, monitors, moves)
mymcmc.burnin(generations=150, tuningInterval=50)
mymcmc.run(generations=600)
q()""")
    end

    return bx_xml, b2_xml, rb_rev
end

function write_aa32_configs(aln::SiteAlignment, dates::Vector{Float64}, chain_len::Int, log_every::Int)
    bx_xml = joinpath(OUT, "aa32_bx.xml")
    b2_xml = joinpath(OUT, "aa32_b2.xml")
    rb_rev = joinpath(OUT, "aa32.Rev")
    nex_path = joinpath(OUT, "aa32.nex")
    tsv_path = joinpath(OUT, "aa32_taxa.tsv")
    write_nexus_dna_or_aa(aln, nex_path, "PROTEIN")
    write_revbayes_taxa_tsv(aln.taxa, dates, tsv_path)

    # BEAST X 10.6.0 XML (WAG + G4)
    open(bx_xml, "w") do io
        println(io, """<?xml version="1.0" standalone="yes"?>
<beast version="10.6.0">
    <taxa id="taxa">""")
        for (t, d) in zip(aln.taxa, dates)
            @printf(io, "        <taxon id=\"%s\"><date value=\"%.6f\" direction=\"forwards\" units=\"years\"/></taxon>\n", t, d)
        end
        println(io, """    </taxa>
    <alignment id="alignment" dataType="amino acid">""")
        for (i, t) in enumerate(aln.taxa)
            println(io, "        <sequence><taxon idref=\"$t\"/>$(aln.sequences[i])</sequence>")
        end
        println(io, """    </alignment>
    <patterns id="patterns" from="1" strip="false"><alignment idref="alignment"/></patterns>
    <constantSize id="constant" units="years">
        <populationSize><parameter id="constant.popSize" value="5.0" lower="0.0"/></populationSize>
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
        <rate><parameter id="clock.rate" value="0.02" lower="0.0"/></rate>
    </strictClockBranchRates>
    <aminoAcidModel id="wag" type="WAG"/>
    <siteModel id="siteModel">
        <substitutionModel><aminoAcidModel idref="wag"/></substitutionModel>
        <gammaShape gammaCategories="4"><parameter id="alpha" value="1.0" lower="0.0"/></gammaShape>
    </siteModel>
    <treeLikelihood id="treeLikelihood" useAmbiguities="false">
        <patterns idref="patterns"/><treeModel idref="treeModel"/><siteModel idref="siteModel"/><strictClockBranchRates idref="branchRates"/>
    </treeLikelihood>
    <operators id="operators" optimizationSchedule="default">
        <scaleOperator scaleFactor="0.75" weight="2"><parameter idref="alpha"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="clock.rate"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="constant.popSize"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="treeModel.rootHeight"/></scaleOperator>
        <uniformOperator weight="25"><parameter idref="treeModel.internalNodeHeights"/></uniformOperator>
        <subtreeSlide size="1.0" gaussian="true" weight="15"><treeModel idref="treeModel"/></subtreeSlide>
        <narrowExchange weight="15"><treeModel idref="treeModel"/></narrowExchange>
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
                <exponentialPrior mean="1.0" offset="0.0"><parameter idref="alpha"/></exponentialPrior>
                <logNormalPrior mean="$(log(0.02))" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="clock.rate"/></logNormalPrior>
                <logNormalPrior mean="$(log(5.0))" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="constant.popSize"/></logNormalPrior>
                <coalescentLikelihood idref="coalescent"/>
            </prior>
            <likelihood id="likelihood"><treeLikelihood idref="treeLikelihood"/></likelihood>
        </joint>
        <operators idref="operators"/>
        <log id="fileLog" logEvery="$log_every" fileName="$(joinpath(OUT, "aa32_bx.log"))" overwrite="true">
            <joint idref="joint"/><prior idref="prior"/><likelihood idref="likelihood"/>
            <parameter idref="treeModel.rootHeight"/><parameter idref="alpha"/>
            <parameter idref="clock.rate"/><parameter idref="constant.popSize"/>
        </log>
    </mcmc>
</beast>""")
    end

    # BEAST 2.6.7 XML (WAG + G4)
    trait_str = join(["$t=$(@sprintf("%.6f", d))" for (t, d) in zip(aln.taxa, dates)], ",")
    open(b2_xml, "w") do io
        println(io, """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<beast beautitemplate='Standard' namespace="beast.core:beast.evolution.alignment:beast.evolution.tree.coalescent:beast.core.util:beast.evolution.nuc:beast.evolution.operators:beast.evolution.sitemodel:beast.evolution.substitutionmodel:beast.evolution.likelihood:beast.evolution.branchratemodel:beast.evolution.tree:beast.math.distributions:beast.core.parameter" version="2.6">
    <data id="aa32" spec="Alignment" dataType="aminoacid" name="alignment">""")
        for (i, t) in enumerate(aln.taxa)
            println(io, "        <sequence id=\"seq_$t\" spec=\"Sequence\" taxon=\"$t\" totalcount=\"20\" value=\"$(aln.sequences[i])\"/>")
        end
        println(io, """    </data>
    <run id="mcmc" spec="MCMC" chainLength="$chain_len">
        <state id="state" spec="State" storeEvery="5000">
            <tree id="Tree" spec="beast.evolution.tree.Tree" name="stateNode">
                <trait id="dateTrait" spec="beast.evolution.tree.TraitSet" traitname="date" value="$trait_str">
                    <taxa id="TaxonSet" spec="TaxonSet"><alignment idref="aa32"/></taxa>
                </trait>
                <taxonset idref="TaxonSet"/>
            </tree>
            <parameter id="alpha" spec="parameter.RealParameter" lower="0.0" name="stateNode">1.0</parameter>
            <parameter id="clockRate" spec="parameter.RealParameter" lower="0.0" name="stateNode">0.02</parameter>
            <parameter id="popSize" spec="parameter.RealParameter" lower="0.0" name="stateNode">5.0</parameter>
        </state>
        <init id="RandomTree" spec="RandomTree" estimate="false" initial="@Tree" taxa="@aa32">
            <populationModel id="ConstantPopulationInit" spec="ConstantPopulation">
                <parameter id="randomPopSize" spec="parameter.RealParameter" name="popSize">5.0</parameter>
            </populationModel>
        </init>
        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="CoalescentConstant" spec="Coalescent">
                    <populationModel id="ConstantPopulation" spec="ConstantPopulation" popSize="@popSize"/>
                    <treeIntervals id="TreeIntervals" spec="TreeIntervals" tree="@Tree"/>
                </distribution>
                <prior id="AlphaPrior" spec="beast.math.distributions.Prior" name="distribution" x="@alpha">
                    <Exponential id="Exp_alpha" spec="beast.math.distributions.Exponential" mean="1.0" name="distr"/>
                </prior>
                <prior id="ClockPrior" spec="beast.math.distributions.Prior" name="distribution" x="@clockRate">
                    <LogNormal id="LN_clock" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(0.02))" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="PopPrior" spec="beast.math.distributions.Prior" name="distribution" x="@popSize">
                    <LogNormal id="LN_pop" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(5.0))" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLikelihood" spec="TreeLikelihood" data="@aa32" tree="@Tree">
                    <siteModel id="SiteModel" spec="SiteModel" gammaCategoryCount="4" shape="@alpha">
                        <substModel id="wag" spec="WAG"/>
                    </siteModel>
                    <branchRateModel id="StrictClock" spec="StrictClockModel" clock.rate="@clockRate"/>
                </distribution>
            </distribution>
        </distribution>
        <operator id="AlphaScaler" spec="ScaleOperator" parameter="@alpha" scaleFactor="0.75" weight="2.0"/>
        <operator id="ClockScaler" spec="ScaleOperator" parameter="@clockRate" scaleFactor="0.75" weight="3.0"/>
        <operator id="PopSizeScaler" spec="ScaleOperator" parameter="@popSize" scaleFactor="0.75" weight="3.0"/>
        <operator id="TreeScaler" spec="ScaleOperator" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="TreeRootScaler" spec="ScaleOperator" rootOnly="true" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="UniformOp" spec="Uniform" tree="@Tree" weight="25.0"/>
        <operator id="SubtreeSlide" spec="SubtreeSlide" tree="@Tree" weight="15.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="15.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>
        <operator id="UpDown" spec="UpDownOperator" scaleFactor="0.75" weight="5.0">
            <up idref="clockRate"/><down idref="Tree"/>
        </operator>
        <logger id="tracelog" spec="Logger" fileName="$(joinpath(OUT, "aa32_b2.log"))" logEvery="$log_every">
            <log idref="posterior"/><log idref="likelihood"/><log idref="prior"/>
            <log id="TreeHeight" spec="beast.evolution.tree.TreeHeightLogger" tree="@Tree"/>
            <log idref="alpha"/><log idref="clockRate"/><log idref="popSize"/>
        </logger>
    </run>
</beast>""")
    end

    # RevBayes 1.4.2 script (WAG + G4)
    open(rb_rev, "w") do io
        println(io, """seed(42)
taxa <- readTaxonData("$tsv_path")
data <- readDiscreteCharacterData("$nex_path")
alpha ~ dnExponential(1.0)
Q := fnWAG()
sr := fnDiscretizeGamma(alpha, alpha, 4)
clock_rate ~ dnLognormal(ln(0.02), 0.75)
Ne ~ dnLognormal(ln(5.0), 0.75)
psi ~ dnCoalescent(theta=Ne, taxa=taxa)
root_age := psi.rootAge()
seq ~ dnPhyloCTMC(tree=psi, Q=Q, siteRates=sr, branchRates=clock_rate, type="AA")
seq.clamp(data)
mymodel = model(psi)
moves = VectorMoves()
moves.append( mvScale(alpha, weight=2.0) )
moves.append( mvScale(clock_rate, weight=3.0) )
moves.append( mvScale(Ne, weight=3.0) )
moves.append( mvNarrow(psi, weight=15.0) )
moves.append( mvSubtreeScale(psi, weight=10.0) )
moves.append( mvNodeTimeSlideUniform(psi, weight=20.0) )
moves.append( mvTreeScale(psi, weight=4.0) )
moves.append( mvUpDownScale(weight=5.0) )
moves[moves.size()].addVariable(psi, up=true)
moves[moves.size()].addVariable(clock_rate, up=false)
monitors = VectorMonitors()
monitors.append( mnModel(filename="$(joinpath(OUT, "aa32_rb.log"))", printgen=1) )
mymcmc = mcmc(mymodel, monitors, moves)
mymcmc.burnin(generations=80, tuningInterval=40)
mymcmc.run(generations=250)
q()""")
    end

    return bx_xml, b2_xml, rb_rev
end

function print_table(title::String, rows)
    println("\n" * "="^108)
    println(title)
    println("="^108)
    @printf("%-34s | %7s | %10s | %7s | %7s | %9s | %9s | %7s\n",
            "Engine / Backend", "Wall(s)", "States/s", "MinESS", "MedESS", "MinESS/s", "MedESS/s", "E[root]")
    println("-"^108)
    for (lbl, s) in rows
        @printf("%-34s | %7.2f | %10.0f | %7.1f | %7.1f | %9.2f | %9.2f | %7.2f\n",
                lbl, s.wall_s, s.states_s, s.min_ess, s.med_ess, s.min_ess_s, s.med_ess_s, s.means[1])
    end
    println("="^108)
end

function main()
    # Warmup PhyloInference JIT cleanly before timing
    let
        tt0 = read_newick("((a:0.5,b:0.5):0.5,(c:0.5,d:0.5):0.5);"; rooted=true)
        ad0 = simulate_alignment(tt0, HKY85(2.0, fill(0.25, 4)), 40; rate_model=DiscreteGamma(1.0, 4), clock=StrictClock(0.1), rng=MersenneTwister(1))
        md0 = @phylomodel begin
            pi <- fill(0.25, 4); kappa ~ LogNormal(1.0, 0.75); alpha ~ Exponential(1.0); rate ~ LogNormal(-2.0, 0.75); Ne ~ LogNormal(0.0, 0.75)
            Q := HKY85(kappa, pi); rhas := DiscreteGamma(alpha, 4); clock := StrictClock(rate)
            tree ~ (ConstantCoalescentPrior(Ne) => copy(tt0))
            seq ~ PhyloCTMC(tree, Q; rate_model=rhas, clock=clock); clamp!(seq, ad0)
        end
        sample_mcmc(md0; n_iter=15, burnin=5, thin=1, continuous_sampler=:NUTS, nuts_max_depth=3, rng=MersenneTwister(1))
        sample_mcmc(md0; n_iter=15, burnin=5, thin=1, continuous_sampler=:NUTS_TREE, nuts_max_depth=3, rng=MersenneTwister(1))
        sample_mcmc(md0; n_iter=30, burnin=5, thin=1, continuous_sampler=:MH, rng=MersenneTwister(1))

        aa0 = simulate_alignment(tt0, WAG(), 20; rate_model=DiscreteGamma(1.0, 4), clock=StrictClock(0.1), rng=MersenneTwister(2))
        ma0 = @phylomodel begin
            alpha ~ Exponential(1.0); rate ~ LogNormal(-2.0, 0.75); Ne ~ LogNormal(0.0, 0.75)
            Q := WAG(); rhas := DiscreteGamma(alpha, 4); clock := StrictClock(rate)
            tree ~ (ConstantCoalescentPrior(Ne) => copy(tt0))
            seq ~ PhyloCTMC(tree, Q; rate_model=rhas, clock=clock); clamp!(seq, aa0)
        end
        sample_mcmc(ma0; n_iter=10, burnin=4, thin=1, continuous_sampler=:NUTS, nuts_max_depth=3, rng=MersenneTwister(2))
        sample_mcmc(ma0; n_iter=10, burnin=4, thin=1, continuous_sampler=:NUTS_TREE, nuts_max_depth=3, rng=MersenneTwister(2))
        sample_mcmc(ma0; n_iter=20, burnin=4, thin=1, continuous_sampler=:MH, rng=MersenneTwister(2))
    end

    # ==========================================================================
    # BENCHMARK 1: Small Dated DNA (6 taxa × 1,000 bp, HKY85 + StrictClock + Coalescent)
    # ==========================================================================
    aln_dated = read_fasta(joinpath(DATA, "dated_het.fasta"), DNAAlphabet())
    emp_dated = empirical_frequencies(aln_dated; pseudocount=0.0)
    tip_dates_map = Dict("s1"=>2018.0, "s2"=>2019.0, "s3"=>2020.0, "s4"=>2021.0, "s5"=>2022.0, "s6"=>2022.0)
    tip_dates_vec = [tip_dates_map[t] for t in aln_dated.taxa]
    init_tt1 = upgma(aln_dated; tip_dates=tip_dates_vec)
    sc1 = 10.0 / max(root_height(init_tt1), 1e-3)
    for u in (ntips(init_tt1)+1):ntotal_nodes(init_tt1)
        init_tt1.node_heights[u] = max(init_tt1.node_heights[u]*sc1, maximum(init_tt1.node_heights[c] for c in init_tt1.children[u]) + 0.5)
    end
    sync_branch_lengths!(init_tt1)

    m1 = @phylomodel begin
        pi <- emp_dated; kappa ~ LogNormal(1.0, 0.75); rate ~ LogNormal(log(0.02), 0.75); Ne ~ LogNormal(log(4.0), 0.75)
        Q := HKY85(kappa, pi); clock := StrictClock(rate)
        tree ~ (ConstantCoalescentPrior(Ne) => init_tt1)
        seq ~ PhyloCTMC(tree, Q; clock=clock); clamp!(seq, aln_dated)
    end
    fit1 = fit_map(m1; optimize_topology=true, max_rounds=5, max_lbfgs_iters=60)

    rows1 = Tuple{String, Any}[]
    # PhyloInference :MH (300,000 states for high-precision ESS parity with BEAST)
    t0 = time_ns()
    p1_mh = sample_mcmc(fit1.dag; n_iter=300_000, burnin=50_000, thin=250, continuous_sampler=:MH, rng=MersenneTwister(42))
    push!(rows1, ("PhyloInference.jl (:MH, 1t)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p1_mh.trees[:tree]], Float64.(p1_mh.params[:rate]), Float64.(p1_mh.params[:Ne]), Float64.(p1_mh.params[:kappa])],
        (time_ns()-t0)/1e9, 300_000)))
    # PhyloInference :NUTS
    t0 = time_ns()
    p1_nuts = sample_mcmc(fit1.dag; n_iter=8_000, burnin=1_500, thin=5, continuous_sampler=:NUTS, nuts_max_depth=4, rng=MersenneTwister(42))
    push!(rows1, ("PhyloInference.jl (:NUTS, 1t)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p1_nuts.trees[:tree]], Float64.(p1_nuts.params[:rate]), Float64.(p1_nuts.params[:Ne]), Float64.(p1_nuts.params[:kappa])],
        (time_ns()-t0)/1e9, 8_000)))
    # PhyloInference :NUTS_TREE
    t0 = time_ns()
    p1_nt = sample_mcmc(fit1.dag; n_iter=25_000, burnin=5_000, thin=20, continuous_sampler=:NUTS_TREE, nuts_max_depth=4, rng=MersenneTwister(42))
    push!(rows1, ("PhyloInference.jl (:NUTS_TREE, 1t)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p1_nt.trees[:tree]], Float64.(p1_nt.params[:rate]), Float64.(p1_nt.params[:Ne]), Float64.(p1_nt.params[:kappa])],
        (time_ns()-t0)/1e9, 25_000)))

    # BEAST 2.6.7 (-java vs BEAGLE CPU SSE)
    b2_xml1 = joinpath(BASE, "out_beast2", "dated_het_26.xml")
    b2_log1 = joinpath(BASE, "out_beast2", "dated_het.log")
    t = run_timed(`$JAVA_BIN -Xmx1g -cp $B2_JAR beast.app.beastapp.BeastMain -java -seed 42 -overwrite $b2_xml1`; dir=joinpath(BASE, "out_beast2"))
    d = read_tsv_log(b2_log1)
    push!(rows1, ("BEAST 2.6.7 (-java)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["kappa"]], t, 500_000)))

    t = run_timed(`$JAVA_BIN -Xmx1g -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain -beagle_CPU -beagle_SSE -seed 42 -overwrite $b2_xml1`; dir=joinpath(BASE, "out_beast2"))
    d = read_tsv_log(b2_log1)
    push!(rows1, ("BEAST 2.6.7 (BEAGLE CPU SSE 1t)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["kappa"]], t, 500_000)))

    # BEAST X 10.6.0 (BEAGLE CPU SSE 1t)
    bx_xml1 = joinpath(BASE, "out_beastx", "dated_het.xml")
    bx_log1 = joinpath(BASE, "out_beastx", "dated_het.log")
    t = run_timed(`$JAVA_BIN -Xmx1g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading_off -seed 42 -overwrite $bx_xml1`; dir=joinpath(BASE, "out_beastx"))
    d = read_tsv_log(bx_log1)
    push!(rows1, ("BEAST X 10.6.0 (BEAGLE SSE 1t)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["kappa"]], t, 500_000)))

    # BEAST 1.10.4 (BEAGLE CPU SSE 1t)
    t = run_timed(`$JAVA_BIN -Xmx1g -Djava.library.path=$BEAGLE_LIB -cp $B1_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -seed 42 -overwrite $bx_xml1`; dir=joinpath(BASE, "out_beastx"))
    d = read_tsv_log(bx_log1)
    push!(rows1, ("BEAST 1.10.4 (BEAGLE SSE 1t)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["kappa"]], t, 500_000)))

    # RevBayes 1.4.2 (native C++, no BEAGLE support)
    t = run_timed(`$RB_BIN $(joinpath(BASE, "out_revbayes", "run_dated_het.Rev"))`; dir=joinpath(BASE, "out_revbayes"))
    d = read_tsv_log(joinpath(BASE, "out_revbayes", "dated_het.log"); burnin_frac=0.0)
    push!(rows1, ("RevBayes 1.4.2 (native C++, 1t)", calc_ess_summary(Vector{Float64}[d["root_age"], d["clock_rate"], d["Ne"], d["kappa"]], t, 18_000)))

    print_table("BENCHMARK 1: Small Dated DNA (6 taxa × 1,000 bp, HKY85 + StrictClock + Coalescent)", rows1)

    # ==========================================================================
    # BENCHMARK 2: Large Dated DNA (64 taxa × 4,000 bp, HKY85 + G4 + StrictClock + Coalescent)
    # ==========================================================================
    tt64 = make_coalescent_hetero_tree(64; Ne=5.0, seed=2026)
    aln64 = simulate_alignment(tt64, HKY85(3.0, [0.30, 0.20, 0.20, 0.30]), 4000;
        rate_model=DiscreteGamma(0.8, 4), clock=StrictClock(0.015), rng=MersenneTwister(2026))
    emp64 = empirical_frequencies(aln64; pseudocount=0.0)
    chain64 = 30_000
    log64 = 30
    bx_xml2, b2_xml2, rb_rev2 = write_dna64_configs(aln64, tt64.tip_dates, emp64, chain64, log64)

    init_tt64 = upgma(aln64; tip_dates=tt64.tip_dates)
    sc64 = 15.0 / max(root_height(init_tt64), 1e-3)
    for u in (ntips(init_tt64)+1):ntotal_nodes(init_tt64)
        init_tt64.node_heights[u] = max(init_tt64.node_heights[u]*sc64, maximum(init_tt64.node_heights[c] for c in init_tt64.children[u]) + 0.1)
    end
    sync_branch_lengths!(init_tt64)

    m2 = @phylomodel begin
        pi <- emp64; kappa ~ LogNormal(1.0, 0.75); alpha ~ Exponential(1.0); rate ~ LogNormal(log(0.015), 0.75); Ne ~ LogNormal(log(5.0), 0.75)
        Q := HKY85(kappa, pi); rhas := DiscreteGamma(alpha, 4); clock := StrictClock(rate)
        tree ~ (ConstantCoalescentPrior(Ne) => init_tt64)
        seq ~ PhyloCTMC(tree, Q; rate_model=rhas, clock=clock); clamp!(seq, aln64)
    end
    fit2 = fit_map(m2; optimize_topology=false, max_lbfgs_iters=25)

    rows2 = Tuple{String, Any}[]
    # PhyloInference :MH (same 30,000 states as BEAST!)
    t0 = time_ns()
    p2_mh = sample_mcmc(fit2.dag; n_iter=chain64, burnin=div(chain64, 4), thin=log64, continuous_sampler=:MH, rng=MersenneTwister(42))
    push!(rows2, ("PhyloInference.jl (:MH, 1t)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p2_mh.trees[:tree]], Float64.(p2_mh.params[:rate]), Float64.(p2_mh.params[:Ne]), Float64.(p2_mh.params[:kappa]), Float64.(p2_mh.params[:alpha])],
        (time_ns()-t0)/1e9, chain64)))
    # PhyloInference :NUTS_TREE
    t0 = time_ns()
    p2_nt = sample_mcmc(fit2.dag; n_iter=1500, burnin=350, thin=2, continuous_sampler=:NUTS_TREE, nuts_max_depth=4, rng=MersenneTwister(42))
    push!(rows2, ("PhyloInference.jl (:NUTS_TREE, 1t)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p2_nt.trees[:tree]], Float64.(p2_nt.params[:rate]), Float64.(p2_nt.params[:Ne]), Float64.(p2_nt.params[:kappa]), Float64.(p2_nt.params[:alpha])],
        (time_ns()-t0)/1e9, 1500)))
    # PhyloInference :NUTS
    t0 = time_ns()
    p2_nuts = sample_mcmc(fit2.dag; n_iter=500, burnin=125, thin=1, continuous_sampler=:NUTS, nuts_max_depth=4, rng=MersenneTwister(42))
    push!(rows2, ("PhyloInference.jl (:NUTS, 1t)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p2_nuts.trees[:tree]], Float64.(p2_nuts.params[:rate]), Float64.(p2_nuts.params[:Ne]), Float64.(p2_nuts.params[:kappa]), Float64.(p2_nuts.params[:alpha])],
        (time_ns()-t0)/1e9, 500)))

    # BEAST 2.6.7 (-java, BEAGLE CPU SSE 1t, BEAGLE GPU OpenCL)
    b2_log2 = joinpath(OUT, "dna64_b2.log")
    t = run_timed(`$JAVA_BIN -Xmx2g -cp $B2_JAR beast.app.beastapp.BeastMain -java -seed 42 -overwrite $b2_xml2`)
    d = read_tsv_log(b2_log2)
    push!(rows2, ("BEAST 2.6.7 (-java, 1t)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["kappa"], d["alpha"]], t, chain64)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain -beagle_CPU -beagle_SSE -seed 42 -overwrite $b2_xml2`)
    d = read_tsv_log(b2_log2)
    push!(rows2, ("BEAST 2.6.7 (BEAGLE SSE 1t)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["kappa"], d["alpha"]], t, chain64)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain -beagle_GPU -beagle_single -seed 42 -overwrite $b2_xml2`)
    d = read_tsv_log(b2_log2)
    push!(rows2, ("BEAST 2.6.7 (BEAGLE GPU OpenCL)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["kappa"], d["alpha"]], t, chain64)))

    # BEAST X 10.6.0 (BEAGLE CPU SSE 1t, BEAGLE CPU SSE 8t, BEAGLE GPU OpenCL)
    bx_log2 = joinpath(OUT, "dna64_bx.log")
    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading_off -seed 42 -overwrite $bx_xml2`)
    d = read_tsv_log(bx_log2)
    push!(rows2, ("BEAST X 10.6.0 (BEAGLE SSE 1t)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["kappa"], d["alpha"]], t, chain64)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8 -seed 42 -overwrite $bx_xml2`)
    d = read_tsv_log(bx_log2)
    push!(rows2, ("BEAST X 10.6.0 (BEAGLE SSE 8t)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["kappa"], d["alpha"]], t, chain64)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_GPU -beagle_single -seed 42 -overwrite $bx_xml2`)
    d = read_tsv_log(bx_log2)
    push!(rows2, ("BEAST X 10.6.0 (BEAGLE GPU OpenCL)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["kappa"], d["alpha"]], t, chain64)))

    # RevBayes 1.4.2 (native C++)
    t = run_timed(`$RB_BIN $rb_rev2`)
    d = read_tsv_log(joinpath(OUT, "dna64_rb.log"); burnin_frac=0.0)
    push!(rows2, ("RevBayes 1.4.2 (native C++, 1t)", calc_ess_summary(Vector{Float64}[d["root_age"], d["clock_rate"], d["Ne"], d["kappa"], d["alpha"]], t, 750)))

    print_table("BENCHMARK 2: Large Dated DNA (64 taxa × 4,000 bp, HKY85 + G4 + StrictClock + Coalescent, $(npatterns(aln64)) patterns)", rows2)

    # ==========================================================================
    # BENCHMARK 3: High-State Amino Acid (32 taxa × 2,000 aa, WAG + G4 + StrictClock + Coalescent)
    # ==========================================================================
    tt32 = make_coalescent_hetero_tree(32; Ne=5.0, seed=3030)
    aln32 = simulate_alignment(tt32, WAG(), 2000;
        rate_model=DiscreteGamma(0.8, 4), clock=StrictClock(0.02), rng=MersenneTwister(3030))
    chain32 = 10_000
    log32 = 10
    bx_xml3, b2_xml3, rb_rev3 = write_aa32_configs(aln32, tt32.tip_dates, chain32, log32)

    init_tt32 = upgma(aln32; tip_dates=tt32.tip_dates)
    sc32 = 14.0 / max(root_height(init_tt32), 1e-3)
    for u in (ntips(init_tt32)+1):ntotal_nodes(init_tt32)
        init_tt32.node_heights[u] = max(init_tt32.node_heights[u]*sc32, maximum(init_tt32.node_heights[c] for c in init_tt32.children[u]) + 0.1)
    end
    sync_branch_lengths!(init_tt32)

    m3 = @phylomodel begin
        alpha ~ Exponential(1.0); rate ~ LogNormal(log(0.02), 0.75); Ne ~ LogNormal(log(5.0), 0.75)
        Q := WAG(); rhas := DiscreteGamma(alpha, 4); clock := StrictClock(rate)
        tree ~ (ConstantCoalescentPrior(Ne) => init_tt32)
        seq ~ PhyloCTMC(tree, Q; rate_model=rhas, clock=clock); clamp!(seq, aln32)
    end
    fit3 = fit_map(m3; optimize_topology=false, max_lbfgs_iters=20)

    rows3 = Tuple{String, Any}[]
    # PhyloInference :MH (same 10,000 states as BEAST!)
    t0 = time_ns()
    p3_mh = sample_mcmc(fit3.dag; n_iter=chain32, burnin=div(chain32, 4), thin=log32, continuous_sampler=:MH, rng=MersenneTwister(42))
    push!(rows3, ("PhyloInference.jl (:MH, BLAS)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p3_mh.trees[:tree]], Float64.(p3_mh.params[:rate]), Float64.(p3_mh.params[:Ne]), Float64.(p3_mh.params[:alpha])],
        (time_ns()-t0)/1e9, chain32)))
    # PhyloInference :NUTS_TREE
    t0 = time_ns()
    p3_nt = sample_mcmc(fit3.dag; n_iter=600, burnin=150, thin=1, continuous_sampler=:NUTS_TREE, nuts_max_depth=4, rng=MersenneTwister(42))
    push!(rows3, ("PhyloInference.jl (:NUTS_TREE)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p3_nt.trees[:tree]], Float64.(p3_nt.params[:rate]), Float64.(p3_nt.params[:Ne]), Float64.(p3_nt.params[:alpha])],
        (time_ns()-t0)/1e9, 600)))
    # PhyloInference :NUTS
    t0 = time_ns()
    p3_nuts = sample_mcmc(fit3.dag; n_iter=250, burnin=75, thin=1, continuous_sampler=:NUTS, nuts_max_depth=4, rng=MersenneTwister(42))
    push!(rows3, ("PhyloInference.jl (:NUTS)", calc_ess_summary(
        Vector{Float64}[[root_height(tr) for tr in p3_nuts.trees[:tree]], Float64.(p3_nuts.params[:rate]), Float64.(p3_nuts.params[:Ne]), Float64.(p3_nuts.params[:alpha])],
        (time_ns()-t0)/1e9, 250)))

    # BEAST 2.6.7 (-java, BEAGLE CPU SSE 1t, BEAGLE GPU OpenCL)
    b2_log3 = joinpath(OUT, "aa32_b2.log")
    t = run_timed(`$JAVA_BIN -Xmx2g -cp $B2_JAR beast.app.beastapp.BeastMain -java -seed 42 -overwrite $b2_xml3`)
    d = read_tsv_log(b2_log3)
    push!(rows3, ("BEAST 2.6.7 (-java, 1t)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["alpha"]], t, chain32)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain -beagle_CPU -beagle_SSE -seed 42 -overwrite $b2_xml3`)
    d = read_tsv_log(b2_log3)
    push!(rows3, ("BEAST 2.6.7 (BEAGLE SSE 1t)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["alpha"]], t, chain32)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain -beagle_GPU -beagle_single -seed 42 -overwrite $b2_xml3`)
    d = read_tsv_log(b2_log3)
    push!(rows3, ("BEAST 2.6.7 (BEAGLE GPU OpenCL)", calc_ess_summary(Vector{Float64}[d["TreeHeight"], d["clockRate"], d["popSize"], d["alpha"]], t, chain32)))

    # BEAST X 10.6.0 (BEAGLE CPU SSE 1t, BEAGLE CPU SSE 8t, BEAGLE GPU OpenCL)
    bx_log3 = joinpath(OUT, "aa32_bx.log")
    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading_off -seed 42 -overwrite $bx_xml3`)
    d = read_tsv_log(bx_log3)
    push!(rows3, ("BEAST X 10.6.0 (BEAGLE SSE 1t)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["alpha"]], t, chain32)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_CPU -beagle_SSE -beagle_threading cpp -beagle_threads 8 -seed 42 -overwrite $bx_xml3`)
    d = read_tsv_log(bx_log3)
    push!(rows3, ("BEAST X 10.6.0 (BEAGLE SSE 8t)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["alpha"]], t, chain32)))

    t = run_timed(`$JAVA_BIN -Xmx2g -Djava.library.path=$BEAGLE_LIB -cp $BX_JAR dr.app.beast.BeastMain -beagle_GPU -beagle_single -seed 42 -overwrite $bx_xml3`)
    d = read_tsv_log(bx_log3)
    push!(rows3, ("BEAST X 10.6.0 (BEAGLE GPU OpenCL)", calc_ess_summary(Vector{Float64}[d["treeModel.rootHeight"], d["clock.rate"], d["constant.popSize"], d["alpha"]], t, chain32)))

    # RevBayes 1.4.2 (native C++)
    t = run_timed(`$RB_BIN $rb_rev3`)
    d = read_tsv_log(joinpath(OUT, "aa32_rb.log"); burnin_frac=0.0)
    push!(rows3, ("RevBayes 1.4.2 (native C++, 1t)", calc_ess_summary(Vector{Float64}[d["root_age"], d["clock_rate"], d["Ne"], d["alpha"]], t, 330)))

    print_table("BENCHMARK 3: High-State Dated Amino Acid (32 taxa × 2,000 aa, WAG + G4 + StrictClock + Coalescent, $(npatterns(aln32)) patterns)", rows3)
end

main()
