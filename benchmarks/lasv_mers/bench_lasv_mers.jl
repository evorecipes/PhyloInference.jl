#!/usr/bin/env julia
# ==============================================================================
# benchmarks/lasv_mers/bench_lasv_mers.jl
# Head-to-Head Real Viral Phylodynamics Benchmark:
#   1. Lassa Fever Virus (LASV.phy: 72 taxa × 7,429 bp, 3,313 patterns, 1976–2012)
#   2. MERS-CoV Spike    (mers_spike.fasta: 313 taxa × 4,062 bp, 228 patterns, 2012–2016)
#
# Identical Mathematical Model across all 4 packages:
#   HKY85(kappa, emp_pi) + DiscreteGamma(alpha, 4) + StrictClock(rate) + ConstantCoalescent(Ne)
#   with exact heterochronous tip dates!
#
# Engines compared under equal ~20 s wall-clock budgets (3 seeds each):
#   - PhyloInference.jl: ExactRepeat 8t (+ F1a Full-Fitch SPR / + E3b Lorentz-Fitch SPR / M1 only)
#   - PhyloInference.jl: Native 8t (+ F1a), BEAGLE 8t (+ F1a)
#   - BEAST X 10.6.0:    BEAGLE 4.2.0 CPU SSE 1t, SSE 8t (-threads 8 -beagle_instances 8), OpenCL GPU
#   - BEAST 2.6.7:       BEAGLE 4.2.0 CPU SSE 1t, SSE 8t (-threads 8 -instances 8)
#   - RevBayes 1.4.2:    Native C++ 1t (calibrated to ~20 s wall clock)
#
# Run with: julia -t 8 --project=. benchmarks/lasv_mers/bench_lasv_mers.jl
# ==============================================================================

using PhyloInference
using Dates
using Distributions
using MCMCDiagnosticTools
using Random
using Serialization
using Statistics
using Printf

const SCRATCH    = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch"
const DATA_DIR   = joinpath(SCRATCH, "lasv_mers")
const RUN_DIR    = joinpath(DATA_DIR, "runs")
const TOOLS      = joinpath(SCRATCH, "tools")
const JAVA_BIN   = joinpath(TOOLS, "jdk-21.0.13.1+2", "Contents", "Home", "bin", "java")
const BX_JAR     = joinpath(TOOLS, "BEASTv10.6.0", "lib", "beast.jar")
const B2_JAR     = joinpath(TOOLS, "beast267", "lib", "beast.jar")
const RB_BIN     = joinpath(TOOLS, "revbayes-v1.4.2", "bin", "rb")
const BEAGLE_LIB = "/opt/homebrew/lib"

mkpath(RUN_DIR)

const SEEDS = [101, 202, 303]

function safe_ess(v::AbstractVector{Float64})::Float64
    (length(v) >= 20 && std(v) > 1e-15) || return 0.0
    e = Float64(MCMCDiagnosticTools.ess(reshape(collect(v), :, 1)))
    return isfinite(e) ? max(e, 0.0) : 0.0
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

function run_timed_cmd(cmd::Cmd; dir::String = RUN_DIR)
    t0 = time_ns()
    run(pipeline(Cmd(cmd; dir = dir), stdout = devnull, stderr = devnull))
    return (time_ns() - t0) / 1e9
end

# ------------------------------------------------------------------------------
# Dataset Loaders & Shared Priors
# ------------------------------------------------------------------------------

struct ViralDataset
    name::String
    aln::SiteAlignment{DNAAlphabet}
    dates::Vector{Float64}
    max_date::Float64
    emp_pi::Vector{Float64}
    ne_prior_med::Float64
    ne_prior_sd::Float64
    rate_prior_med::Float64
    rate_prior_sd::Float64
    kappa_prior_med::Float64
    kappa_prior_sd::Float64
    budget_s::Float64
    use_gpu_bx::Bool
end

function load_lasv()
    aln = read_phylip(joinpath(DATA_DIR, "LASV.phy"), DNAAlphabet())
    dates = Float64[parse(Float64, split(t, "-")[end]) for t in aln.taxa]
    emp_pi = empirical_frequencies(aln; pseudocount = 0.0)
    return ViralDataset("LASV", aln, dates, maximum(dates), emp_pi, 50.0, 1.5, 0.001, 1.0, 5.0, 1.0, 20.0, true)
end

function load_mers()
    aln = read_fasta(joinpath(DATA_DIR, "mers_spike.fasta"), DNAAlphabet())
    dmap = Dict(split(l, "\t")[1] => parse(Float64, split(l, "\t")[2]) for l in readlines(joinpath(DATA_DIR, "mers_spike_dates.tsv"))[2:end])
    dates = Float64[dmap[t] for t in aln.taxa]
    emp_pi = empirical_frequencies(aln; pseudocount = 0.0)
    return ViralDataset("MERS", aln, dates, maximum(dates), emp_pi, 5.0, 1.5, 0.001, 1.0, 5.0, 1.0, 20.0, false)
end

# ------------------------------------------------------------------------------
# XML & RevBayes Script Generators (Identical Mathematical Models!)
# ------------------------------------------------------------------------------

function write_beastx_xml(xml_path, log_path, ds::ViralDataset, chain_len::Int, log_every::Int)
    pi_str = join([@sprintf("%.8f", p) for p in ds.emp_pi], " ")
    nt = ntaxa(ds.aln)
    w_unif = max(30, round(Int, 0.4 * nt))
    w_slide = max(15, round(Int, 0.25 * nt))
    w_narr = max(15, round(Int, 0.25 * nt))
    open(xml_path, "w") do io
        println(io, """<?xml version="1.0" standalone="yes"?>
<beast version="10.6.0">
    <taxa id="taxa">""")
        for (t, d) in zip(ds.aln.taxa, ds.dates)
            @printf(io, "        <taxon id=\"%s\"><date value=\"%.8f\" direction=\"forwards\" units=\"years\"/></taxon>\n", t, d)
        end
        println(io, """    </taxa>
    <alignment id="alignment" dataType="nucleotide">""")
        for (i, t) in enumerate(ds.aln.taxa)
            println(io, "        <sequence><taxon idref=\"$t\"/>$(ds.aln.sequences[i])</sequence>")
        end
        println(io, """    </alignment>
    <patterns id="patterns" from="1" strip="false"><alignment idref="alignment"/></patterns>
    <constantSize id="constant" units="years">
        <populationSize><parameter id="constant.popSize" value="$(ds.ne_prior_med)" lower="0.0"/></populationSize>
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
        <rate><parameter id="clock.rate" value="$(ds.rate_prior_med)" lower="0.0"/></rate>
    </strictClockBranchRates>
    <HKYModel id="hky">
        <frequencies><frequencyModel dataType="nucleotide"><frequencies><parameter id="frequencies" value="$pi_str"/></frequencies></frequencyModel></frequencies>
        <kappa><parameter id="kappa" value="$(ds.kappa_prior_med)" lower="0.0"/></kappa>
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
        <uniformOperator weight="$w_unif"><parameter idref="treeModel.internalNodeHeights"/></uniformOperator>
        <subtreeSlide size="1.0" gaussian="true" weight="$w_slide"><treeModel idref="treeModel"/></subtreeSlide>
        <narrowExchange weight="$w_narr"><treeModel idref="treeModel"/></narrowExchange>
        <wideExchange weight="3"><treeModel idref="treeModel"/></wideExchange>
        <wilsonBalding weight="3"><treeModel idref="treeModel"/></wilsonBalding>
        <upDownOperator scaleFactor="0.75" weight="6">
            <up><parameter idref="clock.rate"/></up>
            <down><parameter idref="treeModel.allInternalNodeHeights"/></down>
        </upDownOperator>
    </operators>
    <mcmc id="mcmc" chainLength="$chain_len" autoOptimize="true">
        <joint id="joint">
            <prior id="prior">
                <logNormalPrior mean="$(log(ds.kappa_prior_med))" stdev="$(ds.kappa_prior_sd)" offset="0.0" meanInRealSpace="false"><parameter idref="kappa"/></logNormalPrior>
                <exponentialPrior mean="1.0" offset="0.0"><parameter idref="alpha"/></exponentialPrior>
                <logNormalPrior mean="$(log(ds.rate_prior_med))" stdev="$(ds.rate_prior_sd)" offset="0.0" meanInRealSpace="false"><parameter idref="clock.rate"/></logNormalPrior>
                <logNormalPrior mean="$(log(ds.ne_prior_med))" stdev="$(ds.ne_prior_sd)" offset="0.0" meanInRealSpace="false"><parameter idref="constant.popSize"/></logNormalPrior>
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

function write_beast2_xml(xml_path, log_path, ds::ViralDataset, chain_len::Int, log_every::Int)
    pi_str = join([@sprintf("%.8f", p) for p in ds.emp_pi], " ")
    trait_str = join(["$t=$(@sprintf("%.8f", d))" for (t, d) in zip(ds.aln.taxa, ds.dates)], ",")
    nt = ntaxa(ds.aln)
    w_unif = max(30.0, 0.4 * nt)
    w_slide = max(15.0, 0.25 * nt)
    w_narr = max(15.0, 0.25 * nt)
    open(xml_path, "w") do io
        println(io, """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<beast beautitemplate='Standard' namespace="beast.core:beast.evolution.alignment:beast.evolution.tree.coalescent:beast.core.util:beast.evolution.nuc:beast.evolution.operators:beast.evolution.sitemodel:beast.evolution.substitutionmodel:beast.evolution.likelihood:beast.evolution.branchratemodel:beast.evolution.tree:beast.math.distributions:beast.core.parameter" version="2.6">
    <data id="virus" spec="Alignment" name="alignment">""")
        for (i, t) in enumerate(ds.aln.taxa)
            println(io, "        <sequence id=\"seq_$i\" spec=\"Sequence\" taxon=\"$t\" totalcount=\"4\" value=\"$(ds.aln.sequences[i])\"/>")
        end
        println(io, """    </data>
    <run id="mcmc" spec="MCMC" chainLength="$chain_len">
        <state id="state" spec="State" storeEvery="5000">
            <tree id="Tree" spec="beast.evolution.tree.Tree" name="stateNode">
                <trait id="dateTrait" spec="beast.evolution.tree.TraitSet" traitname="date" value="$trait_str">
                    <taxa id="TaxonSet" spec="TaxonSet"><alignment idref="virus"/></taxa>
                </trait>
                <taxonset idref="TaxonSet"/>
            </tree>
            <parameter id="kappa" spec="parameter.RealParameter" lower="0.0" name="stateNode">$(ds.kappa_prior_med)</parameter>
            <parameter id="alpha" spec="parameter.RealParameter" lower="0.0" name="stateNode">0.5</parameter>
            <parameter id="clockRate" spec="parameter.RealParameter" lower="0.0" name="stateNode">$(ds.rate_prior_med)</parameter>
            <parameter id="popSize" spec="parameter.RealParameter" lower="0.0" name="stateNode">$(ds.ne_prior_med)</parameter>
        </state>
        <init id="RandomTree" spec="RandomTree" estimate="false" initial="@Tree" taxa="@virus">
            <populationModel id="ConstantPopulationInit" spec="ConstantPopulation">
                <parameter id="randomPopSize" spec="parameter.RealParameter" name="popSize">$(ds.ne_prior_med)</parameter>
            </populationModel>
        </init>
        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="CoalescentConstant" spec="Coalescent">
                    <populationModel id="ConstantPopulation" spec="ConstantPopulation" popSize="@popSize"/>
                    <treeIntervals id="TreeIntervals" spec="TreeIntervals" tree="@Tree"/>
                </distribution>
                <prior id="KappaPrior" spec="beast.math.distributions.Prior" name="distribution" x="@kappa">
                    <LogNormal id="LN_kappa" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(ds.kappa_prior_med))" S="$(ds.kappa_prior_sd)" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="AlphaPrior" spec="beast.math.distributions.Prior" name="distribution" x="@alpha">
                    <Exponential id="Exp_alpha" spec="beast.math.distributions.Exponential" mean="1.0" name="distr"/>
                </prior>
                <prior id="ClockPrior" spec="beast.math.distributions.Prior" name="distribution" x="@clockRate">
                    <LogNormal id="LN_clock" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(ds.rate_prior_med))" S="$(ds.rate_prior_sd)" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="PopPrior" spec="beast.math.distributions.Prior" name="distribution" x="@popSize">
                    <LogNormal id="LN_pop" spec="beast.math.distributions.LogNormalDistributionModel" M="$(log(ds.ne_prior_med))" S="$(ds.ne_prior_sd)" meanInRealSpace="false" name="distr"/>
                </prior>
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLikelihood" spec="TreeLikelihood" data="@virus" tree="@Tree" useAmbiguities="false">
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
        <operator id="UniformOp" spec="Uniform" tree="@Tree" weight="$w_unif"/>
        <operator id="SubtreeSlide" spec="SubtreeSlide" tree="@Tree" weight="$w_slide"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="$w_narr"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>
        <operator id="UpDown" spec="UpDownOperator" scaleFactor="0.75" weight="6.0">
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

function write_revbayes_files(ds::ViralDataset, seed::Int, burn_gen::Int, run_gen::Int, log_path::String, rev_path::String)
    nex_path = joinpath(RUN_DIR, "$(ds.name)_rb.nex")
    tsv_path = joinpath(RUN_DIR, "$(ds.name)_rb_taxa.tsv")
    clean_taxa = [replace(t, "-" => "_", "|" => "_", "/" => "_") for t in ds.aln.taxa]
    if !isfile(nex_path)
        open(nex_path, "w") do io
            println(io, "#NEXUS\nBEGIN DATA;\n  DIMENSIONS NTAX=$(ntaxa(ds.aln)) NCHAR=$(nsites(ds.aln));")
            println(io, "  FORMAT DATATYPE=DNA GAP=- MISSING=?;\n  MATRIX")
            for (i, t) in enumerate(clean_taxa)
                println(io, "    ", t, " ", ds.aln.sequences[i])
            end
            println(io, "  ;\nEND;")
        end
        open(tsv_path, "w") do io
            println(io, "taxon\tage")
            for (t, d) in zip(clean_taxa, ds.dates)
                @printf(io, "%s\t%.8f\n", t, ds.max_date - d)
            end
        end
    end
    nt = ntaxa(ds.aln)
    w_narr = max(15.0, 0.25 * nt)
    w_slid = max(25.0, 0.40 * nt)
    open(rev_path, "w") do io
        println(io, """seed($seed)
taxa <- readTaxonData("$tsv_path")
data <- readDiscreteCharacterData("$nex_path")
pi <- simplex($(join([@sprintf("%.8f", p) for p in ds.emp_pi], ", ")))
kappa ~ dnLognormal(ln($(ds.kappa_prior_med)), $(ds.kappa_prior_sd))
alpha ~ dnExponential(1.0)
Q := fnHKY(kappa, pi)
sr := fnDiscretizeGamma(alpha, alpha, 4)
clock_rate ~ dnLognormal(ln($(ds.rate_prior_med)), $(ds.rate_prior_sd))
Ne ~ dnLognormal(ln($(ds.ne_prior_med)), $(ds.ne_prior_sd))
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
moves.append( mvNarrow(psi, weight=$w_narr) )
moves.append( mvSubtreeScale(psi, weight=15.0) )
moves.append( mvNodeTimeSlideUniform(psi, weight=$w_slid) )
moves.append( mvTreeScale(psi, weight=3.0) )
moves.append( mvUpDownScale(weight=6.0) )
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

# ------------------------------------------------------------------------------
# PhyloInference.jl Timed Driver & Model Builder
# ------------------------------------------------------------------------------

function build_phyloinf_dag(ds::ViralDataset, tr_init::TimeTree, backend, rng::AbstractRNG)
    k0 = clamp(ds.kappa_prior_med * exp(0.25 * randn(rng)), 1.0, 30.0)
    a0 = clamp(0.5 * exp(0.25 * randn(rng)), 0.08, 3.0)
    r0 = clamp(ds.rate_prior_med * exp(0.25 * randn(rng)), 1e-5, 0.02)
    n0 = clamp(ds.ne_prior_med * exp(0.25 * randn(rng)), 0.1, 1000.0)
    tr0 = deepcopy(tr_init)
    sc = clamp(exp(0.10 * randn(rng)), 0.85, 1.15)
    for u in postorder_nodes(tr0)
        is_tip(tr0, u) && continue
        tr0.node_heights[u] = max(tr0.node_heights[u] * sc,
            maximum(tr0.node_heights[c] for c in tr0.children[u]) + 0.005)
    end
    sync_branch_lengths!(tr0)
    dag = ModelDAG()
    add_constant!(dag, :pi, ds.emp_pi)
    add_stochastic!(dag, :kappa, Symbol[], _ -> LogNormal(log(ds.kappa_prior_med), ds.kappa_prior_sd); init = k0)
    add_stochastic!(dag, :alpha, Symbol[], _ -> Exponential(1.0); init = a0)
    add_stochastic!(dag, :rate, Symbol[], _ -> LogNormal(log(ds.rate_prior_med), ds.rate_prior_sd); init = r0)
    add_stochastic!(dag, :Ne, Symbol[], _ -> LogNormal(log(ds.ne_prior_med), ds.ne_prior_sd); init = n0)
    add_deterministic!(dag, :Q, [:kappa, :pi], d -> HKY85(d[:kappa], d[:pi]))
    add_deterministic!(dag, :rhas, [:alpha], d -> DiscreteGamma(d[:alpha], 4))
    add_deterministic!(dag, :clock, [:rate], d -> StrictClock(d[:rate]))
    add_stochastic!(dag, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init = tr0)
    add_stochastic!(dag, :seq, [:tree, :Q, :rhas, :clock],
        d -> PhyloCTMC(d[:tree], d[:Q]; rate_model = d[:rhas], clock = d[:clock], backend = backend))
    clamp!(dag, :seq, ds.aln)
    return dag
end

function run_timed_pi(dag::ModelDAG, ops::Vector{AbstractPhyloOperator};
                      budget_s::Float64, burnin_frac::Float64 = 0.25, sample_every::Int = 100,
                      rng::AbstractRNG, start_time_ns::UInt64)
    d = deepcopy(dag)
    evaluate!(d; force_full = true)
    w = [operator_weight(op) for op in ops]
    cw = cumsum(w) ./ sum(w); cw[end] = 1.0
    nops = length(ops)
    last_prop = zeros(Int, nops); last_acc = zeros(Int, nops)
    rh_tr = Float64[]; r_tr = Float64[]; k_tr = Float64[]; a_tr = Float64[]; n_tr = Float64[]; ll_tr = Float64[]
    burnin_dl = start_time_ns + UInt64(round(burnin_frac * budget_s * 1e9))
    end_dl    = start_time_ns + UInt64(round(budget_s * 1e9))
    step_i = 0; in_burnin = true
    while true
        if (step_i & 15) == 0
            now = time_ns()
            now >= end_dl && break
            in_burnin && now >= burnin_dl && (in_burnin = false)
        end
        step_i += 1
        if in_burnin && (step_i % 100 == 0)
            for (k, op) in enumerate(ops)
                dp = op.stats.proposed - last_prop[k]; da = op.stats.accepted - last_acc[k]
                if dp >= 10
                    PhyloInference.tune_operator!(op, da / dp)
                    last_prop[k] = op.stats.proposed; last_acc[k] = op.stats.accepted
                end
            end
        end
        idx = min(searchsortedfirst(cw, rand(rng)), nops)
        step_operator!(ops[idx], d, rng)
        if !in_burnin && (step_i % sample_every == 0)
            push!(rh_tr, root_height(d[:tree]::TimeTree))
            push!(r_tr, Float64(d[:rate]))
            push!(k_tr, Float64(d[:kappa]))
            push!(a_tr, Float64(d[:alpha]))
            push!(n_tr, Float64(d[:Ne]))
            push!(ll_tr, loglikelihood(d))
        end
    end
    wall_s = (time_ns() - start_time_ns) / 1e9
    return (rh = rh_tr, rate = r_tr, kappa = k_tr, alpha = a_tr, Ne = n_tr, ll = ll_tr, n_steps = step_i, wall_s = wall_s)
end

# ------------------------------------------------------------------------------
# Reference Posterior Builder (Cross-Checked PhyloInf + BEAST X)
# ------------------------------------------------------------------------------

function build_or_load_reference(ds::ViralDataset)
    ref_path = joinpath(RUN_DIR, "ref_$(ds.name).jls")
    if isfile(ref_path)
        return deserialize(ref_path)
    end
    println("\n>>> Building cross-checked reference posterior for $(ds.name) (PhyloInf 300k + BEAST X 300k)...")
    # 1. PhyloInference ExactRepeat 8t + F1a Full-Tree Fitch (300,000 states)
    ut0 = adaptive_placement_tree(ds.aln; rng = MersenneTwister(2026))
    tr0 = date_unrooted_tree(ut0, ds.dates)
    d = build_phyloinf_dag(ds, tr0, ExactRepeatBackend(threaded = true), MersenneTwister(999))
    ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian, lorentz_spr = true, lorentz_full_fitch = true)
    # Run 250k steps cleanly
    t0 = time_ns()
    evaluate!(d; force_full = true)
    w = [operator_weight(op) for op in ops]; cw = cumsum(w) ./ sum(w); cw[end] = 1.0
    nops = length(ops); lp = zeros(Int, nops); la = zeros(Int, nops)
    rng = MersenneTwister(999)
    n_tot = 300_000; n_burn = 90_000; thin = 150
    rh = Float64[]; rt = Float64[]; kp = Float64[]; al = Float64[]; ne = Float64[]; ll = Float64[]
    for st in 1:n_tot
        if st <= n_burn && (st % 100 == 0)
            for (k, op) in enumerate(ops)
                dp = op.stats.proposed - lp[k]; da = op.stats.accepted - la[k]
                if dp >= 10
                    PhyloInference.tune_operator!(op, da / dp)
                    lp[k] = op.stats.proposed; la[k] = op.stats.accepted
                end
            end
        end
        step_operator!(ops[min(searchsortedfirst(cw, rand(rng)), nops)], d, rng)
        if st > n_burn && ((st - n_burn) % thin == 0)
            push!(rh, ds.max_date - root_height(d[:tree]::TimeTree))
            push!(rt, Float64(d[:rate])); push!(kp, Float64(d[:kappa])); push!(al, Float64(d[:alpha])); push!(ne, Float64(d[:Ne]))
            push!(ll, loglikelihood(d))
        end
    end
    w_pi = (time_ns() - t0) / 1e9
    vecs_pi = [rh, rt, kp, al, ne]
    @printf("  Ref PhyloInf (300k in %.1fs): tMRCA=%.2f±%.2f | rate=%.3e | kappa=%.2f | alpha=%.3f | Ne=%.2f | logL=%.1f | MinESS=%.0f\n",
            w_pi, mean(rh), std(rh), mean(rt), mean(kp), mean(al), mean(ne), mean(ll), minimum(safe_ess.(vecs_pi)))

    # 2. BEAST X 10.6.0 BEAGLE 8t cross-check (300,000 states)
    xml_r = joinpath(RUN_DIR, "ref_bx_$(ds.name).xml")
    log_r = joinpath(RUN_DIR, "ref_bx_$(ds.name).log")
    write_beastx_xml(xml_r, log_r, ds, 300_000, 150)
    w_bx = run_timed_cmd(`$JAVA_BIN -Djava.library.path=$BEAGLE_LIB -jar $BX_JAR -beagle_SSE -threads 8 -beagle_instances 8 -overwrite -seed 999 $xml_r`)
    c = read_tsv_log(log_r; burnin_frac = 0.30)
    rh_bx = ds.max_date .- c["treeModel.rootHeight"]
    rt_bx = c["clock.rate"]; kp_bx = c["kappa"]; al_bx = c["alpha"]; ne_bx = c["constant.popSize"]; ll_bx = c["likelihood"]
    @printf("  Ref BEAST X  (300k in %.1fs): tMRCA=%.2f±%.2f | rate=%.3e | kappa=%.2f | alpha=%.3f | Ne=%.2f | logL=%.1f | MinESS=%.0f\n",
            w_bx, mean(rh_bx), std(rh_bx), mean(rt_bx), mean(kp_bx), mean(al_bx), mean(ne_bx), mean(ll_bx),
            minimum(safe_ess.([rh_bx, rt_bx, kp_bx, al_bx, ne_bx])))

    # Use PhyloInference exact Yang-mean Gamma4 reference (identical target to BEAST 2 & RevBayes!)
    ref = (
        means = mean.(vecs_pi),
        sds = std.(vecs_pi),
        mean_ll = mean(ll),
        bx_means = [mean(rh_bx), mean(rt_bx), mean(kp_bx), mean(al_bx), mean(ne_bx)],
        bx_sds   = [std(rh_bx),  std(rt_bx),  std(kp_bx),  std(al_bx),  std(ne_bx)],
        bx_ll    = mean(ll_bx),
    )
    serialize(ref_path, ref)
    return ref
end

# ------------------------------------------------------------------------------
# Main Benchmark Runner per Dataset
# ------------------------------------------------------------------------------

function benchmark_dataset(ds::ViralDataset)
    println("\n" * "="^132)
    println("DATASET: $(ds.name) (n=$(ntaxa(ds.aln)) taxa × $(nsites(ds.aln)) bp, $(npatterns(ds.aln)) patterns, dates $(round(minimum(ds.dates); digits=2))–$(round(ds.max_date; digits=2)))")
    println("Model: HKY85(emp_pi) + Gamma4 + StrictClock + ConstantCoalescent | Equal ~$(ds.budget_s) s Wall-Clock Budget × $(length(SEEDS)) Seeds")
    println("="^132)

    ref = build_or_load_reference(ds)

    # Precompute fast tree initializer (time charged inside each PhyloInf seed budget!)
    ut_warm = adaptive_placement_tree(ds.aln; rng = MersenneTwister(1))
    tr_warm = date_unrooted_tree(ut_warm, ds.dates)
    # Warmup JIT on all 3 PhyloInference backends
    for be in (NativeBackend(threaded = true), ExactRepeatBackend(threaded = true), BeagleBackend(threads = 8))
        d = build_phyloinf_dag(ds, tr_warm, be, MersenneTwister(1))
        ops = default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian, lorentz_spr = true, lorentz_full_fitch = true)
        run_timed_pi(d, ops; budget_s = 0.5, sample_every = 50, rng = MersenneTwister(1), start_time_ns = time_ns())
    end

    @printf("\n%-38s | %6s | %9s | %7s | %12s | %10s | %9s | %10s | %s\n",
            "Engine ($(ds.name), ~$(Int(ds.budget_s))s × 3)", "Wall", "Steps/s", "z-RMSE", "Min/Med ESS/s", "tMRCA (yr)", "ClockRate", "Mean logL", "Notes")
    println("-"^132)

    function print_row(lbl, reps, ref_m, ref_s; note = "-")
        w_m = mean(r.wall for r in reps)
        st_m = mean(r.steps_s for r in reps)
        k = length(ref_m)
        z_rmse = mean(sqrt(mean(((r.means[i] - ref_m[i]) / ref_s[i])^2 for r in reps)) for i in 1:k)
        min_e = mean(r.min_ess_s for r in reps)
        med_e = mean(r.med_ess_s for r in reps)
        tmrca = mean(r.means[1] for r in reps)
        clk   = mean(r.means[2] for r in reps)
        mll   = mean(r.mean_ll for r in reps)
        @printf("%-38s | %5.1fs | %9.0f | %7.3f | %5.2f / %5.2f | %10.2f | %9.2e | %10.1f | %s\n",
                lbl, w_m, st_m, z_rmse, min_e, med_e, tmrca, clk, mll, note)
    end

    # 1. PhyloInference.jl configurations
    pi_configs = [
        ("PhyloInf ExactRepeat 8t + F1a SPR",   ExactRepeatBackend(threaded = true),  :f1a),
        ("PhyloInf ExactRepeat 8t + E3b SPR",   ExactRepeatBackend(threaded = true),  :e3b),
        ("PhyloInf ExactRepeat 8t (M1 only)",   ExactRepeatBackend(threaded = true),  :m1),
        ("PhyloInf Native 8t + F1a SPR",        NativeBackend(threaded = true),       :f1a),
        ("PhyloInf BEAGLE 8t + F1a SPR",        BeagleBackend(threads = 8),           :f1a),
    ]
    for (lbl, be, mode) in pi_configs
        reps = Any[]; spr_accs = Float64[]
        for sd in SEEDS
            rng = MersenneTwister(sd)
            t0 = time_ns()
            ut = adaptive_placement_tree(ds.aln; rng = rng)
            tr_i = date_unrooted_tree(ut, ds.dates)
            d = build_phyloinf_dag(ds, tr_i, be, rng)
            ops = if mode == :f1a
                default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian, lorentz_spr = true, lorentz_full_fitch = true)
            elseif mode == :e3b
                default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian, lorentz_spr = true, lorentz_full_fitch = false)
            else
                default_operators(d; continuous_sampler = :MH, proposal_kernel = :bactrian, lorentz_spr = false)
            end
            res = run_timed_pi(d, ops; budget_s = ds.budget_s, burnin_frac = 0.25, sample_every = 100, rng = rng, start_time_ns = t0)
            tmrca_v = ds.max_date .- res.rh
            vecs = [tmrca_v, res.rate, res.kappa, res.alpha, res.Ne]
            es = safe_ess.(vecs)
            push!(reps, (wall = res.wall_s, steps_s = res.n_steps / res.wall_s, means = mean.(vecs),
                         min_ess_s = minimum(es) / res.wall_s, med_ess_s = median(es) / res.wall_s, mean_ll = mean(res.ll)))
            for op in ops
                if op isa LorentzSPROperator
                    push!(spr_accs, 100.0 * acceptance_rate(op.stats))
                end
            end
        end
        note = isempty(spr_accs) ? "-" : @sprintf("SPR=%.1f%%", mean(spr_accs))
        print_row(lbl, reps, ref.means, ref.sds; note = note)
    end

    # 2. BEAST X 10.6.0 (BEAGLE 4.2.0 SSE 1t, SSE 8t, and optional GPU)
    bx_modes = Tuple{String, Vector{String}}[
        ("BEAST X 10.6.0 (BEAGLE SSE 1t)", ["-beagle_SSE"]),
        ("BEAST X 10.6.0 (BEAGLE SSE 8t)", ["-beagle_SSE", "-threads", "8", "-beagle_instances", "8"]),
    ]
    if ds.use_gpu_bx
        push!(bx_modes, ("BEAST X 10.6.0 (BEAGLE OpenCL GPU)", ["-beagle_GPU", "-beagle_double"]))
    end
    for (lbl, flags) in bx_modes
        # Calibrate chain length on a quick 10,000-state probe
        xml_p = joinpath(RUN_DIR, "probe_bx_$(ds.name).xml"); log_p = joinpath(RUN_DIR, "probe_bx_$(ds.name).log")
        write_beastx_xml(xml_p, log_p, ds, 10_000, 500)
        w_p = run_timed_cmd(`$JAVA_BIN -Djava.library.path=$BEAGLE_LIB -jar $BX_JAR $flags -overwrite -seed 1 $xml_p`)
        n_chain = clamp(round(Int, 10_000 * (ds.budget_s / max(w_p, 0.2)) / 1000) * 1000, 10_000, 500_000)
        log_ev = max(20, div(n_chain, 800))
        reps = Any[]
        for sd in SEEDS
            xml_r = joinpath(RUN_DIR, "bx_$(ds.name)_$(sd).xml"); log_r = joinpath(RUN_DIR, "bx_$(ds.name)_$(sd).log")
            write_beastx_xml(xml_r, log_r, ds, n_chain, log_ev)
            w = run_timed_cmd(`$JAVA_BIN -Djava.library.path=$BEAGLE_LIB -jar $BX_JAR $flags -overwrite -seed $sd $xml_r`)
            c = read_tsv_log(log_r; burnin_frac = 0.25)
            vecs = [ds.max_date .- c["treeModel.rootHeight"], c["clock.rate"], c["kappa"], c["alpha"], c["constant.popSize"]]
            es = safe_ess.(vecs)
            push!(reps, (wall = w, steps_s = n_chain / w, means = mean.(vecs),
                         min_ess_s = minimum(es) / w, med_ess_s = median(es) / w, mean_ll = mean(c["likelihood"])))
        end
        # Evaluate BEAST X against its own Yang-median reference (fair! doesn't penalize Gamma median-vs-mean!)
        print_row(lbl, reps, ref.bx_means, ref.bx_sds; note = "vs BX ref")
    end

    # 3. BEAST 2.6.7 (BEAGLE 4.2.0 SSE 1t & 8t)
    for (lbl, flags) in [
        ("BEAST 2.6.7 (BEAGLE SSE 1t)", ["-beagle_SSE"]),
        ("BEAST 2.6.7 (BEAGLE SSE 8t)", ["-beagle_SSE", "-threads", "8", "-instances", "8"]),
    ]
        xml_p = joinpath(RUN_DIR, "probe_b2_$(ds.name).xml"); log_p = joinpath(RUN_DIR, "probe_b2_$(ds.name).log")
        write_beast2_xml(xml_p, log_p, ds, 8_000, 400)
        w_p = run_timed_cmd(`$JAVA_BIN -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain $flags -overwrite -seed 1 $xml_p`)
        n_chain = clamp(round(Int, 8_000 * (ds.budget_s / max(w_p, 0.2)) / 1000) * 1000, 8_000, 400_000)
        log_ev = max(20, div(n_chain, 800))
        reps = Any[]
        for sd in SEEDS
            xml_r = joinpath(RUN_DIR, "b2_$(ds.name)_$(sd).xml"); log_r = joinpath(RUN_DIR, "b2_$(ds.name)_$(sd).log")
            write_beast2_xml(xml_r, log_r, ds, n_chain, log_ev)
            w = run_timed_cmd(`$JAVA_BIN -Djava.library.path=$BEAGLE_LIB -cp $B2_JAR beast.app.beastapp.BeastMain $flags -overwrite -seed $sd $xml_r`)
            c = read_tsv_log(log_r; burnin_frac = 0.25)
            vecs = [ds.max_date .- c["TreeHeight"], c["clockRate"], c["kappa"], c["alpha"], c["popSize"]]
            es = safe_ess.(vecs)
            push!(reps, (wall = w, steps_s = n_chain / w, means = mean.(vecs),
                         min_ess_s = minimum(es) / w, med_ess_s = median(es) / w, mean_ll = mean(c["likelihood"])))
        end
        print_row(lbl, reps, ref.means, ref.sds; note = "Yang-mean")
    end

    # 4. RevBayes 1.4.2 (Native C++ 1t, calibrated to ~budget_s wall clock)
    rev_p = joinpath(RUN_DIR, "probe_rb_$(ds.name).rev"); log_p = joinpath(RUN_DIR, "probe_rb_$(ds.name).log")
    write_revbayes_files(ds, 1, 20, 40, log_p, rev_p)
    w_p = run_timed_cmd(`$RB_BIN $rev_p`)
    n_gen = clamp(round(Int, 60 * (ds.budget_s / max(w_p, 0.5))), 60, 4000)
    b_gen = max(20, div(n_gen, 4))
    r_gen = n_gen - b_gen
    # Note: each RevBayes generation executes sum(move weights) single proposals!
    nt = ntaxa(ds.aln)
    rb_moves_per_gen = 2 + 2 + 3 + 3 + max(15, 0.25 * nt) + 15 + max(25, 0.40 * nt) + 3 + 6
    reps_rb = Any[]
    for sd in SEEDS
        rev_r = joinpath(RUN_DIR, "rb_$(ds.name)_$(sd).rev"); log_r = joinpath(RUN_DIR, "rb_$(ds.name)_$(sd).log")
        write_revbayes_files(ds, sd, b_gen, r_gen, log_r, rev_r)
        w = run_timed_cmd(`$RB_BIN $rev_r`)
        c = read_tsv_log(log_r; burnin_frac = 0.0) # burnin already ran before run()
        vecs = [ds.max_date .- c["root_age"], c["clock_rate"], c["kappa"], c["alpha"], c["Ne"]]
        es = safe_ess.(vecs)
        push!(reps_rb, (wall = w, steps_s = (n_gen * rb_moves_per_gen) / w, means = mean.(vecs),
                        min_ess_s = minimum(es) / w, med_ess_s = median(es) / w, mean_ll = mean(c["Likelihood"])))
    end
    print_row("RevBayes 1.4.2 (Native C++ 1t)", reps_rb, ref.means, ref.sds; note = @sprintf("%d gen (~%.0f mv/g)", n_gen, rb_moves_per_gen))
end

function main()
    only = Set(ARGS)
    println("="^132)
    println("REAL VIRAL PHYLODYNAMICS BENCHMARK: PhyloInference.jl vs BEAST X 10.6.0 vs BEAST 2.6.7 vs RevBayes 1.4.2")
    println("Apple M5 Max | Julia $(VERSION) -t $(Threads.nthreads()) | BEAGLE $(beagle_version())")
    println("="^132)
    (isempty(only) || "lasv" in only) && benchmark_dataset(load_lasv())
    (isempty(only) || "mers" in only) && benchmark_dataset(load_mers())
end

main()
