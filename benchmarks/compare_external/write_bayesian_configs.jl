#!/usr/bin/env julia
# ==============================================================================
# benchmarks/compare_external/write_bayesian_configs.jl
# Writes exact matched-prior input scripts for:
#   - MrBayes 3.2.10  (unrooted DNA GTR+G4)
#   - RevBayes 1.4.2  (unrooted DNA GTR+G4 AND heterochronous dated HKY+Clock+Coalescent)
#   - BEAST 2.7.7     (heterochronous dated HKY+StrictClock+ConstantCoalescent)
#   - BEAST X 10.6.0  (heterochronous dated HKY+StrictClock+ConstantCoalescent)
# ==============================================================================

using PhyloInference
using Printf

const BASE = @__DIR__
const DATA = joinpath(BASE, "data")

function main()
    aln_dna   = read_fasta(joinpath(DATA, "dna_gtr_g4.fasta"), DNAAlphabet())
    aln_dated = read_fasta(joinpath(DATA, "dated_het.fasta"), DNAAlphabet())
    emp_dated = empirical_frequencies(aln_dated; pseudocount=0.0)
    pi_str = join([@sprintf("%.8f", x) for x in emp_dated], " ")
    pi_comma = join([@sprintf("%.8f", x) for x in emp_dated], ", ")

    # 1. MrBayes 3.2.10 NEXUS batch file (unrooted GTR+G4)
    mb_dir = joinpath(BASE, "out_mrbayes")
    mkpath(mb_dir)
    dna_nex_txt = read(joinpath(DATA, "dna_gtr_g4.nex"), String)
    mb_block = """
begin mrbayes;
    set autoclose=yes nowarn=yes seed=42 swapseed=42;
    lset nst=6 rates=gamma ngammacat=4;
    prset revmatpr=dirichlet(1,1,1,1,1,1) statefreqpr=dirichlet(1,1,1,1) shapepr=exponential(1.0) brlenspr=unconstrained:exponential(10.0);
    mcmc ngen=60000 nruns=2 nchains=4 samplefreq=50 printfreq=20000 diagnfreq=20000 relburnin=yes burninfrac=0.25 filename=$(joinpath(mb_dir, "gtr_g4"));
    sump;
    sumt;
    quit;
end;
"""
    write(joinpath(mb_dir, "run_mb.nex"), dna_nex_txt * "\n" * mb_block)

    # 2. RevBayes 1.4.2 script A: Unrooted DNA GTR+G4 (exact same priors as MrBayes!)
    rb_dir = joinpath(BASE, "out_revbayes")
    mkpath(rb_dir)
    rb_unrooted = """
seed(42)
data <- readDiscreteCharacterData("$(joinpath(DATA, "dna_gtr_g4.nex"))")
taxa <- data.taxa()
num_taxa <- data.ntaxa()
num_branches <- 2 * num_taxa - 3

pi ~ dnDirichlet(v(1,1,1,1))
er ~ dnDirichlet(v(1,1,1,1,1,1))
Q := fnGTR(er, pi)
alpha ~ dnExponential(1.0)
sr := fnDiscretizeGamma(alpha, alpha, 4)

topology ~ dnUniformTopology(taxa)
for (i in 1:num_branches) {
    br_lens[i] ~ dnExponential(10.0)
}
TL := sum(br_lens)
psi := treeAssembly(topology, br_lens)

seq ~ dnPhyloCTMC(tree=psi, Q=Q, siteRates=sr, type="DNA")
seq.clamp(data)

mymodel = model(Q)
moves = VectorMoves()
moves.append( mvBetaSimplex(pi, weight=3.0) )
moves.append( mvDirichletSimplex(pi, weight=2.0) )
moves.append( mvBetaSimplex(er, weight=4.0) )
moves.append( mvDirichletSimplex(er, weight=2.0) )
moves.append( mvScale(alpha, weight=3.0) )
moves.append( mvNNI(topology, weight=10.0) )
moves.append( mvSPR(topology, weight=5.0) )
for (i in 1:num_branches) {
    moves.append( mvScale(br_lens[i], weight=2.0) )
}

monitors = VectorMonitors()
monitors.append( mnModel(filename="$(joinpath(rb_dir, "gtr_g4.log"))", printgen=10) )
monitors.append( mnFile(filename="$(joinpath(rb_dir, "gtr_g4.trees"))", printgen=10, psi) )

mymcmc = mcmc(mymodel, monitors, moves)
mymcmc.burnin(generations=2000, tuningInterval=200)
mymcmc.run(generations=10000)
q()
"""
    write(joinpath(rb_dir, "run_gtr_g4.Rev"), rb_unrooted)

    # 3. RevBayes 1.4.2 script B: Heterochronous Dated HKY85 + StrictClock + ConstantCoalescent
    # Tip ages backward from 2022.0: s1=4, s2=3, s3=2, s4=1, s5=0, s6=0
    taxa_tsv = joinpath(rb_dir, "dated_taxa.tsv")
    write(taxa_tsv, "taxon\tage\ns1\t4.0\ns2\t3.0\ns3\t2.0\ns4\t1.0\ns5\t0.0\ns6\t0.0\n")
    rb_dated = """
seed(42)
taxa <- readTaxonData("$(taxa_tsv)")
data <- readDiscreteCharacterData("$(joinpath(DATA, "dated_het.nex"))")

pi <- simplex($(pi_comma))
kappa ~ dnLognormal(1.0, 0.75)
Q := fnHKY(kappa, pi)

clock_rate ~ dnLognormal(ln(0.02), 0.75)
Ne ~ dnLognormal(ln(4.0), 0.75)

psi ~ dnCoalescent(theta=Ne, taxa=taxa)
root_age := psi.rootAge()
TL := psi.treeLength()

seq ~ dnPhyloCTMC(tree=psi, Q=Q, branchRates=clock_rate, type="DNA")
seq.clamp(data)

mymodel = model(psi)
moves = VectorMoves()
moves.append( mvScale(kappa, weight=3.0) )
moves.append( mvScale(clock_rate, weight=4.0) )
moves.append( mvScale(Ne, weight=4.0) )
moves.append( mvNarrow(psi, weight=8.0) )
moves.append( mvNNI(psi, weight=5.0) )
moves.append( mvFNPR(psi, weight=5.0) )
moves.append( mvSubtreeScale(psi, weight=5.0) )
moves.append( mvNodeTimeSlideUniform(psi, weight=10.0) )
moves.append( mvTreeScale(psi, weight=4.0) )
moves.append( mvUpDownScale(weight=6.0) )
moves[moves.size()].addVariable(psi, up=true)
moves[moves.size()].addVariable(clock_rate, up=false)

monitors = VectorMonitors()
monitors.append( mnModel(filename="$(joinpath(rb_dir, "dated_het.log"))", printgen=10) )
monitors.append( mnFile(filename="$(joinpath(rb_dir, "dated_het.trees"))", printgen=10, psi) )

mymcmc = mcmc(mymodel, monitors, moves)
mymcmc.burnin(generations=3000, tuningInterval=200)
mymcmc.run(generations=15000)
q()
"""
    write(joinpath(rb_dir, "run_dated_het.Rev"), rb_dated)

    # 4. BEAST 2.7.7 XML (Heterochronous Dated HKY85 + StrictClock + ConstantCoalescent)
    b2_dir = joinpath(BASE, "out_beast2")
    mkpath(b2_dir)
    seq_xml_b2 = join(["        <sequence id=\"seq_$(t)\" spec=\"Sequence\" taxon=\"$(t)\" totalcount=\"4\" value=\"$(s)\"/>" for (t, s) in zip(aln_dated.taxa, aln_dated.sequences)], "\n")
    b2_xml = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<beast beautitemplate='Standard' namespace="beast.base.core:beast.base.evolution.alignment:beast.base.evolution.tree.coalescent:beast.base.evolution.tree:beast.base.evolution.sitemodel:beast.base.evolution.substitutionmodel:beast.base.evolution.likelihood:beast.base.evolution.branchratemodel:beast.base.inference:beast.base.inference.distribution:beast.base.inference.operator:beast.base.inference.parameter:beast.base.evolution.operator" version="2.7">
    <data id="dated_het" spec="Alignment" name="alignment">
$(seq_xml_b2)
    </data>

    <run id="mcmc" spec="MCMC" chainLength="500000">
        <state id="state" spec="State" storeEvery="5000">
            <tree id="Tree" spec="beast.base.evolution.tree.Tree" name="stateNode">
                <trait id="dateTrait" spec="beast.base.evolution.tree.TraitSet" traitname="date" value="s1=2018.0,s2=2019.0,s3=2020.0,s4=2021.0,s5=2022.0,s6=2022.0">
                    <taxa id="TaxonSet" spec="TaxonSet">
                        <alignment idref="dated_het"/>
                    </taxa>
                </trait>
                <taxonset idref="TaxonSet"/>
            </tree>
            <parameter id="kappa" spec="parameter.RealParameter" lower="0.0" name="stateNode">2.0</parameter>
            <parameter id="clockRate" spec="parameter.RealParameter" lower="0.0" name="stateNode">0.02</parameter>
            <parameter id="popSize" spec="parameter.RealParameter" lower="0.0" name="stateNode">4.0</parameter>
        </state>

        <init id="RandomTree" spec="RandomTree" estimate="false" initial="@Tree" taxa="@dated_het">
            <populationModel id="ConstantPopulationInit" spec="ConstantPopulation">
                <parameter id="randomPopSize" spec="parameter.RealParameter" name="popSize">4.0</parameter>
            </populationModel>
        </init>

        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="CoalescentConstant" spec="Coalescent">
                    <populationModel id="ConstantPopulation" spec="ConstantPopulation" popSize="@popSize"/>
                    <treeIntervals id="TreeIntervals" spec="TreeIntervals" tree="@Tree"/>
                </distribution>
                <prior id="KappaPrior" name="distribution" x="@kappa">
                    <LogNormal id="LN_kappa" M="1.0" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="ClockPrior" name="distribution" x="@clockRate">
                    <LogNormal id="LN_clock" M="-3.912023005428146" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
                <prior id="PopPrior" name="distribution" x="@popSize">
                    <LogNormal id="LN_pop" M="1.3862943611198906" S="0.75" meanInRealSpace="false" name="distr"/>
                </prior>
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLikelihood" spec="TreeLikelihood" data="@dated_het" tree="@Tree">
                    <siteModel id="SiteModel" spec="SiteModel">
                        <substModel id="hky" spec="HKY" kappa="@kappa">
                            <frequencies id="fixedFreqs" spec="Frequencies" frequencies="$(pi_str)" estimate="false"/>
                        </substModel>
                    </siteModel>
                    <branchRateModel id="StrictClock" spec="StrictClockModel" clock.rate="@clockRate"/>
                </distribution>
            </distribution>
        </distribution>

        <operator id="KappaScaler" spec="ScaleOperator" parameter="@kappa" scaleFactor="0.5" weight="3.0"/>
        <operator id="ClockScaler" spec="ScaleOperator" parameter="@clockRate" scaleFactor="0.75" weight="4.0"/>
        <operator id="PopSizeScaler" spec="ScaleOperator" parameter="@popSize" scaleFactor="0.75" weight="4.0"/>
        <operator id="TreeScaler" spec="ScaleOperator" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="TreeRootScaler" spec="ScaleOperator" rootOnly="true" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="UniformOp" spec="Uniform" tree="@Tree" weight="15.0"/>
        <operator id="SubtreeSlide" spec="SubtreeSlide" tree="@Tree" weight="15.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="15.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>
        <operator id="UpDown" spec="UpDownOperator" scaleFactor="0.75" weight="5.0">
            <up idref="clockRate"/>
            <down idref="Tree"/>
        </operator>

        <logger id="tracelog" spec="Logger" fileName="$(joinpath(b2_dir, "dated_het.log"))" logEvery="200">
            <log idref="posterior"/>
            <log idref="likelihood"/>
            <log idref="prior"/>
            <log id="TreeHeight" spec="beast.base.evolution.tree.TreeHeightLogger" tree="@Tree"/>
            <log idref="kappa"/>
            <log idref="clockRate"/>
            <log idref="popSize"/>
        </logger>
        <logger id="treelog" spec="Logger" fileName="$(joinpath(b2_dir, "dated_het.trees"))" logEvery="500" mode="tree">
            <log id="TreeWithMetaDataLogger" spec="beast.base.evolution.tree.TreeWithMetaDataLogger" tree="@Tree"/>
        </logger>
    </run>
</beast>
"""
    write(joinpath(b2_dir, "dated_het.xml"), b2_xml)

    # 5. BEAST X 10.6.0 XML (same Heterochronous Dated HKY85 + StrictClock + ConstantCoalescent)
    bx_dir = joinpath(BASE, "out_beastx")
    mkpath(bx_dir)
    dates_map = Dict("s1"=>2018.0, "s2"=>2019.0, "s3"=>2020.0, "s4"=>2021.0, "s5"=>2022.0, "s6"=>2022.0)
    taxa_xml_bx = join(["        <taxon id=\"$(t)\"><date value=\"$(dates_map[t])\" direction=\"forwards\" units=\"years\"/></taxon>" for t in aln_dated.taxa], "\n")
    seq_xml_bx = join(["        <sequence><taxon idref=\"$(t)\"/>$(s)</sequence>" for (t, s) in zip(aln_dated.taxa, aln_dated.sequences)], "\n")
    bx_xml = """<?xml version="1.0" standalone="yes"?>
<beast version="1.10.4">
    <taxa id="taxa">
$(taxa_xml_bx)
    </taxa>
    <alignment id="alignment" dataType="nucleotide">
$(seq_xml_bx)
    </alignment>
    <patterns id="patterns" from="1" strip="false">
        <alignment idref="alignment"/>
    </patterns>

    <constantSize id="constant" units="years">
        <populationSize><parameter id="constant.popSize" value="4.0" lower="0.0"/></populationSize>
    </constantSize>

    <coalescentSimulator id="startingTree">
        <taxa idref="taxa"/>
        <constantSize idref="constant"/>
    </coalescentSimulator>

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

    <HKYModel id="hky">
        <frequencies><frequencyModel dataType="nucleotide"><frequencies><parameter id="frequencies" value="$(pi_str)"/></frequencies></frequencyModel></frequencies>
        <kappa><parameter id="kappa" value="2.0" lower="0.0"/></kappa>
    </HKYModel>

    <siteModel id="siteModel">
        <substitutionModel><HKYModel idref="hky"/></substitutionModel>
    </siteModel>

    <treeLikelihood id="treeLikelihood" useAmbiguities="false">
        <patterns idref="patterns"/>
        <treeModel idref="treeModel"/>
        <siteModel idref="siteModel"/>
        <strictClockBranchRates idref="branchRates"/>
    </treeLikelihood>

    <operators id="operators" optimizationSchedule="default">
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="kappa"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="4"><parameter idref="clock.rate"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="4"><parameter idref="constant.popSize"/></scaleOperator>
        <scaleOperator scaleFactor="0.75" weight="3"><parameter idref="treeModel.rootHeight"/></scaleOperator>
        <uniformOperator weight="15"><parameter idref="treeModel.internalNodeHeights"/></uniformOperator>
        <subtreeSlide size="1.0" gaussian="true" weight="15"><treeModel idref="treeModel"/></subtreeSlide>
        <narrowExchange weight="15"><treeModel idref="treeModel"/></narrowExchange>
        <wideExchange weight="3"><treeModel idref="treeModel"/></wideExchange>
        <wilsonBalding weight="3"><treeModel idref="treeModel"/></wilsonBalding>
        <upDownOperator scaleFactor="0.75" weight="5">
            <up><parameter idref="clock.rate"/></up>
            <down><parameter idref="treeModel.allInternalNodeHeights"/></down>
        </upDownOperator>
    </operators>

    <mcmc id="mcmc" chainLength="500000" autoOptimize="true">
        <joint id="joint">
            <prior id="prior">
                <logNormalPrior mean="1.0" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="kappa"/></logNormalPrior>
                <logNormalPrior mean="-3.912023005428146" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="clock.rate"/></logNormalPrior>
                <logNormalPrior mean="1.3862943611198906" stdev="0.75" offset="0.0" meanInRealSpace="false"><parameter idref="constant.popSize"/></logNormalPrior>
                <coalescentLikelihood idref="coalescent"/>
            </prior>
            <likelihood id="likelihood">
                <treeLikelihood idref="treeLikelihood"/>
            </likelihood>
        </joint>
        <operators idref="operators"/>
        <log id="fileLog" logEvery="200" fileName="$(joinpath(bx_dir, "dated_het.log"))" overwrite="true">
            <joint idref="joint"/>
            <prior idref="prior"/>
            <likelihood idref="likelihood"/>
            <parameter idref="treeModel.rootHeight"/>
            <parameter idref="kappa"/>
            <parameter idref="clock.rate"/>
            <parameter idref="constant.popSize"/>
        </log>
        <logTree id="treeFileLog" logEvery="500" nexusFormat="true" fileName="$(joinpath(bx_dir, "dated_het.trees"))" sortTranslationTable="true">
            <treeModel idref="treeModel"/>
        </logTree>
    </mcmc>
</beast>
"""
    write(joinpath(bx_dir, "dated_het.xml"), bx_xml)
    println("Wrote all MrBayes, RevBayes, BEAST 2, and BEAST X configuration files!")
end

main()
