#!/usr/bin/env julia
# ==============================================================================
# benchmarks/revbayes_mirror/bench_revbayes_head2head.jl
#
# Apples-to-apples head-to-head benchmark comparing locally compiled
# RevBayes 1.5.0-preview (development branch, -O3) vs PhyloInference.jl across:
#   1. Official RevBayes `benchmarks/bench-unrooted.Rev` (23t primates JC69, 100k steps)
#   2. Unrooted DNA GTR+G4+I (23t primates, 10k steps)
#   3. Dated StrictClock + Birth-Death + JC69 (23t primates, 10k steps)
#   4. Unrooted Amino Acid LG+G4 (23t x 400 AA, 2k steps, FP64 & FP32)
#   5. Continuous Trait O(N) Ornstein-Uhlenbeck Pruning (23t, 20k steps)
# ==============================================================================

using PhyloInference
using Distributions
using Random
using Statistics
using Printf

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const RB_BIN = joinpath(ROOT, "lab", "code", "revbayes", "build", "rb")
const RB_BENCH = joinpath(ROOT, "lab", "code", "revbayes", "benchmarks", "bench-unrooted.Rev")
const RB_DATA = joinpath(ROOT, "lab", "code", "revbayes", "tests", "data")
const TMP = mktempdir()

function time_cmd(cmd::Cmd; reps::Int = 3)
    ts = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        run(pipeline(cmd; stdout = devnull, stderr = devnull))
        push!(ts, (time_ns() - t0) / 1e9)
    end
    return median(ts)
end

function time_julia(f::Function; reps::Int = 3)
    f() # warmup JIT
    ts = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        f()
        push!(ts, (time_ns() - t0) / 1e9)
    end
    return median(ts)
end

function run_benchmarks()
    isfile(RB_BIN) || error("Compiled RevBayes binary not found at $RB_BIN")
    rb_ver = strip(read(`$RB_BIN --version`, String))

    println("=" ^ 82)
    println("Head-to-Head Benchmark: PhyloInference.jl (threads=$(Threads.nthreads())) vs RevBayes $rb_ver")
    println("=" ^ 82)

    prim_nex = joinpath(RB_DATA, "primates_and_galeopterus_cytb.nex")
    prim_tree_path = joinpath(RB_DATA, "primates.tree")
    prim_cytb = joinpath(RB_DATA, "primates_cytb.nex")

    # --------------------------------------------------------------------------
    # 1. Official RevBayes benchmarks/bench-unrooted.Rev (23t x 1141 bp JC69, 100k steps)
    # --------------------------------------------------------------------------
    t_rb_1 = time_cmd(Cmd(`$RB_BIN $RB_BENCH $prim_nex DNA 100000`; dir = TMP); reps = 3)

    # Also test RevBayes with useScaling=true (per RevBayes benchmarks/Results.md)
    rb1_scaled = joinpath(TMP, "bench1_scaled.Rev")
    write(rb1_scaled, """
    setOption("useScaling", "true")
    seed(12345)
    data <- readDiscreteCharacterData("$prim_nex")
    taxa <- data.taxa()
    n_branches <- 2 * data.ntaxa() - 3
    Q <- fnJC(4)
    topology ~ dnUniformTopology(taxa)
    moves = VectorMoves()
    moves.append( mvNNI(topology, weight=1.0) )
    moves.append( mvSPR(topology, weight=3.0) )
    for (i in 1:n_branches) {
        bl[i] ~ dnExponential(1.0)
        moves.append( mvScale(bl[i], weight=0.1) )
    }
    psi := fnTreeAssembly(topology, bl)
    seq ~ dnPhyloCTMC(tree=psi, Q=Q, type="DNA")
    seq.clamp(data)
    mymodel = model(psi)
    monitors = VectorMonitors()
    mymcmc = mcmc(mymodel, monitors, moves, moveschedule="single")
    mymcmc.run(generations=100000)
    q()
    """)
    t_rb_1s = time_cmd(Cmd(`$RB_BIN $rb1_scaled`; dir = TMP); reps = 3)

    aln_prim = read_nexus_alignment(prim_nex; alphabet = DNAAlphabet())
    tr_prim0 = neighbor_joining(aln_prim)
    function run_jl_1()
        dag = @phylomodel begin
            tree ~ UniformTreePrior(Exponential(1.0)) => copy(tr_prim0)
            seq  ~ PhyloCTMC(tree, JC69(); rate_model = UniformRates(), clock = NoClock())
            clamp!(seq, aln_prim)
        end
        evaluate!(dag)
        ops = AbstractPhyloOperator[
            UnrootedNNIOperator(:tree; weight = 1.0),
            UnrootedLorentzFitchSPROperator(:tree, aln_prim, dag[:tree]; weight = 3.0),
            BranchLengthScaleOperator(:tree; weight = 4.3),
        ]
        sample_mcmc(dag; operators = ops, n_iter = 100_000, burnin = 0, thin = 100, rng = MersenneTwister(12345))
    end
    t_jl_1 = time_julia(run_jl_1; reps = 3)
    @printf("1. bench-unrooted (23t JC69 100k st):\n")
    @printf("   RevBayes (unscaled): %6.3f s (%8.0f st/s)\n", t_rb_1, 100_000 / t_rb_1)
    @printf("   RevBayes (scaled):   %6.3f s (%8.0f st/s)\n", t_rb_1s, 100_000 / t_rb_1s)
    @printf("   PhyloInference.jl:   %6.3f s (%8.0f st/s)  [%.2fx vs unscaled, %.2fx vs scaled]\n",
            t_jl_1, 100_000 / t_jl_1, t_rb_1 / t_jl_1, t_rb_1s / t_jl_1)

    # --------------------------------------------------------------------------
    # 2. Unrooted DNA GTR+G4+I (23t x 1141 bp, 10k single-move steps)
    # --------------------------------------------------------------------------
    rb2 = joinpath(TMP, "bench2_gtrgi.Rev")
    write(rb2, """
    seed(42)
    data <- readDiscreteCharacterData("$prim_nex")
    taxa <- data.taxa()
    n_branches <- 2 * data.ntaxa() - 3
    pi ~ dnDirichlet(v(1,1,1,1))
    er ~ dnDirichlet(v(1,1,1,1,1,1))
    Q := fnGTR(er, pi)
    alpha ~ dnExponential(1.0)
    sr := fnDiscretizeGamma(alpha, alpha, 4)
    pinv ~ dnBeta(1.0, 1.0)
    topology ~ dnUniformTopology(taxa)
    moves = VectorMoves()
    moves.append( mvBetaSimplex(pi, weight=1.0) )
    moves.append( mvBetaSimplex(er, weight=1.0) )
    moves.append( mvScale(alpha, weight=1.0) )
    moves.append( mvSlide(pinv, weight=1.0) )
    moves.append( mvNNI(topology, weight=2.0) )
    moves.append( mvSPR(topology, weight=2.0) )
    for (i in 1:n_branches) {
        bl[i] ~ dnExponential(10.0)
        moves.append( mvScale(bl[i], weight=0.1) )
    }
    psi := fnTreeAssembly(topology, bl)
    seq ~ dnPhyloCTMC(tree=psi, Q=Q, siteRates=sr, pInv=pinv, type="DNA")
    seq.clamp(data)
    mymodel = model(psi)
    monitors = VectorMonitors()
    mymcmc = mcmc(mymodel, monitors, moves, moveschedule="single")
    mymcmc.run(generations=10000)
    q()
    """)
    t_rb_2 = time_cmd(Cmd(`$RB_BIN $rb2`; dir = TMP); reps = 3)

    function run_jl_2()
        dag = @phylomodel begin
            pi_f  ~ Dirichlet(ones(4)) => [0.25, 0.25, 0.25, 0.25]
            er    ~ Dirichlet(ones(6)) => fill(1.0 / 6, 6)
            alpha ~ Exponential(1.0) => 0.8
            pinv  ~ Beta(1.0, 1.0) => 0.2
            tree  ~ UniformTreePrior(Exponential(0.1)) => copy(tr_prim0)
            seq   ~ PhyloCTMC(tree, GTR(er, pi_f); rate_model = GammaInvariant(alpha, pinv, 4), clock = NoClock())
            clamp!(seq, aln_prim)
        end
        evaluate!(dag)
        ops = AbstractPhyloOperator[
            SimplexDirichletOperator(:pi_f; weight = 1.0),
            SimplexDirichletOperator(:er; weight = 1.0),
            BactrianScaleOperator(:alpha; weight = 1.0),
            BactrianSlideOperator(:pinv; width = 0.1, weight = 1.0),
            UnrootedNNIOperator(:tree; weight = 2.0),
            UnrootedLorentzFitchSPROperator(:tree, aln_prim, dag[:tree]; weight = 2.0),
            BranchLengthScaleOperator(:tree; weight = 4.3),
        ]
        sample_mcmc(dag; operators = ops, n_iter = 10_000, burnin = 0, thin = 100, rng = MersenneTwister(42))
    end
    t_jl_2 = time_julia(run_jl_2; reps = 3)
    @printf("2. Unrooted GTR+G4+I (23t 10k st):\n")
    @printf("   RevBayes:          %6.3f s (%8.0f st/s)\n", t_rb_2, 10_000 / t_rb_2)
    @printf("   PhyloInference.jl: %6.3f s (%8.0f st/s)  [%.2fx speedup]\n",
            t_jl_2, 10_000 / t_jl_2, t_rb_2 / t_jl_2)

    # --------------------------------------------------------------------------
    # 3. Dated StrictClock + Birth-Death + JC69 (23t primates, 10k single-move steps)
    # --------------------------------------------------------------------------
    rb3 = joinpath(TMP, "bench3_bdp.Rev")
    write(rb3, """
    seed(42)
    data <- readDiscreteCharacterData("$prim_cytb")
    T0 <- readTrees("$prim_tree_path")[1]
    taxa <- T0.taxa()
    lam ~ dnExponential(10.0)
    mu  ~ dnExponential(10.0)
    clk ~ dnExponential(100.0)
    psi ~ dnBDP(lambda=lam, mu=mu, rho=1.0, rootAge=T0.rootAge(), condition="survival", taxa=taxa)
    psi.setValue(T0)
    seq ~ dnPhyloCTMC(tree=psi, Q=fnJC(4), branchRates=clk, type="DNA")
    seq.clamp(data)
    moves = VectorMoves()
    moves.append( mvScale(lam, weight=1.0) )
    moves.append( mvScale(mu, weight=1.0) )
    moves.append( mvScale(clk, weight=1.0) )
    moves.append( mvNarrow(psi, weight=3.0) )
    moves.append( mvFNPR(psi, weight=2.0) )
    moves.append( mvNodeTimeSlideUniform(psi, weight=5.0) )
    moves.append( mvSubtreeScale(psi, weight=2.0) )
    mymodel = model(psi)
    monitors = VectorMonitors()
    mymcmc = mcmc(mymodel, monitors, moves, moveschedule="single")
    mymcmc.run(generations=10000)
    q()
    """)
    t_rb_3 = time_cmd(Cmd(`$RB_BIN $rb3`; dir = TMP); reps = 3)

    tr_p_time = read_nexus_trees(prim_tree_path; rooted = true)[1]
    aln_pcytb = read_nexus_alignment(prim_cytb; alphabet = DNAAlphabet())
    ra0 = root_height(tr_p_time)
    function run_jl_3()
        dag = @phylomodel begin
            lam  ~ Exponential(0.1) => 0.05
            mu   ~ Exponential(0.1) => 0.02
            clk  ~ Exponential(0.01) => 0.005
            tree ~ RevBirthDeathPrior(lam, mu; rho = 1.0, condition = :survival, root_age = ra0) => copy(tr_p_time)
            seq  ~ PhyloCTMC(tree, JC69(); clock = StrictClock(clk))
            clamp!(seq, aln_pcytb)
        end
        evaluate!(dag)
        ops = AbstractPhyloOperator[
            BactrianScaleOperator(:lam; weight = 1.0),
            BactrianScaleOperator(:mu; weight = 1.0),
            BactrianScaleOperator(:clk; weight = 1.0),
            NarrowExchangeOperator(:tree; weight = 3.0),
            FixedNodeHeightSPROperator(:tree; weight = 2.0),
            BactrianNodeHeightOperator(:tree; weight = 5.0),
            SubtreeScaleOperator(:tree; weight = 2.0),
        ]
        sample_mcmc(dag; operators = ops, n_iter = 10_000, burnin = 0, thin = 100, rng = MersenneTwister(42))
    end
    t_jl_3 = time_julia(run_jl_3; reps = 3)
    @printf("3. Dated BDP+StrictClock+JC69 (23t 10k st):\n")
    @printf("   RevBayes:          %6.3f s (%8.0f st/s)\n", t_rb_3, 10_000 / t_rb_3)
    @printf("   PhyloInference.jl: %6.3f s (%8.0f st/s)  [%.2fx speedup]\n",
            t_jl_3, 10_000 / t_jl_3, t_rb_3 / t_jl_3)

    # --------------------------------------------------------------------------
    # 4. Unrooted Amino Acid LG+G4 (23t x 400 AA, 2k single-move steps — tests P_bufs double-buffering!)
    # --------------------------------------------------------------------------
    aln_aa = simulate_alignment(tr_prim0, LG(), 400; rate_model = DiscreteGamma(0.8, 4), clock = NoClock(), rng = MersenneTwister(77))
    aa_nex = joinpath(TMP, "sim_aa23.nex")
    write_nexus_alignment(aa_nex, aln_aa)

    rb4 = joinpath(TMP, "bench4_aa.Rev")
    write(rb4, """
    seed(42)
    data <- readDiscreteCharacterData("$aa_nex")
    taxa <- data.taxa()
    n_branches <- 2 * data.ntaxa() - 3
    Q <- fnLG()
    alpha ~ dnExponential(1.0)
    sr := fnDiscretizeGamma(alpha, alpha, 4)
    topology ~ dnUniformTopology(taxa)
    moves = VectorMoves()
    moves.append( mvScale(alpha, weight=1.0) )
    moves.append( mvNNI(topology, weight=2.0) )
    moves.append( mvSPR(topology, weight=2.0) )
    for (i in 1:n_branches) {
        bl[i] ~ dnExponential(1.0)
        moves.append( mvScale(bl[i], weight=0.1) )
    }
    psi := fnTreeAssembly(topology, bl)
    seq ~ dnPhyloCTMC(tree=psi, Q=Q, siteRates=sr, type="AA")
    seq.clamp(data)
    mymodel = model(psi)
    monitors = VectorMonitors()
    mymcmc = mcmc(mymodel, monitors, moves, moveschedule="single")
    mymcmc.run(generations=2000)
    q()
    """)
    t_rb_4 = time_cmd(Cmd(`$RB_BIN $rb4`; dir = TMP); reps = 3)

    function run_jl_4(backend)
        dag = @phylomodel begin
            alpha ~ Exponential(1.0) => 0.8
            tree  ~ UniformTreePrior(Exponential(1.0)) => copy(tr_prim0)
            seq   ~ PhyloCTMC(tree, LG(); rate_model = DiscreteGamma(alpha, 4), clock = NoClock(), backend = backend)
            clamp!(seq, aln_aa)
        end
        evaluate!(dag)
        ops = AbstractPhyloOperator[
            BactrianScaleOperator(:alpha; weight = 1.0),
            UnrootedNNIOperator(:tree; weight = 2.0),
            UnrootedLorentzFitchSPROperator(:tree, aln_aa, dag[:tree]; weight = 2.0),
            BranchLengthScaleOperator(:tree; weight = 4.3),
        ]
        sample_mcmc(dag; operators = ops, n_iter = 2_000, burnin = 0, thin = 50, rng = MersenneTwister(42))
    end
    t_jl_4_64 = time_julia(() -> run_jl_4(NativeBackend()); reps = 3)
    t_jl_4_32 = time_julia(() -> run_jl_4(Float32Backend()); reps = 3)
    @printf("4. Unrooted AA20 LG+G4 (23t x 400 AA, 2k st):\n")
    @printf("   RevBayes:                 %6.3f s (%8.0f st/s)\n", t_rb_4, 2_000 / t_rb_4)
    @printf("   PhyloInference.jl (FP64): %6.3f s (%8.0f st/s)  [%.2fx speedup]\n",
            t_jl_4_64, 2_000 / t_jl_4_64, t_rb_4 / t_jl_4_64)
    @printf("   PhyloInference.jl (FP32): %6.3f s (%8.0f st/s)  [%.2fx speedup]\n",
            t_jl_4_32, 2_000 / t_jl_4_32, t_rb_4 / t_jl_4_32)

    # --------------------------------------------------------------------------
    # 5. Continuous Trait O(N) OU Pruning (23t primates, 20k single-move steps)
    # --------------------------------------------------------------------------
    sim_ou = simulate_continuous_traits(tr_p_time, OUTraitModel(0.5, 0.05, 1.5; root_state = 1.5, root_mode = :fixed); rng = MersenneTwister(88))
    ou_nex = joinpath(TMP, "sim_ou23.nex")
    open(ou_nex, "w") do io
        println(io, "#NEXUS\nBEGIN DATA;\nDIMENSIONS NTAX=$(ntips(tr_p_time)) NCHAR=1;\nFORMAT DATATYPE=Continuous;\nMATRIX")
        for (i, t) in enumerate(sim_ou.data.taxa)
            @printf(io, "%s\t%.8f\n", t, sim_ou.data.values[i, 1])
        end
        println(io, ";\nEND;")
    end

    rb5 = joinpath(TMP, "bench5_ou.Rev")
    write(rb5, """
    seed(42)
    data <- readContinuousCharacterData("$ou_nex")
    psi <- readTrees("$prim_tree_path")[1]
    sigma ~ dnExponential(1.0)
    alpha ~ dnExponential(1.0)
    theta ~ dnNormal(0.0, 5.0)
    traits ~ dnPhyloOrnsteinUhlenbeckPruning(psi, sigma=sigma, alpha=alpha, theta=theta, rootState=theta, nSites=1)
    traits.clamp(data)
    moves = VectorMoves()
    moves.append( mvScale(sigma, weight=1.0) )
    moves.append( mvScale(alpha, weight=1.0) )
    moves.append( mvSlide(theta, weight=1.0) )
    mymodel = model(traits)
    monitors = VectorMonitors()
    mymcmc = mcmc(mymodel, monitors, moves, moveschedule="single")
    mymcmc.run(generations=20000)
    q()
    """)
    t_rb_5 = time_cmd(Cmd(`$RB_BIN $rb5`; dir = TMP); reps = 3)

    function run_jl_5()
        dag = @phylomodel begin
            sigma  ~ Exponential(1.0) => 0.5
            alpha  ~ Exponential(1.0) => 0.05
            theta  ~ Normal(0.0, 5.0) => 1.5
            traits ~ PhyloContinuousTrait(tr_p_time, OUTraitModel(sigma, alpha, theta; root_state = theta, root_mode = :fixed))
            clamp!(traits, sim_ou.data)
        end
        evaluate!(dag)
        ops = AbstractPhyloOperator[
            BactrianScaleOperator(:sigma; weight = 1.0),
            BactrianScaleOperator(:alpha; weight = 1.0),
            BactrianSlideOperator(:theta; weight = 1.0),
        ]
        sample_mcmc(dag; operators = ops, n_iter = 20_000, burnin = 0, thin = 200, rng = MersenneTwister(42))
    end
    t_jl_5 = time_julia(run_jl_5; reps = 3)
    @printf("5. Continuous Trait O(N) OU Pruning (23t 20k st):\n")
    @printf("   RevBayes:          %6.3f s (%8.0f st/s)\n", t_rb_5, 20_000 / t_rb_5)
    @printf("   PhyloInference.jl: %6.3f s (%8.0f st/s)  [%.2fx speedup]\n",
            t_jl_5, 20_000 / t_jl_5, t_rb_5 / t_jl_5)

    println("=" ^ 82)
    rm(TMP; recursive = true, force = true)
end

run_benchmarks()
