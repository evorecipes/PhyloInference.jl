using Test
using PhyloInference
using Distributions
using Random

@testset "RevBayes Validation Mirror: Simulation-Based Calibration (SBC)" begin
    # 1. Conjugate Normal-Normal (mirrors validation/scripts/Validation_normal.Rev)
    sbc_norm = run_sbc(n_replicates = 25, n_iter = 400, burnin = 100, thin = 3, rng = MersenneTwister(1001)) do r
        mu_true = rand(r, Normal(0.0, 2.0))
        y = mu_true + randn(r)
        d = @phylomodel begin
            mu  ~ Normal(0.0, 2.0) => 0.0
            obs ~ Normal(mu, 1.0)
            clamp!(obs, y)
        end
        evaluate!(d)
        return (dag = d, truth = Dict(:mu => mu_true), operators = [SliceOperator(:mu; window = 1.5)])
    end
    @test sbc_norm.passed

    # 2. Phylogenetic JC69 Strict-Clock Rate on Fixed TimeTree (mirrors Validation_JC_uniform.Rev)
    tr_fixed = read_newick(TimeTree, "((A:1.0,B:1.0):1.0,(C:1.5,D:1.5):0.5);")
    sbc_jc = run_sbc(n_replicates = 20, n_iter = 400, burnin = 100, thin = 3, rng = MersenneTwister(1002)) do r
        rate_true = rand(r, LogNormal(-1.5, 0.4))
        aln_sim = simulate_alignment(tr_fixed, JC69(), 120; clock = StrictClock(rate_true), rng = r)
        d = @phylomodel begin
            rate ~ LogNormal(-1.5, 0.4) => exp(-1.5)
            seq  ~ PhyloCTMC(tr_fixed, JC69(); clock = StrictClock(rate))
            clamp!(seq, aln_sim)
        end
        evaluate!(d)
        return (dag = d, truth = Dict(:rate => rate_true),
                operators = [SliceOperator(:rate; window = 0.2, lower = 1e-6)])
    end
    @test sbc_jc.passed

    # 3. Ornstein-Uhlenbeck Optimum Calibration (mirrors Validation_OU.Rev)
    tr_ou = read_newick(TimeTree, "(((A:0.5,B:0.5):0.5,C:1.0):0.5,(D:0.8,E:0.8):0.7);")
    sbc_ou = run_sbc(n_replicates = 20, n_iter = 400, burnin = 100, thin = 3, rng = MersenneTwister(1003)) do r
        th_true = rand(r, Normal(0.0, 2.0))
        m_true = OUTraitModel(1.0, 0.5, th_true; root_mode = :stationary)
        sim = simulate_continuous_traits(tr_ou, m_true; rng = r)
        d = @phylomodel begin
            theta  ~ Normal(0.0, 2.0) => 0.0
            traits ~ PhyloContinuousTrait(tr_ou, OUTraitModel(1.0, 0.5, theta; root_mode = :stationary))
            clamp!(traits, sim.data)
        end
        evaluate!(d)
        return (dag = d, truth = Dict(:theta => th_true),
                operators = [SliceOperator(:theta; window = 1.5)])
    end
    @test sbc_ou.passed

    # 4. Constant-Size Coalescent PopSize Calibration (mirrors Validation_Coal_const.Rev)
    sbc_coal = run_sbc(n_replicates = 20, n_iter = 400, burnin = 100, thin = 3, rng = MersenneTwister(1004)) do r
        theta_true = rand(r, LogNormal(0.0, 0.6))
        # Simulate exact 4-taxon isochronous coalescent waiting times
        t3 = rand(r, Exponential(theta_true / 6.0))
        t2 = rand(r, Exponential(theta_true / 3.0))
        t1 = rand(r, Exponential(theta_true / 1.0))
        h1 = t3; h2 = t3 + t2; h3 = t3 + t2 + t1
        tr_c = read_newick(TimeTree, "(((A:$h1,B:$h1):$(h2 - h1),C:$h2):$(h3 - h2),D:$h3);")
        d = @phylomodel begin
            theta ~ LogNormal(0.0, 0.6) => 1.0
            tree  ~ ConstantCoalescentPrior(theta) => tr_c
            clamp!(tree, tr_c)
        end
        evaluate!(d)
        return (dag = d, truth = Dict(:theta => theta_true),
                operators = [SliceOperator(:theta; window = 0.5, lower = 1e-6)])
    end
    @test sbc_coal.passed
end
