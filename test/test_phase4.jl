using Random
using Distributions
using LinearAlgebra
using LogDensityProblems

@testset "Phase 4: RevBayes-Style DSL, Bijectors & Compiled LogDensityProblems" begin
    @testset "Bijectors Round-Trip & Exact Jacobian Verification" begin
        # Simplex bijector round-trip & Jacobian
        sb = SimplexBijector(4)
        z = [0.3, -0.4, 0.7]
        x = to_constrained(sb, z, 1)
        @test isapprox(sum(x), 1.0; atol=1e-12)
        z_rt = zeros(3)
        to_unconstrained!(z_rt, 1, sb, x)
        @test isapprox(z, z_rt; atol=1e-10)

        # Numerical Jacobian determinant for SimplexBijector (3x3 of first 3 coords)
        eps_j = 1e-6
        J = zeros(3, 3)
        for j in 1:3
            zp = copy(z); zp[j] += eps_j
            zm = copy(z); zm[j] -= eps_j
            J[:, j] = (to_constrained(sb, zp, 1)[1:3] - to_constrained(sb, zm, 1)[1:3]) / (2 * eps_j)
        end
        @test isapprox(logabsdetjac(sb, z, 1), log(abs(det(J))); atol=1e-6)

        # TimeTreeHeightBijector round-trip, Jacobian & O(N) pullback on heterochronous tree
        tt = read_newick("((A[&time=10.0]:0.4,B[&time=10.5]:0.9):0.6,(C[&time=11.0]:1.2,D[&time=11.0]:1.2):0.8);"; rooted=true)
        hb = TimeTreeHeightBijector(tt)
        zh = zeros(unconstrained_dim(hb))
        encode_heights!(zh, 1, hb, tt)
        tt_dec = copy(tt)
        lj_h = decode_heights!(tt_dec, hb, zh, 1)
        @test isapprox(tt_dec.node_heights, tt.node_heights; atol=1e-9)
        @test is_valid_timetree(tt_dec)

        # Check exact Jacobian determinant of height transform
        ni = ninternal(tt)
        Jh = zeros(ni, ni)
        for j in 1:ni
            zp = copy(zh); zp[j] += eps_j
            zm = copy(zh); zm[j] -= eps_j
            tp = copy(tt); decode_heights!(tp, hb, zp, 1)
            tm = copy(tt); decode_heights!(tm, hb, zm, 1)
            Jh[:, j] = (tp.node_heights[hb.preorder_internals] - tm.node_heights[hb.preorder_internals]) / (2 * eps_j)
        end
        @test isapprox(lj_h, log(abs(det(Jh))); atol=1e-6)
    end

    @testset "@phylomodel DSL, Dirty Propagation, Checkpoint/Rollback & Mixed Partitions" begin
        rng = MersenneTwister(101)
        tt = read_newick("((A[&time=10.0]:0.4,B[&time=10.5]:0.9):0.6,(C[&time=11.0]:1.2,D[&time=11.0]:1.2):0.8);"; rooted=true)
        sub_dna = HKY85(3.0, [0.3, 0.2, 0.25, 0.25])
        sub_cod = GY94(0.4, 3.0)
        sub_aa  = LG()
        clk = StrictClock(0.3)

        aln_dna = simulate_alignment(tt, sub_dna, 150; rate_model=DiscreteGamma(0.8, 4), clock=clk, rng=rng)
        aln_cod = simulate_alignment(tt, sub_cod, 40; clock=clk, rng=rng)
        aln_aa  = simulate_alignment(tt, sub_aa, 80; clock=clk, rng=rng)

        # Build a mixed DNA + Codon + AA partitioned dated model in RevBayes-style DSL!
        emp_dna = [0.3, 0.2, 0.25, 0.25]
        model = @phylomodel begin
            pi_dna <- emp_dna
            kappa ~ LogNormal(1.0, 0.5)
            omega ~ LogNormal(-0.5, 0.5)
            alpha ~ Exponential(1.0)
            rate  ~ LogNormal(-1.0, 0.5)
            Ne    ~ LogNormal(1.0, 1.0)

            Q_dna := HKY85(kappa, pi_dna)
            Q_cod := GY94(omega, kappa)
            Q_aa  := LG()
            rhas  := DiscreteGamma(alpha, 4)
            clock := StrictClock(rate)

            tree ~ (ConstantCoalescentPrior(Ne) => tt)

            seq_dna ~ PhyloCTMC(tree, Q_dna; rate_model=rhas, clock=clock)
            seq_cod ~ PhyloCTMC(tree, Q_cod; clock=clock)
            seq_aa  ~ PhyloCTMC(tree, Q_aa; clock=clock)

            clamp!(seq_dna, aln_dna)
            clamp!(seq_cod, aln_cod)
            clamp!(seq_aa,  aln_aa)
        end

        @test model isa ModelDAG
        @test tree_nodes(model) == [:tree]
        @test Set(observed_nodes(model)) == Set([:seq_dna, :seq_cod, :seq_aa])
        lj0 = logjoint(model)
        @test isfinite(lj0)
        @test isapprox(lj0, logprior(model) + loglikelihood(model); atol=1e-12)

        # Checkpoint, perturb, rollback restores exact joint density & values
        checkpoint!(model)
        set_value!(model, :kappa, 5.5)
        lj1 = logjoint(model)
        @test lj1 != lj0
        rollback!(model)
        @test isapprox(logjoint(model), lj0; atol=1e-12)
        @test model[:kappa] != 5.5

        # Compile ContinuousBlockLogDensity and check LogDensityProblems gradient accuracy!
        ldp = compile_continuous_block(model; include_trees=true, include_prior=true, include_jacobian=true)
        @test LogDensityProblems.dimension(ldp) == 5 + ninternal(tt)
        z0 = pack_unconstrained(ldp)
        val, grad = LogDensityProblems.logdensity_and_gradient(ldp, z0)
        @test isfinite(val)

        eps_fd = 1e-6
        for j in 1:LogDensityProblems.dimension(ldp)
            zp = copy(z0); zp[j] += eps_fd
            zm = copy(z0); zm[j] -= eps_fd
            fd = (LogDensityProblems.logdensity(ldp, zp) - LogDensityProblems.logdensity(ldp, zm)) / (2 * eps_fd)
            @test isapprox(grad[j], fd; rtol=1e-4, atol=1e-5)
        end
    end

    @testset "Unrooted GTR + G4 ContinuousBlockLogDensity Gradients" begin
        rng = MersenneTwister(202)
        ut = read_newick("((A:0.09,B:0.12):0.07,(C:0.08,D:0.13):0.05,E:0.11);"; rooted=false)
        sub = GTR([1.0, 3.0, 1.0, 1.0, 3.0, 1.0], [0.25, 0.25, 0.25, 0.25])
        aln = simulate_alignment(ut, sub, 200; rate_model=DiscreteGamma(0.9, 4), rng=rng)

        model = @phylomodel begin
            pi ~ Dirichlet(ones(4))
            er ~ Dirichlet(ones(6))
            alpha ~ Exponential(1.0)
            Q := GTR(er, pi)
            rhas := DiscreteGamma(alpha, 4)
            tree ~ (UniformTreePrior(branch_prior=Exponential(0.1)) => ut)
            seq ~ PhyloCTMC(tree, Q; rate_model=rhas)
            clamp!(seq, aln)
        end

        ldp = compile_continuous_block(model; include_trees=true, include_prior=true, include_jacobian=true)
        z0 = pack_unconstrained(ldp)
        val, grad = LogDensityProblems.logdensity_and_gradient(ldp, z0)
        @test isfinite(val)
        eps_fd = 1e-6
        for j in 1:LogDensityProblems.dimension(ldp)
            zp = copy(z0); zp[j] += eps_fd
            zm = copy(z0); zm[j] -= eps_fd
            fd = (LogDensityProblems.logdensity(ldp, zp) - LogDensityProblems.logdensity(ldp, zm)) / (2 * eps_fd)
            @test isapprox(grad[j], fd; rtol=1e-4, atol=1e-5)
        end
    end
end
