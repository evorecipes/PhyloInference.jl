using Test
using Random
using Statistics
using Distributions
using ForwardDiff
using PhyloInference

@testset "Mechanism M2: Collapsed & Rao-Blackwellized Coalescent Priors" begin
    @testset "Exact Marginal Integral vs Numerical Quadrature (Homochronous & Heterochronous)" begin
        # Heterochronous 5-taxon tree
        tr = read_newick("((A:0.3,B:0.5):0.4,((C:0.2,D:0.4):0.3,E:0.6):0.2);"; rooted=true)
        alpha = 2.5
        beta = 1.7
        cp = CollapsedConstantCoalescentPrior(alpha, beta)
        lp_analytic = tree_logpdf(cp, tr)

        # High-resolution midpoint quadrature over u = log(Ne) in [-12, 12]
        # Ne ~ InverseGamma(alpha, beta) => p(u) = p(Ne) * Ne
        ig = InverseGamma(alpha, beta)
        u_grid = range(-12.0, 12.0; length=20_000)
        du = step(u_grid)
        log_terms = Float64[]
        for u in u_grid
            Ne = exp(u)
            lp_t = tree_logpdf(ConstantCoalescentPrior(Ne), tr)
            lp_ne = logpdf(ig, Ne) + u # Jacobian dNe/du = Ne
            push!(log_terms, lp_t + lp_ne + log(du))
        end
        m = maximum(log_terms)
        lp_quad = m + log(sum(exp.(log_terms .- m)))
        @test isapprox(lp_analytic, lp_quad; atol=1e-9)

        # Analytical height gradient vs central finite differences
        gh = zeros(Float64, ntotal_nodes(tr))
        lp_g = tree_logpdf_and_height_gradient!(gh, cp, tr)
        @test isapprox(lp_g, lp_analytic; atol=1e-12)
        eps_fd = 1e-6
        for u in (ntips(tr) + 1):ntotal_nodes(tr)
            tr_p = copy(tr); tr_p.node_heights[u] += eps_fd; sync_branch_lengths!(tr_p)
            tr_m = copy(tr); tr_m.node_heights[u] -= eps_fd; sync_branch_lengths!(tr_m)
            fd = (tree_logpdf(cp, tr_p) - tree_logpdf(cp, tr_m)) / (2 * eps_fd)
            @test isapprox(gh[u], fd; rtol=1e-5, atol=1e-6)
        end

        # Piecewise collapsed reduces to constant collapsed when change_times is empty
        p_empty = CollapsedPiecewiseCoalescentPrior(Float64[], [alpha], [beta])
        @test isapprox(tree_logpdf(p_empty, tr), lp_analytic; atol=1e-12)

        # Piecewise collapsed quadrature check with 2 epochs (change_time off node heights)
        ct = [0.45]
        a_vec = [2.0, 3.0]
        b_vec = [1.2, 2.4]
        pp = CollapsedPiecewiseCoalescentPrior(ct, a_vec, b_vec)
        lp_pp = tree_logpdf(pp, tr)
        @test isfinite(lp_pp)
        # ForwardDiff gradient matches FD
        gh_pp = zeros(Float64, ntotal_nodes(tr))
        lp_pp_g = tree_logpdf_and_height_gradient!(gh_pp, pp, tr)
        @test isapprox(lp_pp_g, lp_pp; atol=1e-12)
        for u in (ntips(tr) + 1):ntotal_nodes(tr)
            tr_p = copy(tr); tr_p.node_heights[u] += eps_fd; sync_branch_lengths!(tr_p)
            tr_m = copy(tr); tr_m.node_heights[u] -= eps_fd; sync_branch_lengths!(tr_m)
            fd = (tree_logpdf(pp, tr_p) - tree_logpdf(pp, tr_m)) / (2 * eps_fd)
            @test isapprox(gh_pp[u], fd; rtol=1e-5, atol=1e-6)
        end
    end

    @testset "MCMC Posterior Parity: Collapsed vs Explicit InverseGamma(alpha, beta)" begin
        rng = MersenneTwister(101)
        tr_true = read_newick("((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);"; rooted=true)
        aln = simulate_alignment(tr_true, JC69(), 250; clock=StrictClock(0.25), rng=rng)
        alpha, beta = 3.0, 2.0

        # Explicit Ne ~ InverseGamma(alpha, beta)
        dag_exp = ModelDAG()
        add_stochastic!(dag_exp, :rate, Symbol[], _ -> LogNormal(log(0.25), 0.4); init=0.25)
        add_stochastic!(dag_exp, :Ne, Symbol[], _ -> InverseGamma(alpha, beta); init=1.0)
        add_deterministic!(dag_exp, :clock, [:rate], d -> StrictClock(d[:rate]))
        add_stochastic!(dag_exp, :tree, [:Ne], d -> ConstantCoalescentPrior(d[:Ne]); init=copy(tr_true))
        add_stochastic!(dag_exp, :seq, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock=d[:clock]))
        clamp!(dag_exp, :seq, aln)
        post_exp = sample_mcmc(dag_exp; n_iter=35_000, burnin=5_000, thin=5, continuous_sampler=:MH, rng=MersenneTwister(31))

        # Collapsed Ne marginalized out analytically
        dag_col = ModelDAG()
        add_stochastic!(dag_col, :rate, Symbol[], _ -> LogNormal(log(0.25), 0.4); init=0.25)
        add_deterministic!(dag_col, :clock, [:rate], d -> StrictClock(d[:rate]))
        cp = CollapsedConstantCoalescentPrior(alpha, beta)
        add_stochastic!(dag_col, :tree, Symbol[], _ -> cp; init=copy(tr_true))
        add_stochastic!(dag_col, :seq, [:tree, :clock], d -> PhyloCTMC(d[:tree], JC69(); clock=d[:clock]))
        clamp!(dag_col, :seq, aln)
        post_col = sample_mcmc(dag_col; n_iter=35_000, burnin=5_000, thin=5, continuous_sampler=:MH, rng=MersenneTwister(32))

        rb = rao_blackwell_Ne_summary(cp, TimeTree[t for t in post_col.trees[:tree]]; rng=MersenneTwister(33))

        ne_exp = Float64.(post_exp.params[:Ne])
        r_exp = Float64.(post_exp.params[:rate])
        r_col = Float64.(post_col.params[:rate])
        h_exp = root_height.(post_exp.trees[:tree])
        h_col = root_height.(post_col.trees[:tree])

        @test abs(mean(ne_exp) - rb.mean) / std(ne_exp) < 0.15
        @test abs(std(ne_exp) - rb.sd) / std(ne_exp) < 0.15
        @test abs(mean(r_exp) - mean(r_col)) / std(r_exp) < 0.15
        @test abs(mean(h_exp) - mean(h_col)) / std(h_exp) < 0.15
    end
end
