using Test
using Random
using Statistics
using LinearAlgebra
using Distributions
using PhyloInference

@testset "v0.5.8 Joint-Topology Relaxed Clocks (UCLN & AutocorrelatedBMClockPrior)" begin
    function _make_test_tree_v58(nt::Int; seed::Int = 77, rh::Float64 = 3.0, max_date::Float64 = 10.0, hetero::Bool = true)
        rng = MersenneTwister(seed)
        labels = ["T$i" for i in 1:nt]
        D = zeros(nt, nt)
        for i in 1:nt, j in (i + 1):nt
            d = 0.2 + 0.8 * rand(rng)
            D[i, j] = D[j, i] = d
        end
        u_tree = upgma(D, labels)
        h = copy(u_tree.node_heights) .* (rh / maximum(u_tree.node_heights))
        if hetero
            for i in 1:nt
                par = u_tree.parent[i]
                h[i] = max(0.0, rand(rng) * 0.25 * (h[par] - h[i]))
            end
            h .-= minimum(h[1:nt])
        end
        tdates = [max_date - h[i] for i in 1:nt]
        tt = TimeTree(
            nt, u_tree.ninternal, copy(u_tree.tip_labels),
            copy(u_tree.parent), [copy(c) for c in u_tree.children],
            tdates, max_date, h, zeros(length(h)),
            [Dict{String, Any}() for _ in 1:length(h)], trues(length(h))
        )
        sync_branch_lengths!(tt)
        return tt
    end

    @testset "Cache Parity Across Topology & Rate Moves (UCLN & ABM)" begin
        rng = MersenneTwister(2026058)
        nt = 10
        tr0 = _make_test_tree_v58(nt; seed = 101, rh = 3.0, max_date = 10.0, hetero = true)
        ntot = ntotal_nodes(tr0)
        r_idx = root_node(tr0)
        sub_true = HKY85(4.0, [0.25, 0.25, 0.25, 0.25])
        br_true = ones(Float64, ntot)
        for u in 1:ntot
            u == r_idx && continue
            br_true[u] = 0.08 * exp(0.25 * randn(rng))
        end
        aln = simulate_alignment(tr0, sub_true, 25; clock = AutocorrelatedBMClock(0.08, br_true, 0.2), rng = rng)

        dag_abm = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            root_r ~ LogNormal(log(0.08), 0.5)
            sigma ~ LogNormal(log(0.2), 0.5)
            Ne ~ LogNormal(log(5.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma) => copy(br_true)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = AutocorrelatedBMClock(root_r, br_rates, sigma))
        end
        clamp!(dag_abm, :seq, aln)
        evaluate!(dag_abm; force_full = true)

        ops_mh = default_operators(dag_abm; continuous_sampler = :MH, include_topology = true)
        @test any(op -> op isa BactrianVectorScaleOperator && op.name == :br_rates && op.skip_index == r_idx, ops_mh)
        @test !any(op -> op isa BactrianVectorSlideOperator && op.name == :br_rates, ops_mh)

        test_ops = AbstractPhyloOperator[
            NarrowExchangeOperator(:tree; weight = 10.0),
            WideExchangeOperator(:tree; weight = 6.0),
            BactrianSubtreeSlideOperator(:tree; sigma = 0.8 * root_height(tr0), weight = 15.0),
            FixedNodeHeightSPROperator(:tree; weight = 8.0),
            BactrianVectorScaleOperator(:br_rates; skip_index = r_idx, delta = 0.25, weight = 15.0, tree_name = :tree),
            BactrianUpDownOperator(:tree, [:br_rates, :root_r], [:Ne]; skip_vector_idx = Dict(:br_rates => r_idx), weight = 6.0),
        ]
        max_lj_err = 0.0
        n_topo_acc = 0
        for step in 1:120
            op = test_ops[mod1(step, length(test_ops))]
            h_before = hash(dag_abm[:tree].parent)
            acc = step_operator!(op, dag_abm, rng)
            if acc && hash(dag_abm[:tree].parent) != h_before
                n_topo_acc += 1
            end
            lj_inc = logjoint(dag_abm)
            dag_chk = deepcopy(dag_abm)
            evaluate!(dag_chk; force_full = true)
            max_lj_err = max(max_lj_err, abs(lj_inc - logjoint(dag_chk)))
        end
        @test max_lj_err < 1e-10
        @test n_topo_acc >= 3

        dag_ucln = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            mean_r ~ LogNormal(log(0.08), 0.5)
            sd_r ~ LogNormal(log(0.25), 0.5)
            Ne ~ LogNormal(log(5.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(br_true)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
        end
        clamp!(dag_ucln, :seq, aln)
        evaluate!(dag_ucln; force_full = true)

        test_ops_u = AbstractPhyloOperator[
            NarrowExchangeOperator(:tree; weight = 10.0),
            WideExchangeOperator(:tree; weight = 6.0),
            BactrianSubtreeSlideOperator(:tree; sigma = 0.8 * root_height(tr0), weight = 15.0),
            FixedNodeHeightSPROperator(:tree; weight = 8.0),
            BactrianVectorScaleOperator(:br_rates; skip_index = r_idx, delta = 0.25, weight = 15.0, tree_name = :tree),
        ]
        max_lj_err_u = 0.0
        for step in 1:100
            op = test_ops_u[mod1(step, length(test_ops_u))]
            step_operator!(op, dag_ucln, rng)
            lj_inc = logjoint(dag_ucln)
            dag_chk = deepcopy(dag_ucln)
            evaluate!(dag_chk; force_full = true)
            max_lj_err_u = max(max_lj_err_u, abs(lj_inc - logjoint(dag_chk)))
        end
        @test max_lj_err_u < 1e-10
    end

    @testset "Joint-Topology Relaxed-Clock NCP NUTS & Prior Detailed Balance" begin
        rng = MersenneTwister(2026059)
        nt = 8
        tr0 = _make_test_tree_v58(nt; seed = 202, rh = 3.0, max_date = 10.0, hetero = false)
        ntot = ntotal_nodes(tr0)
        r_idx = root_node(tr0)
        br0 = fill(0.05, ntot); br0[r_idx] = 1.0
        aln = simulate_alignment(tr0, HKY85(4.0, [0.25, 0.25, 0.25, 0.25]), 180; clock = StrictClock(0.05), rng = rng)

        dag_u = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            mean_r ~ LogNormal(log(0.05), 0.5)
            sd_r ~ LogNormal(log(0.2), 0.5)
            Ne ~ LogNormal(log(4.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(br0)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
        end
        clamp!(dag_u, :seq, aln); evaluate!(dag_u; force_full = true)
        posts_u = sample_mcmc(dag_u; n_iter = 250, burnin = 80, thin = 2,
            continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true,
            n_chains = 2, parallel = true, chain_seeds = [301, 302])
        @test length(posts_u) == 2
        @test all(p -> all(isfinite, p.logjoint), posts_u)
        @test length(unique(hash(t.parent) for t in posts_u[1].trees[:tree])) >= 2

        dag_a = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            root_r ~ LogNormal(log(0.05), 0.5)
            sigma ~ LogNormal(log(0.15), 0.5)
            Ne ~ LogNormal(log(4.0), 0.5)
            tree ~ ConstantCoalescentPrior(Ne) => copy(tr0)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma) => copy(br0)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]);
                clock = AutocorrelatedBMClock(root_r, br_rates, sigma))
        end
        clamp!(dag_a, :seq, aln); evaluate!(dag_a; force_full = true)
        posts_a = sample_mcmc(dag_a; n_iter = 250, burnin = 80, thin = 2,
            continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true,
            n_chains = 2, parallel = true, chain_seeds = [401, 402])
        @test length(posts_a) == 2
        @test all(p -> all(isfinite, p.logjoint), posts_a)
        @test length(unique(hash(t.parent) for t in posts_a[1].trees[:tree])) >= 2

        tr4 = _make_test_tree_v58(4; seed = 77, rh = 2.0, max_date = 5.0, hetero = false)
        ntot4 = ntotal_nodes(tr4); r4 = root_node(tr4)
        br4 = fill(0.1, ntot4); br4[r4] = 1.0
        dag_p4 = @phylomodel begin
            root_r ~ LogNormal(log(0.1), 0.25)
            sigma ~ LogNormal(log(0.2), 0.25)
            tree ~ ConstantCoalescentPrior(2.0) => copy(tr4)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma) => copy(br4)
        end
        evaluate!(dag_p4; force_full = true)
        post_p4 = sample_mcmc(dag_p4; n_iter = 1200, burnin = 300, thin = 2,
            continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true,
            rng = MersenneTwister(88))
        @test abs(mean(log.(Float64.(post_p4.params[:root_r]))) - log(0.1)) < 0.08
        @test abs(mean(log.(Float64.(post_p4.params[:sigma]))) - log(0.2)) < 0.08
        @test length(unique(hash(t.parent) for t in post_p4.trees[:tree])) >= 5
    end
end
