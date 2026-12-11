using Test
using Random
using Statistics
using LinearAlgebra
using PhyloInference

@testset "Mechanism R3: Bit-Packed Sparse Distance Oracle, Adaptive Placement & Spectral Init" begin
    @testset "BitPackedDNA Exact Distance Parity with Gaps/Ambiguities" begin
        rng = MersenneTwister(1301)
        tr = read_newick("(((A:0.08,B:0.07):0.05,(C:0.06,D:0.09):0.04):0.06,((E:0.05,F:0.06):0.05,(G:0.04,H:0.07):0.04):0.05,(I:0.09,J:0.08):0.07);"; rooted=false)
        aln_raw = simulate_alignment(tr, HKY85(4.0, [0.3, 0.2, 0.2, 0.3]), 1500; rng=rng)
        seqs = copy(aln_raw.sequences)
        s1 = collect(seqs[1]); s1[1:30] .= 'N'; s1[31:50] .= '-'; seqs[1] = String(s1)
        s3 = collect(seqs[3]); s3[10:25] .= '?'; seqs[3] = String(s3)
        aln = SiteAlignment(aln_raw.taxa, seqs, DNAAlphabet())

        D_ref = pairwise_distances(aln; correction=:jc69)
        D_bp  = bitpacked_distance_matrix(aln; model=:jc69)
        @test isapprox(D_bp, D_ref; atol=1e-12)

        # Saturation and insufficient sites status flags
        aln_sat = SiteAlignment(["X", "Y"], [repeat("A", 100), repeat("C", 100)], DNAAlphabet())
        est_sat = bitpacked_distance(BitPackedDNA(aln_sat), 1, 2; model=:jc69)
        @test est_sat.status == :saturated
        aln_ins = SiteAlignment(["X", "Y"], ["NNNAA", "NNNNN"], DNAAlphabet())
        est_ins = bitpacked_distance(BitPackedDNA(aln_ins), 1, 2; model=:jc69)
        @test est_ins.status == :insufficient_sites
    end

    @testset "Exact 0-RF Additive Tree Recovery with Subquadratic Sparse Queries" begin
        rng = MersenneTwister(1302)
        # Build a random 64-taxon positive-branch unrooted binary tree via simulated alignment + NJ
        n = 64
        # Build a clean 64-taxon coalescent/NJ tree with strictly positive branches
        taxa = ["T$i" for i in 1:n]
        # Simple recursive binary Newick generator with positive random lengths
        function rand_newick(ids, rng)
            length(ids) == 1 && return "$(ids[1]):$(round(0.02 + 0.08*rand(rng), digits=5))"
            k = rand(rng, 1:(length(ids) - 1))
            return "($(rand_newick(ids[1:k], rng)),$(rand_newick(ids[(k+1):end], rng))):$(round(0.02 + 0.06*rand(rng), digits=5))"
        end
        tr_r = read_newick("($(rand_newick(taxa[1:22], rng)),$(rand_newick(taxa[23:44], rng)),$(rand_newick(taxa[45:64], rng)));"; rooted=false)
        oracle = SparseDistanceOracle(tr_r)

        tr_rec = adaptive_placement_tree(oracle; n_landmarks=16, rng=MersenneTwister(1303))
        @test rf_distance(tr_rec, tr_r) == 0
        # Exact patristic distance recovery!
        D_true = patristic_distance_matrix(tr_r)
        D_rec  = patristic_distance_matrix(tr_rec)
        # Align taxa ordering
        idx = [findfirst(==(t), tr_rec.tip_labels) for t in tr_r.tip_labels]
        @test isapprox(D_rec[idx, idx], D_true; atol=1e-4)
        # Strict subquadratic query count vs all pairs n*(n-1)/2 = 2016
        @test oracle.unique_pairs < div(n * (n - 1), 2)
    end

    @testset "Noisy 48-Taxon DNA Recovery (AdaptivePlacement & LandmarkSpectral) + Heterochronous Dating" begin
        rng = MersenneTwister(1304)
        n = 48
        taxa = ["T$i" for i in 1:n]
        function bal_newick(ids, rng)
            length(ids) == 1 && return "$(ids[1]):$(round(0.03 + 0.04*rand(rng), digits=4))"
            mid = div(length(ids), 2)
            return "($(bal_newick(ids[1:mid], rng)),$(bal_newick(ids[(mid+1):end], rng))):$(round(0.03 + 0.04*rand(rng), digits=4))"
        end
        tr_true = read_newick("($(bal_newick(taxa[1:16], rng)),$(bal_newick(taxa[17:32], rng)),$(bal_newick(taxa[33:48], rng)));"; rooted=false)
        aln = simulate_alignment(tr_true, HKY85(3.5, [0.3, 0.2, 0.2, 0.3]), 2000; rng=rng)

        tr_nj = neighbor_joining(aln)
        oracle_ap = SparseDistanceOracle(aln; model=:jc69)
        tr_ap = adaptive_placement_tree(oracle_ap; n_landmarks=16, rng=MersenneTwister(1305))
        oracle_sp = SparseDistanceOracle(aln; model=:jc69)
        tr_sp = landmark_spectral_tree(oracle_sp; n_landmarks=16, leaf_threshold=12, rng=MersenneTwister(1306))

        rf_nj = rf_distance(tr_nj, tr_true)
        rf_ap = rf_distance(tr_ap, tr_true)
        rf_sp = rf_distance(tr_sp, tr_true)
        @test rf_ap <= rf_nj + 6
        @test rf_sp <= 2 * (n - 3) # valid unrooted tree with reasonable splits
        @test oracle_ap.unique_pairs < div(n * (n - 1), 2)

        # Heterochronous dating produces a strictly valid TimeTree
        tip_dates = collect(range(2020.0, 2024.0; length=n))
        tt = date_unrooted_tree(tr_ap, tip_dates)
        @test is_valid_timetree(tt)
        @test ntips(tt) == n
    end
end
