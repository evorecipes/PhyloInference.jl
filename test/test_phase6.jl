@testset "Phase 6: Extensions, APE Contract & Documentation" begin
    @testset "Extension Files Present & Syntactically Valid" begin
        ext_dir = joinpath(@__DIR__, "..", "ext")
        for fname in (
            "PhyloInferencePhylodynamicsExt.jl",
            "PhyloInferenceBioSequencesExt.jl",
            "PhyloInferenceKernelAbstractionsExt.jl",
        )
            fpath = joinpath(ext_dir, fname)
            @test isfile(fpath)
            ex = Meta.parseall(read(fpath, String))
            @test ex isa Expr && ex.head == :toplevel
        end
    end

    @testset "APE Phylodynamics.jl Contract Verification" begin
        tt = read_newick("((tip1[&type=\"Y1\",time=10.0]:2.0,tip2[&type=\"Y2\",time=12.0]:4.0):3.0,tip3[&type=\"Y1\",time=11.0]:6.0);"; rooted=true)
        edge, elen = edge_matrix(tt)
        @test size(edge, 1) == ntotal_nodes(tt) - 1
        @test size(edge, 2) == 2
        @test length(elen) == size(edge, 1)
        @test all(>(0.0), elen)
        @test root_node(tt) == ntips(tt) + 1
        # Every edge satisfies node_time[child] - node_time[parent] == edge_length
        ntimes = node_times(tt)
        for e in 1:size(edge, 1)
            p, c = edge[e, 1], edge[e, 2]
            @test isapprox(ntimes[c] - ntimes[p], elen[e]; atol=1e-10)
        end
        # Extension hook functions exported
        @test isdefined(PhyloInference, :to_phylodynamics_tree)
        @test isdefined(PhyloInference, :to_dated_tree)
        @test isdefined(PhyloInference, :from_phylodynamics_tree)
        @test isdefined(PhyloInference, :StructuredCoalescentPrior)
        @test isdefined(PhyloInference, :gpu_contract_child!)
    end
end
