using Test
using PhyloInference

@testset "PhyloInference.jl" begin
    include("test_okf_wiki.jl")
    include("test_phase1.jl")
    include("test_phase2.jl")
    include("test_phase3.jl")
    include("test_phase4.jl")
    include("test_phase5.jl")
    include("test_phase6.jl")
    include("test_structured_coalescent.jl")
    include("test_beagle_and_threading.jl")
    include("test_bactrian.jl")
    include("test_collapsed_coalescent.jl")
    include("test_locally_balanced.jl")
    include("test_nrpt.jl")
    include("test_ccd_sbn.jl")
end
