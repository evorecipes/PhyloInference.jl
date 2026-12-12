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
    include("test_site_repeats.jl")
    include("test_directional_local.jl")
    include("test_sparse_init.jl")
    include("test_lorentz_spr.jl")
    include("test_g13_optimizations.jl")
    include("test_h14_experiments.jl")
    include("test_i15_experiments.jl")
    include("test_j15_experiments.jl")
    include("test_k15_experiments.jl")
    include("test_l15_experiments.jl")
end
