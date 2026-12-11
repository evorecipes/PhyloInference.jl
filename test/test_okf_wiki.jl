@testset "OKF v0.3 Knowledge Wiki Conformance" begin
    wiki_root = joinpath(@__DIR__, "..", "lab", "wiki")
    validator = joinpath(wiki_root, "references", "validate_okf.jl")
    @test isfile(validator)
    include(validator)
    res = validate_okf_bundle(wiki_root)
    @test res.ok
    @test isempty(res.errors)
    @test length(res.concepts) >= 3
end
