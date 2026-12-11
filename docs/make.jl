using Documenter
using PhyloInference

makedocs(
    sitename = "PhyloInference.jl",
    modules = [PhyloInference],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://epirecip.es/PhyloInference.jl/",
    ),
    pages = [
        "Home" => "index.md",
        "Tutorials & DSL" => "tutorials.md",
        "Phylodynamics.jl Integration" => "phylodynamics.md",
        "API Reference" => "api.md",
    ],
    checkdocs = :none,
)
