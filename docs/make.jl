using Documenter
using PhyloInference

DocMeta.setdocmeta!(PhyloInference, :DocTestSetup, :(using PhyloInference); recursive = true)

makedocs(;
    sitename = "PhyloInference.jl",
    modules = [PhyloInference],
    warnonly = [:missing_docs],
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://evorecipes.github.io/PhyloInference.jl/",
        size_threshold_ignore = ["api.md"],
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "Graphical Model DSL" => "dsl.md",
        "Models & Backends" => "models.md",
        "Inference & Samplers" => "inference.md",
        "Phylodynamics" => "phylodynamics.md",
        "Phylogeography" => "phylogeography.md",
        "Vignettes" => "vignettes.md",
        "API Reference" => "api.md",
    ],
)

deploydocs(;
    repo = "github.com/evorecipes/PhyloInference.jl.git",
    devbranch = "main",
)
