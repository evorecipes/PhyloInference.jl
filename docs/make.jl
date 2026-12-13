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

# Copy Quarto-rendered self-contained HTML vignettes into build/vignettes/ so
# they are published on gh-pages alongside the Documenter.jl reference site.
vig_root = joinpath(@__DIR__, "..", "vignettes")
if isdir(vig_root)
    dst = joinpath(@__DIR__, "build", "vignettes")
    mkpath(dst)
    for entry in sort(readdir(vig_root))
        sub = joinpath(vig_root, entry)
        isdir(sub) || continue
        html_src = joinpath(sub, entry * ".html")
        if isfile(html_src)
            cp(html_src, joinpath(dst, entry * ".html"); force = true)
        end
    end
end

deploydocs(;
    repo = "github.com/evorecipes/PhyloInference.jl.git",
    devbranch = "main",
)
