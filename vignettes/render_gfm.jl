#!/usr/bin/env julia
# Execute every `{julia}` code block in every `vignettes/*/*.qmd` file in a fresh
# module sandbox and write the rendered GitHub-Flavored Markdown (`.md`) companion.
# Exits non-zero if any vignette code block throws an error.

using Printf

const VIGNETTES_DIR = @__DIR__

function render_qmd_to_gfm(qmd_path::String)
    md_path = replace(qmd_path, r"\.qmd$" => ".md")
    lines = readlines(qmd_path)
    out = String[]

    # Parse YAML frontmatter to extract title/author for GFM header
    i = 1
    title = ""
    author = ""
    if !isempty(lines) && strip(lines[1]) == "---"
        i = 2
        while i <= length(lines) && strip(lines[i]) != "---"
            m_t = match(r"^title:\s*\"?(.*?)\"?\s*$", lines[i])
            m_a = match(r"^author:\s*\"?(.*?)\"?\s*$", lines[i])
            m_t !== nothing && (title = m_t.captures[1])
            m_a !== nothing && (author = m_a.captures[1])
            i += 1
        end
        i += 1 # skip closing ---
    end

    if !isempty(title)
        push!(out, "# $title")
        if !isempty(author)
            push!(out, author)
        end
        push!(out, "")
    end

    # Fresh sandbox module per vignette
    mod = Module(gensym(:VignetteSandbox))

    while i <= length(lines)
        line = lines[i]
        if startswith(line, "```{julia}")
            code_lines = String[]
            i += 1
            while i <= length(lines) && strip(lines[i]) != "```"
                push!(code_lines, lines[i])
                i += 1
            end
            i += 1 # skip closing ```
            code_str = join(code_lines, "\n")

            push!(out, "``` julia")
            append!(out, code_lines)
            push!(out, "```")

            # Execute cell and capture stdout
            old_stdout = stdout
            rd, wr = redirect_stdout()
            err = nothing
            val = nothing
            try
                expr = Meta.parseall(code_str)
                val = Core.eval(mod, expr)
            catch e
                err = e
            finally
                redirect_stdout(old_stdout)
                close(wr)
            end
            captured = read(rd, String)
            close(rd)
            if err !== nothing
                println(stderr, "ERROR in $qmd_path:\n$code_str\n")
                throw(err)
            end

            stripped_out = rstrip(captured)
            if !isempty(stripped_out)
                push!(out, "")
                push!(out, "```")
                push!(out, stripped_out)
                push!(out, "```")
            end
        else
            push!(out, line)
            i += 1
        end
    end

    open(md_path, "w") do io
        for l in out
            println(io, l)
        end
    end
    return md_path
end

function main()
    qmds = String[]
    for entry in sort(readdir(VIGNETTES_DIR))
        sub = joinpath(VIGNETTES_DIR, entry)
        isdir(sub) || continue
        for f in sort(readdir(sub))
            endswith(f, ".qmd") && push!(qmds, joinpath(sub, f))
        end
    end
    @printf("Rendering %d Quarto vignettes to GFM Markdown...\n", length(qmds))
    for q in qmds
        t0 = time_ns()
        md = render_qmd_to_gfm(q)
        el = (time_ns() - t0) / 1e9
        @printf("  ✓ %-60s (%.2fs)\n", relpath(md, VIGNETTES_DIR), el)
    end
    println("All vignettes executed and rendered cleanly!")
end

main()
