#!/usr/bin/env julia
# Deterministic OKF v0.3 conformance validator for lab/wiki
# Checks:
# 1. Bundle-root index.md has valid YAML frontmatter with okf_version: "0.3"
# 2. Subdirectory index.md files have NO frontmatter (OKF v0.3 §8)
# 3. log.md files have NO frontmatter and use ISO 8601 YYYY-MM-DD headings newest-first (§9)
# 4. All concept .md files have valid YAML frontmatter delimiters, non-empty `type`, no duplicate top-level keys,
#    valid RFC 3339 timestamps where present, no [[wikilinks]], and valid internal relative links.

using Dates

const RESERVED_NAMES = Set(["index.md", "log.md"])
const RFC3339_RE = r"^\"?\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(?:\.\d+)?(Z|[+-]\d{2}:\d{2}))?\"?$"

function extract_frontmatter(lines::Vector{String})
    isempty(lines) && return (false, String[], 1)
    if strip(lines[1]) != "---"
        return (false, String[], 1)
    end
    for i in 2:length(lines)
        if strip(lines[i]) == "---"
            return (true, lines[2:(i-1)], i + 1)
        end
    end
    return (false, String[], 1)
end

function parse_top_keys(fm_lines::Vector{String})
    keys_seen = Dict{String, String}()
    duplicates = String[]
    for line in fm_lines
        isempty(strip(line)) && continue
        startswith(strip(line), "#") && continue
        # Top-level key (no leading whitespace)
        if !startswith(line, " ") && !startswith(line, "\t") && occursin(":", line)
            idx = findfirst(':', line)
            k = strip(line[1:(idx-1)])
            v = strip(line[(idx+1):end])
            if haskey(keys_seen, k)
                push!(duplicates, k)
            else
                keys_seen[k] = v
            end
        end
    end
    return keys_seen, duplicates
end

function validate_okf_bundle(bundle_root::AbstractString)
    errors = String[]
    warnings = String[]
    concepts = String[]

    root_abs = abspath(bundle_root)
    if !isdir(root_abs)
        push!(errors, "Bundle root does not exist: $root_abs")
        return (ok=false, errors=errors, warnings=warnings, concepts=concepts)
    end

    root_index = joinpath(root_abs, "index.md")
    if !isfile(root_index)
        push!(warnings, "Missing bundle-root index.md")
    end

    for (dir, _, files) in walkdir(root_abs)
        rel_dir = relpath(dir, root_abs)
        # Skip hidden directories (§3.2)
        if any(p -> startswith(p, ".") && p != ".", splitpath(rel_dir))
            continue
        end
        for fname in files
            startswith(fname, ".") && continue
            endswith(fname, ".md") || continue
            fpath = joinpath(dir, fname)
            rel_path = relpath(fpath, root_abs)
            lines = readlines(fpath)
            has_fm, fm_lines, body_start = extract_frontmatter(lines)

            if fname == "index.md"
                if dir == root_abs
                    if has_fm
                        keys_seen, dups = parse_top_keys(fm_lines)
                        !isempty(dups) && push!(errors, "$rel_path: duplicate frontmatter keys: $(join(dups, ", "))")
                        if get(keys_seen, "okf_version", "") != "\"0.3\""
                            push!(errors, "$rel_path: okf_version must be quoted \"0.3\", got $(get(keys_seen, "okf_version", "<missing>"))")
                        end
                    end
                else
                    if has_fm
                        push!(errors, "$rel_path: subdirectory index.md MUST NOT have frontmatter (OKF v0.3 §8)")
                    end
                end
            elseif fname == "log.md"
                if has_fm
                    push!(errors, "$rel_path: log.md MUST NOT have frontmatter (OKF v0.3 §9)")
                end
                prev_date = nothing
                for line in lines
                    m = match(r"^##\s+(.+)$", line)
                    if m !== nothing
                        dstr = strip(m.captures[1])
                        dt = tryparse(Date, dstr, dateformat"yyyy-mm-dd")
                        if dt === nothing
                            push!(errors, "$rel_path: log date heading must be YYYY-MM-DD, got '$dstr'")
                        else
                            if prev_date !== nothing && dt > prev_date
                                push!(errors, "$rel_path: log dates must be newest-first ($dt after $prev_date)")
                            end
                            prev_date = dt
                        end
                    end
                end
            else
                if !has_fm
                    push!(warnings, "$rel_path: markdown file without frontmatter (skipped as non-concept)")
                    continue
                end
                keys_seen, dups = parse_top_keys(fm_lines)
                !isempty(dups) && push!(errors, "$rel_path: duplicate frontmatter keys: $(join(dups, ", "))")
                tval = get(keys_seen, "type", "")
                if isempty(tval)
                    push!(warnings, "$rel_path: frontmatter lacks non-empty `type` (not a concept)")
                    continue
                end
                push!(concepts, rel_path)
                # Check RFC 3339 timestamps inside frontmatter
                for line in fm_lines
                    for m in eachmatch(r"\b(?:at|stale_after|last_modified|from|to)\s*:\s*([^,\}\n]+)", line)
                        val = strip(m.captures[1])
                        if !isempty(val) && val != "null" && match(RFC3339_RE, val) === nothing
                            push!(errors, "$rel_path: invalid RFC 3339 timestamp '$val'")
                        end
                    end
                end
                # Check body for forbidden [[wikilinks]]
                body = join(lines[body_start:end], "\n")
                if occursin(r"\[\[[^\]]+\]\]", body)
                    push!(errors, "$rel_path: contains [[wikilinks]] which are not valid OKF v0.3 links (§6.1)")
                end
            end

            # Check in-bundle Markdown links resolve inside bundle root (and exist)
            body = join(lines[body_start:end], "\n")
            for m in eachmatch(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)", body)
                target = m.captures[1]
                (startswith(target, "http://") || startswith(target, "https://") || startswith(target, "#") || startswith(target, "mailto:")) && continue
                clean_target = first(split(target, "#"))
                isempty(clean_target) && continue
                resolved = startswith(clean_target, "/") ? normpath(joinpath(root_abs, clean_target[2:end])) : normpath(joinpath(dir, clean_target))
                if !startswith(resolved, root_abs)
                    push!(errors, "$rel_path: link '$target' escapes bundle root")
                elseif !isfile(resolved) && !isdir(resolved)
                    push!(warnings, "$rel_path: unresolved internal link '$target'")
                end
            end
        end
    end

    return (ok=isempty(errors), errors=errors, warnings=warnings, concepts=concepts)
end

if abspath(PROGRAM_FILE) == @__FILE__
    target = isempty(ARGS) ? joinpath(@__DIR__, "..") : ARGS[1]
    res = validate_okf_bundle(target)
    println("OKF v0.3 Validation for: ", abspath(target))
    println("  Concepts found: ", length(res.concepts))
    for w in res.warnings
        println("  [WARN]  ", w)
    end
    for e in res.errors
        println("  [ERROR] ", e)
    end
    if res.ok
        println("  STATUS: CONFORMANT")
        exit(0)
    else
        println("  STATUS: NON-CONFORMANT")
        exit(1)
    end
end
