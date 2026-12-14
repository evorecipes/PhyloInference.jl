# ==============================================================================
# src/trees/newick.jl
# Standard & Extended Newick (BEAST / FigTree / ReMASTER `[&key=val,...]`)
# parser and serializer, plus BEAST-compatible NEXUS `.trees` I/O.
# ==============================================================================

mutable struct _NewickNode
    label::String
    branch_length::Float64
    metadata::Dict{String, Any}
    children::Vector{_NewickNode}
end

function _parse_newick_metadata(meta_str::AbstractString)
    d = Dict{String, Any}()
    s = strip(meta_str)
    startswith(s, "[") && (s = s[2:end])
    endswith(s, "]") && (s = s[1:(end-1)])
    s = strip(s)
    startswith(s, "&") && (s = s[2:end])
    isempty(s) && return d
    for m in eachmatch(r"([A-Za-z0-9_.-]+)\s*=\s*(\"[^\"]*\"|\{[^\}]*\}|[^,\]]+)", s)
        k = String(m.captures[1])
        raw = strip(m.captures[2])
        if startswith(raw, "\"") && endswith(raw, "\"")
            d[k] = String(raw[2:(end-1)])
        else
            fv = tryparse(Float64, raw)
            d[k] = fv === nothing ? String(raw) : fv
        end
    end
    return d
end

function _parse_newick_ast(newick_str::AbstractString)
    s = strip(String(newick_str))
    isempty(s) && error("Empty Newick string")
    if startswith(lowercase(s), "tree ")
        eq_idx = findfirst('=', s)
        eq_idx !== nothing && (s = strip(s[(eq_idx + 1):end]))
    end
    endswith(s, ";") || error("Malformed Newick: missing terminating ';'")
    s = strip(s[1:(end - 1)])
    isempty(s) && error("Empty Newick string")

    chars = collect(s)
    n = length(chars)
    pos = Ref(1)

    function skip_ws()
        while pos[] <= n && isspace(chars[pos[]])
            pos[] += 1
        end
    end

    function read_meta!(dict::Dict{String, Any})
        skip_ws()
        while pos[] <= n && chars[pos[]] == '['
            st = pos[]
            depth = 0
            while pos[] <= n
                ch = chars[pos[]]
                if ch == '['
                    depth += 1
                elseif ch == ']'
                    depth -= 1
                    if depth == 0
                        pos[] += 1
                        break
                    end
                end
                pos[] += 1
            end
            depth == 0 || error("Malformed Newick: unclosed '[' comment near position $st")
            en = pos[] - 1
            merge!(dict, _parse_newick_metadata(String(chars[st:en])))
            skip_ws()
        end
    end

    function read_token()
        skip_ws()
        buf = Char[]
        if pos[] <= n && (chars[pos[]] == '\'' || chars[pos[]] == '"')
            q = chars[pos[]]
            pos[] += 1
            closed = false
            while pos[] <= n
                if chars[pos[]] == q
                    if pos[] < n && chars[pos[] + 1] == q
                        # Escaped quote '' inside '...'
                        push!(buf, q)
                        pos[] += 2
                    else
                        pos[] += 1
                        closed = true
                        break
                    end
                else
                    push!(buf, chars[pos[]])
                    pos[] += 1
                end
            end
            closed || error("Malformed Newick: unclosed quoted label")
            return String(buf)
        end
        while pos[] <= n && !(chars[pos[]] in ('(', ')', ',', ':', '[', ';'))
            push!(buf, chars[pos[]])
            pos[] += 1
        end
        return strip(String(buf))
    end

    function parse_subtree()::_NewickNode
        skip_ws()
        # Allow leading [&R] / [&U] annotation before subtree
        lead_meta = Dict{String, Any}()
        read_meta!(lead_meta)
        children = _NewickNode[]
        if pos[] <= n && chars[pos[]] == '('
            pos[] += 1
            while true
                push!(children, parse_subtree())
                skip_ws()
                if pos[] <= n && chars[pos[]] == ','
                    pos[] += 1
                elseif pos[] <= n && chars[pos[]] == ')'
                    pos[] += 1
                    break
                else
                    error("Malformed Newick near position $(pos[])")
                end
            end
        end
        lbl = read_token()
        meta = lead_meta
        read_meta!(meta)
        bl = 0.0
        skip_ws()
        if pos[] <= n && chars[pos[]] == ':'
            pos[] += 1
            read_meta!(meta)
            num_str = read_token()
            isempty(num_str) && error("Malformed Newick: missing branch length after ':' near position $(pos[])")
            bl = parse(Float64, num_str)
            read_meta!(meta)
        end
        return _NewickNode(lbl, bl, meta, children)
    end

    ast = parse_subtree()
    skip_ws()
    pos[] > n || error("Malformed Newick: unexpected trailing characters near position $(pos[])")
    return ast
end

# Collapse degree-1 singleton nodes in AST while summing branch lengths
function _collapse_ast_singletons(node::_NewickNode)::_NewickNode
    if isempty(node.children)
        return node
    end
    new_children = _NewickNode[]
    for c in node.children
        cc = _collapse_ast_singletons(c)
        while length(cc.children) == 1
            grandchild = cc.children[1]
            grandchild = _NewickNode(
                grandchild.label,
                grandchild.branch_length + cc.branch_length,
                merge(cc.metadata, grandchild.metadata),
                grandchild.children
            )
            cc = grandchild
        end
        push!(new_children, cc)
    end
    return _NewickNode(node.label, node.branch_length, node.metadata, new_children)
end

"""
    read_newick(newick_str::AbstractString; rooted::Bool = false,
                tip_dates::Union{Nothing, Dict{String, Float64}, AbstractVector{<:Real}} = nothing,
                min_branch_length::Float64 = 1e-8)

Parse a Newick (or extended BEAST/ReMASTER Newick) string into an
[`UnrootedTree`](@ref) (when `rooted=false`) or [`TimeTree`](@ref) (when `rooted=true`).
"""
struct _AutoPhyloInferenceTree <: AbstractPhyloTree end

"""
    read_newick(::Type{UnrootedTree}, newick_str; min_branch_length = 1e-8) -> UnrootedTree
    read_newick(::Type{TimeTree}, newick_str; tip_dates = nothing, min_branch_length = 1e-8) -> TimeTree
    read_newick(newick_str; rooted = false, tip_dates = nothing, min_branch_length = 1e-8)

Parse a Newick (or extended BEAST/ReMASTER Newick) string into an
[`UnrootedTree`](@ref) or [`TimeTree`](@ref).
"""
function _parse_phylo_newick(
    newick_str::AbstractString;
    rooted::Bool = false,
    tip_dates::Union{Nothing, Dict{String, Float64}, AbstractVector{<:Real}} = nothing,
    min_branch_length::Float64 = 1e-8
)
    ast = _collapse_ast_singletons(_parse_newick_ast(newick_str))
    while length(ast.children) == 1
        ast = ast.children[1]
    end

    # If rooted and root has > 2 children (e.g. trifurcating Newick), binarize root cleanly
    if rooted && length(ast.children) > 2
        while length(ast.children) > 2
            c1 = pop!(ast.children)
            c2 = pop!(ast.children)
            merged = _NewickNode("", min_branch_length, Dict{String, Any}(), [c1, c2])
            push!(ast.children, merged)
        end
    end

    leaves = _NewickNode[]
    internals = _NewickNode[]
    function collect_ast(nd::_NewickNode)
        if isempty(nd.children)
            push!(leaves, nd)
        else
            push!(internals, nd)
            for c in nd.children
                collect_ast(c)
            end
        end
    end
    collect_ast(ast)

    nt = length(leaves)
    ni = length(internals)
    ntot = nt + ni

    id_map = IdDict{_NewickNode, Int}()
    labels = Vector{String}(undef, nt)
    for (i, lf) in enumerate(leaves)
        id_map[lf] = i
        labels[i] = isempty(lf.label) ? "tip_$i" : lf.label
    end
    for (j, nd) in enumerate(internals)
        id_map[nd] = nt + j
    end

    parent = zeros(Int, ntot)
    children = [Int[] for _ in 1:ntot]
    bl = zeros(Float64, ntot)
    meta = [Dict{String, Any}() for _ in 1:ntot]

    for (i, lf) in enumerate(leaves)
        meta[i] = copy(lf.metadata)
    end
    for (j, nd) in enumerate(internals)
        meta[nt + j] = copy(nd.metadata)
    end

    function wire(nd::_NewickNode)
        p = id_map[nd]
        for c in nd.children
            cid = id_map[c]
            parent[cid] = p
            push!(children[p], cid)
            bl[cid] = max(c.branch_length, min_branch_length)
            wire(c)
        end
    end
    wire(ast)

    if !rooted
        return UnrootedTree(nt, ni, labels, parent, children, bl, trues(ntot))
    end

    # Compute distance from root to every node
    root = nt + 1
    dist_from_root = zeros(Float64, ntot)
    stack = [root]
    while !isempty(stack)
        u = pop!(stack)
        for c in children[u]
            dist_from_root[c] = dist_from_root[u] + bl[c]
            push!(stack, c)
        end
    end

    max_dist = maximum(dist_from_root[1:nt])
    heights = [max(0.0, max_dist - dist_from_root[u]) for u in 1:ntot]

    # Determine tip dates
    tdates = zeros(Float64, nt)
    if tip_dates === nothing
        # Check metadata "time" if present on all tips; otherwise infer from root distances
        if all(i -> haskey(meta[i], "time") && meta[i]["time"] isa Real, 1:nt)
            for i in 1:nt
                tdates[i] = Float64(meta[i]["time"])
            end
        else
            for i in 1:nt
                tdates[i] = dist_from_root[i]
            end
        end
    elseif tip_dates isa Dict{String, Float64}
        for i in 1:nt
            tdates[i] = get(tip_dates, labels[i], 0.0)
        end
    else
        length(tip_dates) == nt || error("tip_dates length ($(length(tip_dates))) != ntips ($nt)")
        tdates .= Float64.(tip_dates)
    end

    max_td = maximum(tdates)
    # Snap tip heights to exact (max_td - tip_dates) and enforce parent > child heights
    for i in 1:nt
        heights[i] = max_td - tdates[i]
    end
    # Postorder enforcement of strictly positive internal branch lengths
    function enforce_heights(u::Int)
        for c in children[u]
            enforce_heights(c)
        end
        if u > nt
            max_ch = maximum(heights[c] for c in children[u])
            if heights[u] <= max_ch + min_branch_length
                heights[u] = max_ch + min_branch_length
            end
        end
    end
    enforce_heights(root)

    tt = TimeTree(nt, ni, labels, parent, children, tdates, max_td, heights, bl, meta, trues(ntot))
    sync_branch_lengths!(tt)
    return tt
end

function read_newick(
    ::Type{UnrootedTree},
    newick_str::AbstractString;
    min_branch_length::Float64 = 1e-8
)::UnrootedTree
    return _parse_phylo_newick(newick_str; rooted = false, min_branch_length = min_branch_length)::UnrootedTree
end

function read_newick(
    ::Type{TimeTree},
    newick_str::AbstractString;
    tip_dates::Union{Nothing, Dict{String, Float64}, AbstractVector{<:Real}} = nothing,
    min_branch_length::Float64 = 1e-8
)::TimeTree
    return _parse_phylo_newick(newick_str; rooted = true, tip_dates = tip_dates, min_branch_length = min_branch_length)::TimeTree
end

function read_newick(
    ::Type{_AutoPhyloInferenceTree},
    newick_str::AbstractString;
    rooted::Bool = false,
    tip_dates::Union{Nothing, Dict{String, Float64}, AbstractVector{<:Real}} = nothing,
    min_branch_length::Float64 = 1e-8
)
    return _parse_phylo_newick(newick_str; rooted = rooted, tip_dates = tip_dates, min_branch_length = min_branch_length)
end

"""
    write_newick(tree::Union{UnrootedTree, TimeTree}; include_metadata::Bool = false, digits::Int = 8) -> String

Serialize a tree to a standard (or extended metadata-annotated) Newick string.
"""
function write_newick(tree::_NativePhyloTree; include_metadata::Bool = false, digits::Int = 8)
    r = root_node(tree)
    fmt_num(x) = string(round(x; digits=digits))

    function fmt_meta(u::Int)
        if include_metadata && tree isa TimeTree && !isempty(tree.node_metadata[u])
            parts = String[]
            for (k, v) in sort!(collect(tree.node_metadata[u]); by=first)
                if v isa AbstractString
                    push!(parts, "$(k)=\"$(v)\"")
                else
                    push!(parts, "$(k)=$(v)")
                end
            end
            return "[&" * join(parts, ",") * "]"
        end
        return ""
    end

    function fmt(u::Int, is_r::Bool)::String
        m = fmt_meta(u)
        body = if u <= tree.ntips
            tree.tip_labels[u] * m
        else
            subs = [fmt(c, false) for c in tree.children[u]]
            "(" * join(subs, ",") * ")" * m
        end
        return is_r ? body : body * ":" * fmt_num(tree.branch_length[u])
    end

    return fmt(r, true) * ";"
end

"""
    write_nexus_trees(path::AbstractString, trees::AbstractVector{<:AbstractPhyloTree};
                      state_ids::Union{Nothing, AbstractVector{Int}} = nothing)

Write a posterior sample of trees in BEAST/FigTree-compatible NEXUS `.trees` format.
"""
function write_nexus_trees(
    path::AbstractString,
    trees::AbstractVector{<:AbstractPhyloTree};
    state_ids::Union{Nothing, AbstractVector{Int}} = nothing,
    include_metadata::Bool = false
)
    isempty(trees) && error("Cannot write empty tree list")
    taxa = trees[1].tip_labels
    open(path, "w") do io
        println(io, "#NEXUS")
        println(io, "Begin taxa;")
        println(io, "\tDimensions ntax=$(length(taxa));")
        println(io, "\tTaxlabels")
        for t in taxa
            println(io, "\t\t", t)
        end
        println(io, "\t;")
        println(io, "End;")
        println(io, "Begin trees;")
        println(io, "\tTranslate")
        for (i, t) in enumerate(taxa)
            sep = i == length(taxa) ? "" : ","
            println(io, "\t\t$i $t$sep")
        end
        println(io, "\t;")
        for (k, tr) in enumerate(trees)
            sid = state_ids === nothing ? k : state_ids[k]
            # Write Newick using numeric tip IDs matching Translate block
            nwk = _write_translated_newick(tr; include_metadata=include_metadata)
            println(io, "tree STATE_$sid = [&R] $nwk")
        end
        println(io, "End;")
    end
    return path
end

function _write_translated_newick(tree::AbstractPhyloTree; include_metadata::Bool = false, digits::Int = 8)
    r = root_node(tree)
    fmt_num(x) = string(round(x; digits=digits))
    function fmt(u::Int, is_r::Bool)::String
        body = if u <= tree.ntips
            string(u)
        else
            "(" * join([fmt(c, false) for c in tree.children[u]], ",") * ")"
        end
        return is_r ? body : body * ":" * fmt_num(tree.branch_length[u])
    end
    return fmt(r, true) * ";"
end

function _apply_translate!(node::_NewickNode, trans::Dict{String, String})
    if isempty(node.children) && haskey(trans, node.label)
        node.label = trans[node.label]
    end
    for c in node.children
        _apply_translate!(c, trans)
    end
    return node
end

"""
    parse_nexus_trees(str::AbstractString; rooted::Bool = true,
                      tip_dates = nothing, min_branch_length::Float64 = 1e-8) -> Vector{AbstractPhyloTree}

Parse one or more trees from a NEXUS `TREES` block (supporting optional `TRANSLATE`
tables, `TREE [*] name = [&R|&U] ...`, quoted labels, and nested `[&...]` comments).
"""
function parse_nexus_trees(
    str::AbstractString;
    rooted::Bool = true,
    tip_dates = nothing,
    min_branch_length::Float64 = 1e-8
)::Vector{AbstractPhyloTree}
    # Extract TREES block
    m_blk = match(r"(?is)\bbegin\s+trees\s*;(.*?)\bend\s*;"s, str)
    blk = m_blk === nothing ? String(str) : String(m_blk.captures[1])

    # Parse optional TRANSLATE block
    trans = Dict{String, String}()
    m_tr = match(r"(?is)\btranslate\b(.*?);"s, blk)
    if m_tr !== nothing
        tr_body = m_tr.captures[1]
        for entry in split(tr_body, ',')
            e = strip(entry)
            isempty(e) && continue
            m_kv = match(r"^(\S+)\s+(?:'((?:''|[^'])+)'|(\S+))$", e)
            if m_kv !== nothing
                k = String(m_kv.captures[1])
                v = m_kv.captures[2] !== nothing ? replace(String(m_kv.captures[2]), "''" => "'") : String(m_kv.captures[3])
                trans[k] = v
            end
        end
    end

    # Match every `tree [*] name = ... ;` statement
    out = AbstractPhyloTree[]
    for m in eachmatch(r"(?im)^\s*tree\s+(?:\*\s+)?(?:'[^']+'|\S+)\s*=\s*(.+?;)\s*$", blk)
        raw_nwk = strip(String(m.captures[1]))
        # Use AST with TRANSLATE substitution if present
        if isempty(trans)
            tr = _parse_phylo_newick(raw_nwk; rooted = rooted, tip_dates = tip_dates, min_branch_length = min_branch_length)
            push!(out, tr)
        else
            ast = _collapse_ast_singletons(_parse_newick_ast(raw_nwk))
            _apply_translate!(ast, trans)
            # Re-serialize cleanly or build directly
            function _ast_to_nwk(nd::_NewickNode, is_r::Bool)::String
                lbl = if isempty(nd.label)
                    ""
                elseif occursin(r"[\s(),:;\[\]']", nd.label)
                    "'" * replace(nd.label, "'" => "''") * "'"
                else
                    nd.label
                end
                body = isempty(nd.children) ? lbl : "(" * join([_ast_to_nwk(c, false) for c in nd.children], ",") * ")" * lbl
                return is_r ? (body * ";") : (body * ":" * string(nd.branch_length))
            end
            tr = _parse_phylo_newick(_ast_to_nwk(ast, true); rooted = rooted, tip_dates = tip_dates, min_branch_length = min_branch_length)
            push!(out, tr)
        end
    end
    isempty(out) && error("No TREE entries found in NEXUS TREES block")
    return out
end

read_nexus_trees(path::AbstractString; rooted::Bool = true, tip_dates = nothing, min_branch_length::Float64 = 1e-8) =
    parse_nexus_trees(read(path, String); rooted = rooted, tip_dates = tip_dates, min_branch_length = min_branch_length)
