# ==============================================================================
# src/dag/dsl.jl
# RevBayes-inspired `@phylomodel` declarative graphical model macro.
# Supports:
#   x ~ Dist(...)             # Stochastic node
#   x ~ Dist(...) => init_val # Stochastic node with explicit initial value
#   y := f(x, ...)            # Deterministic node (auto-infers DAG parents)
#   c <- val                  # Constant node
#   clamp!(seq, alignment)    # Clamp observed data onto a stochastic node
# ==============================================================================

function _collect_symbols(ex, out::Set{Symbol})
    if ex isa Symbol
        push!(out, ex)
    elseif ex isa Expr
        if ex.head == :call
            # Skip function name (ex.args[1]), inspect arguments
            for a in ex.args[2:end]
                _collect_symbols(a, out)
            end
        elseif ex.head == :kw
            # Keyword argument `key = val`: inspect `val` only
            _collect_symbols(ex.args[2], out)
        elseif ex.head == :tuple
            for a in ex.args
                if a isa Expr && a.head == :(=)
                    _collect_symbols(a.args[2], out)
                else
                    _collect_symbols(a, out)
                end
            end
        elseif ex.head == :parameters
            for a in ex.args
                _collect_symbols(a, out)
            end
        elseif ex.head == :.
            # Field access `a.b`: only `a` is a variable symbol
            _collect_symbols(ex.args[1], out)
        else
            for a in ex.args
                _collect_symbols(a, out)
            end
        end
    end
    return out
end

function _rewrite_dag_refs(ex, dag_sym::Symbol, defined::Set{Symbol})
    if ex isa Symbol
        return (ex in defined) ? :($dag_sym[$(QuoteNode(ex))]) : ex
    elseif ex isa Expr
        if ex.head == :call
            new_args = Any[ex.args[1]]
            for a in ex.args[2:end]
                push!(new_args, _rewrite_dag_refs(a, dag_sym, defined))
            end
            return Expr(:call, new_args...)
        elseif ex.head == :kw
            return Expr(:kw, ex.args[1], _rewrite_dag_refs(ex.args[2], dag_sym, defined))
        elseif ex.head == :tuple
            return Expr(:tuple, [
                (a isa Expr && a.head == :(=)) ? Expr(:(=), a.args[1], _rewrite_dag_refs(a.args[2], dag_sym, defined)) :
                _rewrite_dag_refs(a, dag_sym, defined)
                for a in ex.args
            ]...)
        elseif ex.head == :.
            return Expr(:., _rewrite_dag_refs(ex.args[1], dag_sym, defined), ex.args[2])
        else
            return Expr(ex.head, [_rewrite_dag_refs(a, dag_sym, defined) for a in ex.args]...)
        end
    end
    return ex
end

"""
    @phylomodel begin ... end

RevBayes-inspired declarative macro that compiles a block of graphical model
statements into a [`ModelDAG`](@ref):

- `x ~ Dist(...)` — stochastic parameter node (auto-initialized from prior)
- `x ~ (Dist(...) => init_val)` — stochastic node with explicit initial value (e.g., starting tree)
- `y := expr` — deterministic transformation node (automatically tracks parent dependencies)
- `c <- expr` — constant node
- `clamp!(node, data)` — bind observed alignment or trait data to a stochastic node
"""
macro phylomodel(block)
    block isa Expr && block.head == :block || error("@phylomodel expects a `begin ... end` block")
    dag_sym = gensym(:dag)
    defined = Set{Symbol}()
    stmts = Any[:($dag_sym = $(@__MODULE__).ModelDAG())]

    for raw_stmt in block.args
        raw_stmt isa LineNumberNode && continue
        if raw_stmt isa Expr && raw_stmt.head == :call && raw_stmt.args[1] == :(~)
            lhs = raw_stmt.args[2]
            lhs isa Symbol || error("Left-hand side of `~` must be a variable name, got $lhs")
            rhs = raw_stmt.args[3]
            init_ex = :(nothing)
            dist_ex = rhs
            # Support `x ~ (Dist(...) => init_val)` or `x ~ Dist(...) => init_val`
            if rhs isa Expr && rhs.head == :call && rhs.args[1] == :(=>)
                dist_ex = rhs.args[2]
                init_ex = rhs.args[3]
            end
            refs = _collect_symbols(dist_ex, Set{Symbol}())
            parents = Symbol[s for s in refs if s in defined]
            dag_arg = gensym(:dag_arg)
            rewritten = _rewrite_dag_refs(dist_ex, dag_arg, defined)
            push!(stmts, :(
                $(@__MODULE__).add_stochastic!(
                    $dag_sym,
                    $(QuoteNode(lhs)),
                    $(parents),
                    $(esc(:($dag_arg -> $rewritten)));
                    init = $(esc(init_ex))
                )
            ))
            push!(defined, lhs)

        elseif raw_stmt isa Expr && raw_stmt.head == :(:=)
            lhs = raw_stmt.args[1]
            lhs isa Symbol || error("Left-hand side of `:=` must be a variable name, got $lhs")
            rhs = raw_stmt.args[2]
            refs = _collect_symbols(rhs, Set{Symbol}())
            parents = Symbol[s for s in refs if s in defined]
            dag_arg = gensym(:dag_arg)
            rewritten = _rewrite_dag_refs(rhs, dag_arg, defined)
            push!(stmts, :(
                $(@__MODULE__).add_deterministic!(
                    $dag_sym,
                    $(QuoteNode(lhs)),
                    $(parents),
                    $(esc(:($dag_arg -> $rewritten)))
                )
            ))
            push!(defined, lhs)

        elseif (raw_stmt isa Expr && raw_stmt.head == :(<--)) ||
               (raw_stmt isa Expr && raw_stmt.head == :call && raw_stmt.args[1] == :←)
            lhs = raw_stmt.head == :call ? raw_stmt.args[2] : raw_stmt.args[1]
            rhs = raw_stmt.head == :call ? raw_stmt.args[3] : raw_stmt.args[2]
            lhs isa Symbol || error("Left-hand side of constant assignment must be a variable name, got $lhs")
            push!(stmts, :($(@__MODULE__).add_constant!($dag_sym, $(QuoteNode(lhs)), $(esc(rhs)))))
            push!(defined, lhs)

        elseif raw_stmt isa Expr && raw_stmt.head == :call && raw_stmt.args[1] == :(<) &&
               length(raw_stmt.args) == 3 && raw_stmt.args[3] isa Expr &&
               raw_stmt.args[3].head == :call && raw_stmt.args[3].args[1] == :(-) &&
               length(raw_stmt.args[3].args) == 2
            # RevBayes-style `c <- val` (parsed by Julia as `c < (-val)`)
            lhs = raw_stmt.args[2]
            rhs = raw_stmt.args[3].args[2]
            lhs isa Symbol || error("Left-hand side of `<-` must be a variable name, got $lhs")
            push!(stmts, :($(@__MODULE__).add_constant!($dag_sym, $(QuoteNode(lhs)), $(esc(rhs)))))
            push!(defined, lhs)

        elseif raw_stmt isa Expr && raw_stmt.head == :(=)
            # Also accept `c = val` as constant assignment inside @phylomodel
            lhs = raw_stmt.args[1]
            rhs = raw_stmt.args[2]
            lhs isa Symbol || error("Left-hand side of `=` must be a variable name, got $lhs")
            push!(stmts, :($(@__MODULE__).add_constant!($dag_sym, $(QuoteNode(lhs)), $(esc(rhs)))))
            push!(defined, lhs)

        elseif raw_stmt isa Expr && raw_stmt.head == :call && raw_stmt.args[1] == :(clamp!)
            length(raw_stmt.args) == 3 || error("clamp!(node, data) takes 2 arguments inside @phylomodel")
            node_sym = raw_stmt.args[2]
            node_sym isa Symbol || error("First argument of clamp! must be a model node symbol")
            data_ex = raw_stmt.args[3]
            push!(stmts, :(Base.clamp!($dag_sym, $(QuoteNode(node_sym)), $(esc(data_ex)))))
        else
            error("Unsupported statement inside @phylomodel: $raw_stmt")
        end
    end

    push!(stmts, :($(@__MODULE__).evaluate!($dag_sym; force_full=true)))
    push!(stmts, :($dag_sym))
    return Expr(:block, stmts...)
end
