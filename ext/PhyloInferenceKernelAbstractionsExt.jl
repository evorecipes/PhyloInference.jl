# ==============================================================================
# ext/PhyloInferenceKernelAbstractionsExt.jl
# Weak-dependency GPU/accelerator pruning kernel extension powered by
# KernelAbstractions.jl (portable across CPU, CUDA, Metal, AMDGPU, oneAPI).
# ==============================================================================

module PhyloInferenceKernelAbstractionsExt

using PhyloInference
using KernelAbstractions

@kernel function _ka_contract_child_kernel!(msg, @Const(P), @Const(child_p), ns::Int)
    p, c = @index(Global, NTuple)
    @inbounds for i in 1:ns
        acc = zero(eltype(msg))
        for j in 1:ns
            acc += P[i, j, c] * child_p[j, p, c]
        end
        msg[i, p, c] = acc
    end
end

"""
    gpu_contract_child!(msg, P, child_p)

Portable KernelAbstractions.jl contraction kernel evaluating
`msg[i, p, c] = sum_j P[i, j, c] * child_p[j, p, c]` across `(npatterns, ncats)`
on any `KernelAbstractions` device array (CUDA, Metal, AMDGPU, or CPU).
"""
function PhyloInference.gpu_contract_child!(msg, P, child_p)
    ns, np, nc = size(msg)
    backend = KernelAbstractions.get_backend(msg)
    kern = _ka_contract_child_kernel!(backend)
    kern(msg, P, child_p, ns; ndrange = (np, nc))
    KernelAbstractions.synchronize(backend)
    return msg
end

end # module PhyloInferenceKernelAbstractionsExt
