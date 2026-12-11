# ==============================================================================
# ext/PhyloInferenceBEAGLEExt.jl
# Weak-dependency package extension hook for any future BEAGLE.jl Julia package
# wrapping libhmsbeagle. Automatically bridges BEAGLE.jl's library path into
# PhyloInference.BeagleBackend!
# ==============================================================================

module PhyloInferenceBEAGLEExt

using PhyloInference
using BEAGLE

function _resolve_beagle_pkg_path()
    if isdefined(BEAGLE, :libhmsbeagle)
        return String(getfield(BEAGLE, :libhmsbeagle))
    elseif isdefined(BEAGLE, :libbeagle)
        return String(getfield(BEAGLE, :libbeagle))
    end
    return nothing
end

function PhyloInference.BeagleBackend(
    ::Type{BEAGLE};
    resource::Symbol = :cpu,
    sse::Bool = true,
    threads::Int = 1,
    precision::Symbol = (resource === :gpu ? :single : :double),
    scaling::Symbol = :auto
)
    return PhyloInference.BeagleBackend(;
        resource = resource,
        sse = sse,
        threads = threads,
        precision = precision,
        scaling = scaling,
        libpath = _resolve_beagle_pkg_path()
    )
end

end # module PhyloInferenceBEAGLEExt
