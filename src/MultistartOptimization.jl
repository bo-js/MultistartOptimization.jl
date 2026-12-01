module MultistartOptimization

# NOTE: exports in included files

using ArgCheck: @argcheck
using Base.Threads: @spawn, fetch
using Dates: Dates
using Distributed: AbstractWorkerPool, ProcessExitedException, RemoteException,
    WorkerPool, myid, procs, remotecall_fetch, workers
using DocStringExtensions: FIELDS, FUNCTIONNAME, SIGNATURES, TYPEDEF
using Sobol: SobolSeq, Sobol

include("generic_api.jl")
include("checkpoint.jl")
include("tiktak.jl")

end # module
