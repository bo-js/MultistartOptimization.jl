####
#### Local minimization with NLopt. Loaded on demand when `NLopt` is.
####

module MultistartOptimizationNLoptExt

import NLopt

import MultistartOptimization: _validate_local_method, local_minimization,
    MinimizationProblem, MultistartOptimization, NLopt_local_method

using ArgCheck: @argcheck
using DocStringExtensions: SIGNATURES

const NLopt_ret_success = Set([:SUCCESS, :STOPVAL_REACHED, :FTOL_REACHED, :XTOL_REACHED,
                               :MAXEVAL_REACHED, :MAXTIME_REACHED])

Base.@kwdef struct NLoptLocalMethod{S,IS}
    algorithm::NLopt.Algorithm
    xtol_abs::Float64
    xtol_rel::Float64
    ftol_rel::Float64 = 0.0
    initial_step::IS = nothing
    maxeval::Int
    maxtime::Float64
    "Return values which are considered as “success”."
    ret_success::S
end

"""
$(SIGNATURES)

A wrapper for algorithms supported by `NLopt`. Used to construct the corresponding
optimization problem. All return values in `ret_success` are considered valid (`ret` is also
kept in the result), all negative return values are considered invalid.

See the NLopt documentation for the options. Defaults are changed slightly.
`ftol_rel` defaults to `0.0` (disabled). `initial_step` defaults to `nothing` (use NLopt's
heuristic), and when provided may be a scalar `Real` or an `AbstractVector{<:Real}`.
"""
function NLopt_local_method(
    algorithm::NLopt.Algorithm;
    xtol_abs = 1e-8,
    xtol_rel = 1e-8,
    ftol_rel = 0.0,
    initial_step = nothing,
    maxeval = 0,
    maxtime = 0.0,
    ret_success = NLopt_ret_success,
)
    @argcheck(
        ftol_rel isa Real && !(ftol_rel isa Bool) && isfinite(ftol_rel) && ftol_rel ≥ 0,
        "ftol_rel must be a finite non-negative real number"
    )
    @argcheck(
        initial_step === nothing ||
        (initial_step isa Real && !(initial_step isa Bool) && isfinite(initial_step) &&
         initial_step != 0) ||
        (initial_step isa AbstractVector{<:Real} && !isempty(initial_step) &&
         all(x -> !(x isa Bool) && isfinite(x) && x != 0, initial_step)),
        "initial_step must be nothing, a finite non-zero Real, or a non-empty " *
        "AbstractVector of finite non-zero Reals"
    )
    return NLoptLocalMethod(;
        algorithm,
        xtol_abs,
        xtol_rel,
        ftol_rel,
        initial_step,
        maxeval,
        maxtime,
        ret_success,
    )
end

function _validate_local_method(
    local_method::NLoptLocalMethod,
    minimization_problem::MinimizationProblem,
)
    (; initial_step) = local_method
    if initial_step isa AbstractVector
        dim = length(minimization_problem.lower_bounds)
        @argcheck(
            length(initial_step) == dim,
            "initial_step length ($(length(initial_step))) must match problem " *
            "dimension ($dim)"
        )
    end
    return nothing
end

"""
$(SIGNATURES)

Solve `minimization_problem` using `local_method`, starting from `x`. Return a
`NamedTuple` with `value`, `location`, and `ret`, or `nothing` if the solver did not
succeed.
"""
function local_minimization(
    local_method::NLoptLocalMethod,
    minimization_problem::MinimizationProblem,
    x,
)
    (;
        algorithm,
        xtol_abs,
        xtol_rel,
        ftol_rel,
        initial_step,
        maxeval,
        maxtime,
        ret_success,
    ) = local_method
    (; objective, lower_bounds, upper_bounds) = minimization_problem
    if initial_step isa AbstractVector
        @argcheck(
            length(initial_step) == length(x),
            "initial_step length ($(length(initial_step))) must match x length " *
            "($(length(x)))"
        )
    end
    opt = NLopt.Opt(algorithm, length(x))
    opt.lower_bounds = lower_bounds
    opt.upper_bounds = upper_bounds

    # If a method `objective(x, grad)` exists, use it; otherwise assume objective is not
    # differentiable.
    opt.min_objective = applicable(objective, x, x) ? objective :
        nlopt_nondifferentiable_wrapper(objective)
    opt.xtol_abs = xtol_abs
    opt.xtol_rel = xtol_rel
    opt.ftol_rel = ftol_rel
    if initial_step !== nothing
        opt.initial_step = initial_step
    end
    opt.maxeval = maxeval
    opt.maxtime = maxtime
    optf, optx, ret = NLopt.optimize(opt, x)
    return ret ∈ ret_success ? (value = optf, location = optx, ret = ret) : nothing
end

function nlopt_nondifferentiable_wrapper(fn)
    function f̃(x,grad)              # wrapper for NLopt
        @argcheck isempty(grad)     # ensure no derivatives are asked for
        return fn(x)
    end
    return f̃
end

end
