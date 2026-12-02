# MultistartOptimization.jl

![lifecycle](https://img.shields.io/badge/lifecycle-experimental-orange.svg)
[![build](https://github.com/tpapp/MultistartOptimization.jl/workflows/CI/badge.svg)](https://github.com/tpapp/MultistartOptimization.jl/actions?query=workflow%3ACI)
[![codecov.io](http://codecov.io/github/tpapp/MultistartOptimization.jl/coverage.svg?branch=master)](http://codecov.io/github/tpapp/MultistartOptimization.jl?branch=master)
[![Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://tpapp.github.io/MultistartOptimization.jl/stable)
[![Documentation](https://img.shields.io/badge/docs-master-blue.svg)](https://tpapp.github.io/MultistartOptimization.jl/dev)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

Experimenting with multistart optimization methods in Julia.

**WORK IN PROGRESS**. Expect API changes, but [SemVer 2](https://semver.org/) will of course be respected.

Documentation is very much WIP.

## How to use this package

1. Define a *minimization problem* with the objective, lower- and upper bounds,

2. pick a *local method* for each multistart point (currently methods in [NLopt.jl](https://github.com/JuliaOpt/NLopt.jl) are supported),

3. pick a *multistart method* (currently we have *TikTak* from *Arnoud, Guvenen, and Kleineberg (2019)*).

Example:

```julia
using MultistartOptimization, NLopt
P = MinimizationProblem(x -> sum(abs2, x), -ones(10), ones(10))
local_method = NLopt_local_method(NLopt.LN_BOBYQA)
multistart_method = TikTak(100)
p = multistart_minimization(multistart_method, local_method, P)
p.location, p.value
```

## Fork extensions

This fork (`distributed-tiktak`) extends upstream with multi-node `Distributed.jl` execution, JSONL checkpointing/resume, warm-start enhancements, fault tolerance, and additional `NLopt_local_method` options.

### Distributed execution (`use_distributed = true`)

Pass `use_distributed = true` to `multistart_minimization` to run Stage 1 (Sobol + `prepend_points` evaluations) and Stage 2 (asynchronous local minimizations) across `Distributed` workers. By default `use_threads = !use_distributed`, and `worker_pool = nothing` constructs an internal `CachingPool(workers())` that is cleaned up via `clear!` on exit (you can also pass a custom `AbstractWorkerPool`).

```julia
using Distributed
addprocs(4)
@everywhere using MultistartOptimization, NLopt

@everywhere obj(x) = sum(abs2, x)

P = MinimizationProblem(obj, -ones(10), ones(10))
local_method = NLopt_local_method(NLopt.LN_BOBYQA)
p = multistart_minimization(
    TikTak(100),
    local_method,
    P;
    use_distributed = true,
    checkpoint_file = "tiktak_checkpoint.jsonl",
)
```

> **Note:** Workers must explicitly load `NLopt` (`@everywhere using MultistartOptimization, NLopt`) because `MultistartOptimizationNLoptExt` is a weak-dependency extension and is not auto-loaded on deserialization. Objective functions and custom local methods must be `@everywhere`-defined functions or callable structs, not master-only anonymous closures.

In-flight work on a worker that exits (`ProcessExitedException` or a worker-death-triggered `Base.IOError`/`EOFError`) is automatically re-queued onto surviving workers.

### JSONL checkpointing & crash-safe resume (`checkpoint_file`)

Passing `checkpoint_file = "path/to/run.jsonl"` writes a stdlib-only append-only JSONL log, flushing immediately after the header and each Stage 1 and Stage 2 completion. Re-running with the same `checkpoint_file`:

- Validates that the problem bounds, `TikTak` parameters, and `prepend_points` match the header.
- Automatically strips any trailing blank line or syntactically truncated final line left by a crash.
- Resumes only the remaining Stage 1 or Stage 2 evaluations, including across execution modes (e.g., resuming a distributed run serially).

### Warm starts & prepend-only mode (`prepend_points`, `TikTak(0)`)

- `prepend_points` are evaluated in Stage 1 alongside the Sobol draws through the active backend (serial, threaded, or distributed) and ranked jointly with them.
- `TikTak(0)` with non-empty `prepend_points` skips Sobol sampling and runs Stage 2 from every point in `prepend_points` (`keep_ratio` is ignored).

### Algorithmic tweaks & fault tolerance

- Stage 2 launches starts unblended (`θ = 0.0`) until the first finite local minimum returns, then blends subsequent starts toward the current best.
- `Inf` and failed Stage 1 evaluations are filtered out before Stage 2, and the blending weight schedule scales over the number of retained finite points.
- Objective and local-solver exceptions, `NaN`/`Bool` returns, and malformed Stage 2 `location`s are caught with `@warn` and treated as `Inf` / `nothing` without aborting the run.

### Additional `NLopt_local_method` options

- `ftol_rel` (default `0.0`): relative function tolerance passed to `NLopt`.
- `initial_step` (default `nothing`): initial step size for derivative-free solvers; accepts a finite non-zero scalar `Real` or a non-empty `AbstractVector{<:Real}` (validated fail-fast against the problem dimension before Stage 1).

## Some benchmarks

Number of function evaluations for

- `TikTak` with 100 Sobol initial points,
- dimension `10`,
- local search terminating with absolute tolerance `1e-8` in the position

|  | ShiftedQuadratic | Griewank | LevyMontalvo2 | Rastrigin | Rosenbrock |
| ---- | ---- | ---- | ---- | ---- | ---- |
| `LN_BOBYQA` | 569 | 2633 | 4235 | **FAIL** | 10995 |
| `LN_NELDERMEAD` | 15750 | 17108 | 33088 | **FAIL** | 42785 |
| `LN_NEWUOA_BOUND` | 580 | 2088 | 2253 | **FAIL** | 13409 |
| `LN_SBPLX` | 12329 | 11806 | 11447 | **FAIL** | 7020038 |
| `LN_COBYLA` | 16943 | 37414 | 32792 | **FAIL** | 985676 |
| `LN_PRAXIS` | 1850 | 9886 | 8548 | **FAIL** | 15436 |
