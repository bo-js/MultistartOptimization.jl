####
#### Implementation of the TikTak method.
####

export TikTak

struct TikTak
    quasirandom_N::Int
    initial_N::Int
    θ_min::Float64
    θ_max::Float64
    θ_pow::Float64
end

"""
$(SIGNATURES)

The “TikTak” multistart method, as described in *Arnoud, Guvenen, and Kleineberg (2019)*.

This implements the *multistart* part, can be called with arbitrary local methods, see
[`multistart_minimization`](@ref).

# Arguments

- `quasirandom_N`: the number of quasirandom points for the first pass (using a Sobol
  sequence). `TikTak(0)` is a prepend-only mode: it requires non-empty `prepend_points`
  in [`multistart_minimization`](@ref) and runs a local search from every one of them.

# Keyword arguments

- `keep_ratio`: the fraction of best quasirandom points which are kept. The number kept is
  `ceil(Int, keep_ratio * quasirandom_N)`, ranked jointly over Sobol and prepend points
  (ignored when `quasirandom_N == 0`).

- `θ_min` and `θ_max` clamp the weight parameter, `θ_pow` determines the power it is raised
  to.

The defaults are from the paper cited above.
"""
function TikTak(quasirandom_N; keep_ratio = 0.1, θ_min = 0.1, θ_max = 0.995, θ_pow = 0.5)
    @argcheck quasirandom_N ≥ 0
    @argcheck 0 < keep_ratio ≤ 1
    @argcheck 0 ≤ θ_min ≤ θ_max ≤ 1
    @argcheck θ_pow > 0
    return TikTak(
        quasirandom_N,
        ceil(Int, keep_ratio * quasirandom_N),
        θ_min,
        θ_max,
        θ_pow,
    )
end

function _weight_parameter(t::TikTak, i, n_starts::Int = t.initial_N)
    (; θ_min, θ_max, θ_pow) = t
    return clamp((i / n_starts)^θ_pow, θ_min, θ_max)
end

"""
$(SIGNATURES)

Determine if the value of the objective is a finite or infinite real number (not `NaN` or
`Bool`).

Internal, a basic sanity check to catch errors early.
"""
function _acceptable_value(value)
    return value isa Real && !(value isa Bool) && (isfinite(value) || isinf(value))
end

# Callable worker structs subtyping `Function` so `Distributed.CachingPool` caches them
# cleanly across remote calls without closure boxing.
struct _Stage1Worker{F} <: Function
    objective::F
end

function (w::_Stage1Worker)(x::Vector{Float64})
    t0 = time()
    wid = myid()
    try
        val = w.objective(x)
        elapsed = time() - t0
        if _acceptable_value(val)
            return (
                value = Float64(val),
                ok = true,
                error = nothing,
                worker = wid,
                elapsed_s = elapsed,
            )
        else
            return (
                value = Inf,
                ok = false,
                error = "Non-acceptable objective value: $(repr(val))",
                worker = wid,
                elapsed_s = elapsed,
            )
        end
    catch err
        err isa InterruptException && rethrow()
        elapsed = time() - t0
        return (
            value = Inf,
            ok = false,
            error = sprint(showerror, err),
            worker = wid,
            elapsed_s = elapsed,
        )
    end
end

struct _Stage2Worker{LM,MP<:MinimizationProblem} <: Function
    local_method::LM
    minimization_problem::MP
end

function (w::_Stage2Worker)(x::Vector{Float64})
    t0 = time()
    wid = myid()
    try
        res = local_minimization(w.local_method, w.minimization_problem, x)
        elapsed = time() - t0
        if res === nothing
            return (
                result = nothing,
                ok = true,
                error = nothing,
                worker = wid,
                elapsed_s = elapsed,
            )
        end
        val = res.value
        loc = res.location
        expected_dim = length(w.minimization_problem.lower_bounds)
        valid_loc =
            loc isa AbstractVector && length(loc) == expected_dim && all(isfinite, loc)
        if _acceptable_value(val) && valid_loc
            return (
                result = res,
                ok = true,
                error = nothing,
                worker = wid,
                elapsed_s = elapsed,
            )
        else
            return (
                result = nothing,
                ok = false,
                error = "Non-acceptable local minimum: value=$(repr(val)), " *
                        "valid_location=$valid_loc",
                worker = wid,
                elapsed_s = elapsed,
            )
        end
    catch err
        err isa InterruptException && rethrow()
        elapsed = time() - t0
        return (
            result = nothing,
            ok = false,
            error = sprint(showerror, err),
            worker = wid,
            elapsed_s = elapsed,
        )
    end
end

# Message types for distributed coordinator channels (concrete for type stability / JET).
struct _DistStage1Ok
    index::Int
    value::Float64
    ok::Bool
    error::Union{Nothing, String}
    worker::Int
    elapsed_s::Float64
end

struct _DistStage2Ok
    index::Int
    theta::Float64
    start_location::Vector{Float64}
    result::Any
    ok::Bool
    error::Union{Nothing, String}
    worker::Int
    elapsed_s::Float64
end

struct _DistWorkerDied
    index::Int
    worker_id::Union{Nothing, Int}
end

struct _DistNoWorkers
    index::Int
end

struct _DistTransportError
    index::Int
    err::Any
    dispatch_epoch::Int
end

struct _DistFatal
    index::Int
    err::Any
end

function _exited_worker_id(err)::Union{Nothing, Int}
    err isa ProcessExitedException && return err.worker_id
    if err isa RemoteException
        return _exited_worker_id(err.captured.ex)
    end
    if err isa CapturedException
        return _exited_worker_id(err.ex)
    end
    if err isa TaskFailedException
        return _exited_worker_id(err.task.exception)
    end
    return nothing
end

_is_worker_exited(err)::Bool = _exited_worker_id(err) !== nothing

function _wait_worker_deregistered(
    wid::Int;
    timeout_s::Float64 = 5.0,
    poll_s::Float64 = 0.02,
)
    deadline = time() + timeout_s
    while wid in procs() && time() < deadline
        sleep(poll_s)
    end
    return nothing
end

function _wait_any_worker_deregistered(
    alive_workers::Set{Int};
    timeout_s::Float64 = 5.0,
    poll_s::Float64 = 0.02,
)::Set{Int}
    current_procs = Set{Int}(procs())
    dead = setdiff(alive_workers, current_procs)
    deadline = time() + timeout_s
    while isempty(dead) && !isempty(alive_workers) && time() < deadline
        sleep(poll_s)
        current_procs = Set{Int}(procs())
        dead = setdiff(alive_workers, current_procs)
    end
    return dead
end

function _is_pool_empty_error(err)::Bool
    return err isa ErrorException && err.msg == "No active worker available in pool"
end

function _is_local_transport_error(err)::Bool
    (err isa Base.IOError || err isa EOFError) && return true
    if err isa TaskFailedException
        return _is_local_transport_error(err.task.exception)
    end
    return false
end

function _classify_remote_error(index::Int, err, dispatch_epoch::Int)
    if _is_worker_exited(err)
        return _DistWorkerDied(index, _exited_worker_id(err))
    elseif _is_pool_empty_error(err)
        return _DistNoWorkers(index)
    elseif _is_local_transport_error(err)
        return _DistTransportError(index, err, dispatch_epoch)
    else
        return _DistFatal(index, err)
    end
end

function _handle_worker_died!(
    queue::Vector{Int},
    alive_workers::Set{Int},
    msg::_DistWorkerDied,
    stage_label::AbstractString,
    item_label::AbstractString,
)
    pushfirst!(queue, msg.index)
    if msg.worker_id !== nothing
        delete!(alive_workers, msg.worker_id)
    end
    current_procs = Set{Int}(procs())
    filter!(w -> w in current_procs, alive_workers)
    @warn "Worker $(something(msg.worker_id, "?")) exited during $stage_label " *
          "$item_label $(msg.index); re-queueing ($(length(alive_workers)) live " *
          "worker(s) remaining)."
    if !isempty(alive_workers) && msg.worker_id !== nothing &&
       msg.worker_id in current_procs
        _wait_worker_deregistered(msg.worker_id)
        refreshed_procs = Set{Int}(procs())
        filter!(w -> w in refreshed_procs, alive_workers)
    end
    return nothing
end

function _handle_transport_error!(
    queue::Vector{Int},
    alive_workers::Set{Int},
    msg::_DistTransportError,
    death_epoch::Int,
    stage_label::AbstractString,
    item_label::AbstractString;
    timeout_s::Float64 = 5.0,
    poll_s::Float64 = 0.02,
)::Int
    if msg.dispatch_epoch < death_epoch
        current_procs = Set{Int}(procs())
        n_before = length(alive_workers)
        filter!(w -> w in current_procs, alive_workers)
        if length(alive_workers) < n_before
            death_epoch += 1
        end
        pushfirst!(queue, msg.index)
        return death_epoch
    end
    dead = _wait_any_worker_deregistered(
        alive_workers;
        timeout_s = timeout_s,
        poll_s = poll_s,
    )
    if isempty(dead)
        throw(msg.err)
    end
    setdiff!(alive_workers, dead)
    death_epoch += 1
    dead_str = join(sort!(collect(dead)), ", ")
    @warn "Transport error during $stage_label $item_label $(msg.index) " *
          "(worker(s) $dead_str exited); re-queueing ($(length(alive_workers)) " *
          "live worker(s) remaining)."
    pushfirst!(queue, msg.index)
    return death_epoch
end

function _resolve_worker_pool(worker_pool::Union{Nothing, AbstractWorkerPool})
    owns_pool = worker_pool === nothing
    pool = owns_pool ? CachingPool(workers()) : worker_pool
    pool_workers = workers(pool)
    @argcheck !isempty(pool_workers) "worker_pool must contain at least one worker"
    current_procs = Set{Int}(procs())
    alive = Set{Int}(w for w in pool_workers if w in current_procs)
    @argcheck !isempty(alive) "worker_pool contains no active workers"
    return (pool, alive, owns_pool)
end

function _generate_sobol_locations(
    lower_bounds::AbstractVector{<:Real},
    upper_bounds::AbstractVector{<:Real},
    N::Integer,
)::Vector{Vector{Float64}}
    N == 0 && return Vector{Vector{Float64}}()
    s = SobolSeq(lower_bounds, upper_bounds)
    skip(s, N)  # better uniformity
    return collect(Iterators.take(s, N))
end

"""
$(SIGNATURES)

Evaluate and return points of an `N`-element Sobol sequence.

When `use_threads`, execution is parallelized using `Threads.@spawn`.
"""
function sobol_starting_points(
    minimization_problem::MinimizationProblem,
    N::Integer,
    use_threads::Bool,
)
    (; objective, lower_bounds, upper_bounds) = minimization_problem
    locations = _generate_sobol_locations(lower_bounds, upper_bounds, N)
    worker_fn = _Stage1Worker(objective)
    values = Vector{Float64}(undef, length(locations))
    pending = collect(1:length(locations))
    if use_threads
        _run_stage1_threaded!(values, locations, 0, pending, worker_fn, nothing)
    else
        _run_stage1_serial!(values, locations, 0, pending, worker_fn, nothing)
    end
    return [(location = locations[i], value = values[i]) for i in eachindex(locations)]
end

"""
$(SIGNATURES)

Helper function to keep the `N` points with the lowest `value` using a stable sort so ties
break deterministically across runs and checkpoint resumes.
"""
function _keep_lowest(xs, N)
    @argcheck 1 ≤ N ≤ length(xs)
    sorted = sort(xs; by = p -> p.value, alg = MergeSort)
    return sorted[1:N]
end

function _blend_point(
    s_k::AbstractVector{<:Real},
    best_loc::AbstractVector{<:Real},
    θ::Float64,
    lower_bounds::AbstractVector{<:Real},
    upper_bounds::AbstractVector{<:Real},
)::Vector{Float64}
    n = length(s_k)
    x = Vector{Float64}(undef, n)
    one_minus_θ = 1.0 - θ
    for j in 1:n
        val = one_minus_θ * Float64(s_k[j]) + θ * Float64(best_loc[j])
        x[j] = clamp(val, Float64(lower_bounds[j]), Float64(upper_bounds[j]))
    end
    return x
end

function _stage2_ret_string(res)::Union{Nothing, String}
    res === nothing && return nothing
    hasproperty(res, :ret) && return string(getproperty(res, :ret))
    return nothing
end

function _reconstruct_stage2_result(rec::_Stage2Record)
    (rec.location === nothing || rec.value === nothing) && return nothing
    if rec.ret !== nothing
        return (value = rec.value, location = rec.location, ret = Symbol(rec.ret))
    end
    return (location = rec.location, value = rec.value)
end

function _run_stage1_serial!(
    stage1_values::Vector{Float64},
    locations::Vector{Vector{Float64}},
    n_prepend::Int,
    pending::Vector{Int},
    worker_fn::_Stage1Worker,
    writer::Union{Nothing, _CheckpointWriter},
)
    for idx in pending
        loc = locations[idx]
        wres = worker_fn(loc)
        if !wres.ok && wres.error !== nothing
            @warn "Objective evaluation failed at Stage 1 index $idx: $(wres.error)"
        end
        stage1_values[idx] = wres.value
        source = idx ≤ n_prepend ? "prepend" : "sobol"
        _write_stage1!(
            writer,
            idx,
            source,
            loc,
            wres.value,
            wres.ok,
            wres.error,
            wres.worker,
            wres.elapsed_s,
        )
    end
    return nothing
end

function _run_stage1_threaded!(
    stage1_values::Vector{Float64},
    locations::Vector{Vector{Float64}},
    n_prepend::Int,
    pending::Vector{Int},
    worker_fn::_Stage1Worker,
    writer::Union{Nothing, _CheckpointWriter},
)
    tasks = map(pending) do idx
        loc = locations[idx]
        source = idx ≤ n_prepend ? "prepend" : "sobol"
        @spawn begin
            wres = worker_fn(loc)
            stage1_values[idx] = wres.value
            _write_stage1!(
                writer,
                idx,
                source,
                loc,
                wres.value,
                wres.ok,
                wres.error,
                wres.worker,
                wres.elapsed_s,
            )
            return (idx, wres)
        end
    end
    try
        for task in tasks
            idx, wres = fetch(task)
            if !wres.ok && wres.error !== nothing
                @warn "Objective evaluation failed at Stage 1 index $idx: $(wres.error)"
            end
        end
    finally
        for task in tasks
            istaskdone(task) && continue
            try
                wait(task)
            catch
                # Drain sibling tasks before returning so checkpoint IO is never closed
                # while a task is still writing.
            end
        end
    end
    return nothing
end

function _run_stage1_distributed!(
    stage1_values::Vector{Float64},
    locations::Vector{Vector{Float64}},
    n_prepend::Int,
    pending::Vector{Int},
    worker_fn::_Stage1Worker,
    pool::AbstractWorkerPool,
    alive_workers::Set{Int},
    writer::Union{Nothing, _CheckpointWriter},
)
    isempty(pending) && return nothing
    queue = copy(pending)
    results_ch = Channel{
        Union{
            _DistStage1Ok,
            _DistWorkerDied,
            _DistNoWorkers,
            _DistTransportError,
            _DistFatal,
        }
    }(Inf)
    in_flight = 0
    death_epoch = 0

    while !isempty(queue) || in_flight > 0
        while !isempty(queue) && in_flight < length(alive_workers)
            idx = popfirst!(queue)
            loc = locations[idx]
            epoch = death_epoch
            in_flight += 1
            let idx = idx, loc = loc, epoch = epoch
                @async begin
                    try
                        wres = remotecall_fetch(worker_fn, pool, loc)
                        put!(
                            results_ch,
                            _DistStage1Ok(
                                idx,
                                wres.value,
                                wres.ok,
                                wres.error,
                                wres.worker,
                                wres.elapsed_s,
                            ),
                        )
                    catch err
                        put!(results_ch, _classify_remote_error(idx, err, epoch))
                    end
                end
            end
        end

        if in_flight == 0 && !isempty(queue)
            error(
                "All workers exited before Stage 1 completed " *
                "($(length(queue)) of $(length(locations)) evaluations remaining).",
            )
        end

        msg = take!(results_ch)
        in_flight -= 1

        if msg isa _DistStage1Ok
            if !msg.ok && msg.error !== nothing
                @warn "Objective evaluation failed at Stage 1 index $(msg.index) " *
                      "on worker $(msg.worker): $(msg.error)"
            end
            stage1_values[msg.index] = msg.value
            source = msg.index ≤ n_prepend ? "prepend" : "sobol"
            _write_stage1!(
                writer,
                msg.index,
                source,
                locations[msg.index],
                msg.value,
                msg.ok,
                msg.error,
                msg.worker,
                msg.elapsed_s,
            )
        elseif msg isa _DistWorkerDied
            death_epoch += 1
            _handle_worker_died!(queue, alive_workers, msg, "Stage 1", "index")
        elseif msg isa _DistNoWorkers
            pushfirst!(queue, msg.index)
            empty!(alive_workers)
        elseif msg isa _DistTransportError
            death_epoch = _handle_transport_error!(
                queue,
                alive_workers,
                msg,
                death_epoch,
                "Stage 1",
                "index",
            )
        elseif msg isa _DistFatal
            throw(msg.err)
        end
    end
    return nothing
end

function _record_stage2_result!(
    writer::Union{Nothing, _CheckpointWriter},
    k::Int,
    θ::Float64,
    x_start::Vector{Float64},
    loc_res,
    ok::Bool,
    error_msg::Union{Nothing, String},
    wid::Int,
    elapsed_s::Float64,
)
    loc_vec = loc_res === nothing ? nothing : collect(Float64, loc_res.location)
    val_flt = loc_res === nothing ? nothing : Float64(loc_res.value)
    ret_str = _stage2_ret_string(loc_res)
    _write_stage2!(
        writer,
        k,
        θ,
        x_start,
        loc_vec,
        val_flt,
        ok,
        ret_str,
        error_msg,
        wid,
        elapsed_s,
    )
    return nothing
end

function _run_stage2_serial(
    multistart_method::TikTak,
    kept_points::Vector{NamedTuple{(:location, :value), Tuple{Vector{Float64}, Float64}}},
    pending::Vector{Int},
    worker_fn::_Stage2Worker,
    lower_bounds::AbstractVector{<:Real},
    upper_bounds::AbstractVector{<:Real},
    best,
    has_local_minimum::Bool,
    writer::Union{Nothing, _CheckpointWriter},
)
    n_starts = length(kept_points)
    for k in pending
        s_k = kept_points[k].location
        θ = has_local_minimum ? _weight_parameter(multistart_method, k, n_starts) : 0.0
        x_start = if θ == 0.0
            copy(s_k)
        else
            _blend_point(s_k, best.location, θ, lower_bounds, upper_bounds)
        end
        wres = worker_fn(x_start)
        if !wres.ok && wres.error !== nothing
            @warn "Local minimization failed at Stage 2 start $k: $(wres.error)"
        end
        loc_res = wres.result
        if loc_res !== nothing && loc_res.value < Inf
            has_local_minimum = true
            if loc_res.value < best.value
                best = loc_res
            end
        end
        _record_stage2_result!(
            writer,
            k,
            θ,
            x_start,
            loc_res,
            wres.ok,
            wres.error,
            wres.worker,
            wres.elapsed_s,
        )
    end
    return best
end

function _run_stage2_distributed!(
    multistart_method::TikTak,
    kept_points::Vector{NamedTuple{(:location, :value), Tuple{Vector{Float64}, Float64}}},
    pending::Vector{Int},
    worker_fn::_Stage2Worker,
    lower_bounds::AbstractVector{<:Real},
    upper_bounds::AbstractVector{<:Real},
    best,
    has_local_minimum::Bool,
    pool::AbstractWorkerPool,
    alive_workers::Set{Int},
    writer::Union{Nothing, _CheckpointWriter},
)
    isempty(pending) && return best
    n_starts = length(kept_points)
    queue = copy(pending)
    results_ch = Channel{
        Union{
            _DistStage2Ok,
            _DistWorkerDied,
            _DistNoWorkers,
            _DistTransportError,
            _DistFatal,
        }
    }(Inf)
    in_flight = 0
    death_epoch = 0

    while !isempty(queue) || in_flight > 0
        while !isempty(queue) && in_flight < length(alive_workers)
            k = popfirst!(queue)
            s_k = kept_points[k].location
            θ = has_local_minimum ? _weight_parameter(multistart_method, k, n_starts) : 0.0
            x_start = if θ == 0.0
                copy(s_k)
            else
                _blend_point(s_k, best.location, θ, lower_bounds, upper_bounds)
            end
            epoch = death_epoch
            in_flight += 1
            let k = k, θ = θ, x_start = x_start, epoch = epoch
                @async begin
                    try
                        wres = remotecall_fetch(worker_fn, pool, x_start)
                        put!(
                            results_ch,
                            _DistStage2Ok(
                                k,
                                θ,
                                x_start,
                                wres.result,
                                wres.ok,
                                wres.error,
                                wres.worker,
                                wres.elapsed_s,
                            ),
                        )
                    catch err
                        put!(results_ch, _classify_remote_error(k, err, epoch))
                    end
                end
            end
        end

        if in_flight == 0 && !isempty(queue)
            error(
                "All workers exited before Stage 2 completed " *
                "($(length(queue)) of $(length(kept_points)) starts remaining).",
            )
        end

        msg = take!(results_ch)
        in_flight -= 1

        if msg isa _DistStage2Ok
            if !msg.ok && msg.error !== nothing
                @warn "Local minimization failed at Stage 2 start $(msg.index) " *
                      "on worker $(msg.worker): $(msg.error)"
            end
            loc_res = msg.result
            if loc_res !== nothing && loc_res.value < Inf
                has_local_minimum = true
                if loc_res.value < best.value
                    best = loc_res
                end
            end
            _record_stage2_result!(
                writer,
                msg.index,
                msg.theta,
                msg.start_location,
                loc_res,
                msg.ok,
                msg.error,
                msg.worker,
                msg.elapsed_s,
            )
        elseif msg isa _DistWorkerDied
            death_epoch += 1
            _handle_worker_died!(queue, alive_workers, msg, "Stage 2", "start")
        elseif msg isa _DistNoWorkers
            pushfirst!(queue, msg.index)
            empty!(alive_workers)
        elseif msg isa _DistTransportError
            death_epoch = _handle_transport_error!(
                queue,
                alive_workers,
                msg,
                death_epoch,
                "Stage 2",
                "start",
            )
        elseif msg isa _DistFatal
            throw(msg.err)
        end
    end
    return best
end

"""
$(SIGNATURES)

Solve `minimization_problem` by using `local_method` within `multistart_method`.

# Keyword arguments

- `use_distributed`: when `true`, evaluate Stage 1 points and execute Stage 2 local
  minimizations asynchronously across `Distributed` workers. Work in flight on a worker
  that dies is re-queued onto surviving workers, whether the death surfaces as a
  `ProcessExitedException` or as a local `Base.IOError` / `EOFError` on the connection to
  that worker. Defaults to `false`.

- `use_threads`: when `true`, Stage 1 evaluations are parallelized using `Threads.@spawn`.
  Defaults to `!use_distributed`. Setting both `use_threads = true` and
  `use_distributed = true` throws an `ArgumentError`.

- `worker_pool`: optional `Distributed.AbstractWorkerPool` (e.g. `WorkerPool` or
  `CachingPool`) used when `use_distributed = true`. Defaults to `nothing`, which
  constructs a temporary `CachingPool(workers())` and clears it with `clear!` on
  completion. Passing a `worker_pool` with `use_distributed = false` throws an
  `ArgumentError`.

- `prepend_points`: a collection of warm-start points inside the problem bounds. They are
  evaluated in Stage 1 alongside the Sobol sequence and ranked together with them. With
  `TikTak(0)` (no Sobol points), every prepend point is kept for Stage 2 and `keep_ratio`
  is ignored.

- `checkpoint_file`: optional path to an append-only JSONL file. Each Stage 1 and Stage 2
  result is flushed immediately as it completes. Re-invoking with the same `checkpoint_file`
  validates the problem bounds and configuration header, tolerates a truncated trailing line
  after a crash, and resumes from the remaining evaluations.
"""
function multistart_minimization(
    multistart_method::TikTak,
    local_method,
    minimization_problem;
    use_distributed::Bool = false,
    use_threads::Bool = !use_distributed,
    worker_pool::Union{Nothing, AbstractWorkerPool} = nothing,
    prepend_points = Vector{Vector{Float64}}(),
    checkpoint_file::Union{Nothing, AbstractString} = nothing,
)
    @argcheck(
        !(use_threads && use_distributed),
        "Cannot enable both use_threads and use_distributed."
    )
    @argcheck(
        worker_pool === nothing || use_distributed,
        "worker_pool requires use_distributed = true."
    )

    (; quasirandom_N, initial_N, θ_min, θ_max, θ_pow) = multistart_method
    (; objective, lower_bounds, upper_bounds) = minimization_problem
    dim = length(lower_bounds)
    @argcheck quasirandom_N ≥ 0
    effective_initial_N =
        (quasirandom_N == 0 && initial_N == 0) ? length(prepend_points) : initial_N
    @argcheck effective_initial_N ≥ 1
    @argcheck(
        quasirandom_N + length(prepend_points) ≥ 1,
        "Need at least one starting point."
    )
    @argcheck(
        all(
            x -> length(x) == dim && all(lower_bounds .≤ x .≤ upper_bounds),
            prepend_points,
        ),
        "prepend_points outside problem bounds"
    )
    _validate_local_method(local_method, minimization_problem)

    lb_vec = collect(Float64, lower_bounds)
    ub_vec = collect(Float64, upper_bounds)
    prepend_vecs = [collect(Float64, x) for x in prepend_points]
    sobol_vecs = _generate_sobol_locations(lower_bounds, upper_bounds, quasirandom_N)
    n_prepend = length(prepend_vecs)
    locations = vcat(prepend_vecs, sobol_vecs)
    total_stage1 = length(locations)

    pool = nothing
    alive_workers = Set{Int}()
    owns_pool = false
    if use_distributed
        pool, alive_workers, owns_pool = _resolve_worker_pool(worker_pool)
    end

    writer = nothing
    try
        writer, ckpt_state = _open_or_resume_checkpoint(
            checkpoint_file,
            lb_vec,
            ub_vec,
            quasirandom_N,
            effective_initial_N,
            θ_min,
            θ_max,
            θ_pow,
            prepend_vecs,
            locations,
        )

        # --- Stage 1: evaluate prepend_points and Sobol points together ---
        stage1_values = fill(Inf, total_stage1)
        pending_stage1 = Int[]
        for idx in 1:total_stage1
            rec = get(ckpt_state.stage1, idx, nothing)
            if rec !== nothing
                stage1_values[idx] = rec.value
            else
                push!(pending_stage1, idx)
            end
        end

        stage1_worker = _Stage1Worker(objective)
        if !isempty(pending_stage1)
            if use_distributed
                _run_stage1_distributed!(
                    stage1_values,
                    locations,
                    n_prepend,
                    pending_stage1,
                    stage1_worker,
                    pool::AbstractWorkerPool,
                    alive_workers,
                    writer,
                )
            elseif use_threads
                _run_stage1_threaded!(
                    stage1_values,
                    locations,
                    n_prepend,
                    pending_stage1,
                    stage1_worker,
                    writer,
                )
            else
                _run_stage1_serial!(
                    stage1_values,
                    locations,
                    n_prepend,
                    pending_stage1,
                    stage1_worker,
                    writer,
                )
            end
        end

        stage1_points = [
            (location = locations[i], value = stage1_values[i]) for i in 1:total_stage1
        ]
        # Filter out Inf / failed Stage 1 draws before Stage 2.
        valid_stage1 = filter(p -> p.value < Inf, stage1_points)
        if isempty(valid_stage1)
            @argcheck(
                isempty(ckpt_state.stage2),
                "Checkpoint contains Stage 2 records despite no valid Stage 1 points."
            )
            @warn "All Stage 1 objective evaluations returned Inf or failed; " *
                  "skipping Stage 2."
            return first(stage1_points)
        end

        keep_count = min(effective_initial_N, length(valid_stage1))
        @argcheck(
            all(k -> 1 ≤ k ≤ keep_count, keys(ckpt_state.stage2)),
            "Checkpoint contains Stage 2 index exceeding valid Stage 1 count."
        )
        kept_points = _keep_lowest(valid_stage1, keep_count)

        # --- Stage 2: local minimizations ---
        best = first(kept_points)
        has_local_minimum = false
        for k in sort!(collect(keys(ckpt_state.stage2)))
            reconstructed = _reconstruct_stage2_result(ckpt_state.stage2[k])
            if reconstructed !== nothing && reconstructed.value < Inf
                has_local_minimum = true
                if reconstructed.value < best.value
                    best = reconstructed
                end
            end
        end

        pending_stage2 = [
            k for k in 1:keep_count if !haskey(ckpt_state.stage2, k)
        ]
        stage2_worker = _Stage2Worker(local_method, minimization_problem)

        if !isempty(pending_stage2)
            if use_distributed
                # Refresh active workers in case any exited during Stage 1.
                current_procs = Set{Int}(procs())
                filter!(w -> w in current_procs, alive_workers)
                if isempty(alive_workers)
                    error(
                        "All workers exited before Stage 2 started " *
                        "($(length(pending_stage2)) starts remaining).",
                    )
                end
                best = _run_stage2_distributed!(
                    multistart_method,
                    kept_points,
                    pending_stage2,
                    stage2_worker,
                    lower_bounds,
                    upper_bounds,
                    best,
                    has_local_minimum,
                    pool::AbstractWorkerPool,
                    alive_workers,
                    writer,
                )
            else
                best = _run_stage2_serial(
                    multistart_method,
                    kept_points,
                    pending_stage2,
                    stage2_worker,
                    lower_bounds,
                    upper_bounds,
                    best,
                    has_local_minimum,
                    writer,
                )
            end
        end

        return best
    finally
        _close_checkpoint!(writer)
        if owns_pool && pool isa CachingPool
            clear!(pool)
        end
    end
end
