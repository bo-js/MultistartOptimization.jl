using MultistartOptimization
using Test
using Distributed: AbstractWorkerPool, CachingPool, Distributed, ProcessExitedException,
    RemoteException, WorkerPool, addprocs, clear!, procs, remotecall_eval,
    remotecall_fetch, rmprocs
using NLopt: NLopt

include("distributed_helpers.jl")

function _spawn_test_workers(n::Int)
    proj = Base.active_project()
    helper_file = joinpath(@__DIR__, "distributed_helpers.jl")
    pids = addprocs(n; exeflags = ["--project=$proj", "--startup-file=no"])
    remotecall_eval(Main, pids, :(include($helper_file)))
    return pids
end

function _make_task_failed(ex)
    t = @async throw(ex)
    try
        wait(t)
    catch err
        return err
    end
end

struct _TransportFaultPool <: AbstractWorkerPool
    inner::WorkerPool
    victim_pid::Int
    triggered::Threads.Atomic{Bool}
end

Distributed.workers(p::_TransportFaultPool) = Distributed.workers(p.inner)

function Distributed.remotecall_fetch(f, p::_TransportFaultPool, args...; kwargs...)
    wid = take!(p.inner)
    if wid == p.victim_pid && !Threads.atomic_cas!(p.triggered, false, true)
        rmprocs(wid; waitfor = 0)
        sock = Distributed.Sockets.TCPSocket()
        close(sock)
        write(sock, 0x01)
    end
    try
        return remotecall_fetch(f, wid, args...; kwargs...)
    finally
        put!(p.inner, wid)
    end
end

@testset "Distributed execution, async Stage 2, and worker crash recovery" begin
    _jparse = MultistartOptimization._json_parse

    pids = _spawn_test_workers(2)
    try
        # 1. Global optimization with default worker pool, explicit WorkerPool, CachingPool.
        @testset "Distributed pools (default, WorkerPool, CachingPool)" begin
            P_sphere = MinimizationProblem(_dist_sphere, fill(-5.0, 5), fill(5.0, 5))
            MM = TikTak(40; keep_ratio = 0.15)
            LM = NLopt_local_method(NLopt.LN_BOBYQA)

            r_def = multistart_minimization(MM, LM, P_sphere; use_distributed = true)
            @test r_def.location ≈ fill(0.25, 5) atol = 1e-5
            @test r_def.value ≈ 0 atol = 1e-10

            wp = WorkerPool(pids)
            r_wp = multistart_minimization(
                MM,
                LM,
                P_sphere;
                use_distributed = true,
                worker_pool = wp,
            )
            @test r_wp.location ≈ fill(0.25, 5) atol = 1e-5
            @test r_wp.value ≈ 0 atol = 1e-10

            cp = CachingPool(pids)
            r_cp = multistart_minimization(
                MM,
                LM,
                P_sphere;
                use_distributed = true,
                worker_pool = cp,
            )
            @test r_cp.location ≈ fill(0.25, 5) atol = 1e-5
            @test r_cp.value ≈ 0 atol = 1e-10

            # Harder benchmark: 6D Rosenbrock.
            P_ros = MinimizationProblem(_dist_rosenbrock, fill(-10.0, 6), fill(10.0, 6))
            r_ros = multistart_minimization(
                TikTak(80; keep_ratio = 0.15),
                LM,
                P_ros;
                use_distributed = true,
            )
            @test r_ros.location ≈ ones(6) atol = 1e-4
            @test r_ros.value ≈ 0 atol = 1e-8
        end

        # 2. Async Stage 2 concurrency + Tweak 1 (initial W=2 starts launch at theta = 0).
        @testset "Async Stage 2 concurrency and Tweak 1 across workers" begin
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "dist_async.jsonl")
                P = MinimizationProblem(_dist_sphere, [-3.0, -3.0], [3.0, 3.0])
                MM = TikTak(12; keep_ratio = 0.5)  # initial_N = 6

                r = multistart_minimization(
                    MM,
                    _dist_slow_local,
                    P;
                    use_distributed = true,
                    worker_pool = WorkerPool(pids),
                    checkpoint_file = ckpt,
                )
                @test r.location ≈ [0.25, 0.25] atol = 1e-5
                @test r.value ≈ 0 atol = 1e-10

                recs = [_jparse(l) for l in readlines(ckpt)]
                s2_recs = [rec for rec in recs if rec["type"] == "stage2"]
                @test length(s2_recs) == 6
                # Both workers participated in Stage 2!
                s2_workers = Set(rec["worker"] for rec in s2_recs)
                @test length(s2_workers) == 2
                # Initial W=2 starts (indices 1 and 2) both launched with theta == 0.0
                # before the first local minimum returned; later starts blended (theta > 0).
                by_idx = Dict(rec["index"] => rec for rec in s2_recs)
                @test by_idx[1]["theta"] == 0.0
                @test by_idx[2]["theta"] == 0.0
                for k in 3:6
                    @test by_idx[k]["theta"] > 0.0
                end

                # Cross-mode resume: take header + stage1 + 2 stage2 lines, resume serially.
                ckpt_cross = joinpath(tmpdir, "cross_mode.jsonl")
                raw_lines = readlines(ckpt)
                open(ckpt_cross, "w") do io
                    for line in raw_lines[1:(1 + 12 + 2)]
                        println(io, line)
                    end
                end
                r_cross = multistart_minimization(
                    MM,
                    NLopt_local_method(NLopt.LN_BOBYQA),
                    P;
                    use_threads = false,
                    checkpoint_file = ckpt_cross,
                )
                @test r_cross.location ≈ [0.25, 0.25] atol = 1e-5
                @test length(readlines(ckpt_cross)) == 1 + 12 + 6
            end
        end
    finally
        rmprocs(pids)
    end

    # 3. Worker crash recovery during Stage 1 (kill worker 1 of 2 -> re-queue to survivor).
    @testset "Worker crash recovery in Stage 1" begin
        crash_pids = _spawn_test_workers(2)
        victim = crash_pids[1]
        survivor = crash_pids[2]
        try
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "crash_dist_s1.jsonl")
                P = MinimizationProblem(_CrashS1Obj(victim), [-2.0, -2.0], [2.0, 2.0])
                MM = TikTak(10; keep_ratio = 0.3)
                LM = NLopt_local_method(NLopt.LN_BOBYQA)

                r = @test_logs(
                    (:warn, r"exited during Stage 1"),
                    match_mode = :any,
                    multistart_minimization(
                        MM,
                        LM,
                        P;
                        use_distributed = true,
                        worker_pool = WorkerPool(crash_pids),
                        checkpoint_file = ckpt,
                    ),
                )
                @test r.location ≈ [0.1, 0.1] atol = 1e-5
                @test r.value ≈ 0 atol = 1e-10
                recs = [_jparse(l) for l in readlines(ckpt)]
                @test count(rec -> rec["type"] == "stage1", recs) == 10
                @test count(rec -> rec["type"] == "stage2", recs) == 3
                @test all(
                    rec -> rec["worker"] == survivor,
                    [rec for rec in recs if rec["type"] == "stage1"],
                )
            end
        finally
            rmprocs(filter(w -> w in procs(), crash_pids))
        end
    end

    # 4. Worker crash recovery during Stage 2 (kill worker 1 of 2 -> re-queue to survivor).
    @testset "Worker crash recovery in Stage 2" begin
        crash_pids = _spawn_test_workers(2)
        victim = crash_pids[1]
        survivor = crash_pids[2]
        try
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "crash_dist_s2.jsonl")
                P = MinimizationProblem(_crash_s2_obj, [-2.0, -2.0], [2.0, 2.0])
                MM = TikTak(12; keep_ratio = 0.35)  # initial_N = 5

                r = @test_logs(
                    (:warn, r"exited during Stage 2"),
                    match_mode = :any,
                    multistart_minimization(
                        MM,
                        _CrashS2Local(victim),
                        P;
                        use_distributed = true,
                        worker_pool = WorkerPool(crash_pids),
                        checkpoint_file = ckpt,
                    ),
                )
                @test r.location ≈ [-0.2, -0.2] atol = 1e-5
                @test r.value ≈ 0 atol = 1e-10
                recs = [_jparse(l) for l in readlines(ckpt)]
                s2_recs = [rec for rec in recs if rec["type"] == "stage2"]
                @test length(s2_recs) == 5
                @test sort([rec["index"] for rec in s2_recs]) == collect(1:5)
                @test all(rec -> rec["worker"] == survivor, s2_recs)
            end
        finally
            rmprocs(filter(w -> w in procs(), crash_pids))
        end
    end

    # 5. All workers die -> fails cleanly without deadlock, checkpoint preserves progress.
    @testset "All workers exit fails cleanly without deadlock" begin
        solo_pids = _spawn_test_workers(1)
        try
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "all_dead.jsonl")
                counter_file = joinpath(tmpdir, "counter.txt")
                P = MinimizationProblem(
                    _SoloDyingObj(3, counter_file),
                    [-1.0, -1.0],
                    [1.0, 1.0],
                )
                MM = TikTak(8; keep_ratio = 0.25)
                LM = NLopt_local_method(NLopt.LN_BOBYQA)

                @test_logs (:warn, r"exited during Stage 1") match_mode = :any begin
                    @test_throws ErrorException multistart_minimization(
                        MM,
                        LM,
                        P;
                        use_distributed = true,
                        worker_pool = WorkerPool(solo_pids),
                        checkpoint_file = ckpt,
                    )
                end
                # The 3 evaluations completed before the worker died were flushed!
                recs = [_jparse(l) for l in readlines(ckpt)]
                @test count(rec -> rec["type"] == "stage1", recs) == 3

                # And resuming serially finishes cleanly!
                P_alive = MinimizationProblem(x -> sum(abs2, x), [-1.0, -1.0], [1.0, 1.0])
                r_resumed = multistart_minimization(
                    MM,
                    LM,
                    P_alive;
                    use_threads = false,
                    checkpoint_file = ckpt,
                )
                @test r_resumed.value ≈ 0 atol = 1e-10
            end
        finally
            rmprocs(filter(w -> w in procs(), solo_pids))
        end
    end

    # 6. CachingPool worker crash recovery after caching functor (Stage 2) + pre-dead
    #    worker in pool.
    @testset "CachingPool delayed crash recovery in Stage 2" begin
        cp_pids = _spawn_test_workers(2)
        victim = cp_pids[1]
        try
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "caching_crash_s2.jsonl")
                counter_file = joinpath(tmpdir, "cp_counter.txt")
                P = MinimizationProblem(_crash_s2_obj, [-2.0, -2.0], [2.0, 2.0])
                MM = TikTak(12; keep_ratio = 0.5)  # initial_N = 6
                cp = CachingPool(cp_pids)

                r = @test_logs(
                    (:warn, r"exited during Stage 2"),
                    match_mode = :any,
                    multistart_minimization(
                        MM,
                        _DelayedCrashS2Local(victim, 1, counter_file),
                        P;
                        use_distributed = true,
                        worker_pool = cp,
                        checkpoint_file = ckpt,
                    ),
                )
                @test r.location ≈ [-0.2, -0.2] atol = 1e-5
                @test r.value ≈ 0 atol = 1e-10
                recs = [_jparse(l) for l in readlines(ckpt)]
                s2_recs = [rec for rec in recs if rec["type"] == "stage2"]
                @test length(s2_recs) == 6
                @test sort([rec["index"] for rec in s2_recs]) == collect(1:6)
            end
        finally
            rmprocs(filter(w -> w in procs(), cp_pids))
        end
    end

    # 7. All workers die during Stage 2 -> fails cleanly without deadlock & preserves
    #    checkpoint progress for resume.
    @testset "All workers exit during Stage 2 preserves checkpoint" begin
        solo_s2_pids = _spawn_test_workers(1)
        try
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "all_dead_s2.jsonl")
                counter_file = joinpath(tmpdir, "s2_counter.txt")
                P = MinimizationProblem(_crash_s2_obj, [-2.0, -2.0], [2.0, 2.0])
                MM = TikTak(10; keep_ratio = 0.4)  # initial_N = 4
                LM = NLopt_local_method(NLopt.LN_BOBYQA)

                @test_logs (:warn, r"exited during Stage 2") match_mode = :any begin
                    @test_throws ErrorException multistart_minimization(
                        MM,
                        _DelayedCrashS2Local(solo_s2_pids[1], 1, counter_file),
                        P;
                        use_distributed = true,
                        worker_pool = WorkerPool(solo_s2_pids),
                        checkpoint_file = ckpt,
                    )
                end
                recs = [_jparse(l) for l in readlines(ckpt)]
                @test count(rec -> rec["type"] == "stage1", recs) == 10
                @test count(rec -> rec["type"] == "stage2", recs) == 1

                # Resume serially finishes the remaining 3 Stage 2 starts.
                r_resumed = multistart_minimization(
                    MM,
                    LM,
                    P;
                    use_threads = false,
                    checkpoint_file = ckpt,
                )
                @test r_resumed.location ≈ [-0.2, -0.2] atol = 1e-5
                @test r_resumed.value ≈ 0 atol = 1e-10
                @test length(readlines(ckpt)) == 1 + 10 + 4
            end
        finally
            rmprocs(filter(w -> w in procs(), solo_s2_pids))
        end
    end

    # 8. Transport error classification and recovery unit tests (#1).
    @testset "Transport error classification and handler unit tests" begin
        io_err = Base.IOError("stream is closed or unusable", 0)
        eof_err = EOFError()

        c_io = MultistartOptimization._classify_remote_error(3, io_err, 2)
        @test c_io isa MultistartOptimization._DistTransportError
        @test c_io.index == 3
        @test c_io.dispatch_epoch == 2

        c_eof = MultistartOptimization._classify_remote_error(4, eof_err, 1)
        @test c_eof isa MultistartOptimization._DistTransportError

        tf_io = _make_task_failed(io_err)
        @test tf_io isa TaskFailedException
        @test MultistartOptimization._classify_remote_error(5, tf_io, 0) isa
              MultistartOptimization._DistTransportError

        tf_eof = _make_task_failed(eof_err)
        @test MultistartOptimization._classify_remote_error(6, tf_eof, 0) isa
              MultistartOptimization._DistTransportError

        # RemoteException / CapturedException wrapping IOError/EOFError stay fatal.
        rem_io = RemoteException(2, CapturedException(io_err, Any[]))
        @test MultistartOptimization._classify_remote_error(7, rem_io, 0) isa
              MultistartOptimization._DistFatal
        cap_eof = CapturedException(eof_err, Any[])
        @test MultistartOptimization._classify_remote_error(8, cap_eof, 0) isa
              MultistartOptimization._DistFatal
        tf_rem = _make_task_failed(rem_io)
        @test MultistartOptimization._classify_remote_error(9, tf_rem, 0) isa
              MultistartOptimization._DistFatal

        # Worker exit, empty pool, and generic errors classify accurately.
        c_died = MultistartOptimization._classify_remote_error(
            10,
            ProcessExitedException(4),
            0,
        )
        @test c_died isa MultistartOptimization._DistWorkerDied
        @test c_died.worker_id == 4

        c_empty = MultistartOptimization._classify_remote_error(
            11,
            ErrorException("No active worker available in pool"),
            0,
        )
        @test c_empty isa MultistartOptimization._DistNoWorkers

        c_fatal = MultistartOptimization._classify_remote_error(
            12,
            ErrorException("unexpected failure"),
            0,
        )
        @test c_fatal isa MultistartOptimization._DistFatal

        # Handler: dead worker disappears -> removes worker, increments death_epoch,
        # logs warning, and re-queues at front of queue.
        q = [20, 30]
        alive = Set([1, 999_999])
        msg_dead = MultistartOptimization._DistTransportError(10, io_err, 0)
        new_epoch = @test_logs(
            (:warn, r"Transport error"),
            MultistartOptimization._handle_transport_error!(
                q,
                alive,
                msg_dead,
                0,
                "Stage 1",
                "index";
                timeout_s = 0.05,
                poll_s = 0.01,
            ),
        )
        @test new_epoch == 1
        @test alive == Set([1])
        @test q == [10, 20, 30]

        # Handler: stale dispatch_epoch < death_epoch -> re-queues immediately without
        # polling or changing death_epoch.
        q_stale = [20]
        alive_live = Set([1])
        msg_stale = MultistartOptimization._DistTransportError(15, io_err, 0)
        epoch_after = MultistartOptimization._handle_transport_error!(
            q_stale,
            alive_live,
            msg_stale,
            1,
            "Stage 2",
            "start";
            timeout_s = 0.05,
            poll_s = 0.01,
        )
        @test epoch_after == 1
        @test alive_live == Set([1])
        @test q_stale == [15, 20]

        # Handler: stale dispatch_epoch < death_epoch with an additional deregistered
        # worker -> prunes dead worker, increments death_epoch, and re-queues without
        # polling.
        q_stale_dead = [20]
        alive_stale_dead = Set([1, 999_999])
        epoch_stale_dead = MultistartOptimization._handle_transport_error!(
            q_stale_dead,
            alive_stale_dead,
            msg_stale,
            1,
            "Stage 2",
            "start";
            timeout_s = 0.05,
            poll_s = 0.01,
        )
        @test epoch_stale_dead == 2
        @test alive_stale_dead == Set([1])
        @test q_stale_dead == [15, 20]

        # Handler: no worker exited -> throws original IOError after short timeout.
        q_fail = [20]
        alive_only_master = Set([1])
        msg_live = MultistartOptimization._DistTransportError(16, io_err, 0)
        thrown = try
            MultistartOptimization._handle_transport_error!(
                q_fail,
                alive_only_master,
                msg_live,
                0,
                "Stage 1",
                "index";
                timeout_s = 0.05,
                poll_s = 0.01,
            )
            nothing
        catch err
            err
        end
        @test thrown === io_err
        @test q_fail == [20]
    end

    # 9. Real socket IOError integration test during Stage 1 recovery (#1).
    @testset "Real socket IOError recovery onto surviving worker" begin
        fault_pids = _spawn_test_workers(2)
        victim = fault_pids[1]
        survivor = fault_pids[2]
        try
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "transport_fault.jsonl")
                fault_pool = _TransportFaultPool(
                    WorkerPool(fault_pids),
                    victim,
                    Threads.Atomic{Bool}(false),
                )
                P = MinimizationProblem(_dist_slow_sphere, [-2.0, -2.0], [2.0, 2.0])
                MM = TikTak(10; keep_ratio = 0.3)
                LM = NLopt_local_method(NLopt.LN_BOBYQA)

                r = @test_logs(
                    (:warn, r"Transport error"),
                    match_mode = :any,
                    multistart_minimization(
                        MM,
                        LM,
                        P;
                        use_distributed = true,
                        worker_pool = fault_pool,
                        checkpoint_file = ckpt,
                    ),
                )
                @test fault_pool.triggered[]
                @test r.location ≈ [0.1, 0.1] atol = 1e-5
                @test r.value ≈ 0 atol = 1e-10
                recs = [_jparse(l) for l in readlines(ckpt)]
                @test count(rec -> rec["type"] == "stage1", recs) == 10
                s2_recs = [rec for rec in recs if rec["type"] == "stage2"]
                @test length(s2_recs) == 3
                @test all(rec -> rec["worker"] == survivor, s2_recs)
            end
        finally
            rmprocs(filter(w -> w in procs(), fault_pids))
        end
    end

    # 10. Default CachingPool ownership, callable struct support, and no ref leak (#7).
    @testset "Default CachingPool cleanup prevents PGRP.refs leak" begin
        leak_pids = _spawn_test_workers(2)
        try
            pool_def, _, owns_def = MultistartOptimization._resolve_worker_pool(nothing)
            @test pool_def isa CachingPool
            @test owns_def == true
            clear!(pool_def)

            wp_user = WorkerPool(leak_pids)
            pool_user, _, owns_user = MultistartOptimization._resolve_worker_pool(wp_user)
            @test pool_user === wp_user
            @test owns_user == false

            GC.gc()
            yield()
            sleep(0.1)
            baseline = [
                remotecall_fetch(
                    () -> (GC.gc(); length(Distributed.PGRP.refs)),
                    pid,
                ) for pid in leak_pids
            ]

            P_callable = MinimizationProblem(
                _DistCallableSphere([0.2, -0.3]),
                [-2.0, -2.0],
                [2.0, 2.0],
            )
            MM = TikTak(10; keep_ratio = 0.3)
            LM = NLopt_local_method(NLopt.LN_BOBYQA)

            for _ in 1:2
                r = multistart_minimization(MM, LM, P_callable; use_distributed = true)
                @test r.location ≈ [0.2, -0.3] atol = 1e-5
                @test r.value ≈ 0 atol = 1e-10
            end

            # Even if checkpoint validation throws, the internal CachingPool is cleared.
            mktempdir() do tmpdir
                bad_ckpt = joinpath(tmpdir, "bad_header.jsonl")
                write(bad_ckpt, "not valid json\n")
                @test_throws ArgumentError multistart_minimization(
                    MM,
                    LM,
                    P_callable;
                    use_distributed = true,
                    checkpoint_file = bad_ckpt,
                )
            end

            deadline = time() + 2.0
            counts = Int[]
            while true
                GC.gc()
                counts = [
                    remotecall_fetch(
                        () -> (GC.gc(); length(Distributed.PGRP.refs)),
                        pid,
                    ) for pid in leak_pids
                ]
                if all(counts .<= baseline) || time() >= deadline
                    break
                end
                sleep(0.05)
            end
            @test all(counts .<= baseline)
        finally
            rmprocs(filter(w -> w in procs(), leak_pids))
        end
    end
end
