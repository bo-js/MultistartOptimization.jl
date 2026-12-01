using MultistartOptimization
using Test
using Distributed: CachingPool, WorkerPool, addprocs, procs, remotecall_eval, rmprocs
using NLopt: NLopt

include("distributed_helpers.jl")

function _spawn_test_workers(n::Int)
    proj = Base.active_project()
    helper_file = joinpath(@__DIR__, "distributed_helpers.jl")
    pids = addprocs(n; exeflags = ["--project=$proj", "--startup-file=no"])
    remotecall_eval(Main, pids, :(include($helper_file)))
    return pids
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
end
