using MultistartOptimization
using Test
using Distributed: WorkerPool
using NLopt: NLopt

@testset "API validation" begin
    P = MinimizationProblem(x -> sum(abs2, x), [-1.0, -1.0], [1.0, 1.0])
    MM = TikTak(10; keep_ratio = 0.2)
    LM = NLopt_local_method(NLopt.LN_BOBYQA)

    @test_throws ArgumentError multistart_minimization(
        MM,
        LM,
        P;
        use_threads = true,
        use_distributed = true,
    )
    @test_throws ArgumentError multistart_minimization(
        MM,
        LM,
        P;
        use_distributed = false,
        worker_pool = WorkerPool([1]),
    )
    @test_throws ArgumentError multistart_minimization(
        MM,
        LM,
        P;
        use_distributed = true,
        worker_pool = WorkerPool(),
    )
    # Wrong-dimension and out-of-bounds prepend_points.
    @test_throws ArgumentError multistart_minimization(
        MM,
        LM,
        P;
        use_threads = false,
        prepend_points = [[0.0]],
    )
    @test_throws ArgumentError multistart_minimization(
        MM,
        LM,
        P;
        use_threads = false,
        prepend_points = [[2.0, 0.0]],
    )
    # Invalid TikTak constructor arguments rejected.
    @test_throws ArgumentError TikTak(-5)
    @test_throws ArgumentError TikTak(10; θ_min = 0.9, θ_max = 0.1)
    @test_throws ArgumentError TikTak(10; θ_min = -0.1)
    @test_throws ArgumentError TikTak(10; θ_max = 1.5)
    @test_throws ArgumentError TikTak(10; θ_pow = 0.0)
    # Degenerate TikTak with 0 Sobol points and 0 prepend_points.
    @test_throws ArgumentError multistart_minimization(
        TikTak(0, 1, 0.1, 0.995, 0.5),
        LM,
        P;
        use_threads = false,
    )
    # 0 Sobol points with a valid prepend_point succeeds.
    r = multistart_minimization(
        TikTak(0, 1, 0.1, 0.995, 0.5),
        LM,
        P;
        use_threads = false,
        prepend_points = [[0.2, -0.3]],
    )
    @test r.value ≈ 0 atol = 1e-10
    @test r.location ≈ [0.0, 0.0] atol = 1e-5

    # TikTak(0) prepend-only mode: empty prepend_points rejected, non-empty runs Stage 2
    # on all prepend points and roundtrips through checkpointing.
    @test_throws ArgumentError multistart_minimization(
        TikTak(0),
        LM,
        P;
        use_threads = false,
    )
    starts_t0 = Vector{Vector{Float64}}()
    function track_t0(prob, x)
        push!(starts_t0, copy(x))
        return local_minimization(LM, prob, x)
    end
    r_t0 = multistart_minimization(
        TikTak(0),
        track_t0,
        P;
        use_threads = false,
        prepend_points = [[0.4, -0.4], [-0.2, 0.3]],
    )
    @test length(starts_t0) == 2
    @test r_t0.value ≈ 0 atol = 1e-10
    @test r_t0.location ≈ [0.0, 0.0] atol = 1e-5

    mktempdir() do tmpdir
        ckpt_t0 = joinpath(tmpdir, "tiktak0.jsonl")
        r_t0_ckpt = multistart_minimization(
            TikTak(0),
            LM,
            P;
            use_threads = false,
            prepend_points = [[0.4, -0.4], [-0.2, 0.3]],
            checkpoint_file = ckpt_t0,
        )
        @test r_t0_ckpt.value ≈ 0 atol = 1e-10
        raw_t0 = readlines(ckpt_t0)
        @test length(raw_t0) == 1 + 2 + 2

        # Resuming completed TikTak(0) checkpoint performs 0 evaluations.
        obj_calls_t0 = Ref(0)
        local_calls_t0 = Ref(0)
        obj_at_s2_entry = Ref(-1)
        P_count_t0 = MinimizationProblem(
            x -> (obj_calls_t0[] += 1; sum(abs2, x)),
            [-1.0, -1.0],
            [1.0, 1.0],
        )
        function count_lm_t0(prob, x)
            local_calls_t0[] += 1
            if obj_at_s2_entry[] == -1
                obj_at_s2_entry[] = obj_calls_t0[]
            end
            return local_minimization(LM, prob, x)
        end
        r_t0_done = multistart_minimization(
            TikTak(0),
            count_lm_t0,
            P_count_t0;
            use_threads = false,
            prepend_points = [[0.4, -0.4], [-0.2, 0.3]],
            checkpoint_file = ckpt_t0,
        )
        @test obj_calls_t0[] == 0
        @test local_calls_t0[] == 0
        @test r_t0_done.value == r_t0_ckpt.value

        # Resuming partial Stage 2 TikTak(0) checkpoint runs only the remaining 1 start.
        ckpt_t0_partial = joinpath(tmpdir, "tiktak0_partial.jsonl")
        open(ckpt_t0_partial, "w") do io
            for line in raw_t0[1:4]
                println(io, line)
            end
        end
        obj_calls_t0[] = 0
        local_calls_t0[] = 0
        obj_at_s2_entry[] = -1
        r_t0_resumed = multistart_minimization(
            TikTak(0),
            count_lm_t0,
            P_count_t0;
            use_threads = false,
            prepend_points = [[0.4, -0.4], [-0.2, 0.3]],
            checkpoint_file = ckpt_t0_partial,
        )
        @test obj_at_s2_entry[] == 0
        @test local_calls_t0[] == 1
        @test r_t0_resumed.value ≈ 0 atol = 1e-10
        @test length(readlines(ckpt_t0_partial)) == 5
    end
end

@testset "NLopt_local_method ftol_rel and initial_step" begin
    P = MinimizationProblem(x -> sum(abs2, x .- 0.25), [-2.0, -2.0, -2.0], [2.0, 2.0, 2.0])
    MM = TikTak(20; keep_ratio = 0.2)

    # Defaults preserved.
    lm_default = NLopt_local_method(NLopt.LN_BOBYQA)
    @test lm_default.ftol_rel == 0.0
    @test lm_default.initial_step === nothing

    # ftol_rel triggers :FTOL_REACHED when loose on an objective with non-zero minimum.
    P_nonzero = MinimizationProblem(
        x -> 1.0 + sum(abs2, x .- 0.25),
        [-2.0, -2.0, -2.0],
        [2.0, 2.0, 2.0],
    )
    lm_ftol = NLopt_local_method(
        NLopt.LN_SBPLX;
        xtol_abs = 1e-12,
        xtol_rel = 1e-12,
        ftol_rel = 1e-2,
    )
    res_ftol = local_minimization(lm_ftol, P_nonzero, [1.5, -1.5, 1.0])
    @test res_ftol !== nothing
    @test res_ftol.ret == :FTOL_REACHED

    # Scalar initial_step.
    lm_scalar = NLopt_local_method(NLopt.LN_BOBYQA; initial_step = 0.25)
    @test lm_scalar.initial_step == 0.25
    r_scalar = multistart_minimization(MM, lm_scalar, P; use_threads = false)
    @test r_scalar.location ≈ fill(0.25, 3) atol = 1e-5
    @test r_scalar.value ≈ 0 atol = 1e-10

    # Vector initial_step.
    lm_vec = NLopt_local_method(NLopt.LN_BOBYQA; initial_step = [0.1, 0.2, 0.3])
    @test lm_vec.initial_step == [0.1, 0.2, 0.3]
    r_vec = multistart_minimization(MM, lm_vec, P; use_threads = false)
    @test r_vec.location ≈ fill(0.25, 3) atol = 1e-5
    @test r_vec.value ≈ 0 atol = 1e-10

    # Negative initial_step and LN_NELDERMEAD support.
    lm_nm = NLopt_local_method(NLopt.LN_NELDERMEAD; initial_step = -0.2, ftol_rel = 1e-8)
    r_nm = multistart_minimization(MM, lm_nm, P; use_threads = false)
    @test r_nm.location ≈ fill(0.25, 3) atol = 1e-3
    @test r_nm.value ≈ 0 atol = 1e-6

    # Invalid initial_step and ftol_rel values rejected (preventing NLopt C faults).
    for bad_step in ("bad", true, [true, true, true], 0.0, [0.1, 0.0, 0.1], NaN,
                     [0.1, NaN, 0.1], Inf, Float64[])
        @test_throws ArgumentError NLopt_local_method(
            NLopt.LN_BOBYQA;
            initial_step = bad_step,
        )
    end
    for bad_ftol in (-1.0, NaN, Inf, true)
        @test_throws ArgumentError NLopt_local_method(
            NLopt.LN_BOBYQA;
            ftol_rel = bad_ftol,
        )
    end

    # Fail-fast dimension check on vector initial_step in multistart_minimization and
    # direct local_minimization (0 objective evaluations, no checkpoint file created).
    eval_count = Ref(0)
    P_count = MinimizationProblem(
        x -> (eval_count[] += 1; sum(abs2, x .- 0.25)),
        [-2.0, -2.0, -2.0],
        [2.0, 2.0, 2.0],
    )
    lm_bad_dim = NLopt_local_method(NLopt.LN_BOBYQA; initial_step = [0.1, 0.2])
    mktempdir() do tmpdir
        ckpt_bad_dim = joinpath(tmpdir, "should_not_exist.jsonl")
        @test_throws ArgumentError multistart_minimization(
            MM,
            lm_bad_dim,
            P_count;
            use_threads = false,
            checkpoint_file = ckpt_bad_dim,
        )
        @test eval_count[] == 0
        @test !isfile(ckpt_bad_dim)
    end
    @test_throws ArgumentError local_minimization(lm_bad_dim, P_count, [0.5, 0.5, 0.5])
    @test eval_count[] == 0
end

@testset "Warm-start prepend_points ranked jointly in Stage 1" begin
    # Objective: sphere centered at [0, 0].
    P = MinimizationProblem(x -> sum(abs2, x), [-5.0, -5.0], [5.0, 5.0])
    MM = TikTak(20; keep_ratio = 0.2)  # initial_N = 4

    # A terrible warm start at [5.0, 5.0] (value = 50.0) should be outranked by Sobol
    # points and never launched as a Stage 2 start.
    starts_seen = Vector{Vector{Float64}}()
    function record_local(prob, x)
        push!(starts_seen, copy(x))
        return (location = zeros(2), value = 0.0)
    end
    multistart_minimization(
        MM,
        record_local,
        P;
        use_threads = false,
        prepend_points = [[5.0, 5.0]],
    )
    @test length(starts_seen) == 4
    @test all(x -> !(x ≈ [5.0, 5.0]), starts_seen)

    # A great warm start at [0.01, -0.01] (value = 2e-4) ranks #1 and is start #1 (theta=0).
    empty!(starts_seen)
    good_ws = [0.01, -0.01]
    multistart_minimization(
        MM,
        record_local,
        P;
        use_threads = false,
        prepend_points = [good_ws],
    )
    @test length(starts_seen) == 4
    @test starts_seen[1] == good_ws

    # A failing / NaN warm start is caught with warning and filtered out.
    bad_ws = [1.234, -2.345]
    P_bad = MinimizationProblem(
        x -> x == bad_ws ? NaN : sum(abs2, x),
        [-5.0, -5.0],
        [5.0, 5.0],
    )
    empty!(starts_seen)
    res = @test_logs (:warn, r"Stage 1 index 1") multistart_minimization(
        MM,
        record_local,
        P_bad;
        use_threads = false,
        prepend_points = [bad_ws],
    )
    @test res.value == 0.0
    @test all(x -> x != bad_ws, starts_seen)
end

@testset "Tweak 1: theta = 0 until first valid local minimum returns" begin
    P = MinimizationProblem(x -> sum(abs2, x), [-2.0, -2.0], [2.0, 2.0])
    MM = TikTak(10; keep_ratio = 0.4)  # initial_N = 4

    # Compute the exact sorted Stage 1 points.
    s1 = MultistartOptimization.sobol_starting_points(P, 10, false)
    kept = MultistartOptimization._keep_lowest(s1, 4)

    # First local start returns `nothing` (fails), second returns a valid minimum at [0, 0].
    # Start 1 AND start 2 must both launch with theta = 0 (unblended s_1 and s_2).
    # Starts 3 and 4 must blend toward [0.0, 0.0] with _weight_parameter(MM, k).
    starts_seen = Vector{Vector{Float64}}()
    call_count = Ref(0)
    function staged_local(prob, x)
        call_count[] += 1
        push!(starts_seen, copy(x))
        if call_count[] == 1
            return nothing
        end
        return (location = [0.0, 0.0], value = 0.0)
    end

    res = multistart_minimization(MM, staged_local, P; use_threads = false)
    @test res.location == [0.0, 0.0]
    @test res.value == 0.0
    @test length(starts_seen) == 4
    @test starts_seen[1] == kept[1].location
    @test starts_seen[2] == kept[2].location
    θ3 = MultistartOptimization._weight_parameter(MM, 3)
    θ4 = MultistartOptimization._weight_parameter(MM, 4)
    @test starts_seen[3] ≈ (1 - θ3) .* kept[3].location
    @test starts_seen[4] ≈ (1 - θ4) .* kept[4].location

    # Exact-tie warm start: Stage 1 best already attains 0.0, so start 1 does not
    # strictly improve on Stage 1, yet blending must still activate for starts 2..4.
    kept_ws = MultistartOptimization._keep_lowest(
        vcat([(location = [0.0, 0.0], value = 0.0)], s1),
        4,
    )
    starts_seen_tie = Vector{Vector{Float64}}()
    function tie_local(prob, x)
        push!(starts_seen_tie, copy(x))
        return (location = [0.0, 0.0], value = 0.0)
    end
    res_tie = multistart_minimization(
        MM,
        tie_local,
        P;
        use_threads = false,
        prepend_points = [[0.0, 0.0]],
    )
    @test res_tie.location == [0.0, 0.0]
    @test res_tie.value == 0.0
    @test length(starts_seen_tie) == 4
    @test starts_seen_tie[1] == [0.0, 0.0]
    for k in 2:4
        θk = MultistartOptimization._weight_parameter(MM, k)
        @test starts_seen_tie[k] ≈ (1 - θk) .* kept_ws[k].location
    end
end

@testset "Tweak 2: filter out Inf Stage 1 points before Stage 2" begin
    # Only points inside the small ball ||x||^2 < 0.4 return finite values.
    function sparse_obj(x)
        r2 = sum(abs2, x)
        return r2 < 0.4 ? r2 : Inf
    end
    P = MinimizationProblem(sparse_obj, [-2.0, -2.0], [2.0, 2.0])
    MM = TikTak(40; keep_ratio = 0.5)  # initial_N = 20

    s1 = MultistartOptimization.sobol_starting_points(P, 40, false)
    n_finite = count(p -> p.value < Inf, s1)
    @test 0 < n_finite < 20

    starts_seen = Vector{Vector{Float64}}()
    function track_local(prob, x)
        push!(starts_seen, copy(x))
        return (location = [0.0, 0.0], value = 0.0)
    end
    res = multistart_minimization(MM, track_local, P; use_threads = false)
    @test res.value == 0.0
    @test length(starts_seen) == n_finite
    # Every start launched must have finite objective value.
    @test all(x -> isfinite(sparse_obj(x)), starts_seen)
    # Weight schedule ramps across actual keep_count = n_finite (< initial_N = 20), so the
    # last start blends with theta == θ_max toward best = [0.0, 0.0].
    kept_finite = MultistartOptimization._keep_lowest(
        filter(p -> p.value < Inf, s1),
        n_finite,
    )
    @test starts_seen[end] ≈ (1 - MM.θ_max) .* kept_finite[end].location

    # All Stage 1 points Inf -> graceful fallback with warning, 0 local calls.
    P_all_inf = MinimizationProblem(_ -> Inf, [-1.0, -1.0], [1.0, 1.0])
    local_calls = Ref(0)
    res_inf = @test_logs (:warn, r"All Stage 1") multistart_minimization(
        TikTak(10; keep_ratio = 0.5),
        (prob, x) -> (local_calls[] += 1; (location = x, value = 0.0)),
        P_all_inf;
        use_threads = false,
    )
    @test local_calls[] == 0
    @test res_inf.value == Inf
    @test length(res_inf.location) == 2
end

@testset "Fault tolerance: objective & local solver errors and NaNs" begin
    # Objective throws on x[1] < 0, returns NaN on x[2] < 0, finite elsewhere.
    function flaky_obj(x)
        x[1] < 0 && throw(DomainError(x[1], "negative x1"))
        x[2] < 0 && return NaN
        return sum(abs2, x .- 0.5)
    end
    P = MinimizationProblem(flaky_obj, [-1.0, -1.0], [1.0, 1.0])
    MM = TikTak(30; keep_ratio = 0.2)
    LM = NLopt_local_method(NLopt.LN_BOBYQA)

    # Suppress expected warnings while checking at least one warning fires.
    r = @test_logs (:warn, r"Stage 1") match_mode = :any multistart_minimization(
        MM,
        LM,
        P;
        use_threads = false,
    )
    @test r.location ≈ [0.5, 0.5] atol = 1e-4
    @test r.value ≈ 0 atol = 1e-8

    # Local solver throws, returns NaN value, returns NaN location with tiny value,
    # returns wrong-dimension location, and returns Inf value — none may crash or corrupt
    # `best`.
    P_clean = MinimizationProblem(x -> sum(abs2, x), [-1.0, -1.0], [1.0, 1.0])
    step = Ref(0)
    function flaky_local(prob, x)
        step[] += 1
        if step[] == 1
            error("solver exploded")
        elseif step[] == 2
            return (location = [0.0, 0.0], value = NaN)
        elseif step[] == 3
            return (location = [NaN, 0.0], value = -1e9)
        elseif step[] == 4
            return (location = [0.0], value = -1e9)
        elseif step[] == 5
            return (location = [0.0, 0.0], value = Inf)
        else
            return (location = [0.0, 0.0], value = 0.0)
        end
    end
    r_local = @test_logs(
        (:warn, r"solver exploded"),
        (:warn, r"Non-acceptable local minimum"),
        (:warn, r"Non-acceptable local minimum"),
        (:warn, r"Non-acceptable local minimum"),
        multistart_minimization(
            TikTak(30; keep_ratio = 0.2),  # initial_N = 6
            flaky_local,
            P_clean;
            use_threads = false,
        ),
    )
    @test r_local.location == [0.0, 0.0]
    @test r_local.value == 0.0
end

@testset "Threaded Stage 1 determinism" begin
    P = MinimizationProblem(x -> sum(abs2, x .- 0.3), fill(-3.0, 4), fill(3.0, 4))
    MM = TikTak(40; keep_ratio = 0.2)
    LM = NLopt_local_method(NLopt.LN_BOBYQA)

    r_serial = multistart_minimization(MM, LM, P; use_threads = false)
    for _ in 1:3
        r_threaded = multistart_minimization(MM, LM, P; use_threads = true)
        @test r_threaded.value ≈ r_serial.value atol = 1e-12
        @test r_threaded.location ≈ r_serial.location atol = 1e-8
    end
end
