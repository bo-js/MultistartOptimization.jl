using MultistartOptimization
using Test
using NLopt: NLopt

@testset "JSONL parser and writer roundtrip" begin
    _jparse = MultistartOptimization._json_parse
    function _jwrite(x)
        buf = IOBuffer()
        MultistartOptimization._json_write(buf, x)
        return String(take!(buf))
    end

    # Strings with escapes, control chars, backslashes, quotes, Unicode, surrogate pairs.
    s = "line1\nline2\t\"quoted\"\\path\\C:\b\f\r\x01£θ"
    encoded = _jwrite(s)
    @test !occursin('\n', encoded)
    @test _jparse(encoded) == s
    @test _jparse("\"\\uD83D\\uDE80\"") == "🚀"
    @test _jparse("\"a\\/b\"") == "a/b"

    # Numbers and special floats.
    for x in (0.0, -0.0, 1.0, -42.5, 1e-300, 1e300, Float64(pi))
        @test _jparse(_jwrite(x)) == x
    end
    @test _jwrite(Inf) == "\"Inf\""
    @test _jwrite(-Inf) == "\"-Inf\""
    @test _jparse(_jwrite(42)) === Int64(42)
    @test _jparse(_jwrite(-7)) === Int64(-7)
    @test _jparse(_jwrite(true)) === true
    @test _jparse(_jwrite(false)) === false
    @test _jparse(_jwrite(nothing)) === nothing

    # Nested structures.
    @test _jparse("{\"a\":[1,2.5,true,false,null,{\"b\":\"ok\"}]}") ==
          Dict("a" => Any[1, 2.5, true, false, nothing, Dict("b" => "ok")])
    @test _jparse("[]") == Any[]
    @test _jparse("{}") == Dict{String, Any}()

    # Invalid JSON rejected.
    for bad in (
        "",
        "{",
        "{\"a\":1,}",
        "[1,2,]",
        "01",
        "NaN",
        "\"unterminated",
        "\"raw\nnewline\"",
        "\"\\uD800\"",
        "{\"a\":1} trailing",
    )
        @test_throws ArgumentError _jparse(bad)
    end
end

@testset "Checkpointing, resume, and crash recovery" begin
    _jparse = MultistartOptimization._json_parse

    mktempdir() do tmpdir
        # 1. Full run writes valid JSONL with header, stage1, stage2, and escaped errors.
        ckpt = joinpath(tmpdir, "sub", "run.jsonl")
        ws = [0.2, -0.2]
        err_pt = [1.5, 1.5]
        function obj_with_err(x)
            if x == err_pt
                error("boom \"quote\"\nC:\\win\\path")
            end
            return sum(abs2, x .- 0.1)
        end
        P = MinimizationProblem(obj_with_err, [-2.0, -2.0], [2.0, 2.0])
        MM = TikTak(10; keep_ratio = 0.3)  # initial_N = 3
        LM = NLopt_local_method(NLopt.LN_BOBYQA)

        r_full = @test_logs (:warn, r"boom") multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt,
        )
        @test isfile(ckpt)
        @test r_full.location ≈ [0.1, 0.1] atol = 1e-5
        @test r_full.value ≈ 0 atol = 1e-10

        lines = readlines(ckpt)
        # 1 header + 12 stage1 (2 prepend + 10 sobol) + 3 stage2 = 16 lines.
        @test length(lines) == 16
        recs = [_jparse(line) for line in lines]
        @test recs[1]["type"] == "header"
        @test recs[1]["dim"] == 2
        @test recs[1]["theta_min"] == MM.θ_min
        @test recs[1]["theta_max"] == MM.θ_max
        @test recs[1]["theta_pow"] == MM.θ_pow
        @test recs[1]["n_prepend"] == 2
        @test recs[2]["type"] == "stage1"
        @test recs[2]["source"] == "prepend"
        @test recs[3]["type"] == "stage1"
        @test recs[3]["source"] == "prepend"
        @test recs[3]["ok"] == false
        @test recs[3]["value"] == "Inf"
        @test occursin("boom \"quote\"\nC:\\win\\path", recs[3]["error"])
        @test recs[4]["source"] == "sobol"
        @test count(r -> r["type"] == "stage2", recs) == 3

        # 2. Resuming an already-completed checkpoint performs 0 evaluations.
        obj_calls = Ref(0)
        local_calls = Ref(0)
        P_count = MinimizationProblem(
            x -> (obj_calls[] += 1; obj_with_err(x)),
            [-2.0, -2.0],
            [2.0, 2.0],
        )
        function counting_lm(prob, x)
            local_calls[] += 1
            return local_minimization(LM, prob, x)
        end
        r_done = multistart_minimization(
            MM,
            counting_lm,
            P_count;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt,
        )
        @test obj_calls[] == 0
        @test local_calls[] == 0
        @test r_done.value == r_full.value
        @test r_done.location == r_full.location
        @test r_done.ret == r_full.ret

        # 3. Resume after mid-Stage-1 crash WITH truncated trailing line.
        ckpt_s1 = joinpath(tmpdir, "crash_s1.jsonl")
        open(ckpt_s1, "w") do io
            for line in lines[1:6]  # header + first 5 stage1 records
                println(io, line)
            end
            write(io, "{\"type\":\"stage1\",\"index\":6,\"loca")  # truncated, no \n
        end
        obj_calls[] = 0
        local_calls[] = 0
        r_s1 = @test_logs(
            (:warn, r"Ignoring truncated trailing line"),
            multistart_minimization(
                MM,
                counting_lm,
                P_count;
                use_threads = false,
                prepend_points = [ws, err_pt],
                checkpoint_file = ckpt_s1,
            ),
        )
        # Only remaining 7 stage1 points + local opt evals ran; all 3 stage2 runs executed.
        @test local_calls[] == 3
        @test r_s1.location ≈ [0.1, 0.1] atol = 1e-5
        @test r_s1.value ≈ 0 atol = 1e-10
        # Every line in the recovered checkpoint is now valid JSON!
        recovered_lines = readlines(ckpt_s1)
        @test length(recovered_lines) == 16
        @test all(l -> _jparse(l) isa Dict{String, Any}, recovered_lines)

        # 4. Resume after Stage 1 complete + partial out-of-order Stage 2 (starts 1 & 3
        # done, start 2 missing), AND last line missing trailing newline.
        ckpt_s2 = joinpath(tmpdir, "crash_s2.jsonl")
        open(ckpt_s2, "w") do io
            for line in lines[1:13]  # header + all 12 stage1
                println(io, line)
            end
            println(io, lines[14])  # stage2 index 1
            write(io, lines[16])    # stage2 index 3, NO trailing \n
        end
        obj_calls[] = 0
        local_calls[] = 0
        P_s2_only = MinimizationProblem(
            x -> (obj_calls[] += 1; sum(abs2, x .- 0.1)),
            [-2.0, -2.0],
            [2.0, 2.0],
        )
        r_s2 = multistart_minimization(
            MM,
            (prob, x) -> (local_calls[] += 1; (location = [0.5, 0.5], value = 10.0)),
            P_s2_only;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_s2,
        )
        @test obj_calls[] == 0      # 0 Stage 1 evals re-run!
        @test local_calls[] == 1    # Only missing Stage 2 start #2 ran!
        # Best from checkpoint (value ~ 0) preserved over worse new local min (10.0)!
        @test r_s2.value ≈ 0 atol = 1e-10
        @test r_s2.location ≈ [0.1, 0.1] atol = 1e-5
        s2_lines = readlines(ckpt_s2)
        @test length(s2_lines) == 16
        @test all(l -> _jparse(l) isa Dict{String, Any}, s2_lines)

        # 5. Header mismatch validation (must throw ArgumentError without overwriting).
        P_bad_dim = MinimizationProblem(x -> sum(abs2, x), [-2.0], [2.0])
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P_bad_dim;
            use_threads = false,
            checkpoint_file = ckpt,
        )
        P_bad_bounds = MinimizationProblem(x -> sum(abs2, x), [-3.0, -2.0], [2.0, 2.0])
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P_bad_bounds;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt,
        )
        @test_throws ArgumentError multistart_minimization(
            TikTak(20; keep_ratio = 0.3),
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt,
        )
        @test_throws ArgumentError multistart_minimization(
            TikTak(10; keep_ratio = 0.5),
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt,
        )
        @test_throws ArgumentError multistart_minimization(
            TikTak(10; keep_ratio = 0.3, θ_min = 0.2),
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt,
        )
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws],
            checkpoint_file = ckpt,
        )

        # 6. Corrupted interior line and corrupted header both throw ArgumentError.
        ckpt_corrupt_interior = joinpath(tmpdir, "corrupt_interior.jsonl")
        open(ckpt_corrupt_interior, "w") do io
            println(io, lines[1])
            println(io, "{not valid json")
            println(io, lines[3])
        end
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_corrupt_interior,
        )

        ckpt_corrupt_header = joinpath(tmpdir, "corrupt_header.jsonl")
        write(ckpt_corrupt_header, "not json at all\n")
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_corrupt_header,
        )

        # 7. Existing 0-byte file starts cleanly as fresh checkpoint.
        ckpt_empty = joinpath(tmpdir, "empty.jsonl")
        touch(ckpt_empty)
        P_simple = MinimizationProblem(x -> sum(abs2, x), [-1.0, -1.0], [1.0, 1.0])
        r_empty = multistart_minimization(
            TikTak(8; keep_ratio = 0.25),
            LM,
            P_simple;
            use_threads = false,
            checkpoint_file = ckpt_empty,
        )
        @test r_empty.value ≈ 0 atol = 1e-10
        @test length(readlines(ckpt_empty)) == 1 + 8 + 2

        # 8. Threaded Stage 1 + checkpoint produces valid, complete JSONL.
        ckpt_thr = joinpath(tmpdir, "threaded.jsonl")
        r_thr = multistart_minimization(
            TikTak(30; keep_ratio = 0.2),
            LM,
            P_simple;
            use_threads = true,
            checkpoint_file = ckpt_thr,
        )
        @test r_thr.value ≈ 0 atol = 1e-10
        thr_lines = readlines(ckpt_thr)
        @test length(thr_lines) == 1 + 30 + 6
        thr_recs = [_jparse(l) for l in thr_lines]
        s1_indices = sort([r["index"] for r in thr_recs if r["type"] == "stage1"])
        @test s1_indices == collect(1:30)

        # 9. Trailing blank line with newline is stripped so repeated resumes succeed.
        ckpt_blank = joinpath(tmpdir, "trailing_blank.jsonl")
        open(ckpt_blank, "w") do io
            println(io, lines[1])
            println(io, lines[2])
            println(io, "")
        end
        r_blank1 = @test_logs (:warn, r"boom") multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_blank,
        )
        @test r_blank1.value ≈ 0 atol = 1e-10
        r_blank2 = multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_blank,
        )
        @test r_blank2.value == r_blank1.value
        @test length(readlines(ckpt_blank)) == 16

        # 10. Semantically corrupted complete JSON line at EOF throws ArgumentError
        # instead of being silently treated as a truncated trailing line.
        ckpt_bad_eof = joinpath(tmpdir, "bad_eof.jsonl")
        open(ckpt_bad_eof, "w") do io
            println(io, lines[1])
            println(io, lines[2])
            println(
                io,
                "{\"type\":\"stage1\",\"index\":999,\"source\":\"sobol\"," *
                "\"location\":[0.0,0.0],\"value\":0.0,\"ok\":true}",
            )
        end
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_bad_eof,
        )

        # 11. Duplicate Stage 2 records: latest record wins without leaking stale value.
        ckpt_dup = joinpath(tmpdir, "dup_s2.jsonl")
        open(ckpt_dup, "w") do io
            for line in lines[1:13]  # header + all 12 stage1
                println(io, line)
            end
            println(
                io,
                "{\"type\":\"stage2\",\"index\":1,\"theta\":0.0," *
                "\"start_location\":[0.0,0.0],\"location\":[0.0,0.0]," *
                "\"value\":-100.0,\"ok\":true}",
            )
            println(
                io,
                "{\"type\":\"stage2\",\"index\":1,\"theta\":0.0," *
                "\"start_location\":[0.0,0.0],\"location\":[0.5,0.5]," *
                "\"value\":5.0,\"ok\":true}",
            )
        end
        r_dup = multistart_minimization(
            MM,
            (prob, x) -> (location = [0.2, 0.2], value = 0.08),
            P_s2_only;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_dup,
        )
        @test r_dup.value == 0.08

        # 12. Stage 2 record present while Stage 1 is incomplete throws ArgumentError.
        ckpt_inconsistent = joinpath(tmpdir, "inconsistent.jsonl")
        open(ckpt_inconsistent, "w") do io
            println(io, lines[1])
            println(io, lines[2])
            println(io, lines[14])  # stage2 before stage1 finished
        end
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_inconsistent,
        )

        # 13. CRLF (Windows) line endings + truncated tail resumes cleanly.
        ckpt_crlf = joinpath(tmpdir, "crlf.jsonl")
        open(ckpt_crlf, "w") do io
            write(io, lines[1], "\r\n", lines[2], "\r\n", "{\"type\":\"stage1\",\"ind")
        end
        r_crlf = @test_logs(
            (:warn, r"Ignoring truncated trailing line"),
            match_mode = :any,
            multistart_minimization(
                MM,
                LM,
                P;
                use_threads = false,
                prepend_points = [ws, err_pt],
                checkpoint_file = ckpt_crlf,
            ),
        )
        @test r_crlf.value ≈ 0 atol = 1e-10
        @test length(readlines(ckpt_crlf)) == 16

        # 14. Newline-terminated syntactically corrupt final line throws ArgumentError
        # instead of being treated as a mid-write truncated tail.
        ckpt_corrupt_nl_eof = joinpath(tmpdir, "corrupt_nl_eof.jsonl")
        open(ckpt_corrupt_nl_eof, "w") do io
            println(io, lines[1])
            println(io, lines[2])
            println(io, "{not valid json")
        end
        @test_throws ArgumentError multistart_minimization(
            MM,
            LM,
            P;
            use_threads = false,
            prepend_points = [ws, err_pt],
            checkpoint_file = ckpt_corrupt_nl_eof,
        )
        @test length(readlines(ckpt_corrupt_nl_eof)) == 3
    end
end
