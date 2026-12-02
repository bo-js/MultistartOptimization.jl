# AGENTS.md

Guidance, architecture notes, invariants, and workflow rules for coding agents working on this fork of `MultistartOptimization.jl`.

## Overview & Fork Relationship

- **Upstream:** [`tpapp/MultistartOptimization.jl`](https://github.com/tpapp/MultistartOptimization.jl) (v0.3.1).
- **Fork:** `bo-js/MultistartOptimization.jl`, active development branch `distributed-tiktak`.
- **Downstream consumer:** `dynamicRisk.jl` tracks this fork via `[sources]` in `dynamicRisk.jl/Project.toml` (`rev = "distributed-tiktak"`). After pushing changes here, run `Pkg.update("MultistartOptimization")` in `dynamicRisk.jl` (or pin `[sources]` to a commit SHA before production HPC runs).

### Extensions over upstream

1. **Multi-node `Distributed.jl` execution** (`use_distributed = true`, `use_threads = !use_distributed`, optional `worker_pool`, defaulting to an internal `CachingPool(workers())` cleaned up via `clear!` in `finally`) across both Stage 1 (Sobol + `prepend_points` sweep) and Stage 2 (asynchronous worker-pool local searches).
2. **Stdlib-only append-only JSONL checkpointing & crash-safe resume** (`checkpoint_file` kwarg).
3. **Jointly ranked warm starts & prepend-only `TikTak(0)`:** `prepend_points` are evaluated in Stage 1 alongside the Sobol draws through the active backend and ranked together with them; `TikTak(0)` with non-empty `prepend_points` derives `effective_initial_N = length(prepend_points)`.
4. **Fault tolerance:** Objective/local-solver exceptions, `NaN`/`Bool` returns, and malformed Stage 2 `location`s are caught as `Inf` / `nothing` with `@warn`; `ProcessExitedException`s and worker-death-triggered local transport `Base.IOError`/`EOFError`s re-queue in-flight work onto surviving workers.
5. **Two algorithmic tweaks (from `serdarozkan/TikTak`):**
   - Stage 2 launches with `θ = 0.0` (unblended Stage 1 point) until the first finite local minimum returns (`has_local_minimum == true`).
   - `Inf` / failed Stage 1 points are filtered out before Stage 2 (`valid_stage1`), and `_weight_parameter` scales over `n_starts = length(kept_points)`.
6. **Optional `NLopt_local_method` keywords & validation:** `ftol_rel` (default `0.0`) and `initial_step` (default `nothing`), backwards-compatible with all upstream calls, with fail-fast vector `initial_step` dimension checks via `_validate_local_method` and `local_minimization`.

---

## Common Commands

```bash
# Run the full test suite (upstream tests + extension/checkpoint/distributed + Aqua + JET)
julia --threads=auto --project=. -e 'using Pkg; Pkg.test()'
```

Individual test files (located in `test/`, included by `test/runtests.jl`):

- `test/test_tiktak_extensions.jl` — API guards, `NLopt` options, warm starts, Stage 1/2 tweaks, fault tolerance, threaded determinism.
- `test/test_checkpoint.jl` — RFC 8259 JSONL parser/writer, header validation, truncated-tail recovery, Stage 1/2 resume.
- `test/test_distributed.jl` — Multi-process `WorkerPool` and `CachingPool` runs, worker death recovery, all-workers-dead error handling.

---

## Architecture & File Layout

- `src/MultistartOptimization.jl` — Module root; imports stdlibs (`Base.Threads`, `Dates`, `Distributed` including `CachingPool` and `clear!`) and `ArgCheck`, `DocStringExtensions`, `Sobol`; includes `generic_api.jl` → `checkpoint.jl` → `tiktak.jl`.
- `src/generic_api.jl` — Exports `MinimizationProblem`, `local_minimization`, `multistart_minimization`, `NLopt_local_method`; defines internal `_validate_local_method` hook.
- `src/checkpoint.jl` — Stdlib-only RFC 8259 JSONL writer/parser, `_CheckpointWriter`, `_CheckpointState`, `_open_or_resume_checkpoint`, `_write_stage1!`, `_write_stage2!`, `_close_checkpoint!`.
- `src/tiktak.jl` — `TikTak`, `_Stage1Worker{F} <: Function`, `_Stage2Worker{LM, MP} <: Function`, serial/threaded/distributed Stage 1 and serial/async-distributed Stage 2 runners, worker-death and local transport error handling (`_DistTransportError`, `_is_worker_exited`, `_exited_worker_id`, `_is_local_transport_error`, `_classify_remote_error`, `_wait_worker_deregistered`, `_wait_any_worker_deregistered`, `_handle_worker_died!`, `_handle_transport_error!`).
- `ext/MultistartOptimizationNLoptExt.jl` — `NLopt` weak-dep extension (`NLoptLocalMethod`, `NLopt_local_method`, `_validate_local_method`, `local_minimization`).
- `test/runtests.jl` — Runs all 5 upstream testsets, the 3 new test files above, `Aqua.test_all` + `Aqua.test_stale_deps`, and `JET.test_package`.

---

## Critical Invariants & Traps

1. **Zero new external dependencies.**
   Only Julia stdlibs (`Dates`, `Distributed`) were added to `Project.toml`. Keep `Aqua.test_all(MultistartOptimization; stale_deps = false)` and `Aqua.test_stale_deps(MultistartOptimization, ignore = [:NLopt])` passing.
2. **`JET.test_package` must pass with 0 reports.**
   Keep structs concretely or parametrically typed (worker callables, `_Dist*` channel message structs) and avoid untyped or boxed closures.
3. **NLopt C-level segfault & dimension guards.**
   `NLopt` `LN_BOBYQA` segfaults (`EXCEPTION_ACCESS_VIOLATION`) if given `initial_step = NaN`. `NLopt_local_method` must reject `Bool` (`Bool <: Real` in Julia), `NaN`, `Inf`, `0`, and empty vectors for `initial_step`, as well as negative/`NaN`/`Bool` for `ftol_rel`. Vector `initial_step` lengths are validated fail-fast against `length(lower_bounds)` via `_validate_local_method` before Stage 1 (and against `length(x)` in `local_minimization` for direct callers).
4. **Distributed workers must explicitly load `NLopt`.**
   `MultistartOptimizationNLoptExt` is a weak-dep extension; Julia's `Serialization` does **not** auto-load extensions on remote workers during deserialization. Callers using `use_distributed = true` with `NLopt_local_method` must run `@everywhere using MultistartOptimization, NLopt` (omitting `NLopt` on workers fails at the start of Stage 2 with `KeyError: ... MultistartOptimizationNLoptExt not found`). Objectives must be `@everywhere`-defined functions or callable structs, never master-only anonymous closures.
5. **Why `@async` + `remotecall_fetch` + `Channel` is used instead of `pmap`, and transport error recovery.**
   The master coordinator tasks perform pure network I/O waits (zero CPU) so the master can: (a) dynamically blend Stage 2 starts against the latest `best`, (b) flush each JSONL checkpoint line immediately on completion, and (c) re-queue in-flight work on `ProcessExitedException` or local transport `Base.IOError`/`EOFError` caused by a dying worker (`_is_local_transport_error` unwraps `TaskFailedException` only — never `RemoteException`/`CapturedException` — and `death_epoch` vs. `dispatch_epoch` prevents sibling transport errors from falsely timing out after `_DistWorkerDied` already removed the dead worker). Do not replace this with a blocking `pmap`.
6. **Two TikTak tweaks & prepend-only `TikTak(0)` support.**
   - `struct TikTak` keeps its exact 5-field upstream definition; when `quasirandom_N == 0 && initial_N == 0` (i.e. `TikTak(0)`), `multistart_minimization` computes `effective_initial_N = length(prepend_points)`, validates `@argcheck effective_initial_N ≥ 1`, passes `effective_initial_N` to `_open_or_resume_checkpoint`, and sets `keep_count = min(effective_initial_N, length(valid_stage1))`.
   - `has_local_minimum` gates whether Stage 2 blends toward `best.location` (`θ = _weight_parameter(t, k, n_starts)`) or launches unblended (`θ = 0.0`). This state must be preserved across checkpoint resumes.
   - `Inf` / failed Stage 1 points are filtered out before Stage 2 (`valid_stage1`), and `_weight_parameter` divides by `n_starts = length(kept_points)`.
7. **Checkpoint integrity invariants (`src/checkpoint.jl`).**
   - All writes go through the master protected by `writer.lock` (including `_close_checkpoint!`).
   - `_run_stage1_threaded!` must drain all sibling `@spawn` tasks in its `finally` block before `multistart_minimization` closes `writer.io`.
   - Truncation tolerance applies **only** to a syntactically incomplete final line without a trailing newline (`if is_last && !has_nl`, both for JSON parse errors and non-object JSON); complete newline-terminated corrupt lines and semantically invalid JSON objects at EOF must throw `ArgumentError`.
   - Trailing blank lines (with or without `\n`) must be stripped on resume so subsequent resumes never fail on an internal blank line.
   - Reject checkpoints that contain `stage2` records while Stage 1 is incomplete; replay `stage2` from the deduplicated `Dict` in sorted key order so overwritten entries cannot leak stale values.
   - Encode `Inf` / `-Inf` / `NaN` as JSON strings (`"Inf"`, `"-Inf"`, `"NaN"`).
8. **Worker result validation & `CachingPool` lifecycle.**
   `_Stage1Worker` and `_Stage2Worker` subtype `Function` so `Distributed.CachingPool` caches them cleanly without closure boxing. When `worker_pool = nothing`, `_resolve_worker_pool` constructs a temporary `CachingPool(workers())` (`owns_pool = true`), and `multistart_minimization`'s `finally` block calls `clear!(pool)` so worker-side `Distributed.PGRP.refs` do not leak even if `_open_or_resume_checkpoint` fails. Both worker callables reject `NaN` and `Bool` (`_acceptable_value`), and `_Stage2Worker` validates `loc isa AbstractVector && length(loc) == expected_dim && all(isfinite, loc)`.
9. **Known minor behaviours.**
   - Exact objective ties across Stage 2 starts break in async completion order live vs. start-index order on checkpoint resume.
   - `_Stage2Worker` does not reject finite, right-dimension `location`s outside `[lower_bounds, upper_bounds]` returned by buggy custom `local_method`s (`NLopt` enforces bounds, and `_blend_point` clamps blended starts).

---

## Code Style & Backwards Compatibility

- Follow the owner's `julia-style` conventions:
  - No globals (`const` or bare) in `src/`.
  - Concrete or parametric struct fields.
  - Single spaces around `=` in keyword arguments and `NamedTuple` fields (`foo(x; y = 3)`).
  - Explicit `return` / `return nothing` in long-form functions; `!` suffix on mutating functions.
  - 4-space indent, max 92 characters per line, no trailing whitespace.
  - Spelled-out Latin keys in JSON/file I/O (`theta_min`, `theta_max`, `theta_pow`); Greek (`θ`) is fine internally.
- Preserve upstream compatibility:
  - `use_distributed = false` and `use_threads = !use_distributed` defaults; `@argcheck !(use_threads && use_distributed)` and `@argcheck worker_pool === nothing || use_distributed`.
  - Keep `prepend_points` keyword and ensure all 5 upstream testsets in `test/runtests.jl` continue to pass unchanged.
