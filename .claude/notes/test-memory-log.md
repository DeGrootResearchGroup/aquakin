# Test-process memory: releasing compiled programs per module

Measurements behind the per-module release in `tests/jit_maps.py` and the
integration job's `-n 4` (`docs/ci.md`). Taken 2026-12-06/07 in a 4-core,
16 GB Linux container (the size of the GitHub-hosted runner), `main` at
12b6463, with CI's environment (`OMP_NUM_THREADS=1`,
`XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`, the memory watchdog on), one
run per arm. "Peak" is the system's used memory (`MemTotal - MemAvailable`)
sampled each second; "worker" is the largest worker's `VmHWM`. The release
was applied by a scratch plugin calling `jax.clear_caches()` (plus
`gc.collect()` unless noted) from a module-scoped autouse fixture, which is
what the suite now does without the `gc.collect()`.

## One integration shard (`--splits 6 --group 1`, 474 tests)

| arm | wall | peak | worker | compiles |
|---|---|---|---|---|
| `-n 2` (CI before) | 394 s | 5.3 GB | 2.5 GB | 4,844 |
| `-n 2`, release | 417 s | 2.7 GB | 1.3 GB | 7,645 |
| `-n 4` | 304 s | 6.8 GB | 1.9 GB | 5,865 |
| `-n 4`, release | 315 s | 4.1 GB | 1.3 GB | 8,670 |

## Every integration shard at `-n 4`

| shard | wall | peak | worker | wall, release | peak, release | worker, release |
|---|---|---|---|---|---|---|
| 1 | 304 s | 6.8 GB | 1.9 GB | 315 s | 4.1 GB | 1.3 GB |
| 2 | 302 s | 7.2 GB | 2.2 GB | 318 s | 4.4 GB | 1.2 GB |
| 3 | 271 s | 7.6 GB | 2.5 GB | 268 s | 6.0 GB | 2.3 GB |
| 4 | 246 s | 8.7 GB | 2.4 GB | 251 s | 5.2 GB | 1.9 GB |
| 5 | 273 s | 8.7 GB | 2.4 GB | 266 s | 5.2 GB | 1.8 GB |
| 6 | 266 s | 7.7 GB | 2.1 GB | 296 s | 5.0 GB | 1.4 GB |

All tests passed in every arm. The release compiles 35-60 % more programs and
moves wall time by -3 % to +11 %, within this container's run-to-run spread.
Shard 3 gains least: one module holds most of its peak, and a release between
modules cannot reach inside one.

- **Without `gc.collect()`** (shard 4, `-n 4`): 262 s, peak 5.1 GB, release
  calls 2.7-3.6 s per worker against 5.0-7.5 s with it. The collection buys no
  memory, so the suite calls `jax.clear_caches()` alone.
- **The whole fast tier** (`tests/unit tests/integration tests/ui`, unsharded,
  `-n 4`, release with `gc.collect()`): 6,333 passed in 1,727 s, peak 9.2 GB,
  workers 1.9-2.6 GB. Not measured without the release, which is the run
  that used to kill a worker in a cloud session.

## Where a test's compiles go

`test_steady_state_sensitivity_helper` compiled 1,014 programs (41.5 s), 1,000
of them under 0.1 s each (15.9 s total) and 7 over 1 s (24.7 s);
`test_bsm1_grad_through_plant` 1,122 (45.0 s), 1,107 small (18.1 s). The small
ones are eager, op-by-op evaluations in the plant's one-off set-up: the eager
recycle refinement (`_adaptive_recycle_refine`, ~100), the coloured-Jacobian
guard (`materialize_colored_jacobian`, ~180 on BSM1), the rate kernel and
stoichiometry (~150). They are cheap to recompile, which is why the release
costs little time.
