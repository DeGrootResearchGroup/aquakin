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

## On GitHub's runner: four workers were slower (2026-12-07)

PR #1174's run (`-n 4` with the release) against PR #1169's (`-n 2`, no
release), pytest's own time per integration shard:

| shard | `-n 2` | `-n 4` + release |
|---|---|---|
| 1 | 469 s | 564 s |
| 2 | 540 s | 635 s |
| 3 | 402 s | 388 s |
| 4 | 550 s | 427 s |
| 5 | 519 s | 772 s |
| 6 | 511 s | 478 s |

Shard 5's `vmstat` never fell below 8 GB free, but user CPU was 93-95 % with
4-10 runnable threads on 4 cores. CI runs under `--cov`, whose per-line
tracing the container runs above did not include; on a saturated runner the
release's extra compiles cost their full CPU. So CI went back to `-n 2`.

## The persistent compilation cache

JAX's persistent cache with `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0`
(every program admitted) and an unbounded directory, jax as pinned at
12b6463.

- **One test, two processes** (`test_steady_state_sensitivity_helper`): cold
  75 s wall, 1,059 compiles, 132 already hits (identical programs from
  different jitted functions), 45.9 s compiling; warm 31 s, **all 1,059
  hits**, 4.0 s of reads. 927 entries, 7.8 MB. The large solve programs hit
  as well as the small ones.
- **Integration shard 5, as CI runs it** (`-n 2`, `--cov`, the release): no
  cache 521 s; cold cache shared by the two workers 483 s (60 % of compiles
  were hits: the other worker's programs and the recompiles after a
  release); warm cache 310 s, every compile a hit, ~20 s of reads per worker
  against ~180 s compiling. 47 MB.

## The whole fast tier again, and the C allocator (2026-12-25, #1944)

`tests/unit tests/integration tests/ui -m "not validation and not slow" -n 4`,
no coverage, `main` at 68b8da01, in a 4-core, 16 GB Claude Code cloud session,
one run per arm, nothing else running except where noted. Peak and mean are
the system's used memory sampled each second; "worker" is the range of the
workers' `VmHWM`; "errors" are memory-watchdog trips (the floor of 2 GB
available memory), not test failures.

| arm | wall | peak | mean | worker | errors |
|---|---|---|---|---|---|
| default environment | 86 min | 13.3 GB | 9.1 GB | 3.1-3.5 GB | 4 |
| `OMP_NUM_THREADS=1`, `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false` | 84 min | 12.9 GB | | 2.8-3.5 GB | 4 |
| with #1872 (SciPy's OpenBLAS on one thread) | 90 min | 12.9 GB | | | 4 |
| `malloc_trim(0)` after each module's release | 87 min | 11.5 GB | 7.2 GB | 2.3-3.2 GB | 0 |

The #1872 arm overlapped about 15 minutes of other test runs, so its time is
high; with the threading arm it shows the thread settings move neither time
nor memory.

- **The time is the suite's growth**, not a slowdown: 11,078 tests against
  the 6,333 of 2026-12-07, and the recorded durations of the fast-tier paths
  doubled (9.1k s to 18.1k s, integration 8.5k s to 16.9k s; 112 new modules
  3.3k s). The slowest modules: `test_calibrate` 890 s, `test_dispersed_flow`
  668 s, `test_setting_order_invariance` 517 s, `test_sbr` 413 s,
  `test_steady_state` 321 s, `test_mass_balance_plant` 313 s,
  `test_experiment_design` 312 s.
- **Without the trim a worker's resident memory never falls**: it climbs from
  0.6 GB to 3.0-3.5 GB, with no drop at any module boundary, although
  `jax.clear_caches()` runs at each. The memory is freed, but glibc keeps it.
  In one process over eight heavy modules, without xdist, the resident memory
  after each module was 2.2-2.3 GB throughout without the trim, and returned
  to about 1.5 GB after each heavy module with it (largest `VmHWM` 2.45 GB
  against 2.33 GB). `MALLOC_ARENA_MAX=2` instead lowered it less and cost
  11 % in time.
- **What the trim cannot reach** is a peak inside one module: three modules
  (`test_dispersed_flow`, `test_mass_balance_plant`, `test_aeration_stripping`)
  each grow a worker by about 0.8 GB, and four workers' largest modules
  coinciding still set the peak.
