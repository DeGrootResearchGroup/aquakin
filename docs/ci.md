# Continuous integration

The CI architecture: the fast PR gate vs the merge-to-main suite, pytest-split
sharding, the memory/heavy-runner rationale, the `full-ci` / `skip-heavy`
labels, and branch-protection. Reference; the actionable summary is in the
Development workflow section of the root `CLAUDE.md`.


GitHub Actions (`.github/workflows/ci.yml`) splits the suite into a **fast PR
gate** and a **full merge-to-main suite**, because the integration tests are
real stiff-ODE solves with AD (~irreducible seconds each) and the cost is spread
across hundreds of tests — neither a JAX compile-cache (verified: cold ≈ warm)
nor concentrating it in a few files makes the whole suite fast.

- The **`lint`** job (3.12) runs
  `ruff check aquakin aquakin_ui tests scripts examples` and
  `ruff format --check aquakin aquakin_ui` on **every PR and every push** — a
  purely static gate (no JAX import, no compile), so it finishes in seconds and
  is the cheapest signal in the matrix. It installs only the `lint` extra (`pip install -e ".[lint]"`, which pins
  `ruff>=0.15,<0.16` so a new ruff release cannot redden the gate without a
  deliberate bump). The same gate runs locally from the committed pre-push hook
  (`.githooks/pre-push`); a Claude Code cloud session enables it, and installs the
  pinned extras, through the SessionStart hook (`scripts/session_start.py`). On
  a pull request the job first refuses any commit whose message links to a
  Claude session (`scripts/check_session_links.sh`, the check the pre-push hook
  also runs), so the rule holds even where the local hook is not enabled. The rule set and the per-file ignores live in `[tool.ruff]` in
  `pyproject.toml`: the selected families, and the ones measured and deliberately
  not selected, are listed with their reasons in the comment above `select`; the
  line length is 100 (the width the package is written to), and each `ignore`d
  rule gives its reason on its line. **`ruff format` owns line width**, so `E501`
  is ignored (the formatter reflows all code to the line length and leaves only
  un-splittable lines — long string literals, refs in comments — over it, where
  E501 would be noise). `**/__init__.py` is exempt from import-sorting (`I001`)
  and module-import-position (`E402`) because the re-export packages carry
  deliberate, load-bearing import order (`plant/__init__.py` imports `a2o` /
  `bsm.evaluation` last to avoid an import cycle; `aquakin/__init__.py` enables
  x64 before any submodule import that builds JAX state). `tests/`, `scripts/`
  and `examples/` are linted but not yet formatted: formatting them is a one-time
  bulk diff, to land as its own commit listed in a `.git-blame-ignore-revs` file.
  It skips the bare
  `labeled` event and the
  schedule / dispatch refresh, exactly like the fast gate.
- The **`typecheck`** job (job name **`typecheck (pyright)`**, 3.12) runs
  `pyright` in basic mode over `aquakin/` and `aquakin_ui/` on **every PR and
  every push**, with the configuration in `[tool.pyright]` in `pyproject.toml`,
  which must report no errors. It installs the `test` extra, which includes `ui`, as a development checkout
  does: what pyright can resolve changes what it reports, so CI and a local run
  must see the same packages. The `typecheck` extra pins pyright exactly, since
  a pyright release can add errors: bump it on purpose, and fix what the new
  version reports in the same change. Like the lint job it skips the bare
  `labeled` event and the schedule / dispatch refresh. It is required through
  `fast gate`, which needs it.
- The **`test-integrity`** job (job name **`test integrity`**, 3.12, pull
  requests only) runs `scripts/check_test_integrity.py` against the merge base
  with the PR's base branch: it fails on a removed test (a moved or renamed one
  is matched, not counted), a test with fewer checks, an added `skip` / `xfail`
  (however `pytest` was imported), a loosened tolerance (also compared test by
  test through the syntax tree), a raised or added entry of an existing
  `RECORDED*` ratchet or one written as an expression (a `RECORDED_FLOOR_*`
  table, such as `RECORDED_FLOOR_COVERAGE`, counts what may only rise, so there
  a lowered or removed entry, or the table removed, is the weakening), a table
  added where one of the other direction was removed in any changed file
  (whatever their names, as a ceiling renamed to a floor would turn its
  recorded debt into progress), a loosened threshold
  constant (`MAX_*`, `*_BUDGET`, `*_ALLOWANCE`, `MIN_*`, an `ALLOWED*` entry), or
  a `pytest_*` hook of a `conftest.py` added, removed or rewritten. It needs only git and the standard library, so it installs nothing
  and finishes in seconds. The pre-push hook runs it too, against the merge base
  with `main` (for a pull request onto another branch it can therefore report
  that branch's findings), and blocks the push. The approval label needs a pull request to sit on,
  so `AQUAKIN_ALLOW_TEST_FINDINGS=1 git push` lets one push through with every
  other check still on; `git push --no-verify` would drop them all. When the owner agrees the change is right, the
  **`test-weakening-approved`** label makes it list the findings and pass. Being
  cheap, it runs on the `labeled` event too, so applying the label re-evaluates
  it and a run skipped on some other label never replaces a failed one. Of the
  60 merges to `main` before it was added it would have stopped 5: three that
  removed tests, one that added a ratchet entry and one that added a skip.
  The same job also fails when a PR changes a recorded number: a value in a
  `tests/golden/*.json` record (the numbers each shipped model and BSM1, A2O
  and BSM2 give, which `tests/integration/test_golden_numbers.py` compares
  against, and the example projects' flowsheet fingerprints in
  `tests/golden/fingerprints/projects.json`), a deleted record, or a setting in `tests/golden_numbers.py` that
  decides what is recorded or how closely it must match. A new record passes.
  That group has its own label, **`numbers-changed-approved`**; neither label
  approves the other group's findings. The comparison tolerances were measured
  between the two JAX versions CI runs (the module docstring has the figures).
  A second step of the job, run even when the first fails,
  `scripts/check_changelog_fragments.py`, refuses a PR that modifies a
  `changelog.d/` fragment its merge base already has: a second entry for the
  same issue and type is a new `<issue>.<type>.<n>.md` file, and writing it into
  the old one drops the earlier entry from the release notes (#1382). Added
  and deleted fragments pass (`towncrier build` deletes them at release). A
  deliberate edit needs no label: a `Changelog-Edit: <fragment>` trailer in a
  commit message of the branch approves the fragment it names
  (`changelog.d/README.md`).
- The **`bug-fix-test`** job (job name **`bug fix test`**, 3.12, pull requests
  only) checks a bug fix's regression test. A PR that adds a
  `changelog.d/*.fixed.md` fragment, or a numbered `*.fixed.<n>.md` one, is a
  bug fix (the script's `--detect` decides, in the job's first step); for one,
  the job installs the
  `test` extra and runs `scripts/check_fix_fails_on_base.py`, which runs the
  PR's new and changed tests in a separate git worktree whose `aquakin/` and
  `aquakin_ui/` are put back to the merge base, and passes only when one fails
  (or cannot be collected, because it needs a name the fix adds). A test whose
  module skips itself there (the editor's `tests/browser`, without Playwright)
  is named and left out; when nothing else is left, the job fails. Any other PR
  is recognized in the first step and installs nothing. A fix that cannot have
  a failing test is approved by the owner with the **`untested-fix-approved`**
  label.
- Neither label may be applied by an agent: they are the owner's approval of
  a change that the checks exist to stop. Both jobs are required through
  `fast gate`, which needs them (a push to `main` skips them, which the gate
  accepts). Because they run on the `labeled` event, applying an approval
  label re-runs `fast gate`, which then passes on the approved report. They read
  the labels live (`scripts/pr_labels.sh`, as `fast gate` does for `full-ci`),
  so of two labels applied together each run sees both.
- The **`mutation`** job (job name **`mutation testing`**, 3.12, pull requests
  and pushes to `main`) runs mutmut over the modules in `[tool.mutmut]`
  (`pyproject.toml`): the expression languages, the unit conversion factors and
  the operating cost, pure Python whose tests run in seconds. On a pull request its first step (`scripts/check_mutants.py
  --select`) picks the modules whose source, or a package module they import,
  the PR changed, or all of them when the PR changes the shared test setup
  (`conftest.py`, `tests/conftest.py`, `tests/helpers.py`,
  `tests/mutation_gc.py`, `tests/mutation_order.py`,
  `tests/mutation_memory.py`), a shipped model, a
  test the configuration runs, the configuration or the script; any other PR
  installs nothing. A push to `main` mutates every module (`--list`), so drift a
  selection missed shows on `main`, not on a later, unrelated PR. It then
  mutates them, runs their tests against each mutant, and
  `scripts/check_mutants.py --modules` fails when a module has more surviving
  mutants than its `RECORDED` entry (a ratchet, which the `test integrity` job
  also refuses to raise), or when a selected module produced no results. The
  run loads `tests/mutation_gc.py`, which collects garbage before each test, so
  a verdict cannot depend on when Python's cyclic collector last ran (a mutant
  killed only while an earlier test's classes were still uncollected flipped
  between runs), and `tests/mutation_order.py`, which runs each mutant's tests
  fastest first, so the `-x` run stops at a failure sooner and in the same
  order every run. It also loads `tests/mutation_memory.py`, which limits each
  mutant's worker to its starting data segment plus 1 GiB (`RLIMIT_DATA`): a
  mutant that appends without advancing (the tokenizer's index stuck) fails
  with `MemoryError` within seconds and counts as killed, where it used to grow
  at about 0.15 GB/s until the wall-clock limit and get workers killed for lack
  of memory (#1396). The address space is not limited, because JAX's threads
  reserve about 2 GB of it that is never written. `scripts/check_mutants.py`
  warns, as an annotation on the PR, of a selected test over 2 s: mutmut's time
  limit for a mutant is `timeout_multiplier` times the summed time of the tests
  that cover its function, and nearly every selected test covers the tokenizer.
  Workers fork from a server that has already collected the
  tests (`forkserver_warmup = "collect"`), so no worker imports aquakin
  itself; this needs every aquakin module to compute no JAX array when it is
  imported (`tests/unit/test_check_mutants.py` checks it). A whole run
  is about 30 minutes on 4 cores (measured 2026-12-29; the job took 18 to 33 on
  the hosted runner that week, and its mutation step is stopped at 50). It is
  required through `fast gate`, which
  needs it; a PR that touches none of those files spends seconds on it.
- The **`docs`** job (job name **`docs (sphinx)`**, 3.12) runs on **every PR and
  every push**: it installs the `docs` and `test` extras (autodoc imports the
  package), runs `tests/unit/test_docs_inventories.py` (the one test file that
  needs Sphinx, which the fast gate skips), and builds the Sphinx site with
  `sphinx-build -b html -W --keep-going` — any warning (a page missing from the
  nav, a broken internal cross-reference, an autodoc import failure, a malformed
  directive) fails the job, except an intersphinx inventory that cannot be
  fetched, which `docs/conf.py` logs as information so a third-party host's
  outage cannot fail an unrelated change — then runs the `doctest` builder over the intentional
  `.. testcode::` / `.. doctest::` examples. This mirrors the Read the Docs build
  (`.readthedocs.yaml`, `fail_on_warning: true`, the same `constraints.txt`), so a
  docs break is caught on the PR rather than as a silent red RTD build. `docutils`-level RST nitpicks inside
  autodoc'd NumPy docstrings are suppressed in `docs/conf.py` (a separate
  docstring-polish effort); the API reference itself is generated from
  `aquakin.__all__` at build time. It skips the bare `labeled` event and the
  schedule / dispatch refresh, like the lint gate.
- The fast tier (`$FAST_MARKERS` = `not validation and not slow`; `unit` and
  `ui` on Python 3.12/3.15, `integration` on 3.14 only) runs on **every PR and
  every push** and is the merge gate. Integration is the expensive fast job, so
  it runs on one interpreter: 3.14, where coverage.py measures through
  `sys.monitoring` and costs a shard almost nothing. On 3.12 its tracer, the
  only one that can measure branches there, made a warm-cache integration
  shard take about 450 s instead of 295 s; on 3.14 the same shard took about
  235 s with coverage or without. The ends of the supported range (3.12 to
  3.15) are guarded by the 3.12 and 3.15 `unit` and `ui` jobs on every PR,
  and the integration and slow tiers run on 3.12 every night (**Nightly
  checks**, below). It is three jobs, each a fresh process pool of xdist
  workers:
  - **`unit`**: `tests/unit`, one job per Python version at `-n 4`, not
    sharded. Unit tests compile little, so a worker stays small (the whole
    tier used about 4 GB on four workers), and the two shards of two workers
    it used to run in left half of each runner's cores idle. In a 4-core
    container one job took 252 s against 214 s for the slower of the two
    shards, so it finishes a little later but takes 40 % less runner time and
    one install fewer, and it stays well inside the integration shards' time.
  - **`integration`**: `tests/integration`, `--splits 9` at `-n 2`, **sharded
    for memory first**, and **even by count on
    purpose**. The run step points `--durations-path` at a file that does not
    exist, so the count split holds whatever `.test_durations` records. A
    worker's memory follows the number of solves it compiles, not their wall
    time, and a duration split could pile many quick solves into one shard.
    There were six shards until shard 2 was stopped by a time limit in three
    different jobs in three days, with no test failing (#2189). From the times of
    the run of 8468643c, nine shards take the longest from 19 to 13 min of tests,
    and more than nine gains nothing in CI: the slow tests sit together in the
    order. The nightly could gain from twelve (about 46 to 32 min for its longest
    shard, on a slow runner), if nine shards turn out too few for its limit.
    The workers take tests one at a time (xdist's default `--dist load`).
    `--dist loadscope`, which keeps a module on one worker so its module
    fixtures are built once, was measured and not adopted: on Python 3.14
    with coverage and a warm cache, two shards took 1 % and 4 % less time
    with it (215 against 219 s, 194 against 202 s, two runs each), about the
    spread between two runs of the same shard, and it would let one large
    module hold a worker while the other waits.
  - **`ui`**: `tests/ui` (the `aquakin-ui` editor, including the independence
    test that it imports neither `aquakin` nor `jax`), one job per Python
    version, not sharded. The set is small (about 90 tests, a minute and a half
    on two workers) and its solves run in the `python -m aquakin serve` worker
    processes it starts, not in the test process, so memory does not call for
    shards. It needs no recorded durations. It is the only job that measures
    `aquakin_ui` coverage. Every job runs with a bare `--cov`, so the packages
    come from `[tool.coverage.run] source_pkgs` (both), and a package no test
    of the job imports is left out of its report: the other jobs' tests never
    import the editor, so the slow, validation and heavy flags hold `aquakin`
    only. Naming a package (`--cov=aquakin`) would make it a `source` folder,
    which coverage cuts from the front of each file name in `coverage.xml`, and
    `aquakin/__main__.py` and `aquakin_ui/__main__.py` would both be written
    `__main__.py`.
  - **`docs-examples`**: the code examples in `README.md` and the user guide,
    run by Sybil (the root `conftest.py`): each page's python blocks run in
    order in one namespace, so a page fails as a reader would find it broken.
    One job, `-n 2 --dist loadfile`, since a page's blocks must stay on one
    worker. The pages of whole-plant solves (`SLOW_PAGES` in the root
    `conftest.py`: the whole-plant and calibration pages) are marked `slow` and run instead in
    **`docs-examples-slow`**, with the slow suite's triggers (merge to `main`,
    `full-ci` PRs). Neither is in the pytest-split shards, which could split a
    page from its namespace, and the docs are not in `testpaths`.

  Why: every JAX test process keeps the XLA compilation cache and live buffers
  of each solve it compiles until it exits, so a worker that has run a few
  hundred fast integration tests peaks at 3–4 GB. The fast tier used to be one
  `tests/` selection in 4 shards of `-n auto` (4 workers each) on the 4-core /
  16 GB runner, up to ~15 GB a shard. Since no fast test had a recorded
  duration, the split was by count across unit and integration together, which
  had two effects:
  - The shards were badly unbalanced: the integration-heavy shards took 13–18
    min and the unit-heavy ones about 3.
  - Any PR that added tests, even cheap ones, moved every later shard boundary,
    so a heavy module (e.g. `test_steady_state.py`) could slide into an already
    full shard and trip the memory watchdog (below) with no assertion failing.
    This happened on several PRs in a row.

  The integration set is now its own shards, and **every worker drops its
  compiled programs after each test module** (`tests/jit_maps.py`, the
  module-scoped autouse fixture in `tests/conftest.py`) and has glibc return
  the freed heap (`malloc_trim`; glibc otherwise keeps it, and a worker's
  resident memory only grows), so a worker peaks at
  its largest module, not at everything it has run: in a 4-core / 16 GB
  container the worst shard peaks at 6.0 GB with four workers and the release,
  8.7 GB without it (`.claude/notes/test-memory-log.md`). Clearing after every
  *test* is a different thing and was rejected (below). **The shards still run
  two workers, because the hosted runner is CPU-bound, not memory-bound**:
  under `--cov` four workers kept it 93–95 % busy and made the slowest shard
  40 % slower (550 → 772 s), the release's extra compiles paid in full. More
  workers pay only once compiling is cheap.

  **The fast jobs keep JAX's persistent compilation cache between runs**
  (`unit`, `integration`, `ui`, `docs-examples`): the test step sets
  `JAX_COMPILATION_CACHE_DIR` under `$RUNNER_TEMP` with no minimum compile
  time, so every program is admitted, the ~1000 small eager ones a plant's
  set-up compiles included. `actions/cache` restores the newest entry `main`
  saved for the job, shard, processor type and `constraints.txt` (which pins
  jax) and saves a new one only on a push to `main`, so a PR run reads but never writes it. A
  hit loads the same compiled program, so no result can change. Measured on
  the slowest integration shard under `--cov` at two workers: 521 s without
  the cache, 483 s cold (the workers share it, and it absorbs the recompiles
  after each release) and 310 s warm, every compile a hit; the shard's cache
  was 47 MB. **A cached program serves only the processor type it was compiled
  for**: JAX puts the processor's model and instructions in its key, and GitHub
  gives a job one of several types. So each type has a cache of its own
  (`scripts/cpu_type.py`, which
  asks JAX for the number it puts in the key). With one cache for all, two shards that restored the
  right one for their tests reused nothing and doubled it (37 to 75 MB and 66 to
  134 MB), and one had grown to 2 GB (#2249). A run on a type
  `main` has not run that shard on is cold. A save keeps what was restored, so
  entries no test uses any more pile up; an integration shard on `main` therefore
  starts afresh once its restored cache is over 250 MB. The cache is unbounded within a
  run: JAX rescans a size-bounded directory on every write, and the runner's copy is discarded. Unbounded,
  JAX writes an entry in place and reads it without a lock, so **each xdist
  worker has a directory of its own** (`tests/jax_cache.py`, called from the
  root `conftest.py`): seeded with hard links to the restored directory, and
  linked back into it when the worker's session ends, so the save step still
  sees the whole run. Workers sharing one directory read each other's entries
  mid-write (the merge-queue failure of #1539). Measured on 18 JAX-heavy unit
  modules (984 tests) at `-n 4` under `--cov` in a 4-core container: a warm
  cache took 62–64 s shared, 65 s per worker and 73 s bounded (JAX then locks
  every read and writes an access time); a cold one 142 s shared, 146 s per
  worker (26 % of compiles hit the worker's own cache instead of 45 % of the
  shared one) and 441 s bounded (a rescan of the directory on every write).
  Seeding a worker takes 0.07 s for 4243 entries. A cache is
  stale only for programs the change compiles anew, which simply miss. The
  per-module release and the layout come from the group's aquaflux
  repository, which hit the same failure first. Each shard also logs
  the runner's free memory and swap every 30 s (`vmstat`) and prints it at the
  end, so a slow, swapping or killed shard can be told apart.

  **A stalled integration shard names its test.** The integration step runs
  `-v`, so each finished test is its own timestamped line and a shard cancelled
  at the job timeout shows how far each worker got (under `-q` a progress line
  appeared only every 72 results, so a stall could not be placed). It also sets
  `-o faulthandler_timeout=120`, pytest's built-in option: when one test runs
  past 120 s (over three times the slowest recorded fast integration test),
  the worker dumps the stack of every thread to the log, which names the test
  and the line it is on. The dump does not fail the test; `--timeout=600`
  (pytest-timeout) still does. Both work under xdist: the worker's dump reaches
  the job log. Use the option only on Python 3.13 or newer: on 3.12 the dump reads
  the running thread's frames while they change and can crash the worker, which
  failed the smoke job now and then while it ran 3.12 (#1834).
  `tests/unit/test_ci_faulthandler.py` checks it.

  **A process can hold only so many compiled programs.** XLA's CPU backend
  links each compiled kernel into its own pages (code, read-only data,
  writable data), each a separate entry in `/proc/self/maps`: one distinct
  batch-reactor solve adds about 180, a plant solve thousands. JAX keeps every
  compiled program until the process exits, and Linux refuses `mmap` past
  `vm.max_map_count` (65530 by default), so a long enough process fails every
  later compile with `JaxRuntimeError: INTERNAL: Failed to materialize symbols:
  { (<xla_jit_dylib_N>, ...) }`, or aborts with `LLVM ERROR: Unable to allocate
  section memory!`. A serial run of `tests/integration` held about 50000 a
  sixth of the way in; jax 0.10.2 and 0.12.1 behave the same, and neither a
  persistent compilation cache nor the CPU `XLA_FLAGS` changes the count per
  solve. The per-module release (above) unmaps the pages too, so a process
  holds at most its largest module's mappings, however long it runs. That
  bound is a module's own: measured 2026-12-26 over every slow module
  (each worker releasing between modules, Linux), the largest held 43,000
  (`test_unit_scale_invariance`, `test_model_swap_invariance`), and
  `test_species_renaming_invariance`, which compiles a batch and a plant solve
  per shipped model, reached the limit and aborted (#1867) until it released
  after each solve test. A module that compiles many distinct plants releases
  within itself the same way, and the suite now fails a module that ends
  holding more than three quarters of the machine's `vm.max_map_count`
  (counted before the release; `jit_maps.module_mapping_problem`), so it is
  named long before a later compile aborts the whole process.

  Coverage goes to Codecov **once per run**: each fast shard keeps its
  `coverage.xml` as an artifact, and the **`fast-coverage`** job (after the
  unit, integration and ui matrices, under the `fast` flag) uploads them all in
  one call. With one upload
  per shard, Codecov posted its patch status after the first few
  shards and showed the lines a still-running shard covers as missing.
  `after_n_builds` in `codecov.yml` did not help, because the carried-forward
  slow/validation/heavy sessions count toward it.

  Codecov posts **no PR comment** (`comment: false` in `codecov.yml`): a
  comment emails every participant in the PR, while the statuses below show
  the same result in the PR's checks list without notifying anyone. Their
  *Details* link opens the full report (files, flags, missed lines in the diff)
  on the Codecov site.

  The Codecov **project** status is informational. The **patch** status
  (`codecov/patch`) has a **100%** target: every line a PR adds or changes is
  expected to be covered (`threshold: 0%`, so anything short reads red).
  Partially covered branches count against it, so an untaken
  `if x is not None:` fallback in new code is a miss. A red patch status asks
  for one of two things: add the test, or state in the PR which lines are
  uncovered and why (a defensive branch no input can reach, or code only
  `slow` tests exercise on a PR without `full-ci`). It is never a reason to add
  `# pragma: no cover`, or a test that only executes lines without checking
  what they do.

  **Measure it locally before pushing.** A push that exists only to turn the
  patch status green costs a whole CI run, so find the gaps first:

  ```bash
  pytest tests/unit tests/integration tests/ui -m "not validation and not slow" \
      --cov --cov-branch --cov-report=xml
  python scripts/patch_coverage.py          # --base origin/main --fail-under 100
  ```

  `scripts/patch_coverage.py` compares `coverage.xml` with the branch's diff
  against `origin/main` (uncommitted edits included) and lists each changed
  line that no test ran, or that ran with a branch not taken, exiting non-zero
  below the target. Running only the tests that exercise the change is quicker
  and usually enough; the whole fast tier is the exact equivalent of what
  uploads on an ordinary PR. Write `--cov` bare, as CI does: a package name
  there turns the file names in `coverage.xml` into ones that clash (`__main__.py`
  for both packages), and a dotted module path aborts the interpreter.

  Two consequences contributors will hit:
  - **The fast-tier-only upload matters.** On a normal PR only the fast tier
    uploads; the slow, validation and heavy flags are carried forward from
    `main` and say nothing about lines the PR wrote. New code that only a
    `slow` / `validation` / `heavy` test reaches therefore reads as uncovered,
    and the patch status goes red. Either cover it from a fast test, or apply
    the **`full-ci`** label so those tiers run and upload on the PR.
  - **Moved code counts as changed.** Codecov has no notion of a move, so a
    behaviour-preserving refactor that relocates code carries that code's
    existing fast-tier gaps into its patch number. Run it with `full-ci`; if it
    is still short, the gap predates the PR: say so in the PR.

  The patch status is a target, not one of the required checks (see *Branch
  protection* below): red is a prompt for the author and reviewer, not a block.

  The fast-tier durations are recorded by **`refresh-fast-durations`**, which
  runs with the weekly slow/validation refresh (`refresh-durations`, Mondays,
  or a manual `workflow_dispatch`). It uses the same
  selection and workers as the fast jobs (nothing splits by them: `unit` is
  one job and the integration shards split by count, in the same nine), and its results are merged into the
  same `.test_durations` by `commit-durations`. That job then runs
  `scripts/check_fast_tier_budget.py` on the fresh times: it fails (after the
  refresh PR is opened, so the refresh is never held up) on a fast-tier test
  recorded over 30 s in this refresh and in the one it replaces (the
  checked-out `.test_durations`) that is not in the script's `RECORDED` list.
  It lists, without failing, a test over 30 s in this refresh only, and the
  `slow` tests recorded under 5 s as candidates to move into the fast tier. One
  refresh is not enough to judge a test by: two refreshes of the same commit,
  hours apart, recorded the same modules up to 40 % apart, and a module
  fixture's set-up is recorded against whichever of its tests a worker runs
  first, so the test that carries it changes from run to run. It runs there, not in the fast gate, because a recorded time belongs to the code that
  produced it: a test moved from `slow` keeps its slow time until the next
  refresh. A PR labelled
  **`refresh-durations`** also runs it, on the `labeled` action only. That is
  the bootstrap path for a branch that changes the workflow, because
  `workflow_dispatch` only runs the default branch's workflow: download the
  artifacts with `gh run download` and commit the merged file to the PR by
  hand.

  The budget check reports to the issue labelled `weekly-fast-tier-budget`
  (`scripts/weekly_issue.py`, as the weekly checks below do): a failure opens
  it, or comments on it while it is open, and the next clean refresh closes
  it. It prints its advisory first and its verdict last, because the issue
  quotes the end of its output.

  The per-shard jobs are **not** the required check. The **`fast-gate`**
  aggregator (job name **`fast gate`**) is: it `needs:` the unit, integration
  and ui matrices, `docs-examples`, `lint`, `typecheck`, `test-integrity`,
  `bug-fix-test` and `mutation`, and is
  green iff every one of them succeeded (or was skipped, since a bare `labeled`
  event skips the test shards, which must not block, and a push skips the two
  pull-request-only checks). It is a *stable* required-check name
  that survives shard-count changes, so **branch protection requires
  `fast gate`**, not the per-shard `unit tests (...)` / `integration tests (...)`
  jobs.
- The **`widget`** job (**`widget bundle and package`**) checks the editor's
  canvas: it rebuilds `aquakin_ui/widget/serve/` from `ui-widget/src` with the
  locked npm dependencies (`npm ci && npm run build`) and fails if the result
  differs from the committed bundle, then builds the wheel and runs
  `scripts/check_ui_package.py` (the bundle and every icon in the wheel, byte
  for byte). It is path-filtered (`ui-widget/`, `aquakin_ui/widget/`,
  `aquakin_ui/icons/`, `pyproject.toml`, the script, this workflow): on any other
  change its steps are skipped and it passes. It is **not** part of `fast gate`
  and not a required check. The release build runs the same package check on
  the wheel it publishes.
- The **`browser`** job (**`browser tests (editor in Chromium)`**) runs
  `tests/browser`: it serves the editor and drives it with Playwright, which
  is the only way to check the canvas's sync rules (the `ui` job drives the
  `Editor` without a page). It installs the `browser` extra (Playwright, pinned
  in `constraints.txt`) and Chromium (`python -m playwright install --with-deps
  chromium`), and fails if Playwright does not import, since the tests would
  otherwise skip themselves. It is path-filtered on the editor (`aquakin_ui/`,
  `ui-widget/`, `tests/browser/`), the worker commands it sends
  (`aquakin/__main__.py`, `aquakin/plant/catalog.py`, `aquakin/plant/spec.py`),
  the BSM1 project the tests open, `pyproject.toml`, `constraints.txt` and this
  workflow. Like `widget`, it is **not** part of `fast gate` and not a required
  check: a browser download and a served page are more moving parts than the
  merge gate should depend on.
- The **`slow`** job (`pytest -m "slow and not validation and not heavy"`,
  3.14, for the same coverage cost as `integration`) and **`validation`** job (`pytest -m "validation and not heavy"`,
  3.12) run **only on push to `main`** (`if: github.event_name == 'push'`). They carry the multi-minute
  stiff/plant solves (the `slow` marker on `test_bsm2_dynamic`, `test_bsm1`,
  `test_biofilm`, `test_forward_sensitivity`)
  and the published-data checks. A regression a PR's fast gate cannot catch
  therefore surfaces within minutes of merging — revert from there. **The
  validation job selects by marker, and no job collects `tests/validation/` by
  directory**, so a test there without `@pytest.mark.validation` runs nowhere:
  mark the whole module (`pytestmark = pytest.mark.validation`). **Both are
  `pytest-split`-sharded** (`--splits N --group i`, `-n 1` within each shard):
  even serially, a single long-lived process accumulating the whole set's XLA
  compilation cache + live JAX buffers exhausts the 16 GB hosted runner and is
  OOM-reclaimed mid-suite (~62 min in, SIGTERM / exit 143, before the timeout) —
  first the validation set, then the slow set once enough whole-plant tests
  landed. Sharding across N fresh processes bounds each process's footprint to
  ~1/N (slow on 3.14, validation on 3.12). **The number of shards is not written
  in the workflow**: the **`shards`** job (**`count the slow and validation
  shards`**) runs `scripts/smoke_shard.py --all`, which works out, from the
  collected tests and `.test_durations`, the smallest number at which no shard is
  predicted to take more than 20 of the 43 min its step is allowed (14 slow and 12
  validation shards on 25 December 2026). With 8 fixed shards the longest took up
  to 39 min (slow) and 42 min (validation) on `main`, and a slow runner, which
  often takes 1.2 to 1.5 times as long, stopped some of them at the limit (#1782,
  #1942). The
  partition is complete and disjoint, so coverage is unchanged. (pytest-split
  balances by `.test_durations` where recorded — now including the heaviest slow
  tests — and counts any other test as average; duration-balancing evens the wall time.) **But
  sharding alone is loose memory control: more shards or better balancing only
  *relocate* an overweight shard** (a new whole-plant-AD test once walked the OOM
  4/6 → 5/8 across re-shard / re-balance attempts), because the accumulation is
  per-shard, not per-test. A per-test cache-clear fixture (`jax.clear_caches()` +
  `gc.collect()` after every `slow` test, optionally with a `malloc_trim`
  follow-up) was tried and **rejected** — do not re-add it: profiling showed
  `clear_caches()` itself *spikes* RSS and only partially reclaims (the freed
  compiled programs are not returned to the OS, so the process RSS still creeps up
  test-by-test), and `malloc_trim` had nothing to reclaim because the programs stay
  live until GC. The accumulation is intrinsic to the **whole-plant
  stable-adjoint gradient tests**: each compiles a multi-GB plant program, and a
  shard's worth piles up faster than any between-test clear can reclaim,
  OOM-killing the runner regardless of shard count (a single such test runs fine
  alone — the failure is cumulative). So those tests carry the **`heavy`** marker
  and are excluded from every slow / validation / smoke / durations job (`... and
  not heavy`). The 12 whole-plant checks (6 BSM2 + 6 BSM1: the plant-gradient
  checks and the plant forward-sensitivity checks) run in the dedicated
  **`heavy`** job, **one test per process** (`-n 1`), sharded `--splits 12` across
  the **free** 16 GB `ubuntu-latest` runner. A single test fits 16 GB;
  one-per-process prevents the cumulative accumulation, so they cost nothing
  (public-repo standard-runner minutes are free). The **`heavy`** marker means
  "needs an isolated fresh process," which a BSM1 plant-gradient test earns as much
  as a BSM2 one (a BSM1 dynamic-DGSM test demoted to `slow` OOM-crashed a shared
  shard). `test_dynamic_dgsm_matches_dgsm`, which runs two DGSM engines over the
  BSM1 stable adjoint in one process, measured a 4.4 GB peak alone (December 2026,
  on a 15 GB / 4-core machine).

  No heavy test needs a paid larger runner: a paid runner is billed per minute
  even on a public repository, and the 3,000 included minutes are spent at that
  runner's rate, so one test on an 8-core runner used them in the first days of a
  month. Before giving a test a larger runner, measure its peak alone (`pytest
  <node id> -n 0` under `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss`). Keep
  `--splits` (heavy job) ≥ the heavy count so it stays one-per-shard: with fewer
  shards than tests, pytest-split pairs tests and leaves the trailing shards
  empty, and an empty shard exits 5 and fails the run (it happened when #651 added
  a 12th heavy test to 11 shards). `tests/unit/test_ci_heavy_shards.py` checks
  this in the fast gate, so a new heavy test must come with a new shard.
- The **`heavy`** job (`pytest -m heavy -n 1`) is gated by **`heavy-gate`**, with two
  triggers: **push to `main`** when the path filter sees a change under
  `aquakin/plant`, `aquakin/integrate`, `aquakin/core`, `aquakin/schema`,
  `aquakin/models`, the two heavy test files, `pyproject.toml` or the workflow (so
  a docs / examples / utils / unrelated-test merge does not run them at all); and a
  **`full-ci` PR** (the pre-merge opt-in, so the adjoint machinery is validated
  before merge). The **`skip-heavy`** label still force-skips a push-to-main run for
  a change that touches a filtered path but cannot affect the adjoint. `heavy-gate`
  is **fail-safe**: when the path filter cannot determine a base it treats every path
  as changed (the job runs), and a run is skipped only when `skip-heavy` is
  positively present.
- The **`smoke`** job (`pytest -m "slow and not validation and not heavy" --splits
  N --group <rotating>`, 3.14, as the slow suite) runs on **every PR** as an early-warning slice of the
  merge-only `slow` set: it *executes* one shard of it, so
  shared-fixture breaks, whole-plant call-site regressions and memory creep show
  up before merge, not after. It is deliberately probabilistic — a single PR
  runs only a few percent of the slow tests — but the shard **rotates by run number**,
  so consecutive runs cover the whole set, and a fixture break (which hits most
  slow tests) is caught by any shard. The number of shards is not written in the
  workflow: `scripts/smoke_shard.py` works out, from the collected tests and
  `.test_durations`, the smallest at which every shard is predicted to take at
  most 8 min of the job's 20 min limit. (A shard on a slow runner, with a long
  test too new to have a recorded time, has taken 1.9 times its predicted time;
  37 shards in December 2026, for 380 tests.) As slow
  tests are added each PR runs a smaller share of them, rather than a shard being
  cancelled at the limit. It complements the
  fast-gate signature-contract test (`tests/unit/test_api_signatures.py`), which
  catches the *signature* sub-case deterministically; the smoke adds breadth.
- **The `full-ci` label** runs the full merge suite (the `slow` **and**
  `validation` jobs) on a PR *before* merge. Apply it to a PR (the workflow
  listens for the `labeled` event, so no fresh push is needed) and the slow
  whole-plant solves and published-data validation run before it lands. Without
  the label those jobs run only **after** merge to `main`, so a regression they
  catch surfaces post-merge and is reverted from there; the label moves that
  signal earlier at the cost of the runtime. The bare `labeled` event
  deliberately does **not** re-run the fast shards / smoke (they already ran on
  the latest commit) and does not cancel an in-progress run; the `fast gate`
  job itself re-runs, re-reading the labels and accepting the skipped shards.
  Its last step then waits for the push run of the same commit
  (`scripts/check_push_run.py`) and passes only if the lint, type and test jobs
  passed there: GitHub reads the newest gate, so without this any label would
  turn a red or unfinished PR green (#1792). It waits rather than fails while
  they run, because a failure would outlast the push run's green. If a failed push
  run is re-run and passes, the label run's gate is still red: re-run that too,
  or add a label again.
  The slow suites start only for the `full-ci` label's own event (and for each
  push while the PR carries it), not when another label is added later, and not
  for the `opened` event. That event already lists a label added a second after
  the PR was opened, so both runs did the whole suites, about 100 runner-hours in
  two days (#1827). Every label sends its own `labeled` event, one on a PR
  created with it included, so no PR misses them.
  - **Label runs never cancel each other.** GitHub reads a required check from
    the commit's **newest** check suite, whatever order the runs finish in (its
    documentation does not say so; this repository's merged PRs show it). When
    label runs shared a concurrency group, two labels applied together could
    leave the newer run cancelled and its `fast gate` failed beside the green one,
    blocking the PR (#1717). Each now has a group of its own. `fast gate` stays
    `always()`, and fails on a cancelled job: a **skipped** required check
    passes on GitHub, so a gate that skipped when cancelled would let a PR
    through.
  - **A PR that touches convergence-sensitive code must carry `full-ci`, and
    `fast gate` checks it.** Its last step runs `scripts/check_full_ci.py` on
    the PR's changed files; `CONVERGENCE_SENSITIVE` there lists the code: the
    integrators and adjoints, the PTC steady-state solver and the check of what it finds, plant assembly,
    recycle resolution and the dynamic solve, the calibration objective and
    optimizer, plant sensitivities and identifiability, the search for an
    experiment's design, the model compiler, conditions and influents, the pH and
    precipitation solvers, the metric and mass-balance kernels, and the shipped
    models. Their regressions live in the `slow`,
    `validation` and `heavy` suites, which do not run on a PR otherwise, so the
    fast gate can pass while a whole-plant solve or a published-data check is
    broken (a calibration change once left `main`'s slow suite red for seven
    merges). The step reads the labels through the API when it runs, not from
    the event: it is the last job, so a label applied while the shards ran is
    seen, and applying the label re-runs `fast gate` (the `labeled` event),
    which then passes. It skips on the merge queue and on `main`. A change
    elsewhere (docs, an isolated unit, a test) needs no label. Before opening
    the PR, `python scripts/check_full_ci.py --base origin/main` gives the same
    answer for the branch, uncommitted and untracked files included; with no
    path to read it exits 2 rather than reporting the label unneeded.

**Time limits.** GitHub ends a job that passes its own `timeout-minutes` as
`cancelled`, as it does a superseded run, so a run of `main` cut off that way
does not read as a failure and nobody is told: the validation suite's last shard
went unfinished on a day of merges before anyone noticed (#1817). A **step** that
passes its limit fails, and fails its job. So the test step of every job
that `fast gate` does not cover has its own `timeout-minutes`, at least five
minutes inside the job's: the slow, heavy, validation, slow-page, browser and
durations-refresh jobs, the nightly and the weekly ones (the nightly and weekly
reports ignore a cancelled result, so they were silent too). `fast gate` already
fails on a cancelled job. Those that ran `-q` now run `-v`, so the log of a shard
that was cut off names the last test it finished.
`tests/unit/test_ci_time_limits.py` checks each such step. Raise the step's
limit and the job's together.

**Memory watchdog (all sharded jobs).** Sharding bounds each process to ~1/N but
does **not prevent** the OOM it mitigates — as heavy whole-plant / adjoint tests
are added, a shard's accumulated XLA compilation cache + live JAX buffers can
still grow past the runner's RAM, and the failure is *silent*: the runner is
OOM-reclaimed mid-suite, surfacing as a generic `"the runner has received a
shutdown signal" / "the operation was canceled"` cancellation with **no failing
test** to point at (the class behind #337; it has bitten the fast gate — a new
`test_sbr` slice OOM-reclaimed the runner at ~93% — and the slow/validation
sets as they crossed the threshold). The watchdog
([`tests/mem_watchdog.py`](../tests/mem_watchdog.py) + the
`pytest_runtest_teardown` hook in [`tests/conftest.py`](../tests/conftest.py))
turns that into a **named failure**: after every test it reads the available
memory — the smaller of the system-wide `MemAvailable` (Linux `/proc/meminfo`)
and the headroom under any memory limit on the process's cgroup or its
ancestors — and, the moment it falls to a floor
(`AQUAKIN_TEST_MEM_FLOOR_MB`, default 2048 MB), fails the finishing test loudly —
naming the test, the xdist worker, and the process peak RSS — *before* the OS
reclaim. It is enabled for **every** test job by the workflow-level
`AQUAKIN_TEST_MEM_WATCHDOG: "1"` env (the `heavy` job overrides
`OMP_NUM_THREADS`/`XLA_FLAGS` but inherit this key), and fires **once per worker**
so an over-limit shard reports a single clear crossing point, not a per-test
flood. It reads **shared** available memory, not per-process RSS, because the
OOM condition is aggregate — under `-n auto` one worker can balloon while its
siblings stay small and it is the *sum* that reclaims the runner — so the one
signal catches every job (`-n auto` and `-n 1` alike) with no per-job cap tuning.
It is a **symptom** guard, deliberately not a structural "plant-solve ⇒ must be
`slow`" rule: the fast gate already runs ~80 legitimate plant solves (state sizes
up to BSM1-scale 65–167), so no size / call-site rule separates cheap from
heavy — only actual memory pressure does. When it fires, the fix is to mark the
shard's heaviest whole-plant / adjoint solve `@pytest.mark.slow` (or `heavy`), or
raise the shard count. For the fast tier, first check the shard's `vmstat` log
and whether a moved count boundary put two heavy modules together. Off by
default locally (the env is unset), and inert on non-Linux (no
`/proc/meminfo` → the reading is `None` → no-op), so a local run is never
surprised; opt in with `AQUAKIN_TEST_MEM_WATCHDOG=1` to reproduce a CI
memory failure. A Claude Code cloud session turns it on
(`scripts/session_start.py`): its shell is held to a cgroup memory limit below
the machine's memory, so `MemAvailable` stays high while the kernel kills an
xdist worker, and xdist reports the test that worker was running as a failure
with no traceback ("1 failed" that passes alone). The cgroup reading is what
makes the watchdog fire there first.

**Branch protection:** the required status check must be the **`fast gate`**
aggregator job — **not** the per-shard `unit tests (...)` / `integration tests (...)` jobs (their
names/count change when the shard count is tuned) and **not** `slow`/`validation`
(which do not run on PRs and would otherwise block every PR forever). The
`fast gate` job is green only when every fast shard passes, so requiring it gives
the same gate with a stable name. (When the fast gate was sharded, the old
required checks `fast tests (py3.11)` / `(py3.12)` ceased to exist; branch
protection must be repointed to `fast gate` or merges block forever waiting on
checks that never report.) The **`lint (ruff)`** and **`typecheck (pyright)`**
jobs are required the same way: `fast gate` needs them, so a lint, format or type
error fails it. Required directly in the ruleset, `lint (ruff)` would be one more
check to keep in step with the workflow.

**Issue tracking (`.github/workflows/issues.yml`).** A workflow of its own, so
that editing a PR's description re-runs its check without re-running the tests:
in `ci.yml` the `edited` event would start the test shards and, on a `full-ci`
PR, the slow suites. Its four jobs share `scripts/_issue_refs.py`, which
defines the reference lines and an issue's steps (its checkboxes, numbered in
order).
- **`issue link`** (required, set in the ruleset; pull requests, on
  `opened` / `edited` / `reopened` / `synchronize`) runs
  `scripts/check_issue_link.py`. The description's first lines must be
  `Closes #N`, `Part of #N: step <k>` or `No issue: <reason>`; the issue must be
  open; a `Part of` issue must have a checklist whose named steps exist and are
  unticked; and a PR that finishes the last unticked steps must say `Closes`.
  It reads the description through the API, so re-running it after an edit
  sees the edit. It has no concurrency group: cancelling one of two runs started
  in the same second could cancel the newer, which is the one GitHub reads. A PR opened by `dependabot[bot]` passes unchecked: no issue
  tracks a version bump, and Dependabot cannot write the references. On `merge_group` it passes without checking: the queue changes
  neither the description nor the issues, and a required check that skipped
  there would hold the queue forever.
- **`issue progress`** (each push to `main`) runs `scripts/issue_progress.py`:
  it finds the PR the pushed commit merged and ticks the steps each of its
  `Part of` lines names, notes the PR on them, and comments what remains. When
  that leaves none, it closes the issue as completed: the owner accepted the
  work by merging it, and can reopen the issue. Any unticked checkbox keeps the
  issue open, and so does a PR that names a step the checklist does not have.
  It runs on the push, not on the PR's `closed` event, because the only form of
  that event with a write token, `pull_request_target`, is blocked on a public
  repository unless an Actions policy allows it. Merges are recorded
  one at a time (`concurrency` with `queue: max`, which cancels no waiting run),
  so two that finish an issue's last steps together both tick, and the later one
  closes it. An edit by hand in the same seconds can still lose a tick, which
  the audit then lists.
- **`issue audit`** (weekly, Monday 05:37 UTC, and on demand) runs
  `scripts/audit_issues.py --write`, which rewrites the description of the
  issue labelled `issue-hygiene` with:
  - open issues whose steps are all ticked, and those that merged PRs are part
    of but that have no checklist;
  - steps a merged PR said it finished that are unticked;
  - unticked steps merged PRs worked on `(in part)` that no open PR names;
  - an epic's unticked items (`- [ ] #N`) whose issue is closed;
  - a report issue with a newer open one of the same kind; its title ends in the
    day or month it covers, such as `CI health: week of 2026-12-15` or
    `Rule audit: November 2026`. A weekly report is also listed when every issue
    it names is closed; a monthly audit is not, since it names finished work as
    evidence;
  - issues quiet for 30 days, open issues without exactly one `type` label, and
    labels on GitHub that differ from `.github/labels.toml`.

  The issue is closed when there is nothing to report, and reopened (or opened,
  if there is none) when there is. Run it without `--write` to print the report.

- **`issue type`** (an issue opened, reopened, labelled or unlabelled) runs
  `scripts/label_issue_type.py`, which adds `needs-type` to an open issue
  without exactly one `type` label and removes it once there is one, by the
  audit's rule. It runs from the default branch, so never a pull request's code,
  and the label it writes starts no run of its own.

`issue link` is the one required check outside `fast gate`: `fast gate` runs
only when code is pushed, and a description edit pushes nothing.

**Labels (`.github/labels.toml`).** The file declares every label and its
group: one `type` on every issue (`bug`, `enhancement`, `refactor`,
`documentation`, `testing`, `question`); optional `area:*` labels named after the
packages, and `area:ci` for the workflows and their scripts; the `parity` theme;
GitHub's triage labels; the labels the issue scripts apply (`issue-hygiene`, the
`weekly-*` labels, `needs-type`); and the
`pull-request` labels `ci.yml` reads by name. A pull request carries only the
last kind, since its issue carries the type. No label is named after the review
that found its issues. `python scripts/sync_labels.py --repo owner/name` prints
what differs on GitHub, and `--apply` creates, updates and deletes labels to
match (moving a label a declared one `replaces` first). It is run by hand after
a change to the file merges, because a deletion takes the label off every
issue; the weekly audit lists what is left to apply.
`tests/unit/test_labels.py` checks that every label `ci.yml` and the scripts
read is declared in its group.

**Dependabot (`.github/dependabot.yml`).** Each Monday Dependabot opens one
pull request bumping every GitHub Action the workflows use that has a new
release, so an action version GitHub retires does not fail the workflows on
the day it goes. It adds no labels (its defaults are not declared in
`.github/labels.toml`). The Python dependencies are left to `constraints.txt`,
updated by hand, and to the weekly checks below.

**Weekly checks (`.github/workflows/weekly.yml`).** Things that go stale
without any pull request breaking them, checked Mondays at 08:47 UTC and on
demand. None of the four checks is a required check:
- **`scripts still run`** runs `scripts/run_scripts.py`: one short real run of
  each probe, benchmark and generator under `scripts/`, about twenty minutes in
  all. A run passes when it exits 0; a generator (the BSM influent files) must
  also reproduce its committed output. What the other runs rewrite (the golden
  numbers, the app icon) is put back. Every script is listed in the runner's
  `RUNS`, in `RUN_ELSEWHERE` (with the file that runs it) or in `SKIPPED` (with
  why), and `tests/unit/test_run_scripts.py` fails on a script in none of them,
  so a new script has to be placed when it is added.
- **`examples still run`** runs `scripts/run_scripts.py --examples --jobs 4`:
  every `examples/*.py`, found by name (a new one is run without being listed),
  each in a scratch folder with the checkout first on `PYTHONPATH`. About an
  hour of solves, four at a time. One that writes into the repository fails.
- **`fast tiers at the newest dependency releases`** installs `.[test]` with no
  `constraints.txt`, on the newest Python release (3.15; move it to the next one once
  that is out, before the classifiers list it), and runs the unit, integration and ui fast tiers. The requirements
  have no upper bounds, so this is what a fresh install gets; the per-PR jobs
  test only the pinned versions.
- **`fast tiers at the oldest dependency releases allowed`** installs aquakin
  with `uv pip install --resolution lowest-direct` on Python 3.12, then the test
  tools held to those versions, and runs the unit and integration fast tiers. It
  checks the floors in `pyproject.toml`. The `mcp` extra needs a newer pydantic
  than aquakin's floor, so it is not installed and the `test_mcp_*` files are
  left out.

The two dependency checks run in five shards each: the unit tier (with ui), and the
integration tier split into four by count. In one job they took 132 minutes and more than
145 on 28 December, and the second was cut off. A job of its own reports each check once
its shards are done.

The scripts and examples jobs are one reusable workflow,
`.github/workflows/script-runs.yml` (`workflow_call`, inputs `check` and
`report`), which the release workflow also calls (**Release gate**, below).

Each check reports to its own issue, labelled `weekly-<check>`
(`scripts/weekly_issue.py`): a failure opens it, or comments on it when it is
open, and the next clean run closes it. A test job's issue step runs whatever
the earlier steps did, so a failed install is reported too, with the log's last
lines. Run `python scripts/run_scripts.py [--examples] [name ...]` locally on a
clean working tree.

**Release gate (`.github/workflows/release.yml`).** On both of its triggers
(a published GitHub Release and the manual TestPyPI rehearsal), the
**`Pre-release check`** job calls `script-runs.yml` for the scripts and the
examples, without `report`: the same commands as the weekly jobs, on the
commit being released, writing no issue (the release workflow's token cannot
write issues either). It runs beside the build, about an hour, and both
publish jobs `needs:` it, so a script or example broken since the last weekly
run holds the upload. The newest- and oldest-releases jobs and the slow and
validation suites are not in it: the slow and validation suites run on every
push to `main` and the integration and slow tiers nightly on 3.12, and the
dependency jobs are the release checklist's pre-flight (run the weekly
workflow by hand, no open `weekly-*` issue; `RELEASING.md`).
`tests/unit/test_run_scripts.py` checks that both publish jobs need it and
the command each caller runs.

**Nightly checks (`.github/workflows/nightly.yml`).** The integration and slow
tiers on the oldest supported Python, 3.12, every night at 05:13 UTC and on
demand; CI runs them on 3.14. The selection, workers and timeouts are CI's,
without coverage, which CI measures on 3.14. The integration tier has CI's nine
shards. The slow tier has a fixed 12 shards
here, with 57 min each (with 8, one took 46 min). A failed
shard keeps its log, and a final job reports them all to the issue labelled
`nightly-oldest-python`, which the next clean night closes. Nightly rather than
weekly because many PRs merge a day, so a failure then points at one day's
merges. Not a required check.

**Merge queue.** The workflow also runs on `merge_group`, the event of GitHub's
merge queue. Choosing "Merge when ready" on an approved PR adds it to the queue.
GitHub then builds `main` plus the PRs ahead of it plus this PR on a temporary
`gh-readonly-queue/main/...` branch, runs the required checks there, and moves
`main` to that commit only if they pass. A PR that fails in the queue is removed
from it, and the PRs behind it are retested without it. `main` therefore only
becomes a combination that was tested as a whole: a PR whose own CI passed
before another PR changed what it is checked against cannot break `main`.

On a queue event the fast shards, `docs`, `docs-examples`, `lint` and
`typecheck` run, and `fast gate` aggregates them. The checks of a PR's own diff
(`test integrity`, `bug fix test`, `mutation`, `smoke`) passed on the PR and
read its base ref, so they skip, and `fast gate` counts a skipped job as passed.
The coverage upload and the path-filtered `widget` / `browser` jobs skip too.
`tests/unit/test_ci_merge_queue.py` evaluates every job's `if:` for a queue
event and fails when a job outside its `RUN_IN_QUEUE` list would run there.
A required check that skips on `merge_group` reports nothing, and the queue
would wait for it forever.

It is on (repository settings, owner only: a ruleset for `main` with **Require
merge queue**), with merge method **Squash**, the same required checks, **build
concurrency 3**, **group size 1** and a **status check timeout of 120 minutes**.
Up to three PRs are therefore tested at once, each on `main` plus the PRs ahead
of it, and merged one at a time. A queue run is one more fast-gate run per merge,
15 to 30 minutes when runners are free. The timeout allows for the wait: with 60
jobs running at once, some waited up to 28 minutes for a runner (December 2026),
and a PR that passes the timeout is removed from the queue.

A green fast gate is the merge gate. The package requires Python 3.12 or later
(`requires-python >= 3.12`), because the jax/jaxlib floor (0.12.1, the one JAX
the suite runs on) requires it. The `unit` and `ui` jobs run on 3.12 and 3.15,
the ends of the supported range, on every PR; `integration` and `slow` run on
3.14, where coverage costs almost nothing, and on 3.12 every night; `validation`
and the heavy tier run on 3.12 only, since they are the expensive jobs. 3.13 is
not run. (Python 3.10 was dropped when the JAX stack stopped installing on it,
and 3.11 when the JAX floor was raised to 0.12.1: until then 3.11 ran a
different, older JAX than the other versions, which only the weekly
oldest-releases job tested.) When adding a runtime
dependency, add it to `pyproject.toml` `dependencies` so the CI install
(`pip install -e ".[test]" -c constraints.txt`) picks it up — the `_make_*`
model generators' `ruamel` need is intentionally *not* a runtime dep (they are
run manually, never imported by the package or tests). `pandas`/`matplotlib` are
**optional** dependencies (the `dataframe` / `plot` extras, for the
`to_dataframe()` / `to_csv()` / `sol.plot(...)` helpers), pulled into the `test`
extra by self-reference (`aquakin[dataframe,plot]`) so the fast gate exercises
them; the library imports them lazily (`require_pandas`), so solving never needs
them.

**Reproducible install (`constraints.txt`).** The abstract `dependencies` floors
in `pyproject.toml` are loose with **no upper caps** (upper-bounding a *library's*
deps propagates to consumers and causes resolver conflicts), so a bare install can
drift as the fast-moving JAX stack (jax / jaxlib / diffrax / optimistix) releases.
Reproducibility for CI therefore lives in the committed **`constraints.txt`** lock
— exact pins of the known-good runtime + test closure — which every `[test]`
install applies via `-c constraints.txt`. A dependency upgrade is then a
deliberate edit: bump the pin(s) in `constraints.txt` (and the matching floor in
`pyproject.toml` if the new minimum rises), run the suite, commit. The `lint` job
does **not** use the lock (it installs only the version-pinned `ruff`).
Every `setup-python` pip cache is keyed on both `pyproject.toml` and
`constraints.txt`, so a changed pin starts a fresh cache instead of restoring
wheels of the old version.
`tests/unit/test_constraints_lock.py` reads the extras each workflow installs
with the lock and fails on a direct requirement of them that `constraints.txt`
does not pin with `==` (or `pyproject.toml` itself), so a new requirement
cannot float to its newest release unnoticed. Transitive dependencies are left
to whoever refreshes the lock.

---

