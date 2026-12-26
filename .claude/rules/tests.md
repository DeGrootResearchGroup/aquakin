---
paths:
  - "tests/**"
---

# Rules — `tests/`

How tests are written here. The aim is a suite that **fails when the code is
wrong**; a test that passes for any plausible wrong answer is worth nothing and
hides the gap from the coverage number.

## A test must be able to fail

- **Assert the value, against something independent of the code under test**: a
  closed form, a conservation law, a published number, a finite difference, a
  second independent implementation, or a hand-built expected structure. In that
  order of preference.
- **`isfinite`, `is not None`, `isinstance`, a shape, or "did not raise" is never
  the only assertion** of a test of numerical behaviour. They are fine as extra
  lines beside a value check, and as the whole test only when the property under
  test *is* the type, the shape or the absence of a warning (say so in the name).
- **The name and docstring state what is asserted.** A test called
  `test_..._mass_balance` asserts the balance closes to a tolerance; if it only
  checks that the solve ran, call it a smoke test or, better, add the assertion.
- **Before trusting a new test, break the code and watch it fail.** For a bug
  fix, run the regression test against the unfixed code first (stash the fix, or
  revert the one line) and confirm it fails for the right reason. For a new
  feature, perturb the implementation (flip a sign, change a constant) once and
  confirm a test notices. Say in the hand-off that this was done, or that it
  could not be.
- **Tolerances are justified by the method, not tuned until green.** A closed
  form or a bit-identical refactor gets `rtol <= 1e-8`; an adaptive solve gets a
  tolerance a decade or two above its `rtol`; a finite difference gets what its
  step supports. Anything looser than `1e-2` needs a comment giving the reason.
  Never loosen a tolerance, widen a bound, or add `abs=` to make a failing test
  pass: find out why it moved. If the new value is right, say why in the commit.
- **Scale a profile's RMS deviation by the measured profile's own range** (its
  peak or plateau), never by an input total or an axis limit larger than the
  data reach, and check once that a deviation the size of the data's scatter
  fails: a larger scale lets a profile that misses its peak pass.
- **Pass `abs=` explicitly to `pytest.approx` when the expected value can be
  ≲1e-10** (a sensitivity, a small loss, a rate near depletion, an exact zero):
  its default `abs=1e-12` otherwise passes any answer that size, whatever `rel`
  says. Use `abs=0`, or an absolute tolerance with its reason.
  `np.testing.assert_allclose` defaults to `atol=0` and has no such trap.
- **Do not weaken, skip, `xfail` or delete a failing test to get green.** An
  `xfail` is only for a documented open defect, is `strict=True`, and names the
  defect. A `skip` needs a condition that is actually about the environment.
  The `test integrity` CI job (`scripts/check_test_integrity.py`, which
  the pre-push hook also runs) refuses a removed test, fewer checks, an added `skip` / `xfail`,
  a loosened tolerance, a raised `RECORDED` entry (a lowered `RECORDED_FLOOR_*` one,
  or a table switching between the two), a loosened limit constant or a changed
  `conftest.py` hook; only the owner approves one (`test-weakening-approved`).
- **The numbers the shipped models and benchmark plants give are recorded** in
  `tests/golden/*.json` (`tests/integration/test_golden_numbers.py`). When one
  fails, find what moved it; rewrite a record (`python scripts/update_golden.py
  <name>`) only for a change the owner agreed to, never to get green, and the
  `test integrity` job waits for their `numbers-changed-approved`. A new shipped
  model gets a record in the same change. The example projects' flowsheet
  fingerprints are recorded the same way (`update_golden.py --fingerprints`),
  since a moved one turns every saved study of that plant stale. A change that
  re-records a model redraws its validation figures in the same PR
  (`python scripts/validation_figures.py --only <names>`): the page shows them
  as current.
- **Physical invariants are property tests**: over every shipped model,
  conservation (`check_conservation`) and positivity
  (`test_positivity_properties.py`: no reaction drains a species at zero),
  and over the example models too, the electron acceptors' direction
  (`test_electron_acceptor_signs.py`: net of every reaction, no state makes
  oxygen or consumes N2, which a reaction can do while it balances) and the
  declared populations' roles (`test_population_invariants.py`); over
  randomly generated small plants (`test_random_plant_properties.py`), the mass
  balance's closure and the steady state against a long dynamic solve. **An
  exception names the convention that explains it** (untracked N2, a rounded
  published coefficient); one nobody can explain is a model error to fix.
- **A surviving mutant is a missing assertion.** For the modules in
  `[tool.mutmut]`, the `mutation` CI job fails when a module has more mutants no
  test kills than `scripts/check_mutants.py` records; never raise its `RECORDED`
  entry. Kill one with a test of the behaviour it changed (`mutmut show <name>`);
  mark one no test can kill `# pragma: no mutate` with the reason. A test the run selects
  must set up its own state (`tests/mutation_gc.py` collects garbage before each
  test), stay under about 2 s (`check_mutants.py` warns) and within the 1 GiB a
  mutant's worker may add (`tests/mutation_memory.py`): past it, MemoryError.
- **A repository-wide count check is a ratchet built on `tests/ratchet.py`**
  (`ratchet_problems`): record today's debt per file, fail on a new one and on
  a stale entry. A script under `scripts/` is tested by loading it with
  `tests/script_repo.py` (`load_script`, and `Repo` for one that reads git).
- **Errors are tested by message**: `pytest.raises(SomeError, match="...")` with
  the specific exception class and a fragment of the message that identifies the
  branch. Never `pytest.raises(Exception)`, and not a bare
  `pytest.raises(ValueError)` where the function has several `ValueError`s.
  Every new `raise` gets a test. `tests/unit/test_raises_match.py` counts the
  message-less and broad ones per file and fails on any new one.
- **An error or warning that tells the user what to do gets a test that does
  it**: trigger the message, follow its advice, and check the result (a value,
  not just "no error"). Advice that names real keywords can still be wrong, and
  a user who follows it gets a second error. `tests/unit/test_user_hints.py`
  checks only that the keywords a message names exist.

## Intermittent failures

- **A test that fails intermittently is a bug**: find the cause, or open an
  issue naming the test and the suspected race. Never re-run CI to get past it,
  because the next failure lands on someone else's PR.
- **Never use `sleep` as synchronization in a test**: wait on the condition
  itself, with a timeout, so a slow runner cannot make it fail.

## Keep the suite fast

Compiling a solve costs far more than running it, so tests share compiled programs.

- **Never reload a model per test.** The solve caches key on model identity, so a
  fresh `load_model_from_file` recompiles every solve. Use the session
  `simple_model` or `load_model(...)` (cached), and put reactors, plants and
  solves several tests read in module or session fixtures. A test that mutates
  a shared object (sets an attribute, counts or clears a cache) builds its own.
- **A compiled program does not outlive its module.** Every worker drops its compiled
  programs after each test module (`tests/jit_maps.py`), so a worker's memory is bounded by its
  largest module; share a compiled solve through a module fixture, not a session one. A test that
  asserts nothing recompiles (`xla_compiles`) warms the solve up itself. A module ending past 3/4 of
  `vm.max_map_count` fails: release within it (`_released_after` in `test_species_renaming_invariance.py`).
- **Use the single-CSTR plant** (`make_cstr_plant`) for any property that does
  not depend on plant size; build BSM1 / BSM2 only to test what needs them.
- **A test reactor differentiated in forward mode through its solve caps
  `max_steps`** at `FORWARD_MODE_MAX_STEPS` (`tests/helpers.py`), unless the
  test is about the step limit: the forward-capable adjoint's compile grows
  with `max_steps`, and the library default (100 000) is sized for real models.
- **A fast-tier test over about 10 s needs a reason**; otherwise shrink it or mark
  it `slow`. `scripts/check_fast_tier_budget.py` flags one recorded over 30 s
  in two refreshes running, in the weekly `commit-durations` job (not the fast gate: a recorded time is
  stale until the next refresh): fix the test, do not add it to the script's
  `RECORDED` list to get green.

## Gradients

Every integration suite that solves has an AD test, and it **checks the value**:

- against the closed form where there is one (first-order decay:
  `d[A]/dk = -t [A]0 exp(-k t)`), otherwise
- against a central finite difference of the same loss (state the step and use a
  tolerance it supports), or against a second AD route (forward vs reverse, the
  stable adjoint vs the JAX adjoint).

"Finite and the right sign" is the minimum for a whole-plant solve too expensive
to difference in the fast gate, and then the same code path needs a value check
on a small analogue (the single-CSTR plant in `conftest.py`).
`tests/unit/test_gradient_values.py` fails on a new test that differentiates
and checks no value (only finiteness, a sign, or a bound against a constant); a
test that differentiates for another purpose goes in its `EXEMPT` list with
the reason.

A gradient test through a `calibrate` / `Plant.calibrate` objective must pass
`priors=None` (or subtract the prior's gradient) unless the prior is under
test: shipped models declare priors, and a prior's closed-form gradient can
dominate the objective, so a finite-difference match then says nothing about the
solve's adjoint.

## Reuse before writing

- **Look in `tests/conftest.py` first, then `tests/helpers.py`.** The shipped
  models (`asm1`, `adm1`, `asm2d`, ... and `bsm2_asm1`), `simple_model`,
  `make_cstr_plant` / `cstr_plant`, the decay reactors and `FIXTURES` are
  fixtures in conftest; plain functions a test calls (`single_cstr_plant`,
  `constant_feed`, `write_yaml`, ...) are in `helpers.py`. Use
  `FIXTURES / "x.yaml"`, never the cwd-relative `"tests/fixtures/x.yaml"`.
- **A fixture or helper needed by a second file moves to `conftest.py`** (or a
  `tests/` helper module) in the same change; it is not copied, and a test
  module does not redefine a conftest fixture. A model file a test needs is
  loaded by a module- or session-scoped fixture, not in the test or a
  per-test helper. `tests/unit/test_shared_fixtures.py` fails on a copy, a
  redefinition, or a new in-test load; a test that needs a model object of its
  own goes in its `EXEMPT` list with the reason.
- **The same checks over several models or cases are one parametrized test**
  (`pytest.mark.parametrize`, as `test_asm_family.py` does), not a file per
  model with the tests pasted in.
- Tests may use private names to *inspect* (`plant._jit_cache`), but a test that
  needs a private hook to *set up* is telling you the public seam is missing.
- Do not depend on execution order or leave process-global state changed (x64,
  warnings filters); restore it in a fixture. A test calling `clear_model_cache()`
  takes `restored_model_cache` (`tests/unit/test_model_cache_isolation.py`).

## Tiers and what actually runs

| Tier | Selected by | Runs |
|---|---|---|
| fast | `tests/unit`, `tests/integration` and `tests/ui`, `-m "not validation and not slow"` | every PR (the merge gate) |
| slow | `@pytest.mark.slow`, or use of a fixture listed in `_SLOW_PLANT_FIXTURES` (`conftest.py`, keyed by its defining file, so a same-named fixture elsewhere stays fast) | merge to `main`, and `full-ci` PRs |
| validation | `@pytest.mark.validation` | merge to `main`, and `full-ci` PRs |
| docs examples | the python blocks of `README.md` and the user guide (root `conftest.py`); the pages in its `SLOW_PAGES` are `slow` | every PR (`docs-examples`); the slow pages as `docs-examples-slow`. See `.claude/rules/docs.md` |
| heavy | `@pytest.mark.heavy` | path-filtered, one test per process |

- **A test in `tests/validation/` without `@pytest.mark.validation` runs in no CI
  job**: the fast gate does not look in that directory and the validation job
  selects by marker. Mark every test there (a module-level
  `pytestmark = pytest.mark.validation` is simplest).
- `tests/ui/` runs in the fast gate as its own unsharded `ui` job, the only job
  that imports the editor and measures `aquakin_ui` coverage. `tests/browser/`
  (the editor driven in Chromium with Playwright) runs only in the path-filtered,
  non-required `browser` job, outside `fast gate`; run it locally when a change
  touches the canvas or the form (`.claude/rules/ui.md`).
- Keep the fast gate meaningful: a feature whose only tests are `slow` is
  unprotected on a normal PR. Give it a small-plant or unit-level test in the
  fast tier that exercises the same code path, and keep the full-scale one slow.
- **Mark slowness per test, never per module or class**: a module-level
  `pytestmark = pytest.mark.slow` also hides every cheap test the file gains
  later. `tests/unit/test_slow_marks.py` enforces it; the weekly
  `commit-durations` job lists the `slow` tests recorded under 5 s as candidates
  for the fast tier (advisory, `scripts/check_fast_tier_budget.py`).
- New test file in `tests/integration` or `tests/unit`: the shard split reads
  `.test_durations`; CI refreshes it, so do not edit it by hand.
- **Measure coverage with a bare `--cov` (followed by another option, or it
  takes the next path as its value), never `--cov=aquakin` or a dotted path.**
  The packages are `source_pkgs` in `pyproject.toml`. A named package is a
  `source` folder, cut from each name in `coverage.xml`, so both packages'
  `__main__.py` become `__main__.py` and Codecov and `scripts/patch_coverage.py`
  read one for the other (`tests/unit/test_coverage_paths.py`). A dotted target
  makes coverage `find_spec` it inside its trace callback, importing JAX
  re-entrantly: SIGABRT, no traceback. To scope a report, read the rows you
  want (`--cov --cov-report=term-missing`).

## Coverage before the push

Find patch-coverage gaps **locally**, before pushing (CLAUDE.md checklist item 2):

```bash
pytest <the tests that exercise the change> -m "not validation and not slow" \
    --cov --cov-branch --cov-report=xml
python scripts/patch_coverage.py
```

For each line it reports (an untracked `.py` file needs `git add -N`), write the
test that checks what the line does, or say in the PR why it cannot be covered.
A line only `slow` tests cover reads as missed: cover it from the fast tier or
say the PR needs `full-ci`. Never close a gap with `# pragma: no cover` or a
test that only executes the line.

## What to test for a change

| Change | Test |
|---|---|
| bug fix | a regression test that fails on the old code (the `bug fix test` CI job runs it on the old code when the PR adds a `.fixed.md` or `.fixed.<n>.md` fragment) |
| new public function or option | a value test of the behaviour, each error branch by message, an AD test if it is differentiated; a case in `tests/unit_cases.py` (the same answer in another unit system), or a reason there |
| new AST node / rate function | `tests/unit/test_nodes.py` (value, gradient at the edge of the domain), parser round trip, kernel-vs-scalar equality in `test_vector_kernel.py` |
| new plant unit | mass balance across the unit, steady state against a hand calculation, spec round trip, catalogue entry |
| new shipped model | `check_conservation` clean, a validation test against the published data, declared with `@pytest.mark.validates` (`tests/validation_coverage.py`), and an independent right-hand side (form the owner approved on #1739): the paper's matrix, rates and constants transcribed into `tests/published/<model>.py` from the paper *before* reading the YAML, compared by `tests/published_rhs.py`'s `compare` at states with every switch away from 0 and 1, at the paper's temperatures, at the defaults and `scaled`; each deliberate difference named in the `Correspondence`, never a looser tolerance; errors planted in the model file must each fail it; its comparison test declared with `@pytest.mark.verifies` and its scope |
| refactor with no behaviour change | no new test, but the existing ones must pass **unchanged**; editing a test in a refactor needs a stated reason. How to show behaviour was preserved: `CLAUDE.md`, *Behaviour-preserving refactors* |

Run what you changed before handing off (`pytest path/to/test_file.py`, then the
fast gate for anything cross-cutting) and report the actual outcome. If a test
could not be run here, say so plainly rather than implying it passed.
