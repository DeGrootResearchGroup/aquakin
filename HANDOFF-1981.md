# Hand-off of #1981 (not for main; the code is on branch `handoff-1981`)

Head 223fe7d3: the fix and its 18 tests on main a8aa24ce. No PR is open.
- Tested: the full fast plant set and unit tier, 11,691 passed, patch coverage 100 % of 106 lines, on the commit before the last merge of main (497a29bc, on e4cf1e0d).
- Tested on the head (it met #2262 in `plant/steady_solve.py`: imports, and `_growth_at` now uses `SolveCache.built`): the unit tier and the steady-state, sensitivity, cache, compile, mineral and recycle tests, 6,876 passed. That subset covers 96 % of the changed lines; the full set above covered them all.
- Left: open the PR from `handoff-1981` with the text below and `full-ci`; send AF and AC the number and head; bring main in first if it conflicts. Slow, validation, heavy and browser suites were not run.
- #2269 changes `SolveCache.get` and an import in `plant/solve_cache.py`: keep both sides. `built` must call `get` once on every path.

# Draft PR text

Closes #1981

## Summary

A plant with a recycle can be solved inside `jax.jit` when its parameters and start are ordinary values, for example under a traced cost weight. `solve`, `steady_state` and `solve_sensitivity` raised `TracerArrayConversionError` there.

**Cause.** The checks before a solve read numbers: an eigenvalue of the flow map, the difference between two maps. Inside `jax.jit`, JAX traces an operation on constants too, so they met tracers. The coloured Jacobian's probe, which comes next, did the same.

**Fix.** Where every value is concrete, the checks and the probe are worked out outside the trace.

## Things a reviewer should know

- **Two small helpers.** `is_concrete(plant, ...)` (`plant/concrete.py`): nothing given is traced, nor any unit or influent. `outside_trace()` (`core/tracing.py`): compute with concrete values now.
- **Why not `jax.ensure_compile_time_eval`,** as the issue suggested: it also folds the constants of every function traced within it. That ran the error branch of a unit's own `equinox.error_if` although its condition did not hold, and made a repeated solve compile again. Two existing tests caught it. `outside_trace` is JAX's public `jax.core.eval_context`, which does the first part only.
- **What the plant keeps.** With the checks fixed alone, a plant solved first inside a trace failed in its next ordinary solve: its cached program held a value of that trace. Every program a plant keeps is now built through one method, `SolveCache.built`, outside the caller's trace, as the reactors' cache does.
- **The default start stays concrete.** Without `y0`, the start was traced inside `jax.jit`, so the checks were silently skipped. They now run there too, so a recycle loop with no outlet is refused instead of running out of steps. The same warnings can appear there as outside.
- **Not changed.** Values that really are traced skip the checks, as before.

## Testing

- New, `test_recycle_plant_inside_jit.py`: seven kinds of solve on a small recycle plant, with and without `y0`, each inside `jax.jit` and then outside on the same plant, against another plant solved outside only; the loop with no outlet; a gradient afterwards, against finite differences. 16 of the 18 fail without the fix.
- The unit tier and every integration test that names a plant, on `main` at #2251: 11,691 passed. On the head, with `main` at #2268: the unit tier and the steady-state, sensitivity, cache, compile, mineral and recycle tests, 6,876 passed.
- Not run locally: the `slow`, `validation`, heavy and browser suites (the `full-ci` label runs the first three).

## Patch coverage

100 % of 106 changed lines in the full local set; the last merge of `main` changed one more line, which its tests cover.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
