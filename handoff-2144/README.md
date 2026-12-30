# Hand-off of #2144 (`IntegratorConfig(reuse_jacobian=True)`)

Notes only. **Do not merge this branch**: it is `reuse-jacobian-review` plus this folder.

## State (2026-12-30)

- **Code to push:** branch `reuse-jacobian-review`, head `55f7555d`, with main `a8aa24ce`
  merged in. It fast-forwards the draft PR's branch `reuse-jacobian-option` (`c6be172b`).
- **Owner:** agreed to the option, off by default, and to the name `reuse_jacobian`. They
  know the savings at the default tolerance and that the error can double at a loose one.
- **Review:** cleared at `32fe473d`. Since then: one sentence of the study form's help
  (`f232cddb`, which the reviewer had asked for) and the merge of main.

## Tested on `55f7555d`

- Unit and UI tests: 6,777 passed. Integration files `test_[n-z]*`: 4,085 passed.
- Integration files `test_[a-m]*`: stopped at 48 % with no failure. They passed in full
  on `63fb1a68`, before the merge of main.
- ruff, format and pyright are clean.
- Not run on this head: the option's 11 slow tests (passed on `63fb1a68`), the docs build
  (clean at `32fe473d`), patch coverage.

## Left to do

1. Finish the tests above. #2251 (solve on the compiled plant) came in with the merge and
   changes how every plant solve runs.
2. **Measure the time saved again**, for the same reason: every figure in the docs was
   measured before #2251. `timing_default_settings.py <repo> bsm1|bsm2|a2o`, one core
   (`taskset -c 0`, `OPENBLAS_NUM_THREADS=1`). If the figures moved, correct them in
   `docs/reactors.md`, `docs/plants.md`, `docs/plant_performance.md`,
   `changelog.d/1865.added.md`, the `IntegratorConfig` docstring and `pr_body.md`, and
   tell the owner, who agreed on the old ones.
3. Push once to `reuse-jacobian-option`, replace the PR's text with `pr_body.md` (fill in
   Testing and Patch coverage; the old text calls the name provisional), and mark it
   ready for review (`pulls/2144/ccr/ready_for_review`). It has the `full-ci` label.
4. The owner merges. Step 7 of #1865 (the fast loop and the sensitivity correctors)
   stays open.
