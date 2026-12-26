---
paths:
  - "aquakin/models/**"
---

# Rules — `aquakin/models/`

When adding or editing a shipped model:

- **`docs/model_catalog.md`** — the full per-model catalog (what each shipped
  model is, its provenance, and the documented corrections). Read it before
  touching a model so you do not reintroduce a fixed import bug.
- **`.claude/rules/schema.md`** — the YAML schema rules (also auto-loads for any
  `*.yaml`): stoichiometry expressions, `extends:`, `auto`/`?` coefficient
  resolution, `composition:`, `speciation:`, `precipitation:`, positivity.
- Run `scripts/verify_sumo_asm.py` after any hand-edit to a SUMO-derived ASM model.
- Per the comment convention (see root `CLAUDE.md`), scientific provenance goes in
  a model YAML's `references:` block, not in code comments.
- **The numbers each shipped model gives are recorded** in `tests/golden/<name>.json`
  (`tests/integration/test_golden_numbers.py`). A new model needs a record
  (`python scripts/update_golden.py <name>`); an edit that moves a recorded
  number is the owner's decision, and the `test integrity` job waits for their
  `numbers-changed-approved` label. Rules: `.claude/rules/tests.md`.
- **No reaction may consume a species at zero** (`tests/integration/test_positivity_properties.py`):
  give every consumer a switching function on what it consumes, or, where the
  published model has none, list the `model/species` pair in `RECORDED_DRAINS`
  with the reason; a new entry needs the owner's `test-weakening-approved`. A
  drain the model's source does not have is a stoichiometry or rate error that
  conservation cannot see.
- **No model may make oxygen or consume N2** (`tests/integration/test_electron_acceptor_signs.py`,
  over the shipped and example models): net of every reaction, at sampled
  states. A process that returns acceptor (a storage row booked against
  biomass) must be outweighed wherever its rate can run; where the published
  model is not, list the pair in `RECORDED_ACCEPTOR_REVERSALS` with the reason
  and a witness state.
- **Each population does only what its `populations:` entry declares**
  (`tests/integration/test_population_invariants.py`): only a population with
  `may_produce` oxidizes nitrogen, only to those species, and its biomass grows
  only while a declared substrate is consumed. Where the published model does
  not, list the case in `RECORDED_POPULATION_EXCEPTIONS` with the reason and a
  witness state.
- **Every shipped model has a declared comparison, measured or benchmark**
  (`tests/unit/test_validation_coverage.py`): a test in `tests/validation/`
  marked `@pytest.mark.validates("<model>", source=..., against=...,
  parameters=...)`. `against` says what it is compared with, in the terms of the
  Verification and validation pages: measurements (`independent_data`,
  `source_data`), which validate, or a benchmark's reference simulation
  (`benchmark`), which verifies; a model counted through a benchmark alone is
  reported as having no counted measured comparison. `parameters` says whether
  it runs the shipped defaults or the source's own set (`published`), so the
  record does not overstate what was shown. A calibration check, an `xfail`
  test or a `closed_form` does not count: the first fits the data it is judged
  on, the second may not run, the third tests no data. A model with no counted
  comparison is listed in `RECORDED_NO_COMPARISON` with the reason; a new entry
  needs the owner's `test-weakening-approved`.
- **Every shipped model has a declared verification** (the same scanner, the
  `verifies` mark): `@pytest.mark.verifies("<model>", source=..., against=...,
  scope=...)` on the test that checks it, `against` being
  `published_equations` (a `tests/unit/test_*_published_rhs.py`, each of which
  must carry one), `benchmark`, `another_model` or `another_simulator` (recorded
  results of an independent program: `tests/unit/test_qsdsan_rates.py`), and `scope` either `full` or
  `partial: <what is not checked>`. A closed form alone does not count. The
  scope must agree with the model's page: a model with only partial marks has a
  page that opens with **Verified in part** (`tests/unit/test_validation_page.py`).
  A model with none is listed in `RECORDED_UNVERIFIED`, empty today; a new entry
  needs the owner's `test-weakening-approved`.
