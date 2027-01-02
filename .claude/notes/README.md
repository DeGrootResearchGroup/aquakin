# Claude-facing notes

Dated investigation logs (measurements, probes, A/B results) and design
records, kept out of `docs/` and out of the rules. They never auto-load: read
the one a task needs. A new note gets a row here.

| Note | Contents |
|---|---|
| `.claude/notes/studies-design.md` | the studies design and the owner's decisions (live / frozen, replace with a warning, version notes, unfreezing discards results) |
| `.claude/notes/results-files-design.md` | decided and implemented (steps 1–5): study results as files (an index, summaries, unit states per unit, one `read_results` for every front end), with the format size measurements |
| `.claude/notes/charts-design.md` | decided and built: charts as one `ChartSpec` in core, drawn as SVG (editor, docs) and by matplotlib (notebooks, the MCP's PNG) |
| `.claude/notes/composition-design.md` | decided, not built (#727 step 9): composition declared in the model file as parameter expressions, a flag that leaves a species' COD out of lab COD, one evaluation for every consumer, the ASM tables' migration and its verification |
| `.claude/notes/indices-compliance-design.md` | decided and built (#1036): performance indices and effluent compliance from a study (roles, limits, an `evaluate` kind, its streams-only evaluation and settings, #1133) |
| `.claude/notes/scenarios-design.md` | decided (#1102): scenario and sweep studies, one study with many runs (steady or dynamic), a failed scenario recorded while the others run |
| `.claude/notes/plantwide-model-design.md` | draft proposal for a unified plant-wide model built from the literature: the `extends:` chain, state set, sources per level, validation plan, open decisions |
| `.claude/notes/rate-kernel-log.md` | the vectorized rate kernel's compile measurements (jaxpr share, reduction, end-to-end speedup per model) |
| `.claude/notes/plant-solve-log.md` | accuracy and validation measurements behind the recycle-resolution rules (affine residuals, `rho`, fixed-pass errors, IFT gradient checks) |
| `.claude/notes/steady-tolerance-clock.md` | why a steady state's default tolerance is per day on every clock: the four candidates measured on seven plants and the reactors |
| `.claude/notes/schema-log.md` | the shipped models' temperature-correction and prior-width figures, and the `extends:` size saving, behind the schema rules |
| `.claude/notes/plant-log.md` | plant measurements moved out of `plant.md`: the vectorized stream reconstruction and the primary-clarifier inflow filter against the BSM2 benchmark |
| `.claude/notes/differentiation-log.md` | the reverse-mode overflow investigation, per-model `dtmax` thresholds, the reactor forward-sensitivity and `shared_factor` measurements, the discrete-adjoint accuracy figures |
| `.claude/notes/plant-sensitivity-log.md` | `Plant.solve_sensitivity` corrector measurements (#654), the lean loop's stage-Newton drift diagnostic and its Anderson acceleration |
| `.claude/notes/qsdsan-comparison.md` | aquakin against QSDsan on ASM1, ASM2d, ADM1, BSM1 and BSM2: the plan, the results and the cause of every difference |
| `.claude/notes/test-memory-log.md` | the per-module release of compiled programs in the tests and the integration job's `-n 4`: memory and wall time per shard, with and without it |
| `.claude/notes/axial-colored-jacobian-log.md` | the axial-flow reactors' coloured, banded implicit step: dense vs coloured timings at 10–400 cells, the per-operation costs behind the block-tridiagonal solve and the `"auto"` gate |
| `.claude/notes/full-scale-data-survey.md` | full-scale data for `asm1` and `adm1` (#1742): each plant checked, what it lacks and what to ask its authors for; why gas from a stable digester cannot test `adm1` |
| `.claude/notes/adm1-izzett-protocol.md` | the frozen protocol of the `adm1` retention-time test (Izzett et al. 1992): feed, fitted constants, bars and verdict rule, committed before the run |
| `.claude/notes/adm1-siegrist-protocol.md` | the frozen protocol of the `adm1` step-in-load test (Siegrist et al. 2002, Fig. 9a), with the trial on made-up data behind its bars |
| `.claude/notes/check-results-design-2136.md` | decided, steady states built (#2136): an independent check of every "converged", and `verify` on request; past bugs replayed on their unfixed code, false alarms, cost on BSM1 and BSM2 |
| `.claude/notes/sbml-feasibility.md` | whether SBML can state the shipped models: the rates of all 21 against two SBML simulators, what its algebraic rules, units and annotations lose, and what Antimony keeps |
