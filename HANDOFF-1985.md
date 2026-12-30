# Hand-off for #1985 (units plan), 2026-12-30

A backup, not a pull request. Delete this file before opening one.

**In `main`:** steps 1 and 3 of the plan (#2069, #2126, #2156, #2183).

**On the branch `handoff-1985`:** the unmerged prototypes of the plan's PRs 2 to 4, one on top of the other, untested since 2026-12-26:
- PR 2, declare the unit of every catalogue setting: `1b6853d7..05048a1b`.
- PR 3, declare the units of the reporting functions: `b503995c`.
- PR 4, results on any plant clock: `cde1322c..1dad619f`. #2183 brought much of this to `main` in another form; keep only what `main` lacks.

The pre-push hook reports three test-weakening findings on that branch; the owner allowed it once as a backup, so settle them before any pull request. They start from a `main` older than #2183 and #1964, so expect conflicts. Copy the ideas onto a new branch from `main` rather than merging them.

**Left to do:** a design of step 4 for the owner (the last two sections below), then PRs 2 to 4. The owner has not approved PRs 5 to 7.

## PRs 2-4 as built, against the design (2026-12-26)
Branches (local): units-declare (2), units-arguments (3), units-results (4), on balance-weights.
Different from the design:
1. The declaration is `InUnit("m3")`, not `Unit("m3")`: `Unit` is already the flowsheet unit's contract in plant/units.py.
2. A species' unit names the setting that holds the species: `{oxygen_species}`, `{measured_species}`, not one `{species}`.
3. Two more kinds were needed: `OwnUnit("...")` for a number only the user's flowsheet gives a unit (22 settings: controller gains and limits, membrane resistances, organism counts, named constants, film density), and a unit per key of a mapping (Takacs parameters, lab data, influent fractions, an aeration).
4. 146 settings, not 147. All declare. 19 editor labels change: 15 gain a unit, uv.d10 drops its '/log', `flow_signal` and `flow_signals` lose a wrong one (they hold signal names), and an influent's lab map loses one that fitted only some of its entries.
5. PR 3 is much bigger than estimated: 1077 public numbers. 390 now declare (PR 2's settings, and PR 3's prototype area: plant metrics, design, cost, carbon, disinfection, blowers). 687 are left, in 78 files; about half take arrays, often a state or parameter vector with no single unit. Another ~330 arguments have no type annotation at all.
6. The declarations' own test found two wrong ones of mine: mixing_energy and stripped_n2o take kLa per day and have no time_unit argument.
7. `out` had no caller: `per_day` and the declaration give number and label. A load's unit is made from a channel's, so its label stays built by `_load_unit`. `out` belongs with PR 6 (`to=`).
8. Reading the units from declarations showed that the evaluation left energy, methane and dosing out on any clock but days. PR 4 reports them; that is new behaviour and changes one test.
9. The unit reader cannot read kg_CH4, kg_CO2e, a year or a currency, which our own reports print.


## Limits with a unit (owner, 27 Dec, after 0.7.0, part of #1985 step 4)
- Limit("effluent","TSS","10 mg/L") / "0.01 kg/m3": every channel and basis, loads too; converted whatever the model's unit; wrong kind refused; plain number unchanged.
- Evaluation results on request in a chosen unit. Same in study/evaluation.py's limit form.
- Goes in the design the owner reviews for that step. (Option "always g/m3" was refused: users may state quantities in different units.)

## AN's table on #2157 (comment 8109282482): what step 4 must cover
- Units resolved from CONTEXT, not fixed: influent Q/t (model clock in Python, plant clock in a file: owner to decide, or accept Q="1000 m3/h"), Limit max/period, values keyed by name (parameter_values, scenarios, sweep, priors), sigma.
- Most gain from text: Limit, study dictionaries, sigma. Show the unit used in scenario table, measured.csv, study editor (no change of meaning).
- Text accepted at build, fails late with an unclear message: Limit(..., "10 mg/L"), Aeration(do_setpoint="2 mg/L"), Aeration(kla="4.17 1/h").
- Influent table in a flowsheet refuses "t [h]"; a study's data table reads it.
- heating_energy T_feed_C=288 unchecked; size_activated_sludge(HRT=) days; alkalinity mg CaCO3/L vs mol/m3.
- Results without units: final_named, C_named, effluent_averages, params_named, sizing printout.
- #1451 / #1450 overlap with rows 2, 6 and data/exports.
