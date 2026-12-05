# Performance indices and effluent compliance from a study (#1036)

Status: **decided** (E1–E8 as recommended, owner's decision); built (the docs
page is `docs/plant_evaluation.md`). Follows the study results layout (#1035,
`.claude/notes/results-files-design.md`).

As built in step 3 (`aquakin/study/evaluation.py`), against the proposal below:

- `report: [...]` became `indices: true`: the effluent, energy and sludge are
  always reported when the plant can give them (with a note when it cannot), so
  only the benchmark indices are a choice (E4); `channels:` picks the effluent
  channels, as `EvaluationSettings.channels` does.
- A `period` is a number in the simulation's time unit, as `Limit.period` is,
  not text such as `30 d`.
- A simulation that did not save every unit's state is evaluated from the
  streams it saved (`evaluate_streams`): the effluent, the limits and the EQI,
  with a note; a limit on a stream it did not save is refused, saying to save
  it (#1133).
- The aeration-system design, `do_saturation` and the digester temperatures are
  study settings, each its `EvaluationSettings` field (#1133).
- E7: `statistics.yaml` never wrote the reserved sections, so dropping the
  reservation changed no code.

## The questions it answers

A practitioner's first questions about a simulated plant, and what aquakin
computes for them today (Python only):

| question | computed by | needs |
|---|---|---|
| does the effluent meet its limits (TN 10, NH4 1, TSS 25, TP 0.5 ...)? | nothing as such; `effluent_averages`, the measure channels (`TN`, `TSS`, `TP`, ...) | the effluent stream over time |
| how much energy: aeration, pumping, mixing, heating? | `aeration_energy`, `pumping_energy`, `mixing_energy`, `heating_energy` (`plant/metrics.py`) | aerated tanks' delivered kLa over time, pumped flows, volumes |
| how much sludge, what SRT / HRT / F:M? | `sludge_metrics` (`plant/design.py`) | effluent, wastage, influent, reactors |
| effluent quality and operating cost as one number? | `effluent_quality_index`, `operational_cost_index(_bsm2)` | all of the above, BSM weights |
| what does it cost / emit? | `operating_cost` (`cost.py`), `carbon_footprint` (`ghg.py`) | energy, carbon dose, sludge, methane, N2O |
| does the mass balance close? | `mass_balance` (`balance.py`) | influents, outlets, inventories |

Only `evaluate_bsm1` / `evaluate_bsm2` put these together, and they take BSM
port names as defaults. `sludge_metrics` already finds roles from the plant's
own record (`effluent_endpoint`, the named stream `wastage`) before guessing
from unit names.

## What exists to build on

- **Roles are mostly declared already.** A flowsheet has `streams:` (named
  endpoints), `influent_endpoint` and `effluent_endpoint`. The BSM2 example
  project names its streams `effluent`, `internal_recycle`, `ras`, `wastage`.
  `Plant.activated_sludge_reactors()` finds the aerated tanks;
  `oxygen_transfer_history` / `_kla_history` give their delivered kLa.
- **A study's saved results hold what the indices read**: the effluent and
  outlets as streams, every unit's state (so any other stream and the kLa of a
  controlled tank can be rebuilt, as `read_results("stream:<name>")` does),
  `parameters.yaml`.
- **A study kind that reads another study's results**: `posterior` names its
  calibrate study with `fit:`, takes its inputs, and goes stale with it.

## Proposal

### 1. Roles in the flowsheet, as named streams

A role is a **reserved stream name** in `streams:`: `effluent`, `wastage`,
`internal_recycle`, `ras` (and `influent` defaulting to `influent_endpoint`).
More than one pumped stream of a kind is a list (`ras: [a.ras, b.ras]`) or a
`pumped:` entry, below. Aerated tanks are found by type
(`activated_sludge_reactors`), and a tank is left out with an explicit list.

Why the flowsheet: a role describes the plant, not one analysis, and every
evaluation, the editor's labels and the BSM evaluators read the same record.
`check_spec` warns when a plant with an aerated tank names no `effluent` /
`wastage`, so a missing role is found when the plant is built, not when an
evaluation fails.

### 2. One evaluation function, the BSM evaluators on top of it

`evaluate_plant(plant, sol, params, settings) -> PlantEvaluation`
(`plant/evaluation.py`, bound as `Plant.evaluate`). It reports, with units:

- **effluent**: flow-weighted averages of each measure channel asked for
  (default the measure channels `TSS, COD, TKN, NOx, TN, TP` the model has,
  and BOD5 by `derived_BOD`), and
  loads (kg/d);
- **energy**: aeration, pumping, mixing (and heating with a digester), kWh/d
  and kWh/m³ treated;
- **sludge**: production kg TSS/d, SRT, HRT, F:M;
- **indices** when asked: EQI and OCI with the updated BSM weights (Alex et al.
  2008), labelled as benchmark indices;
- **cost** and **carbon** when their factors are given (`CostFactors`, grid
  factor);
- **compliance** (below).

`evaluate_bsm1` / `evaluate_bsm2` become `evaluate_plant` with the BSM roles
and the BSM2 terms, so there is one implementation of each index. This is a
refactor that must keep `tests/integration/test_golden_numbers.py` and the
BSM validation tests bit-identical; it is its own commits.

### 3. Limits

A limit is on a stream's channel, with the statistic a permit states:

```yaml
limits:
  - {stream: effluent, channel: TN,  max: 10,  basis: mean, period: 30 d}   # monthly average
  - {stream: effluent, channel: SNH, max: 4,   basis: max,  period: 1 d}    # daily-composite maximum
  - {stream: effluent, channel: TSS, max: 25,  basis: percentile, q: 95}
  - {stream: effluent, channel: TP,  max: 0.5, basis: time_above}           # fraction of time over
  - {stream: effluent, channel: TN,  max: 120, basis: load, period: 1 d}    # kg/d
```

- `basis`: `mean` (flow-weighted over each `period`, the worst period
  reported), `max` (the largest `period` average; without `period`, the
  largest value), `percentile` (`q`), `time_above` (fraction of the run over
  `max`), `load` (`Q × C`, kg per day, averaged over `period`).
- `period` windows are **calendar-aligned from the start of the evaluation
  window**, never rolling (a rolling window is a later option).
- Reported per limit: the value, the limit, `pass`, the margin, the worst
  window's start, and the fraction of time over the limit.
- A steady-state simulation has one value per channel; `basis` other than
  `mean` / `load` / `max` is refused for it.

Compliance needs only the stream series, so it reads the saved
`streams.csv` (or a rebuilt stream) and needs no plant beyond the channel
weights.

### 4. Where it runs: an `evaluate` study kind

```yaml
study:
  kind: evaluate
  simulation: two-weeks      # a simulate study in the same project
  window: [7, 14]            # optional: drop the start-up
  report: [effluent, energy, sludge, indices]
  limits: [...]
  costs: {energy_price: 0.12, sludge_disposal_price: 80, currency: CAD}
```

- It reads the simulation's saved results (as `posterior` reads its fit);
  changing a limit or a price reruns only the evaluation, never a long
  simulation. Its inputs are the simulation's, so re-running or editing the
  simulation makes it stale.
- The energy and sludge terms need the plant: it is rebuilt from the
  simulation's flowsheet (its snapshot when frozen) and its saved states, the
  D4 rule (fresh or frozen simulation only, refused with the reason
  otherwise). A simulation saved with `states: none` gives compliance and
  effluent figures only, and says which reports it could not compute.
- Results: `evaluation.yaml` (every figure with its unit) and
  `compliance.csv` (one row per limit). Scalars only, so `study_results`
  returns them whole (D5) and the assistant gets the answer in one reply.

## Decisions (owner's, all as recommended)

| | decision | options | recommendation |
|---|---|---|---|
| E1 | where roles are declared (**decided: a**) | (a) reserved names in the flowsheet's `streams:`; (b) a `roles:` block in the flowsheet; (c) in each evaluate study | **(a)**: the BSM2 example and `sludge_metrics` already use it; no new field in the stored flowsheet format |
| E2 | where limits live (**decided: as recommended**) | (a) in the evaluate study; (b) in the project's `aquakin.yaml`, shared by its studies; (c) in the flowsheet | **(a)** first: they are inputs of the analysis, staleness is the study's own; (b) can be added as a default the study copies. In the flowsheet (c) a limit edit would make every simulation stale |
| E3 | the limit forms supported first (**decided: as recommended**) | mean / max / percentile / time above / load over calendar periods; rolling windows later | as listed |
| E4 | indices for a plant that is not a benchmark (**decided: as recommended**) | (a) always report EQI / OCI; (b) physical figures always, EQI / OCI only when asked and labelled as BSM indices | **(b)**: EQI / OCI weights are the benchmark's and only compare plants scored the same way |
| E5 | EQI / OCI variant (**decided: as recommended**) | updated BSM1 / BSM2 (Alex et al. 2008), what the code computes now; or also Copp 2002 | **updated only**: the original is not implemented and its AE needs a kLa correlation |
| E6 | where it runs (**decided: as recommended**) | (a) an `evaluate` kind reading a simulation; (b) inside `simulate`; (c) computed on read | **(a)**, with (b) possible later as a `simulate` option that calls the same function |
| E7 | `statistics.yaml`'s reserved `indices:` / `limits:` (**decided: as recommended**) | keep the reservation, or drop it (the evaluate study holds them) | **drop it** with (a) above, so a simulation's files never depend on an evaluation's settings |
| E8 | BSM evaluators (**decided: as recommended**) | rewrite as wrappers of `evaluate_plant` (bit-identical), or leave them separate | **wrappers**, one implementation; it is a refactor in its own PR |

## Order (a PR each)

1. `evaluate_plant` and `PlantEvaluation` (Python), roles read from the
   plant, limits; tests against hand calculations on the single-CSTR plant and
   against `evaluate_bsm1` / `evaluate_bsm2` numbers.
2. `check_spec` role warnings; the BSM evaluators as wrappers (refactor).
3. The `evaluate` study kind: schema, runner, form, reader, editor view, MCP.
4. Docs: a practitioner's page (from a simulation to a compliance table).
