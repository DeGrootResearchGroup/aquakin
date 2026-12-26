# Fitting experiments as they were run: design note (#1680, #1724)

26 December 2026. Design approved for prototyping, adoption not. The prototype is
on branch `claude/time-varying-fits`; nothing here has shipped.

## The problem

`calibrate` fits a batch at constant conditions with nothing added. `Plant.calibrate`
takes no doses. `profile_likelihood` takes one batch. A pH titration, a temperature
ramp or a dosed test has been fitted by hand each time (#1661, #1693, #1652).

## Recommendation

1. **`BatchReactor` accepts conditions that vary in time.** `ParticleTrackReactor`
   stays as it is, for CFD tracks.
2. **The batch's start carries how it was run.** Where a fit takes an initial state, it
   also takes a `Run`: the state, the conditions and the doses. No function gains a
   parameter, so no recorded limit rises.
3. **A fit takes interventions at known times only**, and refuses the rest with a
   message that says what to do.

## Question 1: where do varying conditions live?

### A. `BatchReactor` accepts them (recommended)

```python
run = aquakin.VaryingConditions(pH=(t_h, pH_measured), T="298.15 + 0.5*t")
reactor = aquakin.BatchReactor(model, run)
fit = aquakin.calibrate(reactor, C0, mg, t_obs, ["struvite_precipitation.k"], time_unit="h")
```

- Each condition is a number, a record `(t, values)`, or an expression of time (the
  language influents and setpoints already use). Records need not share sample times.
- Everything built on `BatchReactor.solve` takes it: doses, `time_unit`,
  `solve_sensitivity`, `fisher_information`, `calibrate`.
- `t` is on the clock of the solve or of `t_obs`, as for an axial reactor's inlet.

### B. `ParticleTrackReactor` gains `solve(t_span, t_eval, ...)`

```python
track = aquakin.Track(t_d, {"pH": pH_measured, "T": jnp.full(66, 298.15)})
reactor = aquakin.ParticleTrackReactor(model, track)
fit = aquakin.calibrate(reactor, C0, mg, t_obs, ["struvite_precipitation.k"])
```

- No new class, but every condition must be on one grid, in the model's own time unit,
  with no expressions.
- It would need its own copy of what `BatchReactor` has: events, `time_unit`,
  sensitivities, the stable adjoint. That is two batch reactors kept in step.
- A user has to know that a titration is a "particle track".

### C. Conditions as extra states or parameters

Rejected. It changes the model, its fingerprint and the Jacobian for what is an input.

## Question 2: how does a fit receive a run?

`calibrate` and `calibrate_plant` are at their recorded parameter limits (20 and 24), so
an option has to fit within them. All four below keep every capability.

### A. `C0` / `y0` takes a `Run` (recommended, and what the prototype now does)

```python
seeded = aquakin.Run(C0a, aquakin.VaryingConditions(pH=(t_h, pH), T=298.15),
                     events=[aquakin.Dose({"X_struvite": 0.41}, at=2.17)])
aquakin.calibrate(reactor, [seeded, C0b], [ya, yb], [ta, tb], free, time_unit="h")
held = aquakin.Run(y0, events=[aquakin.Dose({"tank.SNH4": 3.0}, at=[20, 40, 60, 80])])
plant.calibrate(y, t_obs, free, target="tank", time_unit="min", y0=held)
```

- One start per batch is already the rule, so one run per batch needs nothing new. A
  plain state still works, and may stand beside a `Run`.
- `profile_likelihood`, `plant_profile_likelihood` and `predictive_band` take it too,
  with no new argument. `Experiment(C0=...)` could, which would give the Fisher
  information doses (not built).
- Weakness: the argument is called `C0`, and now holds more than a concentration.

### B. The reactor carries conditions and doses; a fit takes one per batch

```python
a = aquakin.BatchReactor(model, aquakin.VaryingConditions(pH=(t_h, pH), T=298.15),
                         doses=[aquakin.Dose({"X_struvite": 0.41}, at=2.17)])
b = aquakin.BatchReactor(model, aquakin.OperatingConditions(pH=8.0, T=298.15))
aquakin.calibrate([a, b], [C0a, C0b], [ya, yb], [ta, tb], free, time_unit="h")
plant.add_dose("tank.SNH4", 3.0, at=[20/1440, 40/1440])      # a plant holds its own
```

- `Experiment(reactor=)` already works this way for conditions.
- `plant.calibrate` is a method of one plant, so two plant runs dosed differently cannot
  be fitted together without a new way to pass several plants.
- Doses held by a reactor or plant act in every solve, also where nobody expects them.

### C. One object for the whole data set

```python
a = aquakin.Dataset(C0a, ya, ta, conditions=run_a, events=[aquakin.Dose(...)])
b = aquakin.Dataset(C0b, yb, tb)
aquakin.calibrate(reactor, [a, b], free, time_unit="h")
plant.calibrate(aquakin.Dataset(y0, y, t_obs, events=[...]), free, target="tank")
```

- The tidiest call, and it takes `calibrate` well below its limit.
- It replaces three positional arguments of the most used function. Every existing script
  and document changes, or both forms are kept side by side.

### D. An existing config

None fits. `OptimizerConfig`, `DifferentiationConfig`, `LaplaceConfig` and `PriorConfig`
say how to fit, not what was measured. `FreeICConfig` is the nearest, but it is given
only when initial pools are fitted, and is one per fit, not one per batch.

### Side by side

| | A. `Run` as the start | B. on the reactor | C. `Dataset` |
|---|---|---|---|
| New parameters on a fit | none | none | fewer than now |
| Existing scripts | unchanged | unchanged | rewritten, or two forms |
| Same for reactor and plant | yes | no | yes |
| Saved fit | a list of runs beside `initial_states.csv` | the reactor's settings, which a fit does not save today | one file per data set, a new format |
| Study | `conditions:` and `doses:` on each `experiments:` entry | `reactor:` becomes a list | the `experiments:` entry is the `Dataset` |

A keyword of its own (`protocol=`, or `conditions=` and `events=`) reads well too, but
raises both recorded limits.

## Question 3: which interventions can a fit take?

| Intervention | In a fit | Why |
|---|---|---|
| `Dose` or `Event(at_times=)`, any reset | taken | the times are fixed, so the gradient is exact |
| `Event(cond_fn=)`, a dose at a threshold | refused | when and how often it fires depends on the parameters |
| `terminal=True` | refused | later samples have no prediction; end `t_obs` there |
| a dose outside the batch's own times | refused or warned of, below | usually a wrong time unit or clock |
| a dose's time as a fitted quantity | refused | no derivative is available; it raises, it is never zero |

A threshold-dosed run can still be fitted: run `plant.solve` with the state event, read
the times from `events_log`, or use the logged ones. Peng et al. (2014) dosed by hand
every 15-30 min (p. 15), so their tests are time events.

A dose raises a concentration at once and leaves the volume unchanged. A long or large
addition is a feed: a dosing unit or an influent expression, which a plant fit already
takes.

## What a user sees when a dose falls outside the data

Each batch has its own clock: it starts at 0 (a plant's, at its `t_span`) and ends at
its last sample. Nothing carries over from one batch to the next, so there is no "between
batches". Two batches logged on one continuous clock must each be shifted to start at 0;
a dose left on the shared clock shows up as one of these cases.

| The dose's times | What happens |
|---|---|
| Any before the batch starts | `ValueError`: "dataset 1: 'dose A' has a time of -1, before the batch starts: it runs from 0 to 20" |
| All at or after the last sample | `ValueError`: "... so it changes no prediction. Give times in the unit of t_obs, on this batch's own clock." |
| Some at or after the last sample | `RuntimeWarning` with the count; the fit goes on, since those doses affect no sample |
| At the start exactly | made before the run; a sample at the start is the state before it |

A sample is taken before a dose made at the same time. In a plain `solve`, an event
outside the window is still ignored without a message, as today.

## Can a `Run` be misread?

- **By a function that makes no doses: no.** Converting a `Run` to an array raises a
  `TypeError` that names the functions that take one and how to solve with its parts.
  Tested on `BatchReactor.solve`, `solve_sensitivity`, `sensitivity`,
  `fisher_information`, `optimize_experiment`, `Plant.solve`,
  `Plant.solve_sensitivity` and `plant_fisher_information`. The refusal is in `Run`
  itself, so a function written later refuses it too, if it reads its start as an array.
- **By a tool that wraps a fit:** `predictive_band` refuses a plain state from a fit made
  with `Run`s, since the band would leave the doses out.
- **The other way round: no.** Only an actual `Run` object is read as one, never a dict
  or a list with matching contents. Arrays and lists of arrays pass through untouched. A
  dict was never accepted as `C0` and still is not.

## Studies and saved fits (designed, not built)

```yaml
experiments:
  - data: data/magnesium.csv
    initial: {S_Mg: 4.94, S_NH: 30.2, S_PO4: 15.5}
    conditions: {T: 298.15, pH: {record: data/ph.csv}}   # or pH: "6.5 + 0.1*t"
    doses: [{add: {X_struvite: 0.41}, at: 2.17}]
```

- A plant study takes the same `doses:` with `unit.species` names.
- A saved fit records each batch's run, in one of the ways below.
- Record tables join the study's fingerprint, as data tables do.
- `profile` over several experiments drops the study's one-experiment check.

### How a saved fit would record the runs (the stored format is the owner's decision)

**A. A `runs.yaml` beside the other files (recommended)**, records as tables:

```yaml
# runs.yaml: one entry per batch, in the order of initial_states.csv
time_unit: h
runs:
  - conditions: {T: 298.15, pH: {record: runs/batch_0_pH.csv}}
    events: [{dose: {X_struvite: 0.41}, at: [2.17], name: dose X_struvite}]
  - {}                      # a plain initial state
```

- The same words as a study's `experiments:`, so one reader and one writer serve both.
- An older fit has no such file and still loads. By the rule for saved fits an added part
  does not raise the format number, but an older aquakin would then load a dosed fit
  without mentioning its doses. Raising the format from 2 to 3 for fits with runs makes
  it refuse instead. Recommended: raise it for those fits only.
- An `Event` whose `apply` is Python cannot be stored. It is written as
  `{event: name, at: [...], not_saved: a Python function}`. The fit loads and its numbers
  can be read; anything that solves from it refuses and names the event.
- A saved fit does not hold a batch's starting state today unless pools were fitted.
  Recording the runs without the starts would leave half the experiment out, so
  `initial_states.csv` should then be written for every fit with runs.

**B. Inside `fit.yaml`.** One file fewer, but a 60-point pH record in the middle of the
summary a person reads.

**C. Not at all, only a note that the fit had runs.** The least work, but the fit cannot
be repeated or sampled from its folder.

## How the gradient works

The stable adjoint differentiates one smooth solve. A dosed run is a chain of them, so
`integrate/segmented_adjoint.py` walks the segments backwards with the transposed
derivative of each reset between.

- One segment is compiled, whatever the number of doses.
- The forward pass keeps only each segment's start. The backward pass solves each
  segment again, so one step buffer is alive at a time. The price is one more forward
  solve per gradient.
- `Plant.solve` under `jax.grad` or `jax.jit`, with the default `diff`, takes it when the
  caller gives time events. A plant whose only events are an SBR's phase switches keeps
  today's route.

## Results

**Gradients of a dosed run under a ramped condition, against finite differences**
(two doses, `rtol` 1e-8, central differences; the condition's value is the ramp's two
end points).

| Model, ramp | Rate constants (largest) | Dose size | Condition's value |
|---|---|---|---|
| `asm1`, T 15-25 °C | 1e-8 to 3e-6 | 6e-12 | 1e-6, 5e-6 |
| `adm1`, T 32-37 °C | 3e-8 to 1.4e-5 | 6e-6 | 4e-7, 1e-6 |
| `precipitation_struvite_calcite`, pH 7.0-8.6 | 4e-8, 1.4e-5 | 8e-8 | 1e-6, 2e-6 |

- These used a chain of `esdirk_adjoint_solve`. The segmented adjoint that replaced it
  is checked against closed forms (1e-7) and, on the dosed plant below, against finite
  differences (2e-5 and 1e-8).
- A dose time: a traced time raises. A derivative through a state event raises.

**Cost of one gradient** (`asm1`, buffer of 100 000 steps):

| Doses | Chain: compile, memory | Segmented: compile, memory, run |
|---|---|---|
| 1 | 25 s, 217 MB | 17 s, 160 MB, 0.12 s |
| 4 | 45 s, 387 MB | 17 s, 160 MB, 0.22 s |
| 20 | not run | 16 s, 160 MB, 0.36 s |

**Known constants recovered from synthetic data**

| Case | Result |
|---|---|
| Temperature ramp with two doses, first-order decay, no noise | rate to 1e-6 |
| Three batches in one fit: ramped, dosed, neither | rate to 1e-6 |
| Dosed stirred tank, `Plant.calibrate`, no noise | rate to 1e-6 |
| Peng et al. (2014) style test on `asm3_2step_n2o_nhx`: NH4HCO3 every 20 min, DO held, NH4 and N2O with noise | AMO rate 6.49 ± 0.05 (true 6.5); ND factor 0.177 ± 0.007 (true 0.175) |
| The same data fitted without the doses | AMO rate 2.56; ND factor on its bound of 1 |
| Profile over two batches, a free pool in each | the exact joint profile to 1e-4 |

The Peng case uses the paper's conditions with made-up data; it is not a fit to Peng's
measurements.

**The struvite titration of #1661, redone** (Kazadi Mbamba et al. 2015b, Exp. 1, Mg;
Fig. 1A and 1C digitized afresh at 400 dpi, 66 pH and 24 Mg points; 25 °C; 100 mg/L of
seed at 2.17 h, where the model reaches saturation). By hand: two track solves split at
the seed, interpolated to the samples, and a scalar search over k.

| Model | By hand: k (/d), RSS | `calibrate`: k, RSS | Shipped k (100 /d): RSS |
|---|---|---|---|
| Without ion pairs, as #1661 ran it | 12.190, 2087.0 | 12.191 ± 1.4, 2087.2 | 11473 |
| As shipped now, with ion pairs | 51.736, 2030.6 | 51.735, 2030.7 | 3342 |

- The two ways agree to 1e-4 or better.
- The first row reproduces #1661 (k about 10-12 /d, RSS about 1900).
- With the ion pairs added since, the best k rises from 12 to 52 /d, next to the lower
  end of the paper's own 3.2 ± 1.0 /h (53-101 /d). #1661 had read the low k as
  a rate compensating for missing pairs. No verdict or page was changed.

## Limits of the prototype

- **Not built:** studies, the runs in a saved fit, doses in `Experiment` /
  `fisher_information`, in `plant_fisher_information` and in `solve_sensitivity`,
  profiling an initial pool over several batches, `sensitivity()` under varying
  conditions. Each refuses or lacks the argument; none takes the first value of a record.
- `predictive_band` refuses a plain state from a fit whose batches were `Run`s.
- **Slow:** a Gauss-Newton fit of a stiff model through the stable adjoint compiles for
  a minute or more. A forward-mode Gauss-Newton fit of the titration had not finished
  compiling after several minutes and was stopped; that route is tested on a small model.
- `BatchReactor` answers the axial reactors' `with_inlet_clock`, whose name no longer
  fits; rename it when this is built.

## Decisions for the owner

1. **Where varying conditions live.** `BatchReactor` (recommended) or
   `ParticleTrackReactor`.
2. **How a fit receives a run.** A `Run` as the start (recommended), on the reactor, or
   a `Dataset`.
3. **Names:** `VaryingConditions`, `Dose`, `Run`.
4. **Keep the parameter limits** (recommended): option 2A needs no exception.
5. **Known times only in a fit** (recommended), state events refused.
6. **A record shorter than the run** holds its end values with a warning, as an influent
   record does (prototyped). The alternative is to refuse it.
7. **A traced `Plant.solve` with the caller's own time events** (under `jax.grad` or
   `jax.jit`) moves to the segmented adjoint by default. Its states and gradient change
   within solver tolerance; an untraced solve does not change.
8. **How a saved fit records its runs.** `runs.yaml` (recommended), with the format raised
   to 3 for those fits only.
9. **What ships first.** Recommended order: reactor and plant fits, then saved fits and
   studies, then the information matrices.
