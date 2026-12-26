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
2. **A fit takes one new argument, `protocol=`**: what was done to each batch while it
   ran, its conditions and its doses. The same argument on `calibrate`,
   `profile_likelihood`, `Plant.calibrate` and `plant_profile_likelihood`.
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

### A. One `protocol=` (recommended)

```python
seeded = aquakin.RunProtocol(
    conditions=aquakin.VaryingConditions(pH=(t_h, pH_measured), T=298.15),
    events=[aquakin.Dose({"X_struvite": 0.41}, at=2.17)],
)
aquakin.calibrate(reactor, C0, mg, t_obs, free, time_unit="h", protocol=seeded)

# two batches, each run its own way
aquakin.profile_likelihood(reactor, [C0a, C0b], [ya, yb], [ta, tb], free,
                           grid=grid, profile_param=free[0], protocol=[seeded, None])

# a plant: the same words, with the unit named
held = aquakin.RunProtocol(events=[
    aquakin.Dose({"tank.SNH4": 3.0, "tank.SALK": 0.21}, at=[20, 40, 60, 80])])
plant.calibrate(y, t_obs, free, target="tank", time_unit="min", protocol=held)
```

### B. Two arguments, `conditions=` and `events=`, as `solve` has

```python
aquakin.calibrate(reactor, [C0a, C0b], [ya, yb], [ta, tb], free,
                  conditions=[run_a, None], events=[[Dose(...)], []])
```

The names are already known from `solve`. But `events` is itself a list, so two doses
for one batch and one dose for each of two batches look alike, and a plant would take
one of the two arguments and not the other.

### C. A list of reactors, each carrying its conditions and doses

No new argument on `calibrate`, but a reactor stops being the vessel and becomes one
run of it, and a plant has no equivalent.

## Question 3: which interventions can a fit take?

| Intervention | In a fit | Why |
|---|---|---|
| `Dose` or `Event(at_times=)`, any reset | taken | the times are fixed, so the gradient is exact |
| `Event(cond_fn=)`, a dose at a threshold | refused | when and how often it fires depends on the parameters |
| `terminal=True` | refused | later samples have no prediction; end `t_obs` there |
| a dose with no time inside the run | refused | almost always a wrong time unit |
| a dose's time as a fitted quantity | refused | no derivative is available; it raises, it is never zero |

A threshold-dosed run can still be fitted: run `plant.solve` with the state event, read
the times from `events_log`, or use the logged ones. Peng et al. (2014) dosed by hand
every 15-30 min (p. 15), so their tests are time events.

A dose raises a concentration at once and leaves the volume unchanged. A long or large
addition is a feed: a dosing unit or an influent expression, which a plant fit already
takes.

## Studies and saved fits (designed, not built)

```yaml
experiments:
  - data: data/magnesium.csv
    initial: {S_Mg: 4.94, S_NH: 30.2, S_PO4: 15.5}
    conditions: {T: 298.15, pH: {record: data/ph.csv}}   # or pH: "6.5 + 0.1*t"
    doses: [{add: {X_struvite: 0.41}, at: 2.17}]
```

- A plant study takes the same `doses:` with `unit.species` names.
- A saved fit records its protocol in `fit.yaml`, so that a reader knows what was
  fitted. An `Event` with a Python `apply` cannot be written; the file says so by name.
- Record tables join the study's fingerprint, as data tables do.
- `profile` over several experiments drops the study's one-experiment check.

## How the gradient works

The stable adjoint differentiates one smooth solve. A dosed run is a chain of them, so
`integrate/segmented_adjoint.py` walks the segments backwards with the transposed
derivative of each reset between.

- One segment is compiled, whatever the number of doses.
- The forward pass keeps only each segment's start. The backward pass solves each
  segment again, so one step buffer is alive at a time. The price is one more forward
  solve per gradient.
- `Plant.solve` under `jax.grad` with the default `diff` takes it too, so a plant with
  an SBR changes route. An `asm1` SBR's gradient was already right there; both routes
  agree with a finite difference (3e-5 new, 6e-5 old).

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

| Model | By hand: k (/d), RSS | `calibrate(protocol=)`: k, RSS | Shipped k (100 /d): RSS |
|---|---|---|---|
| Without ion pairs, as #1661 ran it | 12.190, 2087.0 | 12.191 ± 1.4, 2087.2 | 11473 |
| As shipped now, with ion pairs | 51.736, 2030.6 | 51.735, 2030.7 | 3342 |

- The two ways agree to 1e-4 or better.
- The first row reproduces #1661 (k about 10-12 /d, RSS about 1900).
- With the ion pairs added since, the best k rises from 12 to 52 /d, next to the lower
  end of the paper's own 3.2 ± 1.0 /h (53-101 /d). #1661 had read the low k as
  a rate compensating for missing pairs. No verdict or page was changed.

## Limits of the prototype

- **Not built:** studies, a protocol in a saved fit, doses in `Experiment` /
  `fisher_information`, in `plant_fisher_information` and in `solve_sensitivity`,
  profiling an initial pool over several batches, `sensitivity()` under varying
  conditions. Each refuses or lacks the argument; none takes the first value of a record.
- `predictive_band` refuses a fit that had a protocol.
- **Slow:** a Gauss-Newton fit of a stiff model through the stable adjoint compiles for
  a minute or more. A forward-mode Gauss-Newton fit of the titration had not finished
  compiling after several minutes and was stopped; that route is tested on a small model.
- `BatchReactor` answers the axial reactors' `with_inlet_clock`, whose name no longer
  fits; rename it when this is built.

## Decisions for the owner

1. **Where varying conditions live.** `BatchReactor` (recommended) or
   `ParticleTrackReactor`.
2. **How a fit receives a run.** One `protocol=` (recommended), or `conditions=` and
   `events=`.
3. **Names:** `VaryingConditions`, `Dose`, `RunProtocol`, `protocol=`.
4. **A recorded limit goes up.** `calibrate` goes from 20 to 21 parameters and
   `calibrate_plant` from 24 to 25; `tests/unit/test_function_size.py` refuses that
   until you approve it. Recommended: approve, since the argument is already a grouping.
5. **Known times only in a fit** (recommended), state events refused.
6. **A record shorter than the run** holds its end values with a warning, as an influent
   record does (prototyped). The alternative is to refuse it.
7. **`Plant.solve` under `jax.grad` with time events** moves to the segmented adjoint by
   default. The gradient changes within solver tolerance; forward solves do not change.
8. **What ships first.** Recommended order: reactor and plant fits, then saved fits and
   studies, then the information matrices.
