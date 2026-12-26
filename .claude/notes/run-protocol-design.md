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
