# Studies of a batch reactor

A [study](plant_files.md#studies) usually runs a project's flowsheet. A
`calibrate`, `profile`, `fisher` or `design` study can run a batch reactor
instead, on the experiments of a laboratory test: this page gives the settings
that change. Everything else (running, checking, freezing, the results) is as
for a study of a flowsheet.

## A study of a batch reactor

A `calibrate`, `profile` or `fisher` study can study a batch reactor instead of
the flowsheet: a `reactor:` block gives its model and conditions, and
`experiments` the batches it is run on. The other settings are those of a
flowsheet study of the same kind:

```yaml
# studies/ozone_fit/study.yaml
study:
  kind: calibrate
  reactor:
    model: ../../models/ozone_demand.yaml   # a model file, or a shipped model's name
    conditions: {T: 293.15, pH: 7.5}
    integrator: {rtol: 1.0e-6}              # optional
  experiments:
    - {data: run1.csv, initial: {O3: 1.0, D: 12.0, M: 800.0}}
    - {data: run2.csv, initial: {O3: 2.0, D: 12.0, M: 800.0}}
  observed: [O3]
  free: [fast.k1, slow.k2]
  estimate_sigma: true
  use_priors: false                        # true adds the priors the model declares
```

To load the model with a published parameter set, name it beside the model
(`reactor: {model: asm3, parameter_set: koch_2000, ...}`); the study's
`parameters:` go on top of it.

A model file's path is read from the study folder, like `flowsheet:`;
`create_study` also takes one from the project folder (`models/ozone_demand.yaml`)
and stores it that way. Each experiment starts from its `initial`
concentrations (the model's defaults for the species it does not name). Its
data table holds a `t` column and one column per observed species, in the
model's units unless a header states another (`A [mmol/L]`, `t [min]`), which
is converted as for a flowsheet study. `sigma` is in the unit of the columns
(mmol/L there), one value or one per observed species; `initial` is always in
the model's units. The experiments are fitted together, sharing the
parameters, and are named by their tables (`run1`, `run2`). The
integrator settings are `rtol`, `atol`, `order`, `dtmax` and `max_steps` (see
[Choosing the integrator](reactors.md#choosing-the-integrator)), and
`time_unit` gives the unit of the data's times when it is not the model's.

The results are those of a flowsheet study: the fit is saved as
[`CalibrationResult.save`](fit_uncertainty.md#saving-a-fit) saves one, so
`aquakin.load_calibration("studies/ozone_fit/results")` reads it back, and
`fitted.csv` holds the fitted reactor's observed species at the data's times,
in columns such as `run1.O3`. A `profile` study takes one experiment. A
`fisher` study's experiments give only their initial concentrations and, when
they differ from the study's `t_obs`, their own sampling times (`t_obs`);
`sigma` is the measurement error, in the model's units since there is no data.

The study is stale once the model (with any model it `extends`), a data table
or its settings change, and `check` names which. Freezing copies the model,
flattened, and the data tables into the study's snapshot. A shipped model is
copied too.

## Designing a batch experiment

A `design` study optimizes a batch reactor's experiments for the information
they give about the `free` parameters
([Designing experiments](experiment_design.md)): it moves their sampling times
within `time_bounds`, at least `min_spacing` apart, and, for each species in
`initial_bounds`, their initial concentrations within its range. Experiments
already run go in `base_experiments`: they count, but do not move.

```yaml
# studies/next_run/study.yaml
study:
  kind: design
  reactor: {model: ../../models/ozone_demand.yaml, conditions: {T: 293.15, pH: 7.5}}
  base_experiments:
    - {initial: {O3: 1.0, D: 12.0, M: 800.0}, t_obs: [5, 10, 20, 40]}
  experiments:
    - {initial: {O3: 2.0, D: 12.0, M: 800.0}, t_obs: [5, 10, 20, 40]}
  observed: [O3]
  free: [fast.k1, slow.k2]
  sigma: 0.02
  time_unit: min
  criterion: D               # or A, E, modified_E; subset: [...] scores only some
  time_bounds: [1, 60]
  min_spacing: 2
  initial_bounds: {O3: [0.5, 3.0]}
```

The experiments start the search and keep their number of samples. The study
writes `design.yaml`: the optimized experiments as an `experiments:` list, in
the study's time unit, ready to paste into a `fisher` study (in a `calibrate`
study, once a run is made, its `data:` table takes the place of `t_obs`); the
criterion at the start and at the optimum; and each parameter's standard
deviation at both.

The `simulate` and `rank` kinds do not take a reactor yet. The editor lists a
reactor study and runs it, but its dialog edits only flowsheet studies; change a
reactor study in its `study.yaml`.
