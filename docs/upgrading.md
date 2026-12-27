# Upgrading

What to change in your code and files when you move to a newer aquakin, and
which results move. Start at the version you have and read down to the end: the
changes add up. The [changelog](https://github.com/DeGrootResearchGroup/aquakin/blob/main/CHANGELOG.md)
has the full list, with the reasons.

Check the version you have with `aquakin.__version__`.

## From 0.2.0

**Change in your code**

| If you use… | Do this |
|---|---|
| `SBRUnit(...)` | Add `feed="batch"`, `"continuous"` or `"storage"`. There is no default. |
| `Plant("name")` | Give it its clock: `Plant("name", time_unit="d")`. |
| `load_model("wats_sewer_extended")` or a `wats_sewer_khalil_*` model | Load your own copy of its YAML with `load_model_from_file`. |
| `predictive_band(eig_keep=...)` | Delete the argument. |
| `ozone_bromate` with a temperature `T` | Leave `T` out: the model has no such condition, because no rate depends on it. |

**Results that move**

- BSM1 and A²O use a ten-layer Takács secondary clarifier. A saved `y0` does not
  fit it. `use_takacs=False` gives the ideal clarifier.
- Dynamic BSM2 results change, through the primary clarifier's filtered flow.
- The ASM2d and ASM3 families have realistic default concentrations in place of
  1.0 for every species. Pass your own to start from other values.

## From 0.3.0

- `sample_posterior` samples a prior that is flat in the logarithm of a rate.
  `prior_space="physical"` makes it flat in the rate itself.
- A²O wastes 250 m³/d of sludge, not 120. Pass `wastage_flow=120.0` for the
  earlier design.
- A model file that repeats a key is refused. Remove the repeat.

## From 0.4.0

aquakin needs Python 3.12 and JAX 0.12.1 or later.

**Change in your code**

| Before | After |
|---|---|
| `BatchReactor(..., rtol=, atol=, integrator=, diff=)`, and every other reactor | `settings=aquakin.SolverSettings(rtol=, atol=, integrator=, diff=)` |
| `priors={"k": (1.0, 0.2)}` | `priors=aquakin.PriorConfig(extra={"k": (1.0, 0.2)})` |
| `use_priors=False` in a fit | `priors=None` |
| `profile_likelihood(..., warm_start=, polish=, anchor=)` | `sweep=aquakin.SweepConfig(warm_start=, polish=, anchor=)` |
| `reactor.solve_sensitivity(..., sens_rtol=, sens_atol=)` | `options=aquakin.SensitivityConfig(rtol=, atol=)` |
| `plant.solve_sensitivity(..., rtol=, corrector=)` | `settings=aquakin.plant.PlantSensitivitySettings(rtol=, corrector=)` |
| `DispersedFlowReactor(..., length=, n_cells=)` | `aquakin.AxialGeometry(length, n_cells=)` as the third argument |
| `LaplaceConfig(eig_keep=...)` | `aquakin.identifiability(fim, eig_keep=...)` |
| `"O3_OBr_oxidation.pKa"` of `ozone_bromate` | `"pKa_HOBr"` |

`Plant.solve` still takes `rtol=`, `atol=`, `integrator=` and `diff=` directly.
A reactor takes them together:

```python
import aquakin

model = aquakin.load_model("ozone_bromate")
reactor = aquakin.BatchReactor(
    model,
    model.default_conditions(),
    settings=aquakin.SolverSettings(
        rtol=1e-8, integrator=aquakin.IntegratorConfig(order=5)
    ),
)
```

Look parameters up by name, not by position: the parameter vectors of plants,
`ozone_bromate` and the `asm3_2step` models changed length or order.

**Results that move**: `asm2d`, `asm2d_chemp`, `wats_sewer` and plants built on
them wherever a species nearly runs out, and `dgsm` and `sobol_indices` for a
given `seed`.

## From 0.5.0

- `load_bsm1_influent` returns the benchmark's own series, so every dynamic BSM1
  result moves.
- With `rtol` set and `atol` not, the absolute tolerance follows `rtol`.
- `asm3_2step_n2o`: `q_AOB_N2O_NN` and `q_AOB_N2O_ND` are replaced by the
  reduction factors `eta_AOB_NN` and `eta_AOB_ND`.
- `esdirk_adjoint_solve` and `esdirk_adjoint_trajectory` take no `newton_iters`.

## From 0.6.0

### BSM1 gives different numbers

`build_bsm1()` runs the benchmark's ASM1 parameters, in place of `asm1`'s 20 °C
textbook defaults. The effluent ammonia at the constant-influent steady state is
1.73 g N/m³, the benchmark's published value, where earlier versions gave 0.46.
The benchmark's nitrifiers grow more slowly (`muA` is 0.5 per day, not 0.8), so
less ammonia is oxidized. Every other BSM1 result moves with it.

- For the earlier numbers, pass `params=model.default_parameters()` to the solve
  and to the evaluation.
- A BSM1 flowsheet saved earlier keeps the earlier parameters, even when you run
  it again. For the benchmark's, start a new project from the `bsm1` template, or
  copy the `parameters:` of its `asm1` entry into your file.

### Other models give different numbers

At their defaults: `adm1` (and BSM2's digester, by about 1%), `asm2d_chemp`,
`asm2d_tud`, the `asm3_2step` family, `asm3_biop`, `asmn_n2o`, `ozone_bromate`,
`uv_h2o2`, `wats_sewer` and the `precipitation_*` models. `asm2d`, `asm3` and the
models built on them also respond to temperature, so they move away from 20 °C.
The changelog says what was corrected in each, and against which source.

`plant.evaluate(...)` with a `grid_factor` counts the N₂O that the tanks strip, so
the footprint, and a cost with a `ghg_price`, rise on a plant whose `Aeration` strips
`SN2O`. On any other plant they are as before, but `ev.carbon.direct_n2o` is `None`
where it was 0, and a study's figures no longer list `carbon.direct_n2o` and
`carbon.direct_n2o_co2e` ([what counts](plant_evaluation.md#cost-and-carbon)).

### Change in your code

| If you use… | Do this |
|---|---|
| `calibrate`, `profile_likelihood` or `Plant.calibrate`, relying on the model's own priors | Pass `priors=aquakin.PriorConfig()`. The default is no prior. |
| `aquakin.fit` | Call `aquakin.calibrate`. |
| `check_conservation(tol=...)` | Pass `atol=...`. |
| `uv_h2o2` with conditions you build yourself | Add `pH`. |
| A state vector of `uv_h2o2` or `ozone_bromate` built by position | Build it by name with `model.concentrations({...})`: both have more species. |
| `pKa_HNO2` of the `asm3_2step_n2o` models | Delete it: it follows from the temperature. |
| `KHCO_A` of `asm2d_tud` | Delete it: nitrifiers have no alkalinity switch. |
| An extra condition the model does not declare | Leave it out: a reactor refuses it. |
| `except RuntimeError` round an axial reactor's `steady_state` | Check `result.converged`. |
| `reactor.length = ...` or `.velocity = ...` on a `DispersedFlowReactor`, or `.n_layers`, `.thickness`, `.boundary_layer` or a mask on a `BiofilmReactor` | Build a new reactor: assigning them is refused. |
| Plant units you wrote | Declare `state_layout()` and `compartment_volumes()`, by inheriting `DeclaredStateUnit` or `StatelessUnit` from `aquakin.plant.units`. |

### Change in your files

- **Model files**: give a temperature condition its unit, `units: K` or
  `units: degC`. Rename a species called `Q` or `T`.
- **Flowsheets that link ASM1 and ADM1**, BSM2 among them, open as they are unless
  you changed `fnaa`, `fnxc`, `fnbac`, `fxni` or `fsni_adm`, or your ASM1 has
  another biomass nitrogen content than BSM2's. The error then names the model
  parameter to set. Delete the setting afterwards.
- **Flowsheets saved with this version** may not open in an earlier one. Keep a
  copy of a file that someone still opens with 0.6.0.
- **Influent tables**: a header with an unknown or repeated column is refused.
  Rename or remove the column, or say what it is with `column_map=`.
- **SBR states saved part-way through a cycle** with `InterfaceSettling` lack
  `supernatant.ratio`. It is taken as 1 − `clarity`, with a warning: exact after a
  settle, close part-way through a decant. Add it to the file to set it yourself.
- **Studies**: those on a shipped model read as out of date, because the model
  files changed. Run them again. Their saved results can still be read.
