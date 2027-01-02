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
| `use_priors=True` | `priors=aquakin.PriorConfig()` |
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

### Results that change without a message

These run as before and give another number. Look here first, even if nothing
stopped working. BSM1, the other models and fits have their own sections below.

| If you have… | What is different |
|---|---|
| An `MBRUnit` or `SBRUnit` without `particulate_species`, in code or in a saved flowsheet | It holds back every particulate of its model. Before, it held back nothing: mixed liquor left with the permeate or the decant, and the nitrifiers washed out. One MBR's permeate went from 189 to 3.7 g TSS/m³, one SBR's decant from 198 to 0.14. |
| A flowsheet saved for a plant whose clock is not days | It still holds old defaults that are per day but are read on your clock, so it still gives the wrong result. In an hourly file, an SBR's `v_settle: 100.0` settles 24 times too fast: one effluent had 194 g/m³ of heterotrophs, not 346. Delete the settings below unless you chose their values, and the right defaults are filled in.<br>• An SBR's settling: `v_settle`, `remix_rate`<br>• A tank with a `do_setpoint`: `Kp`, `Ti`, `Tt`, `kla_offset`, `kla_max`<br>• A dose with a setpoint: `Kp`, `Ti`, `Tt`, `flow_max`<br>• A `headspace_digester`: `kla`, `k_p` |
| A plant whose clock is not days | SRT, HRT, F:M, sludge production, EQI and every load are per day. On an hourly plant they were 24 times too large or too small. Delete any factor of 24 of your own, and write a load limit per day. Run saved evaluations of such a plant again: they still show the old verdict. |
| A plant with several digesters | The methane and the heating that `plant.evaluate` reports are the sum of all of them. They were the first one's. Name one for `plant.digester_gas(sol, digester=...)`. |
| A model of your own in other units than g/m³ | EQI, TKN, the effluent averages, sludge age, F:M and the COD balance are right. They could be up to 1000 times off. |
| A model of your own whose rates are in `1/day` or another time written out, in a plant on another clock | The rates run at the right speed. 0.6.0 did not read the unit, so `1/day` ran 24 times too fast on an hourly plant. |
| A script that changes a unit's setting between solves, such as `plant.units["tank"].volume = 400` | The next solve uses the new value, or stops and says where to change it. Before, a plant that had been solved usually ignored it. |
| A fit, profile or reverse-mode sensitivity of a plant with 50 or more states, whose feed, pump or aeration was constant at first and changed days after the start | It is right. It could be wrong, sometimes with `converged=True`, so run such fits again. To check one in 0.6.0, pass an `IntegratorConfig` with `colored_jacobian=False` as its `integrator`. |
| The TSS of a plant on ASM2d or ASM3 | It counts every solid, where it was about 3.6 times too low: 4300 g/m³ and not 1185 at `asm2d`'s default concentrations. Sludge production, sludge age and EQI move with it. |
| An influent CSV file whose header names its columns in another order than BSM1's | It is read by the names. 0.6.0 took the columns in BSM1's order, so a flow could be read as a concentration. |
| `plant.solve(..., params=...)`, then `plant.stream` or `plant.evaluate` without `params` | They use the parameters of the solve. Before, they used the plant's defaults: a wastage flow solved at 30 was reported as 10. |
| `plant.run_to_steady_state()` | It runs until every state is steady. It used to stop early, while slow states still moved: BSM1 stopped at day 37 and now stops at day 105. `criterion="norm"` gives the earlier test. |
| The steady state of a plant on hours, minutes or seconds, or of a `BiofilmReactor` whose model is | It is held to the same test as on days, 1e-6 per day, or `converged` is `False`. The default tolerance was 1e-6 per time unit, so on seconds a slow organism could be far from settled in a state reported as converged. A `tol` or `rtol` you pass is still per time unit. |
| A short pulse in a feed after a quiet time | The solve no longer steps over it. A 10-minute pulse at day 20 left no trace in the tank before. |
| A limit on a maximum, a percentile or the time above a value, for a stream that stops and starts | Only the times it flows count. An SBR's outlet read 2211 g TSS/m³ between decants, so a limit of 30 failed; it discharges 0.1. A bypass over its limit on 2 days in 10 passed, and now fails. A stream that never flowed is neither met nor exceeded: `passed` is `None`. |
| The sludge age of a BSM2 with its influent bypass open | The bypassed solids no longer count as sludge lost: 26 days in one case, where 0.6.0 gave 12. |
| A plant that links ASM1 and ADM1 | The interface reads the nitrogen contents of your models. 0.6.0 took 0.08 g N/g COD for biomass, as BSM2 has, whatever your model said. In a small plant with the digestate entering a tank, its ammonia goes from 657 to 665 g N/m³ with `asm1`'s 0.086, and from 656 to 629 with 0.06. BSM2 with `bsm2_parameters` does not change; without them its digester holds about 4% more ammonia. |
| Digested sludge that passes a mixer, a splitter or a storage tank before `ADM1toASM1` | It keeps the digester's pH. 0.6.0 took a pH of 7 there: the alkalinity of one reject water was 94 mol/m³, where 137 is right. |
| A carbon footprint from `plant.evaluate`, on a model with dissolved N₂O | It counts the N₂O that aeration strips, where the tank's `stripped=` names it. 0.6.0 reported none: one tank goes from 53 to 1814 kg CO₂e/d. |
| An operating cost from `plant.evaluate` | It counts the carbon you dose and credits the digester's methane. One dosed plant went from 14.4 to 414.4 a day. |
| An SBR's aeration or mixing energy | It is counted. `plant.evaluate` left it out. |
| A batch that starts far below its model's default concentrations | It is solved to the accuracy you ask for. At 1e-5 of the defaults, one was 6.4% off. |
| Digester gas read from the effluent stream | It is 0: the liquid carries no headspace gas. Read it from the digester: `sol.C_named("digester", "S_gas_ch4")`, and in a fit observe `("digester", ["S_gas_ch4"])`. A fit to `"digester.effluent"` does not give 0.6.0's answer back: it stays at its start, warns, and reports `converged=False`. |
| A dose that follows a signal or a setpoint, in a plant with a high recirculation | The whole dose arrives. In a model of an oxidation ditch, 100 m³/d of it added only 87.5. |
| A plant started without one of its organisms, and not fed it | The organism stays at zero. In a long solve it could grow from rounding errors, soonest with `forward_fast=True`: one tank without nitrifiers reached an ammonia of 0.65 g N/m³, where 20.9 is right. |
| `evaluate_bsm2` with an `effluent_port`, on a plant with an influent bypass | The BOD is that of the stream you name. Before, it was the combined effluent's, bypassed sewage included, and it counted in the EQI: 86 g/m³ for a settler overflow of 4. |
| An influent made from laboratory measurements | It carries the TKN you measured. It carried more: 44.3 for a measured 40 in one case. |
| The mean of a flow `Q` from `plant.evaluate`, or a limit on it | It is the average over time. It was weighted by the flow itself: 337.5 for a flow that swings between 150 and 450 with a true average of 300. |
| An SBR that settles, then decants or wastes | Each draw takes what the settling left, so the solids in the decant and the waste, and the sludge age, change. |
| `adm1.composition()` or `composition_table` of `adm1` | Contents are in grams: nitrogen is 14 times what it was, and carbon, which was missing, is there. Delete any factor of 14 of your own. |
| `asm3_2step_anammox` in a tank with continuous low aeration, or one that returns no sludge | Anammox grows more slowly, and oxygen inhibits it more strongly, both at measured rates, so it can wash out or stop. Return the sludge through a clarifier, and switch the air on and off (`examples/pna_intermittent_aeration.py`). |

### BSM1 gives different numbers

`build_bsm1()` runs the benchmark's ASM1 parameters, in place of `asm1`'s 20 °C
textbook defaults. The effluent ammonia at the constant-influent steady state is
1.73 g N/m³, the benchmark's published value, where earlier versions gave 0.46.
The benchmark's nitrifiers grow more slowly (`muA` is 0.5 per day, not 0.8), so
less ammonia is oxidized. Every other BSM1 result moves with it.

If your influent or tanks have a temperature other than 20 °C, load the model with
`aquakin.load_model("asm1", parameter_set="bsm")`. The benchmark's constants hold at
15 °C, and plain `asm1` slows them a second time: at 15 °C it leaves 19.3 g N/m³ of
ammonia, where 0.6.0 gave 1.90 and the set gives 1.73. It warns when you solve, and
the editor shows that warning with the study's results. The versions after 0.7.0 also
say so before a run, in the editor's **Checks** tab and in `plant.check()`. Change a
flowsheet saved from such a plant in the two places named below.

For the earlier numbers, pass `model.default_parameters()` to the solve and to the
evaluation. `run_to_steady_state` also needs its earlier stopping test:

```python
from aquakin.plant.bsm import build_bsm1

model = aquakin.load_model("asm1")
plant = build_bsm1(model)
plant.add_influent("feed", model.influent(
    {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
     "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}, Q=18446.0))

ss = plant.run_to_steady_state(model.default_parameters(), criterion="norm")
effluent = plant.stream(ss.solution, "effluent").final_named(["SNH", "SNO"])
# {'SNH': 0.468, 'SNO': 11.625}, as 0.6.0 gives
```

<!-- invisible-code-block: python
assert round(effluent["SNH"], 3) == 0.468 and round(effluent["SNO"], 3) == 11.625
-->

That test stopped early: run to the end, the same plant has 0.461 g N/m³ of
ammonia, which is what the default test now gives.

A BSM1 flowsheet saved earlier keeps the earlier parameters, even when you run
it again. For the benchmark's, start a new project from the `bsm1` template, or
change your file in two places: put `parameter_set: bsm` in its `asm1` entry, in
place of any `parameters:` there, and set `T` to 288.15 in the `conditions` of
every tank. The set's constants hold at 15 °C, so tanks left at 293.15 K run them
too fast (0.41 g N/m³ of ammonia, not 1.73).

### Sludge production and the OCI count stored solids

`plant.evaluate`, `evaluate_bsm1` and `evaluate_bsm2` add the change in the solids
the plant holds to the solids wasted, as the benchmark does. A steady state gives
the same figures. A run in which the plant gains solids gives higher ones, and one in
which it loses them lower ones. With the benchmark's parameters and protocol, BSM1's
OCI falls by 5% in the rain week (closed loop: 16878 in 0.6.0, 15984 now), rises by 1%
in the storm week (17037 to 17253) and hardly moves in the dry one. All three are now
within 0.01% of the published values.

Over a few days the stored solids can decide which way the OCI goes. This is BSM2's
over seven dry days:

| Parameters | Start | 0.6.0 | 0.7.0 |
|---|---|---|---|
| `bsm2_parameters(asm1, adm1)` | `bsm2_warm_start` | 9007 | 10033 |
| | its own steady state | 9090 | 9653 |
| None given: `asm1`'s general ones, until [the version after 0.7.0](#from-0-7-0) | `bsm2_warm_start` | 9127 | 7522 |
| | its own steady state | 9257 | 9724 |

The index now counts the sludge a plant builds up or loses, so a short run from an
unsettled start can score far off. Seven days of the constant influent from the default
start of `build_bsm2()` go from 8467 to 12834, with `bsm2_parameters`.

Start from the plant's own steady state, and score whole repeats of the influent's
pattern, which is 14 days in that file. Over 14 days the stored solids change this OCI
by 2%, and by less than 0.1% once the plant has run the pattern twice. The operating cost
still prices the solids wasted, which are what a hauler charges for.

### Other models give different numbers

At their defaults: `adm1` (and BSM2's digester, by about 1%), `asm2d_chemp`,
`asm2d_tud`, the `asm3_2step` family, `asm3_biop`, `asmn_n2o`, `ozone_bromate`,
`uv_h2o2`, `wats_sewer` and the `precipitation_*` models. `asm2d`, `asm3` and the
models built on them also respond to temperature, so they move away from 20 °C.
The changelog says what was corrected in each, and against which source.

If you published equations of `asm2d_tud` from `to_latex()`, check its three hydrolysis
rates: they were printed without the parentheses in `[XS]/([XH] + [XPAO])`.

BSM2's EQI and methane hardly move: over seven dry days from `bsm2_warm_start`, EQI
goes from 5241.9 to 5242.0, and methane from 1090.1 to 1090.4 kg/d. The methane in
the digester's headspace is now 1.6531 kg COD/m³, where the benchmark publishes
1.6535 and 0.6.0 gave 1.6635.

Those figures are with `params=bsm2_parameters(asm1, adm1)`. In 0.7.0, as in 0.6.0, a
BSM2 solved or scored without it runs on `asm1`'s general parameters and is not the
benchmark. The versions after it run the benchmark's by default
([From 0.7.0](#from-0-7-0)).

An `IFASUnit` or `MBBRUnit` built without `biofilm_initial` starts its film at a
biofilm's density, about eleven times what an `asm1` film held before. One tank
with a 0.5 mm film of 8 layers goes from an effluent ammonia of 12.9 to 7.9 g N/m³.
With 4 layers the same film no longer reaches a steady state (`converged` is
`False`): use more layers, or give the film's own solids as `biofilm_initial`. For
the earlier numbers, pass `biofilm_initial=model.default_concentrations()`.

`sludge_metrics(substrate="BOD")` gives an F:M 2.6 times what it was for the
same state of the plant, because it now uses raw sewage's BOD factor and not the
effluent's. For `build_bsm1()` it is 2.2 times, as the parameters changed too.

`plant.evaluate(...)` with a `grid_factor` counts the N₂O that the tanks strip, so
the footprint, and a cost with a `ghg_price`, rise on a plant whose `Aeration` strips
`SN2O`. On any other plant they are as before, but `ev.carbon.direct_n2o` is `None`
where it was 0, and a study's figures no longer list `carbon.direct_n2o` and
`carbon.direct_n2o_co2e` ([what counts](plant_evaluation.md#cost-and-carbon)).

In `uv_h2o2`, `products` no longer includes what OH makes of H₂O₂, which is now the
species `HO2`. At the defaults it falls from 2.4e-6 to 9.9e-8 mol/L after 300 s,
while H₂O₂ and the target move by 1 to 2.4%. If you read the target removed from
`products`, read it from `target` instead.

### Fits give different numbers

- **No priors by default.** A noise-free BSM1 fit of `bH`, truly 0.3 per day, went
  to 0.61 because the model's prior is centred on the textbook value. The same holds
  for a `calibrate` or `profile` study whose `study.yaml` does not say
  `use_priors`: write `use_priors: true` to fit with them. A study already run
  keeps the priors it was run with.
- **Plant fits start at `t = 0`**, not at the first sample, in Python and in studies,
  as do Fisher information, profiles and sensor ranking. Run a fit or a study again
  if its data do not start at 0 and it gives no `t_span`: 0.6.0 restarted the plant
  at the first sample. Noise-free fits were 2.5% to 30% off in two tests, one study
  of a single tank fitted 1.5 where 6.0 is right, and one growth rate came back as 12,
  its upper bound, where 3 is right, as converged. For data late on the plant's
  clock, pass `t_span=(t_start, t_obs[-1])` with a `y0` for `t_start`.
- **Standard deviations with `sigma="estimate"` are larger**: by 22% with 6 data
  points and 2 parameters, by 3% with 40 and 2. The fitted values do not change.
  A saved fit keeps the numbers it holds, so fit again for the corrected ones.
- **The standard deviation of a very small rate fitted with `transform: none`** was up
  to hundreds of times too small: 1.06e-8 where 2.56e-6 is right. Fit again.
- **Profile intervals with `sigma="estimate"` are wider** for few data. The default
  `delta` is 3.2 with 6 points and 2 fitted quantities, where it was 1.92. With a
  given `sigma` it is still 1.92.
- **A `sigma` with one value per time weights each point by its own value.** Before,
  every value was applied to every point, which moved the estimate and made its
  standard deviation too small: one fit gave 0.80 ± 0.04
  where 0.91 ± 0.12 is right.
- **A fit started from whole numbers** (`C0=np.array([5])`) cut what it fitted to whole
  numbers, and could report a wrong constant as converged: 7.4 where 12 is right. Run
  such fits again.
- **A profile counts the prior on the profiled quantity.** It was left out. Run
  profiles that had one again.
- **Posterior draws and predictive bands** differ at a given `seed`. A band is wider
  where a small parameter was fitted beside a much larger one: it was too narrow.
- **`solve_sensitivity` for a parameter whose value is 0** is solved to the accuracy
  you ask for. It was 1% and 3% off in two tests. Standard deviations from
  `plant_fisher_information` with such a parameter can move too.
- **`optimize_experiment` and `optimize_discrimination`** can find a better design than
  before.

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
| A condition the model does not declare, on a reactor or a plant unit | Leave it out. |
| `calibrate` with `method="stable"` on a `BiofilmReactor` with a feed, or on a `PlugFlowReactor` whose conditions change along it | For a film, leave `diff` out and fit again. For plug flow, differentiate `PlugFlowReactor.solve` in a loss of your own. It is refused; 0.6.0 left out the feed or the profile, and gave 0.16 for a rate constant of 0.6, as converged. |
| An influent with a concentration below zero | Set it to 0 if it is a fraction found by difference, such as organic nitrogen from TKN and ammonia, and lies within the error of the measurements. Otherwise check the sample. It is refused past 1% of the column's peak; alkalinity may be negative. |
| A setting a unit cannot run at, such as a `capture_efficiency` of 1.25, or a filtered COD above the total | Correct it. It is refused with the range it must be in. 0.6.0 solved such a plant if you set the value after you built the unit: one overflow held −94 g/m³ of `XS`. |
| One outlet connected to two units | Divide it with a `RatioSplitter`. Both units used to get the full flow. |
| An `SBRUnit` whose schedule overfills or empties its tank | Balance the feed and the decant, or change `initial_fraction`. It is refused; 0.6.0 ran an overfull tank. |
| A unit given another model after you connected it, with other species or units, or the same in another order | Give both ends of each connection the new model, and make its influent again with `model.influent(...)`; or build the plant again. It is refused; 0.6.0 ran it with wrong numbers. New parameter values alone are fine. |
| Two streams connected to one inlet | Join them in a `MixerUnit`. The first one used to be lost. |
| A feed temperature in °C | Say so: `units={"T": "degC"}`. |
| `fit.predictive_band(...)` after a fit in another `time_unit` than the model's | Give `t_eval` in the fit's unit. If your code converts the times, remove that: nothing warns you if you leave it in. |
| `plant.units["tank_aeration"]`, the controller a plant makes from a `do_setpoint` | Set the tank's own `aeration`. An edit of the controller is refused. |
| `sigma=` with `loss="mse"` | Pass `loss="wmse"` or `loss="nll"`, or leave `sigma` out, which that loss never used. |
| `plant.stream(sol, name, params)` with other `params` than the solve's | Solve again with those. |
| A solution read through another plant, even one built the same way | Read it through the plant that solved it, or through `sol.plant`, which is a copy: `sol.plant is plant` is `False`. |
| Columns `t` and `Q` of a file from `to_csv` | They are `t [d]` and `Q [m3/d]`, with your plant's units. Pick columns by name, not by position: `T [K]` follows the flow when the feed has a temperature. |
| `except RuntimeError` round an axial reactor's `steady_state` | Check `result.converged`. |
| `reactor.length = ...` or `.velocity = ...` on a `DispersedFlowReactor`, or `.n_layers`, `.thickness`, `.boundary_layer` or `.soluble_mask` on a `BiofilmReactor` | Build a new reactor: assigning them is refused. |
| Plant units you wrote | Declare `state_layout()` and `compartment_volumes()`, by inheriting `DeclaredStateUnit` or `StatelessUnit` from `aquakin.plant.units`. |

### Change in your files

- **Model files**: give a temperature condition its unit, `units: K` or
  `units: degC`. Rename a species called `Q` or `T`.
- **Model files with nitrate or a dissolved gas**: say so on the species. aquakin
  used to know them by their names. Give nitrate and nitrite `nitrogen_form:
  oxidized`, give N₂, N₂O and NO `nitrogen_form: gas`, and give dissolved hydrogen
  and methane `dissolved_gas: true` where the file gives them a `composition:`.
  Otherwise TKN counts the first two groups, and a measured COD the third. A file
  that `extends:` a shipped model already has them. A warning when the file loads
  names each species that lacks its line, if it has the name 0.6.0 knew.

  ```yaml
  - {name: SNO, units: g_N/m3, composition: {N: 1.0}, nitrogen_form: oxidized}
  - {name: SN2, units: g_N/m3, composition: {N: 1.0}, nitrogen_form: gas}
  - {name: S_ch4, units: kgCOD/m3, composition: {COD: 1.0}, dissolved_gas: true}
  ```

- **Your own copy of an ASM2d or ASM3 model**: add `lumped_tss: true` to its
  suspended-solids species (`XTSS`, `XSS`). Without it the TSS is estimated from
  the COD, and loading the file warns. At `asm2d`'s default concentrations that
  is 3112 g/m³, where its own state holds 4300.
- **Clarifiers and thickeners on an ASM2d or ASM3 model** that have no TSS factors
  count the solids about twice, as in 0.6.0. `plant.check()` and the editor's Checks
  tab name them, and say how to count each species.
- **Files that 0.6.0 wrote on Windows with an accented letter** are refused by name.
  Save them again as UTF-8.
- **Flowsheets where one outlet feeds two units, or two streams enter one inlet**, do
  not open. The error names the connection. Put a `splitter` or a `mixer` there.
- **Studies with a setting their kind does not use**, such as `t_span` in a
  steady simulation, are refused by name. Delete the setting: it had no effect.
- **Data for your own model written in kg**: the channels `COD`, `TKN`, `TN` and
  `TP` are in g/m³ on every model. If your model declares species in `kgCOD/m3` with
  a `composition:` of their own, the channels are 1000 times what they were for
  those species, so convert the data you fit to. `adm1`, and a model that
  `extends:` it, were in g/m³ already: leave their data as it is.
- **Flowsheets that link ASM1 and ADM1**, BSM2 among them, open as they are unless
  you changed `fnaa`, `fnxc`, `fnbac`, `fxni` or `fsni_adm`, or your ASM1 has
  another biomass nitrogen content than BSM2's. The error then names the model
  parameter to set. Delete the setting afterwards.
- **Flowsheets saved with this version** may not open in an earlier one. Keep a
  copy of a file that someone still opens with 0.6.0. That includes a plant that knows
  the flow it was designed for, such as BSM1: its file has the new entry
  `design_flow:`, which 0.6.0 refuses. A file without it opens unchanged.
- **Influent tables**: a header with an unknown or repeated column is refused.
  Rename or remove the column, or say what it is with `column_map=`. A unit aquakin
  cannot read, as in `Q [MGD]`, is refused too: give that column's unit with `units=`.
- **SBR states saved part-way through a cycle** with `InterfaceSettling` lack
  `supernatant.ratio`. It is taken as 1 − `clarity`, with a warning: exact after a
  settle. From part-way through a decant, the effluent solids read up to about 16%
  high until the next decant. Add it to the file to set it yourself.
- **Studies**: those on a shipped model read as out of date, because the model
  files changed. Run them again. Their saved results can still be read.
- **Frozen studies** from 0.6.0 or earlier open and show everything they saved, but
  most cannot be run again, because their models leave out declarations that are
  needed. What is worked out from the plant is refused too: a stream the run did
  not save, and the mass balance. (Those on `adm1`, `ozone_bromate` or `uv_h2o2`
  alone still work in full.) There are two ways on. To follow the current model,
  unfreeze the study and run it: `aquakin study unfreeze --discard-results`, which
  deletes its results, so copy the study first to keep them. To run it as it was,
  install 0.6.0 in an environment of its own:

  ```bash
  python -m venv aquakin-0.6.0
  aquakin-0.6.0/bin/pip install aquakin==0.6.0
  aquakin-0.6.0/bin/aquakin study run --replace studies/my_study
  ```

  On Windows, write `Scripts` for `bin`. Do not add the unit to the study's
  `snapshot/` yourself: the study would run, but its models lack other
  declarations too, and its TSS and TKN could be wrong.

## From 0.7.0

**Results that move**

- **A plant with an `adm1` digester that is not at 35 °C, joined to the water line by
  `ADM1toASM1` or `ASM1toADM1`.** The reject water's alkalinity, and the inorganic
  carbon in the sludge fed to the digester, no longer change with the digester's
  temperature. For ordinary digested sludge, whose alkalinity is 97.8 mol/m³, 0.7.0
  gave 100.4 at 20 °C, 97.3 at 37 °C and 92.9 at 55 °C. A more alkaline sludge was
  further off: 16% low at 55 °C. The effluent moves little: with BSM2's digester at
  55 °C, its alkalinity goes from 4.71 to 4.75 mol/m³. A digester at 35 °C, as BSM2's,
  gives the same results.

  If you set the interface's `T_op` to the digester's temperature, as 0.7.0's notes
  advised, your results stay as they are. You can take it out: the alkalinity then
  moves by 0.01% for ordinary sludge, and by 1.6% for the more alkaline one.
- **A BSM2 from `build_bsm2()` that you solve without `params`.** It runs the
  benchmark's ASM1 parameters, as `build_bsm1()` does, and no longer `asm1`'s general
  ones. Eight differ, such as `muA`, the nitrifiers' growth rate: 0.5 per day, not 0.8.
  A run that you gave `params=bsm2_parameters(asm1, adm1)` is the same as before, and
  so are the `bsm2` project template and the flowsheets saved from it.

  | Without `params` | 0.7.0 | Now |
  |---|---|---|
  | Constant influent, steady state: ammonia in the last tank, g N/m³ | 0.105 | 0.158 |
  | the same: nitrate in the last tank, g N/m³ | 7.17 | 9.20 |
  | Seven dry days from `bsm2_warm_start`: OCI | 7522 | 10033 |
  | the same: EQI, kg/d | 5008 | 5242 |

  Most of the rise in that OCI comes from the start, not from the parameters. The warm
  start is close to the benchmark's steady state, so a plant on `asm1`'s general
  parameters loses 536 kg/d of solids from it, and one on the benchmark's gains 343, and
  the index counts both as sludge. From each plant's own steady state it is 9724 with the
  general parameters and 9653 with the benchmark's.

  For the earlier numbers, pass the models' own defaults to the solve; an evaluation of
  that solution then uses them too:

  ```python
  import jax.numpy as jnp
  from aquakin.plant.bsm import bsm2_asm1_model, build_bsm2

  asm1, adm1 = bsm2_asm1_model(), aquakin.load_model("adm1")
  bsm2 = build_bsm2(asm1, adm1)
  general = jnp.concatenate([asm1.default_parameters(), adm1.default_parameters()])
  # bsm2.solve(..., params=general)
  ```

  <!-- invisible-code-block: python
  at = bsm2.parameter_index("asm1.muA")
  assert (float(general[at]), float(bsm2.default_parameters()[at])) == (0.8, 0.5)
  -->

  Do the same if you gave `build_bsm2` an ASM1 model with values of your own, from its
  file or a published parameter set: the benchmark's replace them. `build_bsm2` and
  `build_bsm1` now warn when they do, and name the values. A value you set to `asm1`'s
  own default, such as a `muA` of 0.8, is replaced without a warning. If you built it on
  the plain `load_model("asm1")` and its feed has a temperature, a solve warns that the
  benchmark's constants are read at 20 °C, not the 15 °C they hold at. Use
  `aquakin.load_model("asm1", parameter_set="bsm")` for the plant and its influent.

  A flowsheet you saved from `build_bsm2` with 0.7.0 keeps the general parameters. For
  the benchmark's, start from the `bsm2` template, or build the plant and its influent on
  `aquakin.load_model("asm1", parameter_set="bsm")` and save that. A plain `build_bsm2()`
  cannot be saved, because its model is a modified copy of `asm1`.

- **A steady state can now say `converged` is `False` where it said `True`.** The states
  themselves do not move. `plant.steady_state()`, `plant.run_to_steady_state()` and the
  reactors' `steady_state()` check what they found, and a state that fails is not
  converged, with a `CheckWarning`. You will meet it with `criterion="norm"`, which stops
  before the plant is at rest, and with a loose `tol`. With the defaults it means that the
  plant would leave the state: a trace of an organism would grow back. Change the start, or
  pass `check=False` for the earlier verdict. Print `result.check` for the reason.
- **A fit can now say `converged` is `False` where it said `True`.** The fitted values do
  not move. `calibrate`, `plant.calibrate` and `fit` check what they found
  ([how](calibration.md#how-a-fit-is-checked)), and one that a small move improves, or
  that was led by a wrong gradient, is not converged, with a `CheckWarning`. A misfit more
  than 10 times what the `sigma` you gave allows gives the warning too, and leaves
  `converged` as it was.
- **The sludge age, hydraulic retention time, F:M and MLSS of a plant with a unit
  after its clarifier.** A polishing tank no longer counts as an activated-sludge
  reactor, and the sludge lost is what leaves in the clarifier's overflow. With an
  influent bypass that rejoins ahead of the unit, BSM2's sludge age goes from 14.9 to
  21.7 d with a 3000 m³ polishing tank, and from 14.7 to 21.7 d with a delay pipe. The
  shipped benchmark plants give the same figures. To count a polishing tank as
  before, name it with the others in `plant.sludge_age(sol, reactor_units=[...],
  effluent_port="polishing.out")`.
  Two layouts are now refused, where they gave a wrong figure without a message: two
  trains and a bypass that join in one mixer ahead of such a unit (7.4 d for 10.4 d
  on a small plant), and a bypass through a tertiary settler whose sludge joins the
  wastage (5.7 d for 7.1 d). `plant.sludge_age` stops with an error that says what to
  do, and `plant.evaluate` leaves the four figures out and says why in a note.
