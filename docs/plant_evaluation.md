# Judging a plant: effluent, energy and permit limits

Once a plant is solved, the questions a designer or an operator asks of it are
the same whatever the plant: what leaves in the effluent, against the limits the
permit sets; how much energy it takes; how much sludge it makes; and what it
costs and emits. `plant.evaluate(solution)` answers them for any plant, not only
a benchmark one, and an `evaluate` study answers them for a simulation saved in
a project, so a limit or a price can change without solving the plant again.

The benchmark plants have their own evaluators with the published indices
([Dynamic runs and performance indices](plants.md#dynamic-runs-and-performance-indices));
this page is for a plant of your own.

## A plant to judge

A small nitrifying works: one aerated tank of 3000 m³, an ideal clarifier and a
sludge splitter that returns 4000 m³/d and wastes the rest of the underflow. Its
feed follows a daily cycle, so its effluent varies through the day:

```python
import aquakin
import jax.numpy as jnp
from aquakin.plant import IdealClarifier, InfluentExpression, SetpointSplitter

model = aquakin.load_model("asm1")
plant = aquakin.Plant("works", time_unit="d")
plant.add_unit(aquakin.CSTRUnit("aeration", model, volume=3000.0,
                                input_port_names=["feed", "ras"],
                                conditions={"T": 288.15},
                                aeration=aquakin.Aeration(kla=200.0)))
plant.add_unit(IdealClarifier("clarifier", model, underflow_Q=4100.0))
plant.add_unit(SetpointSplitter("sludge_split", model, {"ras": 4000.0},
                                remainder_port="was"))
plant.add_influent("feed", InfluentExpression(
    model,
    Q="4000 + 1200*sin(2*pi*t)",                      # m³/d, a daily cycle
    composition={"SI": 30.0, "SS": 70.0, "XI": 50.0, "XS": 200.0, "XB_H": 30.0,
                 "SNH": "30 + 10*sin(2*pi*t - 0.5)", "SND": 7.0, "XND": 10.0,
                 "SALK": 7.0},
), to="aeration.feed")
plant.connect("aeration", "clarifier")
plant.connect("clarifier.underflow", "sludge_split")
plant.connect("sludge_split.ras", "aeration.ras")
plant.register_stream("effluent", "clarifier.overflow")
plant.register_stream("wastage", "sludge_split.was")
plant.register_stream("ras", "sludge_split.ras")

steady = plant.steady_state()
sol = plant.solve(t_span=(0.0, 14.0), t_eval=jnp.linspace(0.0, 14.0, 14 * 96 + 1),
                  y0=steady.state)                  # every 15 minutes for two weeks
```

The evaluation finds the plant's streams **by their names**: `effluent`,
`wastage`, `ras` and `internal_recycle` (and, on a plant with sludge treatment,
`primary_sludge`, `thickener_underflow` and `disposal_sludge`). A stream the
plant does not name is left out of the figures that need it, and the evaluation
says so in its `notes` rather than guessing.

## What it reports

```python
ev = plant.evaluate(sol, settings=aquakin.EvaluationSettings(window=(7.0, 14.0)))
tn = ev.effluent["TN"]
print(f"effluent TN {tn['mean']:.1f} {tn['unit']}, {tn['load']:.0f} {tn['load_unit']}")
print(f"energy {ev.energy['total']:.0f} kWh/d, {ev.energy['per_m3']:.2f} kWh/m³")
print(f"oxygen transferred {ev.oxygen['transferred']:.0f} kg O2/d")
print(f"sludge {ev.sludge['production']:.0f} kg TSS/d, SRT {ev.sludge['SRT']:.1f} d")
for note in ev.notes:
    print(note)
# effluent TN 41.6 g_N/m³, 162 kg_N/d
# energy 2704 kWh/d, 0.68 kWh/m³
# oxygen transferred 1538 kg O2/d
# sludge 424 kg TSS/d, SRT 14.2 d
# effluent TP: the model 'asm1' does not give it
# pumping energy: no stream named ['internal_recycle']; counted as no flow
```

% invisible-code-block: python
%     assert f"{tn['mean']:.1f} {tn['load']:.0f}" == "41.6 162"
%     assert f"{ev.energy['total']:.0f} {ev.energy['per_m3']:.2f}" == "2704 0.68"
%     assert f"{ev.oxygen['transferred']:.0f}" == "1538"
%     assert f"{ev.sludge['production']:.0f} {ev.sludge['SRT']:.1f}" == "424 14.2"
%     assert ev.notes == [
%         "effluent TP: the model 'asm1' does not give it",
%         "pumping energy: no stream named ['internal_recycle']; counted as no flow",
%     ]

The notes say what the plant could not give: ASM1 has no phosphorus, and this
plant has no nitrate recycle to pump. The `window` leaves out the first week, in the plant's time unit, so the figures
are those of a plant that has settled into its daily cycle. Over the window,
`ev.effluent` holds each channel's **flow-weighted mean** and **load** (a flow's
mean is its time average, and it has no load) (COD,
BOD, TSS, TKN, NOx, TN and TP by default, where the model has them;
`channels=` picks others, any channel a measured stream can give).
`ev.energy` holds the aeration, pumping and mixing energy of the benchmark
definitions; an SBR's come from each phase's kLa and the tank's volume over
time, and it counts as mixed only in the phases it stirs. The averages follow
an SBR through each phase switch however far apart the saved times are; a
solution read back from files does so only when it was saved at least twice in
every phase, and a note says when it was not. Within a phase they are only as
good as the saved times: when sludge starts to leave part-way through a decant,
save every few minutes, and check that a finer `t_eval` gives the same figures.
`ev.oxygen` holds the oxygen the
aeration transfers into the tanks, in all (`transferred`) and for each aerated tank
(`by_tank`): kLa·(saturation − oxygen)·volume at the kLa the tank receives, its
`alpha` and temperature correction included. It follows the oxygen in the tank from one
saved time to the next, so save an SBR several times within each aerated phase. A tank
whose `Aeration` moves another species is left out, and a note names it.
`ev.sludge` holds the sludge production, the sludge age, the hydraulic
retention time, the food-to-microorganism ratio (on COD) and the mixed-liquor
solids. The sludge age counts the solids in the reactors and in each settler
they feed; a thickener on the wasted sludge holds solids that have already left,
so it is not counted. Nor is a settler fed only from beyond the wastage whose
sludge returns to the reactors (a reaeration loop): the streams are not traced
that far. The units after the clarifier (a polishing tank, a delay pipe to the
outfall, a tertiary settler) are left out too: the sludge lost is what leaves in the
clarifier's overflow, whether or not a bypass rejoins it. A polishing tank therefore
does not count in the hydraulic retention time either. A tank fed with mixed liquor,
or whose water or sludge goes back to the reactors or into the wastage, does count.
A second-stage MBR, which wastes its own sludge, counts as well.
Two layouts are refused: `plant.sludge_age` stops with an error, and `evaluate`
reports no sludge age and says why in a note. Where two trains and a bypass join in one
mixer, join the trains in a mixer of their own first, and the bypass after it. Where a
bypass passes a tertiary settler whose sludge joins the wastage, name both ports ahead
of it: `plant.sludge_age(sol, effluent_port="clarifier.overflow", waste_port=...)`, with
the wastage before the tertiary sludge joins it. The effluent port alone is not enough. A plant with digesters also gets their methane and heating
(`ev.digester`), added up over all of them; `plant.digester_gas(sol,
digester="name")` gives the biogas of one. A digester cooler than its feed needs
no heating, and the heat it gives off is not credited. A plant with dosing units
gets the carbon they add (`ev.dosing`).
`indices=True` adds the benchmark EQI and OCI, which compare plants scored the
same way.

The sludge production is the benchmark's: the solids `wasted` plus
`storage_change`, the rate at which the solids held in the plant grow over the
evaluated time. The change is negative in a week of rain that washes solids out, and
zero at a steady state, as for any solution of one saved time. For an SBR,
evaluate whole cycles: over part of one, the solids of a fill or a decant count
as stored.

**The sludge age counts the sludge in the clarifier** as well as in the tanks, over
the solids wasted and lost with the effluent. A `TakacsClarifier` with a deep
sludge blanket therefore gives a longer sludge age than the tanks alone. For the
tanks alone, use the mass in them:

```python
age = plant.sludge_age(sol)
in_tanks = age.mlss * age.reactor_volume / 1000.0        # kg TSS
leaving = age.solids_wasted + age.solids_effluent        # kg TSS/d
print(f"{age.SRT:.1f} d, tanks alone {in_tanks / leaving:.1f} d")
# 14.2 d, tanks alone 14.2 d
```

% invisible-code-block: python
%     assert f"{age.SRT:.1f} {in_tanks / leaving:.1f}" == "14.2 14.2"

The two are equal here because an `IdealClarifier` holds no sludge.

**There are two aeration energies**, and they can differ by a factor of two.
Without an `aeration_system`, `ev.energy["aeration"]` is the benchmark's formula:
the oxygen the blowers would transfer into oxygen-free water, at 1.8 kg O₂/kWh,
whatever the depth and the blowers. It is for comparing plants scored the same
way. For the electricity of a plant of your own, describe its blowers:

```python
from aquakin.plant import AerationSystem

blowers = plant.evaluate(sol, settings=aquakin.EvaluationSettings(
    window=(7.0, 14.0), aeration_system=AerationSystem(depth=4.5)))
print(f"benchmark {ev.energy['aeration']:.0f}, blowers {blowers.energy['aeration']:.0f} kWh/d")
# benchmark 2667, blowers 1294 kWh/d
```

% invisible-code-block: python
%     assert f"{ev.energy['aeration']:.0f} {blowers.energy['aeration']:.0f}" == "2667 1294"

The blowers' figure is for the clean-water kLa, so give each tank's `Aeration`
its `alpha` first: with none, a kLa that holds the oxygen in process water is taken
as a clean-water one, and the energy comes out too low
([Aeration design](plants.md#aeration-design)).

### Biogas

`plant.digester_gas(sol)` gives a digester's biogas over time: the flow `Q`
(m³/d), the partial pressures (bar) and the methane `ch4` (kg/d). **`Q` is wet gas
at the digester's temperature** and atmospheric pressure, so it is about a fifth
more than a meter that reads dry gas at 0 °C and 1 atm (Nm³). Work that out from the
methane's mass and the gas composition:

```python
from aquakin.plant import ADM1DigesterUnit

adm1 = aquakin.load_model("adm1")
sludge = aquakin.Plant("digester", time_unit="d")
sludge.add_unit(ADM1DigesterUnit("digester", adm1, volume=3400.0))
sludge.add_influent("feed", adm1.influent(
    {"X_ch": 5.0, "X_pr": 20.0, "X_li": 5.0, "X_I": 25.0,      # kg COD/m³
     "S_IC": 0.04, "S_IN": 0.01, "S_cat": 0.04, "S_an": 0.02}, Q=170.0), to="digester")
digesting = sludge.steady_state()
gas = sludge.digester_gas(aquakin.PlantSolution(
    t=jnp.zeros(1), state=digesting.state[None, :], plant=sludge,
    params=sludge.default_parameters()))
methane = gas.ch4 / 16.0 * 22.414                                       # Nm³/d
dry = methane * (gas.p_ch4 + gas.p_co2 + gas.p_h2) / gas.p_ch4          # Nm³/d
print(f"wet {gas.Q[0]:.0f} m³/d, dry {dry[0]:.0f} Nm³/d, methane {methane[0]:.0f} Nm³/d")
# wet 2828 m³/d, dry 2375 Nm³/d, methane 1527 Nm³/d
```

% invisible-code-block: python
%     assert digesting.converged
%     assert f"{gas.Q[0]:.0f} {dry[0]:.0f} {methane[0]:.0f}" == "2828 2375 1527"

A solution keeps the parameters it was solved with (`sol.params`), and the
evaluation reads it at them; a `params` that differs is refused, naming the
first parameter that does. A steady state is evaluated as a solution of one
saved time, whose values are then the figures, without a window; built by hand,
it is given the parameters it was found at:

```python
at_steady = aquakin.PlantSolution(t=jnp.zeros(1), state=steady.state[None, :], plant=plant,
                                  params=plant.default_parameters())
print(f"sludge age at steady state: {plant.evaluate(at_steady).sludge['SRT']:.1f} d")
# sludge age at steady state: 14.2 d
```

% invisible-code-block: python
%     assert f"{plant.evaluate(at_steady).sludge['SRT']:.1f}" == "14.2"

## Permit limits

A permit states a limit with a statistic: a monthly mean, a daily maximum, a
95th percentile, a fraction of time allowed over a value, or a load. A `Limit`
states it the same way, on a stream's channel, in the channel's unit. The TSS
and a species are in the model's own unit, while COD, BOD, TKN, NOx, TN and TP
are in g/m³ for every model, so for a model that is not in g/m³ write the limit
in the unit the evaluation shows beside the figure (`ev.effluent["TSS"]["unit"]`).
A load is in kg per day whatever the plant's clock (`"load_unit"` shows it), but
`period` is in the time unit of the solution: 7 is a week for a plant in days,
and 168 for one in hours:

```python
limits = (
    aquakin.Limit("effluent", "TN", 15.0, basis="mean", period=7.0),  # weekly mean
    aquakin.Limit("effluent", "SNH", 4.0, basis="percentile", q=95),
    aquakin.Limit("effluent", "SNH", 1.0, basis="time_above", allowed=0.05),
    aquakin.Limit("effluent", "TSS", 30.0, basis="max"),
)
ev = plant.evaluate(sol, settings=aquakin.EvaluationSettings(window=(7.0, 14.0),
                                                            limits=limits))
for r in ev.compliance:
    verdict = "met" if r.passed else "EXCEEDED"
    print(f"{r.limit.channel:4} {r.limit.basis:10} {r.value:6.2f} {r.unit:9} {verdict}")
print("compliant:", ev.compliant)
# TN   mean        41.64 g_N/m³    EXCEEDED
# SNH  percentile   0.53 g_N/m³    met
# SNH  time_above   0.00 fraction  met
# TSS  max         10.96 g/m³      met
# compliant: False
```

% invisible-code-block: python
%     assert [f"{r.value:.2f}" for r in ev.compliance] == ["41.64", "0.53", "0.00", "10.96"]
%     assert [r.passed for r in ev.compliance] == [False, True, True, True]

Each result gives the statistic the limit states (`value`), whether it was met
and by what `margin` (negative when exceeded), the start of the worst period
(`worst_start`), how many whole periods were counted and the fraction of the
time the channel was over the limit. Periods are counted from the start of the
window, and each is averaged over its whole length, the solution drawn straight
between saves; a note says when periods hold fewer than two saves, whose means
are then mostly that line. Only what the stream discharges is judged: the times it does not flow
(an SBR's outlet between decants, a bypass that is closed) are left out, and the
time over a limit is a share of the time it flows. A limit on a stream that
discharged nothing in the window is neither met nor exceeded: its `passed`,
`value` and `margin` are `None`, a note says so, and `compliant` does not count
it. A concentration whose mean is negative meets no limit, and the `notes`
say so: the figure is wrong, often because
[a feed leaves out its suspended solids](influents.md#suspended-solids-in-a-feed).

**A daily maximum can mean two things.** `basis="max"` with no `period` is the
highest value at any moment, for a limit on a grab sample. `basis="max",
period=1.0` is the highest *daily mean*, for a limit on a 24-hour composite
sample, and is lower (`period` is in the solution's time unit, here days):

```python
peak, daily = plant.evaluate(sol, settings=aquakin.EvaluationSettings(
    window=(7.0, 14.0), limits=(
        aquakin.Limit("effluent", "SNH", 4.0, basis="max"),
        aquakin.Limit("effluent", "SNH", 4.0, basis="max", period=1.0)))).compliance
print(f"highest value {peak.value:.2f}, highest daily mean {daily.value:.2f} g N/m³")
# highest value 0.55, highest daily mean 0.36 g N/m³
```

% invisible-code-block: python
%     assert f"{peak.value:.2f} {daily.value:.2f}" == "0.55 0.36"

This plant nitrifies, so its ammonia is well within its limits, but it
has no anoxic zone to denitrify, so its nitrate, and with it the total nitrogen,
is nearly three times the limit: the evaluation says what to change, not only
that something fails. [An activated-sludge line](custom_flowsheets.md#an-activated-sludge-line)
builds a plant with an anoxic zone and a nitrate recycle.

### Seeing a limit

`compliance_chart` draws how the series met one limit: the series over the
window, the limit as a line, the period means as steps and the worst period
shaded, with the verdict in its description. It gives a `ChartSpec`, which
`to_svg` draws as SVG and `draw` on matplotlib axes (the `plot` extra), as for
[the other plant charts](plant_files.md#studies):

```python
from aquakin.core.charts import to_svg
from aquakin.plant import compliance_chart

spec = compliance_chart(plant, sol, limits[0], window=(7.0, 14.0))
print(spec.description)
svg = to_svg(spec)
# 7 d mean: 41.64 g_N/m³ against 15, exceeded
```

% invisible-code-block: python
%     assert spec.description == "7 d mean: 41.64 g_N/m³ against 15, exceeded"
%     assert svg.startswith("<svg")

## Cost and carbon

With prices, the evaluation also gives the operating cost (the energy, the
dosed carbon and the sludge at their prices, less the digester's methane at
its value); with the grid's carbon intensity (kg CO₂e per kWh), the carbon
footprint of the energy and of the N₂O the tanks strip:

```python
settings = aquakin.EvaluationSettings(
    window=(7.0, 14.0), limits=limits, grid_factor=0.1,
    cost_factors=aquakin.CostFactors(energy_price=0.12, currency="CAD"))
ev = plant.evaluate(sol, settings=settings)
print(f"{ev.cost.total_per_day:.0f} {ev.cost.currency}/d, "
      f"{ev.carbon.total_co2e:.0f} kg CO2e/d")
# 473 CAD/d, 270 kg CO2e/d
```

% invisible-code-block: python
%     assert f"{ev.cost.total_per_day:.0f} {ev.carbon.total_co2e:.0f}" == "473 270"

The N₂O counts where the model holds it (`SN2O`) and the tank's `Aeration` strips it
(`stripped={"SN2O": 1.0}`), as kg N₂O-N/d in `ev.carbon.direct_n2o`; its CO₂ equivalent
is for the gas, 44/28 of that. Otherwise, as on this ASM1 plant, `direct_n2o` is `None`
and the breakdown says "not counted: the model makes no N2O", or that no tank strips it;
a note names a tank that holds N₂O and does not strip it. N₂O that leaves dissolved in
the effluent is not counted.

**With widely spaced saves an SBR's N₂O is approximate:** most of it leaves in the first
minutes of aeration, so hourly saves can give several times too much. `plant.solve(...,
balance=True)` gives the exact figure, integrated on the solver's own steps. Without it
a note warns of most such cases, not of all; save more often. A solution rebuilt from a
study's files does not hold that integral, so there only more saves help. No note can
tell when the saves miss the change altogether: use `balance=True` where a law or a
timer switches the air on and off, and do not save at the same hour of every day.

On an N₂O model this figure can outweigh the energy's many times over, and at the
shipped constants it is uncalibrated for a mainstream plant: [fit them to the plant's
own data](model_catalog.md) before using it, and compare the emission with the influent
nitrogen: measured plants report 0.01 to more than 10 % of it (Spérandio et al. 2016,
*Bioprocess Biosyst. Eng.* 39, 493–510,
[doi:10.1007/s00449-015-1532-2](https://doi.org/10.1007/s00449-015-1532-2)). An emission
near zero can also mean that the plant has stopped nitrifying, which shows as a high
effluent TKN.

`print(ev.cost)` and `print(ev.carbon)` give the breakdowns. A price not given
keeps its `CostFactors` default, a representative figure in USD whatever the
currency you name. The breakdown lists every price used and marks each default, and
`ev.cost.prices` holds them by name:

```python
sludge = ev.cost.prices["sludge_disposal_price"]
print(sludge.value, sludge.unit, sludge.default)
# 0.35 CAD/kg_TSS True
```

% invisible-code-block: python
%     assert (sludge.value, sludge.unit, sludge.default) == (0.35, "CAD/kg_TSS", True)

A carbon price (`ghg_price`, zero by default)
charges the footprint, so it needs the `grid_factor` too; what each price and factor means is in
[Greenhouse gases, cost and scenarios](plants.md#greenhouse-gases-cost-and-scenarios).
`ev.as_dict()` gives the whole evaluation as plain data, with the unit of every
figure under `units`, ready to write to a file or a table.

The sludge in the cost is the `wasted` sludge, since a hauler charges for what
leaves, while the OCI counts the benchmark's production, stored solids included.
Over a period in which the plant gains or loses solids the two differ; at a
steady state they agree.

## In a project: the `evaluate` study

In a project, the simulation and its evaluation are two studies, so changing a
limit or a price reruns only the evaluation, never the simulation. Save the
plant as the project's flowsheet, `plant.to_spec("flowsheet.yaml")`, and give
each study a folder under `studies/`:

```python
plant.to_spec("flowsheet.yaml")
```

```yaml
# studies/two-weeks/study.yaml
study:
  kind: simulate
  initial_state: steady
  time:
    t_span: [0, 14]
    t_eval: {start: 0, stop: 14, num: 1345}
  streams: [effluent]
```

```yaml
# studies/permit/study.yaml
study:
  kind: evaluate
  simulation: two-weeks
  window: [7, 14]
  limits:
    - {stream: effluent, channel: TN, max: 15, basis: mean, period: 7}
    - {stream: effluent, channel: SNH, max: 4, basis: percentile, q: 95}
  costs: {energy_price: 0.12, currency: CAD}
```

```python
from aquakin.study import read_table, run_study

run_study("studies/two-weeks")
run_study("studies/permit")
table = read_table("studies/permit/results/compliance.csv")
print(table["channel"], table["value"], table["passed"])
```

% invisible-code-block: python
%     assert table["channel"] == ["TN", "SNH"] and table["passed"] == ["false", "true"]
%     assert [f"{v:.2f}" for v in table["value"]] == ["41.64", "0.53"]
%     from aquakin.study import study_charts
%     charts = [c["channel"] for c in study_charts("studies/permit")]
%     assert charts == ["limit 1: effluent.TN", "limit 2: effluent.SNH"]

The evaluation rebuilds the plant from the simulation's saved unit states and
gives the same figures as `plant.evaluate` on the solution. A simulation run with
`states: none` saves less; its evaluation is of the streams it saved: the
effluent and the limits, with a note that the energy and sludge need the states.
`aeration_system: {depth: 4.5}` puts the blowers' energy in place of the
benchmark's, as `EvaluationSettings(aeration_system=...)` does. It writes
`results/evaluation.yaml` (every figure with its unit, the prices the cost
used with each default marked, and what was left out and why) and `results/compliance.csv` (one row per limit). Its charts, one per
limit as `compliance_chart` draws it, show in the editor and through an AI
assistant's chart tool. The study's settings, its staleness and freezing are in
[Flowsheet files, studies and the editor](plant_files.md#studies); the editor
offers it as **Evaluation**, with a table for the limits and one for the prices.
