# Comparing scenarios: what-if studies

"What if we ran the blowers harder? What happens in winter? How much sludge do
we have to keep to nitrify?" Each of these questions runs the same plant
several times with a few settings changed, then sets the answers side by side.
A `scenarios` study does both. It runs one flowsheet under several **named
scenarios**, or over a **sweep** of one or two settings. It saves each run as a
simulate study saves its results, judges each run as an `evaluate` study
would, and writes one table with a row per run.

A scenario changes **plant parameters**: unit settings such as a tank's `kla`
or a splitter's flow, and model parameters such as `asm1.muA`. A change to the
flowsheet itself, such as an added tank or a new recycle, is a second
flowsheet; [the last section](#a-change-to-the-flowsheet-itself) shows how to
compare one.

## A plant and its parameters

A small nitrifying works: one aerated tank of 3000 m³, an ideal clarifier and a
sludge splitter that returns 4000 m³/d and wastes the rest of the 4100 m³/d
underflow. Its feed follows a daily cycle. Save it as the project's flowsheet:

```python
import aquakin
from aquakin.plant import IdealClarifier, InfluentExpression, SetpointSplitter

model = aquakin.load_model("asm1")
feed = InfluentExpression(
    model,
    Q="4000 + 1200*sin(2*pi*t)",                      # m³/d, a daily cycle
    composition={"SI": 30.0, "SS": 70.0, "XI": 50.0, "XS": 200.0, "XB_H": 30.0,
                 "SNH": "30 + 10*sin(2*pi*t - 0.5)", "SND": 7.0, "XND": 10.0,
                 "SALK": 7.0},
)
plant = aquakin.Plant("works", time_unit="d")
plant.add_unit(aquakin.CSTRUnit("aeration", model, volume=3000.0,
                                input_port_names=["feed", "ras"],
                                conditions={"T": 288.15},
                                aeration=aquakin.Aeration(kla=200.0)))
plant.add_unit(IdealClarifier("clarifier", model, underflow_Q=4100.0))
plant.add_unit(SetpointSplitter("sludge_split", model, {"ras": 4000.0},
                                remainder_port="was"))
plant.add_influent("feed", feed, to="aeration.feed")
plant.connect("aeration", "clarifier")
plant.connect("clarifier.underflow", "sludge_split")
plant.connect("sludge_split.ras", "aeration.ras")
plant.register_stream("effluent", "clarifier.overflow")
plant.register_stream("wastage", "sludge_split.was")
plant.register_stream("ras", "sludge_split.ras")
plant.to_spec("flowsheet.yaml")

print([name for name in plant.parameter_names() if not name.startswith("asm1.")])
# ['aeration.kla', 'aeration.alpha', 'aeration.beta', 'aeration.do_sat',
#  'aeration.T', 'clarifier.underflow_Q', 'clarifier.capture_efficiency',
#  'sludge_split.ras']
```

% invisible-code-block: python
%     assert [n for n in plant.parameter_names() if not n.startswith("asm1.")] == [
%         "aeration.kla", "aeration.alpha", "aeration.beta", "aeration.do_sat",
%         "aeration.T", "clarifier.underflow_Q", "clarifier.capture_efficiency",
%         "sludge_split.ras"]

`plant.parameter_names()` lists every name a scenario may change: each unit
setting as `<unit>.<setting>` (above) and each model parameter as
`<model>.<parameter>`. The editor's study dialog and an AI assistant's
`study_choices` tool list the same names.

## Named scenarios

Three runs: the design, the blowers turned down to a `kla` of 80 /d, and a
winter run, 5 °C colder. The temperature alone slows the biology: ASM1 corrects
its rate constants for `T`, so lowering `asm1.muA` as well would count the cold
twice. (If the feed carries a temperature, change
[that one instead](#when-the-feed-carries-a-temperature).) The permit limits the effluent's mean ammonia to 1 g N/m³:

```yaml
# studies/what-if/study.yaml
study:
  kind: scenarios
  scenarios:
    design: {}
    less-air: {aeration.kla: 80}
    winter: {aeration.T: 283.15}
  streams: [effluent]
  limits:
    - {stream: effluent, channel: SNH, max: 1, basis: mean}
```

```python
from aquakin.study import read_table, run_study

run_study("studies/what-if")
table = read_table("studies/what-if/results/comparison.csv")
for i, name in enumerate(table["scenario"]):
    print(f"{name:8}  SNH {table['limit_1'][i]:.2f} {table['limit_1.passed'][i]:5}"
          f"  aeration {table['energy.aeration'][i]:.0f} kWh/d")
# design    SNH 0.29 true   aeration 2667 kWh/d
# less-air  SNH 0.33 true   aeration 1067 kWh/d
# winter    SNH 0.49 true   aeration 2667 kWh/d
```

% invisible-code-block: python
%     assert table["scenario"] == ["design", "less-air", "winter"]
%     assert [f"{v:.2f}" for v in table["limit_1"]] == ["0.29", "0.33", "0.49"]
%     assert table["limit_1.passed"] == ["true", "true", "true"]
%     assert [f"{v:.0f}" for v in table["energy.aeration"]] == ["2667", "1067", "2667"]

Turning the air down saves 60 % of the aeration energy and still meets the
limit; so does the winter run, with less to spare. A scenario's name is a folder name (letters,
digits, `_`, `-` and `.`), and its values are applied on top of the study's
own `parameters:`, which every run shares. The steady state is computed unless
the study has a `time:` block ([below](#runs-in-time)).

`results/comparison.csv` has one row per run: its `scenario` name and
`outcome`, the value of every parameter any scenario changes (the design's
own value too), then the evaluation's figures. These are the effluent means and
loads, energy, sludge, cost, each limit's value with its verdict
(`limit_<i>`, `limit_<i>.passed`), and `compliant` when the study has
limits. Each run is evaluated as an [`evaluate`
study](plant_evaluation.md#in-a-project-the-evaluate-study) would evaluate it,
with the same settings (`limits`, `costs`, `aeration_system`, ...), so a
figure here is the one `plant.evaluate` gives for that run. The units of the
figures are in `results/scenarios.yaml`, beside each run's parameters and
outcome. A run that fails is recorded there with its error, and the others
still run. The study fails only when every run does.

Each run's results are in `results/scenarios/<name>/`, laid out as a simulate
study's. Read them by the scenario's name rather than its folder:
`study_results(path)["runs"]` holds each steady run's stream values, and
`read_results(path, table, scenario=name)` reads one run's table.

### When the feed carries a temperature

`aeration.T` acts above because this plant's feed carries no temperature. When
an influent carries one, each tank runs at the temperature of its inflow
([Plant temperature](custom_flowsheets.md#plant-temperature)), and setting a
tank's `T` changes nothing. Shift the feed's temperature instead, with
`<influent>.T_offset` in kelvin. It is in `plant.parameter_names()` whenever the
influent carries a temperature. The winter run of such a plant is:

```yaml
    winter: {feed.T_offset: -5}     # 5 °C colder; aeration.T would have no effect
```

A heated digester and a sequencing batch reactor are the exceptions: each always
runs at its own `T`.

% invisible-code-block: python
%     import numpy as np
%     warm = aquakin.Plant.from_spec("flowsheet.yaml")
%     warm.influents["feed"] = InfluentExpression(
%         model, Q="4000", T=288.15, composition={"SS": 70.0, "XS": 200.0, "SNH": 30.0, "SALK": 7.0})
%     assert "feed.T_offset" in warm.parameter_names()
%     assert "feed.T_offset" not in plant.parameter_names()
%     ends = [np.asarray(warm.steady_state(params=warm.parameter_values(change)).state)
%             for change in ({}, {"aeration.T": 283.15}, {"feed.T_offset": -5.0})]
%     ammonia = [end[model.species_index["SNH"]] for end in ends]
%     assert ammonia[1] == ammonia[0]
%     assert ammonia[2] > 1.2 * ammonia[0]

## A sweep

A sweep runs every value of one parameter, or every pair of values of two. In
the winter, how much sludge must the plant keep to nitrify, and does more air
help? Sweep the clarifier's underflow (the wastage is what the splitter does
not return) and the `kla`, at the winter temperature:

```yaml
# studies/wasting/study.yaml
study:
  kind: scenarios
  parameters: {aeration.T: 283.15}
  sweep:
    clarifier.underflow_Q: [4040, 4060, 4100, 4200]
    aeration.kla: [120, 240]
  streams: [effluent]
  limits:
    - {stream: effluent, channel: SNH, max: 1, basis: mean}
```

```python
run_study("studies/wasting")
table = read_table("studies/wasting/results/comparison.csv")
for i, name in enumerate(table["scenario"]):
    print(f"{name:12}  SRT {table['sludge.SRT'][i]:4.1f} d"
          f"  SNH {table['limit_1'][i]:.2f} {table['limit_1.passed'][i]}")
# 4040.0,120.0  SRT 31.6 d  SNH 0.24 true
# 4040.0,240.0  SRT 31.6 d  SNH 0.23 true
# 4060.0,120.0  SRT 22.4 d  SNH 0.31 true
# 4060.0,240.0  SRT 22.4 d  SNH 0.30 true
# 4100.0,120.0  SRT 14.2 d  SNH 0.50 true
# 4100.0,240.0  SRT 14.2 d  SNH 0.48 true
# 4200.0,120.0  SRT  7.6 d  SNH 1.30 false
# 4200.0,240.0  SRT  7.6 d  SNH 1.24 false
```

% invisible-code-block: python
%     assert table["scenario"][:2] == ["4040.0,120.0", "4040.0,240.0"]
%     assert [f"{v:.1f}" for v in table["sludge.SRT"][::2]] == ["31.6", "22.4", "14.2", "7.6"]
%     assert [f"{v:.2f}" for v in table["limit_1"]] == [
%         "0.24", "0.23", "0.31", "0.30", "0.50", "0.48", "1.30", "1.24"]
%     assert table["limit_1.passed"] == ["true"] * 6 + ["false"] * 2

Each run is named by its values, in the sweep's order. A sweep's values are
either a list or a range, `{start: 4040, stop: 4200, num: 9}`. At 10 °C the
plant meets the limit at an SRT of 14 days and misses it at 8; doubling the air
barely moves the ammonia, because the nitrifiers are short of time in the plant, not of oxygen.

A sweep charts its figures against the first swept parameter, with a line per
value of the second. By default it charts the effluent means and each limit,
the limit drawn as a line; `channels` names any other figure of the comparison:

```python
from aquakin.study import study_charts

print([chart["channel"] for chart in study_charts("studies/wasting")])
# ['effluent.COD', 'effluent.BOD', 'effluent.TSS', 'effluent.TKN',
#  'effluent.NOx', 'effluent.TN', 'limit_1']
srt = study_charts("studies/wasting", channels=["sludge.SRT"])
```

% invisible-code-block: python
%     assert [c["channel"] for c in study_charts("studies/wasting")] == [
%         "effluent.COD", "effluent.BOD", "effluent.TSS", "effluent.TKN",
%         "effluent.NOx", "effluent.TN", "limit_1"]
%     assert [c["channel"] for c in srt] == ["sludge.SRT"] and srt[0]["svg"].startswith("<svg")

Each chart is an SVG drawing; `aquakin.study.charts.chart_specs` gives the same
charts as `ChartSpec`s to draw with matplotlib.

## Runs in time

With a `time:` block, every run is a simulation in time, saved as a simulate
study saves one: the streams it names, every unit's state and the plant's
boundaries, unless told to save less. Two days of the daily cycle, from the
steady state, at two `kla` values:

```yaml
# studies/two-days/study.yaml
study:
  kind: scenarios
  initial_state: steady
  sweep:
    aeration.kla: [80, 200]
  time:
    t_span: [0, 2]
    t_eval: {start: 0, stop: 2, num: 97}
  streams: [effluent]
  limits:
    - {stream: effluent, channel: SNH, max: 1, basis: mean}
```

```python
from aquakin.study import read_results, study_mass_balance

run_study("studies/two-days")
for name in ("80.0", "200.0"):
    run = read_results("studies/two-days", "streams", scenario=name,
                       columns=["effluent.SNH"], stats=True)
    print(name, f"peak SNH {run['stats']['effluent.SNH']['max']:.2f} g N/m³")
# 80.0 peak SNH 1.22 g N/m³
# 200.0 peak SNH 0.62 g N/m³
across = study_charts("studies/two-days", "effluent", ["SNH", "SNO"])
balance = study_mass_balance("studies/two-days", scenario="80.0")
```

% invisible-code-block: python
%     peaks = [read_results("studies/two-days", "streams", scenario=n, columns=["effluent.SNH"],
%                           stats=True)["stats"]["effluent.SNH"]["max"] for n in ("80.0", "200.0")]
%     assert [f"{p:.2f}" for p in peaks] == ["1.22", "0.62"]
%     assert [c["channel"] for c in across] == ["SNH", "SNO"]
%     assert balance["closed"]

With the blowers turned down, the mean still meets the limit but the
daily peak does not. Given a stream and its channels, `study_charts` draws a chart per channel with
a line per run. `read_results` and `study_mass_balance` take `scenario=` to
read or balance one run, as they would a simulate study's. The evaluation of
runs in time may judge a `window` of the run and limits over periods, as an
`evaluate` study's may; a steady run refuses both.

## A scenario's own influent

A scenario can feed an influent from a table of its own: `influents:` inside the
scenario maps an influent unit to its table, beside the parameter values. It
takes the place of the study's [`influents:` table](plant_files.md#studies) for
that unit, and of the flowsheet's feed when the study has none; units the
scenario does not name keep the study's. Here the design is run in dry weather
and in a storm that triples the flow for three days, the storm also with twice
the air. First the two tables:

```python
import numpy as np
from pathlib import Path

t = np.arange(337) / 24                            # d, hourly for two weeks
dry = 4000 + 1200 * np.sin(2 * np.pi * t)          # m³/d
storm = np.where((t >= 5) & (t < 8), 3 * dry, dry)
folder = Path("studies/storm")
folder.mkdir(parents=True)
for name, flow in {"dry_weather": dry, "storm": storm}.items():
    rows = [f"{a},{q},30,70,50,200,30,30,7,10,7" for a, q in zip(t, flow)]
    header = "t,Q,SI,SS,XI,XS,XB_H,SNH,SND,XND,SALK"
    (folder / f"{name}.csv").write_text("\n".join([header, *rows]) + "\n")
```

```yaml
# studies/storm/study.yaml
study:
  kind: scenarios
  initial_state: steady
  influents: {feed: dry_weather.csv}
  scenarios:
    dry: {}
    storm:
      influents: {feed: storm.csv}
    storm-aerated:
      aeration.kla: 400
      influents: {feed: storm.csv}
  time:
    t_span: [0, 14]
    t_eval: {start: 0, stop: 14, num: 337}
  streams: [effluent]
  limits:
    - {stream: effluent, channel: SNH, max: 2, basis: max}
```

```python
run_study("studies/storm")
table = read_table("studies/storm/results/comparison.csv")
for i, name in enumerate(table["scenario"]):
    print(f"{name:13}  peak SNH {table['limit_1'][i]:.1f} {table['limit_1.passed'][i]}")
# dry            peak SNH 0.4 true
# storm          peak SNH 2.6 false
# storm-aerated  peak SNH 1.9 true
```

% invisible-code-block: python
%     assert table["scenario"] == ["dry", "storm", "storm-aerated"]
%     assert [f"{v:.1f}" for v in table["limit_1"]] == ["0.4", "2.6", "1.9"]
%     assert table["limit_1.passed"] == ["true", "false", "true"]

Always give a run in time its `t_eval`, close enough together to follow the
storm. Every mean, maximum and limit is taken over the saved times, and without
`t_eval` only the last instant is saved: the storm would be judged on day 14,
long after it passed, and would meet the limit.

The tables are copied into the study when it is created, and a changed table
makes the study stale. `results/scenarios.yaml` records each scenario's tables
with its parameter values; `comparison.csv` lists only the parameters. A sweep
takes no tables: give the study's `influents:` instead.

A warning a run raises is kept with the study's record and names the scenarios that
raised it (`scenarios`).

## A change to the flowsheet itself

A scenario cannot add a tank, move a recycle or change a unit's kind: those
change the flowsheet, not its parameters. Save the changed plant as a second
flowsheet file in the project, and give each its own simulate study. A study
names its flowsheet with `flowsheet:`, a path from the study's folder. Its
default is the project's `flowsheet.yaml`. Here an anoxic zone ahead of the
aeration tank, fed by an internal recycle of 12 000 m³/d:

```python
anoxic = aquakin.Plant("works-anoxic", time_unit="d")
anoxic.add_unit(aquakin.CSTRUnit("anoxic", model, volume=1000.0,
                                 input_port_names=["feed", "ras", "internal"],
                                 conditions={"T": 288.15}))
anoxic.add_unit(aquakin.CSTRUnit("aeration", model, volume=3000.0,
                                 input_port_names=["in"], conditions={"T": 288.15},
                                 aeration=aquakin.Aeration(kla=200.0)))
anoxic.add_unit(SetpointSplitter("mixed_liquor", model, {"internal": 12000.0},
                                 remainder_port="clarifier"))
anoxic.add_unit(IdealClarifier("clarifier", model, underflow_Q=4100.0))
anoxic.add_unit(SetpointSplitter("sludge_split", model, {"ras": 4000.0},
                                 remainder_port="was"))
anoxic.add_influent("feed", feed, to="anoxic.feed")
anoxic.connect("anoxic", "aeration")
anoxic.connect("aeration", "mixed_liquor")
anoxic.connect("mixed_liquor.internal", "anoxic.internal")
anoxic.connect("mixed_liquor.clarifier", "clarifier")
anoxic.connect("clarifier.underflow", "sludge_split")
anoxic.connect("sludge_split.ras", "anoxic.ras")
anoxic.register_stream("effluent", "clarifier.overflow")
anoxic.register_stream("wastage", "sludge_split.was")
anoxic.register_stream("ras", "sludge_split.ras")
anoxic.register_stream("internal_recycle", "mixed_liquor.internal")
anoxic.to_spec("flowsheet-anoxic.yaml")
```

```yaml
# studies/design/study.yaml
study:
  kind: simulate
  initial_state: steady
  time: {t_span: [0, 2], t_eval: {start: 0, stop: 2, num: 97}}
  streams: [effluent]
```

```yaml
# studies/with-anoxic/study.yaml
study:
  kind: simulate
  flowsheet: ../../flowsheet-anoxic.yaml
  initial_state: steady
  time: {t_span: [0, 2], t_eval: {start: 0, stop: 2, num: 97}}
  streams: [effluent]
```

```python
from aquakin.core.charts import summarize
from aquakin.study import study_comparison

run_study("studies/design")
run_study("studies/with-anoxic")
nitrate = study_comparison(["studies/design", "studies/with-anoxic"], "effluent", "SNO")
print(summarize(nitrate).splitlines()[-2:])
# ['design: min 33.77 g_N/m³, max 40.67 g_N/m³, last 38.34 g_N/m³',
#  'with-anoxic: min 14.52 g_N/m³, max 20.88 g_N/m³, last 18.76 g_N/m³']
```

% invisible-code-block: python
%     assert summarize(nitrate).splitlines()[-2:] == [
%         "design: min 33.77 g_N/m³, max 40.67 g_N/m³, last 38.34 g_N/m³",
%         "with-anoxic: min 14.52 g_N/m³, max 20.88 g_N/m³, last 18.76 g_N/m³"]

`study_comparison` puts one channel of one stream from several simulate
studies on one chart, a line per study. The studies can be in one project or
in several, each line named after its study. The anoxic zone halves the
effluent nitrate. An `evaluate` study of each simulation gives the rest of the
comparison (energy, sludge, limits). A `scenarios` study naming
`flowsheet-anoxic.yaml` then varies that plant's own parameters, such as the
internal recycle `mixed_liquor.internal`.

## In the editor and from an assistant

The editor's **New study** dialog offers **Scenarios**: add each scenario with
its name and the parameters it changes (each chosen from the plant's
parameters, with its value), or in place of scenarios a sweep's parameters,
each over a list of values or an even grid. The results view lists each run and its outcome, then the comparison
with a column per run and a line saying how many runs met every limit, with those that did not named above it. It shows
a sweep's charts, and for runs in time, a stream picker that draws the chosen
stream's channels with a line per run.

An [AI assistant](ai_assistants.md) sets up the same study with
`create_study`, reads the comparison with `study_results` and one run with
`query_results` and `mass_balance` given `scenario`, and sees the charts
through its `chart` tool.
