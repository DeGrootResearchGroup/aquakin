# Influents

A plant is driven by its influents: the flow, temperature and composition of
each feed over time. This page covers the ways to describe one, and the flow
setpoints inside the plant that can follow a schedule in the same way.

The examples use ASM1:

```python
import aquakin
from aquakin.plant.bsm import build_bsm1

model = aquakin.load_model("asm1")
```

`model.influent({...}, Q=..., T=...)` gives a constant feed, and the BSM
loaders read the load files that come with aquakin: the benchmark's own for BSM1,
ones synthesized to resemble them for BSM2 (see
[Plant-wide simulation](plants.md)). The sections below build a feed from your
own record, from a pattern, and from laboratory measurements.

Each concentration is in the model's own unit for that species
(`model.units_of("SALK")`). The unit of alkalinity differs between models: a feed
with `"SALK": 7.0` (mol/m³) on ASM1 is `"SALK": 0.007` (kmol/m³) on ASM2d and
ASM3. Given 7.0, those models take a thousand times too much and never run short.

## A measured record

An `InfluentSeries` is a feed sampled at times `t`: the flow `Q` (m³ per the
model's time unit), the concentrations `C`, one row per time and one column per
species of the model, and optionally the temperature `T` (K). Build one from
arrays:

```python
import jax.numpy as jnp
from aquakin.plant import InfluentSeries

t = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])                 # d
Q = jnp.array([16000.0, 22000.0, 20000.0, 17000.0, 16000.0])
snh = jnp.array([25.0, 35.0, 32.0, 28.0, 25.0])
C = jnp.stack([model.concentrations({"SS": 70.0, "SNH": x}, base="zero") for x in snh])
day = InfluentSeries(t=t, Q=Q, C=C, model=model, T=jnp.full(5, 288.15))
print(day.at(0.125).Q, day.at(3.0).Q)
# 19000.0 16000.0
```

% invisible-code-block: python
%     assert (float(day.at(0.125).Q), float(day.at(3.0).Q)) == (19000.0, 16000.0)

Between samples the feed is **interpolated linearly**, so a solve sees a
smoothly varying flow (19 000 m³/d at 3 h, halfway between the first two
samples). **Outside the samples it holds the nearest one**: before the first
time the feed is the first sample, and after the last it stays at the last
sample for as long as the solve runs. A solve whose span reaches outside a
record that varies warns once with an `InfluentRangeWarning` (from
`aquakin.plant`) naming the influent, its range and the span, and so does a
steady state whose `influent_time` lies outside it; a constant feed, the same
at every sample, never warns. Make the record cover the whole solve,
or, for a load that repeats, write it as a pattern
([below](#a-feed-that-follows-a-pattern)). `base="zero"` leaves the species
you do not name out of the feed.

A table with a header row naming its columns, `t`, `Q`, optionally `T`, and any
of the model's species, is read by `read_influent_table` (species not given are
zero); `write_influent_table` writes one. A pandas `DataFrame` becomes a series
the same way, through such a file:

```python
import pandas as pd
from aquakin.plant import read_influent_table

df = pd.DataFrame({"t": [0.0, 0.25, 0.5, 0.75, 1.0], "Q": Q, "SS": 70.0, "SNH": snh})
df.to_csv("feed.csv", index=False)
from_table = read_influent_table("feed.csv", model)
```

% invisible-code-block: python
%     import numpy as np
%     assert np.allclose(from_table.C, day.C) and np.allclose(from_table.Q, day.Q)

The table is in the model's units; `units=` on `InfluentSeries` declares others
([Influent units](#influent-units)), and `read_influent_csv` reads a file with
columns of its own naming ([A feed from laboratory
measurements](#a-feed-from-laboratory-measurements)). `read_influent_csv` also
reads a stream saved with `StreamSeries.to_csv`, so a plant's effluent can feed
another plant, its temperature included: its columns are read by name, in the units its header states
(`t [h]`, `Q [m3/d]`, `SI [g_COD/m3]`). A header that mixes the model's species with names
the model does not know (a misspelled column, another model's species) is
refused, with the unknown names listed: rename or remove those columns, or say
what the columns are with `column_order=` or `column_map=`. So is one that names
species but lacks `t` or `Q`, or one that names a column twice. The units a
header states are applied however its columns are named. A unit aquakin cannot
read (`Q [MGD]`, `COD [mg/L as COD]`) is refused, and the message gives the
`units=` entry that says what the column is in.

A concentration below zero by more than 1 % of its peak is refused, and the message
names the species, the sample and the time. A fraction found by difference, such as
organic nitrogen from TKN and ammonium, can fall below zero in a sample where the two
nearly cancel. Set that value to 0 if it is within the error of your measurements, and
check the sample if it is not.

## A feed that follows a pattern

A load that follows a *shape* rather than a measured record needs no table file.
`InfluentExpression` takes the flow, the temperature and any species as
expressions of the plant's clock:

```python
from aquakin.plant import InfluentExpression

diurnal = build_bsm1(model)
diurnal.add_influent("feed", InfluentExpression(
    model,
    Q="18446 + 4000*sin(2*pi*t)",                 # a diurnal flow
    composition={"SNH": "31.6 + 8*sin(2*pi*t - 0.5)", "SS": 69.5},
))
```

Each value may equally be a plain number, so only the parts that vary need an
expression; a species that is not named is absent from the feed. The expressions
are ordinary arithmetic with `t`, the constants `pi` and `e`, and the functions
in `aquakin.core.time_expr.FUNCTIONS` (`sin`, `cos`, `tan`, `exp`, `log`,
`log10`, `sqrt`, `abs`, `floor`, `min`, `max`, `mod`, `clip`, `step`). They are
evaluated inside the solve, so a run driven by one still differentiates.

There is no `if`: a value that switches uses `step` or `clip`. A solve driven by
one still differentiates by the plant's other parameters, but not by a constant
that sets when a `step` switches (`t_on` in `step(t - t_on)`): moving a switch
moves a jump, which the gradient leaves out. Fits, Fisher information and
sensitivities refuse such a parameter by name; a `jax.grad` of your own over
`params` reads 0 for it. Profile it (`aquakin.plant.plant_profile_likelihood`),
or write the switch smoothly (`1/(1 + exp(-(t - t_on)/0.01))`). A wastage pump that steps up for half the year is
`"300 + 150*step(t - 182)"`.

`mod` and `floor` jump too, so a constant in one (`P` in `mod(t, P)`) is refused
in the same way, unless the whole expression takes the same value on both sides
of the jump: the period of `sin(2*pi*mod(t, P)/P)` or `abs(mod(t, P) - P/2)` can
be fitted. aquakin tells them apart by evaluating the expression at 10 000 times
and values of its constants, each constant from 1/30 to 30 times its value, and
refuses when it cannot tell. Two things follow. A jump that shows only in a very
narrow range of times or values can be missed. And an expression whose calls jump
together and cancel is refused although it is smooth:
`mod(t, P)*(P - mod(t, P))`, or `floor(t/P)*P + mod(t, P)`, which is `t`.

A solve ends a step on every time a `step` switches when its argument is a
straight line in `t` (`step(t - 300)`, `step(t - t_on)` with `t_on` a named
constant), so a short pulse such as `"step(t - 300) - step(t - 302)"` is not
missed. A cycle written with `mod` or `floor` is found too, in every period, when
its argument is a straight line between their jumps:
`"step(on*P - mod(t, P))"` is 1 for the first fraction `on` of each period `P`. Each
switch costs from one step to some 30, so a year of ten-minute cycles, with 105 000
switches, needs a far larger `max_steps` than the default of 100 000. The error of a
solve that runs out of steps says how many switches it had passed.
Other switches are not located: `step(sin(t))`, a window such as
`step(1 - abs(t - 3))`, or a pulse whose width drifts. An interval they open that
is shorter than the solver's step can be stepped over, so a plant warns of them when
it is put together (`plant.check()` lists them too), and a reactor when its inlet is
given. Write such a pulse in one of the forms above (a window is
`step(t - 2)*step(4 - t)`), as a measured record (`InfluentSeries`) or as a time
`Event`. **A narrow `clip` ramp is not covered**: `clip((t - 3)/0.001, 0, 1)` can be
stepped over too, and nothing warns of it.

`t` is the plant's clock, and the expressions keep the clock they were written
on (the model's, unless `time_unit=` names another), so one written for a plant
running on days still means days if the plant is later put on hours. Because the
whole feed is text, it goes into a flowsheet file as it stands, with no table
file beside it:

```yaml
feed:
  kind: influent
  model: asm1
  Q: 18446 + 4000*sin(2*pi*t)
  composition: {SNH: 31.6 + 8*sin(2*pi*t - 0.5), SS: 69.5}
```

In a flowsheet file, the expressions and `Q` are on the plant's clock, as the
editor labels them. A feed written on another clock gives its own `time_unit`
(`time_unit: d`), which `to_spec` writes for a pattern written per day on an
hourly plant
([Saving a plant as a file](plant_files.md#saving-a-plant-as-a-file)).

A number written into a pattern is not a parameter. To ask how a result depends
on the shape of the load (its mean, its amplitude, its phase) or to calibrate
one, name it: give the feed `constants`, and each becomes the plant parameter
`"<influent>.<name>"`, which every expression of the feed may read and which a
[sensitivity analysis or a calibration](sensitivity_and_calibration.md) can
move:

```python
patterned = build_bsm1(model)
patterned.add_influent("feed", InfluentExpression(
    model,
    Q="Q0*(1 + A*sin(2*pi*t))",
    composition={"SNH": "31.6*(1 + A*sin(2*pi*t - 0.5))", "SS": 69.5},
    constants={"Q0": 18446.0, "A": 0.2},
))
print([n for n in patterned.parameter_names() if n.startswith("feed.")])
# ['feed.Q0', 'feed.A']
```

% invisible-code-block: python
%     assert [n for n in patterned.parameter_names() if n.startswith("feed.")] == [
%         "feed.Q0", "feed.A"]

The values given are the defaults. Each constant must be read by one of the
feed's expressions, and a feed that carries a temperature has its `T_offset`
before them. Everything that reports the influent (saved results, charts, the
mass balance, the plant evaluation) reads it at the parameters of the run. In a
flowsheet file the constants are the feed's `constants` setting:

```yaml
feed:
  kind: influent
  model: asm1
  Q: Q0*(1 + A*sin(2*pi*t))
  composition: {SNH: 31.6*(1 + A*sin(2*pi*t - 0.5)), SS: 69.5}
  constants: {Q0: 18446.0, A: 0.2}
```

## Pumps and splits that follow a schedule

The same expressions drive the plant's own flow setpoints: a clarifier's
`underflow_Q` or `overflow_Q`, a `SetpointSplitter`'s pump flows, a
`ThresholdSplitter`'s `threshold` and a primary clarifier's sludge fraction
`f_PS`. Write the expression where the number would go:

```python
from aquakin.plant import PrimaryClarifier, SetpointSplitter

sludge = SetpointSplitter("sludge_split", model,
                          {"waste": "385 + 75*step(t - 30)"},   # wastage up on day 30
                          remainder_port="ras")
primary = PrimaryClarifier("primary", model, volume=900.0,
                           f_PS="0.007*(1 + 0.2*sin(2*pi*t))")  # a diurnal sludge draw
print(sludge.scheduled_setpoints(), primary.scheduled_setpoints())
# ('waste',) ('f_PS',)
```

% invisible-code-block: python
%     assert sludge.scheduled_setpoints() == ("waste",)
%     assert primary.scheduled_setpoints() == ("f_PS",)

Like every unit setting, a setpoint is on the plant's clock: `t` is in the
plant's time unit and a flow in m³ per that unit. Its value is clipped as it is
evaluated, a flow to zero or more and a fraction to between 0 and 1, because no
check made when the unit is built can tell what an expression does over a whole
run; a constant that is out of range is still refused. In a flowsheet file the
expression is the setting's value:

```yaml
sludge_split:
  kind: setpoint_splitter
  model: asm1
  output_port_flows: {waste: 385 + 75*step(t - 30)}
  remainder_port: ras
```

A number written into an expression is not a parameter. To differentiate or
calibrate with respect to one, name it: give the unit `constants`, and each
becomes the plant parameter `"<unit>.<name>"`, read by the expression at every
evaluation:

```python
from aquakin.plant import Plant

scheduled = Plant("scheduled", time_unit="d")
scheduled.add_unit(SetpointSplitter("sludge_split", model,
                                    {"waste": "Qw + dQ*step(t - 30)"},
                                    remainder_port="ras",
                                    constants={"Qw": 385.0, "dQ": 75.0}))
print([n for n in scheduled.parameter_names() if n.startswith("sludge_split")])
# ['sludge_split.Qw', 'sludge_split.dQ']
```

% invisible-code-block: python
%     assert [n for n in scheduled.parameter_names() if n.startswith("sludge_split")] == [
%         "sludge_split.Qw", "sludge_split.dQ"]

A unit's constants are shared by all its settings written as expressions, and
each must be read by one of them. In a flowsheet file they are the unit's
`constants` setting, beside the expression:

```yaml
sludge_split:
  kind: setpoint_splitter
  model: asm1
  output_port_flows: {waste: Qw + dQ*step(t - 30)}
  remainder_port: ras
  constants: {Qw: 385.0, dQ: 75.0}
```

A plant with a setpoint that varies in time works out its recycle streams
afresh at every step instead of reusing a map computed once per run, so it
solves somewhat more slowly than the same plant with constant setpoints. An
expression that reads only constants, not `t`, does not vary in time and keeps
the map.

## A feed from laboratory measurements

`characterize_influent` splits the aggregate measurements a laboratory reports
(total COD, TKN, ammonia, alkalinity, and optionally filtered COD) into the
ASM1 states, with the fractions in `InfluentFractions`. The nitrogen left
after ammonia, soluble organic N and the nitrogen of the biomass, endogenous
products and inert particulates (each at the model's own composition) goes to
`XND`, so `derived_TKN` of the states gives back the measured TKN; when ammonia
leaves too little for that, `XND` is set to zero with a warning.
`read_influent_csv`
reads a time series, and its `column_map=` names your file's own columns, so a
laboratory or SCADA export is read as it stands; aggregate columns are
fractionated row by row.

Measure the alkalinity rather than leave out or guess it. Nitrification uses
about 7 mg CaCO3 per mg of ammonia N, and several models, `asm1` among them, do
not slow down when it runs out: a negative alkalinity in a tank means that its
ammonia cannot be trusted ([Model catalogue](model_catalog.md#activated-sludge-asm-family)).

```python
from pathlib import Path
from aquakin.plant import characterize_influent, read_influent_csv

benchmark = aquakin.load_model("asm1", parameter_set="bsm")   # for BSM1, below
lab_feed = characterize_influent(benchmark, flow=18446.0, total_cod=420.0, tkn=40.0,
                                 ammonia=28.0, alkalinity=330.0, T=288.15)

Path("scada.csv").write_text(
    "hours,flow_m3h,COD_mgL,TKN_mgL,NH4_mgL,temp_C\n"
    "0,700,420,40,28,15\n6,900,480,44,31,15.5\n12,800,450,42,30,16\n24,700,420,40,28,15\n")
scada_feed = read_influent_csv(
    "scada.csv", model,
    column_map={"t": "hours", "Q": "flow_m3h", "T": "temp_C",
                "total_cod": "COD_mgL", "tkn": "TKN_mgL", "ammonia": "NH4_mgL"},
    units={"t": "h", "Q": "m3/h", "T": "degC"})
print(scada_feed.t, scada_feed.Q)
# [0.   0.25 0.5  1.  ] [16800. 21600. 19200. 16800.]
```

% invisible-code-block: python
%     assert f"{scada_feed.t} {scada_feed.Q}" == "[0.   0.25 0.5  1.  ] [16800. 21600. 19200. 16800.]"

Either is an influent like any other. A builder's plant takes it at its inlet,
and a plant of your own names the input port with `to=`:

```python
lab_plant = build_bsm1(benchmark)
lab_plant.add_influent("feed", lab_feed)            # the plant's inlet
settled = lab_plant.steady_state()
print(f"tank 5 ammonia: {lab_plant.named_state(settled.state)['tank5']['SNH']:.1f} g N/m³")
# tank 5 ammonia: 1.1 g N/m³

tank = aquakin.Plant("lab_tank", time_unit="d")
tank.add_unit(aquakin.CSTRUnit("tank", model, volume=1000.0, input_port_names=["in"],
                               conditions={"T": 293.15}))
tank.add_influent("feed", scada_feed, to="tank.in")
```

% invisible-code-block: python
%     assert lab_plant.check().ok and tank.check().ok
%     assert settled.converged
%     assert f"{lab_plant.named_state(settled.state)['tank5']['SNH']:.1f}" == "1.1"

```{warning}
Give BSM1 a feed with a temperature only on a model loaded with
`parameter_set="bsm"`, as above. The benchmark's rate constants hold at 15 °C,
and that model records it. `build_bsm1(load_model("asm1"))` runs the same
constants as if they held at 20 °C, so a feed at 15 °C slows them a second time:
this plant would lose most of its nitrification, without a warning.
```

In a flowsheet file, an influent can hold the measurements themselves, and the
plant characterizes them when it is built:

```yaml
units:
  feed:
    kind: influent
    model: asm1
    Q: 18446.0
    T: 288.15
    lab: {total_cod: 420.0, tkn: 40.0, ammonia: 28.0, alkalinity: 330.0}
    fractions: {f_xu: 0.13}   # optional: only the fractions that differ from the defaults
```

`lab:` takes the measurements `characterize_influent` takes, by the same names:
`total_cod` and `tkn` (g/m³) are required, and `ammonia`, `nox`, `alkalinity`
(mg CaCO3/L), `filtered_cod`, `flocculated_filtered_cod` and `soluble_inert_cod`
are optional. It is given instead of `composition` and `series`, and only for a
model with the ASM1 states. The file keeps what was measured, so a corrected
measurement is a one-line edit, and a plant whose influent was built with
`characterize_influent` is saved this way. In the flowsheet editor they are the
influent's **Lab** field and, under **More settings**, **Fractions**; an AI
assistant shows the states they give with its `characterize_influent` tool
before it writes the file.

% invisible-code-block: python
%     from aquakin.plant import CSTRUnit, Plant
%     works = Plant("lab_works", time_unit="d")
%     works.add_unit(CSTRUnit("tank", model, volume=1000.0, input_port_names=["in"], conditions={"T": 293.15}))
%     works.add_influent("feed", characterize_influent(model, flow=18446.0, total_cod=420.0, tkn=40.0,
%                                                      ammonia=28.0, alkalinity=330.0, T=288.15), to="tank.in")
%     saved = works.to_spec()["units"]["feed"]
%     assert saved["lab"] == {"total_cod": 420.0, "tkn": 40.0, "ammonia": 28.0, "alkalinity": 330.0}
%     assert saved["composition"] == {}

## Suspended solids in a feed

Some models carry their total suspended solids as a state of their own: `XTSS`
in `asm2d`, `asm2d_tud`, `asm2d_chemp` and `asm3_biop`, `XSS` in `asm3` and the
`asm3_2step` family. The effluent TSS is read from that state, so a feed that
names particulates **must name the state too**. Left out, it starts at zero
while the reactions take solids from it, and the effluent TSS comes out too low,
even negative. `plant.check()` compares every influent and every dosed reagent
with its particulates and prints the value the state should have:

```python
asm3 = aquakin.load_model("asm3")
feed = {"SS": 60.0, "SNH4": 25.0, "SALK": 0.007, "XI": 30.0, "XS": 120.0, "XH": 10.0}

def one_tank(feed):
    plant = aquakin.Plant("one_tank", time_unit="d")
    plant.add_unit(aquakin.CSTRUnit("tank", asm3, volume=1000.0, input_port_names=["in"],
                                    conditions={"T": 293.15}))
    plant.add_influent("feed", asm3.influent(feed, Q=3000.0), to="tank.in")
    return plant

for message in one_tank(feed).check().warnings:
    print(message)
# influent 'feed': XSS, the suspended solids of model 'asm3', is 0 g_TSS/m³ but its
# particulates make 121.5, so the effluent TSS reads too low and can go negative. Set XSS to
# 0.75*XI + 0.75*XS + 0.9*XH, plus any inorganic solids.

feed["XSS"] = 0.75*30.0 + 0.75*120.0 + 0.9*10.0    # 121.5
print(one_tank(feed).check().warnings)
# []
```

% invisible-code-block: python
%     without = {k: v for k, v in feed.items() if k != "XSS"}
%     (message,) = one_tank(without).check().warnings
%     assert "its particulates make 121.5," in message
%     assert "Set XSS to 0.75*XI + 0.75*XS + 0.9*XH, plus any inorganic solids." in message
%     assert one_tank(feed).check().warnings == []

The factors are the model's own (g TSS per unit of each particulate). A state
above that sum is not an error: the rest is inorganic solids. The effluent TSS
counts them; the sludge figures (MLSS, sludge production and age) weigh the
particulates and do not, so an evaluation's `notes` give both values where they
differ by more than 5 %. `a2o_influent` sets the state for you.

A model without such a state, such as `asm1`, estimates TSS from the
particulates that carry COD. If you add an inorganic particulate to one, no TSS
figure counts it, and `plant.check()` and the `notes` name it.

## Influent units

Influent data in other units are converted. Declare the units with `units=` on
`model.influent(...)`, `InfluentSeries` or `read_influent_csv`:

```python
feed = model.influent({"SS": 0.06}, Q=760.0, T=15.0,
                      units={"Q": "m3/h", "T": "degC", "SS": "kgCOD/m3"})
print(feed.Q[0], feed.T[0], feed.C[0, model.species_index["SS"]])
# 18240.0 288.15 60.0
```

% invisible-code-block: python
%     fed = (feed.Q[0], feed.T[0], feed.C[0, model.species_index["SS"]])
%     assert [round(float(v), 2) for v in fed] == [18240.0, 288.15, 60.0]

A wrong unit in the record itself is yours to catch: divide the mean flow and COD
by the population served (roughly 200 L and 100 g per person per day), and the
tanks' volume by the flow. The benchmark builders record the flow their pumps
are sized for as `plant.design_flow`, and a feed whose mean is more than 5 times
smaller or larger raises a `DesignFlowWarning`, in a solve and in
`plant.check().warnings`. A flowsheet file keeps it as `design_flow:`; set it on a
plant of your own to have the same check.

Time goes to the model's time unit, flow to m³ per that unit, temperature to
kelvin, and each species to the unit the model declares for it; `feed.units`
lists the converted units. Only the scale changes, so a unit that measures
something else (an amount in moles where the model has a mass, or g COD where it
has g N) raises, as does a unit that cannot be read. Where the model leaves a
unit undeclared the data are used as given. The BSM influent loaders declare
their units for you.
