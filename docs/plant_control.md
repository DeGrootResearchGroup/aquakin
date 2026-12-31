# Control loops

A controller is a unit of the plant: it senses a stream, and publishes a
signal that another unit reads as one of its settings, a tank as its kLa, a
dosing unit as its dose flow, a splitter as a pump's flow. This page writes
control laws as expressions, drives a recycle pump from a controller, puts
sensors and actuators with response times in a loop and replays logged signals; the
units themselves are on [Building a flowsheet](custom_flowsheets.md).

The Python blocks on this page continue from one another. They start from ASM1
and a constant feed of average BSM1 composition:

```python
import aquakin
import jax.numpy as jnp

model = aquakin.load_model("asm1")
bsm1_feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
             "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
t_eval = jnp.linspace(0.0, 10.0, 241)
```

## Control laws written as expressions

A `PIController` is the dissolved-oxygen loop the benchmarks use, and
`Aeration(do_setpoint=...)` wires one up for a tank. Any other stateless law (a
proportional loop on ammonia, a gain that changes with load, one signal
following another) is an `ExpressionController`: it publishes the value of its
`law` as a named signal, and a tank reads that signal as its kLa with
`Aeration(kla_signal=...)` (a dosing unit as its dose flow with
`flow_signal=`):

```python
from aquakin.plant import ExpressionController

ctl = aquakin.Plant("nh4_control", time_unit="d")
ctl.add_unit(aquakin.CSTRUnit("anoxic", model, volume=1000.0,
                              input_port_names=["in"], conditions={"T": 293.15}))
ctl.add_unit(aquakin.CSTRUnit("aerobic", model, volume=1333.0,
                              input_port_names=["in"], conditions={"T": 293.15},
                              aeration=aquakin.Aeration(kla_signal="kla_aerobic")))
ctl.add_unit(ExpressionController(
    "nh4_loop", model=model, signal_name="kla_aerobic",
    law="clip(offset + Kp*([SNH] - sp), 0, 240)",
    constants={"Kp": 5.0, "sp": 25.0, "offset": 120.0},
))
ctl.add_influent("feed", model.influent(bsm1_feed, Q=18446.0, T=288.15), to="anoxic.in")
ctl.connect("anoxic.out", "aerobic.in")
ctl.connect("aerobic.out", "nh4_loop.measured")   # the stream the law reads

ctl_sol = ctl.solve(t_span=(0.0, 10.0), t_eval=t_eval)
snh = ctl.stream(ctl_sol, "aerobic.out").C_named("SNH")[-1]
kla = ctl.signals_at(10.0, ctl_sol.state[-1])["kla_aerobic"]
print(f"SNH {float(snh):.1f} g N/m³, kLa {float(kla):.0f} 1/d")
# SNH 32.4 g N/m³, kLa 157 1/d
```

% invisible-code-block: python
%     assert f"SNH {float(snh):.1f} g N/m³, kLa {float(kla):.0f} 1/d" == "SNH 32.4 g N/m³, kLa 157 1/d"

A law reads the sensed stream's species in brackets (`[SNH]`), its measured
channels by name (`TSS`, `COD`, `TN`, `TKN`, `NOx`, `TP`, whose weights follow
the run's composition parameters), its `constants`, the plant clock `t`, and
the functions of an expression of time (`clip`, `step`, `min`, `max`, `exp`,
...). Limits are written into the law with `clip`; there is no `if`. Any other
name is a signal another unit publishes, so one law can build on another:
`ExpressionController("tank4_follow", signal_name="kla_tank4",
law="0.5*kla_aerobic")` senses nothing and follows the loop above. The plant
computes each controller after the ones it reads, and refuses a cycle. The
signals are computed from the units' states before the streams are, so a law
cannot read the sensed stream's flow, and a controller senses only what a
unit's state sets: a reactor's outlets, or a Takács settler's effluent solubles
with `soluble_holdup=True` (one wired to a mixer is refused; a
[sensor](#sensors-and-actuators) can measure any stream). The DO loop of
`Aeration(do_setpoint=...)` senses its tank unless `sensor=` names another unit
or an outlet, `"settler.overflow"`, as a feedback `DosingUnit`'s `sensor=` does.
The constants are fixed numbers, not plant parameters, so they are not calibrated.

A controller's output is the clean-water kLa, the quantity the blowers deliver,
as a fixed `kla` is. The tank's `Aeration(alpha=...)` and, with
`temperature_correction=True`, its `kla_theta` correction scale it into the kLa
the tank's mass balance applies, and the gases it strips follow that kLa. So a
fouled tank (`alpha` below 1) under DO control asks its controller for more,
and reaches `kla_max` sooner. `signals_at` reports the controller's output, the
clean-water kLa.

The loop's tuning and bounds you leave unset are the BSM2 DO loop's, stated per
day (`Kp` 25, `Ti` 0.002 d, `Tt` 0.001 d, `kla_offset` 120 and `kla_max` 360 per
day) and given on the plant's clock: on an hour clock `kla_max` is 15 per hour.
A value you give is on the plant's clock, like every unit setting, and a saved
flowsheet holds the number the plant ran with. A feedback `DosingUnit`'s PI
defaults, the headspace digester's `kla` and `k_p` and a settling model's
`remix_rate` are read the same way.

A feedback `DosingUnit`'s `Kp` is negative for a reagent that lowers what is
measured (carbon for nitrate, iron for phosphate) and positive, the default, for
one that raises it (alkalinity). With the wrong sign the dose stays at a limit.

## A pump a controller drives

A `SetpointSplitter` pumps a fixed flow out of each port of `output_port_flows`;
a port of `flow_signals` instead pumps the flow a signal gives, in m³/d on the
plant's clock (a negative signal pumps nothing). The remainder port takes the
rest, as before. BSM1's nitrate loop is one: a `PIController` holds the anoxic
tank's nitrate at 1 g N/m³ by moving the internal recycle, between no flow and
five times the average inflow (its `out_min` and `out_max` are the pump's range):

```python
from aquakin.plant import IdealClarifier, PIController, SetpointSplitter

loop = aquakin.Plant("nitrate_loop", time_unit="d")
loop.add_unit(aquakin.CSTRUnit("anoxic", model, volume=2000.0,
                               input_port_names=["feed", "ras", "nitrate"],
                               conditions={"T": 288.15}))
loop.add_unit(aquakin.CSTRUnit("aerobic", model, volume=4000.0,
                               input_port_names=["in"], conditions={"T": 288.15},
                               aeration=aquakin.Aeration(kla=240.0)))
loop.add_unit(SetpointSplitter("aerobic_split", model, {}, remainder_port="to_clarifier",
                               flow_signals={"nitrate": "Qa"}))    # the pump follows Qa
loop.add_unit(IdealClarifier("clarifier", model, underflow_Q=18846.0))
loop.add_unit(SetpointSplitter("sludge_split", model, {"ras": 18446.0},
                               remainder_port="was"))
loop.add_unit(PIController("nitrate_ctrl", model, measured_species="SNO", setpoint=1.0,
                           Kp=10000.0, Ti=0.025, Tt=0.015, offset=55338.0,
                           out_min=0.0, out_max=92230.0, signal_name="Qa"))
loop.add_influent("feed", model.influent(bsm1_feed, Q=18446.0), to="anoxic.feed")
loop.connect("anoxic", "aerobic")
loop.connect("aerobic", "aerobic_split")
loop.connect("aerobic_split.to_clarifier", "clarifier")
loop.connect("aerobic_split.nitrate", "anoxic.nitrate")
loop.connect("clarifier.underflow", "sludge_split")
loop.connect("sludge_split.ras", "anoxic.ras")
loop.connect("anoxic.out", "nitrate_ctrl.measured")     # the sensor

loop_ss = loop.steady_state()
sno = loop.states_by_unit(loop_ss.state)["anoxic"][model.species_index["SNO"]]
qa = loop.signals_at(0.0, loop_ss.state)["Qa"]
print(f"anoxic SNO {float(sno):.2f} g N/m³, Qa {float(qa):.0f} m³/d")
# anoxic SNO 1.00 g N/m³, Qa 3097 m³/d
```

% invisible-code-block: python
%     assert f"anoxic SNO {float(sno):.2f} g N/m³, Qa {float(qa):.0f} m³/d" == "anoxic SNO 1.00 g N/m³, Qa 3097 m³/d"

The recycle flows are solved exactly at every step with the signal the
controller gives at that state, so the flows balance round every loop. A pump
flow that follows a signal is a flow of the plant, not one of its parameters:
the controller's `setpoint`, gains and limits are the parameters
(`"nitrate_ctrl.setpoint"`), and a gradient with respect to them runs through
the pump. In a flowsheet file the setting is written as it is given,
`flow_signals: {nitrate: Qa}`.

## Sensors and actuators

A real instrument does not read the value it measures at once. A `Sensor`
passes it through `order` first-order lags in series, each with time constant
`tau` on the plant's clock, clips the last to the instrument's range
(`out_min`, `out_max`) and publishes it as a signal. It measures a species or a
measured channel (`TSS`, `NOx`, ...) of the stream on its `measured` port, and
since it reads that stream as the plant computes it, any stream will do: a
mixer's outlet, a settler's effluent. A loop whose `sensor=` names a sensor
controls the sensor's reading. Here the DO loop of an aerated tank reads a
probe of the BSM1 report's class A, two lags reaching 90 % of a step in one
minute, over 0 to 10 g/m³:

```python
from aquakin.plant import Sensor

probe = aquakin.Plant("do_probe", time_unit="d")
probe.add_unit(aquakin.CSTRUnit("aerobic", model, volume=1333.0,
                                input_port_names=["in"], conditions={"T": 293.15},
                                aeration=aquakin.Aeration(do_setpoint=2.0, sensor="do_sensor")))
probe.add_unit(Sensor("do_sensor", model=model, measured="SO", signal_name="SO_meas",
                      tau=1.0 / 1440.0 / 3.89, order=2, out_min=0.0, out_max=10.0))
probe.add_influent("feed", model.influent(bsm1_feed, Q=18446.0, T=293.15), to="aerobic.in")
probe.connect("aerobic.out", "do_sensor.measured")

probe_sol = probe.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 49))
so = probe.stream(probe_sol, "aerobic.out").C_named("SO")[-1]
reading = probe.signals_at(2.0, probe_sol.state[-1])["SO_meas"]
print(f"SO {float(so):.2f} g/m³, read as {float(reading):.2f}")
# SO 2.00 g/m³, read as 2.00
```

% invisible-code-block: python
%     assert f"SO {float(so):.2f} g/m³, read as {float(reading):.2f}" == "SO 2.00 g/m³, read as 2.00"

At a steady state a lagged reading equals the value it measures, so a sensor
changes how a loop moves, not where it settles. Its state, `"lag_1"` to
`"lag_<order>"`, starts at zero: start a dynamic run from a steady state, or
seed it with `plant.initial_state(overrides=...)`. `tau` is the plant parameter
`"do_sensor.tau"`, and a gradient runs through it.

A sensor adds measurement noise when given a `NoiseRecord` of samples
`(t, value)`: times on the plant's clock, values in the reading's units. It is
interpolated linearly, added to the last lag and clipped to the range with it,
as the benchmark sensors add theirs. Its reading then depends on the time:

```python
from aquakin.plant import NoiseRecord

noisy = Sensor("do_noisy", model=model, measured="SO", signal_name="SO_noisy",
               tau=1.0 / 1440.0 / 3.89, order=2, out_min=0.0, out_max=10.0,
               noise=NoiseRecord([0.0, 2.0], [0.0, 0.5]))
lags = jnp.array([2.0, 2.0])
print([round(float(noisy.reading(t, lags)), 2) for t in (0.0, 1.0, 2.0)])
# [2.0, 2.25, 2.5]
```

% invisible-code-block: python
%     assert [round(float(noisy.reading(t, lags)), 2) for t in (0.0, 1.0, 2.0)] == [2.0, 2.25, 2.5]

Beyond its last sample a record holds its last value, so give one that covers
the run. `read_noise_record` reads one from a table with the columns `t` and
`value`, and a saved flowsheet keeps it as such a table in `data/` beside the
spec. A record's times are on the plant's clock unless it states their unit:
`NoiseRecord(t, value, time_unit="min")`, or a header `t [min]` in its table,
which the plant converts to its own clock when it is built (and refuses on a
plant with no `time_unit`). The values take no unit: they are in the units of
the reading they are added to. aquakin ships no noise record: the benchmark's own noise file is
distributed with its reference implementation.

A `PIController` reads a sensor with `measured_signal=` in place of a model and
a species, `PIController("pi", None, None, measured_signal="SO_meas", ...)`,
and an `ExpressionController` law by the signal's name. A sensor given
`measured_signal=` instead of `measured=` lags a signal rather than a stream:
an actuator, such as a blower that takes a few minutes to reach the kLa its
controller asks for, read by the tank with `Aeration(kla_signal=...)`.

A sensor or a controller that measures a channel (`"TKN"`, `"COD"`) weighs the
species with the contents of the model its tank runs, also after a changed copy
of that model is assigned to the tank. One behind a unit conversion (its model
in kg/m³, the tank's in g/m³), or given a model of its own, uses its own model's
contents: assign it a changed copy too.

## Logged signals

A plant logs its control signals: the kLa or air flow a DO loop sets, a recycle
pump's flow, a dose. To run a model under the plant's real operation, take the
controllers out and let each actuator follow its record. A `RecordedSignal`
publishes a `SignalRecord` of samples `(t, value)` on the plant's clock as a
signal, which an actuator reads by name as it reads a controller's output
(`Aeration(kla_signal=...)`, a splitter's `flow_signals`). Like a noise record,
it is interpolated linearly, holds its end values beyond its samples, and
may state the unit of its times (`time_unit=`, or `t [min]` in its table):

```python
from aquakin.plant import RecordedSignal, SignalRecord

logged = aquakin.Plant("logged_air", time_unit="d")
logged.add_unit(aquakin.CSTRUnit("aerobic", model, volume=1333.0,
                                 input_port_names=["in"], conditions={"T": 293.15},
                                 aeration=aquakin.Aeration(kla_signal="kla_log")))
logged.add_unit(RecordedSignal("air_log", signal_name="kla_log",
                               record=SignalRecord([0.0, 0.5, 1.0], [120.0, 240.0, 180.0])))
logged.add_influent("feed", model.influent(bsm1_feed, Q=18446.0, T=293.15), to="aerobic.in")

logged_sol = logged.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 5))
print([round(float(logged.signals_at(t, y)["kla_log"])) for t, y in zip(logged_sol.t, logged_sol.state)])
# [120, 180, 240, 210, 180]
```

% invisible-code-block: python
%     assert [round(float(logged.signals_at(t, y)["kla_log"])) for t, y in zip(logged_sol.t, logged_sol.state)] == [120, 180, 240, 210, 180]

`read_signal_record` reads a record from a table with the columns `t` and
`value` (a plant's log exported to CSV), and a saved flowsheet keeps it as such
a table in `data/` beside the spec, its content part of the spec's fingerprint.
The record is a known input, not a plant parameter.

## BSM1 under its default control

`build_bsm1_closed_loop` builds BSM1 with the two loops the benchmark defines:
the dissolved oxygen in tank 5 held at 2 g/m³ on kLa₅
(`bsm1_do_aeration`), and the nitrate in tank 2 held at 1 g N/m³ on the
internal recycle, both with the published tuning, offsets and limits. The
sensors and actuators are ideal. It takes every option of `build_bsm1`:

```python
from aquakin.plant.bsm import build_bsm1_closed_loop

bsm1 = build_bsm1_closed_loop(model, settler_interface_flux="takacs")
bsm1.add_influent("feed", model.influent(bsm1_feed, Q=18446.0), to=bsm1.influent_endpoint)
gains = {name: float(bsm1.parameter_values()[bsm1.parameter_index(name)])
         for name in ("nitrate_control.Kp", "tank5_aeration.Kp")}
print(gains)
# {'nitrate_control.Kp': 10000.0, 'tank5_aeration.Kp': 25.0}
```

% invisible-code-block: python
%     assert gains == {"nitrate_control.Kp": 10000.0, "tank5_aeration.Kp": 25.0}

To change the oxygen setpoint, pass the tank's aeration:

```python
from aquakin.plant.bsm import bsm1_do_aeration

low_do = build_bsm1_closed_loop(model, aeration={"tank5": bsm1_do_aeration(do_setpoint=1.0)})
print(float(low_do.parameter_values()[low_do.parameter_index("tank5_aeration.setpoint")]))
# 1.0
```

% invisible-code-block: python
%     assert float(low_do.parameter_values()[low_do.parameter_index("tank5_aeration.setpoint")]) == 1.0

By default it runs the benchmark's kinetic parameters (the 15 °C ASM1 set, which
`aquakin.plant.bsm.bsm2.BSM2_ASM1_PARAMETERS` holds). Its steady state is the
closed-loop one the BSM1 report tabulates, to five significant figures, with
the internal recycle at 16 486 m³/d (`bsm1.signals_at(0.0, state, params)["bsm1_Qa"]`).
For a model whose oxygen is not `SO`, pass the aeration and what the nitrate
loop holds. ASM1's `SNO` is nitrite plus nitrate, so for a model that splits
them the benchmark's loop is the measurement channel `NOx`:
`build_bsm1_closed_loop(model, nitrate_species="NOx", aeration={"tank5": bsm1_do_aeration(species="SO2")})`
(`"SNO3"` holds nitrate alone). A `PIController` or a `DosingUnit` takes a
channel as its `measured_species` in the same way.

The benchmark's published dynamic runs use realistic instruments, and
`sensors="benchmark"` builds them: a class A DO sensor in tank 5 (two lags,
T90 of 1 min, 0 to 10 g/m³), a class B0 nitrate sensor in tank 2 (eight lags,
T90 of 10 min, 0 to 20 g N/m³) and the kLa₅ actuator (two lags, T90 of 4 min)
between the DO controller and tank 5. They are `Sensor` units of the plant,
`"do_sensor"`, `"nitrate_sensor"` and `"kla5_actuator"`, so the steady state is
the same and only the dynamics change. `noise={"do": record, "nitrate": record}`
takes the benchmark's unit-variance noise as `NoiseRecord`s and scales each to
2.5 % of its sensor's range:

```python
instrumented = build_bsm1_closed_loop(model, use_takacs=False, sensors="benchmark")
print(instrumented.units["nitrate_sensor"].order, instrumented.units["kla5_actuator"].signal_name)
# 8 bsm1_kla5
```

% invisible-code-block: python
%     assert (instrumented.units["nitrate_sensor"].order, instrumented.units["kla5_actuator"].signal_name) == (8, "bsm1_kla5")
