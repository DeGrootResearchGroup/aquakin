# Activated-sludge tanks of several zones

An activated-sludge basin is usually one tank divided into zones: anoxic zones
at the front, aerated zones after them, and a pump that returns nitrified mixed
liquor from the end of the tank to the first anoxic zone. An
`ActivatedSludgeTank` describes such a basin as one unit: the zones in flow
order, each with its volume and whether it is aerated, and the internal
recycle. It is the unit to reach for instead of placing and wiring one CSTR per
zone, in Python and in the [flowsheet editor](plant_files.md#the-flowsheet-editor).

The example on this page uses ASM1 and a constant feed of average BSM1
composition:

```python
import aquakin
import jax.numpy as jnp
from aquakin.plant import ActivatedSludgeTank, SetpointSplitter, TakacsClarifier, TankZone

model = aquakin.load_model("asm1")
bsm1_feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
             "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
```

## Zones and aeration

Each zone is a `TankZone`: a name, a volume (m³), and `aerated=True` for an
aerated zone. An aerated zone takes the tank's `aeration` (an
[`Aeration`](api.md), as for a CSTR), or its own open-loop `kla` or
dissolved-oxygen `do_setpoint` in place of the tank's mode. The tank's
`aeration` also carries what every aerated zone shares: `alpha`, `do_sat`, the
PI tuning, stripped gases. An unaerated zone is anoxic, or anaerobic when no
nitrate reaches it.

```python
basin = ActivatedSludgeTank(
    "basin", model,
    zones=[
        TankZone("anox1", 1000.0),
        TankZone("anox2", 1000.0),
        TankZone("aer1", 1333.0, aerated=True),
        TankZone("aer2", 1333.0, aerated=True),
        TankZone("aer3", 1333.0, aerated=True, kla=84.0),   # less air at the end
    ],
    input_port_names=["feed", "ras"],
    conditions={"T": 288.15},
    aeration=aquakin.Aeration(kla=240.0),
    internal_recycle=55338.0,          # m³/d from aer3 back to anox1
)
```

`internal_recycle` is the pumped flow from the last zone back to
`internal_recycle_to` (the first zone unless it names another). It is a number
or an expression of time, like a splitter's setpoint.

## In a plant

The tank is wired by its own ports: `input_port_names` (default `["in"]`) all
feed the first zone, and `out` is the last zone's outflow less the internal
recycle. This is the BSM1 activated-sludge line with one tank in place of five
CSTRs, a nitrate recycle splitter and a mixer:

```python
plant = aquakin.Plant("tank_line", time_unit="d")
plant.add_unit(basin)
plant.add_unit(TakacsClarifier("clarifier", model, area=1500.0, height=4.0,
                               underflow_Q=18831.0))
plant.add_unit(SetpointSplitter("sludge_split", model, {"ras": 18446.0},
                                remainder_port="was"))
plant.add_influent("feed", model.influent(bsm1_feed, Q=18446.0), to="basin.feed")
plant.connect("basin.out", "clarifier")
plant.connect("clarifier.underflow", "sludge_split")
plant.connect("sludge_split.ras", "basin.ras")
plant.effluent_endpoint = "clarifier.overflow"
plant.register_stream("effluent", "clarifier.overflow")
plant.register_stream("wastage", "sludge_split.was")
print(plant.list_units())
# ['basin_anox1', 'basin_anox2', 'basin_aer1', 'basin_aer2', 'basin_aer3', 'basin_recycle', 'clarifier', 'sludge_split']
```

% invisible-code-block: python
%     assert plant.check().ok

Each zone is a CSTR of the plant named `<tank>_<zone>`, and the internal
recycle is the pump `<tank>_recycle`. Read results, sensors and parameters by
those names: the oxygen of the last zone, its kLa as the parameter
`"basin_aer3.kla"`, the recycle flow as `"basin_recycle.internal_recycle"`.

```python
ss = plant.steady_state()
zones = plant.states_by_unit(ss.state)
so = model.species.index("SO")
sno = model.species.index("SNO")
for zone in ("anox1", "aer1", "aer3"):
    c = zones[f"basin_{zone}"]
    print(f"{zone}: SO {float(c[so]):.2f}, SNO {float(c[sno]):.1f} g/m³")
# anox1: SO 0.00, SNO 7.3 g/m³
# aer1: SO 1.27, SNO 8.6 g/m³
# aer3: SO 0.35, SNO 12.3 g/m³
```

% invisible-code-block: python
%     out = [f"{float(zones[f'basin_{z}'][so]):.2f} {float(zones[f'basin_{z}'][sno]):.1f}"
%            for z in ("anox1", "aer1", "aer3")]
%     assert out == ["0.00 7.3", "1.27 8.6", "0.35 12.3"]

A zone holding a dissolved-oxygen setpoint gets its own PI controller,
`<tank>_<zone>_aeration`, as a CSTR does; give the tank's `aeration` a
`controller` id to drive every aerated zone from one controller instead.

## In a flowsheet file

A spec writes the tank as one unit, and the editor draws it as one node, with
the zones as a table in its form:

```python
spec = plant.to_spec()
print(spec["units"]["basin"]["zones"][4])
# {'name': 'aer3', 'volume': 1333.0, 'aerated': True, 'kla': 84.0, 'do_setpoint': None}
print(spec["connections"][:2])
# ['feed.out -> basin.feed', 'basin.out -> clarifier.inlet']
```

% invisible-code-block: python
%     assert spec["units"]["basin"]["zones"][4] == {"name": "aer3", "volume": 1333.0, "aerated": True, "kla": 84.0, "do_setpoint": None}
%     assert spec["connections"][:2] == ["feed.out -> basin.feed", "basin.out -> clarifier.inlet"]
%     assert aquakin.Plant.from_spec(spec).to_spec() == spec

Its entry in the file:

```yaml
basin:
  kind: activated_sludge_tank
  model: asm1
  zones:
    - {name: anox1, volume: 1000.0, aerated: false, kla: null, do_setpoint: null}
    - {name: aer1, volume: 1333.0, aerated: true, kla: null, do_setpoint: null}
  input_port_names: [feed, ras]
  conditions: {T: 288.15}
  aeration: {kla: 240.0}
  internal_recycle: 55338.0
  internal_recycle_to: null
  output_port: out
```

Name the tank's own port wherever a stream is named: `plant.stream(sol,
"basin.out")`, an observable of `plant.calibrate` or a sensor set, and a study's
`streams:` and `observables:` all read `basin.out`.

A spec wires a tank only through its ports. A connection drawn in Python to a
zone inside the tank (from `basin_anox1.out`, say) cannot be written, and
`to_spec` refuses it by name. Every inflow of the tank enters its first zone,
so a basin fed at several zones (step feed) is built from separate CSTRs.
