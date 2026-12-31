# Building a flowsheet

The benchmark builders on [Plant-wide simulation](plants.md) are convenience
wrappers over the general `Plant` API. This page assembles plants of your own:
the units, their wiring and time unit, events, and each of the unit operations
the plant library provides.

The Python blocks on this page continue from one another. They start from ASM1
and a constant feed of average BSM1 composition:

```python
import aquakin
import jax.numpy as jnp

model = aquakin.load_model("asm1")
bsm1_feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
             "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
```

## A first flowsheet

To assemble your own flowsheet, create a plant with its time unit, add the units (in any
order: recycles are found automatically), wire the influents and connections, and solve.
The flowsheet is built in a function here because later sections extend copies of it:

```python
def two_tanks(name):
    plant = aquakin.Plant(name, time_unit="d")
    plant.add_unit(aquakin.CSTRUnit("anoxic", model, volume=1000.0,
                                    input_port_names=["in"], conditions={"T": 293.15}))
    plant.add_unit(aquakin.CSTRUnit("aerobic", model, volume=1333.0,
                                    input_port_names=["in"], conditions={"T": 293.15},
                                    aeration=aquakin.Aeration(kla=240.0)))
    plant.add_influent("feed", model.influent(bsm1_feed, Q=18446.0, T=288.15),
                       to="anoxic.in")           # wire the feed to the first tank's inlet
    plant.connect("anoxic.out", "aerobic.in")    # unit to unit, as "unit.port"
    return plant

plant = two_tanks("my_plant")
t_eval = jnp.linspace(0.0, 10.0, 241)
sol = plant.solve(t_span=(0.0, 10.0), t_eval=t_eval)
print("effluent SNH:", round(float(plant.stream(sol, "aerobic.out").C_named("SNH")[-1]), 1))
# effluent SNH: 32.4
```

With no clarifier to hold the sludge, the biomass washes out of these two tanks, so
there is no nitrification and the effluent ammonia ends up above the feed's (organic
nitrogen is still released); [An activated-sludge line](#an-activated-sludge-line) adds
the clarifier and the sludge recycles. A plant can still be extended after it has been
solved: units, connections and influents added later are used by the next solve and by
`plant.stream`. A solution from before the change keeps the old layout, so solve again
before reading streams from the extended plant.

### The plant's time unit

`time_unit=` sets the plant's clock. `t_span` and `t_eval` are in it, flows are
in m³ per that unit, and so is every unit setting that contains a time: an
aeration `kla`, a primary clarifier's filter time constant `t_m`, an SBR's phase
lengths, a controller's integral time. Everything that comes with its own time
unit is converted to the clock before the solve: each kinetic model's rates (a
model whose rate constants are per second can run beside one that is per day,
and the model's parameters stay in their own units), each influent's times and
flows, and the constants built into the unit operations (the UV reactor's
exposure time in seconds, the primary clarifier's removal correlation in
minutes, the default BSM settling velocities in m/d).

The BSM1, BSM2 and A²O builders use days. A plant created without `time_unit`
still works: it takes the time unit its models share with a `FutureWarning`,
and raises `UnitsError` if the models disagree. `time_unit` will be required in
a future release.

### Pumps, doses and switches: events

Discontinuous operations are **events**, exactly as on a single reactor (see
[Reactors](reactors.md#events-pumps-dosing-phase-switches)): `at_times=` fires
at known times and keeps `jax.grad` finite, `cond_fn=` fires when a condition
crosses zero. On a plant the state passed to `cond_fn` and `apply` is the flat
plant state; find an entry from `plant.state_names()`, which lists each unit's
entries in state order. SBR phase switches are added automatically.

```python
names = plant.state_names()
flat = [(unit, entry) for unit, entries in names.items() for entry in entries]
i_ss = flat.index(("anoxic", "SS"))

slug = aquakin.Event(at_times=[5.0], apply=lambda t, y, p: y.at[i_ss].add(50.0),
                     name="slug")
sol_ev = plant.solve(t_span=(0.0, 10.0), t_eval=t_eval, events=[slug])
print(sol_ev.events_log)
# [(5.0, 'slug')]
```

% invisible-code-block: python
%     assert round(float(plant.stream(sol, "aerobic.out").C_named("SNH")[-1]), 1) == 32.4
%     assert sol_ev.events_log == [(5.0, "slug")]

This flattening holds while every unit's states are contiguous; under the heat-balance
temperature model (below) the temperatures sit at the end of the flat vector instead.

## An activated-sludge line

An activated-sludge line holds its biomass with a secondary clarifier and two
recycles: the return activated sludge (RAS) from the clarifier underflow back to
the head of the line, and the waste activated sludge (WAS), the rest of the
underflow, which leaves the plant and sets the sludge age. This one has an
anoxic tank, an aerated tank, and a nitrate recycle from the end of the aerated
tank back to the anoxic one, the layout of BSM1 with one tank per zone.

### Ports

Every unit has named **input ports** and **output ports**, and a connection
always runs from an output port to an input port, written `"unit.port"`:

| Unit | Input ports | Output ports |
|---|---|---|
| `CSTRUnit` | the names in `input_port_names` (all inflows mix in the tank) | `out` |
| `MixerUnit` | the names in `input_port_names` | `out` |
| `SetpointSplitter` | `in` | a port per key of the flows it pumps, and `remainder_port`, which takes the rest |
| `RatioSplitter` | `in` | a port per key of its fractions |
| `TakacsClarifier`, `IdealClarifier` | `inlet` | `overflow` (the clarified effluent), `underflow` (the thickened sludge) |

A tank with several inflows does not need a mixer in front of it: give it one
input port per inflow. Other units name their ports in their
[API reference](api.md) entry, and `plant.list_ports(unit)` (outputs) and
`plant.list_ports(unit, role="input")` list them on a built plant.

`plant.connect(source, dest)` may leave out the port of a unit that has only
one port in that role, so `plant.connect("anoxic", "aerobic")` means
`"anoxic.out"` to `"aerobic.in"`. An influent is not a unit: it is wired by
`plant.add_influent(name, series, to="unit.port")` and taken away, with its
wiring, by `plant.remove_influent(name)` to wire another in its place: a solve
refuses a port nothing feeds. Recycles need no marking
and no initial guess; the plant finds them from the connections. A recycle loop
must let some of its flow leave: one whose every exit returns to it is refused
with a `WiringError` naming its units when the plant is solved.

### Flows

The clarifier's `underflow_Q` is the pumped underflow, the RAS plus the WAS flow; the
overflow is whatever is left of its inflow. The `sludge_split` splitter returns a fixed
RAS flow and wastes the rest of the underflow, here 400 m³/d. The nitrate recycle is a
pumped flow of the `aerobic_split` splitter in the same way:

```python
from aquakin.plant import SetpointSplitter, TakacsClarifier

def as_line(name):
    line = aquakin.Plant(name, time_unit="d")
    line.add_unit(aquakin.CSTRUnit("anoxic", model, volume=2000.0,
                                   input_port_names=["feed", "ras", "nitrate"],
                                   conditions={"T": 288.15}))
    line.add_unit(aquakin.CSTRUnit("aerobic", model, volume=4000.0,
                                   input_port_names=["in"], conditions={"T": 288.15},
                                   aeration=aquakin.Aeration(kla=240.0)))
    line.add_unit(SetpointSplitter("aerobic_split", model, {"nitrate": 55000.0},
                                   remainder_port="to_clarifier"))
    line.add_unit(TakacsClarifier("clarifier", model, area=1500.0, height=4.0,
                                  underflow_Q=18846.0))      # RAS + WAS, m³/d
    line.add_unit(SetpointSplitter("sludge_split", model, {"ras": 18446.0},
                                   remainder_port="was"))
    line.add_influent("feed", model.influent(bsm1_feed, Q=18446.0), to="anoxic.feed")
    line.connect("anoxic", "aerobic")
    line.connect("aerobic", "aerobic_split")
    line.connect("aerobic_split.to_clarifier", "clarifier")
    line.connect("aerobic_split.nitrate", "anoxic.nitrate")     # nitrate recycle
    line.connect("clarifier.underflow", "sludge_split")
    line.connect("sludge_split.ras", "anoxic.ras")              # RAS
    line.effluent_endpoint = "clarifier.overflow"
    line.register_stream("effluent", "clarifier.overflow")
    line.register_stream("wastage", "sludge_split.was")
    return line

line = as_line("as_line")
print(line.list_ports("clarifier"))
# ['clarifier.overflow', 'clarifier.underflow']
print(line.check().summary())
```

% invisible-code-block: python
%     assert line.list_ports("clarifier") == ["clarifier.overflow", "clarifier.underflow"]
%     assert line.check().ok
%     assert sorted(line.check().recycles) == ["aerobic_split.nitrate", "sludge_split.ras"]

`plant.check()` lists the recycles it found and the outputs nothing consumes:
the effluent and the WAS, which leave the plant. `effluent_endpoint` and
`register_stream` give the plant's streams the names the reporting tools look
for: `plant.stream(sol, "effluent")`, `plant.effluent_stream(sol)` and
`plant.sludge_age(sol)`, which finds the effluent and the wastage by them.

### Solving it

Find the steady state, then run a day from it and read the effluent and the sludge age:

```python
line_ss = line.steady_state()
line_sol = line.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 25),
                      y0=line_ss.state)
eff = line_sol.stream("effluent")
print(f"effluent SNH {float(eff.C_named('SNH')[-1]):.1f}, "
      f"SNO {float(eff.C_named('SNO')[-1]):.1f} g N/m³")
print(f"SRT {line.sludge_age(line_sol).SRT:.1f} d")
# effluent SNH 1.5, SNO 16.9 g N/m³
# SRT 8.8 d
```

% invisible-code-block: python
%     assert f"{float(eff.C_named('SNH')[-1]):.1f} {float(eff.C_named('SNO')[-1]):.1f}" == "1.5 16.9"
%     assert f"{line.sludge_age(line_sol).SRT:.1f}" == "8.8"

The steady state is found algebraically, as described in
[Steady state, faster](plants.md#steady-state-faster); how to read the solution
is in [Reading a plant solution](plants.md#reading-a-plant-solution).

### Changing it after a solve

Assign a unit's setting or an influent's `Q`, `C` or `T`, or add a unit, at any time: the
next solve uses it. A solution keeps the plant it was solved on (`sol.plant`), so it reads the same:

```python
before = line.sludge_age(line_sol).SRT
line.units["aerobic"].volume *= 2
print(line.sludge_age(line_sol).SRT == before)
# True
line.units["aerobic"].volume /= 2
```

% invisible-code-block: python
%     assert line.sludge_age(line_sol).SRT == before

An influent's arrays are read-only: assign a new one (`series.Q = 2 * series.Q`).
An edit of the controller made from a tank's `aeration`, or of an `ActivatedSludgeTank`
after `add_unit`, is refused, saying where to make it. But if a later plant takes the tank
first, the edit is lost to the earlier one: use a tank per plant. Two more are not seen:

- **A change inside a model, or an object of your own class,** that a unit holds.
  Assign a changed copy instead: the next solve uses it, or refuses one a connection or an
  instrument cannot read. Give it to every unit the water passes: a solve warns where a stream
  goes, untranslated, between two models that give its species different contents.
- **A `params` or `y0` vector you keep across an edit** that adds or reorders
  units. Build it again (`plant.parameter_values`, `plant.state_from_named`).

## Units that run different models

Each unit runs one kinetic model, and a stream carries the concentrations of
its source unit's model. A connection between units of different models passes
the stream through a **translator**, which maps one model's species onto the
other's. `aquakin.plant` ships these:

| Translator | Maps |
|---|---|
| `IdentityTranslator` | nothing: the two units share a model. Used by default. |
| `UnitScalingTranslator` | the same species, in the same order, some declared in different units (`kgCOD/m3` against `g/m3`). Inserted by `connect` and `add_influent` on their own. |
| `ASM1toADM1` | activated sludge (ASM1) into the anaerobic digester (ADM1): the BSM2 interface, conserving COD and nitrogen, with the inorganic carbon and alkalinity from a charge balance at the digester's pH |
| `ADM1toASM1` | the digester effluent back into the water line, with the alkalinity from a charge balance at the pH of the digested sludge, and at the temperature of the digester's feed |

Any other pair of models needs a translator passed to `connect` (or to
`add_influent`) as `translator=`; one of your own is a class with
`source_model`, `target_model` and a `translate(C_source, digester_pH=None)`
method that returns the target model's concentration vector (the
`StateTranslator` protocol, in the [API reference](api.md)). A sludge train
crosses to ADM1 at the digester and back after it:

```python
from aquakin.plant import ADM1DigesterUnit, ADM1toASM1, ASM1toADM1, IdealThickener

adm1 = aquakin.load_model("adm1")
sludge = aquakin.Plant("sludge_train", time_unit="d")
sludge.add_unit(IdealThickener("thickener", model, target_tss_percent=7.0))
sludge.add_unit(ADM1DigesterUnit("digester", adm1, volume=3400.0))
sludge.add_unit(aquakin.CSTRUnit("reject", model, volume=10.0, input_port_names=["in"],
                                 conditions={"T": 293.15}))
sludge.connect("thickener.underflow", "digester", translator=ASM1toADM1(model, adm1))
sludge.connect("digester", "reject", translator=ADM1toASM1(adm1, model))
```

Without the translator, `connect` raises a `ValueError` saying that the
connection crosses models.

The two interfaces read the nitrogen contents they carry across from the
connected models' parameters in the run: `N_aa`, `N_xc`, `N_bac` and `N_I` of
ADM1, and `i_XB` and `i_XP` of ASM1. A calibration or a sensitivity of one of
them moves the interface with the model, so nitrogen stays conserved. Keep
`i_XP` equal to `N_I` (in g N per g COD), since inerts cross with their COD
unchanged. A translator of your own reads its models' parameters by also defining
`translate_with_parameters(C_source, source_params, target_params, digester_pH=None)`
(the `ParameterizedTranslator` protocol). The full BSM2 sludge train is built this way by
`build_bsm2` ([BSM2](plants.md#bsm2)).

## Unit operations

The plant library provides these units, all importable from `aquakin.plant`.
Every one documents its settings in the [API reference](api.md).

| Unit | What it models |
|---|---|
| `CSTRUnit` | a completely mixed reactor running a kinetic model, with optional `Aeration` |
| `IFASUnit` / `MBBRUnit` | a mixed tank with a depth-resolved biofilm on carrier media |
| `SBRUnit` | a sequencing batch reactor with timed phases (`SBRPhase`) |
| `MBRUnit` | a membrane bioreactor |
| `ADM1DigesterUnit` | a continuously fed ADM1 digester with a gas headspace; its kinetics stay at their 35 °C values whatever `T` is |
| `HeadspaceDigesterUnit` | a digester whose gas headspace belongs to the unit, for any model that declares its dissolved gases (`gases:`) |
| `TakacsClarifier` | a layered secondary clarifier |
| `IdealClarifier` | a stateless ideal clarifier that sends a fixed fraction of the particulates to the underflow |
| `PrimaryClarifier` | a primary clarifier with a flow-dependent removal correlation |
| `IdealThickener` | an ideal solids separator: thickener or dewatering |
| `MixerUnit`, `RatioSplitter`, `SetpointSplitter`, `ThresholdSplitter` | joining and splitting streams |
| `StorageTank`, `HydraulicDelayUnit` | variable-volume storage with an overflow bypass (one that starts empty or nearly so keeps near its initial concentrations until about 0.01 % of its volume has come in), and a first-order hydraulic lag |
| `DosingUnit` | inline chemical dosing of a `Reagent` (fixed, feedback-controlled, or read from a signal) |
| `UVUnit`, `ChlorineContactUnit` | disinfection |
| `PIController` | a proportional-integral controller with anti-windup |
| `ExpressionController` | a stateless controller whose output is a law written as an expression |

The translators that join units of different models are listed in
[Units that run different models](#units-that-run-different-models), and the
builders that assemble whole plants from these units (BSM1, BSM2 and A²O) in
[Plant-wide simulation](plants.md#the-benchmark-plants).

### IFAS and MBBR tanks

An integrated fixed-film activated sludge (IFAS) or moving-bed biofilm reactor
(MBBR) tank is a mixed bulk coupled to a biofilm on carrier media, resolved over
`n_layers` layers between the bulk and the carrier wall. `MBBRUnit` is the same
class as `IFASUnit`. By default the attached biomass is a mature film held at
its initial inventory, while solubles diffuse and react through it. Unless
`biofilm_initial=` gives that inventory, the film starts as the model's default
composition scaled to a biofilm's density: `biofilm_density=` in the model's
units, or 1e4 g COD/m³ (10 kg COD/m³ on a model in kg) when that is unset. The density counts the attached solids that carry COD; the
others (ASM1's `XND` in g N, ASM2d's `XPP` in g P and its metal solids, a lumped
TSS state) are carried with the film but not counted. A model whose attached
solids declare no COD units has its density summed in their own units, with a
warning: declare them in g_COD/m3, or give `biofilm_density` in their units.

```python
from aquakin.plant import MBBRUnit

mbbr = MBBRUnit("mbbr", model, volume=500.0, input_port_names=["in"],
                specific_surface_area=500.0, fill_fraction=0.5,   # biofilm area 250 m²/m³
                biofilm_thickness=2e-4, n_layers=8,
                conditions={"T": 293.15}, aeration=aquakin.Aeration(kla=240.0))
mbbr_plant = aquakin.Plant("mbbr_demo", time_unit="d")
mbbr_plant.add_unit(mbbr)
mbbr_plant.add_influent("feed", model.influent(
    {"SS": 60.0, "SNH": 25.0, "SO": 2.0, "SALK": 7.0}, Q=2000.0), to="mbbr.in")

mbbr_ss = mbbr_plant.run_to_steady_state(criterion="scaled_residual")
worst = mbbr.layer_resolution(mbbr_plant.states_by_unit(mbbr_ss.state)["mbbr"])
print(round(max(worst.values()), 3))
# 0.36
```

% invisible-code-block: python
%     assert round(max(worst.values()), 3) == 0.36

`layer_resolution` reports, for each soluble species, the largest fractional
drop in concentration across one layer. A few per cent is well resolved; a
value near 1 means the substrate is used up inside a single layer and
`n_layers` should be raised. Here oxygen falls by about a third across one
layer: the film uses most of it near the surface, and more layers would
resolve that front more finely. Keep the default `criterion="scaled_residual"` for
the steady state of a plant with these tanks: the fixed biofilm adds a large
constant block to the state, which can make `criterion="norm"` stop while the
bulk is still changing.

To let the film grow, pass `dynamic_thickness=True` with `biofilm_density=`
(the COD density of the film's solids, e.g. `1e4` g COD/m³). The thickness `L_f` then
becomes the last state entry, and the species stratify by growth rate.
`detachment_law=` sets what happens at the surface: `"quadratic"` (the
default), `"linear"` or `"constant"`, with `detachment_rate=`, let the thickness
follow from the balance of growth and detachment; `"balance"` holds the total
thickness at `biofilm_thickness` while the species still grow and stratify, and
lets the film thin, at its density, when decay outruns growth.

In a film of several attached species, displacement alone sorts them as sharply
as their growth rates differ, because nothing carries a population back against
it. `matrix_diffusivity=` (m²/d) adds the mixing that blunts that front: one
value for every attached species, so composition moves without mass and the film
stays at `biofilm_density`. Raising it walks the film from the stratification
displacement alone produces toward an even distribution.

The attached species are carried from layer to layer by first-order upwinding,
which smears the stratification by about half a layer, so a stratified film
needs many layers before its coverages settle. `advection_scheme="limited"`
reconstructs the composition at each layer face to second order instead (a
van Albada-limited MUSCL scheme, held to `biofilm_density`). On the IWA
multispecies benchmark it brings the heterotroph coverage of 20 layers within
4% of the converged film, where upwinding is 8% off, and within 0.1% at 48
layers, for little extra solve time. Upwinding stays the default.

### Sequencing batch reactors: how the feed arrives

An `SBRUnit` cycles one tank through timed phases (`SBRPhase`: fill, react,
settle, decant, idle). A real SBR only takes its feed during the fill, so what
happens to wastewater that arrives at other times depends on the plant. The
SBR's `feed` setting says which plant it is, and it has no default:

| `feed=` | A plant like | What happens to the inflow |
|---|---|---|
| `"continuous"` | a continuous-inflow SBR: an ICEAS (intermittent cycle extended aeration system) or a CFID (continuous feed, intermittent discharge) plant | The tank takes the inflow whenever it arrives, in every phase; its volume follows the inflow minus the decant. `feed_flow` is left unset. |
| `"storage"` | an equalization (holding) tank ahead of the SBR | A holding volume inside the unit, `storage_volume` m³, receives the inflow; the fill pump draws `feed_flow` from it during fill phases. What it cannot hold leaves through the `overflow` port; when it runs empty, the draw falls to what arrives. |
| `"batch"` | a laboratory or reservoir-fed SBR | The inlet must deliver `feed_flow` during fill phases and nothing in any other phase. Each solve checks the influent feeding the SBR over the solve span and refuses one that does not, or an SBR fed by another unit, whose flow is not known before the solve. |

Plants with several SBRs in parallel, the influent routed to whichever is
filling, are not modelled yet.

Here the influent arrives continuously and a holding volume buffers it for the
fill pump:

```python
from aquakin.plant import InterfaceSettling, SBRPhase, SBRUnit, storage_report

phases = [SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3, kla=240.0),
          SBRPhase("settle", 0.1, settle=True), SBRPhase("decant", 0.1, decant=True),
          SBRPhase("idle", 0.05)]                       # one cycle every 0.65 d
sbr = SBRUnit("sbr", model, phases, full_volume=1000.0, feed_flow=5000.0,
              decant_flow=5000.0, settling=InterfaceSettling(v_settle=400.0, area=200.0),
              particulate_species=["XI", "XS", "XB_H", "XB_A", "XP", "XND"],
              initial_fraction=0.5, conditions={"T": 293.15},
              feed="storage", storage_volume=600.0)
sbr_plant = aquakin.Plant("sbr_demo", time_unit="d")
sbr_plant.add_unit(sbr)
sbr_plant.add_influent("feed", model.influent(bsm1_feed, Q=769.0), to="sbr.feed")
print(sbr.output_ports)
# ['effluent', 'overflow']

sbr_sol = sbr_plant.solve(t_span=(0.0, 1.3), t_eval=jnp.linspace(0.0, 1.3, 261))
report = storage_report(sbr_plant, sbr_sol, "sbr")
print(report.summary())
```

% invisible-code-block: python
%     assert sbr.output_ports == ["effluent", "overflow"], "the ports stated above changed"
%     assert report.level.max() <= 600.0 * (1 + 1e-6) and report.level.min() > 0.0
%     assert abs(sbr_plant.mass_balance(sbr_sol)["COD"].relative_imbalance) < 2e-2
%     assert all(0.0 < sbr_plant.named_state(y)["sbr"]["V"] <= sbr.full_volume for y in sbr_sol.state)

`storage_report` gives the holding volume's level, inflow, draw, overflow and
shortfall. The overflow is also a stream (`sbr.overflow`) to wire onward; left
unconnected, it is an outflow of `plant.mass_balance`. The holding volume is in
the SBR's state (`storage.<species>`, `storage.V`). Its pump cuts out over the
bottom 1 % of `storage_volume` and the overflow takes over in the top 1 %.

A solve refuses a cycle that would overfill the tank, but cannot see one, and
does not report it, where the inflow is known only during the solve: a
`"storage"` SBR, or a `"continuous"` one fed by another unit. There, compare
`sbr_plant.named_state(y)["sbr"]["V"]` with `full_volume` at the saved states `y`.

For `feed="batch"`, write a fill-only influent as an expression of time (see
[A feed that follows a pattern](influents.md#a-feed-that-follows-a-pattern)), for the
cycle above `Q="5000*(1 - step(mod(t, 0.65) - 0.1))"`, or as a table whose flow
steps at the phase boundaries.

An SBR sets its sludge age by wasting. A phase with `waste=True` draws
`waste_flow` m³/d out of a `waste` port, at the concentration of the bottom of
the tank: the mixed liquor when the tank is mixed, the settled blanket after a
settle (`InterfaceSettling` thickens it at most `max_thickening` times, default 3;
`LayeredSettling` wastes its bottom layer). A waste after a decant of the whole
clarified zone takes the tank's contents as they are. Without a waste phase the
solids the decant leaves behind build up cycle after cycle.

```python
wasting = [SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3, kla=240.0),
           SBRPhase("settle", 0.1, settle=True), SBRPhase("decant", 0.09, decant=True),
           SBRPhase("waste", 0.01, waste=True), SBRPhase("idle", 0.05)]
waster = SBRUnit("sbr", model, wasting, full_volume=1000.0, feed_flow=5000.0,
                 decant_flow=5000.0, waste_flow=5000.0,
                 settling=InterfaceSettling(v_settle=400.0, area=200.0),
                 particulate_species=["XI", "XS", "XB_H", "XB_A", "XP", "XND"],
                 initial_fraction=0.5, conditions={"T": 293.15}, feed="batch")
print(waster.output_ports)
# ['effluent', 'waste']
```

% invisible-code-block: python
%     assert waster.output_ports == ["effluent", "waste"], "the ports stated above changed"

### Disinfection

`UVUnit` and `ChlorineContactUnit` pass the stream through unchanged and reduce
an indicator-organism density carried on it (`StreamSeries.org`). The UV dose is
the fluence rate times the exposure time `V/Q` in seconds. The chlorine credit is
CT, the residual (a state that decays) times the contact time T10, by which 10%
of the water has passed through: `T10 = baffling_factor × V/Q`. **Untreated water
mixed back is left out of the count**, with no message, as it carries no density:
pass a bypass through a `UVUnit` of `intensity=0` with the same `inlet_density`.

```python
from aquakin.plant import UVUnit, ChlorineContactUnit

dis_plant = two_tanks("disinfection")
dis_plant.add_unit(UVUnit("uv", model, volume=1.0, intensity=10.0, d10=5.0,
                          max_log=4.0, inlet_density=1e6))   # mW/cm², mJ/cm² per log
dis_plant.add_unit(ChlorineContactUnit("cct", model, volume=400.0, dose=5.0,
                                       ct_per_log=4.0 / 1440.0,   # 4 mg·min/L, in mg·d/L
                                       decay_rate=2.0, max_log=4.0))
dis_plant.connect("aerobic.out", "uv.in")
dis_plant.connect("uv.out", "cct.in")

dis_sol = dis_plant.solve(t_span=(0.0, 10.0), t_eval=t_eval)
removal = jnp.log10(1e6 / dis_plant.stream(dis_sol, "cct.out").org[-1])
print(f"{float(removal):.1f} log")
# 8.0 log
```

T10 and CT are in the **plant's** time unit: on a plant in days, divide a CT in
mg·min/L by 1440. To size a contactor alone, use `uv_dose`, `uv_log_inactivation`,
`ct_value`, `ct_log_removal`, `t10_from_baffling` and `t10_from_rtd`.

### Control loops

A dissolved-oxygen loop, a control law written as an expression, and a recycle
pump a controller drives are on [Control loops](plant_control.md).

### Plant temperature

A reactor runs its kinetics at its temperature, which becomes the model's `T`
condition (in kelvin) and so drives the model's
[temperature corrections](model_format.md#temperature-corrections). The
temperature comes from one of two places:

- **The inflow**, when it carries one. An influent built with a temperature
  (`model.influent(..., T=288.15)`, or in °C with `units={"T": "degC"}`) passes
  it down the plant: by default each unit's temperature is the flow-weighted mix
  of its inlets, with no thermal storage (`AlgebraicTemperature`).
- **The reactor's own `T` condition**, when its inflow carries none.
  `plant.set_temperature(celsius)` sets it on every reactor that has one (or on
  the units named in `units=`), leaving the heated digester at its own
  temperature; it does not change a reactor whose inflow carries a temperature.

The influent of the activated-sludge line above carries no temperature, so
setting the plant to 10 °C slows the nitrifiers:

```python
cold = as_line("cold").set_temperature(10.0)
cold_ss = cold.steady_state()
for label, plant_, state in (("15 °C", line, line_ss.state), ("10 °C", cold, cold_ss.state)):
    print(label, round(plant_.named_state(state)["aerobic"]["SNH"], 1), "g N/m³")
# 15 °C 1.5 g N/m³
# 10 °C 8.8 g N/m³
```

% invisible-code-block: python
%     assert f"{float(removal):.1f}" == "8.0"   # the disinfection credit above
%     assert round(line.named_state(line_ss.state)["aerobic"]["SNH"], 1) == 1.5
%     assert round(cold.named_state(cold_ss.state)["aerobic"]["SNH"], 1) == 8.8

`HeatBalanceTemperature` instead gives every tank with a volume (except the
heated digester) a temperature state, `V dT/dt = Q_in (T_in − T)`, so tanks
lag and damp a diurnal or seasonal influent temperature (in a storage tank `V` is
the water it holds, and the feed it bypasses keeps its temperature):

```python
from aquakin.plant import HeatBalanceTemperature

thermal = two_tanks("thermal")
thermal.set_temperature_model(HeatBalanceTemperature())
sol_T = thermal.solve(t_span=(0.0, 10.0), t_eval=t_eval)
T_out = thermal.stream(sol_T, "aerobic.out").T
print(float(T_out[0]), "->", round(float(T_out[-1]), 2), "K")
# 293.15 -> 288.15 K
```

% invisible-code-block: python
%     assert (float(T_out[0]), round(float(T_out[-1]), 2)) == (293.15, 288.15)

The tanks start at the `T` of their conditions and relax to the influent's, which
must carry one. The model changes the length of the plant state, so build a new
`y0` after setting it. `build_bsm2(temperature_model=...)` accepts it too, and a
flowsheet file as `options: {temperature_model: heat_balance}`.

## Uncertainty and scenarios

`aquakin.monte_carlo` and `aquakin.compare_scenarios` run a function of a few
inputs many times; on a plant, the function sets the parameters and solves.
Here the input is the autotroph growth rate `asm1.muA` of the MBBR tank above,
whose biofilm nitrifies, and the output its effluent ammonia after two days
from the steady state:

```python
p0 = mbbr_plant.default_parameters()
i_mu = mbbr_plant.parameter_index("asm1.muA")

def effluent_snh(x):
    run = mbbr_plant.solve(t_span=(0.0, 2.0), params=p0.at[i_mu].set(x[0]),
                           y0=mbbr_ss.state)
    return mbbr_plant.stream(run, "mbbr.out").C_named("SNH")[-1]

mc = aquakin.monte_carlo(effluent_snh, {"muA": {"dist": "normal", "mean": 0.8, "std": 0.1}},
                         n_samples=8, batched=False)
print(mc.summary())

cs = aquakin.compare_scenarios(effluent_snh, {"base": {}, "slow nitrifiers": {"muA": 0.5}},
                               input_names=["muA"], baseline=[0.8], batched=False)
print(cs.table())
```

`batched=False` solves one sample at a time. `aquakin.optimize_design` uses the
same kind of function to minimize a cost subject to effluent limits; see
[Uncertainty propagation and design](sensitivity_and_calibration.md#uncertainty-propagation-and-design).
Fitting plant parameters to measured streams (`Plant.calibrate`) is in
[Calibrating a plant](plant_calibration.md), and
the Fisher information and sensor ranking of a plant in
[Identifiability of plant parameters](plant_calibration.md#identifiability-of-plant-parameters).
