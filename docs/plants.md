# Plant-wide simulation

Beyond a single reactor, `aquakin.plant` assembles full treatment-plant
flowsheets — reactors, clarifiers, mixers, splitters, digesters, and their
recycle loops — and integrates the whole plant under one solve. The IWA
Benchmark Simulation Models BSM1 (an activated-sludge line) and BSM2 (the
activated-sludge line plus primary treatment and an anaerobic sludge train) ship
ready to build, with an A²O nutrient-removal plant.

This page runs the shipped plants: their steady state, initial states, a
dynamic run and its performance indices, reading a plant solution, design and
reporting, and checking a plant's units and mass balance. The other plant pages build on it:

| Page | Covers |
|---|---|
| [Building a flowsheet](custom_flowsheets.md) | a plant of your own: units, ports and wiring, an activated-sludge line, the time unit, events, translators between models, temperature, and every unit operation |
| [Influents](influents.md) | measured records, feeds that follow a pattern, scheduled pumps, laboratory and SCADA records, influent units |
| [Flowsheet files, studies and the editor](plant_files.md) | saving a plant as a file, the project folder, reproducible studies, the command line, and the browser flowsheet editor |

If you have not used aquakin before, read [Getting started](getting_started.md)
first; single reactors, integrator settings and events are covered in
[Reactors](reactors.md). The shipped kinetic models are listed in the
[Model catalogue](model_catalog.md).

The Python blocks on this page continue from one another, so the page can be
followed as one program. Most run in seconds to a minute; the BSM1 dynamic run
takes several minutes, and the BSM2 blocks are marked because they take longer.

## The benchmark plants

### BSM1

Load the biological model, build the plant, wire an influent, and drive it to
steady state:

```python
import aquakin
import jax.numpy as jnp
from aquakin.plant.bsm import build_bsm1, load_bsm1_influent, evaluate_bsm1

model = aquakin.load_model("asm1")
bsm1 = build_bsm1(model)      # 5 anoxic/aerated reactors + secondary clarifier + recycles

# A constant average-load influent, wired to the plant's inlet.
bsm1_feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
             "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
bsm1.add_influent("feed", model.influent(bsm1_feed, Q=18446.0))

# build_bsm1 runs ASM1 with the benchmark's own parameter set, not the model's
# 20 °C defaults (pass params=model.default_parameters() to a solve for those). The set
# holds at 15 °C: for a feed with a temperature, load_model("asm1", parameter_set="bsm").

# Integrate until the plant is at steady state (here by the strict test described below).
ss = bsm1.run_to_steady_state(tol=1e-7)
print("converged:", ss.converged, "after", round(ss.time), "days")
# converged: True after 145 days
```

% invisible-code-block: python
%     assert bool(ss.converged) and round(ss.time) == 145

Reconstruct the clarified effluent from that run and read its quality:

```python
eff = bsm1.stream(ss.solution, bsm1.effluent_endpoint)
print("effluent SNH:", round(float(eff.C_named("SNH")[-1]), 2), "g N/m³")
# effluent SNH: 1.73 g N/m³
```

% invisible-code-block: python
%     assert round(float(eff.C_named("SNH")[-1]), 2) == 1.73

The plant integrates the state of each unit, not the streams between them, so
`plant.stream(solution, endpoint)` recomputes a stream (flow and concentrations
over time) from a solution. An endpoint is a named stream such as
`"effluent"` (`plant.list_streams()`) or a `"unit.port"` (`plant.list_ports()`);
[Reading a plant solution](#reading-a-plant-solution) has the other readers.

### BSM2

`build_bsm2()` assembles the full BSM2 plant: primary clarifier, the activated
sludge line, thickener, an ADM1 digester with the ASM1↔ADM1 interfaces,
dewatering, and the reject-water recycle. Three things differ from BSM1:

- BSM2 runs ASM1 with its temperature corrections referenced to 15 °C. Use
  `bsm2_asm1_model()` for the plant and its influent; `build_bsm2()` uses it by
  default, while passing the plain `load_model("asm1")` runs the 20 °C reference.
- The benchmark parameter set is `bsm2_parameters(asm1, adm1)`; pass it to every solve
  and evaluation. Without it, BSM2 runs on `asm1`'s general parameters, of which eight
  differ, and the result is not a benchmark result. Nothing warns you.
- Warm-start with `bsm2_warm_start(plant)`: the digester's retention time of
  about 19 days makes a cold start slow and stiff.

This block takes several minutes:

% skip: next "a BSM2 solve that takes several minutes; its API is checked by the BSM2 tests"

```python
from aquakin.plant.bsm import (bsm2_asm1_model, bsm2_constant_influent, bsm2_parameters,
                               bsm2_warm_start, build_bsm2, evaluate_bsm2)

asm1_bsm2 = bsm2_asm1_model()
adm1 = aquakin.load_model("adm1")
bsm2_params = bsm2_parameters(asm1_bsm2, adm1)

def run_bsm2(do_control):
    plant = build_bsm2(asm1_bsm2, adm1, do_control=do_control)
    plant.add_influent("feed", bsm2_constant_influent(asm1_bsm2))
    sol = plant.solve(t_span=(0.0, 30.0), t_eval=jnp.linspace(0.0, 30.0, 31),
                      params=bsm2_params, y0=bsm2_warm_start(plant),
                      rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=500_000))
    return plant, sol, evaluate_bsm2(plant, sol, bsm2_params)

bsm2, bsm2_sol, bsm2_eval = run_bsm2(do_control=False)
print(bsm2_eval)
```

`do_control=True` closes the dissolved-oxygen (DO) loop: a PI controller
senses the DO in reactor 4 and sets the aeration of reactors 3 to 5. The
dynamic loads of `load_bsm2_influent(profile, asm1_bsm2)` (`"dry"`, `"rain"`, `"storm"`)
are synthesized to resemble the benchmark's; use the IWA file to compare with published figures.

### The secondary clarifier and the benchmark

Both BSM plants use the benchmark's ten-layer secondary clarifier
(`TakacsClarifier`) by default. It computes the settling flux from one layer to
the next with the Godunov flux of the settling conservation law (Bürger, Diehl &
Nopens 2011) rather than the benchmark's Takács rule. Steady states are the
same, the mean effluent concentrations of a dynamic BSM2 run differ by under
0.1%, and a dynamic solve is several times cheaper. To reproduce the benchmark
settler exactly, pass `settler_interface_flux="takacs"` to `build_bsm1` /
`build_bsm2` (or `interface_flux="takacs"` to `TakacsClarifier`). For a faster
BSM1 whose clarifier has no state of its own, `build_bsm1(use_takacs=False)`
uses the stateless `IdealClarifier`, which sends a fixed fraction of the
particulates to the underflow.

```{note}
Why the two differ: the Takács rule takes the smaller of the two layers'
settling fluxes. Where neighbouring layers of the sludge blanket sit at nearly
equal concentration, as under a dynamic BSM2 influent, it switches between
their fluxes each time their order flips, which makes the blanket pulse and
forces the integrator into small steps. The Godunov flux agrees with it wherever
no layer is denser than the one below, and has no such switch.
```

### Other activated-sludge models

`build_bsm1` runs any activated-sludge model that keeps the ASM1 names for the
components it shares with ASM1, so the BSM1 influent maps onto it by name. The
clarifier settles every particulate species (its `phase:` in the model file)
and counts those carrying COD as suspended solids; pass `settling_species=` and `tss_species=` to
choose them yourself. The `aeration=` argument replaces the aeration of named
tanks with your own `Aeration` objects, for example to put them under DO
control (`Aeration(do_setpoint=2.0)`) or, for a model that calls oxygen
something other than `SO`, to name it with `Aeration(species=...)`.

Aeration also strips dissolved gases other than oxygen, inside the solve, in
proportion to the oxygen mass-transfer coefficient kLa. List
them in `Aeration(stripped={"SN2O": 1.0, "SNO": 1.0})` with the ratio of each
gas's transfer coefficient to the oxygen one (close to 1 for N₂O and NO); each
then leaves the liquid at `ratio × kLa_O2 × (sat − C)`, with the saturation 0
unless you give a `(ratio, saturation)` pair. Under DO control the gas follows
the controller's kLa. Because the stripping is part of the plant equations,
`jax.grad` and the sensitivity tools see how the emission depends on the
kinetic parameters and the DO setpoint, and `plant.mass_balance` counts the
stripped gases in its gas term. The nitrous-oxide model for a mainstream plant
is `asm3_2step_n2o_nhx` ([Model catalogue](model_catalog.md)); its free-ammonia
form loses its AOB at BSM1's pH. It names oxygen `SO2`, as do its aerated tanks:

```python
from aquakin.plant import Aeration

n2o_model = aquakin.load_model("asm3_2step_n2o_nhx")
n2o_aeration = Aeration(do_setpoint=2.0, species="SO2", stripped={"SN2O": 1.0})
bsm1_n2o = build_bsm1(n2o_model, aeration={f"tank{i}": n2o_aeration for i in (3, 4, 5)})
```

A model that declares its dissolved gases in a `gases:` block (see [Model
format](model_format.md)) need not list them: `Aeration(stripped="model")`
strips every declared gas other than the aerated one, each at its transfer ratio
from the gas library, toward the concentration in equilibrium with its share of
the air at the tank's temperature (inorganic carbon as its dissolved CO₂ at the
tank's pH). The air is dry air at one atmosphere times `pressure_factor` (the
`Aeration` setting for the barometric pressure: 1 at sea level, below 1 at
altitude); give `air={"CO2": 0.02}` to change a gas's mole fraction, for example
in a covered tank. Oxygen still uses `do_sat`, the `Aeration` setting for its
saturation concentration (8 g O₂/m³ by default). An unaerated tank with some
surface exchange is `Aeration(kla=<surface kLa>, stripped="model")`; without an
`Aeration` a tank exchanges no gas.

Wire an influent in that model's species (`bsm1_n2o.add_influent(...)`) and
solve as for ASM1. `direct_n2o_emission(bsm1_n2o, sol)` then reports the N₂O-N
the solve stripped (kg N/d), time-averaged over the solution: for a tank whose
`Aeration` strips the gas it is the transfer the solve applied, temperature
correction included. For a tank that does not strip it, or when you pass
`kla_ratio=`, it is an estimate from that tank's oxygen kLa (read from the
species its `Aeration` names, so it works whatever the model calls oxygen).

### A²O

`build_a2o` builds an anaerobic–anoxic–oxic (A²O) biological nutrient removal
plant on ASM2d, which removes phosphorus as well as nitrogen: two anaerobic tanks,
where the phosphorus-accumulating organisms take up the volatile fatty acids, and two
anoxic tanks, all of 750 m³, three aerated tanks of 1333 m³ and a clarifier of 1500 m²
by 4 m (`a2o.units["aer1"].volume = 2000.0` changes one), with a nitrate recycle to the
anoxic zone and the RAS to the anaerobic zone. It is a representative municipal design, not
a published benchmark. It runs on `asm2d`, or on a model extending it that keeps its species
names, such as `asm2d_chemp`. `a2o_influent(model)` is a matching constant influent, and
`a2o_warm_start(plant)` seeds the tanks with an established phosphorus-removing
sludge, which a cold start takes a long time to grow:

```python
from aquakin.plant import a2o_influent, a2o_warm_start, build_a2o

asm2d = aquakin.load_model("asm2d")
a2o = build_a2o(asm2d)
a2o.add_influent("feed", a2o_influent(asm2d))
a2o_root = a2o.steady_state(y0=a2o_warm_start(a2o))
aer3 = a2o.named_state(a2o_root.state)["aer3"]     # the last aerated tank
print({k: round(aer3[k], 1) for k in ("SNH4", "SNO3", "SPO4")})
# {'SNH4': 0.2, 'SNO3': 10.1, 'SPO4': 3.0}
```

% invisible-code-block: python
%     assert bool(a2o_root.converged)
%     assert {k: round(aer3[k], 1) for k in ("SNH4", "SNO3", "SPO4")} == {"SNH4": 0.2, "SNO3": 10.1, "SPO4": 3.0}

Its options set the design flow, the wastage flow and the two recycle ratios;
`ferric=FerricDose(flow=...)` doses a metal salt into the aerated zone as Fe(OH)₃,
0.523 g Fe per g (on `asm2d_chemp`, dissolved iron with a trace of its minerals to
grow on); and `use_takacs=False` swaps its ten-layer `TakacsClarifier` for the
`IdealClarifier`. Its streams are `effluent`, `internal_recycle`, `ras`, `wastage`.

## Steady state, faster

`run_to_steady_state()` integrates forward in time until the plant settles.
For design sweeps you can instead find the steady state **algebraically**, by
pseudo-transient continuation (PTC: coarse steps in time that become Newton steps).
It is typically several times faster, and it is **differentiable**: `jax.grad`
of a loss on the steady state flows to the plant parameters.

```python
root = bsm1.steady_state()
print("converged:", root.converged, "by", root.method, "in", root.iterations, "iterations")
# converged: True by ptc in 32 iterations
```

% invisible-code-block: python
%     assert bool(root.converged) and root.method == "ptc" and root.iterations == 32

Use `steady_state()` for sweeps and gradients, and `run_to_steady_state()` when you also want the
time to settle (`ss.time`); `ss.solution` is that solve's last time. To [evaluate
`root`](plant_evaluation.md#what-it-reports), make it a solution. In a sweep, start each search
from the same healthy state (`y0=root.state`), not from the last answer: where that one had
washed out, the next starts with only a trace. `root.method` says how the state was found:
`"ptc"`, or `"ptc->forward"` when PTC did not converge and `steady_state()` integrated forward
instead, its influent held at `influent_time` as PTC holds it, to the same `tol` and
`scale_floor`; its other options go in `fallback_kwargs`.

A run forward gives up after 1000 days (`converged` is `False`). On a faster clock it can use its `max_steps`
first: it then warns and returns the state after 1000 time units. Both methods stop when no state changes by more
than 1e-6 of its size per day: the scaled residual, `max_i |dy_i/dt| / max(|y_i|, scale_floor)`, reported as
`residual`, is then at most `tol`. A `max_time` or a `tol` you pass, and `residual`, are in the plant's time unit.

**`steady_state()` follows the plant's path from `y0`, but coarsely.** Of several steady
states, it can still find one the plant would not reach, with `converged` `True`. If an
organism `y0` held is lost, it runs the plant forward to check (seconds to minutes) and warns
(`WashedOutWarning`) unless that run loses it too; `check_washout=False` skips this. Not checked:
a model without a `populations:` block, an organism the feed keeps above 1/1000 of `y0`, any other
wrong state, calls under `jit` or `grad`, and `steady_state` of a reactor. A long solve settles it.
`criterion="norm"` (the norm of `dy/dt`) stops sooner, but not at steady state: on BSM1, at day 36
with effluent SNH 1.82 g N/m³ rather than 1.73.

## Initial states and warm starts

A solve without `y0` starts from `plant.initial_state()`, each unit's own
default: a reactor at its model's default concentrations, the clarifier with its
default sludge blanket. To start elsewhere, pass a flat state as `y0`. These
build one:

```python
from aquakin.plant.bsm import bsm1_warm_start

named = bsm1.named_state(root.state)             # {unit: {state name: value}}
print(round(named["tank5"]["SNH"], 2))
# 1.73
y_edit = bsm1.state_from_named({"tank1": {"XB_A": 150.0}}, base=root.state)
seed = model.concentrations({"XB_H": 2000.0, "XB_A": 150.0, "XS": 50.0, "SO": 2.0})
y_seed = bsm1.initial_state(overrides={f"tank{i}": seed for i in range(1, 6)})
y_bench = bsm1_warm_start(bsm1)
```

% invisible-code-block: python
%     assert round(named["tank5"]["SNH"], 2) == 1.73
%     assert bsm1.named_state(y_edit)["tank1"]["XB_A"] == 150.0
%     assert y_seed.shape == y_bench.shape == root.state.shape

- **A state you solved before** (`root.state`, `sol.state[-1]`) is the usual
  warm start: a dynamic run from a steady state, or one scenario from the
  steady state of another.
- `plant.named_state(state)` gives a state as plain numbers by unit and state
  name (`plant.state_names()` lists the names), to save as a file;
  `plant.state_from_named(named, base=...)` reads such a dictionary back,
  changing only the entries it names, also into a plant whose units were added
  in another order.
- `plant.initial_state(overrides={unit: vector})` replaces whole units' starting
  states: here every tank starts from a seeded mixed liquor.
- `bsm1_warm_start`, `bsm2_warm_start` and `a2o_warm_start` seed the builders'
  reactors with a healthy biomass.

Warm-start whenever the default start is far from where the plant operates.
BSM1 settles from its default in about the same time; a plant with an anaerobic
digester does not, because the digester's retention time is weeks, so always
warm-start BSM2. The organisms of a phosphorus-removing plant also take long
to establish from a cold start, so start the A²O plant from `a2o_warm_start`;
the A²O plant also has a steady state where the nitrifiers have washed out,
which `steady_state` can reach from a seed far from the operating point.
A solve that runs out of steps from a cold start often succeeds from a warm one
(see [When a solve fails](reactors.md#when-a-solve-fails)).

## Dynamic runs and performance indices

For a dynamic simulation, drive a fresh plant with the benchmark's 14-day dry
weather influent, warm-started from the steady state. The benchmark protocol
uses the first 7 days to settle the plant and scores the last 7 on the Effluent
Quality Index (EQI, kg of pollution units per day) and the Operational Cost
Index (OCI). Save output every 15 minutes, since the indices are time
integrals over the saved points. This block takes several minutes (see
[Faster dynamic solves](#faster-dynamic-solves) for a quicker forward run):

```python
dyn = build_bsm1(model)
dyn.add_influent("feed", load_bsm1_influent("dry", model))
first_week = dyn.solve(t_span=(0.0, 7.0), y0=root.state)
dyn_sol = dyn.solve(t_span=(7.0, 14.0), t_eval=jnp.linspace(7.0, 14.0, 673),
                    y0=first_week.state[-1])

ev = evaluate_bsm1(dyn, dyn_sol)
print(f"EQI = {ev.eqi:.0f} kg/d   OCI = {ev.oci:.0f}")
# EQI = 6617 kg/d   OCI = 16133
```

% invisible-code-block: python
%     assert (round(float(ev.eqi)), round(float(ev.oci))) == (6617, 16133)

`print(ev)` gives the full breakdown. `evaluate_bsm2(plant, sol, params)` does
the same for BSM2 and also reports the sludge-train flows (methane production,
heating energy, external carbon) used by the reporting tools below.

```{note}
The benchmark literature gives two versions of the BSM1 indices. `evaluate_bsm1`
follows the **updated** evaluation (Alex et al. 2008): EQI weights 2 (TSS),
1 (COD), 2 (BOD₅), 30 (TKN) and 10 (nitrate), and OCI = AE + PE + ME +
5·sludge, with the aeration energy AE = S_sat·V·kLa / 1800 and per-stream
pumping factors. The original evaluation (Copp 2002) weights TKN and nitrate at
20 each and uses different aeration and pumping formulas, so compare against the
updated-convention reference values. `evaluate_bsm2` uses the same EQI weights
and the full BSM2 OCI (Gernaey et al. 2014).
```

### Faster dynamic solves

A plain forward run that you will not differentiate can use the lean forward
integrator, which compiles and runs several times faster:

```python
fast = dyn.solve(t_span=(7.0, 14.0), t_eval=jnp.linspace(7.0, 14.0, 673),
                 y0=first_week.state[-1], forward_fast=True)
print(f"EQI = {evaluate_bsm1(dyn, fast).eqi:.0f} kg/d")
# EQI = 6617 kg/d
```

% invisible-code-block: python
%     assert round(float(evaluate_bsm1(dyn, fast).eqi)) == 6617

`forward_fast=True` needs concrete `params` and `y0` (not traced values), and
its result is **not differentiable**. It honours only `rtol`, `atol` and
`IntegratorConfig(max_steps=...)`; any other `IntegratorConfig` setting raises
rather than being ignored, and it cannot be combined with `events=`.

The ordinary solve takes the integrator settings of
[Choosing the integrator](reactors.md#choosing-the-integrator), such as the sparse
Jacobian (`colored_jacobian`; `plant.colored_jacobian_decision()` reports whether a plant uses
it) and `reuse_jacobian=True`, which shortens a long run. How a gradient flows
through a solve is set by `diff=` ([Differentiation options](sensitivity_and_calibration.md#differentiation-options)).
For many runs of one plant, see [Many solves of one plant](many_plant_solves.md).

## Reading a plant solution

A plant solution holds the state of every unit at the saved times: `sol.t`, in
the plant's time unit (`sol.time_unit`), and `sol.state`, one row per time. It
is read by unit, species and stream name:

```python
print(dyn_sol.t.shape, dyn_sol.time_unit)
# (673,) d
snh5 = dyn_sol.C_named("tank5", "SNH")                  # one species in one tank
tank5 = dyn_sol.C_named_many("tank5", ["SNH", "SNO"])   # {name: trajectory}
last = dyn_sol.final_named("tank5", ["SNH", "SNO"])     # {name: value at the last time}
eff = dyn_sol.stream("effluent")                        # t, Q, C and T of a stream
eff_table = eff.to_dataframe()                          # Q and every species over time
print(eff.units_named("SNH"), eff_table.shape)
# g_N/m³ (673, 14)
```

% invisible-code-block: python
%     assert dyn_sol.t.shape == (673,) and dyn_sol.time_unit == "d"
%     assert snh5.shape == (673,) and set(tank5) == {"SNH", "SNO"}
%     assert eff.units_named("SNH") == "g_N/m³" and eff_table.shape == (673, 14)

- **Names.** `plant.list_units()`, `plant.list_species(unit)`,
  `plant.list_ports()` and `plant.list_streams()` list what the readers accept;
  they work before a solve, and a misspelled name raises an error that suggests
  the closest one.
- **Tanks.** `C_named`, `C_named_many`, `final_named`, `to_dataframe(unit)`,
  `to_csv(path, unit=...)` and `plot(unit, species)` read a unit whose state is
  its concentrations: the reactors, the digester and the other well-mixed tanks.
  They take `units=`, as a reactor solution does
  ([Reading results](getting_started.md#reading-results)). `final_named` returns
  plain floats; to differentiate, use `C_named(unit, species)[-1]`. A table of
  another unit is headed with its states (`layer1.TSS`) and takes no `units=`.
- **Streams.** `sol.stream(endpoint)`, or `plant.stream(sol, endpoint)`, gives a
  stream's flow `Q` (m³ per plant time unit), concentrations and temperature `T`
  (`None` when it carries none), with the same by-name readers. Its `reading("TKN")`
  is g/m³ and `load("TKN")` kg/d whatever the model's units (also `TSS`, `COD`,
  `BOD`, `NOx`, `TN`, `TP`). Read a unit that is not a tank of concentrations, such
  as the layered clarifier or a splitter, this way: `C_named` on one raises.
- **Raw states.** `sol.unit_state(unit)` is one unit's state over time, and
  `plant.state_names()[unit]` names its entries (`layer1.TSS`, ... for the
  clarifier).

A solution holds only the times in `t_eval`. Without `t_eval` it holds the end
of the solve alone, which is all a warm start needs:

```python
print(first_week.t)
# [7.]
```

% invisible-code-block: python
%     assert first_week.t.tolist() == [7.0]

`plant.solve(..., time_unit="h")` takes `t_span` and `t_eval` in hours and
reports `sol.t` in hours, whatever the plant's clock.

## Design and reporting

### Aeration design

`Aeration(kla=...)` sets the clean-water oxygen transfer coefficient a tank
receives. `alpha` (fouling of transfer in process water, typically 0.4 to 0.7
in activated sludge), and with `temperature_correction=True` the `kla_theta`
factor, scale it into the kLa the mass balance applies; they apply the same way
to a kLa set by a DO controller or by `kla_signal`. The benchmark aeration
energy (`AE = S_sat·V·kLa/1800`) is computed on the kLa the tank's mass balance
applies, because its 1.8 kg O₂/kWh is a field efficiency. An `AerationSystem`'s
air flow and blower energy, and the mixing energy, are computed on the
clean-water kLa, because that is what the blowers produce: a fouled tank needs
more of it for the same oxygen.

An open-loop tank's `kla` is a plant parameter, `"<tank>.kla"` (`"tank3.kla"` in
BSM1 and BSM2), defaulting to the value given to `Aeration`; under DO control the
setpoint is (`"<tank>_aeration.setpoint"`) and the kLa is not. The other operating
parameters are listed under [Plant sensitivity](sensitivity_and_calibration.md#plant-sensitivity).

`AerationSystem` adds the diffusers and blower behind it (submergence depth,
standard oxygen-transfer efficiency SOTE, fouling, blower efficiency) and turns
a kLa into an air flow and a blower power:

```python
from aquakin.plant import AerationSystem, design_summary

print(design_summary(kla=240.0, volume=1333.0, system=AerationSystem(depth=4.5)).report())

ev_blower = evaluate_bsm1(dyn, dyn_sol, aeration_system=AerationSystem(depth=4.0))
print(round(ev_blower.aeration_energy), "kWh/d,", round(ev_blower.air_flow), "m³ air/d")
```

Passed as `aeration_system=` to `evaluate_bsm1` or `evaluate_bsm2`, it replaces
the benchmark's fixed aeration-energy formula in the OCI and adds the air flow
to the report.

### Sizing and achieved sludge age

`size_activated_sludge` turns design targets for the solids retention time
(SRT, the sludge age) and hydraulic retention time (HRT) into a basin volume
and a wastage flow. `plant.sludge_age(sol)` reports what a solved plant
actually achieved: SRT, HRT and the food-to-microorganism ratio (F:M). Because
the SRT follows from the wastage flow, comparing the two is how you adjust the
wastage flow to a target SRT.

```python
from aquakin.plant import size_activated_sludge

print(size_activated_sludge(SRT=10.0, Q=18446.0, HRT_h=8.0, n_tanks=5, ras_ratio=1.0))
print(dyn.sludge_age(dyn_sol).summary())
```

### Greenhouse gases, cost and scenarios

On top of the EQI/OCI evaluation, `aquakin` reports a **greenhouse-gas
footprint** (kg CO₂-equivalent per day) and a monetized **operating cost**
(currency per day), and tabulates scenarios side by side. This block uses the
BSM2 runs from above and takes several minutes:

% skip: next "a BSM2 solve that takes several minutes; its API is checked by the BSM2 tests"

```python
_, _, bsm2_do_eval = run_bsm2(do_control=True)

fp = aquakin.carbon_footprint(                     # kg CO2e/d, with a breakdown
    bsm2_eval.total_energy(), grid_factor=0.4,
    methane_production=bsm2_eval.methane_production, ch4_fugitive_fraction=0.015)

oc = aquakin.operating_cost(                       # currency/d
    energy_kwh_per_d=bsm2_eval.total_energy(), carbon_kg_cod_per_d=bsm2_eval.carbon_mass,
    sludge_kg_tss_per_d=bsm2_eval.sludge_production - bsm2_eval.sludge_storage_change,
    methane_kg_per_d=bsm2_eval.methane_production,
    factors=aquakin.CostFactors(energy_price=0.12), co2e_per_d=fp.total_co2e)

print(fp)   # labelled CO2e breakdown
print(oc)   # labelled cost breakdown
print(aquakin.kpi_comparison({"open loop": bsm2_eval, "DO control": bsm2_do_eval}).table())
```

`carbon_footprint` weights grid-energy CO₂e, direct N₂O (`n2o_emission=`, for
a model that resolves it) and fugitive biogas methane, crediting recovered
biogas energy; `operating_cost` prices energy, carbon, the sludge hauled away and biogas; and
`kpi_comparison` collects any of these report objects into one standardized KPI
table.

## Checking a plant

### Units

The plant converts what it can: time units, influent data, concentrations on
connections between models that declare the same species in different units,
and the g/m³ constants built into the solids units. `plant.check_units()`
reports what is left, before you solve:

```python
print(bsm1.check_units().summary())
# Plant units: OK (time unit: d)
```

It checks that, on a plant created without `time_unit`, the kinetic models
agree on their time unit; that a unit with a fixed concentration basis gets it
from its model; and that each model passes its own `model.check_units()`.
Comparisons account for scale (`mg/L` matches `g/m3`; `kg/m3` does not).
`plant.check()` adds wiring problems (an unconnected port), and in `.warnings` what a solve would warn about, [missing solids](influents.md#suspended-solids-in-a-feed), a particulate that a clarifier or separator does not list (it leaves with the water) and a unit that counts the model's solids state (`XTSS`) with its parts (set its `tss_factors`).

In brief, the conversions are:

- The thickener and the Takács settler put each solids species on the g/m³
  basis of their built-in constants, so a model with its particulates in
  `kgCOD/m3` thickens and settles as one in `g/m3`. A solids species declared in
  moles cannot be converted without a molar mass; it is used as if in g/m³:
  `check_units()` reports it and a solve warns. Settling parameters you supply, and `do_sat`, are
  used as given, in the model's units: `check_units()` warns off the g/m³ basis.
- Two models with the same species in the same order but some in different
  units are joined directly: `plant.connect` and `plant.add_influent` insert a
  `UnitScalingTranslator`. Models with different species need an explicit
  translator ([Units that run different models](custom_flowsheets.md#units-that-run-different-models)).
- The ASM1↔ADM1 translators (`ASM1toADM1`, `ADM1toASM1`) read the units the two
  models declare, so an ADM1 variant declared in g/m³ works unchanged.
- A pair of units that cannot be converted (moles against grams, or an
  unreadable unit) raises `WiringError` when connected, or when assigned to a unit and solved.

### Mass balance

`plant.mass_balance(sol)` closes the balance of COD, nitrogen and phosphorus over a solved
window, on one gram basis across models: what came in, left in the streams, left as gas and
accumulated. The COD "gas" is the COD oxidized, with digester biogas, and is **not the oxygen
transferred**, which also oxidizes ammonia ([`ev.oxygen`](plant_evaluation.md#what-it-reports)).
The imbalance is computed independently, so it is a real check:

```python
mb = dyn.mass_balance(dyn_sol)
print(mb.summary())
print(mb.closed(rtol=1e-2), round(mb["N"].relative_imbalance, 4))
# True 0.0003
```

% invisible-code-block: python
%     assert mb.closed(rtol=1e-2) and round(mb["N"].relative_imbalance, 4) == 0.0003

The flows and gas terms are integrated over the saved points, so save them finely enough
to resolve the dynamics. Or solve with `balance=True`: the solve then integrates them on its own
steps (`sol.boundary_flux`, `mb.fluxes == "solve"`) and the balance closes to the solver's
accuracy whatever `t_eval`, with the same states. `accumulation_by_unit`,
`inflow_by_source` and `outflow_by_outlet` locate an imbalance by unit and stream.

One closure is approximate however it is integrated: a `TakacsClarifier` with
`composition_mode="lumped_tss"` (the default of both BSM plants) tracks only the total solids
in each layer, so it values the nitrogen and phosphorus in its sludge blanket at the model's
default solids composition (COD is exact). While the blanket fills or empties, nitrogen misses
by about 0.2% (BSM1, days 1 to 3 from the warm start); at steady state it closes. The balance
lists the reason in `mb["N"].notes` and `mb["P"].notes`, and `summary()` prints it. Use
`composition_mode="per_species"` for an exact transient nitrogen and phosphorus balance.
