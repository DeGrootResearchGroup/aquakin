---
paths:
  - "aquakin/plant/**"
---

# Rules — `aquakin/plant/`

Plant-wide flowsheet simulation: units, recycle resolution, BSM1/BSM2/A2O
builders, control, dosing, design, evaluation. Loaded automatically when
editing files under `aquakin/plant/`.

> The **dynamic-solve performance** log (the stiffness-bound regime and its
> levers) is in `docs/plant_performance.md`; plant measurements moved out of
> this rule are in `.claude/notes/plant-log.md` (both read on demand).

**Topic rules split out of this file** (each auto-loads for its own files; read
it on demand when a change elsewhere touches the topic):

| Rule | Loads for | Covers |
|---|---|---|
| `plant-solve.md` | `plant.py`, `dynamic_solve.py`, `steady_solve.py`, `recycle.py`, `colored.py`, `solve_cache.py`, `steady.py` | the coloured Jacobian, the parameter-slice and compiled-solve caches, recycle resolution and the cached recycle / flow maps |
| `plant-edits.md` | `plant.py`, `compiled.py`, `solved_plant.py`, `solve_cache.py`, `derived.py` | editing a plant, `Plant.compile`, what a solution holds |
| `plant-analysis.md` | `calibrate.py`, `identifiability.py`, `measures.py`, `sensitivity.py` | `Plant.calibrate`, Fisher / profile / sensor ranking, measured channels and measure expressions |
| `plant-audits.md` | `units_check.py`, `balance.py`, `metrics.py` | `plant.check_units()` and `plant.mass_balance()` |
| `plant-ifas.md` | `ifas.py`, `integrate/biofilm*.py`, `integrate/finite_volume.py` | the IFAS / MBBR biofilm unit |
| `plant-settling.md` | `takacs.py`, `settling.py`, the clarifier / separator modules | the Takács clarifier (soluble holdup, composition mode, interface flux), shared separator helpers |
| `plant-spec.md` | `spec.py`, `catalog.py`, `core/time_expr.py`, `influent.py`, `aquakin/__main__.py` | time expressions, influent records / patterns, the unit catalogue, the flowsheet spec |

## Private names shared across modules

Each list is a contract, so a rename shows every module it touches: add a name with its first use, remove it with its last.

- **Take every private name of `aquakin.integrate` from `integrate/seam.py`**, never its defining module, even
  inside a function body (`tests/unit/test_integrate_seam.py`). Public names come from their own modules.
- **List each private `Plant` member another module reaches (`plant._x`, `self.plant._x`) under that module in
  `plant/internals.py`** (`tests/unit/test_plant_internals.py`); bound modules' `self._x` are exempt.
- **Pad a plant's `params` with `plant._coerce_params(params)`, never `jnp.asarray(params)`**, outside `plant.py`: a
  kinetic-only vector is accepted, and indexing it at a setpoint's position is silently dropped (same test file).

## Plant-Wide Simulation

The plant concatenates every unit's state into one flat vector and integrates
it in one monolithic Diffrax solve, so `jax.grad` flows end to end and
`aquakin.calibrate()` works on the plant's flat parameter vector.

**By-name plant parameters.** `Plant.parameter_values`, `parameter_names` and
`parameter_index` key the flat parameter vector by `"<model>.<param>"` and all
read the one `model_param_blocks` layout. Use `parameter_index` (not
`parameter_values`, which materializes concrete values) to differentiate with
respect to one parameter; do not hand-compute block offsets.

### The `Unit` contract (`plant/units.py`)

The `Unit` Protocol's docstring is the contract (methods, state names, the
optional hooks); these are the invariants around it.

- **Every unit has the same fixed signature for each method.** The plant never branches its call
  on a capability flag: `signals` reaches every `rhs`, `compute_outputs` and `signal_outputs`, a
  `FlowContext` every `flow_outputs`; a unit ignores what it does not use.
- **A new optional capability is a named `runtime_checkable` Protocol in
  `plant/units.py`, detected with `isinstance`** (as `SignalProducer`,
  `TemperatureSettable`, `ReactionBalanceUnit`, `ProcessRateUnit`,
  `OxygenTransferUnit`, ...), and is listed in the `Unit` docstring; a unit
  with operating parameters is a `FlowParameterized`. Only hooks read as values
  with a default (`signal_names`, `required_signals`, a translator's
  `needs_src_pH` / `needs_dest_pH`) stay plain look-ups; a unit's `model` (`None` or absent for
  a controller) is read only through `units.unit_model`, or `units.stream_model` where one is needed.
- **A stateless unit inherits `StatelessUnit`** rather than writing the zero-size state members.
- **A stateful unit declares its state once, in `state_layout()`** (`plant/state_layout.py`, entries built with
  `species_block` from the model's metadata), and its compartments' volumes in a traceable `compartment_volumes`;
  `DeclaredStateUnit` derives `state_size` / `state_names()`; `add_unit` refuses a unit without both
  (`units.check_state_layout`). Read what a state holds (inventory, sign, species) from the layout, never its size. Names are unique and key stored results, never position; a heat-balance temperature is `"T"`.

### Where `Plant` code goes

- **Do not grow `plant.py`.** The dynamic solve is in `plant/dynamic_solve.py`, the steady state in
  `plant/steady_solve.py`, the sensitivity / UQ surface in `plant/sensitivity.py`: free functions taking the plant,
  bound onto `Plant` as methods. New solve, steady-state or analysis code goes in those modules (or a new one bound
  the same way). `plant/sensitivity.py` only *consumes* the public solve API.
- **Bound functions keep their first argument named `self`**: `inspect.signature(Plant.solve)` is a pinned public
  contract (`tests/unit/test_api_signatures.py`).
- **The bound modules import nothing from `plant.py`** (it imports them): a
  helper both need lives in the lower module and `plant.py` imports it; a name
  that is an import path of `aquakin.plant.plant` stays re-exported from it.

### Wiring, topology and errors

- **Wire with `plant.connect(source, dest)` on `"unit.port"` endpoints** (port optional for a unit
  with one in that role); all endpoint parsing goes through `Plant._parse_endpoint`, which maps a
  `UnitGroup`'s ports to its members' (`plant/unit_group.py`; `plant-spec.md`). Influents enter only through
  `plant.add_influent(..., to=...)`, never as a `connect` source. Across models
  that are not the same or a pure unit rescaling (`UnitScalingTranslator`),
  `connect` requires an explicit `translator=`.
- **Raise the `plant/errors.py` taxonomy for a name or wiring guard**, not a bare
  `KeyError` / `ValueError`: `UnknownUnitError` / `UnknownPortError` for a name
  that does not exist, `WiringError` for an invalid request, `NoDigesterError`
  for a digester read on a plant without one. Each subclasses the built-in it
  replaced, so existing handlers keep working; detect the no-digester case by
  catching `NoDigesterError`, not `ValueError`.
- **Add order is free; recycles are detected, not declared**: `layout.build_topology` (every solve) sorts
  the units into `_unit_order` and cuts the back-edges, add order breaking ties. `_insertion_order` (raw add order)
  fixes the model blocks, the settled `_unit_order` the unit blocks (`settle_structure`); do not confuse the two.
- **The layouts are frozen values built in `plant/layout.py`** from the units and connections alone;
  `Plant` replaces each whole. Never change one in place; a new structure-derived layout goes there.
- `plant.check()` (`plant/plant_check.py`): an unfed port is an error (as `RecycleResolver._refuse_unfed_ports`), an
  unconsumed output information; a refusal `solve` makes up front goes through the same function (`volume_schedule_errors`, `inlet_flow_errors`). Advice goes in `PlantCheck.warnings`, one module per concern (`solids_check.py`: solids no TSS counts, a particulate a `SolidsSeparatingUnit` leaves out, a `SolidsCountingUnit` that adds the TSS state to its parts).
  **A port takes one stream, an outlet one material inlet** (taps exempt; `plant/wiring.py`, owner's decision): `connect` refuses a second, `check` reports it.

### The plant clock (`Plant(name, time_unit=...)`)

- **Every user-supplied quantity with a time in it is on the plant's clock**
  (`t_span`, flows, `kla`, `t_m`, SBR phases, PI integral times) unless it states its
  unit. Those are converted in `Plant._resolve_time_unit`: each `PlantTimeUnitAware` unit is
  told the clock (a record's `time_unit` goes through `TimeRecord.clock_factor`); influents are re-expressed.
- **Kinetic units scale the model's rates through `ModelTimeScaling`**; a factor
  of exactly 1 must return the term untouched (bit-identical), and
  `balance._reaction_terms_at` must apply the same factor the unit does.
- **A new unit with a built-in time constant implements `set_time_unit`** (converting its constant, as UV, the primary
  clarifier and Takács do), not `assumed_units`; **a published per-day default a user may leave unset is a
  `clock_defaults.day_default` field** (`None`; `fill_plant` gives it, marked `FilledDefault`, before a solve or `to_spec` reads it).
- **The plant holds the unit given, never a copy** (a later edit must reach it): one on two plants gets its clock back at each read (`fill_plant`, `tell_clock`).
- A missing `time_unit` is deprecated (inferred with a `FutureWarning`). The builders (`build_*`) pass `"d"`.

### Tracing, temperature and warm starts

- **Everything `solve` calls must trace**: `monte_carlo`, `compare_scenarios`,
  `dgsm` and `sobol_indices` jit the user's function. No `float()`, `np.asarray` or Python `if` on a
  `jnp`-built value in the solve path (`initial_state`, a `TemperatureModel`'s
  methods); Python scalars only for static layout data.
- **Seed a plant through `plant.initial_state(overrides=...)` or the shipped
  `bsm1_warm_start` / `bsm2_warm_start`**, never by indexing the private
  `_state_layout`. BSM2 should always be warm-started: the digester's long
  retention makes a cold start slow and stiff (it can hit the step ceiling).

### Reading results back

- **Discover names with the introspection API** (`plant.list_units()`, `list_ports()`,
  `list_species()`, `list_streams()`; before a solve, with a "did you mean?"), not the builder.
- **Species-indexed access is limited to units whose state leads with a concentration vector**, decided in one
  place, `Plant._is_concentration_unit` (the layout's `species_head`: the model's species, in its units, first).
  Other units (stateless units, the layered Takács settler) are read as streams, with an error that says so.
- **`plant.activated_sludge_reactors()` is the one definition of "the AS reactors"** (warm start, sizing, evaluation).
- **Streams are recomputed from saved states, never stored in the solution.** `plant.stream`, `plant.outputs_at`,
  `plant.derivative` and the RHS all go through the one `_resolve_streams`, vectorized over the saved times and
  cached on the solution (`Plant._stream_sweep`); do not add a per-stream or per-time loop.
- **A solution is read at the parameters it was solved with**: every solve (and restore) stores its full vector as
  `PlantSolution.params`, and a reader of a solution resolves `params` through `solution_parameters.solution_parameters`,
  never `plant.default_parameters()`. A test reading states at other parameters builds a `PlantSolution` without `params`.
- **A result built from a solution takes that solution's `time_unit`, never the model's**: pass `_requested_time_unit`, and to
  a `StreamSeries` also `_flow_time_unit=plant.time_unit`, for its flow (#1990; `tests/unit/test_result_time_unit.py`).
- **An evaluation finds a stream's role by its registered name** (`performance.ROLES`, effluent falling back to
  `effluent_endpoint`), never a unit's name (owner's decision, #1036); dosing by Protocol, and digesters by
  `biogas.digester_names`, summed over all (#1991). What is undeclared is left out and noted, never guessed (`missing_roles`).
- **`evaluate_bsm1` / `evaluate_bsm2` wrap `evaluate_plant`** (`Plant.evaluate`): a shared figure is computed
  once, in `performance.py`; only the effluent averages and bypass BOD stay in `bsm/`. A stream is read through
  `_Run.stream`, never `plant.stream`, so `evaluate_streams` (no states) shares it; one needing states takes a `_SolvedRun`.
- **Builders register engineering names for their streams** (`plant.register_stream`), and `effluent` must
  follow the builder's option-dependent `effluent_endpoint`. A derived output that is not a material port (the
  digester biogas, `plant.digester_gas`) gets its own accessor rather than a fake port.
- **Chart streams through `plant/charts.py`**: a solution (`solution_table`) and saved results
  (`saved_table`) become one table for `stream_chart`; never read channels for a chart another way.
  `compliance_chart` takes every number from `limit_inputs`, `limit_periods` and `check_limit`,
  as `evaluate_plant` does: never recompute a period mean for a chart.

### Shipped units

The unit classes are exported from `aquakin.plant` (their docstrings describe
them); the topic rules above cover IFAS / MBBR and the settlers. Deliberate:

- **`PrimaryClarifier` defaults to `t_m = 0`** (no inflow filter), because a
  standalone unit has no design inflow to seed the filter with; `build_bsm2`
  sets the benchmark `t_m` and `initial_flow`.
- **A unit never drops inflow it does not take.** An `SBRUnit`'s required `feed` mode routes it
  (tank, holding volume with an `overflow` port, or a batch schedule that `InletFlowCheckedUnit`
  checks before `solve`, refusing a miss); `VolumeScheduledUnit` refuses a schedule (influent-fed) that overfills or empties the tank.
- **A model declaring `gases:` has its gas phase in the unit** (`HeadspaceDigesterUnit`,
  `core/gases.py`); what a unit vents reaches the mass balance via `GasExportUnit`
  and `plant.digester_gas` via `BiogasHeadspaceUnit`.

**Parsing anything here goes through `core/lexer.py`.** `core/time_expr.py` and `plant/measures.py`
call `aquakin.core.lexer.tokenize`; do not write another tokenizer (`core.md`, not auto-loaded).
A language that compiles to a callable subclasses `time_expr.ClosureParser` (the control law does).

**The signal bus (`plant/signal_bus.py`).** Producers run in `order_signal_producers` order (after those
they list in `required_signals`; a cycle is a build error). A unit reading a user-named signal takes the name
as a setting (`Aeration(kla_signal=)`) and lists it in `required_signals`; one whose reads must be checked is
a `SignalCheckedUnit`. **A unit whose PI loop the plant wires is a `ControlLoopSource`**: do not write a
second materializer to `materialize_control_loops`. **Read a sensed stream only through `producer_inputs`
(`units.sensed_concentration`)**, never `states[sensor]`: right only for the species a `SensedUnit` declares
(`tests/integration/test_sensed_inputs.py`). A `StateSensor` (`Sensor`) publishes from its own state and reads
the swept stream in its `rhs`, so it senses any stream; a loop whose `sensor=` names one reads its signal.
**A unit that weighs a sensed stream with a model of its own (`SensedModelReader`) is evaluated through
`signal_bus.unit_as_run`**, never `plant.units[name]` with `_params_for_unit`: the tank's model may have been replaced.

**Operating settings are plant parameters `"<unit>.<setting>"`** (`FlowParameterized.parameter_settings`,
or extend `_setpoint_values`). Read one with `self._setting(name, params, t)` in every path and report
(which then takes `params`), never `self.<setting>`: the parameter is silently ignored there. Each has a case in
`tests/integration/test_operating_parameters.py`. One written as an expression is not a parameter (its named `constants`,
`NamedConstantsUnit`, are; `plant-solve.md` for the maps). A kinetic unit's static `T` is one, in kelvin like every plant
temperature: the model gets its own scale from `_static_conditions(params)` / `_model_T`, a kelvin reader
`static_temperature_K(params)`, never `_condition_arrays` or `conditions["T"]` (the model's units); `_coerce_params` refuses one on the other scale (`plant/temperature_check.py`, as an influent expression's T constants; a traced value cannot be checked). An influent has `"<influent>.T_offset"` (if it carries
T), then its `constants` (`Plant._parameter_owners` lists every owner): **sample one at the run's `params`**
(`flow_setpoint.influent_stream`, `plant_influent_over_times`, `influent_with_parameters`), never `series.at(t)`. **Sizes are opt-in** (`plant/sized.py`: `SizedUnit`, its `size_settings`, a `size_parameters: bool =
False` field): read one with `self._size(name, params)` (the built value when off, bit-identical) and outside the unit
with `unit_volume(plant, name, params)`, never `unit.volume`, which ignores the parameter.

**Units in the help.** Each setting has one numpydoc entry naming its unit, per day on the plant's clock (`(m³/d)`).

**Kinetic units share one reaction term (`plant/kinetic.py`).**

- **Every unit that evaluates a model in its `rhs` inherits `KineticUnit`** and
  gets its reaction term from `_reaction` (the model's `dCdt`, so the clip and
  positivity limiter apply, scaled to the plant clock). Never write
  `stoich.T @ rates` in a unit or in `balance.py`.
- **`rhs` passes `_reaction_conditions(inputs, signals)` to `_reaction`**; `balance._reaction_terms_at` calls the
  public `reaction_term` (the same pair, fed by `Plant._unit_inputs_and_signals`), so the balance integrates what the
  unit did. Override `_reaction_conditions` for static conditions (heated digester, SBR) and `_reaction` for extra
  parameter handling (the digester slaves `V_liq`).
- **A report rebuilt from a unit's state reads the temperature its kinetics ran at**, never its static `T`:
  `StaticReactionTemperatureUnit` (held there; its outlets via `kinetic.held_temperature_scalars`), else `ReactionTemperatureUnit`.
- **A unit whose temperature an operator sets inherits
  `AdjustableTemperatureUnit`**; the heated digester does not, so
  `Plant.set_temperature` leaves it alone. IFAS evaluates per compartment inside
  the biofilm RHS, which also calls `model.dCdt`.

**Sizes are checked at construction**: `_constants.check_positive` first in `__post_init__` (a zero, negative or infinite volume makes a steady state never end).

**Co-stripped gases (`Aeration(stripped=...)`).** `build_aeration_vectors` folds a gas into oxygen's
per-species vectors (kLa or gain times ratio); `C_s(T)` corrects oxygen only; `required_signals` must
de-duplicate. **`rhs` and `mass_balance` both call `aeration_term`**.

- **Read a tank's aeration through the `AerationUnit` readers** (`oxygen_kla`, `kla_vector`, `saturation_vector`,
  `stripped_gases`), never by a species name (`SO` vs `SO2`). They take the plant time `t`: a `time_phased`
  unit (the SBR) overrides `_aeration_spec`, `_kla`, `_aeration_conditions`. Energy and N₂O take volumes from
  `aeration_history.tank_volumes` / `mixed_volumes` (fixed, else from the state).
- **The stored and reported kLa is the clean-water kLa** (`cstr.clean_water_kla`); only `cstr.delivered_kla` applies
  `alpha` and `kla_theta`. Never fold `alpha` into `kla_shape` or a gain. Blower / air-flow / mixing read clean-water; BSM `AE`, delivered.
- **An open-loop `kla` is the parameter `"<tank>.kla"`** (`_kla(params)`), and `alpha`, `beta`, `do_sat` are
  parameters in every mode: read the aeration through `_vectors(params)` and pass `params` to the kLa readers.
- A connection into a unit with no output ports (a sensor, a controller) is a tap (`wiring.is_tap`): it reads the stream, and the
  outlet still counts as leaving the plant (`check`'s `dangling_outputs`, the balance, a saved run). The editor keeps the same rule (`Flowsheet._takes`, `UnitNode.vue`).

**Builders on other models.** `build_bsm1` and `build_a2o` take clarifier solids from
`_constants.solids_species` (never a fixed list; it reads each species' `phase`, never its name), which
must return the ASM1 constants unchanged for ASM1's particulates, so ASM1 stays bit-identical. Every TSS
(`derived_TSS`, `design.tss_of`, the measured `TSS` channel) reads `_constants.tss_weights`, the clarifiers' basis.

**Shared numeric constants (`plant/_constants.py`).** Use `EPS_Q` for every weighted
division guard and `SECONDS_PER_DAY` / `HOURS_PER_DAY` / `MINUTES_PER_DAY` for time
conversions, never an inline literal. Do **not** fold a physically meaningful floor
into `EPS_Q` (the minimum settler depth, `PrimaryClarifier._removal_fraction`'s flow
and `log` floors, the `ifas` / `takacs` probe floors): each is a modelling choice.
