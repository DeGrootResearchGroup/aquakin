---
paths:
  - "aquakin/plant/units_check.py"
  - "aquakin/plant/balance.py"
  - "aquakin/plant/metrics.py"
---

# Rules — plant audits (unit audit, mass balance)

`plant.check_units()` and `plant.mass_balance()`. Split out of `.claude/rules/plant.md`.

- **Unit audit — `plant.check_units()` (`plant/units_check.py`).** Stream
  concentrations cross units unconverted (beyond the translators below), so a
  concentration mismatch inside a unit is silent; the audit compares *declared* units on static metadata only (never
  the jitted solve) and returns a `PlantUnitsReport` (`errors` / `warnings`
  of `PlantUnitIssue`). A unit that reads some settings unconverted by a rule
  a user can trip unawares declares `UnitsAdvisoryUnit.units_advisories(time_unit)`,
  reported as warnings, and raised by every solve as a `UserWarning` (`units_check.warn_unit_advisories`,
  from `Plant._resolve_time_unit`, so once per plant structure; owner's decision, #1479) (a Takács settler whose own `settling_params` switch off the
  BSM-default conversions on an hourly plant or a non-g/m3 model; every
  `AerationUnit`, whose `do_sat` is read in its oxygen's unit while its
  default 8.0 is g/m3: `cstr.oxygen_saturation_advisories`).
  Checks: on a plant without `time_unit`, every model's
  `time_unit` agrees; a unit implementing the `AssumedUnits` hook
  (`assumed_units() -> {species: unit}`) gets them — only *fixed* internal
  concentration-basis assumptions belong there, never a user-supplied number
  in any consistent unit. The thickener and Takács convert a mass-per-volume
  solids unit (below) and list only the species they could not convert;
  each model's own
  `check_units()` is rolled up as warnings. All comparisons go through the
  scale-aware `aquakin.units_match` (`mg/L` = `g/m3` ≠ `kg/m3`; a currency is
  compared only when both sides state one). `plant.check()` carries the
  findings (`PlantCheck.unit_issues` / `.unit_errors`; unit errors make `.ok`
  false and `raise_on_error` raises `UnitsError`).
  `connect` / `add_influent` also reject an explicit translator whose
  `source_model` / `target_model` species list differs from the endpoint's
  (`WiringError`; a different instance with the same species is accepted).
  When a new unit's internals hard-code a concentration basis (a `g/m3`
  constant), prefer converting: fold `_constants.grams_per_m3_factors(model,
  species)` into the species' weights at construction, as `IdealThickener`
  (its `_tss_vec`) and `TakacsClarifier` (its `_part_tss_factors`, only
  while `settling_params` are the BSM defaults and only for species with a
  nonzero TSS factor) do — the per-species flux split and the lumped-TSS
  inventory are ratios, so the species stay in the model's units. A factor
  of exactly 1 is not applied (bit-identical). A unit that is not a mass per
  volume (moles; the schema default `mol/L` of a toy model) gets factor 1 and
  is returned by the unit's `assumed_units` (its `_unconverted_tss`), so the
  audit reports it instead of the unit refusing to build. `assumed_units` is
  for what cannot be converted. **A plant metric that weighs `g/m3`** (the
  EQI weights) or turns `g` into `kg` reads the stream through
  `_constants.grams_per_m3(C, model)` first (EQI, `sludge_metrics`, sludge
  production, the N2O flux, the dosed COD), never a bare `1e-3` on the
  model's values; a sum across species in different units (TKN) is taken on
  that basis too. **A figure labelled per day** (kg/d, kWh/d, an SRT in d)
  takes its flows through `_constants.per_day(rate, plant.time_unit)`: a
  stream's `Q` is per the plant's clock, so an hourly plant's figures were
  once per hour; a helper that integrates a rate takes `time_unit=`.
  **Same species,
  different units:** `_default_translator` (behind `connect` /
  `add_influent`) inserts a `translators.UnitScalingTranslator` (diagonal
  per-species `unit_scaling` factors, `None` when all are 1) when
  `_same_species_other_units` holds (identical species lists, some unit
  string differs), raising `WiringError` on an unconvertible pair; identical
  units on two instances still hit the "different instances" error. It is
  diagonal, so inside a recycle loop the per-model grouping of the affine
  seed is only approximate across models and the adaptive `recycle_tol`
  solve converges it. **Translators convert instead of
  being checked:** `ASM1toADM1` / `ADM1toASM1` (`plant/interfaces.py`) keep
  their equations in fixed *working units* (`_ASM1_UNITS`: g/m3, SALK mol/m3;
  `_ADM1_UNITS`: kg/m3, kmol/m3) and `_unit_scales` derives per-species
  factors from the models' declared `species_units` via
  `utils.units.conversion_factor` at construction (`x_working = f·x_model`;
  applied on the way in, divided out on the way out). It returns `None` when
  every factor is exactly 1 (every shipped model), so `translate` skips the
  multiply and stays bit-identical; an unconvertible unit (mass vs moles, two
  different currencies) raises `ValueError` at construction, an unreadable
  one warns and is taken to be the working unit. Because the factors come
  from the models a translator was *built* with, `connect` also requires
  those models to declare the same units as the endpoints'
  (`_check_translator_endpoints`). A new translator should follow the same
  pattern rather than hard-code a model's scale. **Influents convert too:**
  `InfluentSeries.__post_init__` (`_convert_to_model_units`) converts declared
  `units` to the model's — `t` to `model.time_unit`, `Q` to `m3/<time>`, `T`
  to K (a Celsius unit, by `utils.unit_convert.temperature_scale`, is offset
  by `core.temperature.ZERO_CELSIUS`), each species to `model.species_units` — via `conversion_factor`, multiplying only
  when a factor differs from 1 (so the BSM loaders, already in ASM1 units, stay
  bit-identical). A different quantity or an unreadable unit raises; a target
  the model leaves unknown (blank/unreadable species unit, no inferable time
  unit) keeps the declared unit and the data unchanged. `units` afterwards
  records the converted units, so `dataclasses.replace` is idempotent. The
  audit therefore has no influent check. The plant then moves each series
  onto its clock with `InfluentSeries.in_time_unit` (built via
  `dataclasses.replace(..., units=None)` so construction does not convert
  back to the model's time unit).
- **Results-level mass-balance closure — `plant.mass_balance(sol, …)` (#150).**
  The first thing an engineer does with a result: *does what went in equal what
  came out + what left as gas + what accumulated?* Returns a `MassBalance`
  (`aquakin.plant.balance`, exported as `aquakin.MassBalance` /
  `aquakin.ComponentBalance` / `aquakin.mass_balance`) with, per component (COD
  / N / P), the **inflow** (influents), **outflow** (terminal/dangling material
  streams — effluent, wasted sludge, disposal cake), **gas** (O₂ transferred in
  by aeration, the digester biogas, denitrification N₂, and any gas co-stripped
  by `Aeration(stripped=...)` (`gas_detail["stripped_<q>"]`, the stripped
  species' transfer dotted with their content, for every requested component,
  as venting is: both go through `balance._component_rows`, so stripped CO₂
  reaches a C balance; only the reaction integral `R` is limited to COD
  and N) — computed from each unit's
  own `aeration_term`, as its `rhs` adds it, and a reaction-production integral over the reactive units, with
  the digester deliberately excluded from the N gas term since it has no N gas
  phase; plus what a `GasExportUnit` vents through its own gas phase,
  `gas_detail["gas_export_<q>"]`, integrated from its `gas_export`) and
  **accumulation** (ΔInventory across every unit — reactor / clarifier
  / digester liquid+headspace at `V_liq`/`V_gas` / storage / Takács blanket).
  `_unit_inventory` **dispatches on unit-implemented contracts, never on private
  state layout** (#505): a unit whose state layout is non-trivial declares
  **`component_inventory(state, content, params)`** returning its own
  `{component: grams}` — the layered **`TakacsClarifier`** (blanket summed over
  layers, both `composition_mode`s + `soluble_holdup`) and the
  **`ADM1DigesterUnit`** (liquid states at `V_liq`, the three gas-headspace states
  at `V_gas`, via its own `_state_volume_vector(params)` which its `reaction_volumes`
  also reuses for the reaction integral), the **`SBRUnit`** (the tank at its
  `V`, plus a `feed="storage"` holding volume, `[C_s, V_s]` at the state's
  tail: an inflow the unit holds is inventory, so the balance needs no SBR
  case), and the **`HydraulicDelayUnit`** (its held loads in transit, `tau·L`, at the
  run's `"<unit>.tau"`). A unit holding a single well-mixed
  liquid volume (`StorageTank` / `MBRUnit`, whose states are
  `[C…, scalar(s)]`) instead declares that volume through **`liquid_volume(state)`**,
  so its inventory is `V·C` (`PrimaryClarifier` too, returning its fixed `volume`,
  since its filter state trails the concentrations); a plain concentration-vector
  unit (`CSTRUnit`) falls through to the generic `volume·C`. This completes the
  inversion `liquid_volume` started — the balance no longer reaches into
  `_part_block_size` / `_n_part` / `param_index["V_gas"]` etc., and a unit with a
  new state representation participates by implementing `component_inventory`
  rather than editing the balance helper. Contract covered by
  `test_mass_balance_plant.py::test_stateful_units_own_their_component_inventory`.
  `imbalance = in − out − gas − accumulation` is the closure; `mb["N"]`,
  `mb.closed(rtol)`, `mb.summary()`, `mb[q].relative_imbalance`. The
  per-name breakdowns (`inflow_by_source`, `outflow_by_outlet`,
  `accumulation_by_unit`) are what the totals are summed from, in order, so the
  totals stay bit-identical to summing the terms directly: compute a total from
  its breakdown, never separately. Everything is on
  one canonical g basis (g COD / g N / g P), so the ASM water line (g/m³) and the
  ADM digester (kg/m³, kmol/m³) sum via `aquakin.canonical_content`, which
  reads `model.composition` (a declared `composition:` at the run's
  parameters, else `aquakin.composition_table`, the shipped per-species COD/N/P content tables;
  `composition_table(net, electron_acceptor_cod=False)` = lab COD, the default
  `True` = the electron-equivalent convention `check_conservation` wants;
  `params=` reads a calibrated/BSM-specific composition such as `i_XB`). It
  scales each species by its declared unit against the unit its content is
  stated per (the shipped base's, else g/m³ or mol/m³), so ASM1 with kg
  biomass sums alike; the measurement labels of results come from
  `measures.channel_unit` (`saved/index.measure_units`), never from the
  species' units. Closes
  BSM1 to ~1e-7 and BSM2 (two models, biogas, recycles) to COD ~0.08% / N
  ~0.03% at steady state; the gas integrals are exact at steady state and
  otherwise accurate to the `t_eval` sampling. **Exception: a lumped-TSS
  inventory is approximate in N and P, and the balance must say so.** A
  `TakacsClarifier` with `composition_mode="lumped_tss"` has no blanket
  composition, so `component_inventory` values its N/P at the model-default
  solids composition (COD is exact); off steady state that leaves an N/P
  closure error that does not shrink with `t_eval` (2.2e-3 relative N on BSM1,
  days 1–3 from the warm start; zero at steady state). Do not tighten a
  transient N/P closure test on such a plant; use `per_species` or balance at
  steady state. A unit whose inventory only estimates a component declares
  `units.ApproximateInventoryUnit` (`inventory_caveats() -> {component: note}`)
  and `mass_balance` copies each note into that component's
  `ComponentBalance.notes` (printed by `summary()`); never detect the case by
  probing a unit's class or private state. **The closure cannot see a
  non-conserving model**: the gas term is what the reactions remove, so mass a
  reaction creates is booked as gas. `mass_balance` therefore adds to `notes`
  each reaction `check_conservation` flags (at the run's parameters) and a gas
  term below `-NEGATIVE_GAS_RTOL` of the throughput; it refuses a solution that
  spans no time (one saved point), over which every term is zero. **A unit that
  reacts in more than one compartment returns the whole unit's reaction** from
  `reaction_term` (IFAS: bulk plus each layer weighted by its film volume, from
  the same compartment rates `rhs` uses), never the bulk's alone. **The reaction integral must run
  each unit's kinetics at the conditions its `rhs` used** (the inlet or
  heat-balance operating temperature, not the static `T`): `_reaction_terms_at`
  rebuilds the unit's inputs and signals with `Plant._unit_inputs_and_signals`
  and calls the unit's `reaction_term`; evaluating at static conditions
  leaves a spurious imbalance whenever the feed temperature differs.
  **The gas term dispatches on two Protocols, never on attributes**
  (`hasattr(unit, "aeration")` once left the SBR out, #852):
  `units.ReactionBalanceUnit` (`reaction_term`, `reaction_volumes(state,
  params)`, `reaction_gas_components`; `KineticUnit` implements it, so every
  kinetic unit takes part, and the digester narrows the components to COD and
  its volumes to `_state_volume_vector`) and `units.OxygenTransferUnit`
  (`oxygen_transfer(t, state, inputs, params, signals) -> (oxygen, stripped)`
  per volume, `required_signals`; `AerationUnit` and the SBR). Both are read at each
  saved time by `boundary_flux.boundary_terms_at` from the `unit_sweep` the `rhs` reads, fed what `rhs` is fed, so
  `AerationUnit.oxygen_transfer` returns its `aeration_term` (temperature
  correction and declared gases included) rather than rebuilding `kla*(sat-C)`. A variable-volume or
  time-phased unit must read its volume and phase from the `state` and `t` it
  is given, through the same helper its `rhs` uses (the SBR's `aeration_term(..., t)`,
  `_phase_index`), so the balance integrates the term the solve did. **This is
  the tool that found the ADM1 nitrogen transcription error** (see the `adm1`
  model note).
  **Integrate across a phase switch on both sides of it** (`balance._split_at_switches`):
  a `CycleEventSource` unit's flows and aeration step at its switches, and a trapezoid across a step is
  first order in the save spacing; every per-time term runs over the saved times plus a point either side
  of each switch, so a new per-time term reads `t` and the states from the solution `mass_balance` passes it.
  **A liquid outlet carries no headspace state** (the ADM1 digester zeroes its gas states in the effluent,
  as the headspace digester's outlet has none), and `balance._flux` counts no gas-phase species at a
  boundary, in or out: no unit takes gas from its feed.
  **Every per-time term is one `jax.vmap` over the saved times, never a loop
  over them** (#1287): every flux term from `boundary_flux.boundary_terms` (one `unit_sweep` per
  saved time), the dose through `dose_flow_series`, then one trapezoid. A new flux term joins
  `BoundaryTerms`, read from that sweep, never a reconstruction of its own. A loop
  with an eager call per time took minutes on a run saved every 15 min, so
  those unit methods must trace (no `float()` of the state or parameters).
- **`Plant.solve(balance=True)` integrates the same terms on the solver's stages** (`boundary_flux.flux_integrand`,
  a `Quadrature`; `PlantSolution.boundary_flux`), and `mass_balance` reads them (`_integrated_flux_terms`) whenever a
  solution has them, else the trapezoid (`_sampled_flux_terms`); both feed `_gas_terms`. A new flux term goes in
  `BoundaryTerms`, `flux_rates` and both readers, never in one path only. The flux states never change the solved
  states: keep them out of the step (`integration.md`), and a solve route that cannot carry them refuses `balance=True`.
  A solution cut to fewer saved times cuts its `boundary_flux` the same way (`BoundaryFlux.rows`).
- **`derived_COD` / `derived_BOD` (`metrics.py`) read the model, never a list
  of species names**: COD content from `_constants.cod_content` (the
  composition, else the declared units), each species' biodegradable share from
  the stoichiometry (`metrics._biodegradable_weights`). What the model does not
  determine raises, naming `substrate="COD"`; a skipped species silently
  under-counts the ASM2d F:M load. ASM1 keeps the Copp expression's
  evaluation order, so BSM1 / BSM2 stay bit-identical.
