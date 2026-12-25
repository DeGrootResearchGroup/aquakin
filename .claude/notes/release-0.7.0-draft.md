# Draft release notes for 0.7.0

Drafted 2026-12-25 from the 249 fragments on `main` at `73cf126e`. It is a
proposal for the owner to edit: nothing here is released, and `CHANGELOG.md` and
the fragments are untouched.

**Version: 0.7.0.** It removes public settings and hooks, changes defaults and
moves most models' numbers, so a patch release (0.6.1) would mislead. Before 1.0
such changes go in a minor release, as 0.2.0 to 0.6.0 did.

---

## [0.7.0] - YYYY-MM-DD

This release is about getting the right number, and saying so when it cannot.
BSM1 now runs the benchmark's own parameters and reproduces its published
results. Many shipped models were checked against their sources and corrected,
the activated-sludge models respond to temperature, and units are checked or
converted where a wrong one used to give a wrong answer silently. New: published
parameter sets loaded by name, a mass balance integrated with the solve, aqueous
ion pairing, and adding or removing species and reactions in the editor.

**Before you upgrade.** Most results change. The main causes:

- **BSM1**: tank-5 ammonia is 1.73 g N/m³ (was 0.46). Pass
  `params=model.default_parameters()` for the old numbers.
  A BSM1 flowsheet you saved earlier keeps the old numbers, rerun or not: start
  a new project, or give its `asm1` entry the benchmark's `parameters:`.
- **Models with new numbers at their defaults**: `adm1` (and so BSM2, by about
  1% in the digester), `asm2d_chemp`, `asm2d_tud`, the `asm3_2step` family,
  `asm3_biop`, `asmn_n2o`, `ozone_bromate`, `uv_h2o2`, `wats_sewer` and every
  `precipitation_*` model. `asm1`, `asm3` and, above 1 mol/m³ of alkalinity,
  `asm2d` are unchanged at 20 °C.
- **Fits**: `calibrate` and `profile_likelihood` no longer apply a model's
  priors unless you pass `priors=aquakin.PriorConfig()`.
- **Saved BSM2 flowsheets do not open** until `fnaa`, `fnxc`, `fnbac`, `fxni`
  and `fsni_adm` are deleted from their two translators (see Removed).
- **Nearly every saved study reads as out of date** and needs one rerun. Its
  saved results can still be read.
- **Your own model files** must give a temperature condition its `units:`
  (`K` or `degC`), and `uv_h2o2` now needs a `pH` condition.
- **Your own plant units** must declare `state_layout()` and
  `compartment_volumes()` (see Removed).

### Added

- Published parameter sets by name: `aquakin.load_model("asm3",
  parameter_set="koch_2000")`, listed by `aquakin.parameter_sets("asm3")`. The
  benchmark's ASM1 parameters are the set `"bsm"`. A set is a starting point for
  calibration. A model loaded with a set cannot be written to a flowsheet file
  yet. ([#1740](https://github.com/DeGrootResearchGroup/aquakin/issues/1740))
- `Plant.solve(..., balance=True)` integrates everything that crosses the
  plant's boundary on the solver's own steps, and `Plant.mass_balance` reads it.
  On BSM1's dry-weather day the balance closes to 1e-10 instead of 2 to 8%. ([#1627](https://github.com/DeGrootResearchGroup/aquakin/issues/1627))
- The editor's model panel adds and removes species and reactions, and shows a
  model as a Petersen matrix you can edit. A shipped model is saved as a new
  project model that extends it. An edit that would break the flowsheet, a study
  or another model is refused, naming it. `CompiledModel.petersen_matrix()` gives
  the matrix in Python, with `to_markdown()` and `to_latex()`. ([#929](https://github.com/DeGrootResearchGroup/aquakin/issues/929), [#1799](https://github.com/DeGrootResearchGroup/aquakin/issues/1799))
- Aqueous ion pairing in a `precipitation:` block (`ion_pairs:`): calcium and
  magnesium with carbonate, phosphate and hydroxide. `activities:` exposes an
  ion's free activity to a rate you write. ([#1692](https://github.com/DeGrootResearchGroup/aquakin/issues/1692), [#1718](https://github.com/DeGrootResearchGroup/aquakin/issues/1718))
- A flowsheet's model entry can give `parameters:`, that plant's defaults for
  some of the model's parameters. `bsm1_parameters(plant)` returns the
  benchmark's. ([#1338](https://github.com/DeGrootResearchGroup/aquakin/issues/1338))
- An `InfluentExpression` takes named `constants`, each a plant parameter, so a
  sensitivity or a calibration can move a load pattern's mean, amplitude or
  phase. ([#1388](https://github.com/DeGrootResearchGroup/aquakin/issues/1388))
- Units on data. Study tables may state them in the header (`SNH [mg/L]`,
  `t [h]`), as `to_csv` writes them; noise levels take `sigma_units`; signal and
  noise records take `time_unit`; and a saved fit records its units. ([#1450](https://github.com/DeGrootResearchGroup/aquakin/issues/1450))
- `time_unit=` on the energy, dosing and blower helpers, for a rate given per
  hour or per minute. ([#1449](https://github.com/DeGrootResearchGroup/aquakin/issues/1449))
- `aquakin.identifiability(fim, bound="full")` reports the full Cramér-Rao bound,
  and `condition_number` how far to trust it. The default bound leaves out nearly
  flat directions, so it can be optimistic for a large model. ([#1367](https://github.com/DeGrootResearchGroup/aquakin/issues/1367), [#1420](https://github.com/DeGrootResearchGroup/aquakin/issues/1420))
- `calibrate`, `profile_likelihood` and the design tools can free initial
  conditions alone (`free_params` may be empty). ([#1747](https://github.com/DeGrootResearchGroup/aquakin/issues/1747))
- `aquakin.units_coverage(model)` lists what the unit check could not check. ([#1448](https://github.com/DeGrootResearchGroup/aquakin/issues/1448))
- `IntegratorConfig(persistent_newton=True)` gets a stiff solve past a sharp turn
  in a rate, such as iron reaching its hydroxide solubility. Off by default;
  plant sensitivities do not take it yet. ([#1354](https://github.com/DeGrootResearchGroup/aquakin/issues/1354), [#1381](https://github.com/DeGrootResearchGroup/aquakin/issues/1381))
- Warnings you can filter: `aquakin.ModelFileWarning` for anything a model file
  raises on load, and `aquakin.StoreLimitWarning` for a steady state whose poly-P
  or glycogen exceeds the maximum the model is written for. ([#1715](https://github.com/DeGrootResearchGroup/aquakin/issues/1715), [#1821](https://github.com/DeGrootResearchGroup/aquakin/issues/1821))
- `StepBudgetError` and `StepCollapseError` can be imported from
  `aquakin.integrate`. A collapse names the time, the process and the unit that
  caused it. ([#1409](https://github.com/DeGrootResearchGroup/aquakin/issues/1409), [#1401](https://github.com/DeGrootResearchGroup/aquakin/issues/1401), [#1406](https://github.com/DeGrootResearchGroup/aquakin/issues/1406), [#1821](https://github.com/DeGrootResearchGroup/aquakin/issues/1821))
- `SBRUnit(aeration=SBRAeration(...))`: alpha, beta, pressure and temperature
  corrections, as other aerated tanks have. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- `Plant.remove_influent(name)`. Deleting from `plant.influents` is refused. ([#1412](https://github.com/DeGrootResearchGroup/aquakin/issues/1412))
- A model file can declare what used to be guessed from species names:
  `nitrogen_form`, `lumped_tss`, `dissolved_gas`, a population's `store_limits`,
  and a positivity threshold per species. ([#1480](https://github.com/DeGrootResearchGroup/aquakin/issues/1480), [#1613](https://github.com/DeGrootResearchGroup/aquakin/issues/1613), [#1614](https://github.com/DeGrootResearchGroup/aquakin/issues/1614), [#1761](https://github.com/DeGrootResearchGroup/aquakin/issues/1761), [#1821](https://github.com/DeGrootResearchGroup/aquakin/issues/1821))
- `asm2d`, `asm2d_chemp` and `asm2d_tud` give nitrifiers their own phosphate
  affinity (`KP_AUT`, `KP_A`), and `asm2d` and `asm3_biop` give the PAOs their
  own half-saturation constants. In `asm2d` they equal the constants they
  replace, so its results do not change. ([#1771](https://github.com/DeGrootResearchGroup/aquakin/issues/1771), [#1819](https://github.com/DeGrootResearchGroup/aquakin/issues/1819), [#1484](https://github.com/DeGrootResearchGroup/aquakin/issues/1484))
- `TakacsClarifier(tss_factors_per_model_unit=True)`, for solids held in moles. ([#1484](https://github.com/DeGrootResearchGroup/aquakin/issues/1484))
- ADM1's carbon can be audited with `check_conservation(quantities=["C"])`. ([#1489](https://github.com/DeGrootResearchGroup/aquakin/issues/1489))
- `examples/pna_intermittent_aeration.py`: partial nitritation/anammox under an
  aeration cycle.

### Changed

**Plants**

- `build_bsm1()` and `build_bsm1_closed_loop()` run an ASM1-named model with the
  benchmark's parameters, not `asm1`'s 20 °C textbook defaults. At the open-loop
  steady state tank 5 has 1.73 g N/m³ of ammonia (was 0.46) and 10.4 of nitrate
  (was 11.6). ([#1338](https://github.com/DeGrootResearchGroup/aquakin/issues/1338))
- An IFAS or MBBR film built without `biofilm_initial` starts at a biofilm's
  density (10⁴ g COD/m³) rather than suspended-liquor concentrations, which
  understated removal badly. Film density counts only solids that carry COD. ([#1474](https://github.com/DeGrootResearchGroup/aquakin/issues/1474), [#1544](https://github.com/DeGrootResearchGroup/aquakin/issues/1544), [#1643](https://github.com/DeGrootResearchGroup/aquakin/issues/1643))
- The ASM1-ADM1 interfaces read their nitrogen contents from the connected
  models' parameters, so nitrogen stays conserved when one is moved. (`ParameterizedTranslator`
  lets your own translator do the same.)
- Defaults published per day (the DO loop's tuning and kLa limits, dosing loops,
  a headspace's `kla` and `k_p`, a settler's `remix_rate`) are converted to the
  plant's clock. Plants on a day clock are unchanged. ([#1590](https://github.com/DeGrootResearchGroup/aquakin/issues/1590), [#1796](https://github.com/DeGrootResearchGroup/aquakin/issues/1796))
- `plant.evaluate` heats digester feed to the digester's own temperature, not
  always 35 °C. BSM2 is unchanged. ([#1592](https://github.com/DeGrootResearchGroup/aquakin/issues/1592))
- `Plant.steady_state(influent_time=...)` warns outside the influent record, and
  `Plant.solve(events=...)` takes `solver=` and `persistent_newton=`. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- IFAS tanks and headspace digesters can be read by species. ([#1627](https://github.com/DeGrootResearchGroup/aquakin/issues/1627))

**Models**

- `asm2d_tud` matches Meijer's (2004) TU Delft model: poly-P storage, glycogen
  formation, the PAOs' own constants, temperature coefficients per process, and
  anoxic acetate uptake at 12 per day (was 1.2, a tenfold error). Nitrifiers have
  no alkalinity switch, so `SHCO` can go negative with a low-alkalinity influent.
  `KHCO_A` is removed. ([#1547](https://github.com/DeGrootResearchGroup/aquakin/issues/1547), [#1650](https://github.com/DeGrootResearchGroup/aquakin/issues/1650), [#1821](https://github.com/DeGrootResearchGroup/aquakin/issues/1821))
- `asmn_n2o` oxidizes ammonia by Hiatt & Grady's (2008) law. The previous one
  washed nitrifiers out of mainstream plants. ([#1693](https://github.com/DeGrootResearchGroup/aquakin/issues/1693))
- `asm3_2step_anammox`: maximum growth rate 0.065 1/d at 33 °C (was 0.08 at
  20 °C, three to four times too fast) and oxygen inhibition constant 0.002
  g O₂/m³ (was 0.01). Anammox needs sludge retention and tolerates much less
  oxygen. ([#1484](https://github.com/DeGrootResearchGroup/aquakin/issues/1484), [#1653](https://github.com/DeGrootResearchGroup/aquakin/issues/1653))
- `uv_h2o2` carries the HO₂• and carbonate radicals and needs a `pH` condition.
  H₂O₂ is lost at a quantum yield of about 1, not 1.5. The state has three more
  species, so extend a vector built by position. ([#1655](https://github.com/DeGrootResearchGroup/aquakin/issues/1655))
- `ozone_bromate` carries the carbonate radical, and its ozone decay and HOBr
  oxidation follow their sources. Ozone decays 2.5 times as fast through its
  hydroxide path, and bromate results change. Give the water's
  carbonate as `C_T` and leave it out of `OH_scavenging`. The state has two more
  species. Do not rely on it for natural or low-bromide water: at 0.22 mg/L of
  bromide it gives about four times the measured bromate. ([#1597](https://github.com/DeGrootResearchGroup/aquakin/issues/1597), [#1656](https://github.com/DeGrootResearchGroup/aquakin/issues/1656), [#1756](https://github.com/DeGrootResearchGroup/aquakin/issues/1756), [#1801](https://github.com/DeGrootResearchGroup/aquakin/issues/1801))
- `precipitation_struvite_calcite`: calcite rate constant 3.6 /d (was 10), and
  calcium and magnesium pair with carbonate, phosphate and hydroxide. ([#1691](https://github.com/DeGrootResearchGroup/aquakin/issues/1691), [#1692](https://github.com/DeGrootResearchGroup/aquakin/issues/1692))
- Ferric hydroxide's pKsp is 37.4 (was 38.8) in `precipitation_metal_phosphate`,
  its two variants and `asm2d_chemp`, so more of a ferric dose binds phosphate. ([#1691](https://github.com/DeGrootResearchGroup/aquakin/issues/1691))

**Calibration and analysis**

- `calibrate`, `profile_likelihood` and `Plant.calibrate` apply no priors by
  default. The shipped priors are centred on textbook values and pulled fits away
  from a plant run at others. New studies do the same. ([#1586](https://github.com/DeGrootResearchGroup/aquakin/issues/1586))
- Plant fits, Fisher information, profiles and sensor ranking start at `t = 0`,
  not at the first observation. Pass `t_span` for data late on the plant's
  clock. ([#1595](https://github.com/DeGrootResearchGroup/aquakin/issues/1595), [#1468](https://github.com/DeGrootResearchGroup/aquakin/issues/1468))
- `check_conservation()` and `check_nitrogen()` report a reaction whose residual
  exceeds 0.1% of its largest term, instead of a fixed 0.01 in the model's
  units. ([#1531](https://github.com/DeGrootResearchGroup/aquakin/issues/1531))
- `check_units()` checks more: scale mismatches, exponents and their bases,
  oxygen and settling settings on a plant in other units, and a chlorine CT table
  on a plant whose clock is not minutes. ([#1448](https://github.com/DeGrootResearchGroup/aquakin/issues/1448), [#1449](https://github.com/DeGrootResearchGroup/aquakin/issues/1449), [#1345](https://github.com/DeGrootResearchGroup/aquakin/issues/1345))
- `solve_steady_state` and `ptc_forward` scale convergence by the starting state
  (`scale_floor=None`). Pass `1.0` for the old absolute test. ([#1471](https://github.com/DeGrootResearchGroup/aquakin/issues/1471))

**Files and input**

- A temperature condition must declare `units: K` or `units: degC`. A
  temperature on the other scale is refused wherever it is given. ([#1445](https://github.com/DeGrootResearchGroup/aquakin/issues/1445), [#1476](https://github.com/DeGrootResearchGroup/aquakin/issues/1476), [#1556](https://github.com/DeGrootResearchGroup/aquakin/issues/1556), [#1591](https://github.com/DeGrootResearchGroup/aquakin/issues/1591))
- `read_influent_csv` reads a file with a header by its column names and units,
  and refuses unknown, repeated or missing columns. It used to read some of them
  by position, taking the flow from the alkalinity column, for one. ([#1469](https://github.com/DeGrootResearchGroup/aquakin/issues/1469), [#1641](https://github.com/DeGrootResearchGroup/aquakin/issues/1641), [#1688](https://github.com/DeGrootResearchGroup/aquakin/issues/1688), [#1806](https://github.com/DeGrootResearchGroup/aquakin/issues/1806))
- Composition contents are grams per gram, or per mole, in every model: ADM1's
  nitrogen reads 14 times and its carbon 12 times what it did. ([#1614](https://github.com/DeGrootResearchGroup/aquakin/issues/1614))
- `remove:` in a derived model applies before the merge, and also drops a removed
  species' coefficients. ([#929](https://github.com/DeGrootResearchGroup/aquakin/issues/929), [#1483](https://github.com/DeGrootResearchGroup/aquakin/issues/1483), [#1642](https://github.com/DeGrootResearchGroup/aquakin/issues/1642))
- A CSV from `to_csv` heads its time column with the unit (`t [d]`). ([#1450](https://github.com/DeGrootResearchGroup/aquakin/issues/1450))
- A `speciation:` block's `n_iter` must be at least 20. ([#1341](https://github.com/DeGrootResearchGroup/aquakin/issues/1341))
- A species may not be named `Q` or `T`. ([#1596](https://github.com/DeGrootResearchGroup/aquakin/issues/1596))
- `equinox` and `lineax` are declared dependencies. ([#1347](https://github.com/DeGrootResearchGroup/aquakin/issues/1347))

**Speed**

- A solve with `events=` compiles once over starts of different scale, and the
  editor's study dialogs open in about 0.3 s (was 2 s). ([#1548](https://github.com/DeGrootResearchGroup/aquakin/issues/1548), [#1549](https://github.com/DeGrootResearchGroup/aquakin/issues/1549))

### Deprecated

- `aquakin.fit`: call `aquakin.calibrate`. ([#1450](https://github.com/DeGrootResearchGroup/aquakin/issues/1450))
- `tol=` of `check_conservation()` and `check_nitrogen()`: pass `atol=`. ([#1531](https://github.com/DeGrootResearchGroup/aquakin/issues/1531))

### Removed

- The interface settings `fnaa`, `fnxc`, `fnbac`, `fxni` and `fsni_adm`.
  Flowsheets saved by 0.6.0 or earlier that link ASM1 and ADM1, BSM2 among them,
  name all five and are refused. Delete those lines. If you had changed a value,
  set the model parameter the message names.
- For writers of plant units: the hooks `LiquidVolumeUnit`,
  `ComponentInventoryUnit` and `ApproximateInventoryUnit`, with the units'
  `liquid_volume`, `component_inventory` and `inventory_caveats`. Declare
  `state_layout()` and `compartment_volumes(state, params)` instead, by
  inheriting `DeclaredStateUnit` or `StatelessUnit`; `Plant.add_unit` refuses a
  unit without them. ([#1627](https://github.com/DeGrootResearchGroup/aquakin/issues/1627))
- `pKa_HNO2` of `asm3_2step_n2o` and `asm3_2step_n2o_nhx` (see Fixed). ([#1755](https://github.com/DeGrootResearchGroup/aquakin/issues/1755))
- `aquakin.utils.balance`'s `tracked_dinitrogen`, `NITRATE_SPECIES_NAMES` and
  `DINITROGEN_SPECIES_NAMES`; use `tracked_nitrogen_gases`. ([#1612](https://github.com/DeGrootResearchGroup/aquakin/issues/1612))

### Fixed

**Shipped models**

- `asm2d`, `asm2d_chemp`, `asm2d_tud`, `asm3` and `asm3_biop` respond to their
  temperature condition. Setting `T` changed no rate, so a plant at 10 °C got
  20 °C kinetics. ([#1475](https://github.com/DeGrootResearchGroup/aquakin/issues/1475))
- `adm1` conserves carbon in biomass decay: at BSM2's digester steady state,
  biogas rises 0.65% and its CO₂ 1.3%, matching the published values to about
  0.2%. Its acid-base and gas constants follow `T`. ([#1465](https://github.com/DeGrootResearchGroup/aquakin/issues/1465), [#1475](https://github.com/DeGrootResearchGroup/aquakin/issues/1475))
- Mineral saturation with an activity model was up to 0.6 SI units low, in
  `asm2d_chemp` and every `precipitation_*` model. ([#1321](https://github.com/DeGrootResearchGroup/aquakin/issues/1321))
- Precipitation with species in mass units, or with ions and solids on different
  scales, consumed the wrong amount of each ion. Shipped models are not
  affected. ([#1477](https://github.com/DeGrootResearchGroup/aquakin/issues/1477), [#1633](https://github.com/DeGrootResearchGroup/aquakin/issues/1633))
- `asm2d` and `asm2d_chemp` no longer slow nitrification twice below 1 mol/m³ of
  alkalinity. ([#1761](https://github.com/DeGrootResearchGroup/aquakin/issues/1761))
- `asm2d_chemp`: ferric precipitation consumes alkalinity and its sludge counts
  as suspended solids. ([#1484](https://github.com/DeGrootResearchGroup/aquakin/issues/1484))
- `asm3_2step` family: nitrite oxidizers stop growing when ammonium runs out. The
  two N₂O models take free nitrous acid from the temperature, which moves
  denitrification N₂O by up to 34% at 10 °C. ([#1585](https://github.com/DeGrootResearchGroup/aquakin/issues/1585), [#1755](https://github.com/DeGrootResearchGroup/aquakin/issues/1755))
- `asm3_biop` follows Rieger et al. (2001) for the PAOs' constants and nitrogen
  contents. ([#1484](https://github.com/DeGrootResearchGroup/aquakin/issues/1484))
- `wats_sewer`: aerobic biofilm growth constant 4 (was 18), slower fermentation
  and anoxic growth, oxygen demand of sulfide oxidation, biofilm hydrolysis
  temperature, maintenance once substrate is gone, and contents that follow the
  model's parameters. ([#1484](https://github.com/DeGrootResearchGroup/aquakin/issues/1484), [#1522](https://github.com/DeGrootResearchGroup/aquakin/issues/1522), [#1584](https://github.com/DeGrootResearchGroup/aquakin/issues/1584), [#1802](https://github.com/DeGrootResearchGroup/aquakin/issues/1802))
- A model in °C, such as `wats_sewer`, ran at about 293 °C inside a plant, and
  `arrhenius` read °C as kelvin. ([#1445](https://github.com/DeGrootResearchGroup/aquakin/issues/1445), [#1476](https://github.com/DeGrootResearchGroup/aquakin/issues/1476))
- O₂ solubility (3.5% lower) and the first phosphoric acid enthalpy are
  corrected. ([#1348](https://github.com/DeGrootResearchGroup/aquakin/issues/1348))

**Plant results**

- `Plant.steady_state` no longer reports as converged a washout, an unstable or
  non-unique state, or a state that grows without bound. ([#1328](https://github.com/DeGrootResearchGroup/aquakin/issues/1328), [#1329](https://github.com/DeGrootResearchGroup/aquakin/issues/1329), [#1471](https://github.com/DeGrootResearchGroup/aquakin/issues/1471), [#1583](https://github.com/DeGrootResearchGroup/aquakin/issues/1583))
- `Plant.run_to_steady_state` stopped early: on BSM1 at day 36, 5% from steady
  state. It now uses the same test as `steady_state`. ([#1370](https://github.com/DeGrootResearchGroup/aquakin/issues/1370))
- A solve could step over a short pulse in a quiet run: in an influent, a
  recorded signal, a clarifier schedule, a reactor inlet or track, or a `step()`
  in an expression. Every such switch now ends a step. ([#1466](https://github.com/DeGrootResearchGroup/aquakin/issues/1466), [#1589](https://github.com/DeGrootResearchGroup/aquakin/issues/1589), [#1640](https://github.com/DeGrootResearchGroup/aquakin/issues/1640))
- A solution is read at the parameters it was solved with. Its flows, sludge age
  and energy used to be reported at the plant's defaults. Reading it at others is
  an error. ([#1478](https://github.com/DeGrootResearchGroup/aquakin/issues/1478))
- Editing a unit, its model or an influent in place takes effect at the next
  solve, gradients included. Such an edit could be silently ignored. ([#1330](https://github.com/DeGrootResearchGroup/aquakin/issues/1330), [#1364](https://github.com/DeGrootResearchGroup/aquakin/issues/1364), [#1470](https://github.com/DeGrootResearchGroup/aquakin/issues/1470), [#1645](https://github.com/DeGrootResearchGroup/aquakin/issues/1645), [#1712](https://github.com/DeGrootResearchGroup/aquakin/issues/1712))
- `MBRUnit` retains solids and `SBRUnit` settles them by default. Left unset,
  they retained and settled nothing. SBR draws follow the settled layers, and SBR
  aeration counts in energy and N₂O. ([#1467](https://github.com/DeGrootResearchGroup/aquakin/issues/1467), [#1545](https://github.com/DeGrootResearchGroup/aquakin/issues/1545), [#1593](https://github.com/DeGrootResearchGroup/aquakin/issues/1593), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- Mass balances count biofilm reactions, stripped gas, liquid held in a delay and
  SBR phase switches and an outlet that a sensor or an oxygen controller reads,
  treat a digester's gas as gas, and say when a closure cannot be trusted. ([#1325](https://github.com/DeGrootResearchGroup/aquakin/issues/1325), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1594](https://github.com/DeGrootResearchGroup/aquakin/issues/1594), [#1615](https://github.com/DeGrootResearchGroup/aquakin/issues/1615), [#1636](https://github.com/DeGrootResearchGroup/aquakin/issues/1636), [#1797](https://github.com/DeGrootResearchGroup/aquakin/issues/1797), [#1859](https://github.com/DeGrootResearchGroup/aquakin/issues/1859))
- Metrics on a plant whose clock is not days, or a model not in g/m³, were off by
  factors of 24 or 1000: sludge production, SRT, EQI, TKN, BOD, N₂O and measured
  channels. ([#1446](https://github.com/DeGrootResearchGroup/aquakin/issues/1446), [#1449](https://github.com/DeGrootResearchGroup/aquakin/issues/1449), [#1520](https://github.com/DeGrootResearchGroup/aquakin/issues/1520), [#1587](https://github.com/DeGrootResearchGroup/aquakin/issues/1587), [#1644](https://github.com/DeGrootResearchGroup/aquakin/issues/1644), [#1711](https://github.com/DeGrootResearchGroup/aquakin/issues/1711))
- TSS and sludge figures count the same solids as the clarifier on every model,
  found by declaration rather than by species name. ASM1 plants are unchanged. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1613](https://github.com/DeGrootResearchGroup/aquakin/issues/1613), [#1614](https://github.com/DeGrootResearchGroup/aquakin/issues/1614), [#1800](https://github.com/DeGrootResearchGroup/aquakin/issues/1800))
- `sludge_metrics(substrate="BOD")` uses raw sewage's BOD factor, so F:M is 2.6
  times what it was. The operating cost includes external carbon and the methane
  credit. ([#1480](https://github.com/DeGrootResearchGroup/aquakin/issues/1480), [#1473](https://github.com/DeGrootResearchGroup/aquakin/issues/1473))
- Clarifiers, storage tanks, MBRs and growing films no longer create or lose
  material at a zero, low or changing flow. A `StorageTank` can run down to its
  empty level. ([#1332](https://github.com/DeGrootResearchGroup/aquakin/issues/1332), [#1333](https://github.com/DeGrootResearchGroup/aquakin/issues/1333), [#1345](https://github.com/DeGrootResearchGroup/aquakin/issues/1345), [#1418](https://github.com/DeGrootResearchGroup/aquakin/issues/1418), [#1474](https://github.com/DeGrootResearchGroup/aquakin/issues/1474), [#1521](https://github.com/DeGrootResearchGroup/aquakin/issues/1521))
- Mixed streams keep the right temperature when one of them carries none, and
  digester and SBR outlets carry theirs. Digester gas is reported at the
  temperature its kinetics ran at. ([#1479](https://github.com/DeGrootResearchGroup/aquakin/issues/1479), [#1592](https://github.com/DeGrootResearchGroup/aquakin/issues/1592))
- A lab-characterized influent carries the TKN that was measured (it was 11%
  high), in the units the model declares. ([#1322](https://github.com/DeGrootResearchGroup/aquakin/issues/1322), [#1449](https://github.com/DeGrootResearchGroup/aquakin/issues/1449))
- `Plant.connect` refuses to feed a port twice or an outlet to two inlets, which
  lost or duplicated flow. `plant.check()` also reports SBR schedules that
  overfill or miss their feed. ([#1317](https://github.com/DeGrootResearchGroup/aquakin/issues/1317), [#1334](https://github.com/DeGrootResearchGroup/aquakin/issues/1334), [#1372](https://github.com/DeGrootResearchGroup/aquakin/issues/1372), [#1390](https://github.com/DeGrootResearchGroup/aquakin/issues/1390))
- `kla_history` works on a solution that was loaded or built from states. ([#1458](https://github.com/DeGrootResearchGroup/aquakin/issues/1458))
- A plant made only of stateless units solves, and a slow recycle loop that did
  not converge says so. ([#1616](https://github.com/DeGrootResearchGroup/aquakin/issues/1616), [#1594](https://github.com/DeGrootResearchGroup/aquakin/issues/1594))

**Reactors and solvers**

- A run started far below the model's reference concentrations meets its
  tolerance: a decay from 10⁻⁵ of them was 45% wrong. ([#1472](https://github.com/DeGrootResearchGroup/aquakin/issues/1472))
- `steady_state` of the axial and biofilm reactors converges for models in mol/L
  and where oxygen runs out. If it does not converge it warns and sets
  `converged=False`, instead of raising `RuntimeError`. ([#1316](https://github.com/DeGrootResearchGroup/aquakin/issues/1316), [#1343](https://github.com/DeGrootResearchGroup/aquakin/issues/1343), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- `IntegratorConfig(order=5)` meets `rtol` at the save times (it was 10 to 500
  times worse). ([#1486](https://github.com/DeGrootResearchGroup/aquakin/issues/1486))
- Changing a reactor's tolerances or integrator settings after its first solve
  takes effect, and `solve_sensitivity` uses them. ([#1324](https://github.com/DeGrootResearchGroup/aquakin/issues/1324), [#1343](https://github.com/DeGrootResearchGroup/aquakin/issues/1343), [#1486](https://github.com/DeGrootResearchGroup/aquakin/issues/1486), [#1638](https://github.com/DeGrootResearchGroup/aquakin/issues/1638), [#1674](https://github.com/DeGrootResearchGroup/aquakin/issues/1674), [#1707](https://github.com/DeGrootResearchGroup/aquakin/issues/1707))
- Two events in one solver step both fire, in order. ([#1486](https://github.com/DeGrootResearchGroup/aquakin/issues/1486), [#1651](https://github.com/DeGrootResearchGroup/aquakin/issues/1651))
- `CFDReactor(on_nan="ignore")` reports a cell with non-finite rates instead of
  failing the step. ([#1343](https://github.com/DeGrootResearchGroup/aquakin/issues/1343), [#1379](https://github.com/DeGrootResearchGroup/aquakin/issues/1379))

**Gradients**

- The default reverse-mode plant gradient was wrong, without a warning, when a
  control loop started at its output limit. ([#1314](https://github.com/DeGrootResearchGroup/aquakin/issues/1314))
- Steady-state gradients through a PI loop with a negative integral, a condition
  field, an arclength solve or a held temperature are right (some were zero or
  NaN), as is a splitter's at a bound. ([#1315](https://github.com/DeGrootResearchGroup/aquakin/issues/1315), [#1323](https://github.com/DeGrootResearchGroup/aquakin/issues/1323), [#1328](https://github.com/DeGrootResearchGroup/aquakin/issues/1328), [#1378](https://github.com/DeGrootResearchGroup/aquakin/issues/1378), [#1637](https://github.com/DeGrootResearchGroup/aquakin/issues/1637))
- Gradients no longer fail when the solver rejects a step where a rate is
  undefined, or at a power of a slightly negative state. ([#1326](https://github.com/DeGrootResearchGroup/aquakin/issues/1326), [#1376](https://github.com/DeGrootResearchGroup/aquakin/issues/1376))
- A coloured Jacobian includes equilibrium minerals' couplings. ([#1331](https://github.com/DeGrootResearchGroup/aquakin/issues/1331), [#1288](https://github.com/DeGrootResearchGroup/aquakin/issues/1288))
- A second `calibrate` on the same axial reactor no longer raises
  `UnexpectedTracerError`. ([#1429](https://github.com/DeGrootResearchGroup/aquakin/issues/1429))

**Calibration and design**

- Standard errors: a per-time `sigma` was misread, the Laplace step and ridge
  gave errors far too small for very small or large parameters, and
  well-determined parameters of very different size were called
  non-identifiable. ([#1318](https://github.com/DeGrootResearchGroup/aquakin/issues/1318), [#1319](https://github.com/DeGrootResearchGroup/aquakin/issues/1319), [#1320](https://github.com/DeGrootResearchGroup/aquakin/issues/1320), [#1327](https://github.com/DeGrootResearchGroup/aquakin/issues/1327))
- Profile likelihood intervals were about 5% too narrow on a coarse grid, and a
  multistart fit could return a start with a NaN loss. Tools that need a
  likelihood warn about a fit with an `mse` loss. ([#1482](https://github.com/DeGrootResearchGroup/aquakin/issues/1482))
- `design_from_candidates(criterion="modified_E")` no longer returns an empty
  design, `optimize_experiment` no longer stops at its start when
  `log det F` is near 0, and rival models in different units are refused. ([#1342](https://github.com/DeGrootResearchGroup/aquakin/issues/1342), [#1450](https://github.com/DeGrootResearchGroup/aquakin/issues/1450), [#1481](https://github.com/DeGrootResearchGroup/aquakin/issues/1481))
- `identifiable_functions` lists nothing as identifiable without a proof. ([#1595](https://github.com/DeGrootResearchGroup/aquakin/issues/1595))

**Studies, files and the editor**

- Opening and saving a flowsheet leaves its fingerprint alone, so its studies stay
  current. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1443](https://github.com/DeGrootResearchGroup/aquakin/issues/1443))
- Studies convert the units their data state, read influent tables on the plant's
  clock, and use or refuse every setting (a `fisher` or `rank` study ignored
  `transforms`). A plant calibrate study saves a fit `load_calibration` reads. ([#1335](https://github.com/DeGrootResearchGroup/aquakin/issues/1335), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1480](https://github.com/DeGrootResearchGroup/aquakin/issues/1480), [#1485](https://github.com/DeGrootResearchGroup/aquakin/issues/1485))
- A header whose unit cannot be read (`t [minutes]`) is an error, not a silent
  factor of 60. ([#1590](https://github.com/DeGrootResearchGroup/aquakin/issues/1590))
- Files are UTF-8 on every system, repeated keys are refused, and run records are
  written atomically. ([#1337](https://github.com/DeGrootResearchGroup/aquakin/issues/1337), [#1340](https://github.com/DeGrootResearchGroup/aquakin/issues/1340), [#1344](https://github.com/DeGrootResearchGroup/aquakin/issues/1344), [#1373](https://github.com/DeGrootResearchGroup/aquakin/issues/1373))
- Saved results label every state with its unit and phase. ([#1627](https://github.com/DeGrootResearchGroup/aquakin/issues/1627), [#1798](https://github.com/DeGrootResearchGroup/aquakin/issues/1798))
- The editor refuses to change the clock of a flowsheet that has units, shows each
  stream's own units, and draws long measured series in full. ([#1447](https://github.com/DeGrootResearchGroup/aquakin/issues/1447), [#1588](https://github.com/DeGrootResearchGroup/aquakin/issues/1588))
- `aquakin-ui` without its extra says what to install, and
  `--install-launcher` works under a non-ASCII home folder. ([#1346](https://github.com/DeGrootResearchGroup/aquakin/issues/1346), [#1389](https://github.com/DeGrootResearchGroup/aquakin/issues/1389))
- `import aquakin` works with pydantic 2.0.2. ([#1415](https://github.com/DeGrootResearchGroup/aquakin/issues/1415))
- The wheel carries the licences of the editor's bundled code and fonts. ([#1347](https://github.com/DeGrootResearchGroup/aquakin/issues/1347))

**Clearer errors**

- NaN, infinite, negative, out-of-range, misspelt or wrongly shaped inputs are
  refused where they enter, naming the entry: states, parameters, tolerances,
  `sigma`, save times, unit settings, conditions, inlets, model files and
  expressions. ([#1341](https://github.com/DeGrootResearchGroup/aquakin/issues/1341), [#1342](https://github.com/DeGrootResearchGroup/aquakin/issues/1342), [#1344](https://github.com/DeGrootResearchGroup/aquakin/issues/1344), [#1345](https://github.com/DeGrootResearchGroup/aquakin/issues/1345), [#1371](https://github.com/DeGrootResearchGroup/aquakin/issues/1371), [#1374](https://github.com/DeGrootResearchGroup/aquakin/issues/1374), [#1375](https://github.com/DeGrootResearchGroup/aquakin/issues/1375), [#1391](https://github.com/DeGrootResearchGroup/aquakin/issues/1391), [#1407](https://github.com/DeGrootResearchGroup/aquakin/issues/1407), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1479](https://github.com/DeGrootResearchGroup/aquakin/issues/1479), [#1483](https://github.com/DeGrootResearchGroup/aquakin/issues/1483))
- `calibrate` with the stable adjoint refuses a reactor with a `dtmax`, which it
  ignored, and `sample_posterior` refuses a reactor other than the fit's. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- Loading a model warns of contents or solids it cannot convert or count. ([#1725](https://github.com/DeGrootResearchGroup/aquakin/issues/1725), [#1800](https://github.com/DeGrootResearchGroup/aquakin/issues/1800))

---

## Fragments that say something untrue

Each reads correctly on its own date and was overtaken by a later change, or was
wrong. The draft above is worded for the final state.

| Fragment | What it says | What is true |
|---|---|---|
| `1338.changed` | a project made from the `bsm1` template needs a rerun | A 0.6.0 project has no `parameters:` in its flowsheet, so a rerun gives the old 0.461 g N/m³ again (run and checked) |
| `1586.changed` | older studies' results stay current | True of calibrate and profile studies only. Every other kind reads as stale, "the study's settings have changed", because the `use_priors` default is part of the study fingerprint |
| `1489.added` | pass `tol=1e-9` to see an ADM1 carbon leak | `tol=` is deprecated (`1531.changed`) and the default threshold is relative, so it is not needed |
| `1423.fixed.5` | SBR aeration is not counted in energy or N₂O | It is (`1423.fixed.15`) |
| `1343.fixed` | a non-converged axial `steady_state` under `jax.grad` raises `RuntimeError` | It warns (`1423.fixed.8`) |
| `1475.fixed` | `asm2d_tud` corrects every PAO rate by exp(0.069) per K; results at 20 °C are unchanged | Each rate has its own coefficient (`1547.changed`), and the model changes at 20 °C (`1547.fixed`, `1650.changed`) |
| `1547.changed`, `1484.fixed`, `1821.changed.1` | `asm2d_tud` results do not change at 20 °C / by default | They do, through `1547.fixed` and `1650.changed` |
| `+bounded-precipitation-stiffness.changed` | no number of either model changes | Both change, through `1321.fixed` and `1691.changed` |
| `1656.changed`, `1801.changed` | `ozone_bromate` is as before at `C_T` = 0; numbers unchanged | They change, through `1597.fixed` and `1756.fixed` |
| `1321.fixed` | struvite SI is 1.71 at the default state | About 1.50 once ion pairing is included (`1692.changed`), worked back from the recorded rate |
| `929.added.1` | a removed coefficient is written as `0` | It is written as `null` (`929.changed`) |
| `1445.fixed` | `check_units()` warns about a `T` with no unit | Such a model file no longer loads (`1476.changed`) |
| `1627.removed` | removes `SignedStateUnit` and `signed_states` | Neither was in 0.6.0 |

`1740.added` says a model with a set cannot be written to a flowsheet file; that
stops being true when #1863 merges.

## Entries merged or dropped

- **Dropped: they fix or speed up something 0.6.0 did not have.** `1634.fixed`
  and `1635.fixed` (`sigma_units`, `time_unit` of a noise record).
- **Folded into the entry they belong to, for the same reason.** `1420` into
  `1367`; `1636` and `1797` into the mass-balance entry; `1796` into `1590`;
  `1798` into the saved-results entry.
- **Dropped: a text change to a model file.**
  `+bounded-precipitation-stiffness.changed`.
- **Merged by theme**: in-place edits (`1330`, `1364`, `1470`, `1645`, `1712`);
  short pulses (`1466`, `1589`, `1640`); refused inputs (`1341`, `1342`, `1344`,
  `1345`, `1371`, `1374`, `1375`, `1391`, `1407`, `1423`, `1479`, `1483`); plant
  metrics' units (`1446`, `1449`, `1520`, `1587`, `1644`, `1711`); steady states
  (`1328`, `1329`, `1471`, `1583`); reactor settings changed after a solve
  (`1324`, `1343`, `1486`, `1638`, `1674`, `1707`); each shipped model's changes.
- **Wording to remove wherever it survives**: "the project owner agreed" and
  "(#1423, step 9)", in eight `1423.*` fragments.

## Using this draft

After `towncrier build --yes --version 0.7.0 --date YYYY-MM-DD` on the
release-prep branch, replace the generated section of `CHANGELOG.md` with the
one above, set the date, and add the `[0.7.0]` compare link. Then compare
`changelog.d/` with the fragments listed here for anything merged since.
