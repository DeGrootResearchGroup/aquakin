# Draft release notes for 0.7.0

Drafted 2026-12-26 from 299 fragments: `main` with the pull requests that were
finished that day, some not merged yet. It is a proposal for the owner to edit:
nothing here is released, and `CHANGELOG.md` and the fragments are untouched.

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

**Before you upgrade.** Most results change. The
[Upgrading](https://aquakin.readthedocs.io/en/latest/upgrading.html) page has the
steps. The main causes, and what to do:

- **BSM1**: tank-5 ammonia is 1.73 g N/m³ (was 0.46). Pass
  `params=model.default_parameters()` for the old numbers, and
  `criterion="norm"` too in `run_to_steady_state`. A BSM1 flowsheet you
  saved earlier keeps the old numbers, rerun or not: start a new project, or give
  its `asm1` entry the benchmark's `parameters:`.
- **Models with new numbers at their defaults**: `adm1` (and so BSM2, by about
  1% in the digester; its EQI, OCI and methane move by less than 0.03%), `asm2d_chemp`, `asm2d_tud`, the `asm3_2step` family,
  `asm3_biop`, `asmn_n2o`, `ozone_bromate`, `uv_h2o2`, `wats_sewer` and every
  `precipitation_*` model. `asm1`, `asm3` and, above 1 mol/m³ of alkalinity,
  `asm2d` are unchanged at 20 °C.
- **Fitted values**: `calibrate`, `profile_likelihood` and new studies no longer
  apply a model's priors. Pass `priors=aquakin.PriorConfig()` (`use_priors: true`
  in a study) to keep them.
- **Fits, profiles and reverse-mode sensitivities of a plant with 50 or more
  states** could be wrong, sometimes with `converged=True` and no warning, when the
  feed, a pump or the aeration was constant at first and changed days after the
  start. 0.6.0 has
  this too. Run such fits again. In 0.6.0, pass
  `integrator=aquakin.IntegratorConfig(colored_jacobian=False)`.
- **MBRs and SBRs without `particulate_species`** now hold back solids: one MBR's
  permeate went from 189 to 3.7 g TSS/m³, one SBR's decant from 198 to 0.14.
- **Plant fits and plant studies** (calibrate, profile, Fisher, rank) start at
  `t = 0`, not at the first sample. Run one again if its data start later and it
  gives no `t_span`: fits were up to 30% off in tests, and one study of a single
  tank fitted 1.5 where 6.0 is right.
- **Uncertainty of fits with `sigma="estimate"`**: standard errors and intervals
  are larger, by 22% for 6 points and 2 parameters and 3% for 40 and 2. The old
  ones were too small. Refit to get the corrected ones; fitted values do not move.
- **Studies of a shipped model read as out of date**, because nearly every model
  file changed, and need one rerun. Their saved results can still be read, and a
  study of your own model stays current.
- **Studies frozen by 0.6.0 or earlier** still show what they saved, but most
  cannot be run again here. Unfreeze them, or run them with 0.6.0 (see
  Upgrading).
- **Fits you save are in a new format** that 0.6.0 refuses to read. Fits saved by
  0.6.0 still load, with the numbers they hold.
- **Influent files**: a header whose unit cannot be read (`Q [MLD]`) is refused
  where it used to be read as the default unit, 1000 times off. Check results from
  such a file. A flow column that `StreamSeries.to_csv` writes is named
  `Q [m3/d]`, not `Q`.
- **Your own model files** must give a temperature condition its `units:`
  (`K` or `degC`), and `uv_h2o2` now needs a `pH` condition.
  One with nitrate, N₂, or dissolved hydrogen or methane must declare
  `nitrogen_form:` or `dissolved_gas:` on it, or its TKN and COD are wrong.
  With species in kg and a `composition:` of its own, its COD, TKN, TN and TP
  channels are now in g/m³, so data in kg must be converted. `adm1` and models that
  extend it were in g/m³ already. Your own copy of `asm2d` or `asm3` needs `lumped_tss: true`
  on its suspended-solids species, or its TSS is estimated from the COD.
- **Your own plant units** must declare `state_layout()` and
  `compartment_volumes()` (see Removed), and be dataclasses or copyable.

### Added

- Published parameter sets by name: `aquakin.load_model("asm3",
  parameter_set="koch_2000")`, listed by `aquakin.parameter_sets("asm3")`. The
  benchmark's ASM1 parameters are the set `"bsm"`, and `asm1`, `asm2d`,
  `asm2d_tud`, `asm3`, `asm3_biop`, `asm3_2step` and `wats_sewer` have others.
  A flowsheet or a study names one with `parameter_set:`, and the editor's
  **Model** tab has a menu of them. A set is a starting point for
  calibration. ([#1740](https://github.com/DeGrootResearchGroup/aquakin/issues/1740))
- `CalibrationResult.intervals(level=0.95)`: confidence intervals of a fit, with
  Student's t when the noise is estimated. Studies and the editor show the 95%
  interval. ([#1886](https://github.com/DeGrootResearchGroup/aquakin/issues/1886))
- `aquakin.MethanogensNotGrowingWarning`: a digester whose methane producers have
  washed out or stopped growing used to come back as an ordinary converged steady
  state. ([#1851](https://github.com/DeGrootResearchGroup/aquakin/issues/1851))
- `aquakin.AbsentMineralWarning`: a mineral that grows only onto itself is absent,
  so what it should remove stays dissolved. ([#1773](https://github.com/DeGrootResearchGroup/aquakin/issues/1773))
- `build_a2o(asm2d_chemp, ferric=FerricDose(...))` doses iron to the
  chemical-phosphorus model. ([#1773](https://github.com/DeGrootResearchGroup/aquakin/issues/1773))
- A study keeps the warnings its run raised. The editor, `aquakin study check` and
  the AI assistant show them. ([#1900](https://github.com/DeGrootResearchGroup/aquakin/issues/1900))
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
- `plant.evaluate` averages a stream's flow over time. It weighted the flow by
  itself, so 300 ± 150 read 337.5. ([#1916](https://github.com/DeGrootResearchGroup/aquakin/issues/1916))
- `CostFactors.ghg_price` is charged in the operating cost. It was accepted and
  charged nothing. ([#1919](https://github.com/DeGrootResearchGroup/aquakin/issues/1919))
- A state event with no `direction` fires once at each crossing, and not when the
  state only starts on the threshold. ([#1909](https://github.com/DeGrootResearchGroup/aquakin/issues/1909))
- A solution keeps its own copy of the plant, so editing the plant later does not
  change it. `sol.plant is plant` is false, reading a solution through another
  plant is an error, and an influent's arrays are read-only: assign a new one. ([#1844](https://github.com/DeGrootResearchGroup/aquakin/issues/1844))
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
  H₂O₂ is lost at a quantum yield of about 1, not 1.5. `products` no longer
  counts what OH makes of H₂O₂ (now `HO2`), so it reads far lower. The state has three more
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

- Standard errors with `sigma="estimate"` divide by `N - p`, the data less the
  fitted quantities, not by `N`. `degrees_of_freedom` says how many. With as many
  quantities as data they are `inf`, with a warning. ([#1886](https://github.com/DeGrootResearchGroup/aquakin/issues/1886))
- `profile_likelihood`'s default `delta` is the 95% threshold of the fit: 1.92
  with a given `sigma`, larger with an estimated one and few data. ([#1886](https://github.com/DeGrootResearchGroup/aquakin/issues/1886))
- A fit or sensitivity by a constant that sets when a `step()` switches is
  refused. Its derivative came out as exactly 0, so a fit never moved it. ([#1912](https://github.com/DeGrootResearchGroup/aquakin/issues/1912))
- `calibrate`, `profile_likelihood` and `Plant.calibrate` apply no priors by
  default. The shipped priors are centred on textbook values and pulled fits away
  from a plant run at others. Studies do the same unless they say `use_priors:
  true`; one already run keeps the priors it was run with. ([#1586](https://github.com/DeGrootResearchGroup/aquakin/issues/1586), [#1901](https://github.com/DeGrootResearchGroup/aquakin/issues/1901))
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
  by position, taking the flow from the alkalinity column, for one. Header units
  now also apply with `column_order=` and `column_map=`, and one it cannot read is
  refused unless `units=` gives it. ([#1469](https://github.com/DeGrootResearchGroup/aquakin/issues/1469), [#1641](https://github.com/DeGrootResearchGroup/aquakin/issues/1641), [#1688](https://github.com/DeGrootResearchGroup/aquakin/issues/1688), [#1806](https://github.com/DeGrootResearchGroup/aquakin/issues/1806), [#1906](https://github.com/DeGrootResearchGroup/aquakin/issues/1906), [#1954](https://github.com/DeGrootResearchGroup/aquakin/issues/1954))
- `StreamSeries.to_csv` names the flow column with its unit (`Q [m3/d]`), so the
  flow reads back right when the solve had its own `time_unit`; it was 24 times
  off between days and hours. It also writes the temperature, in a `T [K]` column after the
  flow, so read the columns by name, not by position. ([#1990](https://github.com/DeGrootResearchGroup/aquakin/issues/1990), [#1911](https://github.com/DeGrootResearchGroup/aquakin/issues/1911))
- A study's temperature column in °C must say so (`effluent.T [°C]`). Without a
  unit it is read as kelvin, and values that cannot be are refused. ([#1907](https://github.com/DeGrootResearchGroup/aquakin/issues/1907))
- Composition contents are grams per gram, or per mole, in every model: ADM1's
  nitrogen reads 14 times and its carbon 12 times what it did. ([#1614](https://github.com/DeGrootResearchGroup/aquakin/issues/1614))
- `remove:` in a derived model applies before the merge, and also drops a removed
  species' coefficients. ([#929](https://github.com/DeGrootResearchGroup/aquakin/issues/929), [#1483](https://github.com/DeGrootResearchGroup/aquakin/issues/1483), [#1642](https://github.com/DeGrootResearchGroup/aquakin/issues/1642))
- A CSV from `to_csv` heads its time column with the unit (`t [d]`). ([#1450](https://github.com/DeGrootResearchGroup/aquakin/issues/1450))
- A `speciation:` block's `n_iter` must be at least 20. ([#1341](https://github.com/DeGrootResearchGroup/aquakin/issues/1341))
- A species may not be named `Q` or `T`. ([#1596](https://github.com/DeGrootResearchGroup/aquakin/issues/1596))
- `equinox` and `lineax` are declared dependencies, and `threadpoolctl` is a new
  one. ([#1347](https://github.com/DeGrootResearchGroup/aquakin/issues/1347), [#1838](https://github.com/DeGrootResearchGroup/aquakin/issues/1838))
- A reactor given `rtol=`, `atol=`, `integrator=` or `diff=` names the
  `settings=` to pass instead. ([#1894](https://github.com/DeGrootResearchGroup/aquakin/issues/1894))

**Speed**

- Stiff solves form the Jacobian once per step, not twice. The measured plant
  solves run in a quarter to nearly a half less time, with the same results. ([#1865](https://github.com/DeGrootResearchGroup/aquakin/issues/1865))
- `import aquakin` limits SciPy's OpenBLAS to one thread, so several runs at once
  no longer slow each other almost to a stop. Set `OPENBLAS_NUM_THREADS` to
  choose the count. ([#1838](https://github.com/DeGrootResearchGroup/aquakin/issues/1838))
- A solve with `events=` compiles once over starts of different scale, and the
  editor's study dialogs open in about 0.3 s (was 2 s). ([#1548](https://github.com/DeGrootResearchGroup/aquakin/issues/1548), [#1549](https://github.com/DeGrootResearchGroup/aquakin/issues/1549))

### Deprecated

- `aquakin.fit`: call `aquakin.calibrate`. ([#1450](https://github.com/DeGrootResearchGroup/aquakin/issues/1450))
- `tol=` of `check_conservation()` and `check_nitrogen()`: pass `atol=`. ([#1531](https://github.com/DeGrootResearchGroup/aquakin/issues/1531))

### Removed

- The interface settings `fnaa`, `fnxc`, `fnbac`, `fxni` and `fsni_adm`.
  A flowsheet saved with them, BSM2 among them, still opens when the values are the
  ones the interface now reads. If you had changed one, it is refused, naming the
  model parameter to set.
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
  0.2%. Its acid-base and gas constants follow `T`. Its two ammonia pKa values
  agree, which raises acetate by 0.08%. ([#1465](https://github.com/DeGrootResearchGroup/aquakin/issues/1465), [#1475](https://github.com/DeGrootResearchGroup/aquakin/issues/1475), [#1881](https://github.com/DeGrootResearchGroup/aquakin/issues/1881))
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
  in an expression. Each of these now ends a step, for a `step()` whose argument
  is a straight line in `t`. A repeating pulse written with `mod()` can still be
  missed: set `dtmax` below its length. ([#1466](https://github.com/DeGrootResearchGroup/aquakin/issues/1466), [#1589](https://github.com/DeGrootResearchGroup/aquakin/issues/1589), [#1640](https://github.com/DeGrootResearchGroup/aquakin/issues/1640))
- A solution is read at the parameters it was solved with. Its flows, sludge age
  and energy used to be reported at the plant's defaults. Reading it at others is
  an error. ([#1478](https://github.com/DeGrootResearchGroup/aquakin/issues/1478))
- Editing a unit's volume, aeration or flow, its model or an influent in place
  takes effect at the next solve, gradients included. Such an edit could be
  silently ignored. ([#1330](https://github.com/DeGrootResearchGroup/aquakin/issues/1330), [#1364](https://github.com/DeGrootResearchGroup/aquakin/issues/1364), [#1470](https://github.com/DeGrootResearchGroup/aquakin/issues/1470), [#1645](https://github.com/DeGrootResearchGroup/aquakin/issues/1645), [#1712](https://github.com/DeGrootResearchGroup/aquakin/issues/1712))
- `MBRUnit` retains solids and `SBRUnit` settles them by default. Left unset,
  they retained and settled nothing. SBR draws follow the settled layers, and SBR
  aeration counts in energy and N₂O. ([#1467](https://github.com/DeGrootResearchGroup/aquakin/issues/1467), [#1545](https://github.com/DeGrootResearchGroup/aquakin/issues/1545), [#1593](https://github.com/DeGrootResearchGroup/aquakin/issues/1593), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- Mass balances count biofilm reactions, stripped gas, liquid held in a delay and
  SBR phase switches and an outlet that a sensor or an oxygen controller reads,
  treat a digester's gas as gas, and say when a closure cannot be trusted. ([#1325](https://github.com/DeGrootResearchGroup/aquakin/issues/1325), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1594](https://github.com/DeGrootResearchGroup/aquakin/issues/1594), [#1615](https://github.com/DeGrootResearchGroup/aquakin/issues/1615), [#1636](https://github.com/DeGrootResearchGroup/aquakin/issues/1636), [#1797](https://github.com/DeGrootResearchGroup/aquakin/issues/1797), [#1859](https://github.com/DeGrootResearchGroup/aquakin/issues/1859))
- The averages, loads and N₂O of a plant with an SBR were far off with coarse
  saves: a decant load of 160 kg/d read 40 with hourly ones. ([#1902](https://github.com/DeGrootResearchGroup/aquakin/issues/1902))
- A recycle through no tank is right when the influent varies, a dose under
  control keeps its flow at high recirculation, and `steady_state(design=...)`
  solves recycles at the influent it is given. ([#1913](https://github.com/DeGrootResearchGroup/aquakin/issues/1913), [#1920](https://github.com/DeGrootResearchGroup/aquakin/issues/1920), [#1940](https://github.com/DeGrootResearchGroup/aquakin/issues/1940))
- Digester gas is zero, not negative, while the headspace is below atmospheric
  pressure. A mixer or tank ahead of the digester is not taken for it, and
  evaluating a plant with sensors no longer fails. ([#1891](https://github.com/DeGrootResearchGroup/aquakin/issues/1891), [#1984](https://github.com/DeGrootResearchGroup/aquakin/issues/1984))
- Iron dosed to `asm2d` counts in the reported TSS, and iron precipitates in the
  A²O plant on `asm2d_chemp`. ([#1890](https://github.com/DeGrootResearchGroup/aquakin/issues/1890), [#1773](https://github.com/DeGrootResearchGroup/aquakin/issues/1773))
- Biofilm transport settings and `characterize_influent`'s flow are per day on
  every model, as documented. A model in hours or seconds read them on its own
  clock. If you converted them yourself, give them per day again. ([#1917](https://github.com/DeGrootResearchGroup/aquakin/issues/1917))
- A characterized or table influent changed afterwards runs and is saved as
  changed. ([#1918](https://github.com/DeGrootResearchGroup/aquakin/issues/1918), [#1927](https://github.com/DeGrootResearchGroup/aquakin/issues/1927))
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
- A stiff solve no longer runs out of steps at equilibrium, and sensitivities and
  `forward_fast=True` no longer stall where a dosed metal meets its
  solubility. ([#1687](https://github.com/DeGrootResearchGroup/aquakin/issues/1687), [#1868](https://github.com/DeGrootResearchGroup/aquakin/issues/1868))
- A state event with a `direction` no longer fires twice, which gave a dose twice in
  about one start in ten. ([#1909](https://github.com/DeGrootResearchGroup/aquakin/issues/1909))
- A plant whose clock is not its model's can have its first solve inside
  `jax.jit`. ([#1992](https://github.com/DeGrootResearchGroup/aquakin/issues/1992))
- `CFDReactor(on_nan="ignore")` reports a cell with non-finite rates instead of
  failing the step. ([#1343](https://github.com/DeGrootResearchGroup/aquakin/issues/1343), [#1379](https://github.com/DeGrootResearchGroup/aquakin/issues/1379))

**Gradients**

- The default reverse-mode gradient of a plant with 50 or more states was wrong,
  without a warning, when the feed, a pump or the aeration first changed days
  after the start. ([#2097](https://github.com/DeGrootResearchGroup/aquakin/issues/2097))
- Forward-mode `dynamic_sensitivity` and `dynamic_dgsm` left out what an output
  reads of a parameter directly. The effect of a pump flow or a split on an
  effluent load was wrong, sometimes exactly 0. ([#1905](https://github.com/DeGrootResearchGroup/aquakin/issues/1905))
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

- A fit with a `time_unit` reads the reactor's own `inlet=` expression on that
  clock, as the solve does. The fitted constants were wrong, with
  `converged=True`. ([#1914](https://github.com/DeGrootResearchGroup/aquakin/issues/1914))
- Predictive bands and posterior samples no longer freeze a well-determined
  parameter fitted beside a much larger one. Draws at a given `seed` differ. ([#1910](https://github.com/DeGrootResearchGroup/aquakin/issues/1910))
- `optimize_experiment` finds the same D-optimal design in any time unit. ([#1989](https://github.com/DeGrootResearchGroup/aquakin/issues/1989))
- Standard errors: a per-time `sigma` was misread, the Laplace step and ridge
  gave errors far too small for very small or large parameters, and
  well-determined parameters of very different size were called
  non-identifiable. ([#1318](https://github.com/DeGrootResearchGroup/aquakin/issues/1318), [#1319](https://github.com/DeGrootResearchGroup/aquakin/issues/1319), [#1320](https://github.com/DeGrootResearchGroup/aquakin/issues/1320), [#1327](https://github.com/DeGrootResearchGroup/aquakin/issues/1327))
- Profile likelihood intervals were about 5% too narrow on a coarse grid, and a
  multistart fit could return a start with a NaN loss. Tools that need a
  likelihood warn about a fit with an `mse` loss, and `sigma=` with that loss,
  which never used it, is refused. ([#1342](https://github.com/DeGrootResearchGroup/aquakin/issues/1342), [#1482](https://github.com/DeGrootResearchGroup/aquakin/issues/1482))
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
- The editor wires a sensor or controller to an outlet that already feeds a
  unit. ([#1862](https://github.com/DeGrootResearchGroup/aquakin/issues/1862))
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

## Fragments to correct before towncrier runs

The thirteen contradictions found in the first draft were corrected in the
fragments. One is left:

| Fragment | What it says | What is true |
|---|---|---|
| `1586.changed` | a study saved earlier without `use_priors` still fits with the priors | Only one that was already run. One never run now fits without them (`1901.changed`) |

## Entries merged or dropped

- **Dropped: they fix or speed up something 0.6.0 did not have.** `1634.fixed`
  and `1635.fixed` (`sigma_units`, `time_unit` of a noise record), `1874.fixed`
  (studies read as stale for the new `use_priors` default) and `1904.fixed` (a
  flowsheet's own `parameters:` hid an edit in the editor).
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
  (`1324`, `1343`, `1486`, `1638`, `1674`, `1707`); influent headers (`1906`,
  `1954`, `+standard-order-unit`); recycles (`1913`, `1920`, `1940`); each shipped model's changes.
- **Wording to remove wherever it survives**: "the project owner agreed" and
  "(#1423, step 9)", in four `1423.*` fragments.

## Using this draft

After `towncrier build --yes --version 0.7.0 --date YYYY-MM-DD` on the
release-prep branch, replace the generated section of `CHANGELOG.md` with the
one above, set the date, and add the `[0.7.0]` compare link. Then compare
`changelog.d/` with the fragments listed here for anything merged since.

Not in it yet: #1947, #1949, #1951, #1964, #1966, and the bug fixes of
26 December (#1915, #1988, #1991, #1993, #1994, #2000, #2001). The entry on
frozen studies comes from the branch `name-priors-in-use-priors-error`.

Also to come, agreed by the owner on 26 December: #2108, after the fix of #2050. If
both merge, add under **Fixed** and **Added**, with the wording checked against the
fragments:

- *Fixed:* Default reverse-mode gradients of a plant were wrong when a flow between
  two units, or an input, first changed days after the start (#2050, #2097). Forward
  mode and plain solves were right.
- *Added:* A reverse-mode gradient of a plant checks, at every backward step, the
  sparsity pattern it builds the Jacobian from. If the pattern misses a coupling, it
  warns and recomputes the gradient without it (#2108).

#2135 (derive the pattern instead of probing for it) is for after 0.7.0.

Required before the release (26 December):

- #2142: with #2139 a design search takes many times as long (two ordinary cases 23
  and 80 times), and criteria A and modified_E can report success at a very poor
  design when all samples start late in the window. The second fault is older.
- #2070: the owner wants the fix in 0.7.0. Take it off the limits below when it
  merges.
- From the owner's answers of 27 December: limits read in other units (#2046, two
  branches) and contradictory inputs refused (#2035), with negative quantities, and a
  temperature condition not named `T` where it would be ignored, refused too.
- #2095, sludge production with the change in the solids held, and #2087, short pulses
  of a `mod()` schedule, with a warning for switches that cannot be found. The owner
  agreed to both on 27 December. For #2095 the cost in money counts the solids wasted
  and the OCI counts the production. Take both off the limits below when they merge.
  #2087 is #2172, in the queue on 27 December. Say in the notes that BSM2's OCI moves too: over seven dry days
  from the shipped warm start it goes from 9004.9 to 10032.8 (+11 %), because the plant
  gains 343 kg of solids a day (AH, 27 December, #2185 at d8466270). EQI and methane
  stay. From the steady state the same week goes from 9090.0 to 9652.8 (+6 %). Both runs
  were repeated by WW. BSM1's moves by up to 6 % in rain.
- #2059, loads per day on any clock. Saved results of a plant whose clock is not days
  need a new evaluation.
- Edits of `fixed_mask` on a `BiofilmReactor` are to work, not be refused, with a
  correction to `2052.changed.md` (after #2121).
- A warning when a plant is solved with a model whose rates are on two clocks
  (after #2126; #2156).
- From the owner's answers of the afternoon of 27 December, each to be checked against
  its fragment when it merges:
  - *Fixed:* a derivative by a concentration of exactly zero was half its value
    (#2076); `solve_sensitivity` controlled no error for a parameter whose value is 0
    (#2158); exported unit states carried the names of other species (#2084); the best
    of several candidate designs could be missed when its numbers are very small (#2081
    item 2);
    the BSM1 nitrate loop on `asmn_n2o` held nitric oxide (#2077 items 1, 3, 4).
  - *Changed:* `calibrate(method="stable")` refuses a biofilm reactor (the scope is being narrowed), instead
    of fitting a plain batch (#2064); `adm1` runs only in a digester unit (#2012).
  - `#2108` in its final form: the check costs nothing under `jax.jit`, and about a
    tenth more for a gradient of a small plant without it. Limit: rates of 1e11 per day.
- #2000, #2083, #2001 and #2014 items 1 and 4 (limits and sludge age), #2062 (direct
  N2O in the footprint) and step 1 of #2160 (the prices used are listed).

Faults that came in after 0.6.0 and are to be fixed before the release: #2037 (the
temperature part), #2039, #2047, #2048, #2052 item 1 (with #1959), #2057,
#2063, #2066, #2071, #2072, #2073 (item 2, second half), #2079, #2088, #2089
and #2103.
Their fixes need no entry of their own, except where 0.6.0 had the fault too
(the pH part of #2037) or a new warning is added (#2057).

## Known limits, for the release notes

Each says who meets it, how to notice it and what to do. Take one out when its cure
merges. Those in 0.6.0 too say so, or are the first six.

- **#2070, organisms can grow back from round-off.** *To be cured in 0.7.0.*
  - Who: a long plant run in which an organism is in neither the feed nor the start,
    but would grow if it were. Seen with `order=5` and `forward_fast=True`.
  - Notice: that organism's concentration is no longer zero.
  - Do: compare with `rtol=1e-9`. No workaround is certain.
- **#2148, a used-up substrate can stay at zero for a while after its supply
  returns.** *The owner agreed on 27 December to cure it after 0.7.0.*
  - Who: a user's own model with a half-saturation far below `atol`, or loosened
    tolerances. No shipped model gave a wrong result at the default settings (107
    cases of `asm3_2step_n2o`, `asmn_n2o`, `adm1` hydrogen and metal phosphate; worst
    difference 9e-5).
  - Notice: no message. The substrate stays at zero although more is supplied than is
    taken up.
  - Do: keep the default tolerances, tighten `rtol` and `atol` to compare, and set
    `clip_negative_states: true` in the model.
- **#2102, the gradient by an initial concentration can be wrong.** *A small cure is
  being looked for.*
  - Who: a fit or a sensitivity of a start that is exactly zero, for a species that
    then grows and is otherwise absent; or, in a model that divides by a store, of a
    start far below the tolerance. The solution itself is right.
  - Notice: no message, and a tighter `rtol` gives the same wrong value at zero. A
    finite difference from a small positive start disagrees. (Growth at 0.5/d for 12 d
    from zero: 132.37 on 0.6.0 and on `main`, where 403.43 is right. #2102 has a case
    with -129.9.)
  - Do: start from a small amount that is not far below the tolerance (0.001 g/m3 was
    right), or limit the step with `dtmax`.
- **#2124, `asm2d_tud` can miss the growth of nearly empty PAO stores.** *The owner
  agreed on 27 December to document it.* Here the solution itself is wrong.
  - Who: a batch with PAOs whose `XPP` and `XPHA` both start at tiny values that are
    not zero (1e-12 g/m3). No plant or tank tried got there by itself, and `asm2d` and
    `asm3_biop` do not do it.
  - Notice: no message. The acetate is hardly taken up and both stores stay empty
    (acetate 1.47 g/m3, where 0.19 is right).
  - Do: start the stores at a real value (1e-6 g/m3 was enough), or give a smaller
    `atol` (`rtol=1e-8, atol=1e-20` was right).
- **#2095, the sludge production of BSM1 and BSM2 leaves out the change in the solids
  held in the plant.** *To be cured in 0.7.0.*
  - Who: anyone who compares an OCI with a published one for a week that is not at
    steady state. `evaluate_bsm1` gives 5.6% too much in rain and 1.3% too little in a
    storm, and 0.1% in dry weather. `evaluate_bsm2` gives 1.8% too much in rain and
    1.4% in a storm (AF, on a local branch with the cure).
  - Notice: the OCI and the sludge production differ from the published values, and the
    EQI does not.
  - Do: add the change in the solids held, divided by the days evaluated.
- **A solve steps over short pulses written with `mod()`**, such as
  `step(on*P - mod(t, P))`.
  - Who: a schedule in a rate, a condition or a controller written that way, with
    pulses that are short beside the solver's step.
  - Notice: no message. The result is as if the pulses were not there, and changes
    when `dtmax` is set.
  - Do: set `dtmax` below the length of a pulse.
  - For us: `examples/pna_intermittent_aeration.py` shows 5% nitrogen removal because
    of it, where 89% is right. Check the last sentence of
    `+pna-intermittent-aeration.added.md` (short pulses wash out the ammonia
    oxidizers) again, and the entry above with it.
- **#2162, gradients of a plant with a storage tank that fills and then drains can be
  wrong.** `main` before #2146 is worse. Whether 0.6.0 does it is not checked.
  - Who: a gradient, a fit, a sensitivity or a standard deviation of a plant with a
    `StorageTank` that fills during the run and drains later because its feed falls
    below its release (evening out a daily pattern). The simulation is right,
    and so are derivatives of the tank's volume.
  - Notice: no message. The tank reaches its full level (`full_fraction` times the
    volume, 90% by default) and falls again later. The slower the feed falls, the
    larger the error: -0.053 where -0.146 is right with a 5% swing in the feed, and
    the wrong sign with 20% (+0.012 where -0.014 is right). A fast fall is wrong too: by
    42% with a 90% swing, or in sign. Only a feed that drops in one step is safe.
  - Do: take central differences for those derivatives, with a tight `rtol` (1e-10), or
    a tank large enough that it does not fill.
- **#2141 and #2074, gradients can be wrong where something in a plant switches.** In
  0.6.0 too. The same kind of fault as #2162: the time of the switch moves with the
  parameters, and the derivative leaves that out. The simulation is right.
  - Who: a gradient, a fit, a sensitivity or a standard deviation of a plant with a
    thickener whose feed crosses its target solids during the run (not BSM2, whose
    feeds are far below), a control law with `step()` on a measured state that crosses
    its level, or an SBR in a forward sensitivity with a long quiet phase.
  - Notice: no message, except that `steady_state_sensitivity` gives NaN for the whole
    plant when a state is held (BSM2 with `RejectStorage()`).
  - Do: compare with central differences at a tight `rtol`. For the NaN, take the
    gradient of `steady_state`.
- **#2159, a derivative taken through the solve of an absent organism can grow from
  round-off.** What #2070 leaves over.
  - Who: `jax.jvp`, `jax.jacfwd` or `method="through_solve"` over a long run with an
    organism that is neither fed nor seeded. Seen with `order=5` from 300 d.
  - Notice: no message. The value jumps between output times.
  - Do: use `solve_sensitivity`.
- **#2098, a fit to a digester's gas in its effluent stream returns its start and
  says it converged.** *The refusal comes in the next version.*
  - Who: anyone who reads a gas species (`S_gas_ch4`) from `digester.effluent`. Since
    0.7.0 it is 0 there, which is right for a liquid; 0.6.0 gave a value.
  - Notice: the fitted value equals the start, or the output is 0 throughout.
  - Do: read it from the unit, `("digester", ["S_gas_ch4"])`.
- **#2036, a profile interval on a coarse grid can be off by up to one grid cell.** (From
  QQ, what #2167 leaves.)
  - Who: a profile of a parameter whose misfit rises very steeply on one side, for
    example a rate that the data bound only from below, on a coarse grid.
  - Notice: in `delta_loss`, the grid point just beyond a bound is more than about 10
    times `delta`. No warning when three or more points lie below the threshold.
  - Do: run the profile again with a finer grid around that bound.
- **#2071, a profile interval can be too wide with `sigma="estimate"`.**
  - Who: a fit that frees a rate which cancels out of what is measured, for example the
    later rates of a chain when only the sum of the products is measured.
  - Notice: `degrees_of_freedom` is lower than the number of data minus the parameters
    the data can see. (A threshold of 3.69 where 2.69 is right.)
  - Do: fix that rate at a value instead of freeing it.
- **#2075, a film of few layers can have no steady state.** The run says
  `converged=False`, without naming the cause.
  - Who: a biofilm plant without a film seed, with about four layers or fewer in a film
    of 0.5 mm.
  - Do: use the default of 8 layers, or give `biofilm_initial`.
- **#2081, `optimize_design` can call a broken limit feasible.** *The cure comes in the
  next version.* In 0.6.0 too.
  - Who: a design whose limits or variables are very small numbers in the units used.
  - Notice: compare the reported value with the limit yourself.
  - Do: state the design in units that give numbers near 1.
- **#2207, the reject water of a digester that is not at 35 °C has the wrong
  alkalinity.** In 0.6.0 too.
  - Who: a plant with `ADM1toASM1` straight behind such a digester, for example a
    thermophilic one: 16 % low at 55 °C in one case. BSM2, at 35 °C, is right.
  - Notice: no message.
  - Do: nothing certain; treat the alkalinity of that stream as approximate.
- **#2201 and #2205, a translator of your own built on `IdentityTranslator` is taken for
  no translator at all in two places.** In 0.6.0 too. *#2203 cures the first.*
  - Who: someone with a class built on `aquakin.plant.translators.IdentityTranslator`.
  - Notice: no message. The saved flowsheet has a plain connection; a controller that
    senses through the translator reads 0.
  - Do: write the translator as a class of its own, which both places refuse.
- **#2175, the derivative by a flow that is exactly zero is 0 where it should not
  be.** In 0.6.0 too (run there: 0, where 0.1 is right). The simulation is right, and so
  is the derivative at any flow above zero, however small.
  - Who: a sensitivity to a closed pump or bypass, or a splitter fraction of 0; and a
    fit or a design whose flow can reach 0, which then stays there.
  - Notice: no message. The sensitivity is exactly 0, or the fitted flow ends at 0.
  - Do: start and bound the flow a little above zero (1e-9 m3/d was right).
- **#2150, an SBR can stop with an error at a very tight tolerance.** New since 0.6.0,
  whose decant never ran out of clear water, the fault of #1593 (read in the source,
  not run).
  - Who: an SBR with `InterfaceSettling` whose decant uses up the clear water, solved
    at `rtol=1e-10`.
  - Notice: a `StepCollapseError`.
  - Do: use `rtol=1e-9` or looser (the default is 1e-6), or
    `persistent_newton=True`. A small `dtmax` does not help.

## First for the next version

1. #2203, from an outside contributor (fixes #2201): reviewed and right; it waits only for
   the release.
2. #2081 item 1, #2145, #2075's code, #2098's refusal, #2100 step 2, QQ's
   `profile-limits`.
3. #2175, then the order agreed before: #2136, the rest of #1627 step 3, #2137, the rest
   of #1985, #2135.

## The owner's steps

Only the owner does these. `RELEASING.md` has each in full.

Before:

1. Run **Actions → Weekly → Run workflow** on the final `main` (about an hour).
   The last clean run was 8 December. No `weekly-*` issue may stay open.
   `release.yml` runs the scripts and examples checks again before it publishes, and
   does not publish if one fails. The run of 21 December failed on the scripts and on
   the newest dependencies; both were fixed that day and have not run on GitHub since
   (RR's packaging rehearsal on 713261e2, 27 December, which otherwise found nothing).
2. Agree the version (0.7.0) and the notes above.
3. Check the settings only the owner sees: environment `pypi` still has its
   reviewer and the `v*` tag rule; Trusted Publishers exist on PyPI and on
   TestPyPI; Zenodo and Read the Docs are still connected.
4. Merge the release-prep PR. It changes the version in `aquakin/__init__.py`,
   `plugin.json`, `.mcp.json`, `CITATION.cff` and the fallback in `docs/conf.py`,
   and writes `CHANGELOG.md`. A session can prepare it.

Practice, after that PR is merged:

5. **Actions → Release → Run workflow** on `main` uploads to TestPyPI. Its
   pre-release check takes about an hour and has never run inside this workflow,
   so this is its first try. TestPyPI has 0.1.0 and 0.2.0 only, and takes each
   version once.
6. Install that upload in a clean environment, with `aquakin==0.7.0` in the command
   of `RELEASING.md` section 3, and check the version it prints.

Release:

7. Tag the merged commit `v0.7.0` and push the tag.
8. Publish a GitHub Release from the tag, with the notes above.
9. When its checks pass, approve the `pypi` deployment. **This is the step that
   cannot be undone.**
10. Check the Release's assets (`install-aquakin.sh`, `install-aquakin.bat`,
    `aquakin.mcpb`), a clean `pip install aquakin`, Read the Docs and Zenodo.
