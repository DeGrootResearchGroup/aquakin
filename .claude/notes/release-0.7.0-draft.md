# Draft release notes for 0.7.0

**Released on 28 December 2026** as `v0.7.0` (fc4eb93e; #2236). The published text is the
`[0.7.0]` section of `CHANGELOG.md`; this file is kept for its lists: the limits, and what
comes first in the next version.

**Wrong below and in the published text:** that the editor does not show the warning of BSM1 on
plain `asm1` with a temperature. A study keeps and shows it (#1900). Corrected by #2237.

Drafted 2026-12-26 and brought up to `main` with #2231 on 28 December: 407 fragments, about
25,500 words, in about 7,900. It is a proposal for the owner to edit: nothing here is
released, and `CHANGELOG.md` and the fragments are untouched. What merges after it
is listed under "Using this draft".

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

**The most important changes**

*Wrong results corrected.* Each of these gave a wrong number with no message.

- BSM1 ran at `asm1`'s textbook constants, not the benchmark's ([#1338](https://github.com/DeGrootResearchGroup/aquakin/issues/1338)).
- Reverse-mode gradients, and so fits, of a plant with 50 or more states were wrong
  when a flow or an input first changed days after the start ([#2097](https://github.com/DeGrootResearchGroup/aquakin/issues/2097), [#2050](https://github.com/DeGrootResearchGroup/aquakin/issues/2050)).
- `asm2d`, `asm2d_chemp`, `asm2d_tud`, `asm3` and `asm3_biop` ignored their temperature
  in the biology ([#1475](https://github.com/DeGrootResearchGroup/aquakin/issues/1475)).
- An organism that was neither fed nor seeded could grow from round-off into a full
  population in a long solve, soonest with `forward_fast=True`, `order=5` or
  `Plant.solve_sensitivity`
  ([#2070](https://github.com/DeGrootResearchGroup/aquakin/issues/2070)).
- A clarifier placed in the editor on ASM2d or an ASM3 model counted its suspended
  solids twice: 89 g/m³ in one effluent where 14 is right ([#2021](https://github.com/DeGrootResearchGroup/aquakin/issues/2021)).
- An MBR or SBR given no list of solids retained and settled nothing ([#1467](https://github.com/DeGrootResearchGroup/aquakin/issues/1467), [#1545](https://github.com/DeGrootResearchGroup/aquakin/issues/1545)).
- Sludge age, sludge production and EQI of a plant whose clock is not days were off by 24
  times, and those of a plant with a stream not in g/m³ by up to 1000 ([#1446](https://github.com/DeGrootResearchGroup/aquakin/issues/1446), [#1915](https://github.com/DeGrootResearchGroup/aquakin/issues/1915)).
- An initial state or parameter vector of whole numbers cut what a fit moved to a whole
  number: a rate of 0.05 came back as 0.0077, with `converged=True` ([#2065](https://github.com/DeGrootResearchGroup/aquakin/issues/2065)).
- Standard errors of a fit with an estimated noise were too small ([#1886](https://github.com/DeGrootResearchGroup/aquakin/issues/1886)).
- A solve could step over whole on/off pulses in a quiet run, such as intermittent
  aeration ([#2087](https://github.com/DeGrootResearchGroup/aquakin/issues/2087), [#1466](https://github.com/DeGrootResearchGroup/aquakin/issues/1466)).
- An effluent limit on a maximum or a percentile judged an SBR or a bypass while it was not
  discharging ([#2083](https://github.com/DeGrootResearchGroup/aquakin/issues/2083)), and one with a period could lose samples ([#2000](https://github.com/DeGrootResearchGroup/aquakin/issues/2000)).

*What now refuses or warns.*

- Refused: a setting a unit cannot run at, however it is given; a percentage typed for a
  fraction; a feed below zero; a plant whose unit got a model its connections cannot read; a
  tank other than a digester running `adm1`; a header whose unit cannot be read, a
  temperature on the wrong scale, a negative, missing or misspelt input, a file that is not
  UTF-8, an edit the plant would not solve, and a fit by a constant that sets when a rate
  switches.
- Warned about: a digester without growing methane producers, solids that a plant's
  figures or a clarifier leave out or count twice, a model on two clocks, a grid too
  coarse for its interval, a concentration above 1 mol/L, a feed far from the design flow, a
  digester off its temperature, and a 0.6.0 model file that needs a declaration.

*What is new.*

- Published parameter sets by name, a mass balance integrated with the solve, ion
  pairing, confidence intervals of a fit, the oxygen transferred, more unit spellings,
  and a model matrix you can edit in the editor.

**Before you upgrade.** Most results change. The
[Upgrading](https://aquakin.readthedocs.io/en/latest/upgrading.html) page has the
steps. The main causes, and what to do:

- **BSM1**: tank-5 ammonia is 1.73 g N/m³ (was 0.46). Pass
  `params=model.default_parameters()` for the old numbers, and
  `criterion="norm"` too in `run_to_steady_state`. A BSM1 flowsheet you
  saved earlier keeps the old numbers, rerun or not: start a new project, or
  put `parameter_set: bsm` in its `asm1` entry in place of any `parameters:`, and set `T` to
  288.15 in every tank's `conditions`. If your influent or tanks have a temperature other
  than 20 °C, load the model with `aquakin.load_model("asm1", parameter_set="bsm")`: plain
  `asm1` now warns there, and nitrifies far too little (19.3 g N/m³ at 15 °C, where 0.6.0
  gave 1.90). The editor does not show that warning.
- **Fits, profiles and reverse-mode sensitivities of a plant with 50 or more
  states** could be wrong, sometimes with `converged=True` and no warning, when the
  feed, a pump or the aeration was constant at first and changed days after the
  start. This is a fault of 0.6.0, cured here. Run such fits again. In 0.6.0, pass
  `integrator=aquakin.IntegratorConfig(colored_jacobian=False)`.
- **Clarifiers, MBRs and SBRs**: MBRs and SBRs without `particulate_species` now hold
  back solids (one MBR's permeate went from 189 to 3.7 g TSS/m³, one SBR's decant from
  198 to 0.14). A flowsheet saved with a clarifier on ASM2d or an ASM3 model may count the
  solids twice: **Checks** and `plant.check()` say so, and give the TSS factors to set.
- **Models with new numbers at their defaults**: `adm1` (and so BSM2, by about 1% in the
  digester; its EQI and methane move by less than 0.03%. Run without `bsm2_parameters`, its
  digester has about 4% more ammonia, since the interface reads asm1's own nitrogen
  content, and its EQI is some 0.2% higher), `asm2d_chemp`, `asm2d_tud`, the `asm3_2step` family,
  `asm3_biop`, `asmn_n2o`, `ozone_bromate`, `uv_h2o2`, `wats_sewer` and every
  `precipitation_*` model. `asm1`, `asm3` and, above 1 mol/m³ of alkalinity,
  `asm2d` are unchanged at 20 °C. Away from 20 °C, `asm2d`, `asm2d_chemp`, `asm2d_tud`,
  `asm3` and `asm3_biop` all change, because their biology ignored the temperature before.
- **The TSS of a plant on ASM2d or ASM3** counts every solid. It was about 3.6 times too low
  (1185 g/m³, not 4300, at `asm2d`'s default concentrations), and sludge production, sludge
  age and EQI move with it.
- **Run these fits again**:
  - fits and profiles that relied on a model's priors, which `calibrate`,
    `profile_likelihood` and new studies no longer apply: pass
    `priors=aquakin.PriorConfig()` (`use_priors: true` in a study) to keep them;
  - profiles of a quantity that has a prior, which left that prior out (a study is not
    marked out of date for it);
  - plant fits and plant studies whose data start after `t = 0` and that give no `t_span`:
    they now start at 0, not at the first sample. One fit returned 12
    where 3 is right;
  - fits with `sigma="estimate"`, for their standard errors and intervals, which were too
    small: they are now larger by 22% for 6 points and 2 parameters, by 3% for 40 and 2.
    Fitted values do not move.

  `predictive_band(t_eval)` reads the times in the fit's own `time_unit`: remove a
  conversion you made yourself.
- **Sludge production and the OCI** now count the sludge a plant builds up or loses, as the
  benchmark defines them. A steady state gives the same figures. BSM1's OCI falls by about
  5% over a week of rain and rises by 1% over a storm, with the benchmark's parameters. A
  short run of BSM2 can move much more: seven days from `build_bsm2()`'s own default start
  cost 12834, not 8467, because the plant is filling up, and a dry week from
  `bsm2_warm_start` 10033, not 9007 (both with `bsm2_parameters`). For a fair figure, start
  from the plant's own steady state, and score whole repeats of the influent's pattern.
- **Loads and effluent limits**: loads are per day, whatever the plant's clock, so rewrite a
  load limit you wrote per hour. The verdict of a limit with a `period`, or on a maximum, a
  percentile or a time above, can change, most of all for an SBR or a bypass. Run such
  evaluations again: a saved one opens as up to date with its old verdict.
- **Studies and saved fits**: a study of a shipped model reads as out of date, because
  nearly every model file changed, and needs one rerun; its saved results can still be read.
  Most studies frozen by 0.6.0 or earlier show what they saved but cannot be run again here:
  unfreeze them, or run them with 0.6.0. 0.6.0 cannot read fits saved by 0.7.0, and may
  refuse a flowsheet saved by it (BSM1's always): keep a copy if someone still uses 0.6.0.
  The other way works.
- **Influent files**: a header's unit is now read or refused. `Q [MLD]` is converted, and
  one that cannot be read (`Q [MGD]`) is refused. Both used to be taken as m³/d, 1000 and
  3785 times off. Check results from such a file. A flow column that `StreamSeries.to_csv`
  writes is named `Q [m3/d]`, not `Q`.
- **Refused now**, where each gave a result:
  - values that cannot be right: a fraction or an efficiency in per cent
    (`blower_efficiency=60`), an unphysical setting assigned after building or given in a
    study, an influent concentration below zero by more than 1% of its peak (set it to 0 if
    that is within the error of the measurement; alkalinity may be negative);
  - a model with other species, order or units given to a unit already connected
    (`WiringError`: connect the plant again). A copy with other parameter values works, and
    an ASM1-ADM1 interface now reads it, so numbers can move;
  - a condition the model does not declare, such as `T` for a model without temperature;
  - a change to a controller the plant made (`plant.units["tank_aeration"].setpoint`):
    change it on the unit it comes from.
- **Your own model files** must give a temperature condition its `units:` (`K` or `degC`).
  One with nitrate, N₂, or dissolved hydrogen or methane must declare `nitrogen_form:` or
  `dissolved_gas:` on it, or its TKN and COD are wrong; loading it warns and gives the line
  to add. Rates in `1/day`, species in `ng/L` or kg, and copies of `asm2d`, `asm3` or
  `uv_h2o2` need a look too: see Upgrading.
- **Your own plant units** must declare `state_layout()` and
  `compartment_volumes()` (see Removed), and be dataclasses or copyable.

Three of the **Known limits** at the end of this section are worth reading first: a steady
state that is not the plant's own ([#2198](https://github.com/DeGrootResearchGroup/aquakin/issues/2198)), BSM2 without `params=` ([#2225](https://github.com/DeGrootResearchGroup/aquakin/issues/2225)), and BSM1 on plain
`asm1` with a temperature.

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
  state. A healthy digester fed only acetate can
  raise it too; the message says how to tell. ([#1851](https://github.com/DeGrootResearchGroup/aquakin/issues/1851), [#2090](https://github.com/DeGrootResearchGroup/aquakin/issues/2090))
- `aquakin.AbsentMineralWarning`: a mineral that grows only onto itself is absent,
  so what it should remove stays dissolved. ([#1773](https://github.com/DeGrootResearchGroup/aquakin/issues/1773))
- `build_a2o(asm2d_chemp, ferric=FerricDose(...))` doses iron to the
  chemical-phosphorus model. ([#1773](https://github.com/DeGrootResearchGroup/aquakin/issues/1773))
- A study keeps the warnings its run raised. The editor, `aquakin study check` and
  the AI assistant show them. ([#1900](https://github.com/DeGrootResearchGroup/aquakin/issues/1900))
- An operating cost states every price it used, with its unit, and marks the ones you did
  not give: those are defaults, representative figures in USD whatever the currency named.
  In `print(ev.cost)`, `OperatingCost.prices`, saved results and the editor. No cost
  changes. ([#2160](https://github.com/DeGrootResearchGroup/aquakin/issues/2160))
- Three warnings for input that gives a plausible wrong plant; no result changes, and
  `plant.check()` lists each. A dissolved species above 1 mol/L, such as `asm1`'s `SALK` of
  7 typed into an ASM2d or ASM3 model (`aquakin.ImplausibleConcentrationWarning`). A main
  feed more than 5 times smaller or larger than the flow that `build_bsm1`, `build_bsm2` and
  `build_a2o` size their pumps for (`aquakin.plant.DesignFlowWarning`, `plant.design_flow`).
  A digester more than 5 °C from the temperature its kinetics hold at
  (`aquakin.DigesterTemperatureWarning`). A flowsheet file keeps the flow as `design_flow:`,
  which 0.6.0 refuses. ([#1887](https://github.com/DeGrootResearchGroup/aquakin/issues/1887), [#1888](https://github.com/DeGrootResearchGroup/aquakin/issues/1888), [#1889](https://github.com/DeGrootResearchGroup/aquakin/issues/1889))
- `Plant.solve(..., balance=True)` integrates everything that crosses the
  plant's boundary on the solver's own steps, and `Plant.mass_balance` reads it.
  On BSM1's dry-weather day the balance closes to 1e-10 instead of 4 to 15%. ([#1627](https://github.com/DeGrootResearchGroup/aquakin/issues/1627))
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
- `Plant.compile()` gives a `CompiledPlant`: the plant's structure worked out once, which no
  later edit reaches. It solves, reads and calibrates as the plant does. Optional; it changes
  no result. ([#1627](https://github.com/DeGrootResearchGroup/aquakin/issues/1627))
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
- `plant.evaluate` reports the oxygen that aeration transfers, in kg O₂/d, for the plant
  and for each tank (`ev.oxygen`). ([#2029](https://github.com/DeGrootResearchGroup/aquakin/issues/2029))
- `StreamSeries.reading(name)` and `.load(name)`: a stream's TSS, COD, BOD, TKN, NOx, TN
  or TP in g/m³ and in kg/d, whatever units its model declares. ([#1988](https://github.com/DeGrootResearchGroup/aquakin/issues/1988))
- More spellings of a unit are read: `1/day`, `hours`, `mg/l`, `ng`, `MLD`, `kPa`,
  `atm`, `%`, `J`, `W` and `Wh` among them. ([#1985](https://github.com/DeGrootResearchGroup/aquakin/issues/1985))
- The default reverse-mode gradient of a plant checks its Jacobian's sparsity pattern at
  every step. A step that lacks an entry is done again with the full Jacobian, with a
  `RuntimeWarning`. ([#2108](https://github.com/DeGrootResearchGroup/aquakin/issues/2108))
- `plant.check()` and an evaluation's `notes` name particulates that the suspended solids
  leave out, and say when a model's solids state and its particulates differ by more
  than 5%. ([#2011](https://github.com/DeGrootResearchGroup/aquakin/issues/2011), [#2020](https://github.com/DeGrootResearchGroup/aquakin/issues/2020))
- In the editor, changing a unit's model lists each species name its settings keep that
  means something else, or is in another unit, in the new model. ([#2077](https://github.com/DeGrootResearchGroup/aquakin/issues/2077))
- A model whose rates are on different time units is named by `check_units()`, and
  solving a plant with it warns. Loading a model warns when `T` is in a unit that is not
  a temperature aquakin reads.

### Changed

**Plants**

- `build_bsm1()` and `build_bsm1_closed_loop()` run an ASM1-named model with the
  benchmark's parameters, not `asm1`'s 20 °C textbook defaults. At the open-loop
  steady state tank 5 has 1.73 g N/m³ of ammonia (was 0.46) and 10.4 of nitrate
  (was 11.6). ([#1338](https://github.com/DeGrootResearchGroup/aquakin/issues/1338))
- An IFAS or MBBR film built without `biofilm_initial` starts at a biofilm's density (10⁴ g
  COD/m³) rather than suspended-liquor concentrations, which understated removal badly. Film
  density counts only solids that carry COD. ([#1474](https://github.com/DeGrootResearchGroup/aquakin/issues/1474), [#1544](https://github.com/DeGrootResearchGroup/aquakin/issues/1544), [#1643](https://github.com/DeGrootResearchGroup/aquakin/issues/1643))
- Defaults published per day (the DO loop's tuning and kLa limits, dosing loops,
  a headspace's `kla` and `k_p`, a settler's `remix_rate`) are converted to the
  plant's clock. Plants on a day clock are unchanged. ([#1590](https://github.com/DeGrootResearchGroup/aquakin/issues/1590), [#1796](https://github.com/DeGrootResearchGroup/aquakin/issues/1796))
- `plant.evaluate` heats digester feed to the digester's own temperature, not
  always 35 °C. BSM2 is unchanged. ([#1592](https://github.com/DeGrootResearchGroup/aquakin/issues/1592))
- A digester cooler than its feed needs no heating. It was credited with negative heating,
  so the heating, and the OCI, of a plant with a hot digester ahead of a cooler one is
  higher. BSM2 is unchanged. ([#1994](https://github.com/DeGrootResearchGroup/aquakin/issues/1994))
- `plant.evaluate(grid_factor=...)` counts the N₂O that the tanks strip in the footprint and
  its carbon charge; it reported 0. Where none is counted, `ev.carbon.direct_n2o` is `None`
  and the report says why. For an SBR saved hourly, solve with `balance=True`. ([#2062](https://github.com/DeGrootResearchGroup/aquakin/issues/2062))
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
- The sludge production of `plant.evaluate`, `evaluate_bsm1` and `evaluate_bsm2` adds the
  change in the solids held (tanks, settler layers, every unit) to the solids wasted, and
  the operational cost index moves with it: BSM1's closed-loop OCI in rain is 15984 (16878
  before, with the same parameters), against the published 15984.5. `ev.sludge` gives both
  parts. The operating cost in money still prices the solids wasted. ([#2095](https://github.com/DeGrootResearchGroup/aquakin/issues/2095))
- `Plant.evaluate`, load limits, studies and saved statistics give every load per day,
  whatever the plant's clock. The load of a sum of species, or of a species per litre,
  is converted and has its unit. ([#2059](https://github.com/DeGrootResearchGroup/aquakin/issues/2059))
- Inputs that contradict themselves are refused, with what to give instead: a filtered COD
  above its total, a percentage for a fraction, a `ref_T` in °C, `uvt` without `uvt_ref`, a
  negative influent concentration, and a temperature given to a model that does not call its
  own `T`. ([#2035](https://github.com/DeGrootResearchGroup/aquakin/issues/2035))
- A plant is refused when a unit's model was replaced, after connecting, by one a connection
  cannot read. It solved with wrong results: 1904 g N/m³ into a digester instead of 388 in
  one case. ([#2103](https://github.com/DeGrootResearchGroup/aquakin/issues/2103))
- A limit on a stream that discharged nothing is neither met nor exceeded: `passed` is
  `None`, `LimitResult.discharged` is `False`, and a study writes `no discharge`. ([#2083](https://github.com/DeGrootResearchGroup/aquakin/issues/2083))
- Setting the controller that a plant makes from its units
  (`plant.units["tank_aeration"].setpoint = 1.0`), which worked in 0.6.0, is refused at the
  next solve or save, with the place to make the change. So is an edit of an
  `ActivatedSludgeTank` after `add_unit`, which the solve ignored. For a sweep, make a new
  tank and `conditions` dict for each plant. ([#2048](https://github.com/DeGrootResearchGroup/aquakin/issues/2048))
- Attributes that a reactor's grid or transport is worked out from (`length`, `velocity`,
  `n_layers`, ...) cannot be assigned on a built `DispersedFlowReactor` or
  `BiofilmReactor`: build a new one. Every other setting assigned is used, also after a
  solve. ([#2052](https://github.com/DeGrootResearchGroup/aquakin/issues/2052))
- A clarifier, thickener or `Aeration` given species its model does not have says what
  to pass instead. Printing a model gives one line; `model.summary()` lists its
  contents. ([#2030](https://github.com/DeGrootResearchGroup/aquakin/issues/2030))
- BSM1 on plain `asm1` warns (`ParameterSetWarning`) when its influent or its tanks have a
  temperature other than 20 °C. The benchmark's constants hold at 15 °C and plain `asm1` reads
  them as 20 °C values, so tanks at 15 °C slow them twice (tank-5 ammonia 19.3 g N/m³, not
  1.73). Load the model with `parameter_set="bsm"`. New `bsm1` projects do, and run at 15 °C.
  ([#1856](https://github.com/DeGrootResearchGroup/aquakin/issues/1856))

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
- `CalibrationResult.predictive_band` reads `t_eval` in the unit the fit's times were
  given in. A fit in minutes gave a band for as many seconds. ([#1971](https://github.com/DeGrootResearchGroup/aquakin/issues/1971))

**Files and input**

- A temperature condition must declare `units: K` or `units: degC`. A temperature on the
  other scale is refused wherever it is given. ([#1445](https://github.com/DeGrootResearchGroup/aquakin/issues/1445), [#1476](https://github.com/DeGrootResearchGroup/aquakin/issues/1476), [#1556](https://github.com/DeGrootResearchGroup/aquakin/issues/1556), [#1591](https://github.com/DeGrootResearchGroup/aquakin/issues/1591))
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
- Loading a 0.6.0 model file warns of each species that needs `nitrogen_form` or
  `dissolved_gas`, and gives the line to add. ([#2057](https://github.com/DeGrootResearchGroup/aquakin/issues/2057))
- A content written as a number times a content per mole (`C: "12 * iC"`) warns on
  loading unless it is certain, since the number states no unit. ([#2061](https://github.com/DeGrootResearchGroup/aquakin/issues/2061))
- Units that were misread now give the right number: rate constants in `1/day`, species
  in `ng/L`, `mbar`, `hPa`, `MPa`, `dL`, `hL` and `mins`. `Mg` and `mS` are refused, as
  one capital away from `mg` and `ms`. ([#1985](https://github.com/DeGrootResearchGroup/aquakin/issues/1985))
- `aquakin study run` names `--replace` when a study already has results. ([#1892](https://github.com/DeGrootResearchGroup/aquakin/issues/1892))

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
- `to_latex()` lost a pair of parentheses in the three hydrolysis rates of `asm2d_tud`
  (and in rates of your own of that form), and printed `1e-12` as *1 e* minus 12. Check
  a table you published. Nothing computed changes. ([#2089](https://github.com/DeGrootResearchGroup/aquakin/issues/2089))
- `check_conservation` no longer reports a leak for a correct denitrification with
  nitrate in moles or in g NO₃. A parameter set is converted to the unit a variant
  states, and `composition: {}` replaces the base's. ([#2006](https://github.com/DeGrootResearchGroup/aquakin/issues/2006))
- A model's time unit is read from its rates alone. A light constant in `umol/m2/s` left
  it undetermined, and an hourly plant then ran 24 times too fast.

**Plant results**

- `Plant.steady_state` no longer reports as converged an unstable washout, a state that is
  not unique, or one that grows without bound. It can still settle on a stable washed-out
  state: see [#2198](https://github.com/DeGrootResearchGroup/aquakin/issues/2198) under Known limits. ([#1328](https://github.com/DeGrootResearchGroup/aquakin/issues/1328), [#1329](https://github.com/DeGrootResearchGroup/aquakin/issues/1329), [#1471](https://github.com/DeGrootResearchGroup/aquakin/issues/1471), [#1583](https://github.com/DeGrootResearchGroup/aquakin/issues/1583))
- `Plant.run_to_steady_state` stopped early, while slow states still moved: BSM1 at day 37,
  where it now runs to day 105. It uses the same test as `steady_state`;
  `criterion="norm"` gives the earlier one. ([#1370](https://github.com/DeGrootResearchGroup/aquakin/issues/1370))
- A solve could step over a short pulse in a quiet run: in an influent, a
  recorded signal, a clarifier schedule, a reactor inlet or track, or a `step()`
  in an expression, one repeated with `mod()` or `floor()` included. Each of these now
  ends a step. A tank aerated for six minutes of every hour was solved as if it had no
  air. An expression whose switches cannot be found, such as `step(sin(t))`, warns, with
  a form to write instead. ([#2087](https://github.com/DeGrootResearchGroup/aquakin/issues/2087), [#1466](https://github.com/DeGrootResearchGroup/aquakin/issues/1466), [#1589](https://github.com/DeGrootResearchGroup/aquakin/issues/1589), [#1640](https://github.com/DeGrootResearchGroup/aquakin/issues/1640))
- A solution is read at the parameters it was solved with. Its flows, sludge age
  and energy used to be reported at the plant's defaults. Reading it at others is
  an error. ([#1478](https://github.com/DeGrootResearchGroup/aquakin/issues/1478))
- Editing a unit's volume, aeration or flow, its model or an influent in place
  takes effect at the next solve, gradients included. Such an edit could be
  silently ignored. ([#1330](https://github.com/DeGrootResearchGroup/aquakin/issues/1330), [#1364](https://github.com/DeGrootResearchGroup/aquakin/issues/1364), [#1470](https://github.com/DeGrootResearchGroup/aquakin/issues/1470), [#1645](https://github.com/DeGrootResearchGroup/aquakin/issues/1645), [#1712](https://github.com/DeGrootResearchGroup/aquakin/issues/1712))
- `MBRUnit` retains solids and `SBRUnit` settles them by default. Left unset,
  they retained and settled nothing. SBR draws follow the settled layers, and SBR
  aeration counts in energy and N₂O. ([#1467](https://github.com/DeGrootResearchGroup/aquakin/issues/1467), [#1545](https://github.com/DeGrootResearchGroup/aquakin/issues/1545), [#1593](https://github.com/DeGrootResearchGroup/aquakin/issues/1593), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- Mass balances count biofilm reactions, stripped gas, liquid held in a delay and SBR phase
  switches and an outlet that a sensor or an oxygen controller reads, treat a digester's gas
  as gas, and say when a closure cannot be trusted. ([#1325](https://github.com/DeGrootResearchGroup/aquakin/issues/1325), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1594](https://github.com/DeGrootResearchGroup/aquakin/issues/1594), [#1615](https://github.com/DeGrootResearchGroup/aquakin/issues/1615),
  [#1636](https://github.com/DeGrootResearchGroup/aquakin/issues/1636), [#1797](https://github.com/DeGrootResearchGroup/aquakin/issues/1797), [#1859](https://github.com/DeGrootResearchGroup/aquakin/issues/1859))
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
- TSS and sludge figures count the same solids as the clarifier on every model, found by
  declaration rather than by species name. ASM1 plants are unchanged. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1613](https://github.com/DeGrootResearchGroup/aquakin/issues/1613),
  [#1614](https://github.com/DeGrootResearchGroup/aquakin/issues/1614), [#1800](https://github.com/DeGrootResearchGroup/aquakin/issues/1800))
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
- `Plant.connect` refuses to feed a port twice or an outlet to two inlets, which lost or
  duplicated flow, also when `plant.connections` is edited directly. `plant.check()` also
  reports SBR schedules that overfill or miss their feed. ([#1317](https://github.com/DeGrootResearchGroup/aquakin/issues/1317), [#1334](https://github.com/DeGrootResearchGroup/aquakin/issues/1334), [#1372](https://github.com/DeGrootResearchGroup/aquakin/issues/1372),
  [#1390](https://github.com/DeGrootResearchGroup/aquakin/issues/1390), [#2192](https://github.com/DeGrootResearchGroup/aquakin/issues/2192))
- `kla_history` works on a solution that was loaded or built from states. ([#1458](https://github.com/DeGrootResearchGroup/aquakin/issues/1458))
- A plant made only of stateless units solves, and a slow recycle loop that did
  not converge says so. ([#1616](https://github.com/DeGrootResearchGroup/aquakin/issues/1616), [#1594](https://github.com/DeGrootResearchGroup/aquakin/issues/1594))
- An organism neither fed nor seeded stays at exactly zero, in the plant and reactor
  solves, `solve_sensitivity` and `steady_state`. A derivative taken through a solve
  with `jax.grad` or `jax.jvp`, and a solver you pass in yourself, are not covered.
  ([#2070](https://github.com/DeGrootResearchGroup/aquakin/issues/2070))
- A tank running `adm1` that is not an `ADM1DigesterUnit`, such as a `CSTRUnit`, is refused.
  It reported 1086 kg/d of methane where 321 is right, with no message. So is a model of
  your own that carries its gas as states. ([#2012](https://github.com/DeGrootResearchGroup/aquakin/issues/2012))
- A setting that a unit's constructor refuses is refused however it is given: assigned
  later, by name, in a study or in `params`. Such a plant made or lost material.
  `Plant.calibrate` keeps each fitted setting where its unit can run. ([#2046](https://github.com/DeGrootResearchGroup/aquakin/issues/2046))
- An ASM1-ADM1 interface and the mass balance read the nitrogen contents of the models the
  plant runs, also after a changed copy was assigned to its units. The interface used fixed
  ones, so a model with other contents sent 13% too much nitrogen into the digester in one
  case. `ParameterizedTranslator` lets your own translator read its models too. ([#1455](https://github.com/DeGrootResearchGroup/aquakin/issues/1455),
  [#2103](https://github.com/DeGrootResearchGroup/aquakin/issues/2103))
- `build_bsm1` and `build_bsm1_closed_loop` give the benchmark's rates on
  `bsm2_asm1_model()` too. The tanks ran at 20 °C, where its 15 °C constants are too fast
  (tank-5 ammonia 0.41 g N/m³ with the benchmark's parameters, not 1.73). ([#1856](https://github.com/DeGrootResearchGroup/aquakin/issues/1856))
- Digested sludge that passes a mixer, a splitter or a tank before `ADM1toASM1` keeps the
  digester's pH; the reject's alkalinity was some 8% low. BSM2 is
  unchanged. ([#2037](https://github.com/DeGrootResearchGroup/aquakin/issues/2037))
- A settler that reads solids in moles as g/m³ warns at a solve. ([#2194](https://github.com/DeGrootResearchGroup/aquakin/issues/2194))
- On a plant with several digesters, `plant.evaluate` and the mass balance add up all of
  them; they used the first. `plant.digester_gas` takes `digester="name"`. ([#1991](https://github.com/DeGrootResearchGroup/aquakin/issues/1991))
- Storage tanks: one stays between its empty level and its volume, with the excess over its
  bypass (`steady_state()` could return more than the tank holds; with no feed at all it can
  still return a level below empty); and a part-full tank warms and cools as the water it
  holds, not as if it were full (with `HeatBalanceTemperature`). ([#2073](https://github.com/DeGrootResearchGroup/aquakin/issues/2073), [#2042](https://github.com/DeGrootResearchGroup/aquakin/issues/2042))
- `evaluate_bsm2` with a named `effluent_port` scores that stream alone; it added the
  bypassed sewage's BOD. `storage_report` gives an SBR's shortfall however often the
  solution was saved. ([#2014](https://github.com/DeGrootResearchGroup/aquakin/issues/2014))
- Effluent limits: a limit with a `period` averages each whole period, edges included (a met
  limit could read as exceeded). A maximum, a percentile or a time above a value judges only
  what the stream discharges: an SBR's maximum TSS read its mixed liquor, and a bypass over
  its limit could read as met. ([#2000](https://github.com/DeGrootResearchGroup/aquakin/issues/2000), [#2083](https://github.com/DeGrootResearchGroup/aquakin/issues/2083))
- The sludge age no longer counts a bypass's untreated solids as sludge lost (far too short
  on BSM2 with its bypass open), nor a thickener on the wasted sludge, and is right for
  parallel trains. BSM1's and BSM2's do not change. ([#2001](https://github.com/DeGrootResearchGroup/aquakin/issues/2001), [#2014](https://github.com/DeGrootResearchGroup/aquakin/issues/2014))
- `sludge_metrics` and `evaluate` read each reactor and stream with its own model, and
  `mass_balance` counts the oxygen supplied in the unit the model declares. A mixed
  plant's sludge age or F:M could be 1000 times off. ([#1915](https://github.com/DeGrootResearchGroup/aquakin/issues/1915))
- EQI, TKN and effluent averages are right for a model that declares its COD or nitrogen
  contents in other units. A model without ASM1's nitrogen species is refused by name.
  A model of your own whose `composition:` leaves out its biomass's nitrogen no longer has
  it added to the TKN. ([#1988](https://github.com/DeGrootResearchGroup/aquakin/issues/1988))
- `effluent_quality_index(stream)` counts the flow per day; an hourly plant's was 24
  times too small. ([#2099](https://github.com/DeGrootResearchGroup/aquakin/issues/2099))
- An influent or dose that leaves out the model's suspended-solids state is named by
  `plant.check()`. A limit is not reported as met when the mean is negative. ([#2019](https://github.com/DeGrootResearchGroup/aquakin/issues/2019))
- A clarifier or separator settles a particulate its model gained, and `plant.check()`
  warns of one its list leaves out. ([#2003](https://github.com/DeGrootResearchGroup/aquakin/issues/2003))
- An `MBRUnit` whose drawn sludge is recirculated solves;
  it was refused with "the recycle loop has no outlet". ([#2047](https://github.com/DeGrootResearchGroup/aquakin/issues/2047))
- `LayeredSettling`'s default velocity is per day on every clock; an SBR on an hourly
  plant settled 24 times too fast. Settling settings changed after a solve are used.
  ([#2060](https://github.com/DeGrootResearchGroup/aquakin/issues/2060))
- A plant changed after it was built is saved as it is solved, and an edit of a
  `TakacsClarifier`'s layers or factors takes effect. ([#2040](https://github.com/DeGrootResearchGroup/aquakin/issues/2040))
- A setting of your own unit that is a `set` or a `deque` can be edited in place; the solve
  used the old items without a warning.
- An `IFASUnit` under a controller, and `ASM1toADM1(strict=True)`, solve in a plant of
  50 states or more. A default gradient with the strict translator still needs
  `IntegratorConfig(colored_jacobian=False)`. ([#2114](https://github.com/DeGrootResearchGroup/aquakin/issues/2114), [#2154](https://github.com/DeGrootResearchGroup/aquakin/issues/2154))
- `sol.to_dataframe(unit)` and `to_csv(unit=...)` head the states of a clarifier's layers, a
  delay, a contact tank, a sensor and a controller with what they are, in their own units;
  they carried the names of the model's species. `units=` is refused for these units.
  ([#2084](https://github.com/DeGrootResearchGroup/aquakin/issues/2084))
- An average over samples all at one time is the last sample; it was `nan` or zero.
- A carbon footprint's note gives the warming potentials it used. ([#2059](https://github.com/DeGrootResearchGroup/aquakin/issues/2059))

**Reactors and solvers**

- A run started far below the model's reference concentrations meets its
  tolerance: a decay from 10⁻⁵ of them was 45% wrong. ([#1472](https://github.com/DeGrootResearchGroup/aquakin/issues/1472))
- `steady_state` of the axial and biofilm reactors converges for models in mol/L
  and where oxygen runs out. If it does not converge it warns and sets
  `converged=False`, instead of raising `RuntimeError`. ([#1316](https://github.com/DeGrootResearchGroup/aquakin/issues/1316), [#1343](https://github.com/DeGrootResearchGroup/aquakin/issues/1343), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- `IntegratorConfig(order=5)` meets `rtol` at the save times (it was 10 to 500
  times worse). ([#1486](https://github.com/DeGrootResearchGroup/aquakin/issues/1486))
- Changing a reactor's tolerances or integrator settings after its first solve takes effect,
  and `solve_sensitivity` uses them. ([#1324](https://github.com/DeGrootResearchGroup/aquakin/issues/1324), [#1343](https://github.com/DeGrootResearchGroup/aquakin/issues/1343), [#1486](https://github.com/DeGrootResearchGroup/aquakin/issues/1486), [#1638](https://github.com/DeGrootResearchGroup/aquakin/issues/1638), [#1674](https://github.com/DeGrootResearchGroup/aquakin/issues/1674), [#1707](https://github.com/DeGrootResearchGroup/aquakin/issues/1707))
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
- A reactor edited after it was built no longer changes the answer of another one.
  ([#2052](https://github.com/DeGrootResearchGroup/aquakin/issues/2052))
- Events in a very short run happen at their own times: times closer than 1e-9 of the
  time unit were taken as one. ([#2054](https://github.com/DeGrootResearchGroup/aquakin/issues/2054))
- A model's first use can be inside `jax.jit`. ([#2010](https://github.com/DeGrootResearchGroup/aquakin/issues/2010))

**Gradients**

- The default reverse-mode gradient of a plant with 50 or more states was wrong,
  without a warning, when the feed, a pump or the aeration first changed days
  after the start, or when the only flow into a unit started late. BSM1, BSM2 and A²O
  with their own influents were right, as were plain solves and forward mode. ([#2097](https://github.com/DeGrootResearchGroup/aquakin/issues/2097),
  [#2050](https://github.com/DeGrootResearchGroup/aquakin/issues/2050))
- A fit or a sensitivity by a constant that sets where a `mod()` or `floor()` jumps is
  refused. Its derivative left out the jump that moves. ([#1967](https://github.com/DeGrootResearchGroup/aquakin/issues/1967))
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
- `design_from_candidates(criterion="modified_E")` no longer returns an empty design,
  `optimize_experiment` no longer stops at its start when `log det F` is near 0, and rival
  models in different units are refused. ([#1342](https://github.com/DeGrootResearchGroup/aquakin/issues/1342), [#1450](https://github.com/DeGrootResearchGroup/aquakin/issues/1450), [#1481](https://github.com/DeGrootResearchGroup/aquakin/issues/1481))
- `identifiable_functions` lists nothing as identifiable without a proof. ([#1595](https://github.com/DeGrootResearchGroup/aquakin/issues/1595))
- An initial state or parameter vector given as whole numbers no longer cuts what is
  fitted to a whole number; a wrong constant was reported as converged. ([#2065](https://github.com/DeGrootResearchGroup/aquakin/issues/2065))
- A profile likelihood counts the prior on the profiled quantity. Its interval could
  exclude the fitted value. ([#1908](https://github.com/DeGrootResearchGroup/aquakin/issues/1908))
- A profile warns when its grid is too coarse for its interval, which could be wrong by
  half its width. ([#2036](https://github.com/DeGrootResearchGroup/aquakin/issues/2036))
- `calibrate` and `Plant.calibrate` warn, and report `converged=False`, when nothing
  observed responds to anything fitted, such as a growth rate fitted to an inert species.
  They could return the starting value as converged (`calibrate` with `laplace=False`). ([#2098](https://github.com/DeGrootResearchGroup/aquakin/issues/2098))
- `solve_sensitivity` controls the error for a parameter whose value is exactly 0, such as a
  supply switched off; the answer could be far off with no message. It takes 1.4 to 3 times
  as long. `PlantSensitivitySettings(param_scale=...)` gives a parameter's typical
  size. ([#2158](https://github.com/DeGrootResearchGroup/aquakin/issues/2158))
- `calibrate` with the stable method refuses a biofilm reactor that does not solve a batch
  and a plug-flow reactor whose conditions change along it. It fitted a plain batch in their
  place. ([#2064](https://github.com/DeGrootResearchGroup/aquakin/issues/2064))
- `sample_posterior` samples a rate that the fit left on its bound. ([#2071](https://github.com/DeGrootResearchGroup/aquakin/issues/2071))
- `optimize_experiment` and `optimize_discrimination` find better designs, and no longer
  stop with an error or, depending on the computer, at a poor design. Designs can differ
  from earlier ones, and a search usually takes up to about 2.5 times as long, and more
  where it used to stop almost at once. `n_iter` counts every search. ([#2096](https://github.com/DeGrootResearchGroup/aquakin/issues/2096), [#2134](https://github.com/DeGrootResearchGroup/aquakin/issues/2134),
  [#2142](https://github.com/DeGrootResearchGroup/aquakin/issues/2142), [#2177](https://github.com/DeGrootResearchGroup/aquakin/issues/2177), [#2187](https://github.com/DeGrootResearchGroup/aquakin/issues/2187))
- `design_from_candidates` without a `base` no longer picks a design by the units of the
  parameters. It could return one with a third or less of the best one's efficiency.
  ([#2081](https://github.com/DeGrootResearchGroup/aquakin/issues/2081))
- A design scored on a `subset` is right when it does not determine the other
  parameters. It scored as singular, and could put other candidates in the wrong order.
  ([#2079](https://github.com/DeGrootResearchGroup/aquakin/issues/2079))

**Studies, files and the editor**

- Opening and saving a flowsheet leaves its fingerprint alone, so its studies stay
  current. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1443](https://github.com/DeGrootResearchGroup/aquakin/issues/1443))
- Studies convert the units their data state, read influent tables on the plant's clock, and
  use or refuse every setting (a `fisher` or `rank` study ignored `transforms`). A plant
  calibrate study saves a fit `load_calibration` reads. ([#1335](https://github.com/DeGrootResearchGroup/aquakin/issues/1335), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1480](https://github.com/DeGrootResearchGroup/aquakin/issues/1480), [#1485](https://github.com/DeGrootResearchGroup/aquakin/issues/1485))
- A header's unit is converted (`t [minutes]`) or, if it cannot be read, refused. It was
  ignored: a silent factor of 1440 for minutes on a plant in days. ([#1590](https://github.com/DeGrootResearchGroup/aquakin/issues/1590))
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
- Studies: a list of numbers with decimal commas is refused (it was read as twice as many
  numbers), a profile's interval has the level of its `delta`, a steady study saves every
  channel of a stream, a time window keeps the save at each end, and
  `dtmax` works where it can. ([#2007](https://github.com/DeGrootResearchGroup/aquakin/issues/2007), [#2034](https://github.com/DeGrootResearchGroup/aquakin/issues/2034))
- Charts and the AI assistant's figures use every saved time, state units, and say when
  results are out of date. ([#2004](https://github.com/DeGrootResearchGroup/aquakin/issues/2004))
- The editor no longer drops or changes repeated or half-filled rows or a unit without
  its zones: it refuses them by name, or keeps
  them. It refuses to save over a study another program changed. ([#2005](https://github.com/DeGrootResearchGroup/aquakin/issues/2005))
- In the editor, a clarifier counts a model's suspended solids once; a unit moved to
  another model gets its default conditions; one **Undo** takes back a model you applied,
  and only that; and the results name each scenario that missed a limit. ([#2021](https://github.com/DeGrootResearchGroup/aquakin/issues/2021), [#2094](https://github.com/DeGrootResearchGroup/aquakin/issues/2094),
  [#2027](https://github.com/DeGrootResearchGroup/aquakin/issues/2027), [#2033](https://github.com/DeGrootResearchGroup/aquakin/issues/2033))
- A model, flowsheet or study that is not UTF-8 is refused by name, with the line and what
  to do. 0.6.0 on Windows wrote such files. ([#2067](https://github.com/DeGrootResearchGroup/aquakin/issues/2067))
- An influent whose `T` is in a unit aquakin does not read (`degF`) is refused; it was
  read as kelvin.

**Clearer errors**

- NaN, infinite, negative, out-of-range, misspelt or wrongly shaped inputs are refused where
  they enter, naming the entry: states, parameters, tolerances, `sigma`, save times, unit
  settings, conditions, inlets, model files and expressions. ([#1341](https://github.com/DeGrootResearchGroup/aquakin/issues/1341), [#1342](https://github.com/DeGrootResearchGroup/aquakin/issues/1342), [#1344](https://github.com/DeGrootResearchGroup/aquakin/issues/1344),
  [#1345](https://github.com/DeGrootResearchGroup/aquakin/issues/1345), [#1371](https://github.com/DeGrootResearchGroup/aquakin/issues/1371), [#1374](https://github.com/DeGrootResearchGroup/aquakin/issues/1374), [#1375](https://github.com/DeGrootResearchGroup/aquakin/issues/1375), [#1391](https://github.com/DeGrootResearchGroup/aquakin/issues/1391), [#1407](https://github.com/DeGrootResearchGroup/aquakin/issues/1407), [#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423), [#1479](https://github.com/DeGrootResearchGroup/aquakin/issues/1479), [#1483](https://github.com/DeGrootResearchGroup/aquakin/issues/1483))
- `calibrate` with the stable adjoint refuses a reactor with a `dtmax`, which it
  ignored, and `sample_posterior` refuses a reactor other than the fit's. ([#1423](https://github.com/DeGrootResearchGroup/aquakin/issues/1423))
- Loading a model warns of contents or solids it cannot convert or count. ([#1725](https://github.com/DeGrootResearchGroup/aquakin/issues/1725), [#1800](https://github.com/DeGrootResearchGroup/aquakin/issues/1800))

---

## Fragments to correct before towncrier runs

The thirteen contradictions found in the first draft were corrected in the
fragments. Two are left:

| Fragment | What it says | What is true |
|---|---|---|
| `1586.changed` | a study saved earlier without `use_priors` still fits with the priors | Only one that was already run. One never run now fits without them (`1901.changed`) |
| `2081.fixed` | names `method="exhaustive"` | The function refuses that value (it takes `auto`, `relaxed`, `greedy`, `exchange`); `auto` searches every set of a small pool |

## Entries merged or dropped

- **Dropped: they fix or speed up something 0.6.0 did not have.** `1634.fixed`
  and `1635.fixed` (`sigma_units`, `time_unit` of a noise record), `1874.fixed`
  (studies read as stale for the new `use_priors` default) and `1904.fixed` (a
  flowsheet's own `parameters:` hid an edit in the editor).
- **Dropped too: `2036.fixed.1`** (#2209, a profile beside a steep wall), a fault that came after 0.6.0.
  For the same reason (RR ran 0.6.0 or read the issue): `1948`, `2063`, `2066`, `1972`,
  `2088`, `2072`, `2039`, and parts of `2034` (a feed with `constants`, "CSV UTF-8") and
  `2005` (an SBR's temperature correction). `2002`: 0.6.0 refused such a column, so it is
  no wrong result of 0.6.0; its entry under Fixed is dropped too.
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

Merged after #2231, or still to merge, and so not in it yet. Take each entry from the
fragment that is in `main`:

- #2235 (Weekly's dependency checks) needs no entry.
- #2228 (#1980, #2200) is in `main` and has no entry: both faults came after 0.6.0.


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
  were repeated by WW. BSM1's, 0.6.0 to main (WW, six cases, each within 0.01 % of the published
  value): dry -0.1 %, rain -5.4 % open and -5.3 % closed, storm +1.3 %.
  RR, 28 December, got the opposite sign from `bsm2_warm_start` over seven dry days on
  `build_bsm2()`: 9127 to 7522 (-18 %), and 10262 to 8637 with `do_control=True`. WW
  found why: RR ran the plant's default parameters (solids held -536 kg/d), WW and AH
  `bsm2_parameters` (+343 kg/d). WW's "before" figures are main's OCI without the solids
  held, not runs of 0.6.0. Real runs of 0.6.0: 9127 (RR, defaults), 9006.6 (AH,
  `bsm2_parameters`).
- #2059, loads per day on any clock. Saved results of a plant whose clock is not days
  need a new evaluation.
- Edits of `fixed_mask` on a `BiofilmReactor` are to work, not be refused, with a
  correction to `2052.changed.md` (after #2121).
- A warning when a plant is solved with a model whose rates are on two clocks
  (after #2126; #2156).
- From the owner's answers of the afternoon of 27 December, each to be checked against
  its fragment when it merges:
  - *Fixed:* `solve_sensitivity` controlled no error for a parameter whose value is 0
    (#2158); exported unit states carried the names of other species (#2084); the best
    of several candidate designs could be missed when its numbers are very small (#2081
    item 2).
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

Each says who meets it, how to notice it, what to do, and whether 0.6.0 has it too. MM ran
nearly every item, with its advice, on `main` e0038fb5 and on 0.6.0 (27 December); what was not run
is marked in "Notes on the limits" below. Take one out when its cure merges.

**A result can be wrong**

- **#2198, `steady_state()` can return another steady state than the one the plant
  reaches.** Some plants have more than one true steady state, such as a healthy one and one
  in which the organisms have washed out or the digester has failed. `converged` is `True`
  for either. In 0.6.0 too for the digester below; new since 0.6.0 for the BSM1 loop on
  `NOx`, which then washed out in a long run as well.
  - Who: most of all BSM1 with `asmn_n2o` on its default nitrate loop (`SNO`). From its own
    start the answer is right, but from starts with every value moved by up to 20 or 50%,
    19 of 80 gave a wrong state reported as converged and 37 did not converge. Controlled on
    `NOx` it is wrong from its own start: effluent ammonia 42.4 g N/m3, where the plant
    settles at 1.27. Then a digester (`adm1`) fed acetate alone: right from its own start,
    but the failed digester from 3 of 30 starts moved by up to 1%, and from 13 of 30 at 20%
    (0.6.0: 2 and 16). BSM2 only from a start far from its own (8 of 40 at 50%, none of 40
    at 20%). A2O was not right from 2 of 80 moved starts. BSM1 with `asm1` was always right.
  - Notice: no message. A group of organisms is at or near 0 in the state found.
  - Do: for BSM1 with `asmn_n2o`, use `run_to_steady_state()`, which follows the plant in
    time. For another plant, where the answer matters, compare the state with that run's.
    Compare the states themselves: on the digester that run found the right state but
    reported that it had not converged. In the BSM1 loop on `NOx`, 0.1 g/m3 of nitrifiers in
    the feed also helps.
- **#2225, BSM2 without `params=` does not run on the benchmark's parameters.** In 0.6.0 too.
  - Who: anyone who solves or evaluates `build_bsm2()` without
    `params=bsm2_parameters(asm1, adm1)`. Eight of `asm1`'s parameters then differ from the
    benchmark's. (BSM1 has its own set by default from 0.7.0.)
  - Notice: no message. Over a dry week from the warm start the OCI is 7522, not 10033.
  - Do: pass `params=bsm2_parameters(asm1, adm1)` to every solve and evaluation.
- **BSM1 on plain `asm1` with a temperature other than 20 °C nitrifies far too little, and the
  editor does not say so** (#1966; the editor's part is #1900 and #1960). New since 0.6.0 for
  a plant run without `params=`.
  - Who: anyone who builds BSM1 on `load_model("asm1")` and gives its influent or tanks a
    temperature, or runs a flowsheet saved from such a plant. At 15 °C tank-5 ammonia is
    19.3 g N/m3, where 1.73 is right and 0.6.0 gave 1.90.
  - Notice: Python warns (`ParameterSetWarning`). The editor shows nothing: the warning goes
    to the run's standard error.
  - Do: `aquakin.load_model("asm1", parameter_set="bsm")`; in a flowsheet file,
    `parameter_set: bsm` in the `asm1` entry and `T` at 288.15 in every tank's `conditions`.
- **#2098, a digester's gas read from its effluent stream is 0, so a fit to it learns
  nothing.** New since 0.6.0, which gave a value there.
  - Who: anyone who reads a gas species (`S_gas_ch4`) from `digester.effluent`, which is a
    liquid. A limit on it is always met.
  - Notice: a fit warns and reports `converged=False`, or stops with an error; an output or
    a limit says nothing.
  - Do: read it from the unit, `("digester", ["S_gas_ch4"])`.
- **#2077, BSM1's closed loop on the `asmn_n2o` model controls nitric oxide, not nitrate.**
  In 0.6.0 too.
  - Who: `build_bsm1_closed_loop` with `asmn_n2o` and no `nitrate_species`. It takes `SNO`,
    which is nitrate in `asm1` and nitric oxide in this model. BSM1 on `asm1` is right.
  - Notice: no message. The internal recycle runs at its limit, and the effluent ammonia is
    1.97 g N/m3 where a loop on nitrate gives 1.27.
  - Do: `build_bsm1_closed_loop(model, nitrate_species="NOx")`, then
    `plant.run_to_steady_state()` (see #2198).
- **#2148, a used-up substrate can stay at zero for a while after its supply returns.** In
  0.6.0 too.
  - Who: a model of your own with a half-saturation (Monod) constant far below `atol`, or
    loosened tolerances. No shipped model gave a wrong result at the default settings (107
    cases tried).
  - Notice: no message. The substrate stays at zero although more is supplied than is
    taken up.
  - Do: keep the default tolerances. If you loosened them, tighten `rtol` and `atol` to
    compare. Set `clip_negative_states: true` in the model as well; by itself it does not
    cure loosened tolerances.
- **#2124, `asm2d_tud` can miss the growth of nearly empty PAO stores.** In 0.6.0 too.
  - Who: a batch with PAOs whose `XPP` and `XPHA` both start at tiny values that are
    not zero (1e-12 g/m3). No plant or tank tried got there by itself, and `asm2d` and
    `asm3_biop` do not do it.
  - Notice: no message. The acetate is hardly taken up and both stores stay empty
    (acetate 1.47 g/m3, where 0.19 is right).
  - Do: start the stores at a real value (1e-6 g/m3 was enough), or give a smaller
    `atol` (`rtol=1e-8, atol=1e-20` was right).
- **#2207, the reject water of a digester that is not at 35 °C has the wrong
  alkalinity.** In 0.6.0 too.
  - Who: a plant with `ADM1toASM1` straight behind such a digester, for example a
    thermophilic one: 16% low at 55 °C in one case. BSM2, at 35 °C, is right.
  - Notice: no message.
  - Do: set the interface's `T_op` to the digester's temperature in kelvin:
    `ADM1toASM1(adm1, asm1, T_op=328.15)`. The error was then about 2% (tried on one
    liquid).
- **#2201 and #2205, a translator of your own built on `IdentityTranslator` is taken for
  no translator at all in two places.** In 0.6.0 too.
  - Who: someone with a class built on `aquakin.plant.translators.IdentityTranslator`.
  - Notice: no message. The saved flowsheet has a plain connection; a controller that
    senses through the translator can read 0.
  - Do: write the translator as a class of its own, which both places refuse.
- **#2178, a digester's gases with names of your own leave with the liquid.** In 0.6.0 too.
  - Who: your own copy of `adm1` whose gas states are renamed, in an `ADM1DigesterUnit`.
  - Notice: no message. The gas species is not 0 in the digester's effluent.
  - Do: give their names in `gas_species=`, for example
    `gas_species=("S_gas_h2", "G_ch4", "S_gas_co2")`.
- **#2142, `optimize_experiment` with `criterion="E"` can report success at a design well
  short of the best.** In 0.6.0 too, where the same search mostly stopped with an error.
  - Who: anyone who designs an experiment with criterion E over a wide sampling window. E
    has several local optima. The start chooses which one a search ends at, and so can
    rounding, so two computers or two JAX versions can give different designs.
  - Notice: no message. The same design problem gives another `value` from another start.
  - Do: run it from several starts with the samples spread differently, and keep the design
    with the highest `value`. In one case (8 samples from 1 to 1800 s, 24 starts), 10 starts
    ended about 40% below the best, all with `success=True`. Five starts together would give
    a design within about 8% of the best more than nine times in ten.

**A gradient, a fit or an interval can be wrong; the simulation is right**

- **#2076, a derivative by a concentration that is exactly 0 is wrong.** The slope of the
  rates there comes out at half its value, and the error grows over the run. In 0.6.0 too.
  - Who: `jax.grad`, `jax.jacfwd` or `solve_sensitivity` for the sensitivity to an organism
    or substance that starts at exactly 0, or a fit of such a starting amount. In one tank
    without nitrifiers, the sensitivity of ammonia to their seed was -8 where -124 is right.
  - Notice: no message, and all the gradient methods agree with each other.
  - Do: start from a very small amount instead of 0, for example 1e-9.
- **#2102, the gradient by an initial concentration can be wrong.** In 0.6.0 too.
  - Who: a fit or a sensitivity of a start that is exactly zero, for a species that
    then grows and is otherwise absent; or, in a model that divides by a store, of a
    start far below the tolerance.
  - Notice: no message, and a tighter `rtol` gives the same wrong value at zero. A
    finite difference from a small positive start disagrees. (Growth at 0.5/d for 12 d
    from zero: 132.37 where 403.43 is right.)
  - Do: start from a small amount that is not far below the tolerance (1e-6 and 0.001 g/m3
    were right), or limit the step with `dtmax`.
- **#2175, the derivative by a flow that is exactly zero is 0 where it should not
  be.** In 0.6.0 too. At any flow above zero, however small, it is right.
  - Who: a sensitivity to a closed pump or bypass, or a splitter fraction of 0; and a
    fit or a design whose flow can reach 0, which then stays there.
  - Notice: no message. The sensitivity is exactly 0, or the fitted flow ends at 0.
  - Do: start and bound the flow a little above zero (1e-9 m3/d was right).
- **#2162, gradients of a plant with a storage tank that fills and then drains can be
  wrong.** In 0.6.0 too, and worse: there the derivatives of the tank's volume are wrong as
  well.
  - Who: a gradient, a fit, a sensitivity or a standard deviation of a plant with a
    `StorageTank` that fills during the run and drains later because its feed falls
    below its release (evening out a daily pattern).
  - Notice: no message. The tank reaches its full level (`full_fraction` times the volume,
    90% by default) and falls again later. In one tank the derivative was -0.053 where
    -0.146 is right with a 5% swing in the feed; with 20% and 90% even the sign is wrong.
    Only a feed that drops in one step is safe.
  - Do: take central differences for those derivatives, with a tight `rtol` (1e-10), or
    a tank large enough that it does not fill.
- **#2141 and #2074, gradients can be wrong where something in a plant switches.** In
  0.6.0 too. The time of the switch moves with the parameters, and the derivative leaves
  that out.
  - Who: a gradient, a fit, a sensitivity or a standard deviation of a plant with a
    thickener whose feed crosses its target solids during the run (not BSM2, whose
    feeds are far below), a control law with `step()` on a measured state that crosses
    its level, or possibly an SBR with a very long quiet phase.
  - Notice: no message, except that `steady_state_sensitivity` gives NaN for the whole
    plant when a state cannot move, such as a full storage tank (BSM2 with
    `RejectStorage()`).
  - Do: compare with central differences at a tight `rtol`. For the NaN, take the
    gradient of `steady_state`.
- **#2159, a derivative taken through the solve of an absent organism can grow from
  round-off.** In 0.6.0 too.
  - Who: `jax.jvp`, `jax.jacfwd` or `method="through_solve"` over a long run with an
    organism that is neither fed nor seeded, with `order=5`.
  - Notice: no message. From about 300 d the value drifts or becomes absurd, up to 1e16 in
    one tank, and changes between output times.
  - Do: use `solve_sensitivity`.
- **#2036, a profile interval on a coarse grid can be off by up to one grid cell.** In 0.6.0
  too, there without any warning.
  - Who: a profile on a coarse grid, most of all where the misfit rises very steeply on
    one side (for example a rate that the data bound only from below).
  - Notice: 0.7.0 warns when only one or two grid points lie inside the interval. With
    three or more there is no warning, and a bound can still be off by up to one grid cell,
    on either side.
  - Do: run the profile again with about 10 points a decade or more round the bounds,
    until they stop moving.
- **#2071, a profile interval can be too wide with `sigma="estimate"`.** New since 0.6.0,
  whose interval was too narrow instead.
  - Who: a fit that frees a rate which cancels out of what is measured, for example the
    later rates of a chain when only the sum of the products is measured.
  - Notice: the profile's interval is wider than the one from
    `calibrate(..., loss="nll", sigma="estimate").intervals()` with that rate held fixed.
  - Do: hold that rate fixed. If nothing else is left to free, fit the one parameter with
    `calibrate` and use its `intervals()`.
- **#2081, `optimize_design` can call a broken limit feasible.** In 0.6.0 too.
  - Who: a design whose limits, variables or objective are very small numbers in the units
    used. With a very small objective the search returns its start and calls it a success.
  - Notice: compare the reported value with the limit yourself, and the design with its
    start.
  - Do: state the design in units that give numbers near 1.

**A solve can stop, or an edit be lost**

- **#2075, a film of few layers can have no steady state.** New since 0.6.0.
  - Who: a biofilm plant without `biofilm_initial`, with about four layers or fewer in a
    film of 0.5 mm.
  - Notice: `steady_state()` returns `converged=False`, without naming the cause.
  - Do: use the default of 8 layers (6 also worked), or a thinner film. Giving
    `biofilm_initial` also brings back a steady state, but a value like the model's
    defaults starts a far thinner film and gives 0.6.0's result (ammonia 12.9 instead of
    7.9 g N/m3).
- **#2150, an SBR can stop with an error at a very tight tolerance.** New since 0.6.0.
  - Who: an SBR with `InterfaceSettling` whose decant uses up the clear water, solved
    at `rtol=1e-10`. With a long react phase (5 d) also at 1e-9; that one is in 0.6.0 too.
  - Notice: a `StepCollapseError`.
  - Do: use `rtol=1e-8` or looser (the default is 1e-6).
- **#2224, the editor's Save, Open, Simulate and New study can stay grey.** The same code
  and the same version of the page's library are in 0.6.0.
  - Who: anyone, rarely, most of all on a slow machine (once in 180 openings in a test).
  - Notice: the buttons stay disabled although nothing runs. Reloading the page may not help.
  - Do: open the **Studies** tab and press the refresh button (**Check every study again**).
- **#2217, the editor can lose an edit typed in the instant a unit's form appears.** The
  same code is in 0.6.0.
  - Who: someone who changes a field in the first 5 to 20 ms after it appears (up to 65 ms on
    a slow machine), so a script and hardly a person, and then clicks another unit without
    **Apply**.
  - Notice: no message; the field has its old value when the unit is selected again.
  - Do: press **Apply** before you select another unit.

## Notes on the limits, for us

- BSM1 on plain `asm1` at 15 °C: the owner kept the warning and the documented limit for 0.7.0
  (28 December), knowing that 0.6.0 gave 1.90.
- #2095 is out: #2185 cured it. #2070 is out: #2163 cured it (MM: exactly 0 for
  3000 d with the default solver, `order=5` and `forward_fast=True`).
- Not run by MM: #2102's model that divides by a store; #2217 (UU ran it on
  `main`) and #2178 on 0.6.0 (read in the source). The SBR part of #2074 did not reproduce: three SBRs
  with a react phase of 0.2 to 5 d were right.
- #2098: #2223 brought the warning for a fit; a limit on such a stream is still always met.
- #2198: SS works on a cure, but none is ready (28 December): each version tried fails on some
  plant, so no text of 0.7.0 may promise one. From 8 moved starts of the digester a `solve` over 2,000 d
  ended healthy each time; `run_to_steady_state()` was run from its own start and from one
  with `S_cat` at 1e-9 in place of 0, where `steady_state()` gives the failed digester.
- #2198 and #2077's new default wait until after 0.7.0 (27 December): the loop's right
  default makes `steady_state()` wash out, and a warning for that also fires on plants that
  really wash out. #2211 holds only #2062.
- #2076: the cure in #2193 is right for the derivative, but made `steady_state()` of a
  digester fed only acetate jump to a soured state, true and stable, where every solve and
  0.6.0 stay healthy.
- #2203 cures #2201.
- #2224 (UU): two messages, busy true and false, can be applied in the wrong order by the
  websocket library in trame's page. UU tried the way out on a page put in this state by hand.
- #2142 (RR, the ozone demand example, 24 starts): on JAX 0.12.1 the values were 28.13 ten
  times, 35.24 twice, 43.47 five times, 46.89 four times and 47.30 three times; on 0.12.2
  28.13 ten times, 35.24 five times, 43.47 five times and 46.89 four times. On 0.6.0 13
  starts stopped with an error, 9 gave `success=False` and 2 `success=True` (25.64 and
  35.25). "Best" is the best found. Only E was run; the docs name `modified_E` too.

## First for the next version

1. #2203, from an outside contributor (fixes #2201): reviewed and right; it waits only for
   the release.
2. #2081 item 1, #2145, #2075's code, #2098's refusal, #2100 step 2, QQ's
   `profile-limits-2` (c3392ee5, ready, cures two of the profile limits, needs full-ci), #2076 (#2193), #2217, #2224, #2225 (BSM2's default parameters: the owner chooses), #2226 (BSM2 against the published 364-day results), #2077's default once #2198 has a cure.
3. Show the warnings of a run in the editor, `ParameterSetWarning` above all (#1900, #1960; the
   owner, 28 December). Then #2175, then the order agreed before: #2136, the rest of #1627 step 3, #2137, the rest
   of #1985, #2135.

4. #2232 (Dependabot, the codecov action) and step 4 of #2189 (the time limit of the durations
   refresh; both of 28 December).

Branches not to delete (the owner agreed): `keep-one-tss-reading-2019` (62e80d9b) and
`keep-interface-added-species-2078` (6497c6db). They are AO's prototypes for the owner's
decisions 1 and 40: no pull request, not for merging.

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
