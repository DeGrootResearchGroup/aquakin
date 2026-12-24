---
paths:
  - "aquakin/schema/**"
  - "aquakin/models/**/*.yaml"
  - "tests/fixtures/*.yaml"
  - "examples/*.yaml"
  - "examples/**/models/*.yaml"
---

# Rules — YAML model schema (`aquakin/schema/`, model `*.yaml`)

What an author of a model YAML, or an editor of the schema code, must not get
wrong. The format itself (every key, its default, the expression grammar, the
`extends:` merge semantics, `composition:` / `auto`, `speciation:` /
`precipitation:`, `check_units`) is documented for users in
`docs/model_format.md`; read it there rather than restating it here. What each
shipped model is: `docs/model_catalog.md`.

## Loading

- Parse a model YAML with `parse_model_yaml` (`schema/loader.py`) and any other
  YAML aquakin reads with `load_yaml` (`utils/yaml_text.py`), never
  `yaml.safe_load()` and never a full loader: `Yaml12Loader` refuses a repeated
  mapping key, which `yaml.safe_load` keeps silently as the last value.
  Both read YAML 1.2 scalars (`Yaml12Loader`): only `true` / `false` are
  booleans, so `NO`, `ON`, `Y`, `N` are names and need no quotes, and `1e-5`
  is a float. Write with `dump_yaml`, which quotes what YAML 1.1 would misread.
- `default_concentration` is a reference value, not an initial condition; do
  not tune it to make a particular experiment work (users pass `C0`).
- **Type a numeric schema field `Real`, never `float`**, which takes `.nan`,
  `.inf` and `true`.

## Units

- **Every shipped model must pass `check_units()` and declare a determinable
  `time_unit`** (`test_units_check.py::test_shipped_models_are_unit_clean`),
  because the plant unit audit relies on both. What it skipped is
  `units_coverage`; each model's fully checked count is a ratchet
  (`RECORDED_FLOOR_COVERAGE`, `tests/unit/test_rate_units_audit.py`): raise it.
- **Do not reach for `units_acknowledged:` first.** Check the parameter units
  against the model's source: a finding is usually a mislabelled unit, not a
  property of the rate (the ASM2d-TUD findings were: `qPP` / `mAN` are
  g_P/(g_COD·d), the `iCharge_*` factors kmol/g). Acknowledge only a knowingly
  unconventional published form, with a written reason; the acknowledged set
  is pinned in `test_units_check.py::test_acknowledged_reactions_are_pinned`,
  so adding one means updating that pin as a reviewed change.
- **Label a rate constant from the stoichiometry**, not a source table's
  per-biomass unit: the rate must match a species with a fixed `+1` / `-1`
  coefficient, which catches a specific rate (g X/(g biomass·d)) labelled `1/d`.
- **In a SUMO-derived model put `units_acknowledged:` before
  `stoichiometry:`**: `scripts/verify_sumo_asm.py` reads every indented line
  after `stoichiometry:` as a species key.
- **State a per-hour constant of a daily model per day**; a 24 folded into a
  numeric coefficient leaves the declared unit wrong.

## `molar_mass` in `speciation:` / `precipitation:`

- `molar_mass` (and a mineral's `solid_molar_mass`) converts a state to mol/L
  (`mol/L = state / molar_mass`), so the declared unit fixes it (the unit's
  factor for an amount; for a mass, a molecular weight times it, the element's
  for `g_N/m3`). **When you change a species' `units`, update every
  `molar_mass` that refers to it**, or pH, SI and stoichiometry shift silently.
- The load-time audit (`_audit_speciation_molar_mass` in
  `schema/precipitation.py`) only warns (`SpeciationUnitsWarning`), skips blank,
  unparseable and non-mass / non-molar units, and must keep **zero false
  positives on every shipped model**
  (`test_speciation_units_audit.py::test_shipped_models_do_not_warn`). Do not
  make it an error or widen it without re-checking every shipped model.

## Parameters and priors

- **Give every parameter value a literature source**: its own `reference:`, or
  the file's `parameters_reference:` when one source supplies most values, so a
  number can be checked against where it came from when the model is reviewed.
  `tests/unit/test_parameter_sources.py` holds each shipped and example model to
  its recorded count of unsourced parameters; lower an entry when you add
  sources, never raise one.
- **`bounds` are the hard feasibility fence; a `prior` is the plausible-
  uncertainty belief.** Keep both: priors are far tighter than the ±decade
  bounds, and a global-sensitivity screen or Bayesian calibration must sample
  the prior, not the bounds.
- The shipped `asm1` and `adm1` priors are physical-space Gaussians **centred
  on the parameter's nominal**, with `std` = nominal × a literature
  coefficient of variation, on every bounded, non-fraction calibration
  parameter (`asm1_ammonia_limitation` inherits them through `extends:`):
  - `asm1`: the per-parameter reported CV of the activated-sludge parameter
    database (Hauduc 2011 PhD thesis, Table 3-1).
  - `adm1`: the Brun et al. 2002 uncertainty classes around the BSM2
    municipal-sludge nominal (kinetics / half-saturations / inhibition / decay
    class 3, 50%; yields class 1, 5%).
  - **Do not replace the `adm1` CVs with the ranges of the Mo et al. 2023 ADM1
    review (Table 3)**: they aggregate across digester types and substrates, so
    they measure substrate variation, not the parameter uncertainty of a
    mesophilic municipal-sludge digester. Replace the Brun CVs only with a
    municipal-sludge-specific range source.

## Published parameter sets (`models/parameter_sets/<model>/<set>.yaml`)

- **Only values a paper prints, never ones fitted or averaged here.** A
  reading, a second printed value or a value the paper only implies is a `note`
  on that constant; a plant's own inputs (an inferred influent content) are not
  part of a set.
- **A set is one file beside the models, never a block in a model file**: a
  model's fingerprint is its whole content, so a set inside it would mark every
  saved study of the model out of date.
- **Give a model a set only through `apply_parameter_set`**
  (`schema/parameter_sets.py`), which edits the mapping before validation. A
  value list is not enough: the temperature a value holds at and its factor
  are part of the model, not of the parameter vector.
- List a constant fitted with another rate law under `other_rate_law`, with how
  the law differs; loading the set warns by name.
- A listing of a loaded set's constants says what temperature each holds at: a
  user's own value on top is read at that temperature.

## Temperature corrections

- **Temperature-correct rate constants only.** The correction is confined to
  `CompiledModel.rates` (via `_apply_temperature`); `compute_stoich` uses the
  raw parameters, so a yield or composition coefficient is never scaled. Do
  not apply it anywhere else.
- A `temperature:` parameter's `value` is the value at `ref_T`, on its
  condition's scale, and every shipped condition declares `units:`
  (`test_units_check.py::test_shipped_models_declare_every_condition_s_units`).
  **Decide a scale only through `schema/temperature_units.py`** (the declared
  unit, else the default): declared scales that disagree raise, inferred warn.
- **A `theta` given as a parameter name is resolved at compile time**
  (`_resolve_theta_params`): the `ln_theta` slot holds only the default's log,
  the live value comes through `temperature_theta_params`. A consumer that reads
  or rewrites `temperature_corrections` (`bsm2_asm1_model`,
  `_warn_if_influent_T_inconsistent`) must honour it, or it uses the default.

## Stoichiometry, `composition:` and `auto`

- **Stoichiometry must stay state-independent**: a string coefficient may use
  only numbers, parameters and arithmetic (no species, conditions, named
  expressions or functions), because it is evaluated once per `solve()`, not
  per RHS call.
- **A `composition:` content is a number or an expression of parameters and
  numbers**, compiled by `core/param_expressions.py` (the function
  stoichiometry uses, so the two languages cannot drift) and evaluated only
  through `CompiledModel.composition(params=, electron_acceptor_cod=)`. Every
  consumer (conservation, measured channels, the mass balance) reads that one
  evaluation; do not read `species_composition` (the table as written) for
  numbers. A content written with parameters is read in the unit they declare (`content_unit_factor`; one read as
  written warns on load, `content_unit_issue`), and every reader (the audits' `_composition_matrix`, `auto`'s
  `_unit_scales`) reads contents per unit of declared concentration (`concentration_scale`), never raw. A model declares `composition:` on every species or on none, and
  `excluded_from_lab_cod` marks a species whose COD the lab-COD convention
  leaves out. A yield-dependent derived coefficient still belongs in the
  stoichiometry.
- **The conservation checks are advisory**: `check_conservation()` /
  `check_nitrogen()` never run at load and return the violations. Both credit
  the N2 a model without an N2 state releases through `dinitrogen_credit`
  (`utils/balance.py`) only, which reads the declared `nitrogen_form`, never a
  name (a `gas` form: no credit; several `oxidized` and no gas: `nitrate=`).
  Without `composition:` a model falls back to `aquakin.composition_table`
  (the table of the shipped model it has the species of); `auto` does **not**:
  it requires declared contents, none an expression.
- **Acknowledge a conservation finding (`conservation_acknowledged:`) only for
  a named convention** (an open boundary, concentrations on different volumes):
  an unexplained one is a stoichiometry error. The shipped set is pinned in
  `tests/unit/test_conservation_acknowledged.py::test_shipped_acknowledgements_are_pinned`;
  classify only through `_classify` (`utils/balance.py`), which every audit shares.
- **`auto` is resolved before the stoichiometry is read**
  (`core/stoich_resolve.py`). With all-numeric neighbours it is a numeric
  least-squares solve (an over-determined but consistent system is accepted);
  with an expression neighbour it emits a derived expression, which needs a
  square system (`#auto == #conserved_for`). Keep the expression path
  symbolic: baking a resolved value would break conservation and the gradient
  once a yield is calibrated.
- **Keep a published rounded literal (2.86, 4.57) where a benchmark or source
  matrix is verified against it** (BSM1/BSM2 run on ASM1, the SUMO-derived
  ASM models), because the exact value moves their numbers off the reference.
  Elsewhere write the exact value (`wats_sewer` uses 40/14), so conservation
  closes exactly. `auto` is opt-in; do not convert a shipped model to `auto`.
- **Every shipped model with a composition declares it on every species**,
  as expressions of its own fractions, in grams per gram (or mole) of the
  species' own measure (ADM1: `14 * N_bac` g N/g COD; `S_IN` `14` g N/mol), so
  no name picks a unit factor. Mark a dissolved gas `dissolved_gas: true` and
  a lumped TSS state `lumped_tss: true`, never by name. A model that `extends:` one and adds species declares
  theirs. `tests/integration/test_declared_asm_composition.py` pins the ASM
  tables; change it only for a composition change the owner agreed to. A new
  sewer model declares it too (`tests/integration/test_mass_balance.py`).

## `gases:`

- **A model that declares `gases:` carries no gas phase.** The block only says
  which species are dissolved gases; the unit that owns a gas phase (aeration,
  a digester headspace) does the transfer, so one model runs in every unit. Do
  not add headspace states or transfer reactions to such a model. (`adm1` keeps
  its BSM2 headspace in the model and declares no `gases:`.)
- **Gas properties come from `GAS_LIBRARY` in `core/gases.py`**, each value
  with its source in that module's docstring. A model overrides one with a
  reason in a comment; a new gas goes in the library with its source, not in a
  model file.
- `molar_mass` follows the `speciation:` convention (`mol/L = state /
  molar_mass`).

## `populations:`

- **A model with biomass declares every population** (biomass, stores,
  substrates, `may_produce`), because checks and tools read roles from the
  block rather than guessing from species names;
  `tests/integration/test_population_invariants.py` finds a biomass from the
  rates and fails on one the block does not declare. The rates must never read
  the block: it is metadata.
- `may_produce` lists only the oxidized nitrogen a nitrifier makes; a
  heterotroph or a PAO lists none, so the test fails if it oxidizes nitrogen.
- **Read biomass and stores from `model.populations`, never from a list of
  species names.**

## `phase:`

- **Every shipped and example species declares its `phase:`**
  (`tests/unit/test_species_phase.py`). Code that needs to know whether a
  species is particulate, dissolved or a gas state reads
  `model.species_phases` (or `core.phases.particulate_species`), never the
  name: the `X...` / `S_gas_...` rule for an undeclared species lives only in
  `core.phases.phase_from_name`, applied once at compile.

## `extends:`

- **Write a variant as `extends:` rather than a copy** when it differs from a
  shipped model by overrides alone, so a fix to the base reaches it. A variant
  whose stoichiometry is computed from the base stays a full copy
  (a generator emits a pure-override variant as an `extends` file and the
  rest as copies).
- The merge happens **before Pydantic validation**
  (`schema/inheritance.py`, wired in `schema/loader.py`), so the merged whole
  is schema-checked; do not validate the derived fragment on its own.
- New parameters append after the base's, so the flat parameter vector order
  differs from a hand-written copy: refer to parameters by name, never by
  index. A YAML without `extends` must load exactly as before.

## Non-negative states

- `positivity_limiter:` (throttles each *process* by its most-depleted reactant) and
  `clip_negative_states:` (clamps the rate *inputs*, and a state-derived pH, to
  `>= 0`) are distinct and both act inside `CompiledModel.dCdt` on the
  reaction term only. **Never apply either to transport**: transport on the raw
  state keeps washout self-correcting and the inter-unit mass balance exact.
  This is why a unit's reaction term must be `model.dCdt(...)`, not
  `stoich.T @ rates`.
- Both are identity at feasible states; do not change either in a way that
  alters a solution where every concentration is non-negative. The clip is
  what stops the Monod-at-negative-`C` blow-up, which the limiter does not
  (`asm1` needs it once a settler recycles concentrated solids into a small
  reactor).
- **The limiter scales whole processes, never a species' net term**: a
  per-species scale throttles one side of a reaction and not the other, so it
  creates mass. A process depends on every reactant through the limiter, so
  the structural Jacobian pattern (`structural_sparsity_pattern`) must include
  them.
- **`threshold` is one number in each species' own unit.** Give a species whose
  unit makes it a normal level its own under `thresholds` (`SALK` in kmol/m3).
  List under `exclude` one whose normal range is far below any useful threshold (a
  dissolved metal at its solubility, a seed solid) and any lumped tracker such
  as `XTSS`; exclude nothing that a process without its own switch consumes, since
  only the limiter stops it at zero. `extends:` inherits the limiter.
- **Every shipped model sets `clip_negative_states: true`**, and a new one must
  too: `tests/unit/test_shipped_rate_singularities.py` requires every shipped
  model's rates at a `-1e-9` state to equal those at `0`, because a Monod or
  ratio term evaluated at a negative input runs the reaction backwards. The
  clamp is all-or-nothing per model, which is safe only because no shipped
  state is signed (charge and alkalinity balances are computed from
  non-negative ion pools); a model with a genuinely signed state needs a
  per-species exemption first, which is a model-format decision for the owner.
  Set it in a generator's base YAML (generators copy top-level keys), not
  only in the generated file.
