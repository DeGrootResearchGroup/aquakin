# Composition declared in the model file (#727 step 9) — design

**Update (2026-12-21, #1612, #1614):** ADM1 now declares its composition too, in
grams per gram (or mole) of each species' own measure, so `_CODE_TABLES`,
`_CONTENT_FACTOR` and the base-units lookup are gone (owner's decision), and
`dissolved_gas: true` replaced `measures._GAS_COD`. `NITRATE_SPECIES_NAMES`
went in #1612: the nitrate is the one species declared `nitrogen_form: oxidized`.

**Status: built (2026-12-07): the format (pull request 1 below) and the ASM
migration (pull request 2).** The ASM tables are pinned to the numbers the code
tables gave by `tests/fixtures/asm_composition_tables.json`. `asm2d_chemp`'s
iron species were given a composition in the migration (it had none, so its
table was empty). `utils/balance.py`'s `NITRATE_SPECIES_NAMES` was kept: it
drives `check_nitrogen`'s auto-detection, and deriving it from the flags would
change which species that picks. The owner chose option A on #727:
a species' `composition:` values may be expressions of parameters and numbers,
with a per-species flag that leaves its COD out of the lab-COD convention, so
the ASM family's COD / N / P content moves from `utils/composition.py` into the
model files. The owner's answers to the design's questions are under
*Decisions* at the end.

## What there is today

Two composition paths, which behave differently:

| | declared `species[].composition` | the code table (`composition_table`) |
|---|---|---|
| models | `wats_sewer*`, the plantwide examples, user models | the ASM family (10 shipped models) and `adm1`, by name in `_BUILDERS` |
| values | literal floats (schema rule) | functions of the parameter vector (`i_XB`, `iN_BM`, `iP_*`, `iCOD_NO3`, `fMeP_PO4_MW`, ...) |
| follows `params` | no: `model_composition` returns the stored floats | yes: `_p(net, name, default, params)` |
| lab-COD convention | no | yes: `electron_acceptor_cod=False` zeroes the COD of nitrate, nitrite, NO, N2O, N2 |
| read by | `check_conservation`, `auto`, `plant/balance.py` (passed in) | `check_conservation` (fallback), measured channels (`canonical_content`), `plant/balance.py`, `composition_base` |
| species roles | none needed | by name (`_NITRATE`, `_NPOOL`, `SF`, `XI`, ...) and from `populations:` |

The split already costs something: measured channels read only the code
table, so `measure_map(load_model("wats_sewer"), ("COD",))` raises "No shipped
composition table" although that model declares a composition on every
species (checked on `main`, 2026-12-07).

Measured channels need the dependence on parameters twice over: a calibrated
`i_XB` changes TN, and `measure_map` takes each channel's slope with respect to
every parameter (`MeasureMap.dW`) by a central difference over the table, so a
fit of a composition fraction sees its effect on TN.

The ASM files to migrate: `asm1`, `asm2d`, `asm2d_tud`, `asm3`, `asm3_biop`,
`asm3_2step` declare all their species (13 to 19 each). `asm1_ammonia_limitation`
inherits everything from `asm1`; `asm3_2step_n2o`, `_anammox`, `_comammox`
declare only the species they add. No shipped model uses `auto`.

## Proposal

### 1. The value language

A `composition:` value is a number or a string in the **stoichiometry
coefficient language**: numbers, parameter names and arithmetic, nothing else
(no species, conditions, named expressions or functions). It is parsed with
`parse_rate_expression` and checked by the validator stoichiometry already uses
(`validate_stoich_ast`, generalized to name what it is checking), so the two
cannot drift. Parameter names resolve as model-level names (a composition is
not inside a reaction).

```yaml
species:
  - {name: XB_H, units: g_COD/m3, composition: {COD: 1.0, N: i_XB}}
  - {name: XI,   units: g_COD/m3, composition: {COD: 1.0, N: i_XP}}
  - {name: XMeP, units: g_TSS/m3, composition: {P: "1 / fMeP_PO4_MW"}}
  - {name: SNO,  units: g_N/m3,   composition: {COD: iCOD_NO3, N: 1.0}, excluded_from_lab_cod: true}
  - {name: SN2,  units: g_N/m3,   composition: {COD: "iCOD_NO3 + 40/14", N: 1.0}, excluded_from_lab_cod: true}
```

### 2. Leaving a species' COD out of lab COD

`excluded_from_lab_cod: true` on a species says its `COD` entry is taken as 0
under the lab-COD convention (what a COD test measures) and kept under the
default convention. It marks the oxidized nitrogen (nitrate, nitrite, NO, N2O,
N2), whose COD is electron-equivalent: it is what makes the stoichiometry
conserve COD, but a COD test does not oxidize these species, so a reported COD
leaves it out. The flag is named for what it does rather than for the
chemistry, so a reader of a model file sees its effect. It changes nothing else. Oxygen is not marked: its
`COD: -1` holds under both conventions, as in the code table today.

### 3. One evaluation for every consumer

`CompiledModel` compiles each declared value once (as stoichiometry is), and
one function gives the table at a parameter vector and a convention:
`model.composition(params=..., electron_acceptor_cod=...)`, the method that
exists today. Every consumer reads it: `check_conservation`, measured channels
(`canonical_content`), `plant/balance.py`. The declared table then follows the
parameters and the convention for every model, `wats_sewer` included (its
literals give the same numbers as now), and a model that declares its
composition gets COD / TN / TP channels, which `wats_sewer` cannot today.

### 4. What goes

Once the ASM files declare their composition: `_asm_composition`, the name sets
(`_ACETATE`, `_NPOOL`, `_PPOOL`, `_OXYGEN`, `_NITRATE`, `_ASM_NO_CONTENT`), the
ASM entries of `_BUILDERS`, `_warn_unmapped` for the ASM family, and
`utils/balance.py`'s `NITRATE_SPECIES_NAMES` (nitrate is then the species
flagged `excluded_from_lab_cod` that carries N, or is read from `populations:`'
`may_produce`; to be settled when that code is read). A file model that
`extends:` a shipped ASM model inherits the declarations through the merge and
evaluates them with its own parameters, so `composition_base` is needed only
for ADM1's units.

### 5. `auto`

`auto` solves the content balances numerically at load. It keeps working with
literal contents; a reaction whose `auto` balance would read an
expression-valued content is refused at load with a message that says so.
(No shipped model uses `auto`; supporting it is a later change if a model needs
it.)

## Verification (the migration PR)

- **The tables do not move.** Before deleting the code, record its tables in a
  test fixture: for each of the 10 ASM models, at the defaults and at three
  random parameter vectors (every parameter scaled by a factor in [0.8, 1.2],
  seeded), under both conventions. The migrated models must reproduce every
  entry, exactly where the expression is written in the code's order of
  operations and to 1 ulp otherwise (to be stated per entry if any).
- **The measured channels do not move**: `measure_map`'s `W` and `dW` for COD,
  TN, TKN, NOx and TP on every ASM model, before and after.
- **No number moves**: `test_golden_numbers.py` unchanged, `check_conservation`
  returns the same findings for every shipped model, and the BSM2 project's
  `asm1_bsm2.yaml` (a file variant of `asm1`) gives the same table.
- `full-ci`.

## Pull requests

As built in the first: `core/param_expressions.py` compiles a content (and a
stoichiometric coefficient) to `f(params)`; `core/declared_composition.py`
holds the table as written (`CompiledModel.species_composition`) and its
compiled form (`declared_composition`), evaluated by `model.composition`;
`canonical_content` reads that, so the mass balance's own fallback to the
declared table went. `wats_sewer` and its three test fixtures gained
`S_CO2: composition: {}`, which changes their fingerprints but no number.

1. The format: expression values, the marker, the one evaluation, the `auto`
   refusal, `docs/model_format.md`, the schema rule rewritten. No shipped model
   changes; `wats_sewer` gives the same numbers.
2. The migration: the fixture recorded from the code, the ASM files declare
   their composition, the code tables and name sets deleted.

## Decisions (owner, 2026-12-07)

1. **The flag** is a boolean on the species, named `excluded_from_lab_cod`
   (section 2). A first proposal called it `electron_acceptor`, which names the
   chemistry but not the effect; a per-species override of the lab-COD table
   was more general than any species needs.
2. **ADM1 stays in code for now.** It has its own content units (kg COD,
   kmol N: `_CONTENT_FACTOR`), which need a declared form first; it is a later
   step, so the migration changes one family.
3. **Every species declares, or none does.** A model that declares
   `composition:` on any species must declare it on every species (`{}` for
   one that carries none), checked at load, so a forgotten species cannot pass
   as inert (the code table warns about such a species today).
4. **`auto` refuses expression contents** for now (section 5); supporting
   them is a later change if a model needs it.
