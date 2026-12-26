# Published parameter sets

Each shipped model has one set of default parameter values. Several of the
models have other published sets, fitted or chosen by their authors for a
particular plant, wastewater or culture. This page lists them and shows how to
load a model with one.

A published set is a **starting point for calibration**. It records what its
authors used. It does not mean that the model has been validated for that
wastewater, or for yours. Choose the one whose wastewater, sludge age and
temperature are nearest your own, then
[calibrate](calibration.md) to your data.

## Load a model with a set

`parameter_sets` lists a model's sets, and `load_model` takes one by name:

```python
import aquakin

for s in aquakin.parameter_sets("asm3"):
    print(s.name, s.temperature, s.wastewater)

model = aquakin.load_model("asm3", parameter_set="koch_2000")
print(model.parameter_set)   # source, wastewater, notes and every value
```

% invisible-code-block: python
%     assert "koch_2000" in [s.name for s in aquakin.parameter_sets("asm3")]
%     assert model.parameter_set.name == "koch_2000"
%     assert "Koch et al. (2000)" in str(model.parameter_set)

The model is otherwise the same, and everything that takes a model takes this
one. `model.summary()` marks each parameter with the set its value is from, or
as the model's default:

```python
print(model.summary())
# muA = 1.3 [koch_2000, at 20 degC, theta from koch_2000] ...
# fSI = 0 [model default] ...
```

% invisible-code-block: python
%     assert "    muA = 1.3 [koch_2000, at 20 degC, theta from koch_2000]" in model.summary()
%     assert "    fSI = 0 [model default]" in model.summary()

A model file of your own that `extends:` a shipped model can be loaded with
that model's sets too
(`load_model_from_file(path, parameter_set="koch_2000")`). To use a set in a
plant or a study, name it beside the model:

- in a flowsheet file, `parameter_set: koch_2000` in the model's entry under
  `models:` ([Plants as files](plant_files.md));
- in a reactor study, `parameter_set: koch_2000` in the `reactor:` block
  ([Reactor studies](reactor_studies.md));
- in the editor, **Parameter set** in the **Model** tab.

## The sets

*Complete* sets give every parameter of the model. The others give some, and
the rest stay at the model's defaults. **Tested** says whether aquakin's own
tests run the model with the set; what they show is on the model's
[validation page](model_validation.md).

| Model | Set | Values at | Wastewater or culture | Tested |
|---|---|---|---|---|
| `asm1` | `bsm` | 15 °C | The IWA benchmark plants BSM1 and BSM2 (simulated municipal wastewater) (*complete*) | yes |
| `asm1` | `petersen_2002_zele` | 10 °C | WWTP Zele, Belgium (November 1998): municipal with industrial wastewater | yes |
| `asm2d` | `gernaey_2004` | 15 °C | The BSM1-P benchmark plant (simulated municipal wastewater) | yes |
| `asm2d_tud` | `meijer_2001_hardenberg` | not stated | WWTP Hardenberg, the Netherlands (June 1998): municipal, bio-P | yes |
| `asm2d_tud` | `meijer_2004_lab_a2` | 20 °C | Laboratory SBR, anaerobic/anoxic, acetate-fed PAO enrichment (Kuba et al. 1996) | yes |
| `asm2d_tud` | `meijer_2004_lab_ao` | 20 °C | Laboratory SBR, anaerobic/aerobic, acetate-fed PAO enrichment (Smolders et al. 1995) | yes |
| `asm2d_tud` | `van_veldhuizen_1999` | 20 °C | The authors' default set, before calibration to WWTP Holten | yes |
| `asm2d_tud` | `van_veldhuizen_1999_holten` | 12 °C | WWTP Holten, the Netherlands (November 1995): municipal, bio-P with phosphate stripping | yes |
| `asm3` | `koch_2000` | 20 °C | Swiss municipal wastewater (batch tests, pilot and full-scale plants) | yes |
| `asm3` | `wichern_2001_koblenz` | not stated | WWTP Koblenz, Germany (1994): municipal with paper-mill wastewater, nitrogen removal only | no |
| `asm3_2step` | `kaelin_2009_batch` | not stated | Eawag pilot-plant sludge, denitrification batch tests | yes |
| `asm3_biop` | `makinia_2005` | 20 °C | Hanover-Gümmerwald pilot plant, Germany (municipal, nitrogen and bio-P removal) | yes |
| `asm3_biop` | `wichern_2001_duderstadt` | not stated | WWTP Duderstadt, Germany (October 1994): sludge age about 29 d, no primary settling, bio-P | no |
| `asm3_biop` | `wichern_2001_hildesheim_1995` | not stated | WWTP Hildesheim, Germany (May 1995): high load, sludge age about 11 d, bio-P | no |
| `asm3_biop` | `wichern_2001_hildesheim_1997` | not stated | WWTP Hildesheim, Germany (1997): low load, sludge age about 38 d, bio-P | no |
| `wats_sewer` | `nielsen_2004_high` | 20 °C | Sewers at Frejlev and Aalborg East, Denmark: the high end of the chemical sulfide oxidation rates | yes |
| `wats_sewer` | `nielsen_2004_low` | 20 °C | Sewers at Frejlev and Aalborg East, Denmark: the low end of the chemical sulfide oxidation rates | yes |

## Temperature

A rate constant holds at the temperature it was published for. The set carries
that temperature, and the model corrects from there: `petersen_2002_zele` gives
its rates at 10 °C, so they are used as printed at 10 °C and corrected above
and below it.

```python
zele = aquakin.load_model("asm1", parameter_set="petersen_2002_zele")
print(zele.parameter_set.values["muH"].temperature)   # 10.0
```

% invisible-code-block: python
%     assert zele.parameter_set.values["muH"].temperature == 10.0

- **A value you set yourself on top of a set is read at the set's
  temperature**, not at the one the model's defaults hold at. Give it as it
  would be there.
- Where a paper prints its own temperature factor, the set uses it. Where it
  prints none, the model's factor is kept. The summary says which.
- *Not stated* means the paper gives no temperature. The values are then read
  at the temperature the model's defaults hold at (20 °C for these models).

## When a set does not fit exactly

Loading a set gives a `ParameterSetWarning` when some of its constants were
fitted with a rate law other than the model's (the 1999 and 2001 sets of
`asm2d_tud`), or when your variant of the model changes a rate that uses them.
The warning names the constants. Check those first when you calibrate.

`van_veldhuizen_1999_holten` has a known limit: with it, `asm2d_tud` does not
nitrify at the Holten plant, where the plant and the paper's own simulation did
([validation](vv_asm2d_tud.md)).
