"""Why the full-scale plants are not described: the diagnosis's test-only variants
(issue #1824, step 5).

Everything here was chosen after the recorded results of ``asm2d_tud`` and
``plantwide_bio_p`` at WWTP Holten and WWTP Hardenberg were known. It moves no
verdict, no constant and no recorded result, and nothing here runs in CI except
the check that the variants are what they say
(``tests/integration/test_full_scale_diagnosis_variants.py``). The findings are in
``.claude/notes/plantwide-model-design.md`` (*Why neither plant is described*).

- ``asm2d_tud_variant``: ``asm2d_tud`` with the rate forms of van Veldhuizen et al.
  (1999, Table 2) in place of Meijer's (2004), one or several at a time.
- ``level_variant``: ``plantwide_bio_p`` with separate phosphate constants for the
  PAOs' growth and poly-P storage, and separate inhibition constants.
- ``holten_plant.settled_steady`` runs the first at Holten, ``solve_level`` the
  second, and ``nitrogen_budget`` counts the nitrate; a case
  takes 3 to 6 minutes. Give each process one linear-algebra thread.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import aquakin
from tests.plantwide_states import conditions
from tests.validation import holten_plant as holten
from tests.validation import plantwide_full_scale as fs
from tests.validation.plant_steady import with_values

#: The PAOs' inhibition constant for oxygen and nitrate in the 1999 model (g/m3;
#: the caption of its Table 2).
INHIBITION_1999 = 0.01
_F_PHA = "safe_div([XPHA], [XPAO]) ** (2 / 3)"
#: Each 1999 change to ``asm2d_tud``: the text replaced, its replacement and how
#: often it occurs.
CHANGES_1999 = {
    "PHA use": (("Monod_XPHA_over_XPAO * [XPAO]", f"{_F_PHA} * [XPAO]", 2),),
    "glycogen formation": (
        ("safe_div(qGLY * [XPHA], XGLY_floored)", f"safe_div(qGLY * {_F_PHA} * [XPAO], XGLY_floored)", 1),
        (
            "safe_div(qGLY * etaNO_PAO * [XPHA], XGLY_floored)",
            f"safe_div(qGLY * etaNO_PAO * {_F_PHA} * [XPAO], XGLY_floored)",
            1,
        ),
    ),
    "no glycogen maximum": ((" * Monod_XGLY_max * [XPAO]", " * [XPAO]", 2),),
    "no poly-P maximum": ((" * Monod_XPP_max * [XPAO]", " * [XPAO]", 2),),
    "no anoxic acetate uptake": (('rate: "qAc_NO * ', 'rate: "0 * qAc_NO * ', 1),),
    "inhibition constant": (
        ('Monod_KO_PAO: "monod_inh([SO], KO_PAO)"', f'Monod_KO_PAO: "monod_inh([SO], {INHIBITION_1999})"', 1),
        ('Monod_KNO_PAO: "monod_inh([SNO], KNO_PAO)"', f'Monod_KNO_PAO: "monod_inh([SNO], {INHIBITION_1999})"', 1),
    ),
}


def asm2d_tud_variant(changes, folder):
    """``asm2d_tud`` with the named ``CHANGES_1999``, as a model file in ``folder``."""
    text = (Path(aquakin.__file__).parent / "models" / "asm2d_tud.yaml").read_text()
    for name in changes:
        for old, new, count in CHANGES_1999[name]:
            if text.count(old) != count:
                raise ValueError(f"{name}: {old!r} occurs {text.count(old)} times in asm2d_tud, not {count}")
            text = text.replace(old, new)
    path = Path(folder) / "asm2d_tud_1999.yaml"
    path.write_text(text)
    return aquakin.load_model_from_file(path)


def level_variant(organic_p, folder):
    """``plantwide_bio_p`` at ``organic_p`` whose PAOs have their own phosphate
    constants for growth (``KP_PAO_GRO``) and poly-P storage (``KP_PAO_STO``), and
    their own oxygen and nitrate inhibition constants (``KI_O2_PAO``,
    ``KI_NO3_PAO``), all at the level's values."""
    base = fs.model_with_organic_p(organic_p, folder)
    defaults = base.default_parameters()

    def value(name):
        return float(defaults[base.param_index[name]])

    phosphate = value("K_PO4_BIOP")
    path = Path(folder) / "plantwide_bio_p_split.yaml"
    path.write_text(f"""model: {{name: plantwide_bio_p, extends: plantwide_bio_p_organic_p.yaml}}
expressions:
  pha_drive_PAO: f_PHA_PAO ** (2 / 3) * x_C_PAO * monod(f_PHA_PAO, K_fPHA) * monod([SPO4], KP_PAO_GRO)
  pp_drive: 1 / max(f_PP, 0.001) * room_PP / (room_PP + K_store) * x_C_PAO * monod(f_PHA_PAO, K_fPHA_store) * monod([SPO4], KP_PAO_STO)
  anaerobic_PAO: monod_inh([SO2], KI_O2_PAO) * monod_inh([SNO3], KI_NO3_PAO)
  anoxic_PAO: monod_inh([SO2], KI_O2_PAO) * monod([SNO3], KNO3_PAO)
parameters:
  KP_PAO_GRO: {{value: {phosphate!r}, units: g_P/m3}}
  KP_PAO_STO: {{value: {phosphate!r}, units: g_P/m3}}
  KI_O2_PAO: {{value: {value("KO2_PAO")!r}, units: g_O2/m3}}
  KI_NO3_PAO: {{value: {value("KNO3_PAO")!r}, units: g_N/m3}}
""")
    return aquakin.load_model_from_file(path)


def level_without_organic_n_and_p(folder):
    """``plantwide_bio_p`` whose organics (SF, SI, XI, XS) hold no N or P, for
    ``holten_plant.MEASURED_TOTALS``."""
    fs.model_with_organic_p(fs.OWN_ORGANIC_P, folder)
    species = "\n".join(f"  - {{name: {s}, composition: {{N: 0.0, P: 0.0}}}}" for s in ("SF", "SI", "XI", "XS"))
    path = Path(folder) / "plantwide_bio_p_no_organic_n_p.yaml"
    path.write_text(f"model: {{name: plantwide_bio_p, extends: plantwide_bio_p.yaml}}\nspecies:\n{species}\n")
    return aquakin.load_model_from_file(path)


def solve_level(plant_name, model, values, influent=holten.GUIDELINE):
    """A main case on the level or a ``level_variant`` at the constants
    ``values``, from the nitrifying start.

    ``influent`` is Holten's, one of ``holten_plant.INFLUENT_CASES``
    (``MEASURED_TOTALS`` needs ``level_without_organic_n_and_p``); ``GUIDELINE`` is
    the recorded one.

    Returns
    -------
    plant : Plant
    steady : plant_steady.Steady
    """
    case = fs.CASES[plant_name]["main"]
    plant, params = fs.build(plant_name, model, case, values)
    if influent != holten.GUIDELINE:
        feed = fs.holten_feed(model, case)
        feed["SNH4"], feed["SPO4"] = holten.INFLUENT_TKN, holten.INFLUENT_TP
        plant = holten.holten_plant(
            model, None, fs.WASTE[plant_name], case.temperature_c, influent=feed, stripped="model", ph=case.ph
        )
        params = with_values(plant, model, values, case.temperature_c)
    return plant, fs.steady(plant_name, plant, model, params, fs.start_state(plant, model, "nitrifying"))


def nitrogen_budget(plant_name, model, plant, state, values):
    """Nitrate made and removed in each tank (kg N/d): ``{tank: {"nitrified",
    "heterotrophs", "PAOs"}}``, removal negative."""
    case = fs.CASES[plant_name]["main"]
    params = model.default_parameters()
    for name, value in values.items():
        params = params.at[model.param_index[name]].set(value)
    nitrate = np.asarray(model.compute_stoich(params))[:, model.species_index["SNO3"]]
    at = conditions(273.15 + case.temperature_c, case.ph)
    blocks = plant.states_by_unit(state)
    budget = {}
    for tank in plant.activated_sludge_reactors():
        rates = np.asarray(model.rates(blocks[tank], params, at, 0))
        terms = budget[tank] = {"nitrified": 0.0, "heterotrophs": 0.0, "PAOs": 0.0}
        for name, change in zip(model.reaction_names, rates * nitrate * plant.units[tank].volume / 1000.0, strict=True):
            group = "nitrified" if change > 0 else "PAOs" if "PAO" in name else "heterotrophs"
            terms[group] += float(change)
    return budget
