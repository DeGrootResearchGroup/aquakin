"""Each group of the plant-wide levels has its own oxygen, nitrate and phosphate
constants, equal to the heterotrophs' by default.

ASM2d (Henze et al. 2000, STR 9, Table 4.3) lists oxygen and nitrate constants
separately for hydrolysis, heterotrophs and PAOs, with equal values. Checked:

- a group's constant changes the rates of that group's processes and no others;
- with the defaults every rate is bit-identical to the model in which every
  group takes the heterotrophs' constant.
"""

from __future__ import annotations

import re
from pathlib import Path

import jax
import numpy as np
import pytest

import aquakin
from aquakin.utils.yaml_text import dump_yaml, load_yaml
from tests.plantwide_states import conditions, state_vector

MODELS = Path(__file__).parents[2] / "examples" / "plantwide" / "models"
LEVELS = ("core", "bio_p", "nitrite")

HYDROLYSIS = r"(anaerobic_)?hydrolysis"
PAO = r"PAO_.*|decay_of_PAO|lysis_of_(XPP|XPHA_PAO_.*|XGLY_PAO)"
GAO = r"GAO[CA]_.*|decay_of_GAO[CA]|lysis_of_(XPHA|XGLY)_GAO[CA].*"
# The heterotrophs' own processes, and the nitrifiers' decay, whose switches are
# the heterotrophs' too (Rieger et al. 2001, Table 7, rows 11 and 12).
HETEROTROPHS = r"(aerobic|anoxic)_growth_on_.*|decay_of_(heterotrophs|nitrifiers|XAOB|XNOB|XAMX)|fermentation"
HETEROTROPHS_NO_OXYGEN = r"anoxic_growth_on_.*|decay_of_(heterotrophs|nitrifiers|XAOB|XNOB|XAMX)|fermentation"

#: (level, constant): the processes it may change, all of which it must change
#: at one of the states below.
OWN = {
    ("core", "KO2_HYD"): HYDROLYSIS,
    ("core", "KNO3_HYD"): HYDROLYSIS,
    ("core", "KO2_H"): HETEROTROPHS,
    ("core", "KNO3_H"): HETEROTROPHS_NO_OXYGEN,
    ("bio_p", "KO2_HYD"): HYDROLYSIS,
    ("bio_p", "KO2_H"): HETEROTROPHS,
    ("bio_p", "KO2_PAO"): PAO,
    ("bio_p", "KNO3_PAO"): r"PAO_(uptake|anaerobic|anoxic|propionate).*|decay_of_PAO|lysis_of_(XPP|XPHA_PAO_.*|XGLY_PAO)",
    ("bio_p", "KO2_GAO"): GAO,
    ("bio_p", "KNO3_GAO"): r"GAO[CA]_(uptake|anaerobic).*|decay_of_GAO[CA]|lysis_of_(XPHA|XGLY)_GAO[CA].*",
    ("bio_p", "KP_PRO"): "propionate_oxidation",
    ("bio_p", "KP_AC"): "acetoclastic_methanogenesis",
    ("bio_p", "KP_H2M"): "hydrogenotrophic_methanogenesis",
    ("bio_p", "KP_H"): r"(aerobic|anoxic)_growth_on_.*|fermentation",
    ("nitrite", "KO2_H"): HETEROTROPHS,
    ("nitrite", "KO2_PAO"): PAO,
    ("nitrite", "KNO3_PAO"): r"PAO_(uptake|anaerobic|propionate).*|PAO_anoxic_.*_NO3_NO2|PAO_anoxic_maintenance_.*"
    r"|decay_of_PAO|lysis_of_(XPP|XPHA_PAO_.*|XGLY_PAO)",
    ("nitrite", "KNO2_PAO"): r"PAO_anoxic_(growth|glycogen|polyP).*_NO2_N2",
    ("nitrite", "KNO2_H"): r"anoxic_growth_on_.*_NO2_N2",
}

# Every group present with its stores part full; oxygen, nitrate, nitrite and
# phosphate at the constants' own scale, pH above 7 so every PAO process runs.
STATE = dict(
    SO2=0.2, SNO3=0.5, SNO2=0.1, SPO4=0.05, SNH4=15.0, SF=20.0, SA=10.0, SPRO=5.0, SH2=0.01, SIC=60.0,
    XS=200.0, XH=1500.0, XAUT=100.0, XAOB=100.0, XNOB=50.0, XAMX=20.0, XPRO=10.0, XAC=10.0, XH2M=10.0,
    XPAO=600.0, XPP=60.0, XGLY_PAO=60.0, XPHA_PAO_AC=60.0, XPHA_PAO_PR=20.0,
    XGAOC=300.0, XGLY_GAOC=30.0, XPHA_GAOC_AC=30.0, XPHA_GAOC_PR=10.0,
    XGAOA=300.0, XGLY_GAOA=30.0, XPHA_GAOA_AC=30.0, XPHA_GAOA_PR=10.0,
)  # fmt: skip


@pytest.fixture(scope="module")
def levels():
    """Each level's model with its jitted rates."""

    def evaluator(model):
        return jax.jit(lambda c, p, cond: model.rates(c, p, cond, 0))

    models = {n: aquakin.load_model_from_file(MODELS / f"plantwide_{n}.yaml") for n in LEVELS}
    return {n: (m, evaluator(m)) for n, m in models.items()}


@pytest.mark.parametrize(("level", "name"), list(OWN), ids=str)
def test_a_group_constant_acts_on_its_own_group_alone(levels, level, name):
    """The processes whose rate moves when the constant rises by half are
    exactly the group's. The PAOs' and GAOs' storage may move only through its
    own switch or cap, which the patterns include."""
    model, rates = levels[level]
    c = state_vector(model, STATE)
    p = model.default_parameters()
    i = model.param_index[name]
    before = np.asarray(rates(c, p, conditions(pH=7.8)))
    after = np.asarray(rates(c, p.at[i].multiply(1.5), conditions(pH=7.8)))
    moved = {n for n, a, b in zip(model.reaction_names, before, after, strict=True) if a != b}
    own = {n for n in model.reaction_names if re.fullmatch(OWN[level, name], n)}
    assert moved == own


def _shared_models(folder):
    """The three levels written to ``folder`` with every group's oxygen, nitrate,
    nitrite and phosphate constants replaced, in the rates and named
    expressions, by the heterotrophs'."""
    group = re.compile(r"\b(KO2|KNO3|KNO2)_(HYD|PAO|GAO)\b|\b(KP)_(PRO|AC|H2M)\b")

    def shared(text):
        return group.sub(lambda m: f"{m[1] or m[3]}_H", text)

    for n in LEVELS:
        doc = load_yaml((MODELS / f"plantwide_{n}.yaml").read_text())
        doc["expressions"] = {k: shared(v) for k, v in doc["expressions"].items()}
        for r in doc["reactions"]:
            if "rate" in r:
                r["rate"] = shared(r["rate"])
        (folder / f"plantwide_{n}.yaml").write_text(dump_yaml(doc))


def test_default_group_constants_reproduce_the_shared_ones_exactly(levels, tmp_path):
    """Every rate bit-identical over random states with a fifth of the species
    at zero, 5 to 35 C and pH 5.5 to 8.5."""
    _shared_models(tmp_path)
    rng = np.random.default_rng(3)
    for n, (model, rates) in levels.items():
        shared = aquakin.load_model_from_file(tmp_path / f"plantwide_{n}.yaml")
        shared_rates = jax.jit(lambda c, p, cond, m=shared: m.rates(c, p, cond, 0))
        assert shared.reaction_names == model.reaction_names
        p, p_shared = model.default_parameters(), shared.default_parameters()
        for _ in range(50):
            c = np.asarray(model.default_concentrations()) * 10 ** rng.uniform(-3, 1, model.n_species)
            c = c * (rng.random(model.n_species) > 0.2)
            cond = conditions(rng.uniform(278.0, 308.0), rng.uniform(5.5, 8.5))
            np.testing.assert_array_equal(np.asarray(rates(c, p, cond)), np.asarray(shared_rates(c, p_shared, cond)))
