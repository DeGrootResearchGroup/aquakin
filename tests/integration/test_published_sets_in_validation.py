"""A model loaded with a published set runs what the validation tests run.

The validation tests read a set's numbers and carry them to the test's
temperature themselves, on the shipped model. Loading the model with the set
leaves that to the model. Both must give the same rates, at the temperature of
the test, wherever the set gives the constant.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import published_set, published_values
from tests.validation import holten_targets, zele_reference
from tests.validation.test_asm2d_bsm1p import TABLE_3
from tests.validation.test_asm3_koch_batch import KOCH_TABLE_3


def _effective(model, params, kelvin):
    """Each parameter's value as the rates use it at ``kelvin``."""
    values = np.asarray(model._apply_temperature(params, {"T": jnp.asarray([kelvin])}, 0))
    return {name: float(values[model.param_index[name]]) for name in model.parameters}


def _loaded(model, name, kelvin):
    model = aquakin.load_model(model, parameter_set=name)
    return _effective(model, model.default_parameters(), kelvin)


@pytest.mark.parametrize("celsius", [10.0, 15.0, 20.0])
def test_koch_table_3_at_a_batch_s_temperature(celsius):
    """``k(20) exp(theta_T (T - 20))``, as ``koch_parameters`` computes it."""
    loaded = _loaded("asm3", "koch_2000", 273.15 + celsius)
    for name, (value, theta_T) in KOCH_TABLE_3.items():
        expected = value * math.exp((theta_T or 0.0) * (celsius - 20.0))
        assert loaded[name] == pytest.approx(expected, rel=1e-12), name


@pytest.mark.parametrize(
    ("model", "name", "table", "kelvin"),
    [
        ("asm2d", "gernaey_2004", TABLE_3, 288.15),
        ("asm1", "petersen_2002_zele", zele_reference.TABLE5_CALIBRATED, 283.15),
    ],
)
def test_a_set_s_own_temperature_gives_the_printed_numbers(model, name, table, kelvin):
    loaded = _loaded(model, name, kelvin)
    assert {k: loaded[k] for k in table} == pytest.approx(table, rel=1e-12)


@pytest.mark.filterwarnings("ignore::aquakin.ParameterSetWarning")  # tested below
def test_the_holten_set_is_the_validation_run_s_at_the_plant_s_temperature():
    """Run A' (the paper's whole set with Table 7's values on top, carried by
    hand to 12 degC through the shipped factors) and the loaded set."""
    model = aquakin.load_model("asm2d_tud")
    by_hand = _effective(model, model.parameter_values(holten_targets.RUN_A_PRIME), 285.15)
    loaded = _loaded("asm2d_tud", "van_veldhuizen_1999_holten", 285.15)
    assert loaded == pytest.approx(by_hand, rel=1e-12)


@pytest.mark.parametrize(
    ("name", "constants"),
    [
        ("van_veldhuizen_1999", "qPHA .*qGLY .*qPP "),
        ("van_veldhuizen_1999_holten", "qPHA .*qGLY .*qPP "),
        ("meijer_2001_hardenberg", "qGLY .*qPP "),
    ],
)
def test_the_1999_and_2001_sets_warn_of_the_rates_meijer_revised(name, constants):
    with pytest.warns(aquakin.ParameterSetWarning, match=f"a rate law other than.*{constants}"):
        aquakin.load_model("asm2d_tud", parameter_set=name)


def test_the_koblenz_set_is_koch_s_with_three_changes():
    koch, koblenz = (published_values("asm3", n) for n in ("koch_2000", "wichern_2001_koblenz"))
    changed = {k: v for k, v in koblenz.items() if v != koch[k]}
    assert changed == {"KA_O2": 0.13, "KO2": 0.5, "bH_NOX": 0.15}
    # The anoxic decay rate is the paper's factor 0.5 on Koch's aerobic one.
    assert koblenz["bH_NOX"] == 0.5 * koch["bH_O2"]


def test_makinia_s_set_lowers_the_pao_growth_temperature_factor():
    """The paper's text gives the factor (its Table 4 lists values only); the
    validation run of its batch tests loads the whole set (#1870)."""
    pset = published_set("asm3_biop", "makinia_2005")
    assert (pset.values["muPAO"].value, pset.values["muPAO"].theta) == (1.0, 1.04)
    at_10 = _loaded("asm3_biop", "makinia_2005", 283.15)["muPAO"]
    assert at_10 == pytest.approx(1.04**-10, rel=1e-12)


@pytest.mark.filterwarnings("ignore::aquakin.ParameterSetWarning")  # tested above
def test_a_listing_says_where_a_kept_temperature_factor_is_from():
    """Holten's Table 7 changes the poly-P rate and gives no factor: the paper's
    default set does. Nobody gives one for fermentation, so the model's is used."""
    summary = aquakin.load_model(
        "asm2d_tud", parameter_set="van_veldhuizen_1999_holten"
    ).summary().splitlines()  # fmt: skip
    lines = {x.split(" = ")[0].strip(): x for x in summary if " = " in x}
    name = "van_veldhuizen_1999_holten"
    assert f"qPP = 0.07 [{name}, at 12 degC, theta from van_veldhuizen_1999]" in lines["qPP"]
    assert f"qfe = 1 [{name}, at 12 degC, theta from the model's]" in lines["qfe"]


def test_a_set_s_nitrogen_contents_reach_the_composition_table(asm3, asm3_koch):
    """The table is found by the shipped model's name, and read at the loaded
    model's own parameters."""
    for model, contents in ((asm3, (0.02, 0.04)), (asm3_koch, (0.04, 0.03))):
        for table in (model.composition(), aquakin.composition_table(model)):
            assert (table["XI"]["N"], table["XS"]["N"]) == contents
        assert model.check_nitrogen() == []


def test_the_wichern_sets_say_they_are_not_run_here():
    sets = [s for m in ("asm3", "asm3_biop") for s in aquakin.parameter_sets(m)]
    wichern = [s for s in sets if s.name.startswith("wichern")]
    assert len(wichern) == 4
    assert all("No test of aquakin runs this set." in s.notes for s in wichern)
