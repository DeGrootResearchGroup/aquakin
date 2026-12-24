"""A model's composition and its stoichiometry read the same parameters (#1802).

A stoichiometric coefficient written with a content of a species (``i_n_bio``,
the nitrogen of biomass) balances only while the species' ``composition:`` holds
the same number. ``wats_sewer`` declared its contents as plain numbers, so its
balances closed at the defaults alone: a user who changed ``i_n_bio`` lost
nitrogen with no warning. Here every model that declares a composition is
audited away from its defaults, every parameter moved at once.
"""

from pathlib import Path

import numpy as np
import pytest

import aquakin
from aquakin.schema.loader import shipped_model_data, shipped_model_names

ROOT = Path(__file__).parents[2]
EXAMPLES = {p.stem: p for p in sorted((ROOT / "examples" / "plantwide" / "models").glob("*.yaml"))}


def _declares_a_composition(name):
    return any(s.get("composition") for s in shipped_model_data(name)["species"])


SHIPPED = [name for name in shipped_model_names() if _declares_a_composition(name)]

_FERMENTATION = [("f_ac_fe", "f_pro_fe", "f_h2_fe"), ("f_ac_pro", "f_h2_pro")]
#: The product fractions of one process, which add up to 1 whatever their
#: values: a set that does not is another error than a fixed composition, so the
#: moved fractions are rescaled to it.
FRACTIONS = {
    "adm1": [
        ("f_sI_xc", "f_xI_xc", "f_ch_xc", "f_pr_xc", "f_li_xc"),
        ("f_h2_su", "f_bu_su", "f_pro_su", "f_ac_su"),
        ("f_h2_aa", "f_va_aa", "f_bu_aa", "f_pro_aa", "f_ac_aa"),
    ],
    **dict.fromkeys(EXAMPLES, _FERMENTATION),
}


@pytest.fixture(scope="module", params=[*SHIPPED, *EXAMPLES])
def model(request):
    if request.param in EXAMPLES:
        return aquakin.load_model_from_file(EXAMPLES[request.param])
    return aquakin.load_model(request.param)


def test_the_sewer_and_the_digester_are_among_the_models_audited():
    assert {"wats_sewer", "adm1", "asm1", "asm3"} <= set(SHIPPED) and len(EXAMPLES) == 3


def test_every_balance_closes_at_any_parameter_values(model):
    """Three random vectors within 0.8 to 1.25 of the defaults, the range of a
    calibration: no reaction gains or loses COD, N, P or S."""
    index = {name: i for i, name in enumerate(model.parameters)}
    defaults = np.asarray(model.default_parameters())
    rng = np.random.default_rng(0)
    for _ in range(3):
        params = defaults * rng.uniform(0.8, 1.25, defaults.size)
        for group in FRACTIONS.get(model.name, ()):
            at = [index[name] for name in group]
            assert defaults[at].sum() == pytest.approx(1.0, rel=1e-12)
            params[at] /= params[at].sum()
        assert model.check_conservation(params=params) == []


def test_the_sewer_models_default_contents_are_the_published_numbers():
    """Written with parameters, the contents are bit for bit the numbers they were."""
    model = aquakin.load_model("wats_sewer")
    contents = model.composition()
    assert contents["S_B"] == {"COD": 1.0, "S": 0.0015}
    assert contents["X_BH"] == {"COD": 1.0, "N": 0.07, "P": 0.02, "S": 0.01}
    assert contents["X_S1"] == contents["X_S2"] == {"COD": 1.0, "N": 0.07, "S": 0.0015}
