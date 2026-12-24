"""The diagnosis's test-only variants (``tests/validation/full_scale_diagnosis.py``)
are what they say, without running a plant."""

from __future__ import annotations

import numpy as np
import pytest

from tests.plantwide_states import conditions, state_vector
from tests.validation import full_scale_diagnosis as diagnosis
from tests.validation import plantwide_full_scale as fs

STATE = {
    "SO": 0.2, "SF": 2.0, "SA": 1.0, "SNH": 10.0, "SNO": 0.5, "SPO": 0.05, "SHCO": 0.005,
    "XI": 1000.0, "XS": 100.0, "XH": 1000.0, "XPAO": 1000.0, "XPP": 100.0, "XPHA": 27.0, "XGLY": 200.0, "XA": 100.0,
}  # fmt: skip


def tud_rates(model):
    C = model.concentrations(STATE, base="zero")
    at = {name: np.array([value]) for name, value in model.condition_defaults().items()}
    r = np.asarray(model.rates(C, model.default_parameters(), at, 0))
    return dict(zip(model.reaction_names, r, strict=True))


#: Oxygen inhibition at 0.2 g/m3 and nitrate inhibition at 0.5, 1999's over 2004's.
OXYGEN, NITRATE = (0.01 / 0.21) / 0.5, (0.01 / 0.51) / 0.5
PHA, GLYCOGEN = 0.09 / (0.027 / 0.227), 0.09 / 0.027  # at f_PHA 0.027: f^(2/3) is 0.09


@pytest.mark.parametrize(
    ("change", "factors"),
    [
        ("PHA use", {"Aerobic_PHA_consumption": PHA, "Anoxic_PHA_consumption": PHA}),
        ("glycogen formation", {"Aerobic_glycogen_formation": GLYCOGEN, "Anoxic_glycogen_formation": GLYCOGEN}),
        ("no anoxic acetate uptake", {"Anoxic_storage_of_SA": 0.0}),
        (
            "inhibition constant",
            {
                "Anaerobic_storage_of_SA": OXYGEN * NITRATE,
                "Anaerobic_maintenance": OXYGEN * NITRATE,
                "Anoxic_storage_of_SA": OXYGEN,
                "Anoxic_PHA_consumption": OXYGEN,
                "Anoxic_storage_of_XPP": OXYGEN,
                "Anoxic_glycogen_formation": OXYGEN,
                "Anoxic_maintenance": OXYGEN,
            },
        ),
    ],
)
def test_each_1999_change_scales_its_own_rates(asm2d_tud, tmp_path, change, factors):
    """The changed processes by the ratio of the two published forms, and the
    rest not at all."""
    shipped = tud_rates(asm2d_tud)
    changed = tud_rates(diagnosis.asm2d_tud_variant([change], tmp_path))
    for name, value in shipped.items():
        assert value > 0.0, name
        if name in factors:
            assert changed[name] == pytest.approx(factors[name] * value, rel=1e-6), name
        else:
            assert changed[name] == value, name


def test_a_variant_of_text_the_model_no_longer_has_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(diagnosis.CHANGES_1999, "gone", (("no such text", "", 1),))
    with pytest.raises(ValueError, match="gone: 'no such text' occurs 0 times"):
        diagnosis.asm2d_tud_variant(["gone"], tmp_path)


def test_the_level_variant_is_the_level_until_a_constant_is_changed(tmp_path):
    """Bit for bit at its defaults; the growth and storage constants then act on
    PHA use and on poly-P storage alone."""
    level = fs.model_with_organic_p(fs.OWN_ORGANIC_P, tmp_path)
    variant = diagnosis.level_variant(fs.OWN_ORGANIC_P, tmp_path)
    state = dict(SO2=0.2, SF=2.0, SA=1.0, SNH4=10.0, SNO3=0.5, SPO4=0.05, XH=1000.0, XPAO=1000.0, XPP=60.0,
                 XGLY_PAO=100.0, XPHA_PAO_AC=100.0, XAUT=100.0, XGAOC=50.0)  # fmt: skip

    def rates(model, **values):
        p = model.default_parameters()
        for name, value in values.items():
            p = p.at[model.param_index[name]].set(value)
        r = np.asarray(model.rates(state_vector(model, state), p, conditions(293.15, 7.0), 0))
        return dict(zip(model.reaction_names, r, strict=True))

    base = rates(level)
    assert rates(variant) == base
    growth, storage = "PAO_aerobic_growth_on_PHA_AC", "PAO_aerobic_polyP_storage_AC"
    by_growth = rates(variant, KP_PAO_GRO=0.01)
    assert by_growth[growth] / base[growth] == pytest.approx((0.05 / 0.06) / (0.05 / 0.36))
    by_storage = rates(variant, KP_PAO_STO=3.1)
    assert by_storage[growth] == base[growth]
    assert by_storage[storage] < 0.2 * base[storage]
