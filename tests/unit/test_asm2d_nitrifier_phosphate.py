"""``asm2d``'s nitrifiers have their own phosphate affinity, ``KP_AUT``.

Henze et al. (2000, IWA STR No. 9, Table 4.3, p. 93) list a phosphate
saturation coefficient per organism group: heterotrophs 0.01 and nitrifying
organisms 0.01 g P/m3. ``KP_AUT`` is the nitrifiers' one, used only in their
growth; the heterotrophs keep ``KP_H``. ``asm2d_chemp`` extends ``asm2d`` and
inherits it.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

MODELS = ("asm2d", "asm2d_chemp")

#: A state where the nitrifiers' and heterotrophs' phosphate switches sit away
#: from saturation and every other switch of their growth is active.
STATE = {
    "SO2": 0.5, "SF": 5.0, "SA": 2.0, "SNH4": 2.0, "SNO3": 3.0, "SPO4": 0.02, "SALK": 5.0e-3,
    "XH": 1500.0, "XAUT": 100.0, "XPAO": 800.0, "XPP": 100.0, "XPHA": 20.0, "XS": 100.0,
}
NITRIFIER_GROWTH = "Aerobic_growth_of_XAUT"


def _conditions(model, T):
    """Temperature, and pH 7 for a model that reads it (asm2d_chemp)."""
    cond = {"T": jnp.asarray([T])}
    if "pH" in model.conditions_required:
        cond["pH"] = jnp.asarray([7.0])
    return cond


def _rates(model, params, state=STATE, T=293.15):
    c = model.concentrations({**dict.fromkeys(model.species, 0.0), **state})
    return dict(zip(model.reaction_names,
                    np.asarray(model.rates(c, params, _conditions(model, T), 0)).tolist(),
                    strict=True))


@pytest.mark.parametrize("name", MODELS)
def test_kp_aut_acts_on_nitrifier_growth_alone(name):
    """The default is the report's 0.01, equal to KP_H. KP_AUT at 0.001 raises
    nitrifier growth by the closed-form ratio of the two phosphate switches and
    changes no other rate; KP_H at 0.001 raises heterotroph growth and leaves
    nitrifier growth as it was."""
    model = aquakin.load_model(name)
    defaults = model.default_parameters()
    kp_aut, kp_h = (float(defaults[model.param_index[n]]) for n in ("KP_AUT", "KP_H"))
    assert kp_aut == kp_h == 0.01
    base = _rates(model, defaults)
    nitrifiers = _rates(model, defaults.at[model.param_index["KP_AUT"]].set(0.001))
    spo4 = STATE["SPO4"]
    ratio = (spo4 / (0.001 + spo4)) / (spo4 / (0.01 + spo4))
    assert nitrifiers[NITRIFIER_GROWTH] == pytest.approx(base[NITRIFIER_GROWTH] * ratio, rel=1e-12)
    assert base[NITRIFIER_GROWTH] > 0.0
    assert {k: v for k, v in nitrifiers.items() if k != NITRIFIER_GROWTH} == {
        k: v for k, v in base.items() if k != NITRIFIER_GROWTH
    }
    heterotrophs = _rates(model, defaults.at[model.param_index["KP_H"]].set(0.001))
    assert heterotrophs[NITRIFIER_GROWTH] == base[NITRIFIER_GROWTH]
    assert heterotrophs["Aerobic_growth_on_SF"] == pytest.approx(
        base["Aerobic_growth_on_SF"] * ratio, rel=1e-12
    )


@pytest.mark.parametrize("name", MODELS)
def test_the_defaults_reproduce_the_shared_affinity_exactly(name, tmp_path):
    """At the defaults every rate and dC/dt is bit-identical to asm2d whose
    nitrifiers take the heterotrophs' KP_H, as before KP_AUT existed, on both
    sides of the affinity and at 10 and 20 degC."""
    models = Path(aquakin.__file__).parent / "models"
    old = 'Monod_SPO4_AUT: "monod([SPO4], KP_AUT)"'
    text = (models / "asm2d.yaml").read_text()
    assert text.count(old) == 1
    (tmp_path / "asm2d.yaml").write_text(text.replace(old, 'Monod_SPO4_AUT: "monod([SPO4], KP_H)"'))
    if name != "asm2d":
        (tmp_path / f"{name}.yaml").write_text((models / f"{name}.yaml").read_text())
    shared = aquakin.load_model_from_file(tmp_path / f"{name}.yaml")
    model = aquakin.load_model(name)
    assert "KP_AUT" in model.param_index
    for spo4 in (0.001, 0.01, 0.5):
        c = model.concentrations({**dict.fromkeys(model.species, 0.0), **STATE, "SPO4": spo4})
        for T in (283.15, 293.15):
            cond = _conditions(model, T)
            for evaluate in (model.rates, model.dCdt):
                other = getattr(shared, evaluate.__name__)
                got = np.asarray(evaluate(c, model.default_parameters(), cond, 0))
                before = np.asarray(other(c, shared.default_parameters(), cond, 0))
                assert np.array_equal(got, before), (evaluate.__name__, spo4, T)
