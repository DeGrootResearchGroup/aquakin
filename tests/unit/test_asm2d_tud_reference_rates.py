"""``asm2d_tud``'s PAO rates are those of the reference TUD model.

Meijer (2004), PhD thesis, TU Delft, Appendix III gives the model: Tables 6a
and 6b its parameters, Table 7b its rate equations. Each test computes a rate
by hand from the table at a chosen state, with every switch at a value where
it matters, and compares it with the model's rate (poly-P storage, rows 14 and
18, is pinned by ``test_shipped_rate_singularities.py``). Hauduc et al.
(2010), Tables 1 and 6, give the errata the model applies.
"""

import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import default_param

#: A state where every PAO switch is away from saturation, so a wrong
#: half-saturation constant moves the rate.
STATE = {
    "SO": 0.4, "SNO": 0.6, "SPO": 0.03, "SNH": 0.08, "SHCO": 2.0e-5,
    "XPAO": 1000.0, "XPHA": 50.0, "XGLY": 150.0, "XPP": 100.0,
    "XH": 1500.0, "XS": 80.0, "XA": 100.0,
}


def _monod(x, k):
    return x / (k + x)


def _rates(model, T=293.15, state=None):
    c = model.concentrations({**dict.fromkeys(model.species, 0.0), **(state or STATE)})
    cond = {"T": jnp.asarray([T])}
    rates = np.asarray(model.rates(c, model.default_parameters(), cond, 0))
    return {name: float(rates[i]) for i, name in enumerate(model.reaction_names)}


def test_pha_consumption_uses_the_pao_phosphate_and_alkalinity_constants(asm2d_tud):
    """Table 7b rows 13 and 17: PHA consumption's phosphate and alkalinity
    switches take the PAOs' own K_P = 0.02 g P/m3 and K_HCO = 0.01 mol/m3
    (Table 6b rows 17 and 26), not the heterotrophs' 0.01 and 0.1."""
    m, s = asm2d_tud, STATE
    assert default_param(m, "KP_PAO") == 0.02
    assert default_param(m, "KHCO_PAO") == 1.0e-5
    f_pha = s["XPHA"] / s["XPAO"]
    common = (
        default_param(m, "qPHA") * f_pha / (default_param(m, "KfPHA") + f_pha) * s["XPAO"]
        * _monod(s["SNH"], default_param(m, "KN_H"))
        * _monod(s["SPO"], 0.02)
        * _monod(s["SHCO"], 1.0e-5)
    )
    aerobic = common * _monod(s["SO"], default_param(m, "KO_PAO"))
    anoxic = (
        common * default_param(m, "etaNO_PAO") * _monod(s["SNO"], default_param(m, "KNO_PAO"))
        * default_param(m, "KO_PAO") / (default_param(m, "KO_PAO") + s["SO"])
    )
    got = _rates(m)
    assert got["Aerobic_PHA_consumption"] == pytest.approx(aerobic, rel=1e-12)
    assert got["Anoxic_PHA_consumption"] == pytest.approx(anoxic, rel=1e-12)


def _glycogen_by_hand(m, s):
    f_gly = s["XGLY"] / s["XPAO"]
    fmax = default_param(m, "fGLY_max")
    common = (
        default_param(m, "qGLY") * s["XPHA"] / s["XGLY"] * s["XPAO"]
        * _monod(s["XPHA"], default_param(m, "KPHA"))
        * (fmax - f_gly) / (default_param(m, "KfGLY") + fmax - f_gly)
    )
    aerobic = common * _monod(s["SO"], default_param(m, "KO_PAO"))
    anoxic = (
        common * default_param(m, "etaNO_PAO") * _monod(s["SNO"], default_param(m, "KNO_PAO"))
        * default_param(m, "KO_PAO") / (default_param(m, "KO_PAO") + s["SO"])
    )
    return aerobic, anoxic


@pytest.mark.parametrize("xgly", [150.0, 400.0, 495.0])
def test_glycogen_formation_is_the_published_max_ratio_form(asm2d_tud, xgly):
    """Table 7b rows 15 and 19: kGLY * XPHA/XGLY * (fGLY_max - f_GLY) /
    (KfGLY + fGLY_max - f_GLY) * XPAO, with fGLY_max = 0.5 (Table 6b row 20),
    and no alkalinity switch on the anoxic rate. It falls towards zero as
    f_GLY = XGLY/XPAO reaches fGLY_max (XPAO = 1000 here)."""
    m = asm2d_tud
    assert default_param(m, "fGLY_max") == 0.5
    state = {**STATE, "XGLY": xgly}
    aerobic, anoxic = _glycogen_by_hand(m, state)
    got = _rates(m, state=state)
    assert got["Aerobic_glycogen_formation"] == pytest.approx(aerobic, rel=1e-12)
    assert got["Anoxic_glycogen_formation"] == pytest.approx(anoxic, rel=1e-12)
    # Alkalinity does not limit anoxic glycogen formation (row 15 has no switch).
    starved = _rates(m, state={**state, "SHCO": 0.0})
    assert starved["Anoxic_glycogen_formation"] == pytest.approx(anoxic, rel=1e-12)


def test_heterotroph_lysis_uses_fxi_h(asm2d_tud):
    """Table 3a row 9 and Table 5 (X_H row 2): heterotroph lysis yields the
    fraction f_XI,H of inert COD, autotroph lysis f_XI,A; each lysis reads its
    own parameter (both 0.10 by default)."""
    m = asm2d_tud
    params = m.default_parameters()
    params = params.at[m.param_index["fXI_H"]].set(0.3)
    stoich = np.asarray(m.compute_stoich(params))
    xi = m.species_index["XI"]
    assert stoich[m.reaction_names.index("Lysis_1"), xi] == pytest.approx(0.3, rel=1e-15)
    assert stoich[m.reaction_names.index("Lysis_2"), xi] == pytest.approx(0.1, rel=1e-15)


def test_hydrolysis_half_saturation_follows_temperature(asm2d_tud):
    """Table 6a rows 1 and 6: k_h = 3.0 exp(0.0406 (T - 20)) and K_X =
    0.1 exp(-0.110 (T - 20)), so at 10 degC aerobic hydrolysis is
    k_h(10) * x / (K_X(10) + x) * (X_H + X_PAO), x = X_S / (X_H + X_PAO)."""
    m, s = asm2d_tud, STATE
    x = s["XS"] / (s["XH"] + s["XPAO"])
    kh, kx = 3.0 * math.exp(-0.406), 0.1 * math.exp(1.10)
    expected = kh * x / (kx + x) * _monod(s["SO"], default_param(m, "KO_HYD")) * (s["XH"] + s["XPAO"])
    got = _rates(m, T=283.15)["Aerobic_hydrolysis"]
    # theta is written to six decimals in the model file.
    assert got == pytest.approx(expected, rel=2e-5)


@pytest.mark.parametrize("shco", [0.0, 2.0e-5, 5.0e-3])
def test_autotroph_growth_has_no_alkalinity_switch(asm2d_tud, shco):
    """Table 7b row 21 with Hauduc et al. (2010) Table 6: autotrophic growth
    is mu_A S_O/(K_A,O + S_O) S_NH/(K_NH + S_NH) S_PO/(K_P + S_PO) X_A (K_P the
    nitrifiers' own, Table 6a X_A row 5), with
    no alkalinity switch (alkalinity not limiting, Hauduc Table 1), so the
    rate is the same at no, little and ample alkalinity."""
    m, s = asm2d_tud, {**STATE, "SHCO": shco}
    expected = (
        default_param(m, "muA") * s["XA"]
        * _monod(s["SO"], default_param(m, "KO_A"))
        * _monod(s["SNH"], default_param(m, "KNH_A"))
        * _monod(s["SPO"], default_param(m, "KP_A"))
    )
    assert _rates(m, state=s)["Aerobic_growth_of_XA"] == pytest.approx(expected, rel=1e-12)


def _rates_with(model, name, value, state=None):
    """The rates at ``STATE`` with parameter ``name`` set to ``value``."""
    c = model.concentrations({**dict.fromkeys(model.species, 0.0), **(state or STATE)})
    params = model.default_parameters().at[model.param_index[name]].set(value)
    rates = np.asarray(model.rates(c, params, {"T": jnp.asarray([293.15])}, 0))
    return {n: float(rates[i]) for i, n in enumerate(model.reaction_names)}


def test_the_nitrifier_phosphate_affinity_acts_on_nitrifier_growth_alone(asm2d_tud):
    """KP_A (Table 6a, X_A row 5) is the nitrifiers' own phosphate affinity,
    equal to the heterotrophs' KP_H by default: Meijer et al. (2001)'s 0.001
    changes autotrophic growth, to the closed form, and no other rate; KP_H at
    0.001 changes heterotroph growth and leaves autotrophic growth alone."""
    m, s = asm2d_tud, STATE
    assert default_param(m, "KP_A") == default_param(m, "KP_H") == 0.01
    base = _rates(m)
    lowered = _rates_with(m, "KP_A", 0.001)
    expected = (
        default_param(m, "muA") * s["XA"]
        * _monod(s["SO"], default_param(m, "KO_A"))
        * _monod(s["SNH"], default_param(m, "KNH_A"))
        * _monod(s["SPO"], 0.001)
    )
    assert lowered["Aerobic_growth_of_XA"] == pytest.approx(expected, rel=1e-12)
    assert lowered["Aerobic_growth_of_XA"] > 1.2 * base["Aerobic_growth_of_XA"]
    assert {n: v for n, v in lowered.items() if n != "Aerobic_growth_of_XA"} == {
        n: v for n, v in base.items() if n != "Aerobic_growth_of_XA"
    }
    fed = {**s, "SF": 5.0}
    base, heterotrophs = _rates(m, state=fed), _rates_with(m, "KP_H", 0.001, state=fed)
    assert heterotrophs["Aerobic_growth_of_XA"] == base["Aerobic_growth_of_XA"]
    assert heterotrophs["Aerobic_growth_of_XH_on_SF"] > 1.2 * base["Aerobic_growth_of_XH_on_SF"]


def test_the_default_nitrifier_affinity_reproduces_the_shared_one_exactly(asm2d_tud, tmp_path):
    """With KP_A at its default, every rate and dC/dt is bit-identical to the
    model whose nitrifiers take the heterotrophs' KP_H, as asm2d_tud did before
    KP_A existed, at states on both sides of the affinity and at 10 and 20 degC."""
    old, new = 'Monod_SPO_A: "monod([SPO], KP_A)"', 'Monod_SPO_A: "monod([SPO], KP_H)"'
    text = (Path(aquakin.__file__).parent / "models" / "asm2d_tud.yaml").read_text()
    assert text.count(old) == 1
    path = tmp_path / "asm2d_tud.yaml"
    path.write_text(text.replace(old, new))
    shared = aquakin.load_model_from_file(path)
    for spo in (0.001, 0.01, 0.5):
        for T in (283.15, 293.15):
            cond = {"T": jnp.asarray([T])}
            c = asm2d_tud.concentrations({**dict.fromkeys(asm2d_tud.species, 0.0), **STATE, "SPO": spo})
            for evaluate in ("rates", "dCdt"):
                got = getattr(asm2d_tud, evaluate)(c, asm2d_tud.default_parameters(), cond, 0)
                before = getattr(shared, evaluate)(c, shared.default_parameters(), cond, 0)
                assert np.array_equal(np.asarray(got), np.asarray(before)), (evaluate, spo, T)
