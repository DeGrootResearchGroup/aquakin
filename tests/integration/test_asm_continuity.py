"""COD / N / P continuity (Gujer-matrix conservation) for the ASM family (#210).

Commercial simulators enforce composition-matrix continuity (COD, N, P close to
machine precision) as a first-class invariant. aquakin's ASM stoichiometry is
live-symbolic, so continuity holds under yield calibration *iff* the coefficients
are right -- and the asm2d / asm3 coefficients are generator-derived. This pins
that: for each ASM model, every reaction conserves COD, N and (where modelled)
P, given a per-species composition vector, evaluated against the live
``compute_stoich`` so the symbolic coefficients are exercised.

Conventions (matching ``aquakin/utils/balance.py`` and the WATS coverage in
``test_mass_balance.py``):

- Organic COD carriers (substrates, biomass, storage, inerts) carry ``COD = 1``;
  dissolved oxygen carries ``COD = -1`` (an electron acceptor).
- Nitrate carries ``COD = iCOD_NO3 = -4.571`` g COD/g N -- the NH4-referenced
  electron equivalent the ASM2d/3 stoichiometry uses (8 e- for NH4 -> NO3). The
  models that track dissolved N2 give it ``COD = iCOD_NO3 + iNO3_N2`` so
  denitrification (NO3 -> N2) closes; ASM1 does not track N2, and the
  conservation checks count the N2 its denitrification releases as a product
  (``dinitrogen_credit``), with that same COD.
- N / P contents of organics are the model's own ``i_XB`` / ``iN_*`` / ``iP_*``
  parameters, read from the model so the test tracks the model's constants.
"""
import numpy as np
import pytest

import aquakin
from aquakin.utils.balance import (
    check_conservation,
    check_nitrogen,
    conservation_residuals,
    dinitrogen_credit,
)
from aquakin.utils.composition import composition_table

# asm1_ammonia_limitation differs from asm1 only in a rate factor; its
# stoichiometry (which the continuity checks read) is identical, so it must
# conserve COD/N exactly as asm1 does.
_MODELS = ["asm1", "asm1_ammonia_limitation", "asm3_2step", "asm3_2step_n2o",
           "asm3_2step_anammox", "asm3_2step_comammox", "asm2d", "asm2d_tud",
           "asm3", "asm3_biop"]
_TOL = 1.0e-2

_NITRATE = {"asm1": "SNO", "asm1_ammonia_limitation": "SNO", "asm3_2step": "SNO3",
            "asm3_2step_n2o": "SNO3", "asm3_2step_anammox": "SNO3",
            "asm3_2step_comammox": "SNO3", "asm2d": "SNO3", "asm2d_tud": "SNO",
            "asm3": "SNOX", "asm3_biop": "SNO"}
# Models that carry dissolved N2 as a state (so N2 is in the COD/N balance, not
# lost as gas). The ASM1 models are the exception. asm3_2step carries SN2 and
# its two-step denitrification (NO3->NO2->N2) conserves COD/N exactly;
# asm3_2step_n2o additionally carries the dissolved NH2OH/NO/N2O intermediates;
# asm3_2step_anammox adds the anammox NH4+NO2->N2 (+NO3) process.
_TRACKS_N2 = {"asm3_2step", "asm3_2step_n2o", "asm3_2step_anammox",
              "asm3_2step_comammox", "asm2d", "asm2d_tud", "asm3", "asm3_biop"}


@pytest.mark.parametrize("model", _MODELS)
def test_cod_continuity(model):
    """Every reaction conserves COD. In ASM1 the electrons denitrification
    passes to the untracked N2 leave with it, and check_conservation counts
    that N2 as a product."""
    net = aquakin.load_model(model)
    viol = [(r, v) for r, _, v in
            check_conservation(net, composition_table(net), atol=_TOL, rtol=0, quantities=["COD"])]
    assert not viol, f"{model} COD imbalance: " + "; ".join(
        f"{r} {v:+.3f}" for r, v in viol)


@pytest.mark.parametrize("model", _MODELS)
def test_nitrogen_continuity(model):
    net = aquakin.load_model(model)
    comp = composition_table(net)
    if model in _TRACKS_N2:
        # N2 is a tracked state carrying N=1, so the plain balance closes.
        viol = [(r, v) for r, _, v in
                check_conservation(net, comp, atol=_TOL, rtol=0, quantities=["N"])]
    else:
        # ASM1: nitrate reduced to (untracked) N2 gas -- check_nitrogen credits
        # the consumed nitrate back as the gas leaving.
        viol = check_nitrogen(net, comp, atol=_TOL, rtol=0, nitrate=_NITRATE[model])
    assert not viol, f"{model} N imbalance: " + "; ".join(
        f"{r} {v:+.3f}" for r, v in viol)


@pytest.mark.parametrize("model", ["asm2d", "asm2d_tud", "asm3_biop"])
def test_phosphorus_continuity(model):
    net = aquakin.load_model(model)
    viol = check_conservation(net, composition_table(net), atol=_TOL, rtol=0, quantities=["P"])
    assert not viol, f"{model} P imbalance: " + "; ".join(
        f"{r} {v:+.3f}" for r, _, v in viol)


def test_cod_continuity_holds_under_yield_calibration():
    # The point of the live-symbolic stoichiometry: continuity must survive a
    # changed yield. Move YH well off its default and re-check COD closes.
    net = aquakin.load_model("asm2d")
    p = net.default_parameters().at[net.param_index["YH"]].set(0.5)
    viol = check_conservation(net, composition_table(net, params=p), atol=_TOL, rtol=0,
                              quantities=["COD"], params=p)
    assert not viol, "asm2d COD imbalance at YH=0.5: " + "; ".join(
        f"{r} {v:+.3f}" for r, _, v in viol)


# --- the untracked-N2 credit ---------------------------------------------------


def _anoxic_row(net):
    return list(net.reaction_names).index("anoxic_growth_heterotrophs")


def test_asm1_n2_credit_carries_the_released_nitrogen_and_its_cod():
    """ASM1's anoxic growth consumes (1 - Y_H)/(2.86 Y_H) g nitrate-N per unit
    rate, which leaves as N2 carrying 1 g N and -64/14 + 40/14 = -24/14 g COD
    per g N (nitrate's ammonia-referenced COD plus the five electrons it
    accepts on the way to N2)."""
    net = aquakin.load_model("asm1")
    p = net.default_parameters()
    y_h = float(p[net.param_index["Y_H"]])
    released = (1 - y_h) / (2.86 * y_h)
    stoich = np.asarray(net.compute_stoich(p))
    credit = dinitrogen_credit(net, net.composition(), stoich, ["COD", "N", "P"])
    np.testing.assert_allclose(credit[_anoxic_row(net)], [-24 / 14 * released, released, 0.0], rtol=1e-12)
    # no other ASM1 reaction consumes nitrate, so no other row is credited
    others = np.delete(credit, _anoxic_row(net), axis=0)
    np.testing.assert_array_equal(others, 0.0)


def test_asm1_anoxic_growth_leaves_only_the_rounded_2_86():
    """With the N2 counted, ASM1's anoxic growth is off only by the published
    2.86 against the exact 40/14: (1 - Y_H)/Y_H * (40/14/2.86 - 1) in COD, and
    nothing in N. The plain stoichiometric residual is unchanged."""
    net = aquakin.load_model("asm1")
    y_h = float(net.default_parameters()[net.param_index["Y_H"]])
    found = {(r, q): v for r, q, v in net.check_conservation(atol=0.0, rtol=0)}
    expected = (1 - y_h) / y_h * (40 / 14 / 2.86 - 1)
    assert found[("anoxic_growth_heterotrophs", "COD")] == pytest.approx(expected, rel=1e-9)
    assert ("anoxic_growth_heterotrophs", "N") not in found
    _, quantities, raw = conservation_residuals(net, net.composition())
    released = (1 - y_h) / (2.86 * y_h)
    assert raw[_anoxic_row(net), quantities.index("N")] == pytest.approx(-released, rel=1e-12)


def test_n2_carries_no_cod_where_nitrate_carries_none():
    """Under the lab-COD convention nitrate has no COD, so the N2 it becomes
    has none either: anoxic growth then shows the substrate COD the acceptor
    is not counted against, exactly as without the credit."""
    net = aquakin.load_model("asm1")
    comp = net.composition(electron_acceptor_cod=False)
    assert "COD" not in comp["SNO"]
    stoich = np.asarray(net.compute_stoich(net.default_parameters()))
    credit = dinitrogen_credit(net, comp, stoich, ["COD", "N"])
    assert credit[_anoxic_row(net), 0] == 0.0
    assert credit[_anoxic_row(net), 1] > 0.0


@pytest.mark.parametrize("model", ["asm2d", "adm1"])
def test_no_credit_where_n2_is_tracked_or_there_is_no_nitrate(model):
    """ASM2d tracks N2 (its SN2 already balances denitrification) and ADM1 has
    no nitrate, so neither gets a credit."""
    net = aquakin.load_model(model)
    stoich = np.asarray(net.compute_stoich(net.default_parameters()))
    credit = dinitrogen_credit(net, net.composition(), stoich, ["COD", "N"])
    np.testing.assert_array_equal(credit, 0.0)


def test_an_explicit_nitrate_species_is_credited_and_an_unknown_one_raises():
    net = aquakin.load_model("asm1")
    assert net.check_conservation(nitrate="SNO") == net.check_conservation() == []
    with pytest.raises(ValueError, match="nitrate species 'SNO3' is not a species"):
        net.check_conservation(nitrate="SNO3")


def _adm1_carbon_residuals(net, params):
    """Net carbon each reaction creates per unit rate (kmol C per kg COD), from
    the model's own composition table at ``params``."""
    names, quantities, res = conservation_residuals(net, net.composition(params=params), params)
    assert names == list(net.reaction_names)
    return res[:, quantities.index("C")]


@pytest.mark.parametrize("perturbed", [False, True], ids=["defaults", "calibrated"])
def test_adm1_conserves_carbon_in_every_biochemical_reaction(perturbed):
    """Every ADM1 conversion (disintegration, hydrolysis, uptake and biomass
    decay) conserves carbon: what leaves the organic pools arrives in S_IC.

    Decay turns biomass (C_bac) into composite (C_xc) and so releases
    C_bac - C_xc = 0.00344 kmol C/kg COD to inorganic carbon, as BSM2 does
    (#1465); without that term every decay row lost it. The balance is written
    symbolically, so it must still close with the carbon contents and yields
    moved off their defaults (``calibrated``); the carbon contents are the
    model's composition table (``net.composition``), so a variant that
    ``extends: adm1`` is held to the same table. The gas transfer and outflow
    rows are excluded: they acknowledge their carbon (concentrations on
    different volumes, an open boundary)."""
    net = aquakin.load_model("adm1")
    params = net.default_parameters()
    if perturbed:
        for name, factor in (("C_bac", 1.2), ("C_xc", 0.9), ("Y_su", 1.1), ("C_li", 1.05)):
            i = net.param_index[name]
            params = params.at[i].set(params[i] * factor)
    residuals = _adm1_carbon_residuals(net, params)
    biochemical = [i for i, r in enumerate(net.reaction_names)
                   if not r.startswith(("transfer_", "gas_outflow_"))]
    assert len(biochemical) == 19
    leaks = {net.reaction_names[i]: float(residuals[i]) for i in biochemical
             if abs(residuals[i]) > 1e-15}
    assert not leaks, f"reactions that create or destroy carbon: {leaks}"


def test_adm1_decay_releases_the_biomass_carbon_excess():
    """The decay rows' inorganic-carbon coefficient is C_bac - C_xc, the BSM2
    value (0.0313 - 0.02786 at the defaults)."""
    net = aquakin.load_model("adm1")
    stoich = np.asarray(net.compute_stoich(net.default_parameters()))
    ic = net.species_index["S_IC"]
    for g in ("su", "aa", "fa", "c4", "pro", "ac", "h2"):
        row = net.reaction_names.index(f"decay_X_{g}")
        assert stoich[row, ic] == pytest.approx(0.0313 - 0.02786, rel=1e-12)


def test_check_conservation_finds_the_adm1_decay_carbon_leak(tmp_path):
    """ADM1's composition table carries carbon, so the default
    ``check_conservation()`` reports the #1465 leak: with the decay rows'
    ``S_IC: C_bac - C_xc`` removed, exactly the seven decay rows are reported,
    each losing C_bac - C_xc = 0.00344 kmol C/kg COD (12 times that in g C per
    g COD, the unit of ADM1's declared contents), which is 11% of the biomass
    carbon (C_bac = 0.0313) and so far beyond the default 0.1% relative
    threshold although it is small. With them in place, carbon closes
    on every reaction but the four gas rows, which acknowledge it."""
    from aquakin.schema.loader import shipped_model_text

    text = shipped_model_text("adm1")
    leaky_text = text.replace(' S_IC: "C_bac - C_xc",', "")
    assert text.count(' S_IC: "C_bac - C_xc",') == 7
    path = tmp_path / "adm1.yaml"
    path.write_text(leaky_text)
    leaky = aquakin.load_model_from_file(path)
    findings = leaky.check_conservation()
    decay = [f"decay_X_{g}" for g in ("su", "aa", "fa", "c4", "pro", "ac", "h2")]
    assert [r for r, _, _ in findings] == decay
    for _, q, residual in findings:
        assert q == "C"
        assert residual == pytest.approx(-12 * (0.0313 - 0.02786), rel=1e-12)

    net = aquakin.load_model("adm1")
    assert net.check_conservation() == []
    assert net.check_conservation(quantities=["C"], atol=1e-9, rtol=0) == []
    held = net.check_conservation(quantities=["C"], include_acknowledged=True)
    assert [r for r, _, _ in held] == [
        "transfer_ch4", "transfer_co2", "gas_outflow_ch4", "gas_outflow_co2"
    ]
