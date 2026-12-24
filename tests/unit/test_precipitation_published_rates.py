"""The precipitation models compute Kazadi Mbamba et al.'s rate law: every
process rate, coefficient and dC/dt of ``precipitation_struvite_calcite`` and
the ``precipitation_metal_phosphate`` models against
``tests/published/precipitation.py``, transcribed from the papers before
reading the model files (#1739).

PARTIAL, at 25 degC only. Not checked, for want of a held source that prints it:
the enthalpies of the acid-base constants, the solubility products the metal
models take from Lindsay (1979), and the metals' rate constants, which the
model files call fast enough rather than sourced.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.published import precipitation as published
from tests.published_rhs import RTOL

T_CELSIUS = 25.0

#: What the models do differently from the papers, each reproduced below.
DIFFERENCES = {
    "acid-base constants": "the engine's own 25 degC pKa values, within 0.03 of those the "
    "held papers print",
    "ionic strength": "a declared background plus the unpaired mineral ions, as the "
    "thermodynamic constants speciate them, and the charged pairs, where the papers iterate "
    "it over every species",
    "ion pairs": "calcium with carbonate, phosphate and hydroxide, and magnesium with "
    "phosphate and hydroxide; 2015a also pairs magnesium with carbonate and has sodium and "
    "potassium pairs. The metals are not paired: free iron and aluminium are the totals",
    "Debye-Hueckel A": "1.8246e6 (eps T)^(-3/2) with the dielectric constant of water a "
    "function of temperature, where the PCM report prints 1.82e6 and 78.3",
    "solubility products at one temperature": "no van't Hoff correction of a mineral's Ksp, "
    "where the papers correct each",
    "AlPO4 and Al(OH)3 solubility": "pKsp 22.36 and 32.3 from Lindsay (1979), where the PCM "
    "report's Table 3.3 has 21.0 and 32.9",
    "bounded rate": "the _bounded model replaces sigma^n by sigma / (sigma + 2), which is "
    "tanh(ln(IAP/Ksp) / (2 nu))",
    "concentrations in mol/m3, rates per day": "the papers' are in mol/L, per minute or hour",
}

#: The engine's pKa values at 25 degC (the first difference).
ENGINE_PKA = {"carbonate": (6.35, 10.33), "phosphate": (2.16, 7.21, 12.32), "ammonia": (9.25,)}
_T = T_CELSIUS
ENGINE_A = published.debye_huckel_A(
    _T, 87.74 - 0.4008 * _T + 9.398e-4 * _T**2 - 1.410e-6 * _T**3, 1.8246e6
)

#: Each ion's acid-base system (None: the total is the free ion) by the
#: species holding it.
IONS = {
    "Mg": ("S_Mg", None), "Ca": ("S_Ca", None), "Fe": ("S_Fe3", None), "Al": ("S_Al", None),
    "NH4": ("S_NH", "ammonia"), "PO4": ("S_PO4", "phosphate"), "CO3": ("S_IC", "carbonate"),
}

#: Model mineral -> (published mineral, solid, pKsp where it is not that one's).
STRUVITE_CALCITE = {"struvite": ("struvite", "X_struvite", None),
                    "calcite": ("calcite", "X_calcite", None)}
METALS = {
    "FePO4": ("ferric_phosphate_crystalline", "X_FePO4", None),
    "AlPO4": ("aluminium_phosphate", "X_AlPO4", 22.36),
    "FeOH3": ("ferric_hydroxide", "X_FeOH3", None),
    "AlOH3": ("aluminium_hydroxide", "X_AlOH3", 32.3),
}

#: (model, its minerals, background ionic strength, rate constant's parameter)
KINETIC = {
    "precipitation_struvite_calcite": (STRUVITE_CALCITE, 0.1, "{}_precipitation.k"),
    "precipitation_metal_phosphate": (METALS, 0.02, "{}_precipitation.k"),
    "precipitation_metal_phosphate_bounded": (METALS, 0.02, "k_{}"),
}

#: mol/m3 and pH, each with minerals above and below saturation.
STATES = {
    "precipitation_struvite_calcite": [
        ({"S_Mg": 5.2, "S_NH": 70.0, "S_PO4": 3.1, "S_Ca": 2.7, "S_IC": 72.0,
          "X_struvite": 0.4, "X_calcite": 0.7}, 7.8),
        ({"S_Mg": 0.3, "S_NH": 8.0, "S_PO4": 0.2, "S_Ca": 1.5, "S_IC": 3.0,
          "X_struvite": 2.0, "X_calcite": 0.5}, 8.6),
        ({"S_Mg": 1.0, "S_NH": 20.0, "S_PO4": 1.0, "S_Ca": 0.4, "S_IC": 5.0,
          "X_struvite": 1.5, "X_calcite": 3.0}, 6.3),
    ],
    "metals": [
        ({"S_Fe3": 2.0, "S_Al": 0.5, "S_PO4": 2.0, "X_FePO4": 0.1, "X_AlPO4": 0.2,
          "X_FeOH3": 0.3, "X_AlOH3": 0.4}, 7.0),
        ({"S_Fe3": 1e-9, "S_Al": 1e-6, "S_PO4": 0.05, "X_FePO4": 1.0, "X_AlPO4": 0.8,
          "X_FeOH3": 0.6, "X_AlOH3": 0.7}, 5.2),
        ({"S_Fe3": 1e-12, "S_Al": 1e-4, "S_PO4": 0.5, "X_FePO4": 1.0, "X_AlPO4": 2.0,
          "X_FeOH3": 0.5, "X_AlOH3": 0.9}, 4.1),
    ],
}


def activities(c, pH, I_background, minerals, pKa=None, A=ENGINE_A):
    """The free-ion activities (mol/L) of the minerals' ions at ``c`` (mol/m3),
    at the models' ionic strength; calcium and magnesium are paired."""
    pKa = ENGINE_PKA if pKa is None else pKa
    ions = {ion for mineral, _, _ in minerals.values() for ion in published.MINERALS[mineral][0]}
    ions = sorted(ions - {"OH"})
    charge = published.CHARGE
    totals = {ion: c[IONS[ion][0]] / 1000.0 for ion in ions}
    paired = {"Ca": "Ca", "Mg": "Mg", "CO3": "carbonate", "PO4": "phosphate"}
    pairs = minerals is STRUVITE_CALCITE

    def free(ion, unpaired, I):
        if IONS[ion][1] is None:
            return unpaired[ion] * published.davies(charge[ion], I, A)
        return published.free_ion_activity(
            IONS[ion][1], charge[ion], unpaired[ion], pH, I, A, pKa)

    unpaired, charged = dict(totals), 0.0
    for _ in range(200):
        # At zero ionic strength activity is concentration: the free ions'
        # amounts by the thermodynamic constants (the second difference).
        I = I_background + charged + 0.5 * sum(
            charge[ion] ** 2 * free(ion, unpaired, 0.0) for ion in ions
        )
        if not pairs:
            break
        held, formed = published.pair_ions(
            {paired[ion]: totals[ion] for ion in paired}, pH, I, A, pKa)
        previous = I
        unpaired.update({ion: held[name] for ion, name in paired.items()})
        charged = 0.5 * sum((2 + z) ** 2 * amount for (_, _, z), amount in formed.items())
        now = I_background + charged + 0.5 * sum(
            charge[ion] ** 2 * free(ion, unpaired, 0.0) for ion in ions
        )
        if abs(now - previous) <= 1e-15:
            break
    else:
        raise RuntimeError("the ionic strength did not converge")
    out = {ion: free(ion, unpaired, I) for ion in ions}
    return {**out, "OH": 10.0 ** (pH - published.PKA_25["water"][0])}


def published_terms(name, c, pH, params, model):
    """The rates (by the model's reaction names) and dC/dt the papers give."""
    minerals, I_background, k_name = KINETIC[name]
    a = activities(c, pH, I_background, minerals)
    rates, dcdt = {}, dict.fromkeys(model.species, 0.0)
    for mineral, (key, solid, pKsp) in minerals.items():
        k = float(params[model.param_index[k_name.format(mineral)]])
        if name.endswith("_bounded"):
            sigma = published.supersaturation(key, a, pKsp)
            r = k * c[solid] * sigma / (sigma + 2.0)
        else:
            r = published.rate(key, k, c[solid], a, pKsp)
        rates[f"{mineral}_precipitation"] = r
        dcdt[solid] += r
        for ion, nu in published.MINERALS[key][0].items():
            if ion != "OH":
                dcdt[IONS[ion][0]] -= nu * r
    return rates, dcdt


def model_rates(name, c, pH, factors=False, text=None, tmp_path=None):
    model = aquakin.load_model(name)
    if text is not None:
        path = tmp_path / f"{name}.yaml"
        path.write_text(text)
        model = aquakin.load_model_from_file(path)
    params = np.asarray(model.default_parameters()).copy()
    if factors:  # every rate constant a different value
        params *= 1.0 + 0.1 * np.arange(1, len(params) + 1)
    conditions = {"T": jnp.asarray([T_CELSIUS + 273.15]), "pH": jnp.asarray([pH])}
    C = model.concentrations(c)
    rates = np.asarray(model.rates(C, jnp.asarray(params), conditions, 0))
    dcdt = np.asarray(model.dCdt(C, jnp.asarray(params), conditions, 0))
    return model, params, dict(zip(model.reaction_names, rates, strict=True)), dcdt


#: The engine closes the ion pairs' balances to 1e-10 (relative), and struvite's
#: rate is the third power of a supersaturation they set.
PAIRED_RTOL = 1e-8


def check(name, c, pH, **kwargs):
    rtol = PAIRED_RTOL if KINETIC[name][0] is STRUVITE_CALCITE else 10 * RTOL
    model, params, rates, dcdt = model_rates(name, c, pH, **kwargs)
    want, want_dcdt = published_terms(name, c, pH, params, model)
    assert set(rates) == set(want)
    for process, r in want.items():
        assert rates[process] == pytest.approx(r, rel=rtol), process
    expected = np.array([want_dcdt[s] for s in model.species])
    np.testing.assert_allclose(dcdt, expected, rtol=rtol, atol=0)


def _states(name):
    return STATES.get(name, STATES["metals"])


CASES = [(name, n) for name in KINETIC for n in range(3)]


@pytest.mark.verifies(
    "precipitation_struvite_calcite",
    source="Kazadi Mbamba et al. 2015a, 2015b",
    against="published_equations",
    scope="partial: at 25 degC only; the acid-base enthalpies",
)
@pytest.mark.verifies(
    "precipitation_metal_phosphate",
    "precipitation_metal_phosphate_bounded",
    "precipitation_metal_phosphate_equilibrium",
    source="Kazadi Mbamba et al. 2015a, 2015b",
    against="published_equations",
    scope="partial: at 25 degC only; the acid-base enthalpies, the solubility products and the metals' rate constants",
)
@pytest.mark.parametrize("factors", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize(("name", "n"), CASES)
def test_the_models_compute_the_published_rate_law(name, n, factors):
    c, pH = _states(name)[n]
    check(name, c, pH, factors=factors)


@pytest.mark.parametrize("name", sorted(KINETIC))
def test_the_states_precipitate_and_dissolve(name):
    """Each mineral is above saturation at one state and below it at another,
    so the comparison covers both signs of the law."""
    minerals, I, _ = KINETIC[name]
    for mineral, (key, _, pKsp) in minerals.items():
        SI = [published.saturation_index(key, activities(c, pH, I, minerals), pKsp)
              for c, pH in _states(name)]
        assert min(SI) < 0 < max(SI), (mineral, SI)


def test_the_engines_acid_base_constants_are_near_the_published_ones():
    """The papers' printed constants move no saturation index by more than
    0.04 at these states, against the engine's own."""
    for name, (minerals, I, _) in KINETIC.items():
        for c, pH in _states(name):
            ours = activities(c, pH, I, minerals)
            papers = activities(c, pH, I, minerals, published.PKA_25, published.debye_huckel_A())
            for key, _, _ in minerals.values():
                shift = published.saturation_index(key, ours) - published.saturation_index(
                    key, papers)
                assert abs(shift) < 0.04, (name, key, shift)


def test_calcites_rate_constant_is_the_fitted_one():
    model = aquakin.load_model("precipitation_struvite_calcite")
    k = float(model.default_parameters()[model.param_index["calcite_precipitation.k"]])
    assert k == pytest.approx(published.K_CALCITE_PER_MIN * 60 * 24)


@pytest.mark.parametrize("pH", [5.0, 6.5, 7.5])
def test_the_equilibrium_model_lands_on_the_published_solubilities(pH):
    """``precipitation_metal_phosphate_equilibrium``: each mineral present is
    at saturation (SI = 0) and each absent one below it, by the papers'
    equations, with iron, aluminium and phosphorus conserved.

    The model returns a dissolved metal as its total less the solids, which
    resolves it to round-off of the total: 1e-16 of 2 mol/m3, against 4e-15 of
    free iron at pH 7.5. The saturation of each mineral is checked to that; the
    two iron minerals' indices share it, so they agree to 1e-6."""
    model = aquakin.load_model("precipitation_metal_phosphate_equilibrium")
    total = {"S_Fe3": 2.0, "S_Al": 1.0, "S_PO4": 2.0}
    conditions = aquakin.SpatialConditions.uniform(1, T=T_CELSIUS + 273.15, pH=pH)
    end = np.asarray(model.precipitation_equilibrium(model.concentrations(
        {**dict.fromkeys(model.species, 0.0), **total}), conditions))
    c = dict(zip(model.species, end, strict=True))
    a = activities(c, pH, 0.02, METALS)
    SI = {m: published.saturation_index(key, a, pKsp) for m, (key, _, pKsp) in METALS.items()}
    for metal, minerals in (("S_Fe3", ("FePO4", "FeOH3")), ("S_Al", ("AlPO4", "AlOH3"))):
        resolved = 1e-6 + 2 * np.finfo(float).eps * total[metal] / c[metal]
        for m in minerals:
            if c[METALS[m][1]] > 1e-6:
                assert abs(SI[m]) < resolved, m
            else:
                assert SI[m] < resolved, m
    assert c["X_FePO4"] > 0.1
    assert c["X_FeOH3"] > 0.1
    assert SI["FePO4"] == pytest.approx(SI["FeOH3"], abs=1e-6)
    assert c["S_Fe3"] + c["X_FePO4"] + c["X_FeOH3"] == pytest.approx(2.0)
    assert c["S_Al"] + c["X_AlPO4"] + c["X_AlOH3"] == pytest.approx(1.0)
    assert c["S_PO4"] + c["X_FePO4"] + c["X_AlPO4"] == pytest.approx(2.0)


#: Errors planted in the struvite and calcite model's file.
PLANTED = {
    "a calcium pair left out": ("[CaCO3, CaHCO3, CaOH,", "[CaCO3, CaOH,"),
    "struvite of order 2": ("order: 3", "order: 2"),
    "a mistyped calcite solubility": ("pKsp: 8.48 ", "pKsp: 8.84 "),
    "total ammonia for ammonium": ("charge: 1, fraction: ammonia}", "charge: 1}"),
    "a divalent phosphate ion": ("charge: 3, fraction: phosphate}",
                                 "charge: 2, fraction: phosphate}"),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    name = "precipitation_struvite_calcite"
    text = (Path(aquakin.__file__).parent / "models" / f"{name}.yaml").read_text()
    old, new = PLANTED[plant]
    assert text.count(old) == 1
    failures = 0
    for c, pH in STATES[name]:
        try:
            check(name, c, pH, text=text.replace(old, new), tmp_path=tmp_path)
        except AssertionError:
            failures += 1
    assert failures > 0, f"the planted {plant} passed the comparison"
