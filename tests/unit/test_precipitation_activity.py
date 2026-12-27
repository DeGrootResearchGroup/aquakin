"""Free-ion activities of the precipitation engines with an activity model on.

An acid/base system obeys mass action in activities and mass balance in
concentrations, so with Davies or Debye-Hückel coefficients the free CO3^2- and
PO4^3- activities are not ``gamma * total * fraction(a_H, K)`` with the
thermodynamic ``K`` (that fraction is a concentration fraction only when every
``gamma`` is 1). Each test computes the activities independently, from the mass
action law written in activities and the mass balance in concentrations, and
compares the saturation index the engine reports:

* the kinetic engine on the shipped struvite + calcite model without its ion
  pairs (the speciation the pairing is built on; ``test_ion_pairs.py`` checks
  the pairs); and
* the equilibrium engine, whose projected state must sit exactly on the
  calcite solubility.
"""

from importlib.resources import files

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from aquakin.core.ph_solver import debye_huckel_A, equilibrium_constants
from aquakin.core.precipitation import _FRACTIONS, mineral_ionic_strength
from aquakin.core.precipitation_equilibrium import build_precipitation_equilibrium_derived_fn
from aquakin.core.precipitation_plan import plan_precipitation
from aquakin.schema.model_spec import PrecipitationSpec

_MODEL = "precipitation_struvite_calcite"


@pytest.fixture(scope="module")
def net(struvite_calcite_unpaired):
    return struvite_calcite_unpaired


def _davies_gamma(z, I, A):
    sqrt_I = np.sqrt(I)
    return 10.0 ** (-A * z * z * (sqrt_I / (1.0 + sqrt_I) - 0.3 * I))


def _activities(c, pH, T, I):
    """Free Mg/Ca (fully free), NH4+, PO4^3- and CO3^2- activities (mol/L) from
    totals ``c`` (mol/L): mass action in activities, ``a_H = 10^-pH``, and each
    system's mass balance in concentrations (``[X] = a_X / gamma_X``)."""
    K = {k: float(v) for k, v in equilibrium_constants(T).items()}
    A = float(debye_huckel_A(T))
    g1, g2, g3 = (_davies_gamma(z, I, A) for z in (1, 2, 3))
    aH = 10.0**-pH
    k1, k2 = K["co3_1"], K["co3_2"]
    # C_T = [H2CO3] + [HCO3-] + [CO3--] with a_HCO3 = a_H a_CO3 / K2, etc.
    a_co3 = c["S_IC"] / (aH**2 / (k1 * k2) + aH / (k2 * g1) + 1.0 / g2)
    p1, p2, p3 = K["po4_1"], K["po4_2"], K["po4_3"]
    a_po4 = c["S_PO4"] / (
        aH**3 / (p1 * p2 * p3) + aH**2 / (p2 * p3 * g1) + aH / (p3 * g2) + 1.0 / g3
    )
    a_nh4 = c["S_NH"] / (1.0 / g1 + K["nh"] / aH)
    return {
        "Mg": g2 * c["S_Mg"],
        "Ca": g2 * c["S_Ca"],
        "NH4": a_nh4,
        "PO4": a_po4,
        "CO3": a_co3,
    }


def test_kinetic_saturation_indices_use_activity_consistent_speciation(net):
    """At the model's default state the engine's SI equals ``log10(IAP/Ksp)``
    from the independent speciation, at the engine's own ionic strength."""
    C = net.default_concentrations()
    cf = net.default_conditions().fields
    T, pH = float(cf["T"][0]), float(cf["pH"][0])
    # The ionic strength the engine builds (background + mineral ions); it is
    # the input both sides share, so the comparison isolates the speciation.
    block = PrecipitationSpec.model_validate(_block()).model_dump()
    ions = plan_precipitation(block, net.species_index).ionic_strength_ions
    I = float(mineral_ionic_strength(C, 10.0**-pH, equilibrium_constants(T), ions, 0.1))
    c = {n: float(C[i]) / 1000.0 for n, i in net.species_index.items()}
    a = _activities(c, pH, T, I)
    si_struvite = np.log10(a["Mg"] * a["NH4"] * a["PO4"]) + 13.26
    si_calcite = np.log10(a["Ca"] * a["CO3"]) + 8.48
    d = net.derived_condition_fn(C, net.default_parameters(), cf, 0)
    # The values the issue reported for this state, from the same speciation.
    assert si_struvite == pytest.approx(1.7132, abs=1e-4)
    assert si_calcite == pytest.approx(1.7000, abs=1e-4)
    assert float(d["SI_struvite"]) == pytest.approx(si_struvite, rel=1e-10)
    assert float(d["SI_calcite"]) == pytest.approx(si_calcite, rel=1e-10)


def _block():
    """The shipped model's block without its ion pairs (see the module docstring)."""
    block = yaml.safe_load((files("aquakin.models") / f"{_MODEL}.yaml").read_text())[
        "precipitation"
    ]
    block.pop("ion_pairs")
    return block


def test_equilibrium_projection_sits_on_the_activity_consistent_solubility(net):
    """Calcite solved as an equilibrium mineral at a fixed ionic strength: the
    projected dissolved Ca and carbonate give ``IAP = Ksp`` in the independent
    speciation."""
    block = _block()
    calcite = {
        k: v for k, v in block["minerals"][1].items() if k not in ("order", "rate_constant")
    }
    block = {
        **block,
        "ionic_strength_field": "I_aq",
        "minerals": [{**calcite, "mode": "equilibrium"}],
    }
    plan = plan_precipitation(
        PrecipitationSpec.model_validate(block).model_dump(), net.species_index
    )
    _derived, _produced, _required, project = build_precipitation_equilibrium_derived_fn(plan)
    T, pH, I = 308.15, 7.8, 0.15
    cond = {"T": jnp.array([T]), "pH": jnp.array([pH]), "I_aq": jnp.array([I])}
    C0 = net.default_concentrations()
    C = project(C0, cond, 0)
    idx = net.species_index
    assert float(C[idx["X_calcite"]]) > float(C0[idx["X_calcite"]])  # it precipitated
    c = {n: float(C[i]) / 1000.0 for n, i in idx.items()}
    a = _activities(c, pH, T, I)
    assert np.log10(a["Ca"] * a["CO3"]) + 8.48 == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("pH", [2.0, 6.5, 8.0, 11.0, 14.5])
def test_each_free_ion_fraction_follows_from_mass_action(pH):
    """Each acid's forms are built up from the fully protonated one, a
    dissociation at a time (``[A] = K [HA] / [H+]``); the share of each ion in
    their sum is its fraction, on both sides of every pKa."""
    K = {k: float(v) for k, v in equilibrium_constants(298.15).items()}
    h = 10.0**-pH
    systems = {
        ("co3_1", "co3_2"): (None, "bicarbonate", "carbonate"),
        ("po4_1", "po4_2", "po4_3"): (None, "dihydrogen_phosphate", "hydrogen_phosphate", "phosphate"),
        ("s_1", "s_2"): (None, None, "sulfide"),
        ("nh",): ("ammonia", None),
    }
    checked = set()
    for constants, ions in systems.items():
        forms = [1.0]
        for name in constants:
            forms.append(forms[-1] * K[name] / h)
        for ion, form in zip(ions, forms, strict=True):
            if ion is not None:
                assert float(_FRACTIONS[ion](h, K)) == pytest.approx(form / sum(forms), rel=1e-12, abs=0), ion
                checked.add(ion)
    assert checked == set(_FRACTIONS)


@pytest.mark.parametrize("fraction", sorted(_FRACTIONS))
def test_activity_per_total_without_an_activity_model_is_the_plain_fraction(fraction):
    """With ``model == "none"`` every gamma is 1: the activity per total is the
    thermodynamic fraction itself, bit for bit."""
    # Imported here so the regression tests above fail on their values, not on
    # this import, against an engine without the shared function.
    from aquakin.core.precipitation import activity_per_total

    K = equilibrium_constants(298.15)
    h = 10.0**-7.3
    per_total = activity_per_total(h, K, 0.0, 0.0, "none")
    assert float(per_total(4.0, fraction)) == float(_FRACTIONS[fraction](h, K))
    assert float(per_total(4.0, None)) == 1.0
