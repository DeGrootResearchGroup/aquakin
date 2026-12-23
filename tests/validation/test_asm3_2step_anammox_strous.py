"""Validation: the stoichiometry of the shipped ``asm3_2step_anammox`` against
the conversions Strous et al. (1998) measured in their anammox sequencing
batch reactor.

Strous et al. (1998, Tables 2 and 3, p. 593) balanced the nitrogen and carbon
flows over 195 days of the enrichment SBR (32-33 degC, pH 7.0-8.0, anaerobic,
nitrite-limited with surplus ammonium and nitrate; pp. 590 and 593) and report
each compound's measured conversion with its s.d., before the data
reconciliation that gave the published stoichiometry
NH4+ : NO2- : NO3- = 1 : 1.32 : 0.26. The shipped yield and nitrate fraction
were taken from that reconciled stoichiometry, so this check is partly
circular; what it adds is that the model, run as a batch, converts nitrogen in
the measured proportions within the measurements' own scatter, and that its
biomass yield, written in g COD per g N, matches the measured biomass formed
per mole of ammonium.

The batch is anaerobic at 33 degC with ammonium and nitrate in surplus (as in
the SBR) and run until the nitrite, the limiting substrate, is gone; each ratio
is the change of one compound over the change of ammonium.

References
----------
Strous, M., Heijnen, J.J., Kuenen, J.G. & Jetten, M.S.M. (1998). The
sequencing batch reactor as a powerful tool for the study of slowly growing
anaerobic ammonium-oxidizing microorganisms. Applied Microbiology and
Biotechnology 50(5), 589-596.
"""

import math

import jax.numpy as jnp
import pytest

import aquakin

pytestmark = pytest.mark.validation

#: Strous et al. (1998), Table 3 (p. 593), "Conversion" column: the measured
#: conversion of each compound (mmol/h; N2 in mmol N2/h, biomass in C-mmol/h)
#: and its s.d., before reconciliation.
TABLE_3 = {
    "NH4": (18.5, 1.0),
    "NO2": (22.4, 0.7),
    "NO3": (4.7, 0.3),
    "N2": (18.1, 0.7),
    "biomass": (1.1, 0.15),
}

#: g COD per C-mol of anammox biomass CH2O0.5N0.15 (the formula in the
#: stoichiometry, p. 593): degree of reduction 4 + 2 - 2(0.5) - 3(0.15) = 4.55
#: electron-mol per C-mol (N as ammonium), at 8 g O2 per electron-mol.
COD_PER_CMOL = 4.55 * 8.0
N_MOLAR_MASS = 14.0


def measured_ratio(numerator, n_atoms=1.0):
    """A conversion over the ammonium conversion, and its s.d. propagated from
    the two measurements' relative s.d. (independent measurements)."""
    value, sd = TABLE_3[numerator]
    nh4, nh4_sd = TABLE_3["NH4"]
    ratio = n_atoms * value / nh4
    return ratio, ratio * math.hypot(sd / value, nh4_sd / nh4)


def batch_conversions(model):
    """The conversions over an anaerobic, nitrite-limited batch of ``model``
    at 33 degC: ammonium and nitrate start 5 mM above what the run uses
    (Strous's "5 mM surplus", p. 593), and the run ends with the nitrite gone.
    Returns each compound's change, nitrogen species in mol N/m3 and the
    biomass in C-mol/m3."""
    reactor = aquakin.BatchReactor(
        model,
        aquakin.SpatialConditions.uniform(T=306.15),
        settings=aquakin.SolverSettings(rtol=1e-9),
    )
    zero = dict.fromkeys(model.species, 0.0)
    no2_start = 50.0  # g N/m3, the limiting substrate
    C0 = model.concentrations(
        {
            **zero,
            "SALK": 0.01,
            "SNH4": no2_start / 1.32 + 70.0,
            "SNO2": no2_start,
            "SNO3": 70.0,
            "XAMX": 200.0,
        }
    )
    sol = reactor.solve(C0, (0.0, 3.0), t_eval=jnp.linspace(0.0, 3.0, 31))
    # The nitrite is consumed (to well below a percent of the start).
    assert float(sol.C_named("SNO2")[-1]) < 1e-3 * no2_start

    def change(name):
        return float(sol.C_named(name)[-1] - sol.C_named(name)[0])

    return {
        "NH4": -change("SNH4") / N_MOLAR_MASS,
        "NO2": -change("SNO2") / N_MOLAR_MASS,
        "NO3": change("SNO3") / N_MOLAR_MASS,
        "N2": change("SN2") / N_MOLAR_MASS,  # mol N, so mol N2 x 2
        "biomass": change("XAMX") / COD_PER_CMOL,
    }


@pytest.fixture(scope="module")
def shipped_conversions():
    """The batch conversions of the shipped model."""
    return batch_conversions(aquakin.load_model("asm3_2step_anammox"))


#: The ratios compared, each a compound over ammonium, with the atoms of N per
#: unit of the compound as Table 3 counts it.
RATIOS = [
    ("NO2", 1.0),
    ("NO3", 1.0),
    ("N2", 2.0),  # the table gives mmol N2/h; the model's N2 is in g N
    ("biomass", 1.0),
]


@pytest.mark.parametrize(("compound", "n_atoms"), RATIOS)
@pytest.mark.validates("asm3_2step_anammox", source="Strous et al. 1998, Table 3", against="source_data", parameters="shipped")
def test_conversion_ratio_matches_table_3(shipped_conversions, compound, n_atoms):
    """Each modelled conversion per mole of ammonium is within two s.d. of the
    measured ratio (Table 3, before reconciliation): nitrite consumed
    1.21 +/- 0.08, nitrate formed 0.254 +/- 0.021, nitrogen gas formed
    1.96 +/- 0.13 mol N, biomass formed 0.060 +/- 0.009 C-mol. The shipped
    nitrite ratio, 1.33, is the reconciled one and sits 1.6 s.d. above the
    measured mean."""
    measured, sd = measured_ratio(compound, n_atoms)
    modelled = shipped_conversions[compound] / shipped_conversions["NH4"]
    assert abs(modelled - measured) <= 2.0 * sd
