"""The ion-pair library's constants against the MINTEQ database.

``ION_PAIRS`` takes its constants from two papers. The values here are typed
from another source, ``minteq.v4.dat`` as distributed with PHREEQC (USGS), which
takes them from the NIST critically selected constants. It writes every complex
as formed from the metal, the *fully deprotonated* ligand and protons, or from
the metal and water with protons released:

    Ca+2 + H+ + PO4-3 = CaHPO4      log K 15.035, dH  -3 kJ/mol
         H+ + PO4-3 = HPO4-2        log K 12.375, dH -15 kJ/mol

so the pair's own reaction, ``Ca+2 + HPO4-2 = CaHPO4``, is the first less the
second, in ``log K`` and in enthalpy alike: 2.66 and +12 kJ/mol. Adding the
enthalpies instead gives -18, a pair that weakens on warming where it should
strengthen.
"""

import pytest

from aquakin.core.ion_pairs import ION_PAIRS

# The ligand (or hydroxide) step each complex's reaction is written with:
# (log K, dH in kJ/mol) of H+ + CO3 = HCO3, H+ + PO4 = HPO4, 2 H+ + PO4 = H2PO4,
# and H2O = OH- + H+. A fraction that is not here is the deprotonated ligand.
LIGAND_STEP = {
    "bicarbonate": (10.329, -14.6),
    "hydrogen_phosphate": (12.375, -15.0),
    "dihydrogen_phosphate": (19.573, -18.0),
    "hydroxide": (-13.997, 55.81),
}
# (log K, dH in kJ/mol) of each complex's reaction as the database writes it.
OVERALL = {
    "CaCO3": (3.2, 16.0),
    "CaHCO3": (11.599, 5.4),
    "CaOH": (-12.697, 64.11),
    "CaHPO4": (15.035, -3.0),
    "CaH2PO4": (20.923, -6.0),
    "CaPO4": (6.46, 12.9704),
    "MgPO4": (4.654, 12.9704),
    "MgHPO4": (15.175, -3.0),
    "MgH2PO4": (21.2561, -4.6861),
    "MgOH": (-11.397, 67.81),
}
CALCIUM = [name for name in OVERALL if name.startswith("Ca")]


def _pair_reaction(name):
    """``(log K, dH in J/mol)`` of the pair formed from the ion it is built on."""
    log_K, dH = OVERALL[name]
    step_log_K, step_dH = LIGAND_STEP.get(ION_PAIRS[name].ligand_fraction, (0.0, 0.0))
    return log_K - step_log_K, 1000.0 * (dH - step_dH)


def test_every_library_pair_is_checked():
    assert set(OVERALL) == set(ION_PAIRS)


@pytest.mark.parametrize("name", CALCIUM)
def test_calcium_log_K_is_the_database_value(name):
    """Both come from NIST, so they agree to the last digit the library keeps."""
    assert ION_PAIRS[name].log_K == pytest.approx(_pair_reaction(name)[0], abs=0.0051)


@pytest.mark.parametrize("name", CALCIUM)
def test_calcium_enthalpy_is_the_database_value(name):
    """In sign and size, to the 0.1 kJ/mol the values are given to."""
    assert ION_PAIRS[name].dH == pytest.approx(_pair_reaction(name)[1], abs=100.0)


@pytest.mark.parametrize("name", ["MgPO4", "MgHPO4", "MgOH"])
def test_magnesium_log_K_agrees_between_sources(name):
    """Ohlinger et al.'s (1998, Table 1) magnesium constants are older
    measurements: they agree with NIST within 0.15 log units. MgH2PO4 does not
    (0.45 against 1.68) and is left to the next test."""
    assert ION_PAIRS[name].log_K == pytest.approx(_pair_reaction(name)[0], abs=0.15)


def test_mgh2po4_is_ohlingers_value():
    """0.45 as Table 1 prints it, from Morel and Hering (1993); NIST's is 1.68."""
    assert ION_PAIRS["MgH2PO4"].log_K == 0.45
    assert _pair_reaction("MgH2PO4")[0] == pytest.approx(1.683, abs=1e-3)


@pytest.mark.parametrize("name", [name for name in OVERALL if name.startswith("Mg")])
def test_magnesium_pairs_are_not_temperature_corrected(name):
    """Their source gives no enthalpy, and the library says so rather than
    borrowing one."""
    assert ION_PAIRS[name].dH == 0.0
    assert "not temperature-corrected" in ION_PAIRS[name].source
