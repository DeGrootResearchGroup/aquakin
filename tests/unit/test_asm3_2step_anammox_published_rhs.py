"""``asm3_2step_anammox`` against its published equations (#1739).

The model is ``asm3_2step`` plus an anammox biomass. Its inherited processes
are compared with the Kaelin et al. (2009) transcription to round-off. The
anammox growth process has no published rate expression, only constants: its
stoichiometry is compared with Strous et al. (1998)'s, which the paper gives
from data reconciliation to two or three decimals (p. 593):

    1 NH4+ + 1.32 NO2- + 0.066 HCO3- + 0.13 H+
        -> 1.02 N2 + 0.26 NO3- + 0.066 CH2O0.5N0.15 + 2.03 H2O

so the tolerances are those decimals, fixed before the comparison, and the
biomass yield the paper's own +/- 0.01 C-mol/mol. Written from the paper
before reading the anammox processes of the model file.
"""

import math

import numpy as np
import pytest

import aquakin
from tests.helpers import default_param
from tests.published import asm3_2step as kaelin
from tests.published.asm3_2step_model import ASM3_2STEP, STATES
from tests.published_rhs import Correspondence, compare, idle_processes

ANAMMOX = (
    "Anammox_growth",
    "Aerobic_endogenous_respiration_of_XAMX",
    "Anoxic_endogenous_respiration_of_XAMX",
)

#: Strous et al. (1998)'s reconciled stoichiometry, per mol of ammonium.
STROUS = {"NO2": 1.32, "NO3": 0.26, "N2": 1.02, "biomass_C": 0.066}

#: Degree of reduction of CH2O0.5N0.15 with N as ammonium: electrons per
#: C-mol, 8 g COD each.
GAMMA = 4 + 2 * 1 - 2 * 0.5 - 3 * 0.15


MODEL = "asm3_2step_anammox"


@pytest.mark.verifies(
    "asm3_2step_anammox",
    source="Kaelin et al. 2009 (inherited processes) and Strous et al. 1998 (stoichiometry)",
    against="published_equations",
    scope="partial: the anammox rate expression, which has no published form; only its stoichiometry and constants",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_the_inherited_processes_are_kaelins(T, state, scaled):
    """The two-step ASM3 processes are Kaelin et al. (2009)'s, unchanged by
    the extension (its anammox processes are checked below)."""
    model = aquakin.load_model(MODEL)
    mu_nob = default_param(model, "muNOB")
    corr = Correspondence(**{
        **ASM3_2STEP.__dict__,
        "options": {**ASM3_2STEP.options, "mu_NOB": mu_nob},
        "extra": ANAMMOX,
    })
    compare(model, kaelin, corr, STATES[state], T, scaled)


def _growth_per_mol_ammonium(model, params=None):
    """The anammox growth process's coefficients per mol of ammonium
    consumed (nitrogen species in mol N, biomass in g COD)."""
    params = model.default_parameters() if params is None else params
    S = np.asarray(model.compute_stoich(params))
    row = S[model.reaction_names.index("Anammox_growth")]
    per = {s: row[model.species.index(s)] for s in ("SNH4", "SNO2", "SNO3", "SN2", "XAMX")}
    mol_nh4 = -per["SNH4"] / 14.0
    return {s: v / mol_nh4 for s, v in per.items()}


def test_anammox_growth_has_strous_stoichiometry():
    """Nitrite, nitrate and N2 per mol of ammonium to Strous's printed
    decimals (N2 as N: twice the 1.02 mol of N2)."""
    model = aquakin.load_model(MODEL)
    got = _growth_per_mol_ammonium(model)
    assert -got["SNO2"] / 14.0 == pytest.approx(STROUS["NO2"], abs=0.015)
    assert got["SNO3"] / 14.0 == pytest.approx(STROUS["NO3"], abs=0.005)
    assert got["SN2"] / 14.0 / 2.0 == pytest.approx(STROUS["N2"], abs=0.015)


def test_anammox_yield_is_within_strous_uncertainty():
    """The biomass made per mol of ammonium is Strous's 0.066 +/- 0.01
    C-mol of CH2O0.5N0.15, in g COD through its degree of reduction."""
    model = aquakin.load_model(MODEL)
    biomass_c = _growth_per_mol_ammonium(model)["XAMX"] / (8.0 * GAMMA)
    assert biomass_c == pytest.approx(STROUS["biomass_C"], abs=0.01)


def test_anammox_growth_rate_and_temperature_are_strous():
    """mu_max is Strous's 0.0027 1/h at the reactor's 33 degC, and its
    temperature factor the 70 kJ/mol activation energy of Strous et al.
    (1999), exp(Ea / (R T^2)) at 20 degC."""
    model = aquakin.load_model(MODEL)
    assert default_param(model, "mu_AMX") == pytest.approx(0.0027 * 24.0, abs=0.0005)
    T = {"T": np.asarray([306.15])}
    C = model.concentrations(dict.fromkeys(model.species, 1.0))
    rate_33 = float(np.asarray(model.rates(C, model.default_parameters(), T, 0))[
        model.reaction_names.index("Anammox_growth")])
    T23 = {"T": np.asarray([296.15])}
    rate_23 = float(np.asarray(model.rates(C, model.default_parameters(), T23, 0))[
        model.reaction_names.index("Anammox_growth")])
    theta = math.exp(70000.0 / (8.314 * 293.15**2))
    assert rate_33 / rate_23 == pytest.approx(theta**10, rel=1e-3)


@pytest.mark.parametrize(("name", "value"), [("Y_AMX", 0.2), ("f_NO3_AMX", 0.3)])
def test_the_strous_checks_refuse_another_yield_or_nitrate_share(name, value):
    """A yield of 0.2 g COD/g N or a nitrate share of 0.3 falls outside
    Strous's decimals: the checks above can fail."""
    model = aquakin.load_model(MODEL)
    params = model.parameter_values({name: value})
    got = _growth_per_mol_ammonium(model, params)
    within = (
        abs(-got["SNO2"] / 14.0 - STROUS["NO2"]) <= 0.015
        and abs(got["SNO3"] / 14.0 - STROUS["NO3"]) <= 0.005
        and abs(got["SN2"] / 28.0 - STROUS["N2"]) <= 0.015
        and abs(got["XAMX"] / (8.0 * GAMMA) - STROUS["biomass_C"]) <= 0.01
    )
    assert not within


def test_every_inherited_process_runs_in_some_state():
    """A process with a zero rate in every state is compared only as 0 = 0."""
    model = aquakin.load_model(MODEL)
    corr = Correspondence(**{
        **ASM3_2STEP.__dict__,
        "options": {**ASM3_2STEP.options, "mu_NOB": default_param(model, "muNOB")},
        "extra": ANAMMOX,
    })
    assert not idle_processes(kaelin, corr, STATES)
