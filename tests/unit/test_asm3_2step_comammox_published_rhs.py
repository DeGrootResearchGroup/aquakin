"""``asm3_2step_comammox`` against its published sources (#1739).

The model is ``asm3_2step`` plus a complete-nitrifier biomass. Its inherited
processes are compared with the Kaelin et al. (2009) transcription to
round-off. Kits et al. (2017) publish no process matrix or rate expression
for comammox, only its affinities: the one the model takes from them, the
total-ammonium half-saturation, is checked against their measured range. The
comammox growth rate, decay, oxygen affinity and yield are the model's own
choices (its parameters' comments) and have no published value to verify.
"""

import pytest

import aquakin
from tests.helpers import default_param
from tests.published import asm3_2step as kaelin
from tests.published.asm3_2step_model import ASM3_2STEP, STATES
from tests.published_rhs import Correspondence, compare, idle_processes

COMAMMOX = (
    "Complete_nitrification_by_XCMX",
    "Aerobic_endogenous_respiration_of_XCMX",
    "Anoxic_endogenous_respiration_of_XCMX",
)

#: Kits et al. (2017): K_m(app) of N. inopinata for total ammonium, 0.65 to
#: 1.1 uM over two techniques, in g N/m3 (14 g N/mol).
KITS_K_NH4 = (0.65e-6 * 14.0e3, 1.1e-6 * 14.0e3)


MODEL = "asm3_2step_comammox"


def test_the_comammox_processes_are_named_as_listed():
    model = aquakin.load_model(MODEL)
    assert set(COMAMMOX) <= set(model.reaction_names)


@pytest.mark.verifies(
    "asm3_2step_comammox",
    source="Kaelin et al. 2009 (inherited processes) and Kits et al. 2017 (affinity)",
    against="published_equations",
    scope="partial: the comammox growth rate, decay, oxygen affinity and yield, which have no published value",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_the_inherited_processes_are_kaelins(T, state, scaled):
    """The two-step ASM3 processes are Kaelin et al. (2009)'s, unchanged by
    the extension."""
    model = aquakin.load_model(MODEL)
    corr = Correspondence(**{
        **ASM3_2STEP.__dict__,
        "options": {**ASM3_2STEP.options, "mu_NOB": default_param(model, "muNOB")},
        "extra": COMAMMOX,
    })
    compare(model, kaelin, corr, STATES[state], T, scaled)


def test_the_ammonium_affinity_is_kits():
    model = aquakin.load_model(MODEL)
    low, high = KITS_K_NH4
    assert low <= default_param(model, "K_NH4_CMX") <= high


def test_every_inherited_process_runs_in_some_state():
    """A process with a zero rate in every state is compared only as 0 = 0."""
    model = aquakin.load_model(MODEL)
    corr = Correspondence(**{
        **ASM3_2STEP.__dict__,
        "options": {**ASM3_2STEP.options, "mu_NOB": default_param(model, "muNOB")},
        "extra": COMAMMOX,
    })
    assert not idle_processes(kaelin, corr, STATES)
