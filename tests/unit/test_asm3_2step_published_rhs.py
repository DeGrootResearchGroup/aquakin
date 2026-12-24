"""``asm3_2step`` computes Kaelin et al. (2009)'s two-step ASM3 as published:
every process rate, stoichiometric coefficient and dC/dt of
``tests/published/asm3_2step.py``, transcribed from the paper before reading
the model file (#1739).
"""


import pytest

import aquakin
from tests.helpers import default_param
from tests.published import asm3_2step as published
from tests.published.asm3_2step_model import ASM3_2STEP, STATES
from tests.published_rhs import Correspondence, compare, idle_processes, planted_failures


@pytest.fixture(scope="module")
def corr():
    """The correspondence with mu_NOB, which the paper selects differently in
    its two calibration periods, read from the model after checking it lies
    in Table 2's range."""
    mu_nob = default_param(aquakin.load_model("asm3_2step"), "muNOB")
    low, high = published.MU_NOB_RANGE
    assert low <= mu_nob <= high
    return Correspondence(
        **{**ASM3_2STEP.__dict__, "options": {**ASM3_2STEP.options, "mu_NOB": mu_nob}}
    )


@pytest.mark.verifies(
    "asm3_2step",
    source="Kaelin et al. 2009, Tables 2-5",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asm3_2step_computes_the_published_rates_and_right_hand_side(corr, T, state, scaled):
    compare(aquakin.load_model("asm3_2step"), published, corr, STATES[state], T, scaled)


#: Errors planted in the model file that conserve mass: the comparison must
#: catch each, the paper's own p10(a) misprint among them.
PLANTED = {
    "swapped biomass": ("bNOB * M_SO2_H * [XNOB]", "bNOB * M_SO2_H * [XAOB]"),
    "the printed p10(a) ammonium constant": (
        'M_SNH4_AOB:     "monod([SNH4], KAOBNH4)"', 'M_SNH4_AOB:     "monod([SNH4], KHNH4)"'
    ),
    "reduction factor": ("bAOB * etaN_end * M_SNO3", "bAOB * etaH_end_NO3 * M_SNO3"),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, corr, plant):
    """Each planted error fails the comparison somewhere."""
    old, new = PLANTED[plant]
    failures = planted_failures(
        "asm3_2step", old, new, tmp_path, published, corr, STATES, (10.0, 20.0)
    )
    assert failures > 0, f"the planted {plant} passed the comparison"


def test_every_process_runs_in_some_state(corr):
    """A process with a zero rate in every state is compared only as 0 = 0."""
    assert not idle_processes(published, corr, STATES)
