"""``adm1`` at shorter retention times: the laboratory digesters of Izzett et al.
(1992), as printed in Soetemann et al. (2005), Table 6.

Four constants were fitted at retention times of 20, 15 and 12 d and the
digesters at 10 and 7 d predicted, by a protocol committed before the first run
(``.claude/notes/adm1-izzett-protocol.md``). The predictions, in
``izzett_predictions.json``, were committed before the results at 10 and 7 d were
opened. **Verdict by the protocol: misses.** Outcome of each group, with the
trivial rule (nothing changes from the fitted retention times) beside it:

==================  =====================  =====================  ==============
Quantity            adm1, 10 / 7 d         trivial, 10 / 7 d      bar
==================  =====================  =====================  ==============
effluent COD        -9.8 / **-13.1 %**     -7.8 / **-14.9 %**     10 %
methane             -6.2 / -3.2 %          +5.2 / **+12.8 %**     10 %
effluent VFA        **104 / 164**          26 / 26 mg COD/L       x2 or 50 mg/L
(measured)          28 / 50                28 / 50
ammonium            +8.1 / **-24.0 %**     +5.6 / **-17.3 %**     10 %, no test
pH                  **-0.21 / -0.30**      +0.05 / +0.04          0.15
alkalinity          +5.9 / -2.4 %          +4.8 / +8.6 %          15 %
==================  =====================  =====================  ==============

Outside the bar in bold. COD with methane, VFA, and pH with alkalinity count and
all three miss; ammonium was no test, since adm1 predicted nearly what the
trivial rule does. The tests here assert the quantities inside their bars, the
recorded verdict, and that the committed predictions are what the model gives.

``K_S_ac`` ends on its lower bound and the hydrolysis rate is not identified (it
trades off with the biodegradable share), so the fit is not a source of values
for either. The VFA and pH misses are as large at the fitted retention times:
they are not failures of extrapolation.
"""

import json
from pathlib import Path

import jax.numpy as jnp
import pytest

from tests.validation import izzett_digester as izzett
from tests.validation import izzett_reference as ref

pytestmark = pytest.mark.validation

PREDICTIONS = json.loads(Path(__file__).with_name("izzett_predictions.json").read_text())


def _by_day(run):
    return {int(days): values for days, values in PREDICTIONS[run].items()}


@pytest.fixture(scope="module")
def central():
    return _by_day("central")


@pytest.mark.parametrize("days", sorted(ref.FEED))
def test_feed_has_the_printed_ph_nitrogen_and_cod(days):
    """The feed state gives back the printed analyses: pH through the model's own
    charge balance, and COD and Kjeldahl nitrogen through its composition."""
    fitted, printed = PREDICTIONS["fitted"], ref.FEED[days]
    C, added_N = izzett.feed(days, fitted["fd"], fitted["N_I"])
    adm1 = izzett.model()
    index = adm1.species_index
    pH = float(izzett.unit().operating_pH(jnp.asarray(C), adm1.default_parameters()))
    assert pH == pytest.approx(printed["pH"], abs=1e-6)
    assert izzett.alkalinity(C[index["S_IC"]], pH) == pytest.approx(printed["alk"], rel=1e-6)
    solids = ("X_ch", "X_pr", "X_li", "X_I")
    assert C[index["S_ac"]] + sum(C[index[s]] for s in solids) == pytest.approx(printed["COD"])
    nitrogen = (
        14_000.0 * C[index["S_IN"]]
        + 98.0 * C[index["X_pr"]]
        + 1000.0 * fitted["N_I"] * C[index["X_I"]]
    )
    assert nitrogen == pytest.approx(printed["TKN"])
    assert added_N == 0.0


@pytest.mark.parametrize("days", sorted(ref.FEED))
def test_model_still_gives_the_committed_predictions(days, central):
    """At the fitted constants the steady state is the one committed before
    scoring (to the six digits recorded; 1e-4 allows for the solver)."""
    now = izzett.steady(days, **PREDICTIONS["fitted"])
    assert now["drift"] < 1e-9
    for quantity in ("COD", "CH4", "VFA", "FSA", "pH", "alk"):
        assert now[quantity] == pytest.approx(central[days][quantity], rel=1e-4), quantity


def test_verdict_is_a_miss_in_every_group_that_counts(central):
    """The protocol's verdict and what it rests on, quantity by quantity."""
    groups, quantities, verdict = izzett.score(central, _by_day("trivial"))
    assert groups == {
        "COD and methane": False,
        "VFA": False,
        "ammonium": None,
        "pH and alkalinity": False,
    }
    assert verdict == "misses"
    assert {q for q, outcome in quantities.items() if outcome["pass"]} == {"CH4", "alk"}


@pytest.mark.parametrize("days", ref.TEST_DAYS)
def test_methane_and_alkalinity_are_inside_their_bars(days, central):
    """The two quantities adm1 predicts, against the measurements: methane
    within 10 % and alkalinity within 15 %."""
    measured = izzett.measured(days)
    assert central[days]["CH4"] == pytest.approx(measured["CH4"], rel=0.10)
    assert central[days]["alk"] == pytest.approx(measured["alk"], rel=0.15)


@pytest.mark.parametrize("days", sorted(ref.FEED))
def test_shipped_defaults_acidify_on_this_hand_built_feed(days):
    """With the shipped ``N_I`` the inerts take the feed's organic nitrogen, so
    protein, ammonium and alkalinity are short and the digester sours. It is
    reported, not scored: the real digesters ran at pH 7.1-7.2."""
    now = izzett.steady(days, **izzett.SHIPPED)
    assert now["pH"] < 4.5
    assert now["CH4"] < 1e-6
    assert izzett.measured(days)["pH"] > 7.0
