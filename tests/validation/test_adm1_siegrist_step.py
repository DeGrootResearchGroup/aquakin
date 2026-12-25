"""``adm1`` under a step in load: the 28 L laboratory digester of Siegrist et al.
(2002), Fig. 9a, at 35 degC.

Three constants were fitted at retention times of 17.5 and 8.7 d and the days
after the cut to 5.3 d predicted, by a protocol committed before the first run
(``.claude/notes/adm1-siegrist-protocol.md``). The predictions, in
``siegrist_step_predictions.json``, were committed before the points at 5.3 d were
opened. **Verdict by the protocol: partial, missing propionate.** Outcome of each
number over days 37 to 46, with the trivial rule (nothing changes from 8.7 d)
beside it:

==================  ========  ==================  ==================  =====
Quantity            measured  adm1                trivial             bar
==================  ========  ==================  ==================  =====
gas, mean           45.0      43.3 (-3.6 %)       **53.9 (+19.9 %)**  10 %
acetate, mean       137.9     122.8 (x0.89)       **36.1 (x0.26)**    x1.5
acetate, highest    169.2     132.6 (x0.78)       **48.2 (x0.29)**    x1.5
propionate, mean    75.3      **46.5 (x0.62)**    **22.7 (x0.30)**    x1.5
propionate, highest 101.2     **47.8 (x0.47)**    **36.3 (x0.36)**    x1.5
==================  ========  ==================  ==================  =====

Gas in L/d (dry, 25 degC, 1 bar), acids in g COD/m3; outside the bar in bold. All
three groups count. ``adm1`` is nearer the measurement than the trivial rule in
every number, but measured propionate peaks at twice what it predicts.

What the pass does not say: the measured acids climb, peak around days 42 to 44
and fall again (acetate to 99 and propionate to 33 g COD/m3 on day 46), while the
model rises to a level and stays there, so it has the size of the acetate, not
its course. The feed is a constant average, since the paper prints no daily one.
Propionate's bar was not set blind: whoever wrote the protocol knew the authors'
remark that propionate rose more than their own model.
``K_S_ac`` ends on the lower bound of its range, so the fit is not a source of a
value for it.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from tests.validation import siegrist_step as siegrist
from tests.validation import siegrist_step_reference as ref

pytestmark = pytest.mark.validation

PREDICTIONS = json.loads(siegrist.PREDICTIONS.read_text())
CENTRAL, TRIVIAL = PREDICTIONS["central"], PREDICTIONS["trivial"]


@pytest.fixture(scope="module")
def rerun():
    """The digester at the committed constants."""
    return siegrist.run(**PREDICTIONS["fit"]["constants"])


@pytest.fixture(scope="module")
def outcome():
    return siegrist.score(CENTRAL, TRIVIAL, CENTRAL["telling"], ref.TEST_DATA)


def test_feed_has_the_printed_ph_nitrogen_cod_and_acids():
    """The feed state gives back the printed averages, scaled from 40 to 42 g
    COD/L: pH through the model's own charge balance, COD and nitrogen through
    its composition, and the acids per g of the acid."""
    C, inert_N = siegrist.feed(PREDICTIONS["fit"]["constants"]["share"])
    adm1 = siegrist.model()
    value = {name: float(C[i]) for name, i in adm1.species_index.items()}
    pH = float(siegrist.unit().operating_pH(jnp.asarray(C), adm1.default_parameters()))
    assert pH == pytest.approx(6.8, abs=1e-6)
    no_cod = {"S_IC", "S_IN", "S_cat", "S_an"}
    assert sum(v for name, v in value.items() if name not in no_cod) == pytest.approx(42.0)
    assert value["S_ac"] == pytest.approx(1.5 * 1.05 * 1.07)
    assert value["S_pro"] == pytest.approx(0.7 * 1.05 * 1.51)
    ammonium = 14.0 * value["S_IN"]
    assert ammonium == pytest.approx(0.4 * 1.05)
    protein, inert = value["S_aa"] + value["X_pr"], value["S_I"] + value["X_I"]
    assert ammonium + 0.098 * protein + inert_N * inert == pytest.approx(1.6 * 1.05)
    assert inert_N == pytest.approx(CENTRAL["N_I"], rel=1e-4)


def test_model_still_gives_the_committed_predictions(rerun):
    """At the committed constants the run is the one stored before scoring (to
    the six digits recorded; 1e-4 allows for the solver)."""
    for quantity in siegrist.QUANTITIES:
        np.testing.assert_allclose(rerun[quantity], CENTRAL[quantity], rtol=1e-4)
    for name, value in CENTRAL["at_17.5_d"].items():
        assert rerun["at_17.5_d"][name] == pytest.approx(value, rel=1e-4), name


def test_digester_at_17_5_d_is_in_the_printed_range(rerun):
    """The protocol's check of the feed: the paper prints pH 7.0 to 7.3, ammonium
    600 to 900 mg N/L and alkalinity 50 to 70 mM for these digesters."""
    at = rerun["at_17.5_d"]
    assert 7.0 <= at["pH"] <= 7.3
    assert 600.0 <= at["ammonium"] <= 900.0
    assert 50.0 <= at["alkalinity"] <= 70.0


def test_trivial_rule_and_the_groups_that_count_are_the_committed_ones():
    """Both follow from the fitted period's data and the stored prediction alone."""
    assert siegrist.trivial() == pytest.approx(TRIVIAL)
    tells = siegrist.telling(siegrist.over_stretch(CENTRAL), TRIVIAL)
    assert tells == CENTRAL["telling"]
    assert [group for group, names in tells.items() if names] == PREDICTIONS["groups_that_count"]


def test_verdict_is_partial_and_propionate_is_the_miss(outcome):
    """The protocol's verdict and what it rests on, number by number."""
    numbers = outcome["numbers"]
    assert outcome["groups"] == {"gas": True, "acetate": True, "propionate": False}
    assert outcome["verdict"] == "partial"
    assert [n for n, r in numbers.items() if not r["inside"]] == [
        "propionate mean", "propionate highest",
    ]  # fmt: skip
    assert all(r["not_scored"] is None for r in numbers.values())
    assert all(r["nearer"] for r in numbers.values())
    assert not any(r["trivial_inside"] for r in numbers.values())


def _daily(quantity):
    """The measured points at 5.3 d and the stored prediction on the same days."""
    points, series = ref.TEST_DATA[quantity], CENTRAL[quantity]
    assert sorted(points) == list(range(37, 47))
    return (
        np.array([sum(points[d]) / 2.0 for d in range(37, 47)]),
        np.array([series[10 * d] for d in range(37, 47)]),  # a stored value every 0.1 d
    )


def _daily_mean(values):
    """The trapezoid mean of points one day apart."""
    return (values.sum() - (values[0] + values[-1]) / 2.0) / (values.size - 1)


def test_gas_and_acetate_are_inside_their_bars():
    """What adm1 predicts, against the measurements: the mean gas flow within
    10 %, and the mean and highest acetate within a factor of 1.5."""
    measured, predicted = _daily("gas")
    assert _daily_mean(predicted) == pytest.approx(_daily_mean(measured), rel=0.10)
    measured, predicted = _daily("acetate")
    assert 1 / 1.5 <= _daily_mean(predicted) / _daily_mean(measured) <= 1.5
    assert 1 / 1.5 <= predicted.max() / measured.max() <= 1.5
