"""The rules of the Haarlem uptake test (``tests/validation/haarlem_uptake.py``) on
made-up batches: the simulator recovers the affinity a batch was made with, and
the rules judge as they are written."""

from __future__ import annotations

import numpy as np
import pytest

from tests.validation import haarlem_uptake as rules
from tests.validation import haarlem_uptake_data as haarlem
from tests.validation import plantwide_full_scale as fs
from tests.validation import rieger_uptake as rieger
from tests.validation.full_scale_diagnosis import level_variant

CENTRAL = (rules.POLY_P[1], rules.PHA[1], rules.PAO_SHARE[1])


def batch(phosphate, error=0.5, hours=None, replicated=False, acceptor="aerobic"):
    phosphate = np.asarray(phosphate, dtype=float)
    hours = np.linspace(0.0, 2.0, phosphate.size) if hours is None else np.asarray(hours)
    return rules.Batch(acceptor, hours, phosphate, np.full(phosphate.size, error), replicated)


@pytest.fixture(scope="module")
def simulate(tmp_path_factory):
    return rules.Simulator(level_variant(fs.OWN_ORGANIC_P, tmp_path_factory.mktemp("haarlem")))


@pytest.mark.parametrize("acceptor", ["anoxic", pytest.param("aerobic", marks=pytest.mark.slow)])
def test_a_batch_made_with_one_affinity_is_fitted_by_it_alone(simulate, acceptor):
    """A batch made at 3.1: 3.1 gives it back and is consistent, its factor
    recovered; 0.31 predicts phosphate gone too soon. The solids are held at the
    first guess's, since the made-up decline sets them."""
    guess = batch(np.linspace(40.0, 0.0, 13), acceptor=acceptor)
    made = simulate(guess, 3.1, 0.08, CENTRAL)
    assert made[0] == pytest.approx(40.0)
    truth = batch(made, error=0.3, acceptor=acceptor)
    solids = rules.volatile_solids(truth)
    share = CENTRAL[2] * rules.volatile_solids(guess) / solids
    start = (*CENTRAL[:2], share)
    factor, predicted = rules.fitted(simulate, truth, 3.1, start)
    assert factor == pytest.approx(0.08, rel=0.02)
    np.testing.assert_allclose(predicted, made, atol=0.05)
    assert rules.classify(truth, predicted) == "consistent"
    _, other = rules.fitted(simulate, truth, 0.31, start)
    low = rules.low_points(truth)
    assert np.all(other[low] < made[low])


def test_the_points_judged_stop_where_phosphate_is_gone():
    b = batch([30, 20, 12, 9, 4, 2, 0.4, 0.1, 0.0])
    assert list(np.flatnonzero(rules.judged_points(b))) == [3, 4, 5, 6]
    assert list(np.flatnonzero(rules.low_points(b))) == [4, 5, 6]


def test_a_batch_judges_only_with_enough_points_that_tell_the_candidates_apart():
    b = batch([30, 20, 12, 9, 4, 2, 0.4])
    near, far = np.asarray(b.phosphate), np.asarray(b.phosphate) + 1.1
    assert rules.can_judge(b, {(0.31, "s"): near, (3.1, "s"): far})
    assert not rules.can_judge(b, {(0.31, "s"): near, (3.1, "s"): near + 0.9})
    assert not rules.can_judge(b, {(0.31, "s"): near, (3.1, "s"): far, (0.31, "t"): near, (3.1, "t"): near})
    few_low, few_high = batch([30, 20, 12, 9, 4, 2]), batch([30, 9, 8, 4, 2, 0.4])
    for few in (few_low, few_high):
        shifted = {(0.31, "s"): few.phosphate, (3.1, "s"): few.phosphate + 5.0}
        assert not rules.can_judge(few, shifted)


def test_an_unreplicated_batch_rejects_only_with_the_error_doubled():
    measured = np.array([30.0, 20.0, 12.0, 9.0, 4.0, 2.0, 0.4])
    off = lambda n: measured + 0.5 * n
    assert rules.classify(batch(measured), off(1.9)) == "consistent"
    assert rules.classify(batch(measured, replicated=True), off(3.1)) == "rejected"
    assert rules.classify(batch(measured), off(3.1)) == "unclear"
    assert rules.classify(batch(measured), off(6.1)) == "rejected"


@pytest.mark.parametrize(
    ("low", "own", "high", "outcome"),
    [
        (["rejected"] * 2, ["rejected"] * 2, ["consistent"] * 2, "3.1 supported"),
        (["consistent"] * 2, ["consistent"] * 2, ["rejected"] * 2, "0.2 or 0.31, not 3.1"),
        (["rejected"] * 2, ["consistent"] * 2, ["rejected"] * 2, "0.31 supported"),
        (["rejected"] * 2, ["rejected", "unclear"], ["consistent"] * 2, "no conclusion"),
        ([], [], [], "undetermined"),
    ],
)
def test_a_conclusion_must_hold_in_every_batch_and_start(low, own, high, outcome):
    assert rules.conclusion({0.2: low, 0.31: own, 3.1: high}) == outcome


@pytest.mark.parametrize("measured", [haarlem.ANOXIC, rieger.AEROBIC, rieger.ANOXIC])
def test_three_of_the_four_measured_batches_have_too_few_low_points_to_judge(measured):
    """None has a point below 5 g P/m3, so no prediction could let it judge."""
    assert np.sum(measured.phosphate >= rules.FIT_ABOVE) >= 3
    assert np.sum(rules.low_points(measured)) == 0
    assert not rules.can_judge(measured, {})


@pytest.mark.slow
def test_haarlem_s_aerobic_batch_does_not_tell_the_candidates_apart(simulate):
    """It has the points, but at this start (one is enough) the predictions for 0.31
    and 3.1, each at its fitted factor, differ by more than twice the error at one low
    point, not two. No start of the 27 had two."""
    measured, start = haarlem.AEROBIC, (0.09, 0.15, 0.30)
    assert rules.can_judge(measured, {})  # enough points
    predictions = {
        (0.31, start): simulate(measured, 0.31, 0.0075, start),
        (3.1, start): simulate(measured, 3.1, 0.0091, start),
    }
    low = rules.low_points(measured)
    apart = np.abs(predictions[0.31, start] - predictions[3.1, start])[low]
    np.testing.assert_allclose(apart, [0.82, 1.44, 1.50, 0.88], atol=0.1)
    assert not rules.can_judge(measured, predictions)
