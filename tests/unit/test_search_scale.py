"""The scale and the start an optimizer's run is given (``calibration/search_scale.py``),
on losses with a closed form, and the restarts of a multistart."""

from types import SimpleNamespace

import numpy as np
import pytest

from aquakin.integrate.calibration import search_scale
from aquakin.integrate.calibration.loss import _data_mean_square
from aquakin.integrate.calibration.multistart import (
    _OptOut,
    _run_multistart,
    attempted,
    minimize_lbfgsb,
    unless_unsolved,
)
from aquakin.integrate.calibration.objective import _ObjectiveBundle
from aquakin.integrate.calibration.search_scale import STAYED, _Coordinates, _place_start, searched

RAW = np.array([True, True])


def _saturating(target, unit=1.0, seen=None):
    """``sum((1 - exp(-x / unit) - (1 - exp(-target)))**2)``: least at ``target * unit``."""
    level = 1.0 - np.exp(-np.asarray(target))

    def evaluate(x):
        if seen is not None:
            seen.append(np.array(x))
        gone = np.exp(-np.asarray(x) / unit)
        misfit = 1.0 - gone - level
        return float(misfit @ misfit), 2.0 * misfit * gone / unit

    return evaluate


def _search(evaluate, x, raw=RAW, bounds=(None, None)):
    def run(coords, x0):
        return minimize_lbfgsb(evaluate, coords, x0, gtol=1e-8)

    return searched(run, unless_unsolved(evaluate), raw, np.asarray(x), bounds, attempted)


def test_a_parameter_of_ordinary_influence_is_divided_by_its_size():
    start = _place_start(RAW, [2.0, -0.5], _saturating([1.0, 0.3]))
    np.testing.assert_array_equal(start.x, [2.0, -0.5])
    np.testing.assert_array_equal(start.scale, [2.0, 0.5])
    assert not start.weak


@pytest.mark.parametrize("raw", [None, np.array([False, False])])
def test_without_an_untransformed_parameter_nothing_is_evaluated(raw):
    seen = []
    start = _place_start(raw, [5e9, 0.0], _saturating([1.0, 1.0], seen=seen))
    np.testing.assert_array_equal(start.scale, [1.0, 1.0])
    assert seen == []


@pytest.mark.parametrize("unit", [1e-9, 1.0, 3e8])
def test_a_start_far_too_small_is_moved_in_tenfold_steps(unit):
    """1e-6 is taken to 1, the last of its tenfold multiples nearer the target of 0.9."""
    start = _place_start(RAW, np.array([1e-6, 0.5]) * unit, _saturating([0.9, 0.4], unit))
    np.testing.assert_allclose(start.x / unit, [1.0, 0.5], rtol=1e-12)
    np.testing.assert_allclose(start.scale, start.x, rtol=0)


def test_a_moved_start_stays_inside_its_bounds():
    start = _place_start(RAW, [1e-6, 0.5], _saturating([0.9, 0.4]), [0.0, 0.0], [0.003, 1.0])
    assert start.x[0] == 0.003


def test_a_small_parameter_that_gains_too_little_is_left_where_it_is():
    """Its loss falls by at most 1e-6 of the other's."""

    def evaluate(x):
        return 1.0 + 1e-6 * (x[0] - 1.0) ** 2, np.array([2e-6 * (x[0] - 1.0), 1.0])

    start = _place_start(RAW, [1e-3, 0.5], evaluate)
    np.testing.assert_array_equal(start.x, [1e-3, 0.5])


@pytest.mark.parametrize("unit", [1e-9, 1.0, 3e8])
def test_a_parameter_at_zero_is_moved_by_its_gradient(unit):
    """By a step at which the loss is lower, in proportion to the unit."""
    evaluate = _saturating([0.9, 0.4], unit)
    start = _place_start(RAW, np.array([0.0, 0.5]) * unit, evaluate)
    at_one = _place_start(RAW, [0.0, 0.5], _saturating([0.9, 0.4]))
    assert start.x[0] > 0.0
    assert evaluate(start.x)[0] < evaluate(np.array([0.0, 0.5]) * unit)[0]
    np.testing.assert_allclose(start.x / unit, at_one.x, rtol=1e-12)


def _flat(x):
    return 1.0, np.zeros(np.shape(x))


def test_a_parameter_left_at_zero_is_divided_by_the_width_of_its_bounds():
    """Or by 1, where a bound is open or the two are equal."""
    raw = np.ones(3, dtype=bool)
    start = _place_start(raw, np.zeros(3), _flat, [-2e8, 0.0, 0.0], [1e8, np.inf, 0.0])
    np.testing.assert_array_equal(start.scale, [3e8, 1.0, 1.0])
    np.testing.assert_array_equal(start.x, np.zeros(3))


def test_no_step_off_zero_that_raises_the_loss_is_taken():
    """The gradient given points up the loss, so every step it proposes is worse."""

    def evaluate(x):
        return float(x @ x), np.array([-1.0, 1.0])

    np.testing.assert_array_equal(_place_start(RAW, [0.0, 3.0], evaluate).x, [0.0, 3.0])


def test_a_start_whose_solve_fails_keeps_its_own_size():
    def fails(x):
        raise RuntimeError("Callback error: no solve")

    start = _place_start(RAW, [2e9, 0.0], unless_unsolved(fails))
    np.testing.assert_array_equal(start.scale, [2e9, 1.0])

    def bug(x):
        raise TypeError("a bug")

    with pytest.raises(TypeError, match="a bug"):
        _place_start(RAW, [2e9, 0.0], unless_unsolved(bug))


def test_a_bound_comes_back_exactly():
    """0.3 * 7e8 divided by 0.7 * 7e8, and multiplied again, is not 0.3 * 7e8."""
    scale = np.array([0.7 * 7e8, 3.0])
    lb, ub = np.array([0.3 * 7e8, -np.inf]), np.array([np.inf, 0.1])
    coords = _Coordinates.within(scale, lb, ub)
    np.testing.assert_array_equal(coords.theta(coords.scaled([lb[0], ub[1]])), [lb[0], ub[1]])
    assert coords.bound_pairs() == [(lb[0] / scale[0], None), (None, 0.1 / 3.0)]
    assert _Coordinates.within(scale).bound_pairs() is None


@pytest.mark.parametrize("unit", [1e-9, 1.0, 3e8])
@pytest.mark.parametrize("start", [[1e-7, 1e-7], [0.0, 0.0], [0.3, 0.1], [9.0, 5.0]])
def test_a_search_finds_the_minimum_from_any_start_in_any_unit(start, unit):
    out, _scale = _search(_saturating([0.9, 0.4], unit), np.array(start) * unit)
    assert out.success
    np.testing.assert_allclose(out.x / unit, [0.9, 0.4], rtol=1e-4)


def _pool_and_rate(x):
    """``pool * exp(-rate * t)`` against a pool of 7 and a rate of 0.4: with no pool
    the rate does nothing."""
    t = np.linspace(0.5, 10.0, 12)
    gone = np.exp(-x[1] * t)
    misfit = x[0] * gone - 7.0 * np.exp(-0.4 * t)
    return float(misfit @ misfit), 2.0 * np.array([misfit @ gone, misfit @ (-x[0] * t * gone)])


def test_a_parameter_that_another_has_to_show_is_moved_once_it_has():
    """At a pool near zero a smaller rate fits better, so the rate starts far too small
    and is moved only once the pool has been fitted."""
    out, _scale = _search(_pool_and_rate, [7e-7, 4e-8])
    np.testing.assert_allclose(out.x, [7.0, 0.4], rtol=1e-4)


def test_what_a_run_found_is_kept_where_the_solve_fails_in_the_next():
    """The first run takes the parameter to a hundredth of its size, so it is continued;
    a bug there is not hidden."""
    runs = []

    def run_failing_with(error):
        def run(coords, x):
            runs.append(coords.scale.copy())
            if len(runs) % 2 == 0:
                raise error
            return _OptOut(np.array([0.01, 1.0]), 0.5, True, "done", 3, 1.0)

        return run

    def go(error):
        return searched(
            run_failing_with(error), _saturating([1.0, 1.0]), RAW, np.array([1.0, 1.0]),
            (None, None), attempted,
        )  # fmt: skip

    out, scale = go(RuntimeError("Callback error: no solve"))
    assert (out.fun, out.nit, out.success) == (0.5, 3, True)
    np.testing.assert_array_equal(scale, [1.0, 1.0])
    np.testing.assert_array_equal(runs[1], [0.01, 1.0])
    with pytest.raises(TypeError, match="a bug"):
        go(TypeError("a bug"))


def test_a_run_that_did_not_finish_is_not_continued():
    runs = []

    def run(coords, x):
        runs.append(x)
        return _OptOut(np.array([0.01, 1.0]), 0.5, False, "iteration limit", 3, 1.0)

    out, _scale = searched(
        run, _saturating([1.0, 1.0]), RAW, np.array([1.0, 1.0]), (None, None), attempted
    )
    assert len(runs) == 1 and not out.success and out.message == "iteration limit"


@pytest.mark.parametrize(
    "x, bounds, converged",
    [
        ([0.9, 0.4], (None, None), True),
        ([0.3, 0.4], ([0.0, 0.0], [0.3, 1.0]), True),  # least on the bound, not at 0.9
        ([60.0, 70.0], (None, None), False),  # flat: both terms are at their limit
        ([60.0, 70.0], ([60.0, 70.0], [60.0 + 1e-10, 70.0]), True),  # no room for a step
    ],
    ids=["minimum", "bound", "flat", "no-room"],
)
def test_a_search_that_gained_nothing_has_converged_only_at_a_minimum(x, bounds, converged):
    bounds = tuple(None if edge is None else np.asarray(edge) for edge in bounds)
    out, _scale = _search(_saturating([0.9, 0.4]), x, bounds=bounds)
    np.testing.assert_allclose(out.x, x, rtol=1e-6)
    assert out.success is converged
    assert (out.message == STAYED) is not converged


def test_a_grid_point_of_a_profile_is_not_asked_whether_it_is_at_a_minimum():
    """What is left to fit once one quantity is held may change nothing."""
    evaluate, x = _saturating([0.9, 0.4]), np.array([60.0, 70.0])

    def run(coords, x0):
        return minimize_lbfgsb(evaluate, coords, x0)

    for judge in (True, False):
        out, _scale = searched(run, evaluate, RAW, x, (None, None), attempted, judge=judge)
        assert out.success is not judge


def test_a_start_beside_a_lower_loss_is_not_a_minimum():
    def evaluate(x):
        return float(x[0] - x[1]), np.zeros(2)  # a gradient that does not show the slope

    assert not search_scale._is_minimum(evaluate, [1.0, 1.0], np.ones(2))


@pytest.mark.parametrize("unit", [1e-9, 1.0, 3e8])
@pytest.mark.parametrize("fails", [False, True], ids=["solved", "first-start-fails"])
def test_restarts_are_perturbed_in_proportion_to_the_parameter(unit, fails):
    """The transformed coordinate beside it, a logarithm, by the jitter itself."""
    starts = []
    evaluate = _saturating([0.9, 0.4])
    given = np.array([0.6 * unit, 0.5])

    def value_and_grad(x):
        x = np.asarray(x)
        if fails and np.array_equal(x, given):
            raise RuntimeError("Callback error: no solve")
        starts.append(x)
        value, gradient = evaluate(x / [unit, 1.0])
        return value, gradient / [unit, 1.0]

    raw = np.array([True, False])
    cfg = SimpleNamespace(
        optimizer="lbfgsb", max_iter=50, tol=1e-6, n_starts=2, jitter=0.5, jitter_schedule=(0.1,), seed=4,
        compiled_cache=None,
    )
    open_bounds = (None, None, None, (-np.inf, np.inf), False)
    bundle = _ObjectiveBundle(value_and_grad, None, None, False, untransformed=raw)
    noise = np.random.default_rng(5).normal(0.0, 0.1, size=2)
    right = given + noise * [0.6 * unit, 1.0]
    if fails:
        with pytest.warns(RuntimeWarning, match="start index 0;"):
            _run_multistart(cfg, bundle, given, open_bounds)
    else:
        _run_multistart(cfg, bundle, given, open_bounds)
    nearest = min(np.max(np.abs(x / right - 1.0)) for x in starts)
    assert nearest < 1e-12


def test_data_mean_square_of_a_weighted_loss_is_in_units_of_sigma():
    """A missing entry is left out, whatever its sigma."""
    obs = [np.array([[1.0, 4.0], [3.0, np.nan]]), np.array([[2.0, 2.0]])]
    sigmas = [np.array([[1.0, 2.0], [1.0, 0.0]]), np.array([[2.0, 4.0]])]
    right = (1.0 + 4.0 + 9.0 + 1.0 + 0.25) / 5.0
    assert _data_mean_square("wmse", obs, sigmas) == pytest.approx(right, rel=1e-15)
    assert _data_mean_square("nll", obs, sigmas) is None


@pytest.mark.parametrize("unit", [1e-9, 1.0, 3e8])
def test_the_first_step_leaves_a_parameter_most_of_its_size(unit):
    """A whole one would try a parameter that has to fall at zero, where a period, say,
    cannot be solved. The logarithm beside it is stepped as it is."""
    tried = []
    evaluate = _saturating([2.7, 0.1])

    def value_and_grad(x):
        x = np.asarray(x) / [unit, 1.0]
        tried.append(x)
        value, gradient = evaluate(x)
        return value, gradient / [unit, 1.0]

    cfg = SimpleNamespace(
        optimizer="lbfgsb", max_iter=50, tol=1e-6, n_starts=1, jitter=0.5, jitter_schedule=None, seed=4,
        compiled_cache=None,
    )
    bundle = _ObjectiveBundle(value_and_grad, None, None, False, untransformed=np.array([True, False]))
    out = _run_multistart(cfg, bundle, np.array([3.05 * unit, 0.1]), (None, None, None, (None, None), False))
    first = next(x for x in tried if x[0] != 3.05)
    assert first[0] == pytest.approx(0.5 * 3.05, rel=1e-9)
    assert out.x[0] / unit == pytest.approx(2.7, rel=1e-4)


def test_a_loss_that_falls_for_ever_is_followed_only_so_far():
    """Forty tenfold steps a pass, in five passes."""

    def evaluate(x):
        level = 100.0 + np.log10(x[0])
        return 1.0 / level, np.array([-1.0 / (level**2 * np.log(10.0) * x[0])])

    start = _place_start(np.array([True]), [1e-60], evaluate)
    np.testing.assert_allclose(start.x, [1e140], rtol=1e-10)


def test_a_search_is_continued_only_so_often():
    """Each run ends at a hundred times its start, and a hundredth of the loss."""
    starts = []

    def evaluate(x):
        return 1.0 / x[0], np.array([-1.0 / x[0] ** 2])

    def run(coords, x):
        starts.append((x[0], coords.scale[0]))
        return _OptOut(100.0 * x, 0.01 / x[0], True, "", 2, 1.0 / x[0])

    out, size = searched(run, evaluate, np.array([True]), [1.0], (None, None), attempted)
    assert [scale for _, scale in starts] == [x for x, _ in starts]  # each in its own size
    assert len(starts) == 4 and out.nit == 8 and out.success
    np.testing.assert_array_equal(size, [1.0])


@pytest.mark.parametrize(
    "fall, converged, message",
    [(0.0, True, "converged"), (1e-9, True, "converged"), (0.1, False, "ABNORMAL")],
    ids=["nothing", "rounding", "gains"],
)
def test_a_continuation_that_gains_nothing_leaves_the_fit_converged(fall, converged, message):
    """Its line search is stopped by rounding at the minimum the run before it reached.
    One that was stopped on its way down has not finished."""
    evaluate = _saturating([0.9, 0.4])
    runs = [
        _OptOut(np.array([20.0, 0.4]), 0.5, True, "converged", 3, 1.0),
        _OptOut(np.array([20.0, 0.4]), 0.5 - fall, False, "ABNORMAL", 2, 0.5),
    ]
    left = list(runs)
    out, _scale = searched(
        lambda coords, x: left.pop(0), evaluate, RAW, [1.0, 0.4], (None, None), attempted
    )
    assert left == []
    assert (out.success, out.message, out.nit) == (converged, message, 5)
    assert out.fun == 0.5 - fall
