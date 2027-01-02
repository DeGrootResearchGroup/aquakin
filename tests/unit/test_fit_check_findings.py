"""What the check of a finished fit asks, on losses written down in closed form (#2136)."""

import builtins
import io
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin.integrate.calibration.fit_check as fit_check
from aquakin.integrate.calibration.fit_check import FitCase, check_fit, fit_remedy
from aquakin.integrate.calibration.objective import _remembering

T = np.linspace(0.0, 12.0, 15)
TRUTH = np.array([2.0, 0.25])
NOISE = 0.05


def _model(x, t=T):
    return x[0] * np.exp(-x[1] * t)


def _case(answer, start=(3.0, 0.4), data=None, **kw):
    """The case of a fit of ``a exp(-b t)`` that ended at ``answer``: a mean of squares."""
    data = _model(TRUTH) if data is None else data

    def loss(x):
        return float(np.mean((_model(x) - data) ** 2))

    def gradient(x):
        off = 2.0 * (_model(x) - data) / T.size
        shape = np.exp(-x[1] * T)
        return np.array([off @ shape, off @ (-x[0] * T * shape)])

    settings = dict(
        loss=loss, gradient=gradient, start=np.array(start, dtype=float),
        answer=np.array(answer, dtype=float), own=np.ones(2, dtype=bool),
        lb=np.full(2, -np.inf), ub=np.full(2, np.inf), names=["a", "b"],
        data_loss=float(np.mean(data**2)),
    )
    return FitCase(**{**settings, **kw})


def _found(case):
    return {f.name: f.status for f in check_fit(case).findings}


def test_the_right_answer_passes():
    assert _found(_case(TRUTH)) == {"at a minimum": "ok", "responds": "ok", "gradient": "ok"}


def test_an_answer_a_small_move_improves_fails():
    """The move is named, with the way it goes: ``b`` is 5 % too high."""
    report = check_fit(_case([2.0, 0.2625]))
    assert report.status == "failed"
    assert "moving b down a little lowers the loss by" in report.reasons()
    assert "n_starts" in fit_remedy(report)


def test_an_answer_held_by_its_bound_passes():
    """The loss would fall past the bound, where no step is taken."""
    b = 0.3
    a = float(_model(TRUTH) @ np.exp(-b * T) / np.sum(np.exp(-2.0 * b * T)))
    assert _found(_case([a, b]))["at a minimum"] == "failed"
    held = _case([a, b], lb=np.array([0.0, b]), start=(3.0, 0.4))
    assert _found(held)["at a minimum"] == "ok"


def test_bounds_with_no_room_leave_the_answer_open():
    held = _case(TRUTH, start=TRUTH, lb=TRUTH, ub=TRUTH)
    assert set(_found(held).values()) == {"could not tell"}


@pytest.mark.parametrize("wrong", [1.3, -1.0, 0.5, 0.0])
def test_a_wrong_gradient_fails(wrong):
    """One entry of it off by a factor, with the answer itself right."""
    right = _case(TRUTH).gradient
    case = _case(TRUTH, start=(3.0, 0.2), gradient=lambda x: right(x) * np.array([1.0, wrong]))
    report = check_fit(case)
    assert {f.name: f.status for f in report.findings}["gradient"] == "failed"
    assert "the gradient at the start says" in report.reasons()
    assert "diff=" in fit_remedy(report)


def test_a_slope_too_narrow_to_measure_says_nothing_of_the_gradient():
    """Exact data, with an estimated noise, started at the answer: the loss is the logarithm of
    the solver's error, whose slope there is right and holds for far less than a step. The two
    measures differ, by little beside what the gradient says."""
    off = 1e-7
    case = _case(
        [0.5], start=[0.5], own=np.ones(1, dtype=bool), lb=np.full(1, -np.inf),
        ub=np.full(1, np.inf), names=["k"], likelihood=6.0, exact=True,
        loss=lambda x: 12.0 * np.log(abs(x[0] - 0.5 - off)),
        gradient=lambda x: 12.0 / (x - 0.5 - off),
    )
    assert _found(case)["gradient"] == "could not tell"
    assert check_fit(case).status == "ok"


def test_a_gradient_is_checked_from_a_start_on_its_bounds():
    """The slope is taken along the directions that have room, from the lower bound of one
    parameter and the upper bound of the other."""
    start = (3.0, 0.1)
    edges = dict(start=start, lb=np.array([0.0, 0.1]), ub=np.array([3.0, 1.0]))
    assert _found(_case(TRUTH, **edges))["gradient"] == "ok"
    doubled = _case(TRUTH).gradient
    assert _found(_case(TRUTH, **edges, gradient=lambda x: 2.0 * doubled(x)))["gradient"] == "failed"


def test_a_start_at_a_corner_of_the_loss_is_not_held_against_the_gradient():
    """At a switch the slope differs from side to side, and the gradient is that of one."""

    def case(claimed):
        return _case(
            [0.5], start=[1.0], own=np.ones(1, dtype=bool), lb=np.full(1, -np.inf),
            ub=np.full(1, np.inf), names=["k"],
            loss=lambda x: 1.0 + (x[0] - 1.0) * (3.0 if x[0] > 1.0 else 1.0) + 5.0 * (x[0] < 0.5),
            gradient=lambda x: np.array([claimed]),
        )

    assert _found(case(1.0))["gradient"] == "ok"
    assert _found(case(3.0))["gradient"] == "ok"
    assert _found(case(2.0))["gradient"] == "failed"


def test_a_curved_loss_is_not_held_against_the_gradient():
    """The loss bends enough that its slope over the longer step is 3 % low. A gradient 3 % high
    is within the limit of the slope, and the shorter step shows it; one 10 % high is not."""

    def case(claimed):
        return _case(
            [0.5], start=[1.0], own=np.ones(1, dtype=bool), lb=np.full(1, -np.inf),
            ub=np.full(1, np.inf), names=["k"],
            loss=lambda x: x[0] + 1.5e4 * np.clip(x[0] - 1.0, -0.01, 0.01) ** 3 + 5.0 * (x[0] < 0.5),
            gradient=lambda x: np.array([claimed]),
        )

    assert _found(case(1.03)) == {"at a minimum": "ok", "responds": "ok", "gradient": "ok"}
    assert _found(case(1.10))["gradient"] == "failed"


def test_a_flat_or_a_rough_start_says_nothing_of_the_gradient():
    at_answer = _case(TRUTH, start=TRUTH, data=_model(TRUTH) + NOISE * np.cos(7.0 * T))
    flat = _case(at_answer.answer, start=at_answer.answer, gradient=lambda x: np.zeros(2))
    assert _found(flat)["gradient"] == "could not tell"
    smooth = _case(TRUTH).loss
    rough = _case(TRUTH, loss=lambda x: smooth(x) * (1.0 + 1e-3 * np.sin(1e5 * x[0])))
    assert _found(rough)["gradient"] == "could not tell"


def test_a_start_that_no_longer_solves_says_nothing_of_the_gradient():
    smooth = _case(TRUTH)
    case = _case(TRUTH, loss=lambda x: np.inf if np.array_equal(x, smooth.start) else smooth.loss(x))
    assert _found(case) == {"at a minimum": "ok", "responds": "ok", "gradient": "could not tell"}


def test_a_loss_nothing_changes_fails():
    """All of ``a exp(-b t)`` is gone by the first sample."""
    gone = _case([2.0, 1e4], loss=lambda x: float(np.mean(_model(TRUTH) ** 2)),
                 gradient=lambda x: np.zeros(2))
    report = check_fit(gone)
    assert report.status == "failed"
    assert report.reasons() == "the loss does not change with a, b"


def test_a_flat_answer_the_data_led_to_is_left_open():
    """Everything is gone by the first sample, from a start where it was not."""
    t = T[1:]

    def loss(x):
        return float(np.mean((_model(x, t) - 1e-3) ** 2))

    def gradient(x):
        off, shape = 2.0 * (_model(x, t) - 1e-3) / t.size, np.exp(-x[1] * t)
        return np.array([off @ shape, off @ (-x[0] * t * shape)])

    found = _found(_case([2.0, 1e4], loss=loss, gradient=gradient))
    assert found == {"at a minimum": "could not tell", "responds": "could not tell", "gradient": "ok"}


def test_one_quantity_the_data_do_not_see_is_said_and_not_failed():
    """A curve that is gone by the second sample tells ``a`` and nothing of ``b``."""
    b = 1e4
    a = float(_model(TRUTH)[0])
    found = {f.name: f for f in check_fit(_case([a, b])).findings}
    assert found["at a minimum"].status == "ok"
    assert found["responds"].status == "could not tell"
    assert found["responds"].detail == "the loss does not change with b"


def test_an_answer_of_zero_is_measured_by_its_start():
    """A rate that is not there ends at next to nothing, whose own size is no step at all."""
    flat_data = np.full(T.size, 2.0)
    case = _case(
        [1e-14], start=[0.1], own=np.ones(1, dtype=bool), lb=np.full(1, -np.inf),
        ub=np.full(1, np.inf), names=["b"], data=flat_data,
        loss=lambda x: float(np.mean((_model((2.0, x[0])) - flat_data) ** 2)),
        gradient=lambda x: np.array(
            [np.mean(2.0 * (_model((2.0, x[0])) - flat_data) * -T * _model((2.0, x[0])))]
        ),
    )
    assert _found(case) == {"at a minimum": "ok", "responds": "ok", "gradient": "ok"}


def test_noise_at_the_level_of_the_solver_is_no_improvement():
    """Exact data leave a loss of the solver's error squared, which a move may halve."""
    smooth = _case(TRUTH).loss
    floor = 1e-13 * _case(TRUTH).data_loss
    case = _case(TRUTH, loss=lambda x: 0.5 * floor if x[0] > TRUTH[0] and x[1] == TRUTH[1]
                 else smooth(x) + floor)
    assert _found(case)["at a minimum"] == "ok"


def test_estimated_noise_of_next_to_nothing_leaves_the_minimum_open():
    """The loss is then the logarithm of the solver's error, which any move can lower."""
    smooth = _case([2.0, 0.2625]).loss
    case = _case([2.0, 0.2625], loss=lambda x: np.log(smooth(x)), likelihood=7.5)
    assert _found(case)["at a minimum"] == "failed"
    exact = _case([2.0, 0.2625], loss=lambda x: np.log(smooth(x)), likelihood=7.5, exact=True)
    assert _found(exact)["at a minimum"] == "could not tell"


@pytest.mark.parametrize(
    "misfit, status",
    [((13.0, 13), "ok"), ((129.9, 13), "ok"), ((130.1, 13), "suspect"), ((1e6, 0), "could not tell")],
)
def test_a_misfit_far_past_sigma_is_suspect(misfit, status):
    report = check_fit(_case(TRUTH, misfit=misfit))
    assert {f.name: f.status for f in report.findings}["misfit"] == status
    assert report.status == ("suspect" if status == "suspect" else "ok")


def test_a_right_fit_costs_two_solves_for_each_quantity_and_two_more():
    """Beside the start and the answer, which a fit's search has solved."""
    asked = []
    smooth = _case(TRUTH).loss
    check_fit(_case(TRUTH, loss=lambda x: asked.append(x.tobytes()) or smooth(x)))
    assert len(asked) == len(set(asked)) == 2 + 2 * 2 + 2


@pytest.mark.parametrize(
    "cores, free, held, expected",
    [(8, 10_000, 1_000, 4), (2, 10_000, 1_000, 2), (8, 2_500, 1_000, 3), (8, 900, 1_000, 1)],
)
def test_no_more_solves_at_once_than_cores_and_memory_allow(monkeypatch, cores, free, held, expected):
    """Each may take as much memory as the process ever has."""
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    monkeypatch.setattr(resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=held))
    meminfo = f"MemTotal: 99999 kB\nMemAvailable:   {free} kB\n"
    monkeypatch.setattr(builtins, "open", lambda path, *a, **k: io.StringIO(meminfo))
    assert fit_check._solves_at_once() == expected


def test_two_solves_at_once_where_the_memory_is_not_known(monkeypatch):
    def missing(path, *args, **kw):
        raise FileNotFoundError(path)

    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(builtins, "open", missing)
    assert fit_check._solves_at_once() == 2


def test_the_first_point_and_the_latest_are_solved_once():
    solved = []
    at = _remembering(lambda x: solved.append(x) or (x.sum(), x))
    a, b, c = (jnp.array([v, 1.0]) for v in (1.0, 2.0, 3.0))
    for x in (a, a, b, b, a, c, c, a, b):
        assert at(x)[0] == x.sum()
    np.testing.assert_array_equal(np.stack(solved)[:, 0], [1.0, 2.0, 3.0, 2.0])


def test_a_traced_point_is_not_remembered():
    at = _remembering(lambda x: (x @ x, 2.0 * x))
    np.testing.assert_allclose(jax.grad(lambda x: at(x)[0])(jnp.array([1.0, 3.0])), [2.0, 6.0])
    assert at(jnp.array([1.0, 3.0]))[0] == 10.0
