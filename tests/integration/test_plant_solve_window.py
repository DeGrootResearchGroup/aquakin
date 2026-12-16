"""``Plant.solve`` checks ``t_eval`` as every reactor does, and a stream read
from a plant solution reports the time unit its ``t`` is in (#1423, step 3).

The reference for the ``t_eval`` errors is the message of the shared
``validate_t_eval`` that ``BatchReactor.solve`` gives for the same window: the
plant must give it too, on the plain path and on the located-events path.
"""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.events import Event

SPAN_ERROR = r"t_eval must lie within t_span \[0\.0, 1\.0\]; got values in \[0\.5, 2\.0\]"


@pytest.mark.parametrize("events", [None, [Event(at_times=[0.25], name="tick")]])
def test_plant_t_eval_outside_the_span_is_the_reactors_error(cstr_plant, events):
    """A ``t_eval`` past ``t_span`` raises the ``ValueError`` a batch reactor
    raises for the same window, not a runtime callback error (plain solve) or a
    silently dropped point (``events=``)."""
    t_eval = jnp.asarray([0.5, 2.0])
    with pytest.raises(ValueError, match=SPAN_ERROR):
        cstr_plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, events=events)


@pytest.mark.parametrize("events", [None, [Event(at_times=[0.25], name="tick")]])
def test_plant_t_eval_not_strictly_ascending_is_refused(cstr_plant, events):
    """A repeated or descending ``t_eval`` is refused on both plant paths."""
    for t_eval in ([0.2, 0.2, 0.8], [0.8, 0.2]):
        with pytest.raises(ValueError, match="t_eval must be strictly ascending"):
            cstr_plant.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray(t_eval), events=events)


def test_plant_t_eval_in_a_requested_unit_is_checked_against_that_span(cstr_plant):
    """With ``time_unit=``, ``t_eval`` and ``t_span`` are checked in the same
    (native) unit: 2 min is outside a 1 min span, 0.5 min is inside it."""
    with pytest.raises(ValueError, match=r"t_eval must lie within t_span \[0\.0, 60\.0\]"):
        cstr_plant.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.5, 2.0]), time_unit="min")
    sol = cstr_plant.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.5, 1.0]), time_unit="min")
    np.testing.assert_allclose(np.asarray(sol.t_native), [30.0, 60.0], rtol=1e-15)


def test_stream_reports_the_time_unit_of_its_t(cstr_plant):
    """A plant on seconds solved with ``time_unit="min"`` reports ``t`` in
    minutes; the stream read from it carries those times and says so, in
    ``time_unit`` and in the axis its plot and table are labelled with."""
    sol = cstr_plant.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 0.5, 1.0]), time_unit="min")
    stream = cstr_plant.stream(sol, "tank.out")
    assert sol.time_unit == "min"
    np.testing.assert_array_equal(np.asarray(stream.t), [0.0, 0.5, 1.0])
    assert stream.time_unit == "min"
    assert stream._independent_axis()[1].unit == "min"


def test_stream_of_a_native_solve_reports_the_plants_unit(cstr_plant):
    """Without ``time_unit=``, a stream's unit is the plant's clock."""
    sol = cstr_plant.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]))
    assert cstr_plant.stream(sol, "tank.out").time_unit == cstr_plant.time_unit == "s"


def test_stable_with_dtmax_advises_the_through_solve_setting_that_works(cstr_plant):
    """``method="stable"`` with a ``dtmax`` cap is refused with advice naming
    the real reverse through-solve setting; following it, the capped gradient
    of the tank's ``A`` at t = 5 s with respect to ``k`` matches the closed form
    of ``dA/dt = 0.1 (1 - A) - k A`` from ``A(0) = 1``."""
    advised = 'diff=aquakin.DifferentiationConfig(method="through_solve")'
    capped = aquakin.IntegratorConfig(dtmax=0.5)
    with pytest.raises(ValueError, match=re.escape(f"Use {advised} if you need the dtmax cap")):
        cstr_plant.solve(
            t_span=(0.0, 5.0),
            diff=aquakin.DifferentiationConfig(method="stable"),
            integrator=capped,
        )
    k_at = cstr_plant.parameter_index("simple_decay.A_to_B.k")
    p0 = cstr_plant.default_parameters()

    def a_end(p):
        sol = cstr_plant.solve(
            t_span=(0.0, 5.0),
            params=p,
            rtol=1e-10,
            diff=aquakin.DifferentiationConfig(method="through_solve"),
            integrator=capped,
        )
        return sol.state[-1, 0]

    k, t = float(p0[k_at]), 5.0
    lam = 0.1 + k
    a_star = 0.1 / lam
    # d/dk of A* + (1 - A*) exp(-lam t), with dA*/dk = -A*/lam.
    expected = -a_star / lam * (1.0 - np.exp(-lam * t)) - (1.0 - a_star) * t * np.exp(-lam * t)
    grad = jax.grad(a_end)(p0)[k_at]
    assert float(grad) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("t_eval", "message"),
    [
        ([0.2, 2.0], r"t_eval must lie within t_span \[0\.0, 1\.0\]; got values in \[0\.2, 2\.0\]"),
        ([0.2, 0.2, 0.8], "t_eval must be strictly ascending"),
    ],
    ids=["outside_the_span", "repeated_point"],
)
def test_solve_with_events_checks_t_eval_as_every_solve_does(t_eval, message):
    """The public ``solve_with_events`` takes the shared ``t_eval`` check: a
    point past ``t1`` was reported with the state at ``t1`` under its own
    label, and a repeated point, which every other solve refuses, is refused
    here too (the owner's decision on #1423)."""
    from aquakin import solve_with_events

    with pytest.raises(ValueError, match=message):
        solve_with_events(
            lambda t, y, a: -a * y,
            jnp.asarray([1.0]),
            1.0,
            t0=0.0,
            t1=1.0,
            t_eval=jnp.asarray(t_eval),
            events=[Event(at_times=[0.5], name="tick")],
            rtol=1e-8,
            atol=1e-10,
        )
