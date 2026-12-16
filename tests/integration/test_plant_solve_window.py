"""``Plant.solve`` checks ``t_eval`` as every reactor does, and a stream read
from a plant solution reports the time unit its ``t`` is in (#1423, step 3).

The reference for the ``t_eval`` errors is the message of the shared
``validate_t_eval`` that ``BatchReactor.solve`` gives for the same window: the
plant must give it too, on the plain path and on the located-events path.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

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
