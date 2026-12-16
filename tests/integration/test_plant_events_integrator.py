"""``Plant.solve(events=...)`` with the integrator's ``solver`` and
``persistent_newton`` (#1423, step 13).

The located-event solve builds its segments from ``configured_solver(integrator)``
as the plant's plain solve does, the same ``SegmentSettings(solver=...)`` path a
``BatchReactor``'s events take. A tank fed no flow is a batch reactor, so its
evented solve must match the reactor's evented solve with the same solver; with
flow, the one-tank plant's state has a closed form.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import BatchReactor, DifferentiationConfig, Event, IntegratorConfig, SpatialConditions
from aquakin.integrate._solver import StageChord
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries

#: A user solver other than the canonical Kvaerno3 / Kvaerno5.
SOLVER = diffrax.Kvaerno4(root_finder=diffrax.VeryChord(rtol=1e-10, atol=1e-12))
TOL = dict(rtol=1e-9, atol=1e-12)


@pytest.fixture(scope="module")
def batch_tank(simple_model):
    """A one-tank plant on the A -> B decay model fed no flow: a batch reactor."""
    plant = Plant("batch_tank", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 100.0]),
            Q=jnp.asarray([0.0, 0.0]),
            C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
            model=simple_model,
        ),
        to="tank.inlet",
    )
    return plant


def _events():
    """A dose at ``t = 2`` setting ``A`` to 2, and a state event when ``A``
    falls through 0.5."""
    dose = Event(at_times=[2.0], apply=lambda t, y, a: y.at[0].set(2.0), name="dose")
    low = Event(cond_fn=lambda t, y, a: y[0] - 0.5, direction=-1, name="low")
    return [dose, low]


def test_an_evented_plant_solve_takes_a_solver_and_matches_the_reactor(batch_tank, simple_model):
    """With ``integrator.solver``, the plant's evented solve of a tank fed no
    flow gives the batch reactor's evented solve with the same solver: the
    same event times and the same states, at the solve's tolerance."""
    y0 = jnp.array([1.0, 0.0])
    t_eval = jnp.linspace(0.0, 20.0, 21)
    sol = batch_tank.solve(
        (0.0, 20.0), t_eval, y0=y0, events=_events(), integrator=IntegratorConfig(solver=SOLVER), **TOL
    )
    reactor = BatchReactor(
        simple_model,
        SpatialConditions.uniform(T=293.15),
        settings=aquakin.SolverSettings(**TOL, integrator=IntegratorConfig(solver=SOLVER)),
    )
    ref = reactor.solve(y0, (0.0, 20.0), t_eval=t_eval, events=_events())
    names = [name for _, name in sol.events_log]
    assert names == ["dose", "low"] and names == [name for _, name in ref.events_log]
    # The state event is root-found to its 1e-9 tolerance in both solves.
    np.testing.assert_allclose(
        [t for t, _ in sol.events_log], [t for t, _ in ref.events_log], rtol=1e-8
    )
    # The closed form places the crossing: A = 2 exp(-0.1 (t - 2)) = 0.5.
    assert sol.events_log[1][0] == pytest.approx(2.0 + 10.0 * np.log(4.0), rel=1e-7)
    # Two solves at rtol = 1e-9: two decades above it.
    np.testing.assert_allclose(np.asarray(sol.state), np.asarray(ref.C), rtol=1e-7, atol=1e-10)


def test_an_evented_plant_solve_builds_the_persistent_chord(cstr_plant, monkeypatch):
    """With ``persistent_newton=True`` the segments are built on the persistent
    ``StageChord``, and the solve through a time event follows the one-tank
    plant's closed form."""
    from aquakin.plant import dynamic_solve

    built = []
    original = dynamic_solve.build_segment_solver

    def spy(make_rhs, settings, *args, **kwargs):
        built.append(settings.solver)
        return original(make_rhs, settings, *args, **kwargs)

    monkeypatch.setattr(dynamic_solve, "build_segment_solver", spy)
    ev = Event(at_times=[5.0], apply=lambda t, y, a: y.at[0].set(5.0), name="dose")
    sol = cstr_plant.solve(
        (0.0, 10.0),
        jnp.array([5.0, 10.0]),
        y0=jnp.array([0.2, 0.0]),
        events=[ev],
        integrator=IntegratorConfig(persistent_newton=True),
        **TOL,
    )
    assert [type(s.root_finder) for s in built] == [StageChord]
    # dA/dt = 0.1 (1 - A) - 0.1 A from A0 = 0.2 to t = 5, then from A = 5.
    a5 = 0.5 - 0.3 * np.exp(-1.0)
    b5 = 0.5 + 0.3 * np.exp(-1.0) + (-0.5 - 0.3) * np.exp(-0.5)
    c, d = 4.5, b5 - 0.5 + 4.5
    expected = [[a5, b5], [0.5 + c * np.exp(-1.0), 0.5 - c * np.exp(-1.0) + d * np.exp(-0.5)]]
    # An adaptive solve at rtol = 1e-9: two decades above it.
    np.testing.assert_allclose(np.asarray(sol.state), expected, rtol=1e-7, atol=1e-10)


def test_the_gradient_through_a_time_event_with_a_solver_matches_a_difference(cstr_plant):
    """The gradient of the tank's final ``B`` in the rate ``k``, through a time
    event, with ``integrator.solver``: AD against a central difference."""
    k = cstr_plant.parameter_index("simple_decay.A_to_B.k")
    p0 = cstr_plant.parameter_values()
    ev = Event(at_times=[5.0], apply=lambda t, y, a: y.at[0].set(5.0), name="dose")
    settings = dict(
        y0=jnp.array([0.2, 0.0]),
        events=[ev],
        integrator=IntegratorConfig(solver=SOLVER),
        diff=DifferentiationConfig(method="through_solve"),
        **TOL,
    )

    def final_b(value):
        sol = cstr_plant.solve((0.0, 10.0), jnp.array([10.0]), params=p0.at[k].set(value), **settings)
        return sol.state[-1, 1]

    grad = float(jax.grad(final_b)(0.1))
    h = 1e-4
    fd = (float(final_b(0.1 + h)) - float(final_b(0.1 - h))) / (2 * h)
    assert grad != 0.0
    # A central difference of step 1e-4 on solves at rtol 1e-9: error ~1e-7.
    assert grad == pytest.approx(fd, rel=1e-5)


def test_an_evented_plant_solve_still_refuses_the_colored_jacobian(cstr_plant):
    """``colored_jacobian=True`` stays refused with ``events=``, by message."""
    with pytest.raises(ValueError, match="colored_jacobian=True is not supported with events="):
        cstr_plant.solve(
            (0.0, 2.0),
            events=[Event(at_times=[1.0])],
            integrator=IntegratorConfig(colored_jacobian=True),
        )
