"""A reactor solve first compiled inside a trace keeps no tracer in the shared cache.

The reactors share their compiled solves through a module-level cache
(``integrate/_cache.py``), keyed by the model and the solver settings. Inside a
fit, the first solve of a reactor runs while the fit's objective is being
traced, so that is where its program is built. A constant the build computes
(the axial reactors' and the PFR's ``atol`` broadcast over their cells) was then
a tracer of the fit's trace, closed over by the cached program, and the next
trace to reuse it (a second ``calibrate``, the Laplace step after a fit) failed
with ``UnexpectedTracerError`` (issue #1429).

Each case uses solver settings no other test uses, so the traced solve is the
one that builds the program; the walk of ``tests/tracer_leaks.py`` then requires
that the new cache entries hold no tracer, and a second, different trace reuses
the program and gives the concrete solve's values.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import AxialGeometry, DispersedFlowReactor, TanksInSeries
from aquakin.integrate import _cache
from tests.tracer_leaks import held_tracers

COND = aquakin.SpatialConditions.uniform(T=293.15)
T_EVAL = jnp.linspace(1.0, 10.0, 5)
# An rtol no other test solves at, so each case's first solve is a cache miss.
SETTINGS = aquakin.SolverSettings(rtol=1.2345e-7)
C0 = jnp.asarray([1.0, 0.0])


def _dispersed(model):
    reactor = DispersedFlowReactor(
        model, COND, AxialGeometry(1.0, 10), 0.05, dispersion_number=0.1,
        inlet={"A": "step(t)"}, settings=SETTINGS,
    )
    return lambda p: reactor.solve(
        jnp.zeros(2), (0.0, 10.0), T_EVAL, params=jnp.concatenate([p, jnp.array([0.1])])
    ).C


def _tanks(model):
    reactor = TanksInSeries(model, COND, 3, 5.0, inlet={"A": 1.0}, settings=SETTINGS)
    return lambda p: reactor.solve(jnp.zeros(2), (0.0, 10.0), T_EVAL, params=p).C


def _pfr(model):
    reactor = aquakin.PlugFlowReactor(
        model, COND, n_points=5, length=1.0, velocity=0.5, settings=SETTINGS
    )
    return lambda p: reactor.solve(C0, params=p).C


def _batch(model):
    reactor = aquakin.BatchReactor(model, COND, settings=SETTINGS)
    return lambda p: reactor.solve(C0, (0.0, 10.0), T_EVAL, params=p).C


@pytest.mark.parametrize("build", [_dispersed, _tanks, _pfr, _batch], ids=lambda b: b.__name__[1:])
def test_a_solve_compiled_inside_a_trace_serves_a_later_trace(simple_model, build):
    """The program a traced solve builds holds no tracer, and a second trace
    that reuses it gives twice the concrete solve's profile (the dispersed-flow
    reactor, the tanks in series and the PFR used to raise
    ``UnexpectedTracerError`` there)."""
    solve = build(simple_model)
    params = simple_model.default_parameters()
    before = set(_cache._SOLVER_CACHE)
    first = jax.jit(solve)(params)
    new = {k: v for k, v in _cache._SOLVER_CACHE.items() if k not in before}
    assert new, "the traced solve should have built and cached its program"
    assert held_tracers(new, "cache") == []
    later = jax.jit(lambda p: 2.0 * solve(p))(params)
    concrete = solve(params)
    np.testing.assert_allclose(first, concrete, rtol=1e-12, atol=0)
    np.testing.assert_allclose(later, 2.0 * concrete, rtol=1e-12, atol=0)
