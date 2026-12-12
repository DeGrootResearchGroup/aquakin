"""A user-supplied solver keys the compiled-solve caches by its settings, not its class.

Two ``IntegratorConfig(solver=...)`` of one class but different Newton
tolerances compile different programs. When the key held only the class name,
the second solve reused the first one's program, so the answer depended on what
had run before in the process (#1324). The model is second-order decay
``A -> B`` at ``k [A]^2`` (``A = A0 / (1 + k A0 t)``): its stages are nonlinear,
so a loose Newton tolerance moves the answer, which a linear model would not
show.
"""

import diffrax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import BatchReactor, IntegratorConfig, SolverSettings, SpatialConditions
from aquakin.integrate._cache import _SOLVER_CACHE
from tests.helpers import single_cstr_plant

T_END = 50.0


def _loose():
    return diffrax.Kvaerno5(root_finder=diffrax.VeryChord(rtol=3e-1, atol=3e-1))


def _tight():
    return diffrax.Kvaerno5(root_finder=diffrax.VeryChord(rtol=1e-13, atol=1e-13))


def _reactor_end(model, solver):
    reactor = BatchReactor(
        model,
        SpatialConditions.uniform(1, T=293.15),
        settings=SolverSettings(rtol=1e-2, integrator=IntegratorConfig(solver=solver)),
    )
    return float(reactor.solve(jnp.asarray([1.0, 0.0]), (0.0, T_END)).C[-1, 0])


def test_solvers_of_one_class_with_different_settings_key_apart():
    """Equal solvers share a key; a different Newton tolerance, or a different
    class, does not."""
    from aquakin.integrate._cache import solver_cache_key

    assert solver_cache_key(_tight()) == solver_cache_key(_tight())
    assert hash(solver_cache_key(_tight())) == hash(solver_cache_key(_tight()))
    assert solver_cache_key(_tight()) != solver_cache_key(_loose())
    assert solver_cache_key(diffrax.Kvaerno5()) != solver_cache_key(diffrax.Kvaerno3())
    assert solver_cache_key(None) is None


def test_value_key_reads_nested_containers_and_arrays():
    """Every leaf kind the key walks: scalars by type (``True`` is not ``1``),
    numpy scalars by value, tuples and dicts by their items, arrays by their
    values."""
    from aquakin.integrate._cache import solver_cache_key

    assert solver_cache_key(True) != solver_cache_key(1)
    assert solver_cache_key(np.float64(0.5)) == solver_cache_key(np.float64(0.5))
    assert solver_cache_key((1.0, [2.0])) == solver_cache_key((1.0, [2.0]))
    assert solver_cache_key((1.0, [2.0])) != solver_cache_key((1.0, [3.0]))
    assert solver_cache_key({"a": 1}) == solver_cache_key({"a": 1})
    assert solver_cache_key({"a": 1}) != solver_cache_key({"a": 2})
    assert solver_cache_key(np.array([1.0, 2.0])) == solver_cache_key(jnp.asarray([1.0, 2.0]))
    assert solver_cache_key(np.array([1.0, 2.0])) != solver_cache_key(np.array([1.0, 2.5]))


def test_reactor_solve_with_a_second_solver_of_one_class_uses_its_own_settings(second_order):
    """The tight-Newton solve meets the closed form ``A = 1 / (1 + k t)`` to
    the Newton tolerance whether or not a loose solver of the same class ran
    first, and the loose solve after it keeps its own (different) answer."""
    _SOLVER_CACHE.clear()
    loose_first = _reactor_end(second_order, _loose())
    tight_after = _reactor_end(second_order, _tight())
    loose_after = _reactor_end(second_order, _loose())

    k = float(second_order.default_parameters()[0])
    exact = 1.0 / (1.0 + k * T_END)
    # Each implicit stage is solved to 1e-13, so the end state carries only the
    # ESDIRK truncation error of the (rtol = 1e-2) steps, far below it here.
    assert tight_after == pytest.approx(exact, rel=1e-9, abs=0)
    # The loose Newton iteration (tolerance 0.3) stops early and moves the
    # answer by about 1e-3 of it: the solves must not share a program.
    assert abs(loose_first - exact) > 1e-5 * exact
    assert loose_after == loose_first


def test_plant_solve_with_a_second_solver_of_one_class_uses_its_own_settings(second_order):
    """One plant solved with a loose then a tight Newton solver of one class
    gives, for the tight one, what a fresh plant gives with it (bit for bit),
    not the loose solve's answer."""
    plant = single_cstr_plant(second_order)
    loose = plant.solve((0.0, T_END), rtol=1e-2, integrator=IntegratorConfig(solver=_loose()))
    tight = plant.solve((0.0, T_END), rtol=1e-2, integrator=IntegratorConfig(solver=_tight()))
    fresh = single_cstr_plant(second_order).solve(
        (0.0, T_END), rtol=1e-2, integrator=IntegratorConfig(solver=_tight())
    )
    np.testing.assert_array_equal(np.asarray(tight.state), np.asarray(fresh.state))
    assert not np.array_equal(np.asarray(loose.state), np.asarray(tight.state))
