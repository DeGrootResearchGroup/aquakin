"""Direct tests of the shared solve helpers in ``integrate/_solver.py`` and
``integrate/_cache.py`` whose branches no reactor solve in the fast tier takes.
"""

import diffrax
import jax.numpy as jnp
import optimistix as optx
import pytest

from aquakin import IntegratorConfig
from aquakin.integrate._cache import _SOLVER_CACHE, cached_jitted_solver
from aquakin.integrate._solver import (
    NEWTON_TOL_FACTOR,
    StageChord,
    build_implicit_solver,
    configured_solver,
    to_native_time,
    validate_t_eval,
)
from aquakin.integrate.colored_jacobian import ColoredVeryChord


def test_validate_t_eval_accepts_an_empty_grid_without_raising():
    """An empty ``t_eval`` has no range or order to check, so it passes even
    against a span it could not otherwise be compared with; a non-empty grid
    outside the same span is still refused."""
    assert validate_t_eval(jnp.asarray([]), 0.0, 1.0) is None
    with pytest.raises(ValueError, match="t_eval must lie within t_span"):
        validate_t_eval(jnp.asarray([2.0]), 0.0, 1.0)


def test_to_native_time_scales_t_eval_when_there_is_no_t_span():
    """With ``t_span=None`` only ``t_eval`` is converted: minutes to a native
    unit of seconds multiplies by 60."""
    t_span, t_eval, factor = to_native_time("s", "min", None, [0.5, 2.0])
    assert t_span is None
    assert factor == 60.0
    assert jnp.allclose(t_eval, jnp.asarray([30.0, 120.0]), rtol=1e-12)


def test_to_native_time_scales_t_span_when_there_is_no_t_eval():
    """With ``t_eval=None`` only the span is converted: hours to seconds."""
    t_span, t_eval, factor = to_native_time("s", "h", (0.0, 2.0), None)
    assert t_eval is None
    assert factor == 3600.0
    assert t_span == (0.0, 7200.0)


def test_colored_root_finder_is_used_verbatim_in_the_canonical_solver():
    """A supplied ``colored_root_finder`` replaces the decoupled ``VeryChord``
    that would otherwise be built from ``rtol`` / ``atol``: the canonical solver
    carries that exact object, with its own tolerances."""
    rf = diffrax.VeryChord(rtol=1e-3, atol=1e-3)
    solver = build_implicit_solver(1e-6, 1e-9, order=3, colored_root_finder=rf)
    assert isinstance(solver, diffrax.Kvaerno3)
    assert solver.root_finder is rf
    default = build_implicit_solver(1e-6, 1e-9, order=3)
    assert default.root_finder is not rf
    assert default.root_finder.rtol == pytest.approx(10.0 * 1e-6)


def test_colored_root_finder_is_injected_into_a_supplied_solver():
    """A user-supplied solver is honoured verbatim on the forward path, except
    that a colored root finder is still injected into it."""
    rf = diffrax.VeryChord(rtol=1e-3, atol=1e-3)
    supplied = diffrax.Kvaerno5()
    assert build_implicit_solver(1e-6, 1e-9, solver=supplied) is supplied
    injected = build_implicit_solver(1e-6, 1e-9, solver=supplied, colored_root_finder=rf)
    assert isinstance(injected, diffrax.Kvaerno5)
    # ``eqx.tree_at`` rebuilds the module, so compare the root finder's own
    # tolerances (1e-3), which differ from the decoupled default (10 * rtol).
    assert isinstance(injected.root_finder, diffrax.VeryChord)
    assert injected.root_finder.rtol == pytest.approx(1e-3)
    assert injected.root_finder.atol == pytest.approx(1e-3)


def test_a_none_cache_key_builds_every_time_and_caches_nothing():
    """A ``None`` key (an un-cacheable, traced call) bypasses the shared cache:
    the factory runs on every call and no entry is stored."""
    calls = []

    def build():
        calls.append(1)
        return lambda: len(calls)

    n_before = len(_SOLVER_CACHE)
    first = cached_jitted_solver(None, build)
    second = cached_jitted_solver(None, build)
    assert len(calls) == 2
    assert first is not second
    assert len(_SOLVER_CACHE) == n_before


def _cubic(x, args):
    """``x**3 + x - 2``, whose one real root is ``x = 1``."""
    return x**3 + x - 2.0


def test_a_persistent_chord_keeps_going_while_it_contracts():
    """From ``x0 = 1.05`` the chord iteration (the Jacobian frozen at ``x0``)
    contracts by a factor of about 0.07 per iteration but needs more than two
    iterations to meet its tolerance: the persistent chord converges to the
    root, where diffrax's test (``persistent=False``, the default) gives up
    after two iterations and reports divergence."""
    rf = StageChord(rtol=1e-6, atol=1e-6, persistent=True)
    sol = optx.root_find(_cubic, rf, jnp.asarray(1.05), throw=False, max_steps=10)
    assert sol.result == optx.RESULTS.successful
    assert int(sol.stats["num_steps"]) > 2
    assert float(sol.value) == pytest.approx(1.0, rel=1e-7, abs=0)

    for default in (StageChord(rtol=1e-6, atol=1e-6), diffrax.VeryChord(rtol=1e-6, atol=1e-6)):
        stock = optx.root_find(_cubic, default, jnp.asarray(1.05), throw=False, max_steps=10)
        assert stock.result == optx.RESULTS.nonlinear_divergence
        assert int(stock.stats["num_steps"]) == 2
        assert float(stock.value) == pytest.approx(1.0001261829586536, rel=1e-12, abs=0)


def test_a_persistent_chord_fails_once_it_stops_contracting():
    """From ``x0 = 0.2`` the frozen slope (1.12) is far below the slope at the
    root (4), so each correction overshoots by more than the last: the
    iteration reports divergence as soon as it sees that, rather than spending
    its step budget."""
    rf = StageChord(rtol=1e-6, atol=1e-6, persistent=True)
    sol = optx.root_find(_cubic, rf, jnp.asarray(0.2), throw=False, max_steps=10)
    assert sol.result == optx.RESULTS.nonlinear_divergence
    assert int(sol.stats["num_steps"]) < 10


def test_a_persistent_chord_too_slow_for_its_budget_fails():
    """From ``x0 = 1.5`` the iteration contracts by only about 0.5 per step,
    so ten iterations do not meet the tolerance: the root find fails on its
    step budget (and the integrator then shrinks the step), it does not
    return the unconverged iterate as a success."""
    rf = StageChord(rtol=1e-6, atol=1e-6, persistent=True)
    sol = optx.root_find(_cubic, rf, jnp.asarray(1.5), throw=False, max_steps=10)
    assert sol.result == optx.RESULTS.nonlinear_max_steps_reached


def test_the_default_solver_keeps_diffraxs_chord():
    """Without the opt-in every solve is built exactly as before: the default
    configuration resolves to no solver object, and the canonical solver's root
    finder is diffrax's own ``VeryChord`` at the decoupled tolerance."""
    assert configured_solver(IntegratorConfig()) is None
    solver = build_implicit_solver(1e-6, 1e-8, order=3)
    assert type(solver.root_finder) is diffrax.VeryChord
    assert solver.root_finder.rtol == pytest.approx(NEWTON_TOL_FACTOR * 1e-6)
    supplied = diffrax.Kvaerno5()
    assert configured_solver(IntegratorConfig(solver=supplied)) is supplied


@pytest.mark.parametrize("order, cls", [(3, diffrax.Kvaerno3), (5, diffrax.Kvaerno5)])
def test_persistent_newton_builds_the_canonical_solver_with_a_persistent_chord(order, cls):
    """``persistent_newton=True`` resolves to the canonical solver of ``order``
    with a persistent chord; ``build_implicit_solver`` then gives that chord the
    decoupled per-stage tolerance, as it does the default solver's, and keeps
    it persistent."""
    marker = configured_solver(IntegratorConfig(order=order, persistent_newton=True))
    assert type(marker) is cls
    built = build_implicit_solver(1e-6, 1e-8, order=order, solver=marker)
    assert type(built) is cls
    rf = built.root_finder
    assert type(rf) is StageChord and rf.persistent
    assert rf.rtol == pytest.approx(NEWTON_TOL_FACTOR * 1e-6)
    assert float(rf.atol) == pytest.approx(NEWTON_TOL_FACTOR * 1e-8)


def test_persistent_newton_reaches_a_colored_and_a_forced_root_finder():
    """The plant's sparsity-coloured root finder and the discrete adjoint's
    forced one replace the solver's root finder; both stay persistent when the
    solve asked for it, and keep their own tolerances."""
    marker = configured_solver(IntegratorConfig(persistent_newton=True))
    colored = StageChord(rtol=1e-3, atol=1e-3)
    built = build_implicit_solver(1e-6, 1e-8, solver=marker, colored_root_finder=colored)
    assert type(built.root_finder) is StageChord and built.root_finder.persistent
    assert built.root_finder.rtol == pytest.approx(1e-3)
    assert not colored.persistent  # the caller's object is left as it was
    forced = build_implicit_solver(1e-6, 1e-8, solver=marker, force_root_finder=True)
    assert forced.root_finder.persistent
    assert issubclass(ColoredVeryChord, StageChord)
    # Without the opt-in the coloured root finder is used as given.
    plain = build_implicit_solver(1e-6, 1e-8, order=3, colored_root_finder=colored)
    assert plain.root_finder is colored


def test_persistent_newton_refuses_an_explicit_solver():
    """It applies to the canonical solver, so an explicit ``solver`` with it is
    refused rather than silently left without it."""
    with pytest.raises(ValueError, match="persistent_newton applies to the canonical solver"):
        IntegratorConfig(solver=diffrax.Kvaerno5(), persistent_newton=True)


def test_persistent_newton_refuses_an_unknown_order():
    """The canonical solver exists only for the orders the table lists."""
    with pytest.raises(ValueError, match="order must be one of"):
        configured_solver(IntegratorConfig(order=4, persistent_newton=True))
