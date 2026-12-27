"""Direct tests of the shared solve helpers in ``integrate/_solver.py`` and
``integrate/_cache.py`` whose branches no reactor solve in the fast tier takes.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest

from aquakin import IntegratorConfig
from aquakin.integrate._cache import _SOLVER_CACHE, cached_jitted_solver
from aquakin.integrate._solver import (
    NEWTON_TOL_FACTOR,
    StageChord,
    build_implicit_solver,
    configured_solver,
    differentiable_through_rejections,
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
    root, where the default chord (``persistent=False``), like diffrax's, gives
    up after two iterations and reports divergence."""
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


@jax.custom_jvp
def _stale_line(x, ratio):
    """``(1 - ratio) x``, whose reported slope is 1: a linear stage solved with a
    stale Jacobian, where each iteration multiplies the error by ``ratio``."""
    return (1.0 - ratio) * x


@_stale_line.defjvp
def _stale_line_jvp(primals, tangents):
    return _stale_line(*primals), tangents[0]


def _two_stale_iterations(ratio, correction, persistent=False):
    """Solve :func:`_stale_line` from the start whose second correction is
    ``correction`` times the tolerance; the root is 0, so the value is the error."""
    x0 = correction / abs(ratio * (1.0 - ratio))
    rf = StageChord(rtol=0.0, atol=1.0, persistent=persistent)
    return optx.root_find(_stale_line, rf, jnp.asarray(x0), args=ratio, throw=False, max_steps=2)


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("ratio", [0.95, 0.999, 1.001, 1.5, 3.0])
def test_a_stage_is_accepted_on_its_remaining_error(ratio, persistent):
    """A stage converges when the error left after its last correction is below
    ``kappa`` (0.01), whatever the ratio of its two corrections.

    With corrections at round-off size (1e-9) every ratio converges, the growing
    ones included: refusing those stalls a solve near its steady state. With a
    second correction just below ``kappa`` (0.009) the error left is 0.171, 8.99,
    9.01, 0.027 and 0.0135 at these ratios, so every one is refused: accepting on
    the size of the correction alone would pass them all."""
    small = _two_stale_iterations(ratio, 1e-9, persistent)
    assert small.result == optx.RESULTS.successful
    assert abs(float(small.value)) == pytest.approx(1e-9 * ratio / abs(1.0 - ratio), rel=1e-6)

    large = _two_stale_iterations(ratio, 0.009, persistent)
    assert large.result != optx.RESULTS.successful
    assert abs(float(large.value)) > 0.01


@jax.custom_jvp
def _constant(x, value):
    """``value`` whatever ``x`` is, with a reported slope of 1: every correction is
    the same number."""
    return jnp.broadcast_to(value, x.shape)


@_constant.defjvp
def _constant_jvp(primals, tangents):
    return _constant(*primals), tangents[0]


@pytest.mark.parametrize("persistent", [False, True])
def test_a_correction_too_small_to_move_the_iterate_ends_the_stage(persistent):
    """A residual of 1e-17 on an iterate near 1 changes nothing, so the next
    correction repeats it and their ratio is exactly 1: the stage has converged, at a
    tolerance (1e-15) that leaves the correction above the smallest size accepted
    outright. The same ratio on a correction that does move the iterate, in one
    entry of two, is refused."""
    rf = StageChord(rtol=0.0, atol=1e-15, persistent=persistent)
    start = jnp.array([1.0, 2.0])
    still = optx.root_find(_constant, rf, start, args=1e-17, throw=False, max_steps=4)
    assert still.result == optx.RESULTS.successful
    np.testing.assert_array_equal(still.value, start)
    moving = optx.root_find(
        _constant, rf, start, args=jnp.array([1e-17, 1e-3]), throw=False, max_steps=4
    )
    assert moving.result != optx.RESULTS.successful


def test_the_default_solver_uses_the_stage_chord():
    """Without the opt-in the default configuration resolves to no solver object,
    and the canonical solver's root finder is a non-persistent
    :class:`StageChord` at the decoupled tolerance. A supplied solver is kept."""
    assert configured_solver(IntegratorConfig()) is None
    solver = build_implicit_solver(1e-6, 1e-8, order=3)
    assert type(solver.root_finder) is StageChord
    assert not solver.root_finder.persistent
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


def _half_order_step(solver, k, dt):
    """One step of ``dy/dt = -k sqrt(y)`` from ``y = 1e-3``: undefined (NaN)
    once a stage iterate goes negative, which a long enough step does."""
    term = diffrax.ODETerm(lambda t, y, k: -k * jnp.sqrt(y))
    # Times as arrays, as diffeqsolve passes them.
    t0, t1, y0 = jnp.asarray(0.0), jnp.asarray(dt), jnp.array([1e-3])
    state = solver.init(term, t0, t1, y0, k)
    return solver.step(term, t0, t1, y0, k, state, jnp.asarray(False))


def _step_tangent(solver, dt):
    """The step's ``(y1, result)`` and the derivative of ``y1`` in ``k`` at 1,
    by reverse mode, as the default adjoint differentiates it."""

    def y1_and_result(k):
        y1, _, _, _, result = _half_order_step(solver, k, dt)
        return y1, result

    y1, pullback, result = jax.vjp(y1_and_result, jnp.asarray(1.0), has_aux=True)
    (dy1_dk,) = pullback(jnp.ones_like(y1))
    return y1, result, dy1_dk


def test_a_failed_step_has_a_zero_tangent_and_an_ordinary_step_its_own():
    """``differentiable_through_rejections`` changes only the derivative of a
    step whose stage solve failed, which the step controller always rejects:
    that one is zero instead of NaN, and every other step's value and tangent
    are the unwrapped solver's, bit for bit."""
    plain = build_implicit_solver(1e-6, 1e-9, order=3)
    wrapped = differentiable_through_rejections(plain)
    # A long step drives the stage negative: the root find fails on NaN.
    y1, result, dy1 = _step_tangent(wrapped, 10.0)
    assert result != diffrax.RESULTS.successful
    assert jnp.isnan(y1).all()  # the forward value is the unwrapped step's
    assert float(dy1) == 0.0
    # A short step converges: its value and tangent are the plain solver's.
    y1, result, dy1 = _step_tangent(wrapped, 1e-3)
    y1_plain, result_plain, dy1_plain = _step_tangent(plain, 1e-3)
    assert result == diffrax.RESULTS.successful == result_plain
    assert jnp.array_equal(y1, y1_plain)
    assert jnp.array_equal(dy1, dy1_plain)
    # A closed form backs the tangent: y = (sqrt(y0) - k t / 2)^2, so
    # dy/dk = -t (sqrt(y0) - k t / 2) at k = 1, t = 1e-3.
    sqrt_y0 = 1e-3 ** 0.5
    assert float(dy1) == pytest.approx(-1e-3 * (sqrt_y0 - 0.5e-3), rel=1e-5)


def test_a_batch_mixing_failed_and_ordinary_steps_keeps_each_ones_derivative():
    """Under ``vmap`` one batch can hold a failed and an ordinary step (parameter
    draws, say). The failed one's derivative is zero; the ordinary one's is the
    plain solver's, to round-off (it is linearized in the batch's branch)."""
    plain = build_implicit_solver(1e-6, 1e-9, order=3)
    wrapped = differentiable_through_rejections(plain)
    dts = jnp.asarray([10.0, 1e-3])
    _, result, dy1 = jax.vmap(lambda dt: _step_tangent(wrapped, dt))(dts)
    ok = result == diffrax.RESULTS.successful
    assert not bool(ok[0]) and bool(ok[1])
    _, _, dy1_plain = _step_tangent(plain, 1e-3)
    assert float(dy1[0]) == 0.0
    assert float(dy1[1]) == pytest.approx(float(dy1_plain), rel=1e-12, abs=0)


def test_differentiable_through_rejections_keeps_the_solver_and_its_fields():
    """A Runge--Kutta solver comes back as a subclass of its own class with the
    same root finder, one class per solver class; any other solver unchanged."""
    plain = build_implicit_solver(1e-6, 1e-9, order=5)
    wrapped = differentiable_through_rejections(plain)
    assert isinstance(wrapped, diffrax.Kvaerno5)
    assert wrapped.root_finder is plain.root_finder
    assert type(differentiable_through_rejections(plain)) is type(wrapped)
    euler = diffrax.Euler()
    assert differentiable_through_rejections(euler) is euler


@pytest.mark.parametrize(
    ("solver", "outruns"),
    [
        (diffrax.Kvaerno3(), False),
        (diffrax.Kvaerno4(), True),
        (diffrax.Kvaerno5(), True),
        (diffrax.ImplicitEuler(), False),
        (diffrax.Tsit5(), False),
    ],
    ids=["Kvaerno3", "Kvaerno4", "Kvaerno5", "ImplicitEuler", "Tsit5"],
)
def test_outruns_dense_output(solver, outruns):
    """Only a solver of higher order than the cubic Hermite dense output it
    saves with lands on its save times: Kvaerno4 / 5. Kvaerno3 matches it,
    implicit Euler has a linear one of its own order, Tsit5 its own
    fourth-order one."""
    from aquakin.integrate._solver import outruns_dense_output

    assert outruns_dense_output(solver) is outruns
