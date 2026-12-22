"""Quadratures integrated beside a solve from its own stages (``aquakin.integrate.quadrature``).

A quadrature ``q(t) = ∫ g(s, y(s)) ds`` rides along a Runge--Kutta solve
without changing it: the state's saved rows, steps and gradient are those of
the plain solve, bit for bit, and ``q`` is the integral of ``g`` along the
solve's own discrete trajectory.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest

import aquakin  # noqa: F401  # enables x64 before jax is used
from aquakin.integrate._solver import _run_diffeqsolve
from aquakin.integrate.quadrature import (
    Quadrature,
    QuadratureSolver,
    StateBlockNorm,
    split_quadrature,
)

RTOL = 1e-8
K = 2.0
T_END = 3.0
SAVES = jnp.linspace(0.0, T_END, 7)  # interior saves are read from the dense output


def _decay(t, y, k):
    """First-order decay ``dA/dt = -k·A``."""
    return -k * y


def _decayed(t, y, k):
    """What decay removes per unit time, ``k·A``: its running integral is ``A0 − A(t)``."""
    return k * y


def _robertson(t, y, args):
    """Robertson's stiff chemical kinetics (three species, rates over nine decades)."""
    y1, y2, y3 = y
    return jnp.stack(
        [
            -0.04 * y1 + 1e4 * y2 * y3,
            0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2**2,
            3e7 * y2**2,
        ]
    )


def _robertson_flux(t, y, args):
    """Two running integrals of the Robertson state: the third species' production
    and a time-weighted first species."""
    return jnp.stack([3e7 * y[1] ** 2, t * y[0]])


def _solve(rhs, y0, args, *, t1=T_END, saveat=None, order=3, rtol=RTOL, atol=1e-10, solver=None):
    return _run_diffeqsolve(
        rhs,
        t0=0.0,
        t1=t1,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(ts=SAVES) if saveat is None else saveat,
        rtol=rtol,
        atol=atol,
        order=order,
        solver=solver,
    )


@pytest.mark.parametrize("order", [3, 5])
def test_decay_quadrature_is_the_mass_the_decay_removed(order):
    """``q(t) = ∫ k·A ds`` is ``A0 − A(t)``: against the closed form
    ``A0·(1 − exp(−k·t))`` to a decade above ``rtol``, and against the solve's
    own ``A`` to round-off at every save. For a linear right-hand side the stage
    solve is exact, so the solve's discrete ``A`` and ``q`` conserve
    ``A + q`` exactly, the interpolated saves included."""
    y0 = jnp.array([1.0])
    sol = _solve(Quadrature(_decay, _decayed, 1), y0, K, order=order)
    A, q = split_quadrature(sol.ys, 1)
    expected = 1.0 - np.exp(-K * np.asarray(SAVES))
    np.testing.assert_allclose(np.asarray(q[:, 0]), expected, rtol=0, atol=10 * RTOL)
    np.testing.assert_allclose(np.asarray(A[:, 0] + q[:, 0]), 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize("order", [3, 5])
def test_a_time_weighted_quadrature_reads_each_stage_at_its_own_time(order):
    """``∫ s·k·A ds = A0·(1 − exp(−k·t)·(1 + k·t)) / k``: the integrand is read at
    each stage's own time ``t_n + c_i·h``, so the quadrature keeps the solver's
    order; reading every stage at the step's start would be first order."""
    y0 = jnp.array([1.0])
    sol = _solve(Quadrature(_decay, lambda t, y, k: t * k * y, 1), y0, K, order=order)
    _, q = split_quadrature(sol.ys, 1)
    t = np.asarray(SAVES)
    expected = (1.0 - np.exp(-K * t) * (1.0 + K * t)) / K
    np.testing.assert_allclose(np.asarray(q[:, 0]), expected, rtol=0, atol=10 * RTOL)


@pytest.mark.parametrize("order", [3, 5])
def test_quadratures_leave_a_stiff_solve_bit_identical(order):
    """Robertson's stiff kinetics with two quadratures riding along: the saved
    states (interpolated saves included), the accepted and rejected step counts
    are those of the plain solve, exactly. The quadrature rows are not in the
    Newton system, their error is zero and the step norm reads only the state."""
    y0 = jnp.array([1.0, 0.0, 0.0])
    saveat = diffrax.SaveAt(ts=jnp.linspace(0.0, 40.0, 9))
    atol = jnp.array([1e-8, 1e-14, 1e-8])  # per entry, as the plant's: extended over the rows
    plain = _solve(_robertson, y0, None, t1=40.0, saveat=saveat, order=order, rtol=1e-6, atol=atol)
    quad = _solve(
        Quadrature(_robertson, _robertson_flux, 2), y0, None, t1=40.0, saveat=saveat,
        order=order, rtol=1e-6, atol=atol,
    )
    states, _ = split_quadrature(quad.ys, 2)
    assert np.array_equal(np.asarray(states), np.asarray(plain.ys))
    for stat in ("num_steps", "num_accepted_steps", "num_rejected_steps"):
        assert int(quad.stats[stat]) == int(plain.stats[stat]), stat


def test_a_quadrature_of_a_stiff_solve_tracks_its_state():
    """The first Robertson quadrature integrates the third species' only
    production, so it equals ``y3(t)`` (from ``y3(0) = 0``) to the solve's
    accuracy: the quadrature reads the solver's stages, not the saves."""
    y0 = jnp.array([1.0, 0.0, 0.0])
    saveat = diffrax.SaveAt(ts=jnp.linspace(0.0, 40.0, 9))
    sol = _solve(
        Quadrature(_robertson, _robertson_flux, 2), y0, None, t1=40.0, saveat=saveat,
        order=5, rtol=1e-8, atol=1e-12,
    )
    states, q = split_quadrature(sol.ys, 2)
    np.testing.assert_allclose(np.asarray(q[:, 0]), np.asarray(states[:, 2]), rtol=1e-6, atol=1e-12)


def test_quadrature_gradient_matches_the_closed_form():
    """Reverse mode through the solve: ``dq(T)/dk = A0·T·exp(−k·T)`` for the
    decayed mass, and the gradient of the state's own ``A(T)`` is the plain
    solve's, bit for bit (the quadrature adds only zero cotangents to it)."""
    y0 = jnp.array([1.0])
    last = diffrax.SaveAt(t1=True)

    def final(k, rhs):
        return _solve(rhs, y0, k, saveat=last).ys[-1]

    quad = Quadrature(_decay, _decayed, 1)
    dq_dk = jax.grad(lambda k: final(k, quad)[1])(K)
    assert float(dq_dk) == pytest.approx(T_END * np.exp(-K * T_END), rel=1e-6, abs=0)
    dA_plain = jax.grad(lambda k: final(k, _decay)[0])(K)
    dA_quad = jax.grad(lambda k: final(k, quad)[0])(K)
    assert float(dA_quad) == float(dA_plain)


def test_an_explicit_runge_kutta_solver_carries_quadratures_too():
    """An explicit tableau (no diagonal, Tsit5) gives the stages the same way:
    the decayed mass is ``A0 − A(t)`` to round-off and the closed form to a
    decade above ``rtol``, and the state is the plain Tsit5 solve's."""
    y0 = jnp.array([1.0])
    tsit5 = diffrax.Tsit5()
    plain = _solve(_decay, y0, K, solver=tsit5)
    sol = _solve(Quadrature(_decay, _decayed, 1), y0, K, solver=tsit5)
    A, q = split_quadrature(sol.ys, 1)
    assert np.array_equal(np.asarray(A), np.asarray(plain.ys))
    np.testing.assert_allclose(np.asarray(A[:, 0] + q[:, 0]), 1.0, rtol=0, atol=1e-14)
    expected = 1.0 - np.exp(-K * np.asarray(SAVES))
    np.testing.assert_allclose(np.asarray(q[:, 0]), expected, rtol=0, atol=10 * RTOL)


def test_quadrature_solver_reports_the_inner_order_and_the_joined_field():
    """The wrapper is of its inner solver's order and error order, and its
    vector field on ``[y; q]`` is ``[rhs(t, y); 0]``."""
    rhs = Quadrature(_decay, _decayed, 1)
    _, solver, yq0, atol, _ = rhs.augment(_decay, diffrax.Kvaerno5(), jnp.array([0.5]), 1e-9)
    term = diffrax.ODETerm(rhs)
    plain = diffrax.ODETerm(_decay)
    assert solver.order(term) == diffrax.Kvaerno5().order(plain) == 5
    assert solver.error_order(term) == diffrax.Kvaerno5().error_order(plain)
    np.testing.assert_array_equal(np.asarray(yq0), [0.5, 0.0])
    assert atol == 1e-9  # a scalar atol is left as it is
    field = solver.func(term, 0.0, jnp.array([0.5, 0.3]), K)
    np.testing.assert_array_equal(np.asarray(field), [-K * 0.5, 0.0])


def test_the_inner_step_gets_the_plain_solves_own_term():
    """The state is stepped on exactly the term a plain solve hands its solver:
    an ``ODETerm`` of the state's own right-hand side, inside whatever wrapped
    the quadrature's term (diffrax wraps it for the direction of time). Reading
    the joined field and slicing gives the same values, but under the coloured
    Jacobian's linearization it compiled to differently rounded arithmetic and
    moved a BSM2 solve by 4e-15 relative."""
    solver = QuadratureSolver(diffrax.Kvaerno3(), 1, _decayed, 1)
    wrapped = (diffrax.ODETerm(Quadrature(_decay, _decayed, 1)), "other")
    state_terms = solver._state_terms(wrapped)
    assert isinstance(state_terms[0], diffrax.ODETerm)
    assert state_terms[0].vector_field is _decay
    assert state_terms[1] == "other"


def test_quadratures_need_a_runge_kutta_solver():
    """The quadrature is built from a Butcher tableau's stages, so a solver
    without one is refused by name."""
    with pytest.raises(TypeError, match=r"Runge--Kutta solver with one Butcher tableau.*got Euler"):
        _solve(Quadrature(_decay, _decayed, 1), jnp.array([1.0]), K, solver=diffrax.Euler())


def test_state_block_norm_reads_only_the_state():
    """The step norm is the controller's default RMS norm over the state's
    entries alone, whatever the quadrature rows hold."""
    error = jnp.array([3.0, 4.0, 1e9, -7.0])
    assert float(StateBlockNorm(2)(error)) == float(optx.rms_norm(error[:2]))
    assert float(StateBlockNorm(2)(error)) == pytest.approx(np.sqrt(12.5), rel=1e-15)
