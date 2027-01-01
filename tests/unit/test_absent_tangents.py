"""The derivative of an absent state through one implicit step (#2159).

Two organisms that grow on a substrate and exchange with each other, both at 0, so
neither's row is alone. The step's derivative is differentiable both ways, so every
case is checked against the same step of the plain solver."""

import dataclasses

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.integrate._solver import build_implicit_solver, differentiable_through_rejections
from aquakin.integrate.absent_tangents import stage_increments

#: A start with the organisms and one without them.
PRESENT = jnp.array([20.0, 3.0, 0.5])
ABSENT = jnp.array([20.0, 0.0, 0.0])


def _rhs(t, y, p):
    """Substrate ``S`` and organisms ``X1`` and ``X2``; ``p`` is the decay of the
    substrate, a supply of ``X1`` alone, and the growth rate of both."""
    S, X1, X2 = y
    decay, supply, growth = p
    return jnp.array([
        -decay * S - S * (X1 + X2),
        growth * S * X1 + 3.0 * (X2 - X1) + supply,
        growth * S * X2 + 3.0 * (X1 - X2),
    ])


def _step(solver, y0, p):
    term = diffrax.ODETerm(_rhs)
    t0, t1 = jnp.asarray(0.0), jnp.asarray(0.001)
    state = solver.init(term, t0, t1, y0, p)
    y1, _, _, _, result = solver.step(term, t0, t1, y0, p, state, jnp.asarray(False))
    # A failed step's derivative is zero by another rule, which would hide this one.
    return jnp.where(result == diffrax.RESULTS.successful, y1, jnp.nan)


def _solvers(order):
    # A bounded loop over the stages differentiates both ways, as ``DirectAdjoint`` sets it.
    plain = dataclasses.replace(build_implicit_solver(1e-8, 1e-10, order=order),
                                scan_kind="bounded")
    return plain, differentiable_through_rejections(plain)


@pytest.fixture(scope="module")
def solvers():
    return _solvers(3)


P = jnp.array([0.4, 0.0, 0.7])


def _along(solver, y0, dy0, dp):
    return jax.jvp(lambda y, p: _step(solver, y, p), (y0, P), (dy0, dp))[1]


@pytest.mark.parametrize("order", [3, 5])
def test_what_moves_only_the_substrate_leaves_the_absent_ones_at_zero(order):
    _, wrapped = _solvers(order)
    by_decay = _along(wrapped, ABSENT, jnp.zeros(3), jnp.array([1.0, 0.0, 0.0]))
    np.testing.assert_array_equal(by_decay[1:], 0.0)
    # S = 20 exp(-decay t), by the decay rate.
    assert float(by_decay[0]) == pytest.approx(-0.001 * 20.0 * np.exp(-0.0004), rel=1e-6)


@pytest.mark.parametrize("dy0, dp", [
    ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),  # the supply of X1, which reaches X2 by exchange alone
    ([0.0, 1.0, 0.0], [0.0, 0.0, 0.0]),  # the seed of X1
    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),  # the seed of X2, with the decay rate
], ids=["supply", "seed X1", "seed X2"])
def test_a_derivative_that_is_not_zero_is_kept(solvers, dy0, dp):
    """Each is the plain step's, in the organism it enters and in the one it reaches through
    the other."""
    plain, wrapped = solvers
    found = _along(wrapped, ABSENT, jnp.array(dy0), jnp.array(dp))
    assert np.all(np.abs(found[1:]) > 1e-9)
    np.testing.assert_allclose(found, _along(plain, ABSENT, jnp.array(dy0), jnp.array(dp)),
                               rtol=1e-12, atol=1e-16)


def test_present_organisms_keep_their_derivative(solvers):
    """To the last bit but for how each step is compiled."""
    plain, wrapped = solvers
    for dp in jnp.eye(3):
        np.testing.assert_allclose(_along(wrapped, PRESENT, jnp.zeros(3), dp),
                                   _along(plain, PRESENT, jnp.zeros(3), dp), rtol=1e-14, atol=0)


@pytest.mark.parametrize("y0", [ABSENT, PRESENT], ids=["absent", "present"])
def test_reverse_mode_is_the_plain_step_s(solvers, y0):
    """The zeros are put back in the forward derivative alone: the transpose, in which a
    seed's derivative is not 0, is the plain step's."""
    plain, wrapped = solvers
    by_y0, by_p = jax.jacrev(lambda y, p: _step(wrapped, y, p), argnums=(0, 1))(y0, P)
    plain_y0, plain_p = jax.jacrev(lambda y, p: _step(plain, y, p), argnums=(0, 1))(y0, P)
    np.testing.assert_allclose(by_y0, plain_y0, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(by_p, plain_p, rtol=1e-13, atol=1e-16)
    assert abs(float(by_y0[0, 1])) > 1e-3


def test_each_member_of_a_batch_is_its_own(solvers):
    """One start has the organisms and the other does not."""
    _, wrapped = solvers
    dp = jnp.array([1.0, 0.0, 0.0])
    both = jax.vmap(lambda y0: _along(wrapped, y0, jnp.zeros(3), dp))(jnp.stack([ABSENT, PRESENT]))
    np.testing.assert_array_equal(both[0, 1:], 0.0)
    alone = _along(wrapped, PRESENT, jnp.zeros(3), dp)
    assert np.all(np.abs(alone) > 1e-9)
    np.testing.assert_allclose(both[1], alone, rtol=1e-12)


def test_a_step_with_no_stage_equations_to_check_has_none():
    """An explicit step keeps the zeros itself; the implicit Euler step is no Runge--Kutta
    tableau; and a state that is not one array has no rows to compare."""
    term, t = diffrax.ODETerm(_rhs), jnp.asarray(0.0)
    assert stage_increments(diffrax.Tsit5, term, t, t, ABSENT, P) is None
    assert stage_increments(diffrax.ImplicitEuler, term, t, t, ABSENT, P) is None
    assert stage_increments(diffrax.Kvaerno3, term, t, t, (ABSENT, ABSENT), P) is None
    assert stage_increments(diffrax.Kvaerno3, term, t, t, ABSENT, P) is not None


_MODES = {"forward": jax.jacfwd, "reverse": jax.jacrev}


@pytest.mark.parametrize("outer, inner, y0", [
    *((outer, inner, ABSENT) for outer in _MODES for inner in _MODES),
    ("forward", "forward", PRESENT),
], ids=["ff", "fr", "rf", "rr", "ff present"])
def test_a_second_derivative_is_the_plain_step_s_in_every_order(solvers, outer, inner, y0):
    """By the start and the parameters, each with each. An organism's derivative by its
    growth rate is 0 and that one's by its seed is not, nor is the substrate's: a zero of
    the first derivative is not one of the second."""
    def hessian(solver):
        step = lambda z: _step(solver, z[:3], z[3:])
        return jax.jit(_MODES[outer](_MODES[inner](step)))(jnp.concatenate([y0, P]))

    plain, wrapped = solvers
    found = hessian(wrapped)
    np.testing.assert_allclose(found, hessian(plain), rtol=1e-9, atol=1e-13)
    seed, growth = 1, 5
    assert abs(float(found[1, seed, growth])) > 0.01
    if outer == inner == "forward" and y0 is ABSENT:
        # The decay of the substrate by itself moves neither organism, twice over.
        np.testing.assert_array_equal(found[1:, 3, 3], 0.0)


def test_the_order_of_two_different_inputs_does_not_matter(solvers):
    """The seed inside and the growth rate outside, where the inner derivative has nothing
    of the growth rate, and the other way round; then a third derivative."""
    plain, wrapped = solvers

    def along(solver, *inputs):
        f = lambda seed, decay, growth: _step(
            solver, ABSENT.at[1].set(seed), jnp.array([decay, 0.0, growth]))
        for i in inputs:
            f = jax.jacfwd(f, i)
        return jax.jit(f)(0.0, 0.4, 0.7)

    for inputs in ((0, 2), (2, 0), (2, 0, 1)):
        expected = along(plain, *inputs)
        assert abs(float(expected[1])) > 1e-9
        np.testing.assert_allclose(along(wrapped, *inputs), expected, rtol=1e-8, atol=1e-15)
