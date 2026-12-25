"""Each implicit step forms the state Jacobian once.

diffrax asks the root finder for an operator twice per step, the first time at a
zero implicit weight, where it is the identity and no Jacobian is needed
(``StageChord.init``). These tests count the Jacobians a solve forms, on every
way aquakin forms one.
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import IntegratorConfig
from aquakin.integrate._common import build_implicit_solver
from aquakin.integrate._solver import NEWTON_TOL_FACTOR, configured_solver
from aquakin.integrate.banded import BlockTridiagonalLU
from aquakin.integrate.colored_jacobian import colored_implicit_solver

RTOL, ATOL, N = 1e-5, 1e-8, 12


class _Counted:
    """A stiff tridiagonal right-hand side that counts its linearizations."""

    def __init__(self):
        self.linearizations = 0
        rates = jnp.logspace(0, 4, N)

        def field(y, k):
            left = jnp.concatenate([jnp.ones(1), y[:-1]])
            return k * rates * (left - y) - y**2

        @jax.custom_jvp
        def counted(y, k):
            return field(y, k)

        @counted.defjvp
        def rule(primals, tangents):
            jax.debug.callback(self._add)
            return jax.jvp(field, primals, tangents)

        self.rhs = lambda t, y, k: counted(y, k)

    def _add(self):
        self.linearizations += 1


def _solve(rhs, solver, k=1.0):
    return diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        solver,
        t0=0.0,
        t1=1.0,
        dt0=1e-4,
        y0=jnp.full(N, 0.1),
        args=jnp.asarray(k),
        stepsize_controller=diffrax.PIDController(rtol=RTOL, atol=ATOL),
    )


def _dense(rhs, order):
    return build_implicit_solver(RTOL, ATOL, order=order)


def _persistent(rhs, order):
    marker = configured_solver(IntegratorConfig(order=order, persistent_newton=True))
    return build_implicit_solver(RTOL, ATOL, order=order, solver=marker)


def _banded(rhs, order):
    args = (jnp.asarray(0.0), jnp.zeros(N), jnp.asarray(1.0))
    solver = colored_implicit_solver(rhs, args, rtol=RTOL, atol=ATOL, order=order)
    assert isinstance(solver.root_finder.linear_solver, BlockTridiagonalLU)
    return solver


@pytest.mark.parametrize("order", [3, 5])
@pytest.mark.parametrize("build", [_dense, _persistent, _banded])
def test_a_step_forms_one_jacobian(build, order):
    """One linearization per attempted step, rejected ones included: dense, with
    the persistent iteration, and coloured with the banded solve."""
    counted = _Counted()
    solver = build(counted.rhs, order)
    jax.effects_barrier()
    counted.linearizations = 0
    sol = _solve(counted.rhs, solver)
    jax.effects_barrier()
    assert int(sol.stats["num_steps"]) >= 10  # enough steps to tell one from two
    assert counted.linearizations == int(sol.stats["num_steps"])


@pytest.mark.parametrize("order", [3, 5])
def test_the_steps_are_those_of_diffraxs_own_chord(order):
    """The saved Jacobian was never solved with: against diffrax's ``VeryChord``
    at the same tolerances, the steps and the end state are the same."""
    counted = _Counted()
    solver = _dense(counted.rhs, order)
    chord = diffrax.VeryChord(rtol=NEWTON_TOL_FACTOR * RTOL, atol=NEWTON_TOL_FACTOR * ATOL)
    reference = eqx.tree_at(lambda s: s.root_finder, solver, chord)
    ours, theirs = _solve(counted.rhs, solver), _solve(counted.rhs, reference)
    for count in ("num_accepted_steps", "num_rejected_steps"):
        assert int(ours.stats[count]) == int(theirs.stats[count])
    np.testing.assert_allclose(ours.ys, theirs.ys, rtol=1e-13, atol=0)


def test_a_batch_of_solves_forms_one_jacobian_per_step_each():
    """Under ``vmap`` the implicit weight is still one number, so the choice stays
    a branch: a batch forms one Jacobian per solve and loop iteration."""
    counted = _Counted()
    solver = _dense(counted.rhs, 3)
    ks = jnp.array([0.5, 1.0, 2.0])
    sol = jax.vmap(lambda k: _solve(counted.rhs, solver, k))(ks)
    jax.effects_barrier()
    iterations = int(np.max(sol.stats["num_steps"]))
    assert counted.linearizations in (iterations, 3 * iterations)
    for k, y in zip(ks, sol.ys, strict=True):
        np.testing.assert_allclose(y, _solve(counted.rhs, solver, k).ys, rtol=1e-12)
