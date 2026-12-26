"""Linear solves that keep an exact zero exact.

A state that starts at zero, that nothing feeds and whose rate is zero while it is
zero (an organism with no inoculum) stays at zero. In an implicit step its row of
``M = I - h γ J`` couples it to no other state and its right-hand side is exactly
zero, so its solution is exactly zero too. A pivoted LU does not keep that: at a
large step it swaps the row for a larger one and leaves round-off, near 1e-17, in
its place, and an organism that could grow there then grows from it.

The rule is an identity, not an approximation. If a set ``Z`` of unknowns has
``b_Z = 0`` and its rows are zero in every column outside ``Z``, then
``M_ZZ x_Z = 0``, and ``x_Z = 0`` for a nonsingular ``M``. :func:`exact_zeros` finds
the largest such ``Z``. It is found from the right-hand side of each solve, so a
derivative by that state's start, whose right-hand side is not zero, is untouched.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.flatten_util
import jax.numpy as jnp
import lineax as lx


def exact_zeros(coupled: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """The unknowns of ``M x = b`` that are exactly zero because ``b`` is.

    Parameters
    ----------
    coupled : jnp.ndarray
        ``M != 0``, shape ``(n, n)``.
    b : jnp.ndarray
        Shape ``(n,)``.

    Returns
    -------
    jnp.ndarray
        Boolean ``(n,)``: the largest set of zero entries of ``b`` whose rows
        couple only to each other.
    """

    def shrink(state):
        zero, _ = state
        kept = zero & ~jnp.any(coupled & ~zero[None, :], axis=1)
        return kept, jnp.any(kept != zero)

    zero, _ = jax.lax.while_loop(lambda s: s[1], shrink, (b == 0.0, jnp.asarray(True)))
    return zero


def keep_exact_zeros(coupled: jnp.ndarray, b: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """``x``, the computed solution of ``M x = b``, with its exact zeros restored.

    ``b`` and ``x`` are ``(n,)`` or one system per row, ``(k, n)``. Where ``b`` has
    no zero, only that is checked."""

    def restore():
        if b.ndim == 1:
            return jnp.where(exact_zeros(coupled, b), 0.0, x)
        return jnp.where(jax.vmap(exact_zeros, in_axes=(None, 0))(coupled, b), 0.0, x)

    return jax.lax.cond(jnp.any(b == 0.0), restore, lambda: x)


class ExactZeros(lx.AbstractLinearSolver):
    """A ``lineax`` solver whose solution keeps the exact zeros of ``solver``'s
    system (:func:`exact_zeros`)."""

    solver: lx.AbstractLinearSolver = lx.LU()

    def init(self, operator: lx.AbstractLinearOperator, options: dict[str, Any]):
        return self.solver.init(operator, options), operator.as_matrix() != 0.0

    def compute(self, state, vector, options: dict[str, Any]):
        inner, coupled = state
        x, result, stats = self.solver.compute(inner, vector, options)
        b, _ = jax.flatten_util.ravel_pytree(vector)
        flat, unravel = jax.flatten_util.ravel_pytree(x)
        return unravel(keep_exact_zeros(coupled, b, flat)), result, stats

    def transpose(self, state, options: dict[str, Any]):
        inner, coupled = state
        inner, options = self.solver.transpose(inner, options)
        return (inner, coupled.T), options

    def conj(self, state, options: dict[str, Any]):
        inner, coupled = state
        inner, options = self.solver.conj(inner, options)
        return (inner, coupled), options

    def assume_full_rank(self):
        return self.solver.assume_full_rank()
