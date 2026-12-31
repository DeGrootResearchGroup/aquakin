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

A backward (adjoint) solve has the transposed matrix, and there the same states are
not zero but apart. The cotangent of an absent organism is the derivative by its seed,
which grows backward as the organism would forward, to 1e20 and more. It is in no other
state's equation, but the pivoted LU mixes the rows, and what it leaves in the others
is round-off of that size. :func:`solve_transposed` solves the others without it.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import jax.scipy.linalg as jsla
import lineax as lx


class BandCoupling(eqx.Module):
    """Which entries of a banded matrix are not zero, by its block rows.

    ``diagonal`` is ``(k, m, m)``, ``lower`` and ``upper`` ``(k - 1, m, m)``, each as
    :func:`couplings` marks them: the blocks of
    :class:`~aquakin.integrate.banded.BlockTridiagonalLU`, so finding the exact zeros
    costs the band and not the whole matrix.
    """

    diagonal: jnp.ndarray
    lower: jnp.ndarray
    upper: jnp.ndarray

    def reaches(self, on: jnp.ndarray) -> jnp.ndarray:
        """The rows with a nonzero in a column where ``on`` (``(n,)``) is true."""
        k, m, _ = self.diagonal.shape
        n = on.shape[0]
        blocks = jnp.zeros(k * m, self.diagonal.dtype).at[:n].set(on).reshape(k, m, 1)
        rows = self.diagonal @ blocks
        rows = rows.at[1:].add(self.lower @ blocks[:-1])
        rows = rows.at[:-1].add(self.upper @ blocks[1:])
        return rows.reshape(-1)[:n] > 0

    @property
    def T(self) -> BandCoupling:
        """The coupling of the transposed matrix."""
        across = (0, 2, 1)
        return BandCoupling(
            self.diagonal.transpose(across),
            self.upper.transpose(across),
            self.lower.transpose(across),
        )


def couplings(matrix: jnp.ndarray) -> jnp.ndarray:
    """1 where ``matrix`` is not zero and 0 where it is.

    Single-precision numbers and not booleans, because a matrix product counts the
    couplings of a row several times faster than a reduction of booleans finds one.
    """
    return (matrix != 0.0).astype(jnp.float32)


def _reaches(coupled: jnp.ndarray | BandCoupling, on: jnp.ndarray) -> jnp.ndarray:
    if isinstance(coupled, BandCoupling):
        return coupled.reaches(on)
    return coupled @ on.astype(coupled.dtype) > 0


def exact_zeros(coupled: jnp.ndarray | BandCoupling, b: jnp.ndarray) -> jnp.ndarray:
    """The unknowns of ``M x = b`` that are exactly zero because ``b`` is.

    Parameters
    ----------
    coupled : jnp.ndarray or BandCoupling
        ``couplings(M)``, shape ``(n, n)``, or the same by the blocks of a band.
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
        kept = zero & ~_reaches(coupled, ~zero)
        return kept, jnp.any(kept != zero)

    zero, _ = jax.lax.while_loop(lambda s: s[1], shrink, (b == 0.0, jnp.asarray(True)))
    return zero


def keep_exact_zeros(
    coupled: jnp.ndarray | BandCoupling, b: jnp.ndarray, x: jnp.ndarray
) -> jnp.ndarray:
    """``x``, the computed solution of ``M x = b``, with its exact zeros restored.

    ``b`` and ``x`` are ``(n,)`` or one system per row, ``(k, n)``. Where ``b`` has
    no zero, only that is checked."""

    def restore():
        if b.ndim == 1:
            return jnp.where(exact_zeros(coupled, b), 0.0, x)
        return jnp.where(jax.vmap(exact_zeros, in_axes=(None, 0))(coupled, b), 0.0, x)

    return jax.lax.cond(jnp.any(b == 0.0), restore, lambda: x)


def solve_transposed(matrix: jnp.ndarray, b: jnp.ndarray, state: jnp.ndarray) -> jnp.ndarray:
    """``x`` of ``matrix.T x = b``, the absent states' part solved apart from the rest.

    The absent states ``Z`` are the largest set that is 0 in ``state`` and whose rows
    of ``matrix`` couple only to each other (:func:`exact_zeros`). ``x_Z`` is then in
    no equation but its own, so the others are solved as if ``Z`` were not there, and
    ``x_Z`` from them: ``M_ZZ^T x_Z = b_Z - M_OZ^T x_O``. Without the blocks between
    the two, one factorization serves both and its pivoting cannot mix them.

    Parameters
    ----------
    matrix : jnp.ndarray
        The step's matrix ``I - h γ J``, shape ``(n, n)``, not transposed.
    b : jnp.ndarray
        Shape ``(n,)``.
    state : jnp.ndarray
        The state ``J`` was formed at, shape ``(n,)``.

    Returns
    -------
    jnp.ndarray
        Shape ``(n,)``. With no absent state it is the plain solve.
    """
    absent = exact_zeros(couplings(matrix), state)
    on_absent = absent[None, :] & ~absent[:, None]
    lu = jsla.lu_factor(jnp.where(on_absent, 0.0, matrix).T)
    x = jsla.lu_solve(lu, b)

    def with_the_rest():
        from_rest = jnp.where(on_absent, matrix, 0.0).T @ jnp.where(absent, 0.0, x)
        return x - jnp.where(absent, jsla.lu_solve(lu, from_rest), 0.0)

    return jax.lax.cond(jnp.any(absent), with_the_rest, lambda: x)


class ExactZeros(lx.AbstractLinearSolver):
    """A ``lineax`` solver whose solution keeps the exact zeros of ``solver``'s
    system (:func:`exact_zeros`)."""

    solver: lx.AbstractLinearSolver = lx.LU()

    def init(self, operator: lx.AbstractLinearOperator, options: dict[str, Any]):
        coupled = couplings(operator.as_matrix())
        return self.solver.init(operator, options), coupled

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
