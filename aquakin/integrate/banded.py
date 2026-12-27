"""A block-tridiagonal LU solve for the banded matrices of a line of cells.

The implicit step of a method-of-lines system on a line of cells solves with
``I - gamma.dt.J``, where ``J`` couples each cell only to a few neighbours: the
matrix is **banded**, with every nonzero within ``b`` of the diagonal. Cutting
the rows and columns into consecutive blocks of ``m >= b`` makes it **block
tridiagonal** -- a block row touches only its own block and its two neighbours
-- and block Gaussian elimination (the block Thomas algorithm) factorizes it in
``O(n m^2)`` work instead of the ``O(n^3)`` of a dense LU:

.. math::

    D'_0 = D_0, \\qquad D'_i = D_i - L_i\\,{D'_{i-1}}^{-1} U_{i-1},

with each ``D'_i`` factorized by a dense, partially pivoted LU. The solve is
one forward and one backward sweep over the blocks.

Pivoting stays inside a block: a row is never exchanged with a row of another
block. That is stable when the off-diagonal blocks are small next to the
diagonal ones, as for ``I - gamma.dt.J`` with transport between cells (a
diagonally dominant coupling) and the reactions, however stiff, inside a cell's
own block. A poor factorization would only slow the chord iteration that uses
it, which the step controller answers by shortening the step.

:func:`linear_solver_for` picks this solver when a sparsity pattern is narrow
enough to gain from it, and a dense ``lineax.LU`` otherwise.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import lineax as lx
import numpy as np

from aquakin.integrate.exact_zeros import BandCoupling, ExactZeros, couplings, keep_exact_zeros

__all__ = ["BlockTridiagonalLU", "band_widths", "exact_solver_for", "linear_solver_for"]

# The fewest blocks for which the block solve is used: with fewer, the matrix is
# nearly a dense one, and the dense LU's single factorization is as cheap.
MIN_BLOCKS = 4


def band_widths(pattern: np.ndarray) -> tuple[int, int]:
    """The lower and upper bandwidths of a square sparsity pattern.

    Parameters
    ----------
    pattern : np.ndarray
        Boolean ``(n, n)`` pattern.

    Returns
    -------
    (int, int)
        The largest ``i - j`` and the largest ``j - i`` over the nonzero
        entries ``(i, j)``; ``(0, 0)`` for a diagonal or empty pattern.
    """
    rows, cols = np.nonzero(np.asarray(pattern))
    if rows.size == 0:
        return 0, 0
    return max(int((rows - cols).max()), 0), max(int((cols - rows).max()), 0)


def linear_solver_for(pattern: np.ndarray) -> lx.AbstractLinearSolver:
    """The linear solver for an implicit step whose Jacobian has this pattern.

    A :class:`BlockTridiagonalLU` when the pattern's band leaves at least
    :data:`MIN_BLOCKS` blocks, otherwise a dense ``lineax.LU``.

    Parameters
    ----------
    pattern : np.ndarray
        Boolean ``(n, n)`` sparsity pattern of the Jacobian.

    Returns
    -------
    lineax.AbstractLinearSolver
    """
    n = np.shape(pattern)[0]
    block = max(*band_widths(pattern), 1)
    if -(-n // block) < MIN_BLOCKS:
        return lx.LU()
    return BlockTridiagonalLU(block=block)


def exact_solver_for(pattern: np.ndarray) -> lx.AbstractLinearSolver:
    """:func:`linear_solver_for`'s choice for an implicit step, which keeps an exact
    zero exact (:mod:`aquakin.integrate.exact_zeros`): the banded solver does so
    itself, the dense LU through its wrapper."""
    solver = linear_solver_for(pattern)
    return solver if isinstance(solver, BlockTridiagonalLU) else ExactZeros(solver)


def _blocks(matrix: jnp.ndarray, block: int):
    """The diagonal, sub- and super-diagonal blocks of ``matrix``.

    The matrix is padded with an identity to a whole number of blocks.
    Returns ``(D, L, U)`` of shapes ``(k, m, m)``, ``(k - 1, m, m)`` and
    ``(k - 1, m, m)``, ``L[i]`` coupling block row ``i + 1`` to block ``i`` and
    ``U[i]`` block row ``i`` to block ``i + 1``.
    """
    n = matrix.shape[0]
    k = -(-n // block)
    pad = k * block - n
    padded = jnp.pad(matrix, ((0, pad), (0, pad)))
    padded = padded + jnp.diag(jnp.concatenate([jnp.zeros(n), jnp.ones(pad)]))
    grid = padded.reshape(k, block, k, block).transpose(0, 2, 1, 3)
    index = jnp.arange(k)
    return grid[index, index], grid[index[1:], index[:-1]], grid[index[:-1], index[1:]]


def _factor(D, L, U):
    """Block LU factors of the matrix of these blocks (:func:`_blocks`): the pivoted
    LU of every ``D'_i``, ``L``, ``U``."""

    def eliminate(previous, xs):
        diagonal, lower, upper_previous = xs
        reduced = diagonal - lower @ jsl.lu_solve(previous, upper_previous)
        factors = jsl.lu_factor(reduced)
        return factors, factors

    first = jsl.lu_factor(D[0])
    _, rest = jax.lax.scan(eliminate, first, (D[1:], L, U))
    factors = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), first, rest)
    return factors, L, U


def _solve(factors, L, U, vector: jnp.ndarray) -> jnp.ndarray:
    """Solve with the factors of :func:`_factor` by a forward and a backward sweep."""
    n = vector.shape[0]
    k, block = L.shape[0] + 1, L.shape[1]
    b = jnp.pad(vector, (0, k * block - n)).reshape(k, block)

    def head(tree):
        return jax.tree.map(lambda a: a[0], tree)

    def tail(tree):
        return jax.tree.map(lambda a: a[1:], tree)

    def forward(w_previous, xs):
        lu, lower, b_i = xs
        w = jsl.lu_solve(lu, b_i - lower @ w_previous)
        return w, w

    w0 = jsl.lu_solve(head(factors), b[0])
    _, w_rest = jax.lax.scan(forward, w0, (tail(factors), L, b[1:]))
    w = jnp.concatenate([w0[None], w_rest])

    def backward(x_next, xs):
        lu, upper, w_i = xs
        x = w_i - jsl.lu_solve(lu, upper @ x_next)
        return x, x

    last = w[-1]
    leading = jax.tree.map(lambda a: a[:-1], factors)
    _, x_rest = jax.lax.scan(backward, last, (leading, U, w[:-1]), reverse=True)
    return jnp.concatenate([x_rest, last[None]]).reshape(-1)[:n]


class BlockTridiagonalLU(lx.AbstractLinearSolver):
    """``lineax`` solver for a square matrix whose band fits in blocks of ``block``.

    Every nonzero ``(i, j)`` of the operator must satisfy
    ``|i - j| <= block``; :func:`linear_solver_for` sets ``block`` from the
    sparsity pattern. Takes a flat ``(n,)`` vector. A state that is exactly zero
    stays so (:func:`~aquakin.integrate.exact_zeros.keep_exact_zeros`).

    Parameters
    ----------
    block : int
        The block size, at least the matrix's larger bandwidth.
    """

    block: int

    def init(self, operator: lx.AbstractLinearOperator, options: dict[str, Any]):
        del options
        if operator.in_size() != operator.out_size():
            raise ValueError("BlockTridiagonalLU needs a square operator.")
        return self._factored(operator.as_matrix())

    def _factored(self, matrix):
        """The state of a solve: the factors, where the blocks are not zero, and the
        matrix. All that depends on the matrix alone is here, once for all the solves
        with it."""
        blocks = _blocks(matrix, self.block)
        return _factor(*blocks), BandCoupling(*map(couplings, blocks)), matrix

    def compute(self, state, vector, options: dict[str, Any]):
        del options
        (factors, L, U), coupled, _ = state
        b = jnp.ravel(vector)
        solution = keep_exact_zeros(coupled, b, _solve(factors, L, U, b))
        return solution.reshape(jnp.shape(vector)), lx.RESULTS.successful, {}

    def transpose(self, state, options: dict[str, Any]):
        del options
        return self._factored(state[-1].T), {}

    def conj(self, state, options: dict[str, Any]):
        del options
        return self._factored(state[-1].conj()), {}

    def assume_full_rank(self):
        return True
