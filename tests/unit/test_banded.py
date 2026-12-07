"""The block-tridiagonal LU of ``aquakin.integrate.banded``."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

from aquakin.integrate.banded import (
    MIN_BLOCKS,
    BlockTridiagonalLU,
    band_widths,
    linear_solver_for,
)


def _banded(n, lower, upper, seed=0):
    """A random matrix with this band, its diagonal large enough to need no
    pivoting across blocks but small enough that pivoting inside one matters."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    i, j = np.indices((n, n))
    A[(i - j > lower) | (j - i > upper)] = 0.0
    A[i == j] += 2.0 * (lower + upper + 1)
    return A


@pytest.mark.parametrize(
    ("n", "lower", "upper"),
    [(40, 4, 2), (41, 2, 4), (30, 3, 3), (17, 1, 1)],
    ids=["lower-wider", "upper-wider-ragged", "symmetric", "tridiagonal-ragged"],
)
def test_the_block_solve_equals_the_dense_solve(n, lower, upper):
    """Whole blocks or a ragged last block, a band wider below or above: the
    solution is the dense LU's to round-off, and so is the transposed one."""
    A = _banded(n, lower, upper)
    b = np.random.default_rng(1).normal(size=n)
    solver = BlockTridiagonalLU(block=max(lower, upper))
    operator = lx.MatrixLinearOperator(jnp.asarray(A))
    x = lx.linear_solve(operator, jnp.asarray(b), solver).value
    np.testing.assert_allclose(np.asarray(x), np.linalg.solve(A, b), rtol=1e-12, atol=1e-12)

    state = solver.init(operator, {})
    xt, _, _ = solver.compute(solver.transpose(state, {})[0], jnp.asarray(b), {})
    np.testing.assert_allclose(np.asarray(xt), np.linalg.solve(A.T, b), rtol=1e-12, atol=1e-12)
    xc, _, _ = solver.compute(solver.conj(state, {})[0], jnp.asarray(b), {})
    np.testing.assert_allclose(np.asarray(xc), np.linalg.solve(A, b), rtol=1e-12, atol=1e-12)


def test_pivoting_inside_a_block_solves_a_zero_diagonal_entry():
    """A cell whose own block has a zero on its diagonal (two species that only
    feed each other) is solved: the block's LU pivots."""
    A = _banded(24, 2, 2)
    A[4, 4] = 0.0  # inside block 1 of size 4 (rows 4-7)
    b = np.arange(24.0)
    x = lx.linear_solve(
        lx.MatrixLinearOperator(jnp.asarray(A)), jnp.asarray(b), BlockTridiagonalLU(block=4)
    ).value
    np.testing.assert_allclose(np.asarray(x), np.linalg.solve(A, b), rtol=1e-11, atol=1e-11)


def test_the_solve_compiles_and_differentiates_like_lineax_LU():
    """Under ``jax.jit`` and ``jax.grad`` the block solve gives lineax ``LU``'s numbers."""
    A = jnp.asarray(_banded(20, 2, 2))
    b = jnp.arange(20.0)

    def loss(scale, solver):
        x = lx.linear_solve(lx.MatrixLinearOperator(scale * A), b, solver).value
        return jnp.sum(x**2)

    block = jax.jit(jax.value_and_grad(lambda s: loss(s, BlockTridiagonalLU(block=2))))(1.5)
    dense = jax.value_and_grad(lambda s: loss(s, lx.LU()))(1.5)
    np.testing.assert_allclose(np.asarray(block), np.asarray(dense), rtol=1e-12)


def test_a_non_square_operator_is_refused():
    operator = lx.MatrixLinearOperator(jnp.ones((4, 3)))
    with pytest.raises(ValueError, match="square"):
        BlockTridiagonalLU(block=2).init(operator, {})


def test_band_widths_reads_the_farthest_entry_on_each_side():
    P = np.eye(6, dtype=bool)
    P[5, 2] = P[0, 1] = True
    assert band_widths(P) == (3, 1)
    assert band_widths(np.eye(4, dtype=bool)) == (0, 0)
    assert band_widths(np.zeros((3, 3), dtype=bool)) == (0, 0)


def test_linear_solver_for_takes_the_block_solve_only_with_enough_blocks():
    """The block size is the wider bandwidth (at least 1); fewer than
    ``MIN_BLOCKS`` blocks keep the dense LU."""
    n = 40
    i, j = np.indices((n, n))
    band = (i - j <= 4) & (j - i <= 2)
    solver = linear_solver_for(band)
    assert isinstance(solver, BlockTridiagonalLU) and solver.block == 4
    diagonal = linear_solver_for(np.eye(n, dtype=bool))
    assert isinstance(diagonal, BlockTridiagonalLU) and diagonal.block == 1
    wide = (i - j <= n // (MIN_BLOCKS - 1) + 1) & (j - i <= 0)  # 3 blocks of 14
    assert isinstance(linear_solver_for(wide), lx.LU)
    assert isinstance(linear_solver_for(np.ones((n, n), dtype=bool)), lx.LU)
