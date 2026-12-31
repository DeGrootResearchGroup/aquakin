"""The linear solve that keeps an exact zero exact (#2070)."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

from aquakin.integrate.banded import BlockTridiagonalLU, _blocks
from aquakin.integrate.discrete_adjoint import esdirk_adjoint_solve, implicit_euler_adjoint_solve
from aquakin.integrate.exact_zeros import (
    BandCoupling,
    ExactZeros,
    couplings,
    exact_zeros,
    keep_exact_zeros,
    solve_transposed,
)

#: Unknowns 1 and 3 couple only to each other; 2 has a zero right-hand side too but
#: depends on 0. Column 1 is largest in rows 0 and 2, so a pivoted LU swaps row 1.
MATRIX = jnp.array(
    [[1.0, 7.0, 0.3, 5.0], [0.0, 0.1, 0.0, 0.3], [0.7, 9.0, 1.0, 2.0], [0.0, 0.3, 0.0, 0.7]]
)
B = jnp.array([1.0, 0.0, 0.0, 0.0])


def _closed_by_search(coupled, b):
    """The largest closed zero set, by trying every subset."""
    n = len(b)
    best = np.zeros(n, dtype=bool)
    for bits in range(2**n):
        chosen = np.array([(bits >> i) & 1 for i in range(n)], dtype=bool)
        closed = not (coupled[chosen][:, ~chosen]).any() and (b[chosen] == 0.0).all()
        if closed and chosen.sum() > best.sum():
            best = chosen
    return best


def test_the_exact_zeros_are_the_largest_closed_set_of_zero_rows():
    np.testing.assert_array_equal(exact_zeros(MATRIX != 0.0, B), [False, True, False, True])
    rng = np.random.default_rng(0)
    for _ in range(30):
        coupled = (rng.random((6, 6)) < 0.25) | np.eye(6, dtype=bool)
        b = np.where(rng.random(6) < 0.6, 0.0, 1.0)
        np.testing.assert_array_equal(
            exact_zeros(jnp.asarray(coupled), jnp.asarray(b)), _closed_by_search(coupled, b)
        )


def test_the_solver_gives_exact_zeros_and_leaves_the_rest():
    """The plain LU leaves round-off in a closed zero set; the wrapped one gives 0
    there and the same bits elsewhere, for the matrix and its transpose."""
    rng = np.random.default_rng(1)
    swapped = 0
    for _ in range(20):
        M = jnp.asarray(rng.normal(size=(5, 5)))
        M = M.at[1].set(0.0).at[1, 1].set(0.01)
        b = jnp.asarray(rng.normal(size=5)).at[1].set(0.0)
        operator = lx.MatrixLinearOperator(M)
        plain = lx.linear_solve(operator, b, lx.LU()).value
        kept = lx.linear_solve(operator, b, ExactZeros()).value
        swapped += int(plain[1] != 0.0)
        assert kept[1] == 0.0
        np.testing.assert_array_equal(np.delete(kept, 1), np.delete(plain, 1))
        solver = ExactZeros()
        state, _ = solver.transpose(solver.init(lx.MatrixLinearOperator(M.T), {}), {})
        assert solver.compute(state, b, {})[0][1] == 0.0
    assert swapped > 5  # the plain solve does show the fault


def test_a_nonzero_right_hand_side_is_solved_as_before():
    """What a derivative by a zero seed solves with: nothing is zeroed, nor is the
    derivative of the solve by an entry of ``b`` that is 0."""
    b = B.at[1].set(1.0)
    operator = lx.MatrixLinearOperator(MATRIX)
    plain = lx.linear_solve(operator, b, lx.LU()).value
    np.testing.assert_array_equal(lx.linear_solve(operator, b, ExactZeros()).value, plain)

    def solve(v):
        return lx.linear_solve(operator, v, ExactZeros()).value

    inverse = np.linalg.inv(np.asarray(MATRIX))
    np.testing.assert_allclose(jax.jacfwd(solve)(B), inverse, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(jax.jacrev(solve)(B), inverse, rtol=1e-12, atol=1e-13)


def test_a_block_of_systems_is_kept_row_by_row():
    b = jnp.stack([B, B.at[3].set(1.0)])
    x = jnp.full((2, 4), 0.5)
    np.testing.assert_array_equal(
        keep_exact_zeros(MATRIX != 0.0, b, x), [[0.5, 0.0, 0.5, 0.0], [0.5, 0.5, 0.5, 0.5]]
    )


@pytest.mark.parametrize("transposed", [False, True])
def test_a_band_finds_the_same_zeros_as_the_whole_matrix(transposed):
    """Block sizes that do and do not divide ``n``, against the dense coupling."""
    rng = np.random.default_rng(2)
    for n, block in ((8, 2), (9, 2), (10, 3)):
        near = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= block
        for _ in range(10):
            M = np.where(near & (rng.random((n, n)) < 0.3), rng.normal(size=(n, n)), 0.0)
            M = M + 5.0 * np.eye(n)
            b = jnp.asarray(np.where(rng.random(n) < 0.7, 0.0, 1.0))
            coupled = BandCoupling(*(couplings(part) for part in _blocks(jnp.asarray(M), block)))
            dense = couplings(jnp.asarray(M))
            coupled, dense = (coupled.T, dense.T) if transposed else (coupled, dense)
            np.testing.assert_array_equal(exact_zeros(coupled, b), exact_zeros(dense, b))


def test_the_banded_solver_keeps_them_itself():
    """A chain of 12 cells of two states, the second absent: its rows couple to each
    other only, along the band. The rest is the dense solve's answer."""
    rng = np.random.default_rng(3)
    n = 24
    absent = np.arange(n) % 2 == 1
    near = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 2
    M = np.where(near, rng.normal(size=(n, n)), 0.0)
    M[np.ix_(absent, ~absent)] = 0.0
    M += np.diag(np.where(absent, 0.01, 4.0))
    b = np.where(absent, 0.0, rng.normal(size=n))
    operator = lx.MatrixLinearOperator(jnp.asarray(M))
    x = np.asarray(lx.linear_solve(operator, jnp.asarray(b), BlockTridiagonalLU(block=2)).value)
    np.testing.assert_array_equal(x[absent], 0.0)
    np.testing.assert_allclose(x, np.linalg.solve(M, b), rtol=0, atol=1e-9)


def test_the_conjugate_system_keeps_them_too():
    """``x1`` couples to nothing and has no source, so it is 0 in the conjugate system
    as well; the other unknown is ``b / conj(m)``. A matrix solved for a derivative
    is asked for its full rank through the wrapper."""
    M = jnp.array([[2.0 + 1.0j, 3.0], [0.0, 1e-3j]])
    solver = ExactZeros()
    state, options = solver.conj(solver.init(lx.MatrixLinearOperator(M), {}), {})
    x, _, _ = solver.compute(state, jnp.array([1.0 + 0.0j, 0.0]), options)
    np.testing.assert_allclose(x, [1.0 / (2.0 - 1.0j), 0.0], rtol=1e-14)
    assert x[1] == 0.0
    assert solver.assume_full_rank() == lx.LU().assume_full_rank()


def test_a_backward_solve_keeps_an_absent_state_out_of_the_others():
    """Unknowns 1 and 3 of ``MATRIX`` are absent and carry a cotangent of 1e25. The
    others are the solution of their own 2 x 2 system, which the plain transposed solve
    misses by 1e8 and more; the absent ones follow from them (#2159)."""
    state, b = jnp.array([1.0, 0.0, 2.0, 0.0]), jnp.array([1.0, 1e25, 2.0, -2e25])
    M, others, absent = np.asarray(MATRIX), [0, 2], [1, 3]
    x = np.asarray(solve_transposed(MATRIX, b, state))
    alone = np.linalg.solve(M[np.ix_(others, others)].T, np.asarray(b)[others])
    np.testing.assert_allclose(x[others], alone, rtol=1e-13)
    assert np.abs(np.linalg.solve(M.T, b)[others] - alone).max() > 1e6
    source = np.asarray(b)[absent] - M[np.ix_(others, absent)].T @ alone
    np.testing.assert_allclose(
        x[absent], np.linalg.solve(M[np.ix_(absent, absent)].T, source), rtol=1e-13
    )


def test_a_backward_solve_is_the_transposed_solve():
    """With and without an absent state, against the matrix's inverse, at right-hand
    sides of one size. A state at 0 that something feeds is not an absent one."""
    b = jnp.array([1.0, 0.5, -2.0, 3.0])
    inverse = np.linalg.inv(np.asarray(MATRIX))
    for state in ([1.0, 0.0, 2.0, 0.0], [1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 1.0, 1.0]):
        x = solve_transposed(MATRIX, b, jnp.array(state))
        np.testing.assert_allclose(x, inverse.T @ np.asarray(b), rtol=1e-12)


@pytest.mark.parametrize(
    "solve",
    [implicit_euler_adjoint_solve, esdirk_adjoint_solve],
    ids=["implicit Euler", "ESDIRK"],
)
def test_the_stable_adjoint_is_right_with_an_absent_organism(solve):
    """A substrate fed at ``D Sf`` and lost at ``k``, and the organism that would grow
    on it but is absent. The substrate relaxes at ``a = D + k`` from ``Sf`` to
    ``D Sf / a``, which gives its derivative by ``k`` in closed form. The organism's
    cotangent grows backward past 1e25, and a plain transposed solve left its round-off
    in the substrate's: -1e5 and -9e18 for -61.2 (#2159)."""
    D, feed, k, t = 0.25, 30.0, 0.1, 30.0

    def rhs(_, y, params):
        substrate, organism = y
        growth = params[1] * substrate / (1.0 + substrate) * organism
        return jnp.array(
            [D * (feed - substrate) - params[0] * substrate - 10.0 * growth, growth - D * organism]
        )

    def end(y0, params):
        return solve(rhs, y0, params, (0.0, t), rtol=1e-6, atol=1e-8)[0]

    by_seed, by_params = jax.grad(end, argnums=(0, 1))(
        jnp.array([feed, 0.0]), jnp.array([k, 2.0])
    )
    a, left = D + k, np.exp(-(D + k) * t)
    exact = -D * feed / a**2 * (1.0 - left) - (feed - D * feed / a) * t * left
    assert abs(by_seed[1]) > 1e25
    assert by_params[0] == pytest.approx(exact, rel=1e-4)
    assert by_params[1] == 0.0
