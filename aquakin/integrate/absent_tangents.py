"""The derivative of an absent state through a solver step, kept at exactly zero.

An organism that is neither there nor fed stays at zero, and so does its derivative by
anything but its own seed or supply. diffrax differentiates each implicit stage by a
pivoted LU, which leaves round-off, near 1e-16, in that zero; from there it grows as the
organism would, and after a few tens of days it is in every other derivative (#2159).
:mod:`~aquakin.integrate.exact_zeros` keeps the zero inside a linear solve of our own,
but diffrax takes no linear solver for its stages' derivative.

So the zero is put back at the end of each step, before it can grow. Which zeros are
exact is decided by the stage equations and not by a tolerance: for the states ``Z`` that
are 0 through the step, ``dk_Z = 0`` is the solution exactly when it satisfies them, that
is when the derivative of the right-hand side along the step's own stage derivatives,
with those of ``Z`` at 0, is 0 in every row of ``Z``. A derivative of a derivative is
decided in the same way, by the derivative of those equations.
"""

from __future__ import annotations

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree


def _tableau(solver_class) -> tuple[np.ndarray, np.ndarray]:
    """``(A, c)`` of a diagonally implicit solver, one stage per row."""
    tableau = solver_class.tableau
    A = np.diag(np.asarray(tableau.a_diagonal, dtype=float))
    for row, lower in enumerate(tableau.a_lower, start=1):
        A[row, :row] = lower
    return A, np.concatenate([[0.0], np.asarray(tableau.c, dtype=float)])


def stage_increments(solver_class, terms, t0, t1, y0, args):
    """The right-hand sides of a step's stage equations, for :func:`restore_absent`.

    Returns
    -------
    callable or None
        ``stages(t0, t1, y0, args, k) -> (s, n)``, with ``k`` the increments ``h f(Y_i)``
        the equations are for, as a pytree that holds what the right-hand side closes
        over. ``None`` for a step that solves nothing, which keeps the zeros itself, or
        whose state is not one flat array.
    """
    if not (issubclass(solver_class, diffrax.AbstractDIRK) and eqx.is_array(y0) and y0.ndim == 1):
        return None
    A, c = _tableau(solver_class)

    def stages(t0, t1, y0, args, k):
        control = terms.contr(t0, t1)
        return jax.vmap(lambda t, y: terms.vf_prod(t, y, args, control))(
            t0 + jnp.asarray(c) * (t1 - t0), y0 + jnp.asarray(A) @ k
        )

    k = jnp.zeros((len(c), *y0.shape), y0.dtype)
    return eqx.filter_closure_convert(stages, t0, t1, y0, args, k)


class StepEquations(eqx.Module):
    """A step's stage equations as a function of the arrays that have a derivative.

    ``leaves`` are the flattened ``(step, operands, stages)`` of the step, with
    :func:`stage_increments`' result last and ``None`` at the positions ``moving``.
    """

    leaves: list
    moving: tuple[int, ...] = eqx.field(static=True)
    treedef: object = eqx.field(static=True)

    def also_moving(self, more):
        """The same equations with the leaves at ``more`` among the moving ones."""
        leaves = [None if i in more else leaf for i, leaf in enumerate(self.leaves)]
        return StepEquations(leaves, (*self.moving, *more), self.treedef)

    def _unflatten(self, values):
        leaves = list(self.leaves)
        for i, v in zip(self.moving, values, strict=True):
            leaves[i] = v
        _, (_, *operands), stages = jax.tree.unflatten(self.treedef, leaves)
        return stages, *operands[:4]

    def y0(self, values):
        return self._unflatten(values)[3]

    def increments(self, x):
        """``h f(Y_i)`` at ``x = (values, k)``, shape ``(s, n)``."""
        values, k = x
        stages, *operands = self._unflatten(values)
        return stages(*operands, k)


def _differentiated(f, order):
    """The derivative of ``f`` taken ``order`` times, as a function of the nested pairs
    ``(x, dx)``, ``((x, dx), (ddx, dddx))`` and so on."""
    for _ in range(order):
        f = _along(f)
    return f


def _along(f):
    return lambda pair: jax.jvp(f, (pair[0],), (pair[1],))[1]


def _values(x, order):
    for _ in range(order):
        x = x[0]
    return x


def _with_newest_k(x, order, k):
    """``x`` with its newest ``k``, the second of every pair, replaced."""
    if order == 0:
        return x[0], k
    return x[0], _with_newest_k(x[1], order - 1, k)


def _first(x, order):
    """The pairs of ``(values, k)`` as pairs of their ``values`` alone."""
    if order == 0:
        return x[0]
    return _first(x[0], order - 1), _first(x[1], order - 1)


def _with_more(x, order, more):
    """``x`` with the arrays ``more`` added to its ``values``, as the pairs of arrays that
    have moved with none of the derivatives so far."""
    if order == 0:
        return [*x[0], *more], x[1]
    none = [jnp.zeros_like(v) for v in more]
    return _with_more(x[0], order - 1, more), _with_more(x[1], order - 1, none)


@eqx.filter_custom_jvp
def restore_absent(equations, order, x, out, k_at):
    """The step's derivative of ``order``, with the absent states' exact zeros put back.

    It is its own derivative one order up, so a derivative of a derivative has its zeros
    decided by its own equations. A zero of one order need not be one of the next: where
    an organism is absent its derivative by its growth rate is 0, and that one's
    derivative by the seed is not.

    Parameters
    ----------
    equations : StepEquations
    order : int
        0 for the step's values, which are returned unchanged.
    x : tuple
        ``(values, k)`` for order 0, and for each order more the pair of the last one and
        its derivative. Its newest ``k`` is read from ``out``.
    out : list of jax.Array
        The step's outputs, or their derivative of ``order``. One with a last axis of the
        state's length is by state.
    k_at : int
        Which of ``out`` is ``k``, the stage increments, shape ``(s, n)``.

    Returns
    -------
    list of jax.Array
        ``out``, unchanged where no state is absent.
    """
    if order == 0:
        return out
    known, newest = x
    # They only say which zeros are exact, and how that changes is the next order's: as
    # constants, the solve below is differentiated by its right-hand side alone.
    equations, known = jax.tree.map(
        lambda v: jax.lax.stop_gradient(v) if eqx.is_inexact_array(v) else v, (equations, known)
    )
    values, k = _values(known, order - 1)
    y0 = equations.y0(values)
    still = (y0 == 0.0) & jnp.all(k == 0.0, axis=0)
    residual = _differentiated(equations.increments, order)
    start_of = _differentiated(equations.y0, order)

    def restored(b):
        newest, out = b

        def satisfied(zero):
            """Of ``zero``, the states every stage equation holds for with ``k`` at 0."""
            k = jnp.where(zero, 0.0, out[k_at])
            return zero & jnp.all(
                residual(_with_newest_k((known, newest), order, k)) == 0.0, axis=0
            )

        def shrink(carry):
            zero, _ = carry
            kept = satisfied(zero)
            return kept, jnp.any(kept != zero)

        start = still & (start_of(_first((known, newest), order)) == 0.0)
        zero, _ = jax.lax.while_loop(lambda carry: carry[1], shrink, (start, jnp.any(start)))
        by_state = [v.ndim > 0 and v.shape[-1] == y0.shape[0] for v in out]
        put = [jnp.where(zero, 0.0, v) if s else v for v, s in zip(out, by_state, strict=True)]
        return newest, put

    def clean(b):
        # The identity, written as a solve: how a solve finds its answer is opaque to
        # transposition, so the zeros may be read off the derivatives in ``b``, and
        # reverse mode runs the plain identity. One vector, because the transpose of a
        # solve refuses a right-hand side part of which is a constant, as the derivative
        # of an input that does not move can be.
        flat, unravel = ravel_pytree(b)

        def solve(_, flat):
            return ravel_pytree(restored(unravel(flat)))[0]

        return unravel(jax.lax.custom_linear_solve(lambda v: v, flat, solve, lambda _, v: v))

    return jax.lax.cond(jnp.any(still), clean, lambda b: b, (newest, out))[1]


@restore_absent.def_jvp
def _restore_absent_jvp(primals, tangents):
    equations, order, x, out, k_at = primals
    d_equations, _, d_x, d_out, _ = tangents
    out = restore_absent(equations, order, x, out, k_at)

    def filled(tangent, primal):
        return jnp.zeros_like(primal) if tangent is None else tangent

    d_x = jax.tree.map(filled, d_x, x, is_leaf=lambda v: v is None)
    d_out = jax.tree.map(filled, d_out, out, is_leaf=lambda v: v is None)
    x = _with_newest_k(x, order, out[k_at])
    # What moves now and did not before, as where the inner derivative is by another input.
    leaves, d_leaves = equations.leaves, d_equations.leaves
    more = [i for i, tangent in enumerate(d_leaves) if eqx.is_array(tangent)]
    if more:
        equations = equations.also_moving(more)
        x = _with_more(x, order, [leaves[i] for i in more])
        d_x = _with_more(d_x, order, [d_leaves[i] for i in more])
    up = (x, d_x)
    return out, restore_absent(equations, order + 1, up, d_out, k_at)
