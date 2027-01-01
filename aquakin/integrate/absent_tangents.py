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
with those of ``Z`` at 0, is 0 in every row of ``Z``.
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


def restore_absent(stages_of, moving, k, d_moving, d_out, k_at):
    """``d_out``, the derivative of a step, with the absent states' exact zeros put back.

    Parameters
    ----------
    stages_of : callable
        ``stages_of(moving) -> (stages, t0, t1, y0, args)``: the step's
        :func:`stage_increments` and operands, from the arrays that have a derivative.
    moving, d_moving : list of jax.Array
        Those arrays and their derivatives.
    k : jax.Array
        The step's stage increments, shape ``(s, n)``.
    d_out : list of jax.Array
        The derivatives of the step's outputs; one with a last axis of length ``n`` is
        by state.
    k_at : int
        Which of ``d_out`` is the increments'.

    Returns
    -------
    list of jax.Array
        ``d_out``, unchanged where no state is absent.
    """
    y0 = stages_of(moving)[3]
    still = (y0 == 0.0) & jnp.all(k == 0.0, axis=0)

    def increments(moving, k):
        stages, *operands = stages_of(moving)
        return stages(*operands, k)

    def restored(b):
        d_moving, d_out = b

        def satisfied(zero):
            """Of ``zero``, the states every stage equation holds for with ``dk`` at 0."""
            dk = jnp.where(zero, 0.0, d_out[k_at])
            along = jax.jvp(increments, (moving, k), (d_moving, dk))[1]
            return zero & jnp.all(along == 0.0, axis=0)

        def shrink(carry):
            zero, _ = carry
            kept = satisfied(zero)
            return kept, jnp.any(kept != zero)

        d_y0 = jax.jvp(lambda m: stages_of(m)[3], (moving,), (d_moving,))[1]
        start = still & (d_y0 == 0.0)
        zero, _ = jax.lax.while_loop(lambda carry: carry[1], shrink, (start, jnp.any(start)))
        by_state = [x.ndim > 0 and x.shape[-1] == y0.shape[0] for x in d_out]
        put = [jnp.where(zero, 0.0, x) if s else x for x, s in zip(d_out, by_state, strict=True)]
        return d_moving, put

    def clean(b):
        # One vector, because the transpose of a solve refuses a right-hand side part of
        # which is a constant, as the derivative of an input that does not move can be.
        flat, unravel = ravel_pytree(b)

        def solve(_, flat):
            return ravel_pytree(restored(unravel(flat)))[0]

        # The identity, written as a solve: how a solve finds its answer is opaque to
        # differentiation, so the zeros may be read off the derivatives in ``b``, and
        # its transpose, which reverse mode runs, is the plain identity.
        return unravel(jax.lax.custom_linear_solve(lambda x: x, flat, solve, lambda _, x: x))

    b = (d_moving, d_out)
    return jax.lax.cond(jnp.any(still), clean, lambda b: b, b)[1]
