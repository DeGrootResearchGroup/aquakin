"""The third-order implicit solver that keeps one state Jacobian over many steps.

``IntegratorConfig(reuse_jacobian=True)`` runs :class:`ReusedJacobianKvaerno3`
in place of ``diffrax.Kvaerno3``. Both take the same steps' equations to the same
tolerance; they differ in the matrix that steers each stage's chord iteration.
diffrax forms ``J = df/dy`` afresh at every attempted step. Here ``J`` is carried
from step to step and only ``I - h gamma J`` is factorized again, because the
step size ``h`` changes. A stage iteration with a slightly wrong matrix still
converges to the same root, only in more iterations, so a stage may take
:data:`MAX_ITERATIONS` of them instead of two.

``J`` is formed again

- at the first step after one whose iteration contracted more slowly than
  :data:`SLOW_CONTRACTION`, or once it is :data:`MAX_AGE` steps old;
- within a step, when a stage fails with a ``J`` kept from an earlier step. The
  step is then tried again at the same size, and only a failure with a new ``J``
  rejects it.

Derivatives do not see any of this. Each stage is differentiated as the root it
is, by the implicit function theorem with the exact Jacobian there, which is how
diffrax differentiates its stages; the kept ``J`` carries no tangent.
"""

import functools
import operator
import warnings
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple, cast

import diffrax
import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx

from aquakin.integrate.exact_zeros import ExactZeros
from aquakin.utils.user_frames import USER_CALL_SKIP

#: Most iterations of one stage. Each costs one right-hand side and one
#: back-substitution, far less than a Jacobian.
MAX_ITERATIONS = 7
#: The ratio of successive corrections above which ``J`` is formed again for the
#: next step.
SLOW_CONTRACTION = 0.1
#: Most steps taken with one ``J``.
MAX_AGE = 50


class UnclippedReuseWarning(UserWarning):
    """``reuse_jacobian=True`` runs a model without ``clip_negative_states``."""


def warn_unclipped(models: Iterable) -> None:
    """Warn of ``models`` whose rates see a negative state as it is.

    Rates can run away once a state is slightly negative: a second-order
    consumption ``k*[B]**2`` with a source ``[B]`` cannot balance, say. The solver
    then follows the equations it was given to finite but wrong values. Every
    solver can; on Robertson's problem it happened at 25 of 56 pairs of tolerances
    with a kept Jacobian and at 7 by default.
    """
    names = [repr(model.name) for model in models if not model.clip_negative_states]
    if not names:
        return
    warnings.warn(
        f"reuse_jacobian=True with a model that does not set clip_negative_states "
        f"({', '.join(names)}): if a state turns slightly negative and the rates run away "
        "from there, the solve returns finite but wrong values and no error, at more "
        "tolerances than the default solver does. Add `clip_negative_states: true` to the "
        "model file, or check that the results hold with order=5 or a tighter atol and "
        "silence aquakin.UnclippedReuseWarning.",
        UnclippedReuseWarning,
        stacklevel=2,
        skip_file_prefixes=USER_CALL_SKIP,
    )


class KeptJacobian(NamedTuple):
    """``df/dy``, shape ``(n, n)``, and the number of steps taken with it.

    A matrix of age :data:`MAX_AGE` or more is due to be formed again.
    """

    matrix: jax.Array
    age: jax.Array


class _Attempt(NamedTuple):
    """One run through a step's stages: the ``J`` used, whether it was formed at
    this step, the stage slopes ``(s, n)``, the slowest contraction and whether
    every stage converged."""

    tries: Any
    jacobian: KeptJacobian
    formed_here: Any
    slopes: jax.Array
    contraction: jax.Array
    converged: Any


@functools.cache
def _butcher():
    """Kvaerno3's ``(A, gamma, c, predictor)``: ``A`` and the stage predictor
    strictly lower triangular, ``gamma`` the implicit stages' one diagonal."""
    tableau = cast(diffrax.ButcherTableau, diffrax.Kvaerno3.tableau)
    assert tableau.a_diagonal is not None and tableau.a_predictor is not None
    s = tableau.num_stages
    A, predictor = np.zeros((s, s)), np.zeros((s, s))
    for i, (row, guess) in enumerate(zip(tableau.a_lower, tableau.a_predictor, strict=True)):
        A[i + 1, : i + 1] = row
        predictor[i + 1, : i + 1] = guess
    return A, float(tableau.a_diagonal[-1]), np.concatenate([[0.0], tableau.c]), predictor


class ReusedJacobianKvaerno3(diffrax.Kvaerno3):
    """``diffrax.Kvaerno3`` that keeps its state Jacobian over accepted steps.

    See the module docstring. ``root_finder`` must be a persistent
    :class:`~aquakin.integrate._solver.StageChord`: it forms the Jacobian (dense
    or coloured), factorizes the stage matrix and decides when a stage has
    converged, as it does for every other implicit solve.

    A rejected step hands on the state it began from (diffrax passes nothing
    across a rejection), so a ``J`` formed during it is formed again.
    """

    def init(self, terms, t0, t1, y0, args):
        """The solver state before the first step: no ``J`` yet."""
        first, f0 = cast(Any, super().init(terms, t0, t1, y0, args))
        matrix = jnp.zeros((y0.size, y0.size), y0.dtype)
        return first, f0, KeptJacobian(matrix, jnp.asarray(MAX_AGE))

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        """One step, with the outputs of ``diffrax.Kvaerno3.step``."""
        first, f0, kept = cast(Any, solver_state)
        f0 = lax.cond(first | made_jump, lambda: terms.vf(t0, y0, args), lambda: f0)
        h = terms.contr(t0, t1)

        def flat_vf(t, y, args):
            return terms.vf(t, y.reshape(y0.shape), args).ravel()

        vf = eqx.filter_closure_convert(flat_vf, t0, y0.ravel(), args)
        *_, c, _ = _butcher()
        times = jnp.stack([t1 if ci == 1 else t0 + ci * (t1 - t0) for ci in c])
        frozen = jax.tree.map(
            lambda x: lax.stop_gradient(x) if eqx.is_inexact_array(x) else x,
            (vf, times, y0.ravel(), args, f0.ravel(), kept, h),
        )
        found = _found(_for_flat_state(self.root_finder, y0), *frozen)
        slopes, y1 = _differentiable(vf, times, y0.ravel(), args, f0.ravel(), h, found.slopes)
        increments = h * slopes
        error = jnp.asarray(self.tableau.b_error) @ increments
        error = jnp.where(found.converged, error, jnp.inf)

        due = found.contraction > SLOW_CONTRACTION
        matrix, age = found.jacobian
        kept = KeptJacobian(matrix, jnp.where(due, MAX_AGE, age + 1))
        y1, error, last = (v.reshape(y0.shape) for v in (y1, error, slopes[-1]))
        dense = dict(y0=y0, y1=y1, k=increments.reshape(-1, *y0.shape))
        result = diffrax.RESULTS.where(
            found.converged,
            cast(Any, diffrax.RESULTS.successful),
            cast(Any, diffrax.RESULTS.nonlinear_divergence),
        )
        state = (jnp.zeros_like(first), last, kept)
        return y1, error, dense, cast(Any, state), result


def _found(root_finder, vf, times, y0, args, f0, kept, h) -> _Attempt:
    """The stage slopes, forming ``J`` where it is due and once more where
    the stages fail with one kept from an earlier step."""
    # The second stage's explicit guess, where diffrax forms its Jacobian too.
    _, gamma, *_ = _butcher()
    there = y0 + 2.0 * gamma * h * f0

    def attempt(last: _Attempt) -> _Attempt:
        form = (last.tries > 0) | (last.jacobian.age >= MAX_AGE)
        matrix = lax.cond(
            form,
            lambda: root_finder.jacobian(lambda y: vf(times[1], y, args), there),
            lambda: last.jacobian.matrix,
        )
        age = jnp.where(form, 0, last.jacobian.age)
        stages = _stages(root_finder, vf, times, y0, args, f0, h, matrix)
        return _Attempt(last.tries + 1, KeptJacobian(matrix, age), form, *stages)

    def again(last: _Attempt):
        return (last.tries == 0) | (~last.converged & ~last.formed_here)

    no = jnp.array(False)
    slopes = jnp.zeros((len(times), y0.size), y0.dtype)
    start = _Attempt(jnp.array(0), kept, no, slopes, jnp.zeros((), y0.dtype), no)
    return lax.while_loop(again, attempt, start)


def _stages(root_finder, vf, times, y0, args, f0, h, matrix):
    """The stage slopes by the root finder's chord iteration with ``matrix``:
    ``(slopes, slowest contraction, all converged)``."""
    A, gamma, _, predictor = _butcher()
    newton = jnp.eye(y0.size, dtype=y0.dtype) - h * gamma * matrix
    start = root_finder.started(lx.MatrixLinearOperator(newton), y0)

    def solve(carry, i):
        slopes, slowest, ok = carry
        base = y0 + h * (jnp.asarray(A)[i] @ slopes)
        # What diffrax passes with a stage equation: the root finder's test of an
        # unsolved one reads the state it starts from and the step.
        stage = (i, gamma, vf, operator.mul, times[i], base, args, h)
        guess = jnp.asarray(predictor)[i] @ slopes
        # After a failed stage the step is tried again, so the rest are skipped.
        k, last, ok = _iterated(stage, root_finder, start, guess, skip=~ok)
        slowest = jnp.maximum(slowest, last.diffsize / last.diffsize_prev)
        return (slopes.at[i].set(k), slowest, ok), None

    slopes = jnp.zeros((len(times), y0.size), y0.dtype).at[0].set(f0)
    carry = (slopes, jnp.zeros((), y0.dtype), jnp.array(True))
    carry, _ = lax.scan(solve, carry, jnp.arange(1, len(times)))
    return carry


def _iterated(stage, root_finder, start, guess, *, skip):
    """``root_finder``'s iteration on the equation of ``stage`` from ``guess``, at most
    :data:`MAX_ITERATIONS` times: ``(root, final state, converged)``. With
    ``skip`` it takes none, and has not converged.

    ``optimistix.root_find`` would do the same, but its loop carries the stage
    matrix and its factorization through every iteration; here they stay outside.
    """
    factors = start.linear_state

    _, gamma, vf, _, t, base, args, h = stage
    residual = _stage_equation(vf, t, base, h * gamma, args)

    def equation(k, _):
        return residual(k), None

    def light(state):
        return eqx.tree_at(lambda s: s.linear_state, state, None)

    def iterate(carry):
        k, state, _, _ = carry
        state = eqx.tree_at(lambda s: s.linear_state, state, factors, is_leaf=lambda x: x is None)
        k, state, _ = root_finder.step(equation, k, stage, {}, state, frozenset())
        ended, result = root_finder.terminate(equation, k, stage, {}, state, frozenset())
        finite = jnp.all(jnp.isfinite(k))
        converged = ended & finite & (result == optx.RESULTS.successful)
        return k, light(state), ended | ~finite, converged

    def going(carry):
        _, state, ended, _ = carry
        return ~ended & (state.step < MAX_ITERATIONS)

    k, state, _, converged = lax.while_loop(
        going, iterate, (guess, light(start), skip, jnp.array(False))
    )
    return k, state, converged


def _stage_equation(vf, t, base, weight, args) -> Callable:
    """The residual of one stage as a function of its slope ``k``, shape ``(n,)``."""
    return lambda k: k - vf(t, base + weight * k, args)


def _differentiable(vf, times, y0, args, f0, h, found):
    """The ``found`` stage slopes, shape ``(s, n)``, as functions of what they
    depend on, and the state at the end of the step: ``(slopes, y1)``.

    One compiled stage in a ``scan``: the derivative of each holds a whole state
    Jacobian, and three copies of it took over 14 GB to compile at 518 states.
    """
    A, gamma, *_ = _butcher()

    def stage(slopes, i):
        base = y0 + h * (jnp.asarray(A)[i] @ slopes)
        equation = _stage_equation(vf, times[i], base, h * gamma, args)
        k = _implicit(equation, found[i])
        return slopes.at[i].set(k), base + h * gamma * k

    first = jnp.zeros_like(found).at[0].set(f0)
    slopes, ends = lax.scan(stage, first, jnp.arange(1, len(times)))
    return slopes, ends[-1]


def _implicit(residual, root):
    """``root``, differentiated as the solution of ``residual(k) = 0``."""

    def tangent(linear, b):
        # Dense and exact, as diffrax's is. A colouring that missed an entry
        # would only slow an iteration, but here it would bias the derivative.
        matrix = lx.MatrixLinearOperator(jax.jacfwd(linear)(jnp.zeros_like(b)))
        return lx.linear_solve(matrix, b, ExactZeros()).value

    return lax.custom_root(residual, root, lambda _, k: k, tangent)


def _for_flat_state(root_finder, y0):
    """``root_finder`` with a per-state ``atol`` flattened as the state is."""
    if y0.ndim == 1:
        return root_finder
    atol = jnp.asarray(root_finder.atol)
    return eqx.tree_at(lambda r: r.atol, root_finder, jnp.broadcast_to(atol, y0.shape).ravel())
