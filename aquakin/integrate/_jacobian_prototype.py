"""PROTOTYPE (#1865): the cheaper-Jacobian candidates, behind private switches.

Read once at import from ``AQ_JAC``, a comma-separated list; empty is the shipped
solver. Nothing here is a public option and no default changes.

- ``skip``: do not build the placeholder operator diffrax asks for before a
  step's stage loop.
- ``narrow``: recover the coloured Jacobian from as many generic tangents as its
  widest row has entries, instead of one per colour (:func:`narrow_recovery`).
- ``reuse``: :class:`ReusingKvaerno3`, which keeps one Jacobian over steps.

``reuse`` reads its settings from the environment too: ``AQ_THETA`` (rebuild the
Jacobian after a step whose Newton iteration contracted more slowly than this),
``AQ_AGE`` (or after this many steps), ``AQ_NIT`` (iterations allowed per stage),
``AQ_DGAMMA`` (keep the factorization while the step size is within this
fraction), ``AQ_PRED`` (build at the second stage's extrapolated state, inside the
step, as diffrax does, not at the step's end point), ``AQ_G`` (accept a stage by the rule of #1687's candidate G too) and
``AQ_COUNT`` (count builds, factorizations and iterations on the host).
"""

import os
from typing import Any, cast

import diffrax
import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.scipy.linalg as jsla
import lineax as lx
import numpy as np
import optimistix as optx
from optimistix._ad import implicit_jvp

_ON = set(filter(None, os.environ.get("AQ_JAC", "").split(",")))
SKIP_PLACEHOLDER = "skip" in _ON
NARROW = "narrow" in _ON
REUSE = "reuse" in _ON
THETA = float(os.environ.get("AQ_THETA", "0.1"))
MAX_AGE = int(os.environ.get("AQ_AGE", "50"))
MAX_ITERATIONS = int(os.environ.get("AQ_NIT", "4"))
MAX_DGAMMA = float(os.environ.get("AQ_DGAMMA", "0"))
AT_PREDICTOR = bool(os.environ.get("AQ_PRED"))
RULE_G = bool(os.environ.get("AQ_G"))
STAGE_CHORD = SKIP_PLACEHOLDER or RULE_G
COUNT = bool(os.environ.get("AQ_COUNT"))

#: The step counts of each checked solve, for the measurement scripts.
STEP_LOG: list = []
#: With ``AQ_COUNT``: work done by :class:`ReusingKvaerno3` so far.
WORK = {"builds": 0, "factorizations": 0, "iterations": 0, "stale_retries": 0}


def count(name, amount=1):
    if COUNT:

        def add(n):
            WORK[name] += int(n)

        jax.debug.callback(add, amount)


# --- fewer tangents ----------------------------------------------------------

#: Tangents beyond the widest row's entry count, so each row's fit is well posed.
EXTRA_TANGENTS = int(os.environ.get("AQ_EXTRA", "4"))
#: A row with more entries than this is formed by a reverse product instead.
MAX_ROW = int(os.environ.get("AQ_MAX_ROW", "1000000"))


class RowRecovery(eqx.Module):
    """A sparse Jacobian from generic tangents, row by row.

    Row ``i`` has at most ``k`` entries, in the columns ``columns[i]``. With
    ``m >= k`` generic seeds ``S`` its products ``(J S)[i]`` determine them:
    ``J[i, columns[i]] = weights[i] @ (J S)[i]``, ``weights[i]`` the pseudo-inverse
    of ``S[columns[i]]`` (Newsam & Ramsdell 1983). A colouring instead needs a
    tangent per colour, which conflicts between rows can push well above ``k``.
    The ``wide`` rows come from one reverse product each.
    """

    seeds: jax.Array  # (n, m)
    columns: jax.Array  # (n, k), padded with n
    weights: jax.Array  # (n, k, m)
    wide: jax.Array  # (w,) row indices

    @classmethod
    def of(cls, pattern, scale):
        """For a boolean ``(n, n)`` pattern; ``scale`` (n,) is each column's size."""
        P = np.asarray(pattern) > 0
        n = P.shape[0]
        width = P.sum(axis=1)
        wide = np.flatnonzero(width > MAX_ROW)
        k = int(width[width <= MAX_ROW].max())
        m = min(n, k + EXTRA_TANGENTS)
        S = np.random.default_rng(0).normal(size=(n, m))
        columns, weights = np.full((n, k), n), np.zeros((n, k, m))
        for i in np.flatnonzero(width <= MAX_ROW):
            c = np.flatnonzero(P[i])
            columns[i, : c.size] = c
            weights[i, : c.size] = np.linalg.pinv(S[c]).T / scale[c][:, None]
        return cls(
            jnp.asarray(S * scale[:, None]),
            jnp.asarray(columns),
            jnp.asarray(weights),
            jnp.asarray(wide),
        )

    def __call__(self, f, y):
        """``df/dy`` at ``y``."""
        n = y.shape[0]
        _, lin = jax.linearize(f, y)
        JS = jax.vmap(lin, in_axes=1, out_axes=1)(self.seeds)
        entries = jnp.einsum("ikm,im->ik", self.weights, JS)
        J = jnp.zeros((n, n + 1), y.dtype).at[jnp.arange(n)[:, None], self.columns].set(entries)
        J = J[:, :n]
        if self.wide.shape[0]:
            back = jax.linear_transpose(lin, y)
            rows = jax.vmap(lambda i: back(jnp.zeros(n, y.dtype).at[i].set(1.0))[0])(self.wide)
            J = J.at[self.wide].set(rows)
        return J


def narrow_recovery(pattern, n_colours, y0, atol):
    """The :class:`RowRecovery` of ``pattern``, or ``None`` when not asked for or
    no narrower than the colouring."""
    if not NARROW:
        return None
    scale = np.maximum(np.abs(np.asarray(y0)), np.broadcast_to(np.asarray(atol), np.shape(y0)))
    recovery = RowRecovery.of(pattern, scale)
    return recovery if recovery.seeds.shape[1] < n_colours else None


# --- one Jacobian over several steps -----------------------------------------


def _stage_root(inputs):
    return inputs[0], None


def _stage_residual(k, _, inputs):
    _, vf, t, base, step, args = inputs
    return k - vf(t, base + step * k, args)


class ReusingKvaerno3(diffrax.Kvaerno3):
    """Kvaerno3 whose Newton matrix keeps one Jacobian over accepted steps.

    The solver state carries ``J`` with the point it belongs to. A step runs its
    stages with the ``J`` it is given; if a stage fails and ``J`` is not from this
    step's start, ``J`` is rebuilt there and the stages run again at the same step
    size, as CVODE and RADAU5 do. At the end of a step expected to be accepted,
    ``J`` is rebuilt for the next one if the iteration contracted more slowly than
    ``THETA`` or ``J`` is ``MAX_AGE`` steps old. A rejected step hands on the state
    it began from, so what it rebuilt is lost: diffrax passes nothing across a
    rejection.

    ``jacobian(f, y)`` builds ``df/dy``. The stages are differentiated by the
    implicit function theorem at their exact Jacobian, as diffrax's are, so
    reusing ``J`` does not enter a derivative.
    """

    jacobian: Any = None

    def init(self, terms, t0, t1, y0, args):
        n = y0.shape[0]
        zero = jnp.zeros((), y0.dtype)
        jac = (jnp.zeros((n, n), y0.dtype), jnp.array(MAX_AGE + 1), jnp.array(False))
        lu = (jnp.eye(n, dtype=y0.dtype), jnp.arange(n, dtype=jnp.int32), zero)
        return jnp.array(True), jnp.zeros_like(y0), jac, lu

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        first, f0, (J, age, current), lu = cast(Any, solver_state)
        h = t1 - t0
        vf = eqx.filter_closure_convert(terms.vf, t0, y0, args)
        f0 = lax.cond(first | made_jump, lambda: vf(t0, y0, args), lambda: f0)
        frozen = jax.tree.map(
            lambda x: lax.stop_gradient(x) if eqx.is_inexact_array(x) else x,
            (vf, t0, y0, args, f0, J, lu, h),
        )
        ks, rate, ok, jac, lu = self._primal(*frozen, age=age, current=current)

        # The stages again, now as functions of what they depend on.
        A, diag, c = _tableau(self.tableau)
        stages = [f0]
        for i in range(1, len(c)):
            base = y0 + h * sum(A[i, j] * k for j, k in enumerate(stages))
            ti = t1 if c[i] == 1 else t0 + c[i] * h
            inputs = (ks[i], vf, ti, base, h * diag[i], args)
            root, _ = implicit_jvp(
                _stage_root, _stage_residual, inputs, frozenset(), lx.AutoLinearSolver(None)
            )
            stages.append(root)
        y1 = base + h * diag[-1] * stages[-1]
        K = h * jnp.stack(stages)
        error = jnp.asarray(self.tableau.b_error) @ K
        error = jnp.where(ok, error, jnp.inf)

        p_error, p_y1 = lax.stop_gradient((error, y1))
        jac = self._refreshed(frozen, jac, rate, p_error, p_y1, lax.stop_gradient(t1))
        result = diffrax.RESULTS.where(
            ok,
            cast(Any, diffrax.RESULTS.successful),
            cast(Any, diffrax.RESULTS.nonlinear_divergence),
        )
        state = (jnp.array(False), stages[-1], jac, lax.stop_gradient(lu))
        return y1, error, dict(y0=y0, y1=y1, k=K), state, result

    def _build(self, vf, t, y, args):
        count("builds")
        return self.jacobian(lambda z: vf(t, z, args), y)

    def _refreshed(self, frozen, jac, rate, error, y1, t1):
        """``J`` for the next step: rebuilt at ``(t1, y1)`` when due."""
        vf, _, y0, args, *_ = frozen
        J, age, _ = jac
        rf: Any = self.root_finder
        scale = (rf.atol + rf.rtol * jnp.maximum(jnp.abs(y0), jnp.abs(y1))) / 10.0
        accepted = jnp.sqrt(jnp.mean((error / scale) ** 2)) < 1.0
        due = accepted & ((rate > THETA) | (age + 1 >= MAX_AGE))
        if AT_PREDICTOR:  # built by the next step, which knows its own size
            return J, jnp.where(due, MAX_AGE + 1, age + 1), jnp.array(False)
        J = lax.cond(due, lambda: self._build(vf, t1, y1, args), lambda: J)
        return J, jnp.where(due, 0, age + 1), due

    def _primal(self, vf, t0, y0, args, f0, J, lu, h, *, age, current):
        """Run the stages, rebuilding a stale ``J`` once if they fail."""
        gamma = _tableau(self.tableau)[1][-1]
        n = y0.shape[0]

        def attempt(carry):
            tries, J, age, current, lu, *_ = carry
            build = (tries > 0) | (age > MAX_AGE)
            weight = 2.0 * gamma * h if AT_PREDICTOR else 0.0
            J = lax.cond(
                build,
                lambda: self._build(vf, t0 + weight, y0 + weight * f0, args),
                lambda: J,
            )
            current = current | build
            age = jnp.where(build, 0, age)

            def factor():
                count("factorizations")
                return (*jsla.lu_factor(jnp.eye(n, dtype=J.dtype) - h * gamma * J), h)

            # A factorization is of the J it was formed from: a rebuilt one, here
            # or at the end of the last step, needs a new one.
            keep = ~build & (age > 0) & (jnp.abs(h / lu[2] - 1.0) < MAX_DGAMMA)
            lu = lax.cond(keep, lambda: lu, factor)
            ks, rate, ok = self._stages(vf, t0, y0, args, f0, h, lu)
            count("stale_retries", tries)
            return tries + 1, J, age, current, lu, ks, rate, ok

        def again(carry):
            tries, _, _, current, *_, ok = carry
            return (tries == 0) | (~ok & ~current & (tries < 2))

        s = self.tableau.num_stages
        init = (
            jnp.array(0), J, age, current, lu,
            jnp.zeros((s, n), y0.dtype), jnp.zeros((), y0.dtype), jnp.array(False),
        )  # fmt: skip
        _, J, age, current, lu, ks, rate, ok = lax.while_loop(again, attempt, init)
        return ks, rate, ok, (J, age, current), lu

    def _stages(self, vf, t0, y0, args, f0, h, lu):
        """The implicit stages by chord Newton: diffrax's iteration and its test,
        on ``MAX_ITERATIONS`` iterations while it contracts."""
        rf: Any = self.root_finder
        A, diag, c = map(jnp.asarray, _tableau(self.tableau))
        guess = jnp.asarray(_predictor(self.tableau))
        gamma = diag[-1]
        # The factorization's own step size differs from h when it is reused;
        # CVODE's scaling of the correction for a stiff problem.
        # A failed step is differentiated as a zero-length one: no 0 / 0 there.
        same = h == lu[2]
        rescale = 2.0 / (1.0 + jnp.where(same, 1.0, h / jnp.where(same, 1.0, lu[2])))

        def stage(carry, i):
            ks, worst, ok = carry
            base = y0 + h * (A[i] @ ks)
            ti = t0 + c[i] * h

            def iterate(state):
                k, _, d, _, it, _, _ = state
                dk = jsla.lu_solve(lu[:2], k - vf(ti, base + h * gamma * k, args)) * rescale
                k = k - dk
                size = rf.norm(dk / (rf.atol + rf.rtol * jnp.abs(k)))
                rate = size / d
                left = size * rate / (1.0 - rate)
                converged = (size < 1e-13) | ((left > 0) & (left < rf.kappa))
                if RULE_G:
                    converged = converged | (jnp.abs(left) < rf.kappa)
                converged = converged & (it >= 1)
                failed = ~jnp.isfinite(size) | (~converged & (it >= 1) & (rate >= 1.0))
                return k, dk, size, rate, it + 1, converged, failed

            def going(state):
                *_, it, converged, failed = state
                return ~converged & ~failed & (it < MAX_ITERATIONS)

            one = jnp.ones((), y0.dtype)
            k0 = guess[i] @ ks
            k, _, _, rate, it, converged, _ = lax.while_loop(
                going, iterate, (k0, k0, one, one, 0, jnp.array(False), ~ok)
            )
            count("iterations", it)
            return (ks.at[i].set(k), jnp.maximum(worst, rate), ok & converged), None

        ks = jnp.zeros((A.shape[0], y0.shape[0]), y0.dtype).at[0].set(f0)
        init = (ks, jnp.zeros((), y0.dtype), jnp.array(True))
        (ks, rate, ok), _ = lax.scan(stage, init, jnp.arange(1, A.shape[0]))
        return ks, rate, ok


def _tableau(tableau):
    """``(A, diagonal, c)`` with ``A`` strictly lower triangular, as numpy."""
    s = tableau.num_stages
    A = np.zeros((s, s))
    for i, row in enumerate(tableau.a_lower):
        A[i + 1, : i + 1] = row
    return A, np.asarray(tableau.a_diagonal), np.concatenate([[0.0], tableau.c])


def _predictor(tableau):
    s = tableau.num_stages
    P = np.zeros((s, s))
    for i, row in enumerate(tableau.a_predictor):
        P[i + 1, : i + 1] = row
    return P


def reusing(solver, jacobian):
    """``solver`` as a :class:`ReusingKvaerno3` when it is a plain ``Kvaerno3``."""
    if not REUSE or type(solver) is not diffrax.Kvaerno3:
        return solver
    if not isinstance(solver.root_finder, diffrax.VeryChord):
        return solver
    return ReusingKvaerno3(root_finder=solver.root_finder, jacobian=jacobian)


def identity_when_unweighted(diagonal, build, y):
    """``build(y)``, or the identity where the implicit weight ``diagonal`` is zero."""
    return lax.cond(diagonal == 0, lambda z: jnp.eye(z.shape[0], dtype=z.dtype), build, y)


def dense_placeholder(root_finder, parent_init, fn, y, args, options, rest):
    """diffrax's ``VeryChord.init`` with the placeholder operator made free."""
    static = []

    def split(state):
        arrays, other = eqx.partition(state, eqx.is_array)
        static[:] = [other]
        return arrays

    def real():
        return split(parent_init(fn, y, args, options, *rest))

    shapes = jax.eval_shape(real)
    other = static[0]

    def placeholder():
        eye = lx.MatrixLinearOperator(jnp.eye(y.shape[0], dtype=y.dtype))
        zeros = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)
        lu = eqx.filter(root_finder.linear_solver.init(eye, {}), eqx.is_array)
        state = eqx.tree_at(lambda s: s.linear_state[1], zeros, lu)
        size = jnp.asarray(jnp.inf, zeros.diffsize.dtype)
        one = jnp.ones_like(zeros.diffsize_prev)
        return eqx.tree_at(lambda s: (s.diffsize, s.diffsize_prev), state, (size, one))

    return eqx.combine(lax.cond(args[1] == 0, placeholder, real), other)


def terminate_by_g(root_finder, state):
    """diffrax's stage test, also accepting ``d r / |1 - r| < kappa`` (#1687's G)."""
    d = state.diffsize
    rate = d / state.diffsize_prev
    left = d * rate / (1.0 - rate)
    converged = (d < 1e-13) | ((left > 0) & (left < root_finder.kappa))
    converged = (converged | (jnp.abs(left) < root_finder.kappa)) & jnp.isfinite(d)
    two = state.step >= 2
    R = optx.RESULTS
    result = R.where(two & ~converged, R.nonlinear_divergence, R.successful)
    failed = state.result != R.successful
    return two | failed, R.where(failed, state.result, result)
