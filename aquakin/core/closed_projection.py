"""The mineral-equilibrium projection of a water whose pH is state-derived.

A ``mode: equilibrium`` projection solves the minerals at a given pH and ionic
strength. When a ``speciation:`` block computes those from the state, forming a
mineral changes them, so the projected state is at equilibrium only if the pH it
was solved at is the pH it has. With ``P(p, I)`` the projection at a trial pH
and ionic strength and ``G(p, I)`` the pH the speciation gives that state, this
module finds

    G(p, I) = p,    (the speciation's ionic strength of P(p, I)) = I.

The sign of ``G(p) - p`` says on which side of ``p`` the answer is. At fixed
activity coefficients the minerals, the acid/base forms and ``[H+]`` together
minimize one convex function, so the charge the projected water carries is
monotone in the trial pH and balances at one pH only; and ``G(p)``, the pH that
balances the water projected at ``p``, is above ``p`` exactly when that pH is.
Two trials of opposite sign therefore bracket the answer. (``G`` itself need not
fall as ``p`` rises: with solids to dissolve it can do either.) Applying the
projection to its own result instead can swing between two wrong states for ever.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

# The most evaluations of the projection in one pH search, and of searches (each
# at the ionic strength of the last). A search ends when the pH mismatch is below
# _PH_TOL, the passes when the ionic strength moves less than _I_TOL (relative).
_SEARCH_STEPS = 60
_PH_LOWEST, _PH_HIGHEST = -20.0, 40.0  # the pH solver's own range
_PASSES = 40
_PH_TOL = 1.0e-11
# The first search only brings Newton close; the most steps it then takes.
_COARSE_PH_TOL = 1.0e-2
_NEWTON_STEPS = 8
_I_TOL = 1.0e-11


def solve_closed_ph(respond: Callable, pH0, I0):
    """The pH and ionic strength that agree with the state projected at them.

    Parameters
    ----------
    respond : callable
        ``respond(p, I) -> (pH, ionic strength)`` the speciation gives the
        projection at the trial values.
    pH0, I0 : scalar
        The starting state's, the first trial.

    Returns
    -------
    (pH, I) : tuple of jnp.ndarray
        NaN where a search did not converge or the projection is refused. The
        derivative is the implicit function theorem's, from one linearization
        of ``respond`` at the answer, in both modes.
    """

    def mismatch(x):
        pH, I = respond(*x)
        return pH - x[0], I - x[1]

    def tangent_solve(g, y):
        one, zero = jnp.ones(()), jnp.zeros(())
        a, c = g((one, zero))
        b, d = g((zero, one))
        return _solve_2x2(a, b, c, d, y)

    def solve(_, x0):
        return _search(respond, mismatch, *x0)

    return jax.lax.custom_root(mismatch, (pH0, I0), solve, tangent_solve)


def _search(respond, mismatch, pH0, I0):
    """Passes of a bracketed pH search at a fixed ionic strength followed by
    Newton on both unknowns, until Newton converges (usually in the first pass)
    or the ionic strength stops moving between two full searches.

    Every loop here evaluates ``respond`` at one place in its body, since each
    place compiles a whole mineral solve.
    """

    def pass_(carry):
        i, p, I, _ = carry
        # The first search only has to bring Newton close.
        p, I_new, found = _ph_at(respond, p, I, jnp.where(i == 0, _COARSE_PH_TOL, _PH_TOL))
        p = jnp.where(found, p, jnp.nan)
        (p_newton, I_newton), done = _newton(mismatch, (p, I_new))
        settled = done | ((i > 0) & _settled(I_new - I, I))
        return i + 1, jnp.where(done, p_newton, p), jnp.where(done, I_newton, I_new), settled

    def unsettled(carry):
        i, p, I, settled = carry
        return (i < _PASSES) & ~settled & jnp.isfinite(p) & jnp.isfinite(I)

    _, p, I, settled = jax.lax.while_loop(unsettled, pass_, (0, pH0, I0, jnp.asarray(False)))
    return jnp.where(settled, p, jnp.nan), jnp.where(settled, I, jnp.nan)


def _settled(change, I):
    return jnp.abs(change) <= _I_TOL * (jnp.abs(I) + 1.0e-6)


def _newton(mismatch, x):
    """Newton on ``mismatch`` from ``x``: ``(x, converged)``."""

    def body(carry):
        i, x, _ = carry
        r = jnp.stack(mismatch(x))
        (a, b), (c, d) = jax.jacfwd(mismatch)(x)
        dp, dI = _solve_2x2(a, b, c, d, r)
        done = (jnp.abs(r[0]) <= _PH_TOL) & _settled(r[1], x[1])
        # A converged point is kept as it is, so its mismatch is the one checked.
        return i + 1, (jnp.where(done, x[0], x[0] - dp), jnp.where(done, x[1], x[1] - dI)), done

    def unfinished(carry):
        i, x, done = carry
        return (i < _NEWTON_STEPS) & ~done & jnp.isfinite(x[0]) & jnp.isfinite(x[1])

    _, x, done = jax.lax.while_loop(unfinished, body, (0, x, jnp.asarray(False)))
    return x, done


def _solve_2x2(a, b, c, d, y):
    det = a * d - b * c
    return (d * y[0] - b * y[1]) / det, (a * y[1] - c * y[0]) / det


def _ph_at(respond, p, I, tol):
    """The root of ``f(p) = G(p) - p`` at a fixed ionic strength, and the ionic
    strength of the state there: ``(p, I, found)``.

    From ``p`` the trials move by ``f``, then by twice, four times ... the latest
    ``f``, until its sign changes; then by a bracketed secant (the Illinois rule,
    which halves the weight of an end kept twice). ``a`` and ``b`` are the last
    two ends, ``b`` the newest trial.
    """

    def body(carry):
        i, a, fa, b, fb, _, _ = carry
        secant = b - fb * (b - a) / jnp.where(fb == fa, 1.0, fb - fa)
        inside = (secant - a) * (secant - b) <= 0.0
        c = jnp.where(inside, secant, 0.5 * (a + b))
        step = fb * 2.0 ** jnp.maximum(i - 1.0, 0.0)
        c = jnp.where(fa * fb < 0.0, c, jnp.clip(b + step, _PH_LOWEST, _PH_HIGHEST))
        c = jnp.where(i == 0, p, c)
        pH, I_c = respond(c, I)
        fc = pH - c
        replace = (fa * fb >= 0.0) | (fc * fb <= 0.0)
        a, fa = jnp.where(replace, b, a), jnp.where(replace, fb, 0.5 * fa)
        return i + 1, a, fa, c, fc, I_c, jnp.abs(fc) <= tol

    def unfinished(carry):
        i, _, _, _, fb, _, done = carry
        return (i < _SEARCH_STEPS) & ~done & jnp.isfinite(fb)

    zero = jnp.zeros_like(p)
    start = (0, p, zero, p, zero, zero, jnp.asarray(False))
    _, _, _, p, _, I_out, done = jax.lax.while_loop(unfinished, body, start)
    return p, I_out, done
