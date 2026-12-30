"""Algebraic mineral-equilibrium reduction for fast / ultra-insoluble precipitates.

The kinetic precipitation law (:mod:`aquakin.core.precipitation`) drives each
mineral at ``k * X * sign(sigma) * |sigma|^n``. For a *very* insoluble mineral
operated far from saturation (a metal phosphate at ``SI ~ 14``, ``IAP/Ksp ~
1e14``) the supersaturation rate factor and its Jacobian are enormous
(``~1e13``). The forward solve is fine -- the implicit solver damps the fast
mode -- but the rate Jacobian is so large that no sensitivity method survives
the transient: the per-step linear operator is near-singular and every adjoint
overflows.

This module provides the principled alternative: solve the precipitation
*equilibrium* algebraically instead of integrating the stiff kinetics. For a set
of equilibrium-mode minerals it finds the phase amounts and dissolved ion
concentrations that satisfy, simultaneously,

  * **mass balance** -- the total of each constituent ion (dissolved plus that
    bound in the equilibrium solids) is conserved, and
  * **mineral equilibrium with complementarity** -- every precipitated mineral
    sits exactly on its solubility (``SI = 0``) and every absent mineral is
    undersaturated (``SI < 0``): ``X_m >= 0``, ``-SI_m >= 0``, ``X_m * SI_m = 0``.

This is the classical chemical-equilibrium (equilibrium-phase) problem, and at
fixed activity coefficients it is a convex one. With ``lam_j = ln c_j`` the log of
each conserved ion's dissolved total, every saturation index is affine in
``lam`` (``SI_m * ln10 = (C @ lam)_m + d_m``), and the conditions above are
exactly the optimality conditions of

    maximize  F(lam) = sum_j (T_j * lam_j - exp(lam_j))
    subject to  C @ lam + d <= 0      (no mineral supersaturated),

whose multipliers are the phase amounts ``X``: stationarity is the mass balance
``exp(lam) + C^T X = T``, the constraints are ``SI <= 0`` and complementary
slackness is ``X * SI = 0``. ``F`` is strictly concave, so the solution is unique.
The solve has two stages:

  * a primal-dual interior-point method (:func:`_barrier_solve`) follows the
    central path of that problem from any start, which finds which minerals are
    present without a guess. The activity coefficients depend on the ionic
    strength, hence on the solution, so they are updated in an outer
    fixed-point loop around it;
  * Newton on the active-set conditions (:func:`_finish_on_active_set`): mass
    balance, ``SI = 0`` for each mineral present and ``X = 0`` for the rest, a
    smooth square system, starting from the interior-point answer, with the set
    updated between rounds. It reaches the precision the interior point cannot,
    where a slack nears the round-off of the saturation index.

The solve checks its answer against the conditions themselves (mass balance,
saturation, complementarity, at activity coefficients consistent with it); an
answer that does not meet them is returned as NaN, so a failure to converge
stops the integration or the projection that asked for it rather than passing
on a plausible but wrong amount. The solution is attached to its inputs by the
implicit function theorem (the derivative of one Newton step on the active-set
conditions, at the converged point), so it is differentiable and well
conditioned -- the ``1e13`` stiffness of the kinetic transient is gone.

The equilibrium phase amounts are exposed per mineral as a derived condition
field ``Xeq_<name>``. An equilibrium-mode precipitation reaction relaxes its
solid toward that target, ``rate = k_relax * ({Xeq_<name>} - [X_<name>])``: a
first-order pull whose Jacobian is ``~k_relax`` (non-stiff, differentiable) and
whose steady state is exactly the algebraic equilibrium.

The aqueous chemistry -- dissociation constants, acid/base free-ion fractions and
activity coefficients -- is shared with the kinetic engine and the pH solver
(:mod:`aquakin.core.ph_solver`, :mod:`aquakin.core.precipitation`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.kernels import at_least
from aquakin.core.ph_solver import (
    debye_huckel_A,
    equilibrium_constants,
)
from aquakin.core.precipitation import (
    _FRACTIONS,
    PH_SPECIALS,
    activity_per_total,
    mineral_ionic_strength,
)
from aquakin.core.temperature import LN10, to_kelvin, van_t_hoff_factor

if TYPE_CHECKING:
    from aquakin.core.precipitation_plan import PrecipitationPlan

# Interior-point controls: _IP_STEPS primal-dual Newton steps, each aiming the
# barrier weight (relative to each mineral's capacity) at _SIGMA of its current
# value, down to _MU_END, and stepping _TO_BOUNDARY of the way to the nearest
# bound at most. The activity coefficients are updated between _GAMMA_PASSES
# passes. The module tests and the positivity property test check that every
# state they draw converges.
_IP_STEPS = 60
_SIGMA = 0.1
_MU_END = 1.0e-12
_TO_BOUNDARY = 0.99
_GAMMA_PASSES = 3
# The barrier's phase amounts mu * cap / slack lose their precision as a slack
# nears the round-off of the saturation index, so the barrier stops at a moderate
# mu and the solve finishes on the active set: the minerals present solve
# "on solubility" exactly, the rest hold none. _ACTIVE_ROUNDS updates of that set,
# _ACTIVE_NEWTON Newton steps on each.
_ACTIVE_ROUNDS = 5
_ACTIVE_NEWTON = 8
_LINE_SEARCH = 0.5 ** np.arange(40.0)  # step lengths tried, longest first (exact in numpy)
_FLOOR = 1.0e-16  # a component's total is floored at this times the largest
# The answer is accepted when, at activity coefficients consistent with it, the
# mass balance closes to _MASS_TOL of each total, no mineral is supersaturated by
# more than _SI_TOL (log10 units), and each present mineral (amount above
# _X_TOL of the largest total) is within _SI_TOL of saturation.
_MASS_TOL = 1.0e-8
_SI_TOL = 1.0e-6
_X_TOL = 1.0e-10
# A damping floor on the active-set Newton matrix, for a mineral set whose ion
# counts are linearly dependent.
_LM_FLOOR = 1.0e-8
# The slack (ln units) added to a mineral made of an absent component, so it is
# never near saturation in the interior-point solve.
_EXCLUDED_SLACK = 1.0e4


@dataclass(frozen=True)
class EquilibriumSystem:
    """The equilibrium-mode minerals resolved to plain numbers / indices.

    Attributes
    ----------
    produced : list of str
        The derived field ``Xeq_<name>`` of each mineral, in declaration order.
    solid_idx : jnp.ndarray, shape (M,)
        Each mineral's solid species index.
    Cmat : jnp.ndarray, shape (M, N)
        Conserved-ion count of each mineral.
    ref_molar_mass : float
        The molar mass of the common unit the solve works in: every conserved
        ion and solid is converted to it, so one formula unit of a mineral
        holds ``count`` units of each of its ions whatever the state's units.
    ion_to_ref : jnp.ndarray, shape (N,)
        ``ref_molar_mass / molar_mass`` of each conserved ion: its state value
        times this is in the common unit.
    solid_to_ref : jnp.ndarray, shape (M,)
        ``ref_molar_mass / solid_molar_mass`` of each mineral's solid.
    ion_states : list of int
        The state index of each conserved dissolved ion, in order of first
        appearance (``ion_states_arr`` as an array).
    ion_states_arr : jnp.ndarray, shape (N,)
    mineral_ions : list of list of tuple
        Per mineral, its ions ``(kind, count, z2, fraction, molar_mass, pos)``,
        ``pos`` the ion's position among the conserved ions (``-1`` for a pH
        special); a conserved ion's ``molar_mass`` is ``ref_molar_mass``, as
        the solve holds it in the common unit.
    log_ksp_ref : jnp.ndarray, shape (M,)
        ``ln Ksp`` at the reference temperature.
    dH_sp : jnp.ndarray, shape (M,)
        The enthalpy of dissolution (J/mol) of the van't Hoff correction.
    """

    produced: list[str]
    solid_idx: jnp.ndarray
    Cmat: jnp.ndarray
    ref_molar_mass: float
    ion_to_ref: jnp.ndarray
    solid_to_ref: jnp.ndarray
    ion_states: list[int]
    ion_states_arr: jnp.ndarray
    mineral_ions: list[list[tuple]]
    log_ksp_ref: jnp.ndarray
    dH_sp: jnp.ndarray


def _build_equilibrium_system(plan: PrecipitationPlan) -> EquilibriumSystem | None:
    """Resolve the equilibrium-mode minerals to an :class:`EquilibriumSystem`:
    the conserved-ion mass-balance system and the per-mineral ion-activity
    products. ``None`` when there are no equilibrium-mode minerals.
    """
    eq_minerals = plan.of_mode("equilibrium")
    if not eq_minerals:
        return None

    # Conserved dissolved ions: the distinct state-backed (non pH-special) ions
    # across the equilibrium minerals. pH specials (proton / hydroxide) are set
    # by pH / water, not conserved here.
    ion_pos: dict[int, int] = {}
    ion_states: list[int] = []
    ion_molar_mass: list[float] = []
    for m in eq_minerals:
        for ion in m.ions:
            if ion.fraction in PH_SPECIALS:
                continue
            if ion.index not in ion_pos:
                ion_pos[ion.index] = len(ion_states)
                ion_states.append(ion.index)
                ion_molar_mass.append(ion.molar_mass)
    # The common unit is the first conserved ion's, so a model whose ions and
    # solids share one molar mass converts by exactly 1.
    ref = ion_molar_mass[0] if ion_molar_mass else 1.0

    M = len(eq_minerals)
    N = len(ion_states)
    Cmat = [[0.0] * N for _ in range(M)]  # conserved-ion count per mineral
    solid_idx: list[int] = []
    solid_to_ref: list[float] = []
    log_ksp_ref: list[float] = []  # ln(Ksp) at the reference T
    dH_sp: list[float] = []  # enthalpy of dissolution (J/mol)
    mineral_ions: list[list[tuple]] = []  # (kind, count, z2, frac, mm, ion_pos)
    produced: list[str] = []
    for mi, m in enumerate(eq_minerals):
        # The schema requires an equilibrium mineral's solid.
        assert m.solid is not None, "an equilibrium mineral has a solid"
        assert m.solid_molar_mass is not None, "a planned solid has its molar mass"
        solid_idx.append(m.solid)
        solid_to_ref.append(ref / m.solid_molar_mass)
        log_ksp_ref.append(-m.pKsp * LN10)
        dH_sp.append(m.dH_sp)
        ions = []
        for ion in m.ions:
            frac, count, z2, mm = ion.fraction, ion.count, ion.z2, ion.molar_mass
            if frac in PH_SPECIALS:
                ions.append((frac, count, z2, frac, mm, -1))
            else:
                pos = ion_pos[ion.index]
                Cmat[mi][pos] += count
                kind = frac if frac in _FRACTIONS else "free"
                ions.append((kind, count, z2, frac, ref, pos))
        mineral_ions.append(ions)
        produced.append(f"Xeq_{m.name}")

    return EquilibriumSystem(
        produced=produced,
        solid_idx=jnp.asarray(solid_idx),
        Cmat=jnp.asarray(Cmat),
        ref_molar_mass=ref,
        ion_to_ref=jnp.asarray([ref / mm for mm in ion_molar_mass]),
        solid_to_ref=jnp.asarray(solid_to_ref),
        ion_states=ion_states,
        ion_states_arr=jnp.asarray(ion_states),
        mineral_ions=mineral_ions,
        log_ksp_ref=jnp.asarray(log_ksp_ref),
        dH_sp=jnp.asarray(dH_sp),
    )


def _make_si_fn(mineral_ions, log_ksp_ref, dH_sp):
    """Build ``SI(u, h, K, per_total, vant_hoff) -> (M,)`` for the equilibrium minerals.

    ``u`` is ``log10`` of each conserved ion's *total dissolved* concentration in
    the solve's common unit; the per-ion ``molar_mass`` converts to the mol/L the
    ``Ksp`` / activities use. ``Ksp`` is van't Hoff-corrected with temperature,
    ``ln(Ksp(T)) = ln(Ksp_ref) + dH_sp * vant_hoff`` (``vant_hoff = (1/T_ref -
    1/T)/R``), the same form and reference temperature as the kinetic engine.
    ``per_total(z2, fraction)`` is the free-ion activity per mol/L of total
    (:func:`aquakin.core.precipitation.activity_per_total`). Returns each
    mineral's ``log10(IAP/Ksp)``.
    """

    def si(u, h, K, per_total, vant_hoff):
        out = []
        for ions, lk_ref, dH in zip(mineral_ions, log_ksp_ref, dH_sp, strict=True):
            log_iap = 0.0
            for kind, count, z2, frac, mm, pos in ions:
                if kind == "proton":
                    a = h
                elif kind == "hydroxide":
                    a = K["w"] / h
                else:
                    tot = jnp.power(10.0, u[pos]) / mm  # mol/L
                    a = tot * per_total(z2, frac if kind in _FRACTIONS else None)
                log_iap = log_iap + count * jnp.log(jnp.maximum(a, 1e-300))
            out.append((log_iap - (lk_ref + dH * vant_hoff)) / LN10)
        return jnp.stack(out)

    return si


def _barrier_solve(lam, X, slack, totals, Cmat, slack_of):
    """Maximize ``sum(T * lam - exp(lam))`` subject to ``slack_of(lam) >= 0``.

    A primal-dual interior-point method on the problem's optimality conditions:
    the mass balance ``T - exp(lam) - C^T X = 0``, the slacks ``slack_of(lam) -
    slack = 0`` and the perturbed complementarity ``X * slack = mu * cap``, with
    ``X`` and ``slack`` kept positive. The slacks are unknowns of their own,
    since one computed from ``lam`` loses its last digits to cancellation and
    can come out negative near saturation. ``cap`` is the most of each mineral
    the totals could form, so ``mu`` is the same small fraction of what each
    mineral could hold whatever the component's size: with one weight for all, a
    component a trace of the largest would be swamped by it. Each of the
    ``_IP_STEPS`` Newton steps aims at ``mu = _SIGMA`` times the current average
    of ``X * slack / cap`` (never below ``_MU_END``) and takes the longest length
    up to one that keeps ``X`` and the slacks positive (``_TO_BOUNDARY`` of the
    way to the nearest bound); no dissolved amount is let above its total.

    Parameters
    ----------
    lam : jnp.ndarray, shape (N,)
        The log dissolved totals to start from (``lam <= ln(T)``).
    X, slack : jnp.ndarray, shape (M,), or None
        The phase amounts and slacks to start from (positive; each slack is
        raised to ``slack_of(lam)`` where that is larger); ``None`` starts the
        slacks at ``slack_of(lam)``, at least one, and ``X`` at ``cap / slack``.
    totals : jnp.ndarray, shape (N,)
        The conserved-ion totals ``T``, positive (floored by the caller).
    Cmat : jnp.ndarray, shape (M, N)
        Ion counts per mineral; ``slack_of(lam) = b - Cmat @ lam`` is affine.
    slack_of : callable
        ``lam -> (M,)`` the distance of each mineral below saturation
        (``-SI * ln10``).

    Returns
    -------
    (lam, X, slack, active) : tuple of jnp.ndarray
        The log dissolved totals, the phase amounts ``X`` (the multipliers), the
        slacks, and which minerals are present.
    """
    cap = jnp.min(jnp.where(Cmat > 0, totals / jnp.where(Cmat > 0, Cmat, 1.0), jnp.inf), axis=1)
    # No component dissolves more than its total (the solids hold the rest), so
    # lam <= ln(T) bounds it exactly; without it a step from a tiny start
    # overshoots, and Newton on -exp(lam) comes back down one e-fold a step.
    upper = jnp.log(totals)

    def longest(values, changes):
        """The largest length in (0, 1] keeping ``values + length * changes``
        positive, ``_TO_BOUNDARY`` of the way to the first that would not be."""
        ratios = jnp.where(
            changes < 0.0, -values / jnp.where(changes < 0.0, changes, -1.0), jnp.inf
        )
        return jnp.minimum(1.0, _TO_BOUNDARY * jnp.min(ratios))

    def newton(carry, _):
        lam, X, s = carry
        mu = jnp.maximum(_SIGMA * jnp.mean(X * s / cap), _MU_END)
        mass = totals - jnp.exp(lam) - Cmat.T @ X
        primal = slack_of(lam) - s
        comp = mu * cap - X * s
        # From ds = primal - C @ dlam and s * dX + X * ds = comp, eliminate dX
        # = (comp - X * primal + X * C @ dlam) / s from the mass balance.
        rhs = comp - X * primal
        matrix = jnp.diag(jnp.exp(lam)) + (Cmat.T * (X / s)) @ Cmat
        dlam = jnp.linalg.solve(matrix, mass - Cmat.T @ (rhs / s))
        ds = primal - Cmat @ dlam
        dX = (rhs + X * (Cmat @ dlam)) / s
        length = jnp.minimum(longest(s, ds), longest(X, dX))
        good = jnp.all(jnp.isfinite(dlam)) & jnp.all(jnp.isfinite(dX))
        new = (jnp.minimum(lam + length * dlam, upper), X + length * dX, s + length * ds)
        return tuple(jnp.where(good, n, o) for n, o in zip(new, carry, strict=True)), None

    if slack is None:
        slack = jnp.maximum(slack_of(lam), 1.0)
        X = cap / slack
    else:
        # A mineral the new activity coefficients move away from saturation
        # starts there, not at its old slack: a slack far below the one ``lam``
        # gives would make ``X / slack`` huge and the Newton matrix singular.
        slack = jnp.maximum(slack_of(lam), slack)
    (lam, X, slack), _ = jax.lax.scan(newton, (lam, X, slack), None, _IP_STEPS)
    # Present: a larger share of what it could form than its distance from
    # saturation (the two are each mu's square root at the switch-over).
    return lam, X, slack, X / cap > slack


def solve_equilibrium_amounts(
    totals, h, T_kelvin, *, si_fn, Cmat, model, ionic_strength, ionic_strength_ions=()
):
    """Solve the coupled mineral equilibrium for the phase amounts.

    Parameters
    ----------
    totals : jnp.ndarray, shape (N,)
        Total conserved-ion inventories (dissolved + bound in the equilibrium
        solids), in the state's own concentration units.
    h : scalar
        Hydrogen-ion activity ``10^-pH``.
    T_kelvin : scalar
        Absolute temperature (K).
    si_fn : callable
        ``(u, h, K, per_total, vant_hoff) -> (M,)`` saturation indices (see
        :func:`_make_si_fn`).
    Cmat : jnp.ndarray, shape (M, N)
        Conserved-ion count of each mineral.
    model : str
        Activity model (``"none"`` / ``"davies"`` / ``"debye_huckel"``).
    ionic_strength : scalar
        The part of the ionic strength (mol/L) that does not depend on the
        solve: the background electrolyte plus any ion that is not a conserved
        ion here (or the whole ionic strength when it is read from a condition
        field).
    ionic_strength_ions : sequence of tuple, optional
        Conserved ions ``(pos, molar_mass, z2, fraction)`` whose contribution
        ``1/2 * z^2 * c`` is added at the *solution*: ``c`` is the ion's
        equilibrium dissolved total (``10**u[pos]`` in state units, divided by
        ``molar_mass``) times its free-ion fraction. The ionic strength, and so
        the activity coefficients, are thereby self-consistent with the
        equilibrium composition rather than the pre-precipitation one.

    Returns
    -------
    jnp.ndarray, shape (M,)
        Equilibrium phase amount of each mineral, in the state's units
        (non-negative), or NaN for every mineral when the solve does not meet
        the equilibrium conditions (see :func:`_accepted`). Differentiable
        w.r.t. ``totals`` / ``h`` / ``T`` via the implicit function theorem.
    """
    M, N = Cmat.shape
    # With none of the conserved ions there is nothing to precipitate. The solve
    # runs on unit totals instead (a double-where, so no NaN reaches the
    # gradient) and its answer is replaced by zeros.
    empty = jnp.max(totals) <= 0.0
    totals = jnp.where(empty, 1.0, totals)
    K = equilibrium_constants(T_kelvin)
    # van't Hoff factor for the Ksp(T) correction inside si_fn (unity at T_ref).
    vant_hoff = van_t_hoff_factor(T_kelvin)
    use_activity = model != "none"

    def activity_at(u):
        """The activity function ``(z2, fraction) -> a / total`` at the free
        ions ``u`` (:func:`aquakin.core.precipitation.activity_per_total`)."""
        if not use_activity:
            return activity_per_total(h, K, 0.0, 0.0, model)
        A = debye_huckel_A(T_kelvin)
        I = jnp.asarray(ionic_strength, dtype=float)
        for pos, mm, z2_ion, frac in ionic_strength_ions:
            tot = jnp.power(10.0, u[pos]) / mm  # mol/L
            I = I + 0.5 * z2_ion * tot * (_FRACTIONS[frac](h, K) if frac in _FRACTIONS else 1.0)
        return activity_per_total(h, K, I, A, model)

    def si_at(u):
        return si_fn(u, h, K, activity_at(u), vant_hoff)

    # A component the state lacks is given a trace total, so every log is finite;
    # the trace is far below what the acceptance test resolves. A mineral made
    # of an absent component cannot form (the mass balance holds it at zero), so
    # it is left out: never saturated in the interior-point solve, never in the
    # active set, and not checked for supersaturation by the trace.
    scale = jnp.max(totals)
    floored = jnp.maximum(totals, _FLOOR * scale)
    excluded = jnp.any((Cmat > 0) & (totals <= 0.0)[None, :], axis=1)

    def residual(w, active):
        """Mass balance, relative to each total, and per mineral ``SI = 0`` when
        it is active or ``X = 0`` (relative to the largest total) when not."""
        u, X = w[:N], w[N:]
        mass = (jnp.power(10.0, u) + X @ Cmat - floored) / floored
        return jnp.concatenate([mass, jnp.where(active, si_at(u), X / scale)])

    def one_pass(lam, X, slack):
        """An interior-point solve at the activity coefficients of ``lam``."""
        per_total = activity_at(lam / LN10)
        d = si_fn(jnp.zeros(N), h, K, per_total, vant_hoff) * LN10  # SI*ln10 at lam = 0

        def slack_of(lam_):
            return -(Cmat @ lam_ + d) + jnp.where(excluded, _EXCLUDED_SLACK, 0.0)

        return _barrier_solve(lam, X, slack, floored, Cmat, slack_of)

    def forward(lam):
        """Interior-point solves at fixed activity coefficients, updated between
        passes, each starting from the last."""
        lam, X, slack, active = one_pass(lam, None, None)
        for _ in range(_GAMMA_PASSES - 1):
            lam, X, slack, active = one_pass(lam, X, slack)
        return jnp.concatenate([lam / LN10, X]), active

    w_star, active = forward(jnp.log(floored))
    w_star, active = _finish_on_active_set(w_star, active, excluded, residual, si_at)
    w_star = jax.lax.stop_gradient(w_star)
    ok = _accepted(w_star, floored, Cmat, si_at, excluded)

    # Attach the exact gradient by the implicit function theorem: with ``w``
    # detached and the conditions met at ``w*``, the Newton step
    # ``-(dG/dw)^-1 G(w, theta)`` carries the derivative
    # ``-(dG/dw)^-1 dG/dtheta``, in one linear solve. Only its derivative is
    # kept, so the value is exactly the accepted answer, and the solve is
    # undamped: a damping floor would bias the derivative wherever a mass row
    # depends only weakly on its log total.
    def at_active(w):
        return residual(w, active)

    step = jnp.linalg.solve(jax.jacobian(at_active)(w_star), at_active(w_star))
    w_star = w_star - (step - jax.lax.stop_gradient(step))
    return jnp.where(empty, 0.0, jnp.where(ok, jnp.maximum(w_star[N:], 0.0), jnp.nan))


def _newton_step(G, w):
    """The (floor-damped) Newton step ``(dG/dw)^-1 G(w)``."""
    J = jax.jacobian(G)(w)
    return jnp.linalg.solve(J + _LM_FLOOR * jnp.eye(w.shape[0]), G(w))


def _finish_on_active_set(w, active, excluded, residual, si_at):
    """Newton on the active-set conditions from the barrier's answer.

    For ``_ACTIVE_ROUNDS`` rounds: ``_ACTIVE_NEWTON`` Newton steps on
    ``residual(w, active)`` (a smooth square system); between rounds the set is
    updated: a mineral whose amount came out negative leaves it, a mineral
    supersaturated beyond ``_SI_TOL`` joins it, and an ``excluded`` one (made of
    a component the state lacks) is never in it. Each step moves no log total by more than one
    decade (a component almost wholly in the solids has a log total the
    linearization cannot place) and takes the length in ``_LINE_SEARCH`` that
    shrinks the residual most, or none when no length shrinks it.

    Returns
    -------
    (w, active) : tuple of jnp.ndarray
        The solution ``(log10 dissolved totals, X)`` and the final active set.
    """
    N = w.shape[0] - excluded.shape[0]
    active = active & ~excluded
    w = w.at[N:].set(jnp.where(excluded, 0.0, w[N:]))

    def size(w, active):
        value = jnp.linalg.norm(residual(w, active))
        return jnp.where(jnp.isfinite(value), value, jnp.inf)

    def newton(carry, _):
        w, active = carry
        step = _newton_step(lambda ww: residual(ww, active), w)
        # Scaled as a whole, so it stays a descent direction for the residual.
        step = step / jnp.maximum(1.0, jnp.max(jnp.abs(step[:N])))
        trials = w[None, :] - _LINE_SEARCH[:, None] * step[None, :]
        sizes = jax.vmap(lambda t: size(t, active))(trials)
        best = jnp.argmin(sizes)
        return (jnp.where(sizes[best] < size(w, active), trials[best], w), active), None

    for round_ in range(_ACTIVE_ROUNDS):
        if round_:
            X, si = w[N:], si_at(w[:N])
            active = ((active & (X >= 0.0)) | (si > _SI_TOL)) & ~excluded
            w = w.at[N:].set(jnp.where(active, X, 0.0))
        (w, active), _ = jax.lax.scan(newton, (w, active), None, _ACTIVE_NEWTON)
    return w, active


def _accepted(w, totals, Cmat, si_at, excluded):
    """Whether ``w = (log10 dissolved totals, X)`` meets the equilibrium conditions.

    At the activity coefficients of ``w`` itself: every value finite, the mass
    balance closed to ``_MASS_TOL`` of each total (floored at ``_FLOOR`` of the
    largest), no mineral supersaturated by more than ``_SI_TOL`` (one made of an
    absent component is ``excluded`` and holds none), and every
    mineral holding more than ``_X_TOL`` of the largest total within ``_SI_TOL``
    of saturation.
    """
    N = Cmat.shape[1]
    scale = jnp.max(totals)
    u, X = w[:N], w[N:]
    mass = jnp.power(10.0, u) + X @ Cmat - totals
    si = si_at(u)
    closed = jnp.all(jnp.abs(mass) <= _MASS_TOL * totals)
    unsaturated = jnp.all((si <= _SI_TOL) | excluded)
    on_solubility = jnp.all((scale * _X_TOL >= X) | (si >= -_SI_TOL))
    finite = jnp.all(jnp.isfinite(w)) & jnp.all(jnp.isfinite(si))
    return finite & closed & unsaturated & on_solubility & jnp.all(-_X_TOL * scale <= X)


def build_precipitation_equilibrium_derived_fn(
    plan: PrecipitationPlan,
) -> tuple[Callable, list[str], set[str], Callable] | None:
    """Compile the equilibrium-mode minerals of a ``precipitation:`` block.

    Parameters
    ----------
    plan : PrecipitationPlan
        The block resolved by :func:`~aquakin.core.precipitation_plan.plan_precipitation`.
        Minerals with ``mode: equilibrium`` are solved algebraically here;
        ``mode: kinetic`` minerals are handled by
        :func:`aquakin.core.precipitation.build_precipitation_derived_fn`.

    Returns
    -------
    (derived_fn, produced_fields, required_fields, project_fn) or None
        ``None`` when the block has no equilibrium-mode minerals. Otherwise
        ``derived_fn(C, params, condition_arrays, loc_idx) -> dict`` produces
        ``Xeq_<name>`` (the equilibrium phase amount, in state units) for each
        equilibrium mineral; ``produced_fields`` lists them; ``required_fields``
        are the conditions it reads (pH, T, and ``ionic_strength_field`` when
        set with an activity model); ``project_fn(C, condition_arrays,
        loc_idx)`` snaps a composition onto the precipitation equilibrium
        (each equilibrium solid set to its equilibrium amount, dissolved ions
        rebalanced, mass-conserving).
    """
    system = _build_equilibrium_system(plan)
    if system is None:
        return None
    produced, solid_idx, Cmat = system.produced, system.solid_idx, system.Cmat
    ion_to_ref, solid_to_ref = system.ion_to_ref, system.solid_to_ref
    ion_states, ion_states_arr = system.ion_states, system.ion_states_arr

    temp_field, temp_units = plan.temperature_field, plan.temperature_units
    pH_field, model = plan.pH_field, plan.activity_model
    I_offset = plan.ionic_strength_offset
    # Ionic strength for the activity coefficients, built as the kinetic path
    # does: read from ``ionic_strength_field`` when one is set (e.g. the ionic
    # strength a speciation block solved the pH at), otherwise the background
    # ``ionic_strength_offset`` plus each distinct mineral ion, counted once.
    # The conserved ions of the equilibrium solve contribute at the equilibrium
    # composition (``ic_solved``); any other mineral ion (one only a kinetic
    # mineral uses) contributes at the current state (``ic_state``).
    ic_field = plan.ionic_strength_field
    ic_solved: list[tuple] = []
    ic_state: list[tuple] = []
    for idx, mm, z2, frac in plan.ionic_strength_ions:
        if idx in ion_states:
            ic_solved.append((ion_states.index(idx), system.ref_molar_mass, z2, frac))
        else:
            ic_state.append((idx, mm, z2, frac))
    si_fn = _make_si_fn(system.mineral_ions, system.log_ksp_ref, system.dH_sp)

    def _solve(C, condition_arrays, loc_idx):
        """Shared core: total inventory -> equilibrium phase amounts ``Xeq`` (M,)
        and the conserved-ion totals (N,), both in the common unit."""
        T = condition_arrays[temp_field][loc_idx]
        T_kelvin = to_kelvin(T, temp_units)
        pH = condition_arrays[pH_field][loc_idx]
        h = jnp.power(10.0, -pH)
        # Total conserved-ion inventory = dissolved + that bound in the
        # equilibrium solids (so the solve captures redissolution / ripening).
        dissolved = at_least(C[ion_states_arr], 0.0) * ion_to_ref  # (N,)
        solids = at_least(C[solid_idx], 0.0) * solid_to_ref  # (M,)
        totals = dissolved + solids @ Cmat  # (N,)
        if model == "none":
            I, I_ions = 0.0, ()  # unused: no activity correction
        elif ic_field is not None:
            I, I_ions = condition_arrays[ic_field][loc_idx], ()
        else:
            K = equilibrium_constants(T_kelvin)
            I, I_ions = mineral_ionic_strength(C, h, K, ic_state, I_offset), ic_solved
        Xeq = solve_equilibrium_amounts(
            totals,
            h,
            T_kelvin,
            si_fn=si_fn,
            Cmat=Cmat,
            model=model,
            ionic_strength=I,
            ionic_strength_ions=I_ions,
        )
        return Xeq, totals

    def derived(C, params, condition_arrays, loc_idx) -> dict:
        Xeq, _ = _solve(C, condition_arrays, loc_idx)
        Xeq = Xeq / solid_to_ref  # state units
        return {name: Xeq[i] for i, name in enumerate(produced)}

    def project(C, condition_arrays, loc_idx):
        """Project a composition onto the precipitation equilibrium: set each
        equilibrium solid to its equilibrium amount and rebalance the conserved
        dissolved ions (mass-conserving)."""
        Xeq, totals = _solve(C, condition_arrays, loc_idx)
        new_dissolved = (totals - Xeq @ Cmat) / ion_to_ref  # (N,), state units
        out = C
        out = out.at[ion_states_arr].set(new_dissolved)
        out = out.at[solid_idx].set(Xeq / solid_to_ref)
        return out

    return derived, produced, plan.required_fields(), project
