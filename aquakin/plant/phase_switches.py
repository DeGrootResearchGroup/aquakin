"""Averages over a solution of a plant whose units switch phase.

A flow or an aeration that steps at a phase switch (an SBR's
:class:`~aquakin.plant.units.CycleEventSource`) is discontinuous in time. A
trapezoid across the step books half the jump over the whole saved interval it
falls in, an error that a coarse ``t_eval`` makes large. :func:`split_at_switches`
gives the solution a point just before and just after each switch, so that every
trapezoid sees one phase. Whatever averages or integrates a solution over its
saved times (:func:`~aquakin.plant.balance.mass_balance`,
:func:`~aquakin.plant.performance.evaluate_plant`) reads it through here.

The state at a switch is the solve's own (``PlantSolution.switch_states``: the
solve stops at every switch). A solution without it, one read back from a
study's files or built by hand, has the state interpolated linearly between its
saved times, which is only as good as they are: :func:`phases_resolved` says
whether every phase holds enough of them.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

from aquakin.integrate._common import native_time_factor
from aquakin.plant.units import SWITCH_TIME_DECIMALS, CycleEventSource

#: How far either side of a phase switch :func:`split_at_switches` places its
#: two points, relative to the window (or the switch time, if larger): far
#: enough that the phase each lands in is not a rounding of ``t mod period``,
#: near enough that the interval between them carries no flow worth counting.
SWITCH_OFFSET = 1e-9

#: How far a time of :func:`switches_in` may lie from the switch itself: the unit
#: rounds it, by at most half of this.
SWITCH_TIME_ROUNDING = 10.0**-SWITCH_TIME_DECIMALS


def switches_in(plant, t0: float, t1: float) -> list[float]:
    """The times at which a unit of ``plant`` switches phase in ``[t0, t1]``.

    Parameters
    ----------
    plant : Plant
    t0, t1 : float
        The window, in the plant's native time unit. A switch on either end
        counts: a save there takes the phase after it.

    Returns
    -------
    list of float
        Ascending, without repeats.
    """
    pad = SWITCH_OFFSET * (t1 - t0)
    return sorted(
        {
            float(tt)
            for unit in plant.units.values()
            if isinstance(unit, CycleEventSource)
            for event in unit.cycle_events(t0 - pad, t1 + pad)
            for tt in event.at_times
        }
    )


def _state_at(solution, at: np.ndarray, after: np.ndarray, tol: float) -> np.ndarray:
    """The state at the native times ``at``, ``(n, state size)``.

    The solve's own state at a switch it stopped at (after any reset there where
    ``after``), otherwise a linear interpolation between the saved times.
    """
    t = np.asarray(solution.t_native, dtype=float)
    state = np.asarray(solution.state, dtype=float)
    rows = np.stack([np.interp(at, t, col) for col in state.T], axis=1)
    known = solution.switch_states
    if known is None or not len(known.t):
        return rows
    times = np.asarray(known.t, dtype=float)
    nearest = np.abs(at[:, None] - times[None, :]).argmin(axis=1)
    found = np.abs(at - times[nearest]) <= tol
    exact = np.where(
        after[:, None], np.asarray(known.after)[nearest], np.asarray(known.before)[nearest]
    )
    return np.where(found[:, None], exact, rows)


def split_at_switches(plant, solution):
    """``solution`` with a point just before and just after each phase switch.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution

    Returns
    -------
    PlantSolution
        ``solution`` itself when no unit switches phase inside its window (or it
        is split already); otherwise one with the points added to its saved
        times, in its own time unit. The saved times and states it had are
        unchanged. It carries no ``boundary_flux``, whose rows follow the saved
        times.
    """
    t = np.asarray(solution.t_native, dtype=float)
    t0, t1 = float(t[0]), float(t[-1])
    switches = np.asarray(switches_in(plant, t0, t1))
    if not switches.size:
        return solution
    offset = SWITCH_OFFSET * np.maximum(t1 - t0, np.abs(switches))
    added = np.stack([switches - offset, switches + offset], axis=1).ravel()
    after = np.tile([False, True], switches.size)
    offset = np.repeat(offset, 2)
    inside = (added > t0) & (added < t1)
    # A point of an earlier split is there already, to the rounding of its unit.
    new = inside & (np.abs(added[:, None] - t[None, :]).min(axis=1) > 0.5 * offset)
    if not new.any():
        return solution
    added, after = added[new], after[new]
    rows = _state_at(solution, added, after, 2.0 * float(offset.max()))
    order = np.argsort(np.concatenate([t, added]), kind="stable")
    shown = np.asarray(solution.t, dtype=float)
    per_native = 1.0 / native_time_factor(plant.time_unit, solution._requested_time_unit)
    return dataclasses.replace(
        solution,
        t=np.concatenate([shown, added * per_native])[order],
        state=np.concatenate([np.asarray(solution.state, dtype=float), rows])[order],
        boundary_flux=None,
    )


def phases_resolved(plant, solution) -> bool:
    """Whether averages over ``solution`` can be split at its phase switches.

    True when the solve recorded its state at every switch in the window, or
    when every phase in it holds two saved times (one on a switch counts for
    both phases), so that the state interpolated at a switch comes from the
    phases it joins and not from across an unsaved one.
    """
    t = np.asarray(solution.t_native, dtype=float)
    t0, t1 = float(t[0]), float(t[-1])
    switches = np.asarray(switches_in(plant, t0, t1))
    if not switches.size:
        return True
    tol = 2.0 * SWITCH_OFFSET * max(t1 - t0, float(np.abs(switches).max()))
    if solution.switch_states is not None:
        known = np.asarray(solution.switch_states.t, dtype=float)
        within = switches[(switches > t0 + tol) & (switches < t1 - tol)]
        if all(np.any(np.abs(known - s) <= tol) for s in within):
            return True
    edges = np.unique(np.concatenate([[t0], switches, [t1]]))
    return all(
        np.count_nonzero((t >= a - tol) & (t <= b + tol)) >= 2
        for a, b in itertools.pairwise(edges)
        if b - a > tol
    )


def split_if_resolved(plant, solution) -> tuple:
    """:func:`split_at_switches`, where :func:`phases_resolved` allows it.

    Returns
    -------
    solution : PlantSolution
        Split, or as it was given when it neither recorded its state at the
        switches nor saved every phase: a state interpolated across an unsaved
        phase (a settled blanket averaged with a stirred tank) is further off
        than the average over the saved times.
    resolved : bool
    """
    if not phases_resolved(plant, solution):
        return solution, False
    return split_at_switches(plant, solution), True
