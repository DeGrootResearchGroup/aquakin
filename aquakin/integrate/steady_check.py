"""The check of a steady state, apart from the search that found it.

Two questions are asked of the state, both about the dynamics at it:

- **Would it stay there?** A small disturbance must not grow. Every state the start held
  counts, however little of it is left: an organism that washed out to almost nothing and
  would grow back is the usual way for a steady state to be wrong.
- **Is it at rest?** The distance to the rest the rates point to, as a part of each state.
  A small rate alone does not say so, since it depends on the clock and on how slow the
  state is.

A Jacobian can show a growth the dynamics do not have: where a rate switches at the state
(the flux between two settler layers), it takes one side of the switch. So where it shows
one, it is looked for at states close by as well, and counts only if they all show it.

The model's equations are those the search used, so an error in them passes unseen.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.integrate._solver import native_units_per_day
from aquakin.integrate.checks import CheckFinding, CheckReport, warn_failed

#: The growth of a disturbance, and the rate of a state with no rest ahead of it, above
#: which a steady state fails, per day.
GROWTH_PER_DAY = 1e-3

#: The distance from rest above which a steady state fails, as a part of a state.
REST_DISTANCE = 1e-2

# A state is never judged against less than this part of what the start held of it, nor
# against less than this part of the largest state of its unit. One whose rest is less than
# the last part of it from zero is washing out, and is judged against all the start held.
_OF_THE_START = 1e-3
_OF_THE_LARGEST = 1e-6
_GONE = 0.1

# How many states close by are looked at for a growth, and how close, as a part of each
# value. About half of them are on the right side of a switch, where there is one.
_NEIGHBOURS = 20
_NEARBY = 1e-4

# Singular values below this part of the largest are taken as zero.
_SINGULAR = 1e-13


@dataclass(frozen=True)
class SteadyCase:
    """A steady state to check, and the dynamics at it.

    Attributes
    ----------
    state, start : np.ndarray
        The state found, and the one it was sought from, shape ``(n,)``.
    rate : np.ndarray
        ``dy/dt`` at ``state``, shape ``(n,)``, per unit of the clock.
    jacobian : np.ndarray
        ``d(dy/dt)/dy`` at ``state`` (:func:`lifted`), shape ``(n, n)``.
    dynamics : callable
        ``dynamics(y) -> (dy/dt, d(dy/dt)/dy)``, called only where ``jacobian`` shows a
        growth.
    per_day : float
        Units of the clock in a day.
    name : callable
        ``name(i)``: what state ``i`` is called.
    blocks : sequence of np.ndarray
        The indices of the states that share a unit of measurement, block by block; a
        state in none is compared with every state.
    clamped : np.ndarray
        The states that cannot be negative, a boolean mask of shape ``(n,)``.
    """

    state: np.ndarray
    start: np.ndarray
    rate: np.ndarray
    jacobian: np.ndarray
    dynamics: Callable[[np.ndarray], tuple]
    per_day: float
    name: Callable[[int], str]
    blocks: Sequence[np.ndarray]
    clamped: np.ndarray


def sizes(state: np.ndarray, start: np.ndarray, blocks: Sequence[np.ndarray]) -> np.ndarray:
    """What a change of each state is measured against, shape ``(n,)``, positive."""
    held = np.maximum(np.abs(state), np.abs(start))
    least = np.full(state.shape, _OF_THE_LARGEST * np.max(held, initial=0.0))
    for block in blocks:
        least[block] = _OF_THE_LARGEST * np.max(held[block], initial=0.0)
    size = np.maximum(np.maximum(np.abs(state), _OF_THE_START * np.abs(start)), least)
    return np.where(size > 0.0, size, 1.0)


def lifted(state: np.ndarray, start: np.ndarray, size: np.ndarray, clamped: np.ndarray):
    """``state`` with what the start held and a run took to zero or below at a trace.

    Below zero a rate no longer depends on a concentration, so the Jacobian there says
    nothing of whether it would grow back.
    """
    lost = clamped & (state <= 0.0) & (start > 0.0)
    return np.where(lost, np.minimum(start, 1e-6 * size), state)


def check_steady(case: SteadyCase) -> CheckReport:
    """Whether a state is a steady state the dynamics stay at.

    Parameters
    ----------
    case : SteadyCase

    Returns
    -------
    CheckReport
        Two findings, ``"stays put"`` and ``"at rest"``.
    """
    size = sizes(case.state, case.start, case.blocks)
    return CheckReport((_stays_put(case, size), _at_rest(case, size)))


def _stays_put(case: SteadyCase, size: np.ndarray) -> CheckFinding:
    """Whether a small disturbance dies out."""
    name = "stays put"
    present = np.flatnonzero((case.start != 0.0) | (case.state != 0.0))
    if not present.size:
        return CheckFinding(name, "ok", "nothing here can move")

    def own(jacobian) -> np.ndarray:
        # In parts of each state's size, per day; its eigenvalues are the same.
        J = np.asarray(jacobian, dtype=float) * case.per_day * size / size[:, None]
        return J[np.ix_(present, present)]

    least = own(case.jacobian)
    growth = _growth(least)
    if growth <= GROWTH_PER_DAY:
        return CheckFinding(name, "ok", "a small disturbance dies out")
    at = lifted(case.state, case.start, size, case.clamped)
    draws = np.random.default_rng(0).uniform(-_NEARBY, _NEARBY, (_NEIGHBOURS, at.size))
    for draw in draws:
        J = own(case.dynamics(at * (1.0 + draw))[1])
        near = _growth(J)
        if near <= GROWTH_PER_DAY:
            detail = "a rate switches at the state, and a disturbance grows on one side of it only"
            return CheckFinding(name, "could not tell", detail)
        if near < growth:
            least, growth = J, near
    if not np.isfinite(growth):
        return CheckFinding(name, "could not tell", "the rates' derivatives are not finite")
    values, right = np.linalg.eig(least)
    shape = np.abs(np.real(right[:, int(np.argmax(np.real(values)))]))
    most = [case.name(int(present[i])) for i in np.argsort(-shape)[:3] if shape[i] > 0.0]
    detail = f"a small disturbance grows by {_per_day(growth)}, most in {', '.join(most)}"
    return CheckFinding(name, "failed", detail)


def _growth(J: np.ndarray) -> float:
    """The largest real part of an eigenvalue of ``J``; ``inf`` where it is not finite."""
    return float(np.max(np.real(np.linalg.eigvals(J)))) if np.all(np.isfinite(J)) else np.inf


def _at_rest(case: SteadyCase, size: np.ndarray) -> CheckFinding:
    """How far the rest is that the rates point to."""
    name = "at rest"
    rate = case.rate * case.per_day / size
    J = case.jacobian * case.per_day * size / size[:, None]
    if not (np.all(np.isfinite(J)) and np.all(np.isfinite(rate))):
        return CheckFinding(name, "failed", "the rates at the state are not finite")
    held = np.all(J == 0.0, axis=1) & (rate == 0.0)
    J = np.where(held[:, None], np.eye(held.size), J)
    step = _step_to_rest(J, rate)
    if step is None:
        i = int(np.argmax(np.abs(rate)))
        detail = (
            f"{case.name(i)} changes by {_per_day(abs(rate[i]))}, and no rest is ahead of the state"
        )
        return CheckFinding(name, "failed", detail)
    # What is on its way to nothing is always its whole self away from it.
    leaving = np.abs(case.state + step * size) <= _GONE * np.abs(case.state)
    step = np.where(leaving, step * size / np.maximum(size, np.abs(case.start)), step)
    far = float(np.max(np.abs(step), initial=0.0))
    if far <= REST_DISTANCE:
        return CheckFinding(name, "ok", f"within {far:.0e} of itself")
    i = int(np.argmax(np.abs(step)))
    return CheckFinding(
        name, "failed", f"{case.name(i)} is still {_part(far)} of its size away from rest"
    )


def _step_to_rest(J: np.ndarray, rate: np.ndarray) -> np.ndarray | None:
    """The change of state that stops every rate, or ``None`` where there is none.

    Where the Jacobian is singular (the contents of a tank with no flow are conserved)
    the smallest such change, if the rates it leaves are small.
    """
    try:
        step = np.linalg.solve(J, -rate)
    except np.linalg.LinAlgError:
        step = np.full(rate.shape, np.inf)
    if np.all(np.abs(step) <= REST_DISTANCE):
        return step
    least = np.linalg.lstsq(J, -rate, rcond=_SINGULAR)[0]
    left = np.max(np.abs(J @ least + rate), initial=0.0)
    return least if left <= GROWTH_PER_DAY else None


def _per_day(rate: float) -> str:
    return f"{_part(rate)} per day"


def _part(share: float) -> str:
    return f"{100.0 * share:.2g} %" if share < 9.5 else f"{share:.2g} times"


def check_reactor_state(
    solver: str, converged, state, start, rates: Callable, found: tuple, model, places
) -> tuple[bool, CheckReport | None]:
    """Check the steady profile a reactor's search found, and warn if it failed.

    Parameters
    ----------
    solver : str
        Who found it, as the warning names it (``"BiofilmReactor.steady_state"``).
    converged : bool or jax.Array
        The search's own verdict. One that is ``False`` or traced is returned as it is.
    state, start : array-like
        The flat profile found and the one it was sought from, species by species within
        each place, shape ``(n_places * n_species,)``.
    rates : callable
        ``rates(y) -> dy/dt`` of a flat profile.
    found : tuple of array-like
        ``(dy/dt, Jacobian)`` at ``state``.
    model : CompiledModel
        The reactor's model: its species, and its clock.
    places : sequence of str
        What each place along the profile is called.

    Returns
    -------
    (converged, report) : tuple of (bool, CheckReport or None)
        ``None`` where nothing was checked.

    Warns
    -----
    CheckWarning
    """
    if is_traced(converged, state, start, *found) or not bool(converged):
        return converged, None
    n = model.n_species
    state, start = np.asarray(state, dtype=float), np.asarray(start, dtype=float)
    case = SteadyCase(
        state=state,
        start=start,
        rate=np.asarray(found[0]),
        jacobian=np.asarray(found[1]),
        dynamics=jax.jit(lambda y: (rates(y), jax.jacfwd(rates)(y))),
        per_day=native_units_per_day(model.time_unit),
        name=lambda i: f"{model.species[i % n]} in {places[i // n]}",
        blocks=(),
        clamped=np.ones(state.shape, dtype=bool),
    )
    report = check_steady(case)
    remedy = "Integrate forward in time with solve() and compare."
    warn_failed(f"The profile found by {solver}", report, remedy)
    return report.status != "failed", report
