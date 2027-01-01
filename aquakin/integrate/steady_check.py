"""The check of a steady state, apart from the search that found it.

Two questions are asked of the state, both about the dynamics at it:

- **Would it stay there?** A small disturbance must not grow. Every state the start held
  counts, however little of it is left: an organism that washed out to almost nothing and
  would grow back is the usual way for a steady state to be wrong.
- **Is it at rest?** How far it would still move, as a part of each state. A small rate
  alone does not say so, since it depends on the clock and on how slow the state is. What is
  slower than the smallest growth that counts moves for the time of that growth and no
  longer: the contents of a tank whose inflow fades as it fills point at the inflow's, which
  they would take thousands of years to reach.

A Jacobian can show a growth the dynamics do not have: where a rate switches at the state
(the flux between two settler layers), it takes one side of the switch. So where it shows
one, it is looked for at states close by as well, and counts only if none is without it.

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

#: The growth of a disturbance above which a steady state fails, per day. Its inverse,
#: 1000 days, is how long a state that is slower still is taken to move.
GROWTH_PER_DAY = 1e-3

#: How far a state may still move before the steady state fails, as a part of it.
REST_DISTANCE = 1e-2

# A state is never judged against less than this part of what the start held of it, nor
# against less than this part of the largest state of its unit. One whose rest is less than
# the last part of it from zero is washing out, and is judged against all the start held.
_OF_THE_START = 1e-3
_OF_THE_LARGEST = 1e-6
_GONE = 0.1

# How many states close by are tried in a row without getting rid of a growth, and how close,
# as a part of each value. About half of them are on the right side of a switch.
_TRIES = 20
_NEARBY = 1e-4

# The states that take part in a mode are those above this part of its largest.
_TAKES_PART = 1e-3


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

    at = own(case.jacobian)
    if _excess(at) == 0.0:
        return CheckFinding(name, "ok", _NO_GROWTH)
    if _excess(close := _quietest_nearby(case, size, present, own)) == 0.0:
        detail = "a rate switches at the state, and a disturbance grows on one side of it only"
        return CheckFinding(name, "could not tell", detail)
    at = close if np.all(np.isfinite(close)) else at
    if not np.all(np.isfinite(at)):
        return CheckFinding(name, "could not tell", "the rates' derivatives are not finite")
    growth, shape = _fastest(at)
    most = [case.name(int(present[i])) for i in np.argsort(-shape)[:3] if shape[i] > 0.0]
    detail = f"a small disturbance grows by {_number(100.0 * growth)} % per day, most in {', '.join(most)}"
    return CheckFinding(name, "failed", detail)


_NO_GROWTH = f"no small disturbance grows by more than {100.0 * GROWTH_PER_DAY:g} % per day"


def _excess(J: np.ndarray) -> float:
    """The growths of ``J`` above the limit, added up; ``inf`` where it is not finite."""
    if not np.all(np.isfinite(J)):
        return np.inf
    growths = np.real(np.linalg.eigvals(J))
    return float(np.sum(growths[growths > GROWTH_PER_DAY]))


def _fastest(J: np.ndarray) -> tuple[float, np.ndarray]:
    """The largest growth of ``J``, and how much of each state is in its mode."""
    values, right = np.linalg.eig(J)
    k = int(np.argmax(np.real(values)))
    return float(np.real(values[k])), np.abs(right[:, k])


def _quietest_nearby(case: SteadyCase, size: np.ndarray, present: np.ndarray, own) -> np.ndarray:
    """``own`` of the Jacobian at the state close by with the least growth found.

    Several rates can switch at one state, each on its own (parallel settlers), so a state
    drawn at random is rarely on the right side of all of them. They are settled one after
    the other: only what takes part in the fastest mode left is drawn again, and a draw is
    kept if it grows less. A growth that is there on both sides outlasts every draw.
    """
    at = lifted(case.state, case.start, size, case.clamped)
    draws = np.random.default_rng(0)
    moved = draws.uniform(-_NEARBY, _NEARBY, at.size)
    best = own(case.dynamics(at * (1.0 + moved))[1])
    excess, missed = _excess(best), 0
    while excess > 0.0 and missed < _TRIES:
        again = np.ones(at.size, dtype=bool)
        if np.isfinite(excess):
            shape = _fastest(best)[1]
            again[present] = shape > _TAKES_PART * np.max(shape)
        trial = np.where(again, draws.uniform(-_NEARBY, _NEARBY, at.size), moved)
        J = own(case.dynamics(at * (1.0 + trial))[1])
        found = _excess(J)
        if found < 0.99 * excess:  # the nudge alone moves a growth by far less
            moved, best, excess, missed = trial, J, found, 0
        else:
            missed += 1
    return best


def _at_rest(case: SteadyCase, size: np.ndarray) -> CheckFinding:
    """How far the state would still move."""
    name = "at rest"
    rate = case.rate * case.per_day / size
    J = case.jacobian * case.per_day * size / size[:, None]
    if not (np.all(np.isfinite(J)) and np.all(np.isfinite(rate))):
        return CheckFinding(name, "failed", "the rates at the state are not finite")
    # The Newton step to rest, but for what is slower than the limit on a growth, which moves
    # at its rate for the inverse of that limit. What is conserved or held does not move.
    try:
        step = np.linalg.solve(GROWTH_PER_DAY * np.eye(rate.size) - J, rate)
    except np.linalg.LinAlgError:  # a growth of exactly the limit
        step = np.linalg.solve(2.0 * GROWTH_PER_DAY * np.eye(rate.size) - J, rate)
    # What is on its way to nothing is always its whole self away from it.
    leaving = np.abs(case.state + step * size) <= _GONE * np.abs(case.state)
    step = np.where(leaving, step * size / np.maximum(size, np.abs(case.start)), step)
    far = float(np.max(np.abs(step), initial=0.0))
    if far <= REST_DISTANCE:
        return CheckFinding(
            name, "ok", f"no state would still move by more than {far:.0e} of itself"
        )
    i = int(np.argmax(np.abs(step)))
    by = f"{_number(100.0 * far)} % of" if far < 10.0 else f"{_number(far)} times"
    return CheckFinding(name, "failed", f"{case.name(i)} would still move by {by} its size")


def _number(value: float) -> str:
    """``value`` to three figures, without an exponent."""
    return f"{float(f'{value:.3g}'):,.10g}"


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
