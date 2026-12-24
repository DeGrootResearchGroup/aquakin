"""Which rate made a solve's step size collapse.

A :class:`~aquakin.integrate._solver.StepCollapseError` says where the step
size fell to the floating-point spacing of ``t``. This module says why: at the
state the collapsed step started from, it finds the process whose rate turns
most sharply and, when that rate changes by more than itself within the solve's
own tolerance, says that no stage iteration can carry a step past it (a rate law
with a pole there, or a switch that sharp), so the advice to let the stage
solve keep iterating (``persistent_newton``) does not apply.

The sharpness of a rate ``r`` is its elasticity, ``max_j |y_j ∂r/∂y_j| / |r|``:
the relative change in ``r`` per relative change in the state it depends on most.
A Monod or mass-action rate has an elasticity near 1. A step the solve accepts
moves each state by about ``rtol`` of itself, so a rate whose elasticity exceeds
``1 / rtol`` changes by more than its own size within one acceptable step; at
the pole of a max-ratio limiter (asm2d_tud's glycogen term at
``f = fGLY_max + KfGLY``) it is ~1e8. The reactor and the plant evaluate their
rates and hand them to :func:`diagnose_collapse`.

A rate that is itself infinite or NaN there is named first: it is what stopped
the step, whatever the others do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import numpy as np

from aquakin.core.positivity import limited_rates


class ProcessSensitivity(NamedTuple):
    """The rates of one place's processes and their elasticities.

    Attributes
    ----------
    where : str
        Where the processes run, as a message names it (a unit, or ``""`` for a
        single reactor).
    names : tuple of str
        The processes.
    rates : np.ndarray
        Their rates, shape ``(n,)``.
    elasticity : np.ndarray
        ``max_j |y_j ∂r_i/∂y_j| / |r_i|`` of each, shape ``(n,)``.
    """

    where: str
    names: tuple
    rates: np.ndarray
    elasticity: np.ndarray


@dataclass(frozen=True)
class CollapseDiagnosis:
    """What :func:`diagnose_collapse` found at a collapsed step.

    Attributes
    ----------
    text : str
        A sentence naming the process and where it runs, for the error.
    unresolvable : bool
        The named rate changes by more than itself within the solve's
        tolerance, so iterating the stage solve longer cannot help.
    """

    text: str
    unresolvable: bool


#: A rate smaller than this fraction of the largest at the collapse is not
#: ranked by its elasticity: a rate passing through zero has an unbounded
#: elasticity that says nothing about the step size.
NEGLIGIBLE_RATE = 1e-9


def _process(place: ProcessSensitivity, i: int) -> str:
    """Process ``i`` of ``place`` as a message names it."""
    at = f" in unit '{place.where}'" if place.where else ""
    return f"process '{place.names[i]}'{at}"


def _largest(place: ProcessSensitivity) -> float:
    """The largest rate magnitude of ``place``, 0 when it has no processes."""
    return float(np.max(np.abs(place.rates))) if place.rates.size else 0.0


def process_sensitivity(where: str, model, C, params, conditions) -> ProcessSensitivity:
    """The rates of ``model``'s processes at ``C`` and their elasticities.

    The rates are those the reaction term runs, after the model's positivity
    limiter, so a process the limiter throttles is ranked as it is integrated.
    A species at exactly zero adds nothing to an elasticity: a relative change
    of it is undefined, and ``0 * inf`` from a rate whose derivative is
    infinite there would otherwise make the elasticity NaN.

    Parameters
    ----------
    where : str
        Where the processes run (see :class:`ProcessSensitivity`).
    model : CompiledModel
    C : array
        Concentrations, shape ``(n_species,)``.
    params : array
        The model's parameter vector.
    conditions : dict
        The condition arrays the rates are evaluated at.

    Returns
    -------
    ProcessSensitivity
    """

    stoich = model.compute_stoich(params)

    def rates(c):
        return limited_rates(model, model.rates(c, params, conditions, 0), stoich, c)

    r = np.asarray(rates(C))
    jac = np.asarray(jax.jacfwd(rates)(C))
    y = np.asarray(C)[None, :]
    with np.errstate(invalid="ignore"):
        scale = np.max(np.abs(np.where(y == 0.0, 0.0, jac * y)), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        elasticity = np.where(r != 0.0, scale / np.abs(r), 0.0)
    return ProcessSensitivity(where, tuple(model.reaction_names), r, elasticity)


def diagnose_collapse(places, rtol: float) -> CollapseDiagnosis | None:
    """Name the process whose rate turns most sharply among ``places``.

    Parameters
    ----------
    places : iterable of ProcessSensitivity
        Every place's processes at the collapsed step's start state.
    rtol : float
        The solve's relative tolerance.

    Returns
    -------
    CollapseDiagnosis or None
        ``None`` when no place has a non-zero rate. A non-finite rate is named
        as unresolvable; a NaN elasticity ranks below every number.
    """
    places = list(places)
    for place in places:
        bad = np.flatnonzero(~np.isfinite(place.rates))
        if bad.size:
            i = int(bad[0])
            return CollapseDiagnosis(
                f"At the state the collapsed step started from, {_process(place, i)} has a "
                f"rate of {place.rates[i]}, so no step from there has a finite derivative. "
                "Check that the state there is one the model is meant to reach.",
                unresolvable=True,
            )
    largest = max((_largest(p) for p in places), default=0.0)
    if largest == 0.0:
        return None
    best = None
    for place in places:
        live = np.abs(place.rates) > NEGLIGIBLE_RATE * largest
        if not live.any():
            continue
        rank = np.where(live & ~np.isnan(place.elasticity), place.elasticity, -1.0)
        i = int(np.argmax(rank))
        if best is None or rank[i] > best[0]:
            best = (float(rank[i]), place, i)
    assert best is not None, "the place with the largest rate has a live process"
    _, place, i = best
    elasticity = float(place.elasticity[i])
    unresolvable = elasticity * rtol > 1.0
    top = max(places, key=_largest)
    k = int(np.argmax(np.abs(top.rates)))
    text = (
        f"At the state the collapsed step started from, the most sharply turning rate is "
        f"{_process(place, i)} (rate {place.rates[i]:.3g}; a relative change of a state moves "
        f"it by {elasticity:.3g} times as much)"
    )
    if (top.where, k) != (place.where, i):
        text += f", and the largest rate is {_process(top, k)} ({top.rates[k]:.3g})"
    text += "."
    if unresolvable:
        text += (
            f" That rate changes by more than itself within one step the solve's tolerance "
            f"(rtol {rtol:g}) accepts, as a rate law does next to a pole or a sign switch, so no "
            "integrator setting carries a step past it. Check that the state there is one the "
            "model is meant to reach."
        )
    return CollapseDiagnosis(text, unresolvable)
