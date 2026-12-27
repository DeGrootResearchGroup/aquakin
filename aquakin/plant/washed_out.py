"""Organisms that a plant's algebraic steady state has lost.

``Plant.steady_state`` solves ``dy/dt = 0``, and a plant can have more than one
answer: one with an organism established, and one from which it has washed out.
Both are steady states with a residual at the solver's tolerance, so neither the
residual nor the stability of the root says which of them the plant settles at
from its start. :func:`warn_washed_out` names the organisms that the start held
and the answer does not.
"""

from __future__ import annotations

import warnings

import numpy as np

from aquakin.core.populations import WASHED_OUT_FRACTION
from aquakin.core.tracing import is_traced
from aquakin.plant.units import unit_model


class WashedOutWarning(UserWarning):
    """The steady state found has lost an organism that its start held, which
    need not be where the plant settles from that start."""


def washed_out(plant, start, state) -> list[tuple[str, str]]:
    """The populations of ``plant`` that ``start`` holds and ``state`` has lost.

    Each is judged over the whole plant, by its largest concentration in any unit,
    so an organism that lives in some tanks and not in others is not lost.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    start, state : array_like
        Flat plant states: where the solve began, and what it found.

    Returns
    -------
    list of (str, str)
        ``(population, biomass)`` for each whose biomass is below
        :data:`~aquakin.core.populations.WASHED_OUT_FRACTION` of what ``start``
        holds, in the models' declaration order.
    """
    before, after = (plant._split_state(np.asarray(y)) for y in (start, state))
    most: dict[tuple, list[float]] = {}
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if model is None or not plant._is_concentration_unit(unit):
            continue
        for pop in model.populations:
            i = model.species_index[pop.biomass]
            held = most.setdefault((model.name, pop.name, pop.biomass), [0.0, 0.0])
            held[0] = max(held[0], float(before[name][i]))
            held[1] = max(held[1], float(after[name][i]))
    return [
        (population, biomass)
        for (_, population, biomass), (had, has) in most.items()
        if had > 0.0 and has < WASHED_OUT_FRACTION * had
    ]


def warn_washed_out(plant, start, result, stacklevel: int = 2) -> None:
    """Warn with :class:`WashedOutWarning` when an algebraic steady state has lost
    an organism its start held (:func:`washed_out`).

    A state found by integrating forward is where the plant goes from its start,
    so an organism missing from it did wash out and nothing is said. Nor is it for
    a result that did not converge, which reports that itself, or for traced
    states, which have no value to read.

    Parameters
    ----------
    plant : Plant
    start : array_like
        The flat state the solve began from.
    result : SteadyStateResult
        What it found.
    stacklevel : int
        As :func:`warnings.warn`, counted from the caller.
    """
    if is_traced(start) or is_traced(result.state):
        return
    if not result.converged or result.method.endswith("forward"):
        return
    lost = washed_out(plant, start, result.state)
    if not lost:
        return
    names = ", ".join(f"{population} ({biomass})" for population, biomass in lost)
    warnings.warn(
        f"The steady state found has lost organisms that its start held: {names}. It can be a "
        "true steady state and still not the one the plant settles at from there, which "
        "steady_state() cannot tell. Compare it with run_to_steady_state(), which follows the "
        "plant in time, or start steady_state(y0=...) from a state of an established plant.",
        WashedOutWarning,
        stacklevel=stacklevel + 1,
    )
