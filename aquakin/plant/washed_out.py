"""Whether a steady state found algebraically has lost an organism the plant keeps.

:meth:`Plant.steady_state` searches for a root of the plant's equations; the path it
takes there is not the plant's own path in time. It can therefore return a true,
stable steady state that the plant does not reach from the start it was given, with
the nitrifiers washed out or a digester soured, and report it converged.

An organism that the start held and the steady state has lost is the sign of it,
though not proof: an organism with nothing to grow on, or grown slower than it is
drawn off, does wash out. :func:`washed_out` finds such organisms, and
:func:`warn_washed_out` runs the plant forward in time from the same start to tell the
two apart, and warns where the organism survives or the run cannot tell.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp

from aquakin.core.populations import WASHED_OUT_FRACTION
from aquakin.integrate._solver import StepBudgetError
from aquakin.plant.units import unit_model
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.plant.plant import Plant
    from aquakin.plant.results import SteadyStateResult


class WashedOutWarning(UserWarning):
    """The steady state found has lost an organism that the plant keeps when it is
    run forward in time from the same start, or that run could not tell."""


def washed_out(plant: Plant, start: Any, state: Any) -> list[tuple[str, str]]:
    """The organisms ``start`` holds that ``state`` has lost.

    An organism is lost when its largest concentration anywhere in the plant is below
    :data:`~aquakin.core.populations.WASHED_OUT_FRACTION` of its largest in ``start``.
    Anywhere is every state entry that is its concentration: a tank's liquid, a
    biofilm's layers, a settler's layers held by species.

    Only what a model declares under ``populations:`` is an organism here, so a model
    without that block has none to lose.

    Parameters
    ----------
    plant : Plant
    start, state : array-like
        Two plant states, shape ``(n_state,)``.

    Returns
    -------
    list of (str, str)
        The population's name and its biomass species, each organism once per model.
    """
    before, after = (plant._split_state(jnp.asarray(y)) for y in (start, state))
    most: dict[tuple[str, str, str], list[float]] = {}
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if model is None or not model.populations:
            continue
        entries = unit.state_layout().entries
        for population in model.populations:
            biomass = population.biomass
            its_own = (((biomass, 1.0),), model.units_of(biomass))
            at = [i for i, e in enumerate(entries) if (e.carries, e.unit) == its_own]
            held = most.setdefault((model.name, population.name, biomass), [0.0, 0.0])
            for i in at:
                held[0] = max(held[0], float(before[name][i]))
                held[1] = max(held[1], float(after[name][i]))
    return [
        (population, biomass)
        for (_, population, biomass), (had, has) in most.items()
        if had > 0.0 and has < WASHED_OUT_FRACTION * had
    ]


def warn_washed_out(
    plant: Plant,
    start: Any,
    result: SteadyStateResult,
    run_forward: Callable[[], SteadyStateResult],
) -> None:
    """Warn where ``result`` has lost an organism that the plant keeps in time.

    Silent for a result that is not converged, one that is itself a forward run, and
    one whose lost organisms the forward run loses too. The run is made only where an
    organism is lost.

    Parameters
    ----------
    plant : Plant
    start : array-like
        The state the steady state was sought from, shape ``(n_state,)``.
    result : SteadyStateResult
        The steady state found, concrete.
    run_forward : callable
        ``run_forward()`` integrates the plant forward from ``start`` to its steady state.

    Warns
    -----
    WashedOutWarning
    """
    if not result.converged or result.method.endswith("forward"):
        return
    lost = washed_out(plant, start, result.state)
    if not lost:
        return
    found = f"steady_state() found a steady state without {_listed(lost)}, which its start held. "
    try:
        run = run_forward()
    except StepBudgetError:
        doubt = "This could not be confirmed: the forward run made to check it failed."
    else:
        gone = washed_out(plant, start, run.state)
        kept = [organism for organism in lost if organism not in gone]
        if not kept:
            return
        if run.converged:
            doubt = (
                f"Run forward in time from the same start, the plant settles with {_listed(kept)}, "
                "so it does not reach the state returned."
            )
        else:
            doubt = (
                f"This could not be confirmed: run forward in time from the same start, the plant "
                f"still held {_listed(kept)} after {run.time:g} {plant.time_unit}, though it had "
                "not settled."
            )
    warnings.warn(
        f"{found}{doubt} Compare with run_to_steady_state(), or start nearer the state you "
        "expect. check_washout=False skips this check and its forward run.",
        WashedOutWarning,
        stacklevel=2,
        skip_file_prefixes=USER_CALL_SKIP,
    )


def _listed(organisms: list[tuple[str, str]]) -> str:
    return ", ".join(f"{population} ({biomass})" for population, biomass in organisms)
