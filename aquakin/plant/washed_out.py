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
from typing import TYPE_CHECKING, Any, NamedTuple

import jax.numpy as jnp

from aquakin.core.populations import WASHED_OUT_FRACTION
from aquakin.integrate._solver import StepBudgetError
from aquakin.plant.units import ReactionBalanceUnit, unit_model
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.plant.plant import Plant
    from aquakin.plant.results import SteadyStateResult


class WashedOutWarning(UserWarning):
    """The steady state found has lost an organism that the plant keeps when it is
    run forward in time from the same start, or that run could not tell."""


class LostOrganism(NamedTuple):
    """An organism that a unit held in one plant state and has lost in another."""

    unit: str
    population: str
    biomass: str


#: How long the forward run may take to settle, in days: the default ``max_time`` of
#: :meth:`Plant.run_to_steady_state` on a day clock, whatever the plant's clock is.
CHECK_RUN_DAYS = 1000.0


def washed_out(plant: Plant, start: Any, state: Any) -> list[LostOrganism]:
    """The organisms that units hold in ``start`` and have lost in ``state``.

    A unit has lost an organism when its largest concentration there is below
    :data:`~aquakin.core.populations.WASHED_OUT_FRACTION` of its largest in ``start``,
    over every state entry that is its concentration: a tank's liquid, a biofilm's
    layers, a settler's layers held by species. Units are read one by one, so that one
    of two digesters or parallel tanks is not hidden by the other. Only units where
    reactions run are read
    (:class:`~aquakin.plant.units.ReactionBalanceUnit`): elsewhere, as in a primary
    clarifier, organisms only pass through, and go when their feed holds none.

    Only what a model declares under ``populations:`` is an organism here, so a model
    without that block has none to lose.

    Parameters
    ----------
    plant : Plant
    start, state : array-like
        Two plant states, shape ``(n_state,)``.

    Returns
    -------
    list of LostOrganism
        In the plant's unit order.
    """
    before, after = (plant._split_state(jnp.asarray(y)) for y in (start, state))
    lost = []
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if not isinstance(unit, ReactionBalanceUnit) or model is None:
            continue
        entries = unit.state_layout().entries
        for population in model.populations:
            biomass = population.biomass
            its_own = (((biomass, 1.0),), model.units_of(biomass))
            at = [i for i, e in enumerate(entries) if (e.carries, e.unit) == its_own]
            had = max((float(before[name][i]) for i in at), default=0.0)
            has = max((float(after[name][i]) for i in at), default=0.0)
            if had > 0.0 and has < WASHED_OUT_FRACTION * had:
                lost.append(LostOrganism(name, population.name, biomass))
    return lost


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
    try:
        run = run_forward()
    except StepBudgetError:
        found = (
            f"steady_state() found a steady state without {_listed(lost)}, which its start held. "
            "Whether the plant loses them too could not be confirmed: the forward run made to "
            "check it failed."
        )
    else:
        gone = washed_out(plant, start, run.state)
        kept = [organism for organism in lost if organism not in gone]
        if not kept:
            return
        found = (
            f"steady_state() found a steady state without {_listed(kept)}, which its start held. "
            "Run forward in time from the same start, the plant "
        )
        if run.converged:
            found += "settles with them, so it does not reach the state returned."
        else:
            found += (
                f"still held them after {run.time:g} {plant.time_unit}, so it probably does not "
                "reach the state returned. That could not be confirmed, because the run had not "
                "fully settled."
            )
    warnings.warn(
        f"{found} Compare with run_to_steady_state(), or start nearer the state you expect. "
        "check_washout=False skips this check and its forward run.",
        WashedOutWarning,
        stacklevel=2,
        skip_file_prefixes=USER_CALL_SKIP,
    )


def _listed(organisms: list[LostOrganism]) -> str:
    """The organisms by name, each with the units it is lost from."""
    units: dict[str, list[str]] = {}
    for unit, population, biomass in organisms:
        units.setdefault(f"{population} ({biomass})", []).append(unit)
    where: dict[tuple[str, ...], list[str]] = {}
    for organism, names in units.items():
        where.setdefault(tuple(names), []).append(organism)
    return "; ".join(f"{', '.join(who)} in {', '.join(names)}" for names, who in where.items())
