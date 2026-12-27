"""The plant's expressions of time that switch where a solve cannot find.

A solve ends a step on every switch of a ``step()``, ``floor`` or ``mod`` whose
times it knows (:class:`~aquakin.core.time_expr.ClockSwitches`). One it does not
know (``step(sin(2*pi*t) - 0.9)``) still switches, but a short pulse of it can
fall inside a step and be passed over. That is told once, when the plant is put
together (:func:`warn_unlocated_switches`), and listed by :meth:`Plant.check`.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from aquakin.core.time_expr import UNLOCATED_ADVICE
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.units import UnlocatedSwitchUnit
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.plant import Plant


def unlocated_switches(plant: Plant) -> list[str]:
    """Each expression of the plant with a switch of the clock that a solve cannot
    find, as the part that holds it and the expression (empty when there is none).

    The influents given as expressions, the units' setpoints and the control laws
    (:class:`~aquakin.plant.units.UnlocatedSwitchUnit`) are read, the constants at
    the values the expressions were built with. A switch on a species, a channel
    or a signal is not one of the clock.
    """
    found = [
        f"influent '{name}': {text!r}"
        for name, series in plant.influents.items()
        if isinstance(series, InfluentExpression)
        for text in series.unlocated_switches()
    ]
    found += [
        f"unit '{name}': {text!r}"
        for name in plant._insertion_order
        if isinstance(unit := plant.units[name], UnlocatedSwitchUnit)
        for text in unit.unlocated_switches()
    ]
    return found


def unlocated_switch_warnings(plant: Plant) -> list[str]:
    """The one message on :func:`unlocated_switches`, or no message."""
    found = unlocated_switches(plant)
    if not found:
        return []
    return [f"{UNLOCATED_ADVICE} Here: {'; '.join(found)}."]


def warn_unlocated_switches(plant: Plant) -> None:
    """Warn once of every expression :func:`unlocated_switches` finds."""
    for text in unlocated_switch_warnings(plant):
        warnings.warn(
            f"Plant '{plant.name}': {text}", UserWarning, skip_file_prefixes=USER_CALL_SKIP
        )
