"""What a plant reads wrong, or cannot read, after one unit's model is replaced.

A model is edited by assigning a changed copy to the units that use it. When only
some of them get the copy, a stream crosses, as it is, between two models whose
species are the same and whose contents (the nitrogen of a gram of biomass, say)
may not be. :func:`differing_contents` finds those connections, for a warning at
the solve and for ``Plant.check``. An instrument follows the model of the unit it
senses (:func:`~aquakin.plant.signal_bus.followed_model`), and
:func:`unreadable_channels` finds one whose channel that model cannot give, which
a run refuses.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING

import jax
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.plant.control_law import ControlLawError
from aquakin.plant.signal_bus import followed_model
from aquakin.plant.translators import passes_on_as_is
from aquakin.plant.units import ReagentDosingUnit, SensedModelReader, unit_model
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel
    from aquakin.plant.plant import Plant

#: The relative difference below which two contents are the same number.
_SAME = 1e-9
#: How many connections the warning names.
_NAMED = 3


def unreadable_channels(plant: Plant) -> list[str]:
    """The instruments whose sensed unit now runs a model without the channel
    they measure, as messages.

    Parameters
    ----------
    plant : Plant

    Returns
    -------
    list of str
        One per instrument, naming the unit it senses and what to do.
    """
    problems = []
    for conn in plant.connections:
        unit = plant.units[conn.to_unit]
        model = followed_model(plant, conn)
        if model is None or not isinstance(unit, SensedModelReader):
            continue
        try:
            unit.in_sensed_model(model)
        except ControlLawError as refused:
            problems.append(
                f"Connection {conn.from_unit}.{conn.from_port} -> {conn.to_unit}.{conn.to_port}: "
                f"'{conn.from_unit}' was given model '{model.name}', which cannot give what "
                f"'{conn.to_unit}' measures ({refused}). Give '{conn.from_unit}' a model that "
                f"can, or change what '{conn.to_unit}' measures."
            )
    return problems


def _first_difference(one: dict, other: dict) -> str | None:
    """The first content two composition tables differ in, in words."""
    for species in one:
        a, b = one[species], other.get(species, {})
        for quantity in (*a, *(q for q in b if q not in a)):
            x, y = float(a.get(quantity, 0.0)), float(b.get(quantity, 0.0))
            if not math.isclose(x, y, rel_tol=_SAME, abs_tol=0.0):
                return f"{quantity} of {species}: {x:g} and {y:g}"
    return None


def _contents(plant: Plant, name: str, model: CompiledModel, params) -> dict:
    """The contents ``model`` gives its species at the run's parameters."""
    return model.composition(
        params=np.asarray(plant._params_for_unit(name, params))[: model.n_params]
    )


def _plain_links(plant: Plant) -> Iterator[tuple]:
    """Each connection between two units that passes its stream on as it is, to a
    unit that reads it with its own model, with the name of the unit it leaves.

    A feed is read in the model of the unit it enters, so its connection is none.
    """
    for conn in plant.connections:
        if conn.from_unit is None or not passes_on_as_is(conn.translator):
            continue
        unit = plant.units[conn.to_unit]
        if isinstance(unit, SensedModelReader) and (
            not unit.weighs_contents or followed_model(plant, conn) is not None
        ):
            continue
        yield conn, conn.from_unit


def differing_contents(plant: Plant, params) -> str | None:
    """What a run would read with two sets of contents, or ``None``.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    params : array_like
        The full plant parameter vector of the run (concrete), at which both
        models' contents are compared.

    Returns
    -------
    str or None
        The message, naming the plain connections whose two ends run models that
        give the same species different contents, and what to do.
    """
    found, dosing = [], []
    for conn, left in _plain_links(plant):
        source, target = unit_model(plant.units[left]), unit_model(plant.units[conn.to_unit])
        if source is None or target is None or source is target:
            continue
        differs = _first_difference(
            _contents(plant, left, source, params),
            _contents(plant, conn.to_unit, target, params),
        )
        if differs is None:
            continue
        found.append(
            f"{left}.{conn.from_port} -> {conn.to_unit}.{conn.to_port} "
            f"('{source.name}' to '{target.name}'; {differs})"
        )
        ends = (left, conn.to_unit)
        dosing += [n for n in ends if isinstance(plant.units[n], ReagentDosingUnit)]
    if not found:
        return None
    more = f" and {len(found) - _NAMED} more" if len(found) > _NAMED else ""
    reagent = (
        f" A dosing unit takes its model from its reagent: plant.units['{dosing[0]}'].reagent = "
        f"dataclasses.replace(plant.units['{dosing[0]}'].reagent, model=...)."
        if dosing
        else ""
    )
    return (
        f"Plant '{plant.name}': a stream passes as it is between units whose models give its "
        f"species different contents: {'; '.join(found[:_NAMED])}{more}. The same water then "
        f"reads differently on each side (its TKN or COD), and a mass balance does not close. "
        f"If a copy of the model was meant for the whole plant, assign it to every unit "
        f"(plant.units[...].model = ...).{reagent}"
    )


def warn_differing_contents(plant: Plant, params) -> None:
    """Warn what :func:`differing_contents` finds in a run with ``params``, from
    the user's own line. Nothing for traced parameters."""
    if is_traced(params):
        return
    with jax.ensure_compile_time_eval():  # also for a solve inside a caller's jit
        message = differing_contents(plant, params)
    if message:
        warnings.warn(message, UserWarning, skip_file_prefixes=USER_CALL_SKIP)
