"""Checks of what a plant solver is given and of the state it returns.

:func:`check_returned_state` is the one place the plant's steady solvers
(``steady_state`` and ``run_to_steady_state``) check the state they return:
each check warns about a state the model is not meant to reach (a store past
its declared maximum; a digester whose methane producers are not growing).
:func:`check_solve_start` checks a dynamic solve's input, and
:func:`plant_warnings` says the same without a solve. None changes a number.
"""

from __future__ import annotations

import jax.numpy as jnp

from aquakin.core.methanogens import (
    temperature_blind_digesters,
    warn_not_growing_producers,
    warn_temperature_blind_digesters,
)
from aquakin.core.plausibility import implausible_message
from aquakin.core.populations import warn_past_store_limits
from aquakin.core.temperature import from_kelvin
from aquakin.plant.balance import reaction_point_term, unit_terms_at
from aquakin.plant.biogas import is_digester
from aquakin.plant.design_flow import design_flow_finding
from aquakin.plant.influent import influent_peaks
from aquakin.plant.kinetic import model_temperature_scale
from aquakin.plant.units import ProcessRateUnit, StaticReactionTemperatureUnit, unit_model


def check_returned_state(plant, state, params, t, stacklevel: int, *, solved: bool = False) -> None:
    """Check a steady state the plant returns (concrete: both steady solvers
    read its convergence as Python values first).

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    state : array_like
        The flat plant state returned.
    params : array_like
        The full plant parameter vector it was found at.
    t : float
        The plant time whose inputs the state answers (the steady state's
        influent time, or where a forward run stopped).
    stacklevel : int
        As :func:`warnings.warn`, counted from the caller.
    solved : bool, optional
        Whether ``Plant.solve`` found the state: it has then checked the
        temperature of the digesters held at their own ``T``.
    """
    states = plant._split_state(jnp.asarray(state))
    places = []
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if model is not None and plant._is_concentration_unit(unit):
            C = states[name][: model.n_species]
            places.append((f"unit '{name}'", model, C, plant._params_for_unit(name, params)))
    warn_past_store_limits("plant steady state", places, stacklevel=stacklevel + 1)
    places = _digester_places(plant, state, params, t)
    warn_not_growing_producers("plant steady state", places.values(), stacklevel=stacklevel + 1)
    held = _held_temperatures(plant, params) if solved else {}
    warn_temperature_blind_digesters(
        (where, model, conditions, loc)
        for name, (where, model, _, _, conditions, loc) in places.items()
        if name not in held
    )


def check_solve_start(plant, params) -> None:
    """Check what a dynamic solve is given, before it runs (concrete): the
    temperature of each digester held at its own ``T``. It reads the parameters
    only and assembles no stream, so it costs a solve nothing to speak of; a
    digester that follows its feed is checked in the steady state returned.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    params : array_like
        The full plant parameter vector.
    """
    warn_temperature_blind_digesters(_held_temperatures(plant, params).values())


def _digester_places(plant, state, params, t) -> dict:
    """The plant's digesters (:func:`~aquakin.plant.biogas.is_digester`) by name, as the
    checks of :mod:`aquakin.core.methanogens` take them, each at the point its
    own rates run at."""
    names = [
        n
        for n in plant._unit_order
        if is_digester(plant.units[n]) and isinstance(plant.units[n], ProcessRateUnit)
    ]
    if not names:
        return {}
    points = _reaction_points(plant, state, params, t, names)
    return {n: (f"unit '{n}'", plant.units[n].model, *points[n], 0) for n in names}


def _reaction_points(plant, state, params, t, names) -> dict:
    """``{unit: (C, params, conditions)}``, the point each named unit's rates run
    at (:meth:`~aquakin.plant.units.ProcessRateUnit.reaction_point`).

    A unit held at its static temperature
    (:class:`~aquakin.plant.units.StaticReactionTemperatureUnit`, as both
    digesters are) runs its kinetics whatever its inlets, so its point is read
    from its own state and parameters alone. Any other is fed the inputs and
    signals the plant's assembly hands it (:func:`~aquakin.plant.balance.unit_terms_at`),
    which on a plant the size of BSM2 costs seconds when run eagerly.
    """
    states = plant._split_state(jnp.asarray(state))
    points = {
        n: plant.units[n].reaction_point(states[n], {}, plant._params_for_unit(n, params), None)
        for n in names
        if isinstance(plant.units[n], StaticReactionTemperatureUnit)
    }
    streamed = [n for n in names if n not in points]
    if streamed:
        points.update(unit_terms_at(plant, t, state, params, streamed, reaction_point_term))
    return points


def _temperatures(places) -> list:
    """``places`` without their states and parameters, which the temperature
    check does not read."""
    return [(where, model, conditions, loc) for where, model, _, _, conditions, loc in places]


def _held_temperatures(plant, params) -> dict:
    """``{unit name: place}`` of the digesters held at their own ``T``, as the
    temperature check takes them, on the scale of each one's model."""
    places = {}
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if model is None or not is_digester(unit):
            continue
        if isinstance(unit, StaticReactionTemperatureUnit):
            T = unit.static_reaction_temperature_K(plant._params_for_unit(name, params))
            if T is not None:
                T = from_kelvin(T, model_temperature_scale(model))
                places[name] = (f"unit '{name}'", model, {"T": T}, 0)
    return places


def plant_warnings(plant) -> list[str]:
    """What a solve of ``plant`` at its default parameters would warn about that
    can be told without solving it, for ``Plant.check``: the temperature of a
    digester held at its own ``T``, a feed far from the design flow, and each
    influent's concentrations."""
    held = _held_temperatures(plant, plant.default_parameters())
    findings = [temperature_blind_digesters(held.values()), design_flow_finding(plant)]
    for name, influent in plant.influents.items():
        peaks = influent_peaks(influent)
        findings.append(implausible_message(influent.model, peaks, f"influent '{name}'"))
    return [message for message in findings if message]
