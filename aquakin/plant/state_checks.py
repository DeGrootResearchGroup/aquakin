"""Checks of what a plant solver is given and of the state it returns.

:func:`check_returned_state` is the one place the plant's steady solvers
(``steady_state`` and ``run_to_steady_state``) check the state they return:
each check warns about a state the model is not meant to reach (a store past
its declared maximum; a digester whose methane producers are not growing; a
mineral that had no solid to grow on). :func:`check_solve_start` checks what a
solve or a steady state is given, and :func:`plant_warnings` says the same of a
digester's temperature without a solve. None changes a number.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aquakin.core.methanogens import (
    temperature_blind_digesters,
    warn_not_growing_producers,
    warn_temperature_blind_digesters,
)
from aquakin.core.plausibility import implausible_message
from aquakin.core.populations import warn_past_store_limits
from aquakin.core.temperature import from_kelvin
from aquakin.core.tracing import is_traced
from aquakin.plant.balance import reaction_point_term, unit_terms_at
from aquakin.plant.biogas import is_digester
from aquakin.plant.design_flow import design_flow_finding
from aquakin.plant.edited_models import differing_contents, warn_differing_contents
from aquakin.plant.influent import influent_peaks
from aquakin.plant.kinetic import model_temperature_scale
from aquakin.plant.mineral_check import check_plant_minerals
from aquakin.plant.misread_constants import misread_constants, warn_misread_constants
from aquakin.plant.units import ProcessRateUnit, StaticReactionTemperatureUnit, unit_model


def check_solve_start(plant, params) -> None:
    """Check what a solve or a steady state is given, before it runs: that the rate
    constants its builder set are read at the temperature they hold at
    (:mod:`aquakin.plant.misread_constants`), that no stream passes between two sets
    of contents (:mod:`aquakin.plant.edited_models`), and the temperature of each digester
    held at its own ``T``. It reads the parameters only and assembles no stream, so
    it costs a solve nothing to speak of. Traced parameters have no value to check
    and are skipped; concrete ones are read outside any trace the solve runs in (a
    ``jax.jit`` around it), where even a constant would be traced.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    params : array_like
        The full plant parameter vector.
    """
    if is_traced(params):
        return
    warn_misread_constants(plant, params)
    warn_differing_contents(plant, params)
    with jax.ensure_compile_time_eval():
        warn_temperature_blind_digesters(_held_temperatures(plant, params))


def check_returned_state(
    plant, state, params, t, stacklevel: int, *, design: dict | None = None, minerals: bool = True
) -> None:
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
    design : dict, optional
        The solve's ``design`` overrides, which the mineral check's right-hand
        side reads.
    minerals : bool, optional
        Check for a mineral with no solid to grow on. ``False`` where ``state``
        ends a forward solve, which has checked its own saved states.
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
    _check_digesters(plant, state, params, t, stacklevel + 1)
    if minerals:
        check_plant_minerals(
            plant, "plant steady state", [t], jnp.asarray(state)[None], params, design
        )


def _check_digesters(plant, state, params, t, stacklevel: int) -> None:
    """:func:`~aquakin.core.methanogens.warn_not_growing_producers` over the
    plant's digesters (:func:`~aquakin.plant.biogas.is_digester`), each at the
    point its own rates run at."""
    names = [
        n
        for n in plant._unit_order
        if is_digester(plant.units[n]) and isinstance(plant.units[n], ProcessRateUnit)
    ]
    if not names:
        return
    points = _reaction_points(plant, state, params, t, names)
    places = [(f"unit '{n}'", plant.units[n].model, *points[n], 0) for n in names]
    warn_not_growing_producers("plant steady state", places, stacklevel=stacklevel + 1)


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


def _held_temperatures(plant, params) -> list:
    """The plant's digesters as the temperature check takes them, each at its own
    ``T`` on the scale of its model, but for one whose model has no temperature. A
    unit that follows its feed's temperature cannot run a model with a headspace, so
    no digester does."""
    places = []
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if model is None or not isinstance(unit, StaticReactionTemperatureUnit):
            continue
        if not is_digester(unit):
            continue
        T = unit.static_reaction_temperature_K(plant._params_for_unit(name, params))
        if T is not None:
            T = from_kelvin(T, model_temperature_scale(model))
            places.append((f"unit '{name}'", model, {"T": T}, 0))
    return places


def plant_warnings(plant) -> list[str]:
    """What a solve of ``plant`` at its default parameters would warn about that
    can be told without solving it, for ``Plant.check``: rate constants read at
    another temperature than they hold at, the temperature of a digester held at its
    own ``T``, a feed far from the design flow, and each influent's concentrations."""
    with jax.ensure_compile_time_eval():  # the plant is concrete, also inside a caller's trace
        params = plant.default_parameters()
        findings = [
            misread_constants(plant, params),
            differing_contents(plant, params),
            temperature_blind_digesters(_held_temperatures(plant, params)),
            design_flow_finding(plant),
        ]
        for name, influent in plant.influents.items():
            peaks = influent_peaks(influent)
            findings.append(implausible_message(influent.model, peaks, f"influent '{name}'"))
        return [message for message in findings if message]
