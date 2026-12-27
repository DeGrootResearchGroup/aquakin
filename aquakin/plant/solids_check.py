"""Suspended solids missing from a plant's figures.

A model's total suspended solids (TSS) come in one of two forms
(:func:`~aquakin.plant._constants.tss_weights`), and each can leave solids out
without an error:

- a model with a **solids state** (``XTSS`` in ASM2d, ``XSS`` in ASM3) reads its
  effluent TSS from that state, which holds only what a feed puts in it. A feed
  or reagent that names its particulates and not the state starts it below them;
  the reactions then take out solids that were never put in, and it can go
  negative. A state *above* its particulates is no error: the rest is inorganic
  solids, which these models can hold nowhere else;
- a model **without** one weighs the particulates that carry COD, so an
  inorganic particulate added to it is in no TSS figure.

:func:`missing_solids_warnings` says so before a solve (``Plant.check``), and
:func:`solids_notes` beside the figures of an evaluation. Neither changes a
number.

A unit's own settings can lose or double solids too: :func:`solids_left_out` and
:func:`solids_counted_twice` say so, also before a solve. All three findings of
``Plant.check`` are :func:`solids_warnings`.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.phases import particulate_species
from aquakin.core.tracing import is_traced
from aquakin.integrate._common import native_time_factor
from aquakin.plant._constants import (
    EPS_Q,
    grams_per_m3_factors,
    lumped_tss_state,
    lumped_tss_weights,
    model_tss_grams,
    tss_weights,
)
from aquakin.plant.flow_setpoint import plant_influent_over_times
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.metrics import time_average
from aquakin.plant.units import (
    ReagentDosingUnit,
    SolidsCountingUnit,
    SolidsSeparatingUnit,
    stream_model,
    unit_model,
)
from aquakin.utils.unit_convert import names_element_mass

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel
    from aquakin.plant.plant import Plant
    from aquakin.plant.results import PlantSolution
    from aquakin.plant.streams import StreamSeries

#: How far below its particulates a feed's solids state may be, as a fraction of
#: them: the rounding of a value typed to three figures.
FEED_TOLERANCE = 0.01

#: How far apart the two readings of a stream's solids may be, as a fraction of
#: the larger, before an evaluation gives both.
READING_TOLERANCE = 0.05

#: Solids below this (g/m³) are not compared: a membrane's effluent has none.
_NO_SOLIDS = 0.01

#: Points a feed written as expressions is averaged over, across one day.
_SAMPLES = 97


def left_out_particulates(model: CompiledModel) -> tuple[str, ...]:
    """The particulates a model's TSS leaves out, in model order.

    A content of other solids, one in g of N, P, S or C (ASM1's ``XND``), is not
    one: loading a model decides that the same way. A model that has no TSS at all (no solids state, and no
    particulate carrying COD) gives none, since nothing is left out of a figure
    that does not exist; so does one whose solids state's weights its
    stoichiometry does not determine.

    Parameters
    ----------
    model : CompiledModel
        The model.

    Returns
    -------
    tuple of str
    """
    try:
        weights = tss_weights(model)
    except ValueError:  # no TSS, or weights the stoichiometry does not fix
        return ()
    state = lumped_tss_state(model)
    return tuple(
        s
        for s in particulate_species(model)
        if s != state
        and abs(weights.get(s, 0.0)) < 1e-9
        and not names_element_mass(model.species_units.get(s, ""))
    )


def _left_out_text(model: CompiledModel) -> str | None:
    """What the TSS of ``model`` leaves out, or ``None``."""
    left_out = left_out_particulates(model)
    if not left_out:
        return None
    named = ", ".join(f"{s} ({model.species_units.get(s) or 'no unit'})" for s in left_out)
    return f"the suspended solids of model '{model.name}' leave out {named}"


def _shortfall_text(model: CompiledModel, C: np.ndarray) -> str | None:
    """What is wrong with the solids state of a composition ``C``,
    ``(n_species,)``, or ``None`` when it holds its particulates."""
    state = lumped_tss_state(model)
    if state is None:
        return None
    index = model.species_index
    present = [s for s in particulate_species(model) if s != state and C[index[s]] > 0.0]
    if not present:
        return None
    held, unit = float(C[index[state]]), model.species_units.get(state, "")
    consequence = "so the effluent TSS reads too low and can go negative"
    try:
        weights = lumped_tss_weights(model)
    except ValueError:  # no weights to compare it with: only an empty state is surely wrong
        if held > 0.0:
            return None
        return (
            f"{state}, the suspended solids of model '{model.name}', is {held:.4g} {unit} but "
            f"{', '.join(present)} are not zero, {consequence}. Give {state} their TSS"
        )
    due = sum(weights[s] * float(C[index[s]]) for s in present)
    if held >= due * (1.0 - FEED_TOLERANCE):
        return None
    formula = " + ".join(f"{weights[s]:.4g}*{s}" for s in present)
    return (
        f"{state}, the suspended solids of model '{model.name}', is {held:.4g} {unit} but its "
        f"particulates make {due:.4g}, {consequence}. Set {state} to {formula}, plus any "
        "inorganic solids"
    )


def _mean_composition(plant: Plant, name: str) -> np.ndarray | None:
    """An influent's flow-weighted mean composition, ``(n_species,)``: over its
    record, or over one day for one written as expressions. ``None`` when it is
    traced or brings no flow."""
    feed = plant.influents[name]
    if isinstance(feed, InfluentSeries):
        t = feed.t
    else:
        day = native_time_factor(plant.time_unit, "d") if plant.time_unit else 1.0
        t = jnp.linspace(0.0, day, _SAMPLES)
    if is_traced(t):
        return None
    if t[-1] == t[0]:
        t = t[-1:]  # a record at one instant is held at its last sample
    Q, C, _ = plant_influent_over_times(plant, name, t)
    if is_traced(Q) or is_traced(C):
        return None
    flow = float(time_average(Q, t))
    return np.asarray(time_average(Q[:, None] * C, t)) / flow if flow > 0.0 else None


def solids_warnings(plant: Plant) -> list[str]:
    """What ``Plant.check`` says of a plant's solids: every finding of
    :func:`missing_solids_warnings`, :func:`solids_left_out` and
    :func:`solids_counted_twice`.

    Parameters
    ----------
    plant : Plant
        The plant, with its topology settled.

    Returns
    -------
    list of str
    """
    return [
        *missing_solids_warnings(plant),
        *solids_left_out(plant),
        *solids_counted_twice(plant),
    ]


def _units_with(plant, interface) -> Iterator[tuple]:
    """``(name, unit, model)`` of each unit that has a model and ``interface``."""
    for name, unit in plant.units.items():
        model = unit_model(unit)
        if model is not None and isinstance(unit, interface):
            yield name, unit, model


def solids_left_out(plant) -> list[str]:
    """One message per unit whose list of solids leaves out a particulate of its
    model (:class:`~aquakin.plant.units.SolidsSeparatingUnit`)."""
    found = []
    for name, unit, model in _units_with(plant, SolidsSeparatingUnit):
        setting, solids = unit.separated_solids()
        left_out = [s for s in particulate_species(model) if s not in solids]
        if left_out:
            found.append(
                f"unit '{name}': its {setting} leaves out {', '.join(left_out)}, which "
                f"model '{model.name}' has as particulate, so it leaves with the water as if "
                f"dissolved and an organism washes out; add it to {setting} unless it "
                f"should not settle"
            )
    return found


def solids_counted_twice(plant) -> list[str]:
    """One message per unit that adds its model's own suspended-solids state to
    the particulates the state already holds
    (:class:`~aquakin.plant.units.SolidsCountingUnit`)."""
    found = []
    for name, unit, model in _units_with(plant, SolidsCountingUnit):
        state = lumped_tss_state(model)
        setting, weights = unit.counted_solids()
        parts = [s for s, w in weights.items() if s != state and w != 0.0]
        if state is not None and weights.get(state, 0.0) != 0.0 and parts:
            found.append(
                f"unit '{name}': its {setting} counts {state}, the suspended solids of model "
                f"'{model.name}', together with particulates {state} already holds "
                f"({', '.join(parts)}), so the unit sees about twice the solids; count "
                f"{state} at 0 and each particulate at its own factor, or {state} alone"
            )
    return found


def missing_solids_warnings(plant: Plant) -> list[str]:
    """The suspended solids missing from a plant's TSS, for ``Plant.check``.

    One message for each influent and each dosed reagent whose solids state is
    below the TSS of its particulates by more than :data:`FEED_TOLERANCE`, and
    one for each model whose TSS leaves a particulate out. Nothing is solved.

    Parameters
    ----------
    plant : Plant
        The plant, with its topology settled.

    Returns
    -------
    list of str
    """
    found = []
    with jax.ensure_compile_time_eval():  # concrete inside a caller's jit too
        for name, feed in plant.influents.items():
            C = _mean_composition(plant, name) if lumped_tss_state(feed.model) else None
            text = None if C is None else _shortfall_text(feed.model, C)
            if text:
                found.append(f"influent '{name}': {text}.")
        for name, unit in plant.units.items():
            if not isinstance(unit, ReagentDosingUnit) or is_traced(unit.reagent.composition):
                continue
            text = _shortfall_text(unit.reagent.model, np.asarray(unit.reagent.composition))
            if text:
                found.append(f"unit '{name}', reagent '{unit.reagent.label}': {text}.")
        for model in plant._ordered_models():
            text = _left_out_text(model)
            if text:
                found.append(f"{text}: they are in no TSS, MLSS or sludge figure.")
    return found


def solids_notes(
    plant: Plant,
    t,
    effluent: StreamSeries | None,
    solution: PlantSolution | None = None,
) -> list[str]:
    """What an evaluation says beside its suspended-solids figures.

    On a model with a solids state, the effluent TSS and a limit on it read the
    state, while the sludge figures weigh the particulates. Where the two are
    more than :data:`READING_TOLERANCE` apart, both are given: for the effluent,
    and for the reactor where they are furthest apart. A particulate the TSS
    leaves out is named.

    Parameters
    ----------
    plant : Plant
        The evaluated plant.
    t : array-like
        The times evaluated, ``(n_t,)``.
    effluent : StreamSeries or None
        The effluent at those times.
    solution : PlantSolution, optional
        The solution at those times; without one only the effluent is read.

    Returns
    -------
    list of str
    """
    readings: list = []  # (model, place, the state's mean, the particulates' mean)
    if effluent is not None:
        Q = jnp.asarray(effluent.Q)
        flow = time_average(Q, t) + EPS_Q  # flow-weighted, as the effluent's TSS is
        C = time_average(Q[:, None] * effluent.C, t) / flow
        readings.append((effluent.model, "in the effluent", C))
    if solution is not None:
        # A reactor's state leads with its liquid; what follows (a membrane's fouling,
        # a biofilm, a volume and settler) is not a concentration.
        reactors = plant.activated_sludge_reactors(require_volume=False)
        for name in [n for n in reactors if plant._is_concentration_unit(plant.units[n])]:
            model = stream_model(plant.units[name], name, "weigh its solids")
            liquid = solution.unit_state(name)[:, : model.n_species]
            readings.append((model, f"in unit '{name}'", time_average(liquid, t)))

    notes = []
    for model in {id(m): m for m, _, _ in readings}.values():
        text = _left_out_text(model)
        if text:
            notes.append(f"{text}: no TSS, MLSS or sludge figure here counts them")
        places = [(place, C) for m, place, C in readings if m is model]
        notes += _two_readings_note(model, places)
    return notes


def _two_readings_note(model: CompiledModel, places) -> list[str]:
    """The note giving both readings of the solids, where they disagree."""
    state = lumped_tss_state(model)
    if state is None:
        return []
    (factor,), _ = grams_per_m3_factors(model, [state])
    apart = []
    for place, C in places:
        held = float(C[model.species_index[state]]) * factor
        try:
            counted = float(model_tss_grams(C, model))
        except ValueError:  # the sludge figures, which need the weights, are refused as well
            return []
        larger = max(abs(held), abs(counted))
        if larger > _NO_SOLIDS and abs(held - counted) > READING_TOLERANCE * larger:
            apart.append((abs(held - counted), place, f"{held:.4g} and {counted:.4g} g/m³ {place}"))
    if not apart:
        return []
    stream = [text for _, place, text in apart if place == "in the effluent"]
    tanks = [(gap, text) for gap, place, text in apart if place != "in the effluent"]
    shown = stream + ([max(tanks)[1]] if tanks else [])
    return [
        f"suspended solids: {state} and the TSS of the particulates of model '{model.name}' "
        f"differ, {', '.join(shown)}. The effluent TSS and a limit on it read {state}; MLSS, "
        "sludge production, sludge age and F:M read the particulates. Below them, a feed or "
        f"reagent left {state} out (plant.check() names it) or the run started with too little of "
        "it; above them, it also holds inorganic solids"
    ]
