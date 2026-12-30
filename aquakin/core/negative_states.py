"""Whether a solve ends far below zero: finite numbers that no amount can have.

A solver keeps each state to its tolerance, so a concentration that is really zero can
come back slightly negative. Far below that, something else happened: the rates ran
away from a slightly negative state, or the equations go on using a species that has
run out. The solve succeeds either way, so :func:`warn_far_below_zero` says it.

Only where a solve ends is judged. A state that ran away does not come back, while one
that the equations take below zero for a while does: BSM2, started from its plain
initial state, uses more ammonia than one tank has in the first hours, then settles.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from jax.typing import ArrayLike

from aquakin.core.tracing import is_traced
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel

#: How far below zero, in the solve's own tolerances (``atol + rtol y``, ``y`` its largest
#: value), a state is reported. Over every shipped model and the benchmark plants a state
#: that is really zero ended at most 1 below; one that ran away, at least 2e5.
FAR_BELOW_ZERO = 100.0

#: The amount below zero that is too small to report, over the largest concentration in
#: the same place or the model's defaults. A species that starts at zero has a tolerance
#: near round-off, so a residue of any step can be hundreds of them.
NEGLIGIBLE = 1e-6

#: The most states a message names.
_NAMED = 3

#: The charge balances the shipped models hold, whose composition is empty.
_CHARGE_BALANCES = frozenset({"SALK", "SHCO", "S_cat", "S_an"})


class NegativeStateWarning(UserWarning):
    """A solve ended with a concentration far below zero."""


def charge_only_species(model: CompiledModel) -> set[str]:
    """The species of ``model`` that are a balance of charge and no material, so that an
    acid stream has them below zero: the shipped models' alkalinities and strong ions,
    and any species declared with ``composition: {charge: ...}`` alone. A species that
    declares nothing is taken for a material."""
    declared = {s for s, held in model.species_composition.items() if set(held) == {"charge"}}
    return declared | (_CHARGE_BALANCES & set(model.species))


class SavedStates(NamedTuple):
    """Saved states of one model, for :func:`warn_far_below_zero`: one place of a
    result (a plant's unit), or many alike (a reactor's cells)."""

    model: CompiledModel
    #: The states in order, shape ``(n_t, n)``, or ``(n_t, places, n)``: the last one is
    #: judged, against the largest of each.
    values: Any
    #: The states the solve started from, ``values``' shape without its first axis.
    start: Any
    #: The absolute tolerance, broadcast against ``start``.
    atol: ArrayLike
    #: Place ``k`` as the message names it (``"unit 'tank'"``), or ``""``.
    where: Callable[[int], str] = lambda k: ""
    #: Each column's species, or ``None`` for one that is no concentration or that a
    #: unit declares signed. ``None`` for the model's species in order.
    species: Sequence[str | None] | None = None


class _Deep(NamedTuple):
    """One species that ended far below zero, at the place it did so by most tolerances."""

    depth: float
    species: str
    where: str
    model: CompiledModel


def _deep_states(group: SavedStates, rtol: float) -> list[_Deep]:
    """Each species of ``group`` that ends far below zero, where it is deepest."""
    values = np.asarray(group.values, dtype=float)
    if not values.size:
        return []
    values = values.reshape(len(values), -1, values.shape[-1])
    start = np.asarray(group.start, dtype=float).reshape(values.shape[1:])
    end = values[-1]
    if not (end < 0.0).any():
        return []
    # Not the negative values: a depth measured against itself could not pass 1/rtol.
    size = np.maximum(values.max(axis=0), np.maximum(start, 0.0))
    reference = np.abs(np.asarray(group.model.default_concentrations())).max(initial=0.0)
    negligible = NEGLIGIBLE * np.maximum(size.max(axis=-1, keepdims=True), reference)
    atol = np.asarray(group.atol, dtype=float)
    atol = atol if atol.ndim == 0 else atol.reshape(-1, values.shape[-1])
    tolerance = np.maximum(atol + rtol * size, np.finfo(float).tiny)
    # A state that starts far below zero was given so, or is of a kind that may be.
    limit = -np.maximum(FAR_BELOW_ZERO * tolerance, negligible)
    depth = np.where((end < limit) & (start >= limit), -end / tolerance, 0.0)
    signed = charge_only_species(group.model)
    found = []
    for i in np.flatnonzero(depth.any(axis=0)).tolist():
        name = (group.species or group.model.species)[i]
        if name is not None and name not in signed:
            k = int(depth[:, i].argmax())
            found.append(_Deep(depth[k, i], name, group.where(k), group.model))
    return found


def warn_far_below_zero(what: str, groups: Iterable[SavedStates], rtol: float) -> None:
    """Warn with :class:`NegativeStateWarning` of concentrations that end far below zero.

    Parameters
    ----------
    what : str
        The result, as the message names it (``"batch reactor solve"``).
    groups : iterable of SavedStates
        The result's states. Nothing is checked when any of them is traced (a
        solve inside ``jax.jit`` or ``jax.grad``): its states have no value to read.
    rtol : float
        The relative tolerance of the solve.
    """
    groups = list(groups)
    if is_traced(rtol) or any(is_traced(g.values, g.start, g.atol) for g in groups):
        return
    worst: dict[tuple[str, str], _Deep] = {}
    for group in groups:
        for deep in _deep_states(group, float(rtol)):
            key = (deep.model.name, deep.species)
            if key not in worst or deep.depth > worst[key].depth:
                worst[key] = deep
    if worst:
        warnings.warn(
            _message(what, list(worst.values())),
            NegativeStateWarning,
            stacklevel=2,
            skip_file_prefixes=USER_CALL_SKIP,
        )


def _message(what: str, found: Sequence[_Deep]) -> str:
    """The warning's text: the species, and what can take them there.

    It gives no value, so that Python's default filter, which repeats a warning whose
    text differs, shows a loop of solves one warning and not one for each.
    """
    named = ", ".join(
        f"{d.species} of model '{d.model.name}'" + (f" in {d.where}" if d.where else "")
        for d in found[:_NAMED]
    )
    text = f"The {what} ends far below zero, where no amount can be: {named}"
    text += " and others. " if len(found) > _NAMED else ". "
    if any(not d.model.clip_negative_states for d in found):
        text += (
            "A model without `clip_negative_states: true` reads a negative state as it is, and its "
            "rates can run away from one just below zero: set it in the model file, or give a "
            "tighter atol, and do not use this result. "
        )
    if any(d.model.clip_negative_states for d in found):
        text += (
            "With `clip_negative_states: true` the solver is hardly the cause: the model's own "
            "equations go there. A process keeps using a species that has run out, because its "
            "rate has no term that stops it (so a run that ends in the first hours of a start-up "
            "can catch a dip), or the start or the feed gives a total less than its parts. "
        )
    return text + (
        "If the species may rightly be negative, silence this warning "
        "(aquakin.NegativeStateWarning)."
    )
