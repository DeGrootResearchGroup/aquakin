"""Whether a solve ends far below zero: finite numbers that no amount can have.

A solver keeps each state to its tolerance, so a concentration that is really zero can
come back slightly negative. Far below that, something else happened: the rates ran
away from a slightly negative state, or the equations go on using a species that has
run out. The solve succeeds either way, so :func:`warn_far_below_zero` says it.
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

#: How far below zero, in the solve's own tolerances (``atol + rtol |y|``), a state is
#: reported. Over every shipped model and the benchmark plants a state that is really
#: zero went at most 1 below; one that ran away, at least 1e4.
FAR_BELOW_ZERO = 100.0

#: The most states a message names.
_NAMED = 3

#: The charge balances the shipped models hold, whose composition is empty.
_CHARGE_BALANCES = frozenset({"SALK", "SHCO", "S_cat", "S_an"})


class NegativeStateWarning(UserWarning):
    """A solve returned a concentration far below zero."""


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
    #: The states, shape ``(n_t, n)``, or ``(n_t, places, n)``.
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
    """One species far below zero, at the place it is lowest in tolerances."""

    depth: float
    lowest: float
    species: str
    where: str
    model: CompiledModel


def _deep_states(group: SavedStates, rtol: float) -> list[_Deep]:
    """Each species of ``group`` far below zero, where it is deepest."""
    values = np.asarray(group.values, dtype=float)
    values = values.reshape(len(values), -1, values.shape[-1])
    start = np.asarray(group.start, dtype=float).reshape(values.shape[1:])
    if not values.size:
        return []
    lowest = values.min(axis=0)
    if not (lowest < 0.0).any():
        return []
    size = np.maximum(np.abs(values).max(axis=0), np.abs(start))
    # With atol = 0 a state at round-off of the others would have next to no tolerance.
    round_off = np.finfo(float).eps * size.max(axis=-1, keepdims=True)
    atol = np.asarray(group.atol, dtype=float)
    atol = atol if atol.ndim == 0 else atol.reshape(-1, values.shape[-1])
    tolerance = atol + rtol * size + round_off
    # A state that starts far below zero was given so, or is of a kind that may be.
    limit = -FAR_BELOW_ZERO * tolerance
    depth = np.where((lowest < limit) & (start >= limit), -lowest / tolerance, 0.0)
    signed = charge_only_species(group.model)
    found = []
    for i in np.flatnonzero(depth.any(axis=0)).tolist():
        name = (group.species or group.model.species)[i]
        if name is not None and name not in signed:
            k = int(depth[:, i].argmax())
            found.append(_Deep(depth[k, i], lowest[k, i], name, group.where(k), group.model))
    return found


def warn_far_below_zero(what: str, groups: Iterable[SavedStates], rtol: float) -> None:
    """Warn with :class:`NegativeStateWarning` of concentrations far below zero.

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
            _message(what, sorted(worst.values(), key=lambda d: -d.depth)),
            NegativeStateWarning,
            stacklevel=2,
            skip_file_prefixes=USER_CALL_SKIP,
        )


def _message(what: str, found: Sequence[_Deep]) -> str:
    """The warning's text: the species, and what can take them there."""
    named = []
    for d in found[:_NAMED]:
        unit = d.model.species_units.get(d.species, "")
        amount = f"{d.lowest:.4g}" + (f" {unit}" if unit not in ("", "-") else "")
        named.append(f"{d.species} falls to {amount}" + (f" in {d.where}" if d.where else ""))
    more = len(found) - len(named)
    text = f"The {what} is far below zero, where no amount can be: {'; '.join(named)}"
    text += f"; and {more} more. " if more else ". "
    text += "Do not use this result. "
    unclipped = sorted({d.model.name for d in found if not d.model.clip_negative_states})
    if unclipped:
        text += (
            f"The rates of {', '.join(map(repr, unclipped))} read a negative state as it is, and "
            "can run away from one just below zero: add `clip_negative_states: true` to the "
            "model file, or give a tighter atol. "
        )
    if any(d.model.clip_negative_states for d in found):
        text += (
            "The rates read a negative state as zero, so the equations go there themselves: a "
            "process keeps using a species that has run out, because its rate has no term that "
            "stops it, or the start or the feed gives a total less than its parts. "
        )
    return text + (
        "If the species may rightly be negative, silence this warning "
        "(aquakin.NegativeStateWarning)."
    )
