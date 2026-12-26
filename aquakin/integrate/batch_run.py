"""What was done to an experiment while it ran: doses, and varying conditions.

:class:`Dose` is a scheduled addition, written with species names rather than state
indices; every ``events=`` takes one beside an :class:`~aquakin.Event`.
:class:`Run` puts them with the batch's initial state, so each batch of a fit carries
its own.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.conditions import SpatialConditions
from aquakin.core.hints import did_you_mean
from aquakin.core.tracing import is_traced
from aquakin.integrate.events import Event
from aquakin.integrate.varying_conditions import VaryingConditions

__all__ = ["Dose", "Run", "as_events", "run_key", "split_runs"]


@dataclass(frozen=True, eq=False)
class Dose:
    """An instantaneous addition at known times.

    Parameters
    ----------
    add : mapping of str to float or array-like
        ``species -> increase in its concentration``, in the model's units: the mass
        added over the volume, which is taken not to change. A sequence gives one
        increase per time in ``at``. A plant's species are ``"unit.species"``.
    at : float or sequence of float
        When, on the clock of the solve (``t_obs``'s unit in a fit). A sample at
        exactly the time of a dose is taken before it.
    name : str, optional
        Its name in ``solution.events_log``. Default ``"dose <species>"``.

    Examples
    --------
    >>> Dose({"S_NH": 2.0}, at=[10.0, 20.0]).name
    'dose S_NH'
    """

    add: Mapping[str, Any]
    at: Any
    name: str | None = None

    def __post_init__(self) -> None:
        if any(is_traced(t) for t in jax.tree.leaves(self.at)):
            raise TypeError(
                "a Dose's times must be known numbers, not traced ones: a solve has no "
                "derivative by the time of a dose. Profile over it, or fit the dose's size."
            )
        times = tuple(float(t) for t in np.atleast_1d(np.asarray(self.at, dtype=float)))
        if not self.add or not times:
            raise ValueError("a Dose adds at least one species, at one time or more.")
        if not all(np.isfinite(times)) or any(b <= a for a, b in itertools.pairwise(times)):
            raise ValueError(f"a Dose's times must be finite and strictly increasing; got {times}.")
        for species, amount in self.add.items():
            if jnp.shape(jnp.asarray(amount)) not in ((), (len(times),)):
                raise ValueError(
                    f"Dose of '{species}': give one amount, or one for each of the {len(times)} "
                    f"times; got shape {jnp.shape(jnp.asarray(amount))}."
                )
        object.__setattr__(self, "at", times)
        if self.name is None:
            object.__setattr__(self, "name", "dose " + ", ".join(self.add))

    def event(self, index: Mapping[str, int]) -> Event:
        """The time event that makes this dose, ``index`` placing each species in the
        state (a model's ``species_index``, or a plant's by ``"unit.species"``)."""
        for species in self.add:
            if species not in index:
                raise KeyError(
                    f"Dose of unknown species '{species}'.{did_you_mean(species, index)}"
                )
        slots = jnp.asarray([index[species] for species in self.add], dtype=int)
        amounts = jnp.stack(
            [jnp.broadcast_to(jnp.asarray(a, float), (len(self.at),)) for a in self.add.values()]
        )
        times = np.asarray(self.at)

        def apply(t, y, args):
            return y.at[slots].add(amounts[:, int(np.argmin(np.abs(times - float(t))))])

        return Event(at_times=self.at, apply=apply, name=self.name)


@dataclass(frozen=True, eq=False)
class Run:
    """Where one batch started and what was done to it while it ran.

    Given wherever a fit takes an initial state, one per batch: ``C0`` of
    :func:`aquakin.calibrate` and :func:`aquakin.profile_likelihood`, ``y0`` of
    :meth:`Plant.calibrate <aquakin.Plant>`. A plain initial state is a batch at the
    reactor's own conditions with nothing added.

    Parameters
    ----------
    start : array-like, optional
        The initial state. ``None`` is for a plant alone: its default one.
    conditions : VaryingConditions or SpatialConditions, optional
        The batch's conditions, in place of the reactor's own. Not for a plant, whose
        units carry theirs.
    events : sequence of Dose or Event
        The scheduled interventions, timed in the unit of ``t_obs``. A fit takes time
        events only.
    """

    start: Any = None
    conditions: VaryingConditions | SpatialConditions | None = None
    events: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))

    def _refuse(self, *args, **kwargs):
        """What converting a :class:`Run` to an array does, so that a function that takes
        a plain initial state refuses one instead of leaving its conditions and doses out."""
        raise TypeError(
            "this takes a plain initial state, not a Run, whose conditions and doses it would "
            "leave out. calibrate, profile_likelihood, Plant.calibrate, "
            "plant_profile_likelihood and predictive_band take a Run; a solve takes the "
            "parts: solve(run.start, ..., events=run.events), and conditions= for a reactor."
        )

    __array__ = __jax_array__ = __float__ = _refuse


def as_events(events, index: Mapping[str, int]) -> list[Event]:
    """``events`` with each :class:`Dose` as the :class:`~aquakin.Event` it makes."""
    return [ev.event(index) if isinstance(ev, Dose) else ev for ev in events]


def split_runs(starts) -> tuple[Any, list[Run] | None]:
    """An initial-state argument as the plain states and each batch's :class:`Run`.

    Parameters
    ----------
    starts : array-like, Run, or a list of them
        ``C0`` or ``y0`` as given to a fit.

    Returns
    -------
    starts : array-like or list
        The initial states alone, in the form given.
    runs : list of Run or None
        One per batch; ``None`` when no :class:`Run` was given.
    """
    if isinstance(starts, Run):
        return starts.start, [starts]
    if not isinstance(starts, (list, tuple)) or not any(isinstance(s, Run) for s in starts):
        return starts, None
    runs = [s if isinstance(s, Run) else Run(s) for s in starts]
    return [r.start for r in runs], runs


def run_key(run: Run) -> tuple:
    """``run`` by value, less its start, for the key of a compiled fit that bakes it in (an
    :class:`~aquakin.Event`'s ``apply`` by its own equality)."""
    conditions = run.conditions
    if isinstance(conditions, VaryingConditions):
        by_value: Any = conditions.content_key
    elif conditions is None:
        by_value = None
    else:
        by_value = tuple(sorted((k, np.asarray(v).tobytes()) for k, v in conditions.fields.items()))
    events = tuple(
        (ev.at, tuple((s, np.asarray(a, dtype=float).tobytes()) for s, a in ev.add.items()))
        if isinstance(ev, Dose)
        else (tuple(ev.at_times or ()), ev.apply)
        for ev in run.events
    )
    return by_value, events
