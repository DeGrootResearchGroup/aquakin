"""The microbial populations a model declares (its ``populations:`` block).

A population names the species that is its biomass and the species it grows
on, so that checks and tools can ask what a population does without guessing
from species names: which species it may oxidize nitrogen to, which stores it
keeps. The block is metadata only; the rates never read it.

A population may also declare the largest ratio of a store to its biomass that
the model's rates are written for (``store_limits``): a max-ratio limiter such
as ``(fmax - f) / (Kf + fmax - f)`` runs its process backwards just past that
maximum and has a pole further on. :func:`store_limit_excesses` finds the
stores past their maximum in a state, so a steady solver can warn that the
operating point it returns is outside that range.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from aquakin.core.tracing import is_traced

#: A ratio counts as past its maximum only above ``limit * (1 + STORE_LIMIT_RTOL)``:
#: a storage process stops at the maximum, so a steady state sits on it, within
#: the solve's own tolerance, wherever the store fills.
STORE_LIMIT_RTOL = 1e-3

#: A population whose biomass is below this fraction of the largest declared
#: biomass in the same state is not checked: it has almost washed out, and the
#: ratio of two vanishing amounts says nothing about the model's range.
WASHED_OUT_FRACTION = 1e-3


class StoreLimitWarning(UserWarning):
    """A returned state has a population's store past its declared maximum
    ratio to the biomass (``store_limits``), where the model's storage rates
    are not written to apply."""


@dataclass(frozen=True)
class Population:
    """One declared microbial population.

    Attributes
    ----------
    name : str
        The population's name (``"PAO"``, ``"AOB"``).
    biomass : str
        The species that is the population's active biomass.
    stores : tuple of str
        The internal storage species it keeps (PHA, polyphosphate, glycogen);
        they belong to the population, not to the bulk liquid.
    substrates : tuple of str
        The species it grows on: wherever its biomass grows, at least one of
        them is consumed.
    may_produce : tuple of str
        The oxidized nitrogen species it may produce (a nitrifier's nitrite
        or nitrate); empty for a population that oxidizes no nitrogen.
    store_limits : tuple of (str, str or float)
        ``(store, limit)`` pairs: the largest ratio of the store to the
        biomass the rates are written for, as a model-level parameter's name
        or a number.
    description : str
        A free-text description.
    """

    name: str
    biomass: str
    stores: tuple[str, ...] = ()
    substrates: tuple[str, ...] = ()
    may_produce: tuple[str, ...] = ()
    store_limits: tuple[tuple[str, str | float], ...] = ()
    description: str = ""


@dataclass(frozen=True)
class StoreExcess:
    """A store past its declared maximum ratio to its population's biomass.

    Attributes
    ----------
    population : str
        The population's name.
    store, biomass : str
        The store and biomass species.
    ratio : float
        The store's ratio to the biomass in the state.
    limit : float
        Its maximum, at the parameters the state was found at.
    limit_name : str
        The parameter the maximum is, or ``""`` for a number.
    """

    population: str
    store: str
    biomass: str
    ratio: float
    limit: float
    limit_name: str

    def describe(self) -> str:
        """The excess as a message states it."""
        named = f"{self.limit_name} = {self.limit:.4g}" if self.limit_name else f"{self.limit:.4g}"
        return (
            f"population {self.population}'s {self.store}/{self.biomass} is {self.ratio:.4g}, "
            f"above its maximum {named}"
        )


def store_limit_excesses(model, C, params) -> list[StoreExcess]:
    """The stores past their declared maximum in one state.

    Parameters
    ----------
    model : CompiledModel
        The model, whose ``populations`` declare the limits.
    C : array_like
        Its concentrations, shape ``(n_species,)``; concrete.
    params : array_like
        The parameter vector the state was found at (a limit named by a
        parameter is read there); concrete.

    Returns
    -------
    list of StoreExcess
        One per store whose ratio to the biomass exceeds its limit by more
        than :data:`STORE_LIMIT_RTOL`, skipping a population below
        :data:`WASHED_OUT_FRACTION` of the largest declared biomass. Empty for
        a model that declares no limit.
    """
    limited = [p for p in model.populations if p.store_limits]
    if not limited:
        return []
    C = np.asarray(C, dtype=float)
    params = np.asarray(params, dtype=float)
    index = model.species_index
    largest = max(C[index[p.biomass]] for p in model.populations)
    excesses = []
    for pop in limited:
        biomass = C[index[pop.biomass]]
        if not biomass > WASHED_OUT_FRACTION * largest:
            continue
        for store, limit in pop.store_limits:
            name = limit if isinstance(limit, str) else ""
            value = float(params[model.param_index[limit]]) if name else float(limit)
            ratio = float(C[index[store]] / biomass)
            if ratio > value * (1.0 + STORE_LIMIT_RTOL):
                excesses.append(StoreExcess(pop.name, store, pop.biomass, ratio, value, name))
    return excesses


def warn_past_store_limits(what: str, places, stacklevel: int = 2) -> None:
    """Warn with :class:`StoreLimitWarning` when a returned state has a store
    past its declared maximum (:func:`store_limit_excesses`).

    Parameters
    ----------
    what : str
        The result, as the message names it (``"plant steady state"``).
    places : iterable of (str, CompiledModel, array_like, array_like)
        ``(where, model, C, params)`` for each place in the result: where it
        is as the message names it (``"unit 'tank'"``, ``"cell 3"``, or ``""``
        for a single state), its model, concentrations and parameters.
        Nothing is checked when any of them is traced (a solve inside
        ``jit`` or ``grad``), where the state has no value to read.
    stacklevel : int
        As :func:`warnings.warn`, counted from the caller.
    """
    places = list(places)
    if any(is_traced(C) or is_traced(params) for _, _, C, params in places):
        return
    furthest: dict[tuple, tuple[str, StoreExcess]] = {}
    counts: dict[tuple, int] = {}
    for where, model, C, params in places:
        for e in store_limit_excesses(model, C, params):
            key = (model.name, e.population, e.store)
            counts[key] = counts.get(key, 0) + 1
            if key not in furthest or e.ratio > furthest[key][1].ratio:
                furthest[key] = (where, e)
    if not furthest:
        return
    parts = []
    for key, (where, e) in furthest.items():
        more = counts[key] - 1
        parts.append(
            (f"in {where}, " if where else "")
            + e.describe()
            + (f" (and past it in {more} more place{'s' if more > 1 else ''})" if more else "")
        )
    warnings.warn(
        f"The {what} has a store past the largest ratio to its biomass the model's rates are "
        f"written for: {'; '.join(parts)}. Past that maximum a max-ratio storage limiter runs "
        "its process backwards, and further on has a pole; check that the state is one the "
        "model is meant to reach.",
        StoreLimitWarning,
        stacklevel=stacklevel + 1,
    )


def compile_populations(spec) -> tuple[Population, ...]:
    """The :class:`Population` entries of a validated model spec's
    ``populations:`` block, in declaration order (empty without one)."""
    return tuple(
        Population(
            name=p.name,
            biomass=p.biomass,
            stores=tuple(p.stores),
            substrates=tuple(p.substrates),
            may_produce=tuple(p.may_produce),
            store_limits=tuple(p.store_limits.items()),
            description=p.description,
        )
        for p in spec.populations
    )
