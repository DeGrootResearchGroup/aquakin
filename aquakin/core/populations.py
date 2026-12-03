"""The microbial populations a model declares (its ``populations:`` block).

A population names the species that is its biomass and the species it grows
on, so that checks and tools can ask what a population does without guessing
from species names: which species it may oxidize nitrogen to, which stores it
keeps. The block is metadata only; the rates never read it.
"""

from __future__ import annotations

from dataclasses import dataclass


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
    description : str
        A free-text description.
    """

    name: str
    biomass: str
    stores: tuple[str, ...] = ()
    substrates: tuple[str, ...] = ()
    may_produce: tuple[str, ...] = ()
    description: str = ""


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
            description=p.description,
        )
        for p in spec.populations
    )
