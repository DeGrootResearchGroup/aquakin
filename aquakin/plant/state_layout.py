"""What each entry of a unit's state is: its declared state layout.

A unit's state is a flat array the solver integrates. Its meaning is declared
here rather than inferred from the array's size: each entry names its phase
(``soluble``, ``particulate``, ``gas``, or ``none`` for a controller integral,
a volume, a flow, a ratio), its unit, the compartment it is a concentration in,
and the model species whose conserved content it carries. A unit returns its
:class:`StateLayout` from ``state_layout()`` and the volume of each compartment
it names from ``compartment_volumes(state, params)``; the mass balance's
inventory, the per-species readers, the steady-state clamp and the saved index
read the declaration.

A block of model species is built with :func:`species_block`, which takes each
entry's phase and unit from the model's species metadata, so a unit never
restates them; an entry holding no model species is a :func:`scalar`, and a
lumped entry (a settler layer's total solids) is a :class:`StateEntry` whose
``carries`` weighs several species.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.core.phases import PHASES

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

#: The phases a state entry can be in: a species phase, or ``none`` for an
#: entry that holds no material (a controller integral, a volume, a flow).
STATE_PHASES = (*PHASES, "none")

#: Stands for the plant's time unit in an entry's unit (a flow is
#: ``"m3/{clock}"``), filled in by :meth:`StateLayout.units`.
CLOCK = "{clock}"


@dataclass(frozen=True)
class StateEntry:
    """One entry of a unit's state.

    Attributes
    ----------
    name : str
        The entry's name, unique within the unit (what ``state_names()`` gives).
    phase : str
        One of :data:`STATE_PHASES`.
    unit : str
        Its unit, as the model writes units (``"g/m3"``, ``"m3"``); ``""`` for a
        dimensionless entry. :data:`CLOCK` stands for the plant's time unit.
    compartment : str or None
        The compartment whose volume turns the entry into the amount it holds
        (``"liquid"``, ``"gas"``, ``"layer3"``); ``None`` for an entry that
        carries no model content.
    carries : tuple of (str, float)
        The model species whose conserved content one unit of the entry
        carries, each with its weight: ``((species, 1.0),)`` for a species'
        concentration, several for a lumped entry; empty for an entry that
        carries none.
    signed : bool
        Whether the entry may be negative (a controller integral), which the
        steady-state solve leaves unclamped.
    approximate : tuple of (str, str)
        ``(component, why)`` for each component whose content this entry only
        estimates (a lumped solids state valued at an assumed composition).
    """

    name: str
    phase: str
    unit: str
    compartment: str | None = None
    carries: tuple[tuple[str, float], ...] = ()
    signed: bool = False
    approximate: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if self.phase not in STATE_PHASES:
            raise ValueError(
                f"state entry '{self.name}': phase {self.phase!r} is not one of {STATE_PHASES}"
            )
        if self.carries and self.compartment is None:
            raise ValueError(
                f"state entry '{self.name}' carries {[s for s, _ in self.carries]} but names "
                "no compartment to hold them in"
            )
        if self.phase == "none" and self.carries:
            raise ValueError(
                f"state entry '{self.name}' has phase 'none' (no material) but carries "
                f"{[s for s, _ in self.carries]}"
            )


@dataclass(frozen=True)
class StateLayout:
    """A unit's state layout: one :class:`StateEntry` per state entry, in order.

    Attributes
    ----------
    entries : tuple of StateEntry
    """

    entries: tuple[StateEntry, ...] = ()

    def __post_init__(self):
        names = [e.name for e in self.entries]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"a state layout names {repeated} more than once")

    @classmethod
    def of(cls, *parts: Iterable[StateEntry]) -> StateLayout:
        """The layout of ``parts`` (blocks of entries) in order."""
        return cls(tuple(e for part in parts for e in part))

    @property
    def size(self) -> int:
        """The number of entries, the unit's ``state_size``."""
        return len(self.entries)

    @property
    def names(self) -> tuple[str, ...]:
        """Each entry's name, in order: the unit's ``state_names()``."""
        return tuple(e.name for e in self.entries)

    @property
    def phases(self) -> tuple[str, ...]:
        """Each entry's phase, in order."""
        return tuple(e.phase for e in self.entries)

    def units(self, clock: str | None) -> tuple[str, ...]:
        """Each entry's unit, with :data:`CLOCK` replaced by ``clock`` (left as
        ``"time"`` when the plant has none)."""
        return tuple(e.unit.replace(CLOCK, clock or "time") for e in self.entries)

    @property
    def signed(self) -> tuple[str, ...]:
        """The names of the entries that may be negative."""
        return tuple(e.name for e in self.entries if e.signed)

    @property
    def compartments(self) -> tuple[str, ...]:
        """The compartments the entries are held in, in order of first use."""
        return tuple(dict.fromkeys(e.compartment for e in self.entries if e.compartment))

    def caveats(self) -> dict[str, str]:
        """``{component: why}`` for each component some entry only estimates
        (one note per component, the first entry's)."""
        out: dict[str, str] = {}
        for e in self.entries:
            for component, why in e.approximate:
                out.setdefault(component, why)
        return out

    def carry_matrix(self, species: Sequence[str]) -> np.ndarray:
        """The species content each entry carries, shape ``(size, n_species)``
        over ``species`` (a model's species order)."""
        index = {s: i for i, s in enumerate(species)}
        out = np.zeros((self.size, len(species)))
        for row, e in enumerate(self.entries):
            for sp, weight in e.carries:
                out[row, index[sp]] += weight
        return out

    def species_head(self, model: CompiledModel) -> bool:
        """Whether the layout starts with ``model``'s species as concentrations:
        unprefixed, in the model's order, each in the model's own unit and
        carrying itself (so the state can be indexed by species). A head that
        holds something else per species (a delay's loads) is not one.

        Parameters
        ----------
        model : CompiledModel
            The unit's model.

        Returns
        -------
        bool
        """
        species = model.species
        head = self.entries[: len(species)]
        return len(head) == len(species) and all(
            e.name == sp and e.carries == ((sp, 1.0),) and e.unit == model.units_of(sp)
            for e, sp in zip(head, species, strict=True)
        )


def species_block(
    model: CompiledModel,
    *,
    prefix: str = "",
    compartment: str = "liquid",
    species: Sequence[str] | None = None,
    held_in: Mapping[str, str] | None = None,
) -> tuple[StateEntry, ...]:
    """Concentration entries for model species, with the model's phase and unit.

    Parameters
    ----------
    model : CompiledModel
        The model the species belong to.
    prefix : str
        Names the entries ``<prefix>.<species>``; ``""`` names them by species.
    compartment : str
        The compartment the concentrations are held in.
    species : sequence of str, optional
        The species, in order; all the model's when omitted.
    held_in : mapping of str to str, optional
        A different compartment for some species (a digester's headspace
        species, held in ``"gas"``).

    Returns
    -------
    tuple of StateEntry
    """
    names = tuple(model.species) if species is None else tuple(species)
    held_in = held_in or {}
    return tuple(
        StateEntry(
            name=f"{prefix}.{sp}" if prefix else sp,
            phase=model.species_phases[sp],
            unit=model.units_of(sp),
            compartment=held_in.get(sp, compartment),
            carries=((sp, 1.0),),
        )
        for sp in names
    )


def scalar(name: str, unit: str = "", *, phase: str = "none", signed: bool = False) -> StateEntry:
    """An entry that carries no model content: a volume, a flow, a controller
    integral, a ratio, or an amount of something the model does not track.

    Parameters
    ----------
    name : str
    unit : str
    phase : str
        ``"none"`` unless the entry is material the model does not track (a
        chlorine residual is ``"soluble"``).
    signed : bool
        Whether it may be negative.

    Returns
    -------
    StateEntry
    """
    return StateEntry(name=name, phase=phase, unit=unit, signed=signed)


def compartment_vector(layout: StateLayout, volumes: Mapping[str, jnp.ndarray]) -> jnp.ndarray:
    """Each entry's compartment volume, shape ``(size,)``; zero for an entry
    that carries no content.

    Parameters
    ----------
    layout : StateLayout
    volumes : mapping of str to scalar
        The unit's ``compartment_volumes(state, params)``.

    Returns
    -------
    jnp.ndarray

    Raises
    ------
    KeyError
        If the layout names a compartment ``volumes`` does not give.
    """
    missing = [c for c in layout.compartments if c not in volumes]
    if missing:
        raise KeyError(f"compartment_volumes gives no volume for {missing}")
    if not layout.size:
        return jnp.zeros((0,))
    zero = jnp.zeros(())
    return jnp.stack(
        [
            jnp.asarray(volumes[e.compartment], dtype=float) if e.compartment else zero
            for e in layout.entries
        ]
    )


def layout_inventory(
    layout: StateLayout,
    species: Sequence[str],
    state: jnp.ndarray,
    volumes: Mapping[str, jnp.ndarray],
    content: Mapping[str, jnp.ndarray],
) -> dict[str, jnp.ndarray]:
    """The conserved content a unit holds, from its declared layout.

    Each entry holds ``state * volume`` of its compartment, carrying its
    species' content by its weights: the inventory of a component is
    ``(state * V) @ carries @ content``. It traces, so it can be mapped over
    saved states.

    Parameters
    ----------
    layout : StateLayout
        The unit's layout.
    species : sequence of str
        The model's species, the order of ``content``'s vectors.
    state : jnp.ndarray
        The unit's state, shape ``(layout.size,)``.
    volumes : mapping of str to scalar
        The unit's ``compartment_volumes(state, params)``.
    content : mapping of str to array
        ``{component: (n_species,) content per unit of each species}``.

    Returns
    -------
    dict of str to jnp.ndarray
        ``{component: amount}``, a scalar each.
    """
    held = jnp.asarray(state) * compartment_vector(layout, volumes)
    per_species = held @ jnp.asarray(layout.carry_matrix(species))
    return {q: per_species @ jnp.asarray(vec) for q, vec in content.items()}
