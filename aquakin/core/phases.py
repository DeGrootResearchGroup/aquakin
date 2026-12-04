"""Which phase each species is in: dissolved, particulate or gas.

A model declares a species' phase with ``phase:`` on its ``species:`` entry.
The units that treat particulates differently read it: a clarifier settles
the particulates, a biofilm holds them in place while the dissolved species
diffuse, and a channel reads a digester's gas states. A species that declares
no phase is classed by the naming convention of the ASM / ADM / WATS families
(particulates named ``X...``, ADM1's headspace ``S_gas_...``); that rule lives
only in :func:`phase_from_name`, so the compiled model is the one place every
reader takes a phase from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

#: The phases a species can declare. ``gas`` is a gas-phase state the model
#: carries itself (ADM1's headspace), not a dissolved gas.
PHASES = ("soluble", "particulate", "gas")


def phase_from_name(name: str) -> str:
    """The phase of an undeclared species, by the naming convention:
    ``particulate`` for a name starting with ``X``, ``gas`` for one starting
    with ``S_gas_``, else ``soluble``."""
    if name.startswith("X"):
        return "particulate"
    return "gas" if name.startswith("S_gas_") else "soluble"


def particulate_species(model: CompiledModel) -> tuple[str, ...]:
    """The model's particulate species, in model order.

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    tuple of str
    """
    return tuple(s for s in model.species if model.species_phases[s] == "particulate")
