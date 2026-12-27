"""The species names two models share that do not mean the same in both.

A flowsheet moved to another model keeps its species by name: a feed's ``SNO`` is
nitrate in ``asm1`` and nitric oxide in ``asmn_n2o``, and its ``SALK`` of 7 is
mol/m³ in ``asm1`` and kmol/m³ in ``asm3``. Nothing fails, so whoever moves it
has to be told.
"""

from __future__ import annotations

from aquakin.core.model import CompiledModel
from aquakin.utils.composition import nitrogen_forms
from aquakin.utils.units import units_match


def kept_species_changes(old: CompiledModel, new: CompiledModel) -> list[dict]:
    """The species of ``old`` that ``new`` has under the same name for something else.

    Two species differ when their units do not measure the same (``mol/m3``
    against ``kmol/m3``), or the models declare another phase or another
    ``nitrogen_form`` (nitrate and nitrite, a dissolved gas, Kjeldahl nitrogen)
    for them. A difference that only the descriptions tell is not found.

    Parameters
    ----------
    old, new : CompiledModel
        The model a flowsheet was on, and the one it moves to.

    Returns
    -------
    list of dict
        ``name``, ``old`` and ``new``, in the order of ``old``'s species; the last
        two are ``{"description", "unit"}``.
    """
    forms = _forms(old), _forms(new)
    return [
        {"name": s, "old": _described(old, s), "new": _described(new, s)}
        for s in old.species
        if s in new.species_index
        and (
            units_match(old.species_units.get(s, ""), new.species_units.get(s, "")) is False
            or old.species_phases[s] != new.species_phases[s]
            or forms[0].get(s, "kjeldahl") != forms[1].get(s, "kjeldahl")
        )
    ]


def _forms(model: CompiledModel) -> dict[str, str]:
    """The nitrogen form of each species that declares one."""
    try:
        return nitrogen_forms(model)
    except KeyError:  # a model with no composition table
        return {}


def _described(model: CompiledModel, species: str) -> dict:
    return {
        "description": model.species_descriptions.get(species, ""),
        "unit": model.species_units.get(species, ""),
    }
