"""What to pass when a unit's species setting names one its model does not have.

The solids units and ``Aeration`` default to ASM1's species, so on another
model the user has to name that model's own. The refusals end with the settings
that fit the model at hand, written so that they can be copied. The hints are
worked out only once a setting has been refused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from aquakin.core.phases import particulate_species
from aquakin.plant._constants import (
    cod_carrying_species,
    dissolved_oxygen,
    lumped_tss_settler_factors,
    lumped_tss_state,
    tss_weights,
)

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel


def oxygen_hint(model: CompiledModel) -> str:
    """How to name the model's dissolved oxygen in an ``Aeration``.

    A model without a composition table does not say which species it is
    (:func:`~aquakin.plant._constants.dissolved_oxygen`), so for one the hint
    names only the setting.

    Parameters
    ----------
    model : CompiledModel
        The model of the aerated tank.

    Returns
    -------
    str
        A sentence for the end of an error message.
    """
    oxygen = dissolved_oxygen(model)
    if oxygen is not None:
        return f"Model '{model.name}' calls dissolved oxygen '{oxygen}': pass Aeration(..., species='{oxygen}')."
    return f"Name the dissolved oxygen of model '{model.name}' with Aeration(..., species=...)."


def settling_hint(model: CompiledModel, setting: str) -> str:
    """The model's particulates, as the value of the unit's list of solids.

    Parameters
    ----------
    model : CompiledModel
        The unit's model.
    setting : str
        The setting's name (``"particulate_species"``, ``"settling_species"``).

    Returns
    -------
    str
        A sentence for the end of an error message; empty for a model with no
        particulates.
    """
    solids = list(particulate_species(model))
    return f"For model '{model.name}', pass {setting}={solids}." if solids else ""


def thickener_hint(model: CompiledModel) -> str:
    """The two species lists an ideal thickener takes on ``model``.

    A model's own suspended solids state is the TSS by itself (a factor of 1);
    without one, the TSS is that of the particulates carrying COD.

    Parameters
    ----------
    model : CompiledModel
        The thickener's model.

    Returns
    -------
    str
        A sentence for the end of an error message. When no particulate carries
        COD, it says that the TSS species and factor are the user's to give;
        empty for a model with no particulates.
    """
    hint = settling_hint(model, "settling_species")
    if not hint:
        return hint
    state = lumped_tss_state(model)
    if state is not None:
        return f"{hint[:-1]}, tss_species=['{state}'], tss_factor=1.0."
    tss = list(cod_carrying_species(model, particulate_species(model)))
    if tss:
        return f"{hint[:-1]}, tss_species={tss}."
    return (
        "None of the model's particulates carries COD, so also give tss_species, those that "
        f"count as suspended solids, and tss_factor, their g TSS per unit. {hint}"
    )


def settler_hint(model: CompiledModel) -> str:
    """The solids and TSS factors a ``TakacsClarifier`` takes on ``model``.

    The factors are the ones the plant builders give their settlers: each
    particulate's own share of the suspended solids, and 0 for a state that is
    their sum, which would otherwise be counted twice.

    Parameters
    ----------
    model : CompiledModel
        The clarifier's model.

    Returns
    -------
    str
        A sentence for the end of an error message. Without the factors when
        the model does not determine them; empty for a model with no
        particulates.
    """
    hint = settling_hint(model, "particulate_species")
    if not hint:
        return hint
    has_state = lumped_tss_state(model) is not None
    try:
        weights = lumped_tss_settler_factors(model) if has_state else tss_weights(model)
    except ValueError:  # the TSS of the model's solids is not determined
        return hint
    factors = {s: float(f"{weights.get(s, 0.0):.6g}") for s in particulate_species(model)}
    per_unit = ", tss_factors_per_model_unit=True" if has_state else ""
    return f"{hint[:-1]}, tss_factors={factors}{per_unit}."
