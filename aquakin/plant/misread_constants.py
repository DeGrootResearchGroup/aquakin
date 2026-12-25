"""The check that a plant does not run rate constants at the wrong temperature.

A builder may give a plant rate constants of its own that hold at one
temperature (BSM1's ASM1 set, at 15 °C) on a model that reads them as values at
another (plain ``asm1``, at 20 °C). While the tanks run at the temperature the
model reads them at, no correction acts and the constants apply as given. At any
other temperature the model corrects them from the wrong one.

:func:`misread_constants` looks at what a run uses: the parameters it was given
and the temperature its tanks run at. So it says nothing of a run whose
constants were replaced, and one more way of setting a temperature is one more
line in :func:`_temperature_source`, not another hook.
"""

from __future__ import annotations

import warnings

import numpy as np

from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.core.tracing import is_traced
from aquakin.plant._constants import USER_CALL_SKIP
from aquakin.schema.parameter_sets import ParameterSetWarning


def _temperature_source(plant) -> str | None:
    """What takes the tanks away from the temperature the builder set them to:
    an influent that carries its own."""
    carrying = [f"'{name}'" for name, series in plant.influents.items() if series.T is not None]
    if not carrying:
        return None
    return f"influent {', '.join(carrying)} carries a temperature, and the tanks run at it"


def misread_constants(plant, params) -> str | None:
    """What is wrong with the temperature ``plant`` reads its builder's rate
    constants at in a run with ``params``, or ``None``.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    params : array_like
        The full plant parameter vector of the run (concrete).

    Returns
    -------
    str or None
        The message. A constant counts when the model corrects it for
        temperature from another one than it holds at, and ``params`` has the
        builder's value for it, which is not the model's own: a value the
        caller put in its place is taken to hold where the model reads it.
    """
    holds_at = plant._defaults_hold_at
    if holds_at is None:
        return None
    source = _temperature_source(plant)
    if source is None:
        return None
    index, values = plant._plant_param_index(), np.asarray(plant._coerce_params(params))
    for model in plant._ordered_models():
        own = np.asarray(model.default_parameters())
        misread = {}
        for i, _, ref_T, condition in model.temperature_corrections:
            name = f"{model.name}.{model.parameters[i]}"
            given = plant._parameter_defaults.get(name)
            if condition != "T" or given is None or abs(ref_T - holds_at) < 0.01:
                continue
            if values[index[name]] == given and given != own[i]:
                misread[model.parameters[i]] = ref_T
        if misread:
            read_at = " and ".join(f"{T - ZERO_CELSIUS:g}" for T in sorted(set(misread.values())))
            return (
                f"{source}. The benchmark's rate constants {', '.join(misread)} hold at "
                f"{holds_at - ZERO_CELSIUS:g} °C, but model '{model.name}' reads them as values "
                f"at {read_at} °C, so the rates are wrong. Load the model with the set that "
                f'records their temperature, as in aquakin.load_model("asm1", '
                f'parameter_set="bsm"), and make the plant and the influent from it.'
            )
    return None


def warn_misread_constants(plant, params) -> None:
    """Warn what :func:`misread_constants` finds in a run with ``params``, from
    the user's own line. Nothing under tracing."""
    if is_traced(params):
        return
    message = misread_constants(plant, params)
    if message:
        warnings.warn(message, ParameterSetWarning, skip_file_prefixes=USER_CALL_SKIP)
