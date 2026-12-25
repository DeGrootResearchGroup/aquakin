"""The check that a plant does not run rate constants at the wrong temperature.

A builder may give a plant rate constants of its own that hold at one
temperature (BSM1's ASM1 set, at 15 °C) on a model that reads them as values at
another (plain ``asm1``, at 20 °C). While the tanks run at the temperature the
model reads them at, no correction acts and the constants apply as given. At any
other temperature the model corrects them from the wrong one.

:func:`misread_constants` looks at what a run uses: the parameters it was given
and the temperature its tanks run at, whether an influent brings it or the user
set it. So it says nothing of a run whose constants were replaced.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np

from aquakin.core.temperature import ZERO_CELSIUS, scale_of_value
from aquakin.core.tracing import is_traced
from aquakin.plant._constants import USER_CALL_SKIP
from aquakin.plant.units import unit_model
from aquakin.schema.parameter_sets import ParameterSetWarning, read_parameter_set

#: Two temperatures closer than this (degrees) are the same.
_SAME = 0.01


def benchmark_constants(model: str, values: Mapping[str, float]) -> dict[str, float]:
    """The temperature (K) each of the benchmark's ASM1 constants in ``values``
    holds at, by plant parameter name (``"<model>.<constant>"``).

    ``values`` are a plant's own defaults for ``model``, as the BSM1 builder sets
    them and a flowsheet file saved from it lists them. They are the benchmark's
    when they name its whole set; one that was given another value since is left
    out, its temperature being unknown.
    """
    benchmark = read_parameter_set("asm1", "bsm")
    if any(name not in values for name in benchmark.values):
        return {}
    return {
        f"{model}.{name}": published.temperature + ZERO_CELSIUS
        for name, published in benchmark.values.items()
        if published.temperature is not None and values[name] == published.value
    }


def _kelvin(T: float) -> float:
    return T + ZERO_CELSIUS if scale_of_value(T) == "celsius" else T


def _temperature_source(plant, model, index, values, read_at: set[float]) -> str | None:
    """What takes the tanks of ``model`` away from the temperatures ``read_at``
    (K) it reads the constants at: an influent that carries its own, which the
    tanks then follow, or else the temperature the tanks are set to."""
    carrying = [f"'{name}'" for name, series in plant.influents.items() if series.T is not None]
    if carrying:
        return f"influent {', '.join(carrying)} carries a temperature, and the tanks run at it"
    set_to = {
        name: _kelvin(float(values[index[f"{name}.T"]]))
        for name, unit in plant.units.items()
        if unit_model(unit) is model and f"{name}.T" in index
    }
    away = {n: T for n, T in set_to.items() if any(abs(T - ref) > _SAME for ref in read_at)}
    if not away:
        return None
    at = " and ".join(f"{T - ZERO_CELSIUS:g}" for T in sorted(set(away.values())))
    return f"{', '.join(away)} {'is' if len(away) == 1 else 'are'} set to run at {at} °C"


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
    if not plant._defaults_hold_at:
        return None
    index, values = plant._plant_param_index(), np.asarray(plant._coerce_params(params))
    for model in plant._ordered_models():
        own = np.asarray(model.default_parameters())
        misread = {}
        for i, _, ref_T, condition in model.temperature_corrections:
            name = f"{model.name}.{model.parameters[i]}"
            holds_at, read_at = plant._defaults_hold_at.get(name), _kelvin(ref_T)
            if condition != "T" or holds_at is None or abs(read_at - holds_at) <= _SAME:
                continue
            given = plant._parameter_defaults[name]
            if values[index[name]] == given and given != own[i]:
                misread[model.parameters[i]] = (holds_at, read_at)
        if not misread:
            continue
        read = {read_at for _, read_at in misread.values()}
        source = _temperature_source(plant, model, index, values, read)
        if source is None:
            continue
        hold, read_as = (
            " and ".join(f"{T - ZERO_CELSIUS:g}" for T in sorted(set(temperatures)))
            for temperatures in zip(*misread.values(), strict=True)
        )
        return (
            f"{source}. The benchmark's rate constants {', '.join(misread)} hold at {hold} °C, "
            f"but model '{model.name}' reads them as values at {read_as} °C, so the rates are "
            f"wrong. Load the model with the set that records their temperature, as in "
            f'aquakin.load_model("asm1", parameter_set="bsm"), and make the plant and the '
            f"influent from it."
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
