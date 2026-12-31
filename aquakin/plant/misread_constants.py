"""The check that a plant does not run rate constants at the wrong temperature.

A builder may give a plant rate constants of its own that hold at one
temperature (the ASM1 set of BSM1 and BSM2, at 15 °C) on a model that reads them as values at
another (plain ``asm1``, at 20 °C). While the tanks run at the temperature the
model reads them at, no correction acts and the constants apply as given. At any
other temperature the model corrects them from the wrong one.

:func:`misread_constants` looks at what a run uses: the parameters it was given
and the temperature its tanks run at, whether an influent brings it or the user
set it. So it says nothing of a run whose constants were replaced.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np

from aquakin.core.temperature import ZERO_CELSIUS, scale_of_value
from aquakin.core.tracing import is_traced
from aquakin.plant.kinetic import KineticUnit
from aquakin.schema.parameter_sets import ParameterSetWarning, read_parameter_set
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel

#: Two temperatures closer than this (degrees) are the same.
_SAME = 0.01


class Misread(NamedTuple):
    """A rate constant that a plant's defaults give a model at the wrong temperature."""

    model: str
    constant: str
    value: float  # the plant's default for it
    holds_at: float  # K
    read_at: float  # K, where the model's temperature correction is one


def misread_benchmark_constants(
    model: CompiledModel, values: Mapping[str, float]
) -> tuple[Misread, ...]:
    """The benchmark's ASM1 constants in ``values`` that ``model`` reads at
    another temperature than they hold at.

    ``values`` are a plant's own defaults for ``model``, as a BSM builder sets
    them and a flowsheet file saved from it lists them. They are the benchmark's
    when they name its whole set; one that was given another value since is left
    out, its temperature being unknown, and so is one the model itself has the
    same value for. Worked out once, when the plant is built, so that a solve
    has only the run's values to look at.
    """
    benchmark = read_parameter_set("asm1", "bsm")
    if any(name not in values for name in benchmark.values):
        return ()
    own = np.asarray(model.default_parameters())
    found = []
    for i, _, ref_T, condition in model.temperature_corrections:
        name = model.parameters[i]
        published = benchmark.values.get(name)
        if condition != "T" or published is None or published.temperature is None:
            continue
        holds_at, read_at = published.temperature + ZERO_CELSIUS, _kelvin(ref_T)
        if values[name] != published.value or own[i] == published.value:
            continue
        if abs(read_at - holds_at) > _SAME:
            found.append(Misread(model.name, name, published.value, holds_at, read_at))
    return tuple(found)


def _kelvin(T: float) -> float:
    return T + ZERO_CELSIUS if scale_of_value(T) == "celsius" else T


def _temperature_source(plant, tanks: dict[str, float], read_at: set[float]) -> str | None:
    """What takes ``tanks`` (name to the temperature set, K) away from the
    temperatures ``read_at`` (K) their model reads the constants at: an influent
    that carries its own, which the tanks then follow, or else that setting."""
    carrying = [f"'{name}'" for name, series in plant.influents.items() if series.T is not None]
    if carrying:
        return f"influent {', '.join(carrying)} carries a temperature, and the tanks run at it"
    away = {n: T for n, T in tanks.items() if any(abs(T - ref) > _SAME for ref in read_at)}
    if not away:
        return None
    verb = "is" if len(away) == 1 else "are"
    return f"{', '.join(away)} {verb} set to run at {_degrees(away.values())} °C"


def _degrees(kelvin: Iterable[float]) -> str:
    return " and ".join(f"{T - ZERO_CELSIUS:g}" for T in sorted(set(kelvin)))


def _own_defaults(plant) -> str:
    """The ``params=`` that runs ``plant``'s models on their own defaults, as code."""
    models = plant._ordered_models()
    if len(models) == 1:
        return "params=model.default_parameters()"
    each = ", ".join(f"{model.name}.default_parameters()" for model in models)
    return f"params=jnp.concatenate([{each}]) (each model by its name here)"


def misread_constants(plant, params) -> str | None:
    """What is wrong with the temperature ``plant`` reads its builder's rate
    constants at in a run with ``params``, or ``None``.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    params : array_like
        The full plant parameter vector of the run (concrete and padded, as a
        solver holds it).

    Returns
    -------
    str or None
        The message. A constant counts while ``params`` has the builder's value
        for it: one the caller put in its place is taken to hold where the model
        reads it.
    """
    # Every solve asks, so this reads each tank's own slice of ``params``: a
    # lookup by name rebuilds the plant's parameter layout, milliseconds each time.
    for model in dict.fromkeys(m.model for m in plant._misread_defaults):
        tanks = {
            name: (unit, np.asarray(plant._params_for_unit(name, params)))
            for name, unit in plant.units.items()
            if isinstance(unit, KineticUnit) and unit.model.name == model
        }
        if not tanks:
            continue
        unit, values = next(iter(tanks.values()))  # one model, so one set of constants
        misread = [
            m
            for m in plant._misread_defaults
            if m.model == model and values[unit.model.param_index[m.constant]] == m.value
        ]
        if not misread:
            continue
        read_at = {m.read_at for m in misread}
        at = {name: unit.static_temperature_K(own) for name, (unit, own) in tanks.items()}
        set_to = {name: float(T) for name, T in at.items() if T is not None}
        source = _temperature_source(plant, set_to, read_at)
        if source is not None:
            return (
                f"{source}. The benchmark's rate constants "
                f"{', '.join(m.constant for m in misread)} hold at "
                f"{_degrees(m.holds_at for m in misread)} °C, but model '{model}' reads them as "
                f"values at {_degrees(read_at)} °C, so the rates are wrong. Load the model with "
                f"the set that records their temperature, as in "
                f'aquakin.load_model("asm1", parameter_set="bsm"), and make the plant and the '
                f"influent from it. To run the constants of the model you loaded in place of the "
                f"benchmark's, pass {_own_defaults(plant)} to the solve."
            )
    return None


def warn_misread_constants(plant, params) -> None:
    """Warn what :func:`misread_constants` finds in a run with ``params``, from
    the user's own line. Nothing for traced parameters."""
    if not plant._misread_defaults or is_traced(params):
        return
    # A solve called inside jax.jit with parameters it closes over: slicing them
    # there gives tracers, though every value is known.
    with jax.ensure_compile_time_eval():
        message = misread_constants(plant, params)
    if message:
        warnings.warn(message, ParameterSetWarning, skip_file_prefixes=USER_CALL_SKIP)
