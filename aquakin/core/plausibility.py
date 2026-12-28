"""Whether a typed concentration can be right in the unit its model declares.

Models declare molar species in different units (``mol/m3`` for ASM1's
alkalinity, ``kmol/m3`` for ASM2d's and ASM3's), and a value typed in the other
one is wrong by a thousand without anything failing: an alkalinity of 7 in
``kmol/m3`` is 7 mol/L, and the model can never run short of it. No dissolved
species of a water or a sludge is near 1 mol/L (wastewater alkalinity is about
0.001 to 0.01, a digester's ammonia and carbonate about 0.05 to 0.3), so a value
above it warns. The rule reads the declared unit and phase, never a name. A model
written on another scale (a teaching model with ``A`` starting at 1 mol/L) is
judged on its own: its limit is ten times its largest dissolved reference value,
where that is higher.

A reagent is exempt: a stock solution is often above 1 mol/L.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from functools import cache

import jax
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.utils.unit_convert import conversion_factor
from aquakin.utils.user_frames import USER_CALL_SKIP

#: The amount concentration (mol/L) above which a dissolved species is taken to
#: be typed in the wrong unit.
IMPLAUSIBLE_MOL_PER_L = 1.0

#: How many times the model's largest dissolved reference concentration a value
#: may be, where that allows more than :data:`IMPLAUSIBLE_MOL_PER_L`.
REFERENCE_FACTOR = 10.0


class ImplausibleConcentrationWarning(UserWarning):
    """A dissolved species is given above 1 mol/L in the unit its model
    declares, as when mol/m3 is typed where the model has kmol/m3."""


@cache
def _mol_per_L(unit: str) -> float | None:
    """The factor from ``unit`` to mol/L; ``None`` when it is not an amount per
    volume or cannot be read."""
    try:
        return conversion_factor(unit, "mol/L")
    except ValueError:
        return None


def _dissolved_factors(model) -> dict[str, float]:
    """The factor to mol/L of each species of ``model`` that is neither
    particulate nor gas and is declared as an amount per volume."""
    factors = {}
    for name in model.species:
        if model.species_phases.get(name) not in ("particulate", "gas"):
            factor = _mol_per_L(model.species_units.get(name, ""))
            if factor is not None:
                factors[name] = factor
    return factors


def plausible_limit(model) -> float:
    """The concentration (mol/L) above which a dissolved species of ``model`` is
    implausible: :data:`IMPLAUSIBLE_MOL_PER_L`, or :data:`REFERENCE_FACTOR` times
    the largest dissolved reference concentration of a model on a larger scale."""
    reference = np.asarray(model.default_concentrations())
    largest = max(
        (reference[model.species_index[s]] * f for s, f in _dissolved_factors(model).items()),
        default=0.0,
    )
    return max(IMPLAUSIBLE_MOL_PER_L, REFERENCE_FACTOR * float(largest))


def implausible_concentrations(model, values: Mapping[str, float]) -> list[str]:
    """What is implausible among ``values``, one phrase per species.

    Parameters
    ----------
    model : CompiledModel
        The model whose declared units and phases the values are in.
    values : Mapping[str, float]
        Concentrations by species name. A traced value is skipped, and an array
        is read at its largest entry.

    Returns
    -------
    list of str
        Each names the species, the value with its declared unit and the same
        value in mol/m3. Particulate and gas species are not judged.
    """
    factors = _dissolved_factors(model)
    found = []
    for name, value in values.items():
        if name not in factors or is_traced(value):
            continue
        unit, factor = model.species_units[name], factors[name]
        largest = float(np.max(np.asarray(value, dtype=float)))
        # The model's own limit is worked out only for a value that may need it.
        if largest * factor > IMPLAUSIBLE_MOL_PER_L and largest * factor > plausible_limit(model):
            found.append(f"{name} = {largest:g} {unit}, which is {largest * factor * 1e3:g} mol/m³")
    return found


def implausible_message(model, values: Mapping[str, float], what: str) -> str | None:
    """The text of :class:`ImplausibleConcentrationWarning` for ``values`` given
    in ``what`` (``"the concentrations"``, ``"influent 'feed'"``), or ``None``."""
    with jax.ensure_compile_time_eval():  # the model's limit is concrete in a caller's trace too
        found = implausible_concentrations(model, values)
        limit = plausible_limit(model) if found else None
    if not found:
        return None
    return (
        f"Model '{model.name}' is given more than {limit:g} mol/L of a dissolved "
        f"species in {what}: {'; '.join(found)}. Check the "
        "unit: a value in mol/m³ is 1000 times too large where the model has kmol/m³. If it is "
        "meant, silence this with warnings.filterwarnings('ignore', "
        "category=aquakin.ImplausibleConcentrationWarning)."
    )


def warn_implausible(model, values: Mapping[str, float], what: str) -> None:
    """Warn with :class:`ImplausibleConcentrationWarning` what
    :func:`implausible_message` finds, at the first line outside this package."""
    message = implausible_message(model, values, what)
    if message:
        warnings.warn(
            message,
            ImplausibleConcentrationWarning,
            stacklevel=2,
            skip_file_prefixes=USER_CALL_SKIP,
        )
