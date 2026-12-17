"""Load-time checks that every temperature a model file reads is on one scale.

A temperature reaches a model as a condition field (``T``), read by a
parameter's ``temperature:`` correction (``theta ** (T - ref_T)``) and by the
``speciation:``, ``precipitation:`` and ``gases:`` blocks (each with its own
``temperature_units``). Kelvin and Celsius differ by
``core.temperature.ZERO_CELSIUS``, so a reference temperature or a block on the
other scale from the condition changes a rate by about ``theta ** 273`` or
evaluates a van't Hoff constant at about 566 K, with finite numbers and nothing
else to say so.

The scale of a condition is its declared ``units:`` when that names a
temperature (:func:`aquakin.utils.unit_convert.temperature_scale`), else what
its ``default`` reads as: no water is 200 °C, so a value above
:data:`KELVIN_LIKE` is kelvin. A disagreement between two *declared* scales is
an error; one that rests on a value read as a scale is a
:class:`TemperatureUnitsWarning`, because a value is only evidence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from aquakin.utils.unit_convert import temperature_scale

if TYPE_CHECKING:  # pragma: no cover - imports for annotations only
    from aquakin.schema.model_spec import ConditionSpec, ModelSpec, ParameterSpec

#: How a message names each scale.
_SCALE_NAMES = {"kelvin": "kelvin", "celsius": "Celsius"}

#: A temperature above this reads as kelvin: no water is 200 °C.
KELVIN_LIKE = 200.0


class TemperatureUnitsWarning(UserWarning):
    """A temperature in a model file reads as being on another scale from its
    condition, judged from a value because the condition declares no unit."""


def scale_of_value(value: float) -> str:
    """The temperature scale a value reads as: ``"kelvin"`` above
    :data:`KELVIN_LIKE`, else ``"celsius"``.

    Parameters
    ----------
    value : float
        A temperature.

    Returns
    -------
    str
        ``"kelvin"`` or ``"celsius"``.
    """
    return "kelvin" if value > KELVIN_LIKE else "celsius"


def condition_scale(condition: ConditionSpec) -> tuple[str | None, bool]:
    """The temperature scale of a condition and whether its units declare it.

    Parameters
    ----------
    condition : ConditionSpec
        The condition read as a temperature.

    Returns
    -------
    scale : str or None
        ``"kelvin"`` or ``"celsius"``; ``None`` when the condition declares
        units that are not a temperature.
    declared : bool
        True when ``scale`` comes from the declared ``units:``, False when it
        is read from the condition's ``default``.
    """
    if not condition.units.strip():
        return scale_of_value(float(condition.default)), False
    return temperature_scale(condition.units), True


def _corrections(spec: ModelSpec):
    """Yield ``(where, parameter)`` for every parameter with a ``temperature:``
    correction, model-level then reaction-local."""
    params: list[tuple[str, ParameterSpec]] = list(spec.parameters.items())
    for rxn in spec.reactions:
        params.extend((f"{rxn.name}.{name}", p) for name, p in rxn.parameters.items())
    for where, p in params:
        if p.temperature is not None:
            yield where, p


def _blocks(spec: ModelSpec):
    """Yield ``(key, block)`` for each block that reads a temperature condition."""
    for key in ("speciation", "precipitation", "gases"):
        block = getattr(spec, key)
        if block is not None:
            yield key, block


def _declared_default_errors(conditions: dict) -> list[str]:
    """A condition whose declared temperature unit its own default contradicts."""
    errors = []
    for c in conditions.values():
        scale = temperature_scale(c.units) if c.units.strip() else None
        if scale is not None and scale_of_value(float(c.default)) != scale:
            errors.append(
                f"condition '{c.name}' declares units {c.units!r} ({_SCALE_NAMES[scale]}), but its "
                f"default {c.default} reads as {_SCALE_NAMES[scale_of_value(float(c.default))]}"
            )
    return errors


def _not_a_temperature(condition: ConditionSpec, reader: str) -> str:
    return (
        f"{reader} reads condition '{condition.name}' as a temperature, but it "
        f"declares units {condition.units!r}, which is not one; write 'K' or 'degC'"
    )


def temperature_unit_findings(spec: ModelSpec) -> tuple[list[str], list[str]]:
    """Check that the temperatures a model file reads agree in scale.

    Checked: a condition whose declared temperature unit its default
    contradicts; each ``temperature:`` correction's ``ref_T`` against its
    condition; and each block's explicit ``temperature_units`` against its
    condition's declared unit. A block that omits ``temperature_units`` is the
    advisory of ``model_spec._kelvin_conditions_read_as_celsius``, not this.

    Parameters
    ----------
    spec : ModelSpec
        The model, after its own validation.

    Returns
    -------
    errors : list of str
        Disagreements between declared scales, or a temperature read from a
        condition whose declared unit is not a temperature.
    warnings : list of str
        A ``ref_T`` on another scale from a condition whose scale is read from
        its default.
    """
    conditions = {c.name: c for c in spec.conditions}
    errors = _declared_default_errors(conditions)
    warnings: list[str] = []
    for where, p in _corrections(spec):
        tc = p.temperature
        assert tc is not None, "_corrections yields corrected parameters only"
        condition = conditions.get(tc.condition)
        if condition is None:
            continue
        scale, declared = condition_scale(condition)
        reader = f"the temperature correction of '{where}'"
        if scale is None:
            errors.append(_not_a_temperature(condition, reader))
            continue
        ref_scale = scale_of_value(float(tc.ref_T))
        if ref_scale == scale:
            continue
        basis = (
            f"declares units {condition.units!r}"
            if declared
            else f"has default {condition.default}"
        )
        advice = f"Write ref_T in {_SCALE_NAMES[scale]}" + (
            "." if declared else ", or declare the condition's units."
        )
        message = (
            f"{reader} has ref_T {tc.ref_T}, which reads as {_SCALE_NAMES[ref_scale]}, but condition "
            f"'{condition.name}' {basis} ({_SCALE_NAMES[scale]}), so theta ** (T - ref_T) would "
            f"mix scales (a factor of about theta ** 273). {advice}"
        )
        (errors if declared else warnings).append(message)
    for key, block in _blocks(spec):
        condition = conditions.get(block.temperature_field)
        if condition is None or not condition.units.strip():
            continue
        scale, _ = condition_scale(condition)
        if scale is None:
            errors.append(_not_a_temperature(condition, f"{key}:"))
        elif "temperature_units" in block.model_fields_set and block.temperature_units != scale:
            errors.append(
                f"{key}: temperature_units is {block.temperature_units!r}, but condition "
                f"'{condition.name}' declares units {condition.units!r} ({_SCALE_NAMES[scale]})"
            )
    return errors, warnings


def omitted_block_scale_advisories(spec: ModelSpec) -> list[str]:
    """Advisory: a block that leaves ``temperature_units`` at its default while
    its temperature condition is on the other scale.

    ``speciation:`` and ``precipitation:`` default to Celsius and ``gases:`` to
    kelvin, so a kelvin condition read by the first two evaluates their van't
    Hoff constants at about 566 K. Only an omitted ``temperature_units`` is
    flagged, and only warned about (owner's decision, #1344: the default is
    kept); one written out is the author's statement, checked against a
    declared condition unit by :func:`temperature_unit_findings`.

    Parameters
    ----------
    spec : ModelSpec
        The model, after its own validation.

    Returns
    -------
    list of str
        One message per block, each naming the ``temperature_units`` to write.
    """
    conditions = {c.name: c for c in spec.conditions}
    messages = []
    for key, block in _blocks(spec):
        condition = conditions.get(block.temperature_field)
        if condition is None or "temperature_units" in block.model_fields_set:
            continue
        scale, declared = condition_scale(condition)
        implicit = type(block).model_fields["temperature_units"].default
        if scale is None or scale == implicit:
            continue
        basis = (
            f"it declares units {condition.units!r}"
            if declared
            else f"its default {condition.default} reads as {_SCALE_NAMES[scale]}"
        )
        messages.append(
            f"{key}: temperature_units is not given, so the condition "
            f"'{block.temperature_field}' is read in {_SCALE_NAMES[implicit]}, "
            f"but {basis}. Write 'temperature_units: {scale}' (or "
            f"'temperature_units: {implicit}' if it is {implicit})."
        )
    return messages
