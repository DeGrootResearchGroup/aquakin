"""Load-time checks that every temperature a model file reads is on one scale.

A temperature reaches a model as a condition field (``T``), read by a
parameter's ``temperature:`` correction (``theta ** (T - ref_T)``) and by the
``speciation:``, ``precipitation:`` and ``gases:`` blocks (each with its own
``temperature_units``). Kelvin and Celsius differ by
``core.temperature.ZERO_CELSIUS``, so a reference temperature or a block on the
other scale from the condition changes a rate by about ``theta ** 273`` or
evaluates a van't Hoff constant at about 566 K, with finite numbers and nothing
else to say so.

The scale of a condition is its declared ``units:``
(:func:`aquakin.utils.unit_convert.temperature_scale`). A temperature condition
must declare one: the condition named ``T``, and any other a ``temperature:``
correction or a block reads. Its scale is then never guessed from a value, and
every disagreement between scales is an error. The one exception is a file that
an earlier aquakin wrote (:func:`kelvin_where_undeclared`).
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from aquakin.core.temperature import KELVIN_LIKE as KELVIN_LIKE
from aquakin.core.temperature import SCALE_NAMES
from aquakin.core.temperature import scale_of_value as scale_of_value
from aquakin.utils.unit_convert import temperature_scale

if TYPE_CHECKING:  # pragma: no cover - imports for annotations only
    from aquakin.schema.model_spec import ConditionSpec, ModelSpec, ParameterSpec


def condition_scale(condition: ConditionSpec) -> str | None:
    """The temperature scale a condition declares.

    Parameters
    ----------
    condition : ConditionSpec
        The condition read as a temperature.

    Returns
    -------
    str or None
        ``"kelvin"`` or ``"celsius"``; ``None`` when its units are not a
        temperature (or blank, which :func:`temperature_unit_findings` refuses).
    """
    return temperature_scale(condition.units)


def temperature_conditions(spec: ModelSpec) -> list[ConditionSpec]:
    """The model's temperature conditions: the one named ``T`` (``arrhenius()``
    reads it) and each one a ``temperature:`` correction or a ``speciation:``,
    ``precipitation:`` or ``gases:`` block reads.

    Parameters
    ----------
    spec : ModelSpec
        The model.

    Returns
    -------
    list of ConditionSpec
        In declaration order.
    """
    names = {"T"}
    names.update(p.temperature.condition for _, p in _corrections(spec) if p.temperature)
    names.update(block.temperature_field for _, block in _blocks(spec))
    return [c for c in spec.conditions if c.name in names]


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
                f"condition '{c.name}' declares units {c.units!r} ({SCALE_NAMES[scale]}), but its "
                f"default {c.default} reads as {SCALE_NAMES[scale_of_value(float(c.default))]}"
            )
    return errors


def _not_a_temperature(condition: ConditionSpec, reader: str) -> str:
    return (
        f"{reader} reads condition '{condition.name}' as a temperature, but it "
        f"declares units {condition.units!r}, which is not one; write 'K' or 'degC'"
    )


#: The fingerprints of the model files :func:`kelvin_where_undeclared` covers.
_KELVIN_WHERE_UNDECLARED: ContextVar[frozenset[str]] = ContextVar(
    "kelvin_where_undeclared", default=frozenset()
)


@contextmanager
def kelvin_where_undeclared(fingerprints: Iterable[str]):
    """Read a missing temperature unit as kelvin in the model files named.

    For files aquakin itself wrote before a temperature condition had to
    declare its unit, when every plant handed its models kelvin. A model is
    named by the fingerprint of its content, so an edited file is not covered.

    Parameters
    ----------
    fingerprints : iterable of str
        The :func:`~aquakin.schema.loader.model_fingerprint` of each file.
    """
    token = _KELVIN_WHERE_UNDECLARED.set(frozenset(fingerprints))
    try:
        yield
    finally:
        _KELVIN_WHERE_UNDECLARED.reset(token)


def reads_undeclared_as_kelvin(fingerprint: str) -> bool:
    """Whether :func:`kelvin_where_undeclared` covers the model file."""
    return fingerprint in _KELVIN_WHERE_UNDECLARED.get()


def declare_kelvin(spec: ModelSpec) -> list[str]:
    """Declare kelvin on each temperature condition of ``spec`` that has no unit
    and a default that reads as kelvin, and return their names. One whose
    default reads as Celsius is left, to be refused."""
    named = []
    for c in temperature_conditions(spec):
        if not c.units.strip() and scale_of_value(float(c.default)) == "kelvin":
            c.units = "K"
            named.append(c.name)
    return named


def _undeclared_errors(spec: ModelSpec) -> list[str]:
    """A temperature condition that declares no units."""
    errors = []
    for c in temperature_conditions(spec):
        if not c.units.strip():
            likely = "K" if scale_of_value(float(c.default)) == "kelvin" else "degC"
            errors.append(
                f"condition '{c.name}' is a temperature but declares no units, so its "
                f"scale is unknown; write 'units: K' or 'units: degC' (its default "
                f"{c.default} reads as 'units: {likely}')"
            )
    return errors


def temperature_unit_findings(spec: ModelSpec) -> list[str]:
    """Check that the temperatures a model file reads agree in scale.

    Checked: a temperature condition (:func:`temperature_conditions`) that
    declares no units; a declared temperature unit its default contradicts;
    each ``temperature:`` correction's ``ref_T`` against its condition; and each
    block's explicit ``temperature_units`` against its condition. A block that
    omits ``temperature_units`` is :func:`omitted_block_scale_advisories`.

    Parameters
    ----------
    spec : ModelSpec
        The model, after its own validation.

    Returns
    -------
    list of str
        A missing or contradicted unit, a disagreement between scales, or a
        temperature read from a condition whose declared unit is not one.
    """
    conditions = {c.name: c for c in spec.conditions if c.units.strip()}
    errors = _undeclared_errors(spec) + _declared_default_errors(conditions)
    for where, p in _corrections(spec):
        tc = p.temperature
        assert tc is not None, "_corrections yields corrected parameters only"
        condition = conditions.get(tc.condition)
        if condition is None:
            continue
        scale = condition_scale(condition)
        reader = f"the temperature correction of '{where}'"
        if scale is None:
            errors.append(_not_a_temperature(condition, reader))
            continue
        ref_scale = scale_of_value(float(tc.ref_T))
        if ref_scale != scale:
            errors.append(
                f"{reader} has ref_T {tc.ref_T}, which reads as {SCALE_NAMES[ref_scale]}, but "
                f"condition '{condition.name}' declares units {condition.units!r} "
                f"({SCALE_NAMES[scale]}), so theta ** (T - ref_T) would mix scales (a factor "
                f"of about theta ** 273). Write ref_T in {SCALE_NAMES[scale]}."
            )
    for key, block in _blocks(spec):
        condition = conditions.get(block.temperature_field)
        if condition is None:
            continue
        scale = condition_scale(condition)
        if scale is None:
            errors.append(_not_a_temperature(condition, f"{key}:"))
        elif "temperature_units" in block.model_fields_set and block.temperature_units != scale:
            errors.append(
                f"{key}: temperature_units is {block.temperature_units!r}, but condition "
                f"'{condition.name}' declares units {condition.units!r} ({SCALE_NAMES[scale]})"
            )
    return errors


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
        scale = condition_scale(condition)
        implicit = type(block).model_fields["temperature_units"].default
        if scale is None or scale == implicit:
            continue
        messages.append(
            f"{key}: temperature_units is not given, so the condition "
            f"'{block.temperature_field}' is read in {SCALE_NAMES[implicit]}, "
            f"but it declares units {condition.units!r}. Write 'temperature_units: {scale}' (or "
            f"'temperature_units: {implicit}' if it is {implicit})."
        )
    return messages
