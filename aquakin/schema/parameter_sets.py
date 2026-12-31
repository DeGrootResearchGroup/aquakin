"""Published parameter sets: reading their files and giving a model their values.

A set is one YAML file, ``aquakin/models/parameter_sets/<model>/<set>.yaml``,
beside the models rather than inside them, so adding or correcting a set does
not change the fingerprint of a model that does not use it::

    model: asm3
    source: "Koch et al. (2000), ..., Table 3"
    wastewater: "Swiss municipal wastewater"
    temperature: {value: 20, units: degC}     # or: not stated
    covers: partial                           # or: complete
    values:
      KS: 10.0
      qSTO: {value: 12.0, exp: 0.07}          # k(T) = k exp(0.07 (T - 20))
      bH_NOX: {value: 0.1, exp: 0.07, note: "0.15 at full scale"}

A value the paper gives at another temperature than the rest has a
``temperature`` of its own, with its factor. ``based_on`` names another set of the same model
whose values it starts from: a constant it changes keeps that set's temperature
factor unless it gives one.
``other_rate_law`` maps a constant fitted with a rate law other than the model's
to how that law differs, and ``notes`` lists remarks.

:func:`apply_parameter_set` puts the values into a model's mapping before it is
validated, as ``extends:`` does, so the bounds, units and temperature checks of
a model file apply to them, and every consumer of the model (a reactor, a plant,
a calibration) has them without being told. It has to act on the model and not
on the parameter vector because a temperature factor and its reference
temperature are part of the model.
"""

from __future__ import annotations

import math
from dataclasses import replace
from importlib.resources import files
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from aquakin.core.hints import did_you_mean
from aquakin.core.lexer import tokenize
from aquakin.core.parameter_set import ParameterSet, PublishedValue
from aquakin.core.temperature import ZERO_CELSIUS, scale_of_value
from aquakin.schema.model_spec import ConditionSpec, Real
from aquakin.schema.temperature_units import condition_scale
from aquakin.utils.unit_convert import conversion_factor, temperature_scale
from aquakin.utils.yaml_text import load_yaml

_STRICT = ConfigDict(extra="forbid")


class ParameterSetWarning(UserWarning):
    """Advisory: a published parameter set does not fit the model it is loaded
    on exactly.

    Some of its constants were fitted with another rate law, or the model is a
    variant that changes a rate one of them is used in. The message names the
    constants; check them first when calibrating. BSM1 also gives it, when
    its tanks run at a temperature and the model reads the benchmark's 15 °C
    constants as values at another one. Filter it with
    ``warnings.filterwarnings("ignore", category=aquakin.ParameterSetWarning)``.
    """


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


class _Temperature(BaseModel):
    model_config = _STRICT
    value: Real
    units: str

    @model_validator(mode="after")
    def _on_its_scale(self) -> _Temperature:
        scale = temperature_scale(self.units)
        if scale is None:
            raise ValueError(f"units {self.units!r} is not a temperature; write 'degC' or 'K'")
        if scale_of_value(self.value) != scale:
            raise ValueError(f"{self.value:g} does not read as a temperature in {self.units}")
        return self

    @property
    def celsius(self) -> float:
        kelvin = temperature_scale(self.units) == "kelvin"
        return self.value - ZERO_CELSIUS if kelvin else self.value


class _Value(BaseModel):
    """A constant: its number, and its temperature factor in the form printed,
    ``theta ** (T - T0)`` or ``exp(exp * (T - T0))``."""

    model_config = _STRICT
    value: Real
    theta: Real | None = None
    exp: Real | None = None
    temperature: _Temperature | None = None
    note: str = ""

    @model_validator(mode="after")
    def _one_factor(self) -> _Value:
        if self.theta is not None and self.exp is not None:
            raise ValueError("give the temperature factor as 'theta' or as 'exp', not both")
        if self.theta is not None and self.theta <= 0.0:
            raise ValueError(f"theta must be > 0; got {self.theta}")
        if self.temperature is not None and self.factor is None:
            raise ValueError(
                "a value with a temperature of its own needs its temperature factor "
                "('theta' or 'exp'): the model may use it at every temperature otherwise"
            )
        return self

    @property
    def factor(self) -> float | None:
        return self.theta if self.exp is None else math.exp(self.exp)


class _SetFile(BaseModel):
    model_config = _STRICT
    model: str
    source: str
    wastewater: str
    temperature: _Temperature | Literal["not stated"]
    covers: Literal["complete", "partial"]
    values: dict[str, _Value]
    based_on: str | None = None
    other_rate_law: dict[str, str] = {}
    notes: list[str] = []

    @field_validator("values", mode="before")
    @classmethod
    def _bare_numbers(cls, v):
        if not isinstance(v, dict):
            return v
        return {k: x if isinstance(x, dict) else {"value": x} for k, x in v.items()}

    @model_validator(mode="after")
    def _factors_have_a_reference(self) -> _SetFile:
        bare = [k for k, v in self.values.items() if v.factor is not None and v.temperature is None]
        if bare and self.temperature == "not stated":
            raise ValueError(
                f"{', '.join(bare)}: a temperature factor needs the temperature the value "
                f"holds at, and 'temperature' is not stated"
            )
        return self


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _folder(model: str):
    return files("aquakin.models") / "parameter_sets" / model


def _set_names(model: str) -> list[str]:
    folder = _folder(model)
    if not folder.is_dir():
        return []
    return sorted(p.name.removesuffix(".yaml") for p in folder.iterdir() if p.name[-5:] == ".yaml")


def read_parameter_set(model: str, name: str) -> ParameterSet:
    """The shipped parameter set ``name`` of ``model``, the set it builds on merged in.

    Parameters
    ----------
    model : str
        The shipped model whose folder holds the set.
    name : str
        The set.

    Returns
    -------
    ParameterSet

    Raises
    ------
    FileNotFoundError
        If ``model`` has no such set.
    ValueError
        If the file is not a valid parameter set.
    """
    text = (_folder(model) / f"{name}.yaml").read_text(encoding="utf-8")
    return _parse_set(text, model, name)


def _parse_set(text: str, model: str, name: str) -> ParameterSet:
    """:func:`read_parameter_set` of a file's text."""
    where = f"parameter set '{name}' of '{model}'"
    try:
        spec = _SetFile.model_validate(load_yaml(text))
    except ValidationError as exc:
        raise ValueError(f"Invalid {where}: {exc}") from exc
    if spec.model != model:
        raise ValueError(f"Invalid {where}: it is written for model '{spec.model}'")
    temperature = None if spec.temperature == "not stated" else spec.temperature.celsius
    values = {
        k: PublishedValue(
            v.value,
            temperature if v.temperature is None else v.temperature.celsius,
            v.factor,
            spec.source,
            v.note,
            v.exp,
            None if v.factor is None else name,
        )
        for k, v in spec.values.items()
    }
    other_rate_law = spec.other_rate_law
    if spec.based_on is not None:
        base = read_parameter_set(model, spec.based_on)
        for k, v in values.items():
            if v.theta is None and k in base.values:
                kept = base.values[k]
                values[k] = replace(v, theta=kept.theta, exp=kept.exp, theta_from=kept.theta_from)
        values = {**base.values, **values}
        other_rate_law = {**(base.other_rate_law or {}), **other_rate_law}
    unknown = sorted(set(other_rate_law) - set(values))
    if unknown:
        raise ValueError(f"Invalid {where}: other_rate_law names {unknown}, not among its values")
    return ParameterSet(
        name=name,
        model=model,
        source=spec.source,
        wastewater=spec.wastewater,
        temperature=temperature,
        covers=spec.covers,
        values=values,
        based_on=spec.based_on,
        other_rate_law=other_rate_law,
        notes=tuple(spec.notes),
    )


def parameter_sets_of(model: str) -> list[ParameterSet]:
    """The shipped sets written for ``model`` itself, by name."""
    return [read_parameter_set(model, name) for name in _set_names(model)]


def find_parameter_set(name: str, model: str, lineage: list[str]) -> ParameterSet:
    """The set ``name`` for ``model``: its own, or one of a shipped model it extends.

    Parameters
    ----------
    name : str
        The set.
    model : str
        The model it is to be loaded on, for messages.
    lineage : list of str
        The shipped models whose sets fit it, nearest first: itself when it is
        shipped, then those of its ``extends:`` chain.

    Returns
    -------
    ParameterSet

    Raises
    ------
    ValueError
        If none of them has the set; the message lists the sets there are, and
        names the model the set was written for when that is another.
    """
    for owner in lineage:
        if name in _set_names(owner):
            return read_parameter_set(owner, name)
    available = [n for owner in lineage for n in _set_names(owner)]
    elsewhere = sorted(
        p.name for p in _folder("").iterdir() if p.is_dir() and name in _set_names(p.name)
    )
    if elsewhere:
        reason = f" It was published for {', '.join(repr(m) for m in elsewhere)}."
    else:
        reason = did_you_mean(name, available)
    raise ValueError(
        f"Model '{model}' has no parameter set '{name}'.{reason} Available: {available or 'none'}."
    )


# ---------------------------------------------------------------------------
# Giving a model the values
# ---------------------------------------------------------------------------


def in_units_of(pset: ParameterSet, data: dict, base: dict) -> ParameterSet:
    """A set with each value in the unit a model declares the constant in.

    A set's values are in the units of the shipped model it was written for. A
    variant of that model may declare another, such as a rate per hour. A value
    that cannot be converted is left as it is, and
    :func:`parameter_set_cautions` names it.

    Parameters
    ----------
    pset : ParameterSet
        The set.
    data : dict
        The model it is to be loaded on, its ``extends`` chain merged in.
    base : dict
        The shipped model the set was written for.

    Returns
    -------
    ParameterSet
        ``pset`` itself when no value changes.
    """
    values = {
        name: replace(pset.values[name], value=pset.values[name].value * factor)
        for name, _, _, factor in _other_units(pset, data, base)
        if factor is not None and factor != 1.0
    }
    return replace(pset, values={**pset.values, **values}) if values else pset


def _other_units(pset: ParameterSet, data: dict, base: dict) -> list[tuple]:
    """``(name, unit in base, unit in data, factor)`` of each of a set's constants
    the two models declare in another unit; the factor is ``None`` where one
    cannot be converted into the other."""
    now, then = data.get("parameters") or {}, base.get("parameters") or {}
    found = []
    for name in pset.values:
        have, want = (str((p.get(name) or {}).get("units") or "") for p in (then, now))
        if have == want or name not in now or name not in then:
            continue  # one the model lacks is refused where the set is applied
        try:
            factor = conversion_factor(have, want)
        except ValueError:  # another quantity
            factor = None
        found.append((name, have, want, factor))
    return found


def unconverted_units(pset: ParameterSet, data: dict, base: dict) -> list[tuple[str, str, str]]:
    """The constants of a set whose values cannot be converted to the unit a
    model declares them in, and are used as published.

    Parameters
    ----------
    pset : ParameterSet
        The set.
    data : dict
        The model it is loaded on, its ``extends`` chain merged in.
    base : dict
        The shipped model the set was written for.

    Returns
    -------
    list of (str, str, str)
        Each one's name, its unit in ``base`` and its unit in ``data`` (either
        empty where none is declared).
    """
    return [
        (name, have, want)
        for name, have, want, factor in _other_units(pset, data, base)
        if factor is None
    ]


def apply_parameter_set(data: dict, pset: ParameterSet) -> dict:
    """A model's mapping with a set's values as its parameters' own.

    Each constant takes the set's value and source. One the model corrects for
    temperature, or the paper gives a factor for, is referenced to the set's
    temperature, with the paper's factor where it has one and the model's where
    it has none. Every other parameter is left as it is.

    Parameters
    ----------
    data : dict
        A valid model, its ``extends`` chain merged in; not changed.
    pset : ParameterSet
        The set.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        If the model has no parameter the set names, or the set says it is
        complete and leaves out one of the model it was written for.
    """
    model = data["model"]["name"]
    parameters = dict(data.get("parameters") or {})
    absent = [name for name in pset.values if name not in parameters]
    if absent:
        raise ValueError(
            f"Parameter set '{pset.name}' does not fit model '{model}', which has no "
            f"parameter {', '.join(repr(n) for n in absent)}."
        )
    left_out = [name for name in parameters if name not in pset.values]
    if pset.covers == "complete" and model == pset.model and left_out:
        raise ValueError(
            f"Parameter set '{pset.name}' says it is complete, but gives no value for "
            f"{', '.join(left_out)} of '{model}'."
        )
    for name, published in pset.values.items():
        parameters[name] = _with_value(parameters[name], published, data)
    return {**data, "parameters": parameters}


def _with_value(entry: dict, published: PublishedValue, data: dict) -> dict:
    """A parameter's entry in a model file with a published value in it."""
    entry = {**entry, "value": published.value, "reference": published.source}
    correction = entry.get("temperature")
    if correction is None and published.theta is None:
        return entry
    correction = dict(correction or {})
    if published.theta is not None:
        correction["theta"] = published.theta
    if published.temperature is not None:
        kelvin = _reads_kelvin(data, correction.get("condition", "T"))
        correction["ref_T"] = published.temperature + (ZERO_CELSIUS if kelvin else 0.0)
    return {**entry, "temperature": correction}


def _reads_kelvin(data: dict, condition: str) -> bool:
    """Whether the model's temperature condition is in kelvin: by its declared
    unit, else by its default."""
    for entry in data.get("conditions") or []:
        if entry.get("name") == condition:
            spec = ConditionSpec.model_validate(entry)
            return (condition_scale(spec) or scale_of_value(spec.default)) == "kelvin"
    raise ValueError(f"the model has no temperature condition '{condition}' to correct with")


def parameter_set_cautions(pset: ParameterSet, data: dict, base: dict) -> tuple[str, ...]:
    """What does not fit exactly about a set on the model it was loaded on.

    Parameters
    ----------
    pset : ParameterSet
        The set.
    data : dict
        The model, as a mapping that compiled.
    base : dict
        The shipped model the set was written for: ``data`` itself, or the one
        ``data`` extends.

    Returns
    -------
    tuple of str
        A sentence for its constants fitted with another rate law, one for those
        whose unit in ``data`` they cannot be converted into, and one for those in
        a rate the variant ``data`` changes; empty when there are none.
    """
    cautions = []
    if pset.other_rate_law:
        named = "; ".join(f"{name} ({why})" for name, why in pset.other_rate_law.items())
        cautions.append(
            f"Parameter set '{pset.name}': these constants were fitted with a rate law other "
            f"than the one in '{pset.model}': {named}."
        )
    unconverted = [
        f"{name} ({have or 'no unit'} there, {want or 'no unit'} here)"
        for name, have, want in unconverted_units(pset, data, base)
    ]
    if unconverted:
        cautions.append(
            f"Parameter set '{pset.name}' was published for '{pset.model}', whose units for "
            f"these constants cannot be converted into those of '{data['model']['name']}'; "
            f"their values are used as published: {', '.join(unconverted)}."
        )
    now, then = _written_out_rates(data), _written_out_rates(base)
    changed = [
        name
        for name in pset.values
        if any(now.get(reaction) != rate for reaction, rate in then.items() if name in rate)
    ]
    if changed:
        cautions.append(
            f"Parameter set '{pset.name}' was published for '{pset.model}'. The variant "
            f"'{data['model']['name']}' changes a rate that uses {', '.join(changed)}."
        )
    return tuple(cautions)


def _written_out_rates(data: dict) -> dict[str, tuple[str, ...]]:
    """Each reaction's rate as its tokens, its named expressions written out, so
    two models' rates compare equal however they are spelled and laid out."""
    expressions = data.get("expressions") or {}

    def written_out(text: str) -> tuple[str, ...]:
        out: list[str] = []
        for token in tokenize(str(text))[:-1]:  # without the end mark
            if token.kind == "IDENT" and token.value in expressions:
                out += ["(", *written_out(expressions[token.value]), ")"]
            else:
                out.append(token.value)
        return tuple(out)

    return {r["name"]: written_out(r["rate"]) for r in data.get("reactions") or []}
