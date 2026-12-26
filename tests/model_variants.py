"""Variants of a model file that must behave exactly like the model they come from.

The invariance tests of #1611 compute one answer two ways: once on a model as
written, once on a variant that differs only in how it is written. These
functions write the variant from the model's data (a shipped model's
``shipped_model_data``, its ``extends:`` chain merged in), so the same rewrite
applies to every model shipped now or later:

- :func:`with_renamed_species` gives every species a neutral name (and the model
  another name), so a result that changes was decided by a name rather than by
  what the model declares;
- :func:`with_temperature_on_other_scale` declares the temperature condition on
  the other scale (kelvin <-> Celsius) and rewrites everything that reads it, so
  a result that changes was decided by the scale rather than by the temperature;
- :func:`with_amounts_in_smaller_units` declares every amount (mass or amount of
  substance), or one currency's, in a unit a thousand times smaller and scales
  every number declared in it, so a result that changes was decided by the unit
  a model writes its amounts in rather than by the amounts;
- :func:`with_rates_on_another_clock` writes every rate constant on another clock
  (per hour for per day), so a result that changes was decided by the time unit
  a model is written in.

Expressions are rewritten through the expression languages' one tokenizer
(``core/lexer.py``), never by a regular expression.
"""

import copy
import re

from aquakin.core.lexer import tokenize
from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.utils.unit_convert import conversion_factor, temperature_scale

#: The scale a block that converts the temperature itself reads it on when it
#: does not say (``temperature_units``), as the schema defaults it.
BLOCK_TEMPERATURE_DEFAULTS = {"speciation": "celsius", "precipitation": "celsius", "gases": "kelvin"}


def _tokens(text: str):
    """The tokens of ``text``, or ``None`` for text that is not an expression
    (a description, a unit)."""
    try:
        return tokenize(text)
    except ValueError:
        return None


def _map_strings(value, rewrite, *, keys=None):
    """``value`` with every string passed through ``rewrite`` and every mapping
    key through ``keys`` (unchanged without it)."""
    if isinstance(value, dict):
        return {
            (keys(k) if keys else k): _map_strings(v, rewrite, keys=keys) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_map_strings(v, rewrite, keys=keys) for v in value]
    if isinstance(value, str):
        return rewrite(value)
    return value


def _rename_bracketed(text: str, names: dict) -> str:
    """``text`` with each ``[species]`` of ``names`` renamed. A species name may
    run over several tokens (``[Br-]``), so the text between the brackets is
    the name."""
    tokens = _tokens(text)
    if tokens is None:
        return text
    out, last = [], 0
    closes = [t for t in tokens if t.kind == "RBRACK"]
    for opening in (t for t in tokens if t.kind == "LBRACK"):
        closing = next((t for t in closes if t.pos > opening.pos), None)
        if closing is None:
            continue
        name = text[opening.pos + 1 : closing.pos].strip()
        if name in names:
            out += [text[last : opening.pos + 1], names[name]]
            last = closing.pos
    return "".join([*out, text[last:]])


def declares_composition(data: dict) -> bool:
    """Whether every species of a model's ``data`` declares its ``composition``
    (a model without one borrows a table keyed by its name, so a check that
    reads the table applies only to a model that declares it)."""
    return all("composition" in s for s in data["species"])


def renamed_species(data: dict) -> dict:
    """The new name of each species of a model's ``data``: ``q00``, ``q01``, ...
    in the declared order (no letter a name rule reads: ``X`` particulate,
    ``S_gas_`` gas)."""
    return {s["name"]: f"q{i:02d}" for i, s in enumerate(data["species"])}


def with_renamed_species(data: dict) -> dict:
    """A model's ``data`` with every species renamed (:func:`renamed_species`)
    and the model renamed ``renamed_<name>``.

    A species name is rewritten wherever the format names one: inside ``[...]``
    in every expression, as a mapping key (stoichiometry, composition), and as a
    whole string value (populations, speciation and precipitation ions,
    exclusion lists). Nothing else of the model changes, so every result
    computed from what it declares must be the same, species for species.
    """
    names = renamed_species(data)
    out = _map_strings(
        copy.deepcopy(data),
        lambda s: names.get(s) or _rename_bracketed(s, names),
        keys=lambda k: names.get(k, k),
    )
    out["model"] = {**out["model"], "name": f"renamed_{data['model']['name']}"}
    return out


def _shift_condition(text: str, condition: str, shift: float) -> str:
    """``text`` with each ``{condition}`` read as ``({condition} + shift)``."""
    tokens = _tokens(text)
    if tokens is None:
        return text
    out, last = [], 0
    for a, b, c in zip(tokens, tokens[1:], tokens[2:], strict=False):
        if (a.kind, b.kind, c.kind) == ("LBRACE", "IDENT", "RBRACE") and b.value == condition:
            sign = "+" if shift > 0 else "-"
            out += [text[last : a.pos], f"({{{condition}}} {sign} {abs(shift)!r})"]
            last = c.pos + 1
    return "".join([*out, text[last:]])


def _shift_reference_temperatures(parameters, delta: float) -> None:
    """Move each ``temperature: {ref_T}`` of ``parameters`` by ``delta``, in place."""
    for p in (parameters or {}).values():
        if isinstance(p, dict) and isinstance(p.get("temperature"), dict):
            p["temperature"]["ref_T"] = p["temperature"]["ref_T"] + delta


def temperature_scale_of(data: dict, condition: str = "T") -> str | None:
    """The scale (``"kelvin"`` / ``"celsius"``) a model's ``data`` declares its
    ``condition`` on, or ``None`` when it declares none or no such condition."""
    for c in data.get("conditions", []):
        if c["name"] == condition:
            return temperature_scale(c.get("units", ""))
    return None


def with_temperature_on_other_scale(data: dict, condition: str = "T") -> tuple[dict, float]:
    """A model's ``data`` with its temperature ``condition`` on the other scale.

    The condition's ``units`` and ``default`` change scale; every expression
    reads ``{T}`` back on the old scale (``({T} + 273.15)`` for a kelvin model
    now in Celsius); each ``temperature:`` correction's ``ref_T`` moves to the
    new scale; and a block that reads the temperature itself (speciation,
    precipitation, gases) is told the new scale. The model is renamed so it
    cannot share a cache with the original.

    Returns
    -------
    (dict, float)
        The variant's data, and ``delta``: a temperature on the old scale plus
        ``delta`` is the same temperature on the new one.
    """
    old = temperature_scale_of(data, condition)
    if old is None:
        raise ValueError(f"model {data['model']['name']!r} has no temperature condition {condition!r}")
    new = "celsius" if old == "kelvin" else "kelvin"
    delta = -ZERO_CELSIUS if new == "celsius" else ZERO_CELSIUS
    out = _map_strings(copy.deepcopy(data), lambda s: _shift_condition(s, condition, -delta))
    for c in out["conditions"]:
        if c["name"] == condition:
            c["units"] = "degC" if new == "celsius" else "K"
            c["default"] = c["default"] + delta
    _shift_reference_temperatures(out.get("parameters"), delta)
    for reaction in out.get("reactions", []):
        _shift_reference_temperatures(reaction.get("parameters"), delta)
    for block in BLOCK_TEMPERATURE_DEFAULTS:
        if isinstance(out.get(block), dict) and out[block].get("temperature_field", "T") == condition:
            out[block]["temperature_units"] = new
    out["model"] = {**out["model"], "name": f"{data['model']['name']}_{new}"}
    return out, delta


def compiled(data: dict):
    """Compile a model's ``data`` as the loader does (schema-validated)."""
    from aquakin.core.compiler import compile_model
    from aquakin.schema.model_spec import ModelSpec

    return compile_model(ModelSpec.model_validate(data))


# --- amounts in smaller units ------------------------------------------------

#: An amount symbol in a unit string: a mass (``g``), an amount of substance
#: (``mol``) or a molarity (``M``), with its SI prefix, and the currency that
#: follows it (``g_COD``, ``kgCOD``, ``mgO2``). Only the symbol is rewritten;
#: the factor every value takes comes from the library's unit reader
#: (:func:`~aquakin.utils.unit_convert.conversion_factor`).
_AMOUNT = re.compile(r"(?<![A-Za-z])([kmu]?)(g|mol|M)(?![a-z])(_?[A-Z][A-Za-z0-9]*)?")
#: The prefix a thousand times smaller than each; micro has none the reader takes.
_SMALLER = {"k": "", "": "m", "m": "u"}

#: Blocks whose numbers are amounts written without a unit (a positivity
#: threshold in the consumed species' units, a ``molar_mass`` relating a
#: species' unit to mol/L), so no declared unit says how to scale them.
UNITLESS_AMOUNT_BLOCKS = ("positivity_limiter", "speciation", "precipitation", "gases")


def smaller_amount_unit(unit: str, currency: str | None = None) -> str | None:
    """``unit`` with each amount (of ``currency`` only, when given) in a unit a
    thousand times smaller (``g_COD/m3`` -> ``mg_COD/m3``), or ``None`` when an
    amount already carries the smallest prefix."""
    refused = False

    def smaller(match):
        nonlocal refused
        prefix, symbol, cur = match.group(1), match.group(2), match.group(3) or ""
        if currency is not None and cur.lstrip("_") != currency:
            return match.group(0)
        if prefix not in _SMALLER:
            refused = True
            return match.group(0)
        return _SMALLER[prefix] + symbol + cur

    out = _AMOUNT.sub(smaller, unit)
    return None if refused else out


def _multiply(holder: dict, keys, factor: float) -> None:
    """Multiply the numbers at ``keys`` of ``holder`` (a value, a list of bounds, a
    prior's mean and std) by ``factor``, in place."""
    for key in keys:
        value = holder.get(key)
        if isinstance(value, list):
            holder[key] = [v * factor for v in value]
        elif isinstance(value, dict):
            holder[key] = {k: (v * factor if k in ("mean", "std") else v) for k, v in value.items()}
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            holder[key] = value * factor


def _scaled(holder: dict, keys, unit: str, currency) -> str | None:
    """Rescale the numbers at ``keys`` of ``holder``, declared in ``unit``, to
    :func:`smaller_amount_unit`; ``None``, or why it cannot be done. With one
    currency rescaled, a rescaled parameter's ``transform`` (a calibration hint
    on its value, such as ``logit`` for a fraction) is dropped: a ratio of a
    rescaled amount to another leaves the transform's domain."""
    new = smaller_amount_unit(unit, currency)
    if new is None:
        return f"'{unit}' has no smaller prefix"
    if new == unit:
        holder["units"] = unit
        return None
    factor = conversion_factor(unit, new)
    if factor is None:
        return f"'{unit}' cannot be read"
    _multiply(holder, keys, factor)
    holder["units"] = new
    if currency is not None:
        holder.pop("transform", None)
    return None


def _parameter_entries(data: dict):
    yield from (data.get("parameters") or {}).items()
    for reaction in data.get("reactions", []):
        yield from (reaction.get("parameters") or {}).items()


def amount_scaling_refusal(data: dict) -> str | None:
    """Why a model's ``data`` cannot have its amounts rescaled consistently, read
    from what it declares, or ``None`` when it can: a block of unitless amounts
    (:data:`UNITLESS_AMOUNT_BLOCKS`), a reaction whose rate it acknowledges is
    not in its declared units (``units_acknowledged``: an amount written as a
    bare number), or a parameter with no ``units``."""
    blocks = [b for b in UNITLESS_AMOUNT_BLOCKS if b in data]
    if blocks:
        return f"declares amounts without a unit in {blocks}"
    acknowledged = [r["name"] for r in data.get("reactions", []) if r.get("units_acknowledged")]
    if acknowledged:
        return f"acknowledges rates not in their declared units: {acknowledged}"
    bare = [name for name, p in _parameter_entries(data) if not isinstance(p, dict) or not p.get("units")]
    if bare:
        return f"parameters without units: {bare}"
    return None


def with_amounts_in_smaller_units(data: dict, currency: str | None = None) -> dict:
    """A model's ``data`` with every amount (of ``currency`` only, when given)
    declared in a unit a thousand times smaller, and the model renamed.

    Every number declared in such a unit is converted by the library's unit
    reader: each species' default concentration, each parameter's value, bounds
    and prior, each condition's default. With every amount rescaled a
    stoichiometric coefficient (an amount per amount) keeps its value, so the
    model describes the same system with its states a thousand times larger.
    With one currency rescaled the kinetics no longer agree (a coefficient
    relating COD to O2 is a number with no unit), so that variant is only for
    what reads a state, not for what integrates one.

    Raises
    ------
    ValueError
        If a unit cannot be rescaled (its amount already has the smallest
        prefix, or it cannot be read).
    """
    out = copy.deepcopy(data)
    holders = [(s, ("default_concentration",)) for s in out["species"]]
    holders += [(p, ("value", "bounds", "prior")) for _, p in _parameter_entries(out)]
    holders += [(c, ("default",)) for c in out.get("conditions") or []]
    for holder, keys in holders:
        unit = holder.get("units")
        if not unit:
            continue
        problem = _scaled(holder, keys, unit, currency)
        if problem:
            raise ValueError(f"model '{data['model']['name']}': {problem}")
    suffix = "smaller" if currency is None else f"smaller_{currency}"
    out["model"] = {**out["model"], "name": f"{data['model']['name']}_{suffix}"}
    return out


# --- rates on another clock ----------------------------------------------------

#: The day in a unit string (``1/d``, ``m3/(g_COD*d)``).
_DAY = re.compile(r"(?<![A-Za-z_])d(?![A-Za-z_])")


def with_rates_on_another_clock(data: dict, unit: str) -> dict:
    """A model's ``data``, written per day, with every number declared in a unit
    that names the day written per ``unit`` (``"h"``), and the model renamed.

    The numbers are converted by the library's own unit reader, as
    :func:`with_amounts_in_smaller_units` converts amounts. The variant describes
    the same system: over the same span of physical time its solution is the
    model's.

    Raises
    ------
    ValueError
        If a unit that names the day cannot be converted.
    """
    out = copy.deepcopy(data)
    for name, entry in _parameter_entries(out):
        old = entry.get("units") or ""
        new = _DAY.sub(unit, old)
        if new == old:
            continue
        factor = conversion_factor(old, new)
        if factor is None:
            raise ValueError(f"parameter '{name}': '{old}' cannot be written per {unit}")
        _multiply(entry, ("value", "bounds", "prior"), factor)
        entry["units"] = new
    out["model"] = {**out["model"], "name": f"{data['model']['name']}_per_{unit}"}
    return out
