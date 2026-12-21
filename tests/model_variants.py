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
  a result that changes was decided by the scale rather than by the temperature.

Expressions are rewritten through the expression languages' one tokenizer
(``core/lexer.py``), never by a regular expression.
"""

import copy

from aquakin.core.lexer import tokenize
from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.utils.unit_convert import temperature_scale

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
