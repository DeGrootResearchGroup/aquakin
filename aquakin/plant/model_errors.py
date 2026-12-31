"""The problems a kinetic model's text has when it is loaded, by field.

What the model editor (:mod:`aquakin.plant.model_edit`), the model check
(:mod:`aquakin.plant.model_check`) and the check of the models that extend an
edited one (:mod:`aquakin.plant.derived_models`) report a model's problems by.
"""

from __future__ import annotations

from collections.abc import Container, Mapping
from pathlib import Path

from pydantic import ValidationError

from aquakin.core.compiler import compile_model
from aquakin.core.model import CompiledModel
from aquakin.plant.catalog import settler_tss
from aquakin.schema.loader import model_text_data, resolve_model_data, text_unconverted_units
from aquakin.schema.model_spec import ModelSpec


def _error(field: str, message: str, position=None) -> dict:
    return {"field": field, "error": message, "position": position}


def _field_of(loc: tuple, data: dict) -> str:
    """A Pydantic error location with each reaction's index replaced by its name."""
    parts = []
    for i, part in enumerate(loc):
        if isinstance(part, int) and i > 0 and loc[i - 1] == "reactions":
            part = data["reactions"][part].get("name", part)
        parts.append(str(part))
    return ".".join(parts) or "model"


def parameter_set_errors(
    text: str, source: str, base_dir, parameter_set: str, new_units: Container[str]
) -> list[dict]:
    """The values of a published parameter set that do not fit a model's text,
    which is valid without it, by field.

    A value is converted to the unit the text gives the parameter, and can then
    be outside the parameter's bounds, which are as the text has them: the model
    does not load. One that cannot be converted is used as published, so a unit
    of another quantity would only relabel it. That is reported of the parameters
    in ``new_units``, those whose unit is being changed: a model that had such a
    unit before can still have its other values edited."""
    data = model_text_data(text, source, base_dir, parameter_set)
    errors = []
    try:
        ModelSpec.model_validate(data)
    except ValidationError as exc:
        errors = [_set_error(e, data["parameters"], parameter_set) for e in exc.errors()]
    return errors + [
        _error(
            f"parameters.{name}",
            f"the flowsheet loads the model with the parameter set '{parameter_set}', which "
            f"gives {name} in {have or 'no unit'}, and that cannot be converted to "
            f"{want or 'no unit'}. Choose a unit of the same quantity, or load the model "
            f"without the set first",
        )
        for name, have, want in text_unconverted_units(text, source, base_dir, parameter_set)
        if name in new_units
    ]


def _set_error(error: Mapping, parameters: dict, parameter_set: str) -> dict:
    name = error["loc"][1]
    given = parameters[name]
    return _error(
        f"parameters.{name}",
        f"the flowsheet loads the model with the parameter set '{parameter_set}', and with it "
        f"{name} is {given['value']:.4g} {given['units']}, which the model refuses: "
        f"{error['msg'].removeprefix('Value error, ')}. Choose a unit of the same size, or load "
        f"the model without the set first",
    )


def _solid_factors(model: CompiledModel | None, solids) -> dict[str, float | None]:
    """The TSS factor a layered settler counts each of ``solids`` with
    (:func:`~aquakin.plant.catalog.settler_tss`), ``None`` where
    ``model`` does not determine it."""
    tss = settler_tss(model) if model is not None and solids else None
    return {sp: tss["factors"][sp] if tss is not None else None for sp in solids}


def _load_errors(
    text: str, source: str, base_dir, texts: Mapping[Path, str] | None = None
) -> list[dict]:
    """Load a model's text as the loader would, and compile it; the problems by
    field. ``texts`` as :func:`~aquakin.schema.loader.resolve_model_data` takes it."""
    return _compiled_text(text, source, base_dir, texts)[1]


def _compiled_text(
    text: str, source: str, base_dir, texts: Mapping[Path, str] | None = None
) -> tuple[CompiledModel | None, list[dict]]:
    """``(model, problems)`` of a model's text (see :func:`_load_errors`): the
    model is ``None`` when there are any."""
    data = resolve_model_data(text, source, base_dir, texts=texts)
    try:
        spec = ModelSpec.model_validate(data)
    except ValidationError as exc:
        return None, [
            _error(_field_of(tuple(e["loc"]), data), e["msg"].removeprefix("Value error, "))
            for e in exc.errors()
        ]
    try:
        return compile_model(spec), []
    except (ValueError, KeyError) as exc:  # what the model says about itself, not a field
        # A KeyError (a name the model does not define) quotes its message.
        return None, [_error("model", str(exc.args[0]) if exc.args else str(exc))]
