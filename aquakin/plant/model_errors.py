"""The problems a kinetic model's text has when it is loaded, by field.

What the model editor (:mod:`aquakin.plant.model_edit`), the model check
(:mod:`aquakin.plant.model_check`) and the check of the models that extend an
edited one (:mod:`aquakin.plant.derived_models`) report a model's problems by.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from aquakin.core.compiler import compile_model
from aquakin.schema.loader import resolve_model_data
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


def _load_errors(
    text: str, source: str, base_dir, texts: Mapping[Path, str] | None = None
) -> list[dict]:
    """Load a model's text as the loader would, and compile it; the problems by
    field. ``texts`` as :func:`~aquakin.schema.loader.resolve_model_data` takes it."""
    data = resolve_model_data(text, source, base_dir, texts=texts)
    try:
        spec = ModelSpec.model_validate(data)
    except ValidationError as exc:
        return [
            _error(_field_of(tuple(e["loc"]), data), e["msg"].removeprefix("Value error, "))
            for e in exc.errors()
        ]
    try:
        compile_model(spec)
    except (ValueError, KeyError) as exc:  # what the model says about itself, not a field
        # A KeyError (a name the model does not define) quotes its message.
        return [_error("model", str(exc.args[0]) if exc.args else str(exc))]
    return []
