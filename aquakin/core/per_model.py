"""What is worked out once per model object, and dropped with it."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import TypeVar

Value = TypeVar("Value")


def per_model(
    store: dict[int, tuple[weakref.ref, Value]], model, build: Callable[[], Value]
) -> Value:
    """``build()``, called on the first use of ``model`` and kept in ``store``.

    Kept by the model's identity, as the solver caches key a model (a
    ``CompiledModel`` is not changed after it is first used). An entry is dropped
    when its model is collected, so an ``id`` is never read for another model.

    Parameters
    ----------
    store : dict
        The caller's own, ``{id(model): (weak reference, value)}``.
    model : CompiledModel
        Must not be kept alive by the value.
    build : callable
        Works the value out.

    Returns
    -------
    object
        The value.
    """
    key = id(model)
    known = store.get(key)
    if known is not None and known[0]() is model:
        return known[1]
    value = build()
    store[key] = (weakref.ref(model, lambda _: store.pop(key, None)), value)
    return value
