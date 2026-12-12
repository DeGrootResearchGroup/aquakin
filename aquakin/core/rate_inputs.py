"""The shape check of a compiled model's rate inputs.

JAX clamps an out-of-bounds gather instead of raising, so a state or parameter
vector of the wrong length, or a location index past a condition array, would
make :meth:`~aquakin.core.model.CompiledModel.rates` return numbers read from
the wrong entries. The check reads shapes only, which are static under
``jit`` and ``vmap``, so it costs nothing at run time.
"""

from __future__ import annotations

from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np


def check_rate_inputs(model, C, params, condition_arrays: Mapping, loc_idx) -> None:
    """Refuse a state, parameter vector or location index ``model`` cannot read.

    Parameters
    ----------
    model : CompiledModel
        The model the rates are evaluated for.
    C : jax.typing.ArrayLike
        The state, which must have shape ``(n_species,)``.
    params : jax.typing.ArrayLike
        The parameters: a vector of at least ``n_params`` entries, the model's
        own first. A plant passes its whole vector, whose leading entries are
        the model's; a shorter one would be read past its end.
    condition_arrays : Mapping[str, jax.typing.ArrayLike]
        The condition fields, each ``(n_locations,)``.
    loc_idx : int or jax.Array
        The location; checked against every condition array when it is a
        concrete integer (a traced index cannot be).

    Raises
    ------
    ValueError
        If a shape does not fit, naming what was expected.
    """
    if jnp.shape(C) != (model.n_species,):
        raise ValueError(
            f"C has shape {jnp.shape(C)}, expected ({model.n_species},): "
            f"one concentration per species of '{model.name}'"
        )
    shape = jnp.shape(params)
    if len(shape) != 1 or shape[0] < model.n_params:
        raise ValueError(
            f"params has shape {shape}, expected ({model.n_params},): "
            f"one value per parameter of '{model.name}'"
        )
    if not isinstance(loc_idx, (int, np.integer)):
        return
    for name, values in condition_arrays.items():
        shape = jnp.shape(values)
        if shape and not -shape[0] <= loc_idx < shape[0]:
            raise ValueError(
                f"loc_idx {loc_idx} is outside the condition '{name}', which has "
                f"{shape[0]} location(s)"
            )
