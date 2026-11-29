"""State and condition vectors for the plant-wide model's rate tests."""

from __future__ import annotations

import jax.numpy as jnp

T20, PH7 = 293.15, 7.0


def state_vector(model, values):
    """``model``'s state with the named species set and every other one zero.

    Parameters
    ----------
    model : CompiledModel
        The model whose species order the vector follows.
    values : dict
        Concentrations by species name.

    Returns
    -------
    jnp.ndarray
        Shape ``(n_species,)``.
    """
    return jnp.array([values.get(s, 0.0) for s in model.species])


def conditions(T=T20, pH=PH7):
    """One location's temperature (K) and pH, as ``model.rates`` takes them.

    Parameters
    ----------
    T : float
        Temperature, K.
    pH : float
        pH.

    Returns
    -------
    dict
        ``{"T": array, "pH": array}``, each of shape ``(1,)``.
    """
    return {"T": jnp.asarray([T]), "pH": jnp.asarray([pH])}
