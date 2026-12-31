"""The positivity limiter: each process throttled by its most-depleted reactant.

A model's ``positivity_limiter:`` scales a whole process as a species it
consumes falls below a threshold, so consumption cannot carry a state below
zero and every reaction stays balanced. The threshold is one number read in
each species' own unit; a species whose unit makes that number a level it
normally reaches (an alkalinity in kmol/m3) is given its own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.kernels import at_least

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel


def limiter_thresholds(model: CompiledModel) -> float | np.ndarray:
    """The level below which each species' depletion throttles its consumers.

    Parameters
    ----------
    model : CompiledModel
        A model with a positivity limiter.

    Returns
    -------
    float or numpy.ndarray
        The shared threshold where no species has its own; otherwise one value
        per species, shape ``(n_species,)``. A species the limiter excludes has
        the shared value, which nothing reads.
    """
    shared = model.positivity_threshold
    assert shared is not None, "called only when the model has a limiter"
    if not model.positivity_thresholds:
        return shared
    thresholds = np.full(model.n_species, shared)
    for index, own in model.positivity_thresholds:
        thresholds[index] = own
    return thresholds


def limiter_factor(model: CompiledModel, r, stoich, C) -> jnp.ndarray:
    """Per-process throttle as the most-depleted reactant approaches zero.

        factor_i = min over reactants j of process i of  C_j / max(C_j, threshold_j)

    A reactant is a species the process consumes in the direction it runs: a
    negative stoichiometric coefficient for a forward rate (``r >= 0``), a
    positive one for a backward rate. The factor is 1 while every reactant is
    above its threshold (:func:`limiter_thresholds`), so a feasible state well
    away from zero is unchanged, and it falls linearly to 0 as a reactant does,
    so consumption cannot carry a state below zero. Scaling the whole process
    moves every species in it by the same factor, so each reaction stays
    balanced and every conserved quantity is conserved exactly. A process with
    no reactant (a source) and the species in ``positivity_excluded`` are never
    throttled. Smooth enough for AD (``maximum``/``minimum``).

    Parameters
    ----------
    model : CompiledModel
        A model with a positivity limiter.
    r : jnp.ndarray
        The process rates, shape ``(n_reactions,)``.
    stoich : jnp.ndarray
        The stoichiometry, shape ``(n_reactions, n_species)``.
    C : jnp.ndarray
        The state, shape ``(n_species,)``.

    Returns
    -------
    jnp.ndarray
        The factor on each rate, shape ``(n_reactions,)``.
    """
    depletion = jnp.minimum(at_least(C / jnp.maximum(C, limiter_thresholds(model)), 0.0), 1.0)
    if model.positivity_excluded:
        depletion = depletion.at[jnp.asarray(model.positivity_excluded)].set(1.0)
    consumed = jnp.where(r[:, None] >= 0.0, stoich < 0.0, stoich > 0.0)
    left = jnp.where(consumed, depletion[None, :], 1.0)
    factor = jnp.min(left, axis=1)
    # With two reactants gone, more of either one does not start the process: the
    # derivative by each is 0, where the minimum's gives each a share of the slope.
    several_gone = jnp.sum(left == 0.0, axis=1) > 1
    return jnp.where(several_gone, jax.lax.stop_gradient(factor), factor)


def limited_rates(model: CompiledModel, r, stoich, C) -> jnp.ndarray:
    """The process rates as the reaction term runs them, after the limiter.

    Parameters
    ----------
    model : CompiledModel
        The model the rates come from; one without a positivity limiter
        returns ``r`` unchanged.
    r : jnp.ndarray
        The process rates (:meth:`~aquakin.core.model.CompiledModel.rates`),
        shape ``(n_reactions,)``.
    stoich : jnp.ndarray
        The stoichiometry, shape ``(n_reactions, n_species)``.
    C : jnp.ndarray
        The state, shape ``(n_species,)``.

    Returns
    -------
    jnp.ndarray
        ``r`` times :func:`limiter_factor`, shape ``(n_reactions,)``.
    """
    if model.positivity_threshold is None:
        return r
    return r * limiter_factor(model, r, stoich, C)
