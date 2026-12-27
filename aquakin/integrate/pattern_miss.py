"""What the backward pass does about a sparsity pattern that missed an entry.

A backward step with a coloured Jacobian reads the Jacobian off a sparsity
pattern. A pattern that misses an entry gives a finite, wrong gradient. Each step
is therefore checked against one exact product that does not pass through the
pattern, and a step that disagrees is done again with the dense Jacobian
(``discrete_adjoint._EsdirkStages.sweep``). This module holds the record of such steps and the one warning a gradient gives.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

#: The share of a backward step's largest term by which its stage equations may
#: fail before the pattern of its Jacobian is taken to have missed an entry.
PATTERN_MISMATCH = 1e-9


class PatternMiss(NamedTuple):
    """The worst disagreement of one or more backward steps.

    ``size`` is the largest mismatch, ``state`` the index of the state whose
    influence it concerns, and ``steps`` how many steps were done again.
    """

    size: jnp.ndarray
    state: jnp.ndarray
    steps: jnp.ndarray

    @classmethod
    def none(cls, dtype) -> PatternMiss:
        return cls(jnp.zeros((), dtype), jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32))

    def worst(self, other: PatternMiss) -> PatternMiss:
        """The larger of two misses, with the steps of both. One that is not a
        number is the larger."""
        larger = ~(other.size <= self.size)
        return PatternMiss(
            jnp.where(larger, other.size, self.size),
            jnp.where(larger, other.state, self.state),
            self.steps + other.steps,
        )


@dataclass(frozen=True, eq=False)
class PatternedJacobian:
    """A Jacobian read off a sparsity pattern, with a product to check it by.

    ``build(f, y, v)`` gives the Jacobian of ``f`` at ``y`` and its exact product
    with ``v``. ``state_name(i)`` names entry ``i`` of the state.
    """

    build: Callable
    state_name: Callable[[int], str]

    def checked(self, f, y):
        """The Jacobian at ``y`` and, per row, by how much it fails to give the
        exact product with a trial direction, beside the size of the row's terms.

        """
        v = _trial_direction(y)
        J, product = self.build(f, y, v)
        return J, jnp.abs(J @ v - product), jnp.abs(J) @ jnp.abs(v) + jnp.abs(product)


def _trial_direction(y):
    """A direction to try a Jacobian at ``y`` along, each state's step the size of
    the state with a random sign and factor.

    The factors differ between the states: with equal ones, a missed column would go
    unseen where it was summed into another's. They are drawn from the bits of
    ``y``, whose last entry is the time in a plant, so another stage or step has
    others and two errors that cancel along one direction do not along the next,
    while the same solve always has the same ones.
    """
    bits = jax.lax.bitcast_convert_type(jnp.sum(y).astype(jnp.float64), jnp.uint32)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(0), bits[0]), bits[1])
    draw = jax.random.uniform(key, y.shape, y.dtype, -1.0, 1.0)
    return (draw + jnp.where(draw < 0, -0.5, 0.5)) * (jnp.abs(y) + 1.0)


def step_miss(kappa, off, terms) -> PatternMiss:
    """The miss of one stage: its rows' failures and terms, each weighted by the
    cotangent ``kappa`` that multiplies the row in the backward step."""
    weight = jnp.abs(kappa)
    failure, scale = weight * off, jnp.max(weight * terms)
    size = jnp.max(failure) / jnp.maximum(scale, jnp.finfo(scale.dtype).tiny)
    return PatternMiss(size, jnp.argmax(failure).astype(jnp.int32), jnp.zeros((), jnp.int32))


def report_miss(miss: PatternMiss, name: Callable[[int], str]) -> None:
    """Warn once, when the solve runs, if any backward step was done again.

    A loop of at most one pass, so that nothing leaves the compiled program when
    the pattern held; a ``cond`` would run the callback always under ``vmap``.
    """

    def warn(size, state, steps):
        for one, where, count in zip(np.ravel(size), np.ravel(state), np.ravel(steps), strict=True):
            if count:
                warnings.warn(_message(float(one), name(int(where)), int(count)), RuntimeWarning, 2)

    def once(_):
        jax.debug.callback(warn, *miss)
        return jnp.zeros_like(miss.steps)

    jax.lax.while_loop(lambda left: left > 0, once, miss.steps)


def _message(size, state, steps):
    return (
        f"The sparsity pattern of the reverse-mode gradient's Jacobian is wrong for what sets "
        f"{state}, in {steps} backward steps (mismatch up to {size:.1e}). Those steps "
        f"were done again with the dense Jacobian, so the gradient is right, but slower. This "
        f"is a fault in aquakin: please report it with the flowsheet."
    )
