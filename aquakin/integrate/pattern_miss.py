"""What the backward pass does about a sparsity pattern that missed an entry.

A backward step with a coloured Jacobian reads the Jacobian off a sparsity
pattern. A pattern that misses an entry gives a finite, wrong gradient. Each step
is therefore compared with the exact transposed product, and a step that disagrees
is done again with the dense Jacobian (``discrete_adjoint._EsdirkStages.sweep``).
This module holds the record of such steps and the one warning a gradient gives.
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
PATTERN_MISMATCH = 1e-5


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
    """A Jacobian builder ``(f, y) -> J`` that reads ``J`` off a sparsity pattern.

    ``state_name(i)`` names entry ``i`` of the state it is built for.
    """

    build: Callable
    state_name: Callable[[int], str]

    def __call__(self, f, y):
        return self.build(f, y)


def report_miss(miss: PatternMiss, builder) -> None:
    """Warn once, when the solve runs, if any backward step was done again.

    A loop of at most one pass, so that nothing leaves the compiled program when
    the pattern held; a ``cond`` would run the callback always under ``vmap``.
    """
    name = getattr(builder, "state_name", str)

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
        f"The sparsity pattern of the reverse-mode gradient's Jacobian is wrong for the effect of "
        f"{state}, in {steps} backward steps (mismatch up to {size:.1e}). Those steps "
        f"were done again with the dense Jacobian, so the gradient is right, but slower. This "
        f"is a fault in aquakin: please report it with the flowsheet."
    )
