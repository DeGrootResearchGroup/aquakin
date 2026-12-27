"""What the backward pass does about a sparsity pattern that missed an entry.

A backward step with a coloured Jacobian reads the Jacobian off a sparsity
pattern. A pattern that misses an entry gives a finite, wrong gradient. Each step
is therefore checked against exact products that do not pass through the pattern,
and a step that disagrees is done again with the dense Jacobian
(``discrete_adjoint._EsdirkStages.sweep``). This module holds the check, the
record of such steps and the one warning a gradient gives.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import numpy as np

#: The share of a state's own terms by which a backward stage may fail its
#: equation before the pattern of its Jacobian is taken to have missed an entry.
PATTERN_MISMATCH = 1e-9


class PatternMiss(NamedTuple):
    """The worst disagreement of one or more backward steps.

    ``size`` is the largest mismatch, ``state`` the index of the state whose rate
    lacks the entry, and ``steps`` how many steps were done again.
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
    """A Jacobian read off a sparsity pattern, which the backward pass checks.

    ``build(f, y)`` gives the Jacobian of ``f`` at ``y``, and ``state_name(i)``
    names entry ``i`` of the state.
    """

    build: Callable
    state_name: Callable[[int], str]

    def __call__(self, f, y):
        return self.build(f, y)


def step_miss(f, Ys, Js, kappas, exacts) -> PatternMiss:
    """Whether the Jacobians ``Js`` of a step's stages lack an entry that its
    cotangents use, and in which row.

    Each stage's ``kappa`` solves an equation in which the Jacobian appears only in
    the product of its transpose with ``kappa``. So where that agrees with
    ``exact``, the same product taken without the pattern, the stage is right
    whatever the Jacobian is. Each state is held to the size of its own terms in
    that product, so the units and sizes of the states do not matter. Its cotangent
    is not among them: a large one can cancel in the parameters' share (a sum that a
    reaction conserves), where what is missed then counts.

    Where a state has no influence (a saturated controller's integral), ``exact`` is
    the round-off of terms that cancel, and disagrees with a true zero. So the
    states that disagree only raise a suspicion, and one forward product along them
    decides: it gives a true zero as zero. Each is stepped by the inverse of its
    terms, so none hides another, times a factor of its own, so that two equal and
    opposite entries do not cancel.
    """
    Ys, Js, kappas, exacts = jax.lax.stop_gradient((Ys, Js, kappas, exacts))
    weights = jnp.abs(kappas)
    off = jnp.abs(jnp.einsum("sij,si->sj", Js, kappas) - exacts)
    terms = jnp.einsum("sij,si->sj", jnp.abs(Js), weights) + jnp.abs(exacts)
    # Written so that a disagreement that is not a number counts as one.
    suspect = ~(off <= PATTERN_MISMATCH * terms)

    def confirm():
        factors = np.random.default_rng(0).uniform(1.0, 2.0, Ys.shape[1])
        steps = jnp.where(suspect, factors / jnp.maximum(terms, 1e-200), 0.0)
        along = jax.vmap(lambda y, v: jax.jvp(f, (y,), (v,))[1])(Ys, steps)
        lacking = weights * jnp.abs(jnp.einsum("sij,sj->si", Js, steps) - along)
        return jax.lax.stop_gradient(lacking.max(0))

    lacking = jax.lax.cond(
        eqxi.unvmap_any(suspect), confirm, lambda: jnp.zeros(Ys.shape[1], Ys.dtype)
    )
    row = jnp.argmax(lacking).astype(jnp.int32)
    return PatternMiss(lacking[row], row, jnp.zeros((), jnp.int32))


def repaired(swept, again: Callable):
    """``swept``, a backward step's results with its :class:`PatternMiss` last, or
    those of ``again()`` where the miss is past ``PATTERN_MISMATCH``.

    The condition is on the whole batch under a ``vmap``, which would otherwise
    run ``again`` for every step. It is not a loop, so that a gradient can itself
    be differentiated.
    """
    miss = swept[-1]
    # Written so that a mismatch that is not a number counts as one.
    missed = ~(miss.size <= PATTERN_MISMATCH)

    def redo():
        new = (*again()[:-1], miss._replace(steps=jnp.ones_like(miss.steps)))
        return jax.tree.map(lambda a, b: jnp.where(missed, a, b), new, swept)

    return jax.lax.cond(eqxi.unvmap_any(missed), redo, lambda: swept)


def report_miss(miss: PatternMiss, name: Callable[[int], str]) -> None:
    """Warn once, when the solve runs, if any backward step was done again.

    Nothing leaves the compiled program when the pattern held, in a batch either.
    """

    def warn(state, steps):
        for where, count in zip(np.ravel(state), np.ravel(steps), strict=True):
            if count:
                warnings.warn(_message(name(int(where))), RuntimeWarning, 2)

    jax.lax.cond(
        eqxi.unvmap_any(miss.steps > 0),
        lambda: jax.debug.callback(warn, miss.state, miss.steps),
        lambda: None,
    )


def _message(state):
    """The warning, without a number that would make each gradient of a fit give
    another one."""
    return (
        f"The sparsity pattern of the reverse-mode gradient's Jacobian is wrong for what sets "
        f"{state}. The backward steps it affects were done again with the dense Jacobian, which "
        f"corrects the gradient but is slower. To check it, take the gradient with "
        f"IntegratorConfig(colored_jacobian=False). This is a fault in aquakin: please report it "
        f"with the flowsheet."
    )
