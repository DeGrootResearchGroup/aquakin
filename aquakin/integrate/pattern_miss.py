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
#: Round-off beyond ``ROUND_OFF`` was at most 1.1e-13 of them (storm BSM2).
PATTERN_MISMATCH = 1e-11

#: The share of the gross rates that the round-off of an exact product can reach.
#: Round-off was at most 9e-15 of them in BSM1, BSM2 and A2O with each state as the
#: output; the smallest missed entry tried, beside an exchange at 1e10 per day, 3e-11.
ROUND_OFF = 1e-12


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
    """A Jacobian read off a sparsity pattern, which the backward pass checks.

    ``build(f, y)`` gives the Jacobian of ``f`` at ``y``, and ``state_name(i)``
    names entry ``i`` of the state.
    """

    build: Callable
    state_name: Callable[[int], str]

    def __call__(self, f, y):
        return self.build(f, y)


def step_miss(Ys, Fs, Js, kappas, exacts) -> PatternMiss:
    """How far the Jacobians ``Js`` of a step's stages ``Ys`` are from giving
    ``exacts``, the exact products of their transposes with the stages' cotangents
    ``kappas``. ``Fs`` are the rates at the stages.

    Each stage's ``kappa`` solves an equation in which the Jacobian appears only in
    this product. So where the two agree, the stage is right whatever the Jacobian
    is. Each state is held to the size of its own terms in the product, so the units
    and sizes of the states do not matter. Its cotangent is not among them: a large
    one can cancel in the parameters' share (a sum that a reaction conserves), where
    what is missed then counts.

    Where a state has no influence (a saturated controller's integral), ``exacts``
    is the round-off of terms that cancel. That is as large as the rates allow: the
    gross rate of each row, its cotangent and a relative change of the state.
    ``ROUND_OFF`` of it is taken off.
    """
    weights = jnp.abs(kappas)
    off = jnp.abs(jnp.einsum("sij,si->sj", Js, kappas) - exacts)
    terms = jnp.einsum("sij,si->sj", jnp.abs(Js), weights) + jnp.abs(exacts)
    gross = jnp.einsum("sij,sj->si", jnp.abs(Js), jnp.abs(Ys)) + jnp.abs(Fs)
    rounded = ROUND_OFF * (weights * gross).sum(1, keepdims=True) / (jnp.abs(Ys) + 1.0)
    share = jnp.maximum(off - rounded, 0.0) / jnp.where(terms > 0, terms, 1.0)
    share = jax.lax.stop_gradient(share.max(0))
    state = jnp.argmax(share).astype(jnp.int32)
    return PatternMiss(share[state], state, jnp.zeros((), jnp.int32))


def repaired(lam, swept, again: Callable):
    """``swept``, the results of the backward step from the cotangent ``lam`` with its
    :class:`PatternMiss` last, or
    those of ``again()``, which gives all but the miss, where that is past
    ``PATTERN_MISMATCH``.

    A gradient can be infinite or not a number for reasons of its own (a loss that
    is, at a trial point of a fit). Where ``lam`` already is, there is nothing to
    repair, and where the dense Jacobian gives the same, the pattern is not at fault.

    The condition is on the whole batch under a ``vmap``, which would otherwise
    run ``again`` for every step. It is not a loop, so that a gradient can itself
    be differentiated, and is checkpointed, so that this does not store what every
    step's dense Jacobians would need.
    """
    miss = swept[-1]
    # Written so that a mismatch that is not a number counts as one.
    missed = ~(miss.size <= PATTERN_MISMATCH) & jnp.isfinite(lam).all()

    def redo():
        new = again()
        finite = jnp.isfinite(new[0]).all()
        new = (*new, miss._replace(steps=finite.astype(miss.steps.dtype)))
        return jax.tree.map(lambda a, b: jnp.where(missed, a, b), new, swept)

    return jax.lax.cond(eqxi.unvmap_any(missed), jax.checkpoint(redo), lambda: swept)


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
        f"The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of "
        f"{state}. The backward steps it affects were done again with the dense Jacobian, which "
        f"corrects the gradient but is slower. To check it, take the gradient with "
        f"IntegratorConfig(colored_jacobian=False). This is a fault in aquakin: please report it "
        f"with the flowsheet."
    )
