"""Whether an expression jumps where one of its ``floor`` or ``mod`` calls does.

``floor`` and ``mod`` jump, and a named constant read in an argument of one (the
period ``P`` of ``mod(t, P)``) sets when. The derivative of a solve by such a
constant leaves out the jump that moves with it, so it is wrong -- unless the
expression around the call takes the same value on both sides, as
``sin(2*pi*mod(t, P)/P)`` does, and then nothing jumps and it is right.

:func:`jump_constants` tells the two apart by evaluating the whole expression
with one call held at its value just before its jump, then just after, at many
times and values of the constants. It is a sample, not a proof: a jump that shows
only in a very narrow range of them can be missed. It errs the other way for two
calls that jump together and cancel (``floor(t/P)*P + mod(t, P)``, which is
``t``): each is held on its own, so the expression counts as jumping.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

#: The sides of a jump, for ``build(call, side)``: just before it, just after it.
BEFORE, AFTER = "before", "after"

#: How many times and values of the constants the expression is evaluated at.
_SAMPLES = 10_000
#: Each constant is drawn from its value divided by this to its value times this,
#: on its own, so that two constants that happen to be equal (``mod(t, P)*(P - R)``)
#: or a value that hides a jump (``mod(t, P)*(P - 3)`` at 3) hide nothing.
_SPREAD = 30.0
#: The times drawn, as powers of ten, on the expression's own clock.
_DECADES = (-2.0, 4.0)
#: The sides agree when they differ by less than this share of the expression's
#: own size: above rounding, such as ``sin(2*pi)`` against ``sin(0)``.
_RTOL = 1e-7


def one_side(name: str, side: str) -> Callable:
    """``floor`` or ``mod`` held on one side of its jump.

    Parameters
    ----------
    name : str
        ``"floor"`` or ``"mod"``.
    side : str
        :data:`BEFORE` or :data:`AFTER`.

    Returns
    -------
    callable
        Takes the function's arguments. ``mod(a, b)`` is ``b`` before its jump
        and 0 after it; ``floor(a)`` is ``n - 1`` and ``n``, for the whole
        number ``n`` nearest ``a``.
    """
    after = side == AFTER
    if name == "mod":
        return lambda a, b: jnp.zeros_like(a * b) if after else b + jnp.zeros_like(a)
    return lambda a: jnp.round(a) - (0.0 if after else 1.0)


class Draws:
    """Random values to evaluate an expression at, the same in every run."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def times(self) -> jnp.ndarray:
        """Times on the expression's clock, shape ``(n,)``."""
        return jnp.asarray(10.0 ** self._rng.uniform(*_DECADES, _SAMPLES))

    def around(self, value: float = 1.0) -> jnp.ndarray:
        """Values of ``value``'s sign and rough size (of about 1 for 0), ``(n,)``."""
        size = float(value) or 1.0
        return jnp.asarray(size * _SPREAD ** self._rng.uniform(-1.0, 1.0, _SAMPLES))


def jump_constants(
    calls: Sequence[frozenset[str]], build: Callable, sample: Callable[[Draws], object]
) -> frozenset[str]:
    """The named constants that set where an expression jumps by a ``floor`` or ``mod``.

    Parameters
    ----------
    calls : sequence of frozenset of str
        The constants each ``floor`` or ``mod`` call reads in its arguments, in
        the order the calls are read.
    build : callable
        ``build(call, side)`` gives the expression with that call (its place in
        ``calls``) held on a side; ``build(None, side)`` the expression itself.
    sample : callable
        ``sample(draws)`` gives what the expression is evaluated on, each value it
        reads an array drawn from :class:`Draws`.

    Returns
    -------
    frozenset of str
        Those of each call whose two sides give the expression different values,
        or a value that is not finite: what cannot be told apart counts as a jump.
    """
    if not any(calls):
        return frozenset()
    jumping: set[str] = set()
    with jax.ensure_compile_time_eval():
        inputs = sample(Draws())
        value = np.asarray(build(None, AFTER)(inputs))
        for i, constants in enumerate(calls):
            if not constants:
                continue
            before = np.asarray(build(i, BEFORE)(inputs))
            after = np.asarray(build(i, AFTER)(inputs))
            size = np.maximum(np.abs(value), np.maximum(np.abs(before), np.abs(after)))
            # A comparison with nan is False, so a value that is not finite is a jump.
            with np.errstate(invalid="ignore"):
                same = np.isfinite(size) & (np.abs(before - after) <= _RTOL * size)
            if not np.all(same):
                jumping |= constants
    return frozenset(jumping)
