"""Whether a value is being traced by JAX.

Code that may run inside ``jax.jit``, ``jax.grad`` or ``jax.vmap`` sometimes
needs to know whether a value is concrete before reading it with NumPy: a
check on a traced value cannot run, and a cache keyed on one would key on an
abstract value. :func:`is_traced` is the one place that question is answered, and
:func:`outside_trace` is where such a check then runs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from jax.core import Tracer, eval_context


def is_traced(*values: object) -> bool:
    """
    Whether any of ``values`` is a JAX tracer.

    Parameters
    ----------
    *values : object
        The values to check. Each is checked as given: a container is not
        searched (pass ``jax.tree_util.tree_leaves(tree)`` for that).

    Returns
    -------
    bool
        ``True`` when at least one value is a :class:`jax.core.Tracer`, that
        is, when it is abstract inside a transformation rather than a concrete
        array.

    Examples
    --------
    >>> import jax, jax.numpy as jnp
    >>> is_traced(jnp.ones(2))
    False
    >>> jax.jit(lambda x: jnp.asarray(is_traced(x)))(1.0).item()
    True
    """
    return any(isinstance(v, Tracer) for v in values)


@contextmanager
def outside_trace() -> Iterator[None]:
    """
    Compute with concrete values now, inside a caller's ``jax.jit`` too.

    JAX traces every operation there, one on constants as well. Within this context
    an operation gives a number, as outside ``jax.jit``. It takes concrete values
    only: ask :func:`is_traced` first.

    ``jax.ensure_compile_time_eval`` does more: it also folds the constants of every
    function traced within it. That runs the error branch of a unit's own
    ``equinox.error_if`` whether or not its condition holds, and compiles the same
    operation apart from the one outside. Where a value may be traced, use that.

    Examples
    --------
    >>> import jax, jax.numpy as jnp
    >>> def total(x):
    ...     with outside_trace():
    ...         two = float(jnp.ones(2).sum())
    ...     return two * x
    >>> jax.jit(total)(3.0).item()
    6.0
    """
    with eval_context():
        yield
