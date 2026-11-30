"""Whether a value is being traced by JAX.

Code that may run inside ``jax.jit``, ``jax.grad`` or ``jax.vmap`` sometimes
needs to know whether a value is concrete before reading it with NumPy: a
check on a traced value cannot run, and a cache keyed on one would key on an
abstract value. :func:`is_traced` is the one place that question is answered.
"""

from __future__ import annotations

from jax.core import Tracer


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
