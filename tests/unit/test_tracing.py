"""``aquakin.core.tracing.is_traced``: concrete values are not traced, values
inside a JAX transformation are, and a container is not searched."""

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced


def test_concrete_values_are_not_traced():
    assert is_traced(jnp.ones(3)) is False
    assert is_traced(np.ones(3), 1.0, None) is False
    assert is_traced() is False


def test_values_inside_a_transformation_are_traced():
    seen = []

    def f(x, y):
        seen.append((is_traced(x), is_traced(y), is_traced(x, y)))
        return x * 2.0

    jax.jit(f, static_argnums=1)(jnp.asarray(1.0), 3)  # y is static: concrete
    jax.grad(f)(1.0, jnp.asarray(2.0))  # differentiates x only: y stays concrete
    jax.grad(f, argnums=(0, 1))(1.0, jnp.asarray(2.0))
    jax.vmap(lambda x: f(x, 1.0))(jnp.ones(2))
    assert seen == [
        (True, False, True),
        (True, False, True),
        (True, True, True),
        (True, False, True),
    ]


def test_a_container_is_not_searched():
    seen = []

    def f(x):
        seen.append((is_traced((x,)), is_traced(*jax.tree_util.tree_leaves((x,)))))
        return x

    jax.jit(f)(jnp.ones(2))
    assert seen == [(False, True)]
