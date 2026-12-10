"""``tests/tracer_leaks.py`` finds every tracer an object keeps, wherever it is kept."""

import functools

import jax
import jax.numpy as jnp
import pytest

from tests.tracer_leaks import held_tracers


class _Holder:
    """An object that keeps whatever it is given, the way a cache does."""

    def __init__(self):
        self.kept = None

    def method(self):
        return self.kept


class _Slotted:
    __slots__ = ("kept",)


def _leak(store):
    """Run ``store(x)`` inside a ``jax.jit`` trace, where ``x`` is a tracer."""

    def body(x):
        store(x)
        return x

    jax.jit(body)(jnp.ones(2))


def _holding(value):
    holder = _Holder()
    holder.kept = value
    return holder


def _closure_over(value):
    def inner():
        return value

    return inner


@pytest.mark.parametrize(
    ("keep", "path"),
    [
        (lambda h, x: setattr(h, "kept", x), "root.kept"),
        (lambda h, x: setattr(h, "kept", {"key": x}), "root.kept['key']"),
        (lambda h, x: setattr(h, "kept", [0, (1, x)]), "root.kept[1][1]"),
        # A tracer cannot be hashed, so it reaches a set or a dict key only
        # through an object that holds it.
        (lambda h, x: setattr(h, "kept", {_holding(x)}), "root.kept<set item>.kept"),
        (lambda h, x: setattr(h, "kept", {_holding(x): 1}), "root.kept<key>.kept"),
        (lambda h, x: setattr(h, "kept", _closure_over(x)), "root.kept<closure value>"),
        (lambda h, x: setattr(h, "kept", functools.partial(max, x)), "root.kept.args[0]"),
        (lambda h, x: setattr(h, "kept", lambda y=x: y), "root.kept<defaults>[0]"),
    ],
    ids=[
        "attribute",
        "dict",
        "nested-sequence",
        "set",
        "dict-key",
        "closure",
        "partial",
        "default",
    ],
)
def test_a_tracer_is_found_where_it_is_kept(keep, path):
    holder = _Holder()
    _leak(lambda x: keep(holder, x))
    assert held_tracers(holder) == [path]


def test_a_tracer_closed_over_by_a_jit_wrapped_function_is_found():
    """A cached ``jax.jit`` of a function that closes over a tracer: the case
    of the plant's cached solve. Which attribute of the wrapper the path runs
    through is JAX's internals; that it ends in the closure is ours."""
    holder = _Holder()
    _leak(lambda x: setattr(holder, "kept", jax.jit(_closure_over(x))))
    [path] = held_tracers(holder)
    assert path.startswith("root.kept.") and path.endswith("<closure value>")


def test_a_tracer_in_a_slot_or_behind_a_bound_method_is_found():
    slotted, holder, outer = _Slotted(), _Holder(), _Holder()
    _leak(lambda x: setattr(slotted, "kept", x))
    _leak(lambda x: setattr(holder, "kept", x))
    outer.kept = (slotted, holder.method)
    assert held_tracers(outer) == ["root.kept[0].kept", "root.kept[1].__self__.kept"]


def test_concrete_values_and_cycles_hold_no_tracer():
    """Concrete arrays (including ones computed under a finished trace and
    returned from it) are not tracers, and a reference cycle ends the walk."""
    holder = _Holder()
    holder.kept = {"array": jax.jit(lambda x: 2 * x)(jnp.ones(2)), "self": holder, "fn": jnp.sum}
    assert held_tracers(holder) == []
