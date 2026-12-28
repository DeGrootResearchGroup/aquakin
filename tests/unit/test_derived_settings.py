"""How two settings are compared (``derived.same_value``) and copied (``derived.detach``)."""

import dataclasses
import functools
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant.derived import detach, same_value, snapshot


class Plain:
    def __init__(self, **attributes):
        self.__dict__.update(attributes)

    def law(self, t):
        return self.gain * t


@dataclasses.dataclass(frozen=True)
class Frozen:
    gain: object


def _closure(gain):
    return lambda t, offset=0.0: gain * t + offset


def _other(gain):
    return lambda t: gain + t


SAME = {
    "nan": (float("nan"), float("nan")),
    "numpy": (np.array([1.0, np.nan]), np.array([1.0, np.nan])),
    "integers": (np.array([1, 2]), np.array([1, 2])),
    "jax": (jnp.array([1.0]), jnp.array([1.0])),
    "dict": ({"a": [1.0, (2.0,)]}, {"a": [1.0, (2.0,)]}),
    "set": ({1, 2}, {2, 1}),
    "deque": (deque([np.array([1.0])]), deque([np.array([1.0])])),
    "function": (_closure(2.0), _closure(2.0)),
    "method": (Plain(gain=2.0).law, Plain(gain=2.0).law),
    "object": (Plain(gain=np.array([1.0])), Plain(gain=np.array([1.0]))),
    "frozen dataclass": (Frozen(np.array([1.0])), Frozen(np.array([1.0]))),
}
DIFFERENT = {
    "type": (1, 1.0),
    "numpy": (np.array([1.0]), np.array([2.0])),
    "shape": (np.array([1.0]), np.array([1.0, 1.0])),
    "dtype": (np.array([1.0]), np.array([1.0], dtype=np.float32)),
    "dict key": ({"a": 1.0}, {"b": 1.0}),
    "set": ({1, 2}, {1, 3}),
    "deque": (deque([1.0]), deque([2.0])),
    "list length": ([1.0], [1.0, 1.0]),
    "closed-over value": (_closure(2.0), _closure(3.0)),
    "code": (_closure(2.0), _other(2.0)),
    "method's object": (Plain(gain=2.0).law, Plain(gain=3.0).law),
    "object": (Plain(gain=2.0), Plain(gain=3.0)),
    "frozen dataclass": (Frozen(1.0), Frozen(2.0)),
    "nothing to compare": (functools.partial(_closure(1.0), 2.0), functools.partial(_closure(1.0), 2.0)),
}


@pytest.mark.parametrize(("a", "b"), SAME.values(), ids=SAME.keys())
def test_equal_values_built_separately_are_the_same(a, b):
    assert same_value(a, b)


@pytest.mark.parametrize(("a", "b"), DIFFERENT.values(), ids=DIFFERENT.keys())
def test_other_values_are_not(a, b):
    assert not same_value(a, b)


def test_objects_that_refer_to_themselves_are_compared():
    a, b, c = Plain(gain=1.0), Plain(gain=1.0), Plain(gain=2.0)
    for obj in (a, b, c):
        obj.me = obj
    assert same_value(a, b)
    assert not same_value(a, c)


def test_a_traced_value_is_the_same_only_as_itself():
    found = []

    def f(x):
        found.append((same_value(x, x), same_value(x, x + 0.0)))
        return x

    jax.make_jaxpr(f)(1.0)
    assert found == [(True, False)]


def test_a_plain_object_is_copied_with_what_it_holds():
    """And a change of it shows in its snapshot. Its functions and arrays that
    cannot be written to are shared, and so is an object it holds twice."""
    inner = Plain(gain=1.0)
    array = jnp.array([1.0])
    value = Plain(table={"k": [1.0]}, first=inner, second=inner, _hidden={"n": 1}, array=array, law=len)
    before = snapshot(value)
    out = detach(value)
    assert snapshot(value) == before
    value.table["k"][0] = 2.0
    assert snapshot(value) != before
    value._hidden["n"] = 2
    inner.gain = 3.0
    assert out.table == {"k": [1.0]}
    assert out._hidden == {"n": 1}
    assert out.first is out.second
    assert out.first.gain == 1.0
    assert out.array is array
    assert out.law is len


def test_a_jitted_function_is_shared_not_copied():
    f = jax.jit(lambda x: x)
    assert detach(f) is f
    assert snapshot(f) == snapshot(f)


def test_a_deque_is_copied_with_its_length_limit_and_what_it_holds():
    value = deque([[1.0], [2.0]], maxlen=2)
    out = detach(value)
    value[0].append(3.0)
    assert list(out) == [[1.0], [2.0]]
    assert out.maxlen == 2


def test_a_set_is_copied():
    value = {"SNH"}
    out = detach(value)
    value.add("SNO")
    assert out == {"SNH"}
