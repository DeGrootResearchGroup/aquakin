"""State a plant unit derives from its settings, kept in step with them.

A unit's settings are public fields a user may edit in place after
construction (``tank.aeration = Aeration(kla=240)``,
``tank.conditions["T"] = 283.15``, ``sbr.phases[0] = ...``), and the plant
solves an edited unit as if it had been built that way. So a unit does not
build what it derives from a setting (the aeration vectors, the rate
condition arrays, a compiled control law, an SBR's phase arrays) once in its
``__post_init__``: it reads it through :func:`derived`, which rebuilds it,
checks included, whenever a :func:`snapshot` of the settings it comes from
differs from the one it was built from.

:func:`snapshot` is also the record :func:`~aquakin.plant.solve_cache.check_settings`
compares to drop a plant's compiled programs after such an edit.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import inspect
import types
import warnings
from collections import deque
from collections.abc import Callable
from typing import Any, TypeVar

import jax
import numpy as np

from aquakin.core.model import CompiledModel
from aquakin.core.tracing import is_traced

T = TypeVar("T")

# Plain values compared by value: equal settings are the same setting.
_VALUE_TYPES = (bool, int, float, complex, str, bytes, type(None))


class Same:
    """A snapshot leaf equal only to a snapshot of the very same object.

    Holding the reference keeps the object alive, so it cannot be replaced by a
    new object at its address; comparing by identity costs nothing, whatever the
    value (a large array, a model).
    """

    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __eq__(self, other):
        return isinstance(other, Same) and other.obj is self.obj


def snapshot(value, _within: tuple = ()) -> object:
    """A comparable record of ``value``.

    A dict, list, tuple, set or deque is recorded item by item, so an item set in
    place (``unit.conditions["T"] = 300``) is seen, and so is a setting object that is
    a mutable dataclass (a settling model, a translator, an influent), field by
    field; a number, string, ``None`` or bool by its value (and type); a numpy
    array that can be written to by a digest of its contents. An object of a
    user's own class that is not a dataclass is recorded by identity with its
    public attributes. Any other value (a model, a function, a frozen dataclass, an
    object with ``__slots__``, a read-only or JAX array, an array of Python objects)
    is recorded by identity (:class:`Same`), so one replaced by assignment is seen,
    whatever its type, and a change inside it is not.

    Parameters
    ----------
    value : object
        The setting.

    Returns
    -------
    object
        Equal to the snapshot of another value exactly when the two are the
        same setting.
    """
    if isinstance(value, _VALUE_TYPES):
        return (type(value), value)
    if any(value is outer for outer in _within):  # an object that refers back to its holder
        return Same(value)
    within = (*_within, value)
    if isinstance(value, dict):
        return (dict, tuple((k, snapshot(v, within)) for k, v in value.items()))
    if isinstance(value, (list, tuple, deque)):
        return (type(value), tuple(snapshot(v, within) for v in value))
    if isinstance(value, set):
        return (type(value), frozenset(value))
    if isinstance(value, np.ndarray) and value.flags.writeable and value.dtype != object:
        digest = hashlib.blake2b(np.ascontiguousarray(value).data).digest()
        return (np.ndarray, value.dtype.str, value.shape, digest)
    if _is_mutable_setting(value):
        return (type(value), snapshot(settings(value), within))
    if is_plain_object(value):
        return (type(value), Same(value), snapshot(settings(value), within))
    return Same(value)


def _is_mutable_setting(value: Any) -> bool:
    """Whether ``value`` is a dataclass instance whose fields can be assigned,
    other than a model (compiled once, and shared by every unit that uses it)."""
    return (
        dataclasses.is_dataclass(value)
        and not isinstance(value, (type, CompiledModel))
        and not type(value).__dataclass_params__.frozen  # type: ignore[attr-defined]  # set by @dataclass
    )


def is_plain_object(value: Any) -> bool:
    """Whether ``value`` is an instance of a Python class, not a dataclass, whose
    attributes can be assigned: a user's own translator, say.

    Not a model, a class, a module, a function, or an object called through C
    code (a jitted function), none of which is edited by its attributes; nor an
    array.
    """
    if not type(value).__dictoffset__ or dataclasses.is_dataclass(value):  # no ``__dict__``
        return False
    if isinstance(value, (type, types.ModuleType, CompiledModel, jax.Array, np.ndarray)):
        return False
    return not callable(value) or isinstance(type(value).__call__, types.FunctionType)


def detach(value: Any, _copies: dict | None = None) -> Any:
    """A copy of a setting that no edit of ``value`` reaches.

    The counterpart of :func:`snapshot`: what it sees changed in place is
    copied (a dict, list, tuple, set, deque, writable array, mutable dataclass or
    object of a user's own class, whatever they hold), and what it records by value
    or by identity alone is shared. So is an object Python cannot copy (an open file).

    Parameters
    ----------
    value : object
        The setting.

    Returns
    -------
    object
        A copy, or ``value`` itself. Its snapshot is equal, except that an object
        of a user's own class is another object.
    """
    copies = {} if _copies is None else _copies
    if id(value) in copies:
        return copies[id(value)]
    if isinstance(value, dict):
        out = copies[id(value)] = copy.copy(value)
        out.update({k: detach(v, copies) for k, v in value.items()})
        return out
    if type(value) in (list, tuple):
        return type(value)(detach(v, copies) for v in value)
    if isinstance(value, deque):
        return type(value)((detach(v, copies) for v in value), value.maxlen)
    if isinstance(value, set):
        return copy.copy(value)
    if isinstance(value, np.ndarray) and value.flags.writeable:
        return value.copy()
    if _is_mutable_setting(value):
        out = copies[id(value)] = copy.copy(value)
        names = type(value).__dataclass_fields__  # type: ignore[attr-defined]  # set by @dataclass
        out.__dict__.update({k: detach(v, copies) for k, v in vars(value).items() if k in names})
        return out
    if is_plain_object(value):
        try:
            out = copies[id(value)] = copy.copy(value)
        except TypeError:  # an open file, say
            return value
        out.__dict__.update({k: detach(v, copies) for k, v in vars(value).items()})
        return out
    return value


def same_value(a: Any, b: Any, _compared: frozenset = frozenset()) -> bool:
    """Whether two settings, built separately, hold the same value.

    Arrays are compared by their contents, containers item by item, objects by
    their type and attributes, and functions by their code and what they close
    over. Where nothing says that two values are equal (two traced values, a
    model and its copy) they count as different.

    Parameters
    ----------
    a, b : object
        The settings.

    Returns
    -------
    bool
    """
    if a is b or (id(a), id(b)) in _compared:
        return True
    if type(a) is not type(b):
        return False
    compared = _compared | {(id(a), id(b))}

    def same(x, y):
        return same_value(x, y, compared)

    if isinstance(a, (jax.Array, np.ndarray)):
        if is_traced(a) or is_traced(b) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        inexact = np.issubdtype(a.dtype, np.inexact)
        return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=bool(inexact)))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple, deque)):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, types.FunctionType):
        cells = [[c.cell_contents for c in f.__closure__ or ()] for f in (a, b)]
        return (
            a.__code__ == b.__code__
            and same(cells[0], cells[1])
            and same((a.__defaults__, a.__kwdefaults__), (b.__defaults__, b.__kwdefaults__))
        )
    if isinstance(a, types.MethodType):
        return a.__func__ is b.__func__ and same(a.__self__, b.__self__)
    if isinstance(a, _VALUE_TYPES):
        return a == b or (a != a and b != b)  # a NaN equals a NaN
    if is_plain_object(a) or (dataclasses.is_dataclass(a) and not isinstance(a, CompiledModel)):
        return same(vars(a), vars(b))
    return bool(a == b)


def settings(unit) -> dict:
    """The value of each field ``unit``'s constructor takes, by name, or of each
    public attribute it holds when it is not a dataclass.

    A name starting with an underscore is state the object's owner derives (the
    mask an SBR gives its settling model at each use), not a setting: comparing
    it would read every use as an edit.

    Parameters
    ----------
    unit : object
        A unit.

    Returns
    -------
    dict
        ``{name: value}``.
    """
    if not dataclasses.is_dataclass(unit):
        return {k: v for k, v in vars(unit).items() if not k.startswith("_")}
    return {
        f.name: getattr(unit, f.name)
        for f in dataclasses.fields(unit)
        if f.init and not f.name.startswith("_")
    }


def fields_snapshot(unit) -> object:
    """The :func:`snapshot` of ``unit``'s :func:`settings`.

    Parameters
    ----------
    unit : object
        A unit.

    Returns
    -------
    object
        Equal to the snapshot of a unit with the same settings.
    """
    return snapshot(settings(unit))


def builds_from_settings(unit: Any) -> bool:
    """Whether ``unit``'s constructor can be called with its :func:`settings` alone.

    Not for a unit that is not a dataclass, a subclass with a constructor of its
    own, or one that takes an ``InitVar`` with no default, which it does not keep.
    """
    if not dataclasses.is_dataclass(unit):
        return False
    given = {f.name for f in dataclasses.fields(unit) if f.init}
    taken = inspect.signature(type(unit)).parameters
    needed = {n for n, p in taken.items() if p.default is p.empty}
    return needed <= given <= taken.keys()


def check_constructible(unit: Any, changes: Callable[[], dict] = dict) -> None:
    """Refuse settings ``unit``'s constructor refuses, by building it with them.

    A setting assigned on a unit, or given as a plant parameter, skips the checks
    the constructor makes. This makes them again: it builds a copy, which is
    dropped. A unit that cannot be built from its settings
    (:func:`builds_from_settings`) is not checked.

    Parameters
    ----------
    unit : Any
        The unit, with its settings as they now are. It is not changed.
    changes : callable, optional
        Gives the settings to check in place of the unit's own, by field name; a
        setting object it builds is checked by its own constructor.

    Raises
    ------
    ValueError
        With the constructor's message, and the unit's name when it lacks it.
    """
    name = unit.name
    if not builds_from_settings(unit):
        return
    try:
        # Concrete also when the caller is inside a traced solve.
        with jax.ensure_compile_time_eval(), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the unit itself warned, or will when it is read
            dataclasses.replace(unit, **changes())  # type: ignore[type-var]  # an instance, not a class
    except ValueError as exc:
        if type(exc) is not ValueError or name in str(exc):
            raise
        raise ValueError(f"unit '{name}': {exc}") from exc


def public_attributes(unit) -> dict:
    """The public attributes a dataclass unit holds besides its :func:`settings`:
    what its class works out from them when it is built, or what was added since.
    A ``functools.cached_property`` is left out: it is worked out again.

    Parameters
    ----------
    unit : object
        A unit.

    Returns
    -------
    dict
        ``{name: value}``; empty for a unit that is not a dataclass, whose public
        attributes are all settings.
    """
    given = settings(unit)
    return {
        k: v
        for k, v in vars(unit).items()
        if not k.startswith("_") and k not in given and not is_cached_property(unit, k)
    }


def is_cached_property(unit, name: str) -> bool:
    """Whether ``unit.name`` is the kept value of a ``functools.cached_property``."""
    return isinstance(inspect.getattr_static(type(unit), name, None), functools.cached_property)


def unit_snapshot(unit) -> tuple:
    """The snapshot of a unit: the unit itself (by identity), each field its
    constructor takes (:func:`fields_snapshot`) and its other public attributes.

    The private state a unit derives from them (a clock factor set by
    ``set_time_unit``, its :func:`derived` state) is left out: it follows them.

    Parameters
    ----------
    unit : object
        A unit.

    Returns
    -------
    tuple
        Equal to the snapshot of the same unit with the same settings and
        public attributes.
    """
    return (Same(unit), fields_snapshot(unit), snapshot(public_attributes(unit)))


def derived(owner, slot: str, source, build: Callable[[], T]) -> T:
    """``build()``, rebuilt only when ``source`` changes.

    The result is kept on ``owner`` under ``slot`` with the :func:`snapshot`
    of ``source`` it was built from, and returned while ``source`` is the same;
    a different ``source`` (a setting edited in place) builds it afresh. An
    exception from ``build`` stores nothing, so a refused edit is refused again
    at every read.

    Parameters
    ----------
    owner : object
        The unit holding the derived state.
    slot : str
        The private attribute it is kept under.
    source : object
        The settings it is derived from.
    build : callable
        Builds it from the live settings.

    Returns
    -------
    object
        What ``build`` returned for the current ``source``.
    """
    key = snapshot(source)
    cached = owner.__dict__.get(slot)
    if cached is None or cached[0] != key:
        # Settings are concrete, so what is built from them is too, even when
        # the first read after an edit comes inside a traced solve: staged, it
        # would be a tracer kept beyond the trace that made it.
        with jax.ensure_compile_time_eval():
            cached = (key, build())
        owner.__dict__[slot] = cached
    return cached[1]
