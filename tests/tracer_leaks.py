"""Find the JAX tracers a long-lived object still holds after a trace has ended.

A tracer is the placeholder JAX runs a function on while it compiles or
differentiates it; it means something only inside that one trace. An object
that keeps a cache (a ``Plant``, a reactor) must not store one: a value built
while a trace is active (``jnp.asarray`` of a plain number included) is a
tracer, and a cached function that closes over it carries it into every later
trace, where it fails with an unrelated-looking XLA error (an argument-count
mismatch) far from the line that stored it.

:func:`held_tracers` walks everything reachable from an object -- instance
attributes and slots, dicts, lists, tuples and sets, ``functools.partial``
objects, and the closure cells, defaults and ``__wrapped__`` target of a
function or ``jax.jit`` wrapper -- and lists the path to every tracer.
"""

import functools
import types

import jax

from aquakin.core.tracing import is_traced

#: Leaves the walk does not enter: they hold no reference to a tracer.
_ATOMS = (str, bytes, int, float, complex, bool, type(None), types.ModuleType, type, jax.Array)


def _children(obj):
    """``(label, child)`` pairs for what ``obj`` references that could hold a tracer."""
    if isinstance(obj, dict):
        return [(f"[{k!r}]", v) for k, v in obj.items()] + [("<key>", k) for k in obj]
    if isinstance(obj, (list, tuple)):
        return [(f"[{i}]", v) for i, v in enumerate(obj)]
    if isinstance(obj, (set, frozenset)):
        return [("<set item>", v) for v in obj]
    if isinstance(obj, functools.partial):
        return [(".func", obj.func), (".args", obj.args), (".keywords", obj.keywords)]
    if isinstance(obj, types.MethodType):
        return [(".__func__", obj.__func__), (".__self__", obj.__self__)]
    found = []
    if isinstance(obj, types.FunctionType):
        names = obj.__code__.co_freevars
        cells = obj.__closure__ or ()
        found += [
            (f"<closure {n}>", c.cell_contents)
            for n, c in zip(names, cells, strict=True)
            if _filled(c)
        ]
        found += [("<defaults>", obj.__defaults__), ("<kwdefaults>", obj.__kwdefaults__)]
    wrapped = getattr(obj, "__wrapped__", None)
    if wrapped is not None:
        found.append((".__wrapped__", wrapped))
    if not isinstance(obj, types.FunctionType):
        found += [(f".{k}", v) for k, v in getattr(obj, "__dict__", {}).items()]
        for cls in type(obj).__mro__:
            for slot in getattr(cls, "__slots__", ()):
                if isinstance(slot, str) and hasattr(obj, slot):
                    found.append((f".{slot}", getattr(obj, slot)))
    return found


def _filled(cell):
    try:
        cell.cell_contents  # noqa: B018 -- an empty cell raises on read
    except ValueError:
        return False
    return True


def held_tracers(root, name="root"):
    """
    The paths, from ``root``, of every JAX tracer it still references.

    Parameters
    ----------
    root : object
        The object to search, typically a ``Plant`` after a traced call.
    name : str
        The label the paths start with.

    Returns
    -------
    list of str
        One path per tracer found (``"plant._solve_cache[key]<closure t0>"``),
        empty when ``root`` holds none.
    """
    found, seen, stack = [], set(), [(name, root)]
    while stack:
        path, obj = stack.pop()
        if is_traced(obj):
            found.append(path)
            continue
        if isinstance(obj, _ATOMS) or id(obj) in seen:
            continue
        seen.add(id(obj))
        stack.extend((path + label, child) for label, child in _children(obj))
    return sorted(found)
