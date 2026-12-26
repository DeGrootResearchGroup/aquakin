"""Watch the lean solver's loop from a probe, without copying its signatures.

The probes ``probe_newton_drift.py``, ``probe_settler_accuracy.py`` and
``probe_step_rejections.py`` record what the lean loop of
``aquakin.integrate.forward_solve`` does inside a compiled solve: each attempted
step, each stage solve, each error norm. The package offers no public hook for
that, so they replace private functions of the module before the first solve
compiles. A wrapper written as ``def wrapped(attempt, z0, t0, t1, t_eval,
control)`` breaks the day the function gains a parameter (``_integrate`` gained
``step_ts``, and both step probes failed with an unexpected keyword).

These wrappers bind the call to the wrapped function's own signature and pass
every argument through, so an added parameter changes nothing. What a probe
reads, it names: a parameter it names that the function no longer has fails
when the hook is installed, with the names the function does have, rather than
deep inside a trace.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import _checkout  # noqa: F401 -- puts this checkout first on sys.path

import aquakin.integrate.forward_solve as forward_solve


def _signature(name: str, needs: tuple[str, ...]) -> tuple[Callable, inspect.Signature]:
    """The current ``forward_solve.<name>`` and its signature, which must have ``needs``."""
    real = getattr(forward_solve, name)
    signature = inspect.signature(real)
    missing = [n for n in needs if n not in signature.parameters]
    if missing:
        raise TypeError(
            f"forward_solve.{name} has no parameter {', '.join(missing)}; "
            f"its parameters are {', '.join(signature.parameters)}: update the probe"
        )
    return real, signature


def _required(observer: Callable) -> tuple[str, ...]:
    """The names ``observer`` must be given (its keyword parameters without defaults)."""
    return tuple(
        p.name
        for p in inspect.signature(observer).parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.default is p.empty
    )


def observe_attempts(observer: Callable) -> None:
    """Call ``observer(t, h, attempt)`` on every step the lean loop attempts.

    ``attempt`` is the step's ``_Attempt`` (its ``en``, ``rate``, ``conv``...);
    the observer runs inside the trace, so it reports through
    ``jax.debug.callback``. Install it before the first solve compiles.
    """
    real, signature = _signature("_integrate", ("attempt",))

    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        attempt = bound.arguments["attempt"]

        def observed(t, z, h, *rest):
            a = attempt(t, z, h, *rest)
            observer(t, h, a)
            return a

        bound.arguments["attempt"] = observed
        return real(*bound.args, **bound.kwargs)

    forward_solve._integrate = wrapped


def observe_calls(name: str, observer: Callable) -> None:
    """Call ``observer(result, **arguments)`` after every call of ``forward_solve.<name>``.

    The observer names the arguments it reads as keyword parameters (and takes
    ``**_`` for the rest); ``result`` is what the call returned. It runs inside
    the trace, so it reports through ``jax.debug.callback``. Install it before
    the first solve compiles.
    """
    real, signature = _signature(name, _required(observer)[1:])

    def wrapped(*args, **kwargs):
        result = real(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        observer(result, **bound.arguments)
        return result

    setattr(forward_solve, name, wrapped)
