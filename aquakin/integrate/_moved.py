"""Errors that say where an argument went when it moved into a config value.

Python's own error for an argument a function no longer takes says only that it
is unexpected. The decorators here name the call to write instead.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterable
from typing import TypeVar

from aquakin.integrate._config import SolverSettings

_F = TypeVar("_F", bound=Callable)


def _refuse_moved(
    function: _F, keywords: Iterable[str], advice: Callable[[list[str]], str], name: str | None
) -> _F:
    """``function``, raising ``TypeError`` with ``advice(given)`` when any of
    ``keywords`` is given. ``name`` is what users call it, by default its own
    name, or its class's for an ``__init__``."""
    moved = tuple(keywords)

    @functools.wraps(function)
    def checked(*args, **kwargs):
        given = [keyword for keyword in moved if keyword in kwargs]
        if given:
            called = name or (
                type(args[0]).__name__ if function.__name__ == "__init__" else function.__name__
            )
            raise TypeError(f"{called}() {advice(given)}")
        return function(*args, **kwargs)

    return checked  # type: ignore[return-value]  # wraps() keeps function's signature


def names_moved_settings(build: _F) -> _F:
    """Decorate a function that takes ``settings=`` to name it in the error for
    a solver setting given on its own.

    Up to aquakin 0.4.0 each reactor took ``rtol``, ``atol``, ``integrator``
    and ``diff`` directly.

    Parameters
    ----------
    build : callable
        A reactor's ``__init__``, or a function that builds one.

    Returns
    -------
    callable
        ``build``, with its signature. It raises ``TypeError`` when a field of
        :class:`SolverSettings` is given as a keyword of its own.
    """

    def advice(given: list[str]) -> str:
        example = ", ".join(f"{setting}=..." for setting in given)
        return (
            f"takes {', '.join(given)} in settings=SolverSettings(...): "
            f"pass settings=aquakin.SolverSettings({example})."
        )

    return _refuse_moved(build, [f.name for f in dataclasses.fields(SolverSettings)], advice, None)


def names_moved_use_priors(name: str) -> Callable[[_F], _F]:
    """Decorate a function that takes ``priors=`` to name it in the error for
    ``use_priors=``, which it took up to aquakin 0.4.0.

    Parameters
    ----------
    name : str
        What users call the function, such as ``"Plant.calibrate"``.

    Returns
    -------
    callable
        The decorator. The function it returns keeps its signature, and raises
        ``TypeError`` when ``use_priors`` is given.
    """

    def advice(given: list[str]) -> str:
        return (
            "takes use_priors in priors=: pass priors=None for no priors, or "
            "priors=aquakin.PriorConfig() for the model's own "
            "(PriorConfig(extra={name: (mean, std)}, use_model=False) for only yours)."
        )

    return lambda function: _refuse_moved(function, ["use_priors"], advice, name)
