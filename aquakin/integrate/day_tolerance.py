"""The default tolerance of a steady state, stated per day whatever the clock.

A steady state is judged by how fast a state still changes, relative to its size, so
its tolerance is a rate and has the unit 1/time. The same number is 86 400 times looser on a
clock in seconds than on one in days, and there it accepts states that slow organisms are
still changing. A default is therefore a :class:`PerDay`, which :func:`rate_on_clock` puts on
the clock of the plant or the model; a number a caller passes is on that clock already.
"""

from __future__ import annotations

from typing import Any

from aquakin.integrate._solver import native_units_per_day


class PerDay(float):
    """The default of a function's rate argument, per day whatever the clock.

    Written as ``PerDay(1e-6)`` in the signature, so that ``help`` states the default with
    its unit. A number a caller passes is a plain number, on the clock itself;
    :func:`rate_on_clock` tells the two apart.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return f"PerDay({float(self):g})"


def rate_on_clock(rate: Any, time_unit: str | None) -> Any:
    """``rate`` per ``time_unit``: converted if it is a :class:`PerDay` default, else as given.

    Parameters
    ----------
    rate : float or jnp.ndarray
        A :class:`PerDay`, or a rate already per ``time_unit``.
    time_unit : str or None
        The clock. ``None`` has no day to convert to, and is read as days.

    Returns
    -------
    float or jnp.ndarray
        ``PerDay(1e-6)`` is ``1e-6`` on a clock in days, the same number bit for bit, and
        ``1e-6 / 24`` on one in hours.
    """
    return float(rate) / native_units_per_day(time_unit) if isinstance(rate, PerDay) else rate
