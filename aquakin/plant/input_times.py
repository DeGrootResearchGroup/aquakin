"""When a plant's inputs change: the samples of its records and the switches of its
expressions of time. A dynamic solve steps onto them, and the check of the coloured
Jacobian looks between them."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.integrate._solver import SampledCallable
from aquakin.plant.flow_setpoint import influent_constant_values
from aquakin.plant.influent import InfluentExpression, InfluentSeries, _varies_in_time
from aquakin.plant.units import (
    RepeatingSetpointUnit,
    SampledInputUnit,
    SwitchingSetpointUnit,
)


def input_sample_times(self) -> jnp.ndarray | None:
    """The sample times of the plant's time-varying records.

    Those are the influent records and the records units read
    (:class:`~aquakin.plant.units.SampledInputUnit`: a played-back signal, a
    sensor's noise). Each is interpolated linearly between its samples, and the
    step controller sees it only at a step's stages: once the plant is quiet
    one step can span a short feature of a record (a pulse, a storm peak) with
    no stage inside it, see an error estimate of zero and be accepted. Every
    dynamic solve therefore ends a step on each of these times
    (:func:`sampled_rhs`). An influent record whose samples are all equal, or
    one that is traced (its times cannot be read), adds none.

    Returns
    -------
    jnp.ndarray or None
        The distinct sample times, ascending, on the plant's clock; ``None``
        when no record varies.
    """
    times = [
        np.asarray(series.t)
        for series in self.influents.values()
        if isinstance(series, InfluentSeries)
        and not is_traced(series.t)
        and _varies_in_time(series)
    ]
    for unit in self.units.values():
        if isinstance(unit, SampledInputUnit):
            unit_times = unit.input_sample_times()
            if unit_times is not None:
                times.append(np.asarray(unit_times))
    return jnp.asarray(np.unique(np.concatenate(times))) if times else None


def switch_times(self, params) -> list[jnp.ndarray]:
    """Where the plant's expressions of time switch, read at ``params``.

    The ``step`` calls of each patterned influent
    (:meth:`~aquakin.plant.influent.InfluentExpression.switch_times`) and of
    each unit's setpoints written as expressions
    (:class:`~aquakin.plant.units.SwitchingSetpointUnit`), their named
    constants read from ``params`` as the right-hand side reads them, so a
    switch a parameter moves is found where the solve puts it, traced or not.
    A ``step`` whose argument is affine in ``t`` is here; one over ``mod`` or
    ``floor`` is in :func:`repeating_switches`, and one such as ``step(sin(t))``
    is not located, which the plant warns of (:mod:`aquakin.plant.unlocated_switches`).

    Parameters
    ----------
    params : jnp.ndarray
        The plant's parameter vector, possibly traced.

    Returns
    -------
    list of jnp.ndarray
        One array of times per source that has any, on the plant's clock.
    """
    times = [
        series.switch_times(influent_constant_values(self, name, params))
        for name, series in self.influents.items()
        if isinstance(series, InfluentExpression)
    ]
    times += [
        unit.setpoint_switch_times(self._params_for_unit(name, params))
        for name, unit in self.units.items()
        if isinstance(unit, SwitchingSetpointUnit)
    ]
    return [t for t in times if t.shape[0]]


def repeating_switches(self, params) -> list[jnp.ndarray]:
    """The switches of the plant's expressions of time that repeat
    (``step(c - mod(t, P))``), from the sources and at the values that
    :func:`switch_times` reads: one ``(n, 2)`` array per source that has any,
    each row a time and a period on the plant's clock."""
    rows = [
        series.repeating_switches(influent_constant_values(self, name, params))
        for name, series in self.influents.items()
        if isinstance(series, InfluentExpression)
    ]
    rows += [
        unit.setpoint_repeating_switches(self._params_for_unit(name, params))
        for name, unit in self.units.items()
        if isinstance(unit, RepeatingSetpointUnit)
    ]
    return [r for r in rows if r.shape[0]]


def sampled_rhs(self, rhs: Callable, params) -> Callable:
    """The plant right-hand side ``rhs`` marked with the times it must step onto.

    Every route of a dynamic solve integrates this, so a step ends on every
    sample of a time-varying record (:func:`input_sample_times`), and each switch
    of an expression of time (:func:`switch_times` and :func:`repeating_switches`,
    read at ``params``) is crossed in a step of its own. The switch times are a
    fixed input of the controller, never differentiated, so their gradient is
    stopped.

    Parameters
    ----------
    rhs : callable
        A plant right-hand side ``rhs(t, y, params, ...)``.
    params : jnp.ndarray
        The parameters the solve runs at, possibly traced.

    Returns
    -------
    callable
        A :class:`~aquakin.integrate._solver.SampledCallable` around ``rhs``,
        or ``rhs`` itself when there is nothing to step onto.
    """
    records = input_sample_times(self)
    jumps = [jax.lax.stop_gradient(t) for t in switch_times(self, params)]
    rows = [jax.lax.stop_gradient(r) for r in repeating_switches(self, params)]
    if records is None and not jumps and not rows:
        return rhs
    return SampledCallable(
        rhs,
        jnp.zeros((0,)) if records is None else records,
        jnp.concatenate(rows) if rows else None,
        jnp.sort(jnp.concatenate(jumps)) if jumps else None,
    )
