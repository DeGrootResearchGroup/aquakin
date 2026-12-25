"""A feed far from the flow its plant was designed for.

A flow typed or recorded in the wrong unit (m3/h read as m3/d is 24 times too
small) loads and solves like any other, and an almost unfed plant treats its
wastewater very well. The builders size a plant's recycle and wastage pumps from
one design flow and record it as ``plant.design_flow``, so a feed whose *mean* is
several times smaller or larger warns. The mean, not the peak: a storm brings
three times the design flow and is what the plant is for.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp

from aquakin.core.tracing import is_traced
from aquakin.integrate._common import native_time_factor
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.metrics import time_average
from aquakin.utils.user_frames import USER_CALL_SKIP

#: How many times the design flow, up or down, the mean feed may be.
DESIGN_FLOW_FACTOR = 5.0

#: Points a feed written as expressions is averaged over.
_SAMPLES = 97


class DesignFlowWarning(UserWarning):
    """The mean of a plant's main feed is far from the flow the plant was
    designed for, as when m3/h is read as m3/d."""


def _mean_flow(influent, t0: float, t1: float) -> float | None:
    """The time-weighted mean flow of an influent on the plant's clock: over its
    whole record, or over ``(t0, t1)`` for one written as expressions. ``None``
    when it is traced. A concrete feed is averaged outside any trace the solve
    runs in (a ``jax.jit`` around it), where even a constant would be traced."""
    with jax.ensure_compile_time_eval():
        if isinstance(influent, InfluentSeries):
            t, Q = influent.t, influent.Q
        else:
            t = jnp.linspace(t0, t1, _SAMPLES)
            Q = influent.flow_at(t)
        if is_traced(t) or is_traced(Q):
            return None
        if t[-1] == t[0]:  # a record at one instant is held at its last sample
            return float(Q[-1])
        return float(time_average(Q, t))


def design_flow_finding(plant, t0: float = 0.0, t1: float | None = None) -> str | None:
    """What :class:`DesignFlowWarning` says about ``plant``, or ``None``.

    The main feed is the influent wired to ``plant.influent_endpoint`` (a port
    takes one stream); a side stream fed elsewhere is not judged.

    Parameters
    ----------
    plant : Plant
        The plant, with its influents added.
    t0, t1 : float, optional
        The span a feed written as expressions is averaged over, on the plant's
        clock: one day from ``t0`` when ``t1`` is omitted. A record is averaged
        over all its samples whatever the span.
    """
    design = plant.design_flow
    if design is None or plant.influent_endpoint is None:
        return None
    name = next(
        (
            c.from_port
            for c in plant.connections
            if c.from_unit is None and f"{c.to_unit}.{c.to_port}" == plant.influent_endpoint
        ),
        None,
    )
    if name is None:
        return None
    one_day = t1 is None
    if t1 is None:
        t1 = t0 + (native_time_factor(plant.time_unit, "d") if plant.time_unit else 1.0)
    feed = plant.influents[name]
    mean = _mean_flow(feed, t0, t1)
    if mean is None:
        return None
    if design / DESIGN_FLOW_FACTOR <= mean <= design * DESIGN_FLOW_FACTOR:
        return None
    unit = f"m³/{plant.time_unit}" if plant.time_unit else "m³ per time unit"
    if mean <= 0.0:
        ratio = "far smaller"
    elif mean < design:
        ratio = f"{design / mean:.3g} times smaller"
    else:
        ratio = f"{mean / design:.3g} times larger"
    over = " over one day" if one_day and not isinstance(feed, InfluentSeries) else ""
    return (
        f"The mean feed of plant '{plant.name}' ({name}){over} is {mean:.4g} {unit}, "
        f"{ratio} than the {design:.4g} {unit} its pumps were sized for. Check the flow's unit "
        "(m³/h read as m³/d is 24 times too small). If the feed is right, build the plant for its "
        "flow, or silence this with "
        "warnings.filterwarnings('ignore', category=aquakin.plant.DesignFlowWarning)."
    )


def warn_far_from_design_flow(plant, t0: float, t1: float | None) -> None:
    """Warn with :class:`DesignFlowWarning` what :func:`design_flow_finding`
    finds, at the first line outside this package."""
    message = design_flow_finding(plant, t0, t1)
    if message:
        warnings.warn(message, DesignFlowWarning, stacklevel=2, skip_file_prefixes=USER_CALL_SKIP)
