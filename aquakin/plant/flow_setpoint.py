"""Unit operating settings as plant parameters (pump flows, splits, kLa, doses, setpoints).

A unit's operating setting -- a recycle or wastage pump flow, a clarifier
underflow, a primary-sludge fraction, an aeration kLa, a dose, a controller
setpoint -- is a plant parameter ``"<unit>.<setting>"``: a unit lists them in
:attr:`FlowParameterized.parameter_settings` and reads each with
:meth:`FlowParameterized._setting`. A flow setpoint is consumed in **two** plant
code paths: the recycle
flow-model resolution (:meth:`Plant._resolve_flows` -> ``unit.flow_outputs``)
and the material-stream sweep (:meth:`Plant._sweep_outputs` ->
``unit.compute_outputs``). Reading a raw ``float`` in each place duplicates the
value and risks the two desyncing. :class:`FlowSetpoint` is the single source of
truth: both paths call ``resolve(flow_params)`` on the same object.

Because it resolves its value from the unit's slice of the plant parameter
vector (when the unit runs inside a plant), the setpoint is a first-class
*parameter* -- :meth:`Plant.steady_state` and dynamic solves are differentiable
w.r.t. it (the implicit-function-theorem / autodiff sees it), so SRT and
recycle-ratio design sweeps work. Used standalone (no plant), ``resolve`` returns
the fixed default, so a unit constructed on its own behaves exactly as a plain
float setpoint.

A setpoint may instead be written as an expression of the plant clock
(``"385 + 75*sin(2*pi*t)"``, see :mod:`aquakin.core.time_expr`): an
:class:`ExpressionSetpoint`, resolved through the same ``resolve(flow_params, t)``
call. It takes no slot in the parameter vector, and its value is clipped into
the setpoint's range (a flow to ``>= 0``, a fraction to ``[0, 1]``) as it is
evaluated, since no check made when the unit is built can bound an arbitrary
expression over a whole run. :func:`build_setpoints` builds a unit's setpoints
of either kind and numbers the parameter slots, so every unit does it one way.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import jax.numpy as jnp

from aquakin.core.time_expr import compile_time_expression, is_time_expression
from aquakin.plant.streams import Stream, make_scalars

#: The range a flow setpoint is clipped into when it is an expression.
FLOW_RANGE = (0.0, math.inf)
#: The range a fractional setpoint (a primary-sludge fraction) is clipped into.
FRACTION_RANGE = (0.0, 1.0)


@dataclass
class FlowSetpoint:
    """One flow setpoint, resolvable from the plant parameter vector or a default.

    Attributes
    ----------
    default : float
        The setpoint value used when the unit runs outside a plant (or before
        the flow-parameter block is built) -- the historic fixed-pump behaviour.
    local_pos : int
        Position of this setpoint within the unit's flow-parameter slice (the
        tail of ``params_unit`` after the kinetic block). Assigned by the unit at
        construction in a fixed order.
    """

    default: float
    local_pos: int

    def resolve(self, flow_params: jnp.ndarray, t=None) -> jnp.ndarray:
        """The live setpoint: the plant parameter when present, else the default.

        Parameters
        ----------
        flow_params : jnp.ndarray
            The unit's flow-parameter slice (the tail of ``params_unit`` after
            its kinetic block). Empty when the unit is used outside a plant; the
            ``shape`` test is static, so this is jit/grad safe.
        t : jnp.ndarray, optional
            The time. A constant setpoint does not read it; it is taken so that
            every setpoint resolves through one call (see
            :class:`ExpressionSetpoint`).

        Returns
        -------
        jnp.ndarray
            The setpoint, a scalar.
        """
        if flow_params.shape[0] > self.local_pos:
            return flow_params[self.local_pos]
        return jnp.asarray(self.default)

    def initial(self) -> float:
        """The setpoint's value at the start of a run: its default."""
        return self.default


@dataclass(frozen=True)
class ExpressionSetpoint:
    """A setpoint written as an expression of the plant clock.

    Attributes
    ----------
    expression : str
        The expression of ``t`` (see :mod:`aquakin.core.time_expr`), on the
        plant's clock: ``t`` in the plant's time unit and a flow in m³ per that
        unit, never converted.
    value_range : tuple of float
        ``(lower, upper)``: the value is clipped into this range as it is
        evaluated (:data:`FLOW_RANGE` or :data:`FRACTION_RANGE`).
    what : str
        What the setpoint is, for error messages (``"IdealClarifier 'c':
        'underflow_Q'"``).

    Raises
    ------
    ValueError
        If the expression cannot be read, or its value at ``t = 0`` is not finite.
    """

    expression: str
    value_range: tuple[float, float] = FLOW_RANGE
    what: str = "setpoint"
    _fn: Callable = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        fn = compile_time_expression(self.expression, what=self.what)
        object.__setattr__(self, "_fn", fn)
        if not math.isfinite(float(fn(jnp.asarray(0.0)))):
            raise ValueError(f"{self.what}: {self.expression!r} is not finite at t = 0")

    def resolve(self, flow_params: jnp.ndarray, t) -> jnp.ndarray:
        """The setpoint at time ``t``, clipped into its range.

        Parameters
        ----------
        flow_params : jnp.ndarray
            The unit's flow-parameter slice; not read (an expression has no
            parameter slot), taken so every setpoint resolves through one call.
        t : jnp.ndarray or None
            The time on the plant's clock.

        Returns
        -------
        jnp.ndarray
            The setpoint, a scalar.

        Raises
        ------
        ValueError
            If ``t`` is ``None`` (a unit used outside a plant, with no clock).
        """
        if t is None:
            raise ValueError(
                f"{self.what} is an expression of time, so it needs the time "
                "(pass a FlowContext with t to flow_outputs)"
            )
        lower, upper = self.value_range
        return jnp.clip(jnp.asarray(self._fn(t), dtype=float), lower, upper)

    def initial(self) -> float:
        """The setpoint's value at ``t = 0``, clipped into its range."""
        return float(self.resolve(jnp.zeros((0,)), jnp.asarray(0.0)))


#: A unit's setpoint of either kind.
Setpoint = FlowSetpoint | ExpressionSetpoint


def build_setpoints(
    values: Mapping[str, float | str],
    *,
    owner: str,
    value_range: tuple[float, float] = FLOW_RANGE,
    ranges: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Setpoint]:
    """A unit's setpoints from their values, in order.

    A number becomes a :class:`FlowSetpoint` (a slot in the unit's
    flow-parameter block, numbered in order over the numbers alone); an
    expression of time becomes an :class:`ExpressionSetpoint`, which has no
    slot.

    Parameters
    ----------
    values : mapping of str to float or str
        Setpoint name to its value, in the unit's fixed order.
    owner : str
        The unit, for error messages (``"IdealClarifier 'clarifier'"``).
    value_range : tuple of float, optional
        The range an expression's value is clipped into (default
        :data:`FLOW_RANGE`).
    ranges : mapping of str to tuple of float, optional
        Per-setpoint ranges that replace ``value_range`` for the names they
        list.

    Returns
    -------
    dict of str to Setpoint
        In the order of ``values``.

    Raises
    ------
    ValueError
        If an expression cannot be read, or is not finite at ``t = 0``.
    """
    ranges = {} if ranges is None else ranges
    out: dict[str, Setpoint] = {}
    pos = 0
    for name, value in values.items():
        if is_time_expression(value):
            out[name] = ExpressionSetpoint(
                str(value),
                value_range=ranges.get(name, value_range),
                what=f"{owner}: '{name}'",
            )
        else:
            out[name] = FlowSetpoint(float(value), pos)
            pos += 1
    return out


class FlowParameterized:
    """Mixin for a unit whose operating settings are plant parameters.

    A unit names the settings that are parameters in :attr:`parameter_settings`
    (its constructor fields: a pump flow, a split fraction, a kLa, a dose, ...),
    in a fixed order, and reads each one's live value with :meth:`_setting`.
    Each setting holding a number is the plant parameter ``"<unit>.<setting>"``,
    seeded with that number (:meth:`flow_param_defaults` sizes the unit's
    parameter block); one holding an expression of time
    (:mod:`aquakin.core.time_expr`) is evaluated on the plant clock and is not a
    parameter; one left ``None`` (a mode the unit is not in) is neither. A unit
    whose parameters depend on its mode, or are not fields of their own (a
    splitter's per-port flows, the open-loop kLa of an ``Aeration``), overrides
    :meth:`_setpoint_values` instead, extending the base's values.

    Outside a plant (``params`` ``None``, or a vector without the unit's block)
    every setting resolves to its own value, so a unit built on its own behaves
    exactly as one holding plain numbers.
    """

    # Declared, not stored: the consuming unit's own field.
    name: str

    #: The constructor settings that are plant parameters, in slot order.
    parameter_settings: ClassVar[tuple[str, ...]] = ()
    #: The range an expression of time for a setting is clipped into, for the
    #: settings that are not flows (:data:`FLOW_RANGE` otherwise).
    setting_ranges: ClassVar[Mapping[str, tuple[float, float]]] = {}

    def _setpoint_values(self) -> dict[str, float | str]:
        """Ordered ``name -> value`` of the settings that are parameters or
        expressions of time: :attr:`parameter_settings`, less those left
        ``None``. Override (extending ``super()``) for a mode-dependent set."""
        values = {}
        for name in self.parameter_settings:
            value = getattr(self, name)
            if value is not None:
                values[name] = value
        return values

    def _flow_setpoints(self) -> dict[str, Setpoint]:
        """Ordered ``name -> setpoint`` built from :meth:`_setpoint_values`.

        Built once and rebuilt only when a value changes, so a setting assigned
        after construction is still the one the plant reads.
        """
        values = self._setpoint_values()
        key = tuple(values.items())
        cached = self.__dict__.get("_setpoint_cache")
        if cached is None or cached[0] != key:
            built = build_setpoints(
                values,
                owner=f"{type(self).__name__} '{self.name}'",
                ranges=self.setting_ranges,
            )
            cached = (key, built)
            self.__dict__["_setpoint_cache"] = cached
        return cached[1]

    def _setting(self, name: str, params_unit, t=None):
        """The live value of setting ``name``, one of :meth:`_setpoint_values`.

        The plant parameter when the setting is one (from the unit's slice of
        ``params_unit``, or its own value when that holds no parameter block),
        and the expression's value at ``t`` when it is an expression of time.

        Parameters
        ----------
        name : str
            The setting.
        params_unit : jnp.ndarray or None
            The unit's parameter vector (kinetic block, then its own block).
        t : jnp.ndarray, optional
            The time, needed only by an expression of time.

        Returns
        -------
        jnp.ndarray
            A scalar.
        """
        return self._flow_setpoints()[name].resolve(self._flow_params(params_unit), t)

    def _parameter_setpoints(self) -> dict[str, FlowSetpoint]:
        """The setpoints that are parameters (the numbers), in slot order."""
        return {n: sp for n, sp in self._flow_setpoints().items() if isinstance(sp, FlowSetpoint)}

    def _flow_params(self, params_unit) -> jnp.ndarray:
        """The unit's parameter block: ``params_unit`` after the kinetic block.

        Returns an empty array when ``params_unit`` is ``None`` (a unit exercised
        standalone with no parameters), so every setpoint resolves to its default.
        """
        if params_unit is None:
            return jnp.zeros((0,))
        net = getattr(self, "model", None)
        n_kinetic = net.n_params if net is not None else 0
        return params_unit[n_kinetic:]

    def flow_param_defaults(self) -> list[float]:
        """Ordered default values of the unit's parameters (its parameter block)."""
        return [sp.default for sp in self._parameter_setpoints().values()]

    def flow_param_local_names(self) -> list[str]:
        """Ordered parameter names (the ``<setting>`` of ``"<unit>.<setting>"``)."""
        return list(self._parameter_setpoints().keys())

    def scheduled_setpoints(self) -> tuple[str, ...]:
        """The names of the setpoints written as expressions of time.

        A plant with any re-probes its recycle maps on every evaluation (see
        :class:`~aquakin.plant.units.ScheduledSetpointUnit`).
        """
        return tuple(
            n for n, sp in self._flow_setpoints().items() if isinstance(sp, ExpressionSetpoint)
        )


class InfluentTemperatureOffset(FlowParameterized):
    """An influent's temperature offset, the plant parameter ``"<influent>.T_offset"`` (K).

    Added to the temperature the influent carries (a constant, a record or an
    expression of time), so a sensitivity or a calibration can move a plant
    whose temperature arrives with its feed. Its default, 0, is the influent's
    own temperature. Only an influent that carries a temperature has one.

    Parameters
    ----------
    name : str
        The influent's name.
    """

    parameter_settings = ("T_offset",)

    def __init__(self, name: str) -> None:
        self.name = name
        self.T_offset = 0.0


def parameter_owners(self) -> dict:
    """What holds each operating-parameter block of a plant, in layout order.

    Bound onto ``Plant`` as ``_parameter_owners``: the units (in evaluation
    order), then each influent that carries a temperature (its
    :class:`InfluentTemperatureOffset`). The layout, the defaults and the names
    of the plant's parameters all read it, so they cannot disagree.

    Parameters
    ----------
    self : Plant
        The plant.

    Returns
    -------
    dict
        Owner name to an object with ``flow_param_defaults`` and
        ``flow_param_local_names``.
    """
    owners = {name: self.units[name] for name in self._unit_order}
    for name, series in self.influents.items():
        if series.at(jnp.asarray(0.0)).scalars.get("T") is not None:
            owners[name] = InfluentTemperatureOffset(name)
    return owners


def influent_stream(plant, name: str, t, params_full: jnp.ndarray, override: dict | None):
    """A plant influent's stream at ``t``, its temperature shifted by its offset.

    The one place the plant samples an influent for its right-hand side and
    stream reconstruction. An influent carrying a temperature is shifted by its
    ``"<name>.T_offset"`` from ``params_full`` (0 when the vector holds no slot,
    an exact no-op). An ``override`` may replace the sample's ``Q``, ``C`` or
    ``T`` (a constant design: the steady-state IFT samples the influent at one
    time) and/or scale it (``Q_scale``, ``C_scale``: a dynamic
    operating-parameter sensitivity); both default to identity.

    Parameters
    ----------
    plant : Plant
        The plant.
    name : str
        The influent.
    t : jnp.ndarray
        The time on the plant clock.
    params_full : jnp.ndarray
        The plant's parameter vector.
    override : dict or None
        The influent's entry of a ``design``'s ``"influent"`` map.

    Returns
    -------
    Stream
        The influent stream.
    """
    series = plant.influents[name]
    base = series.at(t)
    ov = override or {}
    Q = ov.get("Q", base.Q) * ov.get("Q_scale", 1.0)
    C = ov.get("C", base.C) * ov.get("C_scale", 1.0)
    T = ov.get("T", base.scalars.get("T"))
    block = plant._parameter_layout.unit_flow_blocks.get(name)
    if T is not None and block is not None and params_full.shape[0] > block[0]:
        T = T + params_full[block[0]]
    return Stream(Q=Q, C=C, model=series.model, scalars=make_scalars(**{**base.scalars, "T": T}))
