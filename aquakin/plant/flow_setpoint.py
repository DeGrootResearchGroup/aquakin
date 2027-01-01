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
expression over a whole run. The numbers of an expression are made parameters
by naming them: a unit's ``constants`` (``"Q0 + A*sin(2*pi*t)"`` with
``constants={"Q0": 385.0, "A": 75.0}``) are the plant parameters
``"<unit>.<name>"``, each a :class:`FlowSetpoint` that the expressions reading it
resolve at every evaluation. :func:`build_setpoints` builds a unit's setpoints
of either kind and its constants and numbers the parameter slots, so every unit
does it one way.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.time_expr import (
    compile_time_expression,
    is_time_expression,
    time_expression_reads,
)
from aquakin.core.tracing import is_traced
from aquakin.plant._constants import MOST_TRANSFER_FACTOR
from aquakin.plant.clock_defaults import day_value, is_day_default
from aquakin.plant.derived import check_constructible
from aquakin.plant.influent import TEMPERATURE_OFFSET, InfluentExpression
from aquakin.plant.streams import Stream, make_scalars, within
from aquakin.plant.units import unit_model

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
    constants : tuple of (str, FlowSetpoint)
        The unit's named constants the expression reads, each resolved from
        the unit's parameter block at every evaluation.

    Raises
    ------
    ValueError
        If the expression cannot be read, or its value at ``t = 0`` is not finite.
    """

    expression: str
    value_range: tuple[float, float] = FLOW_RANGE
    what: str = "setpoint"
    constants: tuple[tuple[str, FlowSetpoint], ...] = ()
    _fn: Callable = field(init=False, repr=False, compare=False)
    _reads_time: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        defaults = {n: sp.default for n, sp in self.constants}
        fn = compile_time_expression(self.expression, what=self.what, constants=defaults)
        object.__setattr__(self, "_fn", fn)
        reads = time_expression_reads(self.expression, defaults, what=self.what)
        object.__setattr__(self, "_reads_time", "t" in reads)
        if not math.isfinite(float(fn(jnp.asarray(0.0)))):
            raise ValueError(f"{self.what}: {self.expression!r} is not finite at t = 0")

    @property
    def reads_time(self) -> bool:
        """Whether the expression reads ``t``; one that does not is constant in time."""
        return self._reads_time

    def resolve(self, flow_params: jnp.ndarray, t) -> jnp.ndarray:
        """The setpoint at time ``t``, clipped into its range.

        Parameters
        ----------
        flow_params : jnp.ndarray
            The unit's flow-parameter slice, which the named constants the
            expression reads are resolved from (an expression has no slot of
            its own).
        t : jnp.ndarray or None
            The time on the plant's clock; ``None`` is accepted only by an
            expression that does not read it.

        Returns
        -------
        jnp.ndarray
            The setpoint, a scalar.

        Raises
        ------
        ValueError
            If ``t`` is ``None`` (a unit used outside a plant, with no clock)
            and the expression reads it.
        """
        if t is None:
            if self._reads_time:
                raise ValueError(
                    f"{self.what} is an expression of time, so it needs the time "
                    "(pass a FlowContext with t to flow_outputs)"
                )
            t = jnp.asarray(0.0)
        values = {n: sp.resolve(flow_params) for n, sp in self.constants}
        lower, upper = self.value_range
        return within(jnp.asarray(self._fn(t, values), dtype=float), lower, upper)

    def switch_times(self, flow_params: jnp.ndarray) -> jnp.ndarray:
        """The times at which the expression's ``step`` calls switch, its named
        constants read from ``flow_params`` as :meth:`resolve` reads them
        (:meth:`~aquakin.core.time_expr.TimeExpression.switch_times`).

        Parameters
        ----------
        flow_params : jnp.ndarray
            The unit's flow-parameter slice, possibly traced.

        Returns
        -------
        jnp.ndarray
            The switch times on the plant's clock, unsorted, shape ``(n,)``.
        """
        return self._fn.switch_times({n: sp.resolve(flow_params) for n, sp in self.constants})

    def repeating_switches(self, flow_params: jnp.ndarray) -> jnp.ndarray:
        """The expression's switches that repeat, read as :meth:`switch_times` reads
        them: rows of a time and a period on the plant's clock, shape ``(n, 2)``."""
        return self._fn.repeating_switches({n: sp.resolve(flow_params) for n, sp in self.constants})

    @property
    def unlocated_switches(self) -> int:
        """How many of the expression's calls switch at a time a solve cannot find
        (:attr:`~aquakin.core.time_expr.ClockSwitches.unlocated`)."""
        return self._fn.unlocated_switches

    @property
    def switch_constants(self) -> frozenset[str]:
        """The named constants that set when the expression switches or jumps
        (:attr:`~aquakin.core.time_expr.TimeExpression.switch_constants`)."""
        return self._fn.switch_constants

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
    constants: Mapping[str, float] | None = None,
) -> dict[str, Setpoint]:
    """A unit's setpoints from their values, in order, then its named constants.

    A number becomes a :class:`FlowSetpoint` (a slot in the unit's
    flow-parameter block, numbered in order over the numbers alone); an
    expression of time becomes an :class:`ExpressionSetpoint`, which has no
    slot. Each named constant is a :class:`FlowSetpoint` too, slotted after the
    settings, and an expression reads the ones it names.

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
    constants : mapping of str to float, optional
        The named numbers the expressions read.

    Returns
    -------
    dict of str to Setpoint
        In the order of ``values``, then the constants.

    Raises
    ------
    ValueError
        If an expression cannot be read, or is not finite at ``t = 0``; if a
        constant takes the name of a setting, or no expression reads it.
    """
    ranges = {} if ranges is None else ranges
    constants = {} if constants is None else constants
    for name in constants:
        if name in values:
            raise ValueError(
                f"{owner}: the constant '{name}' has the name of one of its settings, "
                "and both would be the parameter of that name; rename the constant"
            )
    n_numbers = sum(not is_time_expression(v) for v in values.values())
    named = {
        str(name): FlowSetpoint(float(v), n_numbers + i)
        for i, (name, v) in enumerate(constants.items())
    }
    out: dict[str, Setpoint] = {}
    read: set[str] = set()
    pos = 0
    for name, value in values.items():
        if is_time_expression(value):
            what = f"{owner}: '{name}'"
            reads = time_expression_reads(value, named, what=what)
            read.update(reads)
            out[name] = ExpressionSetpoint(
                str(value),
                value_range=ranges.get(name, value_range),
                what=what,
                constants=tuple((c, named[c]) for c in reads if c in named),
            )
        else:
            out[name] = FlowSetpoint(float(value), pos)
            pos += 1
    for name in named:
        if name not in read:
            raise ValueError(
                f"{owner}: no setting written as an expression reads the constant "
                f"'{name}'; use it in one, or remove it"
            )
    return {**out, **named}


class FlowParameterized:
    """Mixin for a unit whose operating settings are plant parameters.

    A unit names the settings that are parameters in :attr:`parameter_settings`
    (its constructor fields: a pump flow, a split fraction, a kLa, a dose, ...),
    in a fixed order, and reads each one's live value with :meth:`_setting`.
    Each setting holding a number is the plant parameter ``"<unit>.<setting>"``,
    seeded with that number (:meth:`flow_param_defaults` sizes the unit's
    parameter block); one holding an expression of time
    (:mod:`aquakin.core.time_expr`) is evaluated on the plant clock and is not a
    parameter, but the named constants it reads (:meth:`_expression_constants`)
    are; one left ``None`` (a mode the unit is not in) is neither. A unit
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
            if value is None and is_day_default(self, name):
                value = day_value(self, name)  # unset per-day default, outside a plant
            if value is not None:
                values[name] = value
        return values

    def _expression_constants(self) -> dict[str, float]:
        """The named numbers the unit's expressions of time read: none here.

        Overridden by :class:`NamedConstantsUnit`; each is the parameter
        ``"<unit>.<name>"``, after the settings in slot order.
        """
        return {}

    def _built_setpoints(self) -> dict[str, Setpoint]:
        """Ordered ``name -> setpoint`` of the settings, then the named constants.

        Built once and rebuilt only when a value changes, so a setting assigned
        after construction is still the one the plant reads.
        """
        values = self._setpoint_values()
        constants = self._expression_constants()
        key = (tuple(values.items()), tuple(constants.items()))
        cached = self.__dict__.get("_setpoint_cache")
        if cached is None or cached[0] != key:
            built = build_setpoints(
                values,
                owner=f"{type(self).__name__} '{self.name}'",
                ranges=self.setting_ranges,
                constants=constants,
            )
            cached = (key, built)
            self.__dict__["_setpoint_cache"] = cached
        return cached[1]

    def _flow_setpoints(self) -> dict[str, Setpoint]:
        """Ordered ``name -> setpoint`` of the settings, :meth:`_setpoint_values`."""
        built = self._built_setpoints()
        return {n: built[n] for n in self._setpoint_values()}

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
        """The setpoints that are parameters (the numbers, then the named
        constants), in slot order."""
        return {n: sp for n, sp in self._built_setpoints().items() if isinstance(sp, FlowSetpoint)}

    def _flow_params(self, params_unit) -> jnp.ndarray:
        """The unit's parameter block: ``params_unit`` after the kinetic block.

        Returns an empty array when ``params_unit`` is ``None`` (a unit exercised
        standalone with no parameters), so every setpoint resolves to its default.
        """
        if params_unit is None:
            return jnp.zeros((0,))
        net = unit_model(self)
        n_kinetic = net.n_params if net is not None else 0
        return params_unit[n_kinetic:]

    def flow_param_defaults(self) -> list[float]:
        """Ordered default values of the unit's parameters (its parameter block)."""
        return [sp.default for sp in self._parameter_setpoints().values()]

    def flow_param_local_names(self) -> list[str]:
        """Ordered parameter names (the ``<setting>`` of ``"<unit>.<setting>"``)."""
        return list(self._parameter_setpoints().keys())

    def check_setting_values(self, values: dict[str, float]) -> None:
        """Refuse parameter values the unit cannot run at.

        :meth:`Plant.parameter_values` calls it with the overrides that name
        this unit's parameters (``<setting> -> value``). The base refuses what
        the unit's constructor would refuse of the settings the parameters stand
        for (:meth:`settings_at`, :func:`~aquakin.plant.derived.check_constructible`). A
        unit whose parameters constrain each other overrides it.

        Parameters
        ----------
        values : dict[str, float]
            The overridden settings, by their local name.

        Raises
        ------
        ValueError
            When a value is outside what the unit can run at.
        """
        check_constructible(self, lambda: self.settings_at(values))

    def check_setting_alone(self, name: str, value: float) -> None:
        """Refuse a value of one parameter that the unit can run at with no value of
        its others: what bounds a fit of it (:func:`setting_limits`). The base takes
        the others as they are; a unit whose parameters constrain each other
        overrides it.

        Raises
        ------
        ValueError
            When the value is outside what the parameter can be.
        """
        self.check_setting_values({name: value})

    def settings_at(self, values: Mapping[str, float]) -> dict[str, object]:
        """The constructor arguments that differ from the unit's own when its
        parameters take ``values``.

        A parameter usually has the name of the field it stands for. A unit whose
        parameter sits inside a setting (a tank's ``kla``, in its ``aeration``)
        extends this with the setting rebuilt around it. One that is neither (a
        settling coefficient) is left out, and so not checked.

        Parameters
        ----------
        values : Mapping[str, float]
            Parameter values, by their local name.

        Returns
        -------
        dict[str, object]
            Field name to value.
        """
        fields = {f.name for f in dataclasses.fields(self) if f.init}  # type: ignore[arg-type]  # only a dataclass is checked (check_constructible)
        return {k: v for k, v in values.items() if k in fields}

    def setpoint_switch_times(self, params_unit) -> jnp.ndarray:
        """The times at which the unit's setpoints written as expressions
        switch (their ``step`` calls,
        :class:`~aquakin.plant.units.SwitchingSetpointUnit`), so a solve ends a
        step on each and a short interval of a schedule is not stepped over.

        Parameters
        ----------
        params_unit : jnp.ndarray or None
            The unit's parameter vector (kinetic block, then its own block),
            which the named constants are read from; possibly traced.

        Returns
        -------
        jnp.ndarray
            The switch times on the plant's clock, unsorted, shape ``(n,)``.
        """
        flow_params = self._flow_params(params_unit)
        times = [
            sp.switch_times(flow_params)
            for sp in self._flow_setpoints().values()
            if isinstance(sp, ExpressionSetpoint)
        ]
        return jnp.concatenate(times) if times else jnp.zeros((0,))

    def setpoint_repeating_switches(self, params_unit) -> jnp.ndarray:
        """The switches that repeat (:func:`~aquakin.core.time_expr.clock_switches`),
        on the plant's clock: rows of a time and a period, shape ``(n, 2)``."""
        flow_params = self._flow_params(params_unit)
        rows = [
            sp.repeating_switches(flow_params)
            for sp in self._flow_setpoints().values()
            if isinstance(sp, ExpressionSetpoint)
        ]
        return jnp.concatenate(rows) if rows else jnp.zeros((0, 2))

    def unlocated_switches(self) -> list[str]:
        """The setpoints' expressions that switch at a time a solve cannot find
        (:class:`~aquakin.plant.units.UnlocatedSwitchUnit`)."""
        return [
            sp.expression
            for sp in self._flow_setpoints().values()
            if isinstance(sp, ExpressionSetpoint) and sp.unlocated_switches
        ]

    def switch_constants(self) -> frozenset[str]:
        """The unit's named constants that set when a setpoint switches
        (:class:`~aquakin.plant.units.SwitchConstantUnit`)."""
        return frozenset().union(
            *(
                sp.switch_constants
                for sp in self._flow_setpoints().values()
                if isinstance(sp, ExpressionSetpoint)
            )
        )

    def scheduled_setpoints(self) -> tuple[str, ...]:
        """The names of the setpoints written as expressions that read ``t``.

        A plant with any re-probes its recycle maps on every evaluation (see
        :class:`~aquakin.plant.units.ScheduledSetpointUnit`). An expression of
        named constants alone is constant in time, as a number setpoint is, so
        it does not.
        """
        return tuple(
            n
            for n, sp in self._flow_setpoints().items()
            if isinstance(sp, ExpressionSetpoint) and sp.reads_time
        )


class NamedConstantsUnit(FlowParameterized):
    """Mixin for a unit whose settings written as expressions may name constants.

    The unit declares the field ``constants: dict[str, float]`` (default
    empty, marked ``metadata={"written_when_set": True}`` so a plant without
    constants saves and fingerprints as it did before the setting existed):
    named numbers its expressions of time read
    (``underflow_Q="Q0 + A*sin(2*pi*t)"`` with ``constants={"Q0": 385.0, "A":
    75.0}``). Each is the plant parameter ``"<unit>.<name>"``, so a sensitivity
    or a calibration reaches the numbers of a schedule; every constant must be
    read by one of the unit's expressions.
    """

    # Declared, not stored: the consuming unit's own field.
    constants: dict[str, float]

    def _expression_constants(self) -> dict[str, float]:
        """The unit's ``constants``, in the order given."""
        return {str(k): float(v) for k, v in self.constants.items()}


class InfluentParameters(FlowParameterized):
    """An influent's plant parameters: its temperature offset, then its constants.

    ``"<influent>.T_offset"`` (K) is added to the temperature the influent
    carries (a constant, a record or an expression of time), so a sensitivity
    or a calibration can move a plant whose temperature arrives with its feed;
    its default, 0, is the influent's own temperature, and only an influent
    that carries a temperature has one. Each named constant of an
    :class:`~aquakin.plant.influent.InfluentExpression` follows it as
    ``"<influent>.<name>"``, seeded with its value, in the order given.

    Parameters
    ----------
    name : str
        The influent's name.
    carries_temperature : bool
        Whether the influent carries a temperature (and so has an offset).
    constants : mapping of str to float
        The influent's named constants and their values.
    """

    def __init__(
        self, name: str, carries_temperature: bool, constants: Mapping[str, float]
    ) -> None:
        self.name = name
        self._parameters = {TEMPERATURE_OFFSET: 0.0} if carries_temperature else {}
        self._parameters.update({str(k): float(v) for k, v in constants.items()})

    def _built_setpoints(self) -> dict[str, Setpoint]:
        """Each parameter a slot of the influent's block, in order.

        Not :func:`build_setpoints`, which wants every constant read by a
        setting: the influent's expressions read them, and the influent checks.
        """
        return {n: FlowSetpoint(v, i) for i, (n, v) in enumerate(self._parameters.items())}


#: How far past a limit a value may be, relative to itself or to the unit's own value.
_LIMIT_ROUND_OFF = 1e-9


def _check_but_for_round_off(owner, values: dict[str, float]) -> None:
    """:meth:`FlowParameterized.check_setting_values`, taking a value past a limit by
    round-off alone (an optimizer's last step, ``0.3 - 0.1 - 0.2``) as the limit."""
    try:
        owner.check_setting_values(values)
    except ValueError:
        own = dict(zip(owner.flow_param_local_names(), owner.flow_param_defaults(), strict=True))
        eased = {}
        for name, value in values.items():
            step = _LIMIT_ROUND_OFF * max(abs(value), abs(own[name]))
            eased[name] = next(
                (v for v in (value, value + step, value - step) if _taken_alone(owner, name, v)),
                value,
            )
        if eased == values:
            raise
        owner.check_setting_values(eased)


def _taken_alone(owner, name: str, value: float) -> bool:
    """Whether :meth:`FlowParameterized.check_setting_alone` takes ``value``."""
    try:
        owner.check_setting_alone(name, value)
    except ValueError:
        return False
    return True


def check_setting_overrides(owners: dict, overrides: dict[str, float]) -> None:
    """Have each parameter owner check the overrides that name its parameters.

    Parameters
    ----------
    owners : dict
        Owner name to its :class:`FlowParameterized` (the plant's
        ``_parameter_owners()``).
    overrides : dict[str, float]
        Plant parameter name (``"<owner>.<setting>"``) to its new value. Names
        that are not an owner's parameter (a model's) are skipped.

    Raises
    ------
    ValueError
        When an owner refuses its values (:meth:`FlowParameterized.check_setting_values`).
    """
    by_owner: dict[str, dict[str, float]] = {}
    for name, value in overrides.items():
        owner, _, setting = name.partition(".")
        if owner in owners and setting in owners[owner].flow_param_local_names():
            by_owner.setdefault(owner, {})[setting] = float(value)
    for owner, values in by_owner.items():
        _check_but_for_round_off(owners[owner], values)


#: Where a unit's limits usually lie, tried before searching for one.
_ROUND_LIMITS = (0.0, 1.0, MOST_TRANSFER_FACTOR, 100.0)


def setting_limits(plant, name: str, value: float) -> tuple[float | None, float | None]:
    """The interval round ``value`` in which a unit accepts its parameter ``name``.

    A unit states its limits only as what its constructor refuses, so they are
    found by asking it (:meth:`FlowParameterized.check_setting_alone`): nothing
    repeats them.

    Parameters
    ----------
    plant : Plant
        The plant.
    name : str
        A parameter, ``"<unit>.<setting>"``. A model's has no limit here.
    value : float
        A value the unit accepts.

    Returns
    -------
    tuple of (float or None, float or None)
        The least and greatest value accepted, ``None`` where there is no limit.
        A limit that is itself refused (a volume must be above 0) is given as the
        nearest value accepted, to a millionth of the distance from ``value``.
    """
    owner, _, setting = name.partition(".")
    unit = plant.units.get(owner)
    if unit is None or setting not in unit.flow_param_local_names():
        return None, None  # a model's parameter, or an influent's

    def accepted(v: float) -> bool:
        return _taken_alone(unit, setting, v)

    def limit(side: float) -> float | None:
        if accepted(side * 1e30):
            return None
        for end in _ROUND_LIMITS:
            if side * (end - value) >= 0 and accepted(end) and not accepted(end + side * 1e-9):
                return end
        inside, outside = value, side * 1e30
        while abs(outside - inside) > 1e-6 * max(abs(value), 1e-30) and inside != outside:
            middle = 0.5 * (inside + outside)
            inside, outside = (middle, outside) if accepted(middle) else (inside, middle)
        return inside

    return limit(-1.0), limit(1.0)


def checked_settings(plant, vector: jnp.ndarray) -> jnp.ndarray:
    """``vector``, refused if it sets a unit to what its constructor refuses.

    The check a value given by name meets (:func:`check_setting_overrides`), for
    a vector filled in by index. Only entries off the units' own values are
    checked, and the last vector accepted is not checked again. Traced
    parameters (a gradient, a jitted sweep) hold no numbers to check, and pass.

    Parameters
    ----------
    plant : Plant
        The plant, its parameter layout built.
    vector : jnp.ndarray
        The plant's full parameter vector.

    Returns
    -------
    jnp.ndarray
        ``vector``, unchanged.

    Raises
    ------
    ValueError
        When a unit refuses its values.
    """
    if is_traced(vector):
        return vector
    layout, cache = plant._parameter_layout, plant._solve_cache
    given = np.asarray(vector)
    settings = given[layout.kinetic_size :].tobytes()
    if cache.accepted_parameters == settings:
        return vector
    for name, (start, _) in layout.unit_flow_blocks.items():
        unit = plant.units.get(name)
        if unit is None:  # an influent's block: only units have limits
            continue
        own = zip(unit.flow_param_local_names(), unit.flow_param_defaults(), strict=True)
        changed = {
            n: float(given[start + i]) for i, (n, d) in enumerate(own) if given[start + i] != d
        }
        if changed:
            _check_but_for_round_off(unit, changed)
    cache.accepted_parameters = settings
    return vector


def influent_constants(series) -> dict[str, float]:
    """An influent's named constants (none for a measured record).

    Parameters
    ----------
    series : InfluentSeries or InfluentExpression
        The influent.

    Returns
    -------
    dict of str to float
        Name to value, in the order given.
    """
    return dict(series.constants or {}) if isinstance(series, InfluentExpression) else {}


def parameter_owners(self) -> dict:
    """What holds each operating-parameter block of a plant, in layout order.

    Bound onto ``Plant`` as ``_parameter_owners``: the units (in evaluation
    order), then each influent that carries a temperature or names constants
    (its :class:`InfluentParameters`). The layout, the defaults and the names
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
        carries_temperature = series.T is not None
        constants = influent_constants(series)
        if carries_temperature or constants:
            owners[name] = InfluentParameters(name, carries_temperature, constants)
    return owners


def _influent_block(plant, name: str, params_full: jnp.ndarray) -> tuple[int, int]:
    """An influent's parameter block in ``params_full``: its start and size.

    Its offset (when it carries a temperature), then its constants; size 0 when
    the vector holds no slot for it."""
    start, size = plant._parameter_layout.unit_flow_blocks.get(name, (0, 0))
    return (start, 0) if params_full.shape[0] < start + size else (start, size)


def influent_constant_values(plant, name: str, params_full: jnp.ndarray) -> dict | None:
    """The values a plant influent's named constants take in ``params_full``.

    Read from ``"<name>.<constant>"``; ``None`` (the values the influent was
    given) when it names none or the vector holds no slot for it. The one
    reading of them, for :func:`influent_stream` and the switch times a solve
    steps onto (:func:`~aquakin.plant.dynamic_solve.sampled_rhs`).

    Parameters
    ----------
    plant : Plant
        The plant.
    name : str
        The influent.
    params_full : jnp.ndarray
        The plant's parameter vector, possibly traced.

    Returns
    -------
    dict of str to jnp.ndarray, or None
    """
    constants = influent_constants(plant.influents[name])
    start, size = _influent_block(plant, name, params_full)
    if not (size and constants):
        return None
    first = start + size - len(constants)
    return {c: params_full[first + i] for i, c in enumerate(constants)}


def influent_stream(plant, name: str, t, params_full: jnp.ndarray, override: dict | None):
    """A plant influent's stream at ``t``, read with its plant parameters.

    The one place the plant samples an influent, for its right-hand side, its
    stream reconstruction and every report of the influent. An influent's
    expressions read its named constants from ``"<name>.<constant>"`` in
    ``params_full``, and one carrying a temperature is shifted by its
    ``"<name>.T_offset"`` (0 when the vector holds no slot, an exact no-op;
    a vector without the influent's block reads the constants given). An
    ``override`` may replace the sample's ``Q``, ``C`` or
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
    start, size = _influent_block(plant, name, params_full)
    values = influent_constant_values(plant, name, params_full)
    base = series.at(t) if values is None else series.at(t, values)
    ov = override or {}
    Q = ov.get("Q", base.Q) * ov.get("Q_scale", 1.0)
    C = ov.get("C", base.C) * ov.get("C_scale", 1.0)
    T = ov.get("T", base.scalars.get("T"))
    if T is not None and size > len(influent_constants(series)):
        T = T + params_full[start]
    return Stream(Q=Q, C=C, model=series.model, scalars=make_scalars(**{**base.scalars, "T": T}))


def plant_influent_over_times(plant, name: str, t, params=None, design: dict | None = None):
    """A plant influent's flow, concentrations and temperature over a time grid.

    One :func:`jax.vmap` of :func:`influent_stream` over the times, so a report
    reads the influent the solve did: its named constants and its temperature
    offset from ``params``.

    Parameters
    ----------
    plant : Plant
        The plant.
    name : str
        The influent.
    t : array-like
        The times on the plant clock, shape ``(n_t,)``.
    params : array-like, optional
        The plant's parameters (a kinetic-only vector is padded); its defaults
        when ``None``.
    design : dict, optional
        The influent override a solution was solved under (its ``_design``).

    Returns
    -------
    Q : jnp.ndarray
        The flow, shape ``(n_t,)``.
    C : jnp.ndarray
        The concentrations, shape ``(n_t, n_species)``.
    T : jnp.ndarray or None
        The temperature, shape ``(n_t,)``, or ``None`` when the influent carries
        none.
    """
    params_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    override = (design or {}).get("influent", {}).get(name)

    def parts(time):
        stream = influent_stream(plant, name, time, params_full, override)
        return stream.Q, stream.C, stream.scalars.get("T")

    return jax.vmap(parts)(jnp.asarray(t, dtype=float))


def influent_with_parameters(plant, name: str, params):
    """The influent ``name`` with its named constants at their values in ``params``.

    For a check made before a solve, which samples the influent itself (an SBR
    comparing its feed with its fill schedule). An influent without constants,
    and a traced ``params`` (whose values are not known), give the influent as
    added, with the constants it was given.

    Parameters
    ----------
    plant : Plant
        The plant.
    name : str
        The influent.
    params : array-like
        The plant's parameters.

    Returns
    -------
    InfluentSeries or InfluentExpression
        The influent.
    """
    series = plant.influents[name]
    constants = influent_constants(series)
    block = plant._parameter_layout.unit_flow_blocks.get(name)
    if not constants or block is None or is_traced(params):
        return series
    values = plant._coerce_params(params)
    first = block[0] + block[1] - len(constants)
    return dataclasses.replace(
        series, constants={c: float(values[first + i]) for i, c in enumerate(constants)}
    )
