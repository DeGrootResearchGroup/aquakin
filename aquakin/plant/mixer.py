"""Stateless flow-routing units: MixerUnit and the flow splitters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from aquakin.core.kernels import at_least
from aquakin.plant._constants import EPS_Q
from aquakin.plant._flow_split import negative_setpoint
from aquakin.plant.flow_setpoint import FlowParameterized, NamedConstantsUnit
from aquakin.plant.streams import FLOW_ROUND_OFF, Stream, mixed_feed, mixed_scalars
from aquakin.plant.units import StatelessUnit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


@dataclass
class MixerUnit(StatelessUnit):
    """Combines two or more input streams into a single output stream by
    mass balance: ``Q_out = sum(Q_in_i)``, ``C_out = sum(Q_in_i * C_in_i) / Q_out``.

    Stateless. All input streams must reference the same kinetic model
    (translators are applied upstream by the plant).

    Parameters
    ----------
    name : str
        Unit identifier.
    input_port_names : list[str]
        Names of the input ports. Order is not significant for the
        computation, but the plant uses them when wiring connections.
    model : CompiledModel
        Model of all input streams and the single output stream.
    """

    name: str
    input_port_names: list[str]
    model: CompiledModel

    # state_size / initial_state / rhs come from StatelessUnit.

    @property
    def input_ports(self) -> list[str]:
        return list(self.input_port_names)

    @property
    def output_ports(self) -> list[str]:
        # List-returning property to match the Unit Protocol (list[str]) and the
        # CSTR / clarifier units; the single output port is always "out".
        return ["out"]

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        Q_total, C_out = mixed_feed(inputs, self.input_port_names)
        # Side-channel scalars: the outlet temperature is the flow-weighted inlet
        # temperature (a heat balance) and the indicator density the same
        # flow-weighted mass balance -- both from the one shared combiner, over the
        # inlets that carry each (an agnostic or zero-flow-seed inlet is ignored
        # rather than poisoning the mix).
        scalars_out = mixed_scalars(inputs, self.input_port_names)
        return {"out": Stream(Q=Q_total, C=C_out, model=self.model, scalars=scalars_out)}

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Output port flows from input port flows (the linear flow rule).

        Used by ``Plant`` to resolve the recycle-flow network cheaply and
        exactly, decoupled from the (expensive) concentration computation.
        """
        Q_total = jnp.zeros(())
        for name in self.input_port_names:
            Q_total = Q_total + input_flows[name]
        return {"out": Q_total}


@dataclass
class _SplitterBase(StatelessUnit, FlowParameterized):
    """Shared base for the stateless flow splitters.

    A splitter routes one input stream (port ``"in"``) into several outputs,
    partitioning **only the flow**: concentration and every side-channel scalar
    pass through unchanged on each outlet (a passive split). The three concrete
    splitters differ only in *how* the flow is partitioned -- a fixed fraction
    (:class:`RatioSplitter`), fixed absolute pump setpoints with a remainder
    (:class:`SetpointSplitter`), or a threshold diversion
    (:class:`ThresholdSplitter`) -- so each is a distinct type carrying exactly
    the fields its rule needs, rather than one unit multiplexing on which of five
    mutually-exclusive optional fields happened to be supplied. Picking the class
    *is* picking the mode; the required fields are non-optional, so an incomplete
    or mixed configuration is a construction error, not a runtime guard.

    ``state_size`` / ``initial_state`` / ``rhs`` come from :class:`StatelessUnit`.
    """

    name: str
    model: CompiledModel

    @property
    def input_ports(self) -> list[str]:
        # List-returning property to match the Unit Protocol (list[str]); the
        # single input port is always "in".
        return ["in"]

    def _outlet(self, Q: jnp.ndarray, s_in: Stream) -> Stream:
        """One passive-split outlet: the partitioned flow ``Q`` carrying the
        inlet's concentration and side-channel ``scalars`` (temperature, indicator
        density, ...) unchanged."""
        return Stream(Q=Q, C=s_in.C, model=self.model, scalars=s_in.scalars)


@dataclass
class RatioSplitter(_SplitterBase):
    """Splits the inlet flow into fixed *fractions*: each output gets
    ``ratio * Q_in``, the fractions summing to 1. A passive split -- concentration
    and side-channel scalars are preserved on every outlet.

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel
    output_port_ratios : dict[str, float]
        Output port name -> fraction of inlet flow. Must sum to 1. Each port's
        fraction but the last is the plant parameter ``"<unit>.<port>"``; the
        last port takes what the others leave, so the fractions keep their sum.
    """

    output_port_ratios: dict[str, float]

    def __post_init__(self) -> None:
        negative = {p: r for p, r in self.output_port_ratios.items() if not r >= 0.0}
        if negative:
            raise ValueError(
                f"RatioSplitter '{self.name}' ratios must be non-negative fractions of the "
                f"inlet flow; got {negative}."
            )
        total = sum(self.output_port_ratios.values())
        if not (abs(total - 1.0) < 1e-9):
            raise ValueError(f"RatioSplitter '{self.name}' ratios must sum to 1.0; got {total}")

    @property
    def output_ports(self) -> list[str]:
        return list(self.output_port_ratios.keys())

    def _setpoint_values(self) -> dict[str, float | str]:
        """The fraction of every port but the last."""
        return dict(list(self.output_port_ratios.items())[:-1])

    def check_setting_values(self, values: dict[str, float]) -> None:
        """Refuse fractions outside ``[0, 1]``, or ones that leave the last
        port a negative share.

        Parameters
        ----------
        values : dict[str, float]
            Port name to its overridden fraction (every port but the last).

        Raises
        ------
        ValueError
            When a fraction is outside ``[0, 1]`` or the fractions sum past 1.
        """
        outside = {p: r for p, r in values.items() if not 0.0 <= r <= 1.0}
        if outside:
            raise ValueError(
                f"RatioSplitter '{self.name}' fractions must be in [0, 1]; got {outside}."
            )
        *free, last = self.output_port_ratios
        total = sum(values.get(port, self.output_port_ratios[port]) for port in free)
        if total > 1.0 + 1e-9:
            raise ValueError(
                f"RatioSplitter '{self.name}' fractions of {free} sum to {total}, past 1, "
                f"which would leave port '{last}' a negative flow."
            )

    def check_setting_alone(self, name: str, value: float) -> None:
        """Refuse a fraction outside ``[0, 1]``. Within it the others can give way."""
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"RatioSplitter '{self.name}' fraction '{name}' must be in [0, 1]; got {value}."
            )

    def settings_within_shared_limit(
        self, values: dict[str, float], free: set[str]
    ) -> dict[str, float]:
        """The fractions being fitted, scaled into what those held leave of the feed
        where they sum past it (:class:`~aquakin.plant.units.SharedLimitUnit`).

        With none held these are the fractions the splitter ran at (:meth:`_ratios`).
        They end a hair inside the limit, where the split has its slope towards it.
        """
        fitted = {port: values[port] for port in free}
        left = max(1.0 - sum(v for port, v in values.items() if port not in free), 0.0)
        total = sum(fitted.values())
        if total <= left:
            return fitted
        return {port: v * left / total * (1.0 - 1e-12) for port, v in fitted.items()}

    def _ratios(self, params) -> dict[str, jnp.ndarray]:
        """Each port's fraction at the unit's parameter vector ``params`` (its own
        when ``None``). The last port's is its given fraction less the others'
        change from theirs, so the sum is kept and, at the given fractions, it is
        exactly the given value.

        A traced vector (an optimizer step) is not checked, so the fractions
        are bounded instead: a negative one is taken as 0, and fractions summing
        past 1 are scaled down to sum to 1, leaving the last port none. Within
        those bounds the fractions are used unchanged.

        Each bound is a ``where`` on the strict inequality, not a ``maximum``: a
        fraction exactly on a bound (a closed bypass, everything to one port)
        keeps the derivative it has inside the bounds, which conserves flow,
        where a ``maximum`` would split it in half at the tie."""
        given = self.output_port_ratios
        *free, last = given
        ratios = {port: at_least(self._setting(port, params), 0.0) for port in free}
        total = sum(ratios.values(), jnp.asarray(0.0))
        # Summing to exactly 1 is inside the bounds, so the tie takes the constant.
        scale = jnp.where(total > 1.0, total, 1.0)
        ratios = {port: r / scale for port, r in ratios.items()}
        moved = sum((ratios[port] - given[port] for port in free), jnp.asarray(0.0))
        return {**ratios, last: at_least(given[last] - moved, 0.0)}

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        s_in = inputs["in"]
        return {
            port: self._outlet(s_in.Q * ratio, s_in) for port, ratio in self._ratios(params).items()
        }

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Output port flows: each a fixed fraction of the inlet flow (affine)."""
        Q_in = input_flows["in"]
        return {port: Q_in * ratio for port, ratio in self._ratios(params).items()}


@dataclass
class SetpointSplitter(_SplitterBase, NamedConstantsUnit):
    """Splits the inlet flow into fixed absolute *setpoint* flows plus a remainder.

    The named outputs are *flow-controlled pumps* delivering fixed absolute
    setpoint flows (m³/d); ``remainder_port`` takes whatever is left
    (``Q_in - sum(setpoints)``). This is the correct model for the BSM recycle
    pumps (internal recycle, RAS, wastage), whose volumetric flows are held
    constant regardless of influent -- see :func:`build_bsm1`. A fixed *fraction*
    of throughput (:class:`RatioSplitter`), by contrast, makes the recycle-flow
    loop gain near-singular off the design influent and the plant blows up under
    dynamic flow.

    If the feed transiently drops *below* the total setpoint the **material**
    streams (:meth:`compute_outputs`) share the available flow proportionally
    (``q·min(1, Q_in/Σsetpoints)``) with a zero remainder, so the unit never
    carries more than it receives. The recycle-flow rule (:meth:`flow_outputs`)
    stays the exact *affine* ``Q_in − Σsetpoints`` remainder (which the linear
    recycle solve requires); the two coincide whenever ``Q_in ≥ Σsetpoints``, true
    at any steady state. A constant setpoint is a :class:`FlowSetpoint`, so a plant
    is differentiable w.r.t. it (SRT / recycle-ratio design sweeps).

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel
    output_port_flows : dict[str, float or str]
        Output port name -> fixed setpoint flow (m³/d). A flow may be an
        expression of time (``"385 + 75*sin(2*pi*t)"``), clipped to ``>= 0``.
    remainder_port : str
        The output port carrying the remaining flow. Must not also be a setpoint
        port.
    constants : dict[str, float]
        Named numbers the settings written as expressions read (``"Q0 + A*sin(2*pi*t)"`` with ``{"Q0": 385.0, "A": 75.0}``).
        Each is the plant parameter ``"<unit>.<name>"`` (default: none).
    flow_signals : dict[str, str]
        Output port name -> control signal whose value is that pump's flow
        (m³/d), clipped to ``>= 0``: a pump a controller drives, such as BSM1's
        internal recycle under its nitrate loop (a :class:`PIController` with
        ``signal_name`` set, its output limits the pump's range). A port is in
        ``output_port_flows`` or here, not both. The recycle-flow solve reads the
        signal at the current state, so the flows stay exact (default: none).
    """

    output_port_flows: dict[str, float | str]
    remainder_port: str
    constants: dict[str, float] = field(default_factory=dict, metadata={"written_when_set": True})
    flow_signals: dict[str, str] = field(default_factory=dict, metadata={"written_when_set": True})

    def __post_init__(self) -> None:
        if (
            self.remainder_port in self.output_port_flows
            or self.remainder_port in self.flow_signals
        ):
            raise ValueError(
                f"SetpointSplitter '{self.name}': remainder_port "
                f"'{self.remainder_port}' must not also be a setpoint port."
            )
        both = sorted(set(self.output_port_flows) & set(self.flow_signals))
        if both:
            raise ValueError(
                f"SetpointSplitter '{self.name}': port(s) {both} have both a setpoint flow "
                "and a flow_signals entry; give each pump one or the other."
            )
        negative = sorted(p for p, q in self.output_port_flows.items() if negative_setpoint(q))
        if negative:
            raise ValueError(
                f"SetpointSplitter '{self.name}': setpoint flow(s) of {negative} go below "
                f"zero; a pump flow must be non-negative."
            )
        # The absolute setpoints (a fixed order) are read through one setpoint
        # each, so the recycle-flow rule and the material split share a value.
        self._flow_setpoints()  # read any expression now: a bad one fails here

    def _setpoint_values(self) -> dict[str, float | str]:
        """The per-port setpoint flows, keyed by output port."""
        return dict(self.output_port_flows)

    def settings_at(self, values: Mapping[str, float]) -> dict[str, object]:
        """The pumps' flows put in ``output_port_flows``, with the unit's own settings."""
        flows = {p: q for p, q in values.items() if p in self.output_port_flows}
        changed = {"output_port_flows": {**self.output_port_flows, **flows}} if flows else {}
        return {**super().settings_at(values), **changed}

    @property
    def output_ports(self) -> list[str]:
        return [*self.output_port_flows, self.remainder_port, *self.flow_signals]

    @property
    def required_signals(self) -> tuple[str, ...]:
        """The control signals the signal-driven pumps read from the bus."""
        return tuple(dict.fromkeys(self.flow_signals.values()))

    def flow_signal_names(self) -> tuple[str, ...]:
        """The signals the flow rule reads
        (:class:`~aquakin.plant.units.SignalFlowUnit`)."""
        return self.required_signals

    def scheduled_setpoints(self) -> tuple[str, ...]:
        """The setpoints that change during a solve: expressions of time and the
        pumps on a signal (:class:`~aquakin.plant.units.ScheduledSetpointUnit`)."""
        return (*super().scheduled_setpoints(), *self.flow_signals)

    def _pump_flows(self, params, t, signals) -> dict[str, jnp.ndarray]:
        """Every pumped port's flow: its setpoint at ``t``, or its signal.

        Raises
        ------
        ValueError
            If a pump follows a signal and ``signals`` is ``None``.
        """
        fp = self._flow_params(params)
        flows = {port: sp.resolve(fp, t) for port, sp in self._flow_setpoints().items()}
        if self.flow_signals and signals is None:
            raise ValueError(
                f"SetpointSplitter '{self.name}' pumps {sorted(self.flow_signals)} at the "
                "flow of a control signal, but no control-signal bus was supplied; "
                "solve it inside its plant, whose controller publishes "
                f"{list(self.required_signals)}."
            )
        for port, sig in self.flow_signals.items():
            flows[port] = at_least(signals[sig], 0.0)
        return flows

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        # Fixed setpoints, remainder takes what is left. When the feed is below the
        # total setpoint the setpoint ports share the available flow proportionally
        # (a flow-limited pump set), so the MATERIAL streams never carry more than
        # the unit receives -- it conserves mass -- and the remainder is then zero.
        # Identity when Q_in >= total setpoint (scale == 1), so steady-state
        # behaviour is unchanged; the scale-down only bites in a transient starve.
        # (flow_outputs stays the exact AFFINE rule the recycle-flow solve requires
        # -- it must, or the (I-A)x=b probe breaks -- and the two agree wherever the
        # unit is not starved, i.e. at any steady state.)
        s_in = inputs["in"]
        setpts = self._pump_flows(params, t, signals)
        total_set = jnp.zeros(())
        for q in setpts.values():
            total_set = total_set + q
        # A tie (a closed feed with the pumps off) is not starved: a ``where``, not a
        # ``minimum``, so the outlets have the affine rule's derivative there, and a
        # shortage of round-off counts as a tie (FLOW_ROUND_OFF).
        slack = FLOW_ROUND_OFF * s_in.Q
        share = s_in.Q / jnp.maximum(total_set, EPS_Q)
        share = jnp.where(total_set > s_in.Q + slack, share, jax.lax.stop_gradient(share))
        scale = jnp.where(total_set > s_in.Q, share, 1.0)
        outputs = {port: self._outlet(q * scale, s_in) for port, q in setpts.items()}
        outputs[self.remainder_port] = self._outlet(at_least(s_in.Q - total_set, 0.0, slack), s_in)
        return outputs

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Output port flows: the fixed setpoints plus the exact AFFINE remainder
        ``Q_in - sum(setpoints)`` (which the linear recycle solve requires). The
        remainder may go negative in a transient starve, harmless for the linear
        flow solve; the conserving scale-down lives in :meth:`compute_outputs`, and
        the two agree wherever the unit is not starved."""
        Q_in = input_flows["in"]
        t = None if ctx is None else ctx.t
        signals = None if ctx is None else ctx.signals
        out = self._pump_flows(params, t, signals)
        out[self.remainder_port] = Q_in - sum(out.values())
        return out


@dataclass
class ThresholdSplitter(_SplitterBase, NamedConstantsUnit):
    """Diverts inlet flow *above* a threshold, passing the rest through.

    Inlet flow above ``threshold`` goes to ``threshold_port``
    (``max(Q_in - threshold, 0)``) and the rest (``min(Q_in, threshold)``) to
    ``remainder_port``. This is the BSM2 hydraulic influent bypass (flow above a
    limit diverted around the treatment). The split is piecewise-linear (a kink at
    ``threshold``), so the exact recycle-flow solve (:meth:`Plant._resolve_flows`)
    is only exact when the inlet flow is *independent of the recycle flows* -- e.g.
    fed directly by an external influent, as in :func:`build_bsm2`. The threshold
    is a :class:`FlowSetpoint` when constant, so a plant is differentiable w.r.t. it.

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel
    threshold : float or str
        Inlet-flow limit (m³/d). May be an expression of time, clipped to
        ``>= 0``.
    threshold_port : str
        The output port carrying the above-threshold flow.
    remainder_port : str
        The output port carrying the remaining (below-threshold) flow. Must differ
        from ``threshold_port``.
    constants : dict[str, float]
        Named numbers the settings written as expressions read (``"Q0*(1 + 0.2*sin(2*pi*t))"`` with ``{"Q0": 60000.0}``).
        Each is the plant parameter ``"<unit>.<name>"`` (default: none).
    """

    threshold: float | str
    threshold_port: str
    remainder_port: str
    constants: dict[str, float] = field(default_factory=dict, metadata={"written_when_set": True})

    parameter_settings = ("threshold",)

    def __post_init__(self) -> None:
        if self.threshold_port == self.remainder_port:
            raise ValueError(
                f"ThresholdSplitter '{self.name}': threshold_port and remainder_port must differ."
            )
        self._flow_setpoints()  # read any expression now: a bad one fails here

    @property
    def output_ports(self) -> list[str]:
        return [self.threshold_port, self.remainder_port]

    def _limit(self, params, t) -> jnp.ndarray:
        return self._setting("threshold", params, t)

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        s_in = inputs["in"]
        above = at_least(s_in.Q - self._limit(params, t), 0.0)
        return {
            self.threshold_port: self._outlet(above, s_in),
            self.remainder_port: self._outlet(s_in.Q - above, s_in),
        }

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Output port flows: the above/below-threshold split (piecewise-linear)."""
        Q_in = input_flows["in"]
        limit = self._limit(params, None if ctx is None else ctx.t)
        above = at_least(Q_in - limit, 0.0)
        return {self.threshold_port: above, self.remainder_port: Q_in - above}
