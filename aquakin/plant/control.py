"""Feedback control units for plant-wide simulation.

Control is layered on the material flowsheet with a small *signal bus*: a
controller reads a measured variable from one of its (material) input streams,
carries any controller state (the PI integral) as part of the plant state, and
writes a named scalar **signal**; an actuated unit (e.g. an aerated CSTR under
dissolved-oxygen control) reads that signal in its ``rhs``. The plant evaluates
``signal_outputs`` on every controller each RHS call and threads the resulting
signal bus into every unit's ``rhs`` as ``signals`` -- see ``Plant._rhs``.

Two controllers ship: :class:`PIController`, a PI loop with back-calculation
anti-windup (the BSM1/BSM2 dissolved-oxygen / kLa controller form), and
:class:`ExpressionController`, a stateless control law written as an expression
(:mod:`aquakin.plant.control_law`). A law may read signals other controllers
publish; the plant runs each producer after those it reads
(:func:`aquakin.plant.signal_bus.order_signal_producers`).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.core.hints import did_you_mean
from aquakin.core.time_expr import CONSTANTS
from aquakin.plant._constants import check_not_negative
from aquakin.plant.control_law import (
    CHANNELS,
    ControlLaw,
    ControlLawError,
    compile_law,
    measured_law_text,
)
from aquakin.plant.derived import derived, settings
from aquakin.plant.errors import WiringError
from aquakin.plant.flow_setpoint import FlowParameterized
from aquakin.plant.state_layout import StateLayout, scalar
from aquakin.plant.streams import Stream
from aquakin.plant.units import DeclaredStateUnit, StatelessUnit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


def check_sensed_model(owner: str, model, sensed, what: str) -> None:
    """Refuse a sensed stream whose model orders its species differently.

    A controller resolves species indices against its own ``model``; they index
    the right species only if the sensed stream shares that ordering. The models
    are static, so this is a trace-time check (it fires on the first solve, not
    every step); the ``is`` short-circuit keeps the common same-instance case
    free, while two instances of the same model (same species order) are still
    accepted.

    Parameters
    ----------
    owner : str
        The controller, for the message (``"PIController 'do'"``).
    model : CompiledModel
        The model its indices were resolved in.
    sensed : CompiledModel
        The sensed stream's model.
    what : str
        What was resolved, for the message.

    Raises
    ------
    ValueError
        If the two models list different species.
    """
    if sensed is not model and getattr(sensed, "species", None) != model.species:
        raise ValueError(
            f"{owner} senses a stream in model '{getattr(sensed, 'name', '?')}', but "
            f"{what} was resolved in model '{model.name}' with a different species "
            f"ordering -- it would read the wrong species. Build the controller with "
            f"the sensed unit's model."
        )


class ReadsSensedModel:
    """Mixin of the units whose measured value is a law of a sensed stream
    (:class:`~aquakin.plant.units.SensedModelReader`): the consuming unit has a
    ``model`` and compiles its ``_law`` from it."""

    model: CompiledModel | None

    @property
    def weighs_contents(self) -> bool:
        """Whether it measures a channel (``TKN``), which weighs species by their
        contents, rather than single species or a signal."""
        law = self._law  # type: ignore[attr-defined]  # the consuming unit's
        return law is not None and bool(law.channels)

    def in_sensed_model(self, model: CompiledModel):
        """The unit with its law read in ``model``, the sensed stream's.

        A copy that shares the settings, the clock and what is derived from
        them; its law is compiled once per model and kept with this unit.

        Parameters
        ----------
        model : CompiledModel
            A model with the same species as the unit's own.

        Returns
        -------
        Unit

        Raises
        ------
        ControlLawError
            If ``model`` cannot give a channel the law reads.
        """
        reader = copy.copy(self)
        reader.model = model
        reader.__dict__["_law_memo"] = self.__dict__.get("_sensed_law_memo")
        _ = reader._law  # type: ignore[attr-defined]  # the consuming unit's
        self.__dict__["_sensed_law_memo"] = reader.__dict__["_law_memo"]
        return reader


@dataclass
class PIController(ReadsSensedModel, DeclaredStateUnit, FlowParameterized):
    """A PI controller with back-calculation anti-windup.

    Reads ``measured_species`` from the stream on ``input_port`` (e.g. the
    dissolved oxygen ``SO`` in the sensed reactor's outlet, or a measurement
    channel such as ``NOx``, the nitrite plus nitrate), or the signal
    ``measured_signal`` (a :class:`~aquakin.plant.sensor.Sensor`'s reading),
    drives the controller output toward ``setpoint``, and publishes the
    (saturated) output as the signal ``signal_name`` for actuated units to
    consume::

        u     = offset + Kp*e + x_i,   e = setpoint - measured
        u_sat = clip(u, out_min, out_max)
        dx_i/dt = (Kp/Ti)*e + (1/Tt)*(u_sat - u)      # tracking anti-windup

    The single integrator state ``x_i`` is the integral *contribution to the
    output* (already scaled), so the anti-windup term has consistent units.

    Parameters
    ----------
    name : str
    model : CompiledModel or None
        Model of the sensed stream (to resolve ``measured_species``); ``None``
        with ``measured_signal``.
    measured_species : str or None
        What is read from the sensed inlet stream: a species (``"SO"``) or a
        measurement channel (``"NOx"``, ``"TSS"``, ``"COD"``, ``"TN"``,
        ``"TKN"``, ``"TP"``), whose weights follow the run's composition
        parameters as a :class:`~aquakin.plant.sensor.Sensor`'s do. ``None``
        with ``measured_signal``. Exactly one of ``measured_species`` and
        ``measured_signal``.
    setpoint : float
        Target value for the measured variable. A plant parameter,
        ``"<controller>.setpoint"``: the DO setpoint of an ``Aeration`` with
        ``do_setpoint`` is ``"<tank>_aeration.setpoint"`` (or its shared
        ``controller`` id's), the setpoint of a feedback ``DosingUnit``
        ``"<unit>_dosing.setpoint"``.
    Kp : float
        Proportional gain (output per unit of the measured variable). BSM2's DO
        loop uses 25. ``Kp``, ``Ti``, ``Tt`` (with anti-windup) and ``offset`` are
        plant parameters, ``"<controller>.Kp"`` and so on, like ``setpoint``.
    Ti : float
        Integral time (d, on the plant's clock). BSM2's DO loop uses 0.002.
    signal_name : str
        Name under which the output is published on the signal bus.
    input_port : str

    Other Parameters
    ----------------
    Tt : float
        Anti-windup tracking time (d, on the plant's clock). BSM2's DO loop
        uses 0.001.
    offset : float
        Output bias (the output when ``e`` and the integral are zero).
    out_min, out_max : float
        Output saturation limits (e.g. kLa in [0, kLa_max]).
    use_antiwindup : bool
        If False, the integrator is the plain ``(Kp/Ti)*e`` (no tracking term).
    measured_signal : str, optional
        A signal on the plant's bus to control instead of a species, such as a
        :class:`~aquakin.plant.sensor.Sensor`'s reading. The controller then has
        no input port, and ``model`` and ``measured_species`` are ``None``.
    """

    name: str
    model: CompiledModel | None
    measured_species: str | None
    setpoint: float
    Kp: float
    Ti: float
    Tt: float
    offset: float
    out_min: float
    out_max: float
    signal_name: str
    use_antiwindup: bool = True
    input_port: str = "measured"
    measured_signal: str | None = field(default=None, metadata={"written_when_set": True})

    parameter_settings = ("setpoint", "Kp", "Ti", "Tt", "offset")

    def __post_init__(self) -> None:
        _ = self._law  # read now, so a setting it refuses is refused here

    @property
    def _law(self) -> ControlLaw | None:
        """The measured species or channel as a compiled law (``None`` for a
        controller on a signal), of the live settings: checked and compiled
        afresh when one is edited (:func:`~aquakin.plant.derived.derived`).

        Raises
        ------
        ValueError
            If the settings are refused (see :meth:`_compile_law`).
        """
        return derived(self, "_law_memo", settings(self), self._compile_law)

    def _compile_law(self) -> ControlLaw | None:
        """Check the settings and compile :attr:`_law` from them."""
        what = f"PIController '{self.name}'"
        law = None
        if (self.measured_species is None) == (self.measured_signal is None):
            raise ValueError(
                f"{what} requires exactly one of measured_species= (a species of the "
                f"sensed stream) and measured_signal= (a signal on the bus)."
            )
        if self.measured_signal is not None:
            if self.model is not None:
                raise ValueError(
                    f"{what} controls the signal '{self.measured_signal}' and senses no "
                    f"stream; leave model= unset."
                )
        elif self.model is None:
            raise ValueError(
                f"{what} reads '{self.measured_species}' but has no model=; give it the "
                f"sensed stream's model."
            )
        else:
            measured = self.measured_species
            assert measured is not None, "exactly one of the two is set (checked above)"
            text = measured_law_text(measured, self.model, what)
            if text is None:
                hint = did_you_mean(measured, [*self.model.species, *CHANNELS])
                raise ValueError(
                    f"{what}: measured species '{measured}' not in model "
                    f"'{self.model.name}', and not a measurement channel "
                    f"({', '.join(CHANNELS)}).{hint}"
                )
            law = compile_law(text, {}, self.model, what=what)
        if self.measured_signal is None:  # what a stream holds, unlike any signal, is not negative
            check_not_negative(what, setpoint=self.setpoint)
        if self.Ti <= 0.0:
            raise ValueError(f"PIController '{self.name}': Ti must be > 0.")
        if not self.out_min <= self.out_max:
            raise ValueError(
                f"PIController '{self.name}': out_min ({self.out_min}) must not exceed "
                f"out_max ({self.out_max})."
            )
        if self.use_antiwindup and self.Tt <= 0.0:
            raise ValueError(f"PIController '{self.name}': Tt must be > 0 with anti-windup.")
        return law

    def _setpoint_values(self) -> dict[str, float | str]:
        """The setpoint and the tuning; ``Tt`` only with anti-windup, where it acts."""
        values = super()._setpoint_values()
        if not self.use_antiwindup:
            values.pop("Tt")
        return values

    def state_layout(self) -> StateLayout:
        """The declared state layout: the ``integral``, which holds no material
        and is signed: at steady state it is the output less the offset,
        negative when the loop needs less than the offset."""
        return StateLayout.of((scalar("integral", signed=True),))

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """None: the integral holds no material."""
        return {}

    @property
    def signal_names(self) -> tuple[str, ...]:
        """Control-signal names this unit publishes to the bus (see
        :meth:`signal_outputs`). Lets the plant validate that consuming units'
        signal references resolve."""
        return (self.signal_name,)

    @property
    def required_signals(self) -> tuple[str, ...]:
        """The signal the controller reads, with ``measured_signal``."""
        return () if self.measured_signal is None else (self.measured_signal,)

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port] if self.measured_signal is None else []

    def species_read(self, port: str) -> frozenset[str]:
        """The measured species, or every species a measured channel weights
        (:class:`~aquakin.plant.units.SpeciesReader`)."""
        if self.measured_species is None:
            return frozenset()
        law = self._law
        assert self.model is not None and law is not None, "a measured species has its model"
        return law.species_read(self.model.species)

    @property
    def output_ports(self) -> list[str]:
        return []  # produces a signal, not a material stream

    def initial_state(self) -> jnp.ndarray:
        return jnp.zeros((1,))

    def _measured(self, inputs: dict[str, Stream], params, signals: dict | None):
        """The controlled value: the measured species or channel of the sensed
        stream, or the measured signal."""
        if self.measured_signal is not None:
            if signals is None:
                raise ValueError(
                    f"PIController '{self.name}' reads the signal '{self.measured_signal}' "
                    f"but no control-signal bus was supplied; solve it inside its plant."
                )
            return signals[self.measured_signal]
        stream = inputs[self.input_port]
        # The law was compiled against ``self.model``; it reads the right species
        # only if the sensed stream shares that model's species ordering.
        check_sensed_model(
            f"PIController '{self.name}'",
            self.model,
            stream.model,
            f"its measured_species '{self.measured_species}'",
        )
        law = self._law
        assert law is not None, "a controller on a stream has its law"
        # A species or a channel reads no time, so the law is read at t = 0.
        return law(0.0, stream.C, {}, params)

    def _output(self, state: jnp.ndarray, inputs: dict[str, Stream], params=None, signals=None):
        """Return ``(u, u_sat, e)``: raw output, saturated output, error, at the
        ``setpoint`` of the unit's parameter vector ``params`` (its own when
        ``None``)."""
        measured = self._measured(inputs, params, signals)
        e = self._setting("setpoint", params) - measured
        u = self._setting("offset", params) + self._setting("Kp", params) * e + state[0]
        u_sat = jnp.clip(u, self.out_min, self.out_max)
        return u, u_sat, e

    def signal_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict:
        """Publish the saturated output; the bus so far (``signals``) is read
        only for ``measured_signal``."""
        _, u_sat, _ = self._output(state, inputs, params, signals)
        return {self.signal_name: u_sat}

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict:
        return {}  # no material outputs

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        return {}

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        u, u_sat, e = self._output(state, inputs, params, signals)
        dxi = (self._setting("Kp", params) / self._setting("Ti", params)) * e
        if self.use_antiwindup:
            dxi = dxi + (1.0 / self._setting("Tt", params)) * (u_sat - u)
        return jnp.reshape(dxi, (1,))


@dataclass
class ExpressionController(ReadsSensedModel, StatelessUnit, FlowParameterized):
    """A stateless controller whose output is a law written as an expression.

    The law is read once, at construction, into plain JAX arithmetic, and its
    value is published as the signal ``signal_name`` every right-hand-side call::

        ExpressionController(
            "nh4_loop", model=asm1, signal_name="kla_tank3",
            law="clip(offset + Kp*([SNH] - sp), 0, 240)",
            constants={"Kp": 40.0, "sp": 1.0, "offset": 120.0},
        )

    A law reads ``[species]`` and the measurement channels ``TSS``, ``COD``,
    ``TN``, ``TKN``, ``NOx`` and ``TP`` of the stream on its ``measured`` port
    (the channel weights follow the run's composition parameters), its
    ``constants``, the plant clock ``t``, ``pi`` and ``e``, and by bare name any
    signal another unit publishes, so one law can cascade from another's
    output; the plant runs it after the producers it reads. Limits go in the law
    with ``clip``; there is no ``if``. See :mod:`aquakin.plant.control_law`.
    Every setting but ``name`` is passed by keyword.

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel, optional
        Model of the sensed stream, which the law's species and channels are read
        in. ``None`` (the default) senses nothing: the controller then has no
        input port, and its law reads only constants, ``t`` and signals.
    signal_name : str
        Name under which the law's value is published on the signal bus.
    law : str
        The control law, e.g. ``"clip(offset + Kp*([SNH] - sp), 0, 240)"``.
    constants : dict[str, float]
        Named numbers the law uses (gains, setpoints, bounds). Each is a plant
        parameter, ``"<controller>.<name>"`` (``"nh4_loop.Kp"``), that the law
        reads at every evaluation.
    """

    name: str
    _: KW_ONLY
    model: CompiledModel | None = None
    signal_name: str
    law: str
    constants: dict[str, float] = field(default_factory=dict)

    def _setpoint_values(self) -> dict[str, float | str]:
        """The law's named constants, in the order given."""
        return dict(self.constants)

    def __post_init__(self) -> None:
        self.constants = {str(k): float(v) for k, v in self.constants.items()}
        _ = self._law  # read now, so a law that cannot be read is refused here

    @property
    def _law(self) -> ControlLaw:
        """The compiled law of the live settings, compiled afresh when one is
        edited (:func:`~aquakin.plant.derived.derived`).

        Raises
        ------
        ControlLawError
            If ``signal_name`` is a channel's name or the law cannot be read.
        """
        return derived(self, "_law_memo", settings(self), self._compile_law)

    def _compile_law(self) -> ControlLaw:
        """Check the settings and compile :attr:`_law` from them."""
        what = f"ExpressionController '{self.name}'"
        if self.signal_name in CHANNELS:
            raise ControlLawError(
                f"{what}: signal_name '{self.signal_name}' is the name of a measurement "
                f"channel, which a law reads as the channel; choose another name."
            )
        return compile_law(self.law, self.constants, self.model, what=what)

    @property
    def signal_names(self) -> tuple[str, ...]:
        """The one signal this unit publishes."""
        return (self.signal_name,)

    @property
    def required_signals(self) -> tuple[str, ...]:
        """The signals the law reads from the bus, which the plant computes first."""
        return self._law.signals

    @property
    def input_ports(self) -> list[str]:
        return ["measured"] if self.model is not None else []

    def species_read(self, port: str) -> frozenset[str]:
        """The species the law reads from its measured stream, directly or
        through a channel (:class:`~aquakin.plant.units.SpeciesReader`)."""
        return frozenset() if self.model is None else self._law.species_read(self.model.species)

    @property
    def output_ports(self) -> list[str]:
        return []  # produces a signal, not a material stream

    def check_signals(self, published: Mapping[str, str]) -> None:
        """Check the law's names against the signals the plant publishes.

        Parameters
        ----------
        published : mapping of str to str
            Every published signal, to the unit that publishes it.

        Raises
        ------
        ControlLawError
            If the law reads a name that is none of its constants, a channel,
            ``t``, ``pi``, ``e`` or a published signal (with a "did you mean"),
            or a name that is both a published signal and a channel or constant.
        """
        what = f"ExpressionController '{self.name}'"
        for name in (*self._law.channels, *self.constants):
            if name in published:
                role = "measurement channel" if name in CHANNELS else "constant"
                raise ControlLawError(
                    f"{what}: '{name}' is both a {role} of its law and a signal "
                    f"'{published[name]}' publishes, so the law cannot tell which it "
                    f"reads. Rename the signal or the constant."
                )
        known = [*self.constants, *CHANNELS, "t", *CONSTANTS, *published]
        for name in self._law.signals:
            if name not in published:
                raise ControlLawError(
                    f"{what}: its law reads '{name}', which is not one of its constants, "
                    f"a measurement channel, 't', 'pi', 'e' or a signal a unit of this "
                    f"plant publishes.{did_you_mean(name, known)}"
                )

    def setpoint_switch_times(self, params_unit) -> jnp.ndarray:
        """The times at which the law's ``step`` calls of the clock switch
        (:meth:`~aquakin.plant.control_law.ControlLaw.switch_times`), its
        constants read from ``params_unit`` as :meth:`signal_outputs` reads
        them, so a solve ends a step on each and a short pulse in the law is
        not stepped over (:class:`~aquakin.plant.units.SwitchingSetpointUnit`).

        Parameters
        ----------
        params_unit : jnp.ndarray or None
            The unit's parameter vector, possibly traced.

        Returns
        -------
        jnp.ndarray
            The switch times on the plant's clock, unsorted, shape ``(n,)``.
        """
        return self._law.switch_times(self._constant_values(params_unit))

    def setpoint_repeating_switches(self, params_unit) -> jnp.ndarray:
        """The switches that repeat (:func:`~aquakin.core.time_expr.clock_switches`),
        on the plant's clock: rows of a time and a period, shape ``(n, 2)``."""
        return self._law.repeating_switches(self._constant_values(params_unit))

    def unlocated_switches(self) -> list[str]:
        """The law, when a call of the clock in it switches at a time a solve cannot
        find (:class:`~aquakin.plant.units.UnlocatedSwitchUnit`)."""
        return [self.law] if self._law.unlocated_switches else []

    def switch_constants(self) -> frozenset[str]:
        """The law's named constants that set when it switches
        (:class:`~aquakin.plant.units.SwitchConstantUnit`)."""
        return self._law.switch_constants

    def _constant_values(self, params) -> dict:
        """Each of the law's named constants at the unit's parameter vector."""
        return {name: self._setting(name, params) for name in self.constants}

    def signal_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict:
        """Publish the law's value, read against the bus so far (``signals``)."""
        C = None
        if self._law.reads_stream:
            stream = inputs.get("measured")
            if stream is None:
                raise WiringError(
                    f"ExpressionController '{self.name}' reads the sensed stream, but "
                    f"nothing is connected to its 'measured' port. Connect the sensed "
                    f"unit: plant.connect('<unit>.out', '{self.name}.measured')."
                )
            check_sensed_model(
                f"ExpressionController '{self.name}'", self.model, stream.model, "its law"
            )
            C = stream.C
        return {
            self.signal_name: self._law(t, C, signals or {}, params, self._constant_values(params))
        }

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict:
        return {}  # no material outputs

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        return {}
