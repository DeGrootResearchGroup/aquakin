"""Measuring instruments: a reading that lags what it measures.

A :class:`Sensor` passes a measured value -- a species or a measurement channel
of a stream, or a signal on the plant's bus -- through ``order`` first-order
lags in series, each with time constant ``tau``, clips the last to the
instrument's range and publishes it as a signal::

    dm_1/dt = (x - m_1) / tau
    dm_k/dt = (m_{k-1} - m_k) / tau,      k = 2..order
    reading = clip(m_order + noise(t), out_min, out_max)

A step in ``x`` reaches the reading as the Erlang distribution function: after
``order`` lags the response to a unit step is
``1 - exp(-t/tau) * sum_{k<order} (t/tau)^k / k!``.

The reading depends on the sensor's state alone, and the measured value is read
in :meth:`Sensor.rhs`, where the plant gives the swept stream. So a sensor can
measure any stream (a mixer's outlet, a settler's effluent), unlike a controller
reading a stream directly, which senses only what a unit's state sets
(:class:`~aquakin.plant.units.SensedUnit`). A controller reads the sensor's
signal: ``PIController(measured_signal=)``, an ``ExpressionController`` law by
the signal's bare name, or an ``Aeration`` / ``DosingUnit`` loop whose
``sensor=`` names the sensor.

The noise, when given, is a :class:`~aquakin.plant.noise.NoiseRecord` in the
reading's units, added after the lags and before the range clip, as the IWA
benchmark sensors add theirs.

Lagging a signal instead (``measured_signal=``) models an actuator: a valve or
blower that takes time to reach the value a controller asks for.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.plant.control import check_sensed_model
from aquakin.plant.control_law import CHANNELS, ControlLaw, compile_law, measured_law_text
from aquakin.plant.derived import derived, settings
from aquakin.plant.flow_setpoint import FlowParameterized
from aquakin.plant.noise import NoiseRecord
from aquakin.plant.state_layout import StateLayout, scalar
from aquakin.plant.streams import Stream

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

__all__ = ["Sensor"]


@dataclass
class Sensor(FlowParameterized):
    """An instrument whose reading lags what it measures.

    The measured value passes through ``order`` first-order lags in series, each
    with time constant ``tau``; the last, plus any ``noise`` and clipped to
    ``[out_min, out_max]``, is published as the signal ``signal_name``::

        Sensor("no3_sensor", model=asm1, measured="SNO", signal_name="no3_meas",
               tau=10 / 1440 / 11.7724, order=8, out_min=0.0, out_max=20.0)
        plant.connect("tank2", "no3_sensor.measured")

    Every setting but ``name`` is passed by keyword. The state holds the lags,
    ``"lag_1"`` to ``"lag_<order>"``, and starts at zero: seed it with
    ``plant.initial_state(overrides=...)`` or start from a steady state.

    Parameters
    ----------
    name : str
        Unit identifier.
    signal_name : str
        Name under which the reading is published on the signal bus.
    tau : float
        Time constant of each lag (d, on the plant's clock). The plant parameter
        ``"<sensor>.tau"``. ``order`` lags of ``tau`` reach 90 % of a step after
        ``t90 = tau * r`` with ``r`` about 2.30 for one lag, 3.89 for two and
        11.77 for eight.
    model : CompiledModel, optional
        Model of the measured stream, in which ``measured`` is read. Required
        with ``measured``; leave it unset with ``measured_signal``.
    measured : str, optional
        What the sensor measures in the stream on its ``measured`` port: a
        species (``"SO"``) or a measurement channel (``"TSS"``, ``"COD"``,
        ``"TN"``, ``"TKN"``, ``"NOx"``, ``"TP"``), whose weights follow the
        run's composition parameters. Exactly one of ``measured`` and
        ``measured_signal``.
    measured_signal : str, optional
        A signal on the plant's bus to lag instead (an actuator). The sensor
        then has no input port.
    order : int
        The number of lags in series (default 1).
    out_min, out_max : float, optional
        The instrument's range: the reading is clipped into it. ``None``
        (default) leaves that side open.
    noise : NoiseRecord, optional
        Measurement noise in the reading's units, its times on the plant's
        clock, added to the last lag before the range clip. In a spec, the path
        of its table file (``t``, ``value``; see ``read_noise_record``), saved
        into ``data/`` beside the spec. Unset (default), the reading is noiseless.
    """

    name: str
    _: KW_ONLY
    signal_name: str
    tau: float
    model: CompiledModel | None = None
    measured: str | None = None
    measured_signal: str | None = None
    order: int = 1
    out_min: float | None = None
    out_max: float | None = None
    noise: NoiseRecord | None = field(default=None, metadata={"written_when_set": True})
    # The plant's clock, from set_time_unit: the noise's times are put on it.
    _clock: str | None = field(default=None, init=False, repr=False, compare=False)

    parameter_settings = ("tau",)

    def __post_init__(self) -> None:
        _ = self._law  # read now, so a setting it refuses is refused here

    @property
    def _law(self) -> ControlLaw | None:
        """The measured species or channel as a compiled law (``None`` for a
        sensor lagging a signal), of the live settings: checked and compiled
        afresh when one is edited (:func:`~aquakin.plant.derived.derived`).

        Raises
        ------
        ValueError
            If the settings are refused (see :meth:`_compile_law`).
        """
        return derived(self, "_law_memo", settings(self), self._compile_law)

    def _compile_law(self) -> ControlLaw | None:
        """Check the settings and compile :attr:`_law` from them."""
        what = f"Sensor '{self.name}'"
        if (self.measured is None) == (self.measured_signal is None):
            raise ValueError(
                f"{what} requires exactly one of measured= (a species or channel of the "
                f"stream on its 'measured' port) and measured_signal= (a signal to lag)."
            )
        if self.tau <= 0.0:
            raise ValueError(f"{what}: tau must be > 0; got {self.tau}.")
        if isinstance(self.order, bool) or not isinstance(self.order, int) or self.order < 1:
            raise ValueError(f"{what}: order must be a whole number >= 1; got {self.order!r}.")
        if self.out_min is not None and self.out_max is not None and self.out_min > self.out_max:
            raise ValueError(f"{what}: out_min ({self.out_min}) is above out_max ({self.out_max}).")
        if self.noise is not None and not isinstance(self.noise, NoiseRecord):
            raise TypeError(
                f"{what}: noise must be a NoiseRecord(t, value); got {type(self.noise).__name__}."
            )
        if self.measured_signal is not None:
            if self.model is not None:
                raise ValueError(
                    f"{what} lags the signal '{self.measured_signal}' and senses no "
                    f"stream; leave model= unset."
                )
            return None
        if self.model is None:
            raise ValueError(
                f"{what} measures '{self.measured}' but has no model=; give it the "
                f"measured stream's model."
            )
        return compile_law(self._measured_text(what), {}, self.model, what=what)

    def _measured_text(self, what: str) -> str:
        """``measured`` as a control law: ``[species]`` or a channel's bare name."""
        assert self.model is not None and self.measured is not None
        text = measured_law_text(self.measured, self.model, what)
        if text is not None:
            return text
        hint = did_you_mean(self.measured, [*self.model.species, *CHANNELS])
        raise ValueError(
            f"{what}: measured '{self.measured}' is neither a species of model "
            f"'{self.model.name}' nor a measurement channel ({', '.join(CHANNELS)}).{hint}"
        )

    @property
    def state_size(self) -> int:
        return self.order

    def state_names(self) -> tuple[str, ...]:
        """The lags in series, ``"lag_1"`` (fed by the measured value) to
        ``"lag_<order>"`` (the reading, before the range clip)."""
        return tuple(f"lag_{k}" for k in range(1, self.order + 1))

    def state_layout(self) -> StateLayout:
        """The declared state layout: the lags, ``lag_1`` to ``lag_<order>``,
        which hold no material; those of a ``measured_signal`` may be
        negative."""
        signed = self.measured_signal is not None
        return StateLayout.of(scalar(f"lag_{k}", signed=signed) for k in range(1, self.order + 1))

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """None: the lags hold no material."""
        return {}

    def signed_states(self) -> tuple[str, ...]:
        """The lags of a ``measured_signal``, which may be negative; a measured
        species or channel is not (:class:`~aquakin.plant.units.SignedStateUnit`)."""
        return () if self.measured_signal is None else self.state_names()

    @property
    def signal_names(self) -> tuple[str, ...]:
        """The one signal the sensor publishes, its reading."""
        return (self.signal_name,)

    @property
    def required_signals(self) -> tuple[str, ...]:
        """The signal the sensor lags, if it lags one."""
        return () if self.measured_signal is None else (self.measured_signal,)

    @property
    def input_ports(self) -> list[str]:
        return ["measured"] if self.measured is not None else []

    @property
    def output_ports(self) -> list[str]:
        return []  # publishes a signal, not a material stream

    def initial_state(self) -> jnp.ndarray:
        return jnp.zeros((self.order,))

    def reading(self, t: jnp.ndarray, state: jnp.ndarray) -> jnp.ndarray:
        """The published reading: the last lag plus the noise at ``t``, clipped
        to the range (:class:`~aquakin.plant.units.StateSensor`).

        Parameters
        ----------
        t : scalar
            The plant clock (the reading depends on it through the noise alone).
        state : jnp.ndarray
            The sensor's state, ``(order,)``.

        Returns
        -------
        jnp.ndarray
            A scalar.
        """
        value = state[-1] if self.noise is None else state[-1] + self.noise.at(t, self._clock)
        return jnp.clip(value, self.out_min, self.out_max)

    def input_sample_times(self) -> np.ndarray | None:
        """The noise record's sample times, on the plant's clock, or ``None``
        without noise (:class:`~aquakin.plant.units.SampledInputUnit`): every
        dynamic solve steps onto them, so a short feature of the noise is not
        stepped over."""
        return None if self.noise is None else self.noise.times_on(self._clock)

    def set_time_unit(self, time_unit: str | None) -> None:
        """Take the plant's clock, which the noise's times are put on
        (:class:`~aquakin.plant.units.PlantTimeUnitAware`).

        Raises
        ------
        ValueError
            If the noise states a time unit and the plant has none.
        """
        self._clock = time_unit
        if self.noise is not None:
            self.noise.clock_factor(time_unit)  # refused now, not at the first solve

    def _measured_value(self, t, inputs: dict[str, Stream], params, signals: dict | None):
        """The value the first lag is driven toward: the measured species or
        channel of the swept stream, or the lagged signal."""
        if self._law is None:
            if signals is None:
                raise ValueError(
                    f"Sensor '{self.name}' lags the signal '{self.measured_signal}' but no "
                    f"control-signal bus was supplied; solve it inside its plant."
                )
            return signals[self.measured_signal]
        stream = inputs["measured"]
        check_sensed_model(f"Sensor '{self.name}'", self.model, stream.model, "its measured value")
        return self._law(t, stream.C, {}, params)

    def signal_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict:
        """Publish the reading; neither ``inputs`` nor the bus is read."""
        return {self.signal_name: self.reading(t, state)}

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
        x = jnp.reshape(self._measured_value(t, inputs, params, signals), (1,))
        upstream = jnp.concatenate([x, state[:-1]])
        return (upstream - state) / self._setting("tau", params)
