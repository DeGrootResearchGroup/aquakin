"""A control signal played back from a record: a plant driven by its logged inputs.

A plant's control signals are logged (a DO controller's air flow or kLa, a
recycle pump's flow, a dosing rate). To run a model under a plant's real
operation, the controllers are taken out and each actuator follows its record:
a :class:`RecordedSignal` publishes a :class:`SignalRecord` on the signal bus,
and the actuator reads it by name as it would read a controller's output
(``Aeration(kla_signal=)``, a :class:`~aquakin.plant.mixer.SetpointSplitter`'s
``flow_signals``, a signal-driven dose)::

    log = read_signal_record("data/kla5.csv")
    plant.add_unit(RecordedSignal("kla5_log", signal_name="kla_tank5", record=log))
    tank5 = CSTRUnit(..., aeration=Aeration(kla_signal="kla_tank5", species="SO2"))

The record is interpolated linearly between samples and holds its first and
last value outside them, so give one that covers the run. A record is a table
file of two columns, ``t`` and ``value``, which a flowsheet spec stores beside
the spec, in ``data/``, as it stores a sensor's noise.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import ClassVar

import jax.numpy as jnp
import numpy as np

from aquakin.plant.streams import Stream
from aquakin.plant.time_record import TimeRecord, read_record, write_record
from aquakin.plant.units import StatelessUnit

__all__ = ["RecordedSignal", "SignalRecord", "read_signal_record", "write_signal_record"]


@dataclass(frozen=True)
class SignalRecord(TimeRecord):
    """Logged samples ``(t, value)`` of a control signal, interpolated linearly in time.

    Parameters
    ----------
    t : ArrayLike
        Sample times, ``(n,)``, on the plant's clock, strictly increasing.
    value : ArrayLike
        The signal at each time, ``(n,)``, in the units its consumer reads (a
        kLa in 1/d on a plant whose clock is days, a pump flow in m³/d).

    Raises
    ------
    ValueError
        If ``t`` and ``value`` are not 1-D arrays of one length with at least one
        sample, a value is not finite, or ``t`` does not increase.

    Examples
    --------
    >>> from aquakin.plant import SignalRecord
    >>> kla = SignalRecord([0.0, 0.5, 1.0], [120.0, 240.0, 180.0])
    >>> [float(kla.at(t)) for t in (0.25, 0.75, 2.0)]
    [180.0, 210.0, 180.0]
    """

    noun: ClassVar[str] = "signal record"


def write_signal_record(record: SignalRecord, path: str | Path) -> Path:
    """Write a signal record as the table :func:`read_signal_record` reads back exactly.

    The table is comma-separated with the header ``t,value``; numbers are
    written with full precision, so the record reads back bit for bit.

    Parameters
    ----------
    record : SignalRecord
        The record.
    path : str | Path
        The file to write (its directory is created if needed).

    Returns
    -------
    Path
        The file written.
    """
    return write_record(record, path)


def read_signal_record(path: str | Path) -> SignalRecord:
    """Read a signal record from a table of two named columns, ``t`` and ``value``.

    Fields are separated as in an influent table
    (:func:`~aquakin.plant.influent.read_influent_table`): commas or whitespace,
    or semicolons with a decimal comma. The record remembers the file it was
    read from, so a flowsheet spec can refer to it.

    Parameters
    ----------
    path : str | Path
        The table.

    Returns
    -------
    SignalRecord

    Raises
    ------
    FileNotFoundError
        If there is no such file.
    ValueError
        If the columns are not exactly ``t`` and ``value``, or the record is
        invalid (see :class:`SignalRecord`).
    """
    return read_record(SignalRecord, path)


@dataclass
class RecordedSignal(StatelessUnit):
    """A signal producer that plays back a record: a logged control signal.

    Publishes ``record`` at the plant clock as the signal ``signal_name``. It
    reads no stream and no other signal, and has no state and no ports: an
    actuator takes the signal by name, as it takes a controller's output.
    Every setting but ``name`` is passed by keyword.

    Parameters
    ----------
    name : str
        Unit identifier.
    signal_name : str
        Name under which the record's value is published on the signal bus.
    record : SignalRecord
        The logged signal on the plant's clock. In a flowsheet spec, the path of
        its table file (``t``, ``value``; see :func:`read_signal_record`), saved
        beside the spec.

    Raises
    ------
    TypeError
        If ``record`` is not a :class:`SignalRecord`.

    Examples
    --------
    >>> from aquakin.plant import RecordedSignal, SignalRecord
    >>> log = RecordedSignal("log", signal_name="kla5", record=SignalRecord([0.0, 1.0], [100.0, 200.0]))
    >>> float(log.signal_outputs(0.25, None, {}, None)["kla5"])
    125.0
    """

    name: str
    _: KW_ONLY
    signal_name: str
    record: SignalRecord
    # The plant's clock, from set_time_unit: the record's times are put on it.
    _clock: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.record, SignalRecord):
            raise TypeError(
                f"RecordedSignal '{self.name}': record must be a SignalRecord(t, value); "
                f"got {type(self.record).__name__}."
            )

    @property
    def model(self) -> None:
        """No model: the unit reads no stream (:func:`~aquakin.plant.units.unit_model`)."""
        return None

    @property
    def signal_names(self) -> tuple[str, ...]:
        """The one signal this unit publishes."""
        return (self.signal_name,)

    @property
    def input_ports(self) -> list[str]:
        return []

    @property
    def output_ports(self) -> list[str]:
        return []  # publishes a signal, not a material stream

    def signal_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict:
        """Publish the record's value at ``t``."""
        return {self.signal_name: self.record.at(t, self._clock)}

    def input_sample_times(self) -> np.ndarray:
        """The record's sample times, on the plant's clock
        (:class:`~aquakin.plant.units.SampledInputUnit`): every dynamic solve
        steps onto them, so a short feature of the record is not stepped over."""
        return self.record.times_on(self._clock)

    def set_time_unit(self, time_unit: str | None) -> None:
        """Take the plant's clock, which the record's times are put on
        (:class:`~aquakin.plant.units.PlantTimeUnitAware`).

        Raises
        ------
        ValueError
            If the record states a time unit and the plant has none.
        """
        self._clock = time_unit
        self.record.clock_factor(time_unit)  # refused now, not at the first solve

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
