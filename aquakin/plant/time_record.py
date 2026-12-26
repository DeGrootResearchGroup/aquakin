"""A record of samples ``(t, value)`` on the plant's clock, and its table file.

A :class:`TimeRecord` is interpolated linearly between samples; before the first
sample and after the last it holds the end value (``jnp.interp``), so a record
shorter than a run repeats no pattern: give one that covers the run.

A record is a table file of two columns, ``t`` and ``value``
(:func:`read_record`, :func:`write_record`); the time column may state its unit,
``t [h]``, and is then converted to the plant's clock when the plant is built
(:meth:`TimeRecord.clock_factor`). A flowsheet spec stores the table beside
the spec, in ``data/``, as it stores an influent table. Each kind of record is a
subclass naming itself in messages: a sensor's
:class:`~aquakin.plant.noise.NoiseRecord`, a
:class:`~aquakin.plant.recorded_signal.SignalRecord` a plant replays.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, TypeVar

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.provenance import Source
from aquakin.plant.influent import _parse_named_table
from aquakin.utils.result_files import CSV_ENCODING, split_unit
from aquakin.utils.unit_convert import check_time_unit, conversion_factor

__all__ = ["TimeRecord", "read_record", "record_bytes", "write_record"]

#: The columns of a record's table, in order.
COLUMNS = ("t", "value")

R = TypeVar("R", bound="TimeRecord")


@dataclass(frozen=True)
class TimeRecord:
    """Samples ``(t, value)``, interpolated linearly in time.

    Parameters
    ----------
    t : ArrayLike
        Sample times, ``(n,)``, strictly increasing: on the plant's clock, or on
        ``time_unit`` when it is given.
    value : ArrayLike
        The value at each time, ``(n,)``.
    time_unit : str, optional
        The unit ``t`` is in (``"h"``, ``"min"``); the plant converts it to its
        own clock when it is built. ``None`` (default) means the plant's clock.

    Raises
    ------
    ValueError
        If ``t`` and ``value`` are not 1-D arrays of one length with at least one
        sample, a value is not finite, ``t`` does not increase, or ``time_unit``
        is not a unit of time.
    """

    #: What the record is called in messages ("noise record").
    noun: ClassVar[str] = "record"

    t: ArrayLike
    value: ArrayLike
    time_unit: str | None = None
    # The table file it was read from, set by read_record (see Source).
    _aquakin_source: Source | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        t, value = np.asarray(self.t, dtype=float), np.asarray(self.value, dtype=float)
        if t.ndim != 1 or t.shape != value.shape or t.size == 0:
            raise ValueError(
                f"a {self.noun} needs t and value as 1-D arrays of one length, at least "
                f"one sample; got shapes {t.shape} and {value.shape}"
            )
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(value))):
            raise ValueError(f"a {self.noun} holds a time or value that is not finite")
        if np.any(np.diff(t) <= 0.0):
            raise ValueError(f"a {self.noun}'s times must increase strictly")
        if self.time_unit is not None:
            check_time_unit(self.time_unit, f"a {self.noun}'s time_unit")
        object.__setattr__(self, "t", jnp.asarray(t))
        object.__setattr__(self, "value", jnp.asarray(value))

    def at(self, t: ArrayLike, clock: str | None = None) -> jnp.ndarray:
        """The value at time ``t``, interpolated linearly (held beyond the ends).

        Parameters
        ----------
        t : ArrayLike
            The plant clock.
        clock : str, optional
            The plant's time unit, which the record's times are put on when it
            states their unit (:meth:`clock_factor`).

        Returns
        -------
        jnp.ndarray
            The value, the shape of ``t``.
        """
        factor = self.clock_factor(clock)
        return jnp.interp(t, self.t if factor == 1.0 else self.t * factor, self.value)

    def clock_factor(self, clock: str | None) -> float:
        """The factor that puts the record's times on ``clock``.

        Works on the unit strings alone, so it holds inside a traced solve.

        Parameters
        ----------
        clock : str or None
            The plant's time unit; ``None`` when it has none.

        Returns
        -------
        float
            ``1.0`` when the record states no time unit or ``clock`` itself;
            otherwise ``t_clock = factor * t``.

        Raises
        ------
        ValueError
            If the record states a time unit and ``clock`` is ``None``: its times
            cannot be put on a clock the plant does not declare.
        """
        if self.time_unit is None or self.time_unit == clock:
            return 1.0
        if clock is None:
            raise ValueError(
                f"a {self.noun} states its times in '{self.time_unit}', but the plant "
                f"declares no time_unit to convert them to; give the plant one."
            )
        factor = conversion_factor(self.time_unit, clock)
        assert factor is not None, "both are checked units of time"
        return factor

    def times_on(self, clock: str | None) -> np.ndarray:
        """The sample times on ``clock``, as a NumPy array (:meth:`clock_factor`).

        Parameters
        ----------
        clock : str or None
            The plant's time unit.

        Returns
        -------
        np.ndarray
            ``(n,)``.
        """
        return np.asarray(self.t) * self.clock_factor(clock)


def write_record(record: TimeRecord, path: str | Path) -> Path:
    """Write a record as the table :func:`read_record` reads back exactly.

    The table is comma-separated with the header ``t,value`` (``t [h],value``
    when the record states its time unit); numbers are written with full
    precision, so the record reads back bit for bit.

    Parameters
    ----------
    record : TimeRecord
        The record.
    path : str | Path
        The file to write (its directory is created if needed).

    Returns
    -------
    Path
        The file written.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(record_bytes(record))
    return p


def read_record(cls: type[R], path: str | Path) -> R:
    """Read a record of kind ``cls`` from a table of two named columns, ``t`` and ``value``.

    The time column may state its unit, ``t [h]``, which becomes the record's
    ``time_unit``; the values are in the units of what the record feeds, so
    their column states none. Fields are separated as in an influent table
    (:func:`~aquakin.plant.influent.read_influent_table`): commas or whitespace,
    or semicolons with a decimal comma. The record remembers the file it was
    read from, so a flowsheet spec can refer to it.

    Parameters
    ----------
    cls : type
        The kind of record (a subclass of :class:`TimeRecord`).
    path : str | Path
        The table.

    Returns
    -------
    TimeRecord
        An instance of ``cls``.

    Raises
    ------
    FileNotFoundError
        If there is no such file.
    ValueError
        If the columns are not exactly ``t`` and ``value``, the value column
        states a unit, or the record is invalid (see :class:`TimeRecord`).
    """
    p = Path(path)
    title = cls.noun[0].upper() + cls.noun[1:]
    if not p.is_file():
        raise FileNotFoundError(f"{title} not found: {p}")
    content = p.read_bytes()
    raw, data = _parse_named_table(content.decode(CSV_ENCODING), None, title)
    names, units = zip(*(split_unit(h) for h in raw), strict=True)
    if sorted(names) != sorted(COLUMNS):
        raise ValueError(
            f"{cls.noun} {p} must have exactly the columns 't' and 'value'; it has {raw}"
        )
    pos = {name: i for i, name in enumerate(names)}
    if units[pos["value"]] is not None:
        raise ValueError(
            f"{cls.noun} {p} states the unit '{units[pos['value']]}' for its values; they "
            f"are taken in the units of what the record feeds, so leave it out of the header."
        )
    record = cls(t=data[:, pos["t"]], value=data[:, pos["value"]], time_unit=units[pos["t"]])
    object.__setattr__(
        record,
        "_aquakin_source",
        Source("file", str(p.resolve()), hashlib.sha256(content).hexdigest()),
    )
    return record


def record_bytes(record: TimeRecord) -> bytes:
    """A record as the bytes of the table :func:`write_record` writes.

    Parameters
    ----------
    record : TimeRecord
        The record.

    Returns
    -------
    bytes
    """
    rows = zip(np.asarray(record.t), np.asarray(record.value), strict=True)
    t_header = "t" if record.time_unit is None else f"t [{record.time_unit}]"
    lines = [f"{t_header},value"] + [f"{float(t)!r},{float(v)!r}" for t, v in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")
