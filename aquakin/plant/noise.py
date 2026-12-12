"""Measurement noise from a record: what a :class:`~aquakin.plant.sensor.Sensor`
adds to its reading.

A :class:`NoiseRecord` holds samples ``(t, value)`` on the plant's clock, in the
units of the reading it is added to. Between samples it is interpolated
linearly; before the first sample and after the last it holds the end value
(``jnp.interp``), so a record shorter than a run repeats no pattern: give one
that covers the run.

A record is a table file of two columns, ``t`` and ``value``
(:func:`read_noise_record`, :func:`write_noise_record`), so a flowsheet spec
stores it beside the spec, in ``data/``, as it stores an influent table. The
record and its table are a :class:`~aquakin.plant.time_record.TimeRecord`'s.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from aquakin.plant.time_record import TimeRecord, read_record, write_record

__all__ = ["NoiseRecord", "read_noise_record", "write_noise_record"]


@dataclass(frozen=True)
class NoiseRecord(TimeRecord):
    """Noise samples ``(t, value)``, interpolated linearly in time.

    Parameters
    ----------
    t : ArrayLike
        Sample times, ``(n,)``, on the plant's clock, strictly increasing.
    value : ArrayLike
        The noise at each time, ``(n,)``, in the units of the reading it is
        added to (g/m³ for a dissolved-oxygen probe).

    Raises
    ------
    ValueError
        If ``t`` and ``value`` are not 1-D arrays of one length with at least one
        sample, a value is not finite, or ``t`` does not increase.

    Examples
    --------
    >>> from aquakin.plant import NoiseRecord
    >>> noise = NoiseRecord([0.0, 1.0], [0.0, 0.2])
    >>> round(float(noise.at(0.25)), 6)
    0.05
    """

    noun: ClassVar[str] = "noise record"


def write_noise_record(record: NoiseRecord, path: str | Path) -> Path:
    """Write a noise record as the table :func:`read_noise_record` reads back exactly.

    The table is comma-separated with the header ``t,value``; numbers are
    written with full precision, so the record reads back bit for bit.

    Parameters
    ----------
    record : NoiseRecord
        The record.
    path : str | Path
        The file to write (its directory is created if needed).

    Returns
    -------
    Path
        The file written.
    """
    return write_record(record, path)


def read_noise_record(path: str | Path) -> NoiseRecord:
    """Read a noise record from a table of two named columns, ``t`` and ``value``.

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
    NoiseRecord

    Raises
    ------
    FileNotFoundError
        If there is no such file.
    ValueError
        If the columns are not exactly ``t`` and ``value``, or the record is
        invalid (see :class:`NoiseRecord`).
    """
    return read_record(NoiseRecord, path)
