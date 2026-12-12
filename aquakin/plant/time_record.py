"""A record of samples ``(t, value)`` on the plant's clock, and its table file.

A :class:`TimeRecord` is interpolated linearly between samples; before the first
sample and after the last it holds the end value (``jnp.interp``), so a record
shorter than a run repeats no pattern: give one that covers the run.

A record is a table file of two columns, ``t`` and ``value``
(:func:`read_record`, :func:`write_record`), so a flowsheet spec stores it beside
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
        Sample times, ``(n,)``, on the plant's clock, strictly increasing.
    value : ArrayLike
        The value at each time, ``(n,)``.

    Raises
    ------
    ValueError
        If ``t`` and ``value`` are not 1-D arrays of one length with at least one
        sample, a value is not finite, or ``t`` does not increase.
    """

    #: What the record is called in messages ("noise record").
    noun: ClassVar[str] = "record"

    t: ArrayLike
    value: ArrayLike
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
        object.__setattr__(self, "t", jnp.asarray(t))
        object.__setattr__(self, "value", jnp.asarray(value))

    def at(self, t: ArrayLike) -> jnp.ndarray:
        """The value at time ``t``, interpolated linearly (held beyond the ends).

        Parameters
        ----------
        t : ArrayLike
            The plant clock.

        Returns
        -------
        jnp.ndarray
            The value, the shape of ``t``.
        """
        return jnp.interp(t, self.t, self.value)


def write_record(record: TimeRecord, path: str | Path) -> Path:
    """Write a record as the table :func:`read_record` reads back exactly.

    The table is comma-separated with the header ``t,value``; numbers are
    written with full precision, so the record reads back bit for bit.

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

    Fields are separated as in an influent table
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
        If the columns are not exactly ``t`` and ``value``, or the record is
        invalid (see :class:`TimeRecord`).
    """
    p = Path(path)
    title = cls.noun[0].upper() + cls.noun[1:]
    if not p.is_file():
        raise FileNotFoundError(f"{title} not found: {p}")
    content = p.read_bytes()
    header, data = _parse_named_table(content.decode("utf-8"), None, title)
    if sorted(header) != sorted(COLUMNS):
        raise ValueError(
            f"{cls.noun} {p} must have exactly the columns 't' and 'value'; it has {header}"
        )
    pos = {name: i for i, name in enumerate(header)}
    record = cls(t=data[:, pos["t"]], value=data[:, pos["value"]])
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
    lines = [",".join(COLUMNS)] + [f"{float(t)!r},{float(v)!r}" for t, v in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")
