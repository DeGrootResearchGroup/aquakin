"""Measurement noise from a record: what a :class:`~aquakin.plant.sensor.Sensor`
adds to its reading.

A :class:`NoiseRecord` holds samples ``(t, value)`` on the plant's clock, in the
units of the reading it is added to. Between samples it is interpolated
linearly; before the first sample and after the last it holds the end value
(``jnp.interp``), so a record shorter than a run repeats no pattern: give one
that covers the run.

A record is a table file of two columns, ``t`` and ``value``
(:func:`read_noise_record`, :func:`write_noise_record`), so a flowsheet spec
stores it beside the spec, in ``data/``, as it stores an influent table.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.provenance import Source
from aquakin.plant.influent import _parse_named_table

__all__ = ["NoiseRecord", "read_noise_record", "write_noise_record"]

#: The columns of a noise record's table, in order.
COLUMNS = ("t", "value")


@dataclass(frozen=True)
class NoiseRecord:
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

    t: ArrayLike
    value: ArrayLike
    # The table file it was read from, set by read_noise_record (see Source).
    _aquakin_source: Source | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        t, value = np.asarray(self.t, dtype=float), np.asarray(self.value, dtype=float)
        if t.ndim != 1 or t.shape != value.shape or t.size == 0:
            raise ValueError(
                f"a noise record needs t and value as 1-D arrays of one length, at least "
                f"one sample; got shapes {t.shape} and {value.shape}"
            )
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(value))):
            raise ValueError("a noise record holds a time or value that is not finite")
        if np.any(np.diff(t) <= 0.0):
            raise ValueError("a noise record's times must increase strictly")
        object.__setattr__(self, "t", jnp.asarray(t))
        object.__setattr__(self, "value", jnp.asarray(value))

    def at(self, t: ArrayLike) -> jnp.ndarray:
        """The noise at time ``t``, interpolated linearly (held beyond the ends).

        Parameters
        ----------
        t : ArrayLike
            The plant clock.

        Returns
        -------
        jnp.ndarray
            The noise, the shape of ``t``.
        """
        return jnp.interp(t, self.t, self.value)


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
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(noise_bytes(record))
    return p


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
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Noise record not found: {p}")
    content = p.read_bytes()
    header, data = _parse_named_table(content.decode("utf-8"), None, "Noise record")
    if sorted(header) != sorted(COLUMNS):
        raise ValueError(
            f"noise record {p} must have exactly the columns 't' and 'value'; it has {header}"
        )
    pos = {name: i for i, name in enumerate(header)}
    record = NoiseRecord(t=data[:, pos["t"]], value=data[:, pos["value"]])
    object.__setattr__(
        record,
        "_aquakin_source",
        Source("file", str(p.resolve()), hashlib.sha256(content).hexdigest()),
    )
    return record


def noise_bytes(record: NoiseRecord) -> bytes:
    """A noise record as the bytes of the table :func:`write_noise_record` writes.

    Parameters
    ----------
    record : NoiseRecord
        The record.

    Returns
    -------
    bytes
    """
    rows = zip(np.asarray(record.t), np.asarray(record.value), strict=True)
    lines = [",".join(COLUMNS)] + [f"{float(t)!r},{float(v)!r}" for t, v in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")
