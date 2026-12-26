"""Result files, every value keyed by name.

The results of a study (:mod:`aquakin.study`) and a saved fit
(:meth:`aquakin.CalibrationResult.save`) are plain files a person can open:
parameters and plant states as YAML mappings, trajectories and matrices as CSV
tables with named columns (and rows). Nothing is stored by position, so a
result still reads correctly after the plant's units, models or parameter
vector are reordered.
Floats are written with Python's ``repr``, so every file reads back bit for bit.

A CSV table is written in a **style** (:data:`CSV_STYLES`): ``standard``
(``,`` between fields, ``.`` as the decimal mark) or ``excel-comma-decimal``
(``;`` and ``,``, as a spreadsheet expects where the decimal mark is a comma).
A writer uses the style it is given, else the one :func:`csv_style` set for the
code it runs (a study run sets its project's), else ``standard``. A reader never
needs telling: it reads each file's style from the file
(:func:`detect_csv_style`), so the two styles read back to the same values.
"""

from __future__ import annotations

import contextlib
import contextvars
import csv
import math
import os
import re
import shutil
import uuid
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from aquakin.core.temperature import from_kelvin, to_kelvin
from aquakin.utils.unit_convert import conversion_factor, temperature_scale
from aquakin.utils.unit_parse import refusal_hint
from aquakin.utils.yaml_text import dump_yaml, load_yaml, read_yaml_text

__all__ = [
    "CSV_STYLES",
    "csv_style",
    "current_csv_style",
    "detect_csv_style",
    "read_matrix",
    "read_named_values",
    "read_table",
    "read_trajectory",
    "refuse_repeated",
    "standard_row",
    "trajectory_header",
    "write_matrix",
    "write_named_values",
    "write_table",
    "write_text_atomic",
    "write_trajectory",
    "write_yaml",
]


def _number(value) -> float:
    return float(np.asarray(value).item())


#: The encoding a CSV table is read in: UTF-8, with or without the byte-order
#: mark that a spreadsheet's "CSV UTF-8" puts before the first column's name.
CSV_ENCODING = "utf-8-sig"

#: Each CSV style: its field separator and its decimal mark.
CSV_STYLES = {"standard": (",", "."), "excel-comma-decimal": (";", ",")}

#: The style a writer uses when it is given none (see :func:`csv_style`).
_STYLE: contextvars.ContextVar[str] = contextvars.ContextVar("csv_style", default="standard")


def _checked_style(style: str) -> str:
    if style not in CSV_STYLES:
        raise ValueError(f"no CSV style {style!r}; the styles are {list(CSV_STYLES)}")
    return style


@contextlib.contextmanager
def csv_style(style: str) -> Iterator[str]:
    """Write CSV tables in ``style`` within the block, unless a writer is given one.

    Parameters
    ----------
    style : str
        One of :data:`CSV_STYLES`.

    Raises
    ------
    ValueError
        If ``style`` is not a style.
    """
    token = _STYLE.set(_checked_style(style))
    try:
        yield style
    finally:
        _STYLE.reset(token)


def current_csv_style() -> str:
    """The style a CSV writer given none uses here (:func:`csv_style`)."""
    return _STYLE.get()


def _style(style: str | None) -> str:
    return current_csv_style() if style is None else _checked_style(style)


def _text(value: float, decimal: str = ".") -> str:
    value = float(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    text = repr(value)
    return text if decimal == "." else text.replace(".", decimal)


def _parse(text: str, decimal: str) -> float:
    """A number as :func:`_text` wrote it, in either decimal mark."""
    return float(text if decimal == "." else text.replace(decimal, "."))


def standard_row(line: str) -> str:
    """A row of numbers in the comma-decimal style, as the standard style writes
    it (``"0,5;1e-05"`` is ``"0.5,1e-05"``).

    Parameters
    ----------
    line : str
        One row of a comma-decimal table (not its header).

    Returns
    -------
    str
    """
    return line.replace(",", ".").replace(";", ",")


def detect_csv_style(path) -> str:
    """The style a CSV table was written in, read from its first two lines.

    A style fits when the header and the first row split into as many fields
    on its separator. When one style fits, it is the style; when both do (no
    separator outside quotes, so the two read the same) or there is no row, the
    header decides when it splits into more fields on one separator than on
    the other, and otherwise the table is standard. A ``;`` in a column name or
    a text cell of a standard table, which the standard writer leaves unquoted,
    so never misreads the file.

    Parameters
    ----------
    path : str or pathlib.Path
        The table.

    Returns
    -------
    str
        One of :data:`CSV_STYLES`.
    """
    with open(path, newline="", encoding=CSV_ENCODING) as handle:
        header, first = handle.readline(), handle.readline()

    def fields(line: str, separator: str) -> int:
        return len(next(csv.reader([line], delimiter=separator), []))

    if first:
        fitting = [
            style
            for style, (separator, _) in CSV_STYLES.items()
            if fields(header, separator) == fields(first, separator)
        ]
        if len(fitting) == 1:
            return fitting[0]
    by_semicolon, by_comma = fields(header, ";"), fields(header, ",")
    return "excel-comma-decimal" if by_semicolon > by_comma else "standard"


def write_text_atomic(path, text: str) -> Path:
    """Write ``text`` to ``path`` as UTF-8, replacing the file atomically.

    The text goes to a temporary file in the same folder, which is then renamed
    over ``path``, so a reader (or a later run) sees the old file or the new
    one, never a file cut short by a crash or a full disk. A file that is
    replaced keeps its permissions, and a new one gets those any new file gets
    (the umask's), so a folder a group shares stays readable to it.

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write (folders are created).
    text : str
        Its content.

    Returns
    -------
    pathlib.Path
    """
    path = Path(path)
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{path.name}.{uuid.uuid4().hex}.tmp"
    # Not tempfile.mkstemp, whose file only its owner can read.
    try:
        with open(tmp, "x", encoding="utf-8") as handle:
            handle.write(text)
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def write_yaml(path, data: Mapping) -> Path:
    """Write a summary (a fit, a run record) as YAML, its keys in the given order.

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write (folders are created).
    data : mapping
        Plain Python values: ``str``, ``int``, ``float`` (written with
        ``repr``, so they read back exactly), ``bool``, ``None``, and lists and
        mappings of them.

    Returns
    -------
    pathlib.Path
    """
    return write_text_atomic(path, dump_yaml(dict(data)))


def _plain(values: Mapping) -> dict:
    out = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise TypeError(f"a result is keyed by name; got the key {key!r}")
        out[key] = _plain(value) if isinstance(value, Mapping) else _number(value)
    return out


def write_named_values(path, values: Mapping) -> Path:
    """Write values keyed by name (parameters, a plant state) as a YAML mapping.

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write (folders are created).
    values : mapping
        ``{name: number}``, or nested mappings of them, such as a plant state
        ``{unit: {state name: value}}`` from :meth:`Plant.named_state` or
        parameters ``{"<model>.<param>": value}``.

    Returns
    -------
    pathlib.Path
    """
    return write_text_atomic(path, dump_yaml(_plain(values)))


def read_named_values(path) -> dict:
    """Read a file written by :func:`write_named_values`.

    Returns
    -------
    dict
        The same (nested) mapping of names to floats.
    """
    data = load_yaml(read_yaml_text(path))
    if not isinstance(data, dict):
        raise ValueError(f"{path} holds no named values")
    return data


def _write_csv(path, header: Sequence[str], rows, style: str) -> Path:
    """Write a CSV table row by row, so a long table is never held as one text."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter=CSV_STYLES[style][0], lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _read_csv(path) -> tuple[list[str], list[list[str]], str]:
    """A table's header, its rows as text, and its decimal mark."""
    separator, decimal = CSV_STYLES[detect_csv_style(path)]
    with open(path, newline="", encoding=CSV_ENCODING) as handle:
        rows = list(csv.reader(handle, delimiter=separator))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows[0], rows[1:], decimal


def write_trajectory(path, t, columns: Mapping, *, style: str | None = None) -> Path:
    """Write named time series as a CSV table: a ``t`` column, then one per name.

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write.
    t : array-like
        Times, shape ``(n_t,)``.
    columns : mapping of str to array-like
        ``{name: values}``, each of shape ``(n_t,)``, such as
        ``{"effluent.SNH": ..., "effluent.TN": ...}``.
    style : str, optional
        One of :data:`CSV_STYLES` (default: :func:`current_csv_style`).

    Returns
    -------
    pathlib.Path

    Raises
    ------
    ValueError
        If a column's length differs from ``t``'s, a name is ``t`` or repeats,
        or ``style`` is not a style.
    """
    style = _style(style)
    decimal = CSV_STYLES[style][1]
    t = np.asarray(t, dtype=float).reshape(-1)
    names = list(columns)
    if "t" in names:
        raise ValueError("'t' is the time column; give the series another name")
    data = []
    for name in names:
        values = np.asarray(columns[name], dtype=float).reshape(-1)
        if values.shape != t.shape:
            raise ValueError(f"column '{name}' has {values.size} values for {t.size} times")
        data.append(values)
    rows = ([_text(t[i], decimal), *(_text(v[i], decimal) for v in data)] for i in range(t.size))
    return _write_csv(path, ["t", *names], rows, style)


def read_trajectory(
    path, columns: Sequence[str] | None = None, *, units: Mapping[str, str] | None = None
):
    """Read a file written by :func:`write_trajectory`.

    The numbers are parsed by numpy rather than held as text first, so a long
    table reads in a fraction of its size in memory, and reading a few
    ``columns`` parses only those. Either CSV style reads.

    A column header may carry its unit, ``SNH [g_N/m3]`` or ``t [h]``, as
    :meth:`Solution.to_csv <aquakin.integrate.BatchSolution.to_csv>` writes
    them; the column is named without it (``SNH``). With ``units``, a column
    whose header states a unit is converted into the unit ``units`` gives for
    it (``"t"`` included); a column without one is taken to be in that unit
    already, and one whose header states a unit the unit reader cannot read
    is refused, as is one that states a unit where ``units`` gives a blank one
    (a quantity whose unit is not known).

    Parameters
    ----------
    path : str or pathlib.Path
        The file.
    columns : sequence of str, optional
        The columns to read (default: every one).
    units : mapping of str to str, optional
        The unit to read each named column in.

    Returns
    -------
    t : numpy.ndarray
    columns : dict of str to numpy.ndarray

    Raises
    ------
    ValueError
        If the file is not a trajectory table, names a column it lacks or two
        columns of one name, or states a unit that cannot be read or cannot be
        converted into the one ``units`` asks for.
    """
    raw = _raw_header(path)
    header = [split_unit(h)[0] for h in raw]
    refuse_repeated(path, header)
    names = header[1:] if columns is None else list(columns)
    missing = [n for n in names if n not in header[1:]]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(map(repr, missing))}")
    use = [0, *(header.index(n) for n in names)]
    standard = detect_csv_style(path) == "standard"
    with open(path, newline="", encoding=CSV_ENCODING) as handle:
        next(handle)
        # A row holds numbers only, so a comma-decimal row reads as a standard
        # one once its marks are swapped back.
        lines = handle if standard else (standard_row(r) for r in handle)
        with warnings.catch_warnings():
            # A table of no rows is a valid trajectory (an empty run): read as empty.
            warnings.filterwarnings("ignore", "loadtxt: input contained no data")
            values = np.loadtxt(lines, delimiter=",", ndmin=2, usecols=use, dtype=float)
    values = values.reshape(-1, len(use))
    declared = {header[i]: split_unit(raw[i])[1] for i in use}
    read = ["t", *names]
    out = [_in_unit(path, n, values[:, j], declared[n], units) for j, n in enumerate(read)]
    return out[0], dict(zip(names, out[1:], strict=True))


def trajectory_header(path) -> list[str]:
    """The column names of a file written by :func:`write_trajectory`, ``"t"``
    first, each without the unit its header may state (``SNH [g_N/m3]`` is
    ``SNH``).

    Raises
    ------
    ValueError
        If the file is empty or its first column is not ``t``.
    """
    return [split_unit(h)[0] for h in _raw_header(path)]


def trajectory_units(path) -> dict[str, str]:
    """The unit each column's header states, ``{name: unit}``, for the columns
    that state one (``t`` included), as :func:`read_trajectory` reads them.

    Raises
    ------
    ValueError
        If the file is empty or its first column is not ``t``.
    """
    pairs = (split_unit(h) for h in _raw_header(path))
    return {name: unit for name, unit in pairs if unit is not None}


def trajectory_factors(path, units: Mapping[str, str]) -> dict[str, float]:
    """What each column's measurement error is multiplied by when
    :func:`read_trajectory` reads the file with ``units``.

    An error given in the unit a column's header states is in the unit the
    column is read in once multiplied by its factor. A column that is not
    converted has 1, and so has a temperature read from °C into kelvin: its
    values shift, and an error of one degree stays one degree.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.
    units : mapping of str to str
        The unit each named column is read in, as :func:`read_trajectory` takes it.

    Returns
    -------
    dict of str to float
        By column name, ``"t"`` included.

    Raises
    ------
    ValueError
        As :func:`read_trajectory`, for a unit that cannot be read or converted.
    """
    pairs = (split_unit(h) for h in _raw_header(path))
    return {name: _unit_factor(path, name, unit, units.get(name)) for name, unit in pairs}


#: A header that states its unit: ``name [unit]``.
_UNIT_HEADER = re.compile(r"^(?P<name>.*?\S)\s*\[(?P<unit>[^\[\]]*)\]$")


def unit_header(name: str, unit: str | None) -> str:
    """The column header that states ``unit``: ``name [unit]``, or ``name``
    alone for no unit or a blank one. :func:`split_unit` reads it back.

    Parameters
    ----------
    name : str
        The column's name.
    unit : str or None
        The unit its values are in.

    Returns
    -------
    str
    """
    return f"{name} [{unit}]" if unit else name


def split_unit(header: str) -> tuple[str, str | None]:
    """A column header as its name and the unit it states (``None`` if none);
    the inverse of :func:`unit_header`."""
    match = _UNIT_HEADER.match(header.strip())
    if match is None:
        return header, None
    return match["name"], match["unit"].strip()


def _raw_header(path) -> list[str]:
    """The header row of a trajectory table as written, units and all."""
    separator = CSV_STYLES[detect_csv_style(path)][0]
    with open(path, newline="", encoding=CSV_ENCODING) as handle:
        header = next(csv.reader(handle, delimiter=separator), None)
    if not header:
        raise ValueError(f"{path} is empty")
    if split_unit(header[0])[0] != "t":
        raise ValueError(f"{path} is not a trajectory table (its first column is not 't')")
    return header


def refuse_repeated(path, header: Sequence[str], read=None) -> None:
    """Refuse a table that has a column it is read by more than once: which of
    them is meant cannot be known.

    Parameters
    ----------
    path : str or pathlib.Path
        The table, as the error names it.
    header : sequence of str
        Its column names in order, without units.
    read : collection of str, optional
        The columns read; a repeated name outside it is passed over. Default:
        every column.

    Raises
    ------
    ValueError
        Naming each repeated column and its positions, counted from 1.
    """
    where = {}
    for i, name in enumerate(header, start=1):
        if read is None or name in read:
            where.setdefault(name, []).append(str(i))
    repeated = [
        f"{name!r} (columns {', '.join(at[:-1])} and {at[-1]})"
        for name, at in where.items()
        if len(at) > 1
    ]
    if repeated:
        raise ValueError(f"{path} has more than one column {', '.join(repeated)}")


def _in_unit(path, name: str, values: np.ndarray, declared, units) -> np.ndarray:
    """A column's values in the unit ``units`` asks for, from the one its
    header states (a temperature between kelvin and degrees Celsius too); as
    read when either is missing."""
    wanted = (units or {}).get(name)
    have, want = temperature_scale(declared or ""), temperature_scale(wanted or "")
    if have is not None and want is not None:  # a temperature: a shift, not a factor
        return from_kelvin(to_kelvin(values, have), want)
    factor = _unit_factor(path, name, declared, wanted)
    return values if factor == 1.0 else values * factor


def _unit_factor(path, name: str, declared: str | None, wanted: str | None) -> float:
    """What a difference in a column's values is multiplied by to be in the unit
    ``wanted``, from the one its header states: 1 when either is missing, and
    for a temperature, whose degree has one size on both scales. A stated unit
    is refused where the one wanted is blank, which is one not known."""
    if not declared or wanted is None:
        return 1.0
    if not wanted.strip():
        raise ValueError(
            f"{path}: column {name!r} states the unit {declared!r}, but {name!r} has no known "
            f"unit to convert it into. Give the values as the model holds them, under a "
            f"header without a unit."
        )
    if temperature_scale(declared) is not None and temperature_scale(wanted) is not None:
        return 1.0
    try:
        factor = conversion_factor(declared, wanted)
    except ValueError:
        raise ValueError(
            f"{path}: column {name!r} is in {declared!r}, which cannot be converted "
            f"into {wanted!r}, the unit it is read in"
        ) from None
    if factor is None:
        if declared == wanted:  # one spelling, though not one the unit reader knows
            return 1.0
        raise ValueError(
            f"{path}: column {name!r} states the unit {declared!r}, which cannot be "
            f"read, so it cannot be converted into {wanted!r}, the unit it is read in. "
            f"Write the header in a unit aquakin reads, such as 'min', 'h', 'd' or 'umol/L'."
            f"{refusal_hint(declared)}"
        )
    return factor


def write_matrix(
    path,
    matrix,
    rows: Sequence[str],
    columns: Sequence[str] | None = None,
    *,
    style: str | None = None,
) -> Path:
    """Write a matrix with named rows and columns (a Fisher information, a covariance).

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write.
    matrix : array-like
        Shape ``(len(rows), len(columns))``.
    rows : sequence of str
        Row names.
    columns : sequence of str, optional
        Column names (default: the row names, for a square matrix).
    style : str, optional
        One of :data:`CSV_STYLES` (default: :func:`current_csv_style`).

    Returns
    -------
    pathlib.Path
    """
    style = _style(style)
    decimal = CSV_STYLES[style][1]
    columns = list(rows if columns is None else columns)
    rows = list(rows)
    m = np.asarray(matrix, dtype=float)
    if m.shape != (len(rows), len(columns)):
        raise ValueError(f"the matrix has shape {m.shape} for {len(rows)} x {len(columns)} names")
    body = ([name, *(_text(v, decimal) for v in m[i])] for i, name in enumerate(rows))
    return _write_csv(path, ["", *columns], body, style)


def read_matrix(path) -> tuple[np.ndarray, list[str], list[str]]:
    """Read a file written by :func:`write_matrix`.

    Returns
    -------
    matrix : numpy.ndarray
    rows, columns : list of str
    """
    header, body, decimal = _read_csv(path)
    columns = header[1:]
    names = [row[0] for row in body]
    m = np.asarray([[_parse(x, decimal) for x in row[1:]] for row in body], dtype=float).reshape(
        len(names), len(columns)
    )
    return m, names, columns


def write_table(path, columns: Mapping, *, style: str | None = None) -> Path:
    """Write named columns of equal length as a CSV table (a profile, a ranking).

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write.
    columns : mapping of str to sequence
        ``{name: values}``; numbers are written exactly, text as it is, and
        ``None`` as an empty cell.
    style : str, optional
        One of :data:`CSV_STYLES` (default: :func:`current_csv_style`).

    Returns
    -------
    pathlib.Path
    """
    style = _style(style)
    decimal = CSV_STYLES[style][1]
    names = list(columns)
    data = [list(columns[n]) for n in names]
    if len({len(c) for c in data}) > 1:
        raise ValueError("every column of a table has the same length")

    def cell(v):
        if v is None:
            return ""
        if isinstance(v, str):
            return v
        return _text(_number(v), decimal)

    n = len(data[0]) if data else 0
    return _write_csv(path, names, ([cell(c[i]) for c in data] for i in range(n)), style)


def read_table(path) -> dict[str, list]:
    """Read a file written by :func:`write_table`.

    Returns
    -------
    dict of str to list
        Each column's cells: a float where the cell reads as a number, ``None``
        where it is empty, the text otherwise.
    """

    def value(text):
        if text == "":
            return None
        try:
            return _parse(text, decimal)
        except ValueError:
            return text

    header, rows, decimal = _read_csv(path)
    return {name: [value(row[j]) for row in rows] for j, name in enumerate(header)}
