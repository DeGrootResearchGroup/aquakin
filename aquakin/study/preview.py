"""A table previewed before a study reads it (:func:`preview_table`).

The preview reads the file through the readers a study uses: a ``data:`` table
through :func:`~aquakin.utils.result_files.read_trajectory`, an influent table
through :func:`~aquakin.plant.influent.read_influent_table`. Its columns are
matched to the plant through :func:`~aquakin.plant.measures.channel_unit`. So
the preview and the study cannot disagree about a file: what the preview
refuses, the study refuses with the same message.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from aquakin.plant.stream_reading import stream_names
from aquakin.study.common import StudyError

__all__ = ["HEAD_ROWS", "preview_table"]

#: How many of the table's first rows the preview gives.
HEAD_ROWS = 5


def preview_table(path, flowsheet=None) -> dict:
    """What a CSV table holds, and how a study of a flowsheet would read it.

    Parameters
    ----------
    path : str or pathlib.Path
        The table.
    flowsheet : str or pathlib.Path, optional
        A flowsheet file. With one, each column is matched to the plant: as a
        ``data:`` table's ``<stream>.<channel>`` column, and as a column of a
        table that feeds each of the plant's influents.

    Returns
    -------
    dict
        ``{"file", "style", "table", "data", "influents", "clock"}``:

        - ``style``: the CSV style the file is written in.
        - ``table``: as a ``data:`` table reads it, ``{"rows", "time",
          "columns", "head"}``: the number of rows; the time column's
          ``start``, ``stop``, smallest and largest ``step`` and whether it
          ``increases``; each other column's ``min``, ``max`` and number of
          ``missing`` (NaN) values; the first :data:`HEAD_ROWS` rows. The
          numbers are as the file has them: a column whose header states a unit
          (``COD [kg/m3]``), and the time, carry it as ``unit``. When the file
          is no such table, ``{"error": message}`` instead.
        - ``data`` (with a flowsheet, and a table that reads): each column but
          ``t`` as ``{"stream", "channel", "unit"}``, the unit a study reads it
          in (converting a column whose header states another), or ``{"error": message}`` when the plant has no such channel;
          ``{"error": message}`` alone when no column names a stream.
        - ``influents`` (with a flowsheet): for each influent, ``{"columns":
          {column: unit}}`` when the file is a table that can feed it, else
          ``{"error": message}``.
        - ``streams`` (when a ``data`` column matches no channel): the
          plant's streams, which a column's ``<stream>`` names.
        - ``clock`` (with a flowsheet): the plant's time unit, the unit of
          ``t`` and of a flow.

        A value no number can stand for (an empty column's ``min``) is
        ``None``.

    Raises
    ------
    StudyError
        If the file does not exist.
    """
    from aquakin.utils.result_files import detect_csv_style

    path = Path(path)
    if not path.is_file():
        raise StudyError(f"{path} does not exist")
    preview: dict = {"file": path.name, "style": detect_csv_style(path)}
    preview["table"], columns = _table(path)
    if flowsheet is None:
        return preview
    from aquakin.plant import Plant

    plant = Plant.from_spec(flowsheet)
    preview["clock"] = plant.time_unit
    if columns is not None and not any("." in c for c in columns):
        preview["data"] = {"error": "no column is '<stream>.<channel>', as a data: table's are"}
    elif columns is not None:
        preview["data"] = _data_columns(plant, list(columns))
        if any("error" in match for match in preview["data"].values()):
            # Named once, for the columns that match no stream.
            preview["streams"] = stream_names(plant)
    preview["influents"] = {name: _as_influent(plant, name, path) for name in plant.influents}
    return preview


def _table(path: Path) -> tuple[dict, dict | None]:
    """The summary of a ``data:`` table and its columns, or the reader's error
    and ``None``."""
    from aquakin.utils.result_files import read_trajectory, trajectory_units

    try:
        t, columns = read_trajectory(path)
        stated = {name: {"unit": unit} for name, unit in trajectory_units(path).items() if unit}
    except ValueError as exc:
        return {"error": str(exc)}, None
    steps = np.diff(t)
    summary = {
        "rows": len(t),
        "time": {
            "start": _value(t[0]) if len(t) else None,
            "stop": _value(t[-1]) if len(t) else None,
            "step": _range(steps),
            "increases": bool(np.all(steps > 0)),
            **stated.get("t", {}),
        },
        "columns": {n: {**_column(v), **stated.get(n, {})} for n, v in columns.items()},
        "head": [
            [_value(t[i]), *(_value(v[i]) for v in columns.values())]
            for i in range(min(HEAD_ROWS, len(t)))
        ],
    }
    return summary, columns


def _column(values: np.ndarray) -> dict:
    return {**_range(values[~np.isnan(values)]), "missing": int(np.isnan(values).sum())}


def _range(values: np.ndarray) -> dict:
    """``{"min", "max"}`` of some numbers, ``None`` each when there are none."""
    if not len(values):
        return {"min": None, "max": None}
    return {"min": _value(values.min()), "max": _value(values.max())}


def _value(x) -> float | None:
    """A number as JSON holds it: NaN (no value) as ``None``."""
    x = float(x)
    return None if math.isnan(x) else x


def _data_columns(plant, columns: list[str]) -> dict:
    """Each ``<stream>.<channel>`` column, matched to the plant's streams."""
    from aquakin.plant.measures import channel_unit
    from aquakin.plant.saved.index import by_group, model_of

    streams = stream_names(plant)
    grouped = by_group({c: c for c in columns}, streams)
    out = {}
    for stream, channels in grouped.items():
        for channel, column in channels.items():
            if not stream:
                out[column] = {"error": "not '<stream>.<channel>'"}
                continue
            if stream not in streams:
                out[column] = {"error": f"the plant has no stream {stream!r}"}
                continue
            try:
                unit = channel_unit(model_of(plant, stream), channel, plant.time_unit)
            except (KeyError, ValueError) as exc:
                out[column] = {"error": str(exc.args[0])}
                continue
            out[column] = {"stream": stream, "channel": channel, "unit": unit}
    return {c: out[c] for c in columns}


def _as_influent(plant, name: str, path: Path) -> dict:
    """The file read as the table that feeds the influent ``name``: each
    column's unit, or the reader's error."""
    from aquakin.plant.influent import influent_table_header, read_influent_table
    from aquakin.plant.measures import channel_unit

    model = plant.influents[name].model
    try:
        read_influent_table(path, model)
    except ValueError as exc:
        return {"error": str(exc)}
    clock = plant.time_unit or ""
    return {
        "columns": {
            c: clock if c == "t" else channel_unit(model, c, plant.time_unit)
            for c in influent_table_header(path)
        }
    }
