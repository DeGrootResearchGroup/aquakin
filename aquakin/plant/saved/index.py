"""A study's results index: what each result table holds, for a reader to ask
for a slice of it rather than read it whole.

The run writes ``results/index.yaml`` beside its result files (its digest is in
``run.yaml`` with theirs); a study run by an earlier aquakin has none, and its
index is built from its files when it is read. Either way the same
:func:`build_index` describes the files, so the two cannot disagree.

Each CSV table is described by its ``layout`` (``trajectory``: a ``t`` column
and named series; ``table``: named columns, such as the posterior's draws;
``matrix``: named rows and columns), its ``columns``, its ``rows``, and for a
trajectory its ``t`` range; a table keyed by stream (or experiment) has its
columns grouped as ``groups: {stream: [channels]}`` and their ``units`` where
the plant still builds. The observations a calibration was fitted to are the
table ``data``, read from the study's own data table.

A unit's state table (``states/<unit>``) takes its ``units`` and its ``phases``
from the unit's declared state layout (:func:`state_units`), not from the
stream the unit passes on: a delay's states are loads, an IFAS tank's film
layers and a headspace's gas are entries of their own.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from aquakin.core.units import prettify_units
from aquakin.plant.errors import WiringError
from aquakin.plant.measures import KEYWORDS, Measure, as_measure, channel_unit
from aquakin.plant.saved.common import DRAWS_FILE, INDEX_FILE, STATES_DIR
from aquakin.plant.unit_group import stream_unit
from aquakin.utils.result_files import (
    CSV_ENCODING,
    CSV_STYLES,
    detect_csv_style,
    read_trajectory,
    trajectory_header,
)
from aquakin.utils.yaml_text import load_yaml

#: The table of a calibration's observations (not a result file: read from the
#: study's data table).
DATA_TABLE = "data"

#: The table of a calibration's fitted channels at the data times
#: (``fitted.csv``).
FITTED_TABLE = "fitted"


@dataclass
class IndexInputs:
    """What the index needs to know about a study beyond its files.

    Attributes
    ----------
    kind : str
        The study's kind.
    groups : list of str
        The streams (or a reactor study's experiments) the series columns are
        named after, ``"<group>.<channel>"``.
    flowsheet : pathlib.Path or None
        The flowsheet the units are read from (``None``: no units, unless
        ``plant`` gives them).
    time_unit : str or None
        The unit of the series' times, when the study sets one (otherwise the
        plant's clock).
    observations : callable or None
        Returns the calibration's observations ``(t, {column: values})``, or
        ``None`` when there are none.
    plant : Plant or None
        The plant the units are read from, in place of a flowsheet (a solution
        saved from a script).
    """

    kind: str
    groups: list[str] = field(default_factory=list)
    flowsheet: Path | None = None
    time_unit: str | None = None
    observations: Callable[[], tuple[np.ndarray, dict] | None] | None = None
    plant: Any = None


def build_index(out: Path, inputs: IndexInputs) -> dict:
    """Describe the result files in ``out``.

    A folder inside ``out`` that holds an index of its own (a scenario's run)
    is results of its own, so its files are left out.

    Parameters
    ----------
    out : pathlib.Path
        The results folder.
    inputs : IndexInputs
        What the files do not say themselves.

    Returns
    -------
    dict
        ``{"kind", "time_unit", "csv", "tables": {name: entry}, "files": [...]}``;
        ``csv`` is the style the result tables are written in (``None`` when
        there are none, or they differ).
    """
    tables: dict = {}
    nested = {p.parent for p in out.rglob(INDEX_FILE) if p.parent != out}
    files = sorted(
        p.relative_to(out).as_posix()
        for p in out.rglob("*")
        if p.is_file() and p.name != INDEX_FILE and nested.isdisjoint(p.parents)
    )
    for name in files:
        if name.endswith(".csv"):
            tables[name.removesuffix(".csv")] = _describe(out, name, inputs.groups)
    if inputs.observations is not None:
        observed = inputs.observations()
        if observed is not None:
            t, columns = observed
            tables[DATA_TABLE] = {
                "layout": "trajectory",
                **_series(t, list(columns), _stream_groups(list(columns), inputs.groups)),
            }
    # The units of every group the tables hold: named streams, outlets and
    # influents by their model; a unit's states by its declared layout.
    names = sorted({g for entry in tables.values() for g in entry.get("groups", {})})
    plant = inputs.plant if inputs.plant is not None else flowsheet_plant(inputs.flowsheet)
    units, clock = plant_units(plant, names) if plant is not None else ({}, None)
    held = state_units(plant) if plant is not None else {}
    for name, entry in tables.items():
        if name.startswith(f"{STATES_DIR}/"):
            _attach_state_units(entry, held)
        else:
            _attach_units(entry, units)
    styles = {detect_csv_style(out / entry["file"]) for entry in tables.values() if "file" in entry}
    return {
        "kind": inputs.kind,
        "time_unit": inputs.time_unit or clock,
        "csv": styles.pop() if len(styles) == 1 else None,
        "tables": tables,
        "files": files,
    }


def read_index(out: Path, inputs: Callable[[], IndexInputs]) -> dict:
    """A folder of results' index: its ``index.yaml``, or one built from its
    files (a study run before aquakin wrote one).

    Parameters
    ----------
    out : pathlib.Path
        The results folder.
    inputs : callable
        Gives the :class:`IndexInputs`, called only when there is no file.
    """
    file = out / INDEX_FILE
    if file.is_file():
        return load_yaml(file.read_text(encoding="utf-8"))
    return build_index(out, inputs())


def _describe(out: Path, name: str, groups: list[str]) -> dict:
    """One CSV result file's entry (``name`` relative to the results folder)."""
    path = out / name
    separator = CSV_STYLES[detect_csv_style(path)][0]
    with open(path, newline="", encoding=CSV_ENCODING) as handle:
        header = next(csv.reader(handle, delimiter=separator), [])
    if header and header[0] == "t":
        t, _ = read_trajectory(path, [])
        columns = trajectory_header(path)[1:]
        # A state table (states/<unit>.csv) holds one unit's entries, whose names
        # may hold a dot ("film1.SS") that by itself would look like a group's end.
        whole = [path.stem] if Path(name).parent.name == STATES_DIR else None
        entry = {
            "layout": "trajectory",
            **_series(t, columns, whole or _stream_groups(columns, groups)),
        }
    elif header and header[0] == "":
        entry = {"layout": "matrix", "columns": header[1:], "rows": _count_rows(path)}
    else:
        entry = {"layout": "table", "columns": header, "rows": _count_rows(path)}
        if path.name == DRAWS_FILE:
            entry["axis"] = "draw"
    return {"file": name, **entry}


def _series(t, columns: list[str], groups: list[str]) -> dict:
    """A trajectory's columns, rows and time range, its columns grouped by the
    one of ``groups`` (a stream, an experiment or a unit) each is named after."""
    t = np.asarray(t, dtype=float)
    grouped = by_group(dict.fromkeys(columns), groups)
    entry: dict = {
        "columns": columns,
        "rows": int(t.size),
        "t": [finite(t[0]), finite(t[-1])] if t.size else None,
        "groups": {g: list(channels) for g, channels in grouped.items()},
    }
    return entry


def _stream_groups(columns: list[str], groups: list[str]) -> list[str]:
    """``groups`` and the streams a table holds whole: each of those writes its
    flow, ``<stream>.Q``.

    A simulation saves the plant's outlets and influents beside the streams a
    study names, so a table's own columns name them: an outlet ``tank.out``
    beside a saved unit ``tank`` is then its own group, not channels ``out.*``
    of ``tank``.

    Parameters
    ----------
    columns : list of str
        The table's ``<group>.<channel>`` columns.
    groups : list of str
        The streams (or experiments) the study names.

    Returns
    -------
    list of str
    """
    return [*groups, *(c.removesuffix(".Q") for c in columns if c.endswith(".Q"))]


def _attach_units(entry: dict, units: dict) -> None:
    """Give a table entry the units its grouped columns have, where known."""
    known = {
        g: {c: units[g][c] for c in channels if c in units.get(g, {})}
        for g, channels in (entry.get("groups") or {}).items()
    }
    if any(known.values()):
        entry["units"] = {g: u for g, u in known.items() if u}


def _attach_state_units(entry: dict, held: dict) -> None:
    """Give a unit's state table the units and phases its layout declares
    (:func:`state_units`), where the plant still has the unit."""
    groups = entry.get("groups") or {}
    for key in ("units", "phases"):
        known = {
            g: {c: held[g][key][c] for c in channels if c in held[g][key]}
            for g, channels in groups.items()
            if g in held
        }
        if any(known.values()):
            entry[key] = {g: by for g, by in known.items() if by}


def _count_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def finite(value):
    """``value`` as plain floats, ``None`` where one is not finite (lists and
    mappings element by element)."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    value = float(value)
    return value if math.isfinite(value) else None


def by_group(columns: dict, groups: list[str]) -> dict:
    """``{"<group>.<channel>": values}`` as ``{group: {channel: values}}`` (a
    stream name may hold a dot, so the longest group that prefixes a column wins)."""
    out: dict = {}
    longest = sorted(groups, key=len, reverse=True)
    for column, values in columns.items():
        group = next((g for g in longest if column.startswith(g + ".")), None)
        if group is None:
            group, _, channel = column.rpartition(".")
        else:
            channel = column[len(group) + 1 :]
        out.setdefault(group, {})[channel] = values
    return out


def model_of(plant, stream: str):
    """The kinetic model of a stream: an influent's, or that of the unit the
    stream leaves (or the unit itself, named alone)."""
    if stream in plant.influents:
        return plant.influents[stream].model
    return plant.units[stream_unit(plant, stream)].model


def flowsheet_plant(flowsheet: Path | None):
    """The plant ``flowsheet`` builds, or ``None`` when there is no flowsheet or
    it no longer builds (the results are then shown without units)."""
    if flowsheet is None:
        return None
    from aquakin.plant import Plant

    try:
        return Plant.from_spec(flowsheet)
    except (ValueError, KeyError, OSError, yaml.YAMLError):
        # Units are a courtesy: the results are shown without them when the
        # flowsheet no longer builds (an edited spec, a missing model or table).
        return None


def stream_units(flowsheet: Path | None, streams: list[str]) -> tuple[dict, str | None]:
    """Each stream's units by channel, and the plant's clock; empty when there is
    no flowsheet or it no longer builds (the results are shown without units then)."""
    plant = flowsheet_plant(flowsheet)
    if plant is None:
        return {}, None
    return plant_units(plant, streams)


def plant_units(plant, streams: list[str]) -> tuple[dict, str | None]:
    """Each stream's (or unit's) units by channel, and the plant's clock."""
    clock = plant.time_unit
    units = {}
    for stream in streams:
        try:
            model = model_of(plant, stream)
        except (KeyError, WiringError):
            # A stream (or unit) the plant no longer has, or a group of several
            # outlets named without one: no units.
            continue
        species = {sp: prettify_units(model.units_of(sp)) for sp in model.species}
        units[stream] = {
            "Q": f"m³/{clock}" if clock else "",
            "T": "°C",
            **measure_units(model),
            **species,
        }
    return units, clock


def state_units(plant) -> dict:
    """Each unit's state entries' units and phases, as its declared layout
    gives them (:meth:`~aquakin.plant.units.Unit.state_layout`).

    A unit whose temperature is a state has a ``T`` entry beside its layout's,
    labelled ``°C`` (the readers show it in °C, the files keep kelvin) and in
    no phase.

    Parameters
    ----------
    plant : Plant

    Returns
    -------
    dict
        ``{unit: {"units": {name: unit}, "phases": {name: phase}}}`` for every
        unit with a state.
    """
    out = {}
    for unit, names in plant.state_names().items():
        layout = plant.units[unit].state_layout()
        units = dict(zip(layout.names, layout.units(plant.time_unit), strict=True))
        phases = dict(zip(layout.names, layout.phases, strict=True))
        out[unit] = {
            "units": {n: "°C" if n not in units else prettify_units(units[n]) for n in names},
            "phases": {n: phases.get(n, "none") for n in names},
        }
    return out


def measure_units(model) -> dict:
    """The units of the measurement keywords a stream of ``model`` gives, for
    display: those :func:`~aquakin.plant.measures.channel_unit` gives them in
    (COD, TKN, NOx, TN and TP in canonical g/m³, whatever the species' own
    units), so a label is the unit the channel's value is in. A keyword the
    model cannot give has none."""
    out = {}
    for keyword in KEYWORDS:
        if keyword in ("Q", "T"):
            continue  # the plant's clock and °C, labelled by the caller
        try:
            unit = channel_unit(model, keyword, None)
        except KeyError:
            continue
        if unit:
            out[keyword] = prettify_units(unit)
    return out


def measured_units(plant, stream: str, channels) -> dict[str, str]:
    """The units of the channels of the user's own on a stream, ``{name: unit}``:
    those that :func:`plant_units` does not name.

    Parameters
    ----------
    plant : Plant
    stream : str
        A stream (or unit) of the plant.
    channels : sequence of (str or Measure) or None
        The channels measured there; a species or a measurement keyword is left
        out.

    Returns
    -------
    dict
        A measure's unit is the one its terms share, and ``""`` when they share
        none or it is not known.
    """
    out = {}
    for channel in map(as_measure, channels or ()):
        if isinstance(channel, Measure):
            try:
                unit = channel_unit(model_of(plant, stream), channel, plant.time_unit)
            except ValueError:  # its terms are in different units
                unit = ""
            out[channel.name] = prettify_units(unit)
    return out


def plant_observations(data: Path | None, names: list[str], units: dict[str, str]):
    """The measured channels ``names`` of a flowsheet study's data table, as
    ``(t, {column: values})`` in ``units`` (see :func:`data_units`), or ``None``
    when it has no table."""
    if data is None or not data.is_file():
        return None
    header = trajectory_header(data)
    return read_trajectory(data, [n for n in header[1:] if n in names], units=units)


def data_units(units: dict, clock: str | None, time_unit: str | None) -> dict[str, str]:
    """The unit each column of a flowsheet study's data table is read in,
    ``{"<stream>.<channel>": unit, "t": unit}``: the channels' units as
    :func:`plant_units` gives them (``units``, by stream), but a temperature
    in kelvin, the plant's scale it is fitted on (:func:`plant_units` labels it
    °C for display), and ``t`` in the study's ``time_unit``, else the plant's
    ``clock``."""
    out = {
        f"{stream}.{name}": "K" if name == "T" else unit
        for stream, by in units.items()
        for name, unit in by.items()
    }
    return {**out, "t": time_unit or clock or ""}
