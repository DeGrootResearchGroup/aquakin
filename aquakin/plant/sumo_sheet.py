"""Set a plant up in Dynamita's SUMO by hand: a setup sheet and its influent.

SUMO documents no file its drawing can be read from, so a plant is drawn there
unit by unit. :func:`write_sumo_plant_sheet` writes the workbook to type from:
every unit with its settings, every pipe, the model constants the plant changes
and each influent's averages. :func:`write_sumo_influent` writes an influent's
series in either form SUMO reads: the table pasted into its Inputs tab, or the
file its ``loadtsv`` command reads
(https://wiki.dynamita.com/en/sumocore-commands).
"""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Iterator, Mapping
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from aquakin.plant.catalog import unit_kind
from aquakin.plant.spec import load_spec_file
from aquakin.utils.sumo_model import SumoModel, sumo_model
from aquakin.utils.sumoslang import SumoExportError
from aquakin.utils.unit_convert import conversion_factor
from aquakin.utils.xlsx import Header, Rows, write_xlsx

if TYPE_CHECKING:
    from aquakin.plant.influent import InfluentSeries
    from aquakin.plant.plant import Plant

# The unit of SUMO's library that does each kind's job (its names, from
# https://wiki.dynamita.com/en/process_units); a kind not listed has none that is
# the same calculation, and the sheet says so.
_COUNTERPARTS = {
    "influent": "Influent",
    "cstr": "CSTR",
    "mbr": "MBR",
    "sbr": "SBR",
    "ifas": "MBBR",
    "digester": "Digester",
    "headspace_digester": "Digester",
    "clarifier": "Clarifier (1D layered flux model)",
    "ideal_clarifier": "Clarifier (volumeless point separator)",
    "primary_clarifier": "Primary",
    "thickener": "Thickener (volumeless point separator)",
    "mixer": "Flow combiner",
    "splitter": "Flow divider (fraction)",
    "setpoint_splitter": "Flow divider (pumped flow)",
    "storage": "Equalization basin",
    "dosing": "Metal dose or Carbon dose",
}

# Settings that name aquakin's own bookkeeping, not the plant.
_NOT_SHOWN = frozenset({"kind", "label", "model", "output_port", "input_port", "size_parameters"})
_NOT_SHOWN |= {"overflow_port", "underflow_port", "input_port_names", "constants"}
_NOT_SHOWN |= {"init_underflow_Q", "init_feed_tss", "tss_factors_per_model_unit"}

# An aeration's fields that act only while its kLa is set by a controller.
_CONTROLLER_ONLY = frozenset(
    {"controller", "sensor", "gain", "Kp", "Ti", "Tt", "kla_offset", "kla_min", "kla_max"}
)


def _plant_spec(plant: Plant) -> dict:
    """The plant's flowsheet spec, any influent series written beside it and left."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "plant.yaml"
        plant.to_spec(path)
        return load_spec_file(path)


def _leaves(name: str, value: Any) -> Iterator[tuple[str, Any]]:
    """A setting's values as ``(dotted name, plain value)``, unset ones left out."""
    if value is None or value == {} or value == []:
        return
    if isinstance(value, Mapping):
        fields = dict(value)
        if name == "aeration":
            unused = set() if fields.get("do_setpoint") is not None else set(_CONTROLLER_ONLY)
            if not fields.get("temperature_correction"):
                unused |= {"ref_T", "kla_theta"}
            fields = {k: v for k, v in fields.items() if k not in unused}
        for key, item in fields.items():
            yield from _leaves(f"{name}.{key}", item)
    elif isinstance(value, list) and any(isinstance(item, (Mapping, list)) for item in value):
        for i, item in enumerate(value, start=1):
            yield from _leaves(f"{name}.{i}", item)
    elif isinstance(value, list):
        yield name, ", ".join(map(str, value))
    elif isinstance(value, bool):
        yield name, "yes" if value else "no"
    else:
        yield name, value


def _unit_rows(units: Mapping[str, dict]) -> Rows:
    header = ("Unit", "Kind", "Unit to draw in SUMO", "Setting", "Value", "What it is")
    rows: list[list] = [[*map(Header, header)]]
    for uid, entry in units.items():
        kind = unit_kind(entry["kind"])
        help_of = {s.name: s.help.partition(". ")[0].rstrip(".") for s in kind.settings}
        counterpart = _COUNTERPARTS.get(kind.kind, "none that calculates the same")
        rows.append([uid, kind.label, counterpart])
        if kind.kind == "influent":
            continue  # its values are on the Influents worksheet
        for setting, given in entry.items():
            if setting in _NOT_SHOWN:
                continue
            for name, value in _leaves(setting, given):
                about = help_of.get(setting, "") if name == setting else ""
                rows.append([uid, None, None, name, value, about])
    return rows


def _pipe_rows(connections: list) -> Rows:
    rows: list[list] = [[*map(Header, ("From unit", "Outlet", "To unit", "Inlet", "Note"))]]
    for entry in connections:
        note = ""
        if isinstance(entry, str):
            source, target = entry.split(" -> ")
        else:
            source, target = entry["from"], entry["to"]
            if "translator" in entry:
                note = "the stream changes model here"
        rows.append([*source.split("."), *target.split("."), note])
    return rows


def _constant_rows(models: Mapping[str, dict]) -> Rows:
    rows: list[list] = [[*map(Header, ("Model", "Parameter", "Value in this plant"))]]
    for name, entry in models.items():
        rows += [[name, key, value] for key, value in (entry.get("parameters") or {}).items()]
    return rows


def _influent_rows(influents: Mapping[str, InfluentSeries]) -> Rows:
    header = ("Influent", "Quantity", "Flow-weighted average", "Unit")
    rows: list[list] = [[*map(Header, header)]]
    for name, series in influents.items():
        flow, load = _averages(series)
        rows.append([name, "Flow (average over time)", flow, f"m3/{series.model.time_unit}"])
        for species, value in zip(series.model.species, load, strict=True):
            rows.append([name, species, float(value), series.model.units_of(species)])
    return rows


def _averages(series: InfluentSeries) -> tuple[float, np.ndarray]:
    """The mean flow, and each concentration weighted by the flow, over the series."""
    t, q, c = (np.asarray(a, dtype=float) for a in (series.t, series.Q, series.C))
    if t[-1] == t[0]:
        return float(q[0]), c[0]
    span = t[-1] - t[0]
    flow = float(np.trapezoid(q, t) / span)
    if flow == 0.0:
        return 0.0, np.trapezoid(c, t, axis=0) / span
    return flow, np.trapezoid(q[:, None] * c, t, axis=0) / (flow * span)


_HELP = (
    "What to draw and type to set this plant up in SUMO. Values are aquakin's, in m, m3, d, g "
    "and K unless the setting says otherwise.",
    "Units: draw the unit named in the third column and type its settings, or use the units "
    "exported beside the model (aquakin.utils.sumo_units) for a tank and its feed.",
    "Pipes: every connection, by unit and port.",
    "Constants: the model parameters this plant sets; type them if the exported model file does "
    "not already hold them.",
    "kLa here is the coefficient in clean water. SUMO's own tanks take an air flow and work out "
    "kLa; to compare the two programs, use a tank that takes kLa directly.",
    "A clarifier's results differ between programs by its settling function and layer count: "
    "check that both use the same ones before comparing solids.",
)


def write_sumo_plant_sheet(plant: Plant, path: str | PathLike) -> None:
    """Write the workbook a plant is set up in SUMO from.

    Parameters
    ----------
    plant : Plant
        The plant.
    path : str or path-like
        The ``.xlsx`` file to write, replacing any there: worksheets ``Units``,
        ``Pipes``, ``Constants`` and ``Influents``.

    Raises
    ------
    SpecError
        If the plant cannot be written as a flowsheet spec, as
        :meth:`~aquakin.plant.Plant.to_spec`.
    """
    spec = _plant_spec(plant)
    write_xlsx(
        path,
        {
            "Help": [[line] for line in _HELP],
            "Units": _unit_rows(spec["units"]),
            "Pipes": _pipe_rows(spec["connections"]),
            "Constants": _constant_rows(spec["models"]),
            "Influents": _influent_rows(plant.influents),
        },
    )


def write_sumo_influent(
    series: InfluentSeries,
    path: str | PathLike,
    unit: str | None = None,
    sheet: SumoModel | None = None,
) -> None:
    """Write an influent's series as a tab-separated table SUMO reads.

    The columns are the parameters of the ``aquakin influent`` process unit
    (:mod:`aquakin.utils.sumo_units`): ``Q`` and each component's ``_inf``. SUMO
    holds a value until the next one unless linear interpolation is chosen, which
    is what aquakin does.

    Parameters
    ----------
    series : InfluentSeries
        The influent.
    path : str or path-like
        The file to write, replacing any there.
    unit : str, optional
        The influent unit's name in SUMO's code (``"aquakininfluent1"``): the file
        is then for the ``loadtsv`` command, with full variable names and the time
        in days. Without it, the table to paste into the Inputs tab: short names,
        the time in hours and a row of units.
    sheet : SumoModel, optional
        The exported model, when it was exported at other than its defaults.

    Raises
    ------
    SumoExportError
        If the model cannot be exported, as :func:`~aquakin.utils.sumo_model.sumo_model`,
        the series carries a temperature, or two samples share a time, which
        SUMO's table cannot hold.
    """
    if series.T is not None:
        raise SumoExportError(
            "Cannot write this influent for SUMO: it carries a temperature, which the exported "
            "units do not pass on. Set cond_T at the tank, and write the series without it "
            "(dataclasses.replace(series, T=None))."
        )
    components = (sheet or sumo_model(series.model)).components
    per_day = conversion_factor(f"1/{series.model.time_unit}", "1/d")
    assert per_day is not None, "an exported model has a time unit"
    t, q, c = (np.asarray(a, dtype=float) for a in (series.t, series.Q, series.C))
    if np.any(np.diff(t) == 0.0):
        raise SumoExportError(
            "Cannot write this influent for SUMO: two of its samples share a time (a step); "
            "move one of each pair a little."
        )
    names = ["Q", *(f"{component.symbol}_inf" for component in components)]
    if unit is None:
        times = [24.0 * value / per_day for value in t]
        header = [["time", *names], ["h", "m3/d", *(component.unit for component in components)]]
    else:
        times = [value / per_day for value in t]
        header = [["Sumo__Time", *(f"Sumo__Plant__{unit}__param__{name}" for name in names)]]
    with open(path, "w", newline="") as file:
        table = csv.writer(file, delimiter="\t", lineterminator="\n")
        table.writerows(header)
        for time, flow, row in zip(times, per_day * q, c, strict=True):
            table.writerow([repr(float(v)) for v in (time, flow, *row)])
