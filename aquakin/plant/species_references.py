"""Where a flowsheet names a model's species, for an edit that adds or removes some.

Before a model edit that removes a species is saved, every place the flowsheet
names that species is reported, each with what saving does about it:

- ``"drop"``: a value that exists only for that species (an influent's or a
  connection seed's concentration, a reagent's content, a unit for it, an entry
  of a list of species, a co-stripped gas) is left out of the flowsheet saved;
- ``"block"``: a reference whose meaning would break (a setting that is that
  species, a control law or a sensed channel that reads it, an influent table's
  column, a translator that maps it, a connection to another model with no
  translator) stops the save until the flowsheet is edited;
- ``"add"``: an added particulate joins the solids of each clarifier or
  separator on the model, which would otherwise let it leave with the water,
  with its TSS factor where the unit has them;
- ``"warn"``: what an added species means that the user should know (a
  translator into the model gives it nothing, so it arrives at zero).

The edited model's units are found by name in the flowsheet as written, before
the edit renames anything. :func:`species_references` reports;
:func:`drop_references` applies the drops, and the additions.
"""

from __future__ import annotations

import copy
import csv
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from aquakin.plant.catalog import label_of, unit_kind
from aquakin.plant.control_law import ControlLawError, compile_law
from aquakin.plant.measures import MeasureSyntaxError, is_measure_expression, parse_measure
from aquakin.plant.spec import _translators
from aquakin.utils.result_files import CSV_ENCODING

#: What saving does about a reference.
ACTIONS = ("drop", "add", "block", "warn")

#: The settings that list the particulates a unit settles or holds back.
SOLIDS_SETTINGS = ("particulate_species", "settling_species")

#: The setting that gives the TSS of each of them, on the units that weigh them
#: one by one; a species not listed there counts 1.
TSS_FACTORS_SETTING = "tss_factors"


def _ref(path: list, species: str, action: str, message: str) -> dict:
    return {"path": path, "species": species, "action": action, "message": message}


def _models_of(units: dict) -> dict[str, str | None]:
    """Each unit's model by name (``None`` for a unit with none)."""
    return {uid: (entry or {}).get("model") for uid, entry in units.items()}


def species_references(
    spec: dict,
    model: str,
    *,
    removed=(),
    added=(),
    added_solids: Mapping[str, float | None] = MappingProxyType({}),
    compiled=None,
    base_dir=None,
) -> list[dict]:
    """Every place ``spec`` names a species the edit of ``model`` removes, and
    what an added species means for it.

    Parameters
    ----------
    spec : dict
        The flowsheet.
    model : str
        The model edited, by the name the flowsheet gives it.
    removed, added : sequence of str
        The species the edit removes and adds.
    added_solids : mapping of str to float or None
        Those it adds that are particulate, each with the TSS factor a settler
        counts it with (``None`` when the model does not determine it).
    compiled : CompiledModel, optional
        The model as it is before the edit, to read an expression controller's
        law that senses it; without it such a law is not looked at.
    base_dir : str or pathlib.Path, optional
        Where the flowsheet's relative paths (an influent table) point from.

    Returns
    -------
    list of dict
        ``path`` (the keys from the flowsheet's top to the value holding the
        species), ``species``, ``action`` (one of :data:`ACTIONS`) and
        ``message``, a sentence that says where and what saving does; an
        ``"add"`` to a unit with TSS factors has the species' ``tss_factor``.
    """
    removed, added = set(removed), set(added)
    units = spec.get("units") or {}
    models = _models_of(units)
    found: list[dict] = []
    if removed:
        for uid, entry in units.items():
            found += _unit_references(uid, entry or {}, model, models, removed, compiled, base_dir)
    for uid, entry in units.items():
        if entry and entry.get("model") == model:
            found += _solids_additions(uid, entry, added_solids)
    for i, connection in enumerate(spec.get("connections") or []):
        found += _connection_references(i, connection, model, models, removed, added)
    return found


def _unit_references(
    uid: str, entry: dict, model: str, models: dict, removed: set, compiled, base_dir
) -> list[dict]:
    """The references of one unit's settings (see :func:`species_references`)."""
    kind = unit_kind(entry["kind"])
    found = []
    own = entry.get("model") == model
    for s in kind.settings:
        value = entry.get(s.name)
        if value is None:
            continue
        where = ["units", uid, s.name]
        label = label_of(s.name).lower()
        if own and s.type in ("scheduled_species_values", "species_values", "units"):
            found += [
                _ref(where, sp, "drop", f"{uid}: its {label} for {sp} is dropped")
                for sp in sorted(removed & set(value))
            ]
        elif own and s.type == "species_list":
            gone = [sp for sp in value if sp in removed]
            action = "block" if gone and len(gone) == len(value) else "drop"
            for sp in gone:
                message = (
                    f"{uid}: {sp} is its only entry of {label}; choose another"
                    if action == "block"
                    else f"{uid}: {sp} is dropped from its {label}"
                )
                found.append(_ref(where, sp, action, message))
        elif s.type == "species" and value in removed and _senses(uid, entry, model, models):
            found.append(_ref(where, value, "block", f"{uid}: its {label} is {value}"))
        elif own and s.type == "aeration":
            found += _aeration_references(uid, where, value, removed)
        elif s.type == "reagent" and (value or {}).get("model") == model:
            found += [
                _ref(
                    [*where, "composition"],
                    sp,
                    "drop",
                    f"{uid}: its reagent's content of {sp} is dropped",
                )
                for sp in sorted(removed & set((value or {}).get("composition") or {}))
            ]
        elif own and (entry["kind"], s.name) == ("sensor", "measured"):
            found += _channel_references(uid, where, value, removed)
        elif own and (entry["kind"], s.name) == ("expression_controller", "law"):
            found += _law_references(uid, where, value, entry, removed, compiled)
    if own and entry.get("series"):
        found += _table_references(uid, entry["series"], removed, base_dir)
    return found


def _solids_additions(
    uid: str, entry: dict, added_solids: Mapping[str, float | None]
) -> list[dict]:
    """The solids lists of one unit that each added particulate joins, and the
    TSS factor it gets there. A list left empty, or out where that means every
    particulate of the model, needs no addition."""
    settings = {s.name: s for s in unit_kind(entry["kind"]).settings}
    found = []
    for name in SOLIDS_SETTINGS:
        if name not in settings or not _given(entry, settings[name]):
            continue
        for sp, factor in added_solids.items():
            message = f"{uid}: {sp} is added to its {label_of(name).lower()}"
            ref = _ref(["units", uid, name], sp, "add", message)
            if TSS_FACTORS_SETTING in settings and factor is not None:
                ref["message"] += (
                    f", with a TSS factor of {factor:.4g}"
                    if factor
                    else ", but is not counted as suspended solids: its composition gives no COD"
                )
                ref["tss_factor"] = factor
            elif TSS_FACTORS_SETTING in settings:
                ref["message"] += "; it counts 1 g of solids per unit until you give its TSS factor"
            found.append(ref)
    return found


def _given(entry: dict, setting):
    """A setting's value in a unit's ``entry``, its default when left out."""
    value = entry.get(setting.name)
    return setting.default if value is None else value


def _senses(uid: str, entry: dict, model: str, models: dict) -> bool:
    """Whether a unit's ``species`` setting names a species of ``model``: its
    own, or for a dosing unit the model of the unit it senses."""
    if entry["kind"] == "dosing":
        return models.get(entry.get("sensor")) == model
    return entry.get("model") == model


def _aeration_references(uid: str, where: list, value: dict, removed: set) -> list[dict]:
    """An aeration's aerated species (a block) and its co-stripped gases (dropped)."""
    found = []
    if value.get("species") in removed:
        found.append(
            _ref(
                [*where, "species"],
                value["species"],
                "block",
                f"{uid}: its aeration aerates {value['species']}",
            )
        )
    stripped = value.get("stripped")
    names = (
        list(stripped)
        if isinstance(stripped, dict)
        else [row[0] for row in stripped]
        if isinstance(stripped, list)
        else []
    )
    found += [
        _ref([*where, "stripped"], sp, "drop", f"{uid}: {sp} is no longer stripped by its aeration")
        for sp in names
        if sp in removed
    ]
    return found


def _channel_references(uid: str, where: list, channel: str, removed: set) -> list[dict]:
    """A sensed channel that is, or whose measure expression reads, a removed species."""
    if is_measure_expression(channel):
        try:
            read = {sp for sp, _ in parse_measure(channel).weights}
        except MeasureSyntaxError:  # the flowsheet's own check reports it
            return []
    else:
        read = {channel}
    return [_ref(where, sp, "block", f"{uid}: it senses {sp}") for sp in sorted(read & removed)]


def _law_references(
    uid: str, where: list, law: str, entry: dict, removed: set, compiled
) -> list[dict]:
    """A control law that reads a removed species in brackets."""
    if compiled is None:
        return []
    try:
        read = set(
            compile_law(law, entry.get("constants") or {}, compiled, what=f"'{uid}'").species
        )
    except ControlLawError:  # the flowsheet's own check reports it
        return []
    return [
        _ref(where, sp, "block", f"{uid}: its control law reads [{sp}]")
        for sp in sorted(read & removed)
    ]


def _table_references(uid: str, table: str, removed: set, base_dir) -> list[dict]:
    """An influent table with a column for a removed species: its file is the
    user's data, so it is never rewritten here."""
    path = Path(table)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    try:
        with path.open(encoding=CSV_ENCODING, newline="") as f:
            header = next(csv.reader(f), [])
    except OSError:  # the flowsheet's own check reports a missing table
        return []
    columns = {c.split("[")[0].strip() for c in header}
    return [
        _ref(
            ["units", uid, "series"],
            sp,
            "block",
            f"{uid}: its table {table} has a column for {sp}; remove the column",
        )
        for sp in sorted(columns & removed)
    ]


def _connection_references(
    i: int, connection, model: str, models: dict, removed: set, added: set
) -> list[dict]:
    """A connection's seed concentrations, its translator, or the lack of one."""
    if isinstance(connection, str):
        source_end, dest_end = (part.strip() for part in connection.split("->"))
        entry: dict = {"from": source_end, "to": dest_end}
    else:
        entry = connection
    source, dest = (models.get(str(entry.get(k, "")).split(".")[0]) for k in ("from", "to"))
    if model not in (source, dest):
        return []
    label = f"{entry['from']} -> {entry['to']}"
    where = ["connections", i]
    found = []
    seed = (entry.get("seed") or {}).get("concentrations")
    if dest == model and isinstance(seed, dict):
        found += [
            _ref(
                [*where, "seed", "concentrations"],
                sp,
                "drop",
                f"{label}: its seed concentration of {sp} is dropped",
            )
            for sp in sorted(removed & set(seed))
        ]
    translator = entry.get("translator")
    if translator is not None:
        found += _translator_references(
            label, where, translator, source, dest, model, removed, added
        )
    elif None not in (source, dest) and source != dest:  # a unit without one passes the stream on
        found += [
            _ref(
                where,
                sp,
                "block",
                f"{label} joins {source} and {dest} with no translator, and {model} would no "
                f"longer have the same species",
            )
            for sp in sorted(removed | added)
        ]
    return found


def _translator_references(
    label: str, where: list, translator: dict, source, dest, model: str, removed: set, added: set
) -> list[dict]:
    """What a translator reads or writes of the edited model's species, and what
    it gives a species added to its target."""
    cls = _translators().get(translator.get("kind"))
    named = set()
    if cls is not None:
        named = set(cls.SOURCE_SPECIES if source == model else ()) | set(
            cls.TARGET_SPECIES if dest == model else ()
        )
    found = [
        _ref(
            [*where, "translator"],
            sp,
            "block",
            f"{label}: its translator maps {sp}",
        )
        for sp in sorted(removed & named)
    ]
    if dest == model:
        found += [
            _ref(
                [*where, "translator"],
                sp,
                "warn",
                f"{label}: its translator gives {sp} nothing, so it arrives at zero",
            )
            for sp in sorted(added)
        ]
    return found


def drop_references(spec: dict, references: list[dict]) -> dict:
    """``spec`` without the values the ``"drop"`` references name, and with the
    species the ``"add"`` ones give a unit's solids.

    Parameters
    ----------
    spec : dict
        The flowsheet.
    references : list of dict
        As :func:`species_references` gives them.

    Returns
    -------
    dict
        A copy of ``spec``: each dropped species left out of the mapping or
        list its reference's ``path`` names (a stripped gas given as rows, by
        its row), and each added one at the end of its list (and in the unit's
        TSS factors), which starts from the setting's default when the flowsheet
        leaves it out.
    """
    out = copy.deepcopy(spec)
    for ref in references:
        if ref["action"] not in ("drop", "add"):
            continue
        *parents, last = ref["path"]
        holder = out
        for key in parents:
            holder = holder[key]
        if ref["action"] == "add":
            settings = {s.name: s for s in unit_kind(holder["kind"]).settings}
            holder[last] = [*_given(holder, settings[last]), ref["species"]]
            if "tss_factor" in ref:
                factors = _given(holder, settings[TSS_FACTORS_SETTING])
                holder[TSS_FACTORS_SETTING] = {**factors, ref["species"]: ref["tss_factor"]}
            continue
        value = holder[last]
        if isinstance(value, dict):
            value.pop(ref["species"], None)
        else:
            holder[last] = [
                v for v in value if (v[0] if isinstance(v, list) else v) != ref["species"]
            ]
    return out
