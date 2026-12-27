"""The unit form: rows generated from a kind's catalogue settings, and back.

Pure functions, with no page in them. :func:`rows_for` turns one unit into the
rows the Unit panel shows (one per setting; a model's conditions, an
aeration's mode and value, and a reagent's model, label and composition expand
into several), and :func:`read_rows` turns the
edited rows back into the unit's label and settings. No setting, type or choice
is listed here: every row follows from the catalogue.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from aquakin_ui.catalog import applies
from aquakin_ui.document import Flowsheet

AERATION_MODES = ("none", "kla", "do_setpoint", "kla_signal")
_READ_ONLY = ("unsupported",)


def _float_text(value: float) -> str:
    """The shortest text that reads back as exactly ``value`` (``240``, not ``240.0``).

    A field must never show a rounded value: Apply reads the text back, so a
    rounded one would silently replace the stored number.
    """
    text = repr(value)
    return text[:-2] if text.endswith(".0") else text


def _text(value) -> str:
    """A setting value as the text a field shows."""
    if value is None:
        return ""
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_text(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    if isinstance(value, float):
        return _float_text(value)
    return str(value)


#: Species-list settings that name what settles; their defaults are ASM1's.
_SOLIDS_SETTINGS = ("particulate_species", "settling_species")
#: The settings that weigh each of them as suspended solids, and whether per model unit.
_FACTORS, _FACTORS_PER_UNIT = "tss_factors", "tss_factors_per_model_unit"


def needs_python(kind: dict) -> bool:
    """Whether a kind has a required setting the form cannot edit (an SBR's
    phases and settling model)."""
    return any(s["required"] and s["type"] == "unsupported" for s in kind["settings"])


def suggest_species(setting: dict, value, species: list[dict]) -> list[str] | None:
    """The settling species to suggest for a unit on a model with ``species``
    (the model info's species records), or ``None`` to keep what it has.

    A setting naming what settles defaults to ASM1's particulates (or to none):
    on another model, or once the model changed, it gets the model's own
    particulates, the species whose ``phase`` aquakin reports as particulate.
    """
    if setting["name"] not in _SOLIDS_SETTINGS:
        return None
    names = [sp["name"] for sp in species]
    current = list(value) if value is not None else list(setting.get("default") or [])
    if current and all(c in names for c in current):
        return None
    return [sp["name"] for sp in species if sp.get("phase") == "particulate"]


def move_solids(setting: dict, value, old: list[dict], new: list[dict]) -> list[str] | None:
    """A unit's list of solids on another model, or ``None`` when it stays.

    It keeps the solids the new model has and gains the particulates the old
    model did not have; one both have that the user took out stays out.

    Parameters
    ----------
    setting : dict
        The catalogue's setting; one that does not list solids stays.
    value : list of str or None
        The unit's list on the old model (``None``: the setting's default, or
        every particulate where the default names species the old model lacks).
        An empty one stays.
    old, new : list of dict
        The two models' species records.

    Returns
    -------
    list of str or None
        In the new model's order.
    """
    if setting["name"] not in _SOLIDS_SETTINGS:
        return None
    current = list(setting.get("default") or []) if value is None else list(value)
    if value is None and not set(current) <= {sp["name"] for sp in old}:
        # The default was never a list for the old model: all the new one's settle.
        return [sp["name"] for sp in new if sp.get("phase") == "particulate"]
    had = {sp["name"] for sp in old if sp.get("phase") == "particulate"}
    moved = [
        sp["name"]
        for sp in new
        if sp["name"] in current or (sp.get("phase") == "particulate" and sp["name"] not in had)
    ]
    return moved if current and set(moved) != set(current) else None


def settler_factors(
    settings: dict, kind_settings: Iterable[dict], info: dict, old: dict | None = None
) -> dict:
    """The TSS factors of a unit's solids on the model ``info`` describes.

    A settler counts a solid with no factor as 1, so a model's own
    suspended-solids state would be added to the particulates it holds. Each
    solid gets the factor aquakin gives for the model; one the user changed from
    that of the ``old`` model is kept.

    Parameters
    ----------
    settings : dict
        The unit's settings, its list of solids already that of the model.
    kind_settings : iterable of dict
        The catalogue's settings of its kind.
    info, old : dict
        The descriptions of its model and of the one it had (``None``: it is new).

    Returns
    -------
    dict
        The settings to change; empty for a unit without TSS factors, a model
        that does not determine them, and one whose factors are the defaults.
    """
    by_name = {s["name"]: s for s in kind_settings}
    own = info["settler_tss"]
    if _FACTORS not in by_name or own is None:
        return {}

    def given(name):
        value = settings.get(name)
        return by_name[name]["default"] if value is None else value

    current = given(_FACTORS)
    before = ((old or {}).get("settler_tss") or {}).get("factors") or {}
    changed = {
        sp: f for sp, f in current.items() if sp in before and not math.isclose(f, before[sp])
    }
    [solids] = [given(name) for name in _SOLIDS_SETTINGS if name in by_name]
    factors = {sp: changed.get(sp, own["factors"].get(sp, 0.0)) for sp in solids}
    if factors == current and own["per_model_unit"] == given(_FACTORS_PER_UNIT):
        return {}
    return {_FACTORS: factors, _FACTORS_PER_UNIT: own["per_model_unit"]}


def _oxygen(species: list[str]) -> str | None:
    """The model's dissolved-oxygen species, by its usual names, or ``None``."""
    for name in ("SO", "SO2", "S_O2", "S_O", "DO", "O2"):
        if name in species:
            return name
    return next((s for s in species if s.upper().startswith(("SO", "S_O"))), None)


_UNIT_IN_HELP = re.compile(r"\(([^()]{1,40})\)|,\s*(m³/d|m³/h)\b")
_UNIT = re.compile(
    r"^(m³|m²|m|mm|K|°C|d|h|s|min|1/d|1/h|1/s|m³/d|m³/h|m/d|m/h|g/m³|kg/m³|mg/L|g/L|%"
    r"|m²/m³|mW/cm²|mJ/cm²|mJ/cm²/log|g_\w+/m³|kg_\w+/m³|mol/m³|kmol/m³)$"
)
#: Units on the plant's clock, written per day in the help; shown per the clock.
_PER_DAY = {"d": "{}", "1/d": "1/{}", "m³/d": "m³/{}", "m/d": "m/{}"}


def with_model(
    settings: dict,
    model: str,
    info: dict | None,
    kind_settings: Iterable[dict] = (),
    old: dict | None = None,
) -> dict:
    """A unit's ``settings`` moved to ``model`` (described by ``info``, or
    ``None``): an aerated species the model lacks becomes its oxygen, as the
    form suggests for the unit on show, and the lists of solids among its
    ``kind_settings``, with their TSS factors, follow from the model ``old``
    describes (:func:`move_solids`, :func:`settler_factors`). Of its conditions
    it keeps those the new model has, and gets the default of each it lacked,
    as a unit just placed does."""
    out = {**settings, "model": model}
    aeration = out.get("aeration")
    species = [sp["name"] for sp in info["species"]] if info else []
    if aeration and species and aeration.get("species") not in species:
        out["aeration"] = {**aeration, "species": _oxygen(species) or aeration.get("species")}
    if info and out.get("conditions") is not None:
        # aquakin refuses a condition the model does not declare.
        declared = {c["name"] for c in info["conditions"]}
        given = {k: v for k, v in out["conditions"].items() if k in declared}
        out["conditions"] = default_conditions(info) | given
    if info and old:
        for s in kind_settings:
            solids = move_solids(s, out.get(s["name"]), old["species"], info["species"])
            if solids is not None:
                out[s["name"]] = solids
        out |= settler_factors(out, kind_settings, info, old)
    return out


def default_conditions(info: dict) -> dict:
    """The value of each condition the model ``info`` describes has a default for."""
    return {c["name"]: c["default"] for c in info["conditions"] if c["default"] is not None}


def unit_in(help_text: str, clock: str = "d") -> str:
    """The unit a setting's help names, ``(m³)``, ``(g/m³, i.e. mg/L)`` or
    ``, m³/d``, or ``""``. aquakin runs every flow and time on the plant's clock,
    and the help writes them per day: they are shown per ``clock``."""
    for match in _UNIT_IN_HELP.finditer(help_text or ""):
        text = re.split(r"[,;:]", match.group(1) or match.group(2))[0].strip()
        text = text.replace("^3", "³").replace("^2", "²")
        if _UNIT.match(text):
            return _PER_DAY[text].format(clock) if text in _PER_DAY else text
    return ""


def _written(unit: str) -> str:
    """A declared unit as a label shows it: ``m3/h`` as ``m³/h``."""
    return re.sub(r"m\^?([23])", lambda m: "m" + "²³"[int(m.group(1)) - 2], unit)


def _clock(options: dict) -> str:
    """The plant's clock under ``options``, days when it is left out."""
    return options.get("time_unit") or "d"


def _clock_of(doc: Flowsheet, settings: dict) -> tuple[str, dict]:
    """A unit's clock and the units it declares for its values.

    A unit's times and flows are on the plant's clock, or on its own when it
    has one (an influent written per day on an hourly plant): the declared unit
    of ``t``, then its ``time_unit``, as aquakin reads them. A value whose unit
    is declared is shown in that unit.
    """
    declared = settings.get("units")
    declared = (
        {k: v for k, v in declared.items() if isinstance(v, str)}
        if isinstance(declared, dict)
        else {}
    )
    clock = declared.get("t") or settings.get("time_unit") or _clock(doc.meta.get("options") or {})
    return clock, declared


def _placeholder(s: dict) -> str:
    if s["required"]:
        return "required"
    if s.get("per_day"):  # a default stated per day, on the plant's clock when unset
        value, time_power = s["per_day"]
        return f"{_text(value)} {'per day' if time_power < 0 else 'd'} (default)"
    if s["default"] in (None, {}, []):
        return "not set"
    return f"{_text(s['default'])} (default)"


def _row(key, label, widget="text", value: object = "", **extra) -> dict:
    return {
        "key": key,
        "label": label,
        "widget": widget,
        "value": value,
        "items": [],
        "hint": "",
        "placeholder": "",
        "suffix": "",
    } | extra


def _condition_rows(setting: dict, value: dict | None, info: dict | None) -> list[dict]:
    """One text row per condition of the unit's model.

    Parameters
    ----------
    setting : dict
        The catalogue's ``conditions`` setting.
    value : dict or None
        The unit's condition values by name.
    info : dict or None
        The worker's description of the model, or ``None`` when it cannot be
        read (no rows).

    Returns
    -------
    list of dict
        A row keyed ``conditions.<name>`` for each condition, its placeholder
        the model's default or ``required``.
    """
    rows = []
    for c in info["conditions"] if info else []:
        v = (value or {}).get(c["name"])
        default = c["default"]
        rows.append(
            _row(
                f"conditions.{c['name']}",
                f"Condition {c['name']}",
                value=_text(v),
                hint=setting["help"],
                # aquakin's temperatures are in kelvin
                suffix=c.get("unit") or ("K" if c["name"] == "T" else ""),
                placeholder=f"{_text(default)} (model default)"
                if default is not None
                else "required",
            )
        )
    return rows


def rows_for(doc: Flowsheet, uid: str, model_info) -> list[dict]:
    """The form rows of one unit.

    Parameters
    ----------
    doc : Flowsheet
        The flowsheet.
    uid : str
        The unit's identifier.
    model_info : callable
        ``model_info(name)`` returns the worker's description of a model
        (species, conditions), or ``None`` when it cannot be read.

    Returns
    -------
    list of dict
        One row per field: ``key``, ``label``, ``widget`` (``text``,
        ``select``, ``multi``, ``readonly``, ``composition``, ``named``,
        ``records``, ``species_table``), ``value``, ``items``, ``hint``,
        ``placeholder``, ``suffix``; ``reshape`` marks a choice that changes
        which rows the form has. A ``composition`` row's value is a list of
        ``{species, value}`` entries, its ``items`` the species to choose from
        and its ``units`` each species' unit. A ``species_table`` row (an
        influent's composition) has an entry for every species of the model,
        with ``units`` and ``descriptions``; an empty value leaves one out. A
        ``named`` row (a ``number_map``) is a list of ``{name, value}`` entries. A
        ``records`` row's value is a list of records, one mapping of field to
        shown value each; its ``fields`` describe them, ``blank`` is a new
        record and ``item`` names one (``phase``).
    """
    u = doc.units[uid]
    model = u.settings.get("model")
    info = model_info(model) if model else None
    records = info["species"] if info else []
    species = [s["name"] for s in records]
    rows = [
        _row("id", "Identifier", "readonly", uid, hint="The unit's stable name in aquakin."),
        _row("label", "Label", value=u.label or "", hint="Free display text.", placeholder=uid),
    ]
    current = doc.catalog.defaults(u.kind) | u.settings
    kind_settings = doc.catalog.settings(u.kind)
    clock, declared = _clock_of(doc, u.settings)
    to_give = doc.catalog.spec_required(u.kind)
    for s in kind_settings:
        if not applies(s.get("when"), current):
            continue  # a setting of another mode (an SBR's holding volume)
        key, value, t = s["name"], u.settings.get(s["name"]), s["type"]
        label = s["label"] + (" *" if s["required"] else "")
        first = len(rows)
        common = {
            "hint": s["help"],
            "placeholder": _placeholder(s),
            "suffix": _written(declared[key]) if key in declared else unit_in(s["help"], clock),
        }
        if t == "model":
            rows.append(
                _row(
                    key,
                    label,
                    "select",
                    value or "",
                    items=doc.model_names(),
                    reshape=True,
                    others=doc.other_models(uid) if value else [],
                    **common,
                )
            )
        elif t == "conditions":
            rows += _condition_rows(s, value, info)
        elif t == "aeration":
            rows += _aeration_rows(s, value, info, clock)
        elif t == "species" and species:
            rows.append(_row(key, label, "select", value or "", items=species, **common))
        elif t == "species_list" and species:
            chosen = list(value or [])
            suggested = suggest_species(s, value, records)
            if suggested is not None:
                chosen = suggested
            rows.append(_row(key, label, "multi", chosen, items=species, **common))
        elif t == "boolean":
            rows.append(_boolean_row(key, label, value, **common))
        elif t == "choice":
            # A choice other settings depend on redraws the form when it changes.
            governs = any((o.get("when") or {}).get("setting") == key for o in kind_settings)
            rows.append(
                _row(key, label, "select", value or "", items=_titled(s), **common)
                | ({"reshape": True} if governs else {})
            )
        elif t == "reagent":
            rows += _reagent_rows(doc, s, value or {}, model_info)
        elif t == "records":
            rows.append(_records_row(s, value or [], clock))
        elif t == "tagged":
            rows += _tagged_rows(s, value or {}, clock)
        elif t == "scheduled_species_values" and info:
            rows.append(_species_table_row(key, label, value or {}, info, declared, common))
        elif t == "number_map":
            entries = [{"name": k, "value": _text(v)} for k, v in (value or {}).items()]
            rows.append(_row(key, label, "named", entries, **common))
        elif t == "unsupported":
            rows.append(
                _row(
                    key,
                    label,
                    "readonly",
                    "",
                    hint=s["help"],
                    placeholder=f"set from Python ({s['python_type']})",
                )
            )
        else:
            rows.append(_row(key, label, value=_text(value), **common))
        # Kept out of sight until asked for, unless the unit cannot do without it.
        for row in rows[first:]:
            row["advanced"] = s["advanced"] and not s["required"]
            if key in to_give:  # its default only draws the unit: the plant is refused without it
                row["label"] += " *"
                like = f", such as {_text(s['default'])}" if isinstance(s["default"], dict) else ""
                row["placeholder"] = f"required{like}"
    return rows + _stream_rows(doc, uid)


def _stream_rows(doc: Flowsheet, uid: str) -> list[dict]:
    """A name field for each of the unit's output streams, suggesting the
    names that give a stream its role in a plant's evaluation."""
    names = doc.stream_names(uid)
    return [
        _row(
            f"{STREAM}{port}",
            _stream_label(port),
            "combo",
            names.get(port, ""),
            items=list(doc.catalog.stream_roles),
            hint=(
                f"A name for what leaves {uid}.{port}: studies and their results "
                "show it by this name. " + ", ".join(doc.catalog.stream_roles) + " give "
                "the stream its role when the plant is evaluated."
            ),
            placeholder="no name",
            advanced=False,  # what results are called is no detail to fold away
        )
        for port in doc.ports(uid)[1]
    ]


def _stream_label(port: str) -> str:
    return f"Name of the {port} stream"


#: The key prefix of a stream-name row (``stream.<port>``).
STREAM = "stream."


def stream_names(doc: Flowsheet, uid: str, rows: list[dict]) -> dict[str, str]:
    """The names the edited ``rows`` give unit ``uid``'s output streams,
    ``{port: name}`` (an empty field is no name).

    Raises
    ------
    FieldError
        If a name already names another stream of the flowsheet, or two of the
        unit's own: a stream name means one stream.
    """
    names = {
        r["key"].removeprefix(STREAM): str(r["value"] or "").strip()
        for r in rows
        if r["key"].startswith(STREAM)
    }
    taken = {n: e for n, e in doc.meta.get("streams", {}).items() if e.split(".", 1)[0] != uid}
    seen: dict[str, str] = {}
    for port, name in names.items():
        label = _stream_label(port)
        if name in taken:
            raise FieldError(f"{STREAM}{port}", f"{label}: {name} already names {taken[name]}")
        if name in seen:
            raise FieldError(f"{STREAM}{port}", f"{label}: {name} already names {uid}.{seen[name]}")
        if name:
            seen[name] = port
    return names


def _titled(s: dict, values: list[str] | None = None) -> list[dict]:
    """The items of a setting's select, its ``choices`` or the ``values``
    given, each shown by its label from the catalogue."""
    return [{"title": s["choice_labels"][c], "value": c} for c in values or s["choices"]]


def _aeration_rows(s: dict, value, info, clock: str) -> list[dict]:
    """The rows of an aeration: its mode, then (in a mode other than none) its
    value on the plant's ``clock`` and the species it aerates."""
    species = [sp["name"] for sp in info["species"]] if info else []
    mode = next((m for m in AERATION_MODES[1:] if value and value.get(m) is not None), "none")
    rows = [
        _row(
            "aeration.mode",
            s["label"],
            "select",
            mode,
            items=[{"title": s["choice_labels"][m], "value": m} for m in AERATION_MODES],
            hint=s["help"],
            reshape=True,
        )
    ]
    if mode != "none" and value:  # a mode other than none is read from value
        oxygen = value.get("species") or _oxygen(species) or ""
        units = {sp["name"]: sp.get("unit", "") for sp in info["species"]} if info else {}
        suffix = {"kla": f"1/{clock}", "kla_signal": ""}.get(mode, units.get(oxygen, ""))
        rows.append(
            _row(
                "aeration.value",
                s["choice_labels"][mode],
                value=_text(value[mode]),
                hint=s["help"],
                suffix=suffix,
            )
        )
    if mode != "none" and species:
        aerated = (value or {}).get("species")
        if aerated not in species:  # e.g. ASM1's SO on an ASM3 plant
            aerated = _oxygen(species) or aerated
        rows.append(
            _row(
                "aeration.species",
                "Aerated species",
                "select",
                aerated or "",
                items=species,
                hint="The dissolved species the aeration transfers (oxygen).",
            )
        )
    return rows


def _species_table_row(
    key: str, label: str, value: dict, info: dict, declared: dict, common: dict
) -> dict:
    """A ``species_table`` row (an influent's composition): one entry per
    species of the unit's model, in its order, so every species that may be
    given is listed with its unit rather than left for the user to name.

    An empty entry is a species the setting leaves out. A stored species the
    model lacks keeps an entry after the model's, so Apply does not drop it
    unseen (aquakin's check reports it). Each species' unit is the one the unit
    declares for it (``units``), else the model's.
    """
    names = [sp["name"] for sp in info["species"]]
    entries = [{"species": n, "value": _text(value.get(n))} for n in names]
    entries += [{"species": n, "value": _text(v)} for n, v in value.items() if n not in names]
    units = {
        sp["name"]: _written(declared[sp["name"]]) if sp["name"] in declared else sp.get("unit", "")
        for sp in info["species"]
    }
    descriptions = {sp["name"]: sp.get("description", "") for sp in info["species"]}
    return _row(
        key,
        label,
        "species_table",
        entries,
        units=units,
        descriptions=descriptions,
        **{**common, "suffix": ""},
    )


def _reagent_rows(doc: Flowsheet, s: dict, value: dict, model_info) -> list[dict]:
    """The rows of a dosed reagent: its model, its label and its composition.

    The composition lists the species of the reagent's own model, which is
    the dosed stream's, so a dosing unit (with no model of its own) is drawn
    with them; the model is a choice that redraws the form.
    """
    key = s["name"]
    model = value.get("model") or ""
    info = model_info(model) if model else None
    species = info["species"] if info else []
    composition = value.get("composition") or {}
    return [
        _row(
            f"{key}.model",
            f"{s['label']} model" + (" *" if s["required"] else ""),
            "select",
            model,
            items=doc.model_names(),
            hint=f"{s['help']} Choose it first: the composition lists its species.",
            placeholder="required",
            reshape=True,
        ),
        _row(
            f"{key}.label",
            f"{s['label']} label",
            value=value.get("label") or "",
            hint="A name for the reagent, used in messages.",
            placeholder="reagent (default)",
        ),
        _row(
            f"{key}.composition",
            f"{s['label']} composition",
            "composition",
            [{"species": k, "value": _text(v)} for k, v in composition.items()],
            items=[sp["name"] for sp in species],
            units={sp["name"]: sp.get("unit", "") for sp in species},
            hint=(
                "The neat reagent's concentration of each species it contains; "
                "every species not listed is zero."
            ),
        ),
    ]


#: The choices of a true / false field that may also be left to its default.
_MAYBE = [
    {"title": "default", "value": ""},
    {"title": "true", "value": "true"},
    {"title": "false", "value": "false"},
]


def _checkbox(f: dict) -> bool:
    """Whether a record's field is a box to tick (true / false, never unset)."""
    return f["type"] == "boolean" and not f["optional"]


def _shown(f: dict, value):
    """A record field's value as its widget holds it: a box's true / false, else text."""
    if _checkbox(f):
        return bool(f["default"] if value is None else value)
    if f["type"] == "boolean":
        return "" if value is None else str(value).lower()
    return _text(value)


def _records_row(s: dict, value: list, clock: str) -> dict:
    """The row of a ``records`` setting: one record per entry of ``value``."""
    fields = [
        {
            **f,
            "suffix": unit_in(f["help"], clock),
            "label": f["label"] + (" *" if f["required"] else ""),
            "placeholder": _placeholder(f),
        }
        for f in s["fields"]
    ]
    return _row(
        s["name"],
        s["label"] + (" *" if s["required"] else ""),
        "records",
        [{f["name"]: _shown(f, r.get(f["name"])) for f in fields} for r in value],
        hint=s["help"],
        fields=fields,
        items=_MAYBE,
        blank={f["name"]: _shown(f, None) for f in fields},
        item=s["name"].removesuffix("s"),
    )


def _read_records(s: dict, entries: list[dict]) -> list[dict]:
    """A ``records`` setting's entries back to plain records; an entry left as
    it was added (every field at its blank) is skipped.

    Raises
    ------
    FieldError
        If a field cannot be read, or a required one is empty; the message
        names the entry and the field.
    """
    item = s["name"].removesuffix("s")
    blank = {f["name"]: _shown(f, None) for f in s["fields"]}
    out = []
    for i, entry in enumerate(entries):
        if all(entry.get(k, b) == b for k, b in blank.items()):
            continue
        own = str(entry.get("name") or "").strip()
        where = f"{item} {i + 1}" + (f" ({own})" if own else "")
        record: dict = {}
        for f in s["fields"]:
            raw = entry.get(f["name"], blank[f["name"]])
            if _checkbox(f):
                record[f["name"]] = bool(raw)
                continue
            try:
                value = _parse(f, raw)
            except ValueError as exc:
                raise FieldError(s["name"], f"{where}: {f['name']}: {exc}") from None
            if value is None and f["required"]:
                raise FieldError(s["name"], f"{where}: give {f['name']}")
            if value is not None or f["type"] == "boolean":
                record[f["name"]] = value
        out.append(record)
    return out


#: What a boolean setting's choice holds, as :func:`_boolean_row` writes it.
_BOOLEANS = ("true", "false")


def _boolean_row(key: str, label: str, value, placeholder: str, hint: str, **more) -> dict:
    """A boolean setting's row: a choice of true and false (empty for unset)."""
    text = "" if value is None else str(value).lower()
    more |= {"placeholder": placeholder, "hint": hint}
    return _row(key, label, "select", text, items=list(_BOOLEANS), **more)


def _tagged_rows(s: dict, value: dict, clock: str) -> list[dict]:
    """The rows of a ``tagged`` setting: its kind (a choice that redraws the
    form), then the arguments of that kind."""
    name, kind = s["name"], value.get("kind") or ""
    rows = [
        _row(
            f"{name}.kind",
            s["label"] + (" *" if s["required"] else ""),
            "select",
            kind,
            items=_titled(s, list(s["fields"])),
            hint=s["help"],
            placeholder="required" if s["required"] else "not set",
            reshape=True,
        )
    ]
    for f in s["fields"].get(kind, []):
        label = f"{s['label']}: {f['label']}" + (" *" if f["required"] else "")
        given = value.get(f["name"])
        if f["type"] == "boolean":
            rows.append(
                _boolean_row(f"{name}.{f['name']}", label, given, _placeholder(f), f["help"])
            )
            continue
        rows.append(
            _row(
                f"{name}.{f['name']}",
                label,
                value=_text(given),
                hint=f["help"],
                placeholder=_placeholder(f),
                suffix=unit_in(f["help"], clock),
            )
        )
    return rows


def _read_tagged(s: dict, values: dict) -> dict | None:
    """A ``tagged`` setting from its rows: its kind and every argument given
    (an empty one takes its default), or ``None`` when no kind is chosen. The
    arguments of the kind the form was drawn with that the chosen kind also
    takes are kept, so switching kind keeps what both share."""
    name = s["name"]
    kind = str(values.get(f"{name}.kind") or "").strip()
    if not kind:
        return None
    out: dict = {"kind": kind}
    for f in s["fields"].get(kind, []):
        key = f"{name}.{f['name']}"
        if key in values:
            value = _field(key, _parse, f, values[key])
            if value is not None:
                out[f["name"]] = value
    return out


def _finite(text: str) -> float:
    """A finite number from a field's text; ``nan`` and overflowing values are refused."""
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{text!r} is not a number") from None
    if not math.isfinite(value):  # "nan", "inf", "1e999"
        raise ValueError(f"{text!r} is not a finite number")
    return value


def _number(text: str):
    """A number setting's text: a finite number, or ``inf`` / ``-inf`` for no limit."""
    return text.lower() if text.lower() in ("inf", "-inf") else _finite(text)


def _scheduled(text: str):
    """A value that may be a number or an expression of time.

    A number stays a number, so a constant feed is written to the spec exactly
    as it was before expressions existed; anything else is kept as the text the
    user typed, for aquakin to read (``aquakin_ui`` cannot read it -- the
    independence rule -- so an unreadable expression is reported by the check or
    by Save, not here).
    """
    try:
        return _number(text)
    except ValueError:
        return text


def _parse(s: dict, text):
    """A field's text back to plain data, by setting type (empty means unset)."""
    t = s["type"]
    text = text.strip() if isinstance(text, str) else text
    if text in ("", None, []):
        return None
    if t == "number":
        return _number(text)
    if t == "integer":
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"{text!r} is not a whole number") from None
    if t == "boolean":
        if text not in _BOOLEANS:
            raise ValueError(f"{text!r} is neither true nor false")
        return text == "true"
    if t in ("port_names", "species_list"):
        if isinstance(text, list):
            return list(text)
        return [p.strip() for p in text.split(",") if p.strip()]
    if t == "scheduled_number":
        return _scheduled(text)
    if t == "scheduled_species_values" and isinstance(text, list):
        return _species_entries(text)
    if t in ("scheduled_species_values", "scheduled_port_map"):
        return _mapping(text, _scheduled)
    if t in ("port_map", "species_values", "number_map"):
        return _mapping(text, _number)
    if t in ("units", "port_signals"):
        return _mapping(text, str)
    return text


def _species_entries(entries: list[dict]) -> dict | None:
    """A ``species_table`` row's entries as a mapping of species to a scheduled
    value (``_scheduled``), the species left empty out; ``None`` when all are."""
    out = {name: _scheduled(text) for name, text in _pairs(entries, "species") if text}
    return out or None


def _entries(text: str) -> list[str]:
    """A mapping field's ``name: value`` entries, split at the commas between them.

    A comma inside brackets belongs to a value (an expression's
    ``clip(t, 0, 1)``), so only a comma outside every bracket ends an entry.
    This only finds where entries end; the values are read by aquakin.
    """
    entries, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        elif ch == "," and depth == 0:
            entries.append(text[start:i])
            start = i + 1
    entries.append(text[start:])
    return [e for e in entries if e.strip()]


def _mapping(text: str, read) -> dict:
    """A mapping field's text (``name: value, ...``), each value read by ``read``."""
    out = {}
    for pair in _entries(text):
        name, colon, value = pair.partition(":")
        if not colon or not name.strip():
            raise ValueError(f"write each entry as 'name: value' (not {pair.strip()!r})")
        if name.strip() in out:
            raise ValueError(f"{name.strip()} is given two values")
        out[name.strip()] = read(value.strip())
    return out


def read_rows(doc: Flowsheet, uid: str, rows: list[dict]) -> tuple[str | None, dict]:
    """The label and settings the edited ``rows`` give one unit.

    Settings shown read-only, and the aeration fields the form does not show
    (controller gains, saturation, ...), keep the values the unit had.

    Raises
    ------
    FieldError
        If a field's text cannot be read as its setting's type (a ``ValueError``
        whose ``key`` names the row); the message starts with the field's label.
    """
    labels = {r["key"]: r["label"].removesuffix(" *") for r in rows}
    try:
        return _read_rows(doc, uid, rows)
    except FieldError as exc:
        raise FieldError(exc.key, f"{labels.get(exc.key, exc.key)}: {exc}") from None


def unit_summary(doc: Flowsheet, uid: str) -> str:
    """A one-line reminder of a unit's main settings."""
    u = doc.units[uid]
    parts = []
    for s in doc.catalog.settings(u.kind):
        v = u.settings.get(s["name"])
        if v is None:
            continue
        if s["type"] in ("number", "integer") and s["required"] and isinstance(v, (int, float)):
            parts.append(f"{s['name']} {v:g}")
        elif s["type"] == "aeration" and v:
            if v.get("kla") is not None:
                parts.append(f"kLa {v['kla']:g}")
            elif v.get("do_setpoint") is not None:
                parts.append(f"DO {v['do_setpoint']:g}")
        elif s["type"] in ("port_map", "scheduled_port_map"):
            parts += [f"{p} {q:g}" for p, q in v.items() if isinstance(q, (int, float))]
        elif s["type"] == "port_signals":
            parts += [f"{p} ← {sig}" for p, sig in v.items()]
    return " · ".join(parts[:3])


def plant_rows(doc: Flowsheet) -> list[dict]:
    """The rows of the plant settings panel, one per plant-wide option.

    A choice (the clock, the temperature model) is a select; a number is a text
    field. An option the flowsheet leaves out is empty, its placeholder the
    default; an optional number set to ``None`` (``recycle_tol: null``, the
    fixed passes) shows ``none``.

    Parameters
    ----------
    doc : Flowsheet
        The flowsheet.

    Returns
    -------
    list of dict
        One row per option, keyed by its name (the rows of :func:`rows_for`).
    """
    options = doc.options
    rows = []
    for s in doc.catalog.plant_options:
        key, value = s["name"], options.get(s["name"])
        common = {"hint": s["help"], "placeholder": _placeholder(s)}
        if s["type"] == "choice":
            rows.append(_row(key, s["label"], "select", value or "", items=_titled(s), **common))
        else:
            text = "none" if key in options and value is None else _text(value)
            rows.append(_row(key, s["label"], value=text, **common))
    return rows


def read_plant_option(doc: Flowsheet, key: str, text) -> dict:
    """The flowsheet's plant-wide options with option ``key`` read from its field.

    Empty leaves the option out (its default); ``none`` sets an optional number
    to ``None``. The options keep the catalogue's order.

    Raises
    ------
    FieldError
        When the text is not a value of the option, or it changes the plant's
        clock on a flowsheet that has units: their flows, rates and times are
        read on the clock, so they would all change meaning.
    """
    s = next(o for o in doc.catalog.plant_options if o["name"] == key)
    options = doc.options
    word = text.strip().lower() if isinstance(text, str) else text
    if s["type"] != "choice" and s["optional"] and word == "none":
        options[key] = None
    else:
        value = _field(key, _parse, s, text)
        if s["type"] == "choice" and value is not None and value not in s["choices"]:
            raise FieldError(key, f"{value!r} is not one of {', '.join(s['choices'])}")
        if value is None:
            options.pop(key, None)
        else:
            options[key] = value
    if key == "time_unit" and doc.units and _clock(options) != _clock(doc.options):
        raise FieldError(
            key,
            f"the clock can be changed only on an empty flowsheet: every flow, rate and "
            f"time already set is read per {_clock(doc.options)!r}, and would be read "
            f"per {_clock(options)!r} unchanged. Start a new flowsheet on the clock you want",
        )
    order = [o["name"] for o in doc.catalog.plant_options]
    return {k: options[k] for k in order if k in options} | {
        k: v for k, v in options.items() if k not in order
    }


class FieldError(ValueError):
    """A field of the form that cannot be read; ``key`` names its row."""

    def __init__(self, key: str, message: str):
        super().__init__(message)
        self.key = key


def _field(key: str, read, *args):
    """``read(*args)``, a field's error naming the field."""
    try:
        return read(*args)
    except ValueError as exc:
        raise FieldError(key, str(exc)) from None


def _read_rows(doc: Flowsheet, uid: str, rows: list[dict]) -> tuple[str | None, dict]:
    u = doc.units[uid]
    values = {r["key"]: r["value"] for r in rows}
    items = {r["key"]: r.get("items") for r in rows}
    settings: dict = {}
    for s in doc.catalog.settings(u.kind):
        name, t = s["name"], s["type"]
        if t == "conditions":
            if not any(k.startswith("conditions.") for k in values):
                # The model could not be described, so the form had no condition
                # rows: the unit keeps the conditions it has.
                if u.settings.get(name):
                    settings[name] = u.settings[name]
                continue
            conds = {
                k.split(".", 1)[1]: _field(k, _finite, str(v).strip())
                for k, v in values.items()
                if k.startswith("conditions.") and str(v).strip()
            }
            if conds:
                settings[name] = conds
        elif t == "aeration":
            mode = values.get("aeration.mode", "none")
            old = u.settings.get(name) or {}
            if mode != "none":
                # The value field belongs to the mode the form was drawn with: after
                # a switch of mode it holds the other mode's number, so it is not read.
                shown = next((m for m in AERATION_MODES[1:] if old.get(m) is not None), "none")
                raw = str(values.get("aeration.value", "")).strip() if mode == shown else ""
                value = _aeration_value(mode, raw, old, switched=mode != shown)
                kept = {k: v for k, v in old.items() if k not in AERATION_MODES[1:]}
                if str(values.get("aeration.species") or "").strip():
                    kept["species"] = values["aeration.species"]
                settings[name] = {**kept, mode: value}
            else:
                settings[name] = None
        elif t == "reagent":
            reagent = _read_reagent(name, values, items.get(f"{name}.composition") or [])
            if reagent is not None:
                settings[name] = reagent
        elif t == "records":
            records = _read_records(s, values.get(name) or [])
            if records:
                settings[name] = records
        elif t == "tagged":
            tagged = _read_tagged(s, values)
            if tagged is not None:
                settings[name] = tagged
        elif t == "number_map":
            named = _field(name, _named_numbers, values.get(name) or [])
            if named:
                settings[name] = named
        elif t in _READ_ONLY:
            if name in u.settings:
                settings[name] = u.settings[name]
        elif name in values:
            v = _field(name, _parse, s, values[name])
            if v is not None:
                settings[name] = v
    # A setting of a mode not chosen (an SBR's holding volume, without a
    # storage feed) is left unset, so switching mode does not leave it behind.
    current = doc.catalog.defaults(u.kind) | settings
    for s in doc.catalog.settings(u.kind):
        if not applies(s.get("when"), current):
            settings.pop(s["name"], None)
    label = str(values.get("label", "")).strip() or None
    return label, settings


def _aeration_value(mode: str, raw: str, old: dict, *, switched: bool):
    """An aeration mode's value from its field: a number (empty keeps the
    unit's, or 0), or for ``kla_signal`` a signal's name, which may be empty
    only just after switching to that mode (the form then asks for it)."""
    if mode != "kla_signal":
        return _field("aeration.value", _finite, raw) if raw else (old.get(mode) or 0.0)
    if raw or switched:
        return raw or old.get(mode) or ""
    raise FieldError("aeration.value", "give the name of the signal that sets the kLa")


def _composition(entries: list[dict], species: list[str]) -> dict[str, float]:
    """A composition's entries (``{species, value}``, as the form holds them) as
    a mapping of species to a finite number; a wholly empty entry is skipped.

    ``species`` are those the reagent's model has (none when it could not be
    described: then no name is refused here, and aquakin's check reports one).
    """
    out: dict[str, float] = {}
    for name, text in _pairs(entries, "species"):
        if not name:
            raise ValueError(f"choose the species {text} is the concentration of")
        if species and name not in species:
            raise ValueError(f"{name!r} is not a species of the reagent's model")
        if name in out:
            raise ValueError(f"{name} is listed twice")
        if not text:
            raise ValueError(f"give {name} a concentration")
        out[name] = _finite(text)
    return out


def _named_numbers(entries: list[dict]) -> dict[str, float]:
    """A ``number_map``'s entries (``{name, value}``, as the form holds them) as
    a mapping of name to a finite number; a wholly empty entry is skipped."""
    out: dict[str, float] = {}
    for name, text in _pairs(entries, "name"):
        if not name:
            raise ValueError(f"give the name of the value {text}")
        if name in out:
            raise ValueError(f"{name} is listed twice")
        if not text:
            raise ValueError(f"give {name} a value")
        out[name] = _finite(text)
    return out


def _pairs(entries: list[dict], key: str) -> list[tuple[str, str]]:
    """Each entry's ``key`` and ``value`` as stripped text, wholly empty entries left out."""
    out = []
    for entry in entries:
        name = str(entry.get(key) or "").strip()
        raw = entry.get("value")
        text = "" if raw is None else str(raw).strip()
        if name or text:
            out.append((name, text))
    return out


def _read_reagent(name: str, values: dict, species: list[str]) -> dict | None:
    """A reagent setting from its rows, or ``None`` when they are all empty.

    Raises
    ------
    FieldError
        If a composition entry cannot be read, or a label or composition is
        given without the model they are written in.
    """
    key = f"{name}.composition"
    composition = _field(key, _composition, values.get(key) or [], species)
    model = str(values.get(f"{name}.model") or "").strip()
    label = str(values.get(f"{name}.label") or "").strip()
    if not model:
        if composition or label:
            raise FieldError(f"{name}.model", "choose the model the reagent is written in")
        return None
    return {"model": model, **({"label": label} if label else {}), "composition": composition}
