"""The study dialog's draft: a study's settings in the shape the page edits.

**Pure** (no aquakin, no trame). The worker describes every study setting
(``study_form``: its type, label, help and default, and which kinds use it);
:func:`draft_for` turns a study's settings into editable values (numbers as
text, an even time grid as start / stop / count), and :func:`study_from` turns
the edited values back into settings, leaving out what was left empty. aquakin
checks the result when the study is written.
"""

from __future__ import annotations

import math
import re

__all__ = ["ADDED_TRANSFORM", "draft_for", "fields_for", "missing", "study_from"]


def fields_for(form: dict, kind: str) -> list[dict]:
    """The fields the dialog shows for ``kind``, in order, each with its name."""
    entry = next(k for k in form["kinds"] if k["kind"] == kind)
    required = set(entry["required"])
    return [
        {"name": name, "required": name in required, **form["fields"][name]}
        for name in entry["fields"]
    ]


# -- settings -> draft --------------------------------------------------------


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return repr(value)
    return str(value)


def _observables(value) -> list[dict]:
    out = []
    for entry in value or []:
        measures = {c["measure"]: c for c in entry.get("channels") or [] if isinstance(c, dict)}
        channels = [c["measure"] if isinstance(c, dict) else c for c in entry.get("channels") or []]
        out.append({"stream": entry["stream"], "channels": channels, "measures": measures})
    return out


#: The settings of a sensor set the dialog edits; any other (its noise model,
#: ``relative_sigma`` and ``sigma_floor``) is carried through the draft unchanged.
_CANDIDATE_EDITED = ("name", "sigma", "observables")


def _candidate(value) -> dict:
    value = value or {}
    sigma = value.get("sigma")
    return {
        "name": value.get("name", ""),
        "sigma": ", ".join(_text(s) for s in sigma) if isinstance(sigma, list) else _text(sigma),
        "observables": _observables(value.get("observables")),
        "kept": {k: v for k, v in value.items() if k not in _CANDIDATE_EDITED},
    }


def _times(value) -> dict:
    if isinstance(value, dict):
        return {
            "mode": "grid",
            "start": _text(value["start"]),
            "stop": _text(value["stop"]),
            "num": _text(value["num"]),
            "list": "",
        }
    if value:
        return {"mode": "list", "start": "", "stop": "", "num": "", "list": _list(value)}
    return {"mode": "grid", "start": "", "stop": "", "num": "", "list": ""}


def _list(values) -> str:
    return ", ".join(_text(v) for v in values)


#: A limit's settings beside its stream and channel, all optional.
_LIMIT_NUMBERS = ("period", "q", "allowed")


def _limit(value: dict) -> dict:
    """A limit as the dialog edits it: every number as text, its basis a choice."""
    return {
        "stream": value.get("stream", ""),
        "channel": value.get("channel", ""),
        "max": _text(value.get("max")),
        "basis": value.get("basis", "mean"),
        **{k: _text(value.get(k)) for k in _LIMIT_NUMBERS},
    }


def _draft_value(field: dict, value):
    t = field["type"]
    if t in ("text", "file", "parameter"):
        return value or ""
    if t in ("number", "integer"):
        return _text(value)
    if t == "boolean":
        return bool(value)
    if t == "choice":
        return value
    if t == "numbers":
        return _list(value) if isinstance(value, list) else _text(value)
    if t == "span":
        start, stop = value if value else ("", "")
        return {"start": _text(start), "stop": _text(stop)}
    if t == "times":
        return _times(value)
    if t == "run_time":
        value = value or {}
        span = value.get("t_span") or ("", "")
        grid = _times(value.get("t_eval"))
        return {
            "dynamic": bool(value),
            "start": _text(span[0]),
            "stop": _text(span[1]),
            "every": grid,
            "unit": value.get("time_unit") or "",
        }
    if t == "initial_state":
        mode = value if value in ("default", "steady") else "file"
        return {"mode": mode, "file": "" if mode != "file" else value}
    if t == "unit_set":
        if value in ("all", "none"):
            return {"mode": value, "units": []}
        return {"mode": "chosen", "units": list(value or [])}
    if t in ("streams", "parameters", "channels"):
        return list(value or [])
    if t in ("parameter_values", "prices"):
        return [{"name": k, "value": _text(v)} for k, v in (value or {}).items()]
    if t == "named_values":
        # A true / false word is shown as the dialog's choice writes it.
        return [
            {"name": k, "value": str(v).lower() if isinstance(v, bool) else _text(v)}
            for k, v in (value or {}).items()
        ]
    if t == "scenarios":
        return [
            {
                "name": n,
                "values": [
                    {"name": k, "value": _text(v)} for k, v in o.items() if k != "influents"
                ],
                "influents": [
                    {"name": k, "file": v} for k, v in (o.get("influents") or {}).items()
                ],
            }
            for n, o in (value or {}).items()
        ]
    if t == "sweep":
        return [{"name": k, **_times(v)} for k, v in (value or {}).items()]
    if t == "limits":
        return [_limit(v) for v in value or []]
    if t == "transforms":
        return [{"name": k, "transform": v} for k, v in (value or {}).items()]
    if t == "influents":
        return [{"name": k, "file": v} for k, v in (value or {}).items()]
    if t == "observables":
        return _observables(value)
    if t == "candidates":
        return [_candidate(c) for c in value or []]
    if t == "candidate":
        return {"enabled": value is not None, **_candidate(value)}
    raise ValueError(f"unknown field type {t!r}")


def draft_for(form: dict, kind: str, study: dict | None = None) -> dict:
    """Editable values for every field of ``kind``.

    Parameters
    ----------
    form : dict
        The worker's ``study_form`` reply.
    kind : str
        The study kind.
    study : dict, optional
        Settings to start from (a study being edited, or the draft's earlier
        settings when the kind changes); the fields' defaults otherwise.

    Returns
    -------
    dict
        ``{field name: editable value}``.
    """
    study = study or {}
    return {
        f["name"]: _draft_value(f, study.get(f["name"], f["default"]))
        for f in fields_for(form, kind)
    }


# -- draft -> settings --------------------------------------------------------


def _number(label: str, text, *, integer: bool = False):
    text = str(text).strip()
    try:
        value = int(text) if integer else float(text)
    except ValueError:
        kind = "a whole number" if integer else "a number"
        raise ValueError(f"{label}: {text!r} is not {kind}") from None
    if not math.isfinite(value):
        raise ValueError(f"{label}: {text!r} is not a finite number")
    return value


#: One comma between digits, as in ``1,5``: a decimal comma, or two numbers.
_DECIMAL_COMMA = re.compile(r"[+-]?\d+,\d+([eE][+-]?\d+)?")

#: Groups of three digits, as in ``1,234.5`` or ``1,000,000``: thousands, or
#: several numbers. ``100,200,300`` is a list: no group starts with a zero, and
#: there is no decimal point.
_THOUSANDS = re.compile(r"(?=.*(?:\.|,0))[+-]?\d{1,3}(,\d{3})+(\.\d+)?")

#: A comma that can only be between two numbers: one with a space beside it.
_BETWEEN_NUMBERS = re.compile(r"\s+,\s*|,\s+")


def _numbers(label: str, text) -> list[float]:
    """The numbers of a list separated by commas or semicolons. An entry
    ``1,5`` (one comma between digits, no space) is refused, alone or in a list
    whose other commas have a space (``2,5, 3,8``): it could be one number
    written with a decimal comma or two numbers. So is ``1,234.5``, which could
    have a comma between its thousands."""
    parts = []
    for chunk in str(text).split(";"):
        for given in _BETWEEN_NUMBERS.split(chunk.strip(" \t\n,")):
            apart = given.replace(",", ", ")
            if _DECIMAL_COMMA.fullmatch(given):
                raise ValueError(
                    f"{label}: {given!r} could be one number with a decimal comma or two "
                    f"numbers; write {given.replace(',', '.')!r} for one, or {apart!r} for two"
                )
            if _THOUSANDS.fullmatch(given):
                raise ValueError(
                    f"{label}: {given!r} could be one number with commas between its thousands "
                    f"or several numbers; write {given.replace(',', '')!r} for one, or "
                    f"{apart!r} for several"
                )
        parts += chunk.split(",")
    return [_number(label, p) for p in parts if p.strip()]


def _read_times(label: str, value: dict):
    if value["mode"] == "list":
        values = _numbers(label, value["list"])
        return values or None
    given = [str(value[k]).strip() for k in ("start", "stop", "num")]
    if not any(given):
        return None
    if not all(given):
        raise ValueError(f"{label}: give the start, the end and the number of times")
    return {
        "start": _number(label, value["start"]),
        "stop": _number(label, value["stop"]),
        "num": _number(label, value["num"], integer=True),
    }


def _once(label: str, name: str, given, what: str) -> None:
    """Refuse ``name`` when an earlier row already gave it: the settings are kept
    by name, so one of the two rows would be lost."""
    if name in given:
        raise ValueError(f"{label}: {name} is given {what}")


def _read_observables(label: str, rows) -> list[dict]:
    """The streams and channels of the dialog's rows; an empty row is left out."""
    out = []
    for row in rows:
        stream = (row.get("stream") or "").strip()
        measures = row.get("measures") or {}
        channels = [measures.get(c, c) for c in row.get("channels") or []]
        if not stream:
            if channels:
                raise ValueError(f"{label}: choose the stream of each row of channels")
            continue
        out.append({"stream": stream, **({"channels": channels} if channels else {})})
    return out


#: The transform a row holds when the dialog adds it (``study_page``).
ADDED_TRANSFORM = "positive_log"

#: The words a named setting may hold in place of a number (an integrator's
#: ``colored_jacobian`` or ``reuse_jacobian``, chosen in the dialog).
_WORDS = {"auto": "auto", "true": True, "false": False}


def _read_values(label: str, rows: list, *, words: bool = False) -> dict[str, float]:
    """Rows of a name and its number, an empty row left out. With ``words``, a
    value may also be ``auto``, ``true`` or ``false``."""
    out = {}
    for name, text in _named_rows(label, rows):
        if words and text.lower() in _WORDS:
            out[name] = _WORDS[text.lower()]
        else:
            out[name] = _number(f"{label} {name}", text)
    return out


def _named_rows(label: str, rows: list) -> list[tuple[str, str]]:
    """Each row's name and its value's text, an empty row left out; a row with
    only one of the two, or a name given twice, is refused."""
    out: dict[str, str] = {}
    for row in rows:
        name, text = (str(row.get(k) or "").strip() for k in ("name", "value"))
        if not name and not text:
            continue
        if not name:
            raise ValueError(f"{label}: choose what the value {text} is for")
        if not text:
            raise ValueError(f"{label} {name}: give its value")
        _once(label, name, out, "two values")
        out[name] = text
    return list(out.items())


def _read_transforms(label: str, rows: list) -> dict[str, str]:
    """Each parameter's transform; an added row left as it was is left out."""
    out: dict[str, str] = {}
    for row in rows:
        name = (row.get("name") or "").strip()
        if not name and row["transform"] == ADDED_TRANSFORM:
            continue
        if not name:
            raise ValueError(f"{label}: choose the parameter of the {row['transform']} transform")
        _once(label, name, out, "two transforms")
        out[name] = row["transform"]
    return out


def _read_scenarios(label: str, rows: list) -> dict[str, dict]:
    """Scenarios, each a name, its parameters' values and its own influent
    tables; a scenario with neither is the study's own, an empty row is left out."""
    out = {}
    for row in rows:
        name = (row.get("name") or "").strip()
        own = f"{label} {name or '(unnamed)'}"
        values: dict = _read_values(own, row.get("values") or [])
        tables = _read_influents(f"{own} influents", row.get("influents") or [])
        if not name and not values and not tables:
            continue
        if not name:
            raise ValueError(f"{label}: give each scenario a name")
        _once(label, name, out, "to two scenarios")
        out[name] = {**values, **({"influents": tables} if tables else {})}
    return out


def _read_sweep(label: str, rows: list) -> dict:
    """Swept parameters, each its values as a list or an even grid; an empty row
    is left out."""
    out = {}
    for row in rows:
        name = (row.get("name") or "").strip()
        values = _read_times(f"{label} {name or '(unnamed)'}", row)
        if not name and values is None:
            continue
        if not name:
            raise ValueError(f"{label}: give each swept parameter's name")
        if values is None:
            raise ValueError(f"{label} {name}: give its values")
        _once(label, name, out, "two sets of values")
        out[name] = values
    return out


def _read_candidate(label: str, value: dict) -> dict | None:
    name = (value.get("name") or "").strip()
    observables = _read_observables(label, value.get("observables") or [])
    if not name and not observables and not str(value.get("sigma") or "").strip():
        return None
    if not name:
        raise ValueError(f"{label}: give each sensor set a name")
    sigma = _numbers(f"{label} {name}", value.get("sigma", ""))
    if not sigma:
        raise ValueError(f"{label} {name}: give its measurement error")
    return {
        "name": name,
        "observables": observables,
        "sigma": sigma[0] if len(sigma) == 1 else sigma,
        **(value.get("kept") or {}),
    }


def _read_limits(label: str, rows) -> list[dict]:
    """The limits of the dialog's rows; a row with neither stream nor channel is skipped."""
    out = []
    for row in rows:
        stream, channel = (str(row.get(k) or "").strip() for k in ("stream", "channel"))
        if not stream and not channel:
            continue
        if not stream or not channel or not str(row.get("max") or "").strip():
            raise ValueError(f"{label}: give each limit its stream, channel and limit")
        where = f"{label} {stream} {channel}"
        limit = {"stream": stream, "channel": channel, "max": _number(where, row["max"])}
        if row.get("basis") and row["basis"] != "mean":
            limit["basis"] = row["basis"]
        for key in _LIMIT_NUMBERS:
            if str(row.get(key) or "").strip():
                limit[key] = _number(f"{where} {key}", row[key])
        out.append(limit)
    return out


def _price(text: str):
    """A price's value: a number, or text where it is not one (the currency)."""
    try:
        return _number("", text)
    except ValueError:
        return text


def _read_influents(label: str, rows: list) -> dict:
    """Each influent's table, from rows of ``{name, file}``; a blank row is left out."""
    out = {}
    for row in rows:
        name, path = (str(row.get(k) or "").strip() for k in ("name", "file"))
        if not name and not path:
            continue
        if not name:
            raise ValueError(f"{label}: choose the influent that {path} feeds")
        if not path:
            raise ValueError(f"{label}: give the table that feeds {name}")
        _once(label, name, out, "two tables")
        out[name] = path
    return out


def _read(field: dict, value):
    """A field's settings value from its draft, or ``None`` when left empty."""
    t, label = field["type"], field["label"]
    if t in ("text", "file", "parameter", "choice"):
        value = (value or "").strip() if isinstance(value, str) else value
        return value or None
    if t in ("number", "integer"):
        if not str(value).strip():
            return None
        return _number(label, value, integer=t == "integer")
    if t == "boolean":
        return bool(value)
    if t == "numbers":
        values = _numbers(label, value)
        if not values:
            return None
        return values[0] if len(values) == 1 else values
    if t == "span":
        if not str(value["start"]).strip() and not str(value["stop"]).strip():
            return None
        return [_number(label, value["start"]), _number(label, value["stop"])]
    if t == "times":
        return _read_times(label, value)
    if t == "run_time":
        if not value["dynamic"]:
            return None
        # t_eval, when given, is a list of times or an even grid (start / stop / num).
        run: dict[str, object] = {
            "t_span": [_number(label, value["start"]), _number(label, value["stop"])]
        }
        every = _read_times(label, value["every"])
        if every is not None:
            run["t_eval"] = every
        if str(value.get("unit") or "").strip():
            run["time_unit"] = value["unit"].strip()
        return run
    if t == "initial_state":
        if value["mode"] != "file":
            return value["mode"]
        path = (value.get("file") or "").strip()
        if not path:
            raise ValueError(f"{label}: give the file of the state to start from")
        return path
    if t == "unit_set":
        if value["mode"] != "chosen":
            return value["mode"]
        units = [v for v in value.get("units") or [] if str(v).strip()]
        if not units:
            raise ValueError(f"{label}: choose the units, or save all of them or none")
        return units
    if t in ("streams", "parameters", "channels"):
        return [v for v in value if str(v).strip()] or None
    if t == "limits":
        return _read_limits(label, value) or None
    if t == "prices":
        return {name: _price(text) for name, text in _named_rows(label, value)} or None
    if t in ("parameter_values", "named_values"):
        return _read_values(label, value, words=t == "named_values") or None
    if t == "scenarios":
        return _read_scenarios(label, value) or None
    if t == "sweep":
        return _read_sweep(label, value) or None
    if t == "transforms":
        return _read_transforms(label, value) or None
    if t == "influents":
        return _read_influents(label, value) or None
    if t == "observables":
        return _read_observables(label, value) or None
    if t == "candidates":
        sets: dict[str, dict] = {}
        for candidate in (_read_candidate(label, v) for v in value):
            if candidate is not None:
                _once(label, candidate["name"], sets, "to two sensor sets")
                sets[candidate["name"]] = candidate
        return list(sets.values()) or None
    if t == "candidate":
        return _read_candidate(label, value) if value.get("enabled") else None
    raise ValueError(f"unknown field type {t!r}")


def study_from(form: dict, kind: str, draft: dict) -> dict:
    """The study settings an edited draft gives (empty fields and defaults left out).

    Raises
    ------
    ValueError
        Naming the field whose text is not a number where one belongs.
    """
    study: dict = {"kind": kind}
    for field in fields_for(form, kind):
        name = field["name"]
        value = _read(
            field, draft[name] if name in draft else _draft_value(field, field["default"])
        )
        if value is None or value == field["default"]:
            continue
        study[field["name"]] = value
    return study


def missing(form: dict, kind: str, study: dict) -> str | None:
    """What a study of ``kind`` still needs, by the fields' labels, or ``None``.

    aquakin refuses such a study too, but by its setting names; the dialog asks
    first so the message names what the page shows.
    """
    labels = [
        f["label"] for f in fields_for(form, kind) if f["required"] and f["name"] not in study
    ]
    if not labels:
        return None
    return f"Still needed: {', '.join(labels)}."
