"""A data description of the plant unit types, for front ends.

A flowsheet editor needs to know, for every kind of unit it can place, what the
unit is called, which settings it takes (with their types, defaults and help),
and which ports it has. This module answers that from the unit classes
themselves: each unit's settings are read from its constructor signature and
its docstring's ``Parameters`` section, so a new constructor argument appears in
the catalogue without editing it. What the signature cannot say is declared
here, per kind:

- a label and a category,
- how the unit's ports follow from its settings (a :class:`PortRule` per side),
- which settings are mutually exclusive (``exactly_one_of``),
- which settings and ports apply only while another setting holds one of some
  values (``when``: an SBR's holding-volume settings and overflow port exist
  only with ``feed: storage``), and which a class defaults but must be given
  (``required``: an SBR's ``feed`` mode).

The port rules let a front end show a unit's ports while its settings are being
edited, without building it. :func:`check_unit` is the authority: it builds the
real unit from the same settings and reports either the error the constructor
raised or the ports the built unit has.

Everything returned by :func:`catalog` is plain JSON-compatible data (no JAX
arrays, no classes), so it can be sent to a front end in another process.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aquakin.core.time_expr import TimeExpressionError, is_time_expression, time_expression_reads
from aquakin.plant.activated_sludge import ActivatedSludgeTank, TankZone
from aquakin.plant.characterize import LAB_MEASUREMENTS, InfluentFractions
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.clock_defaults import PER_DAY, fill_mapping, with_clock_defaults
from aquakin.plant.control import ExpressionController, PIController
from aquakin.plant.cstr import AERATION_MODES, Aeration, CSTRUnit
from aquakin.plant.delay import HydraulicDelayUnit
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.disinfection import ChlorineContactUnit, UVUnit
from aquakin.plant.dosing import DosingUnit
from aquakin.plant.errors import error_reply
from aquakin.plant.headspace import HeadspaceDigesterUnit
from aquakin.plant.ifas import IFASUnit
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.mixer import MixerUnit, RatioSplitter, SetpointSplitter, ThresholdSplitter
from aquakin.plant.noise import read_noise_record
from aquakin.plant.performance import ROLES
from aquakin.plant.primary_clarifier import PrimaryClarifier
from aquakin.plant.recorded_signal import RecordedSignal, read_signal_record
from aquakin.plant.sbr import SBRAeration, SBRPhase, SBRUnit
from aquakin.plant.sensor import Sensor
from aquakin.plant.separators import IdealThickener
from aquakin.plant.settling import InterfaceSettling, LayeredSettling
from aquakin.plant.storage import StorageTank
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.time_record import record_bytes
from aquakin.plant.units import Unit, UnitGroup
from aquakin.schema.loader import shipped_model_names, shipped_model_text
from aquakin.utils.quantity import InUnit, NoUnit, OwnUnit, Temperature, declared
from aquakin.utils.yaml_text import load_yaml

__all__ = [
    "CATEGORIES",
    "SETTING_TYPES",
    "PortRule",
    "Setting",
    "UnitKind",
    "build_unit",
    "catalog",
    "check_unit",
    "model_info",
    "plant_options",
    "shipped_models",
    "unit_kind",
    "unit_kinds",
    "unit_settings",
    "validate_settings",
]

#: The categories a unit kind belongs to, in palette order.
CATEGORIES = ("boundary", "reactor", "separator", "flow", "treatment", "control")

#: The setting types a front end must be able to edit, and what each holds.
SETTING_TYPES = {
    "number": "a real number (``inf`` is written as the string ``'inf'``)",
    "integer": "an integer",
    "boolean": "true or false",
    "string": "free text",
    "choice": "one of the setting's ``choices`` (text)",
    "model": "the name of a shipped kinetic model",
    "species": "one species name of the unit's model",
    "species_list": "a list of species names of the unit's model",
    "species_values": "a mapping of species name to a number (a composition)",
    "scheduled_number": (
        "a real number, or an expression of time as a string "
        "(``'18446 + 4000*sin(2*pi*t)'``; see :mod:`aquakin.core.time_expr`)"
    ),
    "scheduled_species_values": (
        "a mapping of species name to a number or an expression of time (a composition "
        "that may follow a schedule)"
    ),
    "scheduled_port_map": (
        "a mapping of port name to a number or an expression of time (one port per "
        "key; pump flows that may follow a schedule)"
    ),
    "port_signals": (
        "a mapping of port name to the name of a control signal (one port per key; "
        "pumps a controller drives)"
    ),
    "conditions": "a mapping of condition name to a number (e.g. temperature)",
    "units": (
        "a mapping of ``t``, ``Q``, ``T`` or a species name to the unit its values are "
        "written in (``{Q: m3/h, T: degC}``)"
    ),
    "aeration": "``None`` or a mapping of :class:`Aeration` arguments",
    "port_name": "the name of one port",
    "port_names": "a list of port names",
    "port_map": "a mapping of port name to a number (one port per key)",
    "number_map": "a mapping of name to a number (e.g. settling parameters)",
    "reagent": "a dosed reagent: ``{model, label, composition}``",
    "records": (
        "a list of mappings, each the arguments of one record (an SBR's phases: "
        "``{name, duration, feed, ...}``); its ``fields`` describe them"
    ),
    "tagged": (
        "a mapping naming a ``kind`` and its arguments (an SBR's settling model: "
        "``{kind: interface, v_settle, area}``); its ``fields`` describe each kind's"
    ),
    "table": (
        "the path of a table file, relative to the spec (a sensor's noise record, a "
        "recorded signal: columns ``t`` and ``value``); saving copies it into ``data/`` "
        "beside the spec"
    ),
    "unsupported": "a value that can only be given from Python for now",
}


@dataclass(frozen=True)
class PortRule:
    """How some of a unit's ports follow from its settings.

    Parameters
    ----------
    side : {"input", "output"}
        Which side of the unit the ports are on.
    form : {"name", "names", "keys", "fixed"}
        ``"name"``: the setting ``field`` holds one port name. ``"names"``: it
        holds a list of port names. ``"keys"``: it holds a mapping whose keys
        are the port names. ``"fixed"``: the ports are always ``names``.
    field : str, optional
        The setting the ports come from (not used by ``"fixed"``).
    names : tuple of str, optional
        The port names of a ``"fixed"`` rule.
    when : dict, optional
        ``{"setting": name, "values": [...]}``: the rule gives ports only while
        that setting holds one of those values; without ``values``, while the
        setting is set (see :func:`applies`).
    """

    side: str
    form: str
    field: str | None = None
    names: tuple[str, ...] = ()
    when: dict | None = None

    def ports(self, settings: dict) -> list[str]:
        """The port names this rule gives for ``settings``."""
        if not applies(self.when, settings):
            return []
        if self.form == "fixed":
            return list(self.names)
        value = settings.get(self.field)
        if value is None:
            return []
        if self.form == "name":
            return [str(value)]
        if self.form == "names":
            return [str(v) for v in value]
        return [str(k) for k in value]

    def to_json(self) -> dict:
        """The rule as plain data."""
        return {
            "side": self.side,
            "form": self.form,
            "field": self.field,
            "names": list(self.names),
            "when": self.when,
        }


def applies(when: dict | None, settings: dict) -> bool:
    """Whether a setting or port rule with condition ``when`` applies to a unit
    with ``settings``: always without a condition, else while the named setting
    holds one of the listed ``values``, or, when the condition lists none, while
    the setting is set (an expression controller's ``measured`` port, with a
    ``model``)."""
    if when is None:
        return True
    value = settings.get(when["setting"])
    return value is not None if "values" not in when else value in when["values"]


@dataclass(frozen=True)
class Setting:
    """One setting of a unit kind, as a front end edits it.

    Parameters
    ----------
    name : str
        The constructor argument it is passed as.
    type : str
        One of :data:`SETTING_TYPES`.
    required : bool
        Whether the unit cannot be built without it.
    default : object
        The default when not required (plain data; ``None`` when unset).
    optional : bool
        Whether ``None`` is an accepted value.
    help : str
        The argument's description from the unit's docstring.
    python_type : str
        The constructor's annotation, as written.
    fields : list or dict, optional
        What a ``records`` setting's records hold (a list of settings, as plain
        data), or for a ``tagged`` setting, that list for each kind.
    choices : list of str, optional
        The values a ``choice`` setting can take.
    when : dict, optional
        ``{"setting": name, "values": [...]}``: the setting applies only while
        that setting holds one of those values; a front end hides it otherwise
        and leaves it unset.
    written_when_set : bool
        A setting added after plants were first saved (its field's
        ``metadata={"written_when_set": True}``): left out of a saved spec and
        its fingerprint while at its default, so such a plant saves and
        fingerprints as it did before the setting existed.
    advanced : bool
        Whether a front end may keep it out of sight until asked: a port name,
        or an argument the unit's docstring lists under ``Other Parameters``.
    choice_text : dict, optional
        The label of each choice, where :func:`label_of` cannot read one from
        the value (a time unit's ``min`` is minutes, not "Minimum").
    per_day : tuple, optional
        ``(value, power of time)`` for a setting whose default is stated per
        day and given on the plant's clock (``clock_defaults.day_default``):
        unset, it is that value on the plant's clock.
    unit : dict, optional
        What the setting's numbers are in, as its annotation declares it
        (:mod:`aquakin.utils.quantity`), as plain data: ``{"unit": "m3/{clock}"}``,
        ``{"none": "fraction"}``, ``{"by": "detachment_law", "units": {...}}``,
        ``{"keys": {name: ...}}`` or ``{"own": "the signal it gives"}``. ``None`` for
        a setting that holds no number, or numbers whose units its model declares
        (conditions, a composition).
    """

    name: str
    type: str
    required: bool
    default: Any = None
    optional: bool = False
    help: str = ""
    python_type: str = ""
    fields: Any = None
    choices: list[str] | None = None
    when: dict | None = None
    written_when_set: bool = False
    advanced: bool = False
    choice_text: dict[str, str] | None = None
    per_day: tuple[float, int] | None = None
    unit: dict | None = None

    def to_json(self) -> dict:
        """The setting as plain data, with its ``label`` (:func:`label_of` its
        name) and, for a setting with choices, the ``choice_labels`` to show
        for them: an aeration's modes (``none`` first), a tagged setting's
        kinds or a choice's values."""
        if self.type == "aeration":
            choices = ["none", *AERATION_MODES]
        elif self.type == "tagged" and self.fields:
            choices = list(self.fields)
        else:
            choices = self.choices
        text = self.choice_text or {}
        out = dataclasses.asdict(self)
        del out["choice_text"]
        return out | {
            "label": label_of(self.name),
            "choice_labels": {c: text.get(c) or label_of(c) for c in choices} if choices else None,
        }


#: How a word of an identifier is written in a label: an abbreviation or a
#: symbol keeps its case, and a few prefixes are spelled out.
_LABEL_WORDS = {
    "kla": "kLa",
    "do": "DO",
    "tss": "TSS",
    "cod": "COD",
    "ph": "pH",
    "uv": "UV",
    "uvt": "UVT",
    "tmp": "TMP",
    "ct": "CT",
    "srt": "SRT",
    "hrt": "HRT",
    "pi": "PI",
    "id": "ID",
    "init": "initial",
    "n": "number of",
    "max": "maximum",
    "tol": "tolerance",
    "min": "minimum",
}


def label_of(name: str) -> str:
    """A label for a setting or a choice, read from its identifier.

    The words are joined with spaces in sentence case. A word written with a
    capital (``Q``, ``Kp``) is a symbol and keeps its case, as do the
    abbreviations in ``_LABEL_WORDS`` (``kla`` is ``kLa``). A name that starts
    with a one-letter word (``k_p``, ``f_X``) is a symbol with a subscript and
    is kept as it is.

    Parameters
    ----------
    name : str
        The identifier, such as ``"input_port_names"`` or ``"do_setpoint"``.

    Returns
    -------
    str
        The label, such as ``"Input port names"`` or ``"DO setpoint"``.

    Examples
    --------
    >>> label_of("init_feed_tss"), label_of("underflow_Q"), label_of("n_layers")
    ('Initial feed TSS', 'Underflow Q', 'Number of layers')
    >>> label_of("do_setpoint"), label_of("f_X")
    ('DO setpoint', 'f_X')
    """
    words = [w for w in name.split("_") if w]
    if len(words) > 1 and len(words[0]) == 1 and words[0] not in _LABEL_WORDS:
        return name  # a symbol with a subscript (k_p, f_X, t_m), as its help writes it
    words = [w if w != w.lower() else _LABEL_WORDS.get(w, w) for w in words]
    if words and words[0] == words[0].lower():
        words[0] = words[0][:1].upper() + words[0][1:]
    return " ".join(words)


@dataclass(frozen=True)
class UnitKind:
    """One kind of unit a flowsheet can hold.

    Parameters
    ----------
    kind : str
        The identifier a flowsheet file uses (e.g. ``"cstr"``).
    label : str
        A short human name.
    category : str
        One of :data:`CATEGORIES`.
    summary : str
        The first paragraph of the unit's docstring.
    python_class : str
        The importable class (or, for an influent, the builder) it maps to.
    settings : tuple of Setting
        Every setting, in constructor order.
    ports : tuple of PortRule
        How the input and output ports follow from the settings.
    exactly_one_of : tuple of tuple of str
        Groups of settings of which exactly one must be given.
    spec_required : tuple of tuple of str
        Groups of settings of which a spec file must give at least one (not
        unset): a setting the unit's constructor requires that the catalogue
        gives a placement default for a newly placed unit (an activated sludge
        tank's ``zones``, a splitter's ratios). Reading a spec refuses one left
        out rather than building the unit from the placement default
        (:func:`unset_spec_required`). A port name is not one: a default port
        name changes no number, and a connection naming another port is refused.
    """

    kind: str
    label: str
    category: str
    summary: str
    python_class: str
    settings: tuple[Setting, ...]
    ports: tuple[PortRule, ...]
    exactly_one_of: tuple[tuple[str, ...], ...] = ()
    spec_required: tuple[tuple[str, ...], ...] = ()

    def defaults(self) -> dict:
        """The settings a newly placed unit starts with (required ones blank).

        A setting that can only be given from Python (type ``unsupported``) is
        unset here whatever its constructor default: no plain settings may hold
        it, and the unit is built with that default when it is unset.
        """
        return {s.name: None if s.type == "unsupported" else s.default for s in self.settings}

    def ports_for(self, settings: dict) -> tuple[list[str], list[str]]:
        """The ``(inputs, outputs)`` port names for ``settings``.

        Settings missing from ``settings`` take their defaults.
        """
        full = {**self.defaults(), **settings}
        inputs = [p for r in self.ports if r.side == "input" for p in r.ports(full)]
        outputs = [p for r in self.ports if r.side == "output" for p in r.ports(full)]
        return inputs, outputs

    def to_json(self) -> dict:
        """The kind as plain data."""
        return {
            "kind": self.kind,
            "label": self.label,
            "category": self.category,
            "summary": self.summary,
            "python_class": self.python_class,
            "settings": [s.to_json() for s in self.settings],
            "ports": [r.to_json() for r in self.ports],
            "exactly_one_of": [list(g) for g in self.exactly_one_of],
        }


# ---------------------------------------------------------------------------
# Reading a unit class
# ---------------------------------------------------------------------------

_SECTION_END = re.compile(r"^(Returns|Raises|Notes|Examples|Attributes|See Also|References)\s*$")


def _docstring_parts(cls) -> tuple[str, dict[str, str]]:
    """The summary paragraph and the per-parameter help of a NumPy docstring
    (its ``Parameters`` and ``Other Parameters`` sections)."""
    summary, params, _ = _docstring_sections(cls)
    return summary, params


def _docstring_sections(cls) -> tuple[str, dict[str, str], set[str]]:
    """:func:`_docstring_parts`, and the names its ``Other Parameters`` lists."""
    doc = inspect.getdoc(cls) or ""
    summary = doc.split("\n\n", 1)[0].replace("\n", " ").strip()
    params: dict[str, str] = {}
    other: set[str] = set()
    lines = doc.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == "Parameters") + 2
    except StopIteration:
        return summary, params, other
    current = None
    in_other = False
    for ln in lines[start:]:
        if _SECTION_END.match(ln):
            break
        if ln.strip() == "Other Parameters":
            in_other, current = True, None
            continue
        if set(ln.strip()) == {"-"}:
            continue  # a section's underline
        if ln and not ln.startswith(" "):
            current = ln.split(":", 1)[0].strip()
            current = [n.strip() for n in current.split(",")]
            for name in current:
                params.setdefault(name, "")
            if in_other:
                other.update(current)
        elif current and ln.strip():
            for name in current:
                params[name] = (params[name] + " " + ln.strip()).strip()
    return summary, params, other


def _plain(value) -> Any:
    """``value`` as JSON-compatible data, or ``None`` if it has no plain form."""
    if getattr(value, "shape", None) == () and hasattr(value, "dtype"):
        value = value.item()  # a NumPy / JAX scalar
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            # Not a value a spec can hold: NaN is no setting (and reading it back
            # as "unset" would silently swap in a default).
            raise ValueError("a setting holds NaN")
        # float(): a default the plant filled in is a marked float, no plain data.
        return float(value) if math.isfinite(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, (list, tuple)) and all(isinstance(v, (str, int, float)) for v in value):
        return [_plain(v) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        if all(isinstance(v, (int, float, str)) for v in value.values()):
            return {k: _plain(v) for k, v in value.items()}
    return None


def _plain_records(value) -> Any:
    """:func:`_plain`, also taking a list of records (an aeration's stripped
    ``(species, ratio, sat)`` triples, its air ``(gas, fraction)`` pairs)."""
    if (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(v, (list, tuple)) for v in value)
    ):
        rows = [_plain(list(v)) for v in value]
        return None if any(r is None for r in rows) else rows
    return _plain(value)


#: Settings that hold a list of records: the annotation, the class of a record.
_RECORDS = {"Sequence[SBRPhase]": SBRPhase, "Sequence[TankZone]": TankZone}
#: Settings that pick a class by ``kind``: the annotation, the classes by kind.
#: An SBR's aeration corrections have one kind, ``phases`` (the kLa follows the phases).
_TAGGED = {
    "SettlingModel": {"interface": InterfaceSettling, "layered": LayeredSettling},
    "SBRAeration": {"phases": SBRAeration},
}


@dataclass(frozen=True)
class _TableFormat:
    """How a setting held as a table file is read, and written as bytes."""

    read: Callable[[Path], Any]
    content: Callable[[Any], bytes]


#: Settings that hold the content of a table file: the annotation, its format.
_TABLES = {
    "NoiseRecord": _TableFormat(read_noise_record, record_bytes),
    "SignalRecord": _TableFormat(read_signal_record, record_bytes),
}


def read_table(s: Setting, path, base_dir=None):
    """The value of a ``table`` setting, read from the file at ``path``.

    Parameters
    ----------
    s : Setting
        A setting of type ``table``.
    path : str or pathlib.Path
        The table file, relative to ``base_dir`` unless absolute.
    base_dir : str or pathlib.Path, optional
        Where a relative ``path`` points from (the working folder when unset).

    Returns
    -------
    object
        What the setting's reader returns (a :class:`NoiseRecord`), recording
        the file it was read from.
    """
    p = Path(path)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return _TABLES[_base(s.python_type)].read(p)


def table_bytes(s: Setting, value) -> bytes:
    """The table file a ``table`` setting's value is written as.

    Parameters
    ----------
    s : Setting
        A setting of type ``table``.
    value : object
        Its value (a :class:`NoiseRecord`).

    Returns
    -------
    bytes
        The file's content, which :func:`read_table` reads back exactly.
    """
    return _TABLES[_base(s.python_type)].content(value)


def table_file(unit: str, name: str, value) -> str:
    """The file a ``table`` setting's value was read from (``unit_settings``' default).

    Parameters
    ----------
    unit : str
        The unit's name, for the error.
    name : str
        The setting's name.
    value : object
        Its value, which records the file it was read from, if any.

    Returns
    -------
    str
        The file's absolute path.

    Raises
    ------
    ValueError
        If the value was read from no file.
    """
    source = value._aquakin_source
    if source is None or source.kind != "file":
        raise ValueError(
            f"'{name}' was read from no file; write the spec to a file "
            f"(Plant.to_spec(path)) so its table can be written beside it"
        )
    return source.location


def _base(annotation: str) -> str:
    """An annotation without its ``None`` alternative."""
    return annotation.replace("| None", "").replace("None |", "").strip()


def _setting_type(name: str, annotation: str) -> tuple[str, bool]:
    """The front-end type of a constructor argument, and whether ``None`` is accepted."""
    optional = "None" in annotation
    base = _base(annotation)
    if _choices(base) is not None:
        return "choice", optional
    if base in _RECORDS:
        return "records", optional
    if base in _TAGGED:
        return "tagged", optional
    if base in _TABLES:
        return "table", optional
    if base == "CompiledModel":
        return "model", optional
    if name == "conditions":
        return "conditions", optional
    if base == "Aeration":
        return "aeration", True
    if name == "input_port_names":
        return "port_names", optional
    if name.endswith("_port") and base == "str":
        return "port_name", optional
    if name == "output_port_flows":
        return "scheduled_port_map", optional
    if name == "output_port_ratios":
        return "port_map", optional
    if name == "flow_signals":
        return "port_signals", optional
    if base == "Reagent":
        return "reagent", optional
    if re.fullmatch(r"dict\[str, float\]", base):
        return "number_map", optional
    if "species" in name and base == "str":
        return "species", optional
    if "species" in name and re.fullmatch(r"(Sequence|list|tuple)\[str(, \.\.\.)?\]", base):
        return "species_list", optional
    simple = {
        "float": "number",
        # A number in a spec; an array (a per-species value) only from Python,
        # refused when written (_setting_value).
        "ArrayLike": "number",
        "float | str": "scheduled_number",
        "int": "integer",
        "bool": "boolean",
        "str": "string",
    }
    if base in simple:
        return simple[base], optional
    return "unsupported", optional


def _choices(base: str) -> list[str] | None:
    """The values of a ``Literal[...]`` annotation, as text, else ``None``."""
    match = re.fullmatch(r"Literal\[(.*)\]", base)
    if match is None:
        return None
    return [str(v) for v in ast.literal_eval(f"({match.group(1)},)")]


def _generic_help(name: str, kind: str) -> str:
    """Help for the settings every unit shares, when its docstring omits them."""
    if kind == "model":
        return "Kinetic model the unit's streams are written in."
    if kind == "port_name":
        return f"Name of the {name[: -len('_port')].replace('_', ' ')} port."
    return ""


def declared_types(cls: type) -> dict[str, tuple[str, dict | None]]:
    """Each constructor argument's annotation without its unit, and the unit it
    declares as plain data (``None`` for none)."""
    namespace = vars(inspect.getmodule(cls))
    out = {}
    for p in inspect.signature(cls).parameters.values():
        text = p.annotation if isinstance(p.annotation, str) else p.annotation.__name__
        base, unit = declared(text, namespace)
        out[p.name] = (base, None if unit is None else unit.plain())
    return out


def _settings_of(cls: type, skip: tuple[str, ...] = ("name",)) -> tuple[Setting, ...]:
    """The settings of a unit class, read from its signature and docstring;
    the arguments its ``Other Parameters`` lists, and its port names, are
    ``advanced``."""
    _, helps, other = _docstring_sections(cls)
    factories = {}
    when_set: set[str] = set()
    per_day: dict[str, tuple[float, int]] = {}
    if dataclasses.is_dataclass(cls):
        factories = {
            f.name: f.default_factory
            for f in dataclasses.fields(cls)
            if f.default_factory is not dataclasses.MISSING
        }
        when_set = {f.name for f in dataclasses.fields(cls) if f.metadata.get("written_when_set")}
        per_day = {
            f.name: f.metadata[PER_DAY] for f in dataclasses.fields(cls) if PER_DAY in f.metadata
        }
    types = declared_types(cls)
    out = []
    for p in inspect.signature(cls).parameters.values():
        if p.name in skip:
            continue
        annotation, unit = types[p.name]
        kind, optional = _setting_type(p.name, annotation)
        help_text = helps.get(p.name, "") or _generic_help(p.name, kind)
        required = p.default is inspect.Parameter.empty
        default = None
        if not required:
            raw = factories[p.name]() if p.name in factories else p.default
            default = _plain(raw)
        out.append(
            Setting(
                name=p.name,
                type=kind,
                required=required,
                default=default,
                optional=optional,
                help=help_text,
                python_type=annotation,
                fields=_fields(kind, annotation),
                choices=_choices(_base(annotation)),
                written_when_set=p.name in when_set,
                advanced=p.name in other or kind in ("port_name", "port_names"),
                per_day=per_day.get(p.name),
                unit=_keyed_units(Aeration) if kind == "aeration" else unit,
            )
        )
    return tuple(out)


def _keyed_units(cls: type) -> dict:
    """The unit of each number a mapping of the arguments of ``cls`` holds."""
    units = {name: unit for name, (_, unit) in declared_types(cls).items()}
    return {"keys": {name: unit for name, unit in units.items() if unit is not None}}


def _private(cls) -> tuple[str, ...]:
    """The constructor arguments of ``cls`` that are not settings (``_``-named)."""
    return tuple(n for n in inspect.signature(cls).parameters if n.startswith("_"))


def _record_fields(cls) -> list[dict]:
    return [f.to_json() for f in _settings_of(cls, skip=_private(cls))]


def _fields(kind: str, annotation: str):
    """The ``fields`` of a ``records`` or ``tagged`` setting, else ``None``."""
    if kind == "records":
        return _record_fields(_RECORDS[_base(annotation)])
    if kind == "tagged":
        return {k: _record_fields(c) for k, c in _TAGGED[_base(annotation)].items()}
    return None


# ---------------------------------------------------------------------------
# Settings that are the constructor arguments of a class, picked by kind
# ---------------------------------------------------------------------------


def same_kind(default, value) -> bool:
    """Whether ``value`` has the type of a setting whose default is ``default``:
    true/false, a whole number, a finite number, or text."""
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        )
    if isinstance(default, str):
        return isinstance(value, str)
    return isinstance(value, (bool, int, float, str))


def record_settings(value: dict, cls: type, what: str, owner: str, skip=()) -> dict:
    """``value``, a mapping of ``cls``'s constructor arguments, with every one
    filled in from its default and checked by type.

    Parameters
    ----------
    value : dict
        Argument name to plain value.
    cls : type
        The class whose constructor the arguments are for.
    what : str
        The setting, as messages name it (``"translator"``).
    owner : str
        What holds the arguments, as messages name it (``"translator asm1_to_adm1"``).
    skip : tuple of str, optional
        Constructor arguments that are not settings (given by the caller).

    Returns
    -------
    dict
        Every argument but those skipped, a float argument as a float.

    Raises
    ------
    ValueError
        If ``value`` names an argument ``cls`` does not take, holds a value of
        the wrong type, or leaves out an argument that has no default.
    """
    from aquakin.core.hints import did_you_mean

    params = {k: p for k, p in inspect.signature(cls).parameters.items() if k not in skip}
    types = declared_types(cls)
    full = {key: p.default for key, p in params.items()}
    for key, v in value.items():
        if key not in params:
            hint = did_you_mean(str(key), list(params))
            raise ValueError(f"'{key}' is not a setting of {owner}.{hint}")
        example = _example(params[key], types[key][0])
        if v is None and (params[key].default is None or "None" in types[key][0]):
            full[key] = None
            continue
        if not same_kind(example, v):
            raise ValueError(f"{what} setting '{key}' has the wrong type ({v!r})")
        if isinstance(example, float):
            assert v is not None, "same_kind accepts only a finite number here"
            v = float(v)
        full[key] = v
    for key, v in full.items():
        if v is inspect.Parameter.empty:
            raise ValueError(f"{what} setting '{key}' is required")
    return full


#: A value of each plain annotation, to check a setting with no default against.
_EXAMPLES = {"bool": False, "int": 0, "float": 0.0, "str": ""}


def _example(p: inspect.Parameter, annotation: str):
    """A value of the type argument ``p`` takes: its default, or else one of
    its ``annotation`` (``None`` when that is not a plain type: any plain value)."""
    if p.default is not inspect.Parameter.empty and p.default is not None:
        return p.default
    return _EXAMPLES.get(_base(annotation))


def kind_settings(value: dict, classes: dict, what: str, skip=()) -> tuple[type, dict]:
    """The class ``value``'s ``kind`` names among ``classes``, and ``value`` with
    every argument of that class filled in and checked (:func:`record_settings`).

    Raises
    ------
    ValueError
        If the kind is not one of ``classes``, or an argument is unknown or of
        the wrong type.
    """
    value = dict(value)
    kind = value.pop("kind", None)
    if kind not in classes:
        raise ValueError(f"{what} kind {kind!r} is not one of {sorted(classes)}")
    full = record_settings(value, classes[kind], what, f"{what} {kind}", skip)
    return classes[kind], {"kind": kind, **full}


def record_plain(obj, what: str, skip=()) -> dict:
    """The constructor arguments of ``obj`` (but ``skip``) as plain data.

    Raises
    ------
    ValueError
        If an argument has no plain form.
    """
    out: dict[str, Any] = {}
    for name in inspect.signature(type(obj)).parameters:
        if name in skip:
            continue
        raw = getattr(obj, name)
        value = _plain(raw)
        if value is None and raw is not None:
            raise ValueError(f"{what} setting '{name}' has no plain form")
        out[name] = value
    return out


def _entry(name: str, i: int, item) -> str:
    """Entry ``i`` of records setting ``name`` as messages name it, with its own
    name when it has one: ``'phases' entry 2 (react)``."""
    own = item.get("name") if isinstance(item, dict) else None
    return f"'{name}' entry {i + 1}" + (f" ({own})" if isinstance(own, str) else "")


def filled_value(s: Setting, value):
    """The value of a ``records`` or ``tagged`` setting with every argument of
    each record filled in from its default and checked by name and type.

    Parameters
    ----------
    s : Setting
        A setting of type ``records`` or ``tagged``.
    value : list or dict
        Its plain value: a list of mappings, or a mapping with a ``kind``.

    Returns
    -------
    list of dict or dict
        The records, or ``{kind, ...arguments}``.

    Raises
    ------
    ValueError
        If the value has the wrong shape, names an unknown kind or argument
        (with the entry it is in), or holds a value of the wrong type.
    """
    if s.type == "records":
        cls = _RECORDS[_base(s.python_type)]
        if not isinstance(value, list):
            raise ValueError(f"'{s.name}' must be a list, got {type(value).__name__}")
        out = []
        for i, item in enumerate(value):
            entry = _entry(s.name, i, item)
            if not isinstance(item, dict):
                raise ValueError(f"{entry} must be a mapping, got {type(item).__name__}")
            out.append(record_settings(item, cls, entry, entry, _private(cls)))
        return out
    classes = _TAGGED[_base(s.python_type)]
    if not isinstance(value, dict):
        raise ValueError(f"'{s.name}' must be a mapping, got {type(value).__name__}")
    skip = tuple(n for c in classes.values() for n in _private(c))
    return kind_settings(value, classes, f"'{s.name}'", skip)[1]


def filled_on_clock(s: Setting, value, time_unit: str | None):
    """:func:`filled_value` with each per-day default left unset given on ``time_unit``.

    The canonical form a spec writes and fingerprints: a record's or a tagged
    setting's argument declared with ``clock_defaults.day_default`` (a
    settling model's ``remix_rate``) is the number the plant runs with.

    Parameters
    ----------
    s : Setting
        A setting of type ``records`` or ``tagged``.
    value : list or dict
        Its plain value.
    time_unit : str or None
        The plant's clock.

    Returns
    -------
    list of dict or dict
        As :func:`filled_value` returns, those arguments set.
    """
    filled = filled_value(s, value)
    if s.type == "records":
        cls = _RECORDS[_base(s.python_type)]
        return [fill_mapping(cls, record, time_unit) for record in filled]
    assert isinstance(filled, dict), "a tagged setting's filled value is a mapping"
    cls = _TAGGED[_base(s.python_type)][filled["kind"]]
    return fill_mapping(cls, filled, time_unit)


def kind_plain(obj, classes: dict, what: str, skip=()) -> dict:
    """``obj`` as ``{kind, ...arguments}``, its kind found in ``classes``.

    Raises
    ------
    ValueError
        If ``obj``'s class is none of ``classes``, or an argument has no plain form.
    """
    for kind, cls in classes.items():
        if type(obj) is cls:
            return {"kind": kind, **record_plain(obj, what, skip)}
    raise ValueError(f"{what} {type(obj).__name__} cannot be written in a spec")


def _port_rules(settings: tuple[Setting, ...], fixed: tuple[PortRule, ...]) -> tuple[PortRule, ...]:
    """Port rules read from the port settings, after any fixed rules.

    By the units' naming convention ``input_port`` / ``input_port_names`` name
    inputs and every other ``*_port`` (and the port-keyed mappings) names an
    output; the constructor order of those settings is the port order.
    """
    rules = [r for r in fixed if r.side == "input"]
    for s in settings:
        if s.type == "port_names":
            rules.append(PortRule("input", "names", s.name, when=s.when))
        elif s.type == "port_name" and s.name == "input_port":
            rules.append(PortRule("input", "name", s.name, when=s.when))
    for s in settings:
        if s.type in ("port_map", "scheduled_port_map", "port_signals"):
            rules.append(PortRule("output", "keys", s.name, when=s.when))
        elif s.type == "port_name" and s.name != "input_port":
            rules.append(PortRule("output", "name", s.name, when=s.when))
    rules += [r for r in fixed if r.side == "output"]
    return tuple(rules)


def _kind(
    kind,
    label,
    category,
    cls,
    *,
    fixed=(),
    exactly_one_of=(),
    defaults=None,
    overrides=None,
) -> UnitKind:
    """A kind read from ``cls``, with what its signature cannot say.

    ``defaults`` gives a required setting a GUI-friendly default. ``overrides``
    maps a setting to :class:`Setting` fields to replace: ``required`` (and
    ``optional``) for one the class defaults to ``None`` only to refuse it unset
    with its own message (an SBR's ``feed`` mode), ``when`` for one that applies
    in one mode only (see :func:`applies`).
    """
    summary, _ = _docstring_parts(cls)
    defaults = defaults or {}
    overrides = overrides or {}
    settings = tuple(
        dataclasses.replace(
            s,
            **{
                "default": defaults.get(s.name, s.default),
                "required": s.required and s.name not in defaults,
                **overrides.get(s.name, {}),
            },
        )
        for s in _settings_of(cls)
    )
    return UnitKind(
        kind=kind,
        label=label,
        category=category,
        summary=summary,
        python_class=f"{cls.__module__}.{cls.__qualname__}",
        settings=settings,
        ports=_port_rules(settings, tuple(fixed)),
        exactly_one_of=tuple(tuple(g) for g in exactly_one_of),
        spec_required=tuple(
            (s.name,)
            for s in _settings_of(cls)
            if s.required
            and defaults.get(s.name, None) is not None
            and s.type not in ("port_name", "port_names")
        ),
    )


def _lab_settings() -> tuple[Setting, Setting]:
    """An influent's laboratory measurements and the fractions that split them
    (``catalog._influent``, :mod:`aquakin.plant.characterize`)."""
    return (
        Setting(
            "lab",
            "number_map",
            False,
            None,
            optional=True,
            unit={"keys": {name: {"unit": unit} for name, unit in LAB_MEASUREMENTS.items()}},
            written_when_set=True,
            help=(
                "The feed's laboratory measurements, characterized into the model's "
                "states when the plant is built (ASM1 models): total_cod and tkn "
                "(g/m³), and any of ammonia and nox (g N/m³), alkalinity (mg CaCO3/L), "
                "filtered_cod, flocculated_filtered_cod and soluble_inert_cod (g "
                "COD/m³). Given instead of composition and series."
            ),
        ),
        Setting(
            "fractions",
            "number_map",
            False,
            None,
            optional=True,
            unit=_keyed_units(InfluentFractions),
            advanced=True,
            written_when_set=True,
            help=(
                "The characterization's fractions that differ from the municipal "
                "defaults, by name (InfluentFractions): {f_xu: 0.13, f_snh: 0.75}. "
                "Only with lab."
            ),
        ),
    )


def _influent_pattern_settings() -> tuple[Setting, ...]:
    """The influent's values: its flow, temperature and composition, each a
    number or an expression of time, and the constants the expressions read."""
    return (
        Setting(
            "Q",
            "scheduled_number",
            False,
            None,
            optional=True,
            unit=InUnit("m3/{clock}").plain(),
            help=(
                "Volumetric flow rate of the feed (m³/d), per the plant's clock like t: "
                "m³/h on a plant running on hours, unless time_unit gives the feed a "
                "clock of its own. A number, or an expression of time for a feed that "
                "follows a pattern: '18446 + 4000*sin(2*pi*t)'."
            ),
        ),
        Setting(
            "T",
            "scheduled_number",
            False,
            None,
            optional=True,
            unit=Temperature("K").plain(),
            help=(
                "Influent temperature (K), a number or an expression of time; unset "
                "leaves the feed temperature-agnostic."
            ),
        ),
        Setting(
            "composition",
            "scheduled_species_values",
            False,
            {},
            help=(
                "Feed concentration of each species, in that species' unit (g/m³ for "
                "most); species not listed are absent. Each may be a number or an "
                "expression of time, so part of a feed can follow a pattern."
            ),
        ),
        Setting(
            "constants",
            "number_map",
            False,
            {},
            written_when_set=True,
            unit=OwnUnit("the expression that reads it").plain(),
            help=(
                "Named numbers the feed's expressions read beside t: Q '"
                "Q0*(1 + A*sin(2*pi*t))' with constants {Q0: 18446, A: 0.3}. Each is "
                "the plant parameter '<influent>.<name>', so a sensitivity analysis or "
                "a calibration can move the pattern. Every one must be read."
            ),
        ),
    )


def _influent_kind() -> UnitKind:
    """The influent: a constant feed, or a time series read from a table file."""
    return UnitKind(
        kind="influent",
        label="Influent",
        category="boundary",
        summary=(
            "A plant inflow into one unit input: constant (Q, T, composition), a "
            "pattern written as expressions of time, or a time series read from a "
            "table file (series)."
        ),
        python_class="aquakin.plant.influent.InfluentSeries.constant",
        settings=(
            Setting(
                "model", "model", True, help="Kinetic model whose species the feed is written in."
            ),
            *_influent_pattern_settings(),
            *_lab_settings(),
            Setting(
                "series",
                "string",
                False,
                None,
                optional=True,
                help=(
                    "A time-varying feed: the path of an influent table (columns t, Q, "
                    "optionally T, and species; see read_influent_table), relative to the "
                    "spec file. Given instead of Q, T and composition. Its t and Q are on "
                    "the plant's clock, or on time_unit when that is set."
                ),
            ),
            Setting(
                "time_unit",
                "string",
                False,
                None,
                optional=True,
                advanced=True,
                help=(
                    "The clock the feed's t and Q are written on when it is not the "
                    "plant's: 'd' for a feed written per day on a plant running on hours. "
                    "Unset, they are on the plant's clock; a unit given for t in units "
                    "sets it too, and wins."
                ),
            ),
            Setting(
                "units",
                "units",
                False,
                None,
                optional=True,
                advanced=True,
                help=(
                    "The units Q, T and the composition are written in when they are not "
                    "the model's, by name: {Q: m3/h, T: degC, SNH: mg/L}. Not for a "
                    "series table, whose columns are in the model's units."
                ),
            ),
        ),
        ports=(PortRule("output", "fixed", names=("out",)),),
        exactly_one_of=(("Q", "series"),),
    )


_SPLITTER_IN = (PortRule("input", "fixed", names=("in",)),)


#: The dosing unit's settings of its auto-wired PI controller, which only a
#: feedback dose (``setpoint``) reads.
_DOSING_FEEDBACK = (
    "measured_species",
    "sensor",
    "controller",
    "Kp",
    "Ti",
    "Tt",
    "flow_offset",
    "flow_min",
    "flow_max",
)


def _sbr_kind() -> UnitKind:
    """The SBR: its ``feed`` mode is required (the class refuses it unset, listing
    the modes), the fill pump's flow applies with a storage or batch feed, and
    the holding volume's settings and overflow port with a storage feed, and the
    waste port with a ``waste_flow``."""
    pumped = {"when": {"setting": "feed", "values": ["storage", "batch"]}}
    storage = {"when": {"setting": "feed", "values": ["storage"]}}
    return _kind(
        "sbr",
        "Sequencing batch reactor",
        "reactor",
        SBRUnit,
        defaults={"feed_flow": None},
        overrides={
            "feed": {"required": True, "optional": False},
            "feed_flow": pumped,
            "storage_volume": storage,
            "storage_initial_fraction": storage,
            "storage_initial_concentrations": storage,
            "overflow_port": storage,
            # The unit requires waste_flow exactly when a phase wastes.
            "waste_port": {"when": {"setting": "waste_flow"}},
        },
    )


def _tank_kind() -> UnitKind:
    """The activated-sludge tank, placed with an anoxic and an aerated zone."""
    return _kind(
        "activated_sludge_tank",
        "Activated sludge tank",
        "reactor",
        ActivatedSludgeTank,
        defaults={
            "zones": [
                {"name": "anox", "volume": 1000.0},
                {"name": "aer", "volume": 2000.0, "aerated": True, "kla": 240.0},
            ]
        },
    )


def _control_kinds() -> list[UnitKind]:
    """The controllers and the sensor: the units of the signal bus."""
    return [
        _kind(
            "pi_controller",
            "PI controller",
            "control",
            PIController,
            exactly_one_of=[("measured_species", "measured_signal")],
            defaults={"model": None, "measured_species": None},
            overrides={"input_port": {"when": {"setting": "measured_species"}}},
        ),
        _kind(
            "sensor",
            "Sensor",
            "control",
            Sensor,
            exactly_one_of=[("measured", "measured_signal")],
            fixed=(PortRule("input", "fixed", names=("measured",), when={"setting": "measured"}),),
        ),
        _kind("recorded_signal", "Recorded signal", "control", RecordedSignal),
        _kind(
            "expression_controller",
            "Expression controller",
            "control",
            ExpressionController,
            fixed=(PortRule("input", "fixed", names=("measured",), when={"setting": "model"}),),
        ),
    ]


def _build_kinds() -> dict[str, UnitKind]:
    kinds = [
        _influent_kind(),
        _kind("cstr", "CSTR", "reactor", CSTRUnit, defaults={"input_port_names": ["in"]}),
        _tank_kind(),
        _kind("mbr", "Membrane bioreactor", "reactor", MBRUnit),
        _kind(
            "ifas",
            "IFAS / MBBR reactor",
            "reactor",
            IFASUnit,
            defaults={"input_port_names": ["in"]},
        ),
        _sbr_kind(),
        _kind("digester", "Anaerobic digester", "reactor", ADM1DigesterUnit),
        _kind(
            "headspace_digester",
            "Digester with unit headspace",
            "reactor",
            HeadspaceDigesterUnit,
        ),
        _kind(
            "clarifier",
            "Secondary clarifier",
            "separator",
            TakacsClarifier,
            exactly_one_of=[("overflow_Q", "underflow_Q")],
        ),
        _kind("primary_clarifier", "Primary clarifier", "separator", PrimaryClarifier),
        _kind(
            "ideal_clarifier",
            "Ideal clarifier",
            "separator",
            IdealClarifier,
            exactly_one_of=[("overflow_Q", "underflow_Q")],
        ),
        _kind("thickener", "Thickener", "separator", IdealThickener),
        _kind(
            "mixer",
            "Mixer",
            "flow",
            MixerUnit,
            fixed=(PortRule("output", "fixed", names=("out",)),),
            defaults={"input_port_names": ["in1", "in2"]},
        ),
        _kind(
            "splitter",
            "Ratio splitter",
            "flow",
            RatioSplitter,
            fixed=_SPLITTER_IN,
            defaults={"output_port_ratios": {"out1": 0.5, "out2": 0.5}},
        ),
        _kind(
            "setpoint_splitter",
            "Setpoint splitter",
            "flow",
            SetpointSplitter,
            fixed=_SPLITTER_IN,
            defaults={"output_port_flows": {"set": 0.0}, "remainder_port": "rest"},
        ),
        _kind(
            "threshold_splitter",
            "Threshold splitter",
            "flow",
            ThresholdSplitter,
            fixed=_SPLITTER_IN,
            defaults={"threshold_port": "bypass", "remainder_port": "rest"},
        ),
        _kind("delay", "Hydraulic delay", "flow", HydraulicDelayUnit),
        _kind(
            "storage",
            "Storage tank",
            "flow",
            StorageTank,
            fixed=(PortRule("output", "fixed", names=("out", "bypass")),),
        ),
        _kind(
            "dosing",
            "Chemical dosing",
            "treatment",
            DosingUnit,
            exactly_one_of=[("flow", "setpoint", "flow_signal")],
            # The PI controller's settings are read only under feedback; gain
            # also scales a flow_signal, so it applies in two modes and stays.
            overrides={name: {"when": {"setting": "setpoint"}} for name in _DOSING_FEEDBACK},
        ),
        _kind("uv", "UV disinfection", "treatment", UVUnit),
        _kind("chlorine_contact", "Chlorine contact tank", "treatment", ChlorineContactUnit),
        *_control_kinds(),
    ]
    return {k.kind: k for k in kinds}


_KINDS: dict[str, UnitKind] | None = None


def unit_kinds() -> dict[str, UnitKind]:
    """Every unit kind, keyed by its identifier, in palette order."""
    global _KINDS
    if _KINDS is None:
        _KINDS = _build_kinds()
    return _KINDS


def unit_kind(kind: str) -> UnitKind:
    """The unit kind named ``kind``.

    Raises
    ------
    KeyError
        If no kind has that name.
    """
    kinds = unit_kinds()
    if kind not in kinds:
        raise KeyError(f"unknown unit kind {kind!r}; known kinds: {sorted(kinds)}")
    return kinds[kind]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def shipped_models() -> list[dict]:
    """The shipped kinetic models: name and description, read without compiling.

    Returns
    -------
    list of dict
        One ``{"name", "description"}`` per shipped model YAML, sorted by name.
    """
    out = []
    for name in shipped_model_names():
        doc = load_yaml(shipped_model_text(name)) or {}
        meta = doc.get("model", {}) if isinstance(doc, dict) else {}
        out.append(
            {"name": name, "description": " ".join(str(meta.get("description", "")).split())}
        )
    return out


_FILE_MODELS: dict = {}


def load_model_file(path) -> Any:
    """A model read from a YAML file, cached until it or a file it extends changes.

    Parameters
    ----------
    path : str or pathlib.Path
        The model file.

    Returns
    -------
    CompiledModel
    """
    from pathlib import Path

    from aquakin.schema.loader import load_model_from_file, model_fingerprint

    p = Path(path).resolve()
    # Keyed by the content with the extends chain resolved, so an edit to a base
    # file is seen too.
    key = (str(p), model_fingerprint(p.read_text(encoding="utf-8"), str(p), p.parent))
    if key not in _FILE_MODELS:
        _FILE_MODELS[key] = load_model_from_file(p)
    return _FILE_MODELS[key]


def model_info(name: str, path=None) -> dict:
    """What a front end needs about one model: its species and conditions.

    Parameters
    ----------
    name : str
        A shipped model's name.
    path : str or pathlib.Path, optional
        Read the model from this YAML file instead (a project model).

    Returns
    -------
    dict
        ``species`` (name, description, unit and phase per species), ``conditions``
        (name, default, unit per condition) and the model's ``time_unit``.
    """
    from aquakin.schema.loader import load_model

    m = load_model_file(path) if path is not None else load_model(name)
    defaults = m.condition_defaults()
    conditions = []
    for c in m.conditions_required:
        conditions.append(
            {
                "name": c,
                "default": _plain(defaults.get(c)),
                "unit": m.condition_units.get(c, ""),
            }
        )
    return {
        "name": m.name,
        "time_unit": m.time_unit,
        "species": [
            {
                "name": s,
                "description": m.species_descriptions.get(s, ""),
                "unit": m.species_units.get(s, ""),
                "phase": m.species_phases[s],
            }
            for s in m.species
        ],
        "conditions": conditions,
    }


# ---------------------------------------------------------------------------
# Building a unit from front-end settings
# ---------------------------------------------------------------------------


def _number(value):
    if isinstance(value, str) and value.strip().lower() in ("inf", "+inf", "-inf"):
        return float(value.strip().lower().replace("+", ""))
    return value


def _is_number(v) -> bool:
    """A number a setting may hold: finite, or infinite (``"inf"``) for "no limit"; never NaN."""
    if isinstance(v, str):
        return v.strip().lower() in ("inf", "+inf", "-inf")
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v)


def _check_map(name, value, check, what, expected="a number"):
    if not isinstance(value, dict):
        raise ValueError(f"'{name}' must be a mapping, got {type(value).__name__}")
    for k, v in value.items():
        if not isinstance(k, str):
            raise ValueError(f"'{name}' key {k!r} must be a string ({what})")
        if not check(v):
            raise ValueError(f"'{name}.{k}' must be {expected}, got {v!r}")


def validate_settings(kind: UnitKind, settings: dict) -> None:
    """Check plain settings strictly against ``kind`` before anything is built.

    Every key must be one of the kind's settings (a misspelling would otherwise
    be ignored and its unit built without it), and every value must have its
    setting's type exactly: a boolean is ``true``/``false`` (not the string
    ``"false"``), an integer is not ``10.7``, map keys are strings.

    Raises
    ------
    ValueError
        Naming the first offending setting.
    """
    from aquakin.core.hints import did_you_mean

    if not isinstance(settings, dict):
        raise ValueError(f"settings must be a mapping, got {type(settings).__name__}")
    known = {s.name: s for s in kind.settings}
    # The names an expression of the unit may read beside 't' (its constants).
    named = settings.get("constants") if "constants" in known else None
    names = tuple(named) if isinstance(named, dict) else ()
    for name, value in settings.items():
        if name not in known:
            hint = did_you_mean(str(name), list(known))
            raise ValueError(f"'{name}' is not a setting of {kind.kind}.{hint}")
        s = known[name]
        if value is None:
            if s.required:
                raise ValueError(_required(s))
            continue
        t = s.type
        if t == "number":
            ok = _is_number(value)
        elif t == "scheduled_number":
            ok = _is_scheduled(name, value, names)
        elif t == "scheduled_species_values":
            ok = _check_scheduled_map(name, value, "a species", names)
        elif t == "scheduled_port_map":
            ok = _check_scheduled_map(name, value, "a port name", names)
        elif t == "integer":
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif t == "boolean":
            ok = isinstance(value, bool)
        elif t in ("string", "model", "species", "port_name", "table"):
            ok = isinstance(value, str)
        elif t == "choice":
            if value not in (s.choices or []):
                raise ValueError(f"'{name}' must be one of {_one_of(s)}, got {value!r}")
            ok = True
        elif t in ("port_names", "species_list"):
            ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        elif t == "units":
            _check_map(name, value, lambda v: isinstance(v, str), "a name", "a unit (text)")
            ok = True
        elif t in ("port_map", "number_map", "conditions", "species_values"):
            _check_map(name, value, _is_number, "a name")
            ok = True
        elif t == "port_signals":
            _check_map(
                name, value, lambda v: isinstance(v, str), "a port name", "a signal name (text)"
            )
            ok = True
        elif t == "aeration":
            ok = isinstance(value, dict)
            if ok:
                _check_aeration(name, value)
        elif t in ("records", "tagged"):
            filled_value(s, value)
            ok = True
        elif t == "reagent":
            ok = (
                isinstance(value, dict)
                and set(value) <= {"model", "label", "composition"}
                and isinstance(value.get("model"), str)
            )
            if ok:
                _check_map(
                    f"{name}.composition", value.get("composition", {}), _is_number, "a species"
                )
        else:  # unsupported
            raise ValueError(f"'{name}' ({s.python_type}) can only be set from Python for now")
        if not ok:
            raise ValueError(f"'{name}' must be {SETTING_TYPES[t].split(' (')[0]}, got {value!r}")


def _one_of(s: Setting) -> str:
    return ", ".join(repr(c) for c in s.choices or [])


def _required(s: Setting) -> str:
    """The message for a required setting left unset (a choice lists its values)."""
    if s.type == "choice":
        return f"'{s.name}' is required: one of {_one_of(s)}"
    return f"'{s.name}' is required"


def _check_scheduled_map(name: str, value, what: str, constants=()) -> bool:
    """Check a mapping of name to a number or an expression of time.

    Checked key by key rather than through :func:`_check_map`, so an unreadable
    expression names the key that holds it.

    Raises
    ------
    ValueError
        If ``value`` is not a mapping, a key is not text, or an entry is neither
        a number nor a readable expression.
    """
    if not isinstance(value, dict):
        raise ValueError(f"'{name}' must be a mapping, got {type(value).__name__}")
    for key, entry in value.items():
        if not isinstance(key, str):
            raise ValueError(f"'{name}' key {key!r} must be a string ({what})")
        if not _is_scheduled(f"{name}.{key}", entry, constants):
            raise ValueError(
                f"'{name}.{key}' must be "
                f"{SETTING_TYPES['scheduled_number'].split(' (')[0]}, got {entry!r}"
            )
    return True


def _scheduled_value(value):
    """A number-or-expression setting in one spelling: a number as a float,
    an expression as the text it was written as."""
    return value if is_time_expression(value) else float(value)


def _is_scheduled(name: str, value, constants=()) -> bool:
    """Whether a value is a finite number or a readable expression of time.

    An expression is checked here, as the spec is read, so a typo names the
    setting that holds it rather than failing inside the first solve. A
    scheduled value is a real number at every time, so unlike a ``number``
    setting it takes no ``"inf"``: the text ``"nan"`` or ``"inf"`` is refused
    with the reason, as is an infinite float.
    """
    if not isinstance(value, str):
        return _is_number(value) and math.isfinite(value)
    try:
        time_expression_reads(value, constants, what=f"'{name}'")
    except TimeExpressionError as exc:
        raise ValueError(exc.args[0]) from None
    return True


def _check_aeration(name: str, value: dict) -> None:
    """Check an aeration mapping's keys and value types against :class:`Aeration`."""
    from aquakin.core.hints import did_you_mean

    fields = {name: annotation for name, (annotation, _) in declared_types(Aeration).items()}
    for k, v in value.items():
        if k not in fields:
            hint = did_you_mean(str(k), sorted(fields))
            raise ValueError(f"'{name}.{k}' is not an Aeration setting.{hint}")
        annotation = fields[k]
        if v is None:
            if "None" not in annotation:
                raise ValueError(f"'{name}.{k}' cannot be empty")
            continue
        if "bool" in annotation:
            ok, what = isinstance(v, bool), "true or false"
        elif "float" in annotation or "int" in annotation:
            ok, what = _is_number(v), "a number"
        elif "dict" in annotation or "tuple" in annotation:
            # A mapping or list of entries (``stripped``, ``air``), or for
            # ``stripped`` the text "model".
            text = "str" in annotation
            ok = isinstance(v, (dict, list, tuple)) or (text and isinstance(v, str))
            what = "a mapping or a list" + (" or text" if text else "")
        elif "str" in annotation:
            ok, what = isinstance(v, str), "text"
        else:  # pragma: no cover - every Aeration field is one of the above
            ok, what = True, ""
        if not ok:
            raise ValueError(f"'{name}.{k}' must be {what}, got {v!r}")


def unset_spec_required(kind: UnitKind, settings: dict) -> list[tuple[str, ...]]:
    """The groups of ``kind.spec_required`` that ``settings`` leaves unset.

    Parameters
    ----------
    kind : UnitKind
        The unit's kind.
    settings : dict
        Its settings as a spec file gives them (no defaults filled in).

    Returns
    -------
    list of tuple of str
        Each group none of whose settings is given (absent or ``None``).
    """
    return [g for g in kind.spec_required if all(settings.get(n) is None for n in g)]


def _arguments(kind: UnitKind, settings: dict, models: dict | None = None, base_dir=None) -> dict:
    """Constructor arguments from front-end settings (missing ones defaulted).

    ``models`` maps model names to model objects to use instead of loading the
    shipped model of that name (a spec's project models); ``base_dir`` is where
    a table file's relative path points from.
    """
    from aquakin.schema.loader import load_model as _load_shipped

    def load_model(name):
        return models[name] if models and name in models else _load_shipped(name)

    validate_settings(kind, settings)

    given = {k: v for k, v in settings.items() if v is not None}
    args: dict[str, Any] = {}
    for s in kind.settings:
        if s.name not in given:
            if s.required:
                if s.type == "unsupported":
                    raise ValueError(
                        f"'{s.name}' ({s.python_type}) can only be set from Python for now"
                    )
                raise ValueError(_required(s))
            if s.type == "unsupported":
                continue
            value = s.default
        else:
            # validate_settings has refused a given value for a Python-only setting.
            value = given[s.name]
        if value is None:
            args[s.name] = None
        elif s.type == "model":
            args[s.name] = load_model(value)
        elif s.type == "number":
            args[s.name] = float(_number(value))
        elif s.type == "scheduled_number":
            args[s.name] = _scheduled_value(value)
        elif s.type == "scheduled_port_map":
            args[s.name] = {k: _scheduled_value(v) for k, v in value.items()}
        elif s.type == "integer":
            args[s.name] = int(value)
        elif s.type == "aeration":
            args[s.name] = Aeration(**value) if value else None
        elif s.type in ("port_names", "species_list"):
            args[s.name] = list(value) if s.type == "port_names" else tuple(value)
        elif s.type in ("port_map", "conditions", "species_values", "number_map"):
            args[s.name] = {k: float(_number(v)) for k, v in value.items()}
        elif s.type == "port_signals":
            args[s.name] = dict(value)
        elif s.type == "records":
            cls = _RECORDS[_base(s.python_type)]
            args[s.name] = tuple(cls(**r) for r in filled_value(s, value))
        elif s.type == "tagged":
            full = dict(filled_value(s, value))
            args[s.name] = _TAGGED[_base(s.python_type)][full.pop("kind")](**full)
        elif s.type == "table":
            args[s.name] = read_table(s, value, base_dir)
        elif s.type == "reagent":
            from aquakin.plant.dosing import Reagent

            spec = dict(value)
            args[s.name] = Reagent.from_species(
                load_model(spec["model"]),
                label=spec.get("label", "reagent"),
                **{k: float(v) for k, v in spec.get("composition", {}).items()},
            )
        else:
            args[s.name] = value
    for group in kind.exactly_one_of:
        chosen = [n for n in group if given.get(n) is not None]
        if len(chosen) != 1:
            raise ValueError(f"give exactly one of {', '.join(group)}")
    return args


def build_unit(
    kind: str,
    name: str,
    settings: dict,
    *,
    models: dict | None = None,
    base_dir=None,
    clock: str | None = None,
):
    """Build a unit (or, for ``"influent"``, an influent series) from plain settings.

    Parameters
    ----------
    kind : str
        A unit kind identifier (see :func:`unit_kinds`).
    name : str
        The unit's name.
    settings : dict
        Setting values as plain data; missing settings take their defaults.
    models : dict, optional
        ``{name: CompiledModel}`` to use for model names instead of loading the
        shipped model of that name.
    base_dir : str or pathlib.Path, optional
        The directory an influent ``series`` path, or a table file such as a
        sensor's ``noise``, is relative to.
    clock : str, optional
        The plant's time unit. An influent's ``t`` and ``Q`` are written on it
        unless its own ``time_unit`` is set; ``None`` reads them on the model's.

    Returns
    -------
    Unit or InfluentSeries or InfluentExpression
        The built unit, or the influent for ``"influent"``.

    Raises
    ------
    KeyError
        If ``kind`` is unknown.
    ValueError
        If a required setting is missing or only Python can give it; the unit's
        own constructor errors propagate unchanged.
    """
    k = unit_kind(kind)
    args = _arguments(k, settings, models, base_dir)
    if k.kind == "influent":
        return _influent(args, base_dir, clock)
    return _class_of(k)(name=name, **args)


def _influent(args: dict, base_dir, clock: str | None):
    """An influent from its settings; one given as ``lab`` measurements is
    characterized into its composition first, and records them, so the spec
    writer writes them back rather than the states."""
    lab, fractions = args.get("lab"), args.get("fractions")
    if not lab:
        if fractions:
            raise ValueError("an influent's fractions apply to its lab measurements; set lab")
        return _declared_clock(_influent_feed(args, base_dir, clock), args)
    from aquakin.plant.characterize import LabRecord, characterize_lab
    from aquakin.plant.influent import record_lab

    if args.get("series") is not None or args.get("composition"):
        raise ValueError(
            "an influent's lab measurements give its composition; set neither "
            "composition nor series with lab"
        )
    named = sorted(set(args.get("units") or {}) - {"t", "Q", "T"})
    if named:
        raise ValueError(
            f"lab measurements are in fixed units, so units may name only t, Q and T, "
            f"not {', '.join(named)}"
        )
    record = LabRecord(lab=dict(lab), fractions=dict(fractions or {}))
    composition = characterize_lab(args["model"], record.lab, record.fractions)
    feed = _influent_feed(args, base_dir, clock, composition)
    return _declared_clock(record_lab(feed, record), args)


def _declared_clock(feed, args: dict):
    """``feed``, recording the ``time_unit`` its settings declared (``None`` when
    they declare none), so the spec writer writes it back even when it is the
    plant's own clock."""
    feed._aquakin_clock = args.get("time_unit")
    return feed


def _influent_feed(
    args: dict, base_dir, clock: str | None, composition: dict[str, Any] | None = None
):
    """An influent from its settings, its ``t`` and ``Q`` read on its own
    ``time_unit``, else on ``clock`` (the plant's): the one reading the spec
    writer (``spec._influent_entry``) writes for. ``composition``, when given,
    replaces the settings' own (a lab feed's characterized states)."""
    from pathlib import Path

    from aquakin.plant.influent import (
        InfluentSeries,
        declare_clock,
        read_influent_table,
        written_as_record,
    )

    units = args.get("units")
    # The precedence InfluentExpression gives its own clock: a declared unit of
    # t, then time_unit, then (here) the plant's clock.
    time_unit = (units or {}).get("t") or args.get("time_unit") or clock
    if args.get("series") is not None:
        if args.get("T") is not None or args.get("composition") or units or args.get("constants"):
            raise ValueError(
                "an influent 'series' gives Q, T and composition in the model's units; "
                "set none of them, nor units or constants"
            )
        path = Path(args["series"])
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        return declare_clock(read_influent_table(path, args["model"]), time_unit)
    species: dict[str, Any] = args.get("composition", {}) if composition is None else composition
    # Settings in the form a constant record is written in build that sampled
    # series, exactly as they always did, so every such spec reads
    # bit-identically; any others (an expression, constants, a clock or units of
    # their own) are a pattern's, and build one, so a constant pattern reads
    # back as the pattern it was written from. A lab feed is judged by
    # its own settings, not the states characterized from them.
    if not written_as_record(args):
        from aquakin.plant.influent import InfluentExpression

        return InfluentExpression(
            args["model"],
            Q=args["Q"],
            composition=species,
            T=args.get("T"),
            units=units,
            time_unit=time_unit,
            constants=args.get("constants") or None,
        )
    series = InfluentSeries.constant(
        args["model"], Q=args["Q"], T=args.get("T"), units=units, **species
    )
    return declare_clock(series, time_unit)


def _model_name(model) -> str:
    """The shipped name of ``model``, which must be a shipped model as loaded by name.

    Recognised by the provenance ``load_model`` records on the model, so a
    modified copy (``dataclasses.replace``) or a model from a file is refused
    rather than written under a shipped name it does not match.
    """
    source = model._aquakin_source
    shipped = source is not None and source[:2] == ("shipped", model.name)
    if not shipped or model.parameter_set is not None:
        raise ValueError(
            f"model '{model.name}' is not a shipped model as aquakin.load_model('{model.name}') "
            f"returns it (a model from a file, with a parameter set, or modified), so it "
            f"cannot be named in a spec"
        )
    return model.name


def _species_values(model, C, *, keep_zero=False) -> dict:
    return {
        sp: float(v)
        for sp, v in zip(model.species, [float(x) for x in C], strict=True)
        if keep_zero or v != 0.0
    }


def filled_aeration(value: Mapping, time_unit: str | None) -> dict:
    """An ``aeration`` setting's mapping with every :class:`Aeration` field
    filled in from its default, as a spec writes it: a default stated per day
    on the plant's clock ``time_unit``.

    The canonical form :func:`~aquakin.plant.spec.spec_fingerprint` compares,
    so an aeration that leaves a default out and the one ``to_spec`` writes
    back with every field are one plant. A field written only when set
    (:func:`aeration_field_unset`) stays out at its default, as in the spec.

    Parameters
    ----------
    value : mapping
        An ``aeration`` setting's plain value: a mapping of :class:`Aeration`
        arguments.
    time_unit : str or None
        The plant's clock (``None``: the per-day defaults as they are).

    Returns
    -------
    dict
        Every field's plain value.

    Raises
    ------
    ValueError
        If the arguments do not make an :class:`Aeration`.
    """
    return _aeration_plain(with_clock_defaults(Aeration(**value), time_unit), full=True)


def aeration_field_unset(name: str, value) -> bool:
    """Whether an aeration's field ``name`` holding ``value`` is left out of a spec.

    A field added after plants were first saved (marked ``written_when_set``,
    as ``kla_signal``, ``stripped`` and ``air`` are) is written only when set,
    so a plant that does not use it saves, and fingerprints, as it did before.
    The spec writer and the fingerprint both ask this, so a file that spells
    such a field out empty (``stripped: []``) is the same plant as one that
    leaves it out.

    Parameters
    ----------
    name : str
        An :class:`~aquakin.plant.cstr.Aeration` field.
    value : object
        Its plain value (``None``, an empty list or mapping when unset).

    Returns
    -------
    bool
        ``True`` when the field is ``written_when_set`` and ``value`` is empty.
    """
    when_set = {f.name for f in dataclasses.fields(Aeration) if f.metadata.get("written_when_set")}
    return name in when_set and not value


def _aeration_plain(value: Aeration, *, full: bool) -> dict:
    """An :class:`Aeration` as the plain mapping a spec writes: with ``full``,
    every field; else only those that differ from the defaults. A field written
    only when set (:func:`aeration_field_unset`) is left out at its default."""
    out = {}
    for f in dataclasses.fields(value):
        v = _plain_records(getattr(value, f.name))
        if aeration_field_unset(f.name, v):
            continue
        if not full and f.default is not dataclasses.MISSING:
            # The default as the aeration stores it (its normalization runs
            # on it too: stripped=None is kept as an empty tuple). A field
            # the aeration cannot do without (kla) keeps its declared default.
            try:
                default = getattr(dataclasses.replace(value, **{f.name: f.default}), f.name)
            except ValueError:
                default = f.default
            if v == _plain_records(default):
                continue
        out[f.name] = v
    return out


def _setting_value(s: Setting, value, *, model_ref=None, table_ref=None, full=False):
    """A unit attribute as the plain data of setting ``s``; ``ValueError`` if it has none.

    ``model_ref`` maps a model object to the name a spec refers to it by
    (default: its shipped name), ``table_ref`` a table setting's value to its
    file (``table_ref(name, value)``). With ``full``, an aeration is written
    with every field rather than only those that differ from the defaults.
    """
    model_ref = model_ref or _model_name
    if value is None:
        return None
    if s.type == "model":
        return model_ref(value)
    if s.type == "table":
        assert table_ref is not None, "unit_settings always passes table_ref"
        return table_ref(s.name, value)
    if s.type == "aeration":
        return _aeration_plain(value, full=full)
    if s.type == "records":
        return [
            record_plain(r, f"'{s.name}' entry {i + 1}", _private(type(r)))
            for i, r in enumerate(value)
        ]
    if s.type == "tagged":
        return kind_plain(
            value, _TAGGED[_base(s.python_type)], f"'{s.name}'", _private(type(value))
        )
    if s.type == "reagent":
        return {
            "model": model_ref(value.model),
            "label": value.label,
            "composition": _species_values(value.model, value.composition),
        }
    plain = _plain(value)
    if s.type == "number" and not _is_number(plain):
        array = np.ndim(value) > 0
        hint = ": a spec holds one number here; an array can only be given from Python"
        raise ValueError(f"'{s.name}' ({s.python_type}) has no plain form{hint if array else ''}")
    if plain is None:
        raise ValueError(f"'{s.name}' ({s.python_type}) has no plain form")
    return plain


def _kind_of(unit) -> UnitKind:
    for k in unit_kinds().values():
        if k.kind != "influent" and isinstance(unit, _class_of(k)) and type(unit) is _class_of(k):
            return k
    raise ValueError(f"no unit kind for {type(unit).__name__}")


def unit_settings(unit, *, full=False, model_ref=None, table_ref=None) -> tuple[str, dict]:
    """The kind and the plain settings that rebuild ``unit`` with :func:`build_unit`.

    Parameters
    ----------
    unit : Unit
        A built unit.
    full : bool, optional
        Write every setting, defaults included, so the result does not depend
        on the defaults of the aquakin that reads it. By default, settings at
        their default are left out. Settings only Python can give, and those
        marked ``written_when_set``, are left out either way when they are at
        their default.
    model_ref : callable, optional
        Maps a model object to the name to write for it (default: its shipped
        name, refusing a model not loaded by name).
    table_ref : callable, optional
        ``table_ref(unit name, setting name, value)``: the path to write for a
        table setting's value, or ``None`` when the caller writes the table
        itself (default: :func:`table_file`, the file it was read from).

    Raises
    ------
    ValueError
        If the unit's class has no kind, or one of its settings differs from
        the default and has no plain form (such as an array of initial
        concentrations).
    """
    k = _kind_of(unit)
    ref = table_ref or table_file
    out: dict[str, Any] = {}
    for s in k.settings:
        value = getattr(unit, s.name)
        if s.type == "unsupported":
            plain = _plain(value)
            if value is None or (plain is not None and plain == s.default):
                continue
            raise ValueError(f"unit '{unit.name}': '{s.name}' ({s.python_type}) has no plain form")
        try:
            plain = _setting_value(
                s,
                value,
                model_ref=model_ref,
                table_ref=lambda name, v: ref(unit.name, name, v),
                full=full,
            )
        except ValueError as exc:
            raise ValueError(f"unit '{unit.name}': {exc}") from None
        if (not full or s.written_when_set) and not s.required and plain == s.default:
            continue
        out[s.name] = plain
    return k.kind, out


def check_unit(
    kind: str, name: str, settings: dict, model_files: dict | None = None, base_dir=None
) -> dict:
    """Build a unit from front-end settings and report what happened.

    Parameters
    ----------
    kind : str
        A unit kind identifier (see :func:`unit_kinds`).
    name : str
        The unit's name.
    settings : dict
        Setting values as the front end holds them (plain data).
    model_files : dict, optional
        ``{model name: YAML path}`` for project models the settings may name.
    base_dir : str or pathlib.Path, optional
        The directory an influent ``series`` path is relative to.

    Returns
    -------
    dict
        ``{"ok": True, "inputs": [...], "outputs": [...]}`` with the built
        unit's real ports, or ``{"ok": False, "error": message, "type": class
        name}`` with the reason it could not be built (see
        :func:`~aquakin.plant.errors.error_reply`).
    """
    try:
        models = {n: load_model_file(p) for n, p in (model_files or {}).items()}
        unit = build_unit(kind, name, settings, models=models, base_dir=base_dir)
        if kind == "influent":
            return {"ok": True, "inputs": [], "outputs": ["out"]}
        assert isinstance(unit, (Unit, UnitGroup)), "every other kind builds a unit or a group"
        return {"ok": True, "inputs": list(unit.input_ports), "outputs": list(unit.output_ports)}
    except Exception as exc:  # the constructor's own message is the answer
        return {"ok": False, **error_reply(exc)}


def _class_of(kind: UnitKind):
    module, _, qual = kind.python_class.rpartition(".")
    mod = __import__(module, fromlist=[qual])
    return getattr(mod, qual)


#: What each plant-wide option of a flowsheet (``options:``) does, for a front
#: end's help text; the option names, types and defaults come from the spec.
_PLANT_OPTION_HELP = {
    "time_unit": (
        "The plant's clock: the unit of time its flows, rates and solve times are "
        "written in. Unset, the models' common time unit is used."
    ),
    "temperature_model": (
        "How reactor temperature is found. algebraic mixes the inflows' "
        "temperatures instantly; heat_balance gives every finite-volume unit a "
        "first-order heat balance, a dynamic temperature state."
    ),
    "recycle_passes": (
        "Fixed number of passes over the recycle loops at each evaluation of the "
        "plant, used only when recycle_tol is unset. The recycle streams of a "
        "linear flowsheet are solved exactly before these passes, so 3 is ample."
    ),
    "recycle_tol": (
        "Relative tolerance to which the recycle streams (flow, concentrations "
        "and temperature) are iterated at each evaluation of the plant. Unset, "
        "the fixed recycle_passes are used instead."
    ),
    "recycle_max_passes": "The most iterations allowed in reaching recycle_tol.",
}


#: How each plant clock is shown.
_TIME_UNIT_TEXT = {"s": "Seconds", "min": "Minutes", "h": "Hours", "d": "Days"}


def plant_options() -> list[Setting]:
    """The plant-wide options of a flowsheet (its ``options:`` block).

    Each is described like a unit setting, with its default and, for a choice,
    its values, read from the spec's own options so the two cannot differ.

    Returns
    -------
    list of Setting
        ``time_unit``, ``temperature_model``, ``recycle_passes``,
        ``recycle_tol`` and ``recycle_max_passes``, in that order.
    """
    from aquakin.integrate.seam import _TIME_UNIT_SECONDS
    from aquakin.plant.spec import TEMPERATURE_MODELS, option_defaults

    defaults = option_defaults()
    choices = {
        "time_unit": list(_TIME_UNIT_SECONDS),
        "temperature_model": list(TEMPERATURE_MODELS),
    }
    types = {"recycle_passes": "integer", "recycle_tol": "number", "recycle_max_passes": "integer"}
    units = {
        "recycle_passes": NoUnit("count").plain(),
        "recycle_tol": NoUnit("fraction").plain(),
        "recycle_max_passes": NoUnit("count").plain(),
    }
    return [
        Setting(
            name=name,
            type="choice" if name in choices else types[name],
            required=False,
            default=defaults[name],
            optional=name in ("time_unit", "recycle_tol"),
            help=_PLANT_OPTION_HELP[name],
            unit=units.get(name),
            choices=choices.get(name),
            choice_text=_TIME_UNIT_TEXT if name == "time_unit" else None,
        )
        for name in _PLANT_OPTION_HELP
    ]


def catalog() -> dict:
    """The whole catalogue as plain data, for a front end.

    Returns
    -------
    dict
        ``categories``, ``setting_types``, ``kinds`` (one entry per
        :class:`UnitKind`, in palette order), ``stream_roles``, the stream
        names that give a stream its role in a plant's evaluation (a front end
        suggests them when a stream is named), and ``plant_options``, the
        flowsheet's plant-wide options (:func:`plant_options`), described like
        unit settings.
    """
    return {
        "categories": list(CATEGORIES),
        "setting_types": dict(SETTING_TYPES),
        "kinds": [k.to_json() for k in unit_kinds().values()],
        "stream_roles": list(ROLES),
        "plant_options": [s.to_json() for s in plant_options()],
    }
