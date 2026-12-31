"""Editing a model's reactions, species and parameters from a front end.

The flowsheet editor shows a model's reactions and parameters and lets a user
edit a reaction's ``rate`` and stoichiometry (a coefficient for any species),
add and remove reactions, and edit a parameter's ``value``, ``units`` and
``description``, or add a parameter. It parses nothing itself: these
functions, behind the ``aquakin serve`` worker, read the model, check one
expression, check a whole set of edits, and write them.

An **edit set** holds only what changed, every value as the text typed::

    {"reactions": {"<reaction>": {"rate": "<expression>",
                                  "stoichiometry": {"<species>": "<coefficient>"},
                                  "parameters": {"<local name>": {"value": "1.5"}}},
                   "<new reaction>": {"new": true, "rate": "<expression>",
                                      "description": "...",
                                      "stoichiometry": {"<species>": "<coefficient>"}}},
     "parameters": {"<name>": {"value": "0.5", "units": "1/d", "description": ""}},
     "remove": {"reactions": ["<reaction>"]}}

A coefficient given as ``None`` is removed. A model-level parameter the model
lacks is added (it needs a ``value``); a new reaction is marked ``new`` (it
needs a name, a rate and a coefficient, and uses the model's parameters: it
has none of its own), and so is a new species under ``species`` (its
``units``, ``phase``, ``default_concentration``, ``description`` and, in a
model with ``composition:``, its ``composition``); ``remove: {species: [...]}``
removes species, with every coefficient for them and the named expressions
only they used. Reaction-local parameters cannot be added.
Edits are written the way ``extends:`` reads them
(:mod:`aquakin.schema.inheritance`): a reaction entry with the same ``name``
overrides only the fields it gives, and a parameter entry likewise. So a
project model is written in place, its own file holding only what it already
held plus the edited fields (overrides, when it ``extends:`` another), and a
shipped model is never edited: the edits become a new project model,
``models/<name>.yaml``, that ``extends:`` it, and every unit of the flowsheet
that used the shipped model switches to the new one. A reaction the base holds
is removed by the file's ``remove:`` block, and a coefficient the base holds by
writing it as ``null``, since an override's stoichiometry merges onto the
base's key by key.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

import yaml

from aquakin.core.hints import did_you_mean
from aquakin.core.lexer import tokenize
from aquakin.core.param_expressions import validate_param_expression
from aquakin.core.parser import ParseError, parse_rate_expression
from aquakin.core.phases import PHASES, phase_from_name
from aquakin.core.stoich_resolve import is_auto
from aquakin.plant.catalog import load_model_file
from aquakin.plant.derived_models import DerivedModel, derived_models, derived_references
from aquakin.plant.model_errors import (
    _compiled_text,
    _error,
    _load_errors,
    _solid_factors,
    parameter_set_errors,
)
from aquakin.plant.model_sets import available_sets, load_with_set, petersen_document
from aquakin.plant.spec import (
    SpecError,
    _check_identifier_or_error,
    _check_writes,
    _do_writes,
    _file_digest,
    _located,
    _plan_model,
    _shipped_names,
    _within,
    write_spec,
)
from aquakin.plant.species_references import drop_references, species_references
from aquakin.schema.inheritance import pop_inheritance_keys
from aquakin.schema.loader import (
    load_model,
    parse_model_yaml,
    resolve_extends,
    resolve_model_data,
)
from aquakin.utils.yaml_text import dump_yaml, read_yaml_text

#: The fields of a parameter an edit may set.
PARAMETER_FIELDS = ("value", "units", "description")

#: The fields of a reaction an edit may set (``new`` marks a reaction it adds).
REACTION_FIELDS = ("new", "description", "rate", "stoichiometry", "parameters")

#: The fields of a species an edit may set (only a species it adds, marked ``new``).
SPECIES_FIELDS = ("new", "description", "units", "phase", "default_concentration", "composition")

#: What an expression may be: a reaction's rate, a stoichiometric coefficient, or
#: a species' content of a composition element.
EXPRESSION_KINDS = ("rate", "stoichiometry", "composition")

#: What a message calls an expression of each kind but a rate (numbers and
#: parameters only).
_PARAMETRIC = {"stoichiometry": "a stoichiometric coefficient", "composition": "a species' content"}


class ModelEditError(SpecError):
    """A set of edits that does not make a valid model; nothing was written.

    Attributes
    ----------
    errors : list of dict
        ``{"field", "error", "position"}`` per problem, as
        :func:`check_model_edits` returns them.
    """

    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(f"{e['field']}: {e['error']}" for e in errors))
        self.errors = errors


class SpeciesReferenceError(SpecError):
    """A model edit whose removed species the flowsheet, or a study of its
    project, still names where it cannot be dropped, or that breaks a project
    model extending the edited one; nothing was written.

    Attributes
    ----------
    references : list of dict
        Every reference, as :func:`save_model_edits` reports them (the blocking
        ones have ``action`` ``"block"``).
    """

    def __init__(self, references: list[dict]):
        blocking = []
        for named, what in (
            (True, "the edits remove species still named: "),
            (False, "the edits break a model that extends this one: "),
        ):
            found = [
                r["message"]
                for r in references
                if r["action"] == "block" and bool(r["species"]) == named
            ]
            blocking += [what + "; ".join(found)] if found else []
        super().__init__("; ".join(blocking))
        self.references = references


# ---------------------------------------------------------------------------
# Reading a model
# ---------------------------------------------------------------------------


def _model_text(model: str, path) -> tuple[str, str, Path | None]:
    """``(YAML text, name for messages, directory its extends: is read from)``."""
    if path is None:
        resource = files("aquakin.models") / f"{model}.yaml"
        if not resource.is_file():
            load_model(model)  # raises the loader's own "not found" with the list
        return resource.read_text(encoding="utf-8"), f"built-in model '{model}'", None
    p = Path(path)
    if not p.is_file():
        raise SpecError(f"model file {p} does not exist")
    return read_yaml_text(p), str(p), p.parent


def _compiled(model: str, path):
    return load_model(model) if path is None else load_model_file(path)


def _text(value) -> str:
    """A number or expression as the text a front end shows (numbers exactly)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return repr(float(value))


def _parameter_rows(block: dict | None, reaction: str | None) -> list[dict]:
    return [
        {
            "name": name,
            "reaction": reaction,
            "value": _text(entry.get("value")),
            "units": str(entry.get("units", "")),
            "description": str(entry.get("description", "")),
        }
        for name, entry in (block or {}).items()
        if isinstance(entry, dict)
    ]


def model_document(model: str, path=None) -> dict:
    """What a front end shows to edit a model: its reactions and parameters.

    Parameters
    ----------
    model : str
        The model's name (a shipped model's, unless ``path`` is given).
    path : str or pathlib.Path, optional
        The model's YAML file (a project model).

    Returns
    -------
    dict
        ``name``; ``source`` (``"shipped"`` or ``"file"``); ``path`` and
        ``sha256`` of the file (``None`` for a shipped model); ``extends`` (the
        base it names, or ``None``); ``reactions`` (``name``, ``description``,
        ``rate`` and ``stoichiometry``, a list of ``{species, value}``);
        ``parameters`` (``name``, ``reaction`` (``None`` for a model-level one),
        ``value``, ``units``, ``description``), every value as text; the names
        an expression may use: ``species``, ``conditions`` (derived ones such
        as a speciation's pH included), ``expressions``; ``species_details``
        (``name``, ``description``, ``units``, ``phase``,
        ``default_concentration`` and ``composition``, ``{element: value}``,
        each as text); ``elements``, the composition's elements, in the order
        the species name them (``None`` for a model without ``composition:``,
        whose species then take none); ``phases``, those a species may be
        in; ``matrix``, the model as a Petersen matrix
        (:func:`~aquakin.plant.model_sets.petersen_document`); and
        ``parameter_sets``, the published sets it can be loaded with
        (:func:`~aquakin.plant.model_sets.available_sets`).
    """
    import hashlib

    text, source, base_dir = _model_text(model, path)
    data = resolve_model_data(text, source, base_dir)
    own = parse_model_yaml(text)
    extends, _ = pop_inheritance_keys(own if isinstance(own, dict) else {}, source)
    context = _context(model, path)
    parameters = _parameter_rows(data.get("parameters"), None)
    reactions = []
    for r in data.get("reactions") or []:
        reactions.append(
            {
                "name": r["name"],
                "description": str(r.get("description", "")),
                "rate": str(r.get("rate", "")),
                "stoichiometry": [
                    {"species": sp, "value": _text(v)}
                    for sp, v in (r.get("stoichiometry") or {}).items()
                ],
            }
        )
        parameters += _parameter_rows(r.get("parameters"), r["name"])
    return {
        "name": model,
        "source": "shipped" if path is None else "file",
        "path": None if path is None else str(Path(path).resolve()),
        "sha256": None if path is None else hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "extends": extends,
        "reactions": reactions,
        "parameters": parameters,
        "species": context["species"],
        "conditions": context["conditions"],
        "expressions": context["expressions"],
        "species_details": _species_details(data, context["species"]),
        "elements": context["elements"],
        "phases": list(PHASES),
        "matrix": petersen_document(_compiled(model, path)),
        "parameter_sets": available_sets(model, path),
    }


def _species_details(data: dict, species: list[str]) -> list[dict]:
    """Each species' declared fields as text, in the model's order (a phase it
    does not declare is the one aquakin reads from its name)."""
    declared = {e["name"]: e for e in data.get("species") or [] if isinstance(e, dict)}
    out = []
    for name in species:
        entry = declared.get(name, {})
        out.append(
            {
                "name": name,
                "description": str(entry.get("description", "")),
                "units": str(entry.get("units", "")),
                "phase": entry.get("phase") or phase_from_name(name),
                "default_concentration": _text(entry.get("default_concentration", 0.0)),
                "composition": {k: _text(v) for k, v in (entry.get("composition") or {}).items()},
            }
        )
    return out


def _elements(data: dict) -> list[str] | None:
    """The elements the species' ``composition:`` names, in first-named order;
    ``None`` when no species declares one."""
    entries = [e for e in data.get("species") or [] if isinstance(e, dict)]
    if not any("composition" in e for e in entries):
        return None
    elements: list[str] = []
    for e in entries:
        elements += [k for k in e.get("composition") or {} if k not in elements]
    return elements


def _context(model: str, path) -> dict:
    """The names an expression of ``model`` may use, by what they are."""
    text, source, base_dir = _model_text(model, path)
    data = resolve_model_data(text, source, base_dir)
    compiled = _compiled(model, path)
    declared = [c["name"] for c in data.get("conditions") or [] if isinstance(c, dict)]
    return {
        "species": list(compiled.species),
        "conditions": declared + [f for f in compiled.derived_fields if f not in declared],
        "expressions": list(data.get("expressions") or {}),
        "elements": _elements(data),
        "parameters": list(data.get("parameters") or {}),
        "local": {
            r["name"]: list(r.get("parameters") or {})
            for r in data.get("reactions") or []
            if isinstance(r, dict) and "name" in r
        },
    }


# ---------------------------------------------------------------------------
# One expression
# ---------------------------------------------------------------------------


def _finite_number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def check_expression(
    expression: str,
    *,
    model: str,
    path=None,
    kind: str = "rate",
    reaction: str | None = None,
    parameters=(),
    species=(),
    removed_species=(),
) -> dict:
    """Parse one rate or stoichiometry expression in the context of a model.

    Parameters
    ----------
    expression : str
        The text typed.
    model : str
        The model's name.
    path : str or pathlib.Path, optional
        The model's file (a project model).
    kind : {"rate", "stoichiometry", "composition"}
        A reaction's rate; a species' content of an element (a number or an
        expression in parameters and numbers); or a stoichiometric coefficient
        (a number, ``auto``,
        or an expression in parameters and numbers only).
    reaction : str, optional
        The reaction it belongs to, whose local parameters it may use.
    parameters : sequence of str
        Parameters the edit adds, which it may use too.
    species : sequence of str
        Species the edit adds, which it may use too.
    removed_species : sequence of str
        Species the edit removes, which it may no longer use.

    Returns
    -------
    dict
        ``ok``; ``error`` (the first problem, or ``None``) and ``position``
        (its character offset in ``expression``, or ``None``); ``references``,
        the known ``species``, ``parameters``, ``conditions`` and ``expressions``
        it uses; and ``unknown``, the ``species``, ``parameters`` and
        ``conditions`` it uses that the model does not define (an unknown
        parameter can be added).

    Raises
    ------
    ValueError
        If ``kind`` is not one of :data:`EXPRESSION_KINDS`.
    """
    if kind not in EXPRESSION_KINDS:
        raise ValueError(f"kind must be one of {list(EXPRESSION_KINDS)}, not {kind!r}")
    references: dict[str, list[str]] = {
        "species": [],
        "parameters": [],
        "conditions": [],
        "expressions": [],
    }
    unknown: dict[str, list[str]] = {"species": [], "parameters": [], "conditions": []}

    def result(error=None, position=None):
        return {
            "ok": error is None,
            "error": error,
            "position": position,
            "references": references,
            "unknown": unknown,
        }

    text = str(expression).strip()
    if not text:
        empty = {"rate": "write an expression", "stoichiometry": "write a coefficient"}
        return result(empty.get(kind, "write a content"), 0)
    if kind != "rate" and _finite_number(text) is not None:
        return result()
    if is_auto(text) and kind != "rate":
        if kind == "stoichiometry":
            return result()
        return result(
            f"'{text}' is not a content: write a number or an expression of parameters", 0
        )
    try:
        ast = parse_rate_expression(text)
    except ParseError as exc:
        return result(str(exc), exc.position)
    ctx = _context(model, path)
    known = {
        "species": (set(ctx["species"]) - set(removed_species)) | set(species),
        "conditions": set(ctx["conditions"]),
        "parameters": {*ctx["parameters"], *ctx["local"].get(reaction, []), *parameters},
    }
    expressions = set(ctx["expressions"])
    for what, names in (
        ("species", ast.species()),
        ("conditions", ast.condition_names()),
        ("parameters", ast.param_names()),
    ):
        for name in sorted(names):
            if name in known[what]:
                references[what].append(name)
            elif what == "parameters" and name in expressions:
                references["expressions"].append(name)
            else:
                unknown[what].append(name)
    if kind != "rate":
        try:
            validate_param_expression(ast, _PARAMETRIC[kind])
        except ValueError as exc:
            return result(str(exc))
        if references["expressions"]:
            return result(
                f"'{references['expressions'][0]}' is a named expression; "
                f"{_PARAMETRIC[kind]} may use only parameters and numbers"
            )
    for what, noun in (("species", "species"), ("conditions", "condition")):
        if unknown[what]:
            name = unknown[what][0]
            return result(
                f"'{name}' is not a {noun} of {model}.{did_you_mean(name, known[what])}",
                _position_of(text, what, name),
            )
    if unknown["parameters"]:
        name = unknown["parameters"][0]
        either = " or named expression" if kind == "rate" else ""
        return result(
            f"'{name}' is not a parameter{either} of {model}."
            f"{did_you_mean(name, known['parameters'] | expressions)}",
            _position_of(text, "parameters", name),
        )
    return result()


def _position_of(text: str, what: str, name: str) -> int:
    """Where ``text`` (which parses, and names it) first names the species,
    condition or parameter ``name``: the ``[`` or ``{`` before a species or
    condition, the name itself for a parameter."""
    tokens = tokenize(text, error=ParseError)
    kinds = [None, *(t.kind for t in tokens)]  # kinds[i] is the kind before tokens[i]
    if what in ("species", "conditions"):
        opener = "LBRACK" if what == "species" else "LBRACE"
        return next(
            tokens[i - 1].pos
            for i, t in enumerate(tokens)
            if t.kind == "IDENT" and kinds[i] == opener and name.startswith(t.value)
        )
    return next(
        t.pos
        for i, t in enumerate(tokens)
        if t.kind == "IDENT"
        and t.value == name
        and kinds[i] not in ("LBRACK", "LBRACE")
        and tokens[i + 1].kind != "LPAREN"
    )


# ---------------------------------------------------------------------------
# A set of edits
# ---------------------------------------------------------------------------


def _parameter_value(fields: dict, where: str, errors: list) -> dict:
    """The parameter fields of an edit as they are written (``value`` a float)."""
    out = {}
    for key, value in fields.items():
        if key not in PARAMETER_FIELDS:
            errors.append(_error(where, f"'{key}' is not a field an edit may set"))
        elif key == "value":
            number = _finite_number(str(value).strip())
            if number is None:
                errors.append(_error(f"{where}.value", f"{str(value).strip()!r} is not a number"))
            else:
                out["value"] = number
        else:
            out[key] = str(value).strip()
    return out


def _coefficient(text: str):
    """A stoichiometric coefficient as it is written: a number stays a number."""
    text = str(text).strip()
    number = _finite_number(text)
    return text if number is None else number


class _Base(NamedTuple):
    """What the edited file inherits from its base (empty without one)."""

    reactions: dict[str, dict]  # each reaction's stoichiometry, by name
    species: list[str]
    expressions: list[str]


def _inheritance(model: str, path) -> _Base:
    """What the edited file inherits: each reaction its base holds (with its
    stoichiometry) and each species, less what its own ``remove:`` block drops
    (``remove:`` applies to the base before the file is merged onto it).

    A shipped model's edits go into a new file that extends it, so its base is
    the whole shipped model; a project file without ``extends:`` has none.
    """
    text, source, base_dir = _model_text(model, path)
    remove: dict = {}
    if path is None:
        data = resolve_model_data(text, source, base_dir)
    else:
        own = parse_model_yaml(text)
        own = own if isinstance(own, dict) else {}
        extends, remove = pop_inheritance_keys(own, source)
        if extends is None:
            return _Base({}, [], [])
        data = resolve_extends({"model": {"extends": extends}}, source, base_dir)
        remove = remove or {}
    dropped = {k: set(remove.get(k) or []) for k in ("reactions", "species", "expressions")}
    return _Base(
        {
            r["name"]: dict(r.get("stoichiometry") or {})
            for r in data.get("reactions") or []
            if isinstance(r, dict) and "name" in r and r["name"] not in dropped["reactions"]
        },
        [
            e["name"]
            for e in data.get("species") or []
            if isinstance(e, dict) and e.get("name") not in dropped["species"]
        ],
        [n for n in data.get("expressions") or {} if n not in dropped["expressions"]],
    )


def _merge_edits(
    data: dict, edits: dict, errors: list, base: _Base, expressions: list[str]
) -> dict:
    """``data`` (a model file's own mapping) with ``edits`` written into it;
    ``base`` is what it inherits (:func:`_inheritance`), and ``expressions`` the
    named expressions removing species drops (:func:`_removal_effects`)."""
    out = copy.deepcopy(data)
    for key in set(edits) - {"reactions", "parameters", "species", "remove"}:
        errors.append(_error(key, "only reactions, species and parameters can be edited here"))
    for name, fields in (edits.get("parameters") or {}).items():
        block = out.get("parameters") or {}
        block[name] = {
            **(block.get(name) or {}),
            **_parameter_value(fields, f"parameters.{name}", errors),
        }
        out["parameters"] = block
    for name, fields in (edits.get("species") or {}).items():
        out["species"] = [*(out.get("species") or []), _new_species(name, fields, errors)]
    for name, fields in (edits.get("reactions") or {}).items():
        _merge_reaction(out, name, fields, base.reactions.get(name, {}), errors)
    listed = (out.get("remove") or {}).get("species") or []
    _blank_inherited(out, [s for s in edits.get("species") or {} if s in listed], base, errors)
    remove = edits.get("remove") or {}
    if remove.get("reactions"):
        _remove(out, "reactions", remove["reactions"], base.reactions)
    if remove.get("species"):
        _remove_species(out, remove["species"], base.species)
    if expressions:
        own = out.get("expressions") or {}
        for name in expressions:
            own.pop(name, None)
        if "expressions" in out and not own:
            out.pop("expressions")
        _list_removed(out, "expressions", [n for n in expressions if n in base.expressions])
    return out


def _new_species(name: str, fields: dict, errors: list) -> dict:
    """A species the edits add, as its entry is written (numbers as numbers)."""
    where = f"species.{name}"
    entry: dict = {"name": name}
    for key in ("description", "units", "phase"):
        if str(fields.get(key, "")).strip():
            entry[key] = str(fields[key]).strip()
    text = str(fields.get("default_concentration", "")).strip()
    if text:
        number = _finite_number(text)
        if number is None:
            errors.append(_error(f"{where}.default_concentration", f"{text!r} is not a number"))
        else:
            entry["default_concentration"] = number
    if "composition" in fields:
        entry["composition"] = {
            k: _coefficient(v) for k, v in (fields["composition"] or {}).items()
        }
    return entry


def _merge_reaction(out: dict, name: str, fields: dict, inherited: dict, errors: list) -> None:
    """Write one reaction's edits into the file's mapping ``out``: into its own
    entry for the reaction, made if it has none (an override of an inherited
    reaction, or a new reaction)."""
    reactions = out.get("reactions") or []
    out["reactions"] = reactions
    found = next((r for r in reactions if isinstance(r, dict) and r.get("name") == name), None)
    entry: dict = {"name": name} if found is None else found
    if found is None:
        reactions.append(entry)
    for key in set(fields) - set(REACTION_FIELDS):
        errors.append(_error(f"reactions.{name}", f"'{key}' is not a field an edit may set"))
    for key in ("description", "rate"):
        if key in fields:
            entry[key] = str(fields[key]).strip()
    if fields.get("stoichiometry"):
        stoich = dict(entry.get("stoichiometry") or {})
        for species, value in fields["stoichiometry"].items():
            stoich.pop(species, None)
            if value is not None:
                stoich[species] = _coefficient(value)
            elif species in inherited:
                # A derived file's stoichiometry merges onto its base's key by key;
                # ``null`` drops the base's coefficient.
                stoich[species] = None
        if stoich:
            entry["stoichiometry"] = stoich
        else:
            entry.pop("stoichiometry", None)
    local = entry.get("parameters") or {}
    for p, pfields in (fields.get("parameters") or {}).items():
        where = f"reactions.{name}.parameters.{p}"
        local[p] = {**(local.get(p) or {}), **_parameter_value(pfields, where, errors)}
        entry["parameters"] = local
    if set(entry) == {"name"}:  # an override left with nothing to override
        reactions.remove(entry)


def _blank_inherited(out: dict, names: list[str], base: _Base, errors: list) -> None:
    """Take the base's coefficients of species ``names`` out of its reactions.

    They are species the file's ``remove:`` block lists and the edits add again.
    Declared afresh, such a species keeps the coefficients the base gives that
    name, which the user never saw: each one the file gives no value of its own
    is written as ``null``."""
    own = {r["name"]: r.get("stoichiometry") or {} for r in out.get("reactions") or []}
    for reaction, inherited in base.reactions.items():
        blank = [s for s in names if s in inherited and s not in own.get(reaction, {})]
        if blank:
            _merge_reaction(
                out, reaction, {"stoichiometry": dict.fromkeys(blank)}, inherited, errors
            )


def _remove(out: dict, block: str, names: list[str], inherited) -> None:
    """Drop entries ``names`` from the file's list ``block`` (``reactions`` or
    ``species``): its own entries go, and one its base holds (one of
    ``inherited``) is listed in its ``remove:`` block."""
    names = list(names)
    if block in out:
        out[block] = [
            e for e in out.get(block) or [] if not (isinstance(e, dict) and e.get("name") in names)
        ]
    _list_removed(out, block, [n for n in names if n in inherited])


def _list_removed(out: dict, block: str, names: list[str]) -> None:
    """List ``names`` (entries the base holds) in the file's ``remove:`` block."""
    if names:
        remove = out.get("remove") or {}
        listed = list(remove.get(block) or [])
        remove[block] = listed + [n for n in names if n not in listed]
        out["remove"] = remove


def _remove_species(out: dict, names: list[str], inherited: list[str]) -> None:
    """Drop species ``names``, and every coefficient the file's own reactions
    give them (the loader drops those a base reaction gives a species the
    ``remove:`` block lists)."""
    _remove(out, "species", names, inherited)
    for reaction in out.get("reactions") or []:
        stoich = reaction.get("stoichiometry") if isinstance(reaction, dict) else None
        if isinstance(stoich, dict) and set(stoich) & set(names):
            kept = {k: v for k, v in stoich.items() if k not in names}
            if kept:
                reaction["stoichiometry"] = kept
            else:
                reaction.pop("stoichiometry")
    out["reactions"] = [
        r for r in out.get("reactions") or [] if not (isinstance(r, dict) and set(r) == {"name"})
    ]
    if not out["reactions"]:
        out.pop("reactions")


def _scope_errors(model: str, path, edits: dict) -> tuple[list[dict], list[str]]:
    """Edits that reach outside what the panel edits, and every edited expression's
    own problem (with its position); and the named expressions that go with the
    species the edits remove (:func:`_removal_effects`)."""
    ctx = _context(model, path)
    errors: list[dict] = []
    added = [p for p in edits.get("parameters") or {} if p not in ctx["parameters"]]
    for p in added:
        if not p.isidentifier():
            errors.append(_error(f"parameters.{p}", f"'{p}' cannot be a parameter's name"))
        elif "value" not in (edits["parameters"][p] or {}):
            errors.append(_error(f"parameters.{p}.value", "a new parameter needs a value"))
    removed = _removed(model, edits, ctx, errors)
    errors += _species_errors(model, path, edits, ctx)
    gone = _removed_species(model, edits, ctx, errors)
    effects, expressions = _removal_effects(model, path, edits, gone, removed)
    errors += effects
    new = list(edits.get("species") or {})
    ctx = {
        **ctx,
        "species": [*(s for s in ctx["species"] if s not in gone), *new],
        "added_species": new,
        "removed_species": gone,
    }
    for name, fields in (edits.get("reactions") or {}).items():
        where = f"reactions.{name}"
        if fields.get("new"):
            errors += _new_reaction_errors(model, name, fields, ctx)
        elif name not in ctx["local"]:
            errors.append(
                _error(where, f"{model} has no reaction '{name}'{did_you_mean(name, ctx['local'])}")
            )
            continue
        elif name in removed:
            errors.append(_error(where, f"'{name}' is removed by these edits"))
            continue
        for p in fields.get("parameters") or {}:
            if p not in ctx["local"].get(name, []):
                errors.append(
                    _error(f"{where}.parameters.{p}", f"'{name}' has no local parameter '{p}'")
                )
        errors += _expression_errors(model, path, name, fields, ctx, added)
    return errors, expressions


def _removed(model: str, edits: dict, ctx: dict, errors: list) -> list[str]:
    """The reactions ``edits`` removes, each checked to be one of the model's."""
    remove = edits.get("remove") or {}
    for key in set(remove) - {"reactions", "species"}:
        errors.append(_error(f"remove.{key}", "only reactions and species can be removed here"))
    names = [str(n) for n in remove.get("reactions") or []]
    for name in names:
        if name not in ctx["local"]:
            errors.append(
                _error(
                    f"reactions.{name}",
                    f"{model} has no reaction '{name}'{did_you_mean(name, ctx['local'])}",
                )
            )
    return names


def _removed_species(model: str, edits: dict, ctx: dict, errors: list) -> list[str]:
    """The species ``edits`` removes, each checked to be one of the model's."""
    names = [str(n) for n in (edits.get("remove") or {}).get("species") or []]
    for name in names:
        if name not in ctx["species"]:
            errors.append(
                _error(
                    f"species.{name}",
                    f"{model} has no species '{name}'{did_you_mean(name, ctx['species'])}",
                )
            )
    return [n for n in names if n in ctx["species"]]


def _species_errors(model: str, path, edits: dict, ctx: dict) -> list[dict]:
    """What stops each species ``edits`` adds: its name (one the model has), a
    field an edit may not set, its units and phase, its default concentration,
    and its composition (required, every content a number or an expression of
    parameters, when the model declares ``composition:``; refused otherwise)."""
    errors = []
    for name, fields in (edits.get("species") or {}).items():
        where = f"species.{name}"
        if not fields.get("new"):
            errors.append(_error(where, "only a new species can be given here"))
            continue
        refused = _species_name_error(model, name, ctx["species"])
        if refused:
            errors.append(_error(f"{where}.name", refused))
        for key in set(fields) - set(SPECIES_FIELDS):
            errors.append(_error(where, f"'{key}' is not a field an edit may set"))
        if not str(fields.get("units", "")).strip():
            errors.append(_error(f"{where}.units", "give the new species its units"))
        if fields.get("phase") not in PHASES:
            errors.append(_error(f"{where}.phase", f"choose its phase: {', '.join(PHASES)}"))
        text = str(fields.get("default_concentration", "")).strip()
        number = _finite_number(text) if text else 0.0
        if number is not None and number < 0:
            errors.append(
                _error(f"{where}.default_concentration", "a concentration cannot be negative")
            )
        errors += _composition_errors(model, path, where, fields.get("composition"), ctx)
    return errors


def _species_name_error(model: str, name: str, species) -> str | None:
    """Why ``name`` cannot name a species added to ``model``, whose species are
    ``species`` (``None`` when it can)."""
    if not name:
        return "name the new species"
    if not name.isidentifier():
        return (
            f"'{name}' cannot be a species' name: use letters, digits and _, "
            f"not starting with a digit"
        )
    if name in species:
        return f"{model} already has a species '{name}'"
    return None


def new_species(model: str, path=None, name: str = "") -> dict:
    """A species to add to ``model``, filled in as aquakin would read it.

    Parameters
    ----------
    model : str
        The model's name (a shipped model's, unless ``path`` is given).
    path : str or pathlib.Path, optional
        The model's YAML file (a project model).
    name : str
        The new species' name.

    Returns
    -------
    dict
        ``ok`` and ``error`` (why ``name`` cannot name a new species, else
        ``""``), and ``species``: ``name``, ``description`` (empty), ``phase``
        (the one aquakin reads from the name), ``units`` (those most of the
        model's species of that phase have, the first named on a tie; empty
        when it has none), ``default_concentration`` (``"0"``) and
        ``composition`` (an empty content for each element, ``None`` for a
        model without ``composition:``), every value as text.
    """
    name = str(name).strip()
    text, source, base_dir = _model_text(model, path)
    data = resolve_model_data(text, source, base_dir)
    ctx = _context(model, path)
    phase = phase_from_name(name)
    units = [
        d["units"]
        for d in _species_details(data, ctx["species"])
        if d["phase"] == phase and d["units"]
    ]
    error = _species_name_error(model, name, ctx["species"])
    return {
        "ok": error is None,
        "error": error or "",
        "species": {
            "name": name,
            "description": "",
            "units": max(units, key=units.count) if units else "",
            "phase": phase,
            "default_concentration": "0",
            "composition": None if ctx["elements"] is None else dict.fromkeys(ctx["elements"], ""),
        },
    }


def _composition_errors(model: str, path, where: str, composition, ctx: dict) -> list[dict]:
    """The problems of a new species' composition (see :func:`_species_errors`)."""
    if ctx["elements"] is None:
        if composition:
            return [
                _error(
                    f"{where}.composition",
                    f"{model} declares no composition, so its species take none",
                )
            ]
        return []
    if composition is None:
        return [
            _error(
                f"{where}.composition",
                f"{model} declares a composition on every species: give the new species "
                f"its contents ({', '.join(ctx['elements'])}), or none",
            )
        ]
    errors = []
    for element, value in composition.items():
        found = check_expression(value, model=model, path=path, kind="composition")
        if not found["ok"]:
            errors.append(
                _error(f"{where}.composition.{element}", found["error"], found["position"])
            )
    return errors


def _removal_effects(
    model: str, path, edits: dict, gone: list[str], removed: list[str]
) -> tuple[list[dict], list[str]]:
    """``(problems, named expressions dropped)`` of removing species ``gone``.

    A named expression that uses one goes with it when nothing left uses it
    (no rate of a reaction the edits keep, nor another expression that stays);
    one still used, and a kept rate that uses one, is a problem. An edited rate
    is not looked at here: its own check reports it.
    """
    if not gone:
        return [], []
    text, source, base_dir = _model_text(model, path)
    data = resolve_model_data(text, source, base_dir)
    edits_reactions = edits.get("reactions") or {}
    rates = {
        r["name"]: str(edits_reactions.get(r["name"], {}).get("rate", r.get("rate", "")))
        for r in data.get("reactions") or []
        if isinstance(r, dict) and r.get("name") not in removed
    }
    rates.update({n: str(f.get("rate", "")) for n, f in edits_reactions.items() if f.get("new")})
    named = {n: _names(e) for n, e in (data.get("expressions") or {}).items()}
    naming = {n for n, (species, _) in named.items() if set(species) & set(gone)}
    needed: set[str] = set()
    todo = [p for rate in rates.values() for p in _names(rate)[1] if p in named]
    while todo:
        n = todo.pop()
        if n not in needed:
            needed.add(n)
            todo += [p for p in named[n][1] if p in named]
    errors = []
    for n in sorted(naming & needed):
        species = ", ".join(sorted(set(named[n][0]) & set(gone)))
        errors.append(
            _error(
                f"expressions.{n}",
                f"named expression '{n}' uses {species}, which these edits remove, and a "
                f"rate still uses it",
            )
        )
    for reaction, rate in rates.items():
        if reaction in edits_reactions and "rate" in edits_reactions[reaction]:
            continue
        for species in sorted(set(_names(rate)[0]) & set(gone)):
            errors.append(
                _error(
                    f"reactions.{reaction}.rate",
                    f"the rate of '{reaction}' uses '{species}', which these edits remove",
                )
            )
    return errors, sorted(naming - needed)


def _names(expression) -> tuple[set[str], set[str]]:
    """``(species, parameter-like names)`` an expression uses; none when it does
    not read (the model as it is reads it, so an edit's own check reports that)."""
    try:
        ast = parse_rate_expression(str(expression))
    except ParseError:
        return set(), set()
    return set(ast.species()), set(ast.param_names())


def _new_reaction_errors(model: str, name: str, fields: dict, ctx: dict) -> list:
    """What stops ``name`` from being added as a new reaction: its name (one the
    model has), a missing coefficient, or local parameters (a new reaction uses
    the model's)."""
    where = f"reactions.{name}"
    errors = []
    if not name:
        errors.append(_error(f"{where}.name", "name the new reaction"))
    elif not name.isidentifier():
        errors.append(
            _error(
                f"{where}.name",
                f"'{name}' cannot be a reaction's name: use letters, digits and _, "
                f"not starting with a digit",
            )
        )
    elif name in ctx["local"]:
        errors.append(_error(f"{where}.name", f"{model} already has a reaction '{name}'"))
    if not any(v is not None for v in (fields.get("stoichiometry") or {}).values()):
        errors.append(
            _error(f"{where}.stoichiometry", "give the new reaction at least one coefficient")
        )
    if fields.get("parameters"):
        errors.append(
            _error(
                f"{where}.parameters",
                "a new reaction has no parameters of its own; add model-level parameters",
            )
        )
    return errors


def _expression_errors(
    model: str, path, name: str, fields: dict, ctx: dict, added: list[str]
) -> list[dict]:
    """The problems of a reaction's edited rate and coefficients: each
    coefficient's species, then each expression as :func:`check_expression`
    reads it. A new reaction's rate is checked even when it is not given."""
    where = f"reactions.{name}"
    errors = []
    checks = []
    if "rate" in fields or fields.get("new"):
        checks.append(("rate", fields.get("rate", ""), "rate"))
    for species, value in (fields.get("stoichiometry") or {}).items():
        if species in ctx["removed_species"]:
            errors.append(
                _error(f"{where}.stoichiometry.{species}", f"'{species}' is removed by these edits")
            )
        elif species not in ctx["species"]:
            errors.append(
                _error(
                    f"{where}.stoichiometry.{species}",
                    f"'{species}' is not a species of {model}."
                    f"{did_you_mean(species, ctx['species'])}",
                )
            )
        elif value is not None:
            checks.append((f"stoichiometry.{species}", value, "stoichiometry"))
    for key, text, kind in checks:
        found = check_expression(
            text,
            model=model,
            path=path,
            kind=kind,
            reaction=name,
            parameters=added,
            species=ctx["added_species"],
            removed_species=ctx["removed_species"],
        )
        if not found["ok"]:
            errors.append(_error(f"{where}.{key}", found["error"], found["position"]))
    return errors


def _edited_text(
    model: str, path, edits: dict, name: str, errors: list, expressions: list[str]
) -> str:
    """The YAML of the model file that holds ``edits``: the project file with them
    written in, or for a shipped model a new file named ``name`` that extends it."""
    if path is None:
        data: dict = {"model": {"name": name, "extends": model}}
    else:
        data = parse_model_yaml(read_yaml_text(path))
    merged = _merge_edits(data, edits, errors, _inheritance(model, path), expressions)
    return dump_yaml(merged)


def _edit_errors(model: str, path, edits: dict, name: str, dest: Path) -> tuple[str, list]:
    """``(file text, problems)`` for ``edits``: the text is meaningful only without problems."""
    errors, expressions = _scope_errors(model, path, edits)
    text = _edited_text(model, path, edits, name, errors, expressions)
    if not errors:
        errors = _load_errors(text, str(dest), dest.parent)
    return text, errors


def check_model_edits(model: str, path=None, edits=None) -> dict:
    """Check a set of edits by loading and compiling the model they make.

    The edits are written into the model's YAML exactly as a save would write
    them (into the project file, or into a new file extending a shipped model),
    and that text is loaded through the loader and compiled.

    Parameters
    ----------
    model : str
        The model's name.
    path : str or pathlib.Path, optional
        The model's file (a project model); ``None`` for a shipped model.
    edits : dict
        The edit set (see the module docstring).

    Returns
    -------
    dict
        ``ok``, and ``errors``: ``{"field", "error", "position"}`` per
        problem, ``field`` a dotted path (``reactions.<name>.rate``,
        ``parameters.<name>.value``, or ``model`` for the model as a whole) and
        ``position`` an expression's character offset, or ``None``.
    """
    name = model if path is not None else f"{model}_edited"
    dest = Path(path) if path is not None else Path("models") / f"{name}.yaml"
    _, errors = _edit_errors(model, path, edits or {}, name, dest)
    return {"ok": not errors, "errors": errors}


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def has_comments(text: str) -> bool:
    """Whether YAML ``text`` holds a comment, which writing it back loses.

    A ``#`` is a comment where YAML reads one: outside every scalar (a quoted
    or plain value, or a key) and at the start of a line or after a space.

    Parameters
    ----------
    text : str
        The YAML.

    Returns
    -------
    bool
    """
    scalars = [
        (t.start_mark.index, t.end_mark.index)
        for t in yaml.scan(text)
        if isinstance(t, yaml.ScalarToken)
    ]
    return any(
        (i == 0 or text[i - 1] in " \t\n") and not any(a <= i < b for a, b in scalars)
        for i, c in enumerate(text)
        if c == "#"
    )


def _switched(spec: dict, old: str, new: str) -> tuple[dict, list[str]]:
    """``spec`` with every unit's model (and reagent model) ``old`` named ``new``
    and ``old`` no longer listed, and the units that use it."""
    spec = copy.deepcopy(spec)
    used = []
    for uid, entry in (spec.get("units") or {}).items():
        reagent = entry.get("reagent") if isinstance(entry.get("reagent"), dict) else {}
        if old not in (entry.get("model"), reagent.get("model")):
            continue
        used.append(uid)
        if entry.get("model") == old:
            entry["model"] = new
        if reagent.get("model") == old:
            reagent["model"] = new
    if old != new:
        (spec.get("models") or {}).pop(old, None)  # no unit uses it now
    return spec, used


def save_model_edits(
    spec: dict,
    path,
    *,
    model: str,
    edits: dict,
    name: str | None = None,
    sha256: str | None = None,
    base_dir=None,
    dry_run: bool = False,
) -> dict:
    """Write a model's edits and the flowsheet that names it, together.

    A project model (inside the flowsheet's folder) is edited in place. A
    shipped model is never edited: the edits become ``models/<name>.yaml``,
    which ``extends:`` it, and every unit that used the shipped model uses the
    new one. The edited model is loaded and compiled first, and every write is
    checked, so nothing is written unless all of it can be; the flowsheet is
    then written with :func:`~aquakin.plant.spec.write_spec` (the model's new
    sha256 recorded), and the model file is put back as it was if that fails.
    An edited value of a parameter that the flowsheet has its own value for, or
    that its published parameter set gives, is written to the flowsheet's own
    values too (``parameters`` on its ``models:`` entry), which go on top of
    both, so the plant runs the edit.

    Every place the flowsheet names a species the edits remove, or is affected
    by one they add, is reported (:mod:`aquakin.plant.species_references`): a
    value only for that species is left out of the flowsheet written, an added
    particulate joins the solids of the clarifiers on the model, and a
    reference whose meaning would break refuses the save. So does a model of
    the project that extends the edited one and would no longer load
    (:mod:`aquakin.plant.derived_models`). To report and be
    refused by references found elsewhere too (a project's studies), plan the
    save with :func:`plan_model_save`, add them to its ``references`` and write
    it with :func:`write_model_save`.

    Parameters
    ----------
    spec : dict
        The flowsheet as the front end holds it.
    path : str or pathlib.Path
        The flowsheet's file.
    model : str
        The model edited (one of ``spec``'s models, or a shipped model).
    edits : dict
        The edit set (see the module docstring).
    name : str, optional
        The new model's name, required for a shipped model.
    sha256 : str, optional
        The project model file's sha256 when it was read for editing: a file
        changed since is refused rather than overwritten.
    base_dir : str or pathlib.Path, optional
        Where ``spec``'s relative paths point from (default: ``path``'s folder).
    dry_run : bool
        Check everything and say what would be written, writing nothing. A dry
        run reports the references and is not refused for them.

    Returns
    -------
    dict
        ``model`` (the edited model's name), ``model_file`` (its file),
        ``units`` (the units that use it), ``warning`` (what rewriting a
        project model's file loses: its comments; ``None`` when nothing is)
        ``references`` (``path``, ``species``, ``action`` and ``message`` of
        each, see :func:`~aquakin.plant.species_references.species_references`)
        and ``spec`` (the flowsheet as written; ``None`` on a dry run).

    Raises
    ------
    ModelEditError
        If the edits do not make a valid model, or not one the flowsheet can load
        with its parameter set, or if they give a parameter a unit its value in
        that set cannot be converted to.
    SpeciesReferenceError
        If a reference blocks the save (never on a dry run).
    SpecError
        If the new name is taken or not a name, the model file lies outside
        the project or changed on disk, or a file would overwrite another.
    """
    plan = plan_model_save(
        spec, path, model=model, edits=edits, name=name, sha256=sha256, base_dir=base_dir
    )
    return write_model_save(plan, dry_run=dry_run)


@dataclass
class ModelSave:
    """A save of a model's edits with its flowsheet, planned and checked by
    :func:`plan_model_save` and written by :func:`write_model_save`.

    Attributes
    ----------
    spec : dict
        The flowsheet as the front end holds it.
    path : pathlib.Path
        The flowsheet's file.
    base_dir : pathlib.Path
        Where ``spec``'s relative paths point from.
    model : str
        The model edited.
    name : str
        The model as saved (a project model's own name, or the new model's).
    dest : pathlib.Path
        The model file written.
    writes : list
        The planned writes (:func:`~aquakin.plant.spec._check_writes`'s form).
    parameters : dict or None
        The plant's defaults for the model, which follow it to its new name,
        with the edited value of each parameter an edit gives one, and of each
        its parameter set gives.
    parameter_set : str or None
        The published parameter set the flowsheet loads the model with, which
        follows it likewise: the edited model extends the one it was for.
    warning : str or None
        What the save loses: a project model's comments.
    references : list of dict
        Where the flowsheet names a species the edits add or remove
        (:func:`~aquakin.plant.species_references.species_references`), and
        where the edits break a model that extends the edited one
        (:func:`~aquakin.plant.derived_models.derived_references`); a
        caller adds those it finds elsewhere (the project's studies) before
        writing, and a ``"block"`` among them refuses the write.
    derived : list of DerivedModel
        The project's models that extend the edited one, with the species each
        loses.
    """

    spec: dict
    path: Path
    base_dir: Path
    model: str
    name: str
    dest: Path
    writes: list
    parameters: dict | None
    parameter_set: str | None
    warning: str | None
    references: list[dict]
    derived: list[DerivedModel]


def plan_model_save(
    spec: dict,
    path,
    *,
    model: str,
    edits: dict,
    name: str | None = None,
    sha256: str | None = None,
    base_dir=None,
    model_files=(),
) -> ModelSave:
    """Check a save of a model's edits with the flowsheet that names it, and
    plan it, writing nothing (see :func:`save_model_edits` for the arguments
    and the refusals; each refusal is raised here, but a blocking reference,
    which :func:`write_model_save` refuses).

    ``model_files`` are more files to look for models that extend the edited one
    in, beside the flowsheet's own and those in ``models/``: those the project's
    reactor studies read.

    Returns
    -------
    ModelSave
    """
    path = Path(path)
    folder = path.parent
    base = Path(base_dir) if base_dir is not None else folder
    ref: dict = (spec.get("models") or {}).get(model) or {"source": "shipped"}
    if ref.get("source", "shipped") == "shipped":
        if not name:
            raise SpecError(f"give the model made from the shipped '{model}' a name")
        _check_identifier_or_error("model name", name)
        if name in _shipped_names():
            raise SpecError(f"'{name}' is the name of a shipped model; choose another name")
        dest = (folder / "models" / f"{name}.yaml").resolve()
        listed = (spec.get("models") or {}).get(name)
        if listed is not None and _located(listed["source"], base, name).resolve() != dest:
            raise SpecError(
                f"the flowsheet already has a model named '{name}'; choose another name"
            )
        model_path, original = None, None
    else:
        src = _located(ref["source"], base, f"models.{model}").resolve()
        copies: list = []
        _plan_model(model, src, folder, copies)
        if copies:
            raise SpecError(
                f"model '{model}' is read from {src}, outside the flowsheet's folder; save "
                f"the flowsheet first, which copies it into the project"
            )
        if sha256 is not None and _file_digest(src) != sha256:
            raise SpecError(
                f"{src} has changed on disk since it was opened for editing; open the model "
                f"again to edit what it holds now"
            )
        name, dest, model_path, original = model, src, src, src
    pset = ref.get("parameter_set")
    text, errors = _edit_errors(model, model_path, edits, name, dest)
    if not errors and pset is not None:
        given = edits.get("parameters") or {}
        new_units = [n for n, fields in given.items() if "units" in fields]
        errors = parameter_set_errors(text, str(dest), dest.parent, pset, new_units)
    if errors:
        raise ModelEditError(errors)
    content = text.encode()
    writes = [(dest, content, f"model '{name}'", original)]
    _check_writes(writes)
    remove = edits.get("remove") or {}
    added = edits.get("species") or {}
    solids = [sp for sp, fields in added.items() if fields["phase"] == "particulate"]
    references = species_references(
        spec,
        model,
        removed=remove.get("species") or [],
        added=list(added),
        added_solids=_solid_factors(
            _compiled_text(text, str(dest), dest.parent)[0] if solids else None, solids
        ),
        compiled=_compiled(model, model_path) if remove.get("species") else None,
        base_dir=base,
    )
    derived = (
        [] if original is None else derived_models(spec, original, text, folder, base, model_files)
    )
    references += derived_references(spec, derived, folder, base)
    warning = None
    if original is not None and has_comments(read_yaml_text(original)):
        shown = _within(original, folder) or original
        warning = f"Comments in {shown.as_posix()} will not be kept when it is saved."
    own = ref.get("parameters") or {}
    values = _edited_values(edits)
    given = _values_a_set_gives(model, model_path, [n for n in values if n not in own], pset)
    edited = {n: value for n, value in values.items() if n in own or n in given}
    return ModelSave(
        spec,
        path,
        base,
        model,
        name,
        dest,
        writes,
        {**own, **edited} or None,
        pset,
        warning,
        references,
        derived,
    )


def _edited_values(edits: dict) -> dict[str, float]:
    """The parameter values a checked edit set gives, by the parameter's name in
    the compiled model (``reaction.name`` for a reaction's own)."""
    blocks = {"": edits.get("parameters") or {}} | {
        f"{name}.": (fields or {}).get("parameters") or {}
        for name, fields in (edits.get("reactions") or {}).items()
    }
    return {
        prefix + name: float(str(fields["value"]).strip())
        for prefix, block in blocks.items()
        for name, fields in block.items()
        if "value" in fields
    }


def _values_a_set_gives(model: str, path, edited: list[str], pset: str | None) -> list[str]:
    """The parameters of ``edited`` that the published set ``pset`` gives a value,
    which would replace the one in the model's file."""
    if pset is None or not edited:
        return []
    loaded = load_with_set(model, path, pset)
    assert loaded.parameter_set is not None, "it was loaded with one"
    return [name for name in edited if name in loaded.parameter_set.values]


def write_model_save(plan: ModelSave, dry_run: bool = False) -> dict:
    """Write a planned save: the model file, then the flowsheet with every
    value its references drop left out and every solid they add in, its units switched to the saved model
    (see :func:`save_model_edits` for the result).

    Raises
    ------
    SpeciesReferenceError
        If a reference blocks the save (never on a dry run).
    """
    references = plan.references
    new_spec, units = _switched(drop_references(plan.spec, references), plan.model, plan.name)
    new_spec.setdefault("models", {})[plan.name] = {"source": str(plan.dest)}
    if plan.parameters:  # the plant's defaults for the model follow it
        new_spec["models"][plan.name]["parameters"] = plan.parameters
    if plan.parameter_set is not None:
        new_spec["models"][plan.name]["parameter_set"] = plan.parameter_set
    out = {
        "model": plan.name,
        "model_file": str(plan.dest),
        "units": units,
        "warning": plan.warning,
        "references": references,
        "spec": None,
    }
    if dry_run:
        return out
    if any(r["action"] == "block" for r in references):
        raise SpeciesReferenceError(references)
    dest, path, base, writes = plan.dest, plan.path, plan.base_dir, plan.writes
    previous = dest.read_bytes() if dest.exists() else None
    _do_writes(writes)
    try:
        out["spec"] = write_spec(new_spec, path, base_dir=base)
    except BaseException:
        if previous is None:
            dest.unlink()
        else:
            dest.write_bytes(previous)
        raise
    return out
