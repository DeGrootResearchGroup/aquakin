"""The model panel's draft, held as plain data: no page, no worker.

The panel shows a model's species (``units``, ``phase``,
``default_concentration``, ``description`` and ``composition``), its reactions
(each ``rate`` and its stoichiometry) and its parameters (``value``, ``units``,
``description``) as the worker's ``model_document`` gives them, every value as
text. The page edits a copy of
that, the **draft**, and sends it whole; :func:`edits` turns it into the edit
set aquakin checks and writes (``aquakin.plant.model_edit``), holding only what
changed. Nothing here reads an expression or a number: a value goes to aquakin
as it was typed.

Each reaction of the draft holds an entry for every species of the model, so
the page can show it as a row of the Petersen matrix: first those the
reaction names (``listed``), in its order, then the rest in the model's, their
``value`` empty. A value typed into an empty entry adds a coefficient, and
emptying one removes it. A reaction the page adds is marked ``new``; one it
removes is no longer in the draft. Species likewise: a new one, filled in by
the worker's ``new_species``, is marked ``new`` and gives every reaction an
empty entry for it; a removed one leaves the draft with every reaction's entry
for it (aquakin drops its coefficients).

Each edited value has a **field**, the dotted path aquakin names it by in an
error: ``reactions.<reaction>.rate``, ``reactions.<reaction>.stoichiometry.<species>``,
``parameters.<name>.<field>``, ``reactions.<reaction>.parameters.<name>.<field>``,
``species.<species>.<field>`` and ``species.<species>.composition.<element>``.
"""

from __future__ import annotations

import copy
import itertools
import re
from collections.abc import Container

#: The parameter fields the panel edits, in the order it shows them.
PARAMETER_FIELDS = ("value", "units", "description")

#: A new species' fields given as text, in the order the panel shows them.
SPECIES_FIELDS = ("units", "phase", "default_concentration", "description")


def draft_of(document: dict) -> dict:
    """The draft the page edits, from the worker's ``model_document``."""
    return {
        "reactions": [
            {
                "name": r["name"],
                "description": r["description"],
                "rate": r["rate"],
                "stoichiometry": _entries(r["stoichiometry"], document["species"]),
                "new": False,
            }
            for r in document["reactions"]
        ],
        "parameters": [{**p, "new": False} for p in document["parameters"]],
        "species": [{**d, "new": False} for d in document["species_details"]],
    }


def _entries(stoichiometry: list[dict], species: list[str]) -> list[dict]:
    """A reaction's coefficients, one entry per species of the model: those it
    names first (``listed``), then the others, empty."""
    named = [e["species"] for e in stoichiometry]
    return [
        {"species": e["species"], "value": e["value"], "listed": True} for e in stoichiometry
    ] + [{"species": s, "value": "", "listed": False} for s in species if s not in named]


def add_reaction(draft: dict, species: list[str]) -> dict:
    """The draft with a new reaction at the end: no name, rate or coefficient
    yet, an empty entry for each of ``species`` (the model's)."""
    out = copy.deepcopy(draft)
    out["reactions"].append(
        {
            "name": "",
            "description": "",
            "rate": "",
            "stoichiometry": [{"species": s, "value": "", "listed": False} for s in species],
            "new": True,
        }
    )
    return out


def remove_reaction(draft: dict, index: int) -> dict:
    """The draft without its reaction ``index``, nor that reaction's own
    parameters (which go with it)."""
    out = copy.deepcopy(draft)
    gone = out["reactions"].pop(index)
    if not gone.get("new"):
        out["parameters"] = [p for p in out["parameters"] if p["reaction"] != gone["name"]]
    return out


def add_species(draft: dict, entry: dict) -> dict:
    """The draft with new species ``entry`` (as ``new_species`` fills it in)
    at the end, and an empty entry for it in each reaction."""
    out = copy.deepcopy(draft)
    out["species"].append({**entry, "new": True})
    for r in out["reactions"]:
        r["stoichiometry"].append({"species": entry["name"], "value": "", "listed": False})
    return out


def remove_species(draft: dict, name: str) -> dict:
    """The draft without species ``name``, nor any reaction's entry for it."""
    out = copy.deepcopy(draft)
    out["species"] = [d for d in out["species"] if d["name"] != name]
    for r in out["reactions"]:
        r["stoichiometry"] = [e for e in r["stoichiometry"] if e["species"] != name]
    return out


def added_species(draft: dict) -> list[str]:
    """The names of the species the draft adds."""
    return [d["name"] for d in draft["species"] if d.get("new")]


def removed_species(document: dict, draft: dict) -> list[str]:
    """The names of the model's species the draft removes, in the model's order."""
    kept = {d["name"] for d in draft["species"]}
    return [s for s in document["species"] if s not in kept]


def parameter_key(row: dict) -> str:
    """The field prefix of a parameter row (``parameters.<name>`` or
    ``reactions.<reaction>.parameters.<name>``)."""
    name = str(row["name"]).strip()
    if row.get("reaction"):
        return f"reactions.{row['reaction']}.parameters.{name}"
    return f"parameters.{name}"


def _changed(before: str, after) -> bool:
    return str(after).strip() != str(before).strip()


def edits(document: dict, draft: dict) -> dict:
    """The edit set the draft makes of ``document``: only what changed.

    A new parameter row is given with every field written, even with its name
    or value left empty, a new reaction with its name and rate, and a new
    species with its units and phase, so aquakin names what is missing. A
    coefficient emptied is ``None`` (removed). A new species' composition holds
    the contents given (none given is ``{}``: it contains nothing).
    """
    out: dict = {}
    for d in draft["species"]:
        if d.get("new"):
            out.setdefault("species", {})[d["name"]] = _new_species(d)
    before = {r["name"]: r for r in document["reactions"]}
    kept = {r["name"] for r in draft["reactions"] if not r.get("new")}
    for r in draft["reactions"]:
        change = _new_reaction(r) if r.get("new") else _reaction_change(before[r["name"]], r)
        if change:
            out.setdefault("reactions", {})[_name(r)] = change
    removed = [r["name"] for r in document["reactions"] if r["name"] not in kept]
    if removed:
        out["remove"] = {"reactions": removed}
    gone = removed_species(document, draft)
    if gone:
        out.setdefault("remove", {})["species"] = gone
    params = {(p["reaction"], p["name"]): p for p in document["parameters"]}
    for p in draft["parameters"]:
        name = str(p["name"]).strip()
        if p.get("new"):
            fields = {k: str(p[k]).strip() for k in PARAMETER_FIELDS if str(p[k]).strip()}
            out.setdefault("parameters", {})[name] = fields
            continue
        if p["reaction"] in removed:
            continue  # it goes with its reaction
        old = params[(p["reaction"], name)]
        fields = {k: str(p[k]).strip() for k in PARAMETER_FIELDS if _changed(old[k], p[k])}
        if not fields:
            continue
        if p["reaction"]:
            reaction = out.setdefault("reactions", {}).setdefault(p["reaction"], {})
            reaction.setdefault("parameters", {})[name] = fields
        else:
            out.setdefault("parameters", {})[name] = fields
    return out


def _new_species(d: dict) -> dict:
    """A species the draft adds, as the edit set gives it."""
    change: dict = {"new": True}
    for key in SPECIES_FIELDS:
        if str(d[key]).strip() or key in ("units", "phase"):
            change[key] = str(d[key]).strip()
    if d["composition"] is not None:
        change["composition"] = {
            k: str(v).strip() for k, v in d["composition"].items() if str(v).strip()
        }
    return change


def _name(reaction: dict) -> str:
    return str(reaction["name"]).strip() if reaction.get("new") else reaction["name"]


def _new_reaction(r: dict) -> dict:
    """A reaction the draft adds, as the edit set gives it."""
    change: dict = {
        "new": True,
        "rate": str(r["rate"]).strip(),
        "stoichiometry": {
            e["species"]: str(e["value"]).strip()
            for e in r["stoichiometry"]
            if str(e["value"]).strip()
        },
    }
    if str(r["description"]).strip():
        change["description"] = str(r["description"]).strip()
    return change


def _reaction_change(old: dict, r: dict) -> dict:
    """What the draft changed of reaction ``old``: its rate, and each
    coefficient given (a new value) or emptied (``None``)."""
    change: dict = {}
    if _changed(old["rate"], r["rate"]):
        change["rate"] = str(r["rate"]).strip()
    old_stoich = {e["species"]: e["value"] for e in old["stoichiometry"]}
    stoich = {
        e["species"]: str(e["value"]).strip() or None
        for e in r["stoichiometry"]
        if _changed(old_stoich.get(e["species"], ""), e["value"])
    }
    if stoich:
        change["stoichiometry"] = stoich
    return change


def expressions(edits: dict) -> list[dict]:
    """Each edited expression, as a ``check_expression`` request: ``field``,
    ``expression``, ``kind`` and ``reaction``. A removed coefficient has none;
    a new species' content is one (no reaction)."""
    out = []
    for species, change in (edits.get("species") or {}).items():
        for element, value in (change.get("composition") or {}).items():
            out.append(
                {
                    "field": f"species.{species}.composition.{element}",
                    "expression": value,
                    "kind": "composition",
                    "reaction": None,
                }
            )
    for reaction, change in (edits.get("reactions") or {}).items():
        if "rate" in change:
            out.append(
                {
                    "field": f"reactions.{reaction}.rate",
                    "expression": change["rate"],
                    "kind": "rate",
                    "reaction": reaction,
                }
            )
        for species, value in (change.get("stoichiometry") or {}).items():
            if value is None:
                continue
            out.append(
                {
                    "field": f"reactions.{reaction}.stoichiometry.{species}",
                    "expression": value,
                    "kind": "stoichiometry",
                    "reaction": reaction,
                }
            )
    return out


def added(draft: dict) -> list[str]:
    """The names of the parameters the draft adds."""
    return [str(p["name"]).strip() for p in draft["parameters"] if p.get("new")]


def add_parameter(draft: dict, name: str) -> dict:
    """The draft with a new model-level parameter row named ``name``."""
    out = copy.deepcopy(draft)
    out["parameters"].append(
        {"name": name, "reaction": None, "value": "", "units": "", "description": "", "new": True}
    )
    return out


def pointer(text: str, position: int | None) -> str:
    """``text`` with a caret under character ``position`` (empty without one),
    shown in a fixed-width font under the field."""
    if position is None:
        return ""
    return f"{text}\n{' ' * position}^"


def uses(references: dict) -> str:
    """What an expression uses, in one line (``species SS, XB_H · parameters muH``)."""
    parts = [f"{what} {', '.join(names)}" for what, names in references.items() if names]
    return " · ".join(parts)


def page_keys(draft: dict) -> dict[str, str]:
    """The key the page shows each field's error under, by field: ``rate.<i>``
    for reaction ``i``'s rate, ``stoich.<i>.<j>`` for its ``j``-th coefficient,
    ``name.<i>`` for a new reaction's name (and anything about the reaction
    that has no field of its own) and ``param.<k>`` for parameter row ``k``
    (keyed by the row's own prefix, :func:`parameter_key`, which every one of
    its fields starts with). A new species' fields are ``species.<k>.<field>``
    for species row ``k``, its contents ``species.<k>.composition.<element>``
    and anything else about it ``species.<k>``."""
    keys = {}
    for k, d in enumerate(draft["species"]):
        if d.get("new"):
            where = f"species.{d['name']}"
            keys[where] = f"species.{k}"
            for key in (*SPECIES_FIELDS, "name", "composition"):
                keys[f"{where}.{key}"] = f"species.{k}.{key}"
            for element in d["composition"] or {}:
                keys[f"{where}.composition.{element}"] = f"species.{k}.composition.{element}"
    for i, r in enumerate(draft["reactions"]):
        name = _name(r)
        keys.setdefault(f"reactions.{name}.rate", f"rate.{i}")
        for j, e in enumerate(r["stoichiometry"]):
            keys.setdefault(f"reactions.{name}.stoichiometry.{e['species']}", f"stoich.{i}.{j}")
        if r.get("new"):
            keys.setdefault(f"reactions.{name}.name", f"name.{i}")
            keys.setdefault(f"reactions.{name}", f"name.{i}")
    for k, p in enumerate(draft["parameters"]):
        keys.setdefault(parameter_key(p), f"param.{k}")
    return keys


def draft_errors(draft: dict) -> dict[str, str]:
    """What is wrong with the draft before aquakin reads it, by page key: a new
    reaction given the name of another reaction of the draft (the edit set
    names reactions, so it cannot hold both)."""
    errors = {}
    seen: set[str] = set()
    for i, r in enumerate(draft["reactions"]):
        name = _name(r)
        if r.get("new") and name and name in seen:
            errors[f"name.{i}"] = f"another reaction is named '{name}'"
        seen.add(name)
    return errors


def field_errors(errors: list[dict], draft: dict) -> tuple[dict, list[str]]:
    """aquakin's errors split into those shown under a field of the draft
    (``{page key: message}``, see :func:`page_keys`) and those about the model
    as a whole, or about a field the draft does not show."""
    keys = page_keys(draft)
    shown: dict[str, str] = {}
    general: list[str] = []
    for e in errors:
        parts = e["field"].split(".")
        prefixes = (".".join(parts[:n]) for n in range(len(parts), 0, -1))
        key = next((keys[f] for f in prefixes if f in keys), None)
        if key is not None:
            shown.setdefault(key, e["error"])
        else:
            general.append(e["error"] if e["field"] == "model" else f"{e['field']}: {e['error']}")
    return shown, general


def proposed_name(model: str, flowsheet: str, taken: Container[str] = ()) -> str:
    """The name offered for a model made from shipped ``model`` in the
    flowsheet named ``flowsheet``: ``asm1_bsm1`` for ``asm1`` in ``BSM1``, or
    the first of ``asm1_bsm1_2``, ``asm1_bsm1_3``, ... that is not ``taken``."""
    tail = re.sub(r"[^0-9A-Za-z_]+", "_", flowsheet).strip("_").lower()
    name = f"{model}_{tail or 'edited'}"
    numbered = (f"{name}_{i}" for i in itertools.count(2))
    return name if name not in taken else next(n for n in numbered if n not in taken)
