"""Declarative YAML model inheritance.

A model YAML may declare ``model.extends: <base>`` to inherit a base
model and then **add / modify / remove** pieces, instead of copying the whole
file. The base is resolved and parsed to a raw mapping, the derived mapping is
merged onto it (this module), and the merged whole is handed to the normal
Pydantic schema validation -- so a variant that differs by one parameter and a
rate expression is a few lines, and a fix to the base reaches every variant.

Merge semantics (applied to the raw mappings, before validation):

- ``remove:`` first drops named entries / keys from the base, so an entry both
  removed and declared in the derived file replaces the base's outright. A
  species it removes and the derived file does not declare again also loses
  its coefficient in every base reaction, after the merge
  (:func:`drop_removed_species`); a coefficient the derived file gives it
  itself is refused (:func:`refuse_own_removed_coefficients`).
- **named-list blocks** (``species``, ``conditions``, ``reactions``,
  ``populations``) are matched
  by ``name``: a derived entry's fields are deep-merged onto the base entry (so
  overriding just ``rate`` keeps the base ``stoichiometry``); a name absent from
  the base is appended in order. A reaction's ``stoichiometry`` merges species
  by species, and a species given as ``null`` is dropped from the reaction. A
  species' ``composition: {}`` replaces the base's: it carries none of the
  quantities.
- every other block (``model``, ``parameters``, ``expressions``,
  ``speciation``, ``positivity_limiter``, ``clip_negative_states`` ...) is
  deep-merged: nested mappings merge key-wise, scalars/lists in the derived
  mapping replace the base's.

The recursion and base-file resolution live in :mod:`aquakin.schema.loader`
(which knows about ``importlib.resources``); this module is pure dict surgery.
"""

from __future__ import annotations

# Blocks that are lists of ``{name: ..., ...}`` entries, merged by name.
NAMED_LIST_BLOCKS = ("species", "conditions", "reactions", "populations")
# Blocks a ``remove:`` mapping may target.
REMOVABLE_BLOCKS = (
    "species",
    "conditions",
    "reactions",
    "populations",
    "parameters",
    "expressions",
)


def pop_inheritance_keys(data: dict, source: str):
    """Extract and strip the inheritance directives from a raw model mapping.

    Returns ``(extends, remove)``. ``extends`` is read from ``model.extends``
    (canonical) or a top-level ``extends:`` (convenience); declaring both is an
    error. Both keys are removed from ``data`` so the remaining mapping is a
    plain model spec.
    """
    remove = data.pop("remove", None)
    top_extends = data.pop("extends", None)
    net = data.get("model")
    net_extends = net.pop("extends", None) if isinstance(net, dict) else None
    if top_extends is not None and net_extends is not None:
        raise ValueError(
            f"{source}: declare 'extends' once -- either top-level or under 'model:', not both."
        )
    return (net_extends if net_extends is not None else top_extends), remove


def _deep_merge(base, derived):
    """Recursively merge ``derived`` onto ``base``: mappings merge key-wise, any
    other value (scalar / list) in ``derived`` replaces the base value."""
    if isinstance(base, dict) and isinstance(derived, dict):
        out = dict(base)
        for key, val in derived.items():
            out[key] = _deep_merge(out[key], val) if key in out else val
        return out
    return derived


def _merge_named_list(base_list, derived_list, *, block: str, source: str):
    """Merge two ``[{name: ..., ...}]`` blocks by ``name`` (field-level).

    A name is merged only across the two lists: one repeated within the base
    list or within the derived list is refused, as it is in a file without
    ``extends:``, rather than deep-merged into a hybrid of its copies.
    """
    _refuse_repeated_names(base_list, block, f"{source} (base)")
    _refuse_repeated_names(derived_list, block, source)
    by_name: dict = {}
    order: list = []
    for entry in base_list or []:
        by_name[entry["name"]] = dict(entry)
        order.append(entry["name"])
    for entry in derived_list or []:
        name = entry["name"]
        if name in by_name:
            merged = _deep_merge(by_name[name], entry)
            if block == "reactions":
                merged = _drop_null_stoichiometry(by_name[name], entry, merged, source)
            elif block == "species" and entry.get("composition") == {}:
                merged["composition"] = {}
            by_name[name] = merged
        else:
            by_name[name] = dict(entry)
            order.append(name)
    return [by_name[name] for name in order]


def _drop_null_stoichiometry(base_entry: dict, entry: dict, merged: dict, source: str) -> dict:
    """``merged`` with each species the derived reaction sets to ``null`` taken
    out of its stoichiometry; a ``null`` species the base reaction lacks is refused."""
    derived = entry.get("stoichiometry")
    if not isinstance(derived, dict):
        return merged
    dropped = [sp for sp, coef in derived.items() if coef is None]
    if not dropped:
        return merged
    base = base_entry.get("stoichiometry") or {}
    absent = sorted(sp for sp in dropped if sp not in base)
    if absent:
        raise ValueError(
            f"{source}: reaction {entry['name']!r} sets {absent} to null, but the base "
            f"reaction's stoichiometry has no such species (null drops a base species)."
        )
    stoich = {sp: coef for sp, coef in merged["stoichiometry"].items() if sp not in dropped}
    return {**merged, "stoichiometry": stoich}


def _refuse_repeated_names(entries, block: str, source: str):
    """Raise if a name appears twice in one ``[{name: ..., ...}]`` list."""
    seen: set = set()
    for entry in entries or []:
        _require_named(entry, block, source)
        name = entry["name"]
        if name in seen:
            raise ValueError(f"{source}: '{block}' declares the name {name!r} more than once.")
        seen.add(name)


def _require_named(entry, block: str, source: str):
    if not isinstance(entry, dict) or "name" not in entry:
        raise ValueError(
            f"{source}: every '{block}' entry must be a mapping with a 'name' "
            f"to merge by; got {entry!r}."
        )


def merge_spec(base: dict, derived: dict, *, source: str) -> dict:
    """Merge a derived model mapping onto its base, returning a new mapping."""
    out = dict(base)
    for key, val in derived.items():
        if key in NAMED_LIST_BLOCKS:
            out[key] = _merge_named_list(out.get(key), val, block=key, source=source)
        elif isinstance(out.get(key), dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def apply_remove(data: dict, remove, source: str) -> dict:
    """Drop the named entries / keys listed in a ``remove:`` mapping from a base.

    The loader applies it to the base before merging the derived file onto it,
    so a name both removed and declared in the derived file is replaced, not lost.
    """
    if not isinstance(remove, dict):
        raise ValueError(
            f"{source}: 'remove:' must be a mapping of {list(REMOVABLE_BLOCKS)} to name lists."
        )
    unknown = set(remove) - set(REMOVABLE_BLOCKS)
    if unknown:
        raise ValueError(
            f"{source}: remove: unknown block(s) {sorted(unknown)};"
            f" valid blocks: {list(REMOVABLE_BLOCKS)}."
        )
    for block in NAMED_LIST_BLOCKS:
        names = set(remove.get(block) or [])
        if not names:
            continue
        # A base entry may legitimately lack a 'name' (malformed/partial); use
        # .get so it is simply un-targetable by remove: rather than a bare KeyError.
        present = {e["name"] for e in data.get(block, []) if isinstance(e, dict) and "name" in e}
        missing = names - present
        if missing:
            raise ValueError(
                f"{source}: remove.{block} names {sorted(missing)} are not in the base model."
            )
        data[block] = [
            e for e in data.get(block, []) if not (isinstance(e, dict) and e.get("name") in names)
        ]
    for block in ("parameters", "expressions"):
        block_map = data.get(block) or {}
        for name in remove.get(block) or []:
            if name not in block_map:
                raise ValueError(f"{source}: remove.{block} '{name}' is not in the base model.")
            del block_map[name]
    return data


def refuse_own_removed_coefficients(data: dict, remove, source: str) -> None:
    """Refuse a coefficient the derived file itself gives a species its
    ``remove:`` removes, in a reaction of its own or one it restates.

    Only the base's coefficients for a removed species are dropped
    (:func:`drop_removed_species`): one the derived file writes is input it
    meant, and dropping it would change the model silently. A species declared
    again under ``species:`` keeps its coefficients, and one written as
    ``null`` (the derived file taking it out of a base reaction) is accepted.

    Parameters
    ----------
    data : dict
        The derived file's mapping, before the merge.
    remove : dict or None
        Its ``remove:`` mapping, already checked by :func:`apply_remove`.
    source : str
        The derived file, named in the error.

    Raises
    ------
    ValueError
        Naming the reaction and the species, with the remedy.
    """
    removed = set((remove or {}).get("species") or [])
    declared = {e.get("name") for e in data.get("species") or [] if isinstance(e, dict)}
    gone = removed - declared
    for reaction in data.get("reactions") or []:
        stoich = reaction.get("stoichiometry") if isinstance(reaction, dict) else None
        if not isinstance(stoich, dict):
            continue
        named = sorted(k for k, v in stoich.items() if k in gone and v is not None)
        if named:
            raise ValueError(
                f"{source}: reaction '{reaction.get('name')}' gives a coefficient to "
                f"{', '.join(repr(k) for k in named)}, which remove: removes; declare "
                f"{'it' if len(named) == 1 else 'them'} again under species:, or leave "
                f"the coefficient out."
            )


def drop_removed_species(data: dict, remove) -> dict:
    """Drop from every reaction of a merged model the coefficients of the
    species ``remove:`` removed and the derived file did not declare again.

    The loader calls it after the merge, so a reaction the derived file
    overrides has already dropped what it set to ``null``, and a species
    declared afresh keeps the coefficients the reactions give it.

    Parameters
    ----------
    data : dict
        The merged model mapping; changed in place.
    remove : dict or None
        The derived file's ``remove:`` mapping, already checked by
        :func:`apply_remove`.

    Returns
    -------
    dict
        ``data``.
    """
    removed = set((remove or {}).get("species") or [])
    declared = {e.get("name") for e in data.get("species") or [] if isinstance(e, dict)}
    gone = removed - declared
    if not gone:
        return data
    for reaction in data.get("reactions") or []:
        stoich = reaction.get("stoichiometry") if isinstance(reaction, dict) else None
        if isinstance(stoich, dict):
            reaction["stoichiometry"] = {k: v for k, v in stoich.items() if k not in gone}
    return data
