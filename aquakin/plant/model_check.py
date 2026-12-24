"""Checking a whole kinetic model, for a front end or an assistant.

:func:`check_model` loads a model as the loader would and runs the model's own
audits on it, returning every finding as plain data. The editor's ``aquakin
serve`` worker and the assistant's ``check_model`` tool both call it, so the
two cannot disagree about a model. It reports, in order:

1. **load and compile errors**, by field, as the editor reports an edit's; a
   model that does not load is not audited further. One that does is audited
   as the loader builds it (the object a plant would use), so a model that
   ``extends:`` a shipped one uses that model's composition table;
2. the **unit audit** (:meth:`~aquakin.core.model.CompiledModel.check_units`),
   with the reactions the model acknowledges (``units_acknowledged:``) apart;
3. the **conservation audit**: every conserved quantity of the model's
   composition table (:func:`~aquakin.utils.balance.conservation_findings`,
   which counts the nitrogen and COD leaving as untracked N2 gas), with the
   imbalances the model acknowledges (``conservation_acknowledged:``) apart and
   an acknowledgement that covers no imbalance reported as a finding. A model
   with no composition is reported as not checked, never as passing.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from aquakin.plant.model_edit import _compiled, _model_text
from aquakin.plant.model_errors import _error, _load_errors
from aquakin.utils.balance import conservation_findings

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel

__all__ = ["check_model"]


def _unit_findings(model: CompiledModel) -> tuple[list[dict], list[dict]]:
    """``(findings, acknowledged)`` of the unit audit: each finding
    ``{reaction, location, detail, message}``, and per acknowledged reaction
    ``{reaction, reason, findings}``."""
    findings = [
        {
            "reaction": w.reaction,
            "location": w.location,
            "detail": w.detail,
            "message": f"{w.reaction}: {w.location}: {w.detail}",
        }
        for w in model.check_units()
    ]
    shown = {(f["reaction"], f["location"], f["detail"]) for f in findings}
    held: dict[str, list[str]] = defaultdict(list)
    for w in model.check_units(include_acknowledged=True):
        if (w.reaction, w.location, w.detail) not in shown:
            held[w.reaction].append(f"{w.location}: {w.detail}")
    acknowledged = [
        {"reaction": r, "reason": reason, "findings": held.get(r, [])}
        for r, reason in model.units_acknowledged.items()
    ]
    return findings, acknowledged


def _conservation(model: CompiledModel) -> dict:
    """The conservation audit: ``{checked, quantities, findings}``, or
    ``{checked: False, reason}`` for a model with no composition table."""
    composition = model.composition()
    if not composition:
        return {
            "checked": False,
            "reason": (
                "the model declares no composition (a `composition:` per species), "
                "and aquakin has no table for it, so conservation is not checked"
            ),
        }
    quantities = sorted({q for content in composition.values() for q in content})
    found, held, stale = conservation_findings(model, composition)
    findings = [
        {
            "reaction": r,
            "quantity": q,
            "imbalance": v,
            "message": f"{r}: {q} not conserved (imbalance {v:+.3g} per unit rate)",
        }
        for r, q, v in found
    ]
    findings += [
        {
            "reaction": a.reaction,
            "quantity": a.quantity,
            "imbalance": a.residual,
            "message": (
                f"{a.reaction}: conservation_acknowledged {a.quantity} acknowledges "
                f"nothing: remove it"
                + (
                    ""
                    if a.quantity in quantities
                    else f" (the model has no quantity {a.quantity!r})"
                )
            ),
        }
        for a in stale
    ]
    return {
        "checked": True,
        "quantities": quantities,
        "findings": findings,
        "acknowledged": [
            {
                "reaction": a.reaction,
                "quantity": a.quantity,
                "imbalance": a.residual,
                "reason": a.reason,
            }
            for a in held
        ],
    }


def check_model(model: str | None = None, path=None) -> dict:
    """Check a kinetic model: does it load, are its rates dimensionally
    consistent, and does each reaction conserve what the model's composition says.

    Parameters
    ----------
    model : str, optional
        A shipped model's name.
    path : str or pathlib.Path, optional
        The path of a model YAML file instead (a project's own model).

    Returns
    -------
    dict
        ``ok`` (the model loads and no audit found anything; a conservation
        audit that could not run does not count against it, see
        ``conservation.checked``) and ``errors``, the load and compile problems
        as ``{"field", "error", "position"}`` with ``field`` a dotted path such
        as ``reactions.<name>.rate``. A model that loads also has ``units``
        (``{"reaction", "location", "detail", "message"}`` per finding),
        ``units_acknowledged`` (``{"reaction", "reason", "findings"}`` per
        reaction whose ``units_acknowledged:`` holds its findings back) and
        ``conservation``: ``checked``, and either ``reason`` (why it was not)
        or the ``quantities`` balanced, the ``findings``, each
        ``{"reaction", "quantity", "imbalance", "message"}`` (the imbalance in
        the quantity's measure per unit of the reaction's rate; an
        acknowledgement that covers no imbalance is a finding too), and the
        ``acknowledged`` imbalances, each ``{"reaction", "quantity",
        "imbalance", "reason"}``, which do not count against ``ok``.

    Raises
    ------
    ValueError
        If neither or both of ``model`` and ``path`` are given.
    SpecError
        If the model file does not exist.
    FileNotFoundError
        If no shipped model has that name.

    Examples
    --------
    >>> check_model("asm2d")["ok"]
    True
    """
    if (model is None) == (path is None):
        raise ValueError("give either the name of a shipped model or the path of a model file")
    name = "" if model is None else model  # unread when a path is given
    text, source, base_dir = _model_text(name, path)
    try:
        errors = _load_errors(text, source, base_dir)
    except (ValueError, FileNotFoundError) as exc:  # YAML that does not parse, or a
        errors = [_error("model", str(exc))]  # base model extends: does not find
    if errors:
        return {"ok": False, "errors": errors}
    compiled = _compiled(name, path)
    units, acknowledged = _unit_findings(compiled)
    conservation = _conservation(compiled)
    return {
        "ok": not units and not conservation.get("findings"),
        "errors": [],
        "units": units,
        "units_acknowledged": acknowledged,
        "conservation": conservation,
    }
