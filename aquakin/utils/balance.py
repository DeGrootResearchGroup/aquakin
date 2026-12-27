"""Mass and electron (COD) conservation checks for reaction models.

A reaction conserves a quantity ``Q`` when the stoichiometry-weighted sum of the
per-species content of ``Q`` is zero::

    sum_species  stoich[reaction, species] * composition[species][Q]  ==  0

This catches stoichiometry errors that are otherwise easy to miss: a wrong
electron-acceptor coefficient (e.g. the O2 demand of sulfide oxidation, or the
nitrate demand of a nitrate-driven oxidation) breaks the **COD / electron**
balance, while a wrong product split breaks an **elemental** balance (S, N, P,
Fe).

``composition`` maps each species to a dict of its content per unit of the
species' own measure -- e.g. ``{"COD": 1.0}`` for an organic (g COD per g COD),
``{"COD": -1.0}`` for dissolved oxygen (oxygen is an electron acceptor, i.e.
negative COD), ``{"COD": -2.86, "N": 1.0}`` for nitrate-N (2.86 g COD accepted
per g N reduced to N2), ``{"COD": 2.0, "S": 1.0}`` for sulfide (2 g COD per g S),
and so on. Species absent from a model are ignored, so one composition table
can serve a family of related models.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from aquakin.core.introspect import DEFAULT_ATOL, DEFAULT_RTOL
from aquakin.utils.composition import canonical_content, nitrogen_forms

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

# species name -> {quantity name -> content per unit of the species' measure}
Composition = dict[str, dict[str, float]]


def _composition_matrix(
    model: CompiledModel, composition: Composition
) -> tuple[list[str], np.ndarray]:
    """(n_quantities, n_species) content matrix and the quantity-name list.

    Each row is :func:`~aquakin.utils.composition.canonical_content` (the grams
    of the quantity per unit of each species' declared concentration) over the
    model's reference scale (:func:`_reference_scale`), so a reaction's
    coefficients, which are in the species' own units, sum to its balance
    however the species are scaled (a biomass in ``kg_COD/m3`` holds 1000
    times the content of one in ``g_COD/m3``), and a model whose species share
    one scale (all in ``g/m3``, all in ``kg/m3``) reads its contents as
    written. The mass balance reads the contents through the same function.
    """
    quantities = sorted({q for c in composition.values() for q in c})
    reference = _reference_scale(model, composition)
    mat = np.zeros((len(quantities), model.n_species))
    for j, q in enumerate(quantities):
        row = canonical_content(model, q, composition)
        mat[j] = row if reference == 1.0 else row / reference
    return quantities, mat


def _reference_scale(model: CompiledModel, composition: Composition) -> float:
    """The smallest unit scale of the species ``composition`` gives a content:
    how many ``g/m3`` (or ``mol/m3``) one of its declared unit makes
    (:func:`~aquakin.utils.composition.canonical_content` over the content as
    written). The conservation audits read contents per that unit, so their
    residuals are in the model's own units when its species share one scale."""
    scales = [
        canonical_content(model, q, {sp: {q: 1.0}})[model.species_index[sp]]
        for sp, content in composition.items()
        if sp in model.species_index
        for q, value in content.items()
        if value
    ]
    return float(min(scales)) if scales else 1.0


def conservation_residuals(
    model: CompiledModel,
    composition: Composition,
    params: Any | None = None,
) -> tuple[list[str], list[str], np.ndarray]:
    """Per-reaction conservation residual for every quantity in ``composition``.

    Parameters
    ----------
    model : CompiledModel
        The compiled reaction model.
    composition : dict
        ``{species_name: {quantity: content_per_unit}}``.
    params : array-like, optional
        Parameter vector (string-expression stoichiometry is evaluated with it).
        Defaults to ``model.default_parameters()``.

    Returns
    -------
    reaction_names : list[str]
    quantities : list[str]
    residuals : np.ndarray
        Shape ``(n_reactions, n_quantities)``; entry ``[i, j]`` is the residual
        of quantity ``j`` in reaction ``i`` (zero means conserved).
    """
    p = model.default_parameters() if params is None else params
    stoich = np.asarray(model.compute_stoich(p))  # (n_rxn, n_species)
    quantities, comp_mat = _composition_matrix(model, composition)
    residuals = stoich @ comp_mat.T  # (n_rxn, n_quantities)
    return list(model.reaction_names), quantities, residuals


def _declared_forms(model: CompiledModel) -> dict[str, str]:
    """The model's declared ``nitrogen_form`` of each species; none without a table."""
    try:
        return nitrogen_forms(model)
    except KeyError:
        return {}


def tracked_nitrogen_gases(model: CompiledModel) -> list[str]:
    """The species a model declares as dissolved nitrogen gas (N2, N2O, NO).

    A model that tracks one carries the gas its denitrification produces as a
    state, so its nitrate reduced is balanced by that state and it gets no
    :func:`dinitrogen_credit`.

    Parameters
    ----------
    model : CompiledModel
        The model whose species' declared ``nitrogen_form`` is read.

    Returns
    -------
    list of str
        The species declared ``nitrogen_form: gas``, in model order; empty when
        the N2 its denitrification produces leaves untracked.
    """
    forms = _declared_forms(model)
    return [sp for sp in model.species if forms.get(sp) == "gas"]


def resolve_nitrate_species(model: CompiledModel, nitrate: str | None) -> str | None:
    """Return the nitrate species name to credit as denitrified N2 gas.

    Parameters
    ----------
    model : CompiledModel
        The model whose species are searched.
    nitrate : str or None
        An explicit species name, or None for the one species the model
        declares ``nitrogen_form: oxidized``.

    Returns
    -------
    str or None
        The nitrate species name, or None when the model declares no oxidized
        nitrogen (it has no denitrification to credit).

    Raises
    ------
    ValueError
        If ``nitrate`` is given but is not a species of ``model``, or is None
        and the model declares several oxidized nitrogen species (nitrate and
        nitrite), so which one N2 is reduced from is not declared.
    """
    sidx = model.species_index
    if nitrate is None:
        forms = _declared_forms(model)
        oxidized = [sp for sp in model.species if forms.get(sp) == "oxidized"]
        if len(oxidized) > 1:
            raise ValueError(
                f"model {model.name!r} declares several oxidized nitrogen species "
                f"{oxidized} and no nitrogen gas, so the nitrate reduced to untracked "
                f"N2 is not declared; pass nitrate= naming it, or declare the N2 the "
                f"model produces as a species with nitrogen_form: gas."
            )
        return oxidized[0] if oxidized else None
    if nitrate not in sidx:
        from aquakin.core.hints import did_you_mean

        raise ValueError(
            f"nitrate species {nitrate!r} is not a species of model "
            f"{model.name!r}.{did_you_mean(nitrate, sidx)} Pass nitrate=None to "
            f"take the species the model declares nitrogen_form: oxidized."
        )
    return nitrate


#: g COD accepted per g N when nitrate is reduced to N2: five electrons per N
#: atom, at 8 g O2 per 4 electrons, is 40/14. The COD the N2 leaving a model
#: that does not track it carries is the nitrate's COD plus this.
NITRATE_TO_DINITROGEN_COD = 40.0 / 14.0


def dinitrogen_credit(
    model: CompiledModel,
    composition: Composition,
    stoich: np.ndarray,
    quantities: list[str],
    *,
    nitrate: str | None = None,
    n_key: str = "N",
    cod_key: str = "COD",
) -> np.ndarray:
    """Per-reaction content of the untracked N2 that denitrification releases.

    In a model that does not track N2 (ASM1, WATS) nitrate consumed is reduced
    to N2 gas that leaves the balance. Each reaction releases the nitrogen of the
    nitrate it consumes, ``max(0, -stoich[:, nitrate])`` times nitrate's declared
    N content (1 for nitrate in g N, 14/62 in g NO3, 14 in mol; 1 where none is
    declared), and, where the composition gives nitrate a COD, that COD plus
    :data:`NITRATE_TO_DINITROGEN_COD` per g N (so ``-24/14`` g COD/g N when nitrate
    is ``-64/14``, counted from ammonia, and 0 when it is ``-40/14``, counted from
    N2). Where nitrate carries no COD (the lab-COD convention), neither does the
    N2. A model that tracks a nitrogen gas (:func:`tracked_nitrogen_gases`), or
    declares no nitrate species, gets no credit.

    Parameters
    ----------
    model : CompiledModel
        The model whose stoichiometry ``stoich`` is.
    composition : dict
        ``{species_name: {quantity: content_per_unit}}``.
    stoich : np.ndarray
        Shape ``(n_reactions, n_species)``, the evaluated stoichiometry.
    quantities : list[str]
        The quantities, in the order of the returned columns.
    nitrate : str, optional
        The nitrate species; None takes the species the
        model declares ``nitrogen_form: oxidized`` (:func:`resolve_nitrate_species`).
    n_key, cod_key : str
        The composition keys of nitrogen and COD.

    Returns
    -------
    np.ndarray
        Shape ``(n_reactions, len(quantities))``: the content of the N2 each
        reaction releases, to add to its stoichiometric residual.

    Raises
    ------
    ValueError
        If ``nitrate`` is given but is not a species of ``model``, or is None
        and the model declares several oxidized nitrogen species and no
        nitrogen gas (:func:`resolve_nitrate_species`).
    """
    credit = np.zeros((stoich.shape[0], len(quantities)))
    if tracked_nitrogen_gases(model):
        if nitrate is not None:
            resolve_nitrate_species(model, nitrate)  # an unknown name still raises
        return credit
    nitrate = resolve_nitrate_species(model, nitrate)
    if nitrate is None:
        return credit
    released = np.maximum(0.0, -stoich[:, model.species_index[nitrate]])
    nitrate_content = composition.get(nitrate, {})
    nitrogen = nitrate_content.get(n_key, 1.0)
    n2 = {n_key: nitrogen}
    if cod_key in nitrate_content:
        n2[cod_key] = nitrate_content[cod_key] + NITRATE_TO_DINITROGEN_COD * nitrogen
    # Per unit of the nitrate's declared concentration, as the residual reads
    # every content (:func:`_composition_matrix`).
    reference = _reference_scale(model, composition)
    per_unit = {
        q: canonical_content(model, q, {nitrate: n2})[model.species_index[nitrate]] / reference
        for q in n2
    }
    for j, q in enumerate(quantities):
        credit[:, j] = released * per_unit.get(q, 0.0)
    return credit


def nitrogen_residuals(
    model: CompiledModel,
    composition: Composition,
    *,
    params: Any | None = None,
    nitrate: str | None = None,
    n_key: str = "N",
) -> tuple[list[str], np.ndarray]:
    """Per-reaction nitrogen residual, accounting for denitrification N2 gas.

    Nitrogen oxidation/reduction is outside the COD continuity, so it needs its
    own balance. In models that do not track N2 (ASM1, WATS) nitrate is purely
    an electron acceptor that is reduced to N2 -- an untracked gas product -- so
    the nitrogen that leaves as N2 equals the nitrate consumed. A reaction
    therefore conserves nitrogen when its tracked-species N residual plus that
    gassed-off nitrate is zero::

        residual = (stoich . N_content)  +  max(0, -stoich[nitrate])

    A model that tracks N2 as a state (:func:`tracked_nitrogen_gases`; ASM2d,
    ASM3) already balances the nitrate reduced with the N2 produced, so it gets
    no credit: its residual is the plain stoichiometric N balance. The credit
    is :func:`dinitrogen_credit`, the one :func:`check_conservation` applies.

    This is exact for both nitrification (no nitrate consumed -> the tracked
    residual must itself be zero, verifying NH3 -> NO3) and denitrification (the
    consumed nitrate is added back as the N2 that left).

    ``nitrate`` names the nitrate species; the default None takes the species
    the model declares ``nitrogen_form: oxidized`` (see
    :func:`resolve_nitrate_species`). An explicit name the model does not
    declare raises ``ValueError``.

    Returns ``(reaction_names, residuals)``.
    """
    names, quantities, res, _ = _credited_residuals(model, composition, params, nitrate, n_key)
    if n_key not in quantities:
        return names, np.zeros(len(names))
    return names, res[:, quantities.index(n_key)]


def conservation_scale(
    stoich: np.ndarray, content: np.ndarray, credit: np.ndarray | None = None
) -> np.ndarray:
    """The size of each balance: its largest single term.

    Entry ``[i, q]`` is the largest ``|stoich[i, j] * content[q, j]|`` over the
    species ``j``, and the untracked-N2 ``credit[i, q]`` where given, since it
    is one more term of the same sum. A residual is compared against this, so
    the threshold scales with the reaction and with the units of the
    quantity's contents (kmol N per kg COD in ADM1, g N per g COD in ASM1).

    Parameters
    ----------
    stoich : np.ndarray
        Shape ``(n_reactions, n_species)``, the evaluated stoichiometry.
    content : np.ndarray
        Shape ``(n_quantities, n_species)``, each quantity's per-species content.
    credit : np.ndarray, optional
        Shape ``(n_reactions, n_quantities)``, the :func:`dinitrogen_credit`.

    Returns
    -------
    np.ndarray
        Shape ``(n_reactions, n_quantities)``.
    """
    terms = np.abs(stoich[:, None, :] * content[None, :, :])
    scale = terms.max(axis=2, initial=0.0)
    return scale if credit is None else np.maximum(scale, np.abs(credit))


def _thresholds(
    tol: float | None, rtol: float, atol: float, stacklevel: int = 3
) -> tuple[float, float]:
    """``(rtol, atol)``, with the deprecated ``tol`` taken as ``atol``."""
    if tol is None:
        return rtol, atol
    warnings.warn(
        "tol= is deprecated: it is now atol=, the absolute part of the threshold "
        f"atol + rtol * scale (rtol={rtol:g}). Pass atol=, and rtol=0 for the old "
        "absolute-only check.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
    return rtol, tol


def _exceeds(residual: float, scale: float, rtol: float, atol: float) -> bool:
    """Whether a residual is a finding: ``|residual| > atol + rtol * scale``."""
    return abs(residual) > atol + rtol * scale


class ConservationAcknowledgementWarning(UserWarning):
    """A reaction's ``conservation_acknowledged:`` entry acknowledges nothing.

    The reaction conserves the quantity it acknowledges an imbalance in (its
    residual is within the check's tolerance), or the composition table has no
    such quantity. Remove the entry, or correct the quantity's name, so the
    acknowledgement cannot hide a later error in that reaction.
    """


class Acknowledged(NamedTuple):
    """One ``conservation_acknowledged:`` entry, with the residual it covers."""

    reaction: str
    quantity: str
    residual: float
    reason: str


def conservation_findings(
    model: CompiledModel,
    composition: Composition,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    params: Any | None = None,
    quantities: list[str] | None = None,
    nitrate: str | None = None,
    include_acknowledged: bool = False,
) -> tuple[list[tuple[str, str, float]], list[Acknowledged], list[Acknowledged]]:
    """The conservation audit: its findings, and the model's acknowledgements.

    :func:`check_conservation` is this without the acknowledgements, warning
    of each stale one instead; a front end that reports them reads them here.

    Parameters
    ----------
    model : CompiledModel
        The model audited; its ``conservation_acknowledged`` entries are read.
    composition : dict
        ``{species_name: {quantity: content_per_unit}}``.
    rtol, atol : float, default 1e-3, 1e-12
        A residual is a finding when ``|residual| > atol + rtol * scale``,
        ``scale`` being the largest single term of its balance
        (:func:`conservation_scale`).
    params : array-like, optional
        Parameter vector; the defaults if omitted.
    quantities : list of str, optional
        Restrict the findings and acknowledgements to these quantities.
    nitrate : str, optional
        The nitrate species for the untracked-N2 credit
        (:func:`dinitrogen_credit`); None takes the one the model declares
        ``nitrogen_form: oxidized``.
    include_acknowledged : bool, default False
        Keep the acknowledged findings among the findings.

    Returns
    -------
    findings : list of tuple
        ``(reaction, quantity, residual)`` beyond the threshold.
    held : list of Acknowledged
        Acknowledged entries whose residual is beyond the threshold.
    stale : list of Acknowledged
        Acknowledged entries whose residual is within it, or whose quantity is
        not in ``composition`` (residual 0): entries to remove.

    Raises
    ------
    ValueError
        If ``nitrate`` is given but is not a species of ``model``.
    """
    names, all_q, res, scale = _credited_residuals(model, composition, params, nitrate)
    keep = set(quantities) if quantities is not None else set(all_q)
    row = {name: i for i, name in enumerate(names)}

    def residual(reaction: str, quantity: str) -> tuple[float, float] | None:
        if quantity not in all_q:
            return None
        i, j = row[reaction], all_q.index(quantity)
        return float(res[i, j]), float(scale[i, j])

    held, stale = _classify(model, residual, rtol, atol)
    held = [a for a in held if a.quantity in keep]
    # a quantity the composition lacks is stale whichever quantities are audited
    stale = [a for a in stale if a.quantity in keep or a.quantity not in all_q]
    hidden = set() if include_acknowledged else {(a.reaction, a.quantity) for a in held}
    findings = [
        (rxn, q, float(res[i, j]))
        for i, rxn in enumerate(names)
        for j, q in enumerate(all_q)
        if q in keep and _exceeds(res[i, j], scale[i, j], rtol, atol) and (rxn, q) not in hidden
    ]
    return findings, held, stale


def _classify(
    model: CompiledModel,
    residual: Callable[[str, str], tuple[float, float] | None],
    rtol: float,
    atol: float,
    only: str | None = None,
) -> tuple[list[Acknowledged], list[Acknowledged]]:
    """``(held, stale)`` of the model's acknowledgements (of quantity ``only``,
    if given): ``residual(reaction, quantity)`` gives ``(residual, scale)``,
    or None where the composition has no such quantity, which makes the entry
    stale. An entry is held when its residual is a finding (:func:`_exceeds`)."""
    held: list[Acknowledged] = []
    stale: list[Acknowledged] = []
    for reaction, entries in model.conservation_acknowledged.items():
        for quantity, reason in entries.items():
            if only is not None and quantity != only:
                continue
            found = residual(reaction, quantity)
            v = 0.0 if found is None else found[0]
            entry = Acknowledged(reaction, quantity, v, reason)
            held_now = found is not None and _exceeds(found[0], found[1], rtol, atol)
            (held if held_now else stale).append(entry)
    return held, stale


def _credited_residuals(
    model: CompiledModel,
    composition: Composition,
    params: Any | None,
    nitrate: str | None,
    n_key: str = "N",
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """:func:`conservation_residuals` plus the untracked-N2 credit, and the
    :func:`conservation_scale` of each balance, the credit counted as a term."""
    p = model.default_parameters() if params is None else params
    names, quantities, res = conservation_residuals(model, composition, p)
    stoich = np.asarray(model.compute_stoich(p))
    credit = dinitrogen_credit(model, composition, stoich, quantities, nitrate=nitrate, n_key=n_key)
    _, content = _composition_matrix(model, composition)
    return names, quantities, res + credit, conservation_scale(stoich, content, credit)


def _warn_stale(stale: list[Acknowledged], known: list[str]) -> None:
    """Warn of each stale acknowledgement; ``known`` are the table's quantities."""
    for a in stale:
        why = (
            f"the reaction conserves {a.quantity} (residual {a.residual:+.3g})"
            if a.quantity in known
            else f"the composition has no quantity {a.quantity!r} (it has {known})"
        )
        warnings.warn(
            f"{a.reaction}: conservation_acknowledged {a.quantity} acknowledges nothing: "
            f"{why}. Remove the entry, or correct the quantity's name.",
            ConservationAcknowledgementWarning,
            stacklevel=3,
        )


def check_nitrogen(
    model: CompiledModel,
    composition: Composition,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    params: Any | None = None,
    nitrate: str | None = None,
    n_key: str = "N",
    include_acknowledged: bool = False,
    tol: float | None = None,
) -> list[tuple[str, float]]:
    """Return nitrogen-balance violations ``(reaction, residual)``.

    The nitrogen column of :func:`check_conservation`'s audit: the
    stoichiometric N balance plus the untracked N2 denitrification releases
    (:func:`dinitrogen_credit`), reported when
    ``|residual| > atol + rtol * scale``, ``scale`` being the largest single
    term of the balance, the N2 credit included (:func:`conservation_scale`).

    A reaction whose ``conservation_acknowledged:`` names nitrogen (``n_key``)
    is left out unless ``include_acknowledged``; an acknowledgement of
    nitrogen the reaction does not need warns
    :class:`ConservationAcknowledgementWarning`.

    Parameters
    ----------
    model : CompiledModel
        The model audited.
    composition : dict
        ``{species_name: {quantity: content_per_unit}}``.
    rtol, atol : float, default 1e-3, 1e-12
        The relative and absolute parts of the threshold.
    params : array-like, optional
        Parameter vector; the defaults if omitted.
    nitrate : str, optional
        The nitrate species; None takes the one the model declares
        ``nitrogen_form: oxidized``.
    n_key : str, default "N"
        The composition's nitrogen quantity.
    include_acknowledged : bool, default False
        Also report a reaction that acknowledges nitrogen.
    tol : float, optional
        Deprecated: the former absolute threshold, now taken as ``atol``.

    Returns
    -------
    list of tuple
        ``(reaction, residual)`` per violation.

    Raises
    ------
    ValueError
        If ``nitrate`` is given but is not a species of ``model``.

    Warns
    -----
    DeprecationWarning
        If ``tol`` is given.
    """
    rtol, atol = _thresholds(tol, rtol, atol)
    names, quantities, res, scale = _credited_residuals(model, composition, params, nitrate, n_key)
    known = sorted({q for c in composition.values() for q in c})
    if n_key not in quantities:
        column = np.zeros((len(names), 2))
    else:
        j = quantities.index(n_key)
        column = np.stack([res[:, j], scale[:, j]], axis=1)

    def n_residual(reaction: str, quantity: str) -> tuple[float, float] | None:
        if quantity not in known:
            return None
        r, sc = column[names.index(reaction)]
        return float(r), float(sc)

    _, stale = _classify(model, n_residual, rtol, atol, only=n_key)
    _warn_stale(stale, known)
    hidden = (
        set()
        if include_acknowledged
        else {r for r, entries in model.conservation_acknowledged.items() if n_key in entries}
    )
    return [
        (names[i], float(column[i, 0]))
        for i in range(len(names))
        if _exceeds(column[i, 0], column[i, 1], rtol, atol) and names[i] not in hidden
    ]


def check_conservation(
    model: CompiledModel,
    composition: Composition,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    params: Any | None = None,
    quantities: list[str] | None = None,
    nitrate: str | None = None,
    include_acknowledged: bool = False,
    tol: float | None = None,
) -> list[tuple[str, str, float]]:
    """Return the list of conservation violations ``(reaction, quantity, residual)``.

    A reaction/quantity pair is reported when
    ``|residual| > atol + rtol * scale``, where ``scale`` is the largest single
    ``|coefficient * content|`` of that quantity in that reaction
    (:func:`conservation_scale`). The threshold is relative so that it means the
    same in every model, whatever the units of its contents: the default 0.1%
    tolerates the rounding of published coefficients (ASM1's 2.86 and 4.57 are
    about 0.03% off) and reports a real imbalance, even a small one in kmol per
    kg COD. ``atol`` keeps a balance whose terms are all zero from being
    reported for rounding. Restrict to specific ``quantities`` if desired.

    In a model that does not track N2, the N2 denitrification releases is
    counted as a product (:func:`dinitrogen_credit`), so the nitrogen and the
    COD it carries out of the balance are not reported. ``nitrate`` names the
    nitrate species; None takes the one the model declares oxidized, and a name the model does not
    declare raises ``ValueError``. :func:`conservation_residuals` stays the
    plain stoichiometric balance.

    A pair the model acknowledges (a reaction's ``conservation_acknowledged:``)
    is left out unless ``include_acknowledged``. An acknowledgement that covers
    no finding (the reaction conserves the quantity, or the composition has no
    such quantity) warns :class:`ConservationAcknowledgementWarning`
    (:func:`conservation_findings`).

    Parameters
    ----------
    model : CompiledModel
        The model audited.
    composition : dict
        ``{species_name: {quantity: content_per_unit}}``.
    rtol, atol : float, default 1e-3, 1e-12
        The relative and absolute parts of the threshold.
    params : array-like, optional
        Parameter vector; the defaults if omitted.
    quantities : list of str, optional
        Restrict to these quantities; all when None.
    nitrate : str, optional
        The nitrate species; None takes the one the model declares
        ``nitrogen_form: oxidized``.
    include_acknowledged : bool, default False
        Also report the pairs the model acknowledges.
    tol : float, optional
        Deprecated: the former absolute threshold, now taken as ``atol``.

    Returns
    -------
    list of tuple
        ``(reaction, quantity, residual)`` per violation.

    Warns
    -----
    DeprecationWarning
        If ``tol`` is given.
    """
    rtol, atol = _thresholds(tol, rtol, atol)
    findings, _, stale = conservation_findings(
        model,
        composition,
        rtol=rtol,
        atol=atol,
        params=params,
        quantities=quantities,
        nitrate=nitrate,
        include_acknowledged=include_acknowledged,
    )
    _warn_stale(stale, sorted({q for c in composition.values() for q in c}))
    return findings
