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

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

# species name -> {quantity name -> content per unit of the species' measure}
Composition = dict[str, dict[str, float]]


def _composition_matrix(
    model: CompiledModel, composition: Composition
) -> tuple[list[str], np.ndarray]:
    """(n_quantities, n_species) content matrix and the quantity-name list."""
    quantities = sorted({q for c in composition.values() for q in c})
    sidx = model.species_index
    mat = np.zeros((len(quantities), len(sidx)))
    for j, q in enumerate(quantities):
        for sp, content in composition.items():
            if sp in sidx:
                mat[j, sidx[sp]] = content.get(q, 0.0)
    return quantities, mat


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


# Nitrate species names used by the shipped models, tried in order when the
# caller does not name the nitrate species explicitly.
NITRATE_SPECIES_NAMES = ("S_NO", "SNO", "S_NO3", "SNO3", "S_NOX", "SNOX")


# Dinitrogen species names used by the shipped models: a model that declares one
# tracks the N2 its denitrification produces.
DINITROGEN_SPECIES_NAMES = ("S_N2", "SN2", "N2")


def tracked_dinitrogen(model: CompiledModel) -> str | None:
    """The species a model tracks dinitrogen (N2) gas as, or None.

    Parameters
    ----------
    model : CompiledModel
        The model whose species are searched for one of
        :data:`DINITROGEN_SPECIES_NAMES`.

    Returns
    -------
    str or None
        The first of those names the model declares, or None when the N2 its
        denitrification produces leaves untracked.
    """
    return next((name for name in DINITROGEN_SPECIES_NAMES if name in model.species_index), None)


def resolve_nitrate_species(model: CompiledModel, nitrate: str | None) -> str | None:
    """Return the nitrate species name to credit as denitrified N2 gas.

    Parameters
    ----------
    model : CompiledModel
        The model whose species are searched.
    nitrate : str or None
        An explicit species name, or None to auto-detect the first of
        :data:`NITRATE_SPECIES_NAMES` the model declares.

    Returns
    -------
    str or None
        The nitrate species name, or None when auto-detection finds no nitrate
        species (the model has no denitrification to credit).

    Raises
    ------
    ValueError
        If ``nitrate`` is given but is not a species of ``model``.
    """
    sidx = model.species_index
    if nitrate is None:
        return next((name for name in NITRATE_SPECIES_NAMES if name in sidx), None)
    if nitrate not in sidx:
        from aquakin.core.hints import did_you_mean

        raise ValueError(
            f"nitrate species {nitrate!r} is not a species of model "
            f"{model.name!r}.{did_you_mean(nitrate, sidx)} Pass nitrate=None to "
            f"auto-detect it."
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
    to N2 gas that leaves the balance. Each reaction releases N2 equal to the
    nitrate it consumes, ``max(0, -stoich[:, nitrate])`` g N, carrying 1 g N per
    g N and, where the composition gives nitrate a COD, that COD plus
    :data:`NITRATE_TO_DINITROGEN_COD` (so ``-24/14`` g COD/g N when nitrate is
    ``-64/14``, counted from ammonia, and 0 when it is ``-40/14``, counted from
    N2). Where nitrate carries no COD (the lab-COD convention), neither does the
    N2. A model that tracks N2 (:func:`tracked_dinitrogen`), or has no nitrate
    species, gets no credit.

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
        The nitrate species; None auto-detects it
        (:func:`resolve_nitrate_species`).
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
        If ``nitrate`` is given but is not a species of ``model``.
    """
    credit = np.zeros((stoich.shape[0], len(quantities)))
    nitrate = resolve_nitrate_species(model, nitrate)
    if nitrate is None or tracked_dinitrogen(model) is not None:
        return credit
    released = np.maximum(0.0, -stoich[:, model.species_index[nitrate]])
    nitrate_content = composition.get(nitrate, {})
    n2 = {n_key: 1.0}
    if cod_key in nitrate_content:
        n2[cod_key] = nitrate_content[cod_key] + NITRATE_TO_DINITROGEN_COD
    for j, q in enumerate(quantities):
        credit[:, j] = released * n2.get(q, 0.0)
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

    A model that tracks N2 as a state (:func:`tracked_dinitrogen`; ASM2d,
    ASM3) already balances the nitrate reduced with the N2 produced, so it gets
    no credit: its residual is the plain stoichiometric N balance. The credit
    is :func:`dinitrogen_credit`, the one :func:`check_conservation` applies.

    This is exact for both nitrification (no nitrate consumed -> the tracked
    residual must itself be zero, verifying NH3 -> NO3) and denitrification (the
    consumed nitrate is added back as the N2 that left).

    ``nitrate`` names the nitrate species; the default None auto-detects it
    from the common names (``S_NO``, ``SNO``, ``SNO3``, ...; see
    :func:`resolve_nitrate_species`). An explicit name the model does not
    declare raises ``ValueError``.

    Returns ``(reaction_names, residuals)``.
    """
    p = model.default_parameters() if params is None else params
    stoich = np.asarray(model.compute_stoich(p))
    sidx = model.species_index
    n_content = np.zeros(stoich.shape[1])
    for sp, content in composition.items():
        if sp in sidx:
            n_content[sidx[sp]] = content.get(n_key, 0.0)
    credit = dinitrogen_credit(model, composition, stoich, [n_key], nitrate=nitrate, n_key=n_key)
    return list(model.reaction_names), stoich @ n_content + credit[:, 0]


def check_nitrogen(
    model: CompiledModel,
    composition: Composition,
    *,
    tol: float = 1e-2,
    **kwargs: Any,
) -> list[tuple[str, float]]:
    """Return nitrogen-balance violations ``(reaction, residual)`` above ``tol``."""
    names, residual = nitrogen_residuals(model, composition, **kwargs)
    return [(names[i], float(residual[i])) for i in range(len(names)) if abs(residual[i]) > tol]


def check_conservation(
    model: CompiledModel,
    composition: Composition,
    *,
    tol: float = 1e-2,
    params: Any | None = None,
    quantities: list[str] | None = None,
    nitrate: str | None = None,
) -> list[tuple[str, str, float]]:
    """Return the list of conservation violations ``(reaction, quantity, residual)``.

    A reaction/quantity pair is reported when ``abs(residual) > tol``. The
    default ``tol`` (1e-2) tolerates the two-decimal rounding of published
    stoichiometric coefficients while still flagging genuine imbalances (which
    are typically order 0.1-1). Restrict to specific ``quantities`` if desired.

    In a model that does not track N2, the N2 denitrification releases is
    counted as a product (:func:`dinitrogen_credit`), so the nitrogen and the
    COD it carries out of the balance are not reported. ``nitrate`` names the
    nitrate species; None auto-detects it, and a name the model does not
    declare raises ``ValueError``. :func:`conservation_residuals` stays the
    plain stoichiometric balance.
    """
    p = model.default_parameters() if params is None else params
    names, all_q, res = conservation_residuals(model, composition, p)
    stoich = np.asarray(model.compute_stoich(p))
    res = res + dinitrogen_credit(model, composition, stoich, all_q, nitrate=nitrate)
    keep = set(quantities) if quantities is not None else set(all_q)
    out = []
    for i, rxn in enumerate(names):
        for j, q in enumerate(all_q):
            if q in keep and abs(res[i, j]) > tol:
                out.append((rxn, q, float(res[i, j])))
    return out
