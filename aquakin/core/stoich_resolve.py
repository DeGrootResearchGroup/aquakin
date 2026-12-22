"""Conservation-derived stoichiometric coefficients (``auto`` / ``?``).

A coefficient written ``auto`` (or ``?``) in a reaction's stoichiometry is left
*unknown* and **solved from the model's declared conservation laws**, so it
cannot be written wrong -- the failure mode that has caused almost every
stoichiometry bug in this codebase (a hand-typed electron-acceptor demand, an
elemental-sulfur reduction donor, a product split). For each conserved quantity
``q`` the reaction conserves (its ``conserved_for``, or the model default), the
stoichiometry-weighted species content must sum to zero::

    sum_species  stoich[species] * composition[species][q]  ==  0

The known coefficients move to the right-hand side and the ``auto`` coefficients
are the unknowns of one small linear system, solved once at compile time. The
content comes from the per-species ``composition:`` metadata (a species with no
composition entry contributes zero content).

Two cases (Phases 2 and 3 of issue #291):

- **numeric** -- every other coefficient in the ``auto`` reaction is a numeric
  literal, so the solve is purely numeric and the resolved value is a constant
  baked into the stoichiometry matrix.
- **parameter-expression (yield-dependent)** -- a neighbour is a string
  expression in the parameters (e.g. ``-1/Y_H``). Conservation is *linear* in the
  coefficients, so each ``auto`` coefficient is a numeric-weighted linear
  combination of the known coefficient expressions; this module emits that as a
  derived parameter-expression string, which the normal stoichiometry-expression
  machinery compiles into a parameter-dependent (``stoich_dynamic``) coefficient.
  Calibrating a yield therefore flows through to the derived coefficient, and the
  reaction conserves for *every* parameter value -- not just the nominal one.

The composition is numeric (the declared ``composition:`` literals); a species
with no composition entry contributes zero content.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aquakin.utils.unit_convert import concentration_scale

# Sentinels: a coefficient equal to one of these (after stripping) is solved from
# the conservation laws rather than read as a number or a parameter expression.
_AUTO_TOKENS = frozenset({"auto", "?"})

# Solve / consistency tolerance (absolute, scaled by the rhs magnitude).
_RESID_TOL = 1.0e-9


def _coeff_str(coef: Any) -> str:
    """Write a known coefficient into an emitted stoichiometry expression.

    A number is written with ``repr``, not ``str``: the expression is parsed again
    downstream, so it needs the round-trippable full-precision literal (the
    weights it is multiplied by are formatted with ``!r`` for the same reason).
    """
    return repr(float(coef)) if isinstance(coef, (int, float)) else str(coef)


def is_auto(coef: Any) -> bool:
    """True if a stoichiometric coefficient is the ``auto`` / ``?`` sentinel."""
    return isinstance(coef, str) and coef.strip() in _AUTO_TOKENS


def _numeric_content(species_composition: dict, sp: str, q: str, rxn_name: str) -> float:
    """Species ``sp``'s declared content of ``q`` (0 when absent), refusing an expression.

    A content declared under a name that differs from ``q`` only by case (``cod``
    for ``COD``) is refused rather than read as no content, which would give the
    ``auto`` coefficient a wrong value without a word.
    """
    declared = species_composition.get(sp, {})
    if q not in declared:
        near = sorted(k for k in declared if k.lower() == q.lower())
        if near:
            raise ValueError(
                f"reaction '{rxn_name}': its 'auto' coefficient is balanced on {q}, but "
                f"'{sp}' declares {near[0]!r} in its composition, which differs only by "
                f"case; quantity names are case-sensitive, so write {q!r}."
            )
    value = declared.get(q, 0.0)
    if isinstance(value, str):
        raise ValueError(
            f"reaction '{rxn_name}': its 'auto' coefficient is balanced on the "
            f"composition of '{sp}', whose {q} content is an expression ({value!r}); "
            f"'auto' needs numeric contents, so write the coefficient instead of 'auto'."
        )
    return float(value)


def _unit_scales(species, species_units: dict) -> dict[str, float]:
    """Each species' unit scale relative to the smallest among ``species``:
    the factor its content is read with, so the balances are summed in one
    unit, as :func:`~aquakin.utils.composition.canonical_content` reads them.
    A species whose unit cannot be read as a concentration counts as 1, and
    when every species shares one scale every factor is exactly 1."""
    scales = {}
    for sp in species:
        try:
            scale = concentration_scale(species_units.get(sp, ""))
        except ValueError:
            scale = None
        scales[sp] = 1.0 if scale is None else scale[1]
    reference = min(scales.values(), default=1.0)
    return {sp: 1.0 if v == reference else v / reference for sp, v in scales.items()}


def resolve_auto_coefficients(
    reactions, species_composition: dict, model_conserved_for, species_units: dict | None = None
) -> list:
    """The reactions with every ``auto`` / ``?`` coefficient replaced by its
    conservation-derived value; the reactions passed in are left unchanged.

    Parameters
    ----------
    reactions : list
        The validated reaction specs (each with ``name``, ``stoichiometry`` and
        an optional per-reaction ``conserved_for``).
    species_composition : dict
        ``{species: {quantity: content}}`` -- the per-species conserved-quantity
        content (the declared ``composition:`` metadata, as written: a content
        that is an expression cannot be balanced on and is refused).
    model_conserved_for : list[str] or None
        The model-level default list of conserved quantities, used for any
        reaction that does not declare its own ``conserved_for``.
    species_units : dict, optional
        ``{species: unit}``. A content is per unit of its species' measure, so
        each is read at its species' unit scale (:func:`_unit_scales`): a
        biomass in ``kg_COD/m3`` holds 1000 times the COD of one in
        ``g_COD/m3``, and the coefficient solved is in each species' own unit.

    Returns
    -------
    list
        One reaction per reaction passed in: the same object where it has no
        ``auto`` coefficient, else a copy whose ``stoichiometry`` holds the
        resolved values (a number, or an expression of parameters).

    Raises
    ------
    ValueError
        If an ``auto`` reaction declares nothing to conserve it from, or the
        resulting system is under-determined, or (numeric case) the declared
        balances cannot all be satisfied at once, or (symbolic case) the system is
        not square, or a content the balance reads is an expression.
    """
    units = species_units or {}
    return [_resolved(rxn, species_composition, model_conserved_for, units) for rxn in reactions]


def _resolved(rxn, species_composition: dict, model_conserved_for, species_units: dict):
    """``rxn``, or a copy of it with its ``auto`` coefficients resolved."""
    auto_species = [sp for sp, c in rxn.stoichiometry.items() if is_auto(c)]
    if not auto_species:
        return rxn
    stoich = dict(rxn.stoichiometry)
    conserved = list(getattr(rxn, "conserved_for", None) or model_conserved_for or [])
    if not conserved:
        raise ValueError(
            f"reaction '{rxn.name}' has an 'auto' stoichiometric coefficient "
            f"({auto_species}) but declares no quantities to conserve it from: "
            f"add a per-reaction `conserved_for: [COD, ...]` or a model-level "
            f"`conserved_for:`."
        )

    known = [sp for sp in stoich if sp not in auto_species]
    # A parameter-expression neighbour makes the auto value parameter-dependent
    # (the symbolic path); all-numeric neighbours fold to a constant.
    symbolic = any(not isinstance(stoich[sp], (int, float)) for sp in known)

    scales = _unit_scales(stoich, species_units)

    def content(sp: str, q: str, rxn=rxn) -> float:
        value = _numeric_content(species_composition, sp, q, rxn.name)
        return value if scales[sp] == 1.0 else value * scales[sp]

    n_eq, n_unknown = len(conserved), len(auto_species)
    # M[q, a] is auto-species a's content of quantity q.
    M = np.array([[content(a, q) for a in auto_species] for q in conserved], dtype=float)
    rank = int(np.linalg.matrix_rank(M)) if M.size else 0
    if rank < n_unknown:
        raise ValueError(
            f"reaction '{rxn.name}': cannot solve {n_unknown} 'auto' "
            f"coefficient(s) {auto_species} from the conserved quantity/"
            f"quantities {conserved} -- the system is under-determined "
            f"(rank {rank} < {n_unknown} unknowns). Each auto species must "
            f"carry content in enough conserved quantities; declare more "
            f"`conserved_for` quantities, or give the species a `composition:`."
        )

    if not symbolic:
        # Numeric: M x = b with b[q] = -(known content). lstsq tolerates an
        # over-determined-but-consistent system; the residual check rejects an
        # inconsistent one. The resolved values are constants.
        b = np.array(
            [-sum(float(stoich[sp]) * content(sp, q) for sp in known) for q in conserved],
            dtype=float,
        )
        x, *_ = np.linalg.lstsq(M, b, rcond=None)
        resid = float(np.max(np.abs(M @ x - b))) if b.size else 0.0
        scale = 1.0 + (float(np.max(np.abs(b))) if b.size else 0.0)
        if resid > _RESID_TOL * scale:
            raise ValueError(
                f"reaction '{rxn.name}': the 'auto' coefficient(s) "
                f"{auto_species} cannot conserve all of {conserved} "
                f"simultaneously -- the declared balances are inconsistent "
                f"(residual {resid:.3g}). Drop a conserved quantity, or fix the "
                f"known coefficients / composition."
            )
        for a, sp in enumerate(auto_species):
            stoich[sp] = float(x[a])
        return rxn.model_copy(update={"stoichiometry": stoich})

    # Symbolic: a known coefficient is a parameter expression, so the auto
    # value is parameter-dependent. Conservation is linear in the coefficients:
    #     x = M^-1 b,   b[q] = -sum_known coeff[sp] * content(sp, q),
    # so each auto coefficient is a numeric-weighted linear combination of the
    # known coefficient expressions, x[a] = sum_known w[a, sp] * coeff[sp] with
    # w[a, sp] = -sum_q Minv[a, q] * content(sp, q). We emit that as a derived
    # expression string for the normal stoich-expression (stoich_dynamic) path.
    # This needs a unique inverse, i.e. a square full-rank system (an
    # over-determined symbolic system's consistency would be parameter-
    # dependent and cannot be guaranteed at compile time).
    if n_eq != n_unknown:
        raise ValueError(
            f"reaction '{rxn.name}': resolving 'auto' coefficient(s) "
            f"{auto_species} alongside a parameter-expression coefficient needs "
            f"a square system (#auto == #conserved_for); got {n_unknown} auto "
            f"vs {n_eq} conserved quantity/quantities {conserved}. Add or remove "
            f"a `conserved_for` quantity, or make the coefficients numeric."
        )
    Minv = np.linalg.inv(M)
    for a, sp in enumerate(auto_species):
        terms = []
        for ksp in known:
            parts = [Minv[a, q] * content(ksp, qn) for q, qn in enumerate(conserved)]
            w = -float(sum(parts))
            # Drop a weight that is zero up to the rounding of its own sum (a
            # structural zero), judged relative to the size of its parts: an
            # absolute cut-off would also drop a genuinely small weight.
            if abs(w) > _RESID_TOL * float(sum(abs(p) for p in parts)):
                terms.append(f"({w!r}) * ({_coeff_str(stoich[ksp])})")
        stoich[sp] = " + ".join(terms) if terms else "0.0"
    return rxn.model_copy(update={"stoichiometry": stoich})
