"""Model introspection, audit, and presentation.

Free functions that render or audit a :class:`~aquakin.core.model.CompiledModel`
— the human-readable summary, the LaTeX rate expressions, the dimensional
(``check_units``) and conservation (``check_conservation`` / ``check_nitrogen``)
audits, and the per-species composition table.

These are kept **out of the runtime dataclass** so ``CompiledModel`` stays
focused on the differentiable hot path (state → rates → dCdt); they change for
unrelated reasons (presentation, dimensional analysis, elemental balances) and
almost all delegate to a lower-level ``utils.*`` implementer. ``CompiledModel``
exposes them as thin delegating methods (``net.summary()``, ``net.check_units()``,
…), which remain the public API.

The ``utils.*`` imports are kept **lazy** (inside each function) exactly as they
were on the dataclass: ``utils`` modules import from ``core``, so importing them
at module top would form a cycle, and the whole point of the boundary is to keep
``utils`` out of the core import graph until an advisory function actually runs.
``CompiledModel`` imports this module (which loads only ``core.parameter_set`` and
``core.temperature``)
and binds ``check_conservation`` and ``check_nitrogen`` as methods; the rest it
calls from thin delegators.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from aquakin.core.parameter_set import at_temperature
from aquakin.core.temperature import ZERO_CELSIUS, scale_of_value

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

#: The relative threshold of the conservation checks (``check_conservation``,
#: ``check_nitrogen``): a residual is reported when it exceeds this fraction of
#: the largest single stoichiometric term of its balance (0.1%).
DEFAULT_RTOL = 1e-3

#: The absolute threshold added to the relative one, so a balance whose every
#: term is zero is not reported for rounding.
DEFAULT_ATOL = 1e-12

# Long-name for the human-readable time unit, used in the summary header.
_TIME_UNIT_NAMES = {"s": "seconds", "d": "days", "h": "hours", "min": "minutes"}


def format_model_summary(model: CompiledModel) -> str:
    """Render a human-readable table summarising ``model``.

    The body of :meth:`CompiledModel.summary`; see it for the public contract.
    """
    tu = model.time_unit
    if tu is not None:
        time_line = f"  Time unit: {tu} (t_span / t_eval are in {_TIME_UNIT_NAMES.get(tu, tu)})"
    else:
        time_line = "  Time unit: (could not infer from rate-constant units)"
    lines = [f"Model: {model.name}", f"  Description: {model.description}", time_line]
    pset = model.parameter_set
    if pset is not None:
        lines.append(f"  Parameter set: {pset.name} ({pset.covers}), {pset.source}")
        lines += [f"    Caution: {c}" for c in pset.cautions]
    lines.append(f"  Species ({model.n_species}):")
    name_w = max((len(s) for s in model.species), default=0)
    unit_w = max((len(model.species_units.get(s, "")) for s in model.species), default=0)
    for s in model.species:
        units = model.species_units.get(s, "")
        desc = model.species_descriptions.get(s, "")
        line = f"    {s:<{name_w}}  [{units:<{unit_w}}]"
        if desc:
            line += f"  {desc}"
        lines.append(line)
    lines += [
        f"  Conditions required: {', '.join(model.conditions_required) or '(none)'}",
        f"  Reactions ({model.n_reactions}):",
    ]
    # Render against the stoichiometry evaluated at the default parameters, not
    # ``model.stoich_matrix`` (the static base, which holds zeros at every
    # parameter-dependent cell). Models with symbolic coefficients
    # (ASM1/ASM2d/ASM3/ADM1 yields, N-content, fractions) would otherwise have
    # those species silently dropped from the summary.
    stoich = model.compute_stoich(model._default_parameters)
    for i, rname in enumerate(model.reaction_names):
        stoich_terms = []
        for j, sp in enumerate(model.species):
            coef = float(stoich[i, j])
            if coef == 0:
                continue
            sign = "+" if coef > 0 else "-"
            mag = abs(coef)
            term = f"{sign} {mag:g} {sp}" if mag != 1 else f"{sign} {sp}"
            stoich_terms.append(term)
        lines.append(f"    [{i}] {rname}: " + " ".join(stoich_terms).lstrip("+ "))
    lines.append(f"  Parameters ({model.n_params}):")
    temp = {idx: (ln_theta, ref_T) for idx, ln_theta, ref_T, _c in model.temperature_corrections}
    for p in model.parameters:
        idx = model.param_index[p]
        bounds = model.parameter_bounds.get(p)
        bounds_s = f" bounds={bounds}" if bounds is not None else ""
        temp_s = ""
        if idx in temp:
            ln_theta, ref_T = temp[idx]
            t_idx = model.temperature_theta_params.get(idx)
            theta = model.parameters[t_idx] if t_idx is not None else f"{math.exp(ln_theta):g}"
            temp_s = f" theta={theta} ref_T={ref_T:g}"
        val = float(model._default_parameters[idx])
        origin = _value_origin(model, p, temp[idx][1] if idx in temp else None)
        lines.append(f"    {p} = {val:g}{origin}{bounds_s}{temp_s}")
    if model.references:
        lines.append("  References:")
        for ref in model.references:
            lines.append(f"    - {ref}")
    return "\n".join(lines)


def published_values(model: CompiledModel) -> dict[str, str]:
    """Each value a model's published parameter set gives it, as text: the
    number, the temperature it holds at, where its temperature factor is from
    and any remark on it. Empty for a model loaded without a set."""
    pset = model.parameter_set
    if pset is None:
        return {}
    ref_T = {idx: ref for idx, _, ref, _ in model.temperature_corrections}
    return {
        name: f"{published.value:.12g}"
        f"{_value_origin(model, name, ref_T.get(model.param_index[name]))}"
        + (f" ({published.note})" if published.note else "")
        for name, published in pset.values.items()
    }


def _value_origin(model: CompiledModel, name: str, ref_T: float | None) -> str:
    """Where a parameter's value is from and the temperature it holds at, for a
    model loaded with a published parameter set; blank for any other model.

    A value a user sets on top is read at that temperature, which for a set
    published at 15 degC is not the one the shipped constants hold at.
    """
    pset = model.parameter_set
    if pset is None:
        return ""
    reference = ""
    if ref_T is not None:
        kelvin = scale_of_value(ref_T) == "kelvin"
        reference = at_temperature(round(ref_T - ZERO_CELSIUS, 6) if kelvin else ref_T)
    published = pset.values.get(name)
    if published is None:
        return f" [model default{', ' if reference else ''}{reference}]"
    held = at_temperature(published.temperature)
    if ref_T is None:
        # The model uses it at every temperature, whatever one it was given for.
        return f" [{pset.name}, {held}, not temperature-corrected]"
    if published.temperature is None:
        held += f", read {reference}"
    factor = "the model's" if published.theta is None else published.theta_from
    return f" [{pset.name}, {held}, theta from {factor}]"


def model_to_latex(model: CompiledModel) -> dict[str, str]:
    """``{reaction_name: LaTeX rate expression}`` (body of ``to_latex``)."""
    from aquakin.utils.latex import to_latex as _to_latex

    return {
        name: _to_latex(ast)
        for name, ast in zip(model.reaction_names, model.rate_asts, strict=True)
    }


def check_units(
    model: CompiledModel,
    *,
    check_root: bool = True,
    check_stoichiometry: bool = True,
    include_acknowledged: bool = False,
) -> list:
    """Dimensional-consistency audit of the rate expressions (body of
    ``check_units``)."""
    from aquakin.utils.units import check_model_units

    return check_model_units(
        model,
        check_root=check_root,
        check_stoichiometry=check_stoichiometry,
        include_acknowledged=include_acknowledged,
    )


def model_composition(
    model: CompiledModel, *, params=None, electron_acceptor_cod: bool = True
) -> dict[str, dict[str, float]]:
    """Per-species conserved-quantity content table (body of ``composition``).

    :func:`aquakin.composition_table`, or empty for a model without one.
    """
    from aquakin.utils.composition import composition_table

    try:
        return composition_table(model, electron_acceptor_cod=electron_acceptor_cod, params=params)
    except KeyError:
        return {}


def check_conservation(
    model: CompiledModel,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    params=None,
    quantities=None,
    composition=None,
    electron_acceptor_cod: bool = True,
    nitrate: str | None = None,
    include_acknowledged: bool = False,
    tol: float | None = None,
) -> list:
    """Conservation violations ``(reaction, quantity, residual)``.

    Bound as :meth:`CompiledModel.check_conservation`. Dots each reaction's
    stoichiometry against the per-species composition table
    (:meth:`CompiledModel.composition`); a quantity whose stoichiometry-weighted
    content does not sum to zero is reported when
    ``|residual| > atol + rtol * scale``, ``scale`` being the largest single
    ``|coefficient * content|`` of that quantity in that reaction, so the
    default 0.1% means the same in every model whatever its units. Catches the
    conservation-determined-coefficient errors that are otherwise easy to miss:
    a wrong electron-acceptor (O2 / NO3) demand breaks the COD balance, a wrong
    product split breaks an elemental (S / N / P / Fe) balance.

    **Advisory and opt-in**, like ``check_units``: it never runs at load and
    never raises on a violation; it returns the list for you to inspect.

    In a model that does not track N2, the N2 its denitrification releases is
    counted as a product, as :func:`check_nitrogen` counts it, so the nitrogen
    and the COD that leave with it are not reported.

    Parameters
    ----------
    model : CompiledModel
        The model to audit.
    rtol : float, optional
        The relative part of the threshold (0.1% of the balance's largest term).
    atol : float, optional
        The absolute part of the threshold.
    params : array_like, optional
        Parameter vector; the model's defaults when None.
    quantities : list of str, optional
        Restrict to these quantities (e.g. ``["COD"]``); all when None.
    composition : dict, optional
        An explicit table overriding the model's.
    electron_acceptor_cod : bool, optional
        Count an electron acceptor's COD as negative in the model's table.
    nitrate : str, optional
        The nitrate species; None auto-detects it.
    include_acknowledged : bool, optional
        Also report the pairs the model acknowledges
        (``CompiledModel.conservation_acknowledged``), left out by default.
    tol : float, optional
        Deprecated: the former absolute threshold, now taken as ``atol``
        (pass ``rtol=0`` as well for the former absolute-only check).

    Returns
    -------
    list of tuple
        ``(reaction, quantity, residual)`` per violation.

    Raises
    ------
    ValueError
        If no composition table is available (the model declares none and
        there is no shipped fallback), or if ``nitrate`` is given but is not a
        species of the model.

    Warns
    -----
    ConservationAcknowledgementWarning
        For an acknowledgement covering no finding: the reaction balances the
        quantity, or the composition has no quantity of that name.
    DeprecationWarning
        If ``tol`` is given.
    """
    from aquakin.utils.balance import _thresholds
    from aquakin.utils.balance import check_conservation as _check

    rtol, atol = _thresholds(tol, rtol, atol)
    comp = (
        composition
        if composition is not None
        else model_composition(model, params=params, electron_acceptor_cod=electron_acceptor_cod)
    )
    if not comp:
        raise ValueError(
            f"model '{model.name}' has no composition metadata to check "
            f"against: declare a `composition:` per species in the YAML, or "
            f"pass an explicit composition=..."
        )
    return _check(
        model,
        comp,
        rtol=rtol,
        atol=atol,
        params=params,
        quantities=quantities,
        nitrate=nitrate,
        include_acknowledged=include_acknowledged,
    )


def check_nitrogen(
    model: CompiledModel,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    params=None,
    composition=None,
    nitrate: str | None = None,
    n_key: str = "N",
    include_acknowledged: bool = False,
    tol: float | None = None,
) -> list:
    """Nitrogen-balance violations ``(reaction, residual)``.

    Bound as :meth:`CompiledModel.check_nitrogen`. The nitrogen analogue of
    :func:`check_conservation`, accounting for the nitrate reduced to
    (untracked) N2 gas: a reaction conserves nitrogen when its tracked-species
    N content plus the gassed-off nitrate is zero. Exact for both nitrification
    (no nitrate consumed) and denitrification. The threshold is that of
    :func:`check_conservation`, the N2 credit counted as a term of the balance.

    Parameters
    ----------
    model : CompiledModel
        The model to audit.
    rtol : float, optional
        The relative part of the threshold.
    atol : float, optional
        The absolute part of the threshold.
    params : array_like, optional
        Parameter vector; the model's defaults when None.
    composition : dict, optional
        An explicit table overriding the model's.
    nitrate : str, optional
        The nitrate species; None auto-detects it from the common names
        (``S_NO``, ``SNO``, ``SNO3``, ``SNOX``, ...).
    n_key : str, optional
        The composition's nitrogen quantity.
    include_acknowledged : bool, optional
        Also report a reaction that acknowledges nitrogen, as in
        :func:`check_conservation`.
    tol : float, optional
        Deprecated: the former absolute threshold, now taken as ``atol``.

    Returns
    -------
    list of tuple
        ``(reaction, residual)`` per violation.

    Raises
    ------
    ValueError
        If no composition table is available, or if ``nitrate`` names a
        species the model does not declare.

    Warns
    -----
    DeprecationWarning
        If ``tol`` is given.
    """
    from aquakin.utils.balance import _thresholds
    from aquakin.utils.balance import check_nitrogen as _check

    rtol, atol = _thresholds(tol, rtol, atol)
    comp = composition if composition is not None else model_composition(model, params=params)
    if not comp:
        raise ValueError(
            f"model '{model.name}' has no composition metadata to check "
            f"against: declare a `composition:` per species in the YAML, or "
            f"pass an explicit composition=..."
        )
    return _check(
        model,
        comp,
        rtol=rtol,
        atol=atol,
        params=params,
        nitrate=nitrate,
        n_key=n_key,
        include_acknowledged=include_acknowledged,
    )
