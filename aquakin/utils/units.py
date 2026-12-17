"""Dimensional ("unit") consistency checking for rate expressions.

Units are the currency-token dimensions of :mod:`aquakin.utils.unit_parse`, in
which ``COD`` / ``N`` / ``O2`` are distinct base dimensions, so ``g_COD/m3`` and
``g_N/m3`` do not match.

Scope is the **rate-expression layer only**. Stoichiometry consistency is a
*conservation* question -- ASM/ADM stoichiometric coefficients are deliberately
cross-currency (a yield is ``g_COD/g_COD``, ``i_N`` is ``g_N/g_COD``) -- and is
handled by per-currency conservation in :mod:`aquakin.utils.balance`, not here.

The check is **opt-in and advisory**: :meth:`CompiledModel.check_units` never
fails a load. A unit string that is blank or that this module cannot parse is
treated as *unknown* and skipped, so the uneven parameter annotations in the
shipped models never raise a false alarm. Only an actual inconsistency between
two *known* units is reported.

The code lives in three modules by concern:

- :mod:`aquakin.utils.unit_parse`: ``Dimension`` and the unit-string parser;
- :mod:`aquakin.utils.unit_convert`: scale-aware comparison and conversion
  (``units_match``, ``conversion_factor``);
- this module: the propagation of units through a rate AST and the checks.

This module re-exports every name the three define that it defined before they
were split, through ``__all__``, so existing imports keep working;
``tests/unit/test_units_exports.py`` pins the list.

This is distinct from :mod:`aquakin.core.units`, which only *formats* unit
strings for display.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple, Protocol, runtime_checkable

from aquakin.core.constant_fold import constant_value
from aquakin.core.context import resolve_param_key
from aquakin.core.nodes import (
    AddNode,
    ArrheniusNode,
    ASTNode,
    ConditionNode,
    ConstantNode,
    DivideNode,
    ExpNode,
    LogNode,
    MaxNode,
    MinNode,
    MonodInhibitionNode,
    MonodInhibitionRatioNode,
    MonodNode,
    MonodRatioNode,
    MultiplyNode,
    NegateNode,
    ParamNode,
    PowerNode,
    SafeDivideNode,
    SpeciesNode,
    SqrtNode,
    SubtractNode,
    pHInhibitNode,
    pHSwitchNode,
)
from aquakin.utils.unit_convert import (
    _TO_BASE,
    CELSIUS_SPELLINGS,
    _comparable,
    _drop_currency,
    _has_currency,
    check_time_unit,
    conversion_factor,
    to_base_units,
    units_match,
)
from aquakin.utils.unit_parse import (
    _CURRENCY_TOKENS,
    _MICRO_SPELLINGS,
    _NUMBER_RE,
    _PREFIXED_BASES,
    _PREFIXED_SYMBOLS,
    _PREFIXES,
    _SUPERSCRIPT_TO_ASCII,
    _WORD_RE,
    DIMENSIONLESS,
    UNIT_SYMBOLS,
    Dimension,
    _lex,
    _match_longest,
    _normalise_molarity,
    _parse_product,
    _ParseError,
    _ProductParser,
    _read_exponent,
    _tokenize_word,
    parse_units,
    unit_base,
)

# --- unit propagation through a rate AST + the check ------------------------


class UnitWarning(NamedTuple):
    """One dimensional-consistency finding for a rate expression.

    Attributes
    ----------
    reaction : str
        The reaction whose ``rate:`` expression the finding is in.
    location : str
        A short description of the offending sub-expression / node.
    detail : str
        What was expected versus what was found.
    """

    reaction: str
    location: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.reaction}] {self.location}: {self.detail}"


@dataclass
class _Ctx:
    reaction: str
    species_dim: dict  # species name -> Dimension|None
    param_dim: dict  # namespaced param name -> Dimension|None
    condition_dim: dict  # condition field -> Dimension|None
    warnings: list

    def warn(self, location: str, detail: str) -> None:
        self.warnings.append(UnitWarning(self.reaction, location, detail))


def _param_dim(ctx: _Ctx, local_name: str) -> Dimension | None:
    """Resolve a (local) parameter name to its declared dimension, through
    :func:`~aquakin.core.context.resolve_param_key`."""
    key = resolve_param_key(local_name, ctx.reaction, ctx.param_dim)
    return None if key is None else ctx.param_dim[key]


def _additive_terms(node: ASTNode):
    """Yield the terms of a (possibly nested) ``a + b + ...`` sum."""
    if isinstance(node, AddNode):
        yield from _additive_terms(node.left)
        yield from _additive_terms(node.right)
    else:
        yield node


def _is_literal_half_saturation(node: DivideNode) -> bool:
    """True for ``c / (c + X + ...)`` with the same numeric literal ``c`` as the
    numerator and as one term of the additive denominator -- a Monod inhibition
    term ``K / (K + X)`` whose constant ``K`` is written inline."""
    if not isinstance(node.left, ConstantNode) or not isinstance(node.right, AddNode):
        return False
    return any(
        isinstance(t, ConstantNode) and t.value == node.left.value
        for t in _additive_terms(node.right)
    )


@runtime_checkable
class _DeclaresDimension(Protocol):
    """A rate function declaring its result's dimension (the optional
    ``DIMENSION`` staticmethod of :class:`~aquakin.core.nodes.RateFunction`)."""

    def DIMENSION(self, arg_dims: tuple[Dimension | None, ...]) -> Dimension | None: ...


def _infer(node: ASTNode, ctx: _Ctx) -> Dimension | None:
    """Infer the dimension of a rate sub-expression, accumulating warnings.

    Returns ``None`` when a leaf's units are unknown (undeclared / unparseable),
    which propagates so the root check is skipped rather than guessed.
    """
    if isinstance(node, ConstantNode):
        return DIMENSIONLESS
    if isinstance(node, SpeciesNode):
        return ctx.species_dim.get(node.name)
    if isinstance(node, ParamNode):
        return _param_dim(ctx, node.name)
    if isinstance(node, ConditionNode):
        return ctx.condition_dim.get(node.field_name)
    if isinstance(node, NegateNode):
        return _infer(node.operand, ctx)

    if isinstance(node, (AddNode, SubtractNode)):
        lo = _infer(node.left, ctx)
        ro = _infer(node.right, ctx)
        # A bare numeric literal added to / subtracted from a dimensioned term is
        # a deliberate regulariser (``[S_va] + [S_bu] + 1e-6`` guards a division),
        # not a dropped-factor bug, so it adopts the sibling's dimension silently.
        # A *dimensionless-returning function* (Monod, pH switch) is not a literal
        # and is still flagged against a dimensioned sibling.
        if isinstance(node.left, ConstantNode):
            return ro
        if isinstance(node.right, ConstantNode):
            return lo
        if lo is not None and ro is not None and lo != ro:
            op = "+" if isinstance(node, AddNode) else "-"
            ctx.warn(f"'{op}' operands", f"added/subtracted terms differ in units: {lo} vs {ro}")
        # Result carries either side's dimension (they should agree); prefer a
        # known one so the rest of the expression can still be checked.
        return lo if lo is not None else ro
    if isinstance(node, (MaxNode, MinNode)):
        # max(a, b) / min(a, b) are dimensionally like add/subtract: the
        # operands must share a unit and the result carries it. A bare literal
        # (the ``0`` in a ``max(0, .)`` clip, the ceiling in a ``min(c, .)``)
        # adopts the sibling's dimension silently.
        name = "max" if isinstance(node, MaxNode) else "min"
        lo = _infer(node.a, ctx)
        ro = _infer(node.b, ctx)
        if isinstance(node.a, ConstantNode):
            return ro
        if isinstance(node.b, ConstantNode):
            return lo
        if lo is not None and ro is not None and lo != ro:
            ctx.warn(f"'{name}' operands", f"{name}() operands differ in units: {lo} vs {ro}")
        return lo if lo is not None else ro
    if isinstance(node, (ExpNode, LogNode)):
        # Transcendental: the argument has to be dimensionless (you cannot
        # exponentiate a concentration), and the result is dimensionless. This
        # is the check that catches an attenuation written ``exp(-a * z)`` with
        # ``a`` in the wrong units, or a free-energy term missing its RT.
        name = "exp" if isinstance(node, ExpNode) else "log"
        dx = _infer(node.x, ctx)
        if dx is not None and not dx.is_dimensionless:
            ctx.warn(f"'{name}' argument", f"{name}() argument is not dimensionless: {dx}")
        return DIMENSIONLESS
    if isinstance(node, SqrtNode):
        # sqrt halves the argument's dimension, exactly as ``** 0.5`` does.
        dx = _infer(node.x, ctx)
        return None if dx is None else dx ** Fraction(1, 2)
    if isinstance(node, MultiplyNode):
        lo = _infer(node.left, ctx)
        ro = _infer(node.right, ctx)
        return None if lo is None or ro is None else lo * ro
    if isinstance(node, DivideNode):
        ro = _infer(node.right, ctx)
        if _is_literal_half_saturation(node):
            # ``c / (c + X)``: an inhibition switch with its half-saturation
            # constant written as a bare literal. The literal carries the
            # summand's units (it is added to ``X``), so the ratio is
            # dimensionless rather than ``1 / [X]``.
            return None if ro is None else DIMENSIONLESS
        lo = _infer(node.left, ctx)
        return None if lo is None or ro is None else lo / ro
    if isinstance(node, SafeDivideNode):
        # safe_div(num, denom) is num/denom dimensionally (the zero-guard only
        # affects the value at denom == 0, not the units).
        lo = _infer(node.num, ctx)
        ro = _infer(node.denom, ctx)
        return None if lo is None or ro is None else lo / ro
    if isinstance(node, PowerNode):
        base = _infer(node.left, ctx)
        if base is None:
            return None
        # An exponent of literals only (``2``, ``-1``, ``1/2``) is folded to its
        # value; one that reads anything else has no static dimension.
        exponent = constant_value(node.right)
        if exponent is None:
            return None
        return base ** Fraction(exponent).limit_denominator(1000)

    if isinstance(node, (MonodNode, MonodInhibitionNode)):
        dx = _infer(node.X, ctx)
        dk = _infer(node.K, ctx)
        if dx is not None and dk is not None and dx != dk:
            ctx.warn(
                "Monod term",
                f"saturation argument and half-saturation constant differ in units: {dx} vs {dk}",
            )
        return DIMENSIONLESS
    if isinstance(node, (MonodRatioNode, MonodInhibitionRatioNode)):
        da = _infer(node.A, ctx)
        db = _infer(node.B, ctx)
        dk = _infer(node.K, ctx)
        ratio = None if da is None or db is None else da / db
        if ratio is not None and dk is not None and ratio != dk:
            ctx.warn(
                "Monod-ratio term",
                f"saturation ratio and half-saturation constant differ in units: {ratio} vs {dk}",
            )
        return DIMENSIONLESS
    if isinstance(node, (pHSwitchNode, pHInhibitNode)):
        return DIMENSIONLESS
    if isinstance(node, ArrheniusNode):
        # ``A * exp(-Ea / (R*T))``: the exponential is dimensionless, so the node
        # carries the dimension of its prefactor ``A``.
        return _infer(node.A, ctx)

    # A user-registered rate function (``aquakin.register_rate_function``) may
    # declare how its result's dimension follows from its arguments', so it can
    # be checked like a built-in. The hook takes the arguments' inferred
    # dimensions in field order (each ``Dimension`` or ``None`` where unknown)
    # and returns the result's, or ``None``.
    if isinstance(node, _DeclaresDimension):
        return node.DIMENSION(tuple(_infer(c, ctx) for c in node.children()))

    # Anything else is an unknown dimension: the check is skipped for this
    # subexpression rather than guessed at. This is the safe default for a
    # registered function that declares no rule.
    return None


# Time tokens recognized in the canonical "concentration per time" root form.
# Public: ``CompiledModel.time_unit`` reads the inverse-time token against it.
TIME_TOKENS = {"d", "s", "h", "min"}
_MASS_TOKENS = {*_PREFIXED_BASES, *_PREFIXED_SYMBOLS}
_VOLUME_LITRE = "L"
_LENGTH_TOKEN = "m"


def _root_issue(dim: Dimension) -> str | None:
    """Return a message if ``dim`` is not a ``currency / volume / time`` rate.

    A well-formed reaction rate is a concentration per time: ``g_X/m3/d`` (mass
    of a currency per cubic metre per day) or ``mol/L/s``. Returns ``None`` if
    ``dim`` matches that form, else a description of how it differs.
    """
    d = dim.as_dict()

    # time: exactly one time token at exponent -1.
    time = {k: v for k, v in d.items() if k in TIME_TOKENS}
    if len(time) != 1 or next(iter(time.values())) != -1:
        return f"expected one inverse-time factor, found units {dim}"
    rest = {k: v for k, v in d.items() if k not in TIME_TOKENS}

    # volume: the factors whose base is a length come to length^-3, whatever
    # unit spells them (m3, L, dm3, mL, ...), read from the one table of scaled
    # symbols the unit conversion uses.
    lengths = {k: v for k, v in rest.items() if _TO_BASE.get(k, (k,))[0] == _LENGTH_TOKEN}
    if sum(v * _TO_BASE.get(k, (k, 1))[1] for k, v in lengths.items()) != -3:
        return f"expected one inverse-volume factor (such as m3, L or dm3), found units {dim}"
    rest = {k: v for k, v in rest.items() if k not in lengths}

    # currency: one mass-unit^+1, optionally times one chemical currency^+1
    # (``mol`` alone is a valid molar currency).
    masses = {k: v for k, v in rest.items() if k in _MASS_TOKENS}
    chems = {k: v for k, v in rest.items() if k in _CURRENCY_TOKENS}
    other = {k: v for k, v in rest.items() if k not in _MASS_TOKENS and k not in _CURRENCY_TOKENS}
    if other:
        return f"unexpected factor(s) {Dimension(other)} in rate units {dim}"
    if len(masses) != 1 or next(iter(masses.values())) != 1:
        return f"expected one currency-mass factor, found units {dim}"
    if chems and (len(chems) != 1 or next(iter(chems.values())) != 1):
        return f"expected a single chemical currency, found units {dim}"
    return None


def check_rate_units(
    ast: ASTNode,
    reaction: str,
    species_dim: dict,
    param_dim: dict,
    condition_dim: dict,
    *,
    check_root: bool = True,
) -> list:
    """Check one rate AST for dimensional consistency; return ``UnitWarning``\\ s.

    The local rules (matching ``+``/``-`` operands, single-currency Monod terms)
    always run. The ``currency/volume/time`` root check runs when
    ``check_root`` is true *and* the whole expression's dimension is known (no
    unknown leaf), so an incomplete annotation never produces a spurious root
    warning.
    """
    ctx = _Ctx(reaction, species_dim, param_dim, condition_dim, [])
    root = _infer(ast, ctx)
    if check_root and root is not None:
        issue = _root_issue(root)
        if issue is not None:
            ctx.warn("rate root", issue)
    return ctx.warnings


def _same_quantity(a: Dimension, b: Dimension) -> bool:
    """Whether two dimensions are the same unit, scale included, comparing the
    chemical currencies only when both state one (as :func:`units_match`)."""
    if not (_has_currency(a) and _has_currency(b)):
        a, b = _drop_currency(a), _drop_currency(b)
    (base_a, fa), (base_b, fb) = to_base_units(a), to_base_units(b)
    return base_a == base_b and abs(fa - fb) <= 1e-9 * max(abs(fa), abs(fb))


def _unit_stoichiometry_species(model) -> dict:
    """``{reaction index: [species name, ...]}`` of the species whose
    stoichiometric coefficient is a fixed ``+1`` or ``-1``.

    Read from the static stoichiometry matrix, which holds the numeric
    coefficients only: a coefficient written as an expression is a zero
    placeholder there (it is evaluated per solve), so it never counts.
    """
    import numpy as np

    stoich = np.asarray(model.stoich_matrix)
    out: dict = {}
    for i, j in zip(
        *np.nonzero(np.isclose(np.abs(stoich), 1.0, rtol=0.0, atol=1e-12)), strict=True
    ):
        out.setdefault(int(i), []).append(model.species[int(j)])
    return out


def _stoichiometry_issue(root: Dimension, species: list, species_dim: dict) -> str | None:
    """Compare a rate's concentration unit with its unit-coefficient species.

    A species whose coefficient is ``+1`` or ``-1`` changes by exactly the rate,
    so the rate must be in that species' concentration per time. A reaction may
    have several such species in different currencies (one is enough to fix the
    rate's unit), so this reports only when the rate matches none of them.
    Returns a message, or ``None`` when consistent or not determinable.
    """
    time = [k for k, v in root.as_dict().items() if k in TIME_TOKENS and v == -1]
    if len(time) != 1:
        return None
    conc = root * Dimension({time[0]: 1})
    known = [(sp, species_dim[sp]) for sp in species if species_dim.get(sp) is not None]
    if not known or any(_same_quantity(conc, dim) for _, dim in known):
        return None
    listing = ", ".join(f"'{sp}' in {dim}" for sp, dim in known)
    return (
        f"the rate is in {conc} per {time[0]}, but each species with a +/-1 "
        f"coefficient changes by exactly the rate and none is in {conc} ({listing})"
    )


def check_model_units(
    model,
    *,
    check_root: bool = True,
    check_stoichiometry: bool = True,
    include_acknowledged: bool = False,
) -> list:
    """Run :func:`check_rate_units` over every reaction in a compiled model.

    Parameters
    ----------
    model : CompiledModel
        The compiled model to check.
    check_root : bool, default True
        Whether to also assert each rate resolves to ``currency/volume/time``.
    check_stoichiometry : bool, default True
        Whether to also check each rate against the species whose
        stoichiometric coefficient is a fixed ``+1`` or ``-1``: such a species
        changes by exactly the rate, so the rate must be in its concentration
        per time. A reaction is flagged only when its rate matches none of them.
        Other coefficients are not checked (yields and conversion factors
        legitimately carry cross-currency units).
    include_acknowledged : bool, default False
        Also return the findings of reactions whose YAML declares
        ``units_acknowledged:`` (a written reason the reaction's units are
        knowingly unconventional, e.g. a molar mass written as a bare number).
        By default they are left out, so the result lists only what still needs
        attention; the reasons are in ``model.units_acknowledged``.

    Returns
    -------
    list of UnitWarning
        Every dimensional-consistency finding across all reactions, in
        reaction order. An empty list means no inconsistency was found among the
        *declared, parseable* units (it is not a proof of correctness, since
        unknown units are skipped).
    """
    species_dim = {name: parse_units(u) for name, u in model.species_units.items()}
    param_dim = {name: parse_units(u) for name, u in model.parameter_units.items()}
    condition_dim = {name: parse_units(u) for name, u in model.condition_units.items()}
    warnings: list = []
    inv_time: dict = {}
    unit_species = _unit_stoichiometry_species(model) if check_stoichiometry else {}
    for i, (name, ast) in enumerate(zip(model.reaction_names, model.rate_asts, strict=True)):
        warnings.extend(
            check_rate_units(
                ast,
                name,
                species_dim,
                param_dim,
                condition_dim,
                check_root=check_root,
            )
        )
        # Record each rate's inverse-time token for the cross-reaction check
        # below (reuse the same root inference; cheap and advisory).
        root = _infer(ast, _Ctx(name, species_dim, param_dim, condition_dim, []))
        if root is not None:
            inv = [k for k, v in root.as_dict().items() if k in TIME_TOKENS and v < 0]
            if len(inv) == 1:
                inv_time[name] = inv[0]
            if i in unit_species:
                issue = _stoichiometry_issue(root, unit_species[i], species_dim)
                if issue is not None:
                    warnings.append(UnitWarning(name, "stoichiometry", issue))

    # Cross-reaction time-unit consistency. Every rate constant drives dC/dt
    # against the *same* integration time, so all rates must share one
    # inverse-time unit. A model mixing, say, 1/d and 1/s rates is malformed --
    # its RHS sums terms on inconsistent time bases -- yet each such rate passes
    # the per-rate root check on its own. Flag the disagreement once, at model
    # scope, so an author sees it. (Runs whenever the roots are determinable,
    # independent of ``check_root``.)
    distinct = set(inv_time.values())
    if len(distinct) > 1:
        detail = (
            "rate constants disagree on the time unit, so the RHS is not "
            "dimensionally consistent: "
            + ", ".join(f"{r} -> 1/{u}" for r, u in sorted(inv_time.items()))
        )
        warnings.append(UnitWarning("(model)", "time unit", detail))
    if not include_acknowledged:
        acknowledged = getattr(model, "units_acknowledged", None) or {}
        warnings = [w for w in warnings if w.reaction not in acknowledged]
    return warnings


__all__ = [
    "CELSIUS_SPELLINGS",
    "DIMENSIONLESS",
    "TIME_TOKENS",
    "UNIT_SYMBOLS",
    "_CURRENCY_TOKENS",
    "_LENGTH_TOKEN",
    "_MASS_TOKENS",
    "_MICRO_SPELLINGS",
    "_NUMBER_RE",
    "_PREFIXED_BASES",
    "_PREFIXED_SYMBOLS",
    "_PREFIXES",
    "_SUPERSCRIPT_TO_ASCII",
    "_TO_BASE",
    "_VOLUME_LITRE",
    "_WORD_RE",
    "Dimension",
    "UnitWarning",
    "_Ctx",
    "_DeclaresDimension",
    "_ParseError",
    "_ProductParser",
    "_additive_terms",
    "_comparable",
    "_drop_currency",
    "_has_currency",
    "_infer",
    "_is_literal_half_saturation",
    "_lex",
    "_match_longest",
    "_normalise_molarity",
    "_param_dim",
    "_parse_product",
    "_read_exponent",
    "_root_issue",
    "_same_quantity",
    "_stoichiometry_issue",
    "_tokenize_word",
    "_unit_stoichiometry_species",
    "check_model_units",
    "check_rate_units",
    "check_time_unit",
    "conversion_factor",
    "parse_units",
    "to_base_units",
    "unit_base",
    "units_match",
]
