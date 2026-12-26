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

from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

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
from aquakin.core.param_expressions import ParamExpression
from aquakin.core.parser import parse_rate_expression
from aquakin.core.per_model import per_model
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
    # What left a dimension undetermined (a leaf with no readable unit, a rate
    # function that declares no dimension), each named once, in the order met.
    unknown: list = field(default_factory=list)
    # Each parameter read, by its namespaced name, with its dimension.
    params: dict = field(default_factory=dict)
    # Take a leaf or a power of unknown unit for a pure number, so what the
    # other factors say of the result is not lost with it.
    assume_numbers: bool = False

    def warn(self, location: str, detail: str) -> None:
        self.warnings.append(UnitWarning(self.reaction, location, detail))

    def unknown_because(self, what: str) -> None:
        if what not in self.unknown:
            self.unknown.append(what)


def _param_dim(ctx: _Ctx, local_name: str) -> Dimension | None:
    """Resolve a (local) parameter name to its declared dimension, through
    :func:`~aquakin.core.context.resolve_param_key`."""
    key = resolve_param_key(local_name, ctx.reaction, ctx.param_dim)
    if key is None:
        return None
    ctx.params[key] = ctx.param_dim[key]
    return ctx.params[key]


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


def _mismatch(a: Dimension | None, b: Dimension | None) -> str | None:
    """How two units that must be the same quantity differ, or ``None``.

    The one comparison of the rate audit: scale-aware and currency-aware as
    :func:`_same_quantity` (``mg/L`` is ``g/m3``; a currency is compared only
    when both state one), so it agrees with every other unit comparison in the
    package. ``None`` also when either side is unknown. A pair of the same
    quantity on different scales says so, with the factor between them.
    """
    if a is None or b is None or _same_quantity(a, b):
        return None
    if not (_has_currency(a) and _has_currency(b)):
        a_cmp, b_cmp = _drop_currency(a), _drop_currency(b)
    else:
        a_cmp, b_cmp = a, b
    (base_a, fa), (base_b, fb) = to_base_units(a_cmp), to_base_units(b_cmp)
    if base_a == base_b:
        return f"{a} vs {b}, the same quantity on scales a factor of {fb / fa:g} apart"
    return f"{a} vs {b}"


def _is_temperature(dim: Dimension) -> bool:
    """Whether ``dim`` is a temperature (``K``), the one dimensioned exponent the
    audit accepts: the empirical correction ``theta ** (T - T_ref)``."""
    return dim.as_dict() == {"K": 1}


def _infer_leaf(node: ASTNode, ctx: _Ctx) -> Dimension | None:
    """A species, parameter or condition leaf: its declared unit, or ``None``
    (recorded in ``ctx.unknown``) when it has no readable one."""
    if isinstance(node, SpeciesNode):
        dim, what = ctx.species_dim.get(node.name), f"species '{node.name}'"
    elif isinstance(node, ParamNode):
        dim, what = _param_dim(ctx, node.name), f"parameter '{node.name}'"
    else:
        assert isinstance(node, ConditionNode)
        dim, what = ctx.condition_dim.get(node.field_name), f"condition '{node.field_name}'"
    if dim is None:
        ctx.unknown_because(what)
        return DIMENSIONLESS if ctx.assume_numbers else None
    return dim


def _infer_same_units(node: ASTNode, ctx: _Ctx) -> Dimension | None:
    """``+`` / ``-`` / ``max`` / ``min``: the operands must be the same quantity,
    and the result carries it.

    A bare numeric literal adopts its sibling's dimension silently: in a sum it
    is a deliberate regulariser (``[S_va] + [S_bu] + 1e-6`` guards a division),
    in ``max(0, .)`` a clip, in ``min(c, .)`` a ceiling, not a dropped factor.
    A *dimensionless-returning function* (Monod, pH switch) is not a literal and
    is still compared with a dimensioned sibling.
    """
    if isinstance(node, (AddNode, SubtractNode)):
        left, right = node.left, node.right
        location = "'+' operands" if isinstance(node, AddNode) else "'-' operands"
        what = "added/subtracted terms"
    else:
        assert isinstance(node, (MaxNode, MinNode))
        left, right = node.a, node.b
        name = "max" if isinstance(node, MaxNode) else "min"
        location, what = f"'{name}' operands", f"{name}() operands"
    lo, ro = _infer(left, ctx), _infer(right, ctx)
    if isinstance(left, ConstantNode):
        return ro
    if isinstance(right, ConstantNode):
        return lo
    detail = _mismatch(lo, ro)
    if detail is not None:
        ctx.warn(location, f"{what} differ in units: {detail}")
    # Prefer a known side, so the rest of the expression can still be checked.
    if ctx.assume_numbers and lo is not None and lo.is_dimensionless:
        return ro if ro is not None else lo
    return lo if lo is not None else ro


def _infer_quotient(node: ASTNode, ctx: _Ctx) -> Dimension | None:
    """``*``, ``/`` and ``safe_div`` (whose zero-guard changes a value, never
    the units)."""
    if isinstance(node, MultiplyNode):
        lo, ro = _infer(node.left, ctx), _infer(node.right, ctx)
        return None if lo is None or ro is None else lo * ro
    if isinstance(node, SafeDivideNode):
        lo, ro = _infer(node.num, ctx), _infer(node.denom, ctx)
        return None if lo is None or ro is None else lo / ro
    assert isinstance(node, DivideNode)
    ro = _infer(node.right, ctx)
    if _is_literal_half_saturation(node):
        # ``c / (c + X)``: an inhibition switch with its half-saturation
        # constant written as a bare literal. The literal carries the summand's
        # units (it is added to ``X``), so the ratio is dimensionless rather
        # than ``1 / [X]``.
        return None if ro is None else DIMENSIONLESS
    lo = _infer(node.left, ctx)
    return None if lo is None or ro is None else lo / ro


def _infer_power(node: PowerNode, ctx: _Ctx) -> Dimension | None:
    """``base ** exponent``.

    An exponent of literals only (``2``, ``-1``, ``1/2``) is folded to its value
    and raises the base's units to it. Any other exponent has no static value,
    so the result's units would depend on it unless the base is dimensionless:
    the exponent must be dimensionless (or a temperature, the empirical
    ``theta ** (T - 20)``), and so must the base, and the result is then
    dimensionless.
    """
    base = _infer(node.left, ctx)
    exponent = constant_value(node.right)
    if exponent is not None:
        return None if base is None else base ** Fraction(exponent).limit_denominator(1000)
    dx = _infer(node.right, ctx)
    if dx is not None and not dx.is_dimensionless and not _is_temperature(dx):
        ctx.warn("'**' exponent", f"a computed exponent must be dimensionless: found {dx}")
    if base is None:
        return None
    if not base.is_dimensionless:
        ctx.warn(
            "'**' base",
            f"a computed exponent needs a dimensionless base, or the result's units "
            f"depend on the exponent's value: found {base}",
        )
        ctx.unknown_because("a computed exponent of a dimensioned base")
        return DIMENSIONLESS if ctx.assume_numbers else None
    return DIMENSIONLESS


def _infer_monod(node: ASTNode, ctx: _Ctx) -> Dimension:
    """A Monod-family term: dimensionless, with its saturation argument (or
    ratio) and half-saturation constant the same quantity."""
    if isinstance(node, (MonodNode, MonodInhibitionNode)):
        detail = _mismatch(_infer(node.X, ctx), _infer(node.K, ctx))
        if detail is not None:
            ctx.warn(
                "Monod term",
                f"saturation argument and half-saturation constant differ in units: {detail}",
            )
        return DIMENSIONLESS
    assert isinstance(node, (MonodRatioNode, MonodInhibitionRatioNode))
    da, db, dk = _infer(node.A, ctx), _infer(node.B, ctx), _infer(node.K, ctx)
    detail = _mismatch(None if da is None or db is None else da / db, dk)
    if detail is not None:
        ctx.warn(
            "Monod-ratio term",
            f"saturation ratio and half-saturation constant differ in units: {detail}",
        )
    return DIMENSIONLESS


def _infer_transcendental(node: ASTNode, ctx: _Ctx) -> Dimension | None:
    """``exp`` / ``log`` (dimensionless argument and result) and ``sqrt``
    (halves the argument's dimension, exactly as ``** 0.5`` does)."""
    assert isinstance(node, _TRANSCENDENTALS)
    dx = _infer(node.x, ctx)
    if isinstance(node, SqrtNode):
        return None if dx is None else dx ** Fraction(1, 2)
    # You cannot exponentiate a concentration: this catches an attenuation
    # written ``exp(-a * z)`` with ``a`` in the wrong units, or a free-energy
    # term missing its RT.
    name = "exp" if isinstance(node, ExpNode) else "log"
    if dx is not None and not dx.is_dimensionless:
        ctx.warn(f"'{name}' argument", f"{name}() argument is not dimensionless: {dx}")
    return DIMENSIONLESS


_LEAVES = (SpeciesNode, ParamNode, ConditionNode)
_SAME_UNITS = (AddNode, SubtractNode, MaxNode, MinNode)
_QUOTIENTS = (MultiplyNode, DivideNode, SafeDivideNode)
_MONODS = (MonodNode, MonodInhibitionNode, MonodRatioNode, MonodInhibitionRatioNode)
_TRANSCENDENTALS = (ExpNode, LogNode, SqrtNode)


def _infer(node: ASTNode, ctx: _Ctx) -> Dimension | None:
    """Infer the dimension of a rate sub-expression, accumulating warnings.

    Returns ``None`` when it cannot be determined (a leaf with no readable
    unit, a rate function that declares no dimension), which propagates so the
    root check is skipped rather than guessed; what caused it is recorded in
    ``ctx.unknown``.
    """
    if isinstance(node, ConstantNode):
        return DIMENSIONLESS
    if isinstance(node, _LEAVES):
        return _infer_leaf(node, ctx)
    if isinstance(node, NegateNode):
        return _infer(node.operand, ctx)
    if isinstance(node, _SAME_UNITS):
        return _infer_same_units(node, ctx)
    if isinstance(node, _QUOTIENTS):
        return _infer_quotient(node, ctx)
    if isinstance(node, PowerNode):
        return _infer_power(node, ctx)
    if isinstance(node, _MONODS):
        return _infer_monod(node, ctx)
    if isinstance(node, _TRANSCENDENTALS):
        return _infer_transcendental(node, ctx)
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
    name = type(node).__name__
    if isinstance(node, _DeclaresDimension):
        dim = node.DIMENSION(tuple(_infer(c, ctx) for c in node.children()))
        if dim is None:
            ctx.unknown_because(f"rate function {name} (its DIMENSION gave none)")
        return dim
    # Anything else is an unknown dimension: the check is skipped for this
    # subexpression rather than guessed at. This is the safe default for a
    # registered function that declares no rule.
    ctx.unknown_because(f"rate function {name} (it declares no DIMENSION)")
    return None


# Time tokens recognized in the canonical "concentration per time" root form.
# Public: ``CompiledModel.time_unit`` reads the inverse-time token against it.
TIME_TOKENS = {"d", "s", "h", "min"}
_MASS_TOKENS = {*_PREFIXED_BASES, *_PREFIXED_SYMBOLS}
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


def _coefficient_dims(model, species_dim: dict, param_dim: dict, condition_dim: dict) -> dict:
    """``{reaction index: {species: coefficient dimension or None}}`` of every
    nonzero stoichiometric coefficient.

    A number is dimensionless; a coefficient written as an expression has the
    units its parameters give it (``None`` when they are unreadable), so a
    parameter that declares a conversion (``kg/g``) carries it.
    """
    stoich = np.asarray(model.stoich_matrix)
    out: dict = {}
    for i, j in zip(*np.nonzero(stoich), strict=True):
        out.setdefault(int(i), {})[model.species[int(j)]] = DIMENSIONLESS
    for i, j, expr in model.stoich_dynamic:
        dim = None
        if isinstance(expr, ParamExpression):
            ctx = _Ctx(model.reaction_names[i], species_dim, param_dim, condition_dim, [])
            dim = _infer(expr.ast, ctx)
        out.setdefault(int(i), {})[model.species[int(j)]] = dim
    return out


def _stoichiometry_scale_issue(coefficients: dict, species_dim: dict) -> str | None:
    """Species of one reaction whose coefficients imply different scales.

    A species changes by its coefficient times the rate, so ``unit / coefficient``
    is the concentration unit the rate must have. Two species measured in the
    same quantity (a mass, or an amount, per volume; the currencies may differ,
    since a yield converts between them) must imply the same scale: with
    ``S`` in ``g/m3``, ``X`` in ``kg/m3`` and a numeric yield, one of them
    changes 1000 times too fast. Returns a message, or ``None``.
    """
    by_base: dict = {}
    for sp, coeff in coefficients.items():
        dim = species_dim.get(sp)
        if dim is None or coeff is None:
            continue
        base, factor = to_base_units(_drop_currency(dim / coeff))
        by_base.setdefault(base, []).append((sp, dim, factor))
    for entries in by_base.values():
        factors = {round(f, 12) for _, _, f in entries}
        if len(factors) > 1:
            listing = ", ".join(f"'{sp}' in {dim}" for sp, dim, _ in entries)
            return (
                f"its species are on different scales of one quantity ({listing}), "
                f"but a coefficient converts between them only if it declares the "
                f"units of the conversion"
            )
    return None


def _model_dims(model) -> tuple[dict, dict, dict]:
    """The parsed units of a model's species, parameters and conditions, each
    ``{name: Dimension or None}``."""
    return (
        {name: parse_units(u) for name, u in model.species_units.items()},
        {name: parse_units(u) for name, u in model.parameter_units.items()},
        {name: parse_units(u) for name, u in model.condition_units.items()},
    )


def expression_dimension(
    expression: str | ASTNode, parameter_units: dict[str, str]
) -> Dimension | None:
    """The dimension an expression of parameters and numbers has, from the
    parameters' declared units, as the units audit infers a coefficient's.

    Parameters
    ----------
    expression : str or ASTNode
        The expression (a single parameter's name included), or its parsed tree.
    parameter_units : dict[str, str]
        The parameters' declared units, by name (model-level names).

    Returns
    -------
    Dimension or None
        ``None`` when it cannot be determined (a parameter with no readable
        unit).
    """
    param_dim = {name: parse_units(unit) for name, unit in parameter_units.items()}
    tree = parse_rate_expression(expression) if isinstance(expression, str) else expression
    return _infer(tree, _Ctx("", {}, param_dim, {}, []))


def _reaction_contexts(
    model, *, assume_numbers: bool = False
) -> list[tuple[_Ctx, Dimension | None]]:
    """Each reaction's rate audited once: its context (findings, and what was
    left undetermined) and its rate's dimension, in reaction order."""
    dims = _model_dims(model)
    out = []
    for name, ast in zip(model.reaction_names, model.rate_asts, strict=True):
        ctx = _Ctx(name, *dims, [], assume_numbers=assume_numbers)
        out.append((ctx, _infer(ast, ctx)))
    return out


def _inverse_times(dim: Dimension) -> set[str]:
    """The time units ``dim`` is per: ``{"d"}`` for ``g/m3/d``."""
    return {token for token, power in dim.tokens if token in TIME_TOKENS and power < 0}


# Every solve asks, several times, and a large model takes 20 ms.
# Read through :func:`~aquakin.core.per_model.per_model`.
_CLOCKS: dict = {}


def rate_clocks(model) -> tuple[frozenset[str], tuple[str, ...]]:
    """The time units a model's rates are per, and the parameters that hide one.

    Each reaction's rate gives its unit, worked out from what it reads, so a
    parameter that is per time without being a rate constant (a light
    half-saturation in ``umol/m2/s``, a diffusivity) cancels as it does in the
    rate. In a rate with a unit that is missing or cannot be read, that unit is
    taken for a pure number, as a correction factor's is, and only a time unit that
    a parameter states counts. There may then be none: the time may be in the unit
    that cannot be read.

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    clocks : frozenset of str
        More than one when the rates disagree, none when no unit says.
    unreadable : tuple of str
        ``"k in 'per fortnight'"`` for each parameter whose declared unit cannot be
        read, in a rate whose unit is therefore not certain.
    """
    units = (model.species_units, model.parameter_units, model.condition_units)
    declared = tuple(tuple(names.items()) for names in units)
    known = per_model(_CLOCKS, model, dict)
    if declared not in known:  # the first read, or a model whose units were edited
        known.clear()
        known[declared] = _find_rate_clocks(model)
    return known[declared]


def _find_rate_clocks(model) -> tuple[frozenset[str], tuple[str, ...]]:
    """:func:`rate_clocks`, worked out."""
    clocks: set[str] = set()
    unreadable: dict[str, None] = {}
    filled = _reaction_contexts(model, assume_numbers=True)
    for (ctx, root), (_, rate) in zip(_reaction_contexts(model), filled, strict=True):
        known = [dim for dim in ctx.params.values() if dim is not None]
        stated = set().union(*map(_inverse_times, known))
        hidden = [
            f"{name} in {model.parameter_units[name]!r}"
            for name, dim in ctx.params.items()
            if root is None and dim is None and model.parameter_units.get(name, "").strip()
        ]
        if root is not None:
            found = _inverse_times(root)
            if len(found) != 1:
                found = stated or found
        elif rate is None:
            found = stated
        else:
            # Only a time a parameter states counts: a condition's (a light, a
            # shear) may stand beside a rate constant that cannot be read.
            timed = {t for dim in known for t, _ in dim.tokens if t in TIME_TOKENS}
            found = _inverse_times(rate) & timed
            if not found and not hidden:
                found = stated
        clocks |= found
        unreadable.update(dict.fromkeys(hidden))
    return frozenset(clocks), tuple(unreadable)


def _time_unit_finding(roots: dict) -> UnitWarning | None:
    """The cross-reaction time-unit check over ``{reaction: rate dimension}``.

    Every rate constant drives dC/dt against the *same* integration time, so all
    rates must share one inverse-time unit. A model mixing, say, 1/d and 1/s
    rates is malformed -- its RHS sums terms on inconsistent time bases -- yet
    each such rate passes the per-rate root check on its own, so the
    disagreement is reported once, at model scope.
    """
    inv_time = {}
    for name, root in roots.items():
        inv = _inverse_times(root)
        if len(inv) == 1:
            (inv_time[name],) = inv
    if len(set(inv_time.values())) <= 1:
        return None
    detail = (
        "rate constants disagree on the time unit, so the RHS is not "
        "dimensionally consistent: "
        + ", ".join(f"{r} -> 1/{u}" for r, u in sorted(inv_time.items()))
    )
    return UnitWarning("(model)", "time unit", detail)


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
        Whether to also check each reaction's stoichiometry: the rate against
        the species whose coefficient is a fixed ``+1`` or ``-1`` (such a
        species changes by exactly the rate, so the rate must be in its
        concentration per time; flagged only when the rate matches none of
        them), and the species' scales against each other (species of one
        quantity, such as ``g/m3`` and ``kg/m3``, must imply the same scale
        once each is divided by its coefficient's units, so a numeric yield
        between them is flagged). The currencies of other coefficients are not
        checked (yields and conversion factors legitimately cross them).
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
        *declared, parseable* units, not that the model is consistent: what
        could not be checked is reported by :func:`units_coverage`.
    """
    species_dim = _model_dims(model)[0]
    unit_species = _unit_stoichiometry_species(model) if check_stoichiometry else {}
    coefficients = _coefficient_dims(model, *_model_dims(model)) if check_stoichiometry else {}
    warnings: list = []
    roots: dict = {}
    for i, (ctx, root) in enumerate(_reaction_contexts(model)):
        warnings.extend(ctx.warnings)
        if root is not None:
            roots[ctx.reaction] = root
            issue = _root_issue(root) if check_root else None
            if issue is not None:
                warnings.append(UnitWarning(ctx.reaction, "rate root", issue))
            if i in unit_species:
                issue = _stoichiometry_issue(root, unit_species[i], species_dim)
                if issue is not None:
                    warnings.append(UnitWarning(ctx.reaction, "stoichiometry", issue))
        issue = _stoichiometry_scale_issue(coefficients.get(i, {}), species_dim)
        if issue is not None:
            warnings.append(UnitWarning(ctx.reaction, "stoichiometry scale", issue))
    time_finding = _time_unit_finding(roots)
    if time_finding is not None:
        warnings.append(time_finding)
    if not include_acknowledged:
        acknowledged = getattr(model, "units_acknowledged", None) or {}
        warnings = [w for w in warnings if w.reaction not in acknowledged]
    return warnings


@dataclass(frozen=True)
class UnitsCoverage:
    """What :func:`check_model_units` could check in a model's rates.

    A reaction is *checked* when its rate's units were determined with every
    unit it reads readable; otherwise the check skipped part of it, and
    ``unchecked`` names what stopped it.

    Attributes
    ----------
    checked : tuple of str
        The reactions whose rate was checked in full, in reaction order.
    unchecked : dict of str to tuple of str
        Each other reaction, with what left its units undetermined: a
        ``species``, ``parameter`` or ``condition`` with no readable unit, or a
        rate function that declares no dimension.
    """

    checked: tuple[str, ...]
    unchecked: dict[str, tuple[str, ...]]

    @property
    def complete(self) -> bool:
        """Whether every reaction was checked in full."""
        return not self.unchecked

    def __str__(self) -> str:
        n = len(self.checked) + len(self.unchecked)
        lines = [f"{len(self.checked)} of {n} reactions checked in full"]
        lines += [f"  {r}: {', '.join(why)}" for r, why in self.unchecked.items()]
        return "\n".join(lines)


def units_coverage(model) -> UnitsCoverage:
    """Report which reactions' rates the unit audit could check in full.

    :func:`check_model_units` skips a sub-expression whose units it cannot
    determine, so an empty list of findings alone does not say the model is
    consistent. This says how much was checked, and what (a unit left blank or
    unreadable, a rate function without a dimension rule) kept the rest from
    being checked.

    Parameters
    ----------
    model : CompiledModel
        The compiled model.

    Returns
    -------
    UnitsCoverage
        The fully checked reactions, and each other reaction with what stopped it.

    Examples
    --------
    >>> net = aquakin.load_model("asm1")
    >>> print(aquakin.units_coverage(net))
    8 of 8 reactions checked in full
    """
    checked: list[str] = []
    unchecked: dict[str, tuple[str, ...]] = {}
    for ctx, root in _reaction_contexts(model):
        if root is not None and not ctx.unknown:
            checked.append(ctx.reaction)
        else:
            unchecked[ctx.reaction] = tuple(ctx.unknown)
    return UnitsCoverage(tuple(checked), unchecked)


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
    "_WORD_RE",
    "Dimension",
    "UnitWarning",
    "UnitsCoverage",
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
    "units_coverage",
    "units_match",
]
