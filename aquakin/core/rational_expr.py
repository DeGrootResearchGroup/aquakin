"""Exact rational expressions: the algebra a model's exported reaction term is written in.

An expression is a tree of rational numbers (:class:`fractions.Fraction`),
symbols, sums, products and integer powers, so every expression is a rational
function of its symbols with rational coefficients. That is the class of
systems for which structural identifiability has exact algebraic tests.

The builders :func:`add`, :func:`mul`, :func:`power`, :func:`neg` and
:func:`divide` fold constants exactly, flatten nested sums and products and
collect the powers of each symbol in a product; they do not expand, so an
expression stays close to the rate law it came from. :func:`rational_power`
takes a fractional power where the result is still rational. Division is a product with a ``-1`` power of the denominator.

:func:`evaluate` computes an expression in any field whose elements support
``+``, ``*`` and integer ``**`` (negative exponents included): exact rationals
by default, or another field through its ``constant`` argument.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

SymbolKind = Literal["state", "parameter"]


@dataclass(frozen=True)
class Const:
    """A rational constant.

    Attributes
    ----------
    value : Fraction
        The constant's exact value.
    """

    value: Fraction


@dataclass(frozen=True)
class Symbol:
    """A state or a parameter.

    Attributes
    ----------
    kind : {"state", "parameter"}
        What the symbol stands for; a state and a parameter may share a name.
    name : str
        The species name or the stored (namespaced) parameter name.
    """

    kind: SymbolKind
    name: str


@dataclass(frozen=True)
class Sum:
    """A sum of two or more terms, none of them a sum."""

    terms: tuple[Expr, ...]


@dataclass(frozen=True)
class Product:
    """A product of two or more factors, none of them a product, at most one constant."""

    factors: tuple[Expr, ...]


@dataclass(frozen=True)
class Power:
    """A non-constant base raised to an integer other than 0 and 1."""

    base: Expr
    exponent: int


Expr = Const | Symbol | Sum | Product | Power

ZERO = Const(Fraction(0))
ONE = Const(Fraction(1))


def add(*terms: Expr) -> Expr:
    """The sum of ``terms``: nested sums flattened, constants folded, zeros dropped.

    Parameters
    ----------
    *terms : Expr
        The terms.

    Returns
    -------
    Expr
        ``0`` for no terms, the term itself for one, else a :class:`Sum`.
    """
    flat: list[Expr] = []
    constant = Fraction(0)
    for term in terms:
        for t in term.terms if isinstance(term, Sum) else (term,):
            if isinstance(t, Const):
                constant += t.value
            else:
                flat.append(t)
    if constant:
        flat.append(Const(constant))
    if not flat:
        return ZERO
    return flat[0] if len(flat) == 1 else Sum(tuple(flat))


def mul(*factors: Expr) -> Expr:
    """The product of ``factors``: nested products flattened, constants folded,
    and the powers of each symbol collected into one.

    A zero constant makes the whole product zero, whatever the other factors.
    Collecting ``x * x**-1`` into 1 holds wherever ``x`` is nonzero, which is
    where an exported rate law is defined.

    Parameters
    ----------
    *factors : Expr
        The factors.

    Returns
    -------
    Expr
        ``1`` for no factors, ``0`` if a constant factor is zero, the factor
        itself for one, else a :class:`Product` with its constant first.
    """
    others: list[Expr] = []
    exponents: dict[Symbol, int] = {}
    constant = Fraction(1)
    for factor in factors:
        for f in factor.factors if isinstance(factor, Product) else (factor,):
            if isinstance(f, Const):
                constant *= f.value
            elif isinstance(f, Symbol):
                exponents[f] = exponents.get(f, 0) + 1
            elif isinstance(f, Power) and isinstance(f.base, Symbol):
                exponents[f.base] = exponents.get(f.base, 0) + f.exponent
            else:
                others.append(f)
    if constant == 0:
        return ZERO
    flat = [power(symbol, e) for symbol, e in exponents.items() if e != 0] + others
    if constant != 1 or not flat:
        flat.insert(0, Const(constant))
    return flat[0] if len(flat) == 1 else Product(tuple(flat))


def power(base: Expr, exponent: int) -> Expr:
    """``base ** exponent`` for an integer exponent.

    A constant base is folded exactly; a power of a power multiplies the
    exponents; exponent 0 gives 1 and exponent 1 the base. These identities
    hold wherever the base is nonzero, which is where an exported rate law is
    defined.

    Parameters
    ----------
    base : Expr
        The base.
    exponent : int
        The exponent.

    Returns
    -------
    Expr
        The power.

    Raises
    ------
    ZeroDivisionError
        If ``base`` is the constant 0 and ``exponent`` is negative.
    """
    if isinstance(base, Const):
        return Const(base.value**exponent)
    if exponent == 0:
        return ONE
    if exponent == 1:
        return base
    if isinstance(base, Power):
        return power(base.base, base.exponent * exponent)
    return Power(base, exponent)


def rational_power(base: Expr, exponent: Fraction) -> Expr | None:
    """``base ** exponent`` for a rational exponent, when that is rational.

    A root is taken factor by factor: of a constant when it is an exact
    rational root, of a power when the exponents multiply to an integer
    (``(r**2) ** (1/2)`` is ``r``). That takes the base to be positive, the
    domain on which a fractional power is real.

    Parameters
    ----------
    base : Expr
        The base, positive wherever the expression is evaluated.
    exponent : Fraction
        The exponent.

    Returns
    -------
    Expr or None
        The power, or ``None`` when it is not a rational function of the
        base's symbols (``x ** (1/2)``, ``2 ** (1/2)``).
    """
    if exponent.denominator == 1:
        return power(base, int(exponent))
    if isinstance(base, Const):
        root = _exact_root(base.value, exponent.denominator)
        return None if root is None else Const(root**exponent.numerator)
    if isinstance(base, Symbol):
        return None
    if isinstance(base, Power):
        combined = base.exponent * exponent
        return power(base.base, int(combined)) if combined.denominator == 1 else None
    if isinstance(base, Product):
        parts = [rational_power(f, exponent) for f in base.factors]
        return None if any(p is None for p in parts) else mul(*(p for p in parts if p is not None))
    return None


def _exact_root(value: Fraction, degree: int) -> Fraction | None:
    """The positive ``degree``-th root of ``value`` when it is rational, else ``None``."""
    if value <= 0:
        return None
    parts = [_integer_root(n, degree) for n in (value.numerator, value.denominator)]
    if parts[0] is None or parts[1] is None:
        return None
    return Fraction(parts[0], parts[1])


def _integer_root(n: int, degree: int) -> int | None:
    """The ``degree``-th root of the positive integer ``n`` when it is an integer.

    Newton's iteration in integers from an upper bound, which decreases to
    ``floor(n ** (1/degree))`` exactly however large ``n`` is.
    """
    x = 1 << -(-n.bit_length() // degree)
    while True:
        y = ((degree - 1) * x + n // x ** (degree - 1)) // degree
        if y >= x:
            return x if x**degree == n else None
        x = y


def neg(x: Expr) -> Expr:
    """``-x``."""
    return mul(Const(Fraction(-1)), x)


def divide(numerator: Expr, denominator: Expr) -> Expr:
    """``numerator / denominator``, as ``numerator * denominator ** -1``.

    Raises
    ------
    ZeroDivisionError
        If ``denominator`` is the constant 0.
    """
    return mul(numerator, power(denominator, -1))


def symbols(expr: Expr) -> set[Symbol]:
    """The symbols ``expr`` contains.

    Parameters
    ----------
    expr : Expr
        The expression.

    Returns
    -------
    set[Symbol]
        Every :class:`Symbol` in the tree.
    """
    if isinstance(expr, Symbol):
        return {expr}
    if isinstance(expr, Const):
        return set()
    return set().union(*(symbols(child) for child in _children(expr)))


def substitute(expr: Expr, values: Mapping[Symbol, Expr]) -> Expr:
    """``expr`` with each symbol in ``values`` replaced by its expression.

    Parameters
    ----------
    expr : Expr
        The expression.
    values : Mapping[Symbol, Expr]
        The replacements; other symbols are kept.

    Returns
    -------
    Expr
        The result, simplified as :func:`add`, :func:`mul` and :func:`power`
        simplify.

    Examples
    --------
    >>> k, x = Symbol("parameter", "k"), Symbol("state", "x")
    >>> substitute(add(mul(k, x), k), {k: Const(Fraction(2))})
    Sum(terms=(Product(factors=(Const(value=Fraction(2, 1)), Symbol(kind='state', name='x'))), Const(value=Fraction(2, 1))))
    """
    if isinstance(expr, Symbol):
        return values.get(expr, expr)
    if isinstance(expr, Const):
        return expr
    if isinstance(expr, Sum):
        return add(*(substitute(t, values) for t in expr.terms))
    if isinstance(expr, Product):
        return mul(*(substitute(f, values) for f in expr.factors))
    return power(substitute(expr.base, values), expr.exponent)


def _children(expr: Sum | Product | Power) -> tuple[Expr, ...]:
    if isinstance(expr, Sum):
        return expr.terms
    if isinstance(expr, Product):
        return expr.factors
    return (expr.base,)


def evaluate(
    expr: Expr,
    values: Mapping[Symbol, Any],
    constant: Callable[[Fraction], Any] = lambda q: q,
) -> Any:
    """The value of ``expr`` with each symbol replaced by its value.

    Parameters
    ----------
    expr : Expr
        The expression.
    values : Mapping[Symbol, Any]
        A value for every symbol in ``expr``, each an element of the field the
        expression is evaluated in (a :class:`~fractions.Fraction` for exact
        rational arithmetic).
    constant : callable, optional
        Maps a rational constant into that field; the identity by default.

    Returns
    -------
    Any
        The value, an element of the same field.

    Raises
    ------
    KeyError
        If a symbol has no value.
    ZeroDivisionError
        If a denominator evaluates to zero.
    """
    if isinstance(expr, Const):
        return constant(expr.value)
    if isinstance(expr, Symbol):
        return values[expr]
    if isinstance(expr, Power):
        return evaluate(expr.base, values, constant) ** expr.exponent
    parts = [evaluate(child, values, constant) for child in _children(expr)]
    total = parts[0]
    for part in parts[1:]:
        total = total + part if isinstance(expr, Sum) else total * part
    return total


def to_text(expr: Expr, name: Callable[[Symbol], str], rational: str = "/") -> str:
    """Write ``expr`` in infix notation.

    Negative powers are written as division, and a non-integer constant as
    ``p/q``, or with another separator for a language in which ``/`` of two
    integers is not exact (Julia's ``p//q``).

    Parameters
    ----------
    expr : Expr
        The expression.
    name : callable
        The text written for each symbol.
    rational : str, default "/"
        The separator of a constant's numerator and denominator.

    Returns
    -------
    str
        The expression, parenthesized where precedence needs it.
    """
    if isinstance(expr, Const):
        q = expr.value
        return str(q.numerator) if q.denominator == 1 else f"{q.numerator}{rational}{q.denominator}"
    if isinstance(expr, Symbol):
        return name(expr)
    if isinstance(expr, Sum):
        text = to_text(expr.terms[0], name, rational)
        for term in expr.terms[1:]:
            written = to_text(term, name, rational)
            text += f" - {written[1:]}" if _is_negated(term, written) else f" + {written}"
        return text
    if isinstance(expr, Power):
        base = _operand(expr.base, name, rational)
        if expr.exponent < 0:
            return f"1/{base}" if expr.exponent == -1 else f"1/{base}^{-expr.exponent}"
        return f"{base}^{expr.exponent}"
    return _product_text(expr, name, rational)


def _product_text(expr: Product, name: Callable[[Symbol], str], rational: str) -> str:
    numerator: list[str] = []
    denominator: list[str] = []
    for factor in expr.factors:
        if isinstance(factor, Power) and factor.exponent < 0:
            text = to_text(power(factor.base, -factor.exponent), name, rational)
            denominator.append(text if _is_atom(factor.base, -factor.exponent) else f"({text})")
        elif isinstance(factor, Const) and factor.value == -1:
            numerator.append("-")
        else:
            numerator.append(_operand(factor, name, rational))
    sign = "-" if numerator and numerator[0] == "-" else ""
    num = "*".join(numerator[1:] if sign else numerator) or "1"
    text = sign + num
    if denominator:
        text += "/" + (
            "/".join(denominator) if len(denominator) == 1 else f"({'*'.join(denominator)})"
        )
    return text


def _is_atom(base: Expr, exponent: int) -> bool:
    """Whether ``base ** exponent`` is written without parentheses in a denominator:
    a symbol or any power binds tighter than division."""
    return isinstance(base, Symbol) or exponent != 1


def _operand(expr: Expr, name: Callable[[Symbol], str], rational: str) -> str:
    """``expr`` as an operand of a product or power: parenthesized unless a symbol
    or a non-negative integer."""
    text = to_text(expr, name, rational)
    if isinstance(expr, Symbol):
        return text
    if isinstance(expr, Const) and expr.value.denominator == 1 and expr.value >= 0:
        return text
    return f"({text})"


def _is_negated(term: Expr, written: str) -> bool:
    return written.startswith("-") and not isinstance(term, Sum)
