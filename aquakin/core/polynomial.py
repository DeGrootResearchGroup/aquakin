"""Exact multivariate polynomials and rational functions over the rationals.

A small arithmetic for deciding that a rational expression is identically zero:
an expression is expanded to a numerator and a denominator, each a sum of
monomials with :class:`~fractions.Fraction` coefficients, and it is zero exactly
when its expanded numerator has no term. Nothing is reduced to lowest terms,
since a zero test does not need it; the expansion is meant for small expressions
(a model's stoichiometric coefficients), not for whole right-hand sides.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from aquakin.core.modular import residue
from aquakin.core.rational_expr import Const, Expr, Power, Product, Sum, Symbol

# A monomial: each variable with its positive exponent, sorted by (kind, name).
Monomial = tuple[tuple[Symbol, int], ...]


def _key(symbol: Symbol) -> tuple[str, str]:
    return symbol.kind, symbol.name


def _times(a: Monomial, b: Monomial) -> Monomial:
    powers = dict(a)
    for v, n in b:
        powers[v] = powers.get(v, 0) + n
    return tuple(sorted(powers.items(), key=lambda item: _key(item[0])))


class Polynomial:
    """A polynomial with rational coefficients, as a map from monomial to coefficient.

    Parameters
    ----------
    terms : Mapping[Monomial, Fraction], optional
        The coefficients; zero ones are dropped.
    """

    __slots__ = ("terms",)

    def __init__(self, terms: Mapping[Monomial, Fraction] | None = None):
        self.terms: dict[Monomial, Fraction] = {
            m: Fraction(c) for m, c in (terms or {}).items() if c != 0
        }

    @classmethod
    def constant(cls, value: Fraction | int) -> Polynomial:
        """The constant polynomial ``value``."""
        return cls({(): Fraction(value)})

    @classmethod
    def variable(cls, symbol: Symbol) -> Polynomial:
        """The polynomial ``symbol``."""
        return cls({((symbol, 1),): Fraction(1)})

    def is_zero(self) -> bool:
        """Whether every coefficient is zero."""
        return not self.terms

    def __add__(self, other: Polynomial) -> Polynomial:
        terms = dict(self.terms)
        for m, c in other.terms.items():
            terms[m] = terms.get(m, Fraction(0)) + c
        return Polynomial(terms)

    def __neg__(self) -> Polynomial:
        return Polynomial({m: -c for m, c in self.terms.items()})

    def __sub__(self, other: Polynomial) -> Polynomial:
        return self + (-other)

    def __mul__(self, other: Polynomial) -> Polynomial:
        terms: dict[Monomial, Fraction] = {}
        for ma, ca in self.terms.items():
            for mb, cb in other.terms.items():
                m = _times(ma, mb)
                terms[m] = terms.get(m, Fraction(0)) + ca * cb
        return Polynomial(terms)

    def derivative(self, symbol: Symbol) -> Polynomial:
        """The partial derivative with respect to ``symbol``."""
        terms: dict[Monomial, Fraction] = {}
        for m, c in self.terms.items():
            powers = dict(m)
            n = powers.get(symbol, 0)
            if n == 0:
                continue
            if n == 1:
                del powers[symbol]
            else:
                powers[symbol] = n - 1
            key = tuple(sorted(powers.items(), key=lambda item: _key(item[0])))
            terms[key] = terms.get(key, Fraction(0)) + c * n
        return Polynomial(terms)

    def variables(self) -> set[Symbol]:
        """The variables that appear."""
        return {v for m in self.terms for v, _ in m}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Polynomial) and self.terms == other.terms

    __hash__ = None  # type: ignore[assignment]  # equal by value, and mutable through terms

    def __repr__(self) -> str:
        return f"Polynomial({self.to_text()!r})"

    def residue(self, values: Mapping[Symbol, int], q: int) -> int:
        """The value modulo the prime ``q`` with each variable at a residue.

        Parameters
        ----------
        values : Mapping[Symbol, int]
            A residue for every variable.
        q : int
            The prime.

        Returns
        -------
        int
            The value, in ``[0, q)``.

        Raises
        ------
        UnluckyPointError
            If a coefficient's denominator is divisible by ``q``.
        """
        total = 0
        for m, c in self.terms.items():
            term = residue(c, q)
            for v, n in m:
                term = term * pow(values[v], n, q) % q
            total = (total + term) % q
        return total

    def to_text(self, name: Callable[[Symbol], str] | None = None) -> str:
        """The polynomial as text: terms by degree, then by name, the constant
        last (``"2*a - 3/2*b*c - 1"``).

        Parameters
        ----------
        name : callable, optional
            Writes a variable; its name when omitted.

        Examples
        --------
        >>> from aquakin.core.rational_expr import Symbol
        >>> a, b = Polynomial.variable(Symbol("parameter", "a")), Polynomial.variable(Symbol("state", "b"))
        >>> (a * a * b - Polynomial.constant(Fraction(1, 2)) * a + Polynomial.constant(1)).to_text()
        '-1/2*a + a**2*b + 1'
        """
        if not self.terms:
            return "0"
        spell = name or (lambda v: v.name)

        def order(m: Monomial) -> tuple:
            return (not m, sum(n for _, n in m), _monomial_text(m, spell))

        parts = []
        for m in sorted(self.terms, key=order):
            c, text = self.terms[m], _monomial_text(m, spell)
            sign = "-" if c < 0 else "+"
            if not m:
                parts.append(f"{sign} {abs(c)}")
            elif abs(c) == 1:
                parts.append(f"{sign} {text}")
            else:
                parts.append(f"{sign} {abs(c)}*{text}")
        text = " ".join(parts)
        return text[2:] if text.startswith("+ ") else "-" + text[2:]


def _monomial_text(m: Monomial, spell: Callable[[Symbol], str]) -> str:
    return "*".join(spell(v) if n == 1 else f"{spell(v)}**{n}" for v, n in m)


@dataclass(frozen=True)
class RationalFunction:
    """A quotient of two polynomials, not reduced to lowest terms.

    Attributes
    ----------
    numerator : Polynomial
        The numerator.
    denominator : Polynomial
        The denominator, never the zero polynomial.
    """

    numerator: Polynomial
    denominator: Polynomial

    def is_zero(self) -> bool:
        """Whether the function is identically zero."""
        return self.numerator.is_zero()

    def __add__(self, other: RationalFunction) -> RationalFunction:
        return RationalFunction(
            self.numerator * other.denominator + other.numerator * self.denominator,
            self.denominator * other.denominator,
        )

    def __neg__(self) -> RationalFunction:
        return RationalFunction(-self.numerator, self.denominator)

    def __sub__(self, other: RationalFunction) -> RationalFunction:
        return self + (-other)

    def __mul__(self, other: RationalFunction) -> RationalFunction:
        return RationalFunction(
            self.numerator * other.numerator, self.denominator * other.denominator
        )

    def derivative(self, symbol: Symbol) -> RationalFunction:
        """The partial derivative with respect to ``symbol``, by the quotient rule."""
        n, d = self.numerator, self.denominator
        return RationalFunction(n.derivative(symbol) * d - n * d.derivative(symbol), d * d)

    def variables(self) -> set[Symbol]:
        """The variables that appear in the numerator or the denominator."""
        return self.numerator.variables() | self.denominator.variables()


def polynomial(p: Polynomial) -> RationalFunction:
    """A polynomial as a rational function with denominator one."""
    return RationalFunction(p, Polynomial.constant(1))


def rational_function(expr: Expr) -> RationalFunction:
    """An expression expanded to a numerator over a denominator.

    Parameters
    ----------
    expr : Expr
        A rational expression (:mod:`aquakin.core.rational_expr`).

    Returns
    -------
    RationalFunction
        The same function, with both parts expanded.
    """
    if isinstance(expr, Const):
        return polynomial(Polynomial.constant(expr.value))
    if isinstance(expr, Symbol):
        return polynomial(Polynomial.variable(expr))
    if isinstance(expr, Sum):
        out = rational_function(expr.terms[0])
        for term in expr.terms[1:]:
            out = out + rational_function(term)
        return out
    if isinstance(expr, Product):
        out = rational_function(expr.factors[0])
        for factor in expr.factors[1:]:
            out = out * rational_function(factor)
        return out
    assert isinstance(expr, Power), "every expression is a leaf, sum, product or power"
    base = rational_function(expr.base)
    out = polynomial(Polynomial.constant(1))
    for _ in range(abs(expr.exponent)):
        out = out * base
    if expr.exponent < 0:
        return RationalFunction(out.denominator, out.numerator)
    return out
