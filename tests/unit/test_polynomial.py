"""Exact polynomials and rational functions (``aquakin.core.polynomial``).

Each check is an identity known by hand: an expansion that must cancel, a
derivative in closed form, or one that must not cancel.
"""

from __future__ import annotations

from fractions import Fraction

from aquakin.core.polynomial import Polynomial, RationalFunction, polynomial, rational_function
from aquakin.core.rational_expr import Const, add, divide, mul, neg, power
from tests.helpers import exact_param, exact_state

X, K, Y = exact_state("x"), exact_param("K"), exact_param("Y")


def _rf(expr):
    return rational_function(expr)


def test_binomial_square_cancels_and_a_wrong_one_does_not():
    """(x + K)^2 - x^2 - 2 x K - K^2 = 0; dropping the cross term leaves 2 x K."""
    square = _rf(power(add(X, K), 2))
    rest = _rf(add(power(X, 2), mul(Const(Fraction(2)), X, K), power(K, 2)))
    assert (square - rest).is_zero()
    wrong = square - _rf(add(power(X, 2), power(K, 2)))
    assert not wrong.is_zero()
    assert wrong.numerator.terms == {((K, 1), (X, 1)): Fraction(2)}


def test_monod_derivative_in_closed_form():
    """d/dK [x / (K + x)] = -x / (K + x)^2, and d/dx = K / (K + x)^2."""
    monod = _rf(divide(X, add(K, X)))
    assert (monod.derivative(K) - _rf(neg(divide(X, power(add(K, X), 2))))).is_zero()
    assert (monod.derivative(X) - _rf(divide(K, power(add(K, X), 2)))).is_zero()


def test_negative_power_and_quotients_compare_exactly():
    """K^-2 * K^3 = K, and (1/Y) / (1/Y) = 1, as rational functions."""
    assert (_rf(mul(power(K, -2), power(K, 3))) - _rf(K)).is_zero()
    one = _rf(divide(power(Y, -1), power(Y, -1)))
    assert (one - polynomial(Polynomial.constant(1))).is_zero()


def test_polynomial_derivative_and_variables():
    """d/dK (3 K^2 x + x) = 6 K x; the variables of K x are {K, x}."""
    p = Polynomial({((K, 2), (X, 1)): Fraction(3), ((X, 1),): Fraction(1)})
    assert p.derivative(K).terms == {((K, 1), (X, 1)): Fraction(6)}
    assert p.derivative(Y).is_zero()
    assert (Polynomial.variable(K) * Polynomial.variable(X)).variables() == {K, X}


def test_rational_function_variables_cover_both_parts():
    """x / K reads x in the numerator and K in the denominator."""
    f = RationalFunction(Polynomial.variable(X), Polynomial.variable(K))
    assert f.variables() == {X, K}
