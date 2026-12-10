"""Exact polynomials and rational functions (``aquakin.core.polynomial``).

Each check is an identity known by hand: an expansion that must cancel, a
derivative in closed form, or one that must not cancel.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from aquakin.core.modular import UnluckyPointError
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


def test_equality_is_by_value():
    """Two expansions of one polynomial are equal; a different one is not, nor
    is a non-polynomial."""
    k, y = Polynomial.variable(K), Polynomial.variable(Y)
    assert (k + y) * (k - y) == k * k - y * y
    assert (k + y) * (k - y) != k * k + y * y
    assert k != "K"


def test_residue_is_the_value_modulo_the_prime():
    """3/2 K^2 x - 1 at K = 4, x = 5 is 119; modulo 7 that is 0, modulo 11 it is 9."""
    p = Polynomial.constant(Fraction(3, 2)) * Polynomial.variable(K) * Polynomial.variable(
        K
    ) * Polynomial.variable(X) - Polynomial.constant(1)
    assert p.residue({K: 4, X: 5}, 7) == 0
    assert p.residue({K: 4, X: 5}, 11) == 119 % 11
    assert Polynomial().residue({}, 7) == 0


def test_residue_refuses_a_denominator_the_prime_divides():
    with pytest.raises(UnluckyPointError, match="denominator divisible by 7"):
        Polynomial.constant(Fraction(1, 7)).residue({}, 7)


@pytest.mark.parametrize(
    ("poly", "text"),
    [
        (Polynomial(), "0"),
        (Polynomial.constant(Fraction(-3, 2)), "-3/2"),
        (-Polynomial.variable(K), "-K"),
        (
            Polynomial.variable(Y) * Polynomial.variable(K)
            + Polynomial.constant(2) * Polynomial.variable(Y)
            - Polynomial.constant(1),
            "2*Y + K*Y - 1",
        ),
        (Polynomial.variable(X) * Polynomial.variable(X) - Polynomial.variable(K), "-K + x**2"),
    ],
)
def test_text_orders_terms_by_degree_then_name(poly, text):
    assert poly.to_text() == text
    assert repr(poly) == f"Polynomial({text!r})"
