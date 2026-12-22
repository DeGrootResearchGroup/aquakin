"""Identifiable functions and identifiable reparameterizations
(``aquakin.core.identifiable_functions``).

The expected functions are derived by hand:

- ``dynamic_stoich_model.yaml``, ``S' = -mu S X / Y``, ``X' = mu S X``, with S
  measured: scaling X and Y together is the only symmetry, so S0 and mu are
  identifiable and ``Y / X0`` is the one further function.
- ``nitrogen_hydrolysis.yaml`` measured through TKN and S: S gives ``k`` and
  ``(1 - f) X0`` (the substrate hydrolysis releases), and TKN, conserved, gives
  ``N0 + iX X0 + iI I0``.
- ASM3 with its three online probes: alkalinity enters only through ratios to
  ``KALK``, and hydrolysis through ``KX`` scaled with ``kH``, ``XS0`` and
  ``1 / (1 - fSI)``, with the nitrogen_hydrolysis it releases ``iN_XS - fSI iN_SI``.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

import aquakin.core.identifiable_functions as idf
from aquakin.core.identifiable_functions import (
    IdentifiableFunction,
    identifiable_functions,
    reparameterize,
)
from aquakin.core.modular import UnluckyPointError
from aquakin.core.parametric_symmetries import prove_identifiability
from aquakin.core.polynomial import Polynomial, rational_function
from aquakin.core.rational import rational_system
from aquakin.core.structural_identifiability import local_identifiability
from aquakin.core.symmetries import _derivative
from aquakin.schema.loader import load_model_from_file
from tests.conftest import FIXTURES
from tests.helpers import exact_param, exact_state


@pytest.fixture(scope="module")
def growth():
    return rational_system(load_model_from_file(FIXTURES / "dynamic_stoich_model.yaml"))


def _proved(system, outputs, **kwargs):
    result = local_identifiability(system, outputs, **kwargs)
    return result, prove_identifiability(system, result)


def _assert_invariant(found, certificate):
    """Each function is unchanged by every symmetry, checked exactly as a
    rational function, independently of the semi-invariant characters."""
    for f in found.functions:
        g = f.rational_function()
        for s in certificate.symmetries:
            assert _derivative(g, s.components()).is_zero()


def test_growth_measured_through_substrate(growth):
    _, cert = _proved(growth, ["S"])
    found = identifiable_functions(growth, cert)
    assert found.identifiable == ("x0[S]", "mu")
    assert [f.to_text() for f in found.functions] == ["Y/x0[X]"]
    assert (found.rank, found.complete) == (3, True)
    _assert_invariant(found, cert)


def test_nitrogen_hydrolysis_measured_through_tkn_and_substrate(nitrogen_hydrolysis):
    """The parametric translation ``d[I] = -1, d[N] = iI`` is among the
    symmetries; it is affine, so the functions are found and complete."""
    _, cert = _proved(nitrogen_hydrolysis, ["TKN", "S"])
    found = identifiable_functions(nitrogen_hydrolysis, cert)
    assert found.identifiable == ("x0[S]", "k")
    assert [f.to_text() for f in found.functions] == [
        "(1 - f)*x0[X]",
        "x0[N] + iI*x0[I] + iX*x0[X]",
    ]
    assert found.complete
    _assert_invariant(found, cert)


def test_asm3_with_its_online_probes(asm3):
    system = rational_system(asm3)
    _, cert = _proved(system, ["SO2", "SNH4", "SNOX"])
    found = identifiable_functions(system, cert)
    assert (found.rank, len(found.identifiable), found.complete) == (43, 35, True)
    assert sorted(f.to_text() for f in found.functions) == sorted(
        [
            "KALK/KA_ALK",
            "KALK/iCharge_SNHx",
            "KALK/iCharge_SNOx",
            "KALK/x0[SALK]",
            "KX/kH",
            "KX/x0[XS]",
            "(1 - fSI)*KX",
            "(iN_XS - fSI*iN_SI)*KX",
        ]
    )
    _assert_invariant(found, cert)


def test_an_unproved_certificate_is_never_complete(nitrogen_hydrolysis):
    """Through TKN alone the symmetries span 6 of 7: their invariants are more
    than the identifiable functions, so the set is not claimed complete."""
    _, cert = _proved(nitrogen_hydrolysis, ["TKN"])
    assert not cert.proved
    assert not identifiable_functions(nitrogen_hydrolysis, cert).complete


@pytest.fixture(scope="module")
def two_compartment():
    return rational_system(load_model_from_file(FIXTURES / "two_compartment_model.yaml"))


def test_without_a_proof_no_column_is_listed_identifiable(two_compartment):
    """The two-compartment model measured in A from known initial states has
    rank 3 of 4 (the output gives ``k01 + k21``, ``k02 + k12`` and
    ``k12 * k21``) and none of its rate constants is identifiable alone. No
    symmetry is found, so the certificate is unproved and nothing is listed."""
    _, cert = _proved(two_compartment, ["A"], known_initial=("A", "B"))
    assert (cert.rank, cert.proved, cert.symmetries) == (3, False, ())
    found = identifiable_functions(two_compartment, cert)
    assert (found.identifiable, found.functions, found.complete) == ((), (), False)
    assert found.columns == ("k21", "k12", "k01", "k02")


def test_a_symmetry_of_higher_degree_is_refused(nitrogen_hydrolysis):
    _, cert = _proved(nitrogen_hydrolysis, ["TKN", "S", "N"])
    with pytest.raises(ValueError, match="'x0\\[X\\]' has degree 3; identifiable functions"):
        identifiable_functions(nitrogen_hydrolysis, cert)


def test_semi_invariants_that_do_not_lift_leave_the_set_incomplete(growth, monkeypatch):
    _, cert = _proved(growth, ["S"])
    monkeypatch.setattr(idf, "reconstruct", lambda value, modulus: None)
    found = identifiable_functions(growth, cert)
    assert (found.functions, found.complete) == ((), False)


def test_a_wrong_lift_is_rejected_by_the_exact_check(nitrogen_hydrolysis, monkeypatch):
    """Lifting every coefficient to 1 turns ``1 - f`` into ``1 + f``, which no
    symmetry scales: it is dropped, so ``(1 - f) x0[X]`` is not found and the
    set is incomplete, while what is returned is still invariant."""
    _, cert = _proved(nitrogen_hydrolysis, ["TKN", "S"])
    monkeypatch.setattr(idf, "reconstruct", lambda value, modulus: Fraction(1))
    found = identifiable_functions(nitrogen_hydrolysis, cert)
    assert "(1 - f)*x0[X]" not in [f.to_text() for f in found.functions]
    assert not found.complete
    _assert_invariant(found, cert)


@pytest.mark.parametrize(
    ("ca", "cb", "expected"),
    [
        ((1, 0), (1, 0), (1, -1)),
        ((1, -1), (-1, 1), (1, 1)),
        ((1, 0), (2, 0), (2, -1)),
        ((0, 0), (1, 0), None),
        ((1, 0), (0, 1), None),
        ((1, 1), (1, 2), None),
    ],
)
def test_cancelling_exponents(ca, cb, expected):
    """``m ca + n cb = 0`` with the smallest ``m > 0``, for parallel nonzero
    characters only."""
    assert idf._cancelling(ca, cb) == expected


K, F = Polynomial.variable(exact_param("k")), Polynomial.variable(exact_param("f"))
X = Polynomial.variable(exact_state("X"))


@pytest.mark.parametrize(
    ("factors", "text"),
    [
        (((K, 1),), "k"),
        (((K + F, 1),), "f + k"),
        (((K + F, 2),), "(f + k)**2"),
        (((Polynomial.constant(1) - K - F, 1), (X, 1)), "(1 - f - k)*x0[X]"),
        (((K - F, 1),), "-f + k"),
        (((K, -1),), "1/k"),
        (((K, 1), (X, -1), (F, -2)), "k/x0[X]/f**2"),
    ],
)
def test_function_text(factors, text):
    assert IdentifiableFunction(factors).to_text() == text


def test_function_as_a_rational_function():
    f = IdentifiableFunction(((K, 2), (X, -1)))
    expected = rational_function(exact_param("k")) * rational_function(exact_param("k"))
    g = f.rational_function()
    assert g.numerator == expected.numerator and g.denominator == X


def test_a_factor_vanishing_at_the_point_is_reported():
    span = idf._Gradients([exact_param("k")], {exact_param("k"): 0}, 101)
    with pytest.raises(UnluckyPointError, match="a factor vanishes at the point"):
        span.add(((K, 1),))


# --- reparameterize ------------------------------------------------------------


def test_fixing_the_yield_identifies_the_rest(growth):
    """With ``Y`` held at 1/2 the reduced model is certified identifiable, and
    it reproduces the measured S: ``S' = -mu S X / Y`` equals the reduced
    model's at ``X' = X (1/2) / Y``, exactly."""
    result, cert = _proved(growth, ["S"])
    reduced = reparameterize(growth, result, cert, {"Y": Fraction(1, 2)}, prefer=["Y"])
    assert reduced.fixed == ("Y",)
    assert reduced.values == {"Y": Fraction(1, 2)}
    assert reduced.result.columns == ("x0[S]", "x0[X]", "mu")
    assert reduced.certified
    S, X, mu, Y = Fraction(3), Fraction(5), Fraction(7, 3), Fraction(2, 11)
    full = growth.evaluate({"S": S, "X": X}, {"mu": mu, "Y": Y})
    fixed = reduced.system.evaluate({"S": S, "X": X / (2 * Y)}, {"mu": mu})
    assert full["S"] == fixed["S"]


def test_an_initial_state_is_fixed_by_taking_it_as_known(growth):
    """Without a preference the not-identifiable columns are tried in order,
    and ``x0[X]`` comes first; no parameter is held."""
    result, cert = _proved(growth, ["S"])
    reduced = reparameterize(growth, result, cert, {})
    assert (reduced.fixed, reduced.values) == (("x0[X]",), {})
    assert reduced.result.known_initial == ("X",)
    assert reduced.result.columns == ("x0[S]", "mu", "Y") and reduced.certified


def test_columns_moved_together_are_not_both_fixed(nitrogen_hydrolysis):
    """With TKN and S measured and X0 known, three symmetries move x0[I],
    x0[N], iX and iI; fixing both initial states leaves one to a parameter."""
    result, cert = _proved(nitrogen_hydrolysis, ["TKN", "S"], known_initial=["X"])
    reduced = reparameterize(nitrogen_hydrolysis, result, cert, {"iX": Fraction(1, 25)})
    assert reduced.fixed == ("x0[I]", "x0[N]", "iX")
    assert reduced.certified
    with pytest.raises(ValueError, match="Only 2 of the 3 coordinates to fix qualify"):
        reparameterize(nitrogen_hydrolysis, result, cert, {})


def test_reparameterize_refusals(nitrogen_hydrolysis, growth):
    result, cert = _proved(nitrogen_hydrolysis, ["TKN"])
    with pytest.raises(ValueError, match="needs a proved certificate"):
        reparameterize(nitrogen_hydrolysis, result, cert, {})
    result, cert = _proved(growth, ["S"])
    with pytest.raises(KeyError, match="'K' is not a column of the certificate"):
        reparameterize(growth, result, cert, {}, prefer=["K"])


def test_with_every_column_identifiable_nothing_is_searched_or_fixed(growth):
    """Measuring both species identifies everything: every column is
    identifiable by itself, and nothing is fixed."""
    result, cert = _proved(growth, ["S", "X"])
    found = identifiable_functions(growth, cert)
    assert found.identifiable == result.columns and found.functions == () and found.complete
    reduced = reparameterize(growth, result, cert, {})
    assert reduced.fixed == () and reduced.certified
    assert reduced.result.columns == result.columns


def test_a_column_no_symmetry_moves_is_never_fixed(growth):
    """``mu`` is preferred and has a value, but is identifiable: fixing it
    would not reach the orbits, so ``Y`` is fixed instead."""
    result, cert = _proved(growth, ["S"])
    values = {"mu": Fraction(1), "Y": Fraction(1, 2)}
    reduced = reparameterize(growth, result, cert, values, prefer=["mu", "Y"])
    assert reduced.fixed == ("Y",) and reduced.certified


@pytest.mark.parametrize(
    ("a", "expected"),
    [
        (-K, K),
        (K, K),
        (F - Polynomial.constant(1), Polynomial.constant(1) - F),
        (Polynomial.constant(1) - F, Polynomial.constant(1) - F),
        (F - K, F - K),
    ],
)
def test_a_semi_invariant_is_written_with_a_positive_constant_or_leading_term(a, expected):
    """A semi-invariant's sign is arbitrary; the one written has its constant
    positive (``1 - f``), or without a constant its first printed term."""
    assert idf._signed(a) == expected
