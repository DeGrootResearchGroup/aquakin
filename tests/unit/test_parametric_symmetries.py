"""Symmetries with polynomial coefficients (``aquakin.core.parametric_symmetries``).

The cases are derived by hand on ``tests/fixtures/nitrogen_hydrolysis.yaml``:
hydrolysis ``X -> (1 - f) S + f I + (iX - f iI) N`` at rate ``k [X]``,
measured through ``TKN = N + iX X + iI I``.

- With TKN and S measured, the rank is 4 of 8. The affine symmetries span 3:
  scaling X against ``f`` and ``iX``, and trading N for X (``diX = 1``) or for
  I (``diI = 1``). The fourth trades I for N at a rate set by ``iI``:
  ``d[I] = -1, d[N] = iI`` keeps TKN (``iI * (-1) + iI = 0``) and commutes
  with the dynamics, which read X alone. No affine field holds it, since its
  coefficient is a parameter.
- Measured through TKN alone (constant, since nitrogen is conserved), the
  rank is 1 of 8, and ``k`` is moved only by a field logarithmic in X
  (``d[X] = X log X / k``, ``dk = 1``), which no polynomial ansatz holds: the
  certificate stays unproved rather than wrong.
"""

from __future__ import annotations

import pytest

import aquakin.core.parametric_symmetries as parametric
from aquakin.core.modular import UnluckyPointError
from aquakin.core.parametric_symmetries import (
    SearchLimits,
    find_parametric_symmetries,
    prove_identifiability,
)
from aquakin.core.polynomial import Polynomial
from aquakin.core.structural_identifiability import local_identifiability
from aquakin.core.symmetries import (
    PolynomialSymmetry,
    certify,
    find_symmetries,
    verify_symmetry,
)
from tests.helpers import exact_param, exact_state

INERT_FOR_AMMONIUM = PolynomialSymmetry(
    states={"I": Polynomial.constant(-1), "N": Polynomial.variable(exact_param("iI"))}
)


def _affine_certificate(system, outputs, **kwargs):
    result = local_identifiability(system, outputs, **kwargs)
    return result, certify(system, result, find_symmetries(system, outputs))


def test_the_parametric_translation_is_found_and_closes_the_certificate(nitrogen_hydrolysis):
    """The affine symmetries leave one dimension; the search finds exactly the
    hand-derived ``d[I] = -1, d[N] = iI``, and with it every verdict is proved:
    S0 and k identifiable, nothing else."""
    result, affine = _affine_certificate(nitrogen_hydrolysis, ["TKN", "S"])
    assert (affine.rank, affine.deficiency, affine.span) == (4, 4, 3)
    found = find_parametric_symmetries(nitrogen_hydrolysis, ["TKN", "S"], affine.symmetries)
    assert found == (INERT_FOR_AMMONIUM,)
    cert = prove_identifiability(nitrogen_hydrolysis, result)
    assert (cert.span, cert.proved, cert.agrees) == (4, True, True)
    assert [c for c, v in cert.identifiable.items() if v] == ["x0[S]", "k"]


def test_a_degree_three_symmetry_is_found_when_ammonium_is_measured(nitrogen_hydrolysis):
    """Measuring N too leaves rank 6 of 8 and one affine symmetry. The missing
    direction scales X by ``f iI`` and needs ``df = f iI (1 - f)``, of degree 3
    once the denominators are cleared; it is proved exactly, and the
    certificate closes with x0[S], x0[N] and k identifiable."""
    result, affine = _affine_certificate(nitrogen_hydrolysis, ["TKN", "S", "N"])
    assert (affine.deficiency, affine.span) == (2, 1)
    (found,) = find_parametric_symmetries(nitrogen_hydrolysis, ["TKN", "S", "N"], affine.symmetries)
    verify_symmetry(nitrogen_hydrolysis, ["TKN", "S", "N"], found)
    assert found.to_text() == (
        "d[I] = iI*I - iX*I - f*iX*X\nd[X] = f*iI*X\ndf = f*iI - f**2*iI\ndiI = -iI**2 + iI*iX"
    )
    cert = prove_identifiability(nitrogen_hydrolysis, result)
    assert (cert.proved, cert.agrees) == (True, True)
    assert [c for c, v in cert.identifiable.items() if v] == ["x0[S]", "x0[N]", "k"]


def test_a_symmetry_no_polynomial_holds_leaves_the_certificate_unproved(nitrogen_hydrolysis):
    """Through TKN alone the rank is 1 of 8; what the search proves spans 6,
    and the missing direction (moving k) is logarithmic, so nothing claims
    ``k`` identifiable as proved."""
    result = local_identifiability(nitrogen_hydrolysis, ["TKN"])
    cert = prove_identifiability(nitrogen_hydrolysis, result)
    assert (cert.deficiency, cert.span, cert.proved) == (7, 6, False)
    assert cert.identifiable["k"] and not result.identifiable["k"]


def test_a_known_initial_state_is_never_moved(nitrogen_hydrolysis):
    """Knowing X0 keeps every symmetry that leaves X alone, the translation of I
    among them, and the certificate closes. Knowing I0 rules out every field
    that moves I; the direction left vanishes only at the known I0, which no
    such field holds, so that certificate stays unproved."""
    result = local_identifiability(nitrogen_hydrolysis, ["TKN", "S"], known_initial=["X"])
    cert = prove_identifiability(nitrogen_hydrolysis, result)
    assert (cert.deficiency, cert.span, cert.proved, cert.agrees) == (3, 3, True, True)
    assert INERT_FOR_AMMONIUM in cert.symmetries
    assert not any(s.moves("x0[X]") for s in cert.symmetries)
    result = local_identifiability(nitrogen_hydrolysis, ["TKN", "S"], known_initial=["I"])
    cert = prove_identifiability(nitrogen_hydrolysis, result)
    assert (cert.deficiency, cert.span, cert.proved) == (3, 2, False)
    assert not any(s.moves("x0[I]") for s in cert.symmetries)


def test_needed_and_max_unknowns_bound_the_search(nitrogen_hydrolysis):
    """Asking for none finds none; a cap below the smallest ansatz tries none."""
    assert find_parametric_symmetries(nitrogen_hydrolysis, ["TKN", "S"], needed=0) == ()
    assert find_parametric_symmetries(nitrogen_hydrolysis, ["TKN", "S"], limits=SearchLimits(max_unknowns=1)) == ()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"outputs": ["Z"]}, "Output 'Z' is not a species or an observable of 'nitrogen_hydrolysis'"),
        (
            {"outputs": ["S"], "known_initial": ["Z"]},
            "Known initial state 'Z' is not a species of 'nitrogen_hydrolysis'",
        ),
    ],
)
def test_unknown_names_are_refused(nitrogen_hydrolysis, kwargs, match):
    with pytest.raises(KeyError, match=match):
        find_parametric_symmetries(nitrogen_hydrolysis, **kwargs)


def test_pivots_that_differ_between_the_primes_are_reported(nitrogen_hydrolysis, monkeypatch):
    """The lift needs the same pivots modulo both primes."""
    real = parametric.null_space

    def shifted(matrix, q):
        basis, free = real(matrix, q)
        return basis, free + [-1] if q == parametric.SECOND_PRIME else free

    monkeypatch.setattr(parametric, "null_space", shifted)
    with pytest.raises(UnluckyPointError, match="different pivots"):
        find_parametric_symmetries(nitrogen_hydrolysis, ["TKN", "S"])


def test_a_vector_that_does_not_lift_is_skipped(nitrogen_hydrolysis, monkeypatch):
    """A coefficient with no small rational is not a candidate."""
    monkeypatch.setattr(parametric, "reconstruct", lambda value, modulus: None)
    assert find_parametric_symmetries(nitrogen_hydrolysis, ["TKN", "S"]) == ()


def test_only_proved_candidates_are_returned(nitrogen_hydrolysis):
    """With far too few equations the null space is spurious; the exact check
    rejects what is not a symmetry, and what survives is proved."""
    found = find_parametric_symmetries(
        nitrogen_hydrolysis, ["TKN", "S"], limits=SearchLimits(oversample=0.05)
    )
    for s in found:
        verify_symmetry(nitrogen_hydrolysis, ["TKN", "S"], s)


def test_nothing_is_lifted_when_the_known_symmetries_span_every_direction(nitrogen_hydrolysis, monkeypatch):
    """With the translation known as well, no pointwise solution enlarges the
    span, so no support is computed and nothing is returned."""
    _, affine = _affine_certificate(nitrogen_hydrolysis, ["TKN", "S"])
    calls = []
    monkeypatch.setattr(parametric._Search, "support", lambda *a: calls.append(a) or [])
    known = (*affine.symmetries, INERT_FOR_AMMONIUM)
    assert find_parametric_symmetries(nitrogen_hydrolysis, ["TKN", "S"], known) == ()
    assert calls == []


def test_pointwise_values_and_a_symmetry_agree_on_the_columns():
    """A solution's coordinates (a coefficient on a state, a constant term, a
    parameter's value) give the same column values as the symmetry they are."""
    point = {"x0[X]": 5, "x0[N]": 7, "iX": 11, "iI": 13}
    span = parametric._Span(point, 101)
    trade = PolynomialSymmetry(
        states={"N": -Polynomial.variable(exact_state("X")) + Polynomial.constant(2)},
        parameters={"iX": Polynomial.variable(exact_param("iI"))},
    )
    pattern = [("A", "N", "X"), ("a", "N"), ("eta", "iX")]
    assert span.columns == ["x0[X]", "x0[N]", "iX", "iI"]
    assert span.of_values(pattern, [101 - 1, 2, 13]) == span.of_symmetry(trade) == [0, 98, 13, 0]
