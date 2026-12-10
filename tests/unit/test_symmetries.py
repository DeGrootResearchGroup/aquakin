"""Output symmetries and the identifiability certificate (``aquakin.core.symmetries``).

The symmetries are checked against ones derived by hand:

- Monod growth seen through the substrate: ``g = mu S X / (K + S)`` is
  unchanged by ``X -> l X, Y -> l Y`` once divided by ``Y``, so
  ``d[X] = X, dY = Y`` is a symmetry and the only one.
- An inert state no rate reads can be translated freely.
- ASM3's hydrolysis, ``kH XH (XS / XH) / (KX + XS / XH)``: scaling ``XS``,
  ``KX`` and ``kH`` together scales the rate with ``XS``, so the soluble
  substrate it releases, ``(1 - fSI) h``, is kept by ``dfSI = 1 - fSI``; the
  nitrogen it releases by ``diN_XS = iN_SI - iN_XS``; the suspended solids by
  ``diSS_XS = -iSS_XS``; and the inert soluble COD absorbs the rest,
  ``d[SI] = -XS``.

The certificate's verdicts are compared with those derivations and, for ASM3,
with StructuralIdentifiability.jl's.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction

import pytest

from aquakin.core.modular import UnluckyPointError
from aquakin.core.polynomial import Polynomial
from aquakin.core.rational import rational_system
from aquakin.core.rational_expr import Const, add, divide, mul, neg
from aquakin.core.structural_identifiability import local_identifiability
from aquakin.core.symmetries import (
    AffineSymmetry,
    PolynomialSymmetry,
    SymmetryNotProvedError,
    _component_at,
    certify,
    find_symmetries,
    verify_symmetry,
)
from tests.helpers import exact_param, exact_state, hand_system, monod_system

ONE = Fraction(1)
YIELD_SCALING = AffineSymmetry(state_linear={"X": {"X": ONE}}, parameter_linear={"Y": {"Y": ONE}})

# ASM3 measured by its three online probes: the 19 columns
# StructuralIdentifiability.jl finds not identifiable.
ASM3_OUTPUTS = ["SO2", "SNH4", "SNOX"]
ASM3_NOT_IDENTIFIABLE = {
    "KALK", "KA_ALK", "KX", "fSI", "iCharge_SNHx", "iCharge_SNOx", "iN_SI", "iN_XS",
    "iSS_BM", "iSS_STO", "iSS_XI", "iSS_XS", "kH", "x0[SALK]", "x0[SI]", "x0[SN2]",
    "x0[XI]", "x0[XSS]", "x0[XS]",
}  # fmt: skip

HYDROLYSIS = AffineSymmetry(
    state_linear={"XS": {"XS": ONE}, "SI": {"XS": -ONE}},
    parameter_linear={
        "kH": {"kH": ONE},
        "KX": {"KX": ONE},
        "fSI": {"fSI": -ONE},
        "iN_XS": {"iN_SI": ONE, "iN_XS": -ONE},
        "iSS_XS": {"iSS_XS": -ONE},
    },
    parameter_shift={"fSI": ONE},
)


def _monod_reaction():
    """Monod growth as one reaction: rate ``g``, stoichiometry ``(-1/Y, 1)``."""
    S, X = exact_state("S"), exact_state("X")
    mu, K, Y = exact_param("mu"), exact_param("K"), exact_param("Y")
    g = divide(mul(mu, S, X), add(K, S))
    return hand_system(
        "monod_reaction",
        ["S", "X"],
        ["mu", "K", "Y"],
        [neg(divide(g, Y)), g],
        rates=[g],
        stoichiometry=[[neg(divide(Const(ONE), Y)), Const(ONE)]],
    )


@pytest.fixture(scope="module")
def asm3_system(asm3):
    return rational_system(asm3)


@pytest.mark.parametrize("build", [monod_system, _monod_reaction])
def test_monod_symmetry_is_the_yield_biomass_scaling(build):
    """The search finds exactly d[X] = X, dY = Y, whether the yield sits in the
    rate or in the stoichiometric coefficient."""
    assert find_symmetries(build(), ["S"]) == (YIELD_SCALING,)


def test_certificate_proves_the_monod_verdicts():
    """With S measured, X0 and Y are proved not identifiable (by the yield
    scaling) and S0, mu and K proved identifiable."""
    system = monod_system()
    cert = certify(system, local_identifiability(system, ["S"]), [YIELD_SCALING])
    assert (cert.rank, cert.deficiency, cert.span, cert.proved) == (4, 1, 1, True)
    assert cert.identifiable == {"x0[S]": True, "x0[X]": False, "mu": True, "K": True, "Y": False}
    assert cert.witness == {"x0[X]": 0, "Y": 0}
    assert cert.agrees


def test_a_known_initial_state_rules_out_the_symmetry_that_moves_it():
    """Knowing X0 forbids the yield scaling, which moves it; nothing is left to
    prove and every parameter is identifiable."""
    system = monod_system()
    result = local_identifiability(system, ["S"], known_initial=["X"])
    cert = certify(system, result, [YIELD_SCALING])
    assert cert.symmetries == ()
    assert (cert.deficiency, cert.span, cert.proved) == (0, 0, True)
    assert cert.identifiable == {"x0[S]": True, "mu": True, "K": True, "Y": True}


def test_without_symmetries_a_deficient_rank_is_not_proved():
    """No symmetry spans the one missing dimension, so nothing is proved and
    the unproved verdicts (all identifiable) disagree with the rank test."""
    system = monod_system()
    cert = certify(system, local_identifiability(system, ["S"]), [])
    assert (cert.span, cert.proved, cert.agrees) == (0, False, False)
    assert all(cert.identifiable.values()) and cert.witness == {}


@pytest.mark.parametrize(
    ("symmetry", "match"),
    [
        (AffineSymmetry(state_linear={"S": {"S": ONE}}), "moves the measured state 'S'"),
        (AffineSymmetry(state_linear={"X": {"X": ONE}}), "identity fails for 'S'"),
        (AffineSymmetry(parameter_shift={"K": ONE}), "on 'K', which reaction 'r0' reads"),
        (AffineSymmetry(parameter_linear={"K": {"K": ONE}}), "reaction 'r0' is not homogeneous"),
        (
            AffineSymmetry(parameter_linear={"Y": {"Y": ONE}, "mu": {"Y": ONE}}),
            "on 'mu', which reaction 'r0' reads, it is not a scaling",
        ),
    ],
)
def test_each_failed_step_is_named(symmetry, match):
    """A field that moves an output, breaks the stoichiometric identity, is not a
    scaling on a symbol a rate reads, or leaves a rate inhomogeneous is refused
    with the step that failed."""
    with pytest.raises(SymmetryNotProvedError, match=match):
        verify_symmetry(monod_system(), ["S"], symmetry)


def test_a_stoichiometric_coefficient_that_reads_a_state_is_refused():
    """The proof needs coefficients of the parameters alone."""
    x, k = exact_state("x"), exact_param("k")
    system = hand_system("s", ["x"], ["k"], [mul(x, k)], rates=[k], stoichiometry=[[x]])
    with pytest.raises(SymmetryNotProvedError, match="coefficient of 'x' in reaction 'r0' reads"):
        verify_symmetry(system, [], AffineSymmetry())


@pytest.mark.parametrize(
    ("symmetry", "outputs", "match"),
    [
        (AffineSymmetry(state_linear={"Z": {"X": ONE}}), ["S"], "'Z' is not a species"),
        (AffineSymmetry(state_linear={"X": {"Z": ONE}}), ["S"], "'Z' is not a species"),
        (AffineSymmetry(state_shift={"Z": ONE}), ["S"], "'Z' is not a species"),
        (AffineSymmetry(), ["Z"], "'Z' is not a species"),
        (AffineSymmetry(parameter_linear={"Q": {"Y": ONE}}), ["S"], "'Q' is not a parameter"),
        (AffineSymmetry(parameter_shift={"Q": ONE}), ["S"], "'Q' is not a parameter"),
    ],
)
def test_unknown_names_are_refused(symmetry, outputs, match):
    """Every name a symmetry or the outputs use must be the system's."""
    with pytest.raises(KeyError, match=match):
        verify_symmetry(monod_system(), outputs, symmetry)


def test_find_refuses_an_unknown_output():
    with pytest.raises(KeyError, match="Output 'Z' is not a species or an observable of 'monod'"):
        find_symmetries(monod_system(), ["Z"])


def test_an_underdetermined_search_returns_only_proved_symmetries():
    """With far fewer equations than unknowns the null space is mostly spurious;
    every vector returned must still pass the exact check, and the yield
    scaling may only survive as itself."""
    found = find_symmetries(monod_system(), ["S"], oversample=0.2)
    for s in found:
        verify_symmetry(monod_system(), ["S"], s)
    assert all(s == YIELD_SCALING for s in found)


def test_pivots_that_differ_between_the_primes_are_reported(monkeypatch):
    """Null spaces of different shape modulo the two primes cannot be combined."""
    import aquakin.core.symmetries as symmetries

    shapes = iter([([[1, 0]], [0]), ([[0, 1]], [1])])
    monkeypatch.setattr(symmetries, "null_space", lambda m, q: next(shapes))
    with pytest.raises(UnluckyPointError, match="different pivots"):
        find_symmetries(monod_system(), ["S"])


def test_certify_refuses_an_unproved_symmetry():
    system = monod_system()
    result = local_identifiability(system, ["S"])
    with pytest.raises(SymmetryNotProvedError, match="identity fails"):
        certify(system, result, [AffineSymmetry(state_linear={"X": {"X": ONE}})])


def test_asm1_inert_states_are_proved_and_everything_else_identifiable(asm1):
    """With DO, ammonium and nitrate measured, only the initial values of the
    four states no rate reads (SI, XI, XP, SALK) are not identifiable."""
    system = rational_system(asm1)
    outputs = ["SO", "SNH", "SNO"]
    cert = certify(system, local_identifiability(system, outputs), find_symmetries(system, outputs))
    assert cert.proved and cert.agrees
    assert {c for c, v in cert.identifiable.items() if not v} == {
        "x0[SI]", "x0[XI]", "x0[XP]", "x0[SALK]",
    }  # fmt: skip


def test_asm3_hydrolysis_symmetry_derived_by_hand_is_proved(asm3_system):
    """The hand-derived hydrolysis rescaling passes; with dfSI = -fSI instead of
    1 - fSI the soluble substrate released changes, and it fails on SS."""
    verify_symmetry(asm3_system, ASM3_OUTPUTS, HYDROLYSIS)
    wrong = AffineSymmetry(
        state_linear=HYDROLYSIS.state_linear,
        parameter_linear=HYDROLYSIS.parameter_linear,
    )
    with pytest.raises(SymmetryNotProvedError, match="identity fails for 'SS'"):
        verify_symmetry(asm3_system, ASM3_OUTPUTS, wrong)


def test_asm3_certificate_matches_structural_identifiability_jl(asm3_system):
    """Every verdict proved, and the non-identifiable columns are exactly the 19
    StructuralIdentifiability.jl reports."""
    result = local_identifiability(asm3_system, ASM3_OUTPUTS)
    cert = certify(asm3_system, result, find_symmetries(asm3_system, ASM3_OUTPUTS))
    assert (cert.rank, cert.deficiency, cert.span, cert.proved) == (43, 11, 11, True)
    assert {c for c, v in cert.identifiable.items() if not v} == ASM3_NOT_IDENTIFIABLE


def test_moves_reads_the_component_of_each_column():
    assert YIELD_SCALING.moves("x0[X]") and YIELD_SCALING.moves("Y")
    assert not YIELD_SCALING.moves("x0[S]") and not YIELD_SCALING.moves("mu")
    assert AffineSymmetry(state_shift={"S": ONE}).moves("x0[S]")
    assert AffineSymmetry(parameter_shift={"mu": ONE}).moves("mu")


def test_symmetry_text():
    """Components are written as affine forms, terms sorted, signs folded."""
    s = AffineSymmetry(
        state_linear={"S": {"S": -ONE}, "X": {"S": ONE, "X": ONE}},
        parameter_linear={"a": {"a": Fraction(2), "b": Fraction(-3, 2)}},
        parameter_shift={"a": -ONE, "c": Fraction(1, 2)},
    )
    assert s.to_text() == "d[S] = -S\nd[X] = S + X\nda = 2*a - 3/2*b - 1\ndc = 1/2"


SUBSTRATE_SCALING = AffineSymmetry(
    state_linear={"S": {"S": -ONE}},
    parameter_linear={"K": {"K": -ONE}, "Y": {"Y": ONE}},
)


@pytest.fixture(scope="module")
def monod_measuring_ys():
    """Monod growth measured through ``Y [S]``, a product of a parameter and a state."""
    return dataclasses.replace(
        monod_system(), observables={"YS": mul(exact_param("Y"), exact_state("S"))}
    )


def test_an_observable_keeps_only_the_symmetries_that_keep_it(monod_measuring_ys):
    """``Y S`` is kept by scaling ``S``, ``K`` up and ``Y`` down (``g`` reads
    only ``S / (K + S)``, ``S' = -g / Y`` scales with ``S``) and not by the
    yield scaling; the search finds the first alone, and the certificate proves
    ``x0[X]`` and ``mu`` identifiable (``X' / X = mu h / (Y K + h)``)."""
    found = find_symmetries(monod_measuring_ys, ["YS"])
    assert found == (SUBSTRATE_SCALING,)
    with pytest.raises(SymmetryNotProvedError, match="it changes the measured observable 'YS'"):
        verify_symmetry(monod_measuring_ys, ["YS"], YIELD_SCALING)
    result = local_identifiability(monod_measuring_ys, ["YS"])
    cert = certify(monod_measuring_ys, result, found)
    assert cert.proved and cert.agrees
    assert cert.identifiable == {"x0[S]": False, "x0[X]": True, "mu": True, "K": False, "Y": False}


def test_an_observable_symmetry_needs_v_of_h_zero_exactly(monod_measuring_ys):
    """Scaling S and K without Y changes ``Y S``, which is checked exactly."""
    partial = AffineSymmetry(state_linear={"S": {"S": ONE}}, parameter_linear={"K": {"K": ONE}})
    with pytest.raises(SymmetryNotProvedError, match="changes the measured observable 'YS'"):
        verify_symmetry(monod_measuring_ys, ["YS"], partial)


# --- symmetries with polynomial coefficients ----------------------------------

MU, K_, Y_ = (Polynomial.variable(exact_param(p)) for p in ("mu", "K", "Y"))
X_ = Polynomial.variable(exact_state("X"))

# The yield scaling times mu: a symmetry times any function of the parameters is
# one, since no condition differentiates a coefficient.
MU_YIELD_SCALING = PolynomialSymmetry(states={"X": MU * X_}, parameters={"Y": MU * Y_})


def test_a_symmetry_times_a_parameter_is_proved_with_polynomial_weights():
    """With weights ``mu`` on X and Y, ``-g / Y`` has weight 0 and ``g`` weight
    ``mu``, which the stoichiometric identity matches with ``A_XX = mu``."""
    verify_symmetry(monod_system(), ["S"], MU_YIELD_SCALING)
    verify_symmetry(_monod_reaction(), ["S"], MU_YIELD_SCALING)


def test_a_polynomial_symmetry_certifies_like_the_affine_one():
    """It spans the same direction at the point as the yield scaling, so it
    proves the same verdicts."""
    system = monod_system()
    result = local_identifiability(system, ["S"])
    cert = certify(system, result, [MU_YIELD_SCALING])
    assert (cert.span, cert.proved, cert.agrees) == (1, True, True)
    assert cert.identifiable == {"x0[S]": True, "x0[X]": False, "mu": True, "K": True, "Y": False}
    point, q = result.point, result.prime
    assert _component_at(MU_YIELD_SCALING, "x0[X]", point, q) == (
        point["mu"] * point["x0[X]"] % q
    )
    assert _component_at(MU_YIELD_SCALING, "Y", point, q) == point["mu"] * point["Y"] % q
    assert _component_at(MU_YIELD_SCALING, "K", point, q) == 0


@pytest.mark.parametrize(
    ("symmetry", "match"),
    [
        (
            PolynomialSymmetry(states={"X": MU * X_}, parameters={"Y": K_ * Y_}),
            "identity fails for 'S' in reaction 'r0'",
        ),
        (
            PolynomialSymmetry(states={"X": X_}, parameters={"K": X_ * K_}),
            "component on parameter 'K' reads the state 'X'",
        ),
        (PolynomialSymmetry(states={"X": X_ * X_}), "component on 'X' is not affine"),
        (PolynomialSymmetry(states={"X": X_ + MU}), "on 'X', which reaction 'r0' reads"),
        (
            PolynomialSymmetry(parameters={"K": MU * K_}),
            "reaction 'r0' is not homogeneous",
        ),
    ],
)
def test_each_failed_step_is_named_for_polynomial_components(symmetry, match):
    """Weights ``mu`` and ``K`` leave ``-g / Y`` a weight the stoichiometry
    cannot match; a parameter's component reading a state, a state's that is not
    affine, a translation of a state a rate reads and a sum ``K + S`` with
    weights ``mu`` and 0 are each refused."""
    with pytest.raises(SymmetryNotProvedError, match=match):
        verify_symmetry(monod_system(), ["S"], symmetry)


@pytest.mark.parametrize(
    ("symmetry", "match"),
    [
        (PolynomialSymmetry(states={"Z": X_}), "'Z' is not a species"),
        (PolynomialSymmetry(states={"X": Polynomial.variable(exact_state("Z"))}), "'Z' is not a"),
        (PolynomialSymmetry(parameters={"Y": Polynomial.variable(exact_param("Q"))}), "'Q' is not a parameter"),
    ],
)
def test_unknown_names_in_polynomial_components_are_refused(symmetry, match):
    with pytest.raises(KeyError, match=match):
        verify_symmetry(monod_system(), ["S"], symmetry)


def test_polynomial_symmetry_components_moves_and_text():
    """A zero component is no component; the text lists states, then parameters."""
    s = PolynomialSymmetry(states={"X": MU * X_, "S": Polynomial()}, parameters={"Y": -Y_})
    assert s.components() == {exact_state("X"): MU * X_, exact_param("Y"): -Y_}
    assert s.moves("x0[X]") and s.moves("Y")
    assert not s.moves("x0[S]") and not s.moves("mu")
    assert s.to_text() == "d[S] = 0\nd[X] = mu*X\ndY = -Y"
    assert AffineSymmetry(state_shift={"S": Fraction(0)}).components() == {}
