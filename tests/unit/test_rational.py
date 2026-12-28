"""The exact rational export of a model's reaction term (``aquakin.core.rational``).

What is checked against what:

- the expression algebra against hand-computed exact values;
- every node the export writes as a rational function against the node's own
  ``op`` (the one implementation of its arithmetic);
- every shipped model's exported system, evaluated in exact arithmetic, against
  the model's ``dCdt`` in float64 at random points near an operating point:
  exported models agree to rounding, and the others are refused for the reason
  recorded here, so a new shipped model must be classified;
- each refusal and error by its message, following the advice where a message
  gives it.
"""

from __future__ import annotations

import dataclasses
import inspect
import zlib
from fractions import Fraction
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.nodes import ASTNode, ConstantNode, SpeciesNode
from aquakin.core.rational import (
    _RATIONAL_NODES,
    NotRationalError,
    _convert,
    _fix,
    exact,
    fix_parameters,
    rational_system,
)
from aquakin.core.rational_expr import (
    ONE,
    ZERO,
    Const,
    Power,
    Product,
    Sum,
    Symbol,
    add,
    divide,
    evaluate,
    mul,
    neg,
    power,
    rational_power,
    to_text,
)

MODELS_DIR = Path(aquakin.__file__).parent / "models"

x, y, z = (Symbol("parameter", n) for n in "xyz")
a = Symbol("state", "a")
Q = Fraction


def _name(symbol):
    return symbol.name


# ---------------------------------------------------------------------------
# The expression algebra
# ---------------------------------------------------------------------------


def test_add_folds_constants_flattens_and_drops_zero():
    """Constants sum exactly, nested sums flatten, and a zero sum is 0."""
    s = add(Const(Q(1, 3)), x, add(y, Const(Q(2, 3))))
    assert s == Sum((x, y, ONE))
    assert add(Const(Q(1, 2)), Const(Q(-1, 2))) == ZERO
    assert add() == ZERO
    assert add(x) == x


def test_mul_folds_constants_and_collects_symbol_powers():
    """Constants multiply exactly, x * x**-1 cancels, x * x is x**2, 0 annihilates."""
    assert mul(Const(Q(2)), x, Const(Q(3, 4)), y) == Product((Const(Q(3, 2)), x, y))
    assert mul(x, power(x, -1)) == ONE
    assert mul(x, x, y) == Product((Power(x, 2), y))
    assert mul(x, Const(Q(0))) == ZERO
    assert mul() == ONE
    s = add(x, y)
    assert mul(s, s) == Product((s, s)), "a sum is not collected"


def test_power_rules():
    """Constants fold, a power of a power multiplies exponents, and 0 and 1 are identities."""
    assert power(Const(Q(2, 3)), -2) == Const(Q(9, 4))
    assert power(power(x, 2), -3) == Power(x, -6)
    assert power(x, 0) == ONE
    assert power(x, 1) == x
    with pytest.raises(ZeroDivisionError, match=r"Fraction\(1, 0\)"):
        divide(x, Const(Q(0)))


@pytest.mark.parametrize(
    ("base", "exponent", "expected"),
    [
        (mul(power(x, 2), y, power(y, 3)), Q(1, 2), mul(x, power(y, 2))),
        (Const(Q(4, 9)), Q(3, 2), Const(Q(8, 27))),
        (mul(Const(Q(4)), power(x, 2)), Q(1, 2), mul(Const(Q(2)), x)),
        (Const(Q(10**40)), Q(1, 2), Const(Q(10**20))),
        (x, Q(3), Power(x, 3)),
    ],
)
def test_rational_power_takes_exact_roots(base, exponent, expected):
    """A fractional power is taken factor by factor where it stays rational."""
    assert rational_power(base, exponent) == expected


@pytest.mark.parametrize(
    "base",
    [x, Const(Q(2)), Const(Q(-4)), add(x, y), mul(Const(Q(2)), power(x, 2)), mul(power(x, 3))],
)
def test_rational_power_refuses_what_is_not_rational(base):
    """sqrt(x), sqrt(2), a root of a negative or of a sum, x**(3/2): None."""
    assert rational_power(base, Q(1, 2)) is None


def test_evaluate_is_exact_and_field_generic():
    """(x + 1/3) / (y * x**2) at x = 2, y = 3/5, exactly, and the same in floats."""
    e = divide(add(x, Const(Q(1, 3))), mul(y, power(x, 2)))
    values = {x: Q(2), y: Q(3, 5)}
    assert evaluate(e, values) == (Q(2) + Q(1, 3)) / (Q(3, 5) * 4)
    as_float = evaluate(e, {x: 2.0, y: 0.6}, constant=float)
    assert as_float == pytest.approx((2 + 1 / 3) / (0.6 * 4), rel=1e-15)
    with pytest.raises(KeyError, match="name='y'"):
        evaluate(e, {x: Q(1)})


@pytest.mark.parametrize(
    ("expr", "text"),
    [
        (add(x, neg(y)), "x - y"),
        (divide(x, add(y, z)), "x/(y + z)"),
        (divide(Const(Q(3)), mul(x, y)), "3/(x*y)"),
        (power(x, -1), "1/x"),
        (power(add(x, y), -2), "1/(x + y)^2"),
        (power(x, 3), "x^3"),
        (mul(Const(Q(-3, 4)), x), "(-3/4)*x"),
        (divide(neg(x), power(y, 2)), "-x/y^2"),
        (Const(Q(5, 7)), "5/7"),
    ],
)
def test_to_text(expr, text):
    """The infix writing of small expressions, exactly."""
    assert to_text(expr, _name) == text


@pytest.mark.parametrize("cls", list(_RATIONAL_NODES), ids=lambda c: c.__name__)
def test_each_rational_node_equals_its_op(cls):
    """The rational function written for a node equals the node's ``op`` at random values."""
    rule = _RATIONAL_NODES[cls]
    n = len(inspect.signature(rule).parameters)
    rng = np.random.default_rng(len(cls.__name__))
    symbols = [Symbol("parameter", f"v{i}") for i in range(n)]
    for _ in range(5):
        values = [Q(int(v), 97) for v in rng.integers(1, 500, n)]
        exported = evaluate(rule(*symbols), dict(zip(symbols, values, strict=True)))
        expected = float(cls.op(tuple(jnp.asarray(float(v)) for v in values)))
        assert float(exported) == pytest.approx(expected, rel=1e-13, abs=0)


def test_exact_is_the_written_decimal():
    """0.15 exports as 3/20, the number as written; infinity is refused."""
    assert exact(0.15) == Q(3, 20)
    with pytest.raises(NotRationalError, match="not a finite number"):
        exact(float("inf"))


# ---------------------------------------------------------------------------
# Every shipped model against dCdt
# ---------------------------------------------------------------------------

_IMPLICIT = "by a charge-balance or precipitation solve"
_ND_ROOT = {"K_O2_AOB_ND": "r_ND**2 * KI_O2_AOB"}

# How each shipped model is exported: (known parameters, substitutions), or the
# refusal it gives. pKa values are physical constants, so known; the N2O ND
# pathway's sqrt(K_O2_AOB_ND / KI_O2_AOB) is made rational by K = r**2 KI.
SHIPPED = {
    "adm1": _IMPLICIT,
    "asm1": ((), {}),
    "asm1_ammonia_limitation": ((), {}),
    "asm2d": ((), {}),
    "asm2d_chemp": _IMPLICIT,
    "asm2d_tud": ((), {}),
    "asm3": ((), {}),
    "asm3_2step": ((), {}),
    "asm3_2step_anammox": ((), {}),
    "asm3_2step_comammox": ((), {}),
    "asm3_2step_n2o": ((), _ND_ROOT),
    "asm3_2step_n2o_nhx": ((), _ND_ROOT),
    "asm3_biop": ((), {}),
    "asmn_n2o": ((), _ND_ROOT),
    "ozone_bromate": (("pKa_HOBr", "pKa_H2CO3", "pKa_HCO3"), {}),
    "precipitation_metal_phosphate": _IMPLICIT,
    "precipitation_metal_phosphate_bounded": _IMPLICIT,
    "precipitation_metal_phosphate_equilibrium": _IMPLICIT,
    "precipitation_struvite_calcite": _IMPLICIT,
    "uv_h2o2": (("pKa_H2O2", "pKa_HO2", "pKa_H2CO3", "pKa_HCO3"), {}),
    "wats_sewer": _IMPLICIT,
}


def test_every_shipped_model_is_classified():
    """A new shipped model needs an entry: exported how, or refused why."""
    assert sorted(SHIPPED) == sorted(p.stem for p in MODELS_DIR.glob("*.yaml"))


def _operating_point(model, rng):
    state = np.asarray(model.default_concentrations()) + rng.uniform(1.0, 10.0, model.n_species)
    params = np.asarray(model.default_parameters()) * rng.uniform(0.8, 1.25, model.n_params)
    return state, params


def _exact_point(model, state, params, substitutions, rng):
    """Exact states and parameters for the system, and the float parameters for
    dCdt; a substituted parameter is set from its new parameter's value."""
    pv = {p: Q(float(v)) for p, v in zip(model.parameters, params, strict=True)}
    if substitutions:
        r = Q(int(rng.integers(20, 80)), 100)
        pv["r_ND"] = r
        pv["K_O2_AOB_ND"] = r * r * pv["KI_O2_AOB"]
        params = params.copy()
        params[model.param_index["K_O2_AOB_ND"]] = float(pv["K_O2_AOB_ND"])
    sv = {s: Q(float(c)) for s, c in zip(model.species, state, strict=True)}
    return sv, pv, params


@pytest.mark.parametrize("name", sorted(SHIPPED))
def test_shipped_model_export_matches_dcdt(name):
    """The exported system, in exact arithmetic, equals dCdt in float64 near the
    operating point (or the model is refused for its recorded reason).

    Both sides evaluate the same formulas, one exactly and one in float64, so
    they differ by float rounding amplified by cancellation in a net rate:
    1e-10 of the largest rate is far above that and far below any error in a
    term.
    """
    model = aquakin.load_model(name)
    entry = SHIPPED[name]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    state0, params0 = _operating_point(model, rng)
    if isinstance(entry, str):
        with pytest.raises(NotRationalError, match=entry):
            rational_system(model, state=state0)
        return
    known_names, substitutions = entry
    defaults = np.asarray(model.default_parameters())
    known = {k: float(defaults[model.param_index[k]]) for k in known_names}
    system = rational_system(
        model, known_parameters=known, substitutions=substitutions, state=state0, params=params0
    )
    conditions = {k: jnp.asarray(v) for k, v in model.default_conditions().fields.items()}
    for _ in range(3):
        state = state0 * rng.uniform(0.999, 1.001, model.n_species)
        params = params0 * rng.uniform(0.999, 1.001, model.n_params)
        for k, v in known.items():
            params[model.param_index[k]] = v
        sv, pv, params = _exact_point(model, state, params, substitutions, rng)
        exported = system.evaluate(sv, pv)
        got = np.array([float(exported[s]) for s in model.species])
        ref = np.asarray(model.dCdt(jnp.asarray(state), jnp.asarray(params), conditions, 0))
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10 * np.max(np.abs(ref)))


def test_asm1_heterotroph_growth_rate_is_the_textbook_formula(asm1):
    """ASM1's aerobic heterotroph growth exports as muH SS/(KS+SS) SO/(KOH+SO) XB_H."""
    system = rational_system(asm1)
    rate = system.rates[system.reaction_names.index(asm1.reaction_names[0])]
    p = {n: Q(int(i) + 2, 3) for i, n in enumerate(system.parameters)}
    s = {n: Q(int(i) + 5, 7) for i, n in enumerate(system.states)}
    values = {Symbol("parameter", k): v for k, v in p.items()}
    values.update({Symbol("state", k): v for k, v in s.items()})
    expected = (
        p["muH"]
        * s["SS"]
        / (p["KS"] + s["SS"])
        * s["SO"]
        / (p["KOH"] + s["SO"])
        * s["XB_H"]
    )
    assert evaluate(rate, values) == expected


def test_simple_model_text(simple_model):
    """The first-order decay model writes as its two equations and its condition."""
    assert rational_system(simple_model).to_text() == (
        "d[A]/dt = -A_to_B.k*[A]\nd[B]/dt = A_to_B.k*[A]\nT = 5863/20"
    )


# ---------------------------------------------------------------------------
# Known parameters, substitutions and operating points on the N2O models
# ---------------------------------------------------------------------------


def test_unknown_pka_is_refused_then_known_exports(ozone_bromate, asm3_2step_n2o):
    """pH_switch of a calibratable pKa is not rational; known, it is a constant.
    The N2O ND pathway's sqrt(K_O2_AOB_ND / KI_O2_AOB) is not rational either;
    with K = r**2 KI it is."""
    with pytest.raises(NotRationalError, match=r"pH_switch\(\.\.\.\) of a state or an unknown"):
        rational_system(ozone_bromate)
    known = {"pKa_HOBr": 8.8, "pKa_H2CO3": 6.3, "pKa_HCO3": 10.3}
    system = rational_system(ozone_bromate, known_parameters=known)
    assert not set(known) & set(system.parameters)
    assert system.known_parameters == {
        "pKa_HOBr": Q(44, 5), "pKa_H2CO3": Q(63, 10), "pKa_HCO3": Q(103, 10)
    }
    with pytest.raises(NotRationalError, match="substitutions="):
        rational_system(asm3_2step_n2o)
    system = rational_system(asm3_2step_n2o, substitutions=_ND_ROOT)
    assert "K_O2_AOB_ND" not in system.parameters
    assert system.parameters[-1] == "r_ND"
    assert "K_O2_AOB_ND = r_ND**2 * KI_O2_AOB" in system.to_text()


def test_piecewise_model_needs_an_operating_point(asmn_n2o):
    """max(...) is refused without a point; following the advice exports a system
    that equals dCdt at that point."""
    with pytest.raises(NotRationalError, match=r"max\(\.\.\.\).*pass an operating point"):
        rational_system(asmn_n2o, substitutions=_ND_ROOT)
    rng = np.random.default_rng(1)
    state, params = _operating_point(asmn_n2o, rng)
    system = rational_system(asmn_n2o, substitutions=_ND_ROOT, state=state, params=params)
    sv, pv, params = _exact_point(asmn_n2o, state, params, _ND_ROOT, rng)
    conditions = {k: jnp.asarray(v) for k, v in asmn_n2o.default_conditions().fields.items()}
    ref = np.asarray(asmn_n2o.dCdt(jnp.asarray(state), jnp.asarray(params), conditions, 0))
    got = np.array([float(v) for v in system.evaluate(sv, pv).values()])
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10 * np.max(np.abs(ref)))


# ---------------------------------------------------------------------------
# Small models: branches, temperature, powers
# ---------------------------------------------------------------------------

_PIECEWISE = """
model: {name: piecewise, version: "1.0", description: "branches and temperature"}
species:
  - {name: A, units: g/m3, default_concentration: 3.0}
  - {name: B, units: g/m3, default_concentration: 1.0}
  - {name: C, units: g/m3, default_concentration: 2.0}
  - {name: D, units: g/m3, default_concentration: 1.0}
conditions:
  - {name: T, units: K, default: 283.15}
parameters:
  theta_k: {value: 1.06, units: "-"}
  k:  {value: 0.3, units: "1/d", temperature: {theta: 1.07, ref_T: 293.15}}
  Y:  {value: 0.6, units: "-", temperature: {theta: 1.05, ref_T: 293.15}}
  k2: {value: 0.2, units: "1/d", temperature: {theta: theta_k, ref_T: 293.15}}
reactions:
  - name: grow
    rate: "k * max([A], [B]) / Y"
    stoichiometry: {A: "-1 / Y", C: 1}
  - name: shrink
    rate: "k2 * min([C], [D]) * [D] ** 2"
    stoichiometry: {D: -1}
"""

_ONE_RATE = """
model: {name: one_rate, version: "1.0", description: "one rate"}
species:
  - {name: A, units: g/m3, default_concentration: 2.0}
  - {name: B, units: g/m3, default_concentration: 1.0}
parameters:
  k: {value: 0.3, units: "1/d"}
reactions:
  - {name: r, rate: "RATE", stoichiometry: {A: -1, B: 1}}
"""


@pytest.fixture(scope="module")
def piecewise(tmp_path_factory):
    path = tmp_path_factory.mktemp("rational") / "piecewise.yaml"
    path.write_text(_PIECEWISE)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def one_rate(tmp_path_factory):
    """A one-reaction model per rate expression, loaded once each."""
    directory = tmp_path_factory.mktemp("one_rate")
    cache = {}

    def make(rate):
        if rate not in cache:
            path = directory / f"m{len(cache)}.yaml"
            path.write_text(_ONE_RATE.replace("RATE", rate))
            cache[rate] = aquakin.load_model_from_file(path)
        return cache[rate]

    return make


def _point(model, **values):
    return np.array([values[s] for s in model.species], dtype=float)


def test_calibrated_theta_away_from_reference_then_known(piecewise):
    """A parameter theta at T != ref_T is refused; passed as known (the advice),
    the export equals dCdt, temperature factors in the rates and not in the
    stoichiometry."""
    state = _point(piecewise, A=3.0, B=1.0, C=2.0, D=1.0)
    with pytest.raises(NotRationalError, match="pass theta in known_parameters"):
        rational_system(piecewise, state=state)
    system = rational_system(piecewise, known_parameters={"theta_k": 1.06}, state=state)
    params = np.asarray(piecewise.default_parameters())
    near = state * np.array([1.001, 0.999, 1.002, 0.998])
    sv = {s: Q(float(c)) for s, c in zip(piecewise.species, near, strict=True)}
    pv = {p: Q(float(v)) for p, v in zip(piecewise.parameters, params, strict=True)}
    conditions = {k: jnp.asarray(v) for k, v in piecewise.default_conditions().fields.items()}
    ref = np.asarray(piecewise.dCdt(jnp.asarray(near), jnp.asarray(params), conditions, 0))
    got = np.array([float(v) for v in system.evaluate(sv, pv).values()])
    np.testing.assert_allclose(got, ref, rtol=1e-12)
    # By hand: dA/dt = -(1/Y) k f_k A / (Y f_Y), f = theta ** (T - 293.15).
    f_k, f_y = 1.07**-10, 1.05**-10
    A, Y, k = near[0], 0.6, 0.3
    assert got[0] == pytest.approx(-(1 / Y) * k * f_k * A / (Y * f_y), rel=1e-12)


def test_calibrated_theta_at_reference_temperature_drops_out(piecewise):
    """At T = ref_T a parameter theta's factor is 1, so theta is not in the system."""
    conditions = piecewise.default_conditions().with_(T=293.15)
    system = rational_system(piecewise, conditions, state=_point(piecewise, A=3, B=1, C=2, D=1))
    assert "theta_k" not in system.parameters
    assert set(system.parameters) == {"k", "Y", "k2"}


def test_branch_active_at_the_point_is_kept_elsewhere(piecewise):
    """max([A], [B]) at A > B exports [A]; min([C], [D]) at D < C exports [D]; the
    exported system then reads those branches at any point."""
    system = rational_system(
        piecewise,
        known_parameters={"theta_k": 1.06},
        state=_point(piecewise, A=3, B=1, C=2, D=1),
    )
    sv = {"A": Q(1), "B": Q(5), "C": Q(1), "D": Q(7)}
    pv = {"k": Q(1), "Y": Q(1), "k2": Q(1)}
    out = system.evaluate(sv, pv)
    f_k, f_y = exact(1.07**-10), exact(1.05**-10)
    assert out["C"] == f_k * 1 / f_y  # max took [A] = 1, not [B] = 5
    f_2 = exact(1.06**-10)
    assert out["D"] == -f_2 * 7 * 7**2  # min took [D] = 7, not [C] = 1


def test_equal_branches_at_the_point_are_refused(piecewise):
    """At A == B neither branch of max holds on a neighbourhood: refused."""
    with pytest.raises(NotRationalError, match="equal arguments"):
        rational_system(
            piecewise,
            known_parameters={"theta_k": 1.06},
            state=_point(piecewise, A=2, B=2, C=2, D=1),
        )


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        ("k * [A] ** 2", lambda k, A: k * A**2),
        ("k * (4 * [A] ** 2) ** 0.5", lambda k, A: 2 * k * A),
        ("k * [A] / [A] ** 3", lambda k, A: k / A**2),
        ("k * 2 ** 0.5 * [A]", lambda k, A: exact(jnp.asarray(2.0) ** 0.5) * k * A),
    ],
)
def test_powers_that_are_rational(one_rate, rate, expected):
    """Integer powers and exact roots export exactly, and a fixed irrational constant
    as the float JAX computes, which can differ from Python's in the last digit."""
    system = rational_system(one_rate(rate))
    out = system.evaluate({"A": Q(3, 2), "B": Q(1)}, {"k": Q(2, 5)})
    assert out["B"] == expected(Q(2, 5), Q(3, 2))


@pytest.mark.parametrize(
    ("rate", "match"),
    [
        ("k * (2 * [A]) ** 0.5", "a power with exponent 1/2"),
        ("k * sqrt([A])", r"sqrt\(\.\.\.\) with exponent 1/2"),
        ("k * [A] ** [B]", "a power whose exponent varies"),
        ("k * exp([A])", r"exp\(\.\.\.\) of a state"),
    ],
)
def test_powers_and_functions_that_are_not_rational(one_rate, rate, match):
    """A root that is not exact, a varying exponent and exp of a state are refused."""
    with pytest.raises(NotRationalError, match=match):
        rational_system(one_rate(rate))


def test_known_parameter_is_its_written_value(one_rate):
    """k * [A] with k known at 0.3 exports as 3/10 [A], and k is not a parameter."""
    system = rational_system(one_rate("k * [A]"), known_parameters={"k": 0.3})
    assert system.parameters == ()
    assert system.evaluate({"A": Q(5), "B": Q(1)}, {})["B"] == Q(3, 2)


def test_function_of_known_parameter_folds_by_its_op(one_rate):
    """exp(-k) is refused while k is unknown; known, it folds to its float64 value."""
    model = one_rate("exp(-k) * [A]")
    with pytest.raises(NotRationalError, match=r"exp\(\.\.\.\) of a state or an unknown"):
        rational_system(model)
    system = rational_system(model, known_parameters={"k": 0.3})
    assert system.parameters == ()
    out = system.evaluate({"A": Q(3), "B": Q(1)}, {})
    assert out["B"] == 3 * exact(float(np.exp(-0.3)))


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"known_parameters": {"nope": 1.0}}, KeyError, "Known parameter 'nope'"),
        ({"substitutions": {"nope": "a"}}, KeyError, "Substituted parameter 'nope'"),
        (
            {"known_parameters": {"k": 1.0}, "substitutions": {"k": "a"}},
            ValueError,
            "both known and substituted",
        ),
        ({"substitutions": {"k": "a +"}}, ValueError, "Failed to parse the substitution"),
        ({"substitutions": {"k": "[A]"}}, ValueError, "unsupported expression element"),
        (
            {"substitutions": {"k": "a ** b"}},
            NotRationalError,
            "power must have a fixed exponent",
        ),
        (
            {"substitutions": {"k": "a ** 0.5"}},
            NotRationalError,
            "A substitution's power with exponent 1/2",
        ),
        ({"state": [1.0]}, ValueError, r"state has shape \(1,\)"),
        ({"state": [1.0, 0.0]}, ValueError, "B are not"),
        ({"state": [1.0, 1.0], "params": [1.0, 2.0]}, ValueError, r"params has shape \(2,\)"),
        ({"observables": {"A": "[B]"}}, ValueError, "Observable 'A' has the name of a species"),
        ({"observables": {"o": "[A] +"}}, ValueError, "Failed to parse observable 'o'"),
        (
            {"observables": {"o": "q * [A]"}},
            KeyError,
            "Observable 'o' reads 'q', which is not a model-level parameter",
        ),
        (
            {"observables": {"o": "exp([A])"}},
            NotRationalError,
            "Observable 'o' = 'exp\\(\\[A\\]\\)' is not a rational function",
        ),
    ],
)
def test_argument_errors(one_rate, kwargs, error, match):
    """Each bad argument is refused with the message naming it."""
    with pytest.raises(error, match=match):
        rational_system(one_rate("k * [A]"), **kwargs)


def test_observable_is_a_rational_expression_of_states_and_parameters(one_rate):
    """An observable reads species and model-level parameters; a parameter only
    it reads becomes a parameter of the system, and it is written and
    evaluated exactly."""
    system = rational_system(one_rate("0.5 * [A]"), observables={"kB": "k * [B] + [A] / 4"})
    assert system.parameters == ("k",)
    point = {Symbol("state", "A"): Q(3), Symbol("state", "B"): Q(2), Symbol("parameter", "k"): Q(1, 2)}
    value = evaluate(system.output("kB"), point)
    assert value == Q(1, 2) * 2 + Q(3, 4)
    assert system.output("A") == Symbol("state", "A")
    assert system.to_text().splitlines()[2] == "kB = k*[B] + (1/4)*[A]"
    with pytest.raises(KeyError, match="Output 'C' is not a species or an observable of 'one_rate'"):
        system.output("C")


def test_observable_folds_a_known_parameter(one_rate):
    system = rational_system(
        one_rate("0.5 * [A]"), known_parameters={"k": 0.3}, observables={"kB": "k * [B]"}
    )
    assert system.parameters == ()
    assert system.output("kB") == mul(Const(Q(3, 10)), Symbol("state", "B"))


def test_observable_reads_a_parameter_without_its_temperature_factor(piecewise):
    """Y has a temperature factor at these conditions; an observable, like a
    stoichiometric coefficient, reads Y itself."""
    state = _point(piecewise, A=3.0, B=1.0, C=2.0, D=1.0)
    system = rational_system(
        piecewise, known_parameters={"theta_k": 1.06}, state=state, observables={"YC": "Y * [C]"}
    )
    assert system.output("YC") == mul(Symbol("parameter", "Y"), Symbol("state", "C"))


def test_substitution_may_not_name_a_known_parameter(piecewise):
    """A substitution written in a known parameter is refused."""
    with pytest.raises(ValueError, match="known or itself substituted"):
        rational_system(
            piecewise, known_parameters={"theta_k": 1.06}, substitutions={"k": "theta_k * c"}
        )


def test_substitution_exports_its_expression(one_rate):
    """k = c / d exports as c/d: dB/dt = c A / d."""
    system = rational_system(one_rate("k * [A]"), substitutions={"k": "c / d"})
    assert system.parameters == ("c", "d")
    out = system.evaluate({"A": Q(3), "B": Q(1)}, {"c": Q(2), "d": Q(5)})
    assert out["B"] == Q(6, 5)


def test_conditions_of_several_locations_are_refused(simple_model):
    """The export fixes conditions at one location."""
    with pytest.raises(ValueError, match="conditions of one location"):
        rational_system(simple_model, simple_model.default_conditions(n_locations=2))


def test_coefficient_without_expression_is_refused(piecewise):
    """A parameter-dependent coefficient must carry its expression to be exported."""
    i, j, _ = piecewise.stoich_dynamic[0]
    bare = dataclasses.replace(piecewise, stoich_dynamic=[(i, j, lambda p: 1.0)])
    with pytest.raises(TypeError, match=r"\(grow, A\) has no expression to export"):
        rational_system(bare, known_parameters={"theta_k": 1.06}, state=[3.0, 1.0, 2.0, 1.0])


@dataclasses.dataclass(frozen=True)
class _Unknown(ASTNode):
    """A node that is neither a leaf nor a rate function."""

    def compile(self, ctx):
        raise NotImplementedError

    def children(self):
        return (SpeciesNode("A"), ConstantNode(1.0))


def test_a_node_that_is_not_a_function_is_a_type_error(simple_model):
    """The export knows every leaf and refuses only named functions."""
    fixed = _fix(simple_model, None, {}, {}, None, None)
    with pytest.raises(TypeError, match="_Unknown is neither a leaf nor a function"):
        _convert(_Unknown(), "A_to_B", fixed, temperature=True)


def test_fixing_a_parameter_matches_exporting_it_as_known(one_rate):
    """Fixing ``k`` after the export gives the system exported with ``k``
    known: the same right-hand side, observable and parameter lists."""
    model = one_rate("k * [A]")
    fixed = fix_parameters(
        rational_system(model, observables={"kB": "k * [B]"}), {"k": Q(1, 2)}
    )
    known = rational_system(model, known_parameters={"k": 0.5}, observables={"kB": "k * [B]"})
    assert fixed.rhs == known.rhs and fixed.rates == known.rates
    assert fixed.observables == known.observables
    assert fixed.parameters == known.parameters == ()
    assert fixed.known_parameters == {"k": Q(1, 2)}
    assert fixed.evaluate({"A": Q(3), "B": Q(1)}, {}) == {"A": Q(-3, 2), "B": Q(3, 2)}


def test_fixing_refuses_a_name_that_is_not_an_unknown_parameter(one_rate):
    system = rational_system(one_rate("k * [A]"), known_parameters={"k": 0.5})
    with pytest.raises(KeyError, match="'k' is not an unknown parameter of 'one_rate'"):
        fix_parameters(system, {"k": Q(1)})
