"""The exact local identifiability rank test (``aquakin.core.structural_identifiability``).

The verdicts are checked against results known independently of the code:

- Monod growth in batch with only the substrate measured: mu and K are
  identifiable, the yield and the initial biomass are not (only X0 / Y is);
  measuring the biomass, or knowing its initial value, makes all identifiable.
- Consecutive first-order reactions A -> B -> C seen through B with B(0) = 0:
  B(t) = k1 A0 (exp(-k1 t) - exp(-k2 t)) / (k2 - k1) determines k1, k2 and A0
  locally (the swap k1 <-> k2 is a discrete, not a local, ambiguity).
- An inert state that no rate reads cannot have its initial value identified.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from aquakin.core.rational import RationalSystem, rational_system
from aquakin.core.rational_expr import ONE, Const, Symbol, add, divide, mul, neg, power
from aquakin.core.structural_identifiability import (
    DEFAULT_PRIME,
    UnluckyPointError,
    _rank,
    local_identifiability,
    to_structural_identifiability_jl,
)


def _state(name):
    return Symbol("state", name)


def _param(name):
    return Symbol("parameter", name)


def _system(name, states, parameters, rhs):
    """A RationalSystem built by hand: one pseudo-reaction per state carrying its rhs."""
    identity = tuple(
        tuple(ONE if i == j else Const(Fraction(0)) for j in range(len(states)))
        for i in range(len(states))
    )
    return RationalSystem(
        model_name=name,
        states=tuple(states),
        parameters=tuple(parameters),
        reaction_names=tuple(f"d{s}" for s in states),
        rates=tuple(rhs),
        stoichiometry=identity,
        rhs=tuple(rhs),
        conditions={},
        known_parameters={},
        substitutions={},
    )


def _monod():
    S, X = _state("S"), _state("X")
    mu, K, Y = _param("mu"), _param("K"), _param("Y")
    growth = divide(mul(mu, S, X), add(K, S))
    return _system("monod", ["S", "X"], ["mu", "K", "Y"], [neg(divide(growth, Y)), growth])


def test_monod_substrate_only_hides_yield_and_biomass():
    """With only S measured, Y and X0 are not identifiable; mu, K and S0 are."""
    result = local_identifiability(_monod(), ["S"])
    assert result.identifiable == {
        "x0[S]": True,
        "x0[X]": False,
        "mu": True,
        "K": True,
        "Y": False,
    }
    assert result.not_identifiable == ("x0[X]", "Y")
    assert result.rank == 4
    assert not result.certified


@pytest.mark.parametrize(
    ("outputs", "known"),
    [(["S", "X"], []), (["S"], ["X"])],
    ids=["biomass-measured", "biomass-initial-known"],
)
def test_monod_with_biomass_information_is_certified(outputs, known):
    """Measuring X, or knowing X0, makes every column identifiable, with a full-rank certificate."""
    result = local_identifiability(_monod(), outputs, known_initial=known)
    assert all(result.identifiable.values())
    assert result.certified
    assert result.rank == len(result.columns)
    assert result.columns[-3:] == ("mu", "K", "Y")


def test_consecutive_reactions_are_locally_identifiable():
    """A -> B -> C seen through B with B0 known: k1, k2 and A0 are locally identifiable."""
    A, B = _state("A"), _state("B")
    k1, k2 = _param("k1"), _param("k2")
    system = _system(
        "consecutive", ["A", "B"], ["k1", "k2"], [neg(mul(k1, A)), add(mul(k1, A), neg(mul(k2, B)))]
    )
    result = local_identifiability(system, ["B"], known_initial=["B"])
    assert result.identifiable == {"x0[A]": True, "k1": True, "k2": True}
    assert result.certified


def test_inert_state_and_unread_rate_constant(simple_model):
    """In A -> B seen through A, B0 never reaches the output; k and A0 do."""
    result = local_identifiability(rational_system(simple_model), ["A"])
    assert result.identifiable == {"x0[A]": True, "x0[B]": False, "A_to_B.k": True}
    assert result.order == 2, "the rank stops growing after the first derivative"


def test_asm1_fully_measured_is_certified(asm1):
    """Measuring every ASM1 state identifies every parameter, with a certificate."""
    system = rational_system(asm1)
    result = local_identifiability(system, system.states)
    assert result.certified
    assert len(result.columns) == len(system.states) + len(system.parameters)


def test_verdicts_do_not_depend_on_the_point():
    """Another seed and another prime give the same verdicts and rank."""
    a = local_identifiability(_monod(), ["S"], seed=0)
    b = local_identifiability(_monod(), ["S"], seed=7, prime=1_000_003)
    assert a.identifiable == b.identifiable
    assert a.rank == b.rank
    assert a.point != b.point
    assert (a.prime, b.prime) == (DEFAULT_PRIME, 1_000_003)


def test_integer_power_of_a_state():
    """x' = -k x**2 seen through x, x0 known, identifies k from the first derivative."""
    x, k = _state("x"), _param("k")
    system = _system("square", ["x"], ["k"], [neg(mul(k, power(x, 2)))])
    result = local_identifiability(system, ["x"], known_initial=["x"])
    assert result.identifiable == {"k": True}
    assert (result.certified, result.order) == (True, 1)


def test_known_initial_rank_deficiency_runs_to_the_order_bound():
    """x' = -(k1 + k2) x with x0 known sees only k1 + k2: neither is identifiable,
    and without every coordinate as a column the test runs to order n + p = 3."""
    x, k1, k2 = _state("x"), _param("k1"), _param("k2")
    system = _system("sum", ["x"], ["k1", "k2"], [neg(mul(add(k1, k2), x))])
    result = local_identifiability(system, ["x"], known_initial=["x"])
    assert result.identifiable == {"k1": False, "k2": False}
    assert (result.rank, result.order) == (1, 3)


def test_rank_modulo_a_prime():
    """Rank of [[1, 2], [2, 4]] is 1 over the rationals; [[1, 2], [3, 4]] has
    determinant -2, so rank 2 mod 7 and rank 1 mod 2."""
    assert _rank([[1, 2], [2, 4]], 7) == 1
    assert _rank([[1, 2], [3, 4]], 7) == 2
    assert _rank([[1, 2], [3, 4]], 2) == 1
    assert _rank([[0, 0], [0, 0]], 7) == 0


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"outputs": []}, ValueError, "at least one measured species"),
        ({"outputs": ["Z"]}, KeyError, "Output 'Z' is not a species"),
        ({"outputs": ["S"], "known_initial": ["Z"]}, KeyError, "Known initial state 'Z'"),
        ({"outputs": ["S"], "prime": DEFAULT_PRIME + 2}, ValueError, "would overflow"),
        ({"outputs": ["S"], "prime": 5}, ValueError, "must exceed the 6 series terms"),
    ],
)
def test_argument_errors(kwargs, error, match):
    """Each bad argument is refused with the message naming it."""
    with pytest.raises(error, match=match):
        local_identifiability(_monod(), **kwargs)


def test_too_many_terms_for_int64_is_refused():
    """A system whose series would overflow the int64 dot products is refused."""
    params = [f"k{i}" for i in range(600)]
    rhs = [neg(add(*(_param(p) for p in params)))]
    with pytest.raises(ValueError, match="would overflow the int64 arithmetic"):
        local_identifiability(_system("wide", ["x"], params, rhs), ["x"])


def test_unlucky_points_are_reported():
    """A constant whose denominator is the prime, or a power whose base vanishes
    at the point, is reported rather than divided by zero; another seed avoids
    the second."""
    x, k = _state("x"), _param("k")
    third = _system("c", ["x"], ["k"], [mul(Const(Fraction(1, 11)), k, x)])
    with pytest.raises(UnluckyPointError, match="denominator divisible by 11"):
        local_identifiability(third, ["x"], prime=11)
    x0 = local_identifiability(third, ["x"], prime=13).point["x0[x]"]
    vanishing = _system("v", ["x"], ["k"], [mul(k, power(add(x, Const(Fraction(-x0))), -1))])
    with pytest.raises(UnluckyPointError, match="base of a power vanished"):
        local_identifiability(vanishing, ["x"], prime=13)
    result = local_identifiability(vanishing, ["x"], prime=13, seed=1)
    assert result.identifiable["k"]


def test_julia_model_text():
    """The Monod experiment writes as a StructuralIdentifiability.jl model, exactly."""
    assert to_structural_identifiability_jl(_monod(), ["S"]) == (
        "using StructuralIdentifiability\n"
        "ode = @ODEmodel(\n"
        "    x_S'(t) = -p_mu*x_S(t)*x_X(t)/(p_Y*(p_K + x_S(t))),\n"
        "    x_X'(t) = p_mu*x_S(t)*x_X(t)/(p_K + x_S(t)),\n"
        "    y_S(t) = x_S(t)\n"
        ")\n"
        'names = Dict("x_S" => "S", "x_X" => "X", "p_mu" => "mu", "p_K" => "K", "p_Y" => "Y")'
    )


def test_julia_constants_are_exact_rationals_and_names_are_sanitized(simple_model):
    """A rational constant is written p//q, and A_to_B.k becomes p_A_to_B_k."""
    x = _state("x-1")
    system = _system("r", ["x-1"], [], [mul(Const(Fraction(-3, 20)), x)])
    text = to_structural_identifiability_jl(system, ["x-1"])
    assert "x_x_1'(t) = (-3//20)*x_x_1(t)," in text
    assert "y_x_1(t) = x_x_1(t)\n" in text
    assert "p_A_to_B_k*x_A(t)" in to_structural_identifiability_jl(
        rational_system(simple_model), ["A"]
    )


def test_julia_name_collision_is_refused():
    """Two names that sanitize to one Julia identifier are refused."""
    system = _system("c", ["a-b", "a_b"], [], [_state("a-b"), _state("a_b")])
    with pytest.raises(ValueError, match="same Julia identifier"):
        to_structural_identifiability_jl(system, ["a-b"])
