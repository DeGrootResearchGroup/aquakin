"""The mineral-equilibrium solve against a system with a closed-form answer.

One mineral ``M = A + B`` with ``[A] [B] = Ksp`` and no activity correction:
with ``X`` of it formed, ``(T_A - X)(T_B - X) = Ksp``, so

    X = ((T_A + T_B) - sqrt((T_A - T_B)^2 + 4 Ksp)) / 2

when ``T_A T_B > Ksp`` and ``X = 0`` otherwise. The solve must reach it across
the range that broke the earlier solver (a mineral so insoluble it takes nearly
all of the scarcer ion, a component a trace of the other, a component absent),
attach the right gradient, and refuse an answer that does not meet the
conditions rather than return it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin.core.precipitation_equilibrium as pe

CMAT = jnp.array([[1.0, 1.0]])


def _si_fn(log10_ksp):
    def si_fn(u, h, K, gamma, vant_hoff):
        return jnp.array([u[0] + u[1] - log10_ksp])

    return si_fn


def _solve(totals, log10_ksp):
    return pe.solve_equilibrium_amounts(
        jnp.asarray(totals, dtype=float),
        1e-7,
        298.15,
        si_fn=_si_fn(log10_ksp),
        Cmat=CMAT,
        model="none",
        ionic_strength=0.0,
    )[0]


def _closed_form(t_a, t_b, log10_ksp):
    ksp = 10.0**log10_ksp
    if t_a * t_b <= ksp:
        return 0.0
    return ((t_a + t_b) - np.sqrt((t_a - t_b) ** 2 + 4.0 * ksp)) / 2.0


@pytest.mark.parametrize(
    ("t_a", "t_b", "log10_ksp"),
    [
        (1.0, 2.0, -6.0),  # moderately soluble, both ions left
        (2.0, 2.0002, -26.4),  # very insoluble, near-stoichiometric (the FePO4 case)
        (1.0, 1e-12, -20.0),  # B a trace of A: nearly all of it precipitates
        (1e-12, 1.0, -20.0),  # the same with the roles swapped
        (3e-3, 5e-4, -2.0),  # undersaturated: nothing forms
        (850.0, 1e-6, -30.0),  # a large total against a small one
    ],
)
def test_solve_reaches_the_closed_form(t_a, t_b, log10_ksp):
    amount = float(_solve([t_a, t_b], log10_ksp))
    expected = _closed_form(t_a, t_b, log10_ksp)
    # The scarcer ion left in solution is what the closed form resolves least
    # well (a difference of nearly equal totals), so compare X to the
    # precision of the totals.
    assert amount == pytest.approx(expected, rel=1e-9, abs=1e-12 * max(t_a, t_b))


def test_a_component_the_state_lacks_forms_nothing():
    assert float(_solve([0.0, 1.0], -20.0)) == 0.0
    assert float(_solve([1.0, 0.0], -20.0)) == 0.0


def test_no_ions_form_nothing_and_differentiate_to_zero():
    totals = jnp.zeros(2)
    assert float(_solve(totals, -6.0)) == 0.0
    grad = jax.grad(lambda t: _solve(t, -6.0))(totals)
    np.testing.assert_array_equal(np.asarray(grad), [0.0, 0.0])


def test_gradient_matches_the_closed_form():
    t_a, t_b, log10_ksp = 1.0, 2.0, -6.0
    grad = np.asarray(jax.grad(lambda t: _solve(t, log10_ksp))(jnp.array([t_a, t_b])))
    root = np.sqrt((t_a - t_b) ** 2 + 4.0 * 10.0**log10_ksp)
    expected = [(1.0 - (t_a - t_b) / root) / 2.0, (1.0 + (t_a - t_b) / root) / 2.0]
    np.testing.assert_allclose(grad, expected, rtol=1e-8)


def test_a_solve_that_does_not_converge_returns_nan(monkeypatch):
    """With no iterations the start is returned unconverged: it must come back
    as NaN, not as a plausible amount."""
    monkeypatch.setattr(pe, "_IP_STEPS", 0)
    monkeypatch.setattr(pe, "_ACTIVE_ROUNDS", 0)
    assert np.isnan(float(_solve([1.0, 2.0], -6.0)))


# --- the acceptance test, one broken condition at a time ---------------------

T_A, T_B, LOG10_KSP = 1.0, 2.0, -6.0


def _accepted(c_a, c_b, X, totals=(T_A, T_B)):
    w = jnp.array([np.log10(c_a), np.log10(c_b), X])
    return bool(
        pe._accepted(
            w,
            jnp.asarray(totals),
            CMAT,
            lambda u: _si_fn(LOG10_KSP)(u, None, None, None, None),
            jnp.array([False]),
        )
    )


def _exact():
    X = _closed_form(T_A, T_B, LOG10_KSP)
    return T_A - X, T_B - X, X


def test_the_exact_answer_is_accepted():
    assert _accepted(*_exact())


def test_an_open_mass_balance_is_refused():
    c_a, c_b, X = _exact()
    assert not _accepted(c_a, c_b, X * (1.0 + 1e-6))


def test_a_supersaturated_answer_is_refused():
    # No solid at all: the mass balance closes, the mineral is supersaturated.
    assert not _accepted(T_A, T_B, 0.0)


def test_a_present_but_undersaturated_mineral_is_refused():
    # More solid than at equilibrium (half of the A left in solution): the mass
    # balance closes, the solution is undersaturated, yet the mineral is present.
    c_a, _, X = _exact()
    X = X + c_a / 2.0
    assert not _accepted(T_A - X, T_B - X, X)


def test_a_negative_amount_is_refused():
    # Undersaturated totals, a negative solid: mass closed, SI < 0, X < 0.
    totals = (1e-4, 1e-4)
    X = -1e-6
    assert not _accepted(totals[0] - X, totals[1] - X, X, totals=totals)


def test_a_non_finite_answer_is_refused():
    c_a, c_b, _ = _exact()
    assert not _accepted(c_a, c_b, np.nan)


@pytest.mark.parametrize(
    ("broken", "totals"),
    [
        (lambda c_a, c_b, X: (c_a, c_b, X * (1.0 + 1e-6)), (T_A, T_B)),
        (lambda c_a, c_b, X: (T_A, T_B, 0.0), (T_A, T_B)),
        (lambda c_a, c_b, X: (c_a / 2.0, c_b - c_a / 2.0, X + c_a / 2.0), (T_A, T_B)),
        (lambda c_a, c_b, X: (1.01e-4, 1.01e-4, -1e-6), (1e-4, 1e-4)),
    ],
    ids=["open mass balance", "supersaturated", "undersaturated", "negative"],
)
@pytest.mark.parametrize("first", [True, False])
def test_one_mineral_at_equilibrium_does_not_excuse_another(broken, totals, first):
    """Two minerals that share no ion, one of them exactly at equilibrium: the
    answer is refused for the other's fault, whichever comes first."""

    def answer(minerals):
        """``minerals``: each one's dissolved totals and amount, and its totals."""
        w = [np.log10(c) for m, _ in minerals for c in m[:2]] + [m[2] for m, _ in minerals]
        return bool(
            pe._accepted(
                jnp.array(w),
                jnp.array([t for _, pair in minerals for t in pair]),
                jnp.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]),
                lambda u: jnp.array([u[0] + u[1], u[2] + u[3]]) - LOG10_KSP,
                jnp.array([False, False]),
            )
        )

    exact = (_exact(), (T_A, T_B))
    faulty = (broken(*_exact()), totals)
    assert answer([exact, exact])
    assert not answer([faulty, exact] if first else [exact, faulty])
