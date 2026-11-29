"""Plant DGSM screens on the single-CSTR plant: the fast-tier check of
``Plant.steady_state_dgsm`` and ``Plant.dynamic_dgsm``.

The BSM1 versions of these checks (``test_steady_state.py``,
``test_dynamic_sensitivity.py``) are ``slow``, so on a normal PR nothing else
runs either screen. The plant here has closed forms for both outputs, so each
screen is checked against the generic :func:`aquakin.dgsm` applied to the closed
form with the same Sobol seed: the same sample points and the same bound formula,
with the plant's solve and sensitivity replaced by exact values.

The tank is ``dA/dt = 0.1 (1 - A) - k A`` with ``A(0) = 1``, so

- at steady state ``A* = 0.1 / (0.1 + k)``;
- at time ``t``, ``A(t) = A* + (1 - A*) exp(-(0.1 + k) t)``.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

K = "simple_decay.A_to_B.k"
RANGES = np.array([[0.05, 0.2]])
T_END = 20.0


def _steady_A(x):
    return 0.1 / (0.1 + x[0])


def _A_at_end(x):
    a_star = _steady_A(x)
    return a_star + (1.0 - a_star) * jnp.exp(-(0.1 + x[0]) * T_END)


def _reference(fn, n_samples):
    return aquakin.dgsm(fn, RANGES, input_names=[K], n_samples=n_samples, seed=0).ranked()[0][1]


def test_steady_state_dgsm_matches_the_closed_form(make_cstr_plant):
    """The steady-state screen gives the Sobol total-index bound of the closed
    form, and its convergence study re-aggregates each prefix of the samples to
    the bound a screen of that many samples gives. The tolerance is two decades
    above the steady-state solve's ``tol = 1e-6`` (measured: 5e-6)."""
    plant = make_cstr_plant()
    res = plant.steady_state_dgsm(
        RANGES,
        output_fn=lambda y: jnp.array([plant.states_by_unit(y)["tank"][0]]),
        output_names=["A"],
        wrt=[K],
        n_samples=16,
        seed=0,
    )
    assert res.n_samples == 16 and res.sobol_total_bound.shape == (1, 1)
    assert res.ranked("A")[0] == (K, pytest.approx(_reference(_steady_A, 16), rel=1e-4))

    counts, bound, std_error = res.convergence(counts=[4, 8, 16])
    assert list(np.asarray(counts)) == [4, 8, 16]
    for n, b in zip([4, 8, 16], np.asarray(bound)[:, 0, 0], strict=True):
        assert b == pytest.approx(_reference(_steady_A, n), rel=1e-4), n
    assert np.all(np.asarray(std_error) > 0)


def test_dynamic_dgsm_matches_the_closed_form(make_cstr_plant):
    """The transient screen gives the bound of the closed-form ``A(t_end)``, and
    its convergence study does the same for each prefix. Forward mode: the
    reverse adjoint is the BSM1 test's (it compiles for half a minute even here).
    The tolerance is a decade above the solve's ``rtol = 1e-6`` (measured: 2e-7)."""
    plant = make_cstr_plant()
    res = plant.dynamic_dgsm(
        RANGES,
        output_fn=lambda sol: jnp.array([sol.C_named("tank", "A")[-1]]),
        t_span=(0.0, T_END),
        t_eval=jnp.linspace(0.0, T_END, 5),
        wrt=[K],
        n_samples=16,
        seed=0,
        mode="forward",
    )
    assert int(res.n_valid[0]) == 16
    assert res.ranked(0)[0] == (K, pytest.approx(_reference(_A_at_end, 16), rel=1e-5))

    counts, bound, _ = res.convergence(counts=[8, 16])
    for n, b in zip([8, 16], np.asarray(bound)[:, 0, 0], strict=True):
        assert b == pytest.approx(_reference(_A_at_end, n), rel=1e-5), n
