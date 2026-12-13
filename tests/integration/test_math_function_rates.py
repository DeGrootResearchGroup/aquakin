"""End-to-end: a model whose rates use the general math functions.

The unit tests in ``tests/unit/test_nodes.py`` pin each node's arithmetic and
its guard. This file pins the thing the functions exist for: a rate law that
could not previously be written inside a model file at all -- a Beer-Lambert
attenuation ``exp(-alpha * z)`` -- now solves, and its attenuation coefficient
is an ordinary calibratable parameter that ``jax.grad`` reaches through the
solve. Before, ``alpha`` had to be folded into a precomputed fluence-rate
condition field, which put it outside the parameter vector and so outside
calibration, sensitivity and identifiability.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

FIXTURE = Path(__file__).parent.parent / "fixtures" / "math_functions_model.yaml"


@pytest.fixture(scope="module")
def model():
    return aquakin.load_model_from_file(FIXTURE)


@pytest.fixture(scope="module")
def reactor(model):
    return aquakin.BatchReactor(model, model.default_conditions())


def test_model_with_math_functions_loads_and_is_unit_clean(model):
    """exp / log / sqrt / min survive the load, and the dimensional check has
    nothing to say about a correctly written model using them."""
    assert model.check_units() == []
    assert model.n_species == 3


def test_model_with_math_functions_solves(model, reactor):
    """The rates integrate: the attenuated species decays, the product grows."""
    sol = reactor.solve(
        model.default_concentrations(), t_span=(0.0, 10.0), t_eval=jnp.linspace(0.0, 10.0, 5)
    )
    A = sol.C_named("A")
    C = sol.C_named("C")
    assert jnp.all(jnp.isfinite(sol.C))
    assert A[-1] < A[0]            # photolysed away
    assert C[-1] > C[0]            # product accumulates
    # The half-order species depletes to zero and the adaptive solver
    # undershoots it by ~5e-9 -- within its tolerance, and benign only because
    # ``safe_sqrt`` returns 0 rather than NaN for a slightly negative
    # argument. Without that guard the solve would fail here, not drift.
    assert jnp.all(sol.C >= -1e-7)


def test_grad_flows_through_solve_to_the_attenuation_coefficient(model, reactor):
    """``alpha`` lives inside ``exp()``. The gradient of a product
    concentration with respect to it must be finite and negative (more
    attenuation, less light, less product) and equal a central difference of
    solves at a tighter tolerance."""
    i_C = model.species_index["C"]
    i_alpha = model.param_index["photolysis.alpha"]

    def final_C(p):
        return reactor.solve(
            model.default_concentrations(), params=p, t_span=(0.0, 10.0)
        ).C[-1][i_C]

    g = jax.grad(final_C)(model.default_parameters())
    assert jnp.all(jnp.isfinite(g))
    assert g[i_alpha] < 0.0

    # and it is the real derivative, not an artefact of the guards. The
    # reference is a fourth-order central difference, step h = 1e-2, of solves
    # at rtol=1e-10: its truncation error (~h^4) is near 1e-12 relative and its
    # solver noise below 2 * 1e-10 * C / h, 3e-7 relative. The gradient through
    # the default solve (rtol=1e-6) differs from the exact derivative by the
    # solve's own error, a few times rtol (measured 1.3e-6), so it is compared
    # two decades above rtol. A second-order difference through the default
    # solve cannot be the reference: with h = 1e-5 its noise, about
    # rtol * C / h, is 10% of the gradient.
    tight = aquakin.BatchReactor(
        model, model.default_conditions(), settings=aquakin.SolverSettings(rtol=1e-10, atol=1e-14)
    )

    def tight_C(alpha):
        p = model.default_parameters().at[i_alpha].set(alpha)
        return tight.solve(model.default_concentrations(), params=p, t_span=(0.0, 10.0)).C[-1][i_C]

    alpha = float(model.default_parameters()[i_alpha])
    h = 1e-2
    fd = (
        tight_C(alpha - 2 * h) - 8 * tight_C(alpha - h) + 8 * tight_C(alpha + h) - tight_C(alpha + 2 * h)
    ) / (12 * h)
    assert float(g[i_alpha]) == pytest.approx(float(fd), rel=1e-4)


def test_grad_is_finite_from_a_fully_depleted_start(model, reactor):
    """The guards earn their keep here: starting every species at zero puts
    ``sqrt`` and ``log`` exactly on their singularities for the whole solve."""
    C0 = jnp.zeros(model.n_species)

    def total(p):
        return jnp.sum(reactor.solve(C0, params=p, t_span=(0.0, 10.0)).C[-1])

    g = jax.grad(total)(model.default_parameters())
    assert jnp.all(jnp.isfinite(g))
    # Every reaction conserves A+B+C, so the loss is the initial total (0) for
    # any parameters and its exact gradient is 0 -- including the log driver's
    # C_ref, whose rate does respond to it. That response moves A and C by
    # O(k_l t) = O(0.1) in opposite directions, so they cancel in the sum to
    # round-off (~1e-17), not exactly: atol is a few hundred eps of that size.
    np.testing.assert_allclose(np.asarray(g), 0.0, rtol=0, atol=1e-14)
