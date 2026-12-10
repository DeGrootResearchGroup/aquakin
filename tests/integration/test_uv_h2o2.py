"""Integration tests for the built-in UV/H2O2 AOP model."""

import jax
import jax.numpy as jnp
import pytest

import aquakin
from tests.finite_difference import central_fd
from tests.helpers import oh_radical_atol


@pytest.fixture
def model():
    return aquakin.load_model("uv_h2o2")


def _solve(model, *, fluence_rate, t_end=600.0, n=61):
    conditions = aquakin.SpatialConditions.uniform(
        1, fluence_rate=fluence_rate, OH_scavenging=5.0e4
    )
    reactor = aquakin.BatchReactor(
        model,
        conditions,
        settings=aquakin.SolverSettings(
            atol=oh_radical_atol(model),
        ),
    )
    return reactor.solve(
        model.default_concentrations(),
        params=model.default_parameters(),
        t_span=(0.0, t_end),
        t_eval=jnp.linspace(0.0, t_end, n),
    )


def test_model_shape(model):
    assert model.n_species == 4
    assert model.n_reactions == 4
    assert set(model.conditions_required) == {"fluence_rate", "OH_scavenging"}


def test_uv_on_decays_H2O2_and_target(model):
    sol = _solve(model, fluence_rate=1.0)
    h2o2 = sol.C_named("H2O2")
    target = sol.C_named("target")
    assert float(h2o2[-1]) < float(h2o2[0])
    assert float(target[-1]) < float(target[0])
    # Monotone non-increasing within tolerance.
    assert jnp.all(jnp.diff(h2o2) <= 1e-12)
    assert jnp.all(jnp.diff(target) <= 1e-12)


def test_uv_off_holds_steady(model):
    sol = _solve(model, fluence_rate=0.0)
    # Without photolysis there is no OH source, so H2O2 and target are conserved.
    assert float(sol.C_named("H2O2")[-1]) == pytest.approx(float(sol.C_named("H2O2")[0]), rel=1e-8)
    assert float(sol.C_named("target")[-1]) == pytest.approx(
        float(sol.C_named("target")[0]), rel=1e-8
    )


def test_higher_fluence_destroys_more_target(model):
    sol_low = _solve(model, fluence_rate=0.5)
    sol_high = _solve(model, fluence_rate=5.0)
    assert float(sol_high.C_named("target")[-1]) < float(sol_low.C_named("target")[-1])


def test_grad_of_target_matches_finite_difference(model):
    """``jax.grad`` of the final target concentration through the solve, in each
    of the three rate constants, matches a central finite difference (relative
    step 1e-4). At the default ``rtol = 1e-6`` the solver's own error leaves the
    two 4e-4 apart; at ``rtol = 1e-8`` they agree to under 1e-6."""
    conditions = aquakin.SpatialConditions.uniform(1, fluence_rate=1.0, OH_scavenging=5.0e4)
    reactor = aquakin.BatchReactor(
        model,
        conditions,
        settings=aquakin.SolverSettings(rtol=1e-8, atol=oh_radical_atol(model) * 1e-2),
    )
    C0 = model.default_concentrations()

    def target(p):
        return reactor.solve(C0, params=p, t_span=(0.0, 600.0)).C_named("target")[-1]

    p0 = model.default_parameters()
    g = jax.grad(target)(p0)
    for name in model.parameters:
        i = model.param_index[name]
        assert float(g[i]) == pytest.approx(central_fd(target, p0, i), rel=1e-5, abs=0.0)
