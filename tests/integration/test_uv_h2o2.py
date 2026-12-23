"""Integration tests for the built-in UV/H2O2 AOP model."""

import jax
import jax.numpy as jnp
import pytest

import aquakin
from tests.finite_difference import central_fd
from tests.helpers import oh_radical_atol


def _solve(model, *, fluence_rate, t_end=600.0, n=61):
    conditions = aquakin.SpatialConditions.uniform(
        1, fluence_rate=fluence_rate, OH_scavenging=5.0e4, pH=7.5
    )
    reactor = aquakin.BatchReactor(model, conditions, settings=aquakin.SolverSettings(
        atol=oh_radical_atol(model),
    ))
    return reactor.solve(
        model.default_concentrations(),
        params=model.default_parameters(),
        t_span=(0.0, t_end),
        t_eval=jnp.linspace(0.0, t_end, n),
    )


def test_model_shape(uv_h2o2):
    """Seven species (the peroxide, OH, the target and its products, HO2./O2.-,
    the carbonate total and the carbonate radical) and ten reactions; the pH is
    a condition."""
    model = uv_h2o2
    assert model.n_species == 7
    assert model.n_reactions == 10
    assert set(model.conditions_required) == {"fluence_rate", "OH_scavenging", "pH"}


def test_uv_on_decays_H2O2_and_target(uv_h2o2):
    model = uv_h2o2
    sol = _solve(model, fluence_rate=1.0)
    h2o2 = sol.C_named("H2O2")
    target = sol.C_named("target")
    assert float(h2o2[-1]) < float(h2o2[0])
    assert float(target[-1]) < float(target[0])
    # Monotone non-increasing within tolerance.
    assert jnp.all(jnp.diff(h2o2) <= 1e-12)
    assert jnp.all(jnp.diff(target) <= 1e-12)


def test_uv_off_holds_steady(uv_h2o2):
    model = uv_h2o2
    sol = _solve(model, fluence_rate=0.0)
    # Without photolysis there is no OH source, so H2O2 and target are conserved.
    assert float(sol.C_named("H2O2")[-1]) == pytest.approx(
        float(sol.C_named("H2O2")[0]), rel=1e-8
    )
    assert float(sol.C_named("target")[-1]) == pytest.approx(
        float(sol.C_named("target")[0]), rel=1e-8
    )


def test_higher_fluence_destroys_more_target(uv_h2o2):
    model = uv_h2o2
    sol_low = _solve(model, fluence_rate=0.5)
    sol_high = _solve(model, fluence_rate=5.0)
    assert float(sol_high.C_named("target")[-1]) < float(sol_low.C_named("target")[-1])


def test_grad_of_target_matches_finite_difference(uv_h2o2):
    """``jax.grad`` of the final target concentration through the solve, in each
    of the three rate constants of the photolysis, OH + H2O2 and OH + target
    steps, matches a central finite difference (relative step 1e-4). At the
    default ``rtol = 1e-6`` the solver's own error leaves the two 4e-4 apart;
    the HO2./O2.- dismutation makes the solve stiffer, so ``rtol = 1e-10`` is
    needed to bring them under 1e-6 (``rtol = 1e-8`` leaves 1.3e-5)."""
    model = uv_h2o2
    conditions = aquakin.SpatialConditions.uniform(1, fluence_rate=1.0, OH_scavenging=5.0e4, pH=7.5)
    reactor = aquakin.BatchReactor(
        model,
        conditions,
        settings=aquakin.SolverSettings(rtol=1e-10, atol=oh_radical_atol(model) * 1e-4),
    )
    C0 = model.default_concentrations()

    def target(p):
        return reactor.solve(C0, params=p, t_span=(0.0, 600.0)).C_named("target")[-1]

    p0 = model.default_parameters()
    g = jax.grad(target)(p0)
    for name in ("H2O2_photolysis.k_photo", "OH_H2O2.k_OH_H2O2", "OH_target.k_OH_target"):
        i = model.param_index[name]
        assert float(g[i]) == pytest.approx(central_fd(target, p0, i), rel=1e-5, abs=0.0)


# The constants of the HO2./O2.- and carbonate-radical chemistry, and the
# acid-base constants that split their reactants.
RADICAL_CONSTANTS = (
    "pKa_H2O2", "pKa_HO2", "pKa_H2CO3", "pKa_HCO3", "OH_H2O2.k_OH_HO2m",
    "HO2_dismutation.k_HO2_HO2", "HO2_O2_dismutation.k_HO2_O2", "OH_HCO3.k_OH_HCO3",
    "OH_CO3.k_OH_CO3", "CO3_H2O2.k_CO3_H2O2", "CO3_H2O2.k_CO3_HO2m", "CO3_O2.k_CO3_O2",
)  # fmt: skip


def test_grad_of_peroxide_in_the_radical_constants_matches_finite_difference(uv_h2o2):
    """With carbonate present at pH 8.2, the derivative of the final H2O2 along
    one direction in the relative changes of every radical constant, from
    ``jax.grad`` through the solve, matches a central finite difference along
    that direction (relative step 1e-4; each constant alone agrees to 3e-5,
    so 1e-4 is the bound)."""
    model = uv_h2o2
    conditions = aquakin.SpatialConditions.uniform(1, fluence_rate=1.0, OH_scavenging=0.0, pH=8.2)
    reactor = aquakin.BatchReactor(
        model,
        conditions,
        settings=aquakin.SolverSettings(rtol=1e-10, atol=oh_radical_atol(model) * 1e-4),
    )
    C0 = model.concentrations({"C_T": 4.0e-3})

    def peroxide(p):
        return reactor.solve(C0, params=p, t_span=(0.0, 600.0)).C_named("H2O2")[-1]

    p0 = model.default_parameters()
    direction = jnp.zeros_like(p0)
    for k, name in enumerate(RADICAL_CONSTANTS):
        direction = direction.at[model.param_index[name]].set(1.0 if k % 2 == 0 else -1.0)
    analytic = float(jnp.dot(jax.grad(peroxide)(p0), p0 * direction))
    h = 1e-4
    numeric = (float(peroxide(p0 * (1 + h * direction))) - float(peroxide(p0 * (1 - h * direction)))) / (2 * h)
    assert analytic == pytest.approx(numeric, rel=1e-4, abs=0.0)


@pytest.mark.parametrize("pH", [4.0, 4.8, 6.0])
def test_peroxyl_dismutation_matches_its_closed_form(uv_h2o2, pH):
    """HO2. + HO2. (k4) and HO2. + O2.- (k5) return one H2O2 each and take two
    from the HO2 pool, on its protonated fraction ``s = 1 / (1 + 10**(pH -
    pKa_HO2))``: d[H2O2]/dt = (k4 s**2 + k5 s (1 - s)) [HO2]**2 with nothing
    else running."""
    model = uv_h2o2
    C = model.concentrations({"H2O2": 0.0, "OH": 0.0, "target": 0.0, "HO2": 1.0e-6})
    params = model.default_parameters()
    named = {k: float(params[i]) for k, i in model.param_index.items()}
    cond = aquakin.SpatialConditions.uniform(1, fluence_rate=0.0, OH_scavenging=0.0, pH=pH)
    dCdt = model.dCdt(C, params, cond.fields, 0)
    s = 1.0 / (1.0 + 10.0 ** (pH - named["pKa_HO2"]))
    formed = (named["HO2_dismutation.k_HO2_HO2"] * s * s + named["HO2_O2_dismutation.k_HO2_O2"] * s * (1 - s)) * 1e-12
    i = model.species_index
    assert float(dCdt[i["H2O2"]]) == pytest.approx(formed, rel=1e-12, abs=0.0)
    assert float(dCdt[i["HO2"]]) == pytest.approx(-2.0 * formed, rel=1e-12, abs=0.0)
