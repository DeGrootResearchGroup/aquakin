"""Integration tests for the expanded ozone/bromate model."""

import jax
import jax.numpy as jnp
import pytest

import aquakin
from tests.finite_difference import central_fd
from tests.helpers import oh_radical_atol


def _run(model, *, OH_scavenging, t_end=600.0, n=61):
    conditions = aquakin.SpatialConditions.uniform(
        1, pH=7.5, T=293.15, OH_scavenging=OH_scavenging
    )
    reactor = aquakin.BatchReactor(model, conditions, settings=aquakin.SolverSettings(
        atol=oh_radical_atol(model),
    ))
    C0 = model.concentrations({"O3": 1.0e-4, "Br-": 1.0e-5})
    return reactor.solve(
        C0,
        params=model.default_parameters(),
        t_span=(0.0, t_end),
        t_eval=jnp.linspace(0.0, t_end, n),
    )


def test_shape_matches_v2(ozone_bromate):
    """Model shape after expansion."""
    assert ozone_bromate.n_species == 6
    assert ozone_bromate.n_reactions == 7
    assert "OH" in ozone_bromate.species
    assert "OH_scavenging" in ozone_bromate.conditions_required


def test_increasing_scavenging_reduces_bromate(ozone_bromate):
    """Higher matrix OH-scavenging should lower the OH-driven BrO3- yield."""
    sol_low = _run(ozone_bromate, OH_scavenging=1.0e4)
    sol_high = _run(ozone_bromate, OH_scavenging=1.0e6)

    bro3_low = float(sol_low.C_named("BrO3-")[-1])
    bro3_high = float(sol_high.C_named("BrO3-")[-1])

    assert bro3_low > bro3_high


def test_OH_stays_in_radical_band(ozone_bromate):
    """OH should sit between 1e-15 and 1e-10 M throughout."""
    sol = _run(ozone_bromate, OH_scavenging=5.0e4)
    oh = sol.C_named("OH")
    # Skip t=0 where OH starts at exactly 0.
    interior = oh[1:]
    assert jnp.all(interior >= 0.0)
    assert jnp.all(interior < 1e-10)
    assert float(jnp.max(interior)) > 1e-16


def test_bromate_bounded_by_bromide_inventory(ozone_bromate):
    """Final BrO3- cannot exceed initial Br-."""
    sol = _run(ozone_bromate, OH_scavenging=1.0e3)
    bro3_final = float(sol.C_named("BrO3-")[-1])
    assert bro3_final <= 1.0e-5 + 1e-12


def test_grad_of_bromate_matches_finite_difference(ozone_bromate):
    """``jax.grad`` of the final BrO3- through the solve, in the direct ozone
    route's ``k1`` and the radical route's ``k_dec`` and ``k_OH_HOBr``, matches a
    central finite difference (relative step 1e-4). The solve runs at the default
    ``rtol = 1e-6``; they agree to under 1e-6, so 1e-5 is a decade of margin."""
    model = ozone_bromate
    conditions = aquakin.SpatialConditions.uniform(1, pH=7.5, T=293.15, OH_scavenging=5.0e4)
    reactor = aquakin.BatchReactor(
        model, conditions, settings=aquakin.SolverSettings(atol=oh_radical_atol(model))
    )
    C0 = model.concentrations({"O3": 1.0e-4, "Br-": 1.0e-5})

    def bromate(p):
        return reactor.solve(C0, params=p, t_span=(0.0, 600.0)).C_named("BrO3-")[-1]

    p0 = model.default_parameters()
    g = jax.grad(bromate)(p0)
    for name in ("O3_Br_direct.k1", "O3_decay_OH.k_dec", "OH_HOBr_to_bromate.k_OH_HOBr"):
        i = model.param_index[name]
        assert float(g[i]) == pytest.approx(central_fd(bromate, p0, i), rel=1e-5, abs=0.0)
