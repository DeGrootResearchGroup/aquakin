"""A clip at zero has its derivative from above there (#2076).

``jnp.maximum(x, 0)`` has derivative 0.5 at ``x == 0``. A concentration sits at
exactly zero for an organism nobody seeded or a species the feed lacks, and every
AD route then agrees on a wrong gradient, so these tests compare with the value
just above zero and with finite differences, not with another AD route.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.kernels import at_least
from aquakin.plant.streams import within


def test_at_least_is_the_clip_with_the_derivative_from_above():
    x = jnp.array([-2.0, -0.0, 0.0, 3.0, jnp.nan])
    np.testing.assert_array_equal(at_least(x, 0.0), jnp.maximum(x, 0.0))
    slope = jax.vmap(jax.grad(lambda v: at_least(v, 0.0)))(x[:4])
    np.testing.assert_array_equal(slope, [0.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "name, species",
    [("asm1", "XB_A"), ("asm2d", "XAUT"), ("asm3", "XA"), ("adm1", "X_ac"),  # organisms
     ("asm2d", "SPO4"),  # a reactant of the positivity limiter
     ("adm1", "S_IC")],  # an input of the pH solve
)
def test_the_rate_jacobian_by_an_absent_species_is_the_one_just_above_zero(name, species):
    """The column of the rate Jacobian by a species at exactly 0 is the one at
    1e-20: nothing in a rate law changes in between. With the even split it was
    half that for an organism."""
    model = aquakin.load_model(name)
    assert model.clip_negative_states
    i = model.species_index[species]
    C, params = model.default_concentrations(), model.default_parameters()
    fields = model.default_conditions().fields

    def rates(y):
        return model.rates(y, params, fields, 0)

    at_zero, above = (np.asarray(jax.jacfwd(rates)(C.at[i].set(v))[:, i]) for v in (0.0, 1e-20))
    assert np.isfinite(above).all() and np.abs(above).max() > 1e-3
    np.testing.assert_allclose(at_zero, above, rtol=1e-9, atol=0)


def test_the_gradient_of_a_solve_by_a_zero_seed_matches_a_finite_difference():
    """Nitrifiers after three days of an ``asm1`` batch by their seed, at a seed of
    exactly 0: 0.928 with the even split, 0.862 by the difference."""
    model = aquakin.load_model("asm1")
    i = model.species_index["XB_A"]
    C, params = model.default_concentrations(), model.default_parameters()
    reactor = aquakin.BatchReactor(
        model, model.default_conditions(), settings=aquakin.SolverSettings(rtol=1e-8)
    )

    def nitrifiers(seed):
        solution = reactor.solve(
            C.at[i].set(seed), params=params, t_span=(0.0, 3.0), t_eval=jnp.array([3.0])
        )
        return solution.C[-1, i]

    difference = (nitrifiers(1e-4) - nitrifiers(0.0)) / 1e-4
    assert difference > 0.5
    assert jax.grad(nitrifiers)(0.0) == pytest.approx(float(difference), rel=1e-4)


def test_the_positivity_limiter_has_the_derivative_from_above_at_zero():
    """A process of constant rate that consumes a species at 0: the limited rate is
    ``k C / threshold`` there, so its slope is ``k / threshold``, not half of it."""
    from aquakin.core.positivity import limiter_factor, limiter_thresholds

    model = aquakin.load_model("asm2d")
    i = model.species_index["SPO4"]
    stoich = jnp.zeros((1, model.n_species)).at[0, i].set(-1.0)
    C = model.default_concentrations().at[i].set(0.0)
    slope = jax.grad(lambda y: limiter_factor(model, jnp.ones(1), stoich, y)[0])(C)[i]
    threshold = jnp.broadcast_to(limiter_thresholds(model), C.shape)[i]
    assert float(slope) == pytest.approx(1.0 / float(threshold), rel=1e-12)


@pytest.mark.parametrize("name, product", [("S_Al", "X_AlPO4"), ("X_FePO4", "X_FePO4")])
def test_the_precipitation_equilibrium_counts_all_of_a_first_dose(name, product):
    """An ion or a solid at exactly 0: with phosphate to spare, a first dose of
    aluminium all ends as its phosphate, and iron phosphate stays as it is, so the
    slope is 1. It was 0.5."""
    model = aquakin.load_model("precipitation_metal_phosphate_equilibrium")
    i = model.species_index[name]
    C = model.default_concentrations().at[i].set(0.0)

    def formed(dose):
        return model.precipitation_equilibrium(C.at[i].set(dose))[model.species_index[product]]

    assert float(jax.grad(formed)(0.0)) == pytest.approx(1.0, rel=1e-6)


def test_a_slack_moves_the_derivative_and_not_the_value():
    """Within the slack below the bound the value is the bound and the derivative is
    ``x``'s; past it the bound's."""
    x = jnp.asarray([1.0, 0.5, 0.5 - 1e-12, 0.5 - 1e-6, jnp.nan])
    np.testing.assert_array_equal(at_least(x, 0.5, 1e-9), at_least(x, 0.5))
    slope = jax.vmap(jax.grad(lambda v, b: at_least(v, b, 1e-9), argnums=(0, 1)), (0, None))
    by_x, by_bound = slope(x[:4], 0.5)
    np.testing.assert_array_equal(by_x, [1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(by_bound, [0.0, 0.0, 0.0, 1.0])


def test_a_slack_applies_at_both_bounds_of_a_range():
    x = jnp.asarray([-1e-6, -1e-12, 0.5, 1.0 + 1e-12, 1.0 + 1e-6])
    np.testing.assert_array_equal(within(x, 0.0, 1.0, 1e-9), jnp.clip(x, 0.0, 1.0))
    slope = jax.vmap(jax.grad(lambda v: within(v, 0.0, 1.0, 1e-9)))(x)
    np.testing.assert_array_equal(slope, [0.0, 1.0, 1.0, 1.0, 0.0])
