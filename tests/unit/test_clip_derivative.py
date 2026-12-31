"""A derivative at exactly zero is the one from above there (#2076, #2188).

``jnp.maximum(x, 0)`` has derivative 0.5 at ``x == 0``. A concentration sits at
exactly zero for an organism nobody seeded or a species the feed lacks, and every
AD route then agrees on a wrong gradient, so these tests compare with the value
just above zero and with finite differences, not with another AD route.
"""

from pathlib import Path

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


# max(x, 0) in a rate law of an x that cannot be negative, and precipitation at an
# absent ion (#2188).

_CLIPPED = {
    "max([A], 0)": (1.0, 0.0),
    "max(0, [A])": (1.0, 0.0),
    "max(2 * [A], 0)": (2.0, 0.0),
    "max([A] / 4 + [B], 0)": (0.25, 1.0),
    "max([A] * ([B] + 3), 0)": (3.0, 0.0),
    "min(5, max(0, [A]))": (1.0, 0.0),
}


@pytest.fixture(scope="module")
def clipping_model(tmp_path_factory):
    """One reaction per entry of ``_CLIPPED``, each of rate constant 0.9."""
    reactions = "".join(
        f"""
  - name: r{i}
    rate: "mu * {law}"
    parameters: {{mu: {{value: 0.9, units: "1/d"}}}}
    stoichiometry: {{P: 1}}"""
        for i, law in enumerate(_CLIPPED)
    )
    path = tmp_path_factory.mktemp("clipping") / "clipping.yaml"
    path.write_text(f"""
model: {{name: clipping, version: "1.0", description: "Rates with a clip at 0."}}
species:
  - {{name: A, units: mol/m3, default_concentration: 0.0}}
  - {{name: B, units: mol/m3, default_concentration: 0.0}}
  - {{name: P, units: mol/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, units: K, default: 293.15}}
reactions:{reactions}
""")
    return aquakin.load_model_from_file(path)


def test_a_clip_written_in_a_rate_law_has_the_slope_from_above_at_zero(clipping_model):
    """The batched kernel and the scalar closures give the same values and slopes, by
    each concentration alone and by both moving together, and still clip below 0."""
    model = clipping_model
    params, fields = model.default_parameters(), model.default_conditions().fields

    def batched(y):
        return model.rates(y, params, fields, 0)

    def scalar(y):
        return jnp.stack([rate(y, params, fields, 0) for rate in model.rate_callables])

    zero, together = jnp.zeros(3), jnp.array([1.0, 1.0, 0.0])
    expected = 0.9 * np.array(list(_CLIPPED.values()))
    below = jnp.array([-1.0, -2.0, 0.0])
    for rates in (batched, scalar):
        np.testing.assert_array_equal(rates(zero), np.zeros(len(_CLIPPED)))
        np.testing.assert_array_equal(jax.jacfwd(rates)(below)[:4], 0.0)
        for jacobian in (jax.jacfwd(rates), jax.jacrev(rates)):
            np.testing.assert_allclose(jacobian(zero)[:, :2], expected, rtol=1e-15, atol=0)
        along = jax.jvp(rates, (zero,), (together,))[1]
        np.testing.assert_allclose(along, rates(1e-9 * together) / 1e-9, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(batched(below), scalar(below))


@pytest.mark.parametrize("law", [
    "max([A] - [B], 0)", "max(k * [A], 0)", "max([A] / [B], 0)", "max([A] / ([B] + 1), 0)", "max([A] + {T}, 0)",
    "max([A], [B])", "max([A], 1)", "max(-1 * [A], 0)", "min([A], 0)",
])
def test_other_comparisons_are_left_as_written(law):
    """The side is known only for a clip at 0 of what cannot be negative; a parameter,
    a condition or a difference can be."""
    from aquakin.core.nodes import amounts_above_zero
    from aquakin.core.parser import parse_rate_expression

    tree = parse_rate_expression(law)
    assert amounts_above_zero(tree) is tree


def test_the_first_of_an_ion_takes_calcium_into_its_pairs():
    """The first phosphate pairs with calcium, so calcite forms more slowly, and the
    first calcium takes phosphate from struvite. The floor on the paired totals
    dropped both: the calcium slope by phosphate was 1e-8 for 2.15e-3."""
    model = aquakin.load_model("precipitation_struvite_calcite")
    params, fields = model.default_parameters(), model.default_conditions().fields

    @jax.jit
    def rhs(y):
        return model.dCdt(y, params, fields, 0)

    jacobians = jax.jit(jax.jacfwd(rhs)), jax.jit(jax.jacrev(rhs))
    # A solid's own ion has an infinite slope where it is absent, so each absent ion
    # is compared through the mineral it is not part of.
    for absent, read in (("S_PO4", "S_Ca"), ("S_Mg", "S_Ca"), ("S_Ca", "S_Mg"), ("S_IC", "S_Mg")):
        i, j = model.species_index[absent], model.species_index[read]
        C = model.default_concentrations().at[i].set(0.0)
        difference = float((rhs(C.at[i].set(1e-6)) - rhs(C))[j] / 1e-6)
        assert abs(difference) > 1e-4
        for jacobian in jacobians:
            assert float(jacobian(C)[j, i]) == pytest.approx(difference, rel=1e-3)


@pytest.fixture(scope="module", params=["davies", "debye_huckel"])
def no_background(request, tmp_path_factory):
    """Metal phosphate precipitation with no background electrolyte, so the ionic
    strength is 0 where no ion is present."""
    import yaml

    source = Path(aquakin.__file__).parent / "models/precipitation_metal_phosphate_bounded.yaml"
    spec = yaml.safe_load(source.read_text())
    spec["precipitation"].update(activity_model=request.param, ionic_strength_offset=0.0)
    path = tmp_path_factory.mktemp("no_background") / "model.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return aquakin.load_model_from_file(path)


def test_the_jacobian_without_any_ion_is_the_solids_dissolving(no_background):
    """At an ionic strength of 0 the root in the activity coefficients turned the
    whole Jacobian NaN. Without ions a solid dissolves at its rate constant, so the
    derivative by each solid is its stoichiometry times -k."""
    model = no_background
    params, fields = model.default_parameters(), model.default_conditions().fields

    def rhs(y):
        return model.dCdt(y, params, fields, 0)

    zero = jnp.zeros(model.n_species)
    jacobian = np.asarray(jax.jacfwd(rhs)(zero))
    difference = np.stack(
        [(rhs(zero.at[i].set(1e-6)) - rhs(zero)) / 1e-6 for i in range(model.n_species)], axis=1
    )
    solids = [i for i, name in enumerate(model.species) if name.startswith("X_")]
    assert np.abs(np.diag(jacobian)[solids]).min() > 1.0
    np.testing.assert_allclose(jacobian[:, solids], difference[:, solids], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.delete(jacobian, solids, axis=1), 0.0)


def test_an_ion_the_ionic_strength_does_not_count_keeps_the_jacobian_loud(tmp_path):
    """Ammonium read by ``activities:`` alone is there at an ionic strength of 0, where
    its activity falls as the root of the first iron: an infinite slope. A guard would
    give a finite one, so the NaN stays."""
    import yaml

    source = Path(aquakin.__file__).parent / "models/precipitation_metal_phosphate_bounded.yaml"
    spec = yaml.safe_load(source.read_text())
    spec["species"].append({"name": "S_NH", "units": "mol/m3", "default_concentration": 5.0,
                            "phase": "soluble"})
    spec["precipitation"].update(ionic_strength_offset=0.0, activities=[
        {"name": "a_NH4", "species": "S_NH", "molar_mass": 1000, "charge": 1,
         "fraction": "ammonia"}])
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    model = aquakin.load_model_from_file(path)
    ammonia, iron = model.species_index["S_NH"], model.species_index["S_Fe3"]
    fields, params = model.default_conditions().fields, model.default_parameters()

    def activity(y):
        return model.derived_condition_fn(y, params, fields, 0)["a_NH4"]

    C = jnp.zeros(model.n_species).at[ammonia].set(5.0)
    slopes = [float(activity(C.at[iron].set(h)) - activity(C)) / h for h in (1e-4, 1e-6)]
    assert abs(slopes[1]) > 5.0 * abs(slopes[0]) > 0.0
    assert np.isnan(jax.grad(activity)(C)[iron])
    # With a trace of iron the slope is finite, and the difference's.
    trace = C.at[iron].set(1e-3)
    difference = (activity(trace.at[iron].add(1e-6)) - activity(trace.at[iron].add(-1e-6))) / 2e-6
    assert float(jax.grad(activity)(trace)[iron]) == pytest.approx(float(difference), rel=1e-5)


def test_the_root_of_the_ionic_strength_keeps_a_nan():
    """A refused solve reports itself as NaN, which the guard at 0 must not hide."""
    from aquakin.core.ph_solver import _sqrt_ionic_strength

    I = jnp.array([0.0, 4.0, jnp.nan])
    np.testing.assert_array_equal(_sqrt_ionic_strength(I, True), [0.0, 2.0, np.nan])
