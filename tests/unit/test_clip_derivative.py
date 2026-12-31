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


# Two amounts that are both exactly 0, in a rate law, a limiter and a precipitation
# block (#2188). The slope by each is the one-sided difference: a concentration can
# only rise from 0.

_COMPARED = {
    "max([A], 0)": (1.0, 0.0),
    "max(0, [A])": (1.0, 0.0),
    "min([A], [B])": (0.0, 0.0),
    "max([A], [B])": (1.0, 1.0),
    "max([A], [B], 0)": (1.0, 1.0),
    "min(5, max(0, [A]))": (1.0, 0.0),
    "max(0, min([A], [B]))": (0.0, 0.0),
}


@pytest.fixture(scope="module")
def comparing_model(tmp_path_factory):
    """One reaction per entry of ``_COMPARED``, each of rate constant 0.9."""
    reactions = "".join(
        f"""
  - name: r{i}
    rate: "mu * {law}"
    parameters: {{mu: {{value: 0.9, units: "1/d"}}}}
    stoichiometry: {{P: 1}}"""
        for i, law in enumerate(_COMPARED)
    )
    path = tmp_path_factory.mktemp("comparing") / "comparing.yaml"
    path.write_text(f"""
model: {{name: comparing, version: "1.0", description: "Rates with max and min."}}
species:
  - {{name: A, units: mol/m3, default_concentration: 0.0}}
  - {{name: B, units: mol/m3, default_concentration: 0.0}}
  - {{name: P, units: mol/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, units: K, default: 293.15}}
reactions:{reactions}
""")
    return aquakin.load_model_from_file(path)


def test_max_and_min_of_concentrations_have_the_slope_from_above_at_zero(comparing_model):
    """The batched kernel and the scalar closures give the same values and slopes, at
    two concentrations of 0 and where only one is."""
    model = comparing_model
    params, fields = model.default_parameters(), model.default_conditions().fields

    def batched(y):
        return model.rates(y, params, fields, 0)

    def scalar(y):
        return jnp.stack([rate(y, params, fields, 0) for rate in model.rate_callables])

    zero = jnp.zeros(3)
    expected = 0.9 * np.array(list(_COMPARED.values()))
    for rates in (batched, scalar):
        np.testing.assert_array_equal(rates(zero), np.zeros(len(_COMPARED)))
        for jacobian in (jax.jacfwd(rates), jax.jacrev(rates)):
            np.testing.assert_allclose(jacobian(zero)[:, :2], expected, rtol=1e-15, atol=0)
        difference = [rates(zero.at[i].set(1e-6)) / 1e-6 for i in (0, 1)]
        np.testing.assert_allclose(np.stack(difference, axis=1), expected, rtol=1e-12, atol=0)

    beside = jnp.array([0.0, 2.0, 0.0])
    np.testing.assert_array_equal(batched(beside), scalar(beside))
    np.testing.assert_allclose(
        jax.jacfwd(batched)(beside)[:, 0], [0.9, 0.9, 0.9, 0.0, 0.0, 0.9, 0.9], rtol=1e-15, atol=0
    )


@pytest.mark.parametrize("law", ["max([A] - [B], 0)", "min([A], 2 * [A])", "max([A], 1)"])
def test_other_comparisons_are_left_as_written(law):
    """The side a general argument can move to depends on what it is, and one quantity
    in both arguments would be counted twice, so those keep the plain function."""
    from aquakin.core.nodes import compare_amounts
    from aquakin.core.parser import parse_rate_expression

    tree = parse_rate_expression(law)
    assert compare_amounts(tree) is tree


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


def test_one_of_two_absent_reactants_does_not_start_a_limited_process():
    """Sewer growth takes ammonia and phosphate. With both gone, more of one alone
    leaves the limiter at 0; the minimum over the reactants gave each a share of the
    slope, up to 4e5 per day here. With one gone, its slope is the difference's."""
    model = aquakin.load_model("wats_sewer")
    params, fields = model.default_parameters(), model.default_conditions().fields
    ammonia, phosphate = (model.species_index[s] for s in ("S_NH", "S_PO4"))

    @jax.jit
    def rhs(y):
        return model.dCdt(y, params, fields, 0)

    jacobian = jax.jit(jax.jacfwd(rhs))
    one = jnp.maximum(model.default_concentrations(), 0.5).at[ammonia].set(0.0)
    both = one.at[phosphate].set(0.0)
    column = jacobian(one)[:, ammonia]
    difference = (rhs(one.at[ammonia].set(1e-8)) - rhs(one)) / 1e-8
    assert np.abs(column).max() > 1e4
    np.testing.assert_allclose(column, difference, rtol=1e-3, atol=1e-2)

    for i in (ammonia, phosphate):
        difference = (rhs(both.at[i].set(1e-6)) - rhs(both)) / 1e-6
        np.testing.assert_allclose(jacobian(both)[:, i], difference, rtol=1e-3, atol=1e-2)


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


def test_a_nan_ionic_strength_stays_nan():
    """A refused solve reports itself as NaN, which the guard at 0 must not hide."""
    from aquakin.core.ph_solver import _sqrt_ionic_strength

    np.testing.assert_array_equal(
        _sqrt_ionic_strength(jnp.array([0.0, 4.0, jnp.nan])), [0.0, 2.0, np.nan]
    )
