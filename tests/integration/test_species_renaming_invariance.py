"""Renaming every species of a shipped model changes no result (#1611, step 1).

Behaviour must follow what a model declares (each species' ``phase:``,
``composition:``, ``nitrogen_form``, the ``populations:`` block), never what a
species or the model is called. Each test below computes one answer on a
shipped model and on :func:`~tests.model_variants.with_renamed_species` of it,
which gives every species a neutral name (``q00``, ``q01``, ...) in the declared
order and renames the model, and requires the two answers to agree species for
species. A result that changes was decided by a name.

The models are every one :func:`shipped_model_names` lists, so a model shipped
later is covered without a change here. A check that reads the composition
table applies only to a model that declares ``composition:`` on its species: a
model without one (the ozone, UV and precipitation models) has no table to
compare.
"""

import functools

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import BatchReactor
from aquakin.plant import Plant
from aquakin.plant._constants import lumped_tss_state, solids_species, tss_weights
from aquakin.plant.measures import measure_map
from aquakin.schema.loader import load_model, shipped_model_data, shipped_model_names
from aquakin.utils.composition import dissolved_gases, nitrogen_forms
from tests import jit_maps
from tests.helpers import tank_class
from tests.model_variants import (
    compiled,
    declares_composition,
    renamed_species,
    with_renamed_species,
)

MODELS = shipped_model_names()

#: The model whose solves run in the fast tier. Each other model's batch and
#: plant solves compile two programs of their own (5 to 85 s a model), so they
#: run in the slow tier, a mark per case; every model's reaction term, phases,
#: composition and channels are checked in the fast tier, without a solve.
#: asm1's batch and plant cases (about 10 and 15 s) are the fast tier's one
#: check that the solves and the mass balance read no species name.
_FAST_SOLVES = {"asm1"}

#: The composition channels a measured stream can name (``plant/measures.py``).
_CHANNELS = ("COD", "TKN", "NOx", "TN", "TP", "TSS")


@functools.cache
def _pair(name):
    """The shipped model and its renamed variant (compiled once per process)."""
    return load_model(name), compiled(with_renamed_species(shipped_model_data(name)))



def _outcome(f, model):
    """What ``f(model)`` returns, or the class of the error it raises: the
    renamed model must fail the same way where the original fails (its message
    names the model, so only the class is compared)."""
    try:
        return f(model)
    except (KeyError, ValueError) as exc:
        return type(exc)


@pytest.fixture
def _released_after():
    """Drop the compiled programs after a solve test: each model's batch and
    plant programs serve that test alone, and the slow cases together compile
    more than one process may map (``vm.max_map_count``, 65,530; about 65,000
    mappings when the module was released only at its end, #1867)."""
    yield
    jit_maps.release_compiled_programs()


def _solve_cases(names):
    return [n if n in _FAST_SOLVES else pytest.param(n, marks=pytest.mark.slow) for n in names]


@pytest.mark.parametrize("name", MODELS)
def test_the_renaming_gives_every_species_a_new_name(name):
    """The variant is the model under other names: same species count, none of
    the old names left, same reactions, parameters and conditions."""
    original, renamed = _pair(name)
    assert list(renamed.species) == list(renamed_species(shipped_model_data(name)).values())
    assert not set(original.species) & set(renamed.species)
    assert list(renamed.reaction_names) == list(original.reaction_names)
    assert list(renamed.parameters) == list(original.parameters)
    assert list(renamed.conditions_required) == list(original.conditions_required)
    assert renamed.positivity_excluded == original.positivity_excluded


@pytest.mark.parametrize("name", MODELS)
def test_the_reaction_term_does_not_depend_on_species_names(name):
    """``dCdt`` at the model's default state, parameters and conditions is the
    same array: the compiled rates read species by position."""
    original, renamed = _pair(name)
    C = original.default_concentrations()
    conditions = {k: jnp.asarray([v]) for k, v in original.condition_defaults().items()}
    expected = np.asarray(original.dCdt(C, original.default_parameters(), conditions, 0))
    got = np.asarray(renamed.dCdt(C, renamed.default_parameters(), conditions, 0))
    assert np.any(expected), f"{name}: the default state is at rest, so this compares nothing"
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("name", _solve_cases(MODELS))
@pytest.mark.usefixtures("_released_after")
def test_a_batch_solve_does_not_depend_on_species_names(name):
    """A short batch solve from the default state (a tenth of the model's time
    unit) gives the same trajectory: the solver's per-species tolerances and
    every derived condition (pH, saturation indices) follow the declared data."""
    original, renamed = _pair(name)
    t = jnp.linspace(0.0, 0.1, 5)
    runs = [
        BatchReactor(m, m.default_conditions()).solve(m.default_concentrations(), (0.0, 0.1), t)
        for m in (original, renamed)
    ]
    expected = np.asarray(runs[0].C)
    assert np.max(np.abs(expected[-1] - expected[0])) > 0.0, f"{name}: nothing moved"
    # The same compiled arithmetic on the same numbers: bit-identical, up to a
    # summation order the compiler may choose differently.
    np.testing.assert_allclose(np.asarray(runs[1].C), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", MODELS)
def test_phases_and_populations_do_not_depend_on_species_names(name):
    """Each species keeps its declared phase, and each population its biomass,
    stores, substrates and store limits, by position."""
    original, renamed = _pair(name)
    to_old = dict(zip(renamed.species, original.species, strict=True))
    assert [renamed.species_phases[s] for s in renamed.species] == [
        original.species_phases[s] for s in original.species
    ]

    def roles(model, rename=lambda s: s):
        return [
            (
                p.name,
                rename(p.biomass),
                *(tuple(map(rename, g)) for g in (p.stores, p.substrates, p.may_produce)),
                tuple((rename(store), limit) for store, limit in p.store_limits),
            )
            for p in model.populations
        ]

    assert roles(renamed, lambda s: to_old.get(s, s)) == roles(original)


@pytest.mark.parametrize("name", [n for n in MODELS if declares_composition(shipped_model_data(n))])
def test_composition_and_nitrogen_forms_do_not_depend_on_species_names(name):
    """The composition table (every content, at the default parameters), the
    nitrogen form each species declares and the dissolved gases a measured COD
    leaves out are the same, species for species."""
    original, renamed = _pair(name)
    to_old = dict(zip(renamed.species, original.species, strict=True))
    assert {to_old[s]: c for s, c in renamed.composition().items()} == original.composition()
    assert {to_old[s]: f for s, f in nitrogen_forms(renamed).items()} == nitrogen_forms(original)
    assert {to_old[s] for s in dissolved_gases(renamed)} == dissolved_gases(original)


@pytest.mark.parametrize("name", [n for n in MODELS if declares_composition(shipped_model_data(n))])
def test_the_conservation_check_does_not_depend_on_species_names(name):
    """``check_conservation`` reports the same reactions, quantities and
    residuals (the N2 credit finds nitrate and N2 by their declared nitrogen
    form, not their names)."""
    original, renamed = _pair(name)

    def report(model):
        return sorted((r, q, round(float(v), 12)) for r, q, v in model.check_conservation())

    assert report(renamed) == report(original)


@pytest.mark.parametrize("name", [n for n in MODELS if declares_composition(shipped_model_data(n))])
@pytest.mark.parametrize("channel", _CHANNELS)
def test_measured_composition_channels_do_not_depend_on_species_names(name, channel):
    """A measured channel (COD, TKN, NOx, TN, TP) weighs the same species by the
    same amounts, or is refused the same way for a model that carries none."""
    original, renamed = _pair(name)

    def weights(model):
        return measure_map(model, [channel]).W[:, 0].tolist()

    assert _outcome(weights, renamed) == _outcome(weights, original)


@pytest.mark.parametrize("name", MODELS)
def test_the_settling_solids_do_not_depend_on_species_names(name):
    """The clarifiers' settling and TSS species (``solids_species``), the TSS
    each species carries (``tss_weights``) and the state that lumps the solids
    (``lumped_tss_state``) are the same species, read from what each declares."""
    original, renamed = _pair(name)
    to_old = dict(zip(renamed.species, original.species, strict=True))

    def solids(model, rename=lambda s: s):
        settling, tss = solids_species(model)
        weights = {rename(s): w for s, w in tss_weights(model).items()}
        lumped = lumped_tss_state(model)
        return (
            {rename(s) for s in settling},
            {rename(s) for s in tss},
            weights,
            None if lumped is None else rename(lumped),
        )

    assert _outcome(lambda m: solids(m, lambda s: to_old.get(s, s)), renamed) == _outcome(
        solids, original
    )


@pytest.mark.parametrize("name", _solve_cases([n for n in MODELS if declares_composition(shipped_model_data(n))]))
@pytest.mark.usefixtures("_released_after")
def test_a_one_tank_plant_and_its_mass_balance_do_not_depend_on_species_names(name):
    """A CSTR of the model fed its default composition for a tenth of its time
    unit: the same outlet, and the same mass-balance terms (inflow, outflow,
    gas, accumulation) for every conserved quantity it declares."""
    original, renamed = _pair(name)
    results = []
    for model in (original, renamed):
        plant = Plant("one_tank", time_unit=model.time_unit)
        plant.add_unit(
            tank_class(model)("tank", model, volume=100.0, input_port_names=["inlet"],
                              conditions=model.condition_defaults())
        )
        feed = model.influent(base="defaults", Q=100.0)
        plant.add_influent("feed", feed, to="tank.inlet")
        sol = plant.solve(t_span=(0.0, 0.1), t_eval=jnp.linspace(0.0, 0.1, 11))
        components = tuple(sorted({q for c in model.composition().values() for q in c}))
        mb = plant.mass_balance(sol, components=components)
        results.append(
            (
                np.asarray(plant.stream(sol, "tank.out").C),
                {q: (b.inflow, b.outflow, b.gas, b.accumulation) for q, b in mb.components.items()},
            )
        )
    (C0, balance0), (C1, balance1) = results
    np.testing.assert_allclose(C1, C0, rtol=1e-12, atol=0)
    assert balance1.keys() == balance0.keys()
    for q in balance0:
        np.testing.assert_allclose(balance1[q], balance0[q], rtol=1e-12, atol=0, err_msg=q)
