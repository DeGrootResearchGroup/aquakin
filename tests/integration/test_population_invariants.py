"""What each declared population does: only nitrifiers oxidize nitrogen, and
growth consumes a substrate.

A model's ``populations:`` block names each population's biomass, its internal
stores, the species it grows on and the oxidized nitrogen species it may
produce. Conservation cannot check these: a heterotroph that turns N2 back into
nitrate, or a biomass that grows from nothing it declares, can still balance
every quantity.

**A population's own flux.** The flux of population ``p`` at a state ``C`` is
the net reaction term with its biomass present, less the term with its biomass
set to zero: ``(r(C) - r(C with X_p = 0)) @ stoich``. Every rate that needs the
biomass vanishes with it, so the difference is what the population does,
whatever the reactions are called. Each population is checked alone: in its
states the other populations' biomass, and the stores it does not share, are
zero, so a neighbour's growth is not booked to it. The states are
:func:`tests.helpers.random_states`, each species on a log scale around its
default with a random share set to exactly zero.

**Only nitrifiers oxidize nitrogen.** Oxidized nitrogen here is a species with
nitrogen and less than -12/7 g COD per g N in the composition table: more
oxidized than N2 (nitrite, nitrate, NO, N2O). Weighted by its electron-accepting
capacity (minus its COD content), the population's net production of these
species is its oxidizing work on nitrogen. A population with no oxidized
nitrogen in ``may_produce`` must never raise that capacity; one that lists some
must never net-produce an oxidized nitrogen species it does not list.

**Growth needs substrate.** In every state where the population's biomass
grows, at least one of its ``substrates`` is consumed.

**Every biomass is declared.** A species that is made only where it is already
present (its gross production vanishes, at every sampled state, when it alone
is set to zero) and that carries organic COD grows on itself: it is a biomass,
and must be the ``biomass`` of a declared population. That keeps a new model
from skipping the block, and an added population from skipping its entry.

Where a published model breaks an invariant, the case is listed in
``RECORDED_POPULATION_EXCEPTIONS`` with the reason and pinned by a witness state
in ``WITNESS_STATES``. A case that happens and is not listed fails; so does a
listed one that no longer happens at its witness.
"""

import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import N2_COD_PER_N, load_model_file, model_files, random_states, write_yaml

#: Random states drawn per species of each model.
N_PER_SPECIES = 60
#: The share of the species set to exactly zero in each state.
ZERO_SHARE = 0.3
#: A net rate this far past zero, relative to the gross flux of that species
#: through the population's reactions in that state, is round-off.
RELATIVE_TOL = 1e-9

OXIDIZES_N, GROWS_WITHOUT_SUBSTRATE = "oxidizes nitrogen", "grows without substrate"

#: "model file/population/invariant" cases a published model breaks. Each says
#: why. Do not add one to make the test pass: find the reactions that cause it.
#: ``scripts/check_test_integrity.py`` reads this table, so a new entry waits
#: for the owner's ``test-weakening-approved``.
RECORDED_POPULATION_EXCEPTIONS = {
    # Polyphosphate storage runs backwards once XPP/XPAO exceeds its maximum
    # (the published inhibition is negative between K_MAX and K_MAX + K_IPP);
    # the reversed anoxic storage row turns N2 back into nitrate
    # (test_electron_acceptor_signs.py records the same reversal).
    "aquakin/models/asm2d.yaml/PAO/" + OXIDIZES_N,
    # asm2d_chemp extends asm2d and keeps its PAO processes, so it has the same
    # reversal (seen since it declares a composition, which finds its nitrate).
    "aquakin/models/asm2d_chemp.yaml/PAO/" + OXIDIZES_N,
    "aquakin/models/asm3_biop.yaml/PAO/" + OXIDIZES_N,
    # Glycogen formation from PAO biomass returns electron acceptor whether or
    # not PHA is being consumed; with no glycogen and PHA stored, the anoxic
    # PAOs make nitrate from N2. Kept as published (#1013).
    "aquakin/models/asm2d_tud.yaml/PAO/" + OXIDIZES_N,
}

#: A state at which each recorded case happens (g/m3; unnamed species are 0).
#: The same anoxic corners as test_electron_acceptor_signs.py's witnesses.
WITNESS_STATES = {
    "aquakin/models/asm2d.yaml/PAO/" + OXIDIZES_N: dict(
        SNO3=5.0, SN2=10.0, SPO4=1.0, SALK=0.005, XPAO=1000.0, XPP=350.0, XPHA=50.0
    ),
    "aquakin/models/asm2d_chemp.yaml/PAO/" + OXIDIZES_N: dict(
        SNO3=5.0, SN2=10.0, SPO4=1.0, SALK=0.005, XPAO=1000.0, XPP=350.0, XPHA=50.0
    ),
    "aquakin/models/asm3_biop.yaml/PAO/" + OXIDIZES_N: dict(
        SNO=5.0, SN2=10.0, SPO4=10.0, SHCO=0.005, XPAO=1000.0, XPP=225.0, XPHA=200.0
    ),
    "aquakin/models/asm2d_tud.yaml/PAO/" + OXIDIZES_N: dict(
        SNO=5.0, SN2=10.0, SNH=10.0, SPO=10.0, SHCO=0.005, XPAO=1000.0, XPP=100.0, XPHA=200.0
    ),
}



def oxidized_nitrogen(composition):
    """``{species: electron-accepting capacity per unit}`` for each nitrogen
    species more oxidized than N2 (minus its COD content)."""
    return {
        s: -c["COD"]
        for s, c in composition.items()
        if c.get("N", 0.0) > 0.0
        and c.get("COD", 0.0) / c["N"] < N2_COD_PER_N
        and not math.isclose(c.get("COD", 0.0) / c["N"], N2_COD_PER_N, rel_tol=1e-9)
    }


def _beyond(values, gross):
    """Where ``values`` is positive past round-off of ``gross``."""
    return values > RELATIVE_TOL * gross + np.finfo(float).tiny


def _population_flux(model, pop, C, rates):
    """The population's own net reaction term and its gross flux per species,
    at the states ``C`` with the other populations' biomass and unshared
    stores zeroed."""
    others = {
        s
        for q in model.populations
        if q.name != pop.name
        for s in (q.biomass, *q.stores)
        if s not in pop.stores
    }
    C = C.copy()
    C[:, [model.species_index[s] for s in others]] = 0.0
    off = C.copy()
    off[:, model.species_index[pop.biomass]] = 0.0
    r = rates(jnp.asarray(C)) - rates(jnp.asarray(off))
    stoich = np.asarray(model.compute_stoich(model.default_parameters()))
    return r @ stoich, np.abs(r) @ np.abs(stoich)


def population_violations(model, C=None):
    """``{"population/invariant"}`` for each invariant a population of
    ``model`` breaks at some state of ``C`` (by default the sampled states)."""
    params = model.default_parameters()
    fields = model.default_conditions().fields
    oxidized = oxidized_nitrogen(model.composition(params=params) or {})
    if C is None:
        C, _ = random_states(model, N_PER_SPECIES, ZERO_SHARE)
    jitted = jax.jit(jax.vmap(lambda c: model.rates(c, params, fields, 0)))

    def rates(states):
        return np.asarray(jitted(states))

    ix, found = model.species_index, set()
    for pop in model.populations:
        net, gross = _population_flux(model, pop, C, rates)
        assert np.all(np.isfinite(net)), f"{model.name}/{pop.name}: non-finite flux"
        allowed = [s for s in pop.may_produce if s in oxidized]
        if allowed:
            oxidizes = any(
                np.any(_beyond(net[:, ix[s]], gross[:, ix[s]]))
                for s in oxidized
                if s not in allowed
            )
        else:
            weights = np.zeros(len(model.species))
            for s, w in oxidized.items():
                weights[ix[s]] = w
            oxidizes = np.any(_beyond(net @ weights, gross @ weights))
        if oxidizes:
            found.add(f"{pop.name}/{OXIDIZES_N}")
        b = ix[pop.biomass]
        grows = _beyond(net[:, b], gross[:, b])
        eats = np.zeros(len(C), dtype=bool)
        for s in pop.substrates:
            eats |= _beyond(-net[:, ix[s]], gross[:, ix[s]])
        if np.any(grows & ~eats):
            found.add(f"{pop.name}/{GROWS_WITHOUT_SUBSTRATE}")
    return found


def self_growing(model):
    """The organic species whose gross production vanishes whenever the species
    itself is zero: a biomass growing on itself. Oxygen also qualifies in a
    model whose storage row can return it (made only where an oxygen term is
    nonzero), which the positive-COD requirement excludes; without a
    composition table every such species counts."""
    params = model.default_parameters()
    fields = model.default_conditions().fields
    composition = model.composition(params=params)
    C, _ = random_states(model, N_PER_SPECIES // 10, 0.0)
    rates = jax.jit(jax.vmap(lambda c: model.rates(c, params, fields, 0)))
    made_by = np.clip(np.asarray(model.compute_stoich(params)), 0.0, None)
    found = set()
    for i, s in enumerate(model.species):
        if composition and composition.get(s, {}).get("COD", 0.0) <= 0.0:
            continue
        made = np.asarray(rates(jnp.asarray(C))) @ made_by[:, i]
        without = C.copy()
        without[:, i] = 0.0
        made_without = np.asarray(rates(jnp.asarray(without))) @ made_by[:, i]
        if np.any(made > 0.0) and np.all(made_without <= RELATIVE_TOL * made):
            found.add(s)
    return found


def _recorded(path):
    return {
        case.removeprefix(path + "/")
        for case in RECORDED_POPULATION_EXCEPTIONS
        if case.startswith(path + "/")
    }


@pytest.mark.parametrize("path", model_files())
def test_populations_do_only_what_they_declare(path):
    """At every sampled state, no population oxidizes nitrogen it does not
    declare, and none grows without consuming a declared substrate, unless
    RECORDED_POPULATION_EXCEPTIONS says why."""
    found = population_violations(load_model_file(path))
    assert found - _recorded(path) == set(), "not in RECORDED_POPULATION_EXCEPTIONS"


@pytest.mark.parametrize("path", model_files())
def test_every_biomass_belongs_to_a_declared_population(path):
    model = load_model_file(path)
    declared = {pop.biomass for pop in model.populations}
    assert self_growing(model) - declared == set(), "add it to the populations: block"


@pytest.mark.parametrize("case", sorted(RECORDED_POPULATION_EXCEPTIONS))
def test_every_recorded_exception_is_still_there(case):
    """Each recorded case still happens at its witness state, so the list
    cannot outlive what it records."""
    path, population, invariant = case.rsplit("/", 2)
    model = load_model_file(path)
    C = np.array([[WITNESS_STATES[case].get(s, 0.0) for s in model.species]])
    assert population_violations(model, C) == {f"{population}/{invariant}"}


_HAND_BUILT = """
model: {name: hand_built}
species:
  - {name: S, composition: {COD: 1.0}}
  - {name: NH4, composition: {N: 1.0}}
  - {name: NO2, composition: {COD: -3.4285714285714284, N: 1.0}, nitrogen_form: oxidized}
  - {name: NO3, composition: {COD: -4.571428571428571, N: 1.0}, nitrogen_form: oxidized}
  - {name: N2, composition: {COD: -1.714285714285714, N: 1.0}, nitrogen_form: gas}
  - {name: XH, composition: {COD: 1.0}}
  - {name: XA, composition: {COD: 1.0}}
parameters:
  k: {value: 1.0}
populations:
  - {name: H, biomass: XH, substrates: [S]}
  - {name: A, biomass: XA, substrates: [NH4], may_produce: [NO2]}
reactions:
  - name: heterotroph
    rate: "k * {heterotroph} * [XH]"
    stoichiometry: {heterotroph_stoichiometry}
  - name: nitrifier
    rate: "k * [NH4] * [XA]"
    stoichiometry: {nitrifier_stoichiometry}
"""


@pytest.mark.parametrize(
    ("heterotroph", "nitrifier", "found"),
    [
        # Denitrification on S and nitritation, as declared.
        (("[S] * [NO3]", "{S: -1, NO3: -0.35, N2: 0.35, XH: 0.4}"), "{NH4: -1, NO2: 1}", set()),
        # The heterotrophs turn N2 into nitrate.
        (("[S] * [N2]", "{S: -1, N2: -0.1, NO3: 0.1, XH: 0.6}"), "{NH4: -1, NO2: 1}", {"H/" + OXIDIZES_N}),
        # The nitrifiers make nitrate, which they do not declare.
        (("[S]", "{S: -1, XH: 1}"), "{NH4: -1, NO3: 1}", {"A/" + OXIDIZES_N}),
        # The heterotrophs grow on nitrite, which is not their substrate.
        (("[NO2]", "{NO2: -1, N2: 1, XH: 0.1}"), "{NH4: -1, NO2: 1}", {"H/" + GROWS_WITHOUT_SUBSTRATE}),
    ],
    ids=["as-declared", "heterotroph-oxidizes", "unlisted-product", "growth-without-substrate"],
)
def test_the_check_finds_a_population_doing_what_it_does_not_declare(
    tmp_path, heterotroph, nitrifier, found
):
    rate, stoichiometry = heterotroph
    text = (
        _HAND_BUILT.replace("{heterotroph}", rate)
        .replace("{heterotroph_stoichiometry}", stoichiometry)
        .replace("{nitrifier_stoichiometry}", nitrifier)
    )
    model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    assert population_violations(model) == found


@pytest.mark.parametrize(
    ("composition", "found"),
    [
        # Organic: the heterotrophs and nitrifiers are both found.
        ("{COD: 1.0}", {"XH", "XA"}),
        # No composition table: every self-made species counts.
        (None, {"XH", "XA"}),
    ],
    ids=["organic", "no-composition"],
)
def test_a_biomass_is_found_from_the_rates(tmp_path, composition, found):
    """In the hand-built model both biomasses grow only where they are present;
    the substrates and products are made from other species."""
    text = (
        _HAND_BUILT.replace("{heterotroph}", "[S]")
        .replace("{heterotroph_stoichiometry}", "{S: -1, XH: 1}")
        .replace("{nitrifier_stoichiometry}", "{NH4: -1, NO2: 1, XA: 0.1}")
    )
    if composition is None:
        text = re.sub(r", composition: \{[^}]*\}(, nitrogen_form: \w+)?", "", text)
    model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    assert self_growing(model) == found


def test_oxidized_nitrogen_is_found_from_the_composition_table():
    """Nitrite and nitrate (and NO, N2O) are more oxidized than N2; ammonium,
    hydroxylamine and N2 itself are not. The weight is 8 g COD per electron a
    g N accepts on its way back to ammonium (14 g N per mole)."""
    model = aquakin.load_model("asm3_2step_n2o")
    found = oxidized_nitrogen(model.composition(params=model.default_parameters()))
    assert found == pytest.approx(
        {"SNO2": 24 / 7, "SNO3": 32 / 7, "SNO": 20 / 7, "SN2O": 16 / 7}, rel=1e-9
    )
