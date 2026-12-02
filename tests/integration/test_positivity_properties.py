"""Positivity: a shipped model does not drain a species that is already at zero.

A concentration cannot go negative, so at any non-negative state a species at
exactly zero must not be consumed. Two checks, at seeded random states (each
species drawn on a log scale around its default, a random 30% of them set to
zero, and for every species a block of states in which it is one of the zeros,
so each species is checked at zero with whatever consumes it active):

- **by reaction** (:func:`drained_by_a_reaction`): no reaction consumes a
  species at zero, that is, every consumer of a species stops when it runs out.
  A reaction is active in most states, so a violation shows dozens of times and
  the recorded list can be compared exactly. A model with a positivity limiter
  (``positivity_threshold``) throttles its consumers at low concentration by
  design, so it is checked by the net term only;
- **net** (:func:`driven_negative`): the model's canonical reaction term
  :meth:`~aquakin.core.model.CompiledModel.dCdt`, the one every reactor and
  plant unit integrates, never has ``dC/dt < 0`` for a species at zero.

A model that tracks its suspended solids as a state (``XSS`` / ``XTSS``) has it
set from its particulates, as the reactions keep it, and it is not checked
itself, since it is a weighted sum of species that are.

Conservation (``check_conservation``) cannot catch a reaction that runs the
wrong way while still balancing; these checks can, because such a reaction
drains a species it does not depend on.

Where a published model has no switching function on a species it consumes
(ASM1 takes ammonium for heterotroph growth whatever the ammonium), it does
drain that species, and the pair is listed in ``RECORDED_DRAINS`` with the reason; a
known defect is listed with its issue. A pair that is drained and not listed
fails; so does a listed pair no reaction drains any more, so the list cannot
outlive what it records.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant._constants import LUMPED_TSS_SPECIES, lumped_tss_weights
from aquakin.plant.catalog import shipped_models

#: Random states drawn per species of each model, with that species at zero.
N_PER_SPECIES = 300
#: The share of the other species set to exactly zero in each state.
ZERO_SHARE = 0.3
#: A flux this far below zero, relative to the largest in that state, is
#: round-off (the equilibrium solve's ~1e-13), not a species being drained.
RELATIVE_TOL = 1e-9

#: "model/species" pairs drained at zero by the model as written. Each line says
#: why. Do not add a pair to make the test pass: find out which reaction drains
#: it. ``scripts/check_test_integrity.py`` reads this table, so a new entry
#: waits for the owner's ``test-weakening-approved``.
RECORDED_DRAINS = {
    # The published ASM1 has no ammonium switch on heterotroph growth, and no
    # alkalinity switch at all; the ammonia-limitation variant adds only the first.
    "asm1/SNH",
    "asm1/SALK",
    "asm1_ammonia_limitation/SALK",
    # ADM1: inorganic carbon and nitrogen close each reaction's carbon and
    # nitrogen balances, so disintegration, hydrolysis and uptake consume them
    # whatever their concentration.
    "adm1/S_IC",
    "adm1/S_IN",
    # No alkalinity switch on the reactions that consume it (anaerobic
    # maintenance; polyphosphate lysis; the AOB reactions).
    "asm2d_tud/SHCO",
    "asm3_biop/SHCO",
    "asm3_2step_n2o/SALK",
    # Polyphosphate storage runs backwards once XPP/XPAO exceeds its maximum:
    # the published ASM2d inhibition (K_MAX - XPP/XPAO)/(K_IPP + K_MAX - XPP/XPAO)
    # turns negative there.
    "asm2d_tud/SNH",
    "asm3_biop/SN2",
    # The published metabolic model forms glycogen from PAO biomass, which is
    # itself formed from PHA by the PHA-consumption reaction; glycogen needs
    # less oxidation than biomass, so the glycogen row on its own returns
    # electron acceptor (makes nitrate from N2, or O2). With PHA consumption it
    # nets to PHA -> glycogen, which consumes the acceptor; the glycogen rate
    # does not require PHA consumption to be running.
    "asm2d_tud/SN2",
    # NOB growth takes ammonium for its biomass N with no ammonium switch.
    "asm3_2step/SNH4",
    "asm3_2step_anammox/SNH4",
    "asm3_2step_comammox/SNH4",
    "asm3_2step_n2o/SNH4",
    # A metal moves from one equilibrium solid to the other through solution:
    # the phosphate relaxing down releases it as the hydroxide relaxing up takes
    # it, so the hydroxide's reaction alone consumes a metal at zero while the
    # net term (the equilibrium conserves each total) does not.
    "precipitation_metal_phosphate_equilibrium/S_Fe3",
    "precipitation_metal_phosphate_equilibrium/S_Al",
}


def _model_names():
    return sorted(m["name"] for m in shipped_models())


def _states(model, seed=0):
    """Non-negative states, ``(N_PER_SPECIES * n_species, n_species)``, and which
    entries are zero: block ``i`` has species ``i`` at zero among the others."""
    rng = np.random.default_rng(seed)
    default = np.asarray(model.default_concentrations())
    scale = np.where(default > 0, default, 1.0)
    n = model.n_species
    C = scale * 10.0 ** rng.uniform(-3.0, 1.0, size=(N_PER_SPECIES * n, n))
    zero = rng.random(C.shape) < ZERO_SHARE
    zero[np.arange(N_PER_SPECIES * n), np.repeat(np.arange(n), N_PER_SPECIES)] = True
    tss = [i for i, s in enumerate(model.species) if s in LUMPED_TSS_SPECIES]
    zero[:, tss] = False
    C[zero] = 0.0
    if tss:
        weights = lumped_tss_weights(model)
        C[:, tss[0]] = sum(w * C[:, model.species_index[s]] for s, w in weights.items())
    return C, zero


def _evaluate(model, method):
    params = model.default_parameters()
    fields = model.default_conditions().fields
    C, zero = _states(model)
    values = jax.jit(jax.vmap(lambda c: method(c, params, fields, 0)))(jnp.asarray(C))
    values = np.asarray(values)
    assert np.all(np.isfinite(values)), f"{model.name}: non-finite at a non-negative state"
    return values, zero, params


def drained_by_a_reaction(model):
    """The species some reaction of ``model`` consumes in a state where it is zero."""
    rates, zero, params = _evaluate(model, model.rates)
    stoich = np.asarray(model.compute_stoich(params))  # (n_reactions, n_species)
    flux = rates[:, :, None] * stoich[None, :, :]
    tol = RELATIVE_TOL * np.abs(flux).max(axis=(1, 2), keepdims=True)
    drained = (zero[:, None, :] & (flux < -tol)).any(axis=(0, 1))
    return {model.species[i] for i in np.flatnonzero(drained)}


def driven_negative(model):
    """The species ``model.dCdt`` drives below zero in a state where it is zero."""
    d, zero, _ = _evaluate(model, model.dCdt)
    tol = RELATIVE_TOL * np.abs(d).max(axis=1, keepdims=True)
    return {model.species[i] for i in np.flatnonzero((zero & (d < -tol)).any(axis=0))}


def _expected(name):
    return {pair.split("/")[1] for pair in RECORDED_DRAINS if pair.split("/")[0] == name}


def _limited(model):
    return model.positivity_threshold is not None


@pytest.mark.parametrize("name", _model_names())
def test_no_reaction_drains_a_species_at_zero(name):
    model = aquakin.load_model(name)
    if _limited(model):
        assert _expected(name) == set(), "a limited model is checked by its net term only"
        return
    found = drained_by_a_reaction(model)
    assert found - _expected(name) == set(), "drained at zero, not listed in RECORDED_DRAINS"
    assert _expected(name) - found == set(), "listed in RECORDED_DRAINS, no reaction drains it now"


@pytest.mark.parametrize("name", _model_names())
def test_the_reaction_term_never_drives_a_species_below_zero(name):
    """Net of every reaction (and of the model's positivity limiter, where it has
    one), a species at zero does not decrease, unless RECORDED_DRAINS says why."""
    model = aquakin.load_model(name)
    assert driven_negative(model) - _expected(name) == set()


def _limited_names():
    return [n for n in _model_names() if _limited(aquakin.load_model(n))]


def _limited_rates(model):
    """The process rates a limited model integrates: each rate times its
    positivity factor."""

    def rates(c, params, fields, loc):
        r = model.rates(c, params, fields, loc)
        return r * model._positivity_factor(r, model.compute_stoich(params), c)

    return rates


@pytest.mark.parametrize("name", _limited_names())
def test_no_limited_process_drains_a_species_at_zero(name):
    """The positivity limiter throttles whole processes, so a limited model is
    checked process by process too: once limited, no process consumes a
    species at zero. A species the model excludes from the limiter is checked
    by its own switching functions."""
    model = aquakin.load_model(name)
    rates, zero, params = _evaluate(model, _limited_rates(model))
    stoich = np.asarray(model.compute_stoich(params))
    flux = rates[:, :, None] * stoich[None, :, :]
    tol = RELATIVE_TOL * np.abs(flux).max(axis=(1, 2), keepdims=True)
    drained = (zero[:, None, :] & (flux < -tol)).any(axis=(0, 1))
    assert {model.species[i] for i in np.flatnonzero(drained)} == set()


@pytest.mark.parametrize("name", _limited_names())
def test_the_positivity_limiter_adds_no_conservation_residual(name):
    """In the random states with every zeroed species raised to 0.3 of the
    threshold, where the limiter throttles its consumers but their rates are
    not already zero, the limited reaction term balances every quantity of
    the model's composition table exactly as well as the unlimited
    ``stoich.T @ rates`` does: the limiter scales whole processes, so it adds
    no residual beyond round-off of the flux through each quantity. A
    per-species limiter left a residual of about 1e-3 of the flux on asm2d."""
    from aquakin.utils.balance import _composition_matrix

    model = aquakin.load_model(name)
    params = model.default_parameters()
    fields = model.default_conditions().fields
    _, content = _composition_matrix(model, model.composition(params=params))
    C, zero = _states(model)
    C = jnp.asarray(np.where(zero, 0.3 * model.positivity_threshold, C))
    stoich = np.asarray(model.compute_stoich(params))
    limited, rates = (
        np.asarray(jax.jit(jax.vmap(lambda c, f=f: f(c, params, fields, 0)))(C))
        for f in (model.dCdt, model.rates)
    )
    raw = rates @ stoich
    assert np.abs(limited - raw).max() > 1e-3 * np.abs(raw).max(), "the limiter is not active"
    flux = np.abs(rates) @ np.abs(stoich) @ np.abs(content).T
    added = np.abs(limited @ content.T) - np.abs(raw @ content.T)
    assert np.all(added <= 1e-12 * flux)


@pytest.mark.parametrize("name", _limited_names())
def test_a_lumped_solids_tracker_is_excluded_from_the_limiter(name):
    """A lumped suspended-solids state (``XTSS``) is a weighted sum of the
    particulates, not a reactant: a process that lowers it must not stop
    because it is low. Every limited model that tracks one excludes it."""
    model = aquakin.load_model(name)
    lumped = {model.species_index[s] for s in model.species if s in LUMPED_TSS_SPECIES}
    assert lumped <= set(model.positivity_excluded)


def test_recorded_drains_name_real_models_and_species():
    names = set(_model_names())
    for pair in RECORDED_DRAINS:
        model_name, species = pair.split("/")
        assert model_name in names, model_name
        assert species in aquakin.load_model(model_name).species_index, (model_name, species)
