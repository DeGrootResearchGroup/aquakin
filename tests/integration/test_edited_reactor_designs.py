"""An experiment design uses the settings its reactor has now (#2280).

A design keeps its compiled criterion for the next call with the same reactor, so
what is assigned to the reactor between two calls must reach the second one: it
gives the design of a new reactor built with those settings.

``optimize_experiment``, ``optimize_discrimination`` and ``rank_discrimination``
keep a program, all under one key. Most tests here use the last, whose program is
a plain solve of each model and compiles in under a second.
"""

import gc
from dataclasses import replace
from types import SimpleNamespace

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import _cache
from aquakin.integrate.trace_release import release_traces
from tests.helpers import FORWARD_MODE_MAX_STEPS

#: An explicit solver compiles in a quarter of the time of the default one.
SETTINGS = aquakin.SolverSettings(
    integrator=aquakin.IntegratorConfig(solver=diffrax.Tsit5(), max_steps=FORWARD_MODE_MAX_STEPS))
EXPERIMENT = aquakin.Experiment(C0=jnp.array([1.0, 0.1]), t_obs=jnp.array([1.0, 5.0]), sigma=0.01)


@pytest.fixture(scope="module")
def fits(temperature_decay_model):
    """Two fits of the decay rate, the second half as fast again: two rival models."""
    fit = aquakin.calibrate(
        _batch(temperature_decay_model), jnp.array([1.0, 0.0]), jnp.array([[0.9], [0.6]]), EXPERIMENT.t_obs, ["A_to_B.k"],
        observed_species=["A"], loss="nll", sigma=0.05, laplace=False)
    return fit, replace(fit, params=1.5 * fit.params)


def _uniform():
    return aquakin.SpatialConditions.uniform(T=293.15)


def _batch(model):
    return aquakin.BatchReactor(model, _uniform(), settings=SETTINGS)


def _tanks(model, residence_time=10.0, inlet=1.0):
    return aquakin.TanksInSeries(model, _uniform(), 3, residence_time, inlet={"A": inlet}, settings=SETTINGS)


def _dispersed(model):
    return aquakin.DispersedFlowReactor(
        model, _uniform(), aquakin.AxialGeometry(5.0, 10), 0.5, dispersion=0.2, inlet={"A": 1.0}, settings=SETTINGS)


def _film(model, **given):
    """A film slow enough to diffuse for an explicit solver, that every setting acts on."""
    return aquakin.BiofilmReactor(
        model, _uniform(), **{"n_layers": 2, "thickness": 1e-3, "area_per_volume": 100.0,
                              "diffusivity": 2e-6, "boundary_layer": 1e-4, "feed": jnp.array([1.0, 0.0]),
                              "dilution_rate": 0.1, "max_density": 5.0,
                              "fixed_mask": jnp.array([False, False]), **given}, settings=SETTINGS)


@pytest.fixture
def ranked(fits):
    """``ranked(reactor, experiment, sigma)``: how well the experiment tells the fits apart."""

    def score(reactor, experiment=EXPERIMENT, sigma=0.01):
        pair = [(reactor, fit) for fit in fits]
        [found] = aquakin.rank_discrimination(*pair, [experiment], criterion="hunter_reiner", sigma=sigma)
        return found.value

    return score


#: Every setting of its own that can be assigned to a reactor, with a value to assign.
EDITS = [
    (_tanks, "residence_time", 2.0), (_film, "area_per_volume", 5000.0), (_film, "dilution_rate", 20000.0),
    (_film, "packing_fraction", 0.1), (_film, "clamp_bulk", True), (_film, "fixed_mask", jnp.array([True, False]))]


def _assignable(reactor):
    """The public names that can be assigned to ``reactor``: its attributes, and the
    properties with a setter, less those fixed when it is built."""
    settable = {
        name for cls in type(reactor).__mro__ for name, held in vars(cls).items()
        if isinstance(held, property) and held.fset is not None}
    names = {name for name in vars(reactor) if not name.startswith("_")} | settable
    return names - set(getattr(reactor, "_fixed", ()))


@pytest.mark.parametrize("build", [_batch, _dispersed, _tanks, _film])
def test_every_assignable_setting_is_tested_here(temperature_decay_model, build):
    """What a batch reactor has too (its model, conditions and solver settings) is in the
    key by itself. A setting added to a reactor belongs in its
    ``_settings_read_at_solve`` and in ``EDITS``."""
    common = {"model", "conditions", "rtol", "atol", "atol_reference_scale", "adjoint", "diff", "dtmax",
              "max_steps", "order", "factormax", "solver"}
    own = _assignable(build(temperature_decay_model)) - common
    assert own == {name for made, name, _ in EDITS if made is build}


@pytest.mark.parametrize("build, name, value", EDITS)
def test_an_assigned_setting_reaches_the_next_design(temperature_decay_model, ranked, xla_compiles, build, name, value):
    """And the design at the settings used before is still there: nothing compiles for it."""
    reactor = build(temperature_decay_model)
    before, given = ranked(reactor), getattr(reactor, name)
    xla_compiles.clear()
    assert ranked(reactor) == before and xla_compiles == []
    setattr(reactor, name, value)
    after = ranked(reactor)
    assert after == ranked(build(temperature_decay_model, **{name: value}))
    assert after != pytest.approx(before, rel=1e-6)
    if name != "fixed_mask":  # a mask assigned again is a new one
        setattr(reactor, name, given)
        xla_compiles.clear()
        assert ranked(reactor) == before and xla_compiles == []


def test_an_assigned_residence_time_reaches_an_optimized_experiment(temperature_decay_model):
    """The value reported is the one its experiments have in a new reactor. Slow for
    this file: each of the two designs compiles a second derivative."""

    def design(reactor):
        return aquakin.optimize_experiment(
            reactor, EXPERIMENT, ["A_to_B.k"], optimize_times=False, initial_bounds={"A": (0.5, 2.0)})

    edited = _tanks(temperature_decay_model)
    before = design(edited)
    edited.residence_time = 2.0
    after = design(edited)
    new = aquakin.fisher_information(_tanks(temperature_decay_model, 2.0), after.experiments, ["A_to_B.k"])
    assert after.value == pytest.approx(aquakin.design_criterion(new, "D"), rel=1e-6)
    assert abs(after.value - before.value) > 0.1


def test_an_assigned_residence_time_reaches_an_optimized_discrimination(temperature_decay_model, fits):
    """Assigned on the reactor of the second model alone."""

    def design(*reactors):
        found = aquakin.optimize_discrimination(
            *zip(reactors, fits, strict=True), EXPERIMENT, criterion="hunter_reiner", sigma=0.01,
            design=aquakin.DesignConfig(time_bounds=(0.5, 20.0), max_iter=2))
        return np.array([found.value, *found.experiments[0].t_obs])

    first, second = _tanks(temperature_decay_model), _tanks(temperature_decay_model)
    before = design(first, second)
    second.residence_time = 2.0
    after = design(first, second)
    np.testing.assert_array_equal(after, design(first, _tanks(temperature_decay_model, 2.0)))
    assert abs(after[0] / before[0] - 1.0) > 0.01


def test_an_atol_assigned_at_its_default_reaches_the_next_design(temperature_decay_model, ranked):
    """A default ``atol`` is lowered for a start far below the model's reference
    concentrations, and one the caller gives is not, whatever its value."""
    small = replace(EXPERIMENT, C0=jnp.array([1e-6, 1e-7]))
    edited, new = _batch(temperature_decay_model), _batch(temperature_decay_model)
    before = ranked(edited, small, 1e-8)
    for reactor in (edited, new):
        reactor.atol = np.asarray(reactor.atol)
    after = ranked(edited, small, 1e-8)
    assert after == ranked(new, small, 1e-8) != before


def test_each_clock_of_an_inlet_has_its_own_design(temperature_decay_model, ranked):
    """An experiment's ``time_unit`` sets the unit of ``t`` in the inlet, which a
    reactor can already read in another: the sampling times are the same here."""

    def reactor():
        return _tanks(temperature_decay_model, inlet="exp(-t)").with_inlet_clock("h")

    seconds = replace(EXPERIMENT, time_unit="s")
    assert temperature_decay_model.time_unit == "s"
    kept = reactor()
    in_hours = ranked(kept)
    in_seconds = ranked(kept, seconds)
    assert in_seconds == ranked(reactor(), seconds)
    assert in_seconds != pytest.approx(in_hours, rel=1e-3)


def test_conditions_edited_in_place_do_not_reach_a_kept_design(temperature_decay_model, ranked):
    """JAX traces the kept design again once its caches are cleared, and it must read
    the conditions it was compiled for."""
    reactor = _tanks(temperature_decay_model)
    before = ranked(reactor)
    reactor.conditions.fields["T"] = jnp.array([400.0])
    assert ranked(reactor) != pytest.approx(before, rel=1e-3)
    reactor.conditions = _uniform()
    jax.clear_caches()
    assert ranked(reactor) == before


def test_a_condition_array_edited_in_place_does_not_reach_a_kept_design(temperature_decay_model, ranked):
    """As above, with a NumPy array written to and not replaced."""
    reactor, temperature = _tanks(temperature_decay_model), np.array([293.15])
    reactor.conditions.fields["T"] = temperature
    before = ranked(reactor)
    temperature[0] = 400.0
    reactor.conditions = _uniform()
    jax.clear_caches()
    assert ranked(reactor) == before


def test_a_loop_of_edits_keeps_a_bounded_number_of_reactors(temperature_decay_model, ranked, monkeypatch):
    """A kept design holds its own copies of the reactor, one for each model, and the
    shared cache drops the oldest design."""
    monkeypatch.setattr(_cache, "SOLVER_LIMIT", 2)
    reactor = _tanks(temperature_decay_model)

    def alive():
        release_traces()  # as aquakin does every so many programs
        gc.collect()
        return sum(type(o) is aquakin.TanksInSeries for o in gc.get_objects())

    counts = []
    for residence_time in (10.0, 8.0, 6.0, 4.0, 2.0):
        reactor.residence_time = residence_time
        ranked(reactor)
        counts.append(alive())
    assert max(counts) <= 1 + 2 * _cache.SOLVER_LIMIT
    assert len(_cache._SOLVER_CACHE) == _cache.SOLVER_LIMIT


class _ExactDecay:
    """A caller's own reactor, with no conditions and only the solver settings a design
    has always read: the decay in closed form."""

    adjoint, rtol, atol, dtmax, max_steps = None, 1e-6, 1e-9, None, 100

    def __init__(self, model):
        self.model = model

    def solve(self, C0, *, params, t_span, t_eval):
        left = C0[0] * jnp.exp(-params[0] * t_eval)
        return SimpleNamespace(C=jnp.stack([left, C0[0] + C0[1] - left], axis=1))


def test_a_reactor_without_conditions_has_a_fisher_information(temperature_decay_model):
    """``sum((t exp(-k t) / sigma)^2)`` for the rate constant and a measured A."""
    found = aquakin.fisher_information(
        _ExactDecay(temperature_decay_model), replace(EXPERIMENT, observed_species=["A"]), ["A_to_B.k"],
        transforms={"A_to_B.k": "none"})
    t, k = np.array([1.0, 5.0]), 0.1
    np.testing.assert_allclose(found.matrix, [[np.sum((t * np.exp(-k * t) / 0.01) ** 2)]], rtol=1e-10)


def test_a_reactor_without_an_atol_scale_can_be_designed_for(temperature_decay_model, fits, ranked):
    """``sum((A1 - A2)^2) / (2 sigma^2)`` for a measured A."""
    k, t = (float(fit.params[0]) for fit in fits), np.array([1.0, 5.0])
    left = [np.exp(-rate * t) for rate in k]
    value = ranked(_ExactDecay(temperature_decay_model))
    assert value == pytest.approx(np.sum((left[0] - left[1]) ** 2) / 0.01**2 / 2, rel=1e-10)
