"""The warning for a mineral that had no solid to grow on.

A kinetic mineral precipitates in proportion to the solid already there, so a
state with none of it converges with the metal still dissolved. The solvers
warn when a trace of the solid would grow, and stay quiet when its absence is
right.
"""

import copy
import warnings
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import AbsentMineralWarning
from aquakin.core.absent_minerals import (
    MAX_STATES,
    SolidEntries,
    absent_minerals,
    contiguous,
    growth_probe,
    solid_entries,
)
from aquakin.core.mineral_seeds import precipitation_use
from aquakin.plant import CSTRUnit, DosingUnit, FerricDose, InfluentSeries, Plant, Reagent
from aquakin.plant.a2o import ferric_reagent

METAL = {"S_Fe3": 1.0, "S_PO4": 2.0}


@contextmanager
def quiet():
    """Raise the warning as an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", AbsentMineralWarning)
        yield


# --- The criterion, against closed forms --------------------------------------


def _two_places(a, b, c, d, supply=0.0):
    """A solid in two places with d[x1, x2]/dt = [[a, b], [c, d]] x + supply,
    beside the reactant it is made of (the last entry)."""
    G = jnp.array([[a, b], [c, d]])
    entries = [SolidEntries("X", 1e-6, "mol/m3", (0, 1), ("one", "two"), (((((2,), 1.0)),),))]

    def rhs(t, y, args):
        return jnp.append(G @ y[:2] + jnp.array([supply, 0.0]), 0.0)

    return entries, lambda: growth_probe(rhs, entries)


def _found(system, state=(0.0, 0.0, 1.0)):
    entries, probe = system
    return absent_minerals(entries, [3.0], np.array([state]), None, probe)


def test_a_trace_grows_at_the_leading_eigenvalue():
    """[[0, 4], [1, 0]] has the eigenvalues 2 and -2; the vector of 2 is (2, 1),
    so most of it is in the first place (the transpose's is in the second)."""
    (mineral,) = _found(_two_places(0.0, 4.0, 1.0, 0.0))
    assert mineral.rate == pytest.approx(2.0, rel=1e-9)
    assert (mineral.where, mineral.t) == ("one", 3.0)


def test_a_mineral_supersaturated_in_one_place_that_dissolves_overall_is_quiet():
    """It grows at 1 in the first place, but [[1 - 5, 5], [5, -5 - 9]], the
    same places exchanging at 5, has the eigenvalues -9 +- sqrt(50), below 0."""
    assert _found(_two_places(-4.0, 5.0, 5.0, -14.0)) == []
    assert _found(_two_places(1.0, 0.0, 0.0, -9.0)) != []


def test_a_solid_that_arrives_from_outside_is_quiet():
    assert _found(_two_places(1.0, 0.0, 0.0, 1.0, supply=1e-3)) == []


def test_a_solid_that_is_there_is_quiet():
    assert _found(_two_places(1.0, 0.0, 0.0, 1.0), state=(0.0, 1e-9, 1.0)) == []
    # Below a millionth of the 1e-6 seed it is round-off.
    assert _found(_two_places(1.0, 0.0, 0.0, 1.0), state=(0.0, 1e-13, 1.0)) != []


def test_too_little_reactant_to_matter_is_quiet():
    """Ten seeds' worth of reactant, 1e-5, is the line."""
    system = _two_places(1.0, 0.0, 0.0, 1.0)
    assert _found(system, state=(0.0, 0.0, 0.9e-5)) == []
    assert _found(system, state=(0.0, 0.0, 1.1e-5)) != []


def test_long_solves_are_sampled_with_both_ends():
    entries, probe = _two_places(1.0, 0.0, 0.0, 1.0)
    n = 10 * MAX_STATES
    states = np.tile([1.0, 1.0, 1.0], (n, 1))
    states[-1] = (0.0, 0.0, 1.0)
    (mineral,) = absent_minerals(entries, np.arange(n), states, None, probe)
    assert mineral.t == n - 1


def test_the_metal_in_the_other_mineral_counts(asm2d_chemp):
    """Iron held as FePO4 can turn into Fe(OH)3, so it is in the pool Fe(OH)3
    is made from; phosphate is not."""
    assert precipitation_use(asm2d_chemp, "X_FePO4") == {
        "S_Fe3": 1.0,
        "SPO4": pytest.approx(31.0),
        "SALK": pytest.approx(1.5e-3),
    }
    hydroxide = solid_entries(asm2d_chemp, contiguous(asm2d_chemp, ["tank"]))[1]
    assert hydroxide.solid == "X_FeOH3"
    index = asm2d_chemp.species_index
    sources = {pos[0]: per for pool in hydroxide.pools for pos, per in pool}
    assert sources[index["S_Fe3"]] == sources[index["X_FePO4"]] == 1.0
    assert index["SPO4"] not in sources
    with pytest.raises(ValueError, match="'XH' does not precipitate onto itself"):
        precipitation_use(asm2d_chemp, "XH")


# --- The reactors ---------------------------------------------------------------


def test_a_state_that_does_not_hold_the_solid_has_nothing_to_check(bounded_model):
    assert solid_entries(bounded_model, lambda species: []) == []


def test_batch_warns_and_its_advice_works(bounded_model):
    reactor = aquakin.BatchReactor(bounded_model, bounded_model.default_conditions())
    bare = bounded_model.concentrations(METAL, base="zero")
    with pytest.warns(AbsentMineralWarning, match="X_FePO4 is absent.*grow at 200 per d") as record:
        sol = reactor.solve(bare, (0.0, 1.0))
    assert [w.filename for w in record] == [__file__]
    assert float(sol.C_named("S_Fe3")[-1]) == 1.0
    # The advice: start with the traces the message lists.
    assert "X_FePO4 0.0001 mol/m³" in str(record[0].message)
    seeded = bounded_model.concentrations(
        {**METAL, "X_FePO4": 1e-4, "X_FeOH3": 1e-4}, base="zero"
    )
    with quiet():
        sol = reactor.solve(seeded, (0.0, 1.0))
    assert float(sol.C_named("X_FePO4")[-1]) == pytest.approx(1.0, rel=1e-3)


def test_batch_is_quiet_without_metal(bounded_model):
    reactor = aquakin.BatchReactor(bounded_model, bounded_model.default_conditions())
    with quiet():
        reactor.solve(bounded_model.concentrations({"S_PO4": 2.0}, base="zero"), (0.0, 1.0))


def test_batch_with_a_late_dose_event_warns_in_the_unit_of_the_model(bounded_model):
    """The iron arrives by an event, after the traces are gone; the time is
    stated in the model's days though the solve is in hours."""
    reactor = aquakin.BatchReactor(bounded_model, bounded_model.default_conditions())
    iron = bounded_model.species_index["S_Fe3"]
    dose = aquakin.Event(at_times=[12.0], apply=lambda t, y, args: y.at[iron].add(1.0))
    with pytest.warns(AbsentMineralWarning, match=r"X_FePO4 is absent at t = 1,"):
        reactor.solve(
            bounded_model.concentrations({"S_PO4": 2.0}, base="zero"),
            (0.0, 24.0),
            events=[dose],
            time_unit="h",
        )


def test_no_warning_where_the_state_has_no_value(bounded_model):
    """Inside ``jit`` the states are traced, so there is nothing to read."""
    reactor = aquakin.BatchReactor(bounded_model, bounded_model.default_conditions())
    bare = bounded_model.concentrations(METAL, base="zero")
    with quiet():
        end = jax.jit(lambda C0: reactor.solve(C0, (0.0, 0.1)).C[-1])(bare)
    np.testing.assert_array_equal(end, bare)


def _track(model, n=5):
    fields = {k: jnp.full(n, float(v[0])) for k, v in model.default_conditions().fields.items()}
    return aquakin.Track(t=jnp.linspace(0.0, 1.0, n), fields=fields)


def test_plug_flow_and_particle_track_warn(bounded_model):
    bare = bounded_model.concentrations(METAL, base="zero")
    seeded = bounded_model.concentrations(METAL)
    pfr = aquakin.PlugFlowReactor(bounded_model, bounded_model.default_conditions(), velocity=10.0, length=5.0,
                                  n_points=6)
    with pytest.warns(AbsentMineralWarning, match=r"plug-flow reactor solve.* at x = "):
        pfr.solve(bare)
    track = aquakin.ParticleTrackReactor(bounded_model, _track(bounded_model))
    with pytest.warns(AbsentMineralWarning, match=r"particle-track solve.* at t = "):
        track.solve(bare)
    with quiet():
        pfr.solve(seeded)
        track.solve(seeded)


def test_a_train_of_tanks_warns_unless_the_inlet_carries_the_solid(bounded_model):
    bare = bounded_model.concentrations(METAL, base="zero")
    seeded = bounded_model.concentrations(METAL)
    tanks = aquakin.TanksInSeries(bounded_model, bounded_model.default_conditions(), n_tanks=3, residence_time=0.5)
    with pytest.warns(AbsentMineralWarning, match="TanksInSeries solve.*cell"):
        tanks.solve(bare, (0.0, 1.0), inlet=bare)
    with pytest.warns(AbsentMineralWarning, match="TanksInSeries steady state"):
        tanks.steady_state(inlet=bare)
    with quiet():
        tanks.solve(seeded, (0.0, 1.0), inlet=seeded)
        tanks.steady_state(inlet=seeded)


def test_a_biofilm_warns_and_names_its_compartments(bounded_model):
    """Its places are the bulk and the layers, with the solids free to change
    (by default a biofilm holds its particulates fixed)."""
    film = aquakin.BiofilmReactor(
        bounded_model, bounded_model.default_conditions(), n_layers=2, thickness=8e-4,
        area_per_volume=50.0, diffusivity=1e-4, boundary_layer=1e-4,
        fixed_mask=jnp.zeros(bounded_model.n_species, bool),
    )
    bare = bounded_model.concentrations(METAL, base="zero")
    with pytest.warns(AbsentMineralWarning, match="biofilm reactor solve.*(bulk liquid|layer)"):
        film.solve(bare, (0.0, 1.0))
    with pytest.warns(AbsentMineralWarning, match="biofilm steady state"):
        film.steady_state(bare, bounded_model.default_parameters(), warmup=0.0)
    with quiet():
        film.solve(bounded_model.concentrations(METAL), (0.0, 1.0))


def _film(model):
    return aquakin.BiofilmReactor(
        model, model.default_conditions(), n_layers=2, thickness=8e-4, area_per_volume=50.0,
        diffusivity=1e-4, boundary_layer=1e-4, fixed_mask=jnp.zeros(model.n_species, bool))


def _train(model):
    return aquakin.TanksInSeries(
        model, model.default_conditions(), n_tanks=3, residence_time=0.5, inlet=model.concentrations(METAL, base="zero"))


@pytest.mark.parametrize(
    "build, name, value", [(_film, "fixed_mask", True), (_train, "residence_time", 1e-6)])
def test_the_check_of_a_copied_reactor_keeps_its_settings(bounded_model, build, name, value):
    """Its kept program is traced again after the caches are cleared, and the setting
    assigned on the original stops the solid growing there: held fixed, or washed out."""
    original = build(bounded_model)
    bare = jnp.broadcast_to(bounded_model.concentrations(METAL, base="zero"), (1, 3, bounded_model.n_species))

    def check(reactor):
        """What ``reactor``'s own check says of a profile with no solid."""
        params = bounded_model.default_parameters()
        fields = reactor.conditions.fields
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("ignore")
            warnings.simplefilter("always", AbsentMineralWarning)
            if build is _film:
                reactor._check_minerals("check", [1.0], bare, params, fields)
            else:
                constants = bounded_model.concentrations(METAL, base="zero")
                reactor._check_minerals(
                    "check", [1.0], bare, (params, 0.0, constants), fields, lambda t, c: c, "constant")
        return [str(w.message) for w in told]

    said = check(original)
    copied = copy.copy(original)
    setattr(original, name, jnp.full(bounded_model.n_species, value) if name == "fixed_mask" else value)
    jax.clear_caches()
    assert check(copied) == said != []
    assert check(original) == []


# --- The plant --------------------------------------------------------------------

BARE = {"X_FePO4": 0.0, "X_FeOH3": 0.0}
FLOW = 2000.0  # through 1000 m3, so what the tank starts with halves every 0.35 d


def _tank(model, feed, dose=None):
    plant = Plant("one", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=1000.0, input_port_names=["inlet"],
                            conditions={"T": 293.15, "pH": 7.0}))
    if dose is not None:
        plant.add_unit(DosingUnit("dose", dose, flow=1.0))
        plant.connect("dose.out", "tank.inlet")
    plant.add_influent("feed", feed, to="tank.inlet" if dose is None else "dose.in")
    return plant


@pytest.fixture(scope="module")
def dosed_from(bounded_model):
    """``run(day)``: a plant whose feed holds 0.2 mol/m3 of iron from that day,
    solved to day 30 from its default start, which holds a trace of each solid."""
    model = bounded_model
    clean = model.concentrations({"S_PO4": 2.0}, base="zero")
    iron = model.concentrations({"S_PO4": 2.0, "S_Fe3": 0.2}, base="zero")

    def run(day):
        feed = InfluentSeries(
            t=jnp.array([0.0, day, day + 0.01, 1e4]), Q=jnp.full(4, FLOW),
            C=jnp.stack([clean, clean, iron, iron]), model=model,
        )
        plant = _tank(model, feed)
        y0 = plant.state_from_named({"tank": {"S_Fe3": 0.0}}, base=plant.initial_state())
        sol = plant.solve(t_span=(0.0, 30.0), t_eval=jnp.linspace(0.0, 30.0, 31), y0=y0)
        return plant.named_state(sol.final_state)["tank"]

    return run


def test_plant_warns_of_a_dose_after_its_seed_washed_out(dosed_from):
    with pytest.warns(AbsentMineralWarning, match="plant solve.*X_FePO4.*in unit 'tank'") as record:
        tank = dosed_from(20.0)
    assert [w.filename for w in record] == [__file__]
    assert tank["S_Fe3"] == pytest.approx(0.2, rel=1e-3)


def test_plant_is_quiet_with_a_dose_in_time_and_without_iron(dosed_from):
    """Without iron the seeds go too, and leave a trace of supersaturated iron
    too small to form anything."""
    with quiet():
        assert dosed_from(0.1)["X_FePO4"] == pytest.approx(0.2, rel=1e-3)
        dosed_from(1e3)


def test_plant_steady_state_warns_and_a_dose_with_its_trace_is_quiet(bounded_model):
    """0.2 mol/m3 of iron from a :class:`FerricDose`'s reagent and from the
    metal alone, into a tank with no solid."""
    feed = bounded_model.influent({"S_PO4": 2.0}, Q=FLOW)
    iron = 0.2 * FLOW
    bare = _tank(bounded_model, feed, Reagent.from_species(bounded_model, S_Fe3=iron))
    y0 = bare.state_from_named({"tank": BARE}, base=bare.initial_state())
    with pytest.warns(AbsentMineralWarning, match="plant steady state") as record:
        assert bare.steady_state(y0=y0).converged
    assert [w.filename for w in record] == [__file__]

    ferric = ferric_reagent(bounded_model, FerricDose(flow=1.0, xmeoh_conc=iron * 106.87))
    traced = _tank(bounded_model, feed, ferric)
    with quiet():
        root = traced.steady_state(y0=y0)
    # The dose adds 1 m3/d to the 2000, which dilutes it by as much.
    assert traced.named_state(root.state)["tank"]["X_FePO4"] == pytest.approx(0.2, rel=1e-3)


def test_a_forward_run_to_steady_state_warns_once(bounded_model):
    """The forward solve inside it has checked the state it ends on."""
    plant = _tank(bounded_model, bounded_model.influent({"S_PO4": 2.0, "S_Fe3": 0.2}, Q=FLOW))
    y0 = plant.state_from_named({"tank": BARE}, base=plant.initial_state())
    with pytest.warns(AbsentMineralWarning, match="plant solve.*X_FePO4 is absent") as record:
        assert plant.run_to_steady_state(y0=y0).converged
    assert [w.filename for w in record] == [__file__]


def test_a_plant_compiles_its_check_once(bounded_model, monkeypatch):
    """A second solve of a plant warns again, from the check it compiled first."""
    built = []

    def counted(*args):
        built.append(args)
        return growth_probe(*args)

    monkeypatch.setattr("aquakin.plant.mineral_check.growth_probe", counted)
    plant = _tank(bounded_model, bounded_model.influent({"S_PO4": 2.0, "S_Fe3": 0.2}, Q=FLOW))
    y0 = plant.state_from_named({"tank": BARE}, base=plant.initial_state())
    for _ in range(2):
        with pytest.warns(AbsentMineralWarning, match="X_FePO4 is absent"):
            plant.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]), y0=y0)
    assert len(built) == 1


def test_a_plant_edited_after_a_solve_is_checked_as_edited(bounded_model):
    """The compiled check goes with the plant's settings: in 5 m3 the feed's
    2000 m3/d washes a trace out at 400 per day, twice as fast as it grows."""
    plant = _tank(bounded_model, bounded_model.influent({"S_PO4": 2.0, "S_Fe3": 0.2}, Q=FLOW))
    y0 = plant.state_from_named({"tank": BARE}, base=plant.initial_state())
    span = dict(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]), y0=y0)
    with pytest.warns(AbsentMineralWarning, match="X_FePO4 is absent"):
        plant.solve(**span)
    plant.units["tank"].volume = 5.0
    with quiet():
        plant.solve(**span)


def test_steady_state_design_overrides_reach_the_check(bounded_model):
    """The iron comes only with the ``design`` influent."""
    plant = _tank(bounded_model, bounded_model.influent({"S_PO4": 2.0}, Q=FLOW))
    y0 = plant.state_from_named({"tank": {**BARE, "S_Fe3": 0.0}}, base=plant.initial_state())
    iron = bounded_model.concentrations({"S_PO4": 2.0, "S_Fe3": 0.2}, base="zero")
    with quiet():
        plant.steady_state(y0=y0)
    with pytest.warns(AbsentMineralWarning, match="X_FePO4 is absent"):
        plant.steady_state(y0=y0, design={"influent": {"feed": {"Q": FLOW, "C": iron}}})
