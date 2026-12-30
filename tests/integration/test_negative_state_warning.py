"""Every route that returns states warns when one ends far below zero, and no shipped model
or benchmark plant is warned of (#2265)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import (
    AxialGeometry,
    BatchReactor,
    BiofilmReactor,
    CFDReactor,
    DispersedFlowReactor,
    Event,
    IntegratorConfig,
    NegativeStateWarning,
    ParticleTrackReactor,
    PlugFlowReactor,
    SolverSettings,
    SpatialConditions,
    Track,
)
from aquakin.plant import CSTRUnit, HydraulicDelayUnit, InfluentSeries, Plant
from aquakin.plant.mixer import SetpointSplitter
from tests import golden_numbers
from tests.helpers import constant_feed

_ROBERTSON = """
model: {name: robertson, version: "1.0", description: "Robertson's problem."}
CLIP
species:
  - {name: A, description: a, units: "-", default_concentration: 1.0}
  - {name: B, description: b, units: "-", default_concentration: 0.0}
  - {name: C, description: c, units: "-", default_concentration: 0.0}
conditions:
  - {name: T, description: unused, units: K, default: 293.15}
reactions:
  - {name: r1, description: a, rate: "k1*[A]", parameters: {k1: {value: 0.04, units: "1/s"}}, stoichiometry: {A: -1, B: 1}}
  - {name: r2, description: b, rate: "k2*[B]*[C]", parameters: {k2: {value: 1.0e4, units: "1/s"}}, stoichiometry: {B: -1, A: 1}}
  - {name: r3, description: c, rate: "k3*[B]*[B]", parameters: {k3: {value: 3.0e7, units: "1/s"}}, stoichiometry: {B: -1, C: 1}}
"""

# A process that uses A at one rate however little is left.
_GREEDY = """
model: {name: greedy, version: "1.0", description: "A is used at a constant rate."}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 1.0}
  - {name: B, description: b, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: unused, units: K, default: 293.15}
reactions:
  - {name: use, description: use, rate: "k", parameters: {k: {value: 1.0, units: g/m3/s}}, stoichiometry: {A: -1, B: 1}}
"""


def _load(folder, text):
    path = folder / "model.yaml"
    path.write_text(text)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def greedy(tmp_path_factory):
    return _load(tmp_path_factory.mktemp("greedy"), _GREEDY)


@pytest.mark.parametrize("clip, atol, right", [("", 3e-3, False), ("", 1e-6, True),
                                               ("clip_negative_states: true", 3e-3, True)],
                         ids=["runs away", "tighter atol", "clipped"])
def test_a_runaway_from_a_slightly_negative_state_is_reported(tmp_path, clip, atol, right):
    """``A`` lies between 0 and 1. It came back as -58,000, reported as a success."""
    model = _load(tmp_path, _ROBERTSON.replace("CLIP", clip))
    reactor = BatchReactor(model, model.default_conditions(), settings=SolverSettings(rtol=1e-6, atol=atol))
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always", NegativeStateWarning)
        end = reactor.solve(model.default_concentrations(), (0.0, 1e9), jnp.geomspace(1e-3, 1e9, 40)).C[-1]
    told = [w for w in told if w.category is NegativeStateWarning]
    if right:
        assert not told
        assert end[0] == pytest.approx(2e-6, abs=1e-6)
    else:
        assert end[0] < -1e3
        assert len(told) == 1 and ": A of model 'robertson'" in str(told[0].message)
        assert told[0].filename == __file__


_HERE = SpatialConditions.uniform(1, T=293.15)
_C0, _SPAN = jnp.array([1.0, 0.0]), (0.0, 3.0)


def _film(m):
    return BiofilmReactor(m, _HERE, n_layers=2, thickness=1e-3, area_per_volume=100.0, diffusivity=1e-4,
                          boundary_layer=1e-4)


def _axial(m):
    return DispersedFlowReactor(m, _HERE, AxialGeometry(3.0, 6), 1.0, dispersion=0.1, inlet={"A": 1.0})


def _sensitivity(reactor, m, *where):
    return reactor.solve_sensitivity(*where, params=m.default_parameters(), sens_params=["use.k"])


ROUTES = {
    "batch": lambda m: BatchReactor(m, _HERE).solve(_C0, _SPAN),
    "batch, events": lambda m: BatchReactor(m, _HERE).solve(
        _C0, _SPAN, events=[Event(at_times=[1.0], apply=lambda t, y, p: y)]),
    "batch, sensitivity": lambda m: _sensitivity(BatchReactor(m, _HERE), m, _C0, _SPAN),
    "plug flow": lambda m: PlugFlowReactor(m, _HERE, n_points=4, length=3.0, velocity=1.0).solve(_C0),
    "particle track": lambda m: ParticleTrackReactor(
        m, Track(t=jnp.linspace(0.0, 3.0, 4), fields={"T": jnp.full(4, 293.15)})).solve(_C0),
    "dispersed flow": lambda m: _axial(m).solve(_C0, _SPAN),
    "dispersed flow, sensitivity": lambda m: _sensitivity(_axial(m), m, _C0, _SPAN),
    "biofilm": lambda m: _film(m).solve(jnp.broadcast_to(_C0, (3, 2)), _SPAN),
    "CFD": lambda m: CFDReactor(m).step(np.array([[1.0, 0.0], [9.0, 0.0]]), {"T": np.full(2, 293.15)}, 3.0),
}


@pytest.mark.parametrize("route", ROUTES.values(), ids=ROUTES)
def test_every_reactor_route_warns(greedy, route):
    with pytest.warns(NegativeStateWarning, match="ends far below zero.*: A of model 'greedy'"):
        route(greedy)


@pytest.fixture(scope="module")
def tank(greedy):
    plant = Plant("p", time_unit="s")
    plant.add_unit(CSTRUnit("tank", greedy, volume=100.0, input_port_names=["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(greedy, {"A": 1.0}, Q=10.0), to="tank.in")
    return plant


PLANT_ROUTES = {
    "default": lambda p, y0: p.solve(_SPAN, y0=y0),
    "order 5": lambda p, y0: p.solve(_SPAN, y0=y0, integrator=IntegratorConfig(order=5)),
    "forward_fast": lambda p, y0: p.solve(_SPAN, y0=y0, forward_fast=True),
    "events": lambda p, y0: p.solve(_SPAN, y0=y0, events=[Event(at_times=[1.0], apply=lambda t, y, q: y)]),
    "adjoint trajectory": lambda p, y0: p.adjoint_trajectory(("tank", "B"), _SPAN, [1.0, 3.0], y0=y0),
    "sensitivity": lambda p, y0: p.solve_sensitivity(
        p.default_parameters(), ["greedy.use.k"], t_span=_SPAN, y0=y0),
}


@pytest.mark.parametrize("route", PLANT_ROUTES.values(), ids=PLANT_ROUTES)
def test_every_plant_route_warns(tank, route):
    with pytest.warns(NegativeStateWarning, match="ends far below zero.*: A of model 'greedy' in unit 'tank'"):
        route(tank, _C0)


def test_a_fit_and_a_sweep_do_not_repeat_it(greedy):
    """A fit solves inside a trace, unchecked but for its own solves outside it; a sweep
    in user code is told once for its line."""
    reactor = BatchReactor(greedy, _HERE)
    t = np.array([1.0, 2.0, 3.0])
    observed = np.asarray(reactor.solve(_C0, _SPAN, jnp.asarray(t)).C)[:, :1]
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("default")
        aquakin.calibrate(reactor, _C0, 0.8 * observed, t, ["use.k"], observed_species=["A"])
        for k in (1.0, 1.1, 1.2, 1.3):
            reactor.solve(_C0, _SPAN, params=jnp.array([k]))
    assert sum(w.category is NegativeStateWarning for w in told) <= 2


def test_a_cfd_loop_is_told_once(greedy):
    """Each step has its deepest cell elsewhere, so the text does not name it."""
    reactor, rng = CFDReactor(greedy), np.random.default_rng(0)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("default")
        for _ in range(5):
            C = np.stack([rng.uniform(0.0, 1.0, 20), np.zeros(20)], axis=1)
            reactor.step(C, {"T": np.full(20, 293.15)}, 3.0)
    assert sum(w.category is NegativeStateWarning for w in told) == 1


def test_a_delays_loads_are_not_judged(simple_model):
    """Its states are loads. One that ends as its first water arrives holds -8e-10 of
    them, 750 of its tolerances."""
    plant = Plant("p", time_unit="d")
    plant.add_unit(SetpointSplitter("pump", simple_model, {"on": "100*step(t-5)"}, remainder_port="rest"))
    plant.add_unit(HydraulicDelayUnit("delay", simple_model, tau=0.5))
    plant.add_influent("feed", constant_feed(simple_model, Q=1000.0, C=(100.0, 2.0)), to="pump")
    plant.connect("pump.on", "delay")
    with warnings.catch_warnings():
        warnings.simplefilter("error", NegativeStateWarning)
        end = plant.solve((0.0, 5.0), jnp.array([0.0, 5.0])).state[-1]
    assert float(end.min()) < 0.0


def test_a_gradient_is_taken_without_the_check(greedy):
    """Its states are traced. The value's own solve, outside, is checked."""
    reactor = BatchReactor(greedy, _HERE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NegativeStateWarning)
        slope = jax.grad(lambda k: reactor.solve(_C0, _SPAN, params=k).C[-1, 0])(greedy.default_parameters())
    np.testing.assert_allclose(slope, [-3.0], rtol=1e-5)


@pytest.mark.parametrize("name", golden_numbers.shipped_model_names())
def test_no_shipped_model_is_warned_of(name):
    model = aquakin.load_model(name)
    span = (0.0, 600.0 if model.time_unit == "s" else 5.0)
    reactor = BatchReactor(model, model.default_conditions(), settings=SolverSettings(rtol=1e-6))
    with warnings.catch_warnings():
        warnings.simplefilter("error", NegativeStateWarning)
        reactor.solve(model.default_concentrations(), span, jnp.linspace(*span, 6))


@pytest.mark.parametrize("name", ["bsm1", "a2o", pytest.param("bsm2", marks=pytest.mark.slow)])
def test_no_benchmark_plant_is_warned_of(name):
    """From its initial state, far from where it settles. BSM2's ammonia dips to
    -0.3 g/m3 in the first hours on the way, whatever the solver."""
    plant, _, params = golden_numbers._BUILDERS[name]()
    with warnings.catch_warnings():
        warnings.simplefilter("error", NegativeStateWarning)
        plant.solve((0.0, 2.0), jnp.linspace(0.0, 2.0, 9), params=params, y0=plant.initial_state(), rtol=1e-4)
