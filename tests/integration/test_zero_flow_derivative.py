"""The derivative by an inflow that is exactly zero (#2175).

A tank's dilution is ``sum(Q_i (C_i - C)) / V``. Written with the mixed inlet
concentration ``sum(Q_i C_i) / sum(Q_i)``, which has to be 0 at no flow, its value is
the same and its derivative by a closed inflow loses what that inflow would bring.
"""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import OptimizerConfig
from aquakin.plant import (
    CSTRUnit,
    IFASUnit,
    Plant,
    PrimaryClarifier,
    RatioSplitter,
    SetpointSplitter,
    ThresholdSplitter,
)
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.headspace import HeadspaceDigesterUnit
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.storage import StorageTank
from aquakin.plant.streams import Stream

CORE = Path(__file__).parents[2] / "examples" / "plantwide" / "models" / "plantwide_core.yaml"
TWO = ["in", "side"]
T20, T35 = {"T": 293.15}, {"T": 308.15}

TANKS = {
    "cstr": lambda m: CSTRUnit("u", m["asm1"], 100.0, TWO, conditions=T20),
    "ifas": lambda m: IFASUnit("u", m["asm1"], 100.0, TWO, specific_surface_area=500.0,
                               fill_fraction=0.4, biofilm_thickness=2e-4, conditions=T20),
    "primary": lambda m: PrimaryClarifier("u", m["asm1"], 100.0, TWO),
    "digester": lambda m: ADM1DigesterUnit("u", m["adm1"], 100.0, TWO, conditions=T35),
    "headspace": lambda m: HeadspaceDigesterUnit(
        "u", m["core"], 100.0, input_port_names=TWO, conditions=T35 | {"pH": 7.1}),
    "mbr": lambda m: MBRUnit("u", m["asm1"], 100.0, waste_flow=0.0, conditions=T20),
    "storage": lambda m: StorageTank("u", m["asm1"], volume=100.0, output_flow=0.0),
}


@pytest.fixture(scope="module")
def models(asm1, adm1):
    return {"asm1": asm1, "adm1": adm1, "core": aquakin.load_model_from_file(CORE)}


@pytest.mark.parametrize("kind", TANKS)
def test_a_tanks_rate_by_a_closed_inflow_is_what_the_inflow_would_bring(kind, models):
    """At a flow of 0 as at one so small that it changes nothing else, for each inlet."""
    unit = TANKS[kind](models)
    model = unit.model
    y = jnp.asarray(unit.initial_state())
    ports = unit.input_ports
    feeds = [(1.5 + i) * model.default_concentrations() + 1.0 for i in range(len(ports))]
    params = jnp.concatenate([model.default_parameters(), jnp.asarray(
        getattr(unit, "flow_param_defaults", list)(), dtype=float)])

    def rate(flows):
        inputs = {p: Stream(Q=q, C=C, model=model) for p, q, C in zip(ports, flows, feeds, strict=True)}
        return unit.rhs(jnp.asarray(0.0), y, inputs, params)

    n = model.n_species
    closed = np.asarray(jax.jacfwd(rate)(jnp.zeros(len(ports))))[:n]
    barely = np.asarray(jax.jacfwd(rate)(jnp.full(len(ports), 1e-7)))[:n]
    assert np.abs(barely).max() > 0
    np.testing.assert_allclose(closed, barely, rtol=1e-5, atol=1e-9 * np.abs(barely).max())


def test_a_closed_feed_of_a_plant_has_the_derivative_of_one_barely_open(asm1):
    """A tank that starts empty of SI, fed 100 g/m3 of it for a day: 0.1 per m3/d."""
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions=T20))
    plant.add_influent("feed", asm1.influent({"SI": 100.0}, Q=1.0), to="tank.in")
    y0, i = jnp.zeros(plant.initial_state().shape), asm1.species_index["SI"]
    feed = plant.influents["feed"]

    def held(Q):
        plant.influents["feed"] = dataclasses.replace(feed, Q=jnp.ones_like(feed.Q) * Q)
        return plant.solve((0.0, 1.0), y0=y0).state[-1, i]

    for Q in (0.0, 1e-9):
        assert float(jax.grad(held)(Q)) == pytest.approx(0.1, rel=1e-6)


SPLITTERS = {
    "pump": lambda m: SetpointSplitter("u", m, {"a": 0.0}, "b"),
    "threshold": lambda m: ThresholdSplitter("u", m, 0.0, "a", "b"),
}


@pytest.mark.parametrize("kind", SPLITTERS)
def test_a_splitter_with_nothing_to_split_keeps_the_flow_derivative(kind, simple_model):
    """A closed feed is a tie of the flow and its bound: each outlet has the derivative
    it has at a feed barely open, not half of it, and the two rules agree."""
    unit = SPLITTERS[kind](simple_model)
    params = jnp.asarray(unit.flow_param_defaults(), dtype=float)
    C = simple_model.default_concentrations()

    def material(Q):
        feed = {"in": Stream(Q=Q, C=C, model=simple_model)}
        out = unit.compute_outputs(jnp.asarray(0.0), None, feed, params)
        return jnp.stack([out["a"].Q, out["b"].Q])

    def flows(Q):
        out = unit.flow_outputs({"in": Q}, params)
        return jnp.stack([out["a"], out["b"]])

    open_feed = np.asarray(jax.jacfwd(material)(1e-6))
    assert sorted(open_feed) == [0.0, 1.0]
    for rule in (material, flows):
        np.testing.assert_array_equal(jax.jacfwd(rule)(0.0), open_feed)
        np.testing.assert_array_equal(jax.jacrev(rule)(0.0), open_feed)


def test_a_fit_that_starts_at_a_flow_of_zero_leaves_it(simple_model):
    """One outlet of a split starts closed; the data were made with a tenth of the feed in it."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(RatioSplitter("split", simple_model, {"a": 0.3, "b": 0.0, "c": 0.7}))
    for port in "abc":
        plant.add_unit(CSTRUnit(f"tank_{port}", simple_model, 100.0, ["in"], conditions=T20))
        plant.connect(f"split.{port}", f"tank_{port}.in")
    plant.add_influent("feed", simple_model.influent({"A": 1.0}, Q=50.0), to="split.in")
    t, names = np.linspace(1.0, 10.0, 6), ["split.a", "split.b"]
    y0 = jnp.zeros(plant.initial_state().shape)
    truth = plant.parameter_values({"split.a": 0.4, "split.b": 0.1})
    sol = plant.solve((0.0, 10.0), t_eval=t, params=truth, y0=y0)
    data = np.stack([np.asarray(sol.C_named(u, "A")) for u in ("tank_a", "tank_b")], axis=1)
    fit = plant.calibrate(
        data, t, names, t_span=(0.0, 10.0), y0=y0,
        observables=[("tank_a.out", "A"), ("tank_b.out", "A")],
        optimizer=OptimizerConfig(bounds=dict.fromkeys(names, (0.0, 1.0))),
    )
    fitted = [float(fit.params[plant.parameter_index(n)]) for n in names]
    assert fitted == pytest.approx([0.4, 0.1], abs=1e-4)
