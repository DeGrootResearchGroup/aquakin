"""Sludge production counts the solids a plant stores, not only those it wastes.

The right answers are conservation: an inert solid (ASM1's ``XI``, which no
reaction makes or removes) that is fed either leaves in the effluent or counts
as sludge production, whatever the units held at the start.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    CostFactors,
    CSTRUnit,
    EvaluationSettings,
    IdealClarifier,
    InfluentSeries,
    Plant,
    StorageTank,
    TakacsClarifier,
)
from aquakin.plant.results import PlantSolution
from aquakin.plant.solids_held import solids_held, solids_storage_change

#: The feed: its inert solids double half-way through the day.
Q, XI = 1000.0, (100.0, 200.0)
TSS_PER_COD = 0.75


def _feed(asm1):
    """On the model's clock, days, whatever the plant's."""
    t = jnp.array([0.0, 0.5, 0.5, 1.0])
    C = np.zeros((4, len(asm1.species)))
    C[:, asm1.species_index["XI"]] = [XI[0], XI[0], XI[1], XI[1]]
    C[:, asm1.species_index["SALK"]] = 7.0
    return InfluentSeries(t=t, Q=jnp.full(4, Q), C=jnp.asarray(C), model=asm1)


def _line(asm1, middle=None, clock="d", per_day=1.0):
    """A tank, optionally ``middle``, then a clarifier that wastes 20 m³/d."""
    plant = Plant("line", time_unit=clock)
    plant.add_unit(CSTRUnit("tank", asm1, 500.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=20.0 / per_day))
    plant.add_influent("feed", _feed(asm1), to="tank.in")
    if middle is None:
        plant.connect("tank.out", "clarifier.inlet")
    else:
        plant.add_unit(middle)
        plant.connect("tank.out", f"{middle.name}.{middle.input_ports[0]}")
        plant.connect(f"{middle.name}.{middle.output_ports[0]}", "clarifier.inlet")
    plant.register_stream("effluent", "clarifier.overflow")
    plant.register_stream("wastage", "clarifier.underflow")
    return plant


def _production_and_balance(plant, per_day=1.0):
    """The sludge figures of a day that starts with 1000 g/m³ of inert solids in
    each tank, and the solids fed less those in the effluent, in kg TSS/d."""
    times = np.unique(np.concatenate([np.linspace(0.0, 1.0, 2001), [0.5]])) * per_day
    model = plant.units["tank"].model
    x = model.species_index["XI"]
    held = model.concentrations({"XI": 1000.0, "SALK": 7.0}, base="zero")
    tanks = {n: u.initial_state() for n, u in plant.units.items() if u.state_size}
    start = plant.initial_state({n: y.at[: held.size].set(held) for n, y in tanks.items()})
    sol = plant.solve((0.0, per_day), jnp.asarray(times), y0=start, rtol=1e-8)
    ev = plant.evaluate(sol)
    out = sol.stream("effluent")
    left = np.trapezoid(np.asarray(out.Q) * np.asarray(out.C)[:, x], times)
    fed = Q * (XI[0] + XI[1]) / 2.0
    return ev.sludge, TSS_PER_COD * (fed - left) * 1e-3


@pytest.mark.parametrize(("clock", "per_day"), [("d", 1.0), ("h", 24.0)])
def test_solids_fed_are_wasted_stored_or_in_the_effluent(asm1, clock, per_day):
    sludge, by_balance = _production_and_balance(_line(asm1, clock=clock, per_day=per_day), per_day)
    assert sludge["production"] == pytest.approx(by_balance, rel=1e-5)
    assert sludge["production"] == sludge["wasted"] + sludge["storage_change"]
    assert abs(sludge["storage_change"]) > 0.05 * sludge["production"]


def test_the_bill_is_for_the_sludge_hauled_away_and_the_oci_for_the_production(asm1):
    """A tank that starts far above its feed loses solids to the effluent all day: the
    production is below zero, and a hauler still charges for the sludge wasted."""
    plant = Plant("washout", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 500.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=20.0, capture_efficiency=0.3))
    plant.add_influent("feed", _feed(asm1), to="tank.in")
    plant.connect("tank.out", "clarifier.inlet")
    plant.register_stream("effluent", "clarifier.overflow")
    plant.register_stream("wastage", "clarifier.underflow")
    start = plant.initial_state({"tank": asm1.concentrations({"XI": 4000.0, "SALK": 7.0}, base="zero")})
    sol = plant.solve((0.0, 1.0), jnp.linspace(0.0, 1.0, 101), y0=start)
    factors = CostFactors(sludge_disposal_price=0.5)
    ev = plant.evaluate(sol, settings=EvaluationSettings(indices=True, cost_factors=factors))
    out = sol.stream("wastage")
    solids = TSS_PER_COD * np.asarray(out.Q) * np.asarray(out.C)[:, asm1.species_index["XI"]]
    hauled = np.trapezoid(solids, np.asarray(sol.t)) * 1e-3
    assert ev.sludge["production"] < 0.0 < hauled
    assert ev.cost.sludge_cost == pytest.approx(0.5 * hauled, rel=1e-6)
    electricity = ev.energy["aeration"] + ev.energy["pumping"] + ev.energy["mixing"]
    assert ev.indices["OCI"] == pytest.approx(electricity + 5.0 * ev.sludge["production"], rel=1e-9)


def test_solids_in_a_tank_whose_volume_changes_are_counted_at_its_volume(asm1):
    """A half-full tank that takes 1000 m³/d and releases 800 fills by 200 m³."""
    middle = StorageTank("buffer", asm1, volume=1000.0, output_flow=800.0, initial_fraction=0.5)
    sludge, by_balance = _production_and_balance(_line(asm1, middle))
    assert sludge["production"] == pytest.approx(by_balance, rel=1e-5)


@pytest.mark.parametrize("mode", ["lumped_tss", "per_species"])
def test_the_blanket_of_a_layered_settler_is_counted(asm1, mode):
    """Against the settler's own solids mass, and the tank's by hand."""
    plant = Plant("settling", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 500.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(
        TakacsClarifier("clarifier", asm1, 1500.0, 4.0, underflow_Q=500.0, composition_mode=mode)
    )
    plant.add_influent("feed", _feed(asm1), to="tank.in")
    plant.connect("tank.out", "clarifier.inlet")
    start = plant.initial_state()
    state = jnp.stack([start, start * jnp.linspace(0.5, 1.5, start.size)])
    sol = PlantSolution(t=jnp.array([0.0, 2.0]), state=state, plant=plant)
    params = plant.default_parameters()
    solids = [asm1.species_index[s] for s in ("XS", "XI", "XB_H", "XB_A", "XP")]
    tank = TSS_PER_COD * 500.0 * np.asarray(sol.unit_state("tank"))[:, solids].sum(axis=1)
    settler = plant.units["clarifier"]
    blanket = [float(settler.solids_mass(s)) for s in sol.unit_state("clarifier")]
    held = tank + np.array(blanket)
    np.testing.assert_allclose(solids_held(plant, sol, params), held, rtol=1e-12)
    change = solids_storage_change(plant, sol, params)
    assert change == pytest.approx((held[1] - held[0]) / 2.0 * 1e-3, rel=1e-12)


def test_a_solution_of_one_time_stores_nothing(asm1):
    plant = _line(asm1)
    sol = PlantSolution(
        t=jnp.zeros(1), state=plant.initial_state()[None, :], plant=plant,
        params=plant.default_parameters(),
    )
    sludge = plant.evaluate(sol).sludge
    assert sludge["storage_change"] == 0.0
    assert sludge["production"] == sludge["wasted"]


def test_a_model_without_suspended_solids_holds_none(simple_model):
    plant = Plant("plain", time_unit="s")
    plant.add_unit(CSTRUnit("tank", simple_model, 10.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, Q=1.0, A=1.0), to="tank.in")
    sol = PlantSolution(t=jnp.array([0.0, 1.0]), state=jnp.ones((2, 2)), plant=plant)
    np.testing.assert_array_equal(solids_held(plant, sol, plant.default_parameters()), [0.0, 0.0])
