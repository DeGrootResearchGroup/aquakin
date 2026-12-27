"""``evaluate``'s oxygen transferred, against kLa·(saturation − oxygen)·volume by hand."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    Aeration,
    CSTRUnit,
    InfluentExpression,
    InterfaceSettling,
    Plant,
    SBRPhase,
    SBRUnit,
)
from aquakin.plant.cstr import oxygen_saturation
from aquakin.plant.oxygen_transferred import oxygen_transferred
from aquakin.study.evaluation import evaluation_figures
from tests.helpers import write_yaml

SAT = 8.0


def tanks(model, aerations, *, time_unit="d", T=293.15, volume=500.0, Q=1000.0, feed=None):
    """Tanks ``t0``, ``t1``, ... in series, fed a constant wastewater."""
    plant = Plant("line", time_unit=time_unit)
    for i, aeration in enumerate(aerations):
        plant.add_unit(CSTRUnit(f"t{i}", model, volume=volume, input_port_names=["in"],
                                conditions={"T": T}, aeration=aeration))
        if i:
            plant.connect(f"t{i - 1}", f"t{i}")
    feed = feed or {"SS": 100.0, "SNH": 30.0, "XB_H": 400.0, "XB_A": 60.0, "SALK": 7.0}
    plant.add_influent("feed", model.influent(feed, Q=Q, T=T), to="t0.in")
    return plant


def mean(values, t):
    return np.trapezoid(np.asarray(values), np.asarray(t)) / float(t[-1] - t[0])


def test_each_tank_is_its_kla_times_its_deficit_times_its_volume(asm1):
    plant = tanks(asm1, [Aeration(kla=120.0, do_sat=SAT), None, Aeration(kla=60.0, do_sat=SAT)])
    sol = plant.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 41))
    ev = plant.evaluate(sol)
    by_hand = {
        name: mean(kla * (SAT - np.asarray(sol.C_named(name, "SO"))) * 500.0 / 1000.0, sol.t)
        for name, kla in (("t0", 120.0), ("t2", 60.0))
    }
    assert ev.oxygen["by_tank"] == pytest.approx(by_hand, rel=1e-10)
    assert ev.oxygen["transferred"] == pytest.approx(sum(by_hand.values()), rel=1e-10)
    assert ev.units()["oxygen"] == {"transferred": "kg_O2/d"}
    # The mass balance integrates the same term; its COD "gas" leaves nitrification out.
    balance = plant.mass_balance(sol)
    assert balance.gas_detail["aeration_O2"] == pytest.approx(2.0 * 1000.0 * sum(by_hand.values()))
    assert balance["COD"].gas < 0.9 * balance.gas_detail["aeration_O2"]


def test_the_oxygen_is_what_cod_and_nitrogen_take_up(asm1):
    """At steady state, the oxygen supplied is COD removed + 4.57 × N nitrified −
    2.86 × N denitrified (ASM1's own rounding of 64/14 and 40/14)."""
    plant = tanks(asm1, [Aeration(kla=120.0, do_sat=SAT)], volume=2000.0)
    state = plant.steady_state().state
    sol = aquakin.PlantSolution(t=jnp.zeros(1), state=state[None, :], plant=plant,
                                params=plant.default_parameters())
    held = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 5), y0=state)
    balance = plant.mass_balance(held)
    out = plant.named_state(state)["t0"]
    n2 = balance["N"].gas
    # The COD "gas" includes the oxygen that leaves dissolved in the effluent.
    nitrified = 1000.0 * out["SNO"] + n2
    demand = balance["COD"].gas + 4.57 * nitrified - 2.86 * n2
    supplied = plant.evaluate(sol).oxygen["transferred"]
    assert nitrified > 1000.0
    assert supplied == pytest.approx(demand / 1000.0, rel=1e-5)


def test_alpha_temperature_and_a_controllers_kla_are_in_it(asm1):
    T = 283.15
    fixed = Aeration(kla=150.0, do_sat=SAT, alpha=0.6, temperature_correction=True)
    plant = tanks(asm1, [fixed, Aeration(do_setpoint=2.0, do_sat=SAT)], T=T)
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 9))
    rates, _ = oxygen_transferred(plant, sol)
    sat = SAT * float(oxygen_saturation(T) / oxygen_saturation(293.15))
    kla = 150.0 * 0.6 * 1.024 ** (T - 293.15)
    so = np.asarray(sol.C_named("t0", "SO"))
    np.testing.assert_allclose(rates["t0"], kla * (sat - so) * 0.5, rtol=1e-10)
    controlled = [
        next(iter(plant.signals_at(float(t), y).values()))
        for t, y in zip(sol.t, sol.state, strict=True)
    ]
    so = np.asarray(sol.C_named("t1", "SO"))
    np.testing.assert_allclose(rates["t1"], np.array(controlled) * (SAT - so) * 0.5, rtol=1e-8)


def test_an_hourly_plant_gives_the_same_oxygen_per_day(asm1):
    # The feed keeps the model's clock (m³/d) on either plant; the kLa is the plant's.
    daily = tanks(asm1, [Aeration(kla=120.0, do_sat=SAT)])
    hourly = tanks(asm1, [Aeration(kla=5.0, do_sat=SAT)], time_unit="h")
    d = daily.evaluate(daily.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 25)))
    h = hourly.evaluate(hourly.solve(t_span=(0.0, 24.0), t_eval=jnp.linspace(0.0, 24.0, 25)))
    assert d.oxygen["transferred"] > 100.0
    assert h.oxygen["transferred"] == pytest.approx(d.oxygen["transferred"], rel=1e-5)


def test_an_sbr_counts_its_aerated_phase_at_its_volume(asm1):
    phases = [SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.2, kla=200.0),
              SBRPhase("settle", 0.1, settle=True), SBRPhase("decant", 0.1, decant=True)]
    sbr = SBRUnit("sbr", asm1, phases, full_volume=1000.0, feed_flow=5000.0, decant_flow=5000.0,
                  settling=InterfaceSettling(v_settle=400.0, area=200.0), feed="batch",
                  initial_fraction=0.5, conditions={"T": 293.15})
    plant = Plant("sbr", time_unit="d")
    plant.add_unit(sbr)
    feed = InfluentExpression(asm1, Q="5000*(1 - step(mod(t, 0.5) - 0.1))",
                              composition={"SS": 200.0, "SNH": 40.0, "SALK": 7.0})
    plant.add_influent("feed", feed, to="sbr.feed")
    sol = plant.solve(t_span=(0.0, 0.5), t_eval=jnp.linspace(0.0, 0.5, 51))
    rate = np.asarray(oxygen_transferred(plant, sol)[0]["sbr"])
    t = np.asarray(sol.t)
    volume = np.asarray([plant.named_state(y)["sbr"]["V"] for y in sol.state])
    by_hand = 200.0 * (sbr.do_sat - np.asarray(sol.C_named("sbr", "SO"))) * volume / 1000.0
    reacting = (t > 0.105) & (t < 0.295)
    np.testing.assert_allclose(rate[reacting], by_hand[reacting], rtol=1e-10)
    assert np.all(rate[(t < 0.095) | (t > 0.305)] == 0.0)


def oxygen_model(tmp_path, unit, composition):
    return aquakin.load_model_from_file(write_yaml(tmp_path, f"""
model: {{name: o2, version: "1.0", description: oxygen only}}
species:
  - {{name: O2, units: "{unit}", default_concentration: 0.0{composition}}}
reactions:
  - name: uptake
    rate: "k * [O2]"
    parameters: {{k: {{value: 50.0, units: 1/d}}}}
    stoichiometry: {{O2: -1}}
"""))


@pytest.mark.parametrize(
    "unit, scale, composition",
    [
        ("gO2/m3", 1.0, ""),
        ("kgO2/m3", 1e-3, ""),
        ("kgO2/m3", 1e-3, ", composition: {COD: -1.0}"),
        ("mol/m3", 1.0 / 32.0, ", composition: {COD: -32.0}"),
    ],
)
def test_the_oxygen_is_in_kilograms_whatever_the_models_unit(tmp_path, unit, scale, composition):
    model = oxygen_model(tmp_path, unit, composition)
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("t", model, volume=100.0, input_port_names=["in"],
                            aeration=Aeration(kla=200.0, do_sat=SAT * scale, species="O2")))
    plant.add_influent("f", model.influent({"O2": 0.0}, Q=100.0), to="t.in")
    state = plant.steady_state().state
    sol = aquakin.PlantSolution(t=jnp.zeros(1), state=state[None, :], plant=plant,
                                params=plant.default_parameters())
    oxygen = 200.0 * SAT / (200.0 + 50.0 + 1.0)          # g/m³ at steady state
    assert float(oxygen_transferred(plant, sol)[0]["t"][0]) == pytest.approx(
        200.0 * (SAT - oxygen) * 100.0 / 1000.0, rel=1e-6
    )


def test_oxygen_in_an_unreadable_unit_is_left_out_with_a_note(tmp_path):
    model = oxygen_model(tmp_path, "blobs", "")
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("t", model, volume=100.0, input_port_names=["in"],
                            aeration=Aeration(kla=200.0, do_sat=SAT, species="O2")))
    plant.add_influent("f", model.influent({"O2": 0.0}, Q=100.0), to="t.in")
    sol = plant.solve(t_span=(0.0, 0.1), t_eval=jnp.linspace(0.0, 0.1, 3))
    ev = plant.evaluate(sol)  # the rest is evaluated, and a note says what is missing
    assert ev.oxygen == {} and "aeration" in ev.energy
    assert ("oxygen transferred: 't' not counted: the unit 'blobs' of 'O2' in model 'o2' "
            "cannot be read") in ev.notes


@pytest.mark.parametrize("unit", ["g/m3", "mol/m3"])
def test_a_tank_that_strips_another_species_is_named_and_not_counted(asm1, tmp_path, unit):
    """An ``Aeration`` set up on a gas moves no oxygen, whatever the gas's unit,
    and the plant's other tanks keep their figure."""
    model = aquakin.load_model_from_file(write_yaml(tmp_path, f"""
model: {{name: asm1_gas, version: "1.0", description: ASM1 and a gas, extends: asm1}}
species:
  - {{name: SGAS, units: "{unit}", default_concentration: 0.0, composition: {{}}}}
"""))
    feed = {"SS": 100.0, "SNH": 30.0, "XB_H": 400.0, "SALK": 7.0, "SGAS": 5.0}
    strip = Aeration(kla=100.0, species="SGAS", do_sat=0.0)
    plant = tanks(model, [Aeration(kla=120.0, do_sat=SAT), strip], feed=feed)
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 21))
    ev = plant.evaluate(sol)
    by_hand = mean(120.0 * (SAT - np.asarray(sol.C_named("t0", "SO"))) * 0.5, sol.t)
    assert ev.oxygen["by_tank"] == pytest.approx({"t0": by_hand}, rel=1e-10)
    assert ev.oxygen["transferred"] == pytest.approx(by_hand, rel=1e-10)
    assert [n for n in ev.notes if n.startswith("oxygen")] == [
        "oxygen transferred: 't1' not counted: its Aeration moves 'SGAS', not the model's "
        "oxygen 'SO'"]


@pytest.mark.parametrize("aeration", [None, Aeration(kla=0.0)])
def test_a_plant_that_aerates_nothing_transfers_zero(asm1, aeration):
    """Zero, as its aeration energy is: a scenario that turns the air off compares."""
    plant = tanks(asm1, [aeration])
    ev = plant.evaluate(plant.solve(t_span=(0.0, 0.1), t_eval=jnp.linspace(0.0, 0.1, 3)))
    assert ev.oxygen == {"transferred": 0.0, "by_tank": {}}
    assert ev.energy["aeration"] == 0.0
    assert evaluation_figures(ev)[0]["oxygen.transferred"] == 0.0


def test_a_study_lists_the_plants_figure_with_its_unit(asm1):
    plant = tanks(asm1, [Aeration(kla=120.0, do_sat=SAT)])
    ev = plant.evaluate(plant.solve(t_span=(0.0, 0.1), t_eval=jnp.linspace(0.0, 0.1, 3)))
    values, units = evaluation_figures(ev)
    assert values["oxygen.transferred"] == ev.oxygen["transferred"]
    assert units["oxygen.transferred"] == "kg_O2/d"
