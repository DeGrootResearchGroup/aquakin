"""``evaluate``'s carbon footprint counts the N₂O the solve stripped, in kg N₂O-N/d."""

import dataclasses
import re

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    Aeration,
    CSTRUnit,
    InterfaceSettling,
    Plant,
    SBRPhase,
    SBRUnit,
)
from aquakin.plant.bsm import direct_n2o_emission
from aquakin.plant.sbr import SBRAeration
from aquakin.study.evaluation import evaluation_figures
from tests.integration.test_sbr_energy import _KLA, _T, _both_sides, _mean, _plant, _react

FIXTURE = "tests/fixtures/stripped_gas_model.yaml"
V, Q, KLA, RATIO, GRID, PRICE = 1000.0, 2000.0, 120.0, 0.9, 0.1, 0.05
#: kg CO₂e per kg N₂O-N: the molar masses of N₂O and N₂, and the AR6 warming potential.
PER_KG_N = 44.0 / 28.0 * 273.0


@pytest.fixture(scope="module")
def toy(request):
    return aquakin.load_model_from_file(request.config.rootpath / FIXTURE)


def tanks(model, aerations, time_unit="d", n2o="SN2O"):
    plant = Plant("strip", time_unit=time_unit)
    for i, aeration in enumerate(aerations):
        plant.add_unit(CSTRUnit(f"t{i}", model, volume=V, input_port_names=["in"],
                                conditions={"T": 293.15}, aeration=aeration))
        if i:
            plant.connect(f"t{i - 1}", f"t{i}")
    plant.add_influent("feed", model.influent({"SS": 200.0, n2o: 2.0}, Q=Q), to="t0.in")
    return plant


def evaluate(plant, days=2.0, window=None):
    span = days if plant.time_unit == "d" else 24.0 * days
    sol = plant.solve(t_span=(0.0, span), t_eval=jnp.linspace(0.0, span, 201))
    settings = aquakin.EvaluationSettings(
        grid_factor=GRID, cost_factors=aquakin.CostFactors(ghg_price=PRICE), window=window)
    return sol, plant.evaluate(sol, settings=settings)


def stripped(sol, tank, saturation=0.0, kla=KLA * RATIO):
    """kg N₂O-N/d by hand, the mean of kLa·(C − saturation)·V."""
    t = np.asarray(sol.t)
    rate = kla * (np.asarray(sol.C_named(tank, "SN2O")) - saturation) * V / 1000.0
    return np.trapezoid(rate, t) / (t[-1] - t[0])


def carbon_notes(ev):
    return [n for n in ev.notes if n.startswith("carbon")]


def test_the_stripped_n2o_is_counted_priced_and_added_to_the_energys(toy):
    plant = tanks(toy, [Aeration(kla=KLA, stripped={"SN2O": RATIO})])
    sol, ev = evaluate(plant)
    by_hand = stripped(sol, "t0")
    assert by_hand > 1.0
    assert ev.carbon.direct_n2o == pytest.approx(by_hand, rel=1e-9)
    assert ev.carbon.direct_n2o == pytest.approx(direct_n2o_emission(plant, sol), rel=1e-12)
    assert ev.carbon.direct_n2o_co2e == pytest.approx(by_hand * PER_KG_N, rel=1e-9)
    total = by_hand * PER_KG_N + GRID * ev.energy["total"]
    assert ev.carbon.total_co2e == pytest.approx(total, rel=1e-9)
    assert ev.cost.ghg_cost == pytest.approx(PRICE * total, rel=1e-9)
    assert carbon_notes(ev) == []
    values, units = evaluation_figures(ev)
    assert values["carbon.direct_n2o"] == ev.carbon.direct_n2o
    assert units["carbon.direct_n2o"] == "kg_N/d"


def test_only_the_evaluated_window_is_counted(toy):
    plant = tanks(toy, [Aeration(kla=KLA, stripped={"SN2O": RATIO})])
    sol, ev = evaluate(plant, window=(0.0, 0.02))
    t = np.asarray(sol.t)
    inside = t <= 0.02 + 1e-12
    rate = KLA * RATIO * np.asarray(sol.C_named("t0", "SN2O")) * V / 1000.0
    by_hand = np.trapezoid(rate[inside], t[inside]) / 0.02
    assert abs(by_hand / stripped(sol, "t0") - 1.0) > 0.02     # the window matters
    assert ev.carbon.direct_n2o == pytest.approx(by_hand, rel=1e-9)


def test_a_covered_tank_strips_toward_the_gas_over_it(toy):
    """The air under a cover holds N₂O, so less is stripped: (C − saturation)."""
    plant = tanks(toy, [Aeration(kla=KLA, alpha=0.6, stripped={"SN2O": (RATIO, 0.01)})])
    sol, ev = evaluate(plant)
    by_hand = stripped(sol, "t0", saturation=0.01, kla=0.6 * KLA * RATIO)
    assert ev.carbon.direct_n2o == pytest.approx(by_hand, rel=1e-9)
    assert by_hand < 0.99 * stripped(sol, "t0", kla=0.6 * KLA * RATIO)


def test_an_aerated_tank_that_keeps_its_n2o_is_named_and_not_counted(toy):
    plant = tanks(toy, [Aeration(kla=KLA, stripped={"SN2O": RATIO}), Aeration(kla=KLA), None])
    sol, ev = evaluate(plant)
    assert ev.carbon.direct_n2o == pytest.approx(stripped(sol, "t0"), rel=1e-9)
    assert ev.carbon.direct_n2o < 0.99 * direct_n2o_emission(plant, sol)  # estimates t1's too
    assert carbon_notes(ev) == [
        "carbon: direct N2O of ['t1'] not counted: their Aeration does not strip it "
        "(stripped=); direct_n2o_emission estimates it"
    ]


@pytest.mark.parametrize("aeration, reason", [
    (Aeration(kla=KLA), "of ['t0'] not counted: their Aeration does not strip it (stripped=); "
                        "direct_n2o_emission estimates it"),
    (None, "not counted: no tank strips it"),
], ids=["held", "unaerated"])
def test_a_plant_that_strips_none_says_so_and_never_zero(toy, aeration, reason):
    _, ev = evaluate(tanks(toy, [aeration]))
    assert ev.carbon.direct_n2o is None and ev.carbon.direct_n2o_co2e is None
    assert carbon_notes(ev) == [f"carbon: direct N2O {reason}"]
    assert "  Direct N2O     not counted: no tank strips it  (kg N/d)\n" in str(ev.carbon)
    assert ev.carbon.total_co2e == pytest.approx(GRID * ev.energy["total"], rel=1e-12)


def test_a_model_without_n2o_is_not_counted(asm1):
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("t", asm1, volume=V, input_port_names=["in"],
                            conditions={"T": 293.15}, aeration=Aeration(kla=KLA)))
    plant.add_influent("feed", asm1.influent({"SS": 60.0, "SNH": 25.0}, Q=Q), to="t.in")
    sol, ev = evaluate(plant, days=0.2)
    assert direct_n2o_emission(plant, sol) == 0.0
    assert ev.carbon.direct_n2o is None
    assert carbon_notes(ev) == []  # the report says it; there is no N2O to leave out
    assert "  Direct N2O     not counted: the model makes no N2O  (kg N/d)\n" in str(ev.carbon)
    assert "N2O direct (kgCO2e/d)" not in ev.carbon.kpis()
    assert ev.as_dict()["carbon"]["n2o_reason"] == "the model makes no N2O"
    assert "carbon.direct_n2o" not in evaluation_figures(ev)[0]


def variant(request, tmp_path, old, new):
    """The fixture model with ``old`` replaced by ``new`` in its file."""
    text = (request.config.rootpath / FIXTURE).read_text()
    assert old in text and "stripped_gas_toy" in text
    path = tmp_path / "variant.yaml"
    path.write_text(text.replace(old, new).replace("stripped_gas_toy", "variant"))
    return aquakin.load_model_from_file(path)


def test_n2o_under_another_name_is_not_counted_and_not_reported_as_zero(request, tmp_path):
    """The figure looks for ``SN2O``, and does not say that this model makes no N₂O."""
    model = variant(request, tmp_path, "SN2O", "S_N2O")
    plant = tanks(model, [Aeration(kla=KLA, stripped={"S_N2O": RATIO})], n2o="S_N2O")
    _, ev = evaluate(plant, days=0.1)
    assert ev.carbon.direct_n2o is None
    assert ("not counted: the N2O is read from a species named SN2O, and the model has "
            "['S_N2O']") in str(ev.carbon)


def test_an_aeration_set_up_on_the_n2o_itself_strips_it(toy):
    """``Aeration(species="SN2O")`` moves the gas as ``stripped=`` does."""
    plant = tanks(toy, [Aeration(kla=KLA, species="SN2O", do_sat=0.0),
                        Aeration(kla=KLA, stripped={"SN2O": RATIO})])
    sol, ev = evaluate(plant)
    by_hand = stripped(sol, "t0", kla=KLA) + stripped(sol, "t1")
    assert ev.carbon.direct_n2o == pytest.approx(by_hand, rel=1e-9)
    assert direct_n2o_emission(plant, sol) == pytest.approx(by_hand, rel=1e-9)
    assert carbon_notes(ev) == []


def test_n2o_in_moles_is_left_out_and_named(toy, request, tmp_path):
    line = next(x for x in (request.config.rootpath / FIXTURE).read_text().splitlines()
                if "name: SN2O" in x)
    model = variant(request, tmp_path, line, re.sub(r'units: *"[^"]*"', 'units: "mol_N/m3"', line))
    plant = tanks(model, [Aeration(kla=KLA, stripped={"SN2O": RATIO})])
    _, ev = evaluate(plant, days=0.1)
    reason = "SN2O is not in a mass of nitrogen per volume"
    assert ev.carbon.direct_n2o is None and ev.carbon.n2o_reason == reason
    assert carbon_notes(ev) == [f"carbon: direct N2O of ['t0'] not counted: {reason}"]
    # A tank on a model whose unit can be read keeps its own.
    plant.add_unit(CSTRUnit("other", toy, volume=V, input_port_names=["in"],
                            conditions={"T": 293.15},
                            aeration=Aeration(kla=KLA, stripped={"SN2O": RATIO})))
    plant.add_influent("feed2", toy.influent({"SS": 200.0, "SN2O": 2.0}, Q=Q), to="other.in")
    sol, ev = evaluate(plant, days=0.5)
    assert ev.carbon.direct_n2o == pytest.approx(stripped(sol, "other"), rel=1e-9)
    assert f"carbon: direct N2O of ['t0'] not counted: {reason}" in carbon_notes(ev)


@pytest.mark.parametrize("window", [None, (0.5, 1.0)])
def test_a_solve_with_its_balance_gives_the_n2o_whatever_the_saves(asm3_2step_n2o, window):
    """An SBR loses its N₂O within minutes of the air coming on, so a few saves
    give several times too much, and a note says so; the solve's own integral
    does not depend on them."""
    feed = dict(SS=60.0, XS=60.0, SNH4=30.0, SNO2=3.0, SN2O=0.5, XH=300.0, XAOB=60.0, XNOB=20.0)
    plant = _plant(asm3_2step_n2o, feed, oxygen_species="SO2",
                   aeration=SBRAeration(stripped={"SN2O": 1.0}),
                   conditions={"T": 293.15, "pH": 7.2})
    settings = aquakin.EvaluationSettings(grid_factor=GRID, window=window)

    def run(n, balance=False):
        sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, n), rtol=1e-7,
                          balance=balance)
        return sol, plant.evaluate(sol, settings=settings)

    _, fine = run(4001)
    _, coarse = run(11)
    sol, exact = run(11, balance=True)
    right = fine.carbon.direct_n2o
    assert right > 1e-3 and carbon_notes(fine) == []
    assert coarse.carbon.direct_n2o > 1.2 * right
    assert carbon_notes(coarse) == [
        "carbon: direct N2O is approximate: it changes quickly between the saved times. "
        "Solve with balance=True, which integrates it, or save more often"]
    assert exact.carbon.direct_n2o == pytest.approx(right, rel=2e-3)
    assert carbon_notes(exact) == []
    if window is None:
        assert direct_n2o_emission(plant, sol) == pytest.approx(right, rel=2e-3)


@pytest.mark.parametrize("saves", [21, 41])
def test_saves_on_the_phase_switches_are_told_apart_from_enough_saves(asm3_2step_n2o, saves):
    """A save on a switch and the point the evaluation adds beside it are one
    point, so the steep first interval of the aerated phase is still questioned."""
    phases = [SBRPhase("fill", 0.05, feed=True), SBRPhase("react", 0.1, kla=240.0),
              SBRPhase("settle", 0.05, settle=True), SBRPhase("decant", 0.05, decant=True)]
    plant = Plant("sbr", time_unit="d")
    plant.add_unit(SBRUnit(
        "sbr", asm3_2step_n2o, phases, full_volume=1000.0, feed_flow=2500.0, decant_flow=2500.0,
        settling=InterfaceSettling(v_settle=200.0, area=200.0), initial_fraction=0.5,
        feed="storage", storage_volume=600.0, input_port="in", oxygen_species="SO2",
        aeration=SBRAeration(stripped={"SN2O": 1.0}), conditions={"T": 293.15, "pH": 7.2}))
    feed = dict(SS=60.0, XS=60.0, SNH4=30.0, SNO2=3.0, SN2O=0.5, XH=300.0, XAOB=60.0, XNOB=20.0)
    plant.add_influent("feed", asm3_2step_n2o.influent(feed, Q=500.0), to="sbr.in")
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, saves), balance=True)
    settings = aquakin.EvaluationSettings(grid_factor=GRID)
    right = plant.evaluate(sol, settings=settings).carbon.direct_n2o
    sampled = plant.evaluate(dataclasses.replace(sol, boundary_flux=None), settings=settings)
    assert sampled.carbon.direct_n2o > 2.0 * right
    assert [n[:35] for n in carbon_notes(sampled)] == ["carbon: direct N2O is approximate: "]


def test_a_steady_state_has_no_spacing_to_question(toy):
    plant = tanks(toy, [Aeration(kla=KLA, stripped={"SN2O": RATIO})])
    state = plant.steady_state().state
    sol = aquakin.PlantSolution(t=jnp.zeros(1), state=state[None, :], plant=plant,
                                params=plant.default_parameters())
    ev = plant.evaluate(sol, settings=aquakin.EvaluationSettings(grid_factor=GRID))
    c = float(sol.C_named("t0", "SN2O")[0])
    assert ev.carbon.direct_n2o == pytest.approx(KLA * RATIO * c * V / 1000.0, rel=1e-9)
    assert carbon_notes(ev) == []


def test_an_sbrs_aerated_phase_is_counted_at_its_volume(asm3_2step_n2o):
    feed = dict(SS=200.0, SNH4=40.0, XS=150.0, XH=1500.0, XAOB=150.0, XNOB=80.0)
    plant = _plant(asm3_2step_n2o, feed, oxygen_species="SO2",
                   aeration=SBRAeration(stripped={"SN2O": 1.0}),
                   conditions={"T": 293.15, "pH": 7.5})
    sol = plant.solve(t_span=(0.0, 1.3), t_eval=jnp.asarray(_T))
    t, state = _both_sides(sol)
    model = plant.units["sbr"].model
    volume, n2o = state[:, model.n_species], state[:, model.species_index["SN2O"]]
    by_hand = _mean(_KLA * _react(t) * n2o * volume, t) * 1e-3
    ev = plant.evaluate(sol, settings=aquakin.EvaluationSettings(grid_factor=GRID))
    assert by_hand > 1e-3
    assert ev.carbon.direct_n2o == pytest.approx(by_hand, rel=1e-10)
    assert ev.carbon.direct_n2o == pytest.approx(direct_n2o_emission(plant, sol), rel=1e-12)


def test_on_an_hourly_plant_the_n2o_is_per_day(toy):
    """kLa 5 per hour is the 120 per day of the daily plant."""
    daily, _ = evaluate(tanks(toy, [Aeration(kla=KLA, stripped={"SN2O": RATIO})]), days=0.05)
    plant = tanks(toy, [Aeration(kla=KLA / 24.0, stripped={"SN2O": RATIO})], time_unit="h")
    sol, ev = evaluate(plant, days=0.05)
    per_day = stripped(daily, "t0")
    assert direct_n2o_emission(plant, sol) == pytest.approx(per_day, rel=1e-5)
    # The footprint waits for the energy, which evaluate gives on a clock of days only.
    assert ev.carbon is None
    assert "cost and carbon: they need the energy" in ev.notes
