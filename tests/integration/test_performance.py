"""A solved plant's performance (``aquakin.evaluate_plant``): the figures of
any plant from the roles it declares, and its limits.

On BSM1 the figures are the benchmark's own (``evaluate_bsm1``, whose terms
``test_bsm_evaluation_wiring.py`` checks against the published formulas); on a
plant that declares less, what it lacks is left out and said. The solutions
hold one state over time, so every time average is that state's value.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, IdealClarifier, InfluentSeries, Plant, RatioSplitter
from aquakin.plant.aeration_system import AerationSystem, required_airflow
from aquakin.plant.biogas import digester_gas
from aquakin.plant.cost import CostFactors
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.dosing import DosingUnit, Reagent
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1
from aquakin.plant.metrics import derived_BOD, derived_TSS
from aquakin.plant.performance import (
    EvaluationSettings,
    Limit,
    channel_series,
    evaluate_plant,
    evaluate_streams,
    missing_roles,
    plant_roles,
    streams_limit_inputs,
)
from aquakin.plant.results import PlantSolution
from aquakin.study.evaluation import evaluation_figures

LIMITS = (
    Limit("effluent", "TN", 18.0),
    Limit("effluent", "SNH", 0.5, basis="max", period=0.5),
    Limit("effluent", "TN", 200.0, basis="load"),
)


@pytest.fixture(scope="module")
def held_evaluation(held_bsm1):
    """The held BSM1 plant, its benchmark evaluation, and evaluate_plant's
    with the indices, prices, a grid factor and three limits."""
    plant, sol, bsm = held_bsm1
    settings = EvaluationSettings(
        indices=True, cost_factors=CostFactors(), grid_factor=0.4, limits=LIMITS
    )
    return plant, sol, bsm, evaluate_plant(plant, sol, settings=settings)


def test_the_roles_are_the_plants_named_streams(held_bsm1):
    plant = held_bsm1[0]
    assert plant_roles(plant) == {
        "effluent": "clarifier.overflow",
        "wastage": "underflow_split.waste",
        "ras": "underflow_split.ras",
        "internal_recycle": "tank5_split.internal_recycle",
    }


def test_a_bsm1_plant_evaluates_to_the_benchmark_figures(held_evaluation):
    _, _, bsm, ev = held_evaluation
    assert ev.energy["aeration"] == pytest.approx(bsm.aeration_energy, rel=1e-12)
    assert ev.energy["pumping"] == pytest.approx(bsm.pumping_energy, rel=1e-12)
    assert ev.energy["mixing"] == pytest.approx(bsm.mixing_energy, rel=1e-12)
    assert ev.energy["aerated_tanks"] == bsm.aerated_tanks
    assert ev.sludge["production"] == pytest.approx(bsm.sludge_production, rel=1e-12)
    assert ev.indices["EQI"] == pytest.approx(bsm.eqi, rel=1e-12)
    assert ev.indices["OCI"] == pytest.approx(bsm.oci, rel=1e-12)
    for channel in ("COD", "BOD", "TSS", "TKN"):
        assert ev.effluent[channel]["mean"] == pytest.approx(bsm.effluent[channel], rel=1e-12)
    tn = ev.effluent["TN"]
    assert tn["mean"] == pytest.approx(ev.effluent["TKN"]["mean"] + ev.effluent["NOx"]["mean"], rel=1e-12)
    assert (tn["unit"], tn["load_unit"]) == ("g_N/m³", "kg_N/d")
    assert ev.effluent["BOD"]["unit"] == "g/m³"
    assert "TP" not in ev.effluent  # ASM1 has no phosphorus: left out, and said
    assert ev.notes == ["effluent TP: the model 'asm1' does not give it"]


def test_the_load_is_the_flow_times_the_concentration(held_evaluation):
    plant, sol, _, ev = held_evaluation
    effluent = sol.stream("effluent")
    q = float(np.asarray(effluent.Q)[0])
    assert ev.effluent["TN"]["load"] == pytest.approx(q * ev.effluent["TN"]["mean"] * 1e-3, rel=1e-12)


def test_the_energy_per_cubic_metre_is_of_the_influent(held_evaluation):
    plant, sol, _, ev = held_evaluation
    q_in = float(plant.influents["feed"].at(0.0).Q)
    assert ev.energy["total"] == pytest.approx(
        ev.energy["aeration"] + ev.energy["pumping"] + ev.energy["mixing"], rel=1e-12
    )
    assert ev.energy["per_m3"] == pytest.approx(ev.energy["total"] / q_in, rel=1e-12)


def test_cost_and_carbon_price_the_energy_and_the_sludge(held_evaluation):
    _, _, _, ev = held_evaluation
    factors = CostFactors()
    assert ev.cost.energy_cost == pytest.approx(ev.energy["total"] * factors.energy_price, rel=1e-12)
    assert ev.cost.sludge_cost == pytest.approx(
        ev.sludge["production"] * factors.sludge_disposal_price, rel=1e-12
    )
    assert ev.carbon.energy_co2e == pytest.approx(ev.energy["total"] * 0.4, rel=1e-12)


def test_the_operating_cost_charges_the_carbon_footprint_at_its_price(held_bsm1):
    """``ghg_price`` was accepted and charged nothing. The charge is the energy's
    footprint times the price, on top of the cost without one; a price without
    the grid's intensity charges nothing and says so."""
    plant, sol, _ = held_bsm1

    def cost(ghg_price, grid_factor):
        ev = evaluate_plant(plant, sol, settings=EvaluationSettings(
            cost_factors=CostFactors(ghg_price=ghg_price), grid_factor=grid_factor))
        return ev, [n for n in ev.notes if n.startswith("cost:")]

    free, no_note = cost(0.0, 0.4)
    charged, _ = cost(0.05, 0.4)
    expected = free.energy["total"] * 0.4 * 0.05
    assert free.cost.ghg_cost == 0.0 and no_note == [] and expected > 0.0
    assert charged.cost.ghg_cost == pytest.approx(expected, rel=1e-12)
    assert charged.cost.opex_per_day - free.cost.opex_per_day == pytest.approx(expected, rel=1e-9)
    unknown, note = cost(0.05, None)
    assert unknown.cost.ghg_cost == 0.0 and len(note) == 1 and "grid_factor" in note[0]


@pytest.mark.parametrize("Q, mean", [
    ("300 + 150*sin(2*pi*t)", 300.0),
    ("1000*(step(mod(t, 1) - 0.5) - step(mod(t, 1) - 0.6))", 100.0),
], ids=["varying", "on a tenth of the time"])
def test_the_mean_of_a_flow_is_its_time_average(asm1, Q, mean):
    """Weighted by itself, as a concentration is by the flow, the first read 337.5
    and the second 1000. A flow has no load, and a concentration's mean is still
    flow-weighted."""
    plant = Plant("pipe", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 10.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentExpression(asm1, Q=Q, composition={"SI": 20.0}),
                       to="tank.in")
    t = np.arange(4.0, step=1e-3)
    SI = 20.0 + 10.0 * np.sin(2 * np.pi * t)
    state = np.tile(np.asarray(plant.initial_state()), (t.size, 1))
    state[:, asm1.species_index["SI"]] = SI
    sol = dataclasses.replace(_held(plant, t), state=jnp.asarray(state))
    limits = tuple(Limit("tank.out", "Q", 1e9, basis=basis, period=1.0, q=q)
                   for basis, q in (("mean", None), ("max", None), ("percentile", 95.0)))
    settings = EvaluationSettings(roles={"effluent": "tank.out"}, channels=("Q", "SI"), limits=limits)
    ev = evaluate_plant(plant, sol, settings=settings)
    assert ev.effluent["Q"]["mean"] == pytest.approx(mean, rel=2e-3)
    assert ev.effluent["Q"]["load"] is None and ev.effluent["SI"]["load"] is not None
    for result in ev.compliance:
        assert result.value == pytest.approx(mean, rel=2e-2), result.limit.basis
    figures, units = evaluation_figures(ev)  # the flat record a scenario table saves
    assert figures["effluent.Q"] == ev.effluent["Q"]["mean"]
    assert "effluent.Q.load" not in figures and "effluent.Q.load" not in units
    assert figures["effluent.SI.load"] == ev.effluent["SI"]["load"]
    assert units["effluent.SI.load"] == ev.effluent["SI"]["load_unit"]
    flow = np.asarray(sol.stream("tank.out").Q)
    assert ev.effluent["SI"]["mean"] == pytest.approx(
        np.trapezoid(flow * SI, t) / np.trapezoid(flow, t), rel=1e-6)


def test_the_direct_n2o_is_labelled_as_nitrogen_as_the_footprint_holds_it(held_evaluation):
    """``CarbonFootprint.direct_n2o`` is kg N₂O-N/d (its CO₂e is that times
    44/28 and the GWP), so its unit is kg N/d, as the footprint's own report
    gives it, not kg N₂O/d."""
    _, _, _, ev = held_evaluation
    assert ev.units()["carbon"]["direct_n2o"] == "kg_N/d"
    assert "kg N/d" in ev.carbon.report()


def test_limits_are_checked_on_the_effluent(held_evaluation):
    _, sol, _, ev = held_evaluation
    mean, snh_max, load = ev.compliance
    assert mean.value == pytest.approx(ev.effluent["TN"]["mean"], rel=1e-12) and mean.passed
    snh = float(np.asarray(sol.stream("effluent").C)[0, sol.plant.units["tank1"].model.species_index["SNH"]])
    assert snh_max.value == pytest.approx(snh, rel=1e-12) and snh_max.periods == 2
    assert not snh_max.passed and snh_max.time_over == 1.0  # held over 0.5 all day
    assert load.value == pytest.approx(ev.effluent["TN"]["load"], rel=1e-12)
    assert load.unit == "kg_N/d" and load.passed
    assert not ev.compliant
    record = ev.as_dict()["compliance"][1]
    assert record["channel"] == "SNH" and record["basis"] == "max" and record["passed"] is False
    assert ev.as_dict()["compliant"] is False


def test_streams_alone_give_the_effluent_limits_and_eqi_of_the_solution(held_evaluation):
    """``evaluate_streams`` over the streams ``plant.stream`` gives (one kept
    under its ``unit.port``) reports the effluent, the limits and the EQI as
    ``evaluate_plant`` does, and leaves out, with a note, what needs the unit
    states."""
    plant, sol, _, whole = held_evaluation
    streams = {"clarifier.overflow": sol.stream("effluent")}
    settings = EvaluationSettings(indices=True, cost_factors=CostFactors(), limits=LIMITS)
    ev = evaluate_streams(plant, sol.t, streams, settings=settings)
    for channel, figures in whole.effluent.items():
        assert ev.effluent[channel]["mean"] == pytest.approx(figures["mean"], rel=1e-12)
        assert ev.effluent[channel]["load"] == pytest.approx(figures["load"], rel=1e-12)
    assert [r.value for r in ev.compliance] == pytest.approx([r.value for r in whole.compliance], rel=1e-12)
    assert [r.passed for r in ev.compliance] == [r.passed for r in whole.compliance]
    assert ev.indices["EQI"] == pytest.approx(whole.indices["EQI"], rel=1e-12)
    assert ev.energy == {} and ev.sludge == {} and ev.cost is None
    assert (ev.window, ev.time_unit) == (whole.window, "d")
    assert ev.notes == [
        "effluent TP: the model 'asm1' does not give it",
        "energy and sludge: they need every unit's state, not only the streams",
        "OCI: it needs the energy and the sludge production",
        "cost and carbon: they need the energy",
    ]


def test_streams_alone_are_windowed_and_a_stream_not_given_is_refused(held_bsm1):
    """The window cuts every stream given, as ``limit_inputs`` cuts a
    solution; a limit on a stream not given names the streams there are."""
    from aquakin.plant.performance import limit_inputs

    plant, sol, _ = held_bsm1
    streams = {"effluent": sol.stream("effluent")}
    window = (0.25, 0.75)
    got = streams_limit_inputs(plant, sol.t, streams, plant.default_parameters(), LIMITS[1], window)
    expected = limit_inputs(plant, sol, plant.default_parameters(), LIMITS[1], window)
    for a, b in zip(got[:3], expected[:3], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    assert got[3:] == expected[3:]
    ras = Limit("ras", "TSS", 5000.0)
    with pytest.raises(KeyError, match=r"the stream 'ras' is not among those given \(\['effluent'\]\)"):
        evaluate_streams(plant, sol.t, streams, settings=EvaluationSettings(limits=(ras,)))
    with pytest.raises(ValueError, match=r"the window \(2\.0, 3\.0\) holds none of the solution's times"):
        evaluate_streams(plant, sol.t, streams, settings=EvaluationSettings(window=(2.0, 3.0)))


def test_a_window_evaluates_part_of_the_solution(held_bsm1):
    plant, sol, _ = held_bsm1
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(window=(0.25, 0.75)))
    assert ev.window == (0.25, 0.75) and ev.time_unit == "d"
    with pytest.raises(ValueError, match=r"the window \(2\.0, 3\.0\) holds none of the solution's times"):
        evaluate_plant(plant, sol, settings=EvaluationSettings(window=(2.0, 3.0)))


def test_a_channel_named_is_measured_or_refused(held_bsm1):
    plant, sol, _ = held_bsm1
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(channels=("SNH",)))
    snh = float(np.asarray(sol.stream("effluent").C)[0, plant.units["tank1"].model.species_index["SNH"]])
    assert list(ev.effluent) == ["SNH"]
    assert ev.effluent["SNH"]["mean"] == pytest.approx(snh, rel=1e-12)
    with pytest.raises(KeyError, match="carries nothing measured as TP"):
        evaluate_plant(plant, sol, settings=EvaluationSettings(channels=("TP",)))
    with pytest.raises(ValueError, match="a load limit needs a concentration; Q is in 'm³/d'"):
        evaluate_plant(plant, sol, settings=EvaluationSettings(limits=(Limit("effluent", "Q", 1.0, basis="load"),)))


def _held(plant, t=(0.0, 0.5, 1.0)):
    """A 'solution' holding the plant's initial state at the times ``t`` (one clock unit)."""
    t = jnp.asarray(t)
    return PlantSolution(t=t, state=jnp.tile(plant.initial_state(), (t.size, 1)), plant=plant, params=plant.default_parameters())


@pytest.fixture(scope="module")
def two_tanks():
    """Two unaerated ASM1 tanks on a day clock that name only their effluent."""
    m = aquakin.load_model("asm1")
    plant = Plant("pair", time_unit="d")
    plant.add_unit(CSTRUnit("first", m, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(CSTRUnit("second", m, 500.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(m, Q=2000.0, SNH=30.0), to="first.in")
    plant.connect("first.out", "second.in")
    plant.register_stream("effluent", "second.out")
    return plant, _held(plant)


def test_a_plant_without_a_wastage_stream_reports_what_it_can(two_tanks):
    """Unaerated tanks are mixed: ``ME = 24 h × 0.005 kW/m³ × V``; nothing is
    pumped, and without a wastage stream there is no sludge or OCI."""
    plant, sol = two_tanks
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(indices=True))
    assert ev.roles == {"effluent": "second.out"}
    assert ev.energy["aeration"] == 0.0 and ev.energy["pumping"] == 0.0
    assert ev.energy["mixing"] == pytest.approx(24.0 * 0.005 * 1500.0, rel=1e-12)
    assert ev.energy["aerated_tanks"] == []
    assert ev.sludge == {} and "OCI" not in ev.indices and "EQI" in ev.indices
    assert ev.notes[1:] == [
        "pumping energy: no stream named ['internal_recycle', 'ras', 'wastage']; counted as no flow",
        "sludge: name the streams 'wastage' and 'effluent' to report it",
        "OCI: it needs the energy and the sludge production",
    ]


def test_plant_evaluate_is_evaluate_plant(two_tanks):
    plant, sol = two_tanks
    settings = EvaluationSettings(indices=True)
    bound = plant.evaluate(sol, settings=settings)
    free = evaluate_plant(plant, sol, settings=settings)
    assert bound.as_dict() == free.as_dict()


def test_the_roles_an_activated_sludge_plant_lacks_are_listed(held_bsm1, two_tanks, asm1):
    """BSM1 names both; the two tanks name only their effluent; a plant
    without an activated-sludge reactor needs neither, named or not."""
    assert missing_roles(held_bsm1[0]) == []
    assert missing_roles(two_tanks[0]) == ["wastage"]
    unnamed = Plant("unnamed", time_unit="d")
    unnamed.add_unit(two_tanks[0].units["first"])
    unnamed.add_influent("feed", two_tanks[0].influents["feed"], to="first.in")
    assert missing_roles(unnamed) == ["effluent", "wastage"]
    separator = Plant("separator", time_unit="d")
    separator.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=100.0))
    separator.add_influent("feed", InfluentSeries.constant(asm1, Q=2000.0), to="clarifier.inlet")
    assert missing_roles(separator) == []


def test_a_plant_that_declares_less_says_what_it_left_out(asm2d):
    """An hour clock (the energy formulas are per day), no wastage stream and a
    model without ASM1's states: each part left out is noted, nothing guessed."""
    plant = Plant("hourly", time_unit="h")
    plant.add_unit(CSTRUnit("tank", asm2d, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(asm2d, Q=40.0), to="tank.in")
    plant.effluent_endpoint = "tank.out"  # the fallback for an unnamed effluent
    settings = EvaluationSettings(indices=True, cost_factors=CostFactors())
    ev = evaluate_plant(plant, _held(plant), settings=settings)
    assert ev.roles == {"effluent": "tank.out"}
    assert ev.energy == {} and ev.sludge == {} and ev.indices == {} and ev.cost is None
    assert ev.notes == [
        "energy: the plant's clock is 'h'; it needs days",
        "sludge: name the streams 'wastage' and 'effluent' to report it",
        "EQI: it is defined on ASM1's states, which 'asm2d' lacks",
        "OCI: it needs the energy and the sludge production",
        "cost and carbon: they need the energy",
    ]
    assert list(ev.effluent) == ["COD", "BOD", "TSS", "TKN", "NOx", "TN", "TP"]
    assert ev.effluent["TP"]["unit"] == "g_P/m³" and ev.effluent["TP"]["load_unit"] == "kg_P/d"


def test_a_plant_without_an_effluent_reports_none(two_tanks):
    plant, sol = two_tanks
    unnamed = Plant("unnamed", time_unit="d")
    for unit in plant.units.values():
        unnamed.add_unit(unit)
    unnamed.add_influent("feed", plant.influents["feed"], to="first.in")
    unnamed.connect("first.out", "second.in")
    ev = evaluate_plant(unnamed, _held(unnamed), settings=EvaluationSettings(indices=True))
    assert ev.roles == {} and ev.effluent == {} and ev.indices == {}
    assert ev.notes[0] == "no effluent: name a stream 'effluent' or set the effluent endpoint"
    assert ev.notes[-1] == "OCI: it needs the energy and the sludge production"


def test_a_plant_without_a_reactor_has_no_energy_or_sludge_age(asm1):
    """The wasted sludge is still measured: the clarifier captures 99.8 % of
    the 2000 m³/d × 100 g/m³ of XS, whose TSS is 0.75 g per g COD."""
    plant = Plant("separator", time_unit="d")
    plant.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=100.0))
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=2000.0, XS=100.0), to="clarifier.inlet")
    plant.register_stream("effluent", "clarifier.overflow")
    plant.register_stream("wastage", "clarifier.underflow")
    ev = evaluate_plant(plant, _held(plant))
    assert ev.energy == {}
    wasted = pytest.approx(0.998 * 2000.0 * 100.0 * 0.75 * 1e-3, rel=1e-12)
    assert ev.sludge == {"production": wasted, "wasted": wasted, "storage_change": 0.0}
    assert ev.notes[1:] == [
        "energy: the plant has no activated-sludge reactor",
        "sludge: the plant has no activated-sludge reactor with a volume",
    ]


def _wasting_tank(asm1, main):
    """A 1000 m³ tank fed 2000 m³/d by ``main`` and 1 m³/d of carbon, split
    90 / 10 into the effluent and the wastage."""
    plant = Plant("wasting", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["main", "carbon"], conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", asm1, {"eff": 0.9, "waste": 0.1}))
    plant.add_influent(main, InfluentSeries.constant(asm1, Q=2000.0, SS=50.0), to="tank.main")
    plant.add_influent("carbon", InfluentSeries.constant(asm1, Q=1.0, SS=1000.0), to="tank.carbon")
    plant.connect("tank.out", "split.in")
    plant.register_stream("effluent", "split.eff")
    plant.register_stream("wastage", "split.waste")
    return plant


def test_the_sludge_figures_need_the_main_influent_named_feed(asm1):
    """With two influents the main one must be named ``feed``; once it is, a
    tank whose splitter passes its own concentrations gives ``SRT = V / Q_out
    = 1000 / 2001`` d, ``HRT = V / Q_feed = 0.5`` d and a wasted mass flow of
    a tenth of the outflow at the tank's MLSS."""
    plant = _wasting_tank(asm1, "raw")
    ev = evaluate_plant(plant, _held(plant))
    unnamed = ev.sludge  # the wasted sludge alone, which needs no main influent
    assert ev.notes[-1] == (
        "sludge: the plant has influents ['carbon', 'raw']; name the main one 'feed' "
        "to report the HRT and F:M against it"
    )
    plant = _wasting_tank(asm1, "feed")  # the advice followed
    sludge = evaluate_plant(plant, _held(plant)).sludge
    assert sludge["MLSS"] > 0
    assert sludge["SRT"] == pytest.approx(1000.0 / 2001.0, rel=1e-12)
    assert sludge["HRT"] == pytest.approx(0.5, rel=1e-12)
    assert sludge["production"] == pytest.approx(0.1 * 2001.0 * sludge["MLSS"] * 1e-3, rel=1e-12)
    wasted = pytest.approx(sludge["production"], rel=1e-12)
    assert unnamed == {"production": wasted, "wasted": wasted, "storage_change": 0.0}


def test_bod_alone_is_measured_without_the_other_channels(held_evaluation):
    plant, sol, bsm, _ = held_evaluation
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(channels=("BOD",)))
    assert list(ev.effluent) == ["BOD"]
    assert ev.effluent["BOD"]["mean"] == pytest.approx(bsm.effluent["BOD"], rel=1e-12)


def test_the_temperature_is_reported_in_celsius():
    """The plant runs in kelvin; the evaluation labels T in °C, so its values
    are in °C too."""
    m = aquakin.load_model("asm1")
    plant = Plant("warm", time_unit="d")
    plant.add_unit(CSTRUnit("tank", m, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(m, Q=2000.0, T=288.15, SNH=30.0), to="tank.in")
    plant.register_stream("effluent", "tank.out")
    ev = evaluate_plant(plant, _held(plant), settings=EvaluationSettings(channels=("T",)))
    assert ev.effluent["T"]["unit"] == "°C"
    assert ev.effluent["T"]["mean"] == pytest.approx(15.0, rel=1e-9)


@pytest.fixture(scope="module")
def digesting(asm1, adm1):
    """A tank dosed 2 m³/d of 400 kg COD/m³ carbon and fed 2000 m³/d at 15 °C,
    wasting 5 % of its outflow to a 35 °C digester whose sludge a clarifier
    dewaters (underflow 10 m³/d): the plant that names a disposal stream and
    has a digester. Building its streams compiles the ADM1 translators once
    (about 15 s), shared by this module's digester tests, the only fast-tier
    cover of the digester and dosing figures."""
    plant = Plant("digesting", time_unit="d")
    plant.add_unit(DosingUnit("carbon", Reagent.from_species(asm1, SS=400000.0), flow=2.0))
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", asm1, {"eff": 0.95, "waste": 0.05}))
    plant.add_unit(ADM1DigesterUnit(name="digester", model=adm1, volume=500.0, conditions={"T": 308.15}))
    plant.add_unit(IdealClarifier("dewatering", asm1, underflow_Q=10.0))
    feed = InfluentSeries.constant(asm1, Q=2000.0, T=288.15, XS=100.0, SS=50.0)
    plant.add_influent("feed", feed, to="carbon.in")
    plant.connect("carbon.out", "tank.in")
    plant.connect("tank.out", "split.in")
    plant.connect("split.waste", "digester", translator=ASM1toADM1(source_model=asm1, target_model=adm1))
    plant.connect("digester", "dewatering", translator=ADM1toASM1(source_model=adm1, target_model=asm1))
    plant.register_stream("effluent", "split.eff")
    plant.register_stream("wastage", "split.waste")
    plant.register_stream("disposal_sludge", "dewatering.underflow")
    sol = _held(plant)
    return plant, sol, evaluate_plant(plant, sol, settings=EvaluationSettings(indices=True, channels=()))


def test_a_digester_adds_its_methane_heating_and_the_bsm2_cost_index(digesting):
    """Heating ``HE = 24 h × (35 − 15) K × Q_w × ρ c_p / 86400 s`` for the
    wasted 5 % of 2002 m³/d; the dose's COD is its flow times its SS; the
    disposal sludge is pumped at 0.004 kWh/m³ beside the wastage's 0.05; and
    the OCI is BSM2's, which counts all three."""
    plant, sol, ev = digesting
    q_waste = 0.05 * 2002.0
    assert ev.digester["heating"] == pytest.approx(24.0 * 20.0 * q_waste * 1000.0 * 4.186 / 86400.0, rel=1e-12)
    assert ev.digester["methane"] == pytest.approx(digester_gas(plant, sol).methane_production(), rel=1e-12)
    assert ev.digester["methane"] > 0
    assert ev.dosing == {"carbon": pytest.approx(2.0 * 400000.0 * 1e-3, rel=1e-12)}
    assert ev.energy["pumping"] == pytest.approx(0.05 * q_waste + 0.004 * 10.0, rel=1e-12)
    disposal = sol.stream("disposal_sludge")
    production = float(np.asarray(derived_TSS(disposal.C, plant.units["tank"].model) * disposal.Q)[0]) * 1e-3
    assert ev.sludge["production"] == pytest.approx(production, rel=1e-12)
    e, he, ch4 = ev.energy, ev.digester["heating"], ev.digester["methane"]
    oci = (
        e["aeration"] + e["pumping"] + e["mixing"] + 3 * ev.sludge["production"]
        + 3 * ev.dosing["carbon"] - 6 * ch4 + max(0.0, he - 7 * ch4)
    )
    assert ev.indices["OCI"] == pytest.approx(oci, rel=1e-12)


def test_the_cost_prices_the_dosed_carbon_and_credits_the_methane(digesting):
    """With prices, the OPEX is the energy, the dose's 800 kg COD/d and the
    disposal sludge at their prices, less the digester's methane at its
    value: none of the flows the evaluation computed is left out."""
    plant, sol, ev = digesting
    factors = CostFactors(carbon_price=0.5, biogas_value=2.0)
    priced = evaluate_plant(plant, sol, settings=EvaluationSettings(channels=(), cost_factors=factors))
    assert priced.cost.carbon_cost == pytest.approx(800.0 * 0.5, rel=1e-12)
    assert priced.cost.biogas_credit == pytest.approx(ev.digester["methane"] * 2.0, rel=1e-12)
    assert priced.cost.biogas_credit > 0
    opex = (
        ev.energy["total"] * factors.energy_price
        + 400.0
        + ev.sludge["wasted"] * factors.sludge_disposal_price
        - ev.digester["methane"] * 2.0
    )
    assert priced.cost.opex_per_day == pytest.approx(opex, rel=1e-12)


def test_the_digester_temperature_sets_its_heating_from_the_feeds_own(digesting):
    """``HE = 24 h × (T_digester − T_feed) × Q_w × ρ c_p / 86400 s`` with the
    digester at 37 °C in place of 35; this plant's feed carries its 15 °C, so
    ``digester_feed_T_C`` (for a feed with none) changes nothing."""
    plant, sol, _ = digesting
    settings = EvaluationSettings(channels=(), digester_feed_T_C=10.0, digester_T_C=37.0)
    ev = evaluate_plant(plant, sol, settings=settings)
    q_waste = 0.05 * 2002.0
    assert ev.digester["heating"] == pytest.approx(24.0 * 22.0 * q_waste * 1000.0 * 4.186 / 86400.0, rel=1e-12)


def test_the_bod_of_a_kg_model_is_in_the_g_per_m3_its_label_says(digesting):
    """The digester's ADM1 stream is in kg COD/m³: its BOD channel is the
    model's BOD times 1000, labelled g/m³ as its COD is in g COD/m³, and so
    below that COD (it was read in kg under the g label, 1000 times low)."""
    plant, sol, _ = digesting
    params = plant.parameter_values()
    _, values, units = channel_series(plant, sol, params, "digester.effluent", ["COD", "BOD"])
    s = sol.stream("digester.effluent")
    in_kg = np.asarray(derived_BOD(s.C, s.model, params=plant._params_for_unit("digester", params)))
    assert (units["COD"], units["BOD"]) == ("g_COD/m³", "g/m³")
    np.testing.assert_allclose(values["BOD"], 1000.0 * in_kg, rtol=1e-12)
    assert np.all(values["BOD"] > 1.0)
    assert np.all(values["BOD"] < values["COD"])


def test_roles_given_replace_the_plants_and_are_checked(digesting):
    """Without the disposal role the wasted sludge is the production, as on
    BSM1, and nothing else is pumped; a role that is not one is refused."""
    plant, sol, ev = digesting
    roles = {"effluent": "split.eff", "wastage": "split.waste"}
    other = evaluate_plant(plant, sol, settings=EvaluationSettings(channels=(), roles=roles))
    assert other.roles == roles
    wasted = sol.stream("wastage")
    production = float(np.asarray(derived_TSS(wasted.C, plant.units["tank"].model) * wasted.Q)[0]) * 1e-3
    assert other.sludge["production"] == pytest.approx(production, rel=1e-12)
    assert other.energy["pumping"] == pytest.approx(0.05 * 0.05 * 2002.0, rel=1e-12)
    disposal_only = {"disposal_sludge": "dewatering.underflow"}
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(channels=(), roles=disposal_only))
    assert list(ev.sludge) == ["production", "wasted", "storage_change"]
    assert "sludge: name the streams 'wastage' and 'effluent' to report its age" in ev.notes
    with pytest.raises(ValueError, match=r"unknown evaluation roles \['sludge'\]"):
        evaluate_plant(plant, sol, settings=EvaluationSettings(roles={"sludge": "split.waste"}))


def test_without_a_digester_the_dose_is_reported_but_not_in_the_bsm1_index(asm1):
    """A dosed tank without a digester: its OCI is BSM1's, so the note says the
    dose is left out of it."""
    plant = Plant("dosed", time_unit="d")
    plant.add_unit(DosingUnit("carbon", Reagent.from_species(asm1, SS=400000.0), flow=2.0))
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", asm1, {"eff": 0.95, "waste": 0.05}))
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=2000.0, SS=50.0), to="carbon.in")
    plant.connect("carbon.out", "tank.in")
    plant.connect("tank.out", "split.in")
    plant.register_stream("effluent", "split.eff")
    plant.register_stream("wastage", "split.waste")
    ev = evaluate_plant(plant, _held(plant), settings=EvaluationSettings(indices=True, channels=()))
    assert ev.digester == {} and ev.dosing == {"carbon": pytest.approx(800.0, rel=1e-12)}
    e = ev.energy
    oci = e["aeration"] + e["pumping"] + e["mixing"] + 5 * ev.sludge["production"]
    assert ev.indices["OCI"] == pytest.approx(oci, rel=1e-12)
    assert ev.notes[-1] == "OCI: without a digester it is BSM1's, which does not count dosing"


def test_every_feed_and_every_dose_is_counted(asm1):
    """Two feeds of 2000 and 1000 m³/d and two doses of 400 kg COD/m³ at 2 and
    1 m³/d: the energy is per cubic metre of both feeds, and the dosed COD is
    ``400 × (2 + 1)`` kg/d."""
    plant = Plant("two of each", time_unit="d")
    carbon = Reagent.from_species(asm1, SS=400000.0)
    plant.add_unit(DosingUnit("first_dose", carbon, flow=2.0))
    plant.add_unit(DosingUnit("second_dose", carbon, flow=1.0))
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["a", "b"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=2000.0, SS=50.0), to="first_dose.in")
    plant.add_influent("side", InfluentSeries.constant(asm1, Q=1000.0, SS=50.0), to="second_dose.in")
    plant.connect("first_dose.out", "tank.a")
    plant.connect("second_dose.out", "tank.b")
    ev = evaluate_plant(plant, _held(plant), settings=EvaluationSettings(channels=()))
    assert ev.dosing["carbon"] == pytest.approx(1200.0, rel=1e-12)
    # An unaerated tank is mixed: 24 h x 0.005 kW/m3 x 1000 m3 = 120 kWh/d.
    assert ev.energy["per_m3"] == pytest.approx(120.0 / 3000.0, rel=1e-9)


def test_the_heating_brings_the_feed_to_the_digesters_own_temperature(digesting):
    """With the digester's ``T`` at 55 °C, ``HE = 24 h × (55 − 15) K × Q_w ×
    ρ c_p / 86400 s``, twice its 35 °C heating: the default target is the
    digester's temperature at the run's parameters, not a fixed 35 °C."""
    plant, sol, _ = digesting
    params = plant.default_parameters().at[plant.parameter_index("digester.T")].set(328.15)
    held = PlantSolution(t=sol.t, state=sol.state, plant=plant, params=params)
    ev = evaluate_plant(plant, held, settings=EvaluationSettings(channels=()))
    q_waste = 0.05 * 2002.0
    assert ev.digester["heating"] == pytest.approx(24.0 * 40.0 * q_waste * 1000.0 * 4.186 / 86400.0, rel=1e-12)


def test_a_digester_fed_other_than_by_one_unit_is_refused(asm1, adm1):
    plant = Plant("raw digester", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="digester", model=adm1, volume=500.0))
    to_adm1 = ASM1toADM1(source_model=asm1, target_model=adm1)
    plant.add_influent("sludge", InfluentSeries.constant(asm1, Q=100.0, XS=1000.0), to="digester", translator=to_adm1)
    with pytest.raises(ValueError, match="must be fed by one unit's outlet to evaluate its heating"):
        evaluate_plant(plant, _held(plant))


def test_an_aeration_system_gives_the_blowers_air_flow(held_bsm1):
    """BSM1's tanks 3 and 4 at kLa 240 /d and tank 5 at 84 /d, 1333 m³ each:
    the air flow is the sum of each tank's ``SOTR / (SOTE · o₂ per air)``."""
    plant, sol, _ = held_bsm1
    system = AerationSystem(depth=4.0)
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(channels=(), aeration_system=system))
    expected = sum(float(required_airflow(kla, 1333.0, system)) for kla in (240.0, 240.0, 84.0))
    assert ev.energy["air_flow"] == pytest.approx(expected, rel=1e-12)
    assert "air_flow" not in evaluate_plant(plant, sol, settings=EvaluationSettings(channels=())).energy


def test_a_dose_whose_model_has_no_cod_is_noted(simple_model):
    """The decay model's species are in mol/L, so its dose has no COD to count."""
    plant = Plant("dosed decay", time_unit="d")
    plant.add_unit(DosingUnit("dose", Reagent.from_species(simple_model, A=1.0), flow=1.0))
    plant.add_unit(CSTRUnit("tank", simple_model, 1.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, Q=10.0, A=1.0), to="dose.in")
    plant.connect("dose.out", "tank.in")
    ev = evaluate_plant(plant, _held(plant), settings=EvaluationSettings(channels=()))
    assert ev.dosing == {}
    assert "dosing: model 'simple_decay' has no species that carries COD." in ev.notes


def test_the_influent_and_the_dose_are_evaluated_once_over_many_save_times(asm1, monkeypatch):
    """The energy per cubic metre and the dosed carbon read the influent and the
    dose signal over the whole time grid at once, a fixed number of calls
    whatever the number of save times (a loop with one call per save time took
    minutes on a long run saved every 15 min). They are still the energy over
    the time-averaged interpolated influent flow and the time-averaged dose
    rebuilt at each saved state times the reagent's COD."""
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.metrics import derived_COD
    from tests.helpers import count_calls, dosed_tank_plant, held_solution

    plant, ts, Q, _ = dosed_tank_plant(asm1)
    counted = [count_calls(monkeypatch, InfluentSeries, "at"),
               count_calls(monkeypatch, CompiledPlant, "signals_at")]
    settings = EvaluationSettings(channels=())
    evaluate_plant(plant, held_solution(plant, 20), settings=settings)
    short = [len(calls) for calls in counted]
    for calls in counted:
        calls.clear()
    sol = held_solution(plant, 200)
    ev = evaluate_plant(plant, sol, settings=settings)
    assert [len(calls) for calls in counted] == short
    assert all(short)

    tn = np.asarray(sol.t_native)

    def mean(x):
        return float(np.trapezoid(x, tn) / (tn[-1] - tn[0]))

    assert ev.energy["per_m3"] == pytest.approx(
        ev.energy["total"] / mean(np.interp(tn, ts, Q)), rel=1e-12)
    params = plant.default_parameters()
    dose = plant.units["carbon"]
    dose_params = plant._params_for_unit("carbon", params)
    Q_dose = [float(dose.dose_flow(plant.signals_at(ti, row, params), dose_params))
              for ti, row in zip(tn, sol.state, strict=True)]
    cod = float(derived_COD(dose.reagent.composition, asm1))
    assert ev.dosing["carbon"] == pytest.approx(mean(np.asarray(Q_dose)) * cod * 1e-3, rel=1e-12)


def _clocked_plant(asm1, clock: str):
    """One CSTR and an ideal clarifier wasting its underflow, on the clock
    ``clock``: the influent is given in m3/d (the plant converts it), the
    underflow per the clock and the two saved times are a day apart, so the two
    clocks hold the same plant."""
    per_clock = {"d": 1.0, "h": 24.0}[clock]
    plant = Plant("one", time_unit=clock)
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(IdealClarifier(name="clar", model=asm1, underflow_Q=20.0 / per_clock))
    feed = InfluentSeries.constant(asm1, Q=1000.0, SS=60.0, XS=200.0, SNH=30.0, XB_H=50.0)
    plant.add_influent("feed", feed, to="tank.in")
    plant.connect("tank.out", "clar.inlet")
    plant.register_stream("effluent", "clar.overflow")
    plant.register_stream("wastage", "clar.underflow")
    tank = asm1.concentrations(
        {"XB_H": 2000.0, "XS": 500.0, "XI": 800.0, "SS": 5.0, "SNH": 2.0, "SNO": 8.0, "SO": 2.0}
    )
    y0 = plant.initial_state(overrides={"tank": tank})
    y1 = plant.initial_state(overrides={"tank": 1.2 * tank})
    return plant, PlantSolution(t=jnp.asarray([0.0, per_clock]), state=jnp.stack([y0, y1]), plant=plant, params=plant.default_parameters())


def test_sludge_and_eqi_are_per_day_on_an_hourly_plant(asm1):
    """The sludge production, SRT, HRT, F:M and EQI of a plant clocked in hours
    are those of the same plant in days; they were once per hour, labelled per
    day (SRT 24 'd', production and EQI 24 times too small)."""
    days, hours = (
        evaluate_plant(*_clocked_plant(asm1, clock), settings=EvaluationSettings(indices=True))
        for clock in ("d", "h")
    )
    assert days.sludge["SRT"] == pytest.approx(1.0, rel=1e-9)  # a day's worth of solids wasted
    for figure in ("production", "SRT", "HRT", "FM_COD", "MLSS"):
        assert hours.sludge[figure] == pytest.approx(days.sludge[figure], rel=1e-9), figure
    assert hours.indices["EQI"] == pytest.approx(days.indices["EQI"], rel=1e-9)
    assert hours.units()["sludge"]["SRT"] == "d"


def test_a_limit_on_a_stream_that_never_flows_is_noted_and_not_judged(held_bsm1):
    """An effluent that discharged nothing in the window (its flow held at 0)
    has no limit to meet or exceed (#2083): the result has no verdict, the
    plant is not non-compliant for it, and a note says why."""
    import dataclasses

    plant, sol, _ = held_bsm1
    effluent = sol.stream("effluent")
    dry = dataclasses.replace(effluent, Q=jnp.zeros_like(effluent.Q))
    limit = Limit("effluent", "TN", 1.0)
    ev = evaluate_streams(plant, sol.t, {"effluent": dry}, settings=EvaluationSettings(limits=(limit,)))
    (result,) = ev.compliance
    assert result.passed is None and result.value is None and ev.compliant
    assert "limit on effluent TN: the stream did not flow in the window, so nothing was discharged to judge" in ev.notes


def test_a_limit_whose_periods_hold_too_few_saves_is_noted(held_bsm1):
    """Saved every 6 h, each hourly period holds at most one save, so its mean
    is drawn between saves outside it: a note says how many and what to do
    (#2000). A period of 12 h holds three, and no note is made."""
    plant, sol, _ = held_bsm1
    effluent = {"effluent": sol.stream("effluent")}
    hourly, half_day = Limit("effluent", "TN", 100.0, period=1 / 24), Limit("effluent", "TN", 100.0, period=0.5)
    ev = evaluate_streams(plant, sol.t, effluent, settings=EvaluationSettings(limits=(hourly,)))
    assert (
        "limit on effluent TN: 24 of its 24 periods hold fewer than two saved times, so their "
        "means are drawn between saves outside them; save the solution at least twice a period"
    ) in ev.notes
    ev = evaluate_streams(plant, sol.t, effluent, settings=EvaluationSettings(limits=(half_day,)))
    assert not any("saved times" in note for note in ev.notes)


@pytest.fixture(scope="module")
def on_two_clocks(asm1):
    """One tank fed 40 m3/d, on a day and on an hour clock, held for two days."""
    out = {}
    for clock, per_day in (("d", 1.0), ("h", 24.0)):
        plant = Plant("p", time_unit=clock)
        plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}))
        plant.add_influent("feed", InfluentSeries.constant(asm1, Q=40.0), to="tank.in")
        plant.effluent_endpoint = "tank.out"
        out[clock] = plant, _held(plant, np.linspace(0.0, 2.0 * per_day, 9)), per_day
    return out


@pytest.mark.parametrize("period", [None, 1.0])
def test_a_load_and_its_limit_are_per_day_on_any_clock(on_two_clocks, asm1, period):
    """An hourly plant's load was per hour, so a limit of 20 kg/d was met at 38.6."""
    C = dict(zip(asm1.species, map(float, asm1.default_concentrations()), strict=True))
    cod = 40.0 * sum(C[s] for s in ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP")) * 1e-3
    summed = 40.0 * 0.65 * (C["SS"] + C["XS"]) * 1e-3
    for plant, solution, per_day in on_two_clocks.values():
        own = None if period is None else period * per_day  # a period is on the clock
        limits = tuple(Limit("tank.out", channel, 5.0, basis="load", period=own)
                       for channel in ("COD", "mine = 0.65*[SS] + 0.65*[XS]"))
        settings = EvaluationSettings(channels=("COD", "mine = 0.65*[SS] + 0.65*[XS]"), limits=limits)
        ev = evaluate_plant(plant, solution, settings=settings)
        for name, right in (("COD", cod), ("mine", summed)):
            assert ev.effluent[name]["load"] == pytest.approx(right, rel=1e-12)
            assert ev.effluent[name]["load_unit"] == "kg_COD/d"
        assert [r.value for r in ev.compliance] == [pytest.approx(cod), pytest.approx(summed)]
        assert [r.passed for r in ev.compliance] == [False, False]
        assert {r.unit for r in ev.compliance} == {"kg_COD/d"}
        assert {r.periods for r in ev.compliance} == {1 if period is None else 2}
        noted = [n for n in ev.notes if n.startswith("limits: a load limit is read per day")]
        assert len(noted) == (per_day != 1.0)


@pytest.mark.parametrize("clock, per_day", [("d", 1.0), ("h", 24.0)])
@pytest.mark.parametrize("unit, scale", [("g/m3", 1.0), ("mg/L", 1.0), ("g/L", 1e-3)])
def test_a_load_does_not_depend_on_the_volume_a_unit_is_per(tmp_path, clock, per_day, unit, scale):
    """A load of a species in mg/L had no unit and was per the plant's clock, and
    a limit on it was refused as no concentration."""
    path = tmp_path / "tracer.yaml"
    path.write_text(f"""model: {{name: tracer, version: "1.0", description: x}}
species: [{{name: A, units: {unit}, default_concentration: {30.0 * scale}, description: x}}]
parameters: {{k: {{value: 1.0, units: 1/d}}}}
reactions:
  - {{name: r, description: x, rate: "k * [A]", stoichiometry: {{A: -1}}}}
""")
    model = aquakin.load_model_from_file(path)
    plant = Plant("one", time_unit=clock)
    plant.add_unit(CSTRUnit("tank", model, 100.0, ["in"]))
    plant.add_influent("feed", model.influent({}, Q=2000.0), to="tank.in")
    plant.register_stream("effluent", "tank.out")
    limits = (Limit("effluent", "A", 50.0, basis="load"),)
    ev = evaluate_plant(plant, _held(plant), settings=EvaluationSettings(channels=("A",), limits=limits))
    assert ev.effluent["A"]["load"] == pytest.approx(60.0)  # 2000 m3/d of 30 g/m3
    assert ev.effluent["A"]["load_unit"] == ev.compliance[0].unit == "kg/d"
    assert not ev.compliance[0].passed


def test_a_sum_of_different_units_has_no_load(on_two_clocks):
    plant, solution, _ = on_two_clocks["h"]
    limit = Limit("tank.out", "both = [SS] + [SO]", 1.0, basis="load")
    with pytest.raises(ValueError, match="a load limit needs a concentration; both is in ''"):
        evaluate_plant(plant, solution, settings=EvaluationSettings(limits=(limit,)))
