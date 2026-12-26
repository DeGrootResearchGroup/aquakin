"""A plant's figures count every one of its anaerobic digesters.

Each total is checked against the same digesters evaluated one to a plant, so
an error the sum shares with itself would show. The solutions hold one state
over time, so every figure is that state's value.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, HeadspaceDigesterUnit, InfluentSeries, MBRUnit, MixerUnit, Plant
from aquakin.plant.biogas import is_digester
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.errors import NoDigesterError, UnknownUnitError, WiringError
from aquakin.plant.metrics import heating_energy
from aquakin.plant.performance import EvaluationSettings, evaluate_plant
from aquakin.plant.results import PlantSolution
from aquakin.plant.sbr import SBRPhase, SBRUnit
from aquakin.plant.settling import InterfaceSettling
from aquakin.study.evaluation import evaluation_figures
from tests.validation.bsm2_digester_reference import INFLUENT, Q_FEED, REFERENCE_SS, T_OP, V_LIQ

T = jnp.array([0.0, 1.0])
TANK = 1000.0  # m3, the unaerated activated-sludge tank of every plant here


def _adm1_state(adm1):
    C = np.asarray(adm1.default_concentrations()).copy()
    for name, value in REFERENCE_SS.items():
        C[adm1.species_index[name]] = value
    return jnp.asarray(C)


def _headspace_state(unit, core):
    """The core's default liquid under 0.7 bar of CH4 and 0.5 bar of CO2."""
    per_bar = 1e5 / (8.314 * 308.15)  # mol/m3
    held = {"CH4": 0.7 * per_bar * 64.0, "CO2": 0.5 * per_bar * 12.0}
    gas = [held.get(g.gas, 0.0) for g in unit._gases]
    return jnp.concatenate([core.default_concentrations(), jnp.asarray(gas)])


@pytest.fixture(scope="module")
def kinds(adm1, plantwide_core):
    """name -> (digester, its feed's model, flow and concentrations, its held state)."""
    core_feed = {"SF": 300.0, "SNH4": 40.0, "XS": 22000.0}

    def adm(name, volume, T_K):
        return ADM1DigesterUnit(name, adm1, volume, conditions={"T": T_K})

    def headspace(name):
        return HeadspaceDigesterUnit(name, plantwide_core, 2000.0, 200.0, conditions={"T": 311.15, "pH": 7.1})

    return {
        "warm": (lambda: adm("warm", V_LIQ, T_OP), adm1, Q_FEED, INFLUENT, _adm1_state(adm1)),
        "hot": (lambda: adm("hot", 1700.0, 328.15), adm1, Q_FEED / 3, INFLUENT, _adm1_state(adm1)),
        "core": (
            lambda: headspace("core"), plantwide_core, 100.0, core_feed,
            _headspace_state(headspace("core"), plantwide_core),
        ),
    }  # fmt: skip


def _trains(asm1, kinds, names):
    """A plant with one fed digester per name, and an unaerated tank."""
    plant, states = Plant("trains", time_unit="d"), {}
    for name in names:
        make, model, flow, feed, states[name] = kinds[name]
        plant.add_unit(make())
        plant.add_unit(MixerUnit(f"{name}_feed", ["in"], model))
        plant.add_influent(f"{name}_sludge", InfluentSeries.constant(model, Q=flow, **feed), to=f"{name}_feed.in")
        plant.connect(f"{name}_feed.out", name)
    _add_tank(plant, asm1)
    return plant, _held(plant, states)


def _digesters(plant):
    return [name for name in plant.list_units() if is_digester(plant.units[name])]


def _add_tank(plant, asm1):
    plant.add_unit(CSTRUnit("tank", asm1, TANK, ["in"], conditions={"T": 293.15}))
    plant.add_influent("sewage", InfluentSeries.constant(asm1, Q=2000.0, SNH=30.0), to="tank.in")
    plant.register_stream("effluent", "tank.out")


def _held(plant, states):
    state = plant.initial_state(overrides=states)
    return PlantSolution(t=T, state=jnp.tile(state, (2, 1)), plant=plant, params=plant.default_parameters())


@pytest.mark.parametrize("names", [("warm", "hot"), ("warm", "core"), ("warm", "hot", "core")], ids="+".join)
def test_a_plants_figures_are_the_sum_of_its_digesters_alone(asm1, kinds, names):
    """Two temperatures, and an ADM1 digester beside one with its own headspace,
    each in both orders."""
    alone = {}
    for name in names:
        plant, sol = _trains(asm1, kinds, [name])
        ev = evaluate_plant(plant, sol)
        biogas = plant.mass_balance(sol).gas_detail["biogas_COD"]
        # Less the tank's share, 24 h x 0.005 kW/m3 of its volume.
        alone[name] = (ev.digester["methane"], ev.digester["heating"], ev.energy["mixing"] - 0.12 * TANK, biogas)
        assert all(figure > 0.0 for figure in alone[name])
    expected = np.sum(list(alone.values()), axis=0)
    for order in (names, names[::-1]):
        plant, sol = _trains(asm1, kinds, order)
        assert _digesters(plant) == list(order)
        ev = evaluate_plant(plant, sol)
        biogas = plant.mass_balance(sol).gas_detail["biogas_COD"]
        got = (ev.digester["methane"], ev.digester["heating"], ev.energy["mixing"] - 0.12 * TANK, biogas)
        np.testing.assert_allclose(got, expected, rtol=1e-9)
        # What a study saves, which the editor and the assistant read.
        figures = evaluation_figures(ev)[0]
        assert (figures["digester.methane"], figures["digester.heating"]) == got[:2]
        # One digester's biogas is the one it gives alone.
        for name in names:
            one = plant.digester_gas(sol, digester=name).methane_production()
            assert one == pytest.approx(alone[name][0], rel=1e-9)


def test_the_biogas_of_one_of_several_digesters_needs_its_name(asm1, kinds):
    plant, sol = _trains(asm1, kinds, ["warm", "hot"])
    with pytest.raises(WiringError, match=r"several digesters, \['warm', 'hot'\]: name one"):
        plant.digester_gas(sol)
    with pytest.raises(WiringError, match=r"unit 'tank' is not a digester; the plant's are \['warm', 'hot'\]"):
        plant.digester_gas(sol, digester="tank")
    with pytest.raises(UnknownUnitError, match=r"no unit 'dig' in plant 'trains'"):
        plant.digester_gas(sol, digester="dig")
    empty = Plant("tank", time_unit="d")
    _add_tank(empty, asm1)
    with pytest.raises(NoDigesterError, match="no anaerobic digester"):
        empty.digester_gas(None, digester="tank")
    alone, sol = _trains(asm1, kinds, ["warm"])
    unnamed = alone.digester_gas(sol)
    np.testing.assert_array_equal(unnamed.ch4, alone.digester_gas(sol, digester="warm").ch4)


def _series(adm1, asm1, *, extra_feed=False, T_K=None):
    """A digester at 55 °C feeding one at 35 °C through a mixer."""
    plant = Plant("series", time_unit="d")
    feed = InfluentSeries.constant(adm1, Q=Q_FEED, T=T_K, **INFLUENT)
    plant.add_unit(MixerUnit("blend", ["in"], adm1))
    plant.add_unit(ADM1DigesterUnit("first", adm1, 1700.0, conditions={"T": 328.15}))
    plant.add_unit(MixerUnit("between", ["in", "extra"] if extra_feed else ["in"], adm1))
    plant.add_unit(ADM1DigesterUnit("second", adm1, V_LIQ, conditions={"T": 308.15}))
    plant.add_influent("sludge", feed, to="blend.in")
    plant.connect("blend.out", "first")
    plant.connect("first.effluent", "between.in")
    if extra_feed:
        plant.add_influent("other", InfluentSeries.constant(adm1, Q=10.0, **INFLUENT), to="between.extra")
    plant.connect("between.out", "second")
    _add_tank(plant, asm1)
    return plant, _held(plant, {"first": _adm1_state(adm1), "second": _adm1_state(adm1)})


def _heat(Q, feed_C, to_C):
    return heating_energy(T, jnp.full(2, Q), feed_C, T_target_C=to_C)


def test_a_digester_fed_by_another_is_fed_at_its_temperature(adm1, asm1):
    """Streams without a temperature took every feed at 15 °C, so the second
    digester's warm feed would be heated again. The evaluation says what it took."""
    plant, sol = _series(adm1, asm1)
    ev = evaluate_plant(plant, sol)
    # The second is cooler than its feed: it needs no heating, and credits none.
    assert ev.digester["heating"] == pytest.approx(_heat(Q_FEED, 15.0, 55.0), rel=1e-9)
    note = (
        "digester heating: no stream temperature for the feed of 'second'; taken as the "
        "55 °C of the digester 'first', whose effluent it is"
    )
    assert [n for n in ev.notes if n.startswith("digester heating")] == [note]
    # Both heated to 40 °C: the second needs nothing.
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(digester_T_C=40.0))
    assert ev.digester["heating"] == pytest.approx(_heat(Q_FEED, 15.0, 40.0), rel=1e-9)


def test_a_digester_cooler_than_its_feed_needs_no_heating(adm1, asm1, kinds):
    """It was credited with the heat the feed gives off. A feed that is warmer
    part of the time needs heat only for the rest."""
    plant, sol = _trains(asm1, kinds, ["warm"])
    settings = EvaluationSettings(digester_feed_T_C=60.0)
    assert evaluate_plant(plant, sol, settings=settings).digester["heating"] == 0.0
    t = jnp.array([0.0, 1.0, 1.0, 2.0])
    feed = jnp.array([15.0, 15.0, 55.0, 55.0])
    half = heating_energy(t, jnp.full(4, 100.0), feed, T_target_C=35.0)
    assert half == pytest.approx(0.5 * 24.0 * 20.0 * 100.0 * 1000.0 * 4.186 / 86400.0, rel=1e-12)


def test_a_stream_temperature_or_a_mixed_feed_is_read_as_it_is(adm1, asm1):
    """Streams that carry a temperature give the second feed's; a feed mixed
    with another source has none to take, and is at the setting's."""
    plant, sol = _series(adm1, asm1, T_K=288.15)
    ev = evaluate_plant(plant, sol)
    assert ev.digester["heating"] == pytest.approx(_heat(Q_FEED, 15.0, 55.0), rel=1e-9)
    assert not any(n.startswith("digester heating") for n in ev.notes)
    plant, sol = _series(adm1, asm1, extra_feed=True)
    ev = evaluate_plant(plant, sol)
    expected = _heat(Q_FEED, 15.0, 55.0) + _heat(Q_FEED + 10.0, 15.0, 35.0)
    assert ev.digester["heating"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("make", [CSTRUnit, MBRUnit])
def test_a_reactor_that_is_a_digester_is_mixed_once(adm1, asm1, make):
    """A plain tank or an MBR running ADM1 is a digester and one of the plant's
    reactors, and had its volume counted as both."""
    plant = Plant("tank digester", time_unit="d")
    ports = {"input_port_names": ["inlet"]} if make is CSTRUnit else {"input_port": "inlet"}
    plant.add_unit(make("dig", adm1, V_LIQ, conditions={"T": T_OP}, **ports))
    plant.add_unit(MixerUnit("feed", ["in"], adm1))
    plant.add_influent("sludge", InfluentSeries.constant(adm1, Q=Q_FEED, **INFLUENT), to="feed.in")
    plant.connect("feed.out", "dig.inlet")
    _add_tank(plant, asm1)
    assert _digesters(plant) == ["dig"]
    overrides = {"dig": _adm1_state(adm1)} if make is CSTRUnit else {}
    ev = evaluate_plant(plant, _held(plant, overrides))
    # As an ADM1DigesterUnit of that volume: 24 h x 0.005 kW/m3.
    assert ev.energy["mixing"] == pytest.approx(0.12 * (V_LIQ + TANK), rel=1e-12)


def test_an_sbr_digester_adds_no_fixed_volume(adm1, asm1, kinds):
    """An SBR's volume varies, so its mixing is its phases'. Alone or first it
    was an error to the mixing energy."""
    from aquakin.plant.performance import _digester_volume

    phases = [SBRPhase("fill", 0.5, feed=True), SBRPhase("decant", 0.5, decant=True)]
    settling = InterfaceSettling(400.0, 200.0)
    batch = SBRUnit(
        "batch", adm1, phases, 500.0, None, 100.0, settling, feed="continuous", conditions={"T": T_OP}
    )
    alone = Plant("alone", time_unit="d")
    alone.add_unit(batch)
    assert _digesters(alone) == ["batch"]
    assert _digester_volume(alone, alone.default_parameters()) == 0.0
    plant, _ = _trains(asm1, kinds, ["warm"])
    plant.add_unit(batch)
    assert _digesters(plant) == ["warm", "batch"]
    assert _digester_volume(plant, plant.default_parameters()) == V_LIQ
