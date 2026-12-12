"""BSM1's default closed loop (``build_bsm1_closed_loop``): the wiring, the
benchmark's controller settings, the options and the spec.

The published steady state the loop reaches is checked in
``tests/validation/test_bsm1_closed_loop.py``; these tests build the plant on
the ideal clarifier and evaluate it without a solve.
"""

import numpy as np
import pytest

from aquakin.plant import Aeration, Plant
from aquakin.plant.bsm import bsm1_do_aeration, build_bsm1_closed_loop
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.mixer import SetpointSplitter


@pytest.fixture(scope="module")
def loop(asm1):
    plant = build_bsm1_closed_loop(asm1, use_takacs=False)
    feed = asm1.influent({"SS": 69.5, "SNH": 31.56, "SALK": 7.0}, Q=BSM1_Q_AVG)
    plant.add_influent("feed", feed, to=plant.influent_endpoint)
    return plant


def _value(plant, name):
    return float(plant.parameter_values()[plant.parameter_index(name)])


def test_the_loops_carry_the_benchmark_settings(loop):
    """The two controllers' parameters are BSM1's (report section 5 and the
    reference implementation's offsets), the pump follows the nitrate loop's
    signal and the nitrate is sensed in tank 2."""
    expected = {
        "nitrate_control.setpoint": 1.0,
        "nitrate_control.Kp": 10000.0,
        "nitrate_control.Ti": 0.025,
        "nitrate_control.Tt": 0.015,
        "nitrate_control.offset": 18500.0,
        "tank5_aeration.setpoint": 2.0,
        "tank5_aeration.Kp": 25.0,
        "tank5_aeration.Ti": 0.002,
        "tank5_aeration.Tt": 0.001,
        "tank5_aeration.offset": 144.0,
    }
    assert {name: _value(loop, name) for name in expected} == expected
    nitrate = loop.units["nitrate_control"]
    assert (nitrate.measured_species, nitrate.out_min, nitrate.out_max) == ("SNO", 0.0, 92230.0)
    split = loop.units["tank5_split"]
    assert isinstance(split, SetpointSplitter)
    assert (split.output_port_flows, split.flow_signals) == ({}, {"internal_recycle": "bsm1_Qa"})
    assert ("tank2", "out", "nitrate_control", "measured") in {
        (c.from_unit, c.from_port, c.to_unit, c.to_port) for c in loop.connections
    }
    assert loop.units["tank5"].aeration.kla_max == 360.0


def test_the_pump_flows_what_the_nitrate_controller_says(loop):
    """At the start the integral is zero, so the recycle is the clipped
    proportional law ``offset + Kp (setpoint - SNO2)``: tank 2 starts above the
    default setpoint (flow 0); a setpoint 1 g/m³ above its nitrate gives
    ``18500 + 10000``."""
    y = loop.initial_state()
    sno2 = float(loop.states_by_unit(y)["tank2"][loop.units["tank2"].model.species_index["SNO"]])
    params = loop.parameter_values()
    expected_default = min(max(18500.0 + 10000.0 * (1.0 - sno2), 0.0), 92230.0)
    raised = params.at[loop.parameter_index("nitrate_control.setpoint")].set(sno2 + 1.0)
    for p, flow in ((params, expected_default), (raised, 28500.0)):
        assert float(loop.signals_at(0.0, y, p)["bsm1_Qa"]) == pytest.approx(flow, rel=1e-12)
        streams = loop.outputs_at(0.0, y, p)
        assert float(streams[("tank5_split", "internal_recycle")].Q) == pytest.approx(
            flow, rel=1e-12
        )
        # The splitter conserves flow: what is not recycled goes to the clarifier.
        inflow = float(streams[("tank5", "out")].Q)
        assert float(streams[("tank5_split", "to_clarifier")].Q) == pytest.approx(
            inflow - flow, rel=1e-12
        )


def test_bsm1_do_aeration_takes_overrides():
    """The defaults are the benchmark's; an override replaces only its own field."""
    default = bsm1_do_aeration()
    settings = ("do_setpoint", "do_sat", "Kp", "Ti", "Tt", "kla_offset", "kla_max")
    assert [getattr(default, s) for s in settings] == [2.0, 8.0, 25.0, 0.002, 0.001, 144.0, 360.0]
    changed = bsm1_do_aeration(do_setpoint=1.5, species="SO2")
    assert (changed.do_setpoint, changed.species, changed.Kp) == (1.5, "SO2", 25.0)


def test_a_given_tank5_aeration_replaces_the_default_loop(asm1):
    """``aeration={"tank5": ...}`` wins over the default DO loop, and the
    other tanks' entries are kept."""
    plant = build_bsm1_closed_loop(
        asm1,
        use_takacs=False,
        aeration={"tank5": bsm1_do_aeration(do_setpoint=1.5), "tank4": Aeration(kla=120.0)},
    )
    assert _value(plant, "tank5_aeration.setpoint") == 1.5
    assert _value(plant, "tank4.kla") == 120.0


def test_the_options_are_build_bsm1s(asm1):
    with pytest.raises(TypeError, match="unexpected keyword argument 'qa'"):
        build_bsm1_closed_loop(asm1, qa=1.0)
    with pytest.raises(ValueError, match="measured species 'SNO3' not in model"):
        build_bsm1_closed_loop(asm1, nitrate_species="SNO3", use_takacs=False)


def test_the_closed_loop_round_trips_its_spec(loop):
    """Written and read back, the plant has the same spec and the same RHS."""
    spec = loop.to_spec()
    assert spec["units"]["tank5_split"]["flow_signals"] == {"internal_recycle": "bsm1_Qa"}
    again = Plant.from_spec(spec)
    assert again.to_spec() == spec
    y = loop.initial_state()
    np.testing.assert_array_equal(np.asarray(again.derivative(y)), np.asarray(loop.derivative(y)))


@pytest.fixture(scope="module")
def nox_loop(asm3_2step_n2o_nhx):
    """The closed loop on a model that splits nitrite from nitrate, its nitrate
    loop holding NOx as BSM1's holds ASM1's ``SNO``."""
    m = asm3_2step_n2o_nhx
    plant = build_bsm1_closed_loop(m, nitrate_species="NOx", use_takacs=False,
                                   aeration={"tank3": Aeration(kla=240.0, species="SO2"),
                                             "tank4": Aeration(kla=240.0, species="SO2"),
                                             "tank5": bsm1_do_aeration(species="SO2")})
    feed = m.influent({"SS": 69.5, "SNH4": 31.56, "SALK": 7.0}, Q=BSM1_Q_AVG)
    plant.add_influent("feed", feed, to=plant.influent_endpoint)
    return plant


def test_the_nitrate_loop_holds_nitrite_plus_nitrate(nox_loop):
    """The pump flows ``offset + Kp (setpoint - NOx)`` with NOx tank 2's
    ``SNO2 + SNO3``: a setpoint 1 g/m³ above that sum gives ``18500 + 10000``,
    which a loop on nitrate alone would not."""
    m = nox_loop.units["tank2"].model
    y = nox_loop.initial_state()
    tank2 = nox_loop.states_by_unit(y)["tank2"]
    nox = float(tank2[m.species_index["SNO2"]] + tank2[m.species_index["SNO3"]])
    assert float(tank2[m.species_index["SNO2"]]) > 0.0
    params = nox_loop.parameter_values()
    raised = params.at[nox_loop.parameter_index("nitrate_control.setpoint")].set(nox + 1.0)
    assert float(nox_loop.signals_at(0.0, y, raised)["bsm1_Qa"]) == pytest.approx(28500.0, rel=1e-9)
    assert nox_loop.units["nitrate_control"].species_read("measured") == {"SNO2", "SNO3"}


def test_the_nox_loop_round_trips_its_spec(nox_loop):
    """The channel is written as the loop's measured species and read back to
    the same plant."""
    spec = nox_loop.to_spec()
    again = Plant.from_spec(spec)
    assert again.units["nitrate_control"].measured_species == "NOx"
    assert again.to_spec() == spec
    y = nox_loop.initial_state()
    np.testing.assert_array_equal(np.asarray(again.derivative(y)), np.asarray(nox_loop.derivative(y)))
