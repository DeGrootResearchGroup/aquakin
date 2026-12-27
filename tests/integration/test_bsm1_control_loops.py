"""BSM1's default closed loop (``build_bsm1_closed_loop``): the wiring, the
benchmark's controller settings, the options and the spec.

The published steady state the loop reaches is checked in
``tests/validation/test_bsm1_closed_loop.py``; these tests build the plant on
the ideal clarifier and evaluate it without a solve.
"""

import math

import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, NoiseRecord, Plant
from aquakin.plant.bsm import bsm1_do_aeration, build_bsm1, build_bsm1_closed_loop
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG, _loop_nitrate
from aquakin.plant.mixer import SetpointSplitter


def _fed(asm1, plant):
    feed = asm1.influent({"SS": 69.5, "SNH": 31.56, "SALK": 7.0}, Q=BSM1_Q_AVG)
    plant.add_influent("feed", feed, to=plant.influent_endpoint)
    return plant


@pytest.fixture(scope="module")
def loop(asm1):
    return _fed(asm1, build_bsm1_closed_loop(asm1, use_takacs=False))


@pytest.fixture(scope="module")
def instrumented(asm1):
    """The closed loop with the benchmark's sensors and actuator."""
    return _fed(asm1, build_bsm1_closed_loop(asm1, use_takacs=False, sensors="benchmark"))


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


@pytest.mark.parametrize("name, held", [
    ("asm1", "SNO"), ("asm1_ammonia_limitation", "SNO"), ("asm3", "SNOX"),
    ("asmn_n2o", "NOx"), ("asm3_2step_n2o_nhx", "NOx"),
])
def test_the_loop_holds_the_models_nitrate_plus_nitrite_by_default(name, held):
    """``SNO`` is nitric oxide in ``asmn_n2o``, so the name alone cannot choose."""
    model = aquakin.load_model(name)
    oxygen = next(s for s in ("SO", "SO2") if s in model.species_index)
    air = {f"tank{i}": Aeration(kla=240.0, species=oxygen) for i in (3, 4)}
    air["tank5"] = bsm1_do_aeration(species=oxygen)
    plant = build_bsm1_closed_loop(model, aeration=air, use_takacs=False)
    assert plant.units["nitrate_control"].measured_species == held
    y = plant.initial_state()
    tank2 = plant.named_state(y)["tank2"]
    nox = sum(v for s, v in tank2.items() if s in {"SNO3", "SNO2", "SNOX"} or s == held)
    raised = plant.parameter_values({"nitrate_control.setpoint": nox + 1.0})
    assert float(plant.signals_at(0.0, y, raised)["bsm1_Qa"]) == pytest.approx(28500.0, rel=1e-9)


@pytest.mark.parametrize("sensors", ["ideal", "benchmark"])
def test_the_default_on_asm1_is_the_loop_on_sno(asm1, sensors):
    named, default = (
        _fed(asm1, build_bsm1_closed_loop(asm1, sensors=sensors, **given))
        for given in ({"nitrate_species": "SNO"}, {})
    )
    assert default.to_spec() == named.to_spec()
    y = named.initial_state()
    np.testing.assert_array_equal(np.asarray(default.derivative(y)), np.asarray(named.derivative(y)))


def test_a_bsm1_built_without_a_model_runs_asm1():
    for build in (build_bsm1, build_bsm1_closed_loop):
        assert build(use_takacs=False).units["tank1"].model.name == "asm1"


def test_a_nitrogen_gas_is_refused_as_the_nitrate(asmn_n2o):
    message = r"nitrate_species='SNO': in model 'asmn_n2o' that is a nitrogen gas .*Nitric oxide.*'NOx'"
    with pytest.raises(ValueError, match=message):
        build_bsm1_closed_loop(asmn_n2o, nitrate_species="SNO", use_takacs=False)


def variant(request, tmp_path, name, *edits):
    """The shipped model ``name`` with each ``(old, new)`` replaced in its file."""
    text = (request.config.rootpath / f"aquakin/models/{name}.yaml").read_text()
    for old, new in (*edits, (f"name: {name}", "name: variant")):
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / "variant.yaml"
    path.write_text(text)
    return aquakin.load_model_from_file(path)


@pytest.mark.filterwarnings("ignore:species .* declare no nitrogen_form")  # the case tested
def test_a_model_that_does_not_say_which_is_nitrate_must_be_told(request, tmp_path):
    """``SNO`` stands in only where the model does not declare it a gas."""
    undeclared = ", nitrogen_form: oxidized", ""
    gas = variant(request, tmp_path, "asmn_n2o", undeclared)
    with pytest.raises(ValueError, match=r"does not say which species is its nitrate.*nitrate_species="):
        build_bsm1_closed_loop(gas, use_takacs=False)
    named = build_bsm1_closed_loop(gas, nitrate_species="SNO3", use_takacs=False)
    assert named.units["nitrate_control"].measured_species == "SNO3"
    unnamed = variant(request, tmp_path, "asm3", undeclared)  # its nitrate is SNOX
    with pytest.raises(ValueError, match=r"does not say which species is its nitrate"):
        _loop_nitrate(unnamed, None)
    assert _loop_nitrate(variant(request, tmp_path, "asm1", undeclared), None) == "SNO"


def test_a_model_without_a_composition_table_must_be_told(simple_model):
    with pytest.raises(ValueError, match="does not say which species is its nitrate"):
        _loop_nitrate(simple_model, None)
    assert _loop_nitrate(simple_model, "A") == "A"


def test_the_nox_loop_round_trips_its_spec(nox_loop):
    """The channel is written as the loop's measured species and read back to
    the same plant."""
    spec = nox_loop.to_spec()
    again = Plant.from_spec(spec)
    assert again.units["nitrate_control"].measured_species == "NOx"
    assert again.to_spec() == spec
    y = nox_loop.initial_state()
    np.testing.assert_array_equal(np.asarray(again.derivative(y)), np.asarray(nox_loop.derivative(y)))


# --- the benchmark's sensors and actuator --------------------------------------


def _erlang(t, order, tau):
    """The response of ``order`` first-order lags of ``tau`` to a unit step."""
    s = t / tau
    return 1.0 - math.exp(-s) * sum(s**k / math.factorial(k) for k in range(order))


def _ninety_percent_point(order):
    """Where ``order`` lags of unit time constant reach 90 % of a step (bisection)."""
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _erlang(mid, order, 1.0) < 0.9 else (lo, mid)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize(
    ("unit", "order", "t90_minutes", "ratio", "bounds"),
    [
        ("do_sensor", 2, 1.0, 3.89, (0.0, 10.0)),
        ("nitrate_sensor", 8, 10.0, 11.7724, (0.0, 20.0)),
        ("kla5_actuator", 2, 4.0, 3.89, (0.0, 360.0)),
    ],
)
def test_each_instrument_reaches_90_percent_of_a_step_at_its_t90(
    instrumented, unit, order, t90_minutes, ratio, bounds
):
    """The BSM1 report's classes: ``order`` lags of ``tau = T90 / ratio``, the
    benchmark's ratio, with the class's range. The ratio is where the step
    response (the Erlang function) reaches 90 %: the exact points are 3.8897
    for two lags and 11.7709 for eight, which the benchmark's rounded 3.89 and
    11.7724 match to 2e-4."""
    sensor = instrumented.units[unit]
    assert (sensor.order, sensor.out_min, sensor.out_max) == (order, *bounds)
    assert t90_minutes / 1440.0 / sensor.tau == pytest.approx(ratio, rel=1e-12)
    assert ratio == pytest.approx(_ninety_percent_point(order), rel=2e-4)
    assert _value(instrumented, f"{unit}.tau") == sensor.tau


def test_the_benchmark_loops_read_the_sensors_through_the_actuator(instrumented):
    """The controllers read the sensors' signals, tank 5 the actuator's, and the
    controllers keep the benchmark's settings and their names."""
    units = instrumented.units
    assert units["tank5_aeration"].measured_signal == units["do_sensor"].signal_name
    assert units["nitrate_control"].measured_signal == units["nitrate_sensor"].signal_name
    assert units["kla5_actuator"].measured_signal == units["tank5_aeration"].signal_name
    aeration = units["tank5"].aeration
    assert aeration.kla_signal == units["kla5_actuator"].signal_name
    assert (aeration.do_setpoint, aeration.controller, aeration.do_sat) == (None, None, 8.0)
    assert (units["do_sensor"].measured, units["nitrate_sensor"].measured) == ("SO", "SNO")
    taps = {(c.from_unit, c.to_unit) for c in instrumented.connections}
    assert {("tank5", "do_sensor"), ("tank2", "nitrate_sensor")} <= taps
    assert _value(instrumented, "tank5_aeration.Kp") == 25.0
    assert _value(instrumented, "nitrate_control.offset") == 18500.0


def test_settled_instruments_leave_the_ideal_loops_rates_unchanged(loop, instrumented):
    """With each lag at what it measures (the sensors at SO5 and SNO2, the actuator
    at the DO controller's command), every process unit's derivative and the
    recycle are the ideal plant's, bit for bit: the instruments change how the
    loops move, not where they settle."""
    y = loop.initial_state()
    # Tanks of different contents, so a sensor on the wrong tank reads something else.
    y = y * (1.0 + 0.05 * (np.arange(y.size) % 11))
    ideal = loop.states_by_unit(y)
    index = loop.units["tank1"].model.species_index
    assert float(ideal["tank4"][index["SO"]]) != float(ideal["tank5"][index["SO"]])
    command = float(loop.signals_at(0.0, y)["_aer_tank5_kla"])
    lags = {
        "do_sensor": np.full(2, float(ideal["tank5"][index["SO"]])),
        "nitrate_sensor": np.full(8, float(ideal["tank2"][index["SNO"]])),
        "kla5_actuator": np.full(2, command),
    }
    y_inst = instrumented.initial_state(overrides={**ideal, **lags})
    signals = instrumented.signals_at(0.0, y_inst)
    assert float(signals["bsm1_kla5"]) == command
    assert float(signals["bsm1_Qa"]) == float(loop.signals_at(0.0, y)["bsm1_Qa"])
    d_ideal = loop.states_by_unit(loop.derivative(y))
    d_inst = instrumented.states_by_unit(instrumented.derivative(y_inst))
    for unit in ideal:
        np.testing.assert_array_equal(np.asarray(d_inst[unit]), np.asarray(d_ideal[unit]), err_msg=unit)
    for unit in lags:
        np.testing.assert_array_equal(np.asarray(d_inst[unit]), 0.0, err_msg=unit)


def test_the_benchmark_noise_is_scaled_to_each_sensors_range(asm1):
    """Unit-variance noise becomes 2.5 % of the range: 0.25 g/m³ for DO, 0.5 g N/m³ for nitrate."""
    unit_noise = NoiseRecord([0.0, 1.0], [1.0, -2.0])
    plant = build_bsm1_closed_loop(
        asm1, use_takacs=False, sensors="benchmark", noise={"do": unit_noise, "nitrate": unit_noise}
    )
    np.testing.assert_array_equal(np.asarray(plant.units["do_sensor"].noise.value), [0.25, -0.5])
    np.testing.assert_array_equal(np.asarray(plant.units["nitrate_sensor"].noise.value), [0.5, -1.0])
    np.testing.assert_array_equal(np.asarray(plant.units["do_sensor"].noise.t), [0.0, 1.0])
    only_do = build_bsm1_closed_loop(asm1, use_takacs=False, sensors="benchmark", noise={"do": unit_noise})
    assert only_do.units["nitrate_sensor"].noise is None


def test_the_benchmark_noise_keeps_its_time_unit(asm1):
    """Scaled to the sensor's range, a record in minutes stays in minutes: one
    week of samples ends at 7 d on the plant's clock, not 10080 d (#1635)."""
    week = NoiseRecord([0.0, 5040.0, 10080.0], [1.0, 0.0, -1.0], time_unit="min")
    plant = build_bsm1_closed_loop(asm1, use_takacs=False, sensors="benchmark", noise={"do": week})
    noise = plant.units["do_sensor"].noise
    assert noise.time_unit == "min"
    np.testing.assert_array_equal(np.asarray(noise.value), [0.25, 0.0, -0.25])
    assert float(noise.t[-1]) * noise.clock_factor("d") == pytest.approx(7.0, rel=1e-12)
    assert float(noise.at(3.5, clock="d")) == 0.0


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"sensors": "real"}, ValueError, "sensors must be one of ideal, benchmark; got 'real'"),
        ({"noise": {"do": NoiseRecord([0.0], [1.0])}}, ValueError, "noise= needs sensors='benchmark'"),
        (
            {"sensors": "benchmark", "noise": {"nh4": NoiseRecord([0.0], [1.0])}},
            ValueError,
            r"noise= names \['nh4'\]; give it for 'do' and 'nitrate' only",
        ),
        ({"sensors": "benchmark", "noise": {"do": ([0.0], [1.0])}}, TypeError, "noise\\['do'\\] must be a NoiseRecord; got tuple"),
        (
            {"sensors": "benchmark", "aeration": {"tank5": Aeration(kla=84.0)}},
            ValueError,
            r"so its aeration must be a closed loop \(do_setpoint=\)",
        ),
    ],
)
def test_the_sensor_options_are_checked(asm1, kwargs, error, message):
    with pytest.raises(error, match=message):
        build_bsm1_closed_loop(asm1, use_takacs=False, **kwargs)


def test_the_instrumented_loop_round_trips_its_spec(asm1, instrumented, tmp_path):
    """Written and read back, the instruments are units of the spec: the same
    spec and the same RHS, the noise saved as tables beside it."""
    spec = instrumented.to_spec()
    assert spec["units"]["kla5_actuator"]["measured_signal"] == "bsm1_kla5_command"
    again = Plant.from_spec(spec)
    assert again.to_spec() == spec
    y = instrumented.initial_state().at[:].add(0.1)
    np.testing.assert_array_equal(np.asarray(again.derivative(y)), np.asarray(instrumented.derivative(y)))
    noisy = build_bsm1_closed_loop(
        asm1, use_takacs=False, sensors="benchmark", noise={"do": NoiseRecord([0.0, 1.0], [1.0, -1.0])}
    )
    noisy = _fed(asm1, noisy)
    written = noisy.to_spec(tmp_path / "bsm1.yaml")
    assert written["units"]["do_sensor"]["noise"] == "data/do_sensor_noise.csv"
    rebuilt = Plant.from_spec(tmp_path / "bsm1.yaml")
    np.testing.assert_array_equal(np.asarray(rebuilt.units["do_sensor"].noise.value), [0.25, -0.25])


def _signal_sources(plant):
    """``{unit: units whose states its rows gain from the signal bus}`` for
    every stateful unit, read from ``signal_coupling_pattern``."""
    from aquakin.plant.colored import signal_coupling_pattern

    plant.initial_state()  # builds the state layout
    pattern = signal_coupling_pattern(plant)
    blocks = {n: slice(o, o + s) for n, (o, s) in plant._state_layout.items() if s}
    return {
        row: {col for col, cols in blocks.items() if pattern[rows, cols].any()}
        for row, rows in blocks.items()
    }


def test_the_signal_couplings_are_in_the_structural_pattern(loop):
    """The DO loop couples tank 5 to its controller and to tank 5 (sensed); the
    nitrate pump, a splitter with no state, changes the flows through the whole
    recycle, so every unit downstream of it depends on the nitrate controller and
    on tank 2 (sensed). These pass through clipped controller outputs, which a
    probe at a saturated state reads as zero (#1314)."""
    nitrate = {"nitrate_control", "tank2"}
    expected = {f"tank{i}": nitrate for i in range(1, 5)}
    expected["tank5"] = nitrate | {"tank5", "tank5_aeration"}
    # The controllers read tank 2 and tank 5 through the sensor connections, so
    # they are downstream of the pump too: a superset, never a miss.
    expected["nitrate_control"] = nitrate
    expected["tank5_aeration"] = nitrate
    assert _signal_sources(loop) == expected


def test_the_benchmark_sensors_couple_through_their_own_state(instrumented):
    """A sensor publishes from its own lagged state, so the loops it feeds read
    the sensor's state, not the sensed tank's: tank 5 depends on the DO
    controller, its sensor and the kLa actuator, the pump's units on the nitrate
    controller and sensor."""
    nitrate = {"nitrate_control", "nitrate_sensor"}
    expected = {f"tank{i}": nitrate for i in range(1, 5)}
    expected["tank5"] = nitrate | {"tank5_aeration", "do_sensor", "kla5_actuator"}
    expected["nitrate_control"] = {"nitrate_sensor"}
    expected["nitrate_sensor"] = nitrate
    expected["do_sensor"] = nitrate
    expected["tank5_aeration"] = {"do_sensor"}
    expected["kla5_actuator"] = {"do_sensor", "tank5_aeration"}
    assert _signal_sources(instrumented) == expected
