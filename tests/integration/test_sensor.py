"""The ``Sensor`` unit: a reading that lags what it measures.

``order`` first-order lags of time constant ``tau`` in series answer a unit step
with the Erlang distribution function
``R(t) = 1 - exp(-s) * sum_{k<order} s**k / k!``, ``s = t / tau``, whose
derivative in ``tau`` is ``-(s / tau) * exp(-s) * s**(order-1) / (order-1)!``.
A sensor fed a constant from the start of a solve is that step, so the readings
here are checked against it.

The closed loops use the one-tank plant of ``make_cstr_plant`` (``A -> B``,
``k = 0.1``, ``V = 100``, fed ``Q = 10`` of ``A = 1``). Aerated on ``A`` with
saturation ``Cs``, its steady state holding ``A`` at a setpoint takes
``kLa = (k*A - d*(1 - A)) / (Cs - A)``, ``d = Q / V``.
"""

import math
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import Aeration, CSTRUnit, ExpressionController, PIController, Plant
from aquakin.plant.catalog import build_unit, unit_kind, unit_settings
from aquakin.plant.errors import WiringError
from aquakin.plant.mixer import MixerUnit, SetpointSplitter
from aquakin.plant.sensor import Sensor
from aquakin.plant.units import StateSensor
from tests.finite_difference import central_fd
from tests.helpers import constant_feed

ORDER, TAU = 3, 2.0
D, K, CS = 0.1, 0.1, 2.0


def _erlang(t, order=ORDER, tau=TAU):
    s = np.asarray(t) / tau
    return 1.0 - np.exp(-s) * sum(s**k / math.factorial(k) for k in range(order))


def _erlang_dtau(t, order=ORDER, tau=TAU):
    s = t / tau
    return -(s / tau) * math.exp(-s) * s ** (order - 1) / math.factorial(order - 1)


def _mixer_plant(model, feed_C, **sensor):
    """An influent through a mixer, the mixer's outlet measured by ``"probe"``:
    a stream no controller could sense directly (its concentrations follow the
    feed, not a state)."""
    p = Plant("probe", time_unit="s")
    p.add_unit(MixerUnit(name="mix", model=model, input_port_names=["in"]))
    p.add_unit(Sensor("probe", model=model, signal_name="reading", **sensor))
    p.connect("mix", "probe.measured")
    p.add_influent("feed", constant_feed(model, Q=10.0, C=feed_C, t_end=1e3), to="mix.in")
    return p


@pytest.fixture(scope="module")
def probe(simple_model):
    return _mixer_plant(simple_model, (1.0, 0.0), measured="A", tau=TAU, order=ORDER)


def _readings(plant, sol):
    return np.asarray([float(plant.signals_at(t, y)["reading"]) for t, y in zip(sol.t, sol.state, strict=True)])


def test_a_sensor_answers_a_step_with_the_erlang_function(probe):
    """Three lags of ``tau = 2`` on a mixer's outlet: the reading, and each lag
    (the Erlang function of its own order), at every saved time."""
    t = jnp.linspace(0.0, 20.0, 9)
    sol = probe.solve(t_span=(0.0, 20.0), t_eval=t, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(_readings(probe, sol), _erlang(t), rtol=1e-6, atol=1e-9)
    lags = np.asarray(sol.unit_state("probe"))
    for k in range(ORDER):
        np.testing.assert_allclose(lags[:, k], _erlang(t, order=k + 1), rtol=1e-6, atol=1e-9)
    assert probe.units["probe"].state_names() == ("lag_1", "lag_2", "lag_3")


def test_the_gradient_in_tau_is_the_erlang_derivative(probe):
    """Reverse mode through the solve to the plant parameter ``probe.tau``."""
    i = probe.parameter_index("probe.tau")
    assert probe.parameter_names()[i] == "probe.tau"

    def lag(p):
        sol = probe.solve(params=p, t_span=(0.0, 5.0), t_eval=jnp.asarray([5.0]), rtol=1e-10, atol=1e-12)
        return sol.unit_state("probe")[0, -1]

    params = probe.parameter_values()
    grad = float(jax.grad(lag)(params)[i])
    assert grad == pytest.approx(_erlang_dtau(5.0), rel=1e-5)
    assert grad == pytest.approx(central_fd(lag, params, i), rel=1e-5)


def test_the_reading_is_clipped_to_the_range(simple_model):
    """Clipping acts on the published reading, not on the lag it reads."""
    sensor = Sensor("s", model=simple_model, measured="A", signal_name="r", tau=1.0, out_min=0.2, out_max=0.5)
    assert float(sensor.reading(0.0, jnp.asarray([0.9]))) == 0.5
    assert float(sensor.reading(0.0, jnp.asarray([0.1]))) == 0.2
    assert float(sensor.reading(0.0, jnp.asarray([0.3]))) == 0.3
    assert float(sensor.signal_outputs(0.0, jnp.asarray([0.9]), {}, None)["r"]) == 0.5
    open_ = Sensor("o", model=simple_model, measured="A", signal_name="r", tau=1.0)
    assert float(open_.reading(0.0, jnp.asarray([-7.0]))) == -7.0


def test_a_sensor_reads_a_channel_with_the_models_weights(asm1):
    """ASM1's TSS is 0.75 g/g of each particulate COD: 100 of XS reads 75."""
    C = np.zeros(asm1.n_species)
    C[asm1.species_index["XS"]] = 100.0
    C[asm1.species_index["SS"]] = 50.0  # soluble: no TSS
    plant = _mixer_plant(asm1, tuple(C), measured="TSS", tau=1.0)
    t = jnp.asarray([0.0, 1.0, 3.0])
    sol = plant.solve(t_span=(0.0, 3.0), t_eval=t, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(_readings(plant, sol), 75.0 * (1.0 - np.exp(-np.asarray(t))), rtol=1e-6, atol=1e-8)


def test_a_sensor_lags_a_signal_as_an_actuator(simple_model):
    """Two lags of ``tau = 2`` on a constant command of 4 follow ``4 R(t)``.

    The command is published by an expression controller sensing nothing; the
    plant needs a stream, so a tank runs beside it."""
    p = Plant("actuator", time_unit="s")
    p.add_unit(MixerUnit(name="mix", model=simple_model, input_port_names=["in"]))
    p.add_influent("feed", constant_feed(simple_model, t_end=1e3), to="mix.in")
    p.add_unit(ExpressionController("cmd", signal_name="u", law="4"))
    p.add_unit(Sensor("valve", measured_signal="u", signal_name="u_actual", tau=2.0, order=2))
    assert p.units["valve"].required_signals == ("u",) and p.units["valve"].input_ports == []
    t = jnp.asarray([0.0, 2.0, 6.0])
    sol = p.solve(t_span=(0.0, 6.0), t_eval=t, rtol=1e-10, atol=1e-12)
    got = [float(p.signals_at(ti, y)["u_actual"]) for ti, y in zip(sol.t, sol.state, strict=True)]
    np.testing.assert_allclose(got, 4.0 * _erlang(t, order=2, tau=2.0), rtol=1e-6, atol=1e-9)


def _loop_tank(make_cstr_plant, measured="A", **aeration):
    plant = make_cstr_plant(
        aeration=Aeration(species="A", do_setpoint=0.8, do_sat=CS, Kp=1.0, Ti=5.0, Tt=2.0, kla_offset=0.0,
                          kla_max=5.0, sensor="probe", **aeration)
    )
    plant.add_unit(Sensor("probe", model=plant.units["tank"].model, measured=measured, signal_name="a_meas",
                          tau=0.5, order=2))
    plant.connect("tank", "probe.measured")
    return plant


def test_an_aeration_loop_reads_a_sensor_its_sensor_names(make_cstr_plant):
    """The plant adds a PI on the sensor's signal, wires no stream to it, and
    the loop holds ``A`` at its setpoint at the kLa the tank balance gives."""
    plant = _loop_tank(make_cstr_plant)
    ss = plant.steady_state(tol=1e-12)
    assert bool(ss.converged)
    pi = plant.units["tank_aeration"]
    assert pi.measured_signal == "a_meas" and pi.model is None and pi.input_ports == []
    a = 0.8
    assert float(plant.states_by_unit(ss.state)["tank"][0]) == pytest.approx(a, rel=1e-8)
    kla = float(plant.signals_at(0.0, ss.state)["_aer_tank_kla"])
    assert kla == pytest.approx((K * a - D * (1.0 - a)) / (CS - a), rel=1e-8)
    np.testing.assert_allclose(np.asarray(plant.states_by_unit(ss.state)["probe"]), [a, a], rtol=1e-8)


def test_a_loop_refuses_a_sensor_measuring_something_else(make_cstr_plant):
    plant = _loop_tank(make_cstr_plant, measured="B")
    with pytest.raises(WiringError, match="holds 'A' at its setpoint, but its sensor 'probe' measures 'B'"):
        plant.initial_state()


def test_a_loop_refuses_a_sensor_that_lags_a_signal(make_cstr_plant):
    plant = make_cstr_plant(aeration=Aeration(species="A", do_setpoint=0.8, do_sat=CS, sensor="probe"))
    plant.add_unit(ExpressionController("cmd", signal_name="u", law="1"))
    plant.add_unit(Sensor("probe", measured_signal="u", signal_name="a_meas", tau=1.0))
    with pytest.raises(WiringError, match="lags a signal rather than measuring a stream"):
        plant.initial_state()


def test_a_loop_refuses_a_port_on_a_sensor(make_cstr_plant):
    """A sensor has no outlets; named bare, the same loop works (the test above)."""
    plant = make_cstr_plant(aeration=Aeration(species="A", do_setpoint=0.8, do_sat=CS, sensor="probe.out"))
    plant.add_unit(Sensor("probe", model=plant.units["tank"].model, measured="A", signal_name="a_meas", tau=1.0))
    plant.connect("tank", "probe.measured")
    with pytest.raises(WiringError, match=r"no outlets: name it bare, sensor='probe'"):
        plant.initial_state()


def _pump_plant(model, *, sensed_by):
    """Feed ``Q = 40`` of ``A = 1`` to a splitter whose pump (signal ``q``)
    feeds a tank; its outlet passes a mixer before it is measured. A tank fed
    ``u`` holds ``B = k V / (u + k V)``, so ``B = 0.5`` takes ``u = k V = 10``."""
    p = Plant("pumped", time_unit="s")
    p.add_unit(SetpointSplitter(name="split", model=model, output_port_flows={}, flow_signals={"pump": "q"},
                                remainder_port="rest"))
    p.add_unit(CSTRUnit(name="tank", model=model, volume=100.0, input_port_names=["inlet"],
                        conditions={"T": 293.15}))
    p.add_unit(MixerUnit(name="mix", model=model, input_port_names=["in"]))
    p.connect("split.pump", "tank")
    p.connect("tank", "mix")
    p.add_influent("feed", constant_feed(model, Q=40.0, t_end=1e4), to="split")
    pi = dict(setpoint=0.5, Kp=-20.0, Ti=4.0, Tt=2.0, offset=20.0, out_min=0.0, out_max=40.0, signal_name="q")
    if sensed_by == "pi":
        p.add_unit(PIController("pi", model, "B", **pi))
        p.connect("mix", "pi.measured")
    else:
        p.add_unit(Sensor("probe", model=model, measured="B", signal_name="b_meas", tau=1.0, order=2))
        p.add_unit(PIController("pi", None, None, measured_signal="b_meas", **pi))
        p.connect("mix", "probe.measured")
    return p


def test_a_controller_refused_a_mixer_outlet_is_pointed_to_a_sensor(simple_model):
    """Sensing the mixer directly is refused with advice to use a Sensor; with
    one, a PI on its signal drives the pump to the closed-form flow."""
    with pytest.raises(WiringError, match=r"Or measure 'mix\.out' with a Sensor"):
        _pump_plant(simple_model, sensed_by="pi").initial_state()
    plant = _pump_plant(simple_model, sensed_by="sensor")
    assert plant.units["pi"].required_signals == ("b_meas",)
    # A residual tolerance of 1e-10 supports comparisons to 1e-7.
    ss = plant.steady_state(tol=1e-10)
    assert bool(ss.converged)
    idx = simple_model.species_index["B"]
    assert float(plant.states_by_unit(ss.state)["tank"][idx]) == pytest.approx(0.5, rel=1e-7)
    assert float(plant.outputs_at(0.0, ss.state)[("split", "pump")].Q) == pytest.approx(K * 100.0, rel=1e-7)


def test_a_sensor_is_a_state_sensor_and_a_pi_controller_is_not(simple_model):
    """The plant reads a sensor's signal from its state, and senses a PI's stream."""
    sensor = Sensor("s", model=simple_model, measured="A", signal_name="r", tau=1.0)
    assert isinstance(sensor, StateSensor)
    assert not isinstance(PIController("pi", simple_model, "A", 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "u"), StateSensor)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"measured": "A", "measured_signal": "u"}, "requires exactly one of measured="),
        ({}, "requires exactly one of measured="),
        ({"measured": "A", "tau": 0.0}, "tau must be > 0; got 0.0"),
        ({"measured": "A", "order": 0}, "order must be a whole number >= 1; got 0"),
        ({"measured": "A", "order": 2.0}, "order must be a whole number >= 1; got 2.0"),
        ({"measured": "A", "order": True}, "order must be a whole number >= 1; got True"),
        ({"measured": "A", "out_min": 2.0, "out_max": 1.0}, r"out_min \(2.0\) is above out_max \(1.0\)"),
        ({"measured_signal": "u", "model": "simple"}, "lags the signal 'u' and senses no stream; leave model= unset"),
        ({"measured": "A", "model": None}, "measures 'A' but has no model="),
        ({"measured": "AA"}, r"measured 'AA' is neither a species of model 'simple_decay' nor a measurement.*Did you mean: A"),
    ],
)
def test_a_sensor_refuses_bad_settings(simple_model, settings, message):
    cfg = {"model": simple_model, "signal_name": "r", "tau": 1.0, **settings}
    if cfg["model"] == "simple":
        cfg["model"] = simple_model
    with pytest.raises(ValueError, match=message):
        Sensor("s", **cfg)


def test_a_sensor_refuses_a_name_both_a_species_and_a_channel():
    model = types.SimpleNamespace(species_index={"TSS": 0}, species=["TSS"], name="m")
    with pytest.raises(ValueError, match="'TSS' is both a species of model 'm' and a measurement channel"):
        Sensor("s", model=model, measured="TSS", signal_name="r", tau=1.0)


def test_a_signal_sensor_or_controller_outside_a_plant_says_what_it_lacks():
    sensor = Sensor("valve", measured_signal="u", signal_name="v", tau=1.0)
    with pytest.raises(ValueError, match="lags the signal 'u' but no control-signal bus was supplied"):
        sensor.rhs(0.0, jnp.zeros(1), {}, None)
    assert float(sensor.rhs(0.0, jnp.zeros(1), {}, None, {"u": 3.0})[0]) == 3.0
    pi = PIController("pi", None, None, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 10.0, "q", measured_signal="m")
    with pytest.raises(ValueError, match="reads the signal 'm' but no control-signal bus was supplied"):
        pi.rhs(0.0, jnp.zeros(1), {}, None)


@pytest.mark.parametrize(
    ("args", "kwargs", "message"),
    [
        (("A",), {"measured_signal": "m"}, "requires exactly one of measured_species="),
        ((None,), {}, "requires exactly one of measured_species="),
        ((None,), {"measured_signal": "m", "model": "simple"}, "controls the signal 'm' and senses no stream"),
        (("A",), {"model": None}, "reads 'A' but has no model="),
        (("Z",), {}, "measured species 'Z' not in model"),
    ],
)
def test_a_pi_controller_refuses_an_unclear_measurement(simple_model, args, kwargs, message):
    model = kwargs.pop("model", "simple")
    model = simple_model if model == "simple" else model
    with pytest.raises(ValueError, match=message):
        PIController("pi", model, *args, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 10.0, "q", **kwargs)


def test_the_catalogue_builds_and_writes_a_sensor(simple_model):
    kind = unit_kind("sensor")
    assert kind.category == "control"
    settings = {"model": "asm1", "measured": "SNO", "signal_name": "no3", "tau": 0.001, "order": 8,
                "out_min": 0.0, "out_max": 20.0}
    unit = build_unit("sensor", "no3_probe", settings)
    assert (unit.measured, unit.order, unit.out_max) == ("SNO", 8, 20.0)
    assert kind.ports_for(settings) == (["measured"], [])
    assert kind.ports_for({"measured_signal": "u", "signal_name": "v", "tau": 1.0}) == ([], [])
    _, written = unit_settings(unit, model_ref=lambda m: "asm1")
    assert build_unit("sensor", "no3_probe", written) == unit
    pi = unit_kind("pi_controller")
    assert {s.name for s in pi.settings} >= {"measured_species", "measured_signal"}


def test_a_plant_with_a_sensor_round_trips_its_spec(simple_model):
    """Written and read back, the pumped plant has the same spec and the same RHS."""
    plant = _pump_plant(simple_model, sensed_by="sensor")
    spec = plant.to_spec()
    assert spec["units"]["probe"]["measured"] == "B"
    assert spec["units"]["pi"]["measured_signal"] == "b_meas"
    again = Plant.from_spec(spec)
    assert again.to_spec() == spec
    y = plant.initial_state().at[:].add(0.3)
    np.testing.assert_array_equal(np.asarray(again.derivative(y)), np.asarray(plant.derivative(y)))
