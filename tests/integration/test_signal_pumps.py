"""Pump flows that follow a control signal (``SetpointSplitter.flow_signals``).

A recycle pump a controller drives -- BSM1's internal recycle under its nitrate
loop -- is a splitter port whose flow is a signal on the plant's bus. The plant
here has a closed form: first-order decay ``A -> B`` (``k = 0.1``) in two
100-volume tanks in series, fed ``Q = 10`` of ``A = 1``, with tank 2's outlet
pumped back to tank 1 at the flow a PI controller sets to hold tank 1's ``B``.
Writing ``S = Q + Qr``, ``c = kV`` and ``a = A1 = 1 - B1``, the two tank balances

    Q*A0 + Qr*A2 = (S + c)*a,     S*(a - A2) = c*A2

give ``S = (a*c**2 - Q*A0*c) / (Q*A0 - a*Q - 2*a*c)``: holding ``B1 = 0.6`` takes
``Qr = 20``, with ``A2 = 0.3``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, PIController, Plant
from aquakin.plant.catalog import build_unit, unit_kind, validate_settings
from aquakin.plant.mixer import MixerUnit, SetpointSplitter
from aquakin.plant.units import FlowContext, SignalFlowUnit
from tests.finite_difference import central_fd
from tests.helpers import constant_feed

Q, A0, K, V = 10.0, 1.0, 0.1, 100.0


def _closed_form_S(setpoint):
    """The loop's total flow ``S = Q + Qr`` once tank 1 holds ``B = setpoint``."""
    a, c = 1.0 - setpoint, K * V
    return (a * c**2 - Q * A0 * c) / (Q * A0 - a * Q - 2.0 * a * c)


def _splitter(model, **over):
    cfg = dict(
        name="split",
        model=model,
        output_port_flows={},
        flow_signals={"recycle": "qr"},
        remainder_port="out",
    )
    cfg.update(over)
    return SetpointSplitter(**cfg)


def _loop(model, *, controller=True):
    """The two-tank loop on the seconds clock, its recycle pump on signal ``qr``."""
    p = Plant("signal-pump", time_unit="s")
    p.add_unit(MixerUnit(name="mix", model=model, input_port_names=["fresh", "recycle"]))
    for name in ("t1", "t2"):
        p.add_unit(
            CSTRUnit(name=name, model=model, volume=V, input_port_names=["inlet"], conditions={"T": 293.15})
        )
    p.add_unit(_splitter(model))
    if controller:
        p.add_unit(
            PIController(
                name="pi",
                model=model,
                measured_species="B",
                setpoint=0.6,
                Kp=100.0,
                Ti=5.0,
                Tt=3.0,
                offset=10.0,
                out_min=0.0,
                out_max=100.0,
                signal_name="qr",
            )
        )
        p.connect("t1", "pi.measured")
    p.connect("mix", "t1")
    p.connect("t1", "t2")
    p.connect("t2", "split")
    p.connect("split.recycle", "mix.recycle")
    p.add_influent("feed", constant_feed(model, Q=Q, C=(A0, 0.0), t_end=1e4), to="mix.fresh")
    return p


@pytest.fixture(scope="module")
def loop(simple_model):
    return _loop(simple_model)


@pytest.fixture(scope="module")
def run(loop):
    t_eval = jnp.linspace(0.0, 300.0, 7)
    return loop.solve(t_span=(0.0, 300.0), t_eval=t_eval)


def test_the_closed_form_holds_its_own_balances():
    """``S`` and ``A2`` above satisfy both tank balances (the test's reference)."""
    S, a, c = _closed_form_S(0.6), 0.4, K * V
    A2 = S * a / (S + c)
    assert pytest.approx(30.0) == S and pytest.approx(0.3) == A2
    assert pytest.approx((S + c) * a) == Q * A0 + (S - Q) * A2


def test_a_splitter_with_signal_pumps_declares_them(simple_model):
    """The port is an output, the signal is consumed from the bus, and the pump
    is a setpoint that moves during a solve, so no flow map is cached."""
    split = _splitter(simple_model)
    assert split.output_ports == ["out", "recycle"]
    assert split.required_signals == ("qr",)
    assert isinstance(split, SignalFlowUnit) and split.flow_signal_names() == ("qr",)
    assert split.scheduled_setpoints() == ("recycle",)
    # Two pumps on one signal read it once.
    two = _splitter(simple_model, flow_signals={"a": "qr", "b": "qr"})
    assert two.required_signals == ("qr",)


def test_the_pump_takes_the_signal_and_the_remainder_the_rest(simple_model):
    """The flow rule: the pump is the signal, clipped at zero; the remainder
    port carries what is left, so the split conserves flow."""
    split = _splitter(simple_model, output_port_flows={"waste": 2.0})
    flows = split.flow_outputs({"in": jnp.asarray(50.0)}, None, FlowContext(signals={"qr": jnp.asarray(30.0)}))
    assert {k: float(v) for k, v in flows.items()} == {"waste": 2.0, "recycle": 30.0, "out": 18.0}
    flows = split.flow_outputs({"in": jnp.asarray(50.0)}, None, FlowContext(signals={"qr": jnp.asarray(-5.0)}))
    assert float(flows["recycle"]) == 0.0 and float(flows["out"]) == 48.0


def test_a_signal_pump_outside_a_plant_says_what_it_lacks(simple_model):
    split = _splitter(simple_model)
    with pytest.raises(ValueError, match=r"no control-signal bus.*\['qr'\]"):
        split.flow_outputs({"in": jnp.asarray(50.0)}, None, FlowContext())
    with pytest.raises(ValueError, match="no control-signal bus"):
        split.flow_outputs({"in": jnp.asarray(50.0)}, None)


def test_a_port_is_a_setpoint_or_a_signal_not_both(simple_model):
    with pytest.raises(ValueError, match=r"\['recycle'\] have both a setpoint flow"):
        _splitter(simple_model, output_port_flows={"recycle": 5.0})
    with pytest.raises(ValueError, match="remainder_port 'out' must not also be a setpoint port"):
        _splitter(simple_model, flow_signals={"out": "qr"})


def test_a_signal_nobody_publishes_is_refused_at_setup(simple_model):
    p = _loop(simple_model, controller=False)
    with pytest.raises(ValueError, match="consumes control signal 'qr'"):
        p.initial_state()


def test_the_flows_follow_the_signal_and_balance(loop, run):
    """At ``t = 0`` tank 1 holds no ``B`` and the integral is zero, so the PI
    asks for ``offset + Kp*0.6 = 70``; the flows balance round the loop at
    every saved time, and the pump moves (a cached flow map would freeze it)."""
    qr = np.asarray(run.stream("split.recycle").Q)
    out = np.asarray(run.stream("split.out").Q)
    into = np.asarray(run.stream("t2.out").Q)
    assert qr[0] == pytest.approx(70.0, rel=1e-12)
    np.testing.assert_allclose(out, Q, rtol=1e-10)
    np.testing.assert_allclose(qr + out, into, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(run.stream("mix.out").Q), into, rtol=1e-10)
    assert np.ptp(qr) > 40.0


def test_the_loop_settles_where_the_closed_form_says(loop):
    """The integral action drives tank 1 to the setpoint, at the recycle flow
    the two tank balances give."""
    # The residual tolerance is tightened from 1e-6 so the comparisons can be 1e-8.
    ss = loop.steady_state(tol=1e-12)
    assert bool(ss.converged)
    states = loop.states_by_unit(ss.state)
    idx = loop.units["t1"].model.species_index
    S = _closed_form_S(0.6)
    assert float(states["t1"][idx["B"]]) == pytest.approx(0.6, rel=1e-8)
    assert float(states["t2"][idx["A"]]) == pytest.approx(S * 0.4 / (S + K * V), rel=1e-8)
    streams = loop.outputs_at(0.0, ss.state)
    assert float(streams[("split", "recycle")].Q) == pytest.approx(S - Q, rel=1e-8)


def test_the_steady_gradient_matches_the_closed_form(loop):
    """``d A2 / d setpoint`` through the steady state (the implicit-function
    theorem) equals the derivative of the closed form."""
    i = loop.parameter_index("pi.setpoint")
    idx = loop.units["t2"].model.species_index["A"]
    params = loop.parameter_values()

    def a2(p):
        return loop.states_by_unit(loop.steady_state(p).state)["t2"][idx]

    def a2_closed(sp):
        S = _closed_form_S(sp)
        return S * (1.0 - sp) / (S + K * V)

    assert float(jax.grad(a2)(params)[i]) == pytest.approx(float(jax.grad(a2_closed)(0.6)), rel=1e-5)


@pytest.mark.parametrize("name", ["pi.setpoint", "pi.Kp"])
def test_the_dynamic_gradient_matches_a_finite_difference(loop, name):
    """Reverse mode through the transient (the discrete adjoint, with the flow
    map re-probed every step) against a central difference."""
    i = loop.parameter_index(name)
    idx = loop.units["t2"].model.species_index["A"]
    t_eval = jnp.asarray([10.0, 20.0])

    def loss(p):
        sol = loop.solve(params=p, t_span=(0.0, 20.0), t_eval=t_eval, rtol=1e-9, atol=1e-11)
        return jnp.sum(sol.unit_state("t2")[:, idx])

    params = loop.parameter_values()
    grad = float(jax.grad(loss)(params)[i])
    assert grad == pytest.approx(central_fd(loss, params, i), rel=1e-5)
    assert abs(grad) > 1e-4


def test_the_catalogue_reads_and_checks_signal_pumps(simple_model):
    """``flow_signals`` is a ``port_signals`` setting: its keys are output ports,
    its values signal names (text)."""
    kind = unit_kind("setpoint_splitter")
    assert {s.name: s.type for s in kind.settings}["flow_signals"] == "port_signals"
    settings = {"model": "asm1", "output_port_flows": {"waste": 2.0},
                "flow_signals": {"recycle": "qr"}, "remainder_port": "out"}
    unit = build_unit("setpoint_splitter", "split", settings)
    assert unit.flow_signals == {"recycle": "qr"}
    assert kind.ports_for(settings) == (["in"], ["waste", "out", "recycle"])
    assert unit.output_ports == ["waste", "out", "recycle"]
    with pytest.raises(ValueError, match=r"'flow_signals\.recycle' must be a signal name"):
        validate_settings(kind, {**settings, "flow_signals": {"recycle": 3.0}})


def test_a_plant_with_a_signal_pump_round_trips_its_spec(loop):
    """Written and read back, the plant has the same spec and the same RHS."""
    spec = loop.to_spec()
    assert spec["units"]["split"]["flow_signals"] == {"recycle": "qr"}
    again = Plant.from_spec(spec)
    assert again.to_spec() == spec
    y = loop.initial_state()
    np.testing.assert_array_equal(np.asarray(again.derivative(y)), np.asarray(loop.derivative(y)))
