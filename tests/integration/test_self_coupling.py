"""Every way a unit can read itself through a stream or a signal (#2050).

A unit declares what its ``rhs`` reads of its own state, and cannot declare what
comes back to it: its recycled outlet, a pump or an aeration that a controller
sets from a measurement of it, an interface that reads its pH. A coloured
backward pass that lacks such an entry gives a wrong gradient and no message. So
each catalogue unit is put in its own loop here, and each control law on the tank
it measures, and the plant's pattern is compared with the dense Jacobian. A new
unit kind joins by being in the catalogue.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    ADM1DigesterUnit,
    ADM1toASM1,
    Aeration,
    ASM1toADM1,
    CSTRUnit,
    DosingUnit,
    ExpressionController,
    MixerUnit,
    PIController,
    Plant,
    RatioSplitter,
    Reagent,
    Sensor,
)
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.units import SensedUnit
from aquakin.plant.wiring_pattern import wiring_pattern
from tests.integration.test_late_flow_gradient import RECEIVERS

LATE = 30.0
#: Settings that give the first outlet of a unit a flow at the loop's inflow.
RUNNING = {"clarifier": {"underflow_Q": 100.0}, "storage": {"output_flow": 50.0}}


def _check(plant, unit, *, returns=True):
    """At random states once the late flow is on: the plant's pattern has every
    entry of the dense Jacobian, and its wiring alone has every entry by which
    ``unit`` reads itself otherwise than in its ``rhs`` (the dense block less that
    reading). ``returns`` says there are such entries, so the case tests one."""
    params, y0 = plant.default_parameters(), np.asarray(plant.initial_state())
    t = jnp.asarray(LATE + 1.0)
    offset, size = plant._state_layout[unit.name]

    def own(x, y):
        inputs, signals, _ = plant._unit_inputs_and_signals(t, plant._split_state(y), params)
        settings = plant._params_for_unit(unit.name, params)
        return unit.rhs(t, x, inputs[unit.name], settings, signals[unit.name])

    dense = jax.jit(jax.jacfwd(lambda y: plant._rhs(t, y, params)))
    own_part = jax.jit(jax.jacfwd(own))
    pattern, wiring = plant._colored._structural_plant_pattern(), wiring_pattern(plant)
    block = slice(offset, offset + size)
    names = [f"{u}.{s}" for u, states in plant.state_names().items() for s in states]
    rng = np.random.default_rng(0)
    base = np.maximum(np.abs(y0), 1e-1)
    looped = False
    for _ in range(8):
        y = jnp.asarray(base * 10.0 ** rng.uniform(-1, 1, y0.size))
        J, mine = np.asarray(dense(y)), np.asarray(own_part(y[block], y))
        missed = np.argwhere((J != 0.0) & ~pattern)
        assert not missed.size, [f"{names[i]} on {names[j]}" for i, j in missed[:5]]
        # Two evaluations of one derivative: their difference carries round-off.
        returned = np.abs(J[block, block] - mine) > 1e-9 * (np.abs(J[block, block]) + np.abs(mine))
        missed = np.argwhere(returned & ~wiring[block, block]) + offset
        assert not missed.size, [f"{names[i]} on {names[j]} by the loop" for i, j in missed[:5]]
        looped |= returned.any()
    assert looped == returns


def _feed(model, Q=1000.0):
    values = zip(model.species, model.default_concentrations(), strict=True)
    return InfluentSeries.constant(model, {s: float(v) + 1.0 for s, v in values}, Q=Q)


def _measured(unit):
    """The ``(outlet, species)`` pairs a controller can read from the unit's state."""
    if not isinstance(unit, SensedUnit):
        return []
    return [
        (port, s)
        for port in unit.output_ports
        for s in unit.model.species
        if s in unit.sensed_species(port)
    ]


MEASURABLE = [kind for kind in sorted(RECEIVERS) if _measured(RECEIVERS[kind])]


def test_every_unit_but_the_contact_tank_can_be_measured():
    """So that a unit cannot drop out of the ``signal`` cases below unseen."""
    assert set(RECEIVERS) - set(MEASURABLE) == {"chlorine_contact"}


@pytest.mark.parametrize(
    "kind, way",
    [(kind, "recycle") for kind in sorted(RECEIVERS)] + [(kind, "signal") for kind in MEASURABLE],
)
def test_a_catalogue_unit_in_its_own_loop(kind, way):
    """``recycle``: half of an outlet returns to the inlet. ``signal``: a law on
    what the unit holds sets the pump that feeds it, and nothing is recycled. Both
    start late."""
    unit = dataclasses.replace(RECEIVERS[kind], **RUNNING.get(kind, {}))
    model = unit.model
    out, species = unit.output_ports[0], model.species[0]
    if way == "signal":
        out, species = _measured(unit)[0]
    plant = Plant("loop", time_unit="d")
    on = f"400*step(t-{LATE})"
    if way == "signal":
        law = f"{on}*clip([{species}]/([{species}] + 1), 0, 1)"
        plant.add_unit(ExpressionController("law", model=model, signal_name="pump", law=law))
        pump = SetpointSplitter("pump", model, {}, remainder_port="rest", flow_signals={"on": "pump"})
    else:
        pump = SetpointSplitter("pump", model, {"on": on}, remainder_port="rest")
    plant.add_unit(pump)
    plant.add_unit(unit)
    (port,) = unit.input_ports
    plant.connect("pump.on", f"late.{port}")
    if way == "signal":
        plant.add_influent("feed", _feed(model), to="pump")
        plant.connect(f"late.{out}", "law.measured")
    else:
        plant.add_unit(MixerUnit("mix", ["feed", "back"], model))
        plant.add_unit(RatioSplitter("half", model, {"back": 0.5, "out": 0.5}))
        plant.add_influent("feed", _feed(model), to="mix.feed")
        plant.connect("mix", "pump")
        plant.connect(f"late.{out}", "half")
        plant.connect("half.back", "mix.back")
    # A chlorine contact tank holds a residual that no stream carries back.
    _check(plant, unit, returns=kind != "chlorine_contact")


@pytest.mark.parametrize("acts_on", ["kla", "pump", "dose"])
@pytest.mark.parametrize("law", ["expression", "pi", "pi_behind_a_sensor"])
def test_a_control_law_on_the_tank_it_measures(asm1, law, acts_on):
    """The measured species is one the tank's kinetics leave alone (inert SI), so
    only the loop puts it in another species' row."""
    plant = Plant("loop", time_unit="d")
    aeration = Aeration(kla_signal="act") if acts_on == "kla" else None
    tank = CSTRUnit("tank", asm1, volume=500.0, input_port_names=["in"],
                    conditions={"T": 293.15}, aeration=aeration)
    plant.add_unit(tank)
    tuning = dict(setpoint=5.0, Kp=2.0, Ti=0.1, Tt=0.05, offset=50.0, out_min=0.0, out_max=1e6)
    if law == "expression":
        plant.add_unit(ExpressionController("law", model=asm1, signal_name="act",
                                            law=f"step(t-{LATE})*clip(2*[SI], 0, 1e6)"))
        plant.connect("tank", "law.measured")
    elif law == "pi":
        plant.add_unit(PIController("law", asm1, "SI", signal_name="act", **tuning))
        plant.connect("tank", "law.measured")
    else:
        plant.add_unit(Sensor("probe", model=asm1, measured="SI", signal_name="read", tau=0.01, order=2))
        plant.add_unit(PIController("law", None, None, measured_signal="read", signal_name="act",
                                    **tuning))
        plant.connect("tank", "probe.measured")
    if acts_on == "pump":
        plant.add_unit(SetpointSplitter("pump", asm1, {}, remainder_port="rest",
                                        flow_signals={"on": "act"}))
        plant.add_influent("feed", _feed(asm1, Q=1e5), to="pump")
        plant.connect("pump.on", "tank")
    elif acts_on == "dose":
        carbon = Reagent.from_species(asm1, SS=4e5)
        plant.add_unit(DosingUnit("pump", carbon, flow_signal="act"))
        plant.add_influent("feed", _feed(asm1), to="pump")
        plant.connect("pump", "tank")
    else:
        plant.add_influent("feed", _feed(asm1), to="tank.in")
    # A sensor's own state stands between, so the tank then reads itself no more.
    _check(plant, tank, returns=law != "pi_behind_a_sensor")


def test_a_digester_and_its_interfaces(asm1, adm1):
    """Sludge to a digester through one interface and its reject back through the
    other: the first reads the digester's pH, the loop returns its contents."""
    plant = Plant("loop", time_unit="d")
    plant.add_unit(MixerUnit("mix", ["feed", "back"], asm1))
    plant.add_unit(SetpointSplitter("pump", asm1, {"on": f"200*step(t-{LATE})"},
                                    remainder_port="rest"))
    digester = ADM1DigesterUnit("late", adm1, volume=3400.0, conditions={"T": 308.15})
    plant.add_unit(digester)
    plant.add_influent("feed", _feed(asm1), to="mix.feed")
    plant.connect("mix", "pump")
    plant.connect("pump.on", "late", translator=ASM1toADM1(asm1, adm1))
    plant.connect("late", "mix.back", translator=ADM1toASM1(adm1, asm1))
    _check(plant, digester)
