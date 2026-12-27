"""Couplings a probe at the start of a solve cannot see (#2050): those of a flow
that is zero there.

The coloured backward pass needs every entry the plant's Jacobian can have. A
probe at the start state sees none of what a pump scheduled for later will
carry, so the entries come from the plant's wiring. Each catalogue unit that
takes a stream is fed late here: its pattern must cover the dense Jacobian once
the flow is on, and a gradient through it must match finite differences.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import IntegratorConfig
from aquakin.integrate.colored_jacobian import pattern_coverage_misses
from aquakin.plant import (
    ADM1DigesterUnit,
    Aeration,
    ASM1toADM1,
    CSTRUnit,
    ExpressionController,
    HydraulicDelayUnit,
    MixerUnit,
    Plant,
    StorageTank,
)
from aquakin.plant.catalog import build_unit, load_model_file
from aquakin.plant.colored import _times_inputs_change
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.units import Unit, unit_model
from aquakin.plant.wiring_pattern import _reach, wiring_pattern
from tests.catalog_cases import BUILDABLE, MODEL_FILES
from tests.finite_difference import central_fd
from tests.helpers import tank_class
from tests.integration.test_late_input_gradient import CHANGE, _changing_plant

#: ``step`` rises smoothly, so a flow due within about ten time units of the
#: start is tiny there, not zero, and a probe sees it.
START = 30.0
COLOURED = IntegratorConfig(colored_jacobian=True)


def _receivers():
    """Every catalogue unit kind that has a state and takes a stream."""
    models = {k: load_model_file(v) for k, v in MODEL_FILES.items()}
    built = {k: build_unit(k, "late", s, models=models) for k, s in BUILDABLE.items()}
    return {
        kind: u
        for kind, u in sorted(built.items())
        if isinstance(u, Unit) and unit_model(u) is not None and u.state_size and u.output_ports
    }


RECEIVERS = _receivers()


def _tank(name, model, volume=500.0):
    conditions = {"T": 293.15, "pH": 7.0}
    needed = {k: v for k, v in conditions.items() if k in model.conditions_required}
    return tank_class(model)(name, model, volume=volume, input_port_names=["in"], conditions=needed)


def _late_plant(unit, feed, before=()):
    """``feed -> tank -> unit``, the flow into ``unit`` starting at ``START``. The
    feed passes the tanks named in ``before`` first."""
    model = unit.model
    plant = Plant("late", time_unit="d")
    plant.add_unit(_tank("tank", model))
    plant.add_unit(
        SetpointSplitter("pump", model, {"on": f"100*step(t-{START})"}, remainder_port="out")
    )
    plant.add_unit(unit)
    line = [*before, "tank", "pump"]
    for name in before:
        plant.add_unit(_tank(name, model))
    plant.add_influent("feed", InfluentSeries.constant(model, feed, Q=1000.0), to=f"{line[0]}.in")
    for a, b in itertools.pairwise(line):
        plant.connect(a, b)
    (port,) = unit.input_ports
    plant.connect("pump.on", f"late.{port}")
    return plant


def test_the_catalogue_has_the_expected_receivers():
    """A unit kind that starts to take a stream joins the check below on purpose."""
    assert set(RECEIVERS) == {
        "chlorine_contact", "clarifier", "cstr", "delay", "digester",
        "headspace_digester", "ifas", "mbr", "primary_clarifier", "sbr", "storage",
    }


@pytest.mark.parametrize("kind", sorted(RECEIVERS))
def test_the_pattern_covers_a_flow_that_starts_late(kind):
    """At random states after the start, every Jacobian entry between units is in
    the wiring, which couples the two units one way only."""
    unit = RECEIVERS[kind]
    feed = {s: float(v) + 1.0 for s, v in zip(
        unit.model.species, unit.model.default_concentrations(), strict=True)}
    plant = _late_plant(unit, feed)
    pattern = wiring_pattern(plant)
    params, y0 = plant.default_parameters(), np.asarray(plant.initial_state())
    layout = plant._state_layout
    for name in ("tank", "late"):  # a unit's own block is its own to declare
        offset, size = layout[name]
        pattern[offset : offset + size, offset : offset + size] = True
    rng = np.random.default_rng(0)
    base = np.maximum(np.abs(y0), 1e-2)
    states = [base * 10.0 ** rng.uniform(-1, 1, y0.size) for _ in range(4)]

    def rhs(y):
        return plant._rhs(jnp.asarray(START + 1.0), y, params)

    count, worst = pattern_coverage_misses(rhs, states, pattern)
    assert count == 0, f"{count} entries missed, the largest {worst:.1e} of its row"
    (late, n), (tank, m) = layout["late"], layout["tank"]
    # A chlorine contact tank's one state, the residual, reads the flow alone.
    assert pattern[late : late + n, tank : tank + m].any() == (kind != "chlorine_contact")
    assert not pattern[tank : tank + m, late : late + n].any()  # nothing flows back


def _misses(plant, t, seed=0):
    """Dense Jacobian entries the plant's structural pattern lacks, at random
    states at time ``t``: ``(count, largest share of its row)``."""
    params, y0 = plant.default_parameters(), np.asarray(plant.initial_state())
    pattern = plant._colored._structural_plant_pattern()
    rng = np.random.default_rng(seed)
    base = np.maximum(np.abs(y0), 1e-2)
    states = [base * 10.0 ** rng.uniform(-0.5, 0.5, y0.size) for _ in range(4)]
    return pattern_coverage_misses(
        lambda y: plant._rhs(jnp.asarray(t), y, params), states, pattern
    )


def test_a_digester_fed_late_reads_its_own_ph(asm1, adm1):
    """The interface into a digester reads the digester's pH, so the digester's
    states reach its own inlet: no unit can declare that of itself."""
    plant = Plant("late", time_unit="d")
    plant.add_unit(_tank("tank", asm1))
    plant.add_unit(
        SetpointSplitter("pump", asm1, {"on": f"100*step(t-{START})"}, remainder_port="out")
    )
    plant.add_unit(ADM1DigesterUnit("late", adm1, volume=3400.0, conditions={"T": 308.15}))
    feed = {"SI": 30.0, "SS": 69.5, "XS": 202.0, "XB_H": 28.0, "SNH": 31.0, "SALK": 7.0}
    plant.add_influent("feed", InfluentSeries.constant(asm1, feed, Q=1000.0), to="tank.in")
    plant.connect("tank", "pump")
    plant.connect("pump.on", "late", translator=ASM1toADM1(asm1, adm1))
    assert _misses(plant, START + 1.0) == (0, 0.0)


def test_a_controller_that_measures_the_tank_it_acts_on(asm1):
    """A law on a species the tank's oxygen balance does not read otherwise: the
    entry runs from the tank to itself through the signal."""
    plant = Plant("loop", time_unit="d")
    tank = CSTRUnit("tank", asm1, volume=500.0, input_port_names=["in"],
                    conditions={"T": 293.15}, aeration=Aeration(kla_signal="kla"))
    plant.add_unit(tank)
    plant.add_unit(
        ExpressionController("law", model=asm1, signal_name="kla", law="clip(2*[SI], 0, 300)")
    )
    feed = InfluentSeries.constant(asm1, {"SI": 30.0, "SS": 69.5}, Q=1000.0)
    plant.add_influent("feed", feed, to="tank.in")
    plant.connect("tank", "law.measured")
    entry = asm1.species_index["SO"], asm1.species_index["SI"]
    assert wiring_pattern(plant)[entry]
    assert not tank.coupling_pattern().self_pattern[entry]
    assert _misses(plant, 0.0) == (0, 0.0)


def _tiny_plant(model, kind):
    """Three tanks of first-order decay whose last outlet starts late: into
    another unit, or back to the first tank."""
    plant = Plant("tiny", time_unit="s")
    plant.add_unit(MixerUnit("mix", ["feed", "back"], model) if kind == "recycle"
                   else MixerUnit("mix", ["feed"], model))
    for name in ("t1", "t2", "t3"):
        plant.add_unit(_tank(name, model, 200.0))
    plant.add_unit(SetpointSplitter("pump", model, {"on": f"300*step(t-{START})"}, remainder_port="out"))
    plant.add_influent("feed", InfluentSeries.constant(model, {"A": 100.0}, Q=400.0), to="mix.feed")
    for a, b in (("mix", "t1"), ("t1", "t2"), ("t2", "t3"), ("t3", "pump")):
        plant.connect(a, b)
    late = {
        "cstr": lambda: _tank("late", model, 300.0),
        "storage": lambda: StorageTank("late", model, volume=2000.0),
    }
    if kind == "recycle":
        plant.connect("pump.on", "mix.back")
        return plant, "t1"
    plant.add_unit(late[kind]())
    plant.connect("pump.on", "late")
    return plant, "late"


@pytest.mark.parametrize(
    "kind",
    [
        "storage",
        pytest.param("cstr", marks=pytest.mark.slow),
        pytest.param("recycle", marks=pytest.mark.slow),
    ],
)
def test_a_gradient_through_a_late_flow(simple_model, kind):
    """The default reverse mode, coloured, against central differences: it gave
    0 for the storage tank."""
    plant, where = _tiny_plant(simple_model, kind)
    params, y0 = plant.default_parameters(), plant.initial_state()
    k = plant.parameter_index(f"{simple_model.name}.A_to_B.k")
    entry, end_time = plant._state_layout[where][0], START + 1.0

    def end(p, **kw):
        sol = plant.solve((0.0, end_time), jnp.array([0.0, end_time]), params=p, y0=y0, rtol=1e-6, **kw)
        return sol.state[-1, entry]

    reverse = jax.grad(lambda p: end(p, integrator=COLOURED))(params)[k]
    expected = central_fd(end, params, k, rel_step=1e-2)
    assert abs(expected) > 1.0
    assert float(reverse) == pytest.approx(expected, rel=1e-3)


@pytest.mark.slow
def test_a_gradient_through_a_delay_fed_late(asm1):
    """It was NaN. The outlet flow and loads it holds decay to nothing before
    the flow starts, so this runs on ASM1's tanks from their own start state."""
    delay = HydraulicDelayUnit("late", asm1, tau=0.5)
    feed = {"SI": 30.0, "SS": 69.5, "XI": 51.0, "XS": 202.0, "XB_H": 28.0, "SNH": 31.0, "SALK": 7.0}
    plant = _late_plant(delay, feed, before=("first", "second"))
    params, y0 = plant.default_parameters(), plant.initial_state()
    k = plant.parameter_index("asm1.bH")
    offset, size = plant._state_layout["late"]

    def end(p, **kw):
        end_time = START + 3.0
        sol = plant.solve(
            (0.0, end_time), jnp.array([0.0, end_time]), params=p, y0=y0, rtol=1e-7, **kw
        )
        return jnp.sum(sol.state[-1, offset : offset + size - 1])

    reverse = jax.grad(lambda p: end(p, integrator=COLOURED))(params)[k]
    expected = central_fd(end, params, k, rel_step=1e-3)
    assert abs(expected) > 1.0
    assert float(reverse) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("change", ["feed", "flow"])
def test_the_guard_looks_past_the_start(asm1, monkeypatch, change):
    """With the couplings left to the probe again, the check of the pattern finds
    the miss at a later time and the gradient takes the dense Jacobian."""
    from aquakin.plant import colored

    if change == "feed":
        plant, needed = _changing_plant(asm1, "flow"), "at a later time"
        full = colored.ColoredJacobianManager._build_and_guard

        def probed(self, *args, extra_pattern, **kw):
            extra_pattern[:-1, -1] = False
            return full(self, *args, extra_pattern=extra_pattern, **kw)

        monkeypatch.setattr(colored.ColoredJacobianManager, "_build_and_guard", probed)
    else:
        feed = {"SS": 69.5, "XS": 202.0, "XB_H": 28.0, "SNH": 31.0, "SALK": 7.0}
        plant, needed = _late_plant(_tank("late", asm1), feed), "at a later time"
        monkeypatch.setattr(colored, "wiring_pattern", lambda p: np.zeros((26, 26), dtype=bool))
    plant.initial_state()
    with pytest.warns(RuntimeWarning, match=needed):
        assert plant._colored.adjoint_jacobian_builder(0.0, 1e-6, 1e-6) is None


def test_no_later_time_is_checked_past_the_last_change(asm1):
    """The feed's last sample is at day 60: nothing changes after it."""
    plant = _changing_plant(asm1, "flow")
    params = plant.default_parameters()
    inside = _times_inputs_change(plant, params, 0.0)
    assert any(CHANGE < t < CHANGE + 1.0 for t in inside)
    assert _times_inputs_change(plant, params, 60.0) == []


def test_a_coupling_is_followed_through_every_recycle():
    """Five recycles, each entering the next: the first reaches them all, and none
    reaches back."""
    step = np.eye(5, k=1, dtype=bool)
    np.testing.assert_array_equal(_reach(step), np.triu(np.ones((5, 5), dtype=bool)))
