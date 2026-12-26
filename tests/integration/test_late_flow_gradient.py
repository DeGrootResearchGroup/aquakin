"""Couplings a probe at the start of a solve cannot see (#2050): those of a flow
that is zero there, and of a feed that is constant there and changes later.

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
from aquakin.integrate.colored_jacobian import (
    materialize_colored_jacobian,
    pattern_coverage_misses,
)
from aquakin.integrate.seam import _autonomize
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
from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
from aquakin.plant.catalog import build_unit, load_model_file
from aquakin.plant.influent import InfluentSeries, load_bsm1_influent
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.units import Unit, unit_model
from aquakin.plant.wiring_pattern import wiring_pattern
from tests.catalog_cases import BUILDABLE, MODEL_FILES
from tests.finite_difference import central_fd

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
    return CSTRUnit(name, model, volume=volume, input_port_names=["in"], conditions=needed)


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


#: Past the few time units from its start in which a probe happens to look.
CHANGE = 12.0


def _changing_plant(model, change):
    """Four tanks in series with a pumped recycle, steady to day ``CHANGE``. Then
    ``change`` rises for a day: the feed's ``"load"`` or ``"flow"``, the recycle
    ``"pump"``, or the ``"law"`` that sets the tanks' kLa."""
    low = {"SI": 30.0, "SS": 69.5, "XI": 51.0, "XS": 202.0, "XB_H": 28.0, "SNH": 31.6, "SALK": 7.0}
    high = {**low, "SS": 150.0, "SNH": 50.0, "XS": 350.0} if change == "load" else low
    C = jnp.stack([model.concentrations(c, base="zero") for c in (low, low, high, high)])
    Q = jnp.array([1000.0, 1000.0, 2000.0, 2000.0]) if change == "flow" else jnp.full(4, 1000.0)
    t = jnp.array([0.0, CHANGE, CHANGE + 1.0, 60.0])
    rise = f"clip(t - {CHANGE}, 0, 1)"
    law = f"120 + 80*{rise}" if change == "law" else "120"
    back = f"500 + 1500*{rise}" if change == "pump" else "500"
    plant = Plant("series", time_unit="d")
    plant.add_unit(MixerUnit("mix", ["feed", "back"], model))
    for i in range(4):
        plant.add_unit(CSTRUnit(f"t{i}", model, volume=300.0, input_port_names=["in"],
                                conditions={"T": 293.15}, aeration=Aeration(kla_signal="kla")))
    plant.add_unit(ExpressionController("blower", signal_name="kla", law=law))
    plant.add_unit(SetpointSplitter("pump", model, {"back": back}, remainder_port="out"))
    plant.add_influent("feed", InfluentSeries(t=t, Q=Q, C=C, model=model), to="mix.feed")
    line = ["mix", "t0", "t1", "t2", "t3", "pump"]
    for before, after in itertools.pairwise(line):
        plant.connect(before, after)
    plant.connect("pump.back", "mix.back")
    return plant


@pytest.mark.parametrize("change", ["load", "flow", "pump", "law"])
def test_the_time_column_is_declared_not_probed(asm1, change):
    """The backward pass carries the time as a state. Its column was probed near
    the start, where an input that changes on day 12 is constant, so the input's
    rate of change was summed into the state columns that shared its colour."""
    plant = _changing_plant(asm1, change)
    y0, params = plant.initial_state(), plant.default_parameters()
    assert plant._colored.adjoint_jacobian_builder(0.0, 1e-6, 1e-6, y0) is not None
    chord = plant._colored._adjoint_builder[4]
    rhs, start = _autonomize(lambda t, y, p: plant._rhs(t, y, p), y0, 0.0)
    # Tanks of different contents, so that a flow alone changes every one of them.
    uneven = np.random.default_rng(0).lognormal(0.0, 0.5, start.size)
    changing = ((jnp.abs(start) + 1.0) * uneven).at[-1].set(CHANGE + 0.5)
    dense = np.asarray(jax.jacfwd(lambda y: rhs(0.0, y, params))(changing))
    assert np.count_nonzero(dense[:-1, -1])  # an input is changing
    ours = np.asarray(materialize_colored_jacobian(chord, lambda y: rhs(0.0, y, params), changing))
    np.testing.assert_allclose(ours, dense, rtol=0, atol=1e-12 * np.abs(dense).max())


@pytest.mark.slow
@pytest.mark.parametrize("change", ["flow", "pump"])
def test_a_gradient_through_an_input_that_changes_late(asm1, change):
    """d(SNH)/d(muA) in the last tank was wrong by orders of magnitude, with no
    message."""
    plant = _changing_plant(asm1, change)
    params, y0 = plant.default_parameters(), plant.initial_state()
    entry = plant._state_layout["t3"][0] + asm1.species_index["SNH"]
    _reverse_matches_differences(plant, params, y0, CHANGE + 3.0, entry)


@pytest.mark.slow
def test_bsm1s_gradient_through_a_flow_step(asm1):
    """BSM1's tanks on a constant feed whose flow rises 40 % on day 15."""
    plant = build_bsm1(asm1, use_takacs=False)
    steady = load_bsm1_influent("dry", asm1)
    Q, C = steady.Q.mean(), steady.C.mean(axis=0)
    plant.add_influent("feed", InfluentSeries(
        t=jnp.array([0.0, 15.0, 15.01, 30.0]), Q=Q * jnp.array([1.0, 1.0, 1.4, 1.4]),
        C=jnp.tile(C, (4, 1)), model=asm1))
    y0 = bsm1_warm_start(plant, asm1)
    entry = plant._state_layout["tank5"][0] + asm1.species_index["SNH"]
    _reverse_matches_differences(plant, plant.default_parameters(), y0, 16.0, entry)


def _reverse_matches_differences(plant, params, y0, end_time, entry):
    k = plant.parameter_index("asm1.muA")

    def end(p):
        times = jnp.array([end_time])
        return plant.solve((0.0, end_time), times, params=p, y0=y0, rtol=1e-7).state[-1, entry]

    assert plant.colored_jacobian_decision()
    reverse = float(jax.grad(end)(params)[k])
    assert reverse == pytest.approx(central_fd(end, params, k, rel_step=1e-3), rel=2e-3)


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
