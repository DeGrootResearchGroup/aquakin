"""BSM2 reject storage-tank tests.

Three layers: the :class:`StorageTank` level-gated bypass logic (fast, no plant
solve), a lone tank drained to its empty level (fast solves) and the wired ``build_bsm2(reject=RejectStorage())`` plant (one
module-scoped solve, since the suite runs near the CI runner's limit). The key
faithfulness property: with the default zero release the open-loop tank fills to
its upper limit and bypasses all reject, so the steady state is unchanged.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.bsm import (
    RejectStorage,
    bsm2_constant_influent,
    bsm2_parameters,
    bsm2_warm_start,
    build_bsm2,
)
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.ifas import IFASUnit
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.storage import StorageTank
from aquakin.plant.units import FlowContext
from tests.helpers import constant_feed, inlet_stream


def _tank(asm1, output_flow=0.0, volume=160.0):
    return StorageTank(name="store", model=asm1, volume=volume,
                       output_flow=output_flow)


def _state(tank, asm1, V):
    """A storage state at liquid volume ``V`` (default concentrations)."""
    return jnp.concatenate([asm1.default_concentrations(), jnp.asarray([V])])


# ----- StorageTank regimes (no plant solve) -------------------------------

def test_state_size_and_initial_volume(bsm2_asm1):
    tank = _tank(bsm2_asm1, volume=160.0)
    assert tank.state_size == bsm2_asm1.n_species + 1
    y0 = tank.initial_state()
    assert float(y0[-1]) == pytest.approx(0.5 * 160.0)  # initial_fraction default


def test_normal_regime_releases_requested_flow(bsm2_asm1):
    """Mid-level: release the requested flow, no bypass, tank accumulates."""
    tank = _tank(bsm2_asm1, output_flow=200.0)
    state = _state(tank, bsm2_asm1, V=80.0)        # mid (0.1*160 < 80 < 0.9*160)
    outs = tank.compute_outputs(0.0, state, inlet_stream(bsm2_asm1, 500.0), None)
    assert float(outs["out"].Q) == pytest.approx(200.0)
    assert float(outs["bypass"].Q) == pytest.approx(0.0, abs=0)
    dV = float(tank.rhs(0.0, state, inlet_stream(bsm2_asm1, 500.0), None)[-1])
    assert dV == pytest.approx(500.0 - 200.0)  # filling


def test_full_and_filling_bypasses(bsm2_asm1):
    """At the upper limit with inflow > release, divert everything; volume held."""
    tank = _tank(bsm2_asm1, output_flow=0.0)
    state = _state(tank, bsm2_asm1, V=0.9 * 160.0)
    s = inlet_stream(bsm2_asm1, 438.0)
    outs = tank.compute_outputs(0.0, state, s, None)
    assert float(outs["bypass"].Q) == pytest.approx(438.0)
    assert float(outs["out"].Q) == pytest.approx(0.0, abs=0)
    assert float(tank.rhs(0.0, state, s, None)[-1]) == pytest.approx(0.0, abs=0)


def test_full_and_draining_is_normal(bsm2_asm1):
    """At the upper limit but draining (release > inflow), release normally."""
    tank = _tank(bsm2_asm1, output_flow=600.0)
    state = _state(tank, bsm2_asm1, V=0.9 * 160.0)
    s = inlet_stream(bsm2_asm1, 400.0)
    outs = tank.compute_outputs(0.0, state, s, None)
    assert float(outs["out"].Q) == pytest.approx(600.0)
    assert float(outs["bypass"].Q) == pytest.approx(0.0, abs=0)
    assert float(tank.rhs(0.0, state, s, None)[-1]) == pytest.approx(400.0 - 600.0)


@pytest.mark.parametrize("V,Qin,Qout", [
    (0.1 * 160.0, 400.0, 600.0),          # at the empty level: the full request
    (0.1 * 160.0 - 0.8, 400.0, 500.0),    # half-way down the 1.6 m³ band
    (0.1 * 160.0 - 1.6, 400.0, 400.0),    # below the band: what arrives, level held
    (0.05 * 160.0, 700.0, 600.0),         # fed more than the request: the request
])
def test_empty_regime_releases_at_most_the_inflow(bsm2_asm1, V, Qin, Qout):
    """Below the lower limit the release ramps, over 1 % of the volume, from the
    request down to the inflow, so a tank released faster than it is fed holds
    its level instead of switching its pump on and off (#1418)."""
    tank = _tank(bsm2_asm1, output_flow=600.0)
    state = _state(tank, bsm2_asm1, V=V)
    s = inlet_stream(bsm2_asm1, Qin)
    outs = tank.compute_outputs(0.0, state, s, None)
    assert float(outs["out"].Q) == pytest.approx(Qout, rel=1e-12)
    assert float(outs["bypass"].Q) == pytest.approx(0.0, abs=0)
    assert float(tank.rhs(0.0, state, s, None)[-1]) == pytest.approx(Qin - Qout, rel=1e-12, abs=0)


def _lone_tank(simple_model, **settings):
    """A 50 m³ tank, half full, fed 10 m³/d: a release above 10 drains it."""
    plant = aquakin.plant.Plant("p", time_unit="s")
    plant.add_unit(StorageTank("store", simple_model, volume=50.0, **settings))
    plant.add_influent("feed", constant_feed(simple_model, Q=10.0, C=(1.0, 2.0)), to="store.in")
    return plant


@pytest.mark.parametrize("volume, flow, start", [(1000.0, 100.0, 5.0), (100.0, 1e4, 300.0)],
                         ids=["large tank", "fast and late"])
def test_an_empty_tank_fills_from_its_first_inflow(simple_model, volume, flow, start):
    """Its concentrations change at Q/V, unbounded as V leaves 0, which stopped the
    solve at the first inflow (#2101). It holds the water and the mass that came in,
    whatever concentrations the empty tank was given."""
    plant = aquakin.plant.Plant("p", time_unit="d")
    plant.add_unit(SetpointSplitter("pump", simple_model, {"on": f"{flow}*step(t-{start})"},
                                    remainder_port="rest"))
    plant.add_unit(StorageTank("store", simple_model, volume=volume, initial_fraction=0.0))
    plant.add_influent("feed", constant_feed(simple_model, Q=2.0 * flow, C=(3.0, 2.0)), to="pump")
    plant.connect("pump.on", "store.in")
    filled = 0.3 * volume / flow
    sol = plant.solve((0.0, start + filled), t_eval=jnp.asarray([0.0, start + filled]))
    *held, level = np.asarray(sol.unit_state("store"))[-1]
    assert level == pytest.approx(0.3 * volume, rel=1e-6)
    np.testing.assert_allclose(np.asarray(held) * level, np.asarray([3.0, 2.0]) * flow * filled, rtol=2e-6)


def test_an_empty_tank_keeps_its_initial_concentrations_until_water_comes_in(simple_model):
    """The feed mixes with at least a millionth of the tank, F: the rest of the way to
    the feed's concentration is exp(-V/F) up to V = F, then F/(eV)."""
    plant = aquakin.plant.Plant("p", time_unit="s")
    plant.add_unit(StorageTank("store", simple_model, volume=1000.0, initial_fraction=0.0,
                               initial_concentrations=jnp.asarray([6.0, 0.0])))
    plant.add_influent("feed", constant_feed(simple_model, Q=100.0, C=(10.0, 0.0)), to="store")
    held = np.asarray([0.0, 5e-4, 9.1e-4, 0.127, 10.0])
    sol = plant.solve((0.0, 0.1), t_eval=jnp.asarray(held / 100.0))
    state = np.asarray(sol.unit_state("store"))
    np.testing.assert_allclose(state[:, -1], held, rtol=1e-6, atol=1e-12)
    floor = 1e-3
    left = np.where(held < floor, np.exp(-held / floor), floor / (np.e * np.maximum(held, floor)))
    np.testing.assert_allclose(10.0 - state[:, 0], 4.0 * left, atol=2e-5)


# The empty level of a 50 m³ tank (10 %) and the level it holds at, one 1 % band
# below it, once released faster than it is fed.
EMPTY, HOLD = 5.0, 4.5


@pytest.mark.parametrize("settings", [
    {"output_flow": 15.0},
    {"level_setpoint": 25.0, "level_gain": 0.1, "output_flow_bias": 15.0},
], ids=["fixed release", "level control"])
def test_a_tank_drained_to_its_empty_level_holds_there(simple_model, settings):
    """Released faster than it is fed, the tank reaches its empty level and from
    there releases what arrives, holding its level, rather than stopping the
    solve with a release that switches on and off at the gate (#1418)."""
    plant = _lone_tank(simple_model, **settings)
    sol = plant.solve((0.0, 10.0), t_eval=jnp.linspace(0.0, 10.0, 11),
                      integrator=aquakin.IntegratorConfig(max_steps=20_000))
    V = sol.unit_state("store")[:, -1]
    assert float(V[-1]) == pytest.approx(HOLD, rel=1e-6)
    assert float(jnp.min(V)) >= HOLD * (1 - 1e-6)
    assert float(sol.stream("store.out").Q[-1]) == pytest.approx(10.0, rel=1e-6)


@pytest.mark.parametrize("inflow", [0.0, 10.0])
@pytest.mark.parametrize("empty_fraction", [0.0, 0.005, 0.015])
def test_a_tank_emptied_to_its_bottom_releases_no_more_than_it_held(simple_model, empty_fraction, inflow):
    """The band the release is cut off over lay below the empty level, so with
    that level near the bottom the tank held a negative volume: water it never
    had. It holds one band (0.5 of 50 m³), fed or not."""
    plant = _lone_tank(simple_model, output_flow=110.0, empty_fraction=empty_fraction)
    plant.influents["feed"].Q = jnp.full_like(plant.influents["feed"].Q, inflow)
    t = jnp.concatenate([jnp.linspace(0.0, 0.5, 1001), jnp.asarray([5.0])])
    sol = plant.solve((0.0, 5.0), t_eval=t, integrator=aquakin.IntegratorConfig(max_steps=20_000))
    V, released = np.asarray(sol.unit_state("store"))[:, -1], np.asarray(sol.stream("store.out").Q)
    assert V.min() > 0.0 and V[-1] == pytest.approx(0.5, rel=1e-6)
    # Water balance while it empties: what left is what it held and was fed.
    left = np.trapezoid(released[:-1], np.asarray(t)[:-1])
    assert left == pytest.approx(25.0 + inflow * 0.5 - V[-2], rel=1e-3)
    assert released[-1] == pytest.approx(inflow, abs=1e-4)


def test_the_empty_hold_has_the_right_gradient(simple_model):
    """The release ramps continuously into the hold, so the level's derivative
    through it is exact. With release ``q`` and inflow 10 the tank falls at
    ``q - 10`` to the empty level, reached at ``t1 = 20/(q - 10)``; over the band
    below it the release is ``10 + (q - 10)(V - 4.5)/0.5``, so
    ``V = 4.5 + 0.5 exp(-2 (q - 10)(t - t1)) = 4.5 + 0.5 exp(40 - 2 (q - 10) t)``.
    At ``t = 4.1`` and ``q = 15``: ``V = 4.5 + 0.5/e`` and ``dV/dq = -4.1/e``."""
    plant = _lone_tank(simple_model, output_flow=15.0)
    i = plant.parameter_index("store.output_flow")
    p0 = plant.default_parameters()

    def level(q):
        sol = plant.solve((0.0, 4.1), params=p0.at[i].set(q), t_eval=jnp.asarray([0.0, 4.1]),
                          rtol=1e-8, integrator=aquakin.IntegratorConfig(max_steps=20_000))
        return sol.unit_state("store")[-1, -1]

    e = float(jnp.exp(1.0))
    assert float(level(15.0)) == pytest.approx(HOLD + 0.5 / e, rel=1e-5)
    assert float(jax.grad(level)(15.0)) == pytest.approx(-4.1 / e, rel=1e-3)


# A 50 m³ tank fed 10 m³/d that fills (release 4), starts too full, empties
# (release 15) or is in balance, and the level it settles at: full (90 %), the
# hold below empty, or where it started.
SETTLES = {"fills": (4.0, 0.5, 45.0), "too full": (4.0, 0.98, 45.0),
           "empties": (15.0, 0.5, HOLD), "nearly empty": (15.0, 0.03, HOLD), "in balance": (10.0, 0.5, 25.0)}


@pytest.mark.parametrize("release, start, level", SETTLES.values(), ids=SETTLES)
def test_a_tanks_steady_level_is_the_one_a_long_run_reaches(simple_model, release, start, level):
    """Any level above full counted as steady, and any below empty, so the steady
    solve stopped wherever its last step left it: 53.9 m³ in a tank of 50."""
    plant = _lone_tank(simple_model, output_flow=release, initial_fraction=start)
    steady = plant.steady_state()
    assert bool(steady.converged)
    assert float(steady.state[-1]) == pytest.approx(level, rel=1e-6)
    sol = plant.solve((0.0, 90.0), t_eval=jnp.asarray([0.0, 90.0]))
    assert float(sol.unit_state("store")[-1, -1]) == pytest.approx(level, rel=1e-6)


FORWARD = aquakin.DifferentiationConfig(mode="forward", method="through_solve")


@pytest.mark.parametrize("rtol", [1e-4, 1e-9])
@pytest.mark.parametrize("start, slope", [(0.5, 0.0247), (0.98, 0.0)], ids=["fills", "too full"])
def test_derivatives_hold_while_a_tank_rests_at_full(simple_model, start, slope, rtol):
    """A tank full since t = 8 keeps its contents, so at t = 30 their derivative by its
    volume is still the one at the fill (0.0247 for B, by finite differences; 0 for one
    that only spilled). Reverse mode picked up the filling side's slope at some steps:
    1.0 to 3.6, by the tolerance."""
    plant = _lone_tank(simple_model, output_flow=5.0, initial_fraction=start, size_parameters=True)
    p0, y0 = plant.default_parameters(), plant.initial_state()
    at = plant.parameter_index("store.volume")

    def held(volume, diff):
        sol = plant.solve((0.0, 30.0), params=p0.at[at].set(volume), y0=y0, rtol=rtol,
                          t_eval=jnp.asarray([30.0]), diff=diff)
        return sol.unit_state("store")[-1, 1]

    reverse = jax.grad(held)(50.0, aquakin.DifferentiationConfig())
    forward = jax.jacfwd(held)(50.0, FORWARD)
    np.testing.assert_allclose([reverse, forward], slope, rtol=5e-3, atol=1e-5)


@pytest.mark.parametrize("mode", ["reverse", "forward"])
@pytest.mark.parametrize("by", ["output_flow", "volume"])
@pytest.mark.parametrize("start", [0.5, 0.98], ids=["fills", "too full"])
def test_a_full_tank_gives_the_derivatives_of_the_tanks_downstream(simple_model, start, by, mode):
    """When a tank fills, its release stops and the feed takes the bypass, at a time its
    settings decide. The derivatives of the tanks that receive the two left that out in
    both modes, and by the volume reverse mode then drifted for as long as the tank
    stayed full. Here it is full from t = 8 at the latest to t = 40."""
    plant = _lone_tank(simple_model, output_flow=5.0, initial_fraction=start, size_parameters=True)
    for outlet in ("out", "bypass"):
        plant.add_unit(CSTRUnit(f"on_{outlet}", simple_model, 400.0, ["in"], conditions={"T": 293.15}))
        plant.connect(f"store.{outlet}", f"on_{outlet}.in")
    p0, y0 = plant.default_parameters(), plant.initial_state()
    p0 = p0.at[0].set(0.001)  # slow decay, so that what arrived is still there
    at = plant.parameter_index(f"store.{by}")
    diff = FORWARD if mode == "forward" else aquakin.DifferentiationConfig()

    def held(value, rtol=1e-6, **options):
        sol = plant.solve((0.0, 40.0), params=p0.at[at].set(value), y0=y0, rtol=rtol,
                          t_eval=jnp.asarray([40.0]), **options)
        return jnp.concatenate([sol.unit_state(f"on_{outlet}")[-1] for outlet in ("out", "bypass")])

    here = float(p0[at])
    step = 2e-3 * here
    differences = (held(here + step, 1e-10) - held(here - step, 1e-10)) / (2.0 * step)
    assert start > 0.9 or float(jnp.max(jnp.abs(differences))) > 1e-3
    derivative = (jax.jacfwd if mode == "forward" else jax.jacrev)(lambda x: held(x, diff=diff))(here)
    np.testing.assert_allclose(derivative, differences, rtol=5e-3, atol=2e-5)


@pytest.mark.parametrize("setpoint", [44.55, 44.75, 44.95])
def test_a_level_held_just_below_full_bypasses_nothing(simple_model, setpoint):
    """A control that holds the level in the last 1 % below full (45 m³) never lets the
    tank fill, so the whole feed goes through it: by balance, 600 m³ in 60 d less what
    raises the level. The feed turned to the bypass there, 5 of 10 m³/d for good."""
    plant = _lone_tank(simple_model, level_setpoint=setpoint, level_gain=2.0, output_flow_bias=10.0)
    t = jnp.linspace(0.0, 60.0, 1201)
    sol = plant.solve((0.0, 60.0), t_eval=t)
    assert float(jnp.max(sol.stream("store.bypass").Q)) == 0.0
    np.testing.assert_allclose(
        jnp.trapezoid(sol.stream("store.out").Q, t), 600.0 - (setpoint - 25.0), rtol=1e-4)
    state = plant.steady_state().state
    outlets = plant.outputs_at(0.0, state)
    np.testing.assert_allclose(state[-1], setpoint, rtol=1e-6)
    np.testing.assert_allclose(
        [outlets["store", "out"].Q, outlets["store", "bypass"].Q], [10.0, 0.0], rtol=1e-5)


@pytest.mark.parametrize("start", [0.5, 0.95, 0.99], ids=["half full", "at its setpoint", "above it"])
def test_a_level_setpoint_above_full_gives_way_to_the_full_level(simple_model, start):
    """The full level is the tank's limit: with a setpoint above it (47.5 of 45 m³) the
    tank settles at full and bypasses its feed, from wherever it starts, in a long run
    and in the steady solve, which stayed at 47.5."""
    plant = _lone_tank(simple_model, level_setpoint=47.5, level_gain=2.0, output_flow_bias=10.0,
                       initial_fraction=start)
    sol = plant.solve((0.0, 60.0), t_eval=jnp.asarray([0.0, 60.0]))
    for state in (sol.state[-1], plant.steady_state().state):
        assert float(state[-1]) == pytest.approx(45.0, rel=1e-6)
        assert float(plant.outputs_at(0.0, state)["store", "bypass"].Q) == pytest.approx(10.0, rel=1e-4)


def test_a_full_tanks_slopes_lead_the_steady_solve_to_its_level(simple_model):
    """A steady solve steps past full: the level must fall faster the higher it is
    (6 m³/d of excess feed per 0.5 m³ band), or the step back misses too. At full
    the contents stand still, so their rows are zero, which the solve tells from a
    drifting state; BSM2's reject tank failed on both and fell back to a long run."""
    tank = StorageTank("store", simple_model, volume=50.0, output_flow=4.0)
    feed = inlet_stream(simple_model, 10.0)

    def slopes(level):
        state = jnp.asarray([7.0, 0.3, level])
        return jax.jacfwd(lambda y: tank.rhs(0.0, y, feed, None))(state)

    np.testing.assert_array_equal(slopes(45.0)[:2], 0.0)
    for level in (44.8, 45.0, 45.2, 80.0):
        assert float(slopes(level)[2, 2]) == pytest.approx(-12.0)


def test_a_tank_at_its_lower_limit_does_not_hold_up_the_plant():
    """A tank that is not fed drains to its lower limit at day 2.5 and rests there. The
    release had a kink at that level, and with a biofilm tank in the plant the solve
    then used up its steps."""
    asm1 = aquakin.load_model("asm1")
    warm = {"T": 293.15}
    plant = aquakin.plant.Plant("p", time_unit="d")
    plant.add_unit(SetpointSplitter("pump", asm1, {"on": 0.0}, remainder_port="rest"))
    plant.add_unit(StorageTank("store", asm1, volume=189.3, output_flow=44.82, initial_fraction=0.6709))
    plant.add_unit(CSTRUnit("bin", asm1, 50.0, ["overflow", "release"], conditions=warm))
    plant.add_unit(IFASUnit("ifas", asm1, volume=555.4, conditions=warm, input_port_names=["in"],
                            aeration=Aeration(kla=151.8), specific_surface_area=500.0,
                            fill_fraction=0.4, biofilm_thickness=2e-4, n_layers=2))
    feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.3, "XB_H": 28.17, "SNH": 31.56,
            "SND": 6.95, "XND": 10.59, "SALK": 7.0}
    plant.add_influent("feed", asm1.influent(feed, Q=1000.0), to="pump")
    plant.connect("pump.on", "store.in")
    plant.connect("pump.rest", "ifas.in")
    plant.connect("store.bypass", "bin.overflow")
    plant.connect("store.out", "bin.release")
    sol = plant.solve((0.0, 4.0), t_eval=jnp.asarray([0.0, 4.0]),
                      integrator=aquakin.IntegratorConfig(max_steps=2000))
    assert float(sol.unit_state("store")[-1, -1]) == pytest.approx(0.09 * 189.3, rel=1e-6)


@pytest.mark.parametrize("derivative", [jax.jacrev, jax.jacfwd], ids=["reverse", "forward"])
def test_a_tank_that_filled_has_the_right_derivatives(simple_model, derivative):
    """It holds 90 % of its volume whatever it releases, so the level's derivative
    is 0.9 by the volume and 0 by the release. The switch at the full level gave
    0 and -6.67, those of a tank still filling."""
    plant = _lone_tank(simple_model, output_flow=4.0, size_parameters=True)
    p0 = plant.default_parameters()
    at = jnp.asarray([plant.parameter_index("store.volume"), plant.parameter_index("store.output_flow")])
    diff = aquakin.DifferentiationConfig()
    if derivative is jax.jacfwd:
        diff = aquakin.DifferentiationConfig(mode="forward", method="through_solve")

    def level(x):
        sol = plant.solve((0.0, 20.0), params=p0.at[at].set(x), t_eval=jnp.asarray([20.0]),
                          diff=diff)
        return sol.unit_state("store")[-1, -1]

    np.testing.assert_allclose(derivative(level)(p0[at]), [0.9, 0.0], atol=1e-5)


@pytest.mark.parametrize("V,Qreq,Qin", [
    (80.0, 200.0, 500.0), (144.0, 0.0, 438.0), (144.0, 600.0, 400.0),
    (16.0, 600.0, 400.0)])
def test_flow_volume_conservation(bsm2_asm1, V, Qreq, Qin):
    """out + bypass + dV/dt == Q_in in every regime (nothing created/lost)."""
    tank = _tank(bsm2_asm1, output_flow=Qreq)
    state = _state(tank, bsm2_asm1, V)
    s = inlet_stream(bsm2_asm1, Qin)
    outs = tank.compute_outputs(0.0, state, s, None)
    dV = float(tank.rhs(0.0, state, s, None)[-1])
    total = float(outs["out"].Q) + float(outs["bypass"].Q) + dV
    assert total == pytest.approx(Qin)


def test_flow_outputs_match_compute_outputs(bsm2_asm1):
    """The flow-model rule agrees with the concentration-stage flows."""
    tank = _tank(bsm2_asm1, output_flow=200.0)
    state = _state(tank, bsm2_asm1, V=80.0)
    flows = tank.flow_outputs({"in": jnp.asarray(500.0)}, None, FlowContext(state=state))
    outs = tank.compute_outputs(0.0, state, inlet_stream(bsm2_asm1, 500.0), None)
    assert float(flows["out"]) == pytest.approx(float(outs["out"].Q))
    assert float(flows["bypass"]) == pytest.approx(float(outs["bypass"].Q), rel=1e-6, abs=0)


@pytest.mark.parametrize("ctx", [None, FlowContext(state=None)])
def test_flow_outputs_without_the_state_names_it(bsm2_asm1, ctx):
    """The level-gated split needs the tank's own state; without it the unit
    says so, naming itself, rather than failing on ``None``."""
    tank = _tank(bsm2_asm1, output_flow=200.0)
    with pytest.raises(ValueError, match="unit 'store' splits its flow by its own state"):
        tank.flow_outputs({"in": jnp.asarray(500.0)}, None, ctx)


# ----- Wired BSM2 plant with reject storage -------------------------------


@pytest.fixture(scope="module")
def storage_run(bsm2_asm1, adm1):
    plant = build_bsm2(bsm2_asm1, adm1, reject=RejectStorage())
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1))
    params = bsm2_parameters(bsm2_asm1, adm1)
    y0 = bsm2_warm_start(plant)
    sol = plant.solve((0.0, 80.0), t_eval=jnp.array([0.0, 80.0]),
                      params=params, y0=jnp.asarray(y0),
                      rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=500_000))
    return plant, sol, params


def test_storage_plant_is_finite_and_healthy(storage_run):
    plant, sol, _ = storage_run
    assert jnp.all(jnp.isfinite(sol.state))
    assert "reject_storage" in plant.units
    # Nitrifying activated sludge sustained through the storage-routed reject.
    assert float(sol.C_named("tank5", "XB_H")[-1]) > 1000.0
    assert float(sol.C_named("tank5", "SNH")[-1]) < 5.0


def test_storage_fills_and_bypasses_all_reject(storage_run):
    """Open-loop (zero release): the tank fills to its upper limit and bypasses
    the whole reject stream, so it is a faithful pass-through at steady state."""
    plant, sol, params = storage_run
    V = float(sol.unit_state("reject_storage")[-1, -1])
    assert pytest.approx(0.9 * 160.0, abs=1.0) == V  # full level
    bypass = plant.stream(sol, "reject_storage.bypass", params)
    released = plant.stream(sol, "reject_storage.out", params)
    reject_in = plant.stream(sol, "reject_mix.out", params)
    assert float(released.Q[-1]) == pytest.approx(0.0, abs=1e-6)
    assert float(bypass.Q[-1]) == pytest.approx(float(reject_in.Q[-1]), rel=1e-6)


def test_grad_through_storage_plant_matches_finite_difference(bsm2_asm1):
    """jax.grad flows through a StorageTank solve. The tank rhs divides by the
    liquid volume (1/V) -- exactly the kind of reverse-mode division where a NaN
    gradient could hide -- so differentiate a short solve w.r.t. the initial state
    (which includes V) and check it is finite and matches a central finite
    difference."""
    import jax

    from aquakin.plant import Plant
    plant = Plant("t", time_unit="d")
    plant.add_unit(StorageTank(name="store", model=bsm2_asm1, volume=160.0,
                               output_flow=50.0))
    plant.add_influent("feed", bsm2_asm1.influent({"SS": 60.0}, Q=100.0), to="store.in")
    y0 = plant.initial_state()

    def loss(y0_):
        # jax_adjoint (reverse-mode through the solve) is the right backend for a
        # small non-stiff storage plant and exercises the 1/V reverse division.
        # (stable_adjoint w.r.t. y0 currently leaks a tracer -- issue #420.)
        sol = plant.solve((0.0, 1.0), t_eval=jnp.array([1.0]), y0=y0_,
                          diff=aquakin.DifferentiationConfig(
                              mode="reverse", method="through_solve"))
        return jnp.sum(sol.state)

    g = jax.grad(loss)(y0)
    assert jnp.all(jnp.isfinite(g))
    # Central finite difference of the same loss along the volume alone (the 1/V
    # division) and along the whole initial state, with a step of 1e-4 of the
    # state's norm; the two agree to about 1e-6.
    for v in (jnp.zeros_like(y0).at[-1].set(1.0), y0):
        h = 1e-4 * float(jnp.linalg.norm(y0)) / float(jnp.linalg.norm(v))
        fd = (loss(y0 + h * v) - loss(y0 - h * v)) / (2.0 * h)
        assert float(jnp.dot(g, v)) == pytest.approx(float(fd), rel=1e-5)
