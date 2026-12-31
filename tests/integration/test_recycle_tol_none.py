"""``recycle_tol=None`` reuses a recycle map only where the wiring proves it constant (#2104).

With a tolerance, the refinement iterates the recycle streams until they close,
which corrects a map that went stale. With ``None`` nothing does, so a map kept
from the start of a solve is the answer, right or wrong. The loops below return
nothing at the start and half of a flow later, or never have a map that stands still.
"""


import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    InterfaceSettling,
    MixerUnit,
    PIController,
    Plant,
    RatioSplitter,
    SBRPhase,
    SBRUnit,
    SetpointSplitter,
    StorageTank,
    ThresholdSplitter,
)
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.recycle import _declares_constant_gain
from aquakin.plant.unit_group import UnitGroup
from aquakin.plant.units import FlowContext, ScheduledSetpointUnit
from tests.one_unit_plants import build_case, catalogue_kinds

T20 = {"T": 293.15}
T_EVAL = jnp.asarray([0.0, 20.0, 40.0, 60.0])
#: What a stale map gets wrong is far above it, and the solves' own error far below.
SAME = 1e-5


def _tank(name, model, ports=("in",)):
    return CSTRUnit(name, model, 100.0, list(ports), conditions=T20)


def _plant(model, Q, units, back, **options):
    """``feed -> mix -> units[0]``, half of the outlet ``back`` returned to ``mix``.
    A tank takes the other half, so what the loop returns is in a state."""
    plant = Plant("loop", time_unit="s", **options)
    plant.add_unit(MixerUnit("mix", ["fresh", "back"], model))
    for unit in units:
        plant.add_unit(unit)
    plant.add_unit(RatioSplitter("half", model, {"back": 0.5, "out": 0.5}))
    plant.add_unit(_tank("rest", model))
    feed = InfluentExpression(model, Q=Q, composition={"A": 1.0})
    plant.add_influent("feed", feed, to="mix.fresh")
    (port,) = units[0].input_ports
    plant.connect("mix", f"{units[0].name}.{port}")
    plant.connect(back, "half")
    plant.connect("half.back", "mix.back")
    plant.connect("half.out", "rest.in")
    return plant


def _threshold(model, **options):
    """The feed rises past the splitter's limit at ``t = 30``."""
    split = ThresholdSplitter("split", model, 15.0, "above", "below")
    plant = _plant(model, "10 + 10*step(t - 30)", [split, _tank("tank", model)],
                   "split.above", **options)
    plant.connect("split.below", "tank.in")
    return plant


def _storage(model, **options):
    """The tank fills, then overflows."""
    store = StorageTank("store", model, volume=200.0, output_flow=2.0)
    plant = _plant(model, "10", [store, _tank("tank", model)], "store.bypass", **options)
    plant.connect("store.out", "tank.in")
    return plant


def _sbr(model, **options):
    """The batch reactor's holding volume fills, then overflows."""
    phases = [SBRPhase("fill", 5.0, feed=True), SBRPhase("react", 10.0, mixed=True),
              SBRPhase("settle", 5.0, settle=True), SBRPhase("decant", 5.0, decant=True)]
    sbr = SBRUnit("sbr", model, phases, full_volume=100.0, decant_flow=10.0,
                  settling=InterfaceSettling(v_settle=2.0, area=10.0, remix_rate=1.0),
                  particulate_species=["B"], initial_fraction=0.5, conditions=T20,
                  feed="storage", feed_flow=10.0, storage_volume=60.0,
                  storage_initial_fraction=0.1)
    return _plant(model, "4", [sbr], "sbr.overflow", **options)


def _pump_loop(model, pump, **options):
    """A pump returning part of the tank's outlet to a mixer after the tank: a loop
    of stateless units, whose mixing weights follow the pump."""
    plant = Plant("pump", time_unit="s", **options)
    plant.add_unit(_tank("tank", model))
    plant.add_unit(MixerUnit("mix", ["fresh", "back"], model))
    plant.add_unit(pump)
    plant.add_unit(_tank("rest", model))
    feed = InfluentExpression(model, Q=10.0, composition={"A": 1.0})
    plant.add_influent("feed", feed, to="tank.in")
    plant.connect("tank", "mix.fresh")
    plant.connect("mix", "pump")
    plant.connect("pump.back", "mix.back")
    plant.connect("pump.out", "rest.in")
    return plant


def _controlled(model, **options):
    """The pump follows a controller of the tank's ``B``."""
    pump = SetpointSplitter("pump", model, {}, "out", flow_signals={"back": "q"})
    plant = _pump_loop(model, pump, **options)
    plant.add_unit(PIController("pi", model, "B", setpoint=0.4, Kp=50.0, Ti=5.0, Tt=3.0,
                                offset=5.0, out_min=0.0, out_max=50.0, signal_name="q"))
    plant.connect("tank", "pi.measured")
    return plant


def _timed(model, **options):
    """The pump starts at ``t = 30``."""
    pump = SetpointSplitter("pump", model, {"back": "30*step(t - 30)"}, "out")
    return _pump_loop(model, pump, **options)


class _OwnSplitter(ThresholdSplitter):
    """A user's unit with the threshold's rule, which declares nothing."""


def _own(model, **options):
    plant = _threshold(model, **options)
    plant.units["split"] = _OwnSplitter("split", model, 15.0, "above", "below")
    return plant


MOVING = {"threshold": _threshold, "storage": _storage, "sbr": _sbr,
          "controlled": _controlled, "timed": _timed, "undeclared": _own}


def _solve(plant):
    sol = plant.solve((0.0, 60.0), t_eval=T_EVAL,
                      integrator=aquakin.IntegratorConfig(rtol=1e-7, atol=1e-9))
    return np.asarray(sol.state)


def _afresh(plant):
    """The plant told that no map is constant, so each evaluation computes them."""
    recycle = plant._recycle
    plant.initial_state()  # laid out first: a structure change forgets the verdicts
    recycle._recycle_map_constant = recycle._recycle_T_map_constant = False
    recycle._flow_map_constant = False
    states = _solve(plant)
    assert plant._recycle.cache_flags() == (False, False, False)
    return states


@pytest.mark.parametrize("kind", MOVING)
def test_a_loop_whose_gain_moves_is_solved_as_with_its_maps_computed_at_every_step(
    kind, simple_model
):
    """The states with ``None`` are those of the solve that computes every map at
    every step. (Two compiled solves of an SBR's cycle take most of 20 s.)"""
    build = MOVING[kind]
    plant = build(simple_model, recycle_tol=None)
    got = _solve(plant)
    afresh = _afresh(build(simple_model, recycle_tol=None))
    scale = np.abs(afresh).max(axis=0) + 1e-12
    np.testing.assert_allclose(got / scale, afresh / scale, rtol=0, atol=SAME)
    assert plant._recycle.cache_flags()[2] is False


def test_a_threshold_loop_carries_the_flow_of_its_balance(simple_model):
    """Above the limit ``L`` the mixer's flow is ``Q + (Qm - L)/2``, so ``Qm = 2Q - L``."""
    plant = _threshold(simple_model, recycle_tol=None)
    sol = plant.solve((0.0, 60.0), t_eval=T_EVAL)
    np.testing.assert_allclose(sol.stream("mix.out").Q, [10.0, 10.0, 25.0, 25.0], rtol=1e-12)


def _ditch(model, extra=(), **options):
    """A tank with a pumped recycle and a fraction returned: gains that never move."""
    plant = Plant("ditch", time_unit="s", **options)
    plant.add_unit(_tank("tank", model, ("feed", "pumped", "share")))
    plant.add_unit(SetpointSplitter("pump", model, {"back": 30.0}, "out"))
    plant.add_unit(RatioSplitter("half", model, {"back": 0.5, "out": 0.5}))
    feed = InfluentExpression(model, Q="10 + 5*sin(t/5)", composition={"A": 1.0})
    plant.add_influent("feed", feed, to="tank.feed")
    plant.connect("tank", "pump")
    plant.connect("pump.back", "tank.pumped")
    plant.connect("pump.out", "half")
    plant.connect("half.back", "tank.share")
    last = "half.out"
    for unit in extra:
        plant.add_unit(unit)
        plant.connect(last, unit.name)
        last = f"{unit.name}.{unit.output_ports[0]}"
    return plant


def test_a_loop_of_declared_units_through_a_tank_keeps_its_maps(simple_model):
    """The proof reaches the common loops, also under a varying feed: pumps and
    fractions round a tank keep every map, and give the default's states."""
    plant = _ditch(simple_model, recycle_tol=None)
    got = _solve(plant)
    assert plant._recycle.cache_flags() == (True, True, True)
    np.testing.assert_allclose(got, _solve(_ditch(simple_model)), rtol=SAME)


def test_a_unit_no_recycle_passes_through_does_not_count(simple_model):
    """A threshold on the way out changes no recycle flow, so the maps are kept."""
    out = ThresholdSplitter("split", simple_model, 6.0, "above", "below")
    plant = _ditch(simple_model, [out], recycle_tol=None)
    _solve(plant)
    assert plant._recycle.cache_flags() == (True, True, True)


@pytest.mark.parametrize("kind", ["threshold", "storage"])
def test_setting_the_tolerance_to_none_forgets_what_the_probes_found(kind, simple_model):
    """With a tolerance the probes call the flow map constant, which is harmless
    there: the iteration closes the loop. The same plant switched to ``None`` must
    not keep that verdict, and then has the default's states."""
    plant = MOVING[kind](simple_model)
    default = _solve(plant)
    assert plant._recycle.cache_flags()[2] is True
    plant.recycle_tol = None
    scale = np.abs(default).max(axis=0) + 1e-12
    np.testing.assert_allclose(_solve(plant) / scale, default / scale, rtol=0, atol=SAME)
    assert plant._recycle.cache_flags()[2] is False


def test_a_subclass_with_its_own_flow_rule_does_not_inherit_the_declaration(simple_model):
    """The declaration is about the rule beside it. A subclass that keeps the rule
    keeps the declaration, and one that replaces it can declare its own."""

    class Same(RatioSplitter):
        pass

    class Own(RatioSplitter):
        def flow_outputs(self, input_flows, params, ctx=None):
            return super().flow_outputs(input_flows, params, ctx)

    class Declared(Own):
        constant_flow_gain = True

    class Withdrawn(RatioSplitter):
        constant_flow_gain = False

    ratios = {"back": 0.5, "out": 0.5}
    found = [_declares_constant_gain(cls("u", simple_model, ratios))
             for cls in (RatioSplitter, Same, Own, Declared, Withdrawn)]
    assert found == [True, True, False, True, False]


def _with_outlets():
    built = {kind: build_case(kind) for kind in catalogue_kinds()}
    return {kind: unit for kind, unit in built.items()
            if not isinstance(unit, UnitGroup) and list(unit.output_ports)}


UNITS = _with_outlets()


def test_the_units_whose_flow_gain_can_move():
    """Each other unit with an outlet declares a constant gain; a new kind joins
    one list or the other on purpose."""
    moving = {kind for kind, unit in UNITS.items() if not _declares_constant_gain(unit)}
    assert moving == {"sbr", "storage", "threshold_splitter"}


@pytest.mark.parametrize("kind", [k for k, u in UNITS.items() if _declares_constant_gain(u)])
def test_a_declared_gain_is_constant(kind):
    """The outlet flows change by the same amount per unit of each inflow at every
    inflow, state and time tried, for the declaration beside the rule."""
    unit = UNITS[kind]
    assert not (isinstance(unit, ScheduledSetpointUnit) and unit.scheduled_setpoints())
    rng = np.random.default_rng(0)
    y0 = np.asarray(unit.initial_state())
    gains = []
    for scale in (0.0, 1e-3, 1.0, 1e3, 1e6):
        ctx = FlowContext(state=jnp.asarray(y0 * scale + rng.uniform(0, scale, y0.size)),
                          t=jnp.asarray(37.0 * scale))
        base = {p: jnp.asarray(scale * rng.uniform()) for p in unit.input_ports}

        def flows(inflows, ctx=ctx):
            out = unit.flow_outputs(inflows, None, ctx)
            return np.asarray([float(out[p]) for p in unit.output_ports])

        step = scale + 1.0
        gains.append([(flows({**base, p: base[p] + step}) - flows(base)) / step for p in base])
    np.testing.assert_allclose(gains, np.broadcast_to(gains[0], np.shape(gains)), atol=1e-9)
