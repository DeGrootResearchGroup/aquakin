"""Recycle loops of stateless units under an influent whose flow varies (#1913).

A feed into a mixer and a splitter, with a pump back to the mixer: the loop
passes the feed through unchanged, whatever the pump, so a tank behind it holds
what the same tank fed directly holds. The recycle's concentration (and
temperature) then depends on the feed's flow through the mixer's weights, and a
map of it kept from the start of the solve is wrong as soon as the flow moves.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.mixer import MixerUnit, SetpointSplitter

STEP = "10 + 10*step(t - 10)"
T_FEED = 290.0


def _feed(model, Q):
    """A feed of A = 1 at 290 K whose flow is an expression, or its samples."""
    if isinstance(Q, str):
        return InfluentExpression(model, Q=Q, composition={"A": 1.0}, T=T_FEED)
    t = jnp.asarray([0.0, 10.0, 10.001, 40.0])
    return InfluentSeries(t=t, Q=jnp.asarray(Q), C=jnp.tile(jnp.asarray([1.0, 0.0]), (4, 1)),
                          model=model, T=jnp.full(4, T_FEED))


def _plant(model, Q, pump, **options):
    """A 100-volume tank fed directly (``pump=None``) or through the loop."""
    plant = Plant("loop", time_unit="s", **options)
    plant.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    if pump is None:
        plant.add_influent("feed", _feed(model, Q), to="tank.inlet")
        return plant
    plant.add_unit(MixerUnit("mix", ["fresh", "back"], model))
    plant.add_unit(SetpointSplitter("split", model, output_port_flows={"back": pump},
                                    remainder_port="out"))
    plant.connect("mix", "split")
    plant.connect("split.back", "mix.back")
    plant.connect("split.out", "tank.inlet")
    plant.add_influent("feed", _feed(model, Q), to="mix.fresh")
    return plant


def _states(plant):
    sol = plant.solve((0.0, 40.0), t_eval=jnp.asarray([20.0, 40.0]),
                      integrator=aquakin.IntegratorConfig(rtol=1e-10, atol=1e-12))
    return sol, np.asarray(sol.state)


@pytest.mark.parametrize("Q, pump, options", [
    (STEP, 1000.0, {}),                         # the refinement stopped at its cap: 0.753, 0.376
    ("1 + 9*step(t - 10)", 300.0, {}),
    (STEP, 30.0, {"recycle_tol": None}),        # nothing repaired it
    ("10*(1 + 0.5*sin(t/5))", 30.0, {"recycle_tol": None}),
    ([10.0, 10.0, 20.0, 20.0], 30.0, {"recycle_tol": None}),
], ids=["tight loop", "tighter loop", "fixed passes", "sine", "samples"])
def test_a_loop_that_passes_its_feed_through_changes_nothing(simple_model, Q, pump, options):
    """The tank behind the loop holds what it holds without it, and the feed's
    temperature reaches it."""
    _, direct = _states(_plant(simple_model, Q, None))
    plant = _plant(simple_model, Q, pump, **options)
    sol, looped = _states(plant)
    np.testing.assert_allclose(looped, direct, rtol=1e-6)
    np.testing.assert_allclose(plant.stream(sol, "split.out").T, T_FEED, rtol=1e-9)


def test_the_loops_maps_are_kept_only_under_a_steady_flow(simple_model):
    """A constant flow keeps the maps, which cost the most to rebuild; a varying
    one keeps neither, whichever way the influent is written."""
    for Q, kept in (("10", True), ([10.0] * 4, True), (STEP, False), ([10.0, 10.0, 20.0, 20.0], False)):
        plant = _plant(simple_model, Q, 30.0)
        _states(plant)
        assert plant._recycle.cache_flags()[:2] == (kept, kept), Q


def test_a_loop_through_a_tank_keeps_its_concentration_map_under_a_varying_flow(simple_model):
    """A tank's outlet is its state, so no concentration goes round the loop and
    its map is zero for every flow; the temperature does go round, through a tank
    that holds none, and its map is rebuilt."""
    def plant(T):
        p = Plant("tank loop", time_unit="s", recycle_tol=None)
        p.add_unit(CSTRUnit("tank", simple_model, volume=100.0, input_port_names=["feed", "back"],
                            conditions={"T": 293.15}))
        p.add_unit(SetpointSplitter("split", simple_model, output_port_flows={"back": 30.0},
                                    remainder_port="out"))
        p.connect("tank", "split")
        p.connect("split.back", "tank.back")
        p.add_influent("feed", InfluentExpression(simple_model, Q=STEP, composition={"A": 1.0}, T=T),
                       to="tank.feed")
        return p

    warm = plant(T_FEED)
    sol, _ = _states(warm)
    assert warm._recycle.cache_flags()[:2] == (True, False)
    np.testing.assert_allclose(warm.stream(sol, "split.out").T, T_FEED, rtol=1e-9)
    cold = plant(None)
    _states(cold)
    assert cold._recycle.cache_flags()[:2] == (True, True)


def test_what_makes_an_influents_flow_vary(simple_model):
    """The flow alone: a varying temperature or composition leaves the weights
    of a mixer alone. An expression over constants does not vary in time."""
    def expression(**kw):
        return InfluentExpression(simple_model, **{"Q": 10.0, "composition": {"A": 1.0}, **kw})

    assert not expression().flow_varies()
    assert not expression(Q="q0*2", constants={"q0": 5.0}).flow_varies()
    assert not expression(composition={"A": "1 + step(t)"}, T="290 + sin(t)").flow_varies()
    assert expression(Q="q0*(1 + t)", constants={"q0": 5.0}).flow_varies()
    assert not _feed(simple_model, [10.0] * 4).flow_varies()
    assert _feed(simple_model, [10.0, 10.0, 10.0, 11.0]).flow_varies()
    seen = []
    jax.jit(lambda q: seen.append(_feed(simple_model, q).flow_varies()) or q)(jnp.full(4, 10.0))
    assert seen == [True]  # a traced flow cannot be read
