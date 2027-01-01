"""``Plant.steady_state`` ends in the steady state the plant reaches from its start (#2198).

Both plants have a healthy and a failed stable steady state, and settle healthy in time
from every start used here. Where the search did not follow the plant's path it ended in
the failed one from some of them, reported converged.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import ADM1DigesterUnit, InfluentSeries, Plant
from aquakin.plant.bsm import bsm1_warm_start, build_bsm1, build_bsm1_closed_loop
from tests import jit_maps

BSM1_FEED = dict(
    SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59, SALK=7.0
)


def _moved(start, share, seed):
    """``start`` with every value moved by up to ``share`` of itself."""
    y0 = np.asarray(start)
    return jnp.asarray(y0 * (1.0 + share * np.random.default_rng(seed).uniform(-1.0, 1.0, y0.size)))


def _search(plant, y0):
    found = plant.steady_state(y0=y0, fallback=False, check_washout=False)
    assert found.converged and found.method == "ptc"
    return found.state


def test_a_digester_fed_acetate_stays_healthy(adm1):
    """Acetate 0.040 kg COD/m3, against 20 (all of the feed's) and pH 4.6 where it sours."""
    plant = Plant("acetate", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="dig", model=adm1, volume=2000.0))
    feed = InfluentSeries.constant(adm1, Q=100.0, S_ac=20.0, S_su=0.0, S_IN=0.02, S_IC=0.02, S_cat=0.1)
    plant.add_influent("feed", feed, to="dig")
    start = plant.initial_state()
    starts = [start, *(_moved(start, 0.2, seed) for seed in range(12))]
    in_time = plant.solve((0.0, 2000.0), t_eval=jnp.array([2000.0]), y0=starts[1]).state[-1]
    acetate = adm1.species_index["S_ac"]
    assert float(in_time[acetate]) == pytest.approx(0.040, abs=1e-3)
    for y0 in starts:
        np.testing.assert_allclose(_search(plant, y0)[acetate], in_time[acetate], rtol=1e-4)


def test_bsm1_with_two_step_nitrification_keeps_its_nitrifiers():
    """In tank 5, both nitrifiers and little ammonia, against none and 40 g N/m3."""
    model = aquakin.load_model("asmn_n2o")
    plant = build_bsm1_closed_loop(model)
    plant.add_influent("feed", model.influent(BSM1_FEED, Q=18446.0))
    start = plant.initial_state()
    healthy = _search(plant, start)
    tank5 = plant.named_state(healthy)["tank5"]
    assert tank5["XB_AOB"] > 50.0 and tank5["XB_NOB"] > 20.0 and tank5["SNH"] < 3.0
    for seed in range(6):
        found = _search(plant, _moved(start, 0.5, seed))
        np.testing.assert_allclose(found, healthy, rtol=1e-6, atol=1e-6)


@pytest.mark.slow
def test_bsm1_regrows_its_nitrifiers_in_a_sweep_from_the_last_answer(asm1):
    """At 0.4 of their usual growth rate the nitrifiers wash out, down to a trace. A search
    at the usual rate from that answer must end where the plant does, with 150 g COD/m3 of
    them in tank 5, and not stay washed out: with the default fallback, and by the
    continuation from the last answer."""
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent(BSM1_FEED, Q=18446.0))
    usual = plant.default_parameters()
    index = plant.parameter_index("asm1.muA")
    slow = usual.at[index].multiply(0.4)
    lost = plant.steady_state(slow, y0=bsm1_warm_start(plant))
    in_time = plant.solve((0.0, 1000.0), t_eval=jnp.array([1000.0]), y0=lost.state, params=usual).state[-1]

    def nitrifiers(state):
        return plant.named_state(state)["tank5"]["XB_A"]

    assert lost.converged and nitrifiers(lost.state) < 1e-3
    assert nitrifiers(in_time) == pytest.approx(150.0, abs=1.0)
    for more in ({}, {"continuation_from": (slow, lost.state)}):
        back = plant.steady_state(usual, y0=lost.state, **more)
        assert back.converged
        np.testing.assert_allclose(back.state, in_time, rtol=1e-3, atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("setting, changes", [
    ("underflow_Q", (1500.0, 2500.0, 4000.0, 2500.0, 1500.0)),
    (".T", (-10.0, -12.0, -14.0, -12.0, -10.0)),
])
def test_bsm1_regrows_its_nitrifiers_after_several_washed_out_points(asm1, setting, changes):
    """Two sweeps through five washed-out points and back, each search from the last answer.
    Each point lowered the trace of nitrifiers further, to about 1e-20 g COD/m3, and the
    last one was reported converged without them."""
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent(BSM1_FEED, Q=18446.0))
    usual = plant.default_parameters()
    named = [i for i, name in enumerate(plant.parameter_names()) if name.endswith(setting)]
    healthy = plant.steady_state(usual, y0=bsm1_warm_start(plant))
    found = healthy
    for change in (*changes, 0.0):
        found = plant.steady_state(usual.at[jnp.array(named)].add(change), y0=found.state)
        assert found.converged
    np.testing.assert_allclose(found.state, healthy.state, rtol=1e-3, atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("route", ["forward", "continuation"])
def test_bsm1_regrows_its_nitrifiers_lost_on_another_route(asm1, route):
    """With few iterations the search fails and the forward run or the continuation gives
    the washed-out points of the sweep. The run left the nitrifiers at -1.8e-8 g COD/m3 and
    the continuation at zero, and the plant without them was reported converged at the
    usual growth rate."""
    jit_maps.release_compiled_programs()  # the module's plants map too many together
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent(BSM1_FEED, Q=18446.0))
    usual = plant.default_parameters()
    index = plant.parameter_index("asm1.muA")
    healthy = plant.steady_state(usual, y0=bsm1_warm_start(plant)).state
    if route == "forward":
        method, points, more = "ptc->forward", (0.1, 0.1), {"max_iter": 2}
    else:
        method, points = "continuation", (0.2,)
        more = {"max_iter": 15, "continuation_from": (usual, healthy)}
    y = healthy
    for share in points:
        lost = plant.steady_state(usual.at[index].multiply(share), y0=y, **more)
        assert lost.converged and lost.method == method
        y = lost.state
    assert 0.0 < plant.named_state(y)["tank5"]["XB_A"] < 1e-9
    back = plant.steady_state(usual, y0=y)
    assert back.converged
    np.testing.assert_allclose(back.state, healthy, rtol=1e-3, atol=1e-3)
