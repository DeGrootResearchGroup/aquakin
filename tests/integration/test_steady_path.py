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
from aquakin.plant.bsm import build_bsm1_closed_loop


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
    feed = dict(SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59, SALK=7.0)
    plant.add_influent("feed", model.influent(feed, Q=18446.0))
    start = plant.initial_state()
    healthy = _search(plant, start)
    tank5 = plant.named_state(healthy)["tank5"]
    assert tank5["XB_AOB"] > 50.0 and tank5["XB_NOB"] > 20.0 and tank5["SNH"] < 3.0
    for seed in range(6):
        found = _search(plant, _moved(start, 0.5, seed))
        np.testing.assert_allclose(found, healthy, rtol=1e-6, atol=1e-6)
