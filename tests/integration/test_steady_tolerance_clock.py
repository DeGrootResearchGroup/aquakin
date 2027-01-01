"""The same plant settles in the same steady state on every clock, at the default ``tol`` (#2016).

One aerated ASM1 tank with a residence time of 10 d, started with 1e-7 g/m³ of nitrifiers,
is run on clocks in days, hours, minutes and seconds. With a default ``tol`` of 1e-6 per
clock unit, the run on seconds stopped after 5 days and the search beside it, with next to no
nitrifiers and 31 g N/m³ of ammonia, where 0.245 is right; the run was reported converged.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import Aeration, CSTRUnit, InfluentSeries, Plant
from aquakin.plant.biogas import per_day_factor
from tests.model_variants import compiled, with_rates_on_another_clock
from tests.validation_coverage import MODELS_DIR

DAY = {"d": 1.0, "h": 24.0, "min": 1440.0, "s": 86400.0}


def _tank(asm1, time_unit):
    plant = Plant("p", time_unit=time_unit)
    plant.add_unit(CSTRUnit(
        name="tank", model=asm1, volume=1000.0, input_port_names=["inlet"], conditions={"T": 293.15},
        aeration=Aeration(kla=100.0 / per_day_factor(plant), do_sat=8.0)))
    # On the model's clock, days, whatever the plant's is.
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XB_H=10.0, SALK=7.0, Q=100.0)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant, plant.initial_state().at[asm1.species_index["XB_A"]].set(1e-7)


@pytest.fixture(scope="module")
def tanks(asm1):
    return {time_unit: _tank(asm1, time_unit) for time_unit in DAY}


@pytest.fixture(scope="module")
def settled(tanks):
    """The steady state, from the search on days at a far tighter ``tol``."""
    plant, y0 = tanks["d"]
    found = plant.steady_state(y0=y0, tol=1e-11, fallback=False)
    assert found.converged
    assert plant.named_state(found.state)["tank"]["XB_A"] == pytest.approx(4.4653, abs=1e-4)
    return np.asarray(found.state)


ROUTES = {
    "search": lambda plant, y0: plant.steady_state(y0=y0, fallback=False),
    "run": lambda plant, y0: plant.run_to_steady_state(y0=y0),
    "fallback": lambda plant, y0: plant.steady_state(y0=y0, max_iter=1),
}


@pytest.mark.parametrize("time_unit", DAY)
@pytest.mark.parametrize("route", ROUTES)
def test_every_clock_gives_the_steady_state(tanks, settled, time_unit, route):
    """A state moving by at most 1e-6 of itself per day, with a slowest mode of 10 d, is
    within about 1e-5 of the root; a state that washes out is measured by its start."""
    plant, y0 = tanks[time_unit]
    result = ROUTES[route](plant, y0)
    assert result.converged and result.residual * DAY[time_unit] <= 1e-6 * (1 + 1e-12)
    size = np.maximum(np.abs(settled), np.abs(np.asarray(y0)))
    np.testing.assert_allclose(np.asarray(result.state) / size, settled / size, rtol=0, atol=1e-4)


def test_a_plant_on_days_keeps_its_results_bit_for_bit(tanks):
    plant, y0 = tanks["d"]
    for default, given in [
        (plant.steady_state(y0=y0), plant.steady_state(y0=y0, tol=1e-6)),
        (plant.run_to_steady_state(y0=y0), plant.run_to_steady_state(y0=y0, tol=1e-6)),
    ]:
        np.testing.assert_array_equal(default.state, given.state)
        assert (default.residual, default.time, default.iterations) == (given.residual, given.time, given.iterations)


def test_a_tol_passed_is_on_the_plants_clock(tanks):
    """1e-6 per second is 0.0864 per day, which the tank meets long before it is steady."""
    plant, y0 = tanks["s"]
    loose = plant.run_to_steady_state(y0=y0, tol=1e-6)
    assert 1e-7 < loose.residual <= 1e-6
    assert loose.time / DAY["s"] < 20.0


def test_the_norm_test_stops_at_the_same_time_on_seconds(tanks):
    """The run stops at the end of the first step that meets the test, so its time differs by
    the steps, which are longer than a day there."""
    days, seconds = (tanks[u][0].run_to_steady_state(y0=tanks[u][1], criterion="norm") for u in ("d", "s"))
    for run in (days, seconds):  # it stops before the tank is at rest, which the check says
        assert not run.converged
        assert [f.name for f in run.check.findings if f.status == "failed"] == ["at rest"]
    assert seconds.time / DAY["s"] == pytest.approx(days.time, rel=0.2)


def test_a_continuation_on_seconds_is_held_to_the_same_test(tanks, settled):
    """The continuation's last point is not refined, so its residual shows its ``tol``."""
    plant, y0 = tanks["s"]
    usual = plant.default_parameters()
    known = usual.at[plant.parameter_index("asm1.muA")].multiply(1.1)
    start = plant.steady_state(known, y0=jnp.asarray(settled), check_washout=False)
    # Twelve steps are too few for the direct search, and enough for each point of the path.
    found = plant.steady_state(usual, y0=y0, max_iter=12, continuation_from=(known, start.state), fallback=False)
    assert found.converged and found.method == "continuation"
    assert found.residual * DAY["s"] <= 1e-6 * (1 + 1e-12)
    np.testing.assert_allclose(found.state, settled, rtol=1e-4, atol=1e-4)


def _film(time_unit):
    data = yaml.safe_load((MODELS_DIR / "asm1.yaml").read_text())
    model = compiled(data if time_unit == "d" else with_rates_on_another_clock(data, time_unit))
    feed = {"SS": 60.0, "SNH": 25.0, "SO": 8.0, "SALK": 7.0, "XB_H": 10.0, "XB_A": 1.0}
    film = aquakin.BiofilmReactor(
        model, aquakin.SpatialConditions.uniform(1, T=293.15), n_layers=4, thickness=5e-4, area_per_volume=200.0,
        diffusivity=1e-4, boundary_layer=1e-4, boundary_diffusivity=1e-4, fixed_mask=np.zeros(model.n_species, bool),
        k_att=0.5, k_det=0.3, feed=model.concentrations(feed, base="zero"), dilution_rate=2.0)
    start = {"XB_H": 500.0, "XB_A": 20.0, "SO": 2.0, "SALK": 7.0, "SS": 5.0, "SNH": 5.0}
    return film, model.concentrations(start, base="zero"), model.default_parameters()


def test_a_biofilm_on_seconds_reaches_the_profile_it_has_on_days():
    """With 1e-6 per second its layers ended up to 3 % off."""
    film, start, params = _film("d")
    right = np.asarray(film.steady_state(start, params, rtol=1e-10, warmup=0.0).profile[0])
    film, start, params = _film("s")
    found = film.steady_state(start, params, warmup=0.0)
    assert bool(found.converged)
    size = np.maximum(np.abs(right), 1e-6 * np.abs(right).max())
    np.testing.assert_allclose(np.asarray(found.profile[0]) / size, right / size, rtol=0, atol=1e-4)
