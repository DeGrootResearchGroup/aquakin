"""Profiling a constant that sets when an expression switches, with the noise estimated.

No fit can free such a constant (a solve has no derivative by it), so the 95 % threshold of
the profile is found without one. The data are a tank whose feed steps up at a known time.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import PriorConfig
from aquakin.integrate.calibration import noise
from aquakin.plant import CSTRUnit, Plant, plant_profile_likelihood
from aquakin.plant.influent import InfluentExpression

T_ON, T_OBS, RATE = 7.0, np.arange(1.0, 21.0), "simple_decay.A_to_B.k"
CHANNELS = ["A", "B"]


@pytest.fixture(scope="module")
def stepped(simple_model):
    """The plant, its parameters and noisy data of both channels."""
    plant = Plant("stepped", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    feed = InfluentExpression(
        simple_model,
        Q=10.0,
        composition={"A": "1 + 2*step(t - t_on)", "B": 0.0},
        constants={"t_on": T_ON},
        time_unit="s",
    )
    plant.add_influent("feed", feed, to="tank.inlet")
    params = plant.default_parameters().at[plant.parameter_index(RATE)].set(0.05)
    sol = plant.solve((0.0, 20.0), t_eval=jnp.asarray(T_OBS), params=params)
    exact = np.stack([np.asarray(sol.C_named("tank", c)) for c in CHANNELS], axis=1)
    rng = np.random.default_rng(1)
    return plant, params, exact + rng.normal(size=exact.shape) * [0.01, 0.03]


PRIORS = {
    "two channels": None,
    "a prior": {RATE: (0.05, 0.02)},
    "a prior on the switch time": {"feed.t_on": (7.0, 0.5)},
}


@pytest.mark.parametrize("case", PRIORS)
def test_a_switch_time_profile_has_an_interval_with_estimated_noise(stepped, case):
    plant, params, data = stepped
    n = 2 if case == "two channels" else 1
    priors = None if PRIORS[case] is None else PriorConfig(extra=PRIORS[case])
    profile = plant_profile_likelihood(
        plant,
        data[:, :n],
        T_OBS,
        [RATE],
        grid=np.linspace(6.7, 7.3, 9),
        profile_param="feed.t_on",
        params=params,
        sigma="estimate",
        target="tank",
        observed_channels=CHANNELS[:n],
        priors=priors,
    )
    low, high = profile.ci
    assert 6.7 < low < T_ON < high < 7.3
    # The threshold counts the two fitted quantities, the rate and the switch time.
    points = 20 * n
    assert profile.delta == pytest.approx(
        noise.profile_rise_95(points - 2, points / (points - 2)), rel=1e-12
    )


def test_the_exemption_is_the_list_the_refusal_reads(stepped, monkeypatch):
    """What ``switch_parameters`` names is profiled without a fit that frees it, so a
    kind of jump added to that one list is refused and exempted together."""
    from aquakin.plant import identifiability

    plant, params, data = stepped
    seen = []

    def threshold(delta, sigma, grid, fits, fit_all, name, prior):
        seen.append((name, fit_all is None))
        return 1.92

    monkeypatch.setattr(identifiability, "_threshold", threshold)
    monkeypatch.setattr(identifiability, "_profile_sweep", lambda grid, fit, sweep: [None])

    def profile(name, free):
        plant_profile_likelihood(
            plant, data, T_OBS, free, grid=[1.0], profile_param=name, params=params,
            sigma="estimate", target="tank", observed_channels=CHANNELS,
        )

    profile("feed.t_on", [RATE])
    monkeypatch.setattr(identifiability, "switch_parameters", lambda plant: [RATE])
    profile(RATE, ["feed.t_on"])
    monkeypatch.setattr(identifiability, "switch_parameters", lambda plant: [])
    profile("feed.t_on", [RATE])
    assert seen == [("feed.t_on", True), (RATE, True), ("feed.t_on", False)]
