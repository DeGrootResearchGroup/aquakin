"""A profile likelihood on a fit with two separate minima (#2259).

Two pools, one fast and one slow, form one measured product. Exchanging their
roles gives a second fit, as good as the first, that never merges with it. The
profile of the initial pool ``S`` is the lower of the two at each value; its
reference is the closed form, fitted by SciPy from starts on both sides.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

import aquakin
from aquakin import FreeICConfig, OptimizerConfig
from aquakin.integrate.profile import SweepConfig, _interp_ci

MODEL = """
model: {name: pools, version: "1.0", description: "Two pools form one measured product."}
species:
  - {name: S, units: g/m3, default_concentration: 0.5}
  - {name: X, units: g/m3, default_concentration: 0.5}
  - {name: P, units: g/m3, default_concentration: 0.0}
reactions:
  - name: one
    rate: "kS * [S]"
    parameters: {kS: {value: 0.5, units: "1/d", bounds: [0.005, 20.0], transform: positive_log}}
    stoichiometry: {S: -1, P: 1}
  - name: two
    rate: "kX * [X]"
    parameters: {kX: {value: 0.1, units: "1/d", bounds: [0.005, 20.0], transform: positive_log}}
    stoichiometry: {X: -1, P: 1}
"""
SIGMA = 0.02
T_OBS = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 26.0, 36.0])
GRID = np.linspace(0.1, 0.85, 11)
BOTH = [{"one.kS": 0.5, "two.kX": 0.1}, {"one.kS": 0.1, "two.kX": 0.5}]


def _product(s, x, ks, kx):
    return s * (1.0 - np.exp(-ks * T_OBS)) + x * (1.0 - np.exp(-kx * T_OBS))


OBS = _product(0.4, 0.6, 0.6, 0.12) + SIGMA * np.random.default_rng(1).normal(size=T_OBS.size)


def _lowest(s):
    """The lowest misfit with ``S`` held at ``s``, from a start on either side."""
    low, high = np.log([0.005, 0.005, 0.01]), np.log([20.0, 20.0, 10.0])

    def residual(q):
        ks, kx, x = np.exp(q)
        return (_product(s, x, ks, kx) - OBS) / SIGMA

    starts = ((1.0, 0.1, 0.5), (0.1, 1.0, 0.5), (3.0, 0.05, 0.7), (0.05, 3.0, 0.3))
    return min(least_squares(residual, np.log(q), bounds=(low, high)).cost for q in starts)


@pytest.fixture(scope="module")
def reactor(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "pools.yaml"
    path.write_text(MODEL)
    return aquakin.BatchReactor(
        aquakin.load_model_from_file(path), aquakin.SpatialConditions.uniform(1)
    )


@pytest.mark.parametrize("warm_start", [True, False])
def test_the_starts_given_are_tried_at_every_grid_point(reactor, warm_start):
    """With a start for each solution the profile is the lower of the two at every
    point, and its interval holds both, whichever way the grid is swept."""
    prof = aquakin.profile_likelihood(
        reactor, jnp.array([0.5, 0.5, 0.0]), jnp.array(OBS), T_OBS, ["one.kS", "two.kX"],
        grid=GRID, profile_ic="S", free_ic=FreeICConfig(["X"], bounds=(0.01, 10.0)),
        observed_species=["P"], loss="nll", sigma=SIGMA, priors=None,
        optimizer=OptimizerConfig(starts=BOTH), sweep=SweepConfig(warm_start=warm_start),
    )  # fmt: skip
    rise = np.array([_lowest(s) for s in GRID])
    rise -= rise.min()
    np.testing.assert_allclose(prof.delta_loss, rise, atol=0.02)
    assert prof.ci == pytest.approx(_interp_ci(GRID, rise, 1.92), rel=1e-2)
    assert prof.ci[0] < 0.4 < 0.65 < 0.75 < prof.ci[1]
