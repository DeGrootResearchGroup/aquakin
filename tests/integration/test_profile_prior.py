"""The prior on the profiled quantity in a profile likelihood.

The fits are of ``A -> B`` seen through A, ``a exp(-k t)``, whose objective has a
closed form, so each profile is compared with a direct minimization of the fit's own
objective, priors included, at every grid value and between them.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

import aquakin
from aquakin import FreeICConfig, LaplaceConfig, OptimizerConfig, PriorConfig
from aquakin.integrate.calibration import noise
from aquakin.integrate.profile import _pool_prior
from aquakin.plant import Plant, plant_profile_likelihood
from aquakin.plant.cstr import CSTRUnit

K = "A_to_B.k"
T_OBS = np.linspace(1.0, 20.0, 12)
SIGMA = 0.05
OBS = np.exp(-0.1 * T_OBS) + SIGMA * np.random.default_rng(0).standard_normal(T_OBS.size)
K_PRIOR = (0.13, 0.01)
LOG_STD = 0.05
PRIORS = PriorConfig(extra={K: K_PRIOR})
POOL = FreeICConfig(["A"], bounds=(0.1, 10.0), prior_log_std=LOG_STD)
ONE_START = OptimizerConfig(n_starts=1)


def _objective(k, a, sigma):
    """The fit's objective: the Gaussian misfit (concentrated over the noise when it
    is estimated) plus both priors; the prior of ``a`` is centred on C0 = 1."""
    sse = np.sum((a * np.exp(-k * T_OBS) - OBS) ** 2)
    misfit = 0.5 * T_OBS.size * np.log(sse) if sigma == "estimate" else 0.5 * sse / sigma**2
    return misfit + 0.5 * ((k - K_PRIOR[0]) / K_PRIOR[1]) ** 2 + 0.5 * (np.log(a) / LOG_STD) ** 2


def _least(f, bounds):
    return minimize_scalar(f, bounds=bounds, method="bounded", options={"xatol": 1e-11})


def _direct(quantity, sigma, grid, delta):
    """``(rise at each grid value, interval)`` of the profile found directly."""
    if quantity == K:
        profile = lambda k: _least(lambda a: _objective(k, a, sigma), (0.5, 2.0)).fun
    else:
        profile = lambda a: _least(lambda k: _objective(k, a, sigma), (0.02, 0.4)).fun
    best = _least(profile, (grid[0], grid[-1]))
    values = np.array([profile(v) for v in grid])
    edge = lambda v: profile(v) - best.fun - delta
    ci = brentq(edge, grid[0], best.x), brentq(edge, best.x, grid[-1])
    return values - values.min(), ci


GRIDS = {K: np.linspace(0.07, 0.19, 17), "A": np.linspace(0.75, 1.35, 17)}


def _profile(reactor, quantity, sigma, **kw):
    options = {
        "profile_param" if quantity == K else "profile_ic": quantity,
        "priors": PRIORS, "free_ic": POOL, "grid": GRIDS[quantity], "optimizer": ONE_START, **kw,
    }  # fmt: skip
    return aquakin.profile_likelihood(
        reactor, jnp.asarray([1.0, 0.0]), OBS, T_OBS, [K],
        observed_species=["A"], sigma=sigma, **options,
    )  # fmt: skip


@pytest.mark.parametrize("sigma", [SIGMA, "estimate"])
@pytest.mark.parametrize("quantity", [K, "A"])
def test_the_profile_is_that_of_the_fits_own_objective(shared_decay_reactor, quantity, sigma):
    """At the threshold the profile chose, given or estimated noise alike; the
    estimate of the fit that frees everything lies inside the interval."""
    prof = _profile(shared_decay_reactor, quantity, sigma)
    rise, ci = _direct(quantity, sigma, prof.grid, prof.delta)
    np.testing.assert_allclose(prof.delta_loss, rise, atol=2e-3)
    assert prof.ci == pytest.approx(ci, rel=5e-3)
    fit = _full_fit(shared_decay_reactor, sigma)
    value = fit.params_named[K] if quantity == K else fit.ic_named[0]["A"]
    assert prof.ci[0] < value < prof.ci[1]


def _full_fit(reactor, sigma, priors=PRIORS):
    return aquakin.calibrate(
        reactor, jnp.asarray([1.0, 0.0]), OBS, T_OBS, [K], observed_species=["A"],
        loss="nll", sigma=sigma, priors=priors, free_ic=POOL, optimizer=ONE_START,
        laplace=LaplaceConfig(method="gauss_newton", include_ic=True, ridge=0.0),
    )  # fmt: skip


@pytest.mark.parametrize("quantity", [K, "A"])
def test_the_threshold_counts_the_prior_on_the_profiled_quantity(shared_decay_reactor, quantity):
    """With an estimated noise the threshold is that of the fit with every prior, so
    the profile's interval is as wide as that fit's own Student-t interval (with a
    rate prior the data agree with, which leaves the objective close to a parabola).
    Without the priors it would be the larger one of 10 degrees of freedom."""
    priors = PriorConfig(extra={K: (0.1, 0.01)})
    prof = _profile(shared_decay_reactor, quantity, "estimate", priors=priors)
    fit = _full_fit(shared_decay_reactor, "estimate", priors)
    name = quantity if quantity == K else "ic[0].A"
    at = list(fit.degrees_of_freedom).index(name)
    ratio = fit._noise_information.variance_ratio(np.array([12.0]))[at]
    expected = noise.profile_rise_95(fit.degrees_of_freedom[name], ratio)
    assert prof.delta == pytest.approx(expected, rel=0.01)
    assert 1.92 < prof.delta < 0.92 * noise.profile_rise_95(10.0, 1.2)
    low, high = fit.intervals()[name]
    assert prof.ci[1] - prof.ci[0] == pytest.approx(high - low, rel=0.05)


@pytest.mark.parametrize("quantity", [K, "A"])
def test_the_profiled_quantity_need_not_be_listed(shared_decay_reactor, quantity):
    """Listed among the free quantities or not, it is profiled with its prior. The
    other pool, B, is free so that something is left to refit."""
    pools = FreeICConfig(["B"], bounds=(1e-3, 1.0), prior_log_std=LOG_STD)
    listed = FreeICConfig(["A", "B"], bounds=(1e-3, 10.0), prior_log_std=LOG_STD)
    grid = GRIDS[quantity][::4]
    if quantity == K:
        call = lambda free: aquakin.profile_likelihood(
            shared_decay_reactor, jnp.asarray([1.0, 0.01]), OBS, T_OBS, free, grid=grid,
            profile_param=K, observed_species=["A"], sigma=SIGMA, priors=PRIORS, free_ic=pools,
            optimizer=ONE_START,
        )  # fmt: skip
        one, other = call([K]), call([])
    else:
        one = _profile(shared_decay_reactor, "A", SIGMA, grid=grid, free_ic=listed)
        other = _profile(shared_decay_reactor, "A", SIGMA, grid=grid, free_ic=pools)
    np.testing.assert_allclose(one.delta_loss, other.delta_loss, atol=1e-3)
    if quantity == K:  # A is not fitted here, so it stays at 1
        expected = np.array([_objective(k, 1.0, SIGMA) for k in grid])
        expected -= expected.min()
    else:
        expected, _ci = _direct("A", SIGMA, grid, 1.92)
    np.testing.assert_allclose(other.delta_loss, expected, atol=2e-3)


def test_a_grid_from_zero_closes_the_interval_of_a_pool_with_a_prior(shared_decay_reactor):
    """A pool's prior is on its logarithm, which zero does not have."""
    grid = np.array([0.0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
    prof = _profile(shared_decay_reactor, "A", SIGMA, grid=grid)
    assert np.all(np.isfinite(prof.loss))
    rise, _ci = _direct("A", SIGMA, grid[1:], 1.92)
    np.testing.assert_allclose(prof.delta_loss[1:], rise, atol=2e-3)
    assert 0.8 < prof.ci[0] < prof.mle < prof.ci[1] < 1.3


@pytest.mark.parametrize(
    ("free_ic", "center"),
    [
        (None, None),
        (FreeICConfig(["A"]), None),
        (FreeICConfig(["A", "B"], prior_log_std=0.1, fixed_total=True), None),
        (FreeICConfig(["A"], bounds=(0.1, 10.0), prior_log_std=0.1), 2.0),
        (FreeICConfig(["A"], bounds={"A": (3.0, 10.0)}, prior_log_std=0.1), 3.0),
        (FreeICConfig(["B"], bounds={"B": (3.0, 10.0)}, prior_log_std=0.1), 2.0),
    ],
)
def test_the_prior_of_a_pool_is_centred_where_a_fit_centres_it(free_ic, center):
    prior = _pool_prior("A", free_ic, 2.0)
    if center is None:
        assert prior is None
    else:
        assert (prior.center, prior.std, prior.log) == (pytest.approx(center), 0.1, True)


def test_a_pools_prior_is_on_the_ratio_to_its_centre():
    """A pool of half, once and twice its centre of 3, with a standard deviation of
    0.5 on its logarithm: ``(ln 2 / 0.5)^2 / 2`` either side and nothing between."""
    prior = _pool_prior("A", FreeICConfig(["A"], prior_log_std=0.5), 3.0)
    side = 0.5 * (np.log(2.0) / 0.5) ** 2
    np.testing.assert_allclose(prior.penalty([1.5, 3.0, 6.0]), [side, 0.0, side], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sigma", [SIGMA, "estimate"])
def test_the_plant_profile_counts_the_prior_too(simple_model, shared_decay_reactor, sigma):
    """A tank without flow is the batch reactor, so its profile is the same one."""
    plant = Plant("batch", time_unit="s")
    plant.add_unit(
        CSTRUnit(name="tank", model=simple_model, volume=1.0, input_port_names=["in"], conditions={"T": 293.15})
    )
    plant.add_influent("feed", simple_model.influent({"A": 0.0}, Q=0.0), to="tank.in")
    name = f"{simple_model.name}.{K}"
    grid = GRIDS[K][::2]
    prof = plant_profile_likelihood(
        plant, OBS[:, None], T_OBS, [name], grid=grid, profile_param=name, sigma=sigma,
        target="tank", observed_channels=["A"], priors=PriorConfig(extra={name: K_PRIOR}),
        free_ic=FreeICConfig(["tank.A"], bounds=(0.1, 10.0), prior_log_std=LOG_STD),
        y0=plant.initial_state({"tank": simple_model.default_concentrations()}), optimizer=ONE_START,
    )  # fmt: skip
    batch = _profile(shared_decay_reactor, K, sigma, grid=grid)
    rise, _ci = _direct(K, sigma, grid, batch.delta)
    np.testing.assert_allclose(prof.delta_loss, rise, atol=5e-3)
    assert prof.delta == pytest.approx(batch.delta, rel=0.01)
    assert prof.ci == pytest.approx(batch.ci, rel=5e-3)
