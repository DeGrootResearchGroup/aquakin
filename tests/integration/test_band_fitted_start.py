"""The predictive band of a batch whose start was fitted (``FittedStart``).

First-order decay, ``A = A0 exp(-k t)``: with the rate ``k`` untransformed and the pool in
log space, the band's half width is ``z sqrt(J C J^T)`` with ``J = A [-t, 1]`` and ``C`` the
fit's joint covariance, to the curvature the small noise leaves.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

import aquakin
from aquakin import FittedStart, FreeICConfig, LaplaceConfig, SamplerConfig
from aquakin.integrate import StepBudgetError
from aquakin.integrate.calibration.band import envelope, laplace_draws

K, A0, SIGMA = 0.3, 10.0, 0.05
T_OBS = np.linspace(1.0, 8.0, 8)
T_BAND = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
JOINT = LaplaceConfig(include_ic=True, method="gauss_newton")


def _fit(reactor, laplace=JOINT, batches=1, **kw):
    rng = np.random.default_rng(3)
    data = [(1 + b) * A0 * np.exp(-K * T_OBS) + SIGMA * rng.normal(size=8) for b in range(batches)]
    starts = [jnp.array([(1 + b) * A0, 0.0]) for b in range(batches)]
    one = batches == 1
    return aquakin.calibrate(
        reactor,
        starts[0] if one else starts,
        data[0] if one else data,
        T_OBS if one else [T_OBS] * batches,
        ["A_to_B.k"],
        initial_params=jnp.array([0.25]),
        observed_species=["A"],
        loss="nll",
        sigma=SIGMA,
        free_ic=FreeICConfig(["A"]),
        laplace=laplace,
        **kw,
    )


@pytest.fixture(scope="module")
def fitted(shared_decay_reactor):
    return shared_decay_reactor, _fit(shared_decay_reactor)


def _half_width(band):
    return (band.hi - band.lo)[:, 0] / 2


def _exact(fit, batch=0):
    k, a = fit.params_named["A_to_B.k"], fit.ic_named[batch]["A"]
    keep = [0, 1 + batch]
    cov = np.asarray(fit.joint_cov)[np.ix_(keep, keep)]
    jac = (a * np.exp(-k * T_BAND))[:, None] * np.stack([-T_BAND, np.ones(5)], axis=1)
    return norm.ppf(0.975) * np.sqrt(np.einsum("ti,ij,tj->t", jac, cov, jac))


def test_a_fitted_start_has_its_own_uncertainty(fitted):
    reactor, fit = fitted
    band = fit.predictive_band(reactor, FittedStart(), T_BAND, n_draw=200, observed_species=["A"])
    np.testing.assert_allclose(_half_width(band), _exact(fit), rtol=0.2)


def test_the_draws_are_of_the_joint_posterior(fitted):
    """Rate and pool are drawn with their correlation, not one by one (no solves, so
    enough draws to pin it)."""
    _, fit = fitted
    rates, pools = laplace_draws(fit, 40_000, 0, pools=True)
    drawn = np.cov(rates[:, 0], np.log(pools[0]["A"]))
    np.testing.assert_allclose(drawn, np.asarray(fit.joint_cov), rtol=0.03)
    assert np.corrcoef(rates[:, 0], np.log(pools[0]["A"]))[0, 1] > 0.7


def test_each_batch_of_a_joint_fit_has_its_own_start(shared_decay_reactor):
    fit = _fit(shared_decay_reactor, batches=2)
    band = fit.predictive_band(
        shared_decay_reactor, FittedStart(1), T_BAND, n_draw=200, observed_species=["A"]
    )
    np.testing.assert_allclose(_half_width(band), _exact(fit, 1), rtol=0.2)
    assert band.median[0, 0] == pytest.approx(fit.ic_named[1]["A"], rel=0.01)


def test_sampled_draws_bring_their_starts(fitted):
    reactor, fit = fitted
    samples = aquakin.sample_posterior(
        fit, reactor, config=SamplerConfig(n_chains=2, n_draws=150, n_warmup=150, seed=1)
    )
    band = fit.predictive_band(reactor, FittedStart(), T_BAND, draws=samples, observed_species=["A"])
    np.testing.assert_allclose(_half_width(band), _exact(fit), rtol=0.3)
    with pytest.raises(ValueError, match="draws=samples"):
        fit.predictive_band(reactor, FittedStart(), T_BAND, draws=samples.draws)


def test_a_known_start_is_not_drawn_and_a_new_batch_does_not_warn(fitted):
    reactor, fit = fitted
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        band = fit.predictive_band(reactor, jnp.array([12.0, 0.0]), T_BAND, n_draw=20)
    np.testing.assert_array_equal(band.lo[0], [12.0, 0.0])
    np.testing.assert_array_equal(band.hi[0], [12.0, 0.0])


@pytest.mark.parametrize("which", ["estimate", "first guess"])
def test_the_fits_own_start_given_as_known_warns(fitted, which):
    reactor, fit = fitted
    start = fit.C0_fitted[0] if which == "estimate" else jnp.array([A0, 0.0])
    with pytest.warns(RuntimeWarning, match=f"own {which} of them .* pass FittedStart"):
        fit.predictive_band(reactor, start, T_BAND, n_draw=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # As the message says, for a batch that really starts there.
        warnings.filterwarnings("ignore", message="predictive_band takes the initial")
        fit.predictive_band(reactor, start, T_BAND, n_draw=5)


def test_a_start_split_from_a_fixed_total_keeps_the_total(shared_decay_reactor):
    """Drawn as the fraction of A, with that fraction's spread."""
    y = 5.0 * 0.8 * np.exp(-K * T_OBS) + SIGMA * np.random.default_rng(3).normal(size=8)
    fit = aquakin.calibrate(
        shared_decay_reactor, jnp.array([3.5, 1.5]), y, T_OBS, ["A_to_B.k"],
        initial_params=jnp.array([0.25]), observed_species=["A"], loss="nll", sigma=SIGMA,
        free_ic=FreeICConfig(["A", "B"], fixed_total=True), laplace=JOINT,
    )  # fmt: skip
    pools = laplace_draws(fit, 20_000, 0, pools=True)[1][0]
    np.testing.assert_allclose(pools["A"] + pools["B"], 5.0, rtol=1e-12)
    assert np.std(pools["A"]) == pytest.approx(5 * fit.ic_fractions_std[0]["A"], rel=0.05)
    band = fit.predictive_band(shared_decay_reactor, FittedStart(), T_BAND, n_draw=20)
    np.testing.assert_allclose(band.lo[0, 0] + band.hi[0, 1], 5.0, rtol=1e-9)


def test_a_fitted_start_needs_a_fit_that_estimated_one(shared_decay_reactor):
    fit = aquakin.calibrate(
        shared_decay_reactor, jnp.array([A0, 0.0]), A0 * np.exp(-K * T_OBS), T_OBS, ["A_to_B.k"],
        initial_params=jnp.array([0.25]), observed_species=["A"], loss="nll", sigma=SIGMA,
        laplace=True,
    )  # fmt: skip
    with pytest.raises(ValueError, match="took them as known"):
        fit.predictive_band(shared_decay_reactor, FittedStart(), T_BAND)


def test_a_band_leaves_out_a_failed_solve_but_no_other_error():
    """The first of three draws runs out of steps; an error that is no failed solve shows."""

    def solve(p, start):
        if p[0] == 0:
            raise StepBudgetError("out of steps")
        return p[0] * jnp.ones((2, 1))

    params, starts = np.array([[0.0], [1.0], [3.0]]), np.zeros((3, 1))
    median, lo, hi, n_valid = envelope(solve, params, starts, (0.0, 100.0))
    assert n_valid == 2
    assert (median[0, 0], lo[0, 0], hi[0, 0]) == (2.0, 1.0, 3.0)

    def broken(p, start):
        raise ValueError("a mistake in the caller's model")

    with pytest.raises(ValueError, match="a mistake"):
        envelope(broken, params, starts, (0.0, 100.0))


def test_a_fitted_start_needs_the_joint_posterior(shared_decay_reactor):
    fit = _fit(shared_decay_reactor, laplace=LaplaceConfig(method="gauss_newton"))
    with pytest.raises(ValueError, match="include_ic=True"):
        fit.predictive_band(shared_decay_reactor, FittedStart(), T_BAND)
    with pytest.raises(ValueError, match="the fit has 1 batch"):
        fit.predictive_band(shared_decay_reactor, FittedStart(1), T_BAND)


def test_a_fitted_start_warns_where_posterior_draws_does(shared_decay_reactor):
    """The posterior of a fit without a scale, and a pool the data say nothing about."""
    data = A0 * np.exp(-K * T_OBS)

    def fit(pools, **kw):
        return aquakin.calibrate(
            shared_decay_reactor, jnp.array([A0, 1.0]), data, T_OBS, ["A_to_B.k"],
            initial_params=jnp.array([0.25]), observed_species=["A"],
            free_ic=FreeICConfig(pools), laplace=JOINT, **kw,
        )

    with pytest.warns(UserWarning, match="predictive_band uses the Laplace posterior .*'mse'"):
        fit(["A"]).predictive_band(shared_decay_reactor, FittedStart(), T_BAND, n_draw=3)
    with pytest.warns(RuntimeWarning, match="do not identify"):
        unseen = fit(["A", "B"], loss="nll", sigma=SIGMA)
    with pytest.warns(UserWarning, match=r"predictive_band holds \['ic\[0\].B'\]"):
        unseen.predictive_band(shared_decay_reactor, FittedStart(), T_BAND, n_draw=3)
