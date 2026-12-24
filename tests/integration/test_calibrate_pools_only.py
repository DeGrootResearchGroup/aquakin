"""Fits that free initial pools and no rate constant (issue #1747).

With the kinetics held, A -> B at ``k [A]`` predicts ``A(t) = A0 exp(-k t)``,
linear in ``A0``. Its maximum-likelihood pool and that pool's standard deviation
are therefore the weighted linear least-squares ones, which every fit, Fisher
information, profile and posterior sample here is checked against. The data
carry noise, so the optimum is not the value they were generated from.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import Experiment, FreeICConfig, LaplaceConfig, OptimizerConfig, SamplerConfig

K = "A_to_B.k"
SIGMA = 0.02
A0_TRUE = 3.0
T_OBS = np.linspace(0.5, 12.0, 15)
GN = OptimizerConfig(method="gauss_newton", tol=1e-10)
# The solves run at the default rtol of 1e-6.
RTOL = 1e-4


def _k(model):
    return float(model.default_parameters()[model.param_index[K]])


def _noisy(k, a0, t=T_OBS, seed=0):
    return a0 * np.exp(-k * t) + SIGMA * np.random.default_rng(seed).standard_normal(t.shape)


def _linear_fit(k, obs, t=T_OBS):
    """The least-squares pool, its standard deviation, and ``SSE / 2 sigma^2``."""
    e = np.exp(-k * t)
    a0 = float(e @ obs / (e @ e))
    return a0, SIGMA / np.sqrt(e @ e), float(np.sum((a0 * e - obs) ** 2) / (2 * SIGMA**2))


def _fit(reactor, obs, *, C0=(1.0, 0.0), t=T_OBS, species=("A",), **kw):
    args = dict(
        observed_species=["A"], loss="nll", sigma=SIGMA, free_ic=FreeICConfig(list(species)),
        optimizer=GN,
    )
    C0 = C0 if isinstance(C0, list) else jnp.asarray(C0)
    return aquakin.calibrate(reactor, C0, obs, t, [], **(args | kw))


@pytest.fixture(scope="module")
def obs(simple_model):
    return _noisy(_k(simple_model), A0_TRUE)


@pytest.fixture(scope="module")
def pool_fit(shared_decay_reactor, obs):
    """The Gauss-Newton fit of ``A0`` alone, with the default ``laplace=True``."""
    return _fit(shared_decay_reactor, obs)


def test_the_pool_and_its_uncertainty_are_the_linear_least_squares_ones(
    simple_model, pool_fit, obs
):
    """The fitted pool, its standard deviation (without ``include_ic``), its
    log-space covariance and the parameter count; the kinetics are untouched."""
    a0, sd, _ = _linear_fit(_k(simple_model), obs)
    assert abs(a0 - A0_TRUE) > 100 * RTOL * sd  # the optimum is not the truth
    assert pool_fit.converged
    assert pool_fit.ic_named[0]["A"] == pytest.approx(a0, rel=RTOL)
    np.testing.assert_allclose(pool_fit.C0_fitted[0], [a0, 0.0], rtol=RTOL)
    assert pool_fit.ic_named_std[0]["A"] == pytest.approx(sd, rel=RTOL)
    assert pool_fit.joint_names == ["ic[0].A"]
    np.testing.assert_allclose(pool_fit.joint_cov, [[(sd / a0) ** 2]], rtol=2 * RTOL)
    assert pool_fit.params_named == pool_fit.params_named_std == {}
    np.testing.assert_array_equal(pool_fit.params, simple_model.default_parameters())
    assert pool_fit.n_estimated == 1


@pytest.mark.parametrize("include_ic", [False, True])
def test_lbfgsb_and_the_finite_difference_hessian_agree(
    simple_model, shared_decay_reactor, obs, include_ic
):
    """The default optimizer and Hessian give the same pool and standard
    deviation; ``include_ic`` makes no difference with no rate to condition on."""
    a0, sd, _ = _linear_fit(_k(simple_model), obs)
    fit = _fit(
        shared_decay_reactor, obs, optimizer=OptimizerConfig(),
        laplace=LaplaceConfig(include_ic=include_ic),
    )
    assert fit.ic_named[0]["A"] == pytest.approx(a0, rel=RTOL)
    # The finite difference's own error is O(fd_step^2) = 1e-6.
    assert fit.ic_named_std[0]["A"] == pytest.approx(sd, rel=1e-3)


def test_without_laplace_there_is_no_uncertainty(shared_decay_reactor, obs, pool_fit):
    fit = _fit(shared_decay_reactor, obs, laplace=False)
    assert fit.ic_named[0]["A"] == pytest.approx(pool_fit.ic_named[0]["A"], rel=1e-10)
    assert fit.ic_named_std is None and fit.joint_cov is None


def test_each_dataset_gets_its_own_pool(simple_model, shared_decay_reactor):
    """Two batches of different length fit two pools, each its own batch's
    linear least squares, with no covariance between them."""
    k, times = _k(simple_model), [T_OBS, T_OBS[:9]]
    data = [_noisy(k, 3.0), _noisy(k, 7.0, times[1], seed=1)]
    fit = _fit(shared_decay_reactor, data, C0=[jnp.asarray([1.0, 0.0])] * 2, t=times)
    for i, (y, t) in enumerate(zip(data, times, strict=True)):
        a0, sd, _ = _linear_fit(k, y, t)
        assert fit.ic_named[i]["A"] == pytest.approx(a0, rel=RTOL)
        assert fit.ic_named_std[i]["A"] == pytest.approx(sd, rel=RTOL)
    assert fit.joint_names == ["ic[0].A", "ic[1].A"]
    assert float(fit.joint_cov[0, 1]) == pytest.approx(0.0, abs=1e-20)


def test_the_split_of_a_known_total_is_fitted_alone(simple_model, shared_decay_reactor):
    """``fixed_total`` with A and B: the fraction of A in a total of 5 is
    ``A0 / 5``, so it and its standard deviation are the linear ones over 5."""
    y = _noisy(_k(simple_model), A0_TRUE)
    a0, sd, _ = _linear_fit(_k(simple_model), y)
    fit = _fit(
        shared_decay_reactor, y, C0=(2.5, 2.5),
        free_ic=FreeICConfig(["A", "B"], fixed_total=True),
    )
    assert fit.ic_fractions[0]["A"] == pytest.approx(a0 / 5, rel=RTOL)
    assert fit.ic_fractions_std[0]["A"] == pytest.approx(sd / 5, rel=RTOL)


def test_a_multistart_from_an_explicit_start_list(shared_decay_reactor, obs, pool_fit):
    """An explicit start list sets rates only, so with none free an empty dict
    starts from the given state; jittered restarts move the pool."""
    for optimizer in (
        OptimizerConfig(method="gauss_newton", tol=1e-10, starts=[{}]),
        OptimizerConfig(method="gauss_newton", tol=1e-10, n_starts=3, param_halfwidth=1.0),
    ):
        fit = _fit(shared_decay_reactor, obs, optimizer=optimizer, laplace=False)
        assert fit.ic_named[0]["A"] == pytest.approx(pool_fit.ic_named[0]["A"], rel=1e-6)


@pytest.mark.parametrize(
    "free_ic",
    [None, FreeICConfig([]), FreeICConfig(["A"], fixed_total=True)],
    ids=["none", "empty", "single-pool-split"],
)
def test_a_call_that_frees_nothing_is_refused(shared_decay_reactor, obs, free_ic):
    """No rate and no pool, and the one pool of a "split", which is its own
    total: the fit and the Fisher information refuse them alike."""
    message = "free_params must be non-empty, unless free_ic"
    with pytest.raises(ValueError, match=message):
        _fit(shared_decay_reactor, obs, free_ic=free_ic)
    design = Experiment([1.0, 0.0], T_OBS, observed_species=["A"], sigma=SIGMA)
    with pytest.raises(ValueError, match=message):
        aquakin.fisher_information(shared_decay_reactor, design, [], free_ic=free_ic)


def test_fisher_information_and_identifiability_match_the_fit(shared_decay_reactor, pool_fit):
    """The Fisher information at the fitted pool is the fit's Hessian, and
    ``identifiability`` reads the pool from the fit."""
    design = Experiment(pool_fit.C0_fitted[0], T_OBS, observed_species=["A"], sigma=SIGMA)
    fim = aquakin.fisher_information(
        shared_decay_reactor, design, [], free_ic=FreeICConfig(["A"])
    )
    assert fim.names == ["ic[0].A"]
    np.testing.assert_allclose(fim.matrix, pool_fit.joint_hessian, rtol=RTOL)
    report = aquakin.identifiability(pool_fit)
    assert list(report.names) == ["ic[0].A"]


@pytest.mark.parametrize("by", ["param", "ic"])
def test_a_profile_refits_the_pools_alone(simple_model, shared_decay_reactor, obs, by):
    """Profiling the only free rate, or a pool, with pools left to re-fit: each
    grid point's loss is the linear least-squares one, up to the constant
    normalizer, and its pool the linear one. B is unobserved, so profiling it
    gives a flat profile."""
    k = _k(simple_model)
    common = dict(
        observed_species=["A"], loss="nll", sigma=SIGMA, optimizer=GN,
    )
    if by == "param":
        grid = k * np.array([0.98, 1.0, 1.02])
        prof = aquakin.profile_likelihood(
            shared_decay_reactor, jnp.asarray([1.0, 0.0]), obs, T_OBS, [K], grid=grid,
            profile_param=K, free_ic=FreeICConfig(["A"]), **common,
        )
        want = [_linear_fit(v, obs) for v in grid]
    else:
        grid = np.array([0.5, 1.0])
        prof = aquakin.profile_likelihood(
            shared_decay_reactor, jnp.asarray([1.0, 0.0]), obs, T_OBS, [], grid=grid,
            profile_ic="B", free_ic=FreeICConfig(["A", "B"]), **common,
        )
        want = [_linear_fit(k, obs)] * 2
    sse = np.array([w[2] for w in want])
    np.testing.assert_allclose(prof.delta_loss, sse - sse.min(), atol=1e-3)
    np.testing.assert_allclose([f.ic_named[0]["A"] for f in prof.fits], [w[0] for w in want],
                               rtol=RTOL)
    if by == "param":
        assert sse.max() - sse.min() > 0.1  # the profile is not flat


def test_the_posterior_of_a_pool_is_sampled(simple_model, shared_decay_reactor, obs, pool_fit):
    """The sampled pool has the linear estimate's mean and standard deviation
    (its posterior is near Gaussian: the relative std is under 1 %), in both
    prior spaces, which differ only for rates."""
    a0, sd, _ = _linear_fit(_k(simple_model), obs)
    draws = {}
    for space in ("transformed", "physical"):
        s = aquakin.sample_posterior(
            pool_fit, shared_decay_reactor, prior_space=space,
            config=SamplerConfig(n_chains=4, n_draws=500, n_warmup=200, seed=1),
        )
        draws[space] = s.ic_draws[0]["A"]
    ess = s.ess_bulk["ic[0].A"]
    pool = draws["transformed"]
    assert sd / a0 < 0.01
    assert abs(pool.mean() - a0) < 4 * sd / np.sqrt(ess)
    # A standard deviation's own sampling error is about 1 / sqrt(2 ess).
    assert pool.std() / sd == pytest.approx(1.0, abs=4 / np.sqrt(2 * ess))
    np.testing.assert_array_equal(draws["physical"], pool)
    np.testing.assert_array_equal(s.draws, np.tile(pool_fit.params, (2000, 1)))


def test_rate_draws_of_a_pools_only_fit_are_refused(shared_decay_reactor, pool_fit):
    """There is no rate to draw, and a predictive band of identical draws would
    read as no uncertainty."""
    with pytest.raises(ValueError, match="freed only initial pools"):
        pool_fit.posterior_draws(shared_decay_reactor.model)
    with pytest.raises(ValueError, match="freed only initial pools"):
        pool_fit.predictive_band(shared_decay_reactor, [1.0, 0.0], T_OBS)
    with pytest.raises(ValueError, match=r"model 1: .*freed only initial pools"):
        aquakin.rank_discrimination(
            (shared_decay_reactor, pool_fit), (shared_decay_reactor, pool_fit),
            [Experiment([1.0, 0.0], T_OBS, observed_species=["A"], sigma=SIGMA)],
        )


def test_a_pools_only_fit_saves_and_loads(pool_fit, tmp_path):
    back = aquakin.load_calibration(pool_fit.save(tmp_path / "fit"))
    assert back.parameter_names == [] and back.joint_names == ["ic[0].A"]
    assert back.ic_named == pool_fit.ic_named and back.ic_named_std == pool_fit.ic_named_std
    np.testing.assert_array_equal(back.joint_cov, pool_fit.joint_cov)
    np.testing.assert_array_equal(back.posterior_cov, np.zeros((0, 0)))
    assert aquakin.aic(back) == aquakin.aic(pool_fit)
