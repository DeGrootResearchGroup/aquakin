"""Calibration inputs and the reported uncertainty's independence of units.

Regression tests for:

- #1318: a per-time ``sigma`` of shape ``(n_t,)`` with 1-D observations was
  broadcast to ``(n_t, n_t)``, so every residual was weighted by every sigma;
- #1319: the "exactly null direction" test ran on the raw matrix, so two
  well-determined parameters of very different size read as non-identifiable;
- #1320: the finite-difference Laplace Hessian used an absolute step below
  ``|theta| = 1``;
- #1327: the absolute ridge capped every standard deviation near 1000;
- #1342: unvalidated or silently ignored inputs.

Each value is checked against a closed form: weighted least squares for the
decay, ordinary least squares for the linear model ``B = k1 t``, ``D = k2 t``.
"""

import warnings
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import aquakin
from aquakin import LaplaceConfig, OptimizerConfig, PriorConfig
from tests.decay_fits import A0, SIGMA, K

T = np.linspace(0.5, 10.0, 12)
OBS = A0 * np.exp(-K * T) + SIGMA * np.random.default_rng(0).normal(size=T.size)
C0 = jnp.asarray([A0, 0.0])
NAME = "A_to_B.k"
NONE = {NAME: "none"}
GN_OPT = OptimizerConfig(use_model_bounds=False, method="gauss_newton")


@pytest.fixture(scope="module")
def reactor(simple_model):
    return aquakin.BatchReactor(simple_model, simple_model.default_conditions())


def _fit(reactor, obs=OBS, t=T, **kw):
    args = dict(observed_species=["A"], loss="nll", sigma=SIGMA, priors=None, transforms=NONE)
    args.update(kw)
    return aquakin.calibrate(reactor, C0, obs, t, [NAME], **args)


def _wls(obs, sig, t=T):
    """Closed-form weighted least squares for the decay: estimate, Gauss-Newton
    std at the estimate, and the negative log-likelihood without 2 pi."""
    f = lambda k: np.sum((obs - A0 * np.exp(-k * t)) ** 2 / sig**2)
    kh = minimize_scalar(f, bounds=(0.1, 0.5), method="bounded", options={"xatol": 1e-12}).x
    jac = -t * A0 * np.exp(-kh * t)
    return kh, 1.0 / np.sqrt(np.sum(jac**2 / sig**2)), 0.5 * f(kh) + np.sum(np.log(sig))


# --- #1318: a per-time sigma of 1-D observations --------------------------


def test_per_time_sigma_of_one_dimensional_observations_is_weighted_per_time(reactor):
    """A heteroscedastic ``sigma`` of shape ``(n_t,)`` weights each residual by
    its own sigma: the estimate, std and log-likelihood are the weighted least
    squares closed form, and the same as for the ``(n_t, 1)`` column."""
    sg = 0.005 + 0.03 * np.arange(T.size) / T.size
    obs = A0 * np.exp(-K * T) + sg * np.random.default_rng(5).normal(size=T.size)
    kh, sd, nll = _wls(obs, sg)
    lap = LaplaceConfig(method="gauss_newton")
    res = _fit(reactor, obs=obs, sigma=sg, laplace=lap, optimizer=GN_OPT)
    assert res.params_named[NAME] == pytest.approx(kh, rel=1e-6)
    assert res.params_named_std[NAME] == pytest.approx(sd, rel=1e-4)
    assert res.log_likelihood == pytest.approx(-nll - 0.5 * T.size * np.log(2 * np.pi), rel=1e-6)
    col = _fit(reactor, obs=obs, sigma=sg[:, None], laplace=lap, optimizer=GN_OPT)
    assert col.params_named[NAME] == pytest.approx(res.params_named[NAME], rel=1e-10)


# --- #1342: sigma values, names, duplicates, mse ---------------------------


@pytest.mark.parametrize(
    "sigma",
    [0.0, np.nan, -0.01, np.inf, np.r_[np.full(T.size - 1, SIGMA), 0.0]],
    ids=["zero", "nan", "negative", "inf", "one-zero-entry"],
)
def test_sigma_that_is_not_positive_and_finite_is_refused(reactor, sigma):
    with pytest.raises(ValueError, match="dataset 0: sigma must be positive and finite"):
        _fit(reactor, sigma=sigma)


def test_sigma_that_is_not_numeric_is_refused(reactor):
    """A ``sigma`` keyed by name, which the fits do not take, is refused with
    the dataset named, not passed on to fail in the loss."""
    with pytest.raises(ValueError, match="dataset 0: sigma must be numeric"):
        _fit(reactor, sigma={"A": SIGMA})


def test_sigma_of_a_missing_observation_is_not_checked(reactor):
    """A ``NaN`` sigma where the observation is missing (``NaN``) never reaches
    the loss, so it is accepted: the fit equals the one with a valid sigma
    there."""
    obs = OBS.copy()
    obs[3] = np.nan
    sig = np.full(T.size, SIGMA)
    sig_nan = sig.copy()
    sig_nan[3] = np.nan
    a = _fit(reactor, obs=obs, sigma=sig_nan, laplace=False, optimizer=GN_OPT)
    b = _fit(reactor, obs=obs, sigma=sig, laplace=False, optimizer=GN_OPT)
    assert a.params_named[NAME] == pytest.approx(b.params_named[NAME], rel=1e-12)


def test_per_output_sigma_list_of_one_dataset(reactor):
    """A per-output ``sigma`` given as a list is that dataset's sigma, as the
    same values as an array are (and as ``fisher_information`` reads it)."""
    obs = np.column_stack([OBS, A0 - OBS])
    kw = dict(obs=obs, observed_species=["A", "B"], laplace=False, optimizer=GN_OPT)
    as_list = _fit(reactor, sigma=[0.01, 0.02], **kw)
    as_array = _fit(reactor, sigma=np.array([0.01, 0.02]), **kw)
    assert as_list.params_named[NAME] == pytest.approx(as_array.params_named[NAME], rel=1e-12)
    assert as_list.loss == pytest.approx(as_array.loss, rel=1e-12)


def test_mse_with_sigma_is_refused_and_the_advice_works(reactor):
    """``loss="mse"`` is unweighted, so a ``sigma`` given with it is refused;
    the advised ``loss="wmse"`` uses it and recovers the rate."""
    with pytest.raises(ValueError, match='loss="mse" is unweighted'):
        _fit(reactor, loss="mse")
    res = _fit(reactor, loss="wmse", laplace=False, optimizer=GN_OPT)
    kh, _sd, _nll = _wls(OBS, np.full(T.size, SIGMA))
    assert res.params_named[NAME] == pytest.approx(kh, rel=1e-6)


def test_unknown_transform_and_prior_names_are_refused(reactor):
    with pytest.raises(KeyError, match=r"transforms names \['zzz'\]"):
        _fit(reactor, transforms={"zzz": "positive_log"})
    with pytest.raises(KeyError, match=r"PriorConfig.extra names \['zzz'\]"):
        _fit(reactor, priors=PriorConfig(extra={"zzz": (1.0, 1.0)}))


def test_fisher_refuses_an_unknown_prior_name(reactor, simple_model):
    """``fisher_information`` shares the prior resolution, so it refuses a
    prior naming no parameter of the model as calibrate does."""
    ex = aquakin.Experiment(C0, T, SIGMA, observed_species=["A"])
    with pytest.raises(KeyError, match=r"PriorConfig.extra names \['not_free.k'\]"):
        aquakin.fisher_information(reactor, ex, [NAME], params=simple_model.default_parameters(),
                                   priors=PriorConfig(extra={"not_free.k": (1.0, 0.1)}))


@pytest.mark.parametrize("prior", [(0.25, 0.0), (0.25, -0.1), (np.nan, 0.1), (0.25, np.inf)])
def test_prior_with_invalid_mean_or_std_is_refused(reactor, prior):
    with pytest.raises(ValueError, match=r"PriorConfig.extra\['A_to_B.k'\]"):
        _fit(reactor, priors=PriorConfig(extra={NAME: prior}))


def test_duplicate_free_params_are_refused(reactor):
    with pytest.raises(ValueError, match=r"free_params lists \['A_to_B.k'\] more than once"):
        aquakin.calibrate(reactor, C0, OBS, T, [NAME, NAME], observed_species=["A"], sigma=SIGMA,
                          loss="nll")


# --- #1320 / #1327: the Laplace std does not depend on the rate's unit -----


@pytest.mark.parametrize("method", ["fd", "gauss_newton"])
@pytest.mark.parametrize("scale", [1e3, 1e-6])
def test_laplace_std_is_independent_of_the_rate_constants_unit(reactor, method, scale):
    """The same data with the time axis rescaled by ``scale``, so only the unit
    of ``k`` changes: the reported std, multiplied back, is the same. With an
    absolute FD step a rate of 2.5e-4 was differenced at 0 and 2k (std 1000x
    too small, #1320); with an absolute ridge a rate of 2.5e5 had its std
    halved (#1327)."""
    lap = LaplaceConfig(method=method)
    ref = _fit(reactor, laplace=lap, optimizer=GN_OPT, initial_params=jnp.asarray([0.8 * K]))
    res = _fit(reactor, t=T * scale, laplace=lap, optimizer=GN_OPT,
               initial_params=jnp.asarray([0.8 * K / scale]))
    assert res.params_named_std[NAME] * scale == pytest.approx(ref.params_named_std[NAME], rel=1e-4)
    if method == "gauss_newton":
        kh, sd, _nll = _wls(OBS, np.full(T.size, SIGMA))
        assert ref.params_named_std[NAME] == pytest.approx(sd, rel=1e-4)


def test_fd_step_is_relative_to_each_parameter():
    """``fd_step`` itself in a log-space coordinate (and in the pools after the
    rates); ``fd_step * |value|`` for an untransformed rate, relative to its
    starting value when the fitted value is exactly 0, and to 1 when that is 0
    too."""
    from aquakin.integrate.calibration.laplace import _fd_steps

    problem = SimpleNamespace(
        transforms=["positive_log", "none", "none", "none"],
        p0_full=np.array([9.0, 1.0, 7.0, 3.0, 0.0]),
        free_indices=np.array([0, 2, 3, 4]),
    )
    steps = _fd_steps(problem, np.array([-11.5, 2.5e-4, 0.0, 0.0]), 5, 1e-3)
    np.testing.assert_allclose(steps, [1e-3, 2.5e-7, 3e-3, 1e-3, 1e-3], rtol=1e-12)


# --- #1319: badly scaled but independent parameters -------------------------

K1, K2, S1, S2 = 1.3, 1.0e9, 0.2, 1.0e7
T_LIN = np.linspace(1.0, 5.0, 9)
SD_LIN = np.array([S1, S2]) / np.sqrt(np.sum(T_LIN**2))  # exact OLS std


@pytest.mark.parametrize("method", ["gauss_newton", "fd"])
def test_independent_parameters_1e9_apart_are_both_identified(zero_order_pair, method):
    """``k1 ~ 1.3`` and ``k2 ~ 1e9`` under ``transform: none``, each from its own
    output: both stds are the least-squares closed form and nothing is called
    non-identifiable (the raw information's eigenvalues are 1e18 apart)."""
    _model, r = zero_order_pair
    rng = np.random.default_rng(3)
    obs = np.column_stack([K1 * T_LIN + S1 * rng.normal(size=T_LIN.size),
                           K2 * T_LIN + S2 * rng.normal(size=T_LIN.size)])
    names = ["r1.k1", "r2.k2"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = aquakin.calibrate(
            r, jnp.zeros(2), obs, T_LIN, names, observed_species=["B", "D"], loss="nll",
            sigma=np.array([S1, S2]), priors=None, initial_params=jnp.asarray([1.0, 0.8e9]),
            transforms=dict.fromkeys(names, "none"), laplace=LaplaceConfig(method=method),
            optimizer=OptimizerConfig(method="gauss_newton"),
        )
    std = [res.params_named_std[n] for n in names]
    np.testing.assert_allclose(std, SD_LIN, rtol=1e-4)


def test_fisher_design_and_identifiability_of_parameters_1e9_apart(zero_order_pair):
    _model, r = zero_order_pair
    names = ["r1.k1", "r2.k2"]
    ex = aquakin.Experiment(jnp.zeros(2), T_LIN, np.array([S1, S2]), observed_species=["B", "D"])
    fi = aquakin.fisher_information(r, ex, names, params=jnp.asarray([K1, K2]),
                                    transforms=dict.fromkeys(names, "none"))
    np.testing.assert_allclose(list(fi.std().values()), SD_LIN, rtol=1e-8)
    expected_d = np.sum(np.log(np.sum(T_LIN**2) / np.array([S1, S2]) ** 2))
    assert aquakin.design_criterion(fi, "D") == pytest.approx(expected_d, rel=1e-10)
    rep = aquakin.identifiability(fi)
    assert rep.unidentifiable == []
    np.testing.assert_allclose([rep.std[n] for n in names], SD_LIN, rtol=1e-8)


# --- #1342: the profile grid, the design scale ------------------------------


def test_profile_refuses_a_grid_that_is_not_ascending(reactor):
    """A descending grid used to return the interval's bounds swapped."""
    with pytest.raises(ValueError, match="grid must be strictly ascending"):
        aquakin.profile_likelihood(reactor, C0, OBS, T, [NAME], grid=[0.27, 0.25, 0.23],
                                   free_ic=aquakin.FreeICConfig(["A"]), profile_param=NAME,
                                   observed_species=["A"], sigma=SIGMA)


@pytest.mark.parametrize("log_det", [7.7e-7, 1e-6])
def test_d_optimal_design_from_a_start_with_log_det_near_zero(reactor, simple_model, log_det):
    """A start whose ``log det F`` is near 0 used to divide the objective by
    it, and SLSQP returned the start or put the times out of order. One rate,
    three samples in ``[0, 20]``: the optimum puts every sample at ``t = 1/k``,
    where ``log det F = log(3 (A0 e^{-1} / k)^2 / sigma^2)``."""
    tt = np.array([1.0, 2.0, 3.0])
    sig = float(np.sqrt(np.sum((tt * A0 * np.exp(-K * tt)) ** 2) / np.exp(log_det)))
    ex = aquakin.Experiment(C0, tt, sig, observed_species=["A"])
    res = aquakin.optimize_experiment(
        reactor, ex, [NAME], params=simple_model.default_parameters().at[0].set(K),
        transforms=NONE, time_bounds=(0.0, 20.0),
    )
    best = np.log(3.0 * (A0 * np.exp(-1.0) / K) ** 2 / sig**2)
    # The information comes from a solve at the default rtol (1e-6), so log det
    # F carries an absolute error of that order; 1e-5 is a decade above it,
    # and the start is below 2e-6.
    assert res.value == pytest.approx(best, abs=1e-5)
    np.testing.assert_allclose(np.asarray(res.experiments[0].t_obs), 1.0 / K, rtol=1e-3)
