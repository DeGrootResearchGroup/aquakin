"""Confidence intervals of a fit: ``CalibrationResult.intervals`` (Laplace) and the
95 % threshold a profile likelihood takes by default.

The fits are of the decay ``A -> B`` from an initial concentration that is fitted
too, ``a exp(-k t)``: few points, noise estimated from them. The reference for one
output is the textbook interval, ``curve_fit``'s standard error times Student's t
quantile, and for the thresholds their coverage by simulation.
"""

import json
import re
import warnings
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq, curve_fit, minimize_scalar
from scipy.stats import t as student_t

import aquakin
from aquakin import FreeICConfig, LaplaceConfig, OptimizerConfig
from aquakin.integrate.calibration import noise
from aquakin.integrate.calibration.saved import fit_summary
from aquakin.integrate.charts import profile_chart
from aquakin.integrate.profile import _profile_result, _rise_or_open, _threshold
from aquakin.plant import Plant, plant_profile_likelihood
from aquakin.plant.cstr import CSTRUnit
from aquakin_ui.results import analysis_view
from tests.conftest import FIXTURES

K = "A_to_B.k"
T_OBS = np.array([0.0, 3.0, 6.0, 10.0, 15.0, 20.0, 27.0])
WIGGLE = np.array([0.02, -0.03, 0.02, 0.01, -0.03, 0.02, -0.01])
A_OBS = 1.05 * np.exp(-0.1 * T_OBS) + WIGGLE
B_OBS = 1.05 * (1.0 - np.exp(-0.1 * T_OBS)) + 2.0 * WIGGLE[::-1]
JOINT = LaplaceConfig(method="gauss_newton", include_ic=True)
POOL = FreeICConfig(["A"], bounds=(0.1, 10.0))
ESTIMATE = {"loss": "nll", "sigma": "estimate", "priors": None}


def _fit(reactor, **kw):
    options = {**ESTIMATE, "free_ic": POOL, "laplace": JOINT, "observed_species": ["A"], **kw}
    obs = np.column_stack([A_OBS, B_OBS])[:, : len(options["observed_species"])]
    return aquakin.calibrate(reactor, reactor.model.default_concentrations(), obs, T_OBS, [K], **options)


def _profile(reactor, half=0.05, n=21, **kw):
    options = {**ESTIMATE, "free_ic": POOL, "observed_species": ["A"], "profile_param": K, **kw}
    options.setdefault("optimizer", OptimizerConfig(n_starts=1))
    obs = np.column_stack([A_OBS, B_OBS])[:, : len(options["observed_species"])]
    grid = options.pop("grid", np.linspace(0.1 - half, 0.1 + half, n))
    return aquakin.profile_likelihood(
        reactor, reactor.model.default_concentrations(), obs, T_OBS, [K], grid=grid, **options
    )


# --- The Laplace interval -------------------------------------------------------


@pytest.mark.parametrize("level", [0.95, 0.8])
def test_the_interval_is_the_textbook_one(shared_decay_reactor, level):
    """The rate (untransformed) at ``curve_fit``'s estimate and standard error times
    t at 5 degrees of freedom; the pool, fitted in log space, at the same interval
    formed there, so it is not symmetric."""
    fit = _fit(shared_decay_reactor)
    (k, log_a), cov = curve_fit(lambda t, k, la: np.exp(la - k * t), T_OBS, A_OBS, p0=[0.1, 0.0])
    q = student_t.ppf(0.5 + level / 2, T_OBS.size - 2)
    got = fit.intervals(level)
    assert list(got) == [K, "ic[0].A"]
    half_k, half_a = q * np.sqrt(np.diag(cov))
    assert got[K] == pytest.approx((k - half_k, k + half_k), rel=2e-3)
    assert got["ic[0].A"] == pytest.approx(
        (np.exp(log_a - half_a), np.exp(log_a + half_a)), rel=2e-3
    )


def test_a_given_sigma_takes_the_normal_quantile_in_the_fits_coordinates(shared_decay_reactor):
    """A rate fitted in log space, the pool held out of the posterior."""
    with pytest.warns(UserWarning, match="initial pools"):
        fit = _fit(
            shared_decay_reactor,
            sigma=0.02,
            transforms={K: "positive_log"},
            laplace=LaplaceConfig(method="gauss_newton"),
        )
    sd = float(fit.posterior_std_unconstrained[0])
    k = fit.params_named[K]
    assert fit.intervals() == {
        K: pytest.approx((k * np.exp(-1.959964 * sd), k * np.exp(1.959964 * sd)), rel=1e-6)
    }


def test_the_interval_of_a_split_is_of_the_ratio(shared_decay_reactor):
    """With a fixed total the fitted coordinate is ``B0 / A0``, in log space."""
    fit = aquakin.calibrate(
        shared_decay_reactor, jnp.asarray([0.8, 0.2]), np.column_stack([0.8 * A_OBS, 0.2 + 0.8 * B_OBS]),
        T_OBS, [K], observed_species=["A", "B"], **ESTIMATE,
        free_ic=FreeICConfig(["A", "B"], fixed_total=True), laplace=JOINT,
    )  # fmt: skip
    low, high = fit.intervals()["ic[0].B:A"]
    pools = fit.ic_named[0]
    assert low < pools["B"] / pools["A"] < high
    assert np.sqrt(low * high) == pytest.approx(pools["B"] / pools["A"], rel=1e-6)


def test_a_quantity_without_a_standard_deviation(shared_decay_reactor):
    """On a bound there is no interval; one the data do not determine has the whole
    range its transform allows."""
    with pytest.warns(RuntimeWarning, match="ended on an"):
        bound = _fit(
            shared_decay_reactor,
            initial_params=jnp.asarray([0.3]),
            optimizer=OptimizerConfig(bounds={K: (0.2, 1.0)}),
        )
    assert np.isnan(bound.intervals()[K]).all()
    assert np.isfinite(bound.intervals()["ic[0].A"]).all()
    options = dict(loss="nll", sigma="estimate", priors=None, observed_species=["A"])
    for transform, limits in (("none", (-np.inf, np.inf)), ("positive_log", (0.0, np.inf))):
        with pytest.warns(RuntimeWarning, match="noise cannot be estimated"):
            fit = aquakin.calibrate(
                shared_decay_reactor, jnp.asarray([1.0, 0.0]), A_OBS[2:3, None], T_OBS[2:3], [K],
                transforms={K: transform}, laplace=LaplaceConfig(method="gauss_newton"), **options,
            )  # fmt: skip
        assert fit.intervals() == {K: limits}


def test_an_interval_that_has_no_confidence_level_is_refused(shared_decay_reactor):
    fit = _fit(shared_decay_reactor)
    for level in (0.0, 1.0, 95):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            fit.intervals(level)
    with pytest.raises(ValueError, match="laplace=True"):
        _fit(shared_decay_reactor, laplace=False).intervals()
    with pytest.raises(ValueError, match="not a likelihood"):
        _fit(shared_decay_reactor, loss="mse", sigma=None).intervals()


def test_a_studys_summary_and_the_editor_show_the_interval(shared_decay_reactor):
    """The summary holds it by name; the editor's table has a column for it, and
    none for a summary from before intervals."""
    fit = _fit(shared_decay_reactor)
    summary = fit_summary(fit, ["A"])
    assert summary["interval_95"] == {n: list(v) for n, v in fit.intervals().items()}
    table = analysis_view({"kind": "calibrate", "summary": summary})["tables"][0]
    assert "95 % interval" in json.dumps(table) and " to 0.1" in json.dumps(table)
    del summary["interval_95"]
    table = analysis_view({"kind": "calibrate", "summary": summary})["tables"][0]
    assert "95 % interval" not in json.dumps(table)


# --- The profile's threshold ----------------------------------------------------


def _concentrated(designs, ys, sigmas, pinned=None):
    """``(b, rms, loss)`` of the concentrated likelihood's optimum of the linear
    model ``y_j = X_j b``, with coordinate 1 held at ``pinned`` when given."""
    p = designs[0].shape[1]
    free = [i for i in range(p) if pinned is None or i != 1]
    b, rms = np.zeros(p), np.asarray(sigmas, dtype=float)
    if pinned is not None:
        b[1] = pinned
    offset = b.copy()
    for _ in range(100):
        H = sum(X[:, free].T @ X[:, free] / s**2 for X, s in zip(designs, rms, strict=True))
        g = sum(X[:, free].T @ (y - X @ offset) / s**2 for X, y, s in zip(designs, ys, rms, strict=True))
        b[free] = np.linalg.solve(H, g)
        rms = np.array([np.sqrt(np.mean((y - X @ b) ** 2)) for X, y in zip(designs, ys, strict=True)])
    return b, rms, sum(len(y) * np.log(s) for y, s in zip(ys, rms, strict=True))


@pytest.mark.parametrize(
    ("points", "sigmas", "expected"),
    [([6], [1.0], 0.95), ([5, 20], [0.1, 1.0], 0.95), ([6, 6], [1.0, 1.0], 0.925)],
    ids=["one output", "one output dominates", "two equal outputs"],
)
def test_the_default_threshold_covers(points, sigmas, expected):
    """How often a slope's true value has a profile rise under the threshold. The
    fixed 1.92 covers 84 to 87 % in these cases; two equally informative outputs of
    six points stay a little short of 95 %, as the Laplace interval does."""
    designs = [np.column_stack([np.ones(n), np.linspace(0.0, 1.0, n)]) for n in points]
    J, rows = np.vstack(designs), np.repeat(np.arange(len(points)), points)
    rng = np.random.default_rng(0)
    hits, n = np.zeros(2), 600
    for _ in range(n):
        ys = [s * rng.standard_normal(m) for m, s in zip(points, sigmas, strict=True)]
        _b, rms, best = _concentrated(designs, ys, sigmas)
        rise = _concentrated(designs, ys, sigmas, pinned=0.0)[2] - best
        info, _ = noise.several_outputs(points, J, rows, rms, np.zeros(2, dtype=bool), 2)
        threshold = noise.profile_rise_95(
            info.degrees_of_freedom()[1], info.variance_ratio(points)[1]
        )
        hits += rise < threshold, rise < 1.92
    assert hits[0] / n == pytest.approx(expected, abs=0.025)
    assert hits[1] / n < 0.90


def _one_output_threshold(n, p):
    return 0.5 * n * np.log1p(student_t.ppf(0.975, n - p) ** 2 / (n - p))


def test_one_output_takes_the_exact_threshold(shared_decay_reactor):
    """Seven points, the rate and the pool: 5 degrees of freedom. The interval is
    then the textbook one, up to the model's curvature, and wider than at 1.92. A
    number is taken as given."""
    prof = _profile(shared_decay_reactor)
    assert prof.delta == pytest.approx(_one_output_threshold(7, 2))
    assert prof.delta == pytest.approx(2.93, abs=0.02)
    low, high = _fit(shared_decay_reactor).intervals()[K]
    assert prof.ci[1] - prof.ci[0] == pytest.approx(high - low, rel=0.05)
    fixed = _profile(shared_decay_reactor, delta=1.92)
    assert fixed.delta == 1.92
    assert fixed.ci[0] > prof.ci[0] and fixed.ci[1] < prof.ci[1]
    np.testing.assert_array_equal(fixed.loss, prof.loss)  # only the threshold differs


def test_one_output_does_not_count_a_pool_on_its_bound(shared_decay_reactor):
    """The data put the pool at 1.05, below its bound of 1.2, where every fit leaves
    it: it followed no noise, so only the rate is counted, 6 degrees of freedom."""
    with pytest.warns(RuntimeWarning, match="ended on an"):
        prof = _profile(shared_decay_reactor, free_ic=FreeICConfig(["A"], bounds=(1.2, 10.0)), n=5)
    assert all(fit.at_bound for fit in prof.fits)
    assert prof.delta == pytest.approx(_one_output_threshold(7, 1))


def test_one_degree_of_freedom_still_bounds_the_interval():
    """Three points and two quantities: a wide threshold, not an open interval."""
    assert _rise_or_open(1.0, 3.0, K) == pytest.approx(_one_output_threshold(3, 2), rel=1e-12)


def test_a_known_noise_keeps_the_threshold_of_192(shared_decay_reactor):
    assert _profile(shared_decay_reactor, sigma=0.02, n=5).delta == 1.92


def test_several_outputs_or_a_prior_take_the_profiled_quantitys_own(shared_decay_reactor):
    """From one more fit with the rate free: its degrees of freedom and the ratio of
    its variances, which the same fit by ``calibrate`` gives."""
    both = ["A", "B"]
    prof = _profile(shared_decay_reactor, observed_species=both, n=5)
    fit = _fit(shared_decay_reactor, observed_species=both)
    dof, ratio = fit.degrees_of_freedom[K], fit._noise_information.variance_ratio([7, 7])[0]
    assert prof.delta == pytest.approx(noise.profile_rise_95(dof, ratio), rel=0.02)
    assert 1.92 < prof.delta < _one_output_threshold(7, 2)

    pool = FreeICConfig(["A"], bounds=(0.1, 10.0), prior_log_std=1e-3)
    tight = _profile(shared_decay_reactor, free_ic=pool, n=5)
    # The pool is all but given, so close to one quantity is fitted, not two.
    assert tight.delta == pytest.approx(_one_output_threshold(7, 1), rel=0.02)


@pytest.mark.parametrize("bounds", [(0.1, 10.0), {"B": (0.01, 10.0)}])
def test_the_threshold_of_a_profiled_pool(shared_decay_reactor, bounds):
    """The profiled pool is not among the inner fits' pools, so the extra fit frees
    it beside them; a grid that starts at zero has no logarithm to start from."""
    prof = _profile(
        shared_decay_reactor, profile_param=None, profile_ic="A", observed_species=["A", "B"],
        free_ic=FreeICConfig(["B"], bounds=bounds) if isinstance(bounds, dict) else None,
        grid=np.array([0.0, 0.8, 0.95, 1.05, 1.2, 1.4]),
    )  # fmt: skip
    assert 1.92 < prof.delta < 5.0
    assert prof.ci[0] < prof.mle < prof.ci[1]


def test_a_best_point_on_a_bound_falls_back_to_counting(shared_decay_reactor):
    """The extra fit ends with the profiled rate on its bound, where it has no
    degrees of freedom of its own."""
    with pytest.warns(RuntimeWarning, match="ended on an"):
        prof = _profile(
            shared_decay_reactor, observed_species=["A", "B"], n=5,
            optimizer=OptimizerConfig(n_starts=1, bounds={K: (0.2, 1.0)}),
        )  # fmt: skip
    dof = 14 - 2
    expected = 0.5 * 14 * np.log1p(student_t.ppf(0.975, dof) ** 2 / dof)
    assert prof.delta == pytest.approx(expected)


# --- Fitted quantities that the data do not see --------------------------------

CHAIN_T = np.array([2.0, 5.0, 9.0, 14.0, 20.0])
CHAIN_A = np.exp(-0.1 * CHAIN_T) + np.array([0.02, -0.03, 0.02, 0.01, -0.02])


@pytest.fixture(scope="module")
def chain():
    """A batch reactor on ``A -> B -> C -> D``."""
    model = aquakin.load_model_from_file(FIXTURES / "decay_chain.yaml")
    return aquakin.BatchReactor(model, model.default_conditions())


def _chain_profile(chain, obs, free, species, param="k1", grid=None, **kw):
    options = {**ESTIMATE, "optimizer": OptimizerConfig(n_starts=1), **kw}
    return aquakin.profile_likelihood(
        chain, chain.model.default_concentrations(), obs, CHAIN_T[: len(obs)], free,
        grid=np.linspace(0.07, 0.14, 15) if grid is None else grid,
        profile_param=param, observed_species=species, **options,
    )  # fmt: skip


@pytest.mark.parametrize(("n", "unseen"), [(5, ["k2"]), (3, ["k2", "k3"])])
def test_unseen_parameters_use_up_no_degrees_of_freedom(chain, n, unseen):
    """A depends on k1 alone, so k1's interval is that of a fit of k1 alone, from the
    closed form. Counting the others widens it, and with three points and two of them
    leaves it open. The Laplace interval agrees."""
    t, y = CHAIN_T[:n], CHAIN_A[:n]

    def sse(k):
        return np.sum((np.exp(-k * t) - y) ** 2)

    best = minimize_scalar(sse, bounds=(0.05, 0.2), method="bounded", options={"xatol": 1e-12}).x
    rise = _one_output_threshold(n, 1)

    def excess(k):
        return 0.5 * n * np.log(sse(k) / sse(best)) - rise

    grid = np.linspace(0.05, 0.2, 61)
    prof = _chain_profile(chain, y[:, None], ["k1", *unseen], ["A"], grid=grid)
    assert prof.delta == pytest.approx(rise)
    right = brentq(excess, 0.01, best), brentq(excess, best, 0.5)
    assert prof.ci == pytest.approx(right, rel=2e-3)

    fit = aquakin.calibrate(
        chain, chain.model.default_concentrations(), y[:, None], t, ["k1", *unseen],
        observed_species=["A"], laplace=LaplaceConfig(method="gauss_newton"), **ESTIMATE,
    )  # fmt: skip
    assert fit.degrees_of_freedom["k1"] == pytest.approx(n - 1)
    assert prof.ci == pytest.approx(fit.intervals()["k1"], rel=0.03)


@pytest.mark.parametrize("method", ["fd", "gauss_newton"])
def test_parameters_that_cancel_in_what_is_measured_are_unseen(chain, method):
    """B + C + D depends on k1 alone: k2 and k3 move the parts and not the sum, up to
    round-off, which was taken for information. The rates are fitted as they are, in
    their own unit, and not as logarithms."""
    free, y = ["k1", "k2", "k3"], (1.0 - CHAIN_A)[:, None]
    options = {
        **ESTIMATE, "observation_fn": lambda C, p: jnp.sum(C[1:])[None],
        "transforms": dict.fromkeys(free, "none"),
    }  # fmt: skip
    fit = aquakin.calibrate(
        chain, chain.model.default_concentrations(), y, CHAIN_T, free,
        laplace=LaplaceConfig(method=method), **options,
    )  # fmt: skip
    assert fit.degrees_of_freedom["k1"] == pytest.approx(4.0)
    assert np.isnan([fit.degrees_of_freedom[k] for k in ("k2", "k3")]).all()
    if method == "fd":  # the profile's own fit does not take the method
        prof = _chain_profile(chain, y, free, None, **options)
        assert prof.delta == pytest.approx(_one_output_threshold(5, 1))


def _precise_fit(chain, observed, free, **options):
    """A fit of the chain's own solution, with each output off by a noise of its own."""
    solution = chain.solve(chain.model.default_concentrations(), (0.0, float(CHAIN_T[-1])), CHAIN_T)
    wobble = np.array([1.0, -1.5, 1.0, 0.5, -1.0])
    obs = [np.asarray(solution.C_named(s)) + size * np.roll(wobble, i) for i, (s, size) in enumerate(observed.items())]
    return aquakin.calibrate(
        chain, chain.model.default_concentrations(), np.column_stack(obs), CHAIN_T, free,
        observed_species=list(observed), laplace=LaplaceConfig(method="gauss_newton"),
        transforms=dict.fromkeys(free, "positive_log"), **{**ESTIMATE, **options},
    )  # fmt: skip


def test_precise_data_leave_an_unseen_parameter_its_prior(chain):
    """The data see nothing of k3, and are so precise that what its prior says of it is
    little beside them. Its standard deviation is the prior's all the same."""
    prior = aquakin.PriorConfig(use_model=False, extra={"k3": (0.2, 0.2)})
    fit = _precise_fit(chain, {"A": 1e-7}, ["k1", "k3"], priors=prior)
    assert fit.params_named_std["k3"] == pytest.approx(0.2, rel=1e-6)
    assert fit.degrees_of_freedom["k1"] == pytest.approx(4.0)


def test_a_precise_output_does_not_hide_what_a_noisy_one_sees(chain):
    """Only B sees k2, with much more noise than A has. A fixes k1, so the standard
    deviation of k2 is the one of a fit of B in k2 alone, in closed form."""
    fit = _precise_fit(chain, {"A": 2e-8, "B": 0.8}, ["k1", "k2"])

    def b(k2):
        return 0.1 / (k2 - 0.1) * (np.exp(-0.1 * CHAIN_T) - np.exp(-k2 * CHAIN_T))

    k2 = fit.params_named["k2"]
    slope = (b(k2 + 1e-6) - b(k2 - 1e-6)) / 2e-6
    noise_b = float(fit.sigma_estimate[1]) * np.sqrt(5.0 / 4.0)
    assert fit.params_named_std["k2"] == pytest.approx(noise_b / np.linalg.norm(slope), rel=1e-3)


def test_an_unseen_parameter_changes_nothing_with_several_outputs(chain):
    """A and B do not depend on k3, but changing it changes the solver's steps, which
    finite differences of the solve would take for an effect."""
    k1, k2 = 0.1, 0.05
    B = k1 / (k2 - k1) * (np.exp(-k1 * CHAIN_T) - np.exp(-k2 * CHAIN_T))
    obs = np.column_stack([CHAIN_A, B + np.array([-0.02, 0.01, 0.03, -0.02, 0.01])])
    profiles, fits = [], []
    for free in (["k1", "k2"], ["k1", "k2", "k3"]):
        profiles.append(_chain_profile(chain, obs, free, ["A", "B"]))
        fits.append(
            aquakin.calibrate(
                chain, chain.model.default_concentrations(), obs, CHAIN_T, free,
                observed_species=["A", "B"], laplace=LaplaceConfig(method="fd"), **ESTIMATE,
            )
        )  # fmt: skip
    assert profiles[1].delta == pytest.approx(profiles[0].delta, rel=1e-4)
    assert profiles[1].ci == pytest.approx(profiles[0].ci, rel=1e-3)
    for name in ("k1", "k2"):
        without, beside = (f.degrees_of_freedom[name] for f in fits)
        assert beside == pytest.approx(without, rel=1e-3)
    assert np.isnan(fits[1].degrees_of_freedom["k3"])


def test_a_quantity_seen_only_in_a_sum_has_the_interval_its_partners_bounds_give(two_rate_reactor):
    """Only ``k1 + k2`` is seen, with k2 between 0.4 and 0.6, so k1 has no standard
    deviation. Its interval is the sum's, whose noise is that of a fit of k1 alone, less
    0.6 at the lower end and 0.4 at the upper one."""
    t = np.array([0.3, 0.7, 1.2, 1.8, 2.5])
    wiggle = np.array([0.02, -0.03, 0.02, 0.01, -0.02])
    A, B = np.exp(-t) + wiggle, 1.0 - np.exp(-t) + 0.7 * wiggle[::-1]
    C0, obs = two_rate_reactor.model.default_concentrations(), np.column_stack([A, B])
    options = {**ESTIMATE, "observed_species": ["A", "B"]}
    alone = aquakin.calibrate(
        two_rate_reactor, C0, obs, t, ["A_to_B.k1"], laplace=LaplaceConfig(method="gauss_newton"), **options
    )
    ratio = alone._noise_information.variance_ratio([5, 5])[0]
    rise = noise.profile_rise_95(alone.degrees_of_freedom["A_to_B.k1"], ratio)

    def loss(total):
        x = np.exp(-total * t)
        return 2.5 * (np.log(np.mean((x - A) ** 2)) + np.log(np.mean((1.0 - x - B) ** 2)))

    best = minimize_scalar(loss, bounds=(0.7, 1.4), method="bounded", options={"xatol": 1e-10}).x
    low = brentq(lambda total: loss(total) - loss(best) - rise, 0.5, best)
    high = brentq(lambda total: loss(total) - loss(best) - rise, best, 2.0)

    free = ["A_to_B.k1", "A_to_B.k2"]
    prof = aquakin.profile_likelihood(
        two_rate_reactor, C0, obs, t, free, grid=np.linspace(0.2, 0.9, 71), profile_param=free[0],
        transforms=dict.fromkeys(free, "none"),
        optimizer=OptimizerConfig(n_starts=1, bounds={free[1]: (0.4, 0.6)}), **options,
    )  # fmt: skip
    assert prof.delta == pytest.approx(rise, rel=2e-3)
    assert prof.ci == pytest.approx((low - 0.6, high - 0.4), abs=3e-3)


def test_the_noise_of_a_profiled_quantity_on_a_bound_or_seen_by_a_spent_output():
    """From the record alone. On a bound, all observations together less the
    directions seen; undetermined when the only output that sees it is spent."""
    F = np.array([[[4.0, 0.0], [0.0, 0.0]]])
    on_bound = np.array([True, False])
    rms = noise.NoiseInformation(np.array([6.0]), F, np.zeros((2, 2)), on_bound)
    assert noise.profiled_dof(rms, 0) == pytest.approx((5.0, 6.0 / 5.0))

    J = np.vstack([[1.0, 0.0], np.column_stack([np.zeros(6), np.ones(6)])])
    rows = np.array([0, *[1] * 6])
    _, rms = noise.several_outputs([1, 6], J, rows, [0.1, 0.1], np.zeros(2, dtype=bool), 2)
    assert not noise.profiled_dof(rms, 0)[0] > 0.0
    assert noise.profiled_dof(rms, 1)[0] == pytest.approx(5.0)


# --- A grid too coarse for the interval ----------------------------------------


def test_a_grid_too_coarse_for_the_interval_says_which_range_to_use(chain):
    """Four points a decade against an interval of 5 %: the warning's range holds the
    interval, and following it gives the right one without a warning."""
    k1, k2 = 0.1, 0.05
    B = k1 / (k2 - k1) * (np.exp(-k1 * CHAIN_T) - np.exp(-k2 * CHAIN_T))
    obs = np.column_stack([np.exp(-k1 * CHAIN_T), B]) + np.tile([[0.01], [-0.01]], (3, 2))[:5]

    def profile(grid):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prof = _chain_profile(chain, obs, ["k1", "k2"], ["A", "B"], grid=grid, sigma=0.01)
        return prof, [str(w.message) for w in caught if "too coarse" in str(w.message)]

    right, quiet = profile(np.linspace(0.09, 0.11, 21))
    coarse, said = profile(np.geomspace(0.01, 1.0, 9))
    assert not quiet and len(said) == 1
    width = right.ci[1] - right.ci[0]
    assert np.max(np.abs(np.subtract(coarse.ci, right.ci))) > 0.1 * width
    for _ in range(2):  # the range is 40 times the interval, then 6 times
        start, end = map(float, re.search(r"between (\S+) and (\S+)\.$", said[0]).groups())
        assert start < right.ci[0] and right.ci[1] < end
        finer, said = profile(np.linspace(start, end, 15))
        if not said:
            break
    assert not said
    assert finer.ci == pytest.approx(right.ci, abs=0.02 * width)


def _beside_a_wall(offset):
    """A profile that rises steeply above its minimum and in a nearly straight line below
    it, on a grid of half-unit cells, with its bounds. Seven points lie below the
    threshold."""

    def rise(u):
        return 1.92 * (np.exp(8.0 * u) - 1.0 - 8.0 * u) / 23.0

    bounds = [brentq(lambda u: rise(u) - 1.92, *ends) for ends in ((-5.0, 0.0), (0.0, 1.0))]
    grid = np.linspace(-3.5, 1.5, 11) + offset
    fits = [SimpleNamespace(loss=rise(u)) for u in grid]
    return grid, fits, bounds


@pytest.mark.parametrize("side", [1, -1], ids=["wall above", "wall below"])
def test_the_minimum_beside_a_steep_wall_is_not_put_below_the_profile(side, recwarn):
    """The parabola through the lowest point and the one on the wall reached so far down
    that the lower bound came out at -0.49; it is -3."""
    grid, fits, (low, high) = _beside_a_wall(0.15)
    prof = _profile_result("k", np.sort(side * grid), fits[::side], 1.92)
    assert np.sum(prof.delta_loss < 1.92) == 7
    flat, steep = [side * bound for bound in prof.ci[::side]]
    assert flat == pytest.approx(low, abs=0.15) and steep == pytest.approx(high, abs=0.2)
    assert not recwarn.list


def test_a_profile_that_leaps_over_the_threshold_says_where():
    """The upper bound is somewhere in the cell of the wall, which the warning names."""
    grid, fits, (low, high) = _beside_a_wall(0.3)
    with pytest.warns(RuntimeWarning, match="too coarse") as caught:
        prof = _profile_result("k", grid, fits, 1.92)
    assert np.sum(prof.delta_loss < 1.92) == 7
    message = str(caught[0].message)
    assert "rises to 25.8 times the threshold" in message
    start, end = map(float, re.search(r"between (\S+) and (\S+)\.$", message).groups())
    assert start < high < end and end - start == pytest.approx(0.5)
    assert prof.ci[0] == pytest.approx(low, abs=0.1)

    # The mirrored profile leaps at its lower bound.
    with pytest.warns(RuntimeWarning, match="too coarse") as caught:
        mirrored = _profile_result("k", -grid[::-1], fits[::-1], 1.92)
    assert f"between {-end:.6g} and {-start:.6g}" in str(caught[0].message)
    assert mirrored.ci == pytest.approx((-prof.ci[1], -prof.ci[0]))

    # A grid that ends before the other bound: that side stays open.
    for part, losses in ((grid[4:], fits[4:]), (-grid[:3:-1], fits[:3:-1])):
        with pytest.warns(RuntimeWarning, match="rises to 25.8 times"):
            open_side = _profile_result("k", part, losses, 1.92)
        assert (open_side.ci[0] is None) != (open_side.ci[1] is None)


@pytest.mark.parametrize("offset", [0.0, 0.2, 0.5, 0.8])
@pytest.mark.parametrize("skew", [-0.8, 0.0, 0.8])
def test_three_points_below_the_threshold_place_the_interval(skew, offset):
    """A skewed profile whose interval holds three grid points is off by at most 4 % of
    its width, and draws no warning; with a third of the points, one does."""

    def rise(u):  # 1.92 at u = 1 or nearby, steeper on one side
        return 1.92 * u**2 if skew == 0.0 else 3.84 * (np.expm1(skew * u) - skew * u) / skew**2

    low, high = brentq(lambda u: rise(u) - 1.92, -5.0, 0.0), brentq(lambda u: rise(u) - 1.92, 0.0, 5.0)
    width = high - low
    # The first of three points inside, a fraction of the way along its cell.
    fine = low + width / 3.0 * (np.arange(-3, 7) + 0.1 + 0.8 * offset)
    for grid, warns in ((fine, False), (fine[::3], True)):
        fits = [SimpleNamespace(loss=rise(u)) for u in grid]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prof = _profile_result("k", grid, fits, 1.92)
        assert len(caught) == warns
        if not warns:
            assert prof.ci == pytest.approx((low, high), abs=0.04 * width)


def test_no_degrees_of_freedom_leave_the_interval_open(shared_decay_reactor):
    """Two points and two fitted quantities: a warning, an infinite threshold and no
    bound, and a chart without a threshold line."""
    with pytest.warns(RuntimeWarning, match="no 95 % threshold"):
        prof = aquakin.profile_likelihood(
            shared_decay_reactor, jnp.asarray([1.0, 0.0]), A_OBS[1:3, None], T_OBS[1:3], [K],
            grid=[0.08, 0.1, 0.12], profile_param=K, observed_species=["A"], free_ic=POOL,
            optimizer=OptimizerConfig(n_starts=1), **ESTIMATE,
        )  # fmt: skip
    assert prof.delta == float("inf") and prof.ci == (None, None)
    assert len(profile_chart(K, prof.grid, prof.delta_loss, None).references) == 0


def test_one_failed_grid_point_leaves_the_interval_as_it_was(shared_decay_reactor):
    """A gap at the first of nine points, outside the interval: the threshold is
    still that of the fits that worked, not the large-sample 1.92, and the best
    value and both bounds are the same."""
    prof = _profile(shared_decay_reactor, half=0.03, n=9)
    assert prof.grid[1] < prof.ci[0]
    fits = [None, *prof.fits[1:]]
    delta = _threshold(None, "estimate", prof.grid, fits, None, K)
    expected = pytest.approx(_one_output_threshold(7, 2))
    assert prof.delta == expected and delta == expected
    gap = _profile_result(K, prof.grid, fits, delta)
    assert gap.mle == prof.mle and gap.ci == pytest.approx(prof.ci, rel=1e-9)


def test_a_grid_out_of_order_is_refused(shared_decay_reactor):
    """One step back among steps forward is enough: the bounds are read in order."""
    with pytest.raises(ValueError, match="strictly ascending"):
        _profile(shared_decay_reactor, grid=[0.08, 0.12, 0.1, 0.14])


def test_a_profile_of_gaps_has_the_large_sample_threshold():
    assert _threshold(None, "estimate", [1.0, 2.0], [None, None], None, K) == 1.92
    assert noise.profile_rise_95(float("inf"), 1.0) == 1.92


def test_the_plant_profile_takes_the_same_threshold(simple_model, shared_decay_reactor):
    """The decay in a tank without flow, one channel and then two."""
    plant = Plant("batch", time_unit="s")
    plant.add_unit(
        CSTRUnit(name="tank", model=simple_model, volume=1.0, input_port_names=["in"], conditions={"T": 293.15})
    )
    plant.add_influent("feed", simple_model.influent({"A": 0.0}, Q=0.0), to="tank.in")
    y0 = plant.initial_state({"tank": simple_model.default_concentrations()})
    name = f"simple_decay.{K}"
    for channels in (["A"], ["A", "B"]):
        obs = np.column_stack([A_OBS, B_OBS])[:, : len(channels)]
        prof = plant_profile_likelihood(
            plant, jnp.asarray(obs), jnp.asarray(T_OBS), [name], grid=np.linspace(0.07, 0.13, 5),
            profile_param=name, target="tank", observed_channels=channels, y0=y0,
            free_ic=FreeICConfig(["tank.A"], bounds=(0.1, 10.0)), sigma="estimate", priors=None,
        )  # fmt: skip
        reactor = _profile(shared_decay_reactor, observed_species=channels, half=0.03, n=5)
        assert prof.delta == pytest.approx(reactor.delta, rel=0.01)
