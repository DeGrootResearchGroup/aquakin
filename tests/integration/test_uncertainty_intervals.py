"""Confidence intervals of a fit: ``CalibrationResult.intervals`` (Laplace) and the
95 % threshold a profile likelihood takes by default.

The fits are of the decay ``A -> B`` from an initial concentration that is fitted
too, ``a exp(-k t)``: few points, noise estimated from them. The reference for one
output is the textbook interval, ``curve_fit``'s standard error times Student's t
quantile, and for the thresholds their coverage by simulation.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import curve_fit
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
