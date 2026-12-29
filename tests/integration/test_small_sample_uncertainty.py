"""The uncertainty of a fit whose noise level is estimated from few data
(``loss="nll", sigma="estimate"``): the correction for the fitted quantities
(``aquakin.integrate.calibration.noise``) and the degrees of freedom.

- **Coverage**, by simulation on models with a closed form, so that hundreds of
  fits take a second: a nominal 95 % interval holds the true value 95 % of the
  time, where the uncorrected one (RMS noise, 1.96) does not.
- **Against ``scipy.optimize.curve_fit``**, whose standard error is the textbook
  one for a single output, through ``calibrate`` on the decay ``A -> B``.
- What the correction counts: priors, bounds, pools, several outputs, a plant.
- A fit with no degrees of freedom left: an infinite standard deviation, a
  warning that names the output and the parameter, and no silent number.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import curve_fit, least_squares
from scipy.stats import t as student_t

import aquakin
from aquakin import FreeICConfig, LaplaceConfig, OptimizerConfig
from aquakin.integrate.calibration import noise
from aquakin.plant import Plant
from aquakin.plant.cstr import CSTRUnit
from aquakin.study.form import _read_calibrate
from aquakin_ui.results import analysis_view

K = "A_to_B.k"
T_OBS = np.array([2.0, 5.0, 8.0, 12.0, 17.0, 24.0])
#: Residuals added to exp(-0.1 t), in the observations' unit.
WIGGLE = np.array([0.03, -0.02, 0.025, -0.03, 0.01, -0.015])
A_OBS = np.exp(-0.1 * T_OBS) + WIGGLE
GAUSS_NEWTON = LaplaceConfig(method="gauss_newton")


def _fit(reactor, obs=None, species=("A",), t=T_OBS, **kw):
    obs = A_OBS[:, None] if obs is None else obs
    options = dict(loss="nll", sigma="estimate", priors=None, laplace=GAUSS_NEWTON)
    return aquakin.calibrate(
        reactor, reactor.model.default_concentrations(), obs, t, [K],
        observed_species=species and list(species), **{**options, **kw},
    )  # fmt: skip


def _covered(info, before, error, target):
    """Whether the corrected and the uncorrected 95 % interval hold the truth."""
    q = student_t.ppf(0.975, info.degrees_of_freedom()[target])
    half = q * np.sqrt(info.variances()[1][target])
    return abs(error) < half, abs(error) < 1.96 * np.sqrt(before.variances()[1][target])


def _linear_coverage(designs, sigmas, target, n=2000, prior_std=None, seed=0):
    """``(corrected, uncorrected)`` coverage of a linear model ``y_j = X_j b``
    whose outputs have their own noise, fitted by the concentrated likelihood."""
    rng = np.random.default_rng(seed)
    p = designs[0].shape[1]
    N = np.array([len(X) for X in designs])
    prior = np.zeros((0, p)) if prior_std is None else np.diag(1.0 / np.asarray(prior_std))
    rows = np.concatenate([np.full(m, j) for j, m in enumerate(N)] + [np.full(len(prior), -1)])
    J = np.vstack([*designs, prior])
    hits = np.zeros(2)
    for _ in range(n):
        truth = np.zeros(p) if prior_std is None else rng.normal(0.0, prior_std)
        ys = [X @ truth + s * rng.standard_normal(len(X)) for X, s in zip(designs, sigmas, strict=True)]
        rms = np.asarray(sigmas, dtype=float)
        for _step in range(60):
            H = sum(X.T @ X / s**2 for X, s in zip(designs, rms, strict=True)) + prior.T @ prior
            b = np.linalg.solve(H, sum(X.T @ y / s**2 for X, y, s in zip(designs, ys, rms, strict=True)))
            rms = np.array([np.sqrt(np.mean((y - X @ b) ** 2)) for X, y in zip(designs, ys, strict=True)])
        pair = noise.several_outputs(N, J, rows, rms, np.zeros(p, dtype=bool), p)
        hits += _covered(*pair, b[target] - truth[target], target)
    return hits / n


def _line(n):
    return np.column_stack([np.ones(n), np.linspace(0.0, 1.0, n)])


@pytest.mark.parametrize(("points", "uncorrected"), [(6, 0.815), (9, 0.872)])
def test_the_interval_of_one_output_covers_95_percent(points, uncorrected):
    """A straight line through few points, where the theory is exact. The standard
    error of a coverage from 2000 fits is 0.5 %; the uncorrected interval is at the
    value its formula gives, 8 to 13 points short."""
    corrected, before = _linear_coverage([_line(points)], [1.0], target=1)
    assert corrected == pytest.approx(0.95, abs=0.015)
    assert before == pytest.approx(uncorrected, abs=0.03)


def test_a_nonlinear_fit_of_nine_points_covers_95_percent():
    """``a exp(-k t)`` in log parameters, fitted by least squares."""
    rng = np.random.default_rng(1)
    t = np.linspace(0.0, 3.0, 9)
    truth = np.log([1.0, 0.8])

    def model(q):
        return np.exp(q[0]) * np.exp(-np.exp(q[1]) * t)

    def solve(y):
        return least_squares(lambda q: model(q) - y, truth, method="lm")

    hits, n = np.zeros(2), 1000
    for _ in range(n):
        fit = solve(model(truth) + 0.03 * rng.standard_normal(9))
        rms = np.sqrt(np.mean(fit.fun**2))
        args = ([9], fit.jac, np.zeros(9), [rms], np.zeros(2, dtype=bool), 2)
        hits += _covered(*noise.several_outputs(*args), fit.x[1] - truth[1], 1)
    assert hits[0] / n == pytest.approx(0.95, abs=0.02)
    assert hits[1] / n < 0.91


def test_several_outputs_use_the_degrees_of_freedom_of_the_ones_that_matter():
    """Five precise points beside twenty noisy ones: the slope rests on the five, so
    its interval must be that of five points, not of 25. Counting ``N - p`` over
    both outputs gives 0.80."""
    corrected, before = _linear_coverage([_line(5), _line(20)], [0.1, 1.0], target=1)
    assert corrected == pytest.approx(0.95, abs=0.015)
    assert before < 0.80


def test_two_equal_outputs_of_few_points_stay_short_of_95_percent():
    """The documented limit: how to weigh two outputs of six points each is itself
    estimated, which the correction does not include. Better than before (77 %),
    not 95 %."""
    corrected, before = _linear_coverage([_line(6), _line(6)], [1.0, 1.0], target=1)
    assert corrected == pytest.approx(0.88, abs=0.02)
    assert before == pytest.approx(0.77, abs=0.03)


def test_a_prior_uses_up_fewer_degrees_of_freedom():
    """A tight prior on the intercept: the data determine little more than the slope,
    so a share near 1 is spent, not 2, and the interval covers 95 %."""
    X = _line(6)
    prior = np.diag([5.0, 0.0])
    rows = np.r_[np.zeros(6), -1, -1]
    args = ([6], np.vstack([X, prior]), rows, [1.0], np.zeros(2, dtype=bool), 2)
    info, _before = noise.several_outputs(*args)
    assert 1.0 < 6.0 - info.output_dof[0] < 1.2
    corrected, _ = _linear_coverage([X], [1.0], target=1, prior_std=[0.2, 1e6])
    assert corrected == pytest.approx(0.95, abs=0.015)


@pytest.mark.parametrize("method", ["gauss_newton", "fd"])
def test_the_standard_deviation_is_the_textbook_one(shared_decay_reactor, method):
    """One output: ``curve_fit``'s standard error, for the rate alone and with the
    initial pool fitted and included. The finite-difference Hessian also carries the
    model's own curvature, a few percent here."""
    rel = 1e-3 if method == "gauss_newton" else 0.05
    alone = _fit(shared_decay_reactor, laplace=LaplaceConfig(method=method))
    _, cov = curve_fit(lambda t, k: np.exp(-k * t), T_OBS, A_OBS, p0=[0.1])
    assert alone.params_named_std[K] == pytest.approx(np.sqrt(cov[0, 0]), rel=rel)
    assert alone.degrees_of_freedom == {K: pytest.approx(5.0)}

    both = _fit(
        shared_decay_reactor,
        free_ic=FreeICConfig(["A"]),
        laplace=LaplaceConfig(method=method, include_ic=True),
    )
    _, cov = curve_fit(lambda t, k, a: a * np.exp(-k * t), T_OBS, A_OBS, p0=[0.1, 1.0])
    assert both.params_named_std[K] == pytest.approx(np.sqrt(cov[0, 0]), rel=rel)
    assert both.ic_named_std[0]["A"] == pytest.approx(np.sqrt(cov[1, 1]), rel=rel)
    assert both.degrees_of_freedom == {K: pytest.approx(4.0), "ic[0].A": pytest.approx(4.0)}


def test_the_fitted_values_and_the_likelihood_do_not_change(shared_decay_reactor):
    """The correction is of the uncertainty: ``sigma_estimate`` stays the RMS
    residual the likelihood is maximized at."""
    fit = _fit(shared_decay_reactor)
    rms = np.sqrt(np.mean((np.exp(-fit.params_named[K] * T_OBS) - A_OBS) ** 2))
    assert fit.sigma_estimate[0] == pytest.approx(rms, rel=1e-5)
    expected = -3.0 * (np.log(2.0 * np.pi * rms**2) + 1.0)
    assert fit.log_likelihood == pytest.approx(expected, rel=1e-6)


def test_a_given_sigma_is_not_corrected(shared_decay_reactor):
    """Its standard deviation is ``sigma / |dy/dk|`` whatever the number of points,
    with infinitely many degrees of freedom; a loss without a scale has none."""
    fit = _fit(shared_decay_reactor, sigma=0.02)
    slope = T_OBS * np.exp(-fit.params_named[K] * T_OBS)
    assert fit.params_named_std[K] == pytest.approx(0.02 / np.linalg.norm(slope), rel=1e-3)
    assert fit.degrees_of_freedom == {K: float("inf")}
    assert _fit(shared_decay_reactor, sigma=None, loss="mse").degrees_of_freedom is None


def test_an_unseen_parameter_has_no_degrees_of_freedom(zero_order_pair_model):
    """With a given sigma too: ``k2`` makes only D, and only B is observed."""
    model = zero_order_pair_model
    reactor = aquakin.BatchReactor(model, model.default_conditions())
    with pytest.warns(RuntimeWarning, match="do not identify"):
        fit = aquakin.calibrate(
            reactor, model.default_concentrations(), T_OBS[:, None], T_OBS, list(model.parameters),
            observed_species=["B"], loss="nll", sigma=0.02, priors=None, laplace=GAUSS_NEWTON,
        )  # fmt: skip
    seen, unseen = model.parameters
    assert np.isfinite(fit.params_named_std[seen]) and fit.degrees_of_freedom[seen] == float("inf")
    assert np.isinf(fit.params_named_std[unseen]) and np.isnan(fit.degrees_of_freedom[unseen])


@pytest.mark.parametrize("method", ["gauss_newton", "fd"])
def test_identifiability_agrees_with_the_fit(shared_decay_reactor, method):
    """Two outputs and the initial pool: the report's standard deviations are the
    fit's, so the Hessian the result carries is at the corrected noise too."""
    obs = np.column_stack([A_OBS, 1.0 - np.exp(-0.1 * T_OBS) + 3.0 * WIGGLE[::-1]])
    fit = _fit(
        shared_decay_reactor,
        obs,
        ("A", "B"),
        free_ic=FreeICConfig(["A"]),
        laplace=LaplaceConfig(method=method, include_ic=True),
    )
    report = aquakin.identifiability(fit)
    assert report.std[K] == pytest.approx(fit.params_named_std[K], rel=1e-4)
    assert report.std["ic[0].A"] == pytest.approx(fit.ic_named_std[0]["A"], rel=1e-4)
    assert sum(fit._noise_information.output_dof) == pytest.approx(12.0 - 2.0, rel=1e-6)
    assert 4.0 < fit.degrees_of_freedom[K] < 10.0


def test_the_finite_difference_std_is_corrected_with_a_prior_too(shared_decay_reactor):
    """A prior on the initial pool about as tight as the data, so between one and
    two of the six degrees of freedom are spent and the correction is 10 to 20 %
    of the rate's standard deviation: the finite-difference route, which has no
    part of its Hessian per output, gives the Gauss-Newton route's figure to the
    few percent of the model's own curvature."""
    pool = FreeICConfig(["A"], bounds=(0.1, 10.0), prior_log_std=0.02)
    fd, gn = (
        _fit(shared_decay_reactor, free_ic=pool, laplace=LaplaceConfig(method=m, include_ic=True))
        for m in ("fd", "gauss_newton")
    )
    spent = 6.0 - gn._noise_information.output_dof[0]
    assert 1.2 < spent < 1.8
    assert np.sqrt(gn._noise_information.variance_ratio([6])[0]) > 1.1
    assert fd.degrees_of_freedom[K] == pytest.approx(gn.degrees_of_freedom[K], rel=1e-3)
    assert fd.params_named_std[K] == pytest.approx(gn.params_named_std[K], rel=0.05)


def test_a_parameter_on_a_bound_is_not_counted(shared_decay_reactor):
    """Held on its bound the rate followed no noise, so only the pool uses up a
    degree of freedom."""
    with pytest.warns(RuntimeWarning, match="ended on an"):
        fit = _fit(
            shared_decay_reactor,
            initial_params=jnp.asarray([0.3]),
            optimizer=OptimizerConfig(bounds={K: (0.15, 1.0)}),
            free_ic=FreeICConfig(["A"]),
            laplace=LaplaceConfig(method="gauss_newton", include_ic=True),
        )
    assert np.isnan(fit.degrees_of_freedom[K])
    assert fit.degrees_of_freedom["ic[0].A"] == pytest.approx(5.0)


def test_pools_held_fixed_are_counted_and_warned_about(shared_decay_reactor):
    """By default the rates' standard deviations hold the fitted pools. The pools
    still followed the noise, so they use up degrees of freedom, and a warning says
    the standard deviations leave them out, with a given sigma too."""
    pools = {"free_ic": FreeICConfig(["A"])}
    with pytest.warns(UserWarning, match=r"initial pools \['A'\] were fitted"):
        fit = _fit(shared_decay_reactor, **pools)
    assert fit.degrees_of_freedom == {K: pytest.approx(4.0)}
    with pytest.warns(UserWarning, match="include_ic=True"):
        _fit(shared_decay_reactor, sigma=0.02, **pools)


def test_draws_and_bands_have_student_t_tails(shared_decay_reactor):
    """Two degrees of freedom: the draws' central 95 % spans 4.30 standard
    deviations each side, not 1.96."""
    fit = _fit(shared_decay_reactor, A_OBS[:3, None], t=T_OBS[:3])
    model = shared_decay_reactor.model
    draws = fit.posterior_draws(model, 20000, seed=1)[:, model.param_index[K]]
    z = (draws - fit.params_named[K]) / fit.params_named_std[K]
    for q in (0.9, 0.975):
        assert np.quantile(z, q) == pytest.approx(student_t.ppf(q, 2.0), rel=0.07)
    # With several outputs the draws mix the noise levels of each: the same as
    # Student's t at the parameter's own degrees of freedom, to the approximation.
    obs = np.column_stack([A_OBS, 1.0 - np.exp(-0.1 * T_OBS) + 3.0 * WIGGLE[::-1]])
    two = _fit(shared_decay_reactor, obs, ("A", "B"))
    draws = two.posterior_draws(model, 4000, seed=1)[:, model.param_index[K]]
    z = (draws - two.params_named[K]) / two.params_named_std[K]
    assert np.quantile(z, 0.975) == pytest.approx(
        student_t.ppf(0.975, two.degrees_of_freedom[K]), rel=0.1
    )


def test_a_plant_fit_has_the_reactors_uncertainty(simple_model, shared_decay_reactor):
    """The same decay in a tank with no flow through ``Plant.calibrate``."""
    plant = Plant("batch", time_unit="s")
    plant.add_unit(
        CSTRUnit(name="tank", model=simple_model, volume=1.0, input_port_names=["in"], conditions={"T": 293.15})
    )
    plant.add_influent("feed", simple_model.influent({"A": 0.0}, Q=0.0), to="tank.in")
    y0 = plant.initial_state({"tank": simple_model.default_concentrations()})
    fit = plant.calibrate(
        jnp.asarray(A_OBS[:, None]), jnp.asarray(T_OBS), [f"simple_decay.{K}"], target="tank",
        observed_channels=["A"], y0=y0, loss="nll", sigma="estimate", priors=None, laplace=GAUSS_NEWTON,
    )  # fmt: skip
    reactor = _fit(shared_decay_reactor)
    name = f"simple_decay.{K}"
    assert fit.params_named_std[name] == pytest.approx(reactor.params_named_std[K], rel=1e-3)
    assert fit.degrees_of_freedom == {name: pytest.approx(5.0)}


# --- No degrees of freedom left -------------------------------------------------


@pytest.fixture(scope="module")
def one_point(shared_decay_reactor):
    """One rate fitted to one observation, and the warnings it gave."""
    with pytest.warns(RuntimeWarning) as caught:
        fit = _fit(shared_decay_reactor, A_OBS[:1, None], t=T_OBS[:1])
    return fit, [str(w.message) for w in caught]


def test_as_many_fitted_quantities_as_data_give_an_infinite_std(one_point):
    """The fit itself stands; the warning names the output and the parameter."""
    fit, said = one_point
    assert fit.params_named[K] == pytest.approx(-np.log(A_OBS[0]) / T_OBS[0], rel=1e-5)
    assert fit.params_named_std == {K: float("inf")}
    assert np.isnan(fit.degrees_of_freedom[K])
    assert any("'A' (1 observations)" in s and K in s and "Give sigma" in s for s in said)


def test_an_infinite_std_is_not_lost_downstream(one_point, simple_model, tmp_path):
    """The saved file holds it, the study's summary (JSON, which has no infinity)
    and the editor say in words that it is not determined, and draws are refused."""
    fit, _said = one_point
    folder = fit.save(tmp_path / "fit")
    assert aquakin.load_calibration(folder).params_named_std == {K: float("inf")}
    summary = _read_calibrate(tmp_path, None, folder)["summary"]
    assert summary["std"] == {K: None} and summary["std_status"] == {K: "not determined"}
    json.dumps(summary, allow_nan=False)
    tables = analysis_view({"kind": "calibrate", "summary": summary})["tables"]
    assert "not determined" in json.dumps(tables)
    with pytest.raises(ValueError, match="degenerate"):
        fit.posterior_draws(simple_model)


def test_an_output_without_degrees_of_freedom_leaves_the_others_to_speak():
    """An offset that only the second output sees, from one observation: the first
    output still determines the slope, at its own degrees of freedom."""
    X = np.zeros((7, 2))
    X[:6, 0] = np.linspace(1.0, 2.0, 6)
    X[6, 1] = 1.0
    rows = np.r_[np.zeros(6), 1]
    info, _ = noise.several_outputs([6, 1], X, rows, [0.1, 1e-9], np.zeros(2, dtype=bool), 2)
    np.testing.assert_allclose(info.output_dof, [5.0, 0.0], atol=1e-9)
    var, dof = info.variances()[1], info.degrees_of_freedom()
    assert var[0] == pytest.approx(0.01 * 6 / 5 / np.sum(X[:6, 0] ** 2))
    assert dof[0] == pytest.approx(5.0)
    assert np.isinf(var[1]) and np.isnan(dof[1])


def test_the_warning_names_an_observation_function_by_its_position(shared_decay_reactor):
    """Its outputs have no species to name."""
    with pytest.warns(RuntimeWarning, match=r"observation of output 0 \(1 observations\)"):
        fit = _fit(
            shared_decay_reactor,
            A_OBS[:1, None],
            t=T_OBS[:1],
            species=None,
            observation_fn=lambda C, p: C[..., :1],
        )
    assert fit.params_named_std == {K: float("inf")}


def test_with_every_coordinate_on_a_bound_nothing_is_counted():
    """No free quantity: every observation is a degree of freedom, and no
    coordinate has a variance."""
    fixed = np.ones(2, dtype=bool)
    H = np.diag([4.0, 9.0])
    one = noise.one_output(6.0, H, fixed, 2)
    several, _ = noise.several_outputs([6], _line(6), np.zeros(6), [1.0], fixed, 2)
    for info in (one, several):
        np.testing.assert_allclose(info.output_dof, [6.0])
        np.testing.assert_array_equal(info.variances()[1], [0.0, 0.0])
        assert np.isnan(info.degrees_of_freedom()).all()


def test_design_on_an_undetermined_fit_warns(shared_decay_reactor, one_point):
    """Discrimination design weighs the fits' covariance, which has no variance for
    a parameter the fit does not determine."""
    fit, _said = one_point
    pair = (shared_decay_reactor, fit)
    design = aquakin.Experiment(shared_decay_reactor.model.default_concentrations(), T_OBS, sigma=0.02)
    with pytest.warns(UserWarning, match=r"buzzi_ferraris' holds \['A_to_B.k'\]"):
        aquakin.rank_discrimination(pair, pair, [design])


def test_a_combination_the_data_do_not_see_costs_no_degree_of_freedom():
    """A linear fit of 10 observations whose third column is the sum of the first
    two: the residual has ``N - rank(X) = 8`` degrees of freedom, not ``N - 3``,
    and a further coefficient held on its bound leaves it at 8."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(10, 2))
    X = np.column_stack([X, X.sum(axis=1)])
    H = X.T @ X
    free = noise.one_output(10.0, H, np.array([False, False, False]), 3)
    assert free.output_dof == pytest.approx([10 - np.linalg.matrix_rank(X)], abs=1e-12)
    X = np.column_stack([rng.normal(size=10), X])
    held = noise.one_output(10.0, X.T @ X, np.array([True, False, False, False]), 4)
    assert held.output_dof == pytest.approx([10 - np.linalg.matrix_rank(X[:, 1:])], abs=1e-12)
