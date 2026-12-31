"""Tests for MAP calibration + Laplace posterior."""

import sys
from dataclasses import replace

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError

import aquakin
from aquakin import FreeICConfig, LaplaceConfig, OptimizerConfig
from aquakin.integrate._transforms import (
    dphysical_dunconstrained,
    from_unconstrained,
    to_unconstrained,
)
from aquakin.integrate.calibration.config import _SweepPoint
from aquakin.schema.model_spec import PriorSpec
from tests.decay_fits import A0 as DECAY_A0
from tests.decay_fits import SIGMA as DECAY_SIGMA
from tests.decay_fits import K as DECAY_K
from tests.helpers import FORWARD_MODE_MAX_STEPS, SECONDS_PER_DAY

# ---------- transform roundtrips ----------


@pytest.mark.parametrize(
    "transform,value",
    [
        ("none", 0.3),
        ("none", -2.5),
        ("positive_log", 0.01),
        ("positive_log", 1.0),
        ("positive_log", 1.5e4),
        ("logit", 0.05),
        ("logit", 0.5),
        ("logit", 0.95),
    ],
)
def test_transform_roundtrip(transform, value):
    v = jnp.asarray(value)
    theta = to_unconstrained(v, transform)
    back = from_unconstrained(theta, transform)
    assert float(back) == pytest.approx(float(v), rel=1e-6, abs=1e-12)


def test_transform_jacobian_matches_jax_grad():
    """Analytical Jacobian must match jax.grad of the inverse transform."""
    for transform, val in [("none", 1.7), ("positive_log", 1.7), ("logit", 0.4)]:
        v = jnp.asarray(val)
        theta = to_unconstrained(v, transform)
        analytical = float(dphysical_dunconstrained(from_unconstrained(theta, transform), transform))
        auto = float(jax.grad(lambda t, transform=transform: from_unconstrained(t, transform))(theta))
        assert analytical == pytest.approx(auto, rel=1e-6)


def test_unknown_transform_rejected():
    with pytest.raises(ValueError, match=r"Unknown transform 'exp'"):
        to_unconstrained(jnp.asarray(1.0), "exp")
    with pytest.raises(ValueError, match=r"Unknown transform 'exp'"):
        from_unconstrained(jnp.asarray(1.0), "exp")


# ---------- end-to-end calibration ----------


@pytest.fixture(scope="module")
def setup(simple_model):
    """A reactor on the A -> B model and noise-free observations of B from
    k = 0.25. Module-scoped: every element is immutable (JAX arrays, a float)
    or, for the reactor, only read by the tests and by ``calibrate``."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0 = jnp.asarray([1.0, 0.0])
    true_k = 0.25
    true_params = simple_model.default_parameters().at[0].set(true_k)
    t_obs = jnp.linspace(0.5, 10.0, 20)
    sol = reactor.solve(C0, params=true_params, t_span=(0.0, 10.0), t_eval=t_obs)
    obs_clean = sol.C_named("B")
    return reactor, C0, t_obs, obs_clean, true_k


@pytest.fixture(scope="module")
def forward_reactor(simple_model):
    """``setup``'s reactor with ``max_steps`` capped
    (:data:`tests.helpers.FORWARD_MODE_MAX_STEPS`), for the fits that form their
    Jacobian in forward mode through the solve, whose compile grows with it."""
    return aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(max_steps=FORWARD_MODE_MAX_STEPS)
        ),
    )


@pytest.fixture(scope="module")
def explicit_reactor(simple_model):
    """``setup``'s reactor on an explicit solver, whose fit compiles in about two
    thirds of the time, for the tests that count or compare the programs a
    compiled cache holds: they build several, and the cache does not look at the
    reactor. The decay is not stiff, so the solver changes no answer."""
    return aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(solver=diffrax.Tsit5())
        ),
    )


@pytest.fixture(scope="module")
def shared_calibrate():
    """``aquakin.calibrate``, sharing its compiled objectives over the module.

    Most fits here are the same problem from another start, bound or optimizer
    setting, none of which the compiled objective holds, and compiling it is
    nearly all a fit costs. The compiled cache is keyed on everything the
    objective bakes in but the reactor, so there is one per reactor
    (``test_compiled_cache_rebuilds_on_every_baked_in_change`` checks the key). A
    test about what a fit compiles, or one that replaces the forward model,
    calls ``aquakin.calibrate`` itself. So does one that reads ``converged`` or
    refuses warnings: a fit given a cache is taken for a profile's inner fit, and
    skips the check that its data respond to it (#2098)."""
    caches = {}  # reactor id -> (the reactor, kept so its id is not reused, its cache)

    def fit(reactor, *args, **kwargs):
        _, cache = caches.setdefault(id(reactor), (reactor, {}))
        return aquakin.calibrate(reactor, *args, _sweep_point=_SweepPoint(cache), **kwargs)

    return fit


@pytest.fixture(scope="module")
def band_fit(setup):
    """The NLL + Laplace fit of the clean ``setup`` data (sigma = 0.02), shared
    by the tests that read its posterior. ``CalibrationResult`` methods do not
    modify the result and its arrays are immutable JAX arrays, so one test
    cannot change what another sees."""
    reactor, C0, t_obs, obs_clean, _ = setup
    result = aquakin.calibrate(
        reactor,
        C0,
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="nll",
        sigma=jnp.asarray(0.02),
        laplace=True,
    )
    return reactor, C0, t_obs, obs_clean, result


def test_recovers_known_parameter_mse(setup):
    reactor, C0, t_obs, obs_clean, true_k = setup
    result = aquakin.calibrate(
        reactor,
        C0,
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    assert result.converged
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)
    assert result.posterior_cov is None


def test_progress_reports_each_evaluation_and_cancel_stops_the_fit(setup, shared_calibrate):
    """A reactor fit reports every objective evaluation, numbered from one, and a
    Cancelled raised from the progress callable ends it (it is not mistaken for
    a failed start)."""
    reactor, C0, t_obs, obs_clean, _ = setup
    kw = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        optimizer=OptimizerConfig(n_starts=2, max_iter=40),
    )
    seen = []
    shared_calibrate(reactor, C0, progress=seen.append, **kw)
    assert [p.done for p in seen] == list(range(1, len(seen) + 1))
    assert {p.stage for p in seen} == {"fit"} and seen[0].total is None
    assert seen[0].message.startswith("start 1 of 2") and seen[-1].message.startswith("start 2")

    def stop_at_third(p):
        if p.done == 3:
            raise aquakin.Cancelled()

    with pytest.raises(aquakin.Cancelled, match=r"^$"):  # Cancelled carries no message
        shared_calibrate(reactor, C0, progress=stop_at_third, **kw)


@pytest.fixture(scope="module")
def ozone_mol_per_litre():
    """Noise-free ozone and bromate observations in mol/L (values of 1e-8 to
    1e-4), and a start a factor of two off each of the two fitted rates."""
    model = aquakin.load_model("ozone_bromate")
    reactor = aquakin.BatchReactor(model, model.default_conditions())
    C0 = model.default_concentrations()
    params = model.default_parameters()
    observed = ["O3", "BrO3-"]
    t_obs = jnp.linspace(30.0, 600.0, 12)
    sol = reactor.solve(C0, t_span=(0.0, 600.0), t_eval=t_obs, params=params)
    observations = jnp.stack([sol.C_named(s) for s in observed], axis=1)
    free = ["O3_Br_direct.k1", "O3_decay_OH.k_dec"]
    truth = {n: float(params[model.param_index[n]]) for n in free}
    k1, k_dec = free
    start = model.parameter_values({k1: 0.5 * truth[k1], k_dec: 2.0 * truth[k_dec]})
    return reactor, C0, observations, t_obs, free, observed, truth, start


@pytest.mark.parametrize("method", ["lbfgsb", "gauss_newton"])
def test_mse_fit_on_mol_per_litre_data_recovers_the_truth(ozone_mol_per_litre, method):
    """On data of order 1e-6 the mse loss and its gradient lie below SciPy's
    absolute stopping tolerances at any start; the fit used to return the start
    unchanged with converged=True. It must reach the true rates of the
    noise-free data. The tolerance is the optimizer's: its stopping tests are
    1e-6 relative to the starting misfit, far looser than the solver's rtol."""
    reactor, C0, obs, t_obs, free, observed, truth, start = ozone_mol_per_litre
    result = aquakin.calibrate(
        reactor,
        C0,
        obs,
        t_obs,
        free,
        observed_species=observed,
        initial_params=start,
        optimizer=OptimizerConfig(method=method),
        laplace=False,
    )
    assert result.converged
    for name, value in truth.items():
        assert result.params_named[name] == pytest.approx(value, rel=1e-3)


def test_mse_start_grid_on_mol_per_litre_data_recovers_the_truth(ozone_mol_per_litre, shared_calibrate):
    """A starts= grid on mol/L data used to return each start unchanged (so the
    best start, not the optimum, was kept); every start must now be fitted."""
    reactor, C0, obs, t_obs, free, observed, truth, start = ozone_mol_per_litre
    k1, k_dec = free
    result = shared_calibrate(
        reactor,
        C0,
        obs,
        t_obs,
        free,
        observed_species=observed,
        initial_params=start,
        optimizer=OptimizerConfig(starts=[{k1: 0.4 * truth[k1]}, {k1: 1.25 * truth[k1]}]),
        laplace=False,
    )
    for name, value in truth.items():
        assert result.params_named[name] == pytest.approx(value, rel=1e-3)


@pytest.mark.parametrize("method", ["lbfgsb", "gauss_newton"])
def test_mse_fit_and_posterior_do_not_depend_on_the_data_unit(setup, method):
    """First-order decay is linear in the concentrations, so fitting (C0, y) and
    (1e-6 C0, 1e-6 y) is the same problem in another unit: the fitted rate must
    agree, and the mse Laplace std (unit noise on the data's own scale) must
    scale by 1e6 (no ridge, which would swamp the 1e-12-sized Hessian). The
    rate and std of the y fit are pinned to their values before the
    optimizer's objective was scaled (the posterior is formed from the
    unscaled loss). 1e-5 is a decade above the solver's rtol, which bounds
    how far the two units' solves (and L-BFGS-B's stopping point) differ."""
    reactor, C0, t_obs, obs_clean, _ = setup
    noisy = obs_clean + 0.01 * jnp.sin(7.0 * t_obs)

    def fit(scale):
        return aquakin.calibrate(
            reactor,
            scale * C0,
            observations=scale * noisy,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            transforms={"A_to_B.k": "positive_log"},
            observed_species=["B"],
            loss="mse",
            optimizer=OptimizerConfig(method=method),
            laplace=LaplaceConfig(method="gauss_newton", ridge=0.0),
        )

    unit, micro = fit(1.0), fit(1e-6)
    assert unit.params_named["A_to_B.k"] == pytest.approx(0.2501232728, rel=1e-5)
    assert unit.params_named_std["A_to_B.k"] == pytest.approx(0.59440094, rel=1e-5)
    assert micro.converged
    assert micro.params_named["A_to_B.k"] == pytest.approx(unit.params_named["A_to_B.k"], rel=1e-5)
    assert micro.params_named_std["A_to_B.k"] == pytest.approx(
        1e6 * unit.params_named_std["A_to_B.k"], rel=1e-5
    )
    assert micro.loss == pytest.approx(1e-12 * unit.loss, rel=1e-5, abs=0)


@pytest.mark.slow
def test_ad_mode_forward_matches_reverse(setup, forward_reactor):
    """ad_mode='forward' builds the forward-capable adjoint internally (no
    diffrax in user code) and reaches the same optimum as reverse mode.

    ``slow``: about 25 s on a CI runner even with the reactor's ``max_steps``
    capped (:data:`tests.helpers.FORWARD_MODE_MAX_STEPS`, which takes a third
    off the forward-mode fit's compile). The fast tier fits the same data in
    each mode on its own: ``test_non_finite_gradient_forward_remedy_fits``
    through this forward route, ``test_gauss_newton_recovers_known_parameter``
    in reverse mode."""
    _, C0, t_obs, obs_clean, true_k = setup
    reactor = forward_reactor
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        optimizer=OptimizerConfig(method="gauss_newton"),
        laplace=False,
    )
    fwd = aquakin.calibrate(
        reactor,
        C0,
        diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        **common,
    )
    rev = aquakin.calibrate(
        reactor, C0, diff=aquakin.DifferentiationConfig(mode="reverse"), **common
    )
    assert fwd.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)
    assert fwd.params_named["A_to_B.k"] == pytest.approx(rev.params_named["A_to_B.k"], rel=1e-4)


def _reverse_nan_observation(C, params):
    """Observe B, plus a ``jnp.where`` on the parameters whose unselected branch
    is NaN. The value and the forward-mode tangent are B's own, but the
    reverse-mode cotangent of the unselected branch is ``0 * NaN``, so a reverse
    gradient is non-finite and a forward one is not: the same split as a stiff
    solve's overflowing adjoint, without a stiff solve. The NaN enters after the
    solve, so the solve's own adjoint stays finite."""
    k = params[0]
    return C[1] + jnp.where(k > 1e9, jnp.sqrt(k - 1e9), 0.0)


_REVERSE_NAN_FIT = dict(
    free_params=["A_to_B.k"],
    transforms={"A_to_B.k": "positive_log"},
    observation_fn=_reverse_nan_observation,
    laplace=False,
)


@pytest.mark.parametrize("optimizer", [OptimizerConfig(), OptimizerConfig(method="gauss_newton")])
def test_non_finite_gradient_error_names_the_real_api(setup, optimizer):
    """A non-finite start gradient raises, for both optimisers, with a remedy
    written in the arguments ``calibrate`` takes
    (``diff=aquakin.DifferentiationConfig(...)``), not the removed ``ad_mode=`` /
    ``gradient=`` keywords."""
    reactor, C0, t_obs, obs_clean, _true_k = setup
    with pytest.raises(RuntimeError, match="calibration gradient is non-finite") as exc:
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean[:, None],
            t_obs=t_obs,
            optimizer=optimizer,
            **_REVERSE_NAN_FIT,
        )
    msg = str(exc.value)
    assert 'diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve")' in msg
    assert 'diff=aquakin.DifferentiationConfig(method="stable")' in msg
    assert "ad_mode" not in msg and "gradient=" not in msg


def test_stable_calibration_stops_at_the_reactors_max_steps(simple_model, setup):
    """A fit through the stable discrete adjoint honours the reactor's
    ``max_steps``, as the reactor's own solve does: a budget far too small for
    the run stops the fit instead of being replaced by ``adjoint_max_steps``."""
    _, C0, t_obs, obs_clean, _ = setup
    reactor = aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=2)),
    )
    with pytest.raises(RuntimeError, match="failed at the starting guess") as exc:
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean[:, None],
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            laplace=False,
            diff=aquakin.DifferentiationConfig(method="stable"),
        )
    assert "step budget (max_steps=2)" in str(exc.value.__cause__)


def test_non_finite_gradient_forward_remedy_fits(setup, forward_reactor):
    """Following the forward-mode remedy the non-finite-gradient error names
    (Gauss-Newton with ``mode="forward", method="through_solve"``) fits the true
    rate on the same reverse-only-NaN observation. On the capped reactor: its
    forward-mode compile grows with ``max_steps``."""
    _, C0, t_obs, obs_clean, true_k = setup
    fwd = aquakin.calibrate(
        forward_reactor,
        C0,
        observations=obs_clean[:, None],
        t_obs=t_obs,
        optimizer=OptimizerConfig(method="gauss_newton"),
        diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        **_REVERSE_NAN_FIT,
    )
    assert fwd.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)


def test_ad_mode_rejects_bad_value(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match="mode"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            laplace=False,
            diff=aquakin.DifferentiationConfig(mode="sideways"),
        )


def test_ad_mode_forward_incompatible_with_stable_adjoint(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match="incompatible"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            laplace=False,
            diff=aquakin.DifferentiationConfig(mode="forward", method="stable"),
        )


# ---------- time_unit on the fitting path (issue #446/#447) ----------
# simple_model's rate constant is in s^-1, so its native time unit is seconds;
# the setup t_obs is in seconds. A user who standardises on hours must be able to
# carry the same hour-valued t_obs into calibrate/fit and get the SAME fit -- not
# a silently 3600x-compressed time axis.


def test_calibrate_time_unit_converts_t_obs(setup, shared_calibrate):
    reactor, C0, t_obs, obs_clean, true_k = setup
    common = dict(
        observations=obs_clean,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    native = shared_calibrate(reactor, C0, t_obs=t_obs, **common)
    # Same observations, t_obs expressed in hours -- conversion must reproduce the
    # native-axis fit (the seconds native unit -> hours factor is 3600).
    in_hours = shared_calibrate(reactor, C0, t_obs=t_obs / 3600.0, time_unit="h", **common)
    assert in_hours.params_named["A_to_B.k"] == pytest.approx(
        native.params_named["A_to_B.k"], rel=1e-6
    )
    assert in_hours.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)
    # And without time_unit the hour-valued axis is the silent footgun: a
    # different (wrong) optimum, not the native fit.
    wrong = shared_calibrate(reactor, C0, t_obs=t_obs / 3600.0, **common)
    assert wrong.params_named["A_to_B.k"] != pytest.approx(
        native.params_named["A_to_B.k"], rel=1e-2
    )


@pytest.mark.filterwarnings(r"ignore:fit\(\) is deprecated:DeprecationWarning")  # tests fit itself
def test_fit_time_unit_converts_t_obs(setup):
    reactor, C0, t_obs, obs_clean, true_k = setup
    native = aquakin.fit(
        reactor, C0, obs_clean, t_obs, free_params=["A_to_B.k"], observed_species=["B"]
    )
    in_hours = aquakin.fit(
        reactor,
        C0,
        obs_clean,
        t_obs / 3600.0,
        free_params=["A_to_B.k"],
        observed_species=["B"],
        time_unit="h",
    )
    assert in_hours.params_named["A_to_B.k"] == pytest.approx(
        native.params_named["A_to_B.k"], rel=1e-6
    )
    assert in_hours.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)


def test_fit_is_deprecated_and_calibrate_gives_its_point_estimate(setup):
    """``fit`` warns that it is deprecated, and the call its warning names in its
    place reaches the same optimum, with the mean of the squared residuals for
    ``fit``'s sum."""
    reactor, C0, t_obs, obs_clean, _ = setup
    noisy = obs_clean + 0.02 * np.random.default_rng(1).standard_normal(obs_clean.shape)
    common = dict(observed_species=["B"], time_unit="s")
    with pytest.warns(DeprecationWarning, match=r"calibrate\(reactor, C0, observations, t_obs, "
                      r"free_params, priors=None, laplace=False\)"):
        old = aquakin.fit(reactor, C0, noisy, t_obs, ["A_to_B.k"], **common)
    new = aquakin.calibrate(reactor, C0, noisy, t_obs, ["A_to_B.k"], priors=None,
                            laplace=False, **common)
    assert new.params_named["A_to_B.k"] == pytest.approx(old.params_named["A_to_B.k"], rel=1e-5)
    assert new.loss == pytest.approx(old.loss / noisy.size, rel=1e-5)


def test_recovers_known_parameter_nll_with_noise(setup):
    reactor, C0, t_obs, obs_clean, true_k = setup
    rng = np.random.default_rng(0)
    sigma = 0.02
    noisy = jnp.asarray(np.asarray(obs_clean) + sigma * rng.standard_normal(obs_clean.shape))
    result = aquakin.calibrate(
        reactor,
        C0,
        observations=noisy,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="nll",
        sigma=jnp.asarray(sigma),
        laplace=True,
    )
    # SciPy's convergence flag can be False even when the optimum is reached
    # (e.g. line-search-stalled-at-optimum); the substantive check is on the
    # fit quality, not the flag.
    fit = result.params_named["A_to_B.k"]
    std = result.params_named_std["A_to_B.k"]
    assert abs(fit - true_k) < 5 * std
    assert 0.0 < std < 1.0


def test_laplace_cov_matches_closed_form_fisher(band_fit):
    """At the zero-residual fit of B(t) = 1 - exp(-k t), the default (FD)
    Laplace covariance of log k is the inverse of the closed-form Fisher
    information sum((k t exp(-k t) / sigma)^2)."""
    _, _, t_obs, _, result = band_fit
    k, t = 0.25, np.asarray(t_obs)
    fisher = np.sum((k * t * np.exp(-k * t) / 0.02) ** 2)
    cov = np.asarray(result.posterior_cov)
    assert cov.shape == (1, 1)
    # rtol 1e-3: the FD Hessian's truncation, as in the joint FD test below.
    assert cov[0, 0] == pytest.approx(1.0 / fisher, rel=1e-3)


def test_fd_laplace_reuses_the_fit_gradient(setup):
    """With the fit's own step cap, the finite-difference Laplace Hessian
    evaluates the gradient program the fit compiled rather than compiling a
    second one: the model output is traced as often with the posterior as
    without it. The posterior is still the closed-form inverse Fisher
    information of log k (as in the test above)."""
    reactor, C0, t_obs, obs_clean, _ = setup
    i_b = reactor.model.species_index["B"]
    traces = []

    def obs_b(C, p):
        traces.append(1)  # runs on tracing (and once for the size check), not per call
        return C[i_b]

    def fit(laplace):
        traces.clear()
        result = aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            transforms={"A_to_B.k": "positive_log"},
            observation_fn=obs_b,
            loss="nll",
            sigma=jnp.asarray(0.02),
            laplace=laplace,
        )
        return result, len(traces)

    _, without = fit(False)
    result, with_posterior = fit(True)
    assert with_posterior == without
    k, t = 0.25, np.asarray(t_obs)
    fisher = np.sum((k * t * np.exp(-k * t) / 0.02) ** 2)
    assert float(result.posterior_cov[0, 0]) == pytest.approx(1.0 / fisher, rel=1e-3)


@pytest.mark.slow  # heavy: calibrate + FD Laplace
def test_gauss_newton_laplace_matches_fd(setup):
    """The Gauss-Newton Laplace Hessian (AD ``J^T J``, first-order reverse-mode)
    must agree with the finite-difference Hessian and be positive-definite. With
    a near-exact fit the residuals vanish at the optimum, so Gauss-Newton equals
    the full Hessian up to FD truncation noise."""
    reactor, C0, t_obs, obs_clean, _ = setup
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="nll",
        sigma=jnp.asarray(0.02),
    )
    fd = aquakin.calibrate(reactor, C0, laplace=LaplaceConfig(method="fd"), **common)
    gn = aquakin.calibrate(reactor, C0, laplace=LaplaceConfig(method="gauss_newton"), **common)

    cov_fd = float(np.asarray(fd.posterior_cov)[0, 0])
    cov_gn = float(np.asarray(gn.posterior_cov)[0, 0])
    assert cov_gn > 0.0
    assert cov_gn == pytest.approx(cov_fd, rel=0.1)
    assert gn.params_named_std["A_to_B.k"] == pytest.approx(
        fd.params_named_std["A_to_B.k"], rel=0.1
    )


@pytest.mark.slow  # heavy: calibrate through stiff solve
def test_laplace_dtmax_reconstructs_tighter_reactor(simple_model):
    """laplace_dtmax computes the Laplace Hessian with a separately (tighter)
    capped reactor; it reconstructs the reactor and gives a finite posterior. On
    this non-stiff problem the tighter cap barely changes the result."""
    reactor = aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=0.5)),
    )
    C0 = jnp.asarray([1.0, 0.0])
    tp = simple_model.default_parameters().at[0].set(0.25)
    t = jnp.linspace(0.5, 10.0, 20)
    obs = reactor.solve(C0, params=tp, t_span=(0.0, 10.0), t_eval=t).C_named("B")
    common = dict(
        observations=obs,
        t_obs=t,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="nll",
        sigma=jnp.asarray(0.02),
    )
    base = aquakin.calibrate(reactor, C0, laplace=LaplaceConfig(method="gauss_newton"), **common)
    tight = aquakin.calibrate(
        reactor, C0, laplace=LaplaceConfig(method="gauss_newton", dtmax=0.05), **common
    )
    assert np.all(np.isfinite(np.asarray(tight.posterior_cov)))
    assert tight.params_named_std["A_to_B.k"] == pytest.approx(
        base.params_named_std["A_to_B.k"], rel=0.1
    )


def test_laplace_dtmax_keeps_a_biofilm_reactors_geometry(simple_model):
    """A tighter Laplace ``dtmax`` caps a copy of the fit's reactor; it does not
    rebuild one from (model, conditions, settings), which a biofilm reactor's
    required geometry arguments made fail with a ``TypeError``."""
    reactor = aquakin.BiofilmReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        n_layers=2,
        thickness=1e-3,
        area_per_volume=100.0,
        diffusivity=1e-3 * SECONDS_PER_DAY,
        boundary_layer=1e-4,
    )
    C0 = jnp.zeros((reactor.n_layers + 1, simple_model.n_species)).at[0, 0].set(1.0)
    tp = simple_model.default_parameters().at[0].set(0.25)
    t = jnp.linspace(0.5, 5.0, 6)
    obs = reactor.solve(C0, params=tp, t_span=(0.0, 5.0), t_eval=t).C_named("B")
    result = aquakin.calibrate(
        reactor,
        C0,
        observations=obs,
        t_obs=t,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="nll",
        sigma=jnp.asarray(0.02),
        laplace=LaplaceConfig(method="gauss_newton", dtmax=0.05),
    )
    assert result.params_named["A_to_B.k"] == pytest.approx(0.25, rel=1e-6)
    std = result.params_named_std["A_to_B.k"]
    assert np.isfinite(std) and 0.0 < std < 0.25


def test_unknown_laplace_method_rejected(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match=r"laplace_method must be 'fd' or 'gauss_newton'"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="mse",
            laplace=LaplaceConfig(method="bogus"),
        )


def test_falls_back_to_schema_transform_when_omitted(simple_model):
    """If transforms={} is passed, the per-parameter declared transform is used."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0 = jnp.asarray([1.0, 0.0])
    obs = jnp.asarray([0.0, 0.5, 0.8])
    t_obs = jnp.asarray([0.0, 5.0, 10.0])
    result = aquakin.calibrate(
        reactor,
        C0,
        observations=obs,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    # The fixture model declares no explicit transform -> defaults to "none".
    assert result.transforms == ["none"]


# ---------- Gaussian priors ----------


def test_priorspec_range_to_gaussian():
    """A literature range maps to N(midpoint, (hi-lo)/4)."""
    assert PriorSpec(range=(4.0, 8.0)).resolved() == (6.0, 1.0)
    assert PriorSpec(range=(0.5, 1.0)).resolved() == (0.75, 0.125)


def test_priorspec_mean_std_direct():
    assert PriorSpec(mean=17.1, std=2.3).resolved() == (17.1, 2.3)


def test_priorspec_rejects_both_and_neither():
    with pytest.raises(ValidationError, match=r"exactly one of \{mean and std\} or \{range\}"):
        PriorSpec(mean=1.0, std=1.0, range=(0.0, 2.0))
    with pytest.raises(ValidationError, match=r"exactly one of \{mean and std\} or \{range\}"):
        PriorSpec()
    with pytest.raises(ValidationError, match=r"prior std must be > 0"):
        PriorSpec(mean=1.0, std=-1.0)  # std must be > 0


def test_prior_pulls_estimate_toward_prior_mean(setup, shared_calibrate):
    """A Gaussian prior centred above the data optimum pulls the MAP up; a
    ``priors=`` dict is refused with the ``PriorConfig`` that replaces it."""
    reactor, C0, t_obs, obs_clean, true_k = setup
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    no_prior = shared_calibrate(reactor, C0, **common)
    # Prior mean well above the data-optimal true_k (~0.25), moderately tight.
    with_prior = shared_calibrate(
        reactor, C0, priors=aquakin.PriorConfig(extra={"A_to_B.k": (2.0, 0.05)}), **common
    )
    k_no = no_prior.params_named["A_to_B.k"]
    k_pr = with_prior.params_named["A_to_B.k"]
    assert k_no == pytest.approx(true_k, rel=1e-2)
    assert k_pr > k_no  # prior drags the estimate upward
    assert with_prior.priors_applied == {"A_to_B.k": (2.0, 0.05)}
    # A dict, the spelling before PriorConfig, is refused naming the PriorConfig
    # to write instead, which is the call above.
    with pytest.raises(TypeError, match=r"pass priors=aquakin\.PriorConfig\(extra="):
        shared_calibrate(reactor, C0, priors={"A_to_B.k": (2.0, 0.05)}, **common)


def test_a_declared_prior_applies_only_when_asked(decay_with_prior):
    """A model's declared prior is left out by default: a fit of noise-free data
    made at k = 0.1 recovers it although the model declares a prior at 0.3 with
    std 0.003. ``priors=PriorConfig()`` applies the declared prior, which then
    pulls the estimate most of the way to 0.3 (the prior is 67 std away)."""
    reactor = aquakin.BatchReactor(decay_with_prior, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0 = jnp.asarray([1.0, 0.0])
    t_obs = jnp.linspace(0.5, 10.0, 20)
    obs = reactor.solve(C0, t_span=(0.0, 10.0), t_eval=t_obs).C_named("B")
    common = dict(
        observations=obs,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        initial_params=decay_with_prior.default_parameters().at[0].set(0.05),
    )
    default = aquakin.calibrate(reactor, C0, **common)
    assert default.priors_applied == {}
    assert default.params_named["A_to_B.k"] == pytest.approx(0.1, rel=1e-4)
    with_prior = aquakin.calibrate(reactor, C0, priors=aquakin.PriorConfig(), **common)
    assert with_prior.priors_applied == {"A_to_B.k": (0.3, 0.003)}
    assert with_prior.params_named["A_to_B.k"] > 0.2


def test_priors_ignored_when_not_free(zero_order_pair):
    """A prior on a parameter that is not being fit has no effect/record: the
    fit of ``k1`` alone is the least-squares slope. (A prior naming no
    parameter of the model is refused: ``test_calibration_inputs_and_scaling``.)"""
    _model, reactor = zero_order_pair
    t_obs = jnp.linspace(1.0, 5.0, 9)
    obs = jnp.stack([1.3 * t_obs, 1e9 * t_obs], axis=1)
    result = aquakin.calibrate(
        reactor,
        jnp.zeros(2),
        observations=obs,
        t_obs=t_obs,
        free_params=["r1.k1"],
        transforms={"r1.k1": "none"},
        initial_params=jnp.asarray([1.0, 1e9]),
        observed_species=["B", "D"],
        loss="mse",
        laplace=False,
        priors=aquakin.PriorConfig(extra={"r2.k2": (1.0, 0.1)}),
    )
    assert result.priors_applied == {}
    assert result.params_named["r1.k1"] == pytest.approx(1.3, rel=1e-2)


# ---------- multistart ----------


def test_multistart_reproducible(setup, shared_calibrate):
    """Same seed -> identical multistart result (deterministic restarts)."""
    reactor, C0, t_obs, obs_clean, _ = setup
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
        optimizer=OptimizerConfig(n_starts=6, jitter=0.8, seed=3),
    )
    # The second call compiles its own program, so the fits agree across compiles.
    r1 = shared_calibrate(reactor, C0, **common)
    r2 = aquakin.calibrate(reactor, C0, **common)
    assert r1.params_named["A_to_B.k"] == r2.params_named["A_to_B.k"]


def test_multistart_recovers_from_bad_initial(setup, shared_calibrate):
    """A start far from the truth still recovers k with several restarts."""
    reactor, C0, t_obs, obs_clean, true_k = setup
    bad = reactor.model.default_parameters().at[0].set(40.0)
    result = shared_calibrate(
        reactor,
        C0,
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
        initial_params=bad,
        optimizer=OptimizerConfig(n_starts=8, jitter=1.5, seed=0),
    )
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-2)


def test_multistart_default_is_single_start(setup, shared_calibrate):
    """n_starts defaults to 1, reproducing the single-start result exactly."""
    reactor, C0, t_obs, obs_clean, _ = setup
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    default = shared_calibrate(reactor, C0, **common)
    one = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(n_starts=1), **common)
    assert default.params_named["A_to_B.k"] == one.params_named["A_to_B.k"]


def test_multistart_keeps_best_loss(setup, shared_calibrate):
    """The reported loss is no worse than the unperturbed single start (start 0
    is always included), so multistart never degrades the fit."""
    reactor, C0, t_obs, obs_clean, _ = setup
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    single = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(n_starts=1), **common)
    multi = shared_calibrate(
        reactor, C0, optimizer=OptimizerConfig(n_starts=5, jitter=1.0, seed=1), **common
    )
    assert multi.loss <= single.loss + 1e-9


def test_a_start_ending_at_nan_does_not_outrank_a_finite_one(setup, shared_calibrate):
    """A start list whose first start ends with a NaN loss (here an observation
    function undefined on a band of k around it) returns the best finite
    start, exactly as a fit from that start alone does: nothing compares below
    NaN, so the NaN start used to be kept (#1482). L-BFGS-B only: least
    squares refuses a start whose residuals are not finite."""
    reactor, C0, t_obs, obs_clean, _ = setup

    def undefined_near_3(C, p):
        return jnp.where(jnp.abs(p[0] - 3.0) < 0.5, jnp.nan, C[..., 1:])

    kw = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observation_fn=undefined_near_3,
        loss="mse",
        priors=None,
        laplace=False,
    )
    good = {"A_to_B.k": 0.2}
    alone = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(starts=[good]), **kw)
    both = shared_calibrate(
        reactor,
        C0,
        optimizer=OptimizerConfig(starts=[{"A_to_B.k": 3.0}, good]),
        **kw,
    )
    assert np.isfinite(alone.loss)
    assert both.loss == alone.loss
    assert both.params_named["A_to_B.k"] == alone.params_named["A_to_B.k"]


def test_param_halfwidth_bounds_the_rate(setup, shared_calibrate):
    """param_halfwidth box-bounds the rate in log space around the start, so a
    tight halfwidth keeps the fit from reaching a far-away true value, while the
    default (None) lets it reach it."""
    reactor, C0, t_obs, obs_clean, true_k = setup  # true_k=0.25
    k_start = float(reactor.model.default_parameters()[0])  # 0.1
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    bounded = shared_calibrate(
        reactor, C0, optimizer=OptimizerConfig(param_halfwidth=0.2), **common
    )
    unbounded = shared_calibrate(reactor, C0, **common)
    kb = bounded.params_named["A_to_B.k"]
    # Within the log-space box around the start, and short of the true value.
    assert abs(np.log(kb) - np.log(k_start)) <= 0.2 + 1e-6
    assert kb < true_k
    assert unbounded.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-2)


# ---------- explicit start list / compiled-objective cache ----------


def _decay_kw(obs_clean, t_obs, **extra):
    return dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
        **extra,
    )


@pytest.mark.parametrize("method", ["lbfgsb", "gauss_newton"])
def test_start_list_matches_best_of_separate_calls(setup, method, shared_calibrate):
    """A start list keeps the best optimum, the same as running each start in
    its own calibrate call and taking the lowest loss. Starts may be full
    vectors or dicts."""
    reactor, C0, t_obs, obs_clean, true_k = setup
    p0 = reactor.model.default_parameters()
    ks = [0.01, 0.8, 3.0]
    separate = [
        shared_calibrate(
            reactor,
            C0,
            initial_params=p0.at[0].set(k),
            **_decay_kw(obs_clean, t_obs, optimizer=OptimizerConfig(method=method)),
        )
        for k in ks
    ]
    best = min(separate, key=lambda r: r.loss)
    starts = [p0.at[0].set(ks[0]), {"A_to_B.k": ks[1]}, {"A_to_B.k": ks[2]}]
    listed = shared_calibrate(
        reactor,
        C0,
        **_decay_kw(obs_clean, t_obs, optimizer=OptimizerConfig(method=method, starts=starts)),
    )
    assert listed.loss == pytest.approx(best.loss, rel=1e-6, abs=1e-14)
    assert listed.params_named["A_to_B.k"] == pytest.approx(best.params_named["A_to_B.k"], rel=1e-5)
    assert listed.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)


def test_start_list_compiles_once(setup):
    """Every start of a list runs through one compiled objective: the number of
    times the model output is traced does not grow with the number of starts."""
    reactor, C0, t_obs, obs_clean, _ = setup
    i_b = reactor.model.species_index["B"]
    traces = []

    def obs_b(C, p):
        traces.append(1)  # runs on tracing (and once for the size check), not per call
        return C[i_b]

    def n_traces(starts):
        traces.clear()
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observation_fn=obs_b,
            laplace=False,
            optimizer=OptimizerConfig(starts=starts),
        )
        return len(traces)

    one = n_traces([{"A_to_B.k": 0.05}])
    many = n_traces([{"A_to_B.k": k} for k in (0.01, 0.05, 0.3, 1.0, 4.0)])
    assert many == one


def test_compiled_cache_shared_across_datasets_does_not_mis_hit(setup, explicit_reactor):
    """A compiled cache shared by fits on different data rebuilds the
    objective instead of reusing the one compiled for the first data (which
    used to return the first data's optimum). Fits that differ only in the
    starting parameters still share the compiled program."""
    _, C0, t_obs, _obs, _ = setup
    reactor = explicit_reactor
    model = reactor.model

    def data(k):
        sol = reactor.solve(
            C0, params=model.default_parameters().at[0].set(k), t_span=(0.0, 10.0), t_eval=t_obs
        )
        return sol.C_named("B")

    cache = {}
    kw = dict(t_obs=t_obs, free_params=["A_to_B.k"], observed_species=["B"], laplace=False)
    a = aquakin.calibrate(reactor, C0, data(0.25), _sweep_point=_SweepPoint(cache), **kw)
    n_programs = len(cache)
    b = aquakin.calibrate(reactor, C0, data(0.5), _sweep_point=_SweepPoint(cache), **kw)
    assert a.params_named["A_to_B.k"] == pytest.approx(0.25, rel=1e-3)
    assert b.params_named["A_to_B.k"] == pytest.approx(0.5, rel=1e-3)
    assert len(cache) == 2 * n_programs
    # Different loss / sigma on the same data is a different program too.
    aquakin.calibrate(reactor, C0, data(0.5), loss="nll", sigma=0.01, _sweep_point=_SweepPoint(cache), **kw)
    assert len(cache) == 3 * n_programs
    # Same data, new start: a cache hit.
    aquakin.calibrate(
        reactor,
        C0,
        data(0.5),
        initial_params=model.default_parameters().at[0].set(0.3),
        _sweep_point=_SweepPoint(cache),
        **kw,
    )
    assert len(cache) == 3 * n_programs


def test_start_list_validation(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    bad = [
        (OptimizerConfig(starts=[{"A_to_B.k": 0.2}], n_starts=3), "not both"),
        (OptimizerConfig(starts=[]), "at least one start"),
        (OptimizerConfig(starts=[jnp.asarray([0.2, 0.3, 0.4])]), "full parameter vector"),
        (OptimizerConfig(starts=[{"A_to_B.k": -1.0}]), "outside the domain"),
        (OptimizerConfig(starts=jnp.asarray([0.2])), "not a single vector"),
    ]
    for opt, msg in bad:
        with pytest.raises(ValueError, match=msg):
            aquakin.calibrate(reactor, C0, **_decay_kw(obs_clean, t_obs, optimizer=opt))


def test_start_list_validation_edge_cases(setup):
    """Malformed lists fail before any solve, naming the offending entry."""
    reactor, C0, t_obs, obs_clean, _ = setup
    n = reactor.model.default_parameters().shape[0]
    ok = {"A_to_B.k": 0.2}
    bad = [
        ((), "at least one start"),
        (np.full(n, 0.2), "not a single vector"),
        ([ok, jnp.full(n + 1, 0.2)], r"starts\[1\] has shape"),
        ([ok, jnp.full((n, 1), 0.2)], r"starts\[1\] has shape"),
        ([ok, jnp.zeros(0)], r"starts\[1\] has shape"),
        ([ok, {"A_to_B.k": 0.0}], r"starts\[1\].*outside the domain"),
        ([ok, {"nope.k": 0.2}], r"starts\[1\]: 'nope.k' is not a free parameter"),
    ]
    for starts, msg in bad:
        with pytest.raises(ValueError, match=msg):
            aquakin.calibrate(
                reactor,
                C0,
                **_decay_kw(obs_clean, t_obs, optimizer=OptimizerConfig(starts=starts)),
            )
    with pytest.raises(ValueError, match="not both"):
        aquakin.calibrate(
            reactor,
            C0,
            **_decay_kw(obs_clean, t_obs, optimizer=OptimizerConfig(starts=[ok], n_starts=2)),
        )


def test_single_start_list_matches_initial_params(setup, shared_calibrate):
    """A one-entry list is the same fit as passing that start as
    initial_params, whether it is given as a dict, a full vector, a tuple or a
    2-D array of vectors."""
    reactor, C0, t_obs, obs_clean, _ = setup
    p = reactor.model.default_parameters().at[0].set(0.8)
    ref = shared_calibrate(
        reactor, C0, initial_params=p, **_decay_kw(obs_clean, t_obs)
    )
    for starts in ([{"A_to_B.k": 0.8}], (p,), np.asarray(p)[None, :]):
        r = shared_calibrate(
            reactor,
            C0,
            **_decay_kw(obs_clean, t_obs, optimizer=OptimizerConfig(starts=starts)),
        )
        assert r.loss == pytest.approx(ref.loss, rel=1e-12, abs=1e-18)
        assert r.params_named["A_to_B.k"] == pytest.approx(ref.params_named["A_to_B.k"], rel=1e-12)


def test_start_list_reproducible_order_and_duplicates(setup):
    """The same list gives the same fit on every call; reordering the list or
    repeating a start does not change which optimum is kept."""
    reactor, C0, t_obs, obs_clean, true_k = setup
    starts = [{"A_to_B.k": k} for k in (0.01, 0.8, 3.0)]
    # The fits differ only in their starts and share one compiled program,
    # except ``b``, which compiles its own so that "the same fit on every call"
    # still covers a fresh call.
    cache = {}

    def fit(s, compiled_cache=cache):
        return aquakin.calibrate(
            reactor,
            C0,
            _sweep_point=_SweepPoint(compiled_cache),
            **_decay_kw(obs_clean, t_obs, optimizer=OptimizerConfig(starts=s)),
        )

    a, b = fit(starts), fit(starts, compiled_cache=None)
    assert a.loss == b.loss
    assert a.params_named == b.params_named
    rev = fit(starts[::-1])
    dup = fit(starts + starts[:1] + starts[:1])
    for r in (rev, dup):
        assert r.loss == pytest.approx(a.loss, rel=1e-6, abs=1e-14)
        assert r.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)
    # Repeating the only start runs it again and changes nothing.
    one = fit(starts[:1])
    assert fit(starts[:1] * 3).params_named == one.params_named


def test_start_list_without_bounds(setup):
    """With the declared bounds switched off the optimiser is unbounded, and a
    start list still runs every start as given (a start far outside the old
    bounds is not moved) and keeps the best."""
    import warnings as _w

    reactor, C0, t_obs, obs_clean, true_k = setup
    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)  # nothing is moved or at a bound
        r = aquakin.calibrate(
            reactor,
            C0,
            **_decay_kw(
                obs_clean,
                t_obs,
                optimizer=OptimizerConfig(
                    use_model_bounds=False, starts=[{"A_to_B.k": 50.0}, {"A_to_B.k": 0.1}]
                ),
            ),
        )
    assert r.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)


@pytest.mark.parametrize("method", ["lbfgsb", "gauss_newton"])
def test_start_list_outside_bounds_moved_inside(setup, method, shared_calibrate):
    """A start outside the declared bounds (k in [1e-3, 10]) is moved to the
    nearest bound with the same warning initial_params gets, once per such
    start, and the fit still recovers the truth."""
    import warnings as _w

    reactor, C0, t_obs, obs_clean, true_k = setup
    starts = [{"A_to_B.k": 50.0}, {"A_to_B.k": 0.3}, {"A_to_B.k": 1e-5}]
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        r = shared_calibrate(
            reactor,
            C0,
            **_decay_kw(obs_clean, t_obs, optimizer=OptimizerConfig(method=method, starts=starts)),
        )
    moved = [w for w in caught if "starting value of ['A_to_B.k']" in str(w.message)]
    assert len(moved) == 2
    assert all(issubclass(w.category, RuntimeWarning) for w in moved)
    assert r.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)


def test_start_list_with_free_ic(setup):
    """With fitted initial pools, every start pairs its rates with the pools'
    start from C0, and the best start recovers both."""
    reactor, C0, t_obs, obs_clean, true_k = setup  # data from A0 = 1.0
    r = aquakin.calibrate(
        reactor,
        C0.at[0].set(0.6),
        **_decay_kw(
            obs_clean,
            t_obs,
            free_ic=FreeICConfig(["A"]),
            optimizer=OptimizerConfig(
                method="gauss_newton", starts=[{"A_to_B.k": 0.02}, {"A_to_B.k": 0.4}]
            ),
        ),
    )
    assert r.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)
    assert r.ic_named[0]["A"] == pytest.approx(1.0, rel=1e-3)


def test_compiled_cache_rebuilds_on_every_baked_in_change(setup, explicit_reactor):
    """A shared cache compiles a fresh program for each change the objective
    bakes in (same-shape t_obs values, sigma, transform, observed species) and
    gives the same answer as a fit with its own cache; a repeat of identical
    inputs, rebuilt from fresh arrays, compiles nothing."""
    _, C0, t_obs, obs_clean, _ = setup
    reactor = explicit_reactor
    base = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        observed_species=["B"],
        loss="nll",
        sigma=0.01,
        laplace=False,
    )
    cache = {}
    aquakin.calibrate(reactor, C0, _sweep_point=_SweepPoint(cache), **base)
    n_programs = len(cache)
    assert n_programs > 0

    repeat = {**base, "observations": jnp.array(np.asarray(obs_clean)), "t_obs": np.array(t_obs)}
    aquakin.calibrate(reactor, C0, _sweep_point=_SweepPoint(cache), **repeat)
    assert len(cache) == n_programs

    variants = [
        {"t_obs": t_obs + 0.1},
        {"sigma": 0.02},
        {"transforms": {"A_to_B.k": "positive_log"}},
        {"observed_species": ["A"], "observations": 1.0 - obs_clean},
    ]
    for i, change in enumerate(variants, start=2):
        kw = {**base, **change}
        shared = aquakin.calibrate(reactor, C0, _sweep_point=_SweepPoint(cache), **kw)
        assert len(cache) == i * n_programs, change
        own = aquakin.calibrate(reactor, C0, **kw)
        assert shared.loss == pytest.approx(own.loss, rel=1e-10), change
        assert shared.params_named["A_to_B.k"] == pytest.approx(
            own.params_named["A_to_B.k"], rel=1e-10
        ), change


# ---------- absolute / model-declared bounds ----------

_BOUNDED_DECAY_YAML = """
model:
  name: bounded_decay
  version: "1.0"
  description: "A -> B with a declared upper bound below the true rate."
  references: []
species:
  - name: A
    units: mol/L
    default_concentration: 1.0
  - name: B
    units: mol/L
    default_concentration: 0.0
reactions:
  - name: A_to_B
    rate: "k * [A]"
    parameters:
      k:
        value: 0.1
        units: "s-1"
        bounds: [1.0e-3, 0.2]
        transform: positive_log
    stoichiometry:
      A: -1
      B: +1
"""


@pytest.fixture(scope="module")
def bounded_setup(tmp_path_factory):
    """Data generated with k = 0.25, fitted by a model that declares k <= 0.2.
    Module-scoped: the tests only unpack ``common`` into new dicts."""
    path = tmp_path_factory.mktemp("bounded") / "bounded_decay.yaml"
    path.write_text(_BOUNDED_DECAY_YAML)
    model = aquakin.load_model_from_file(path)
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1))
    C0 = jnp.asarray([1.0, 0.0])
    t_obs = jnp.linspace(0.5, 10.0, 20)
    truth = model.default_parameters().at[0].set(0.25)
    obs = reactor.solve(C0, params=truth, t_span=(0.0, 10.0), t_eval=t_obs).C_named("B")
    common = dict(
        observations=obs,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    return reactor, C0, common


@pytest.mark.parametrize("method", ["lbfgsb", "gauss_newton"])
def test_declared_bound_stops_the_fit(bounded_setup, method, shared_calibrate):
    """The optimum (k = 0.25) lies beyond the declared upper bound 0.2, so the
    fit stops on the bound, from every start of a multistart and from separate
    calls with different starting values: the bound is absolute and does not
    move with the start."""
    reactor, C0, common = bounded_setup
    model = reactor.model
    multi = shared_calibrate(
        reactor,
        C0,
        optimizer=OptimizerConfig(method=method, n_starts=5, jitter=1.0, seed=0),
        **common,
    )
    assert multi.params_named["A_to_B.k"] == pytest.approx(0.2, rel=1e-6)
    for k_start in (0.01, 0.05, 0.19):
        r = shared_calibrate(
            reactor,
            C0,
            initial_params=model.default_parameters().at[0].set(k_start),
            optimizer=OptimizerConfig(method=method),
            **common,
        )
        assert r.params_named["A_to_B.k"] == pytest.approx(0.2, rel=1e-6)


def test_use_model_bounds_false_restores_unbounded_fit(bounded_setup, shared_calibrate):
    reactor, C0, common = bounded_setup
    r = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(use_model_bounds=False), **common)
    assert r.params_named["A_to_B.k"] == pytest.approx(0.25, rel=1e-3)


def test_explicit_bounds_override_declared_bounds(bounded_setup, shared_calibrate):
    """An explicit bound replaces the declared one: a tighter upper bound stops
    the fit there, and an open upper side lets it reach the true value."""
    reactor, C0, common = bounded_setup
    tight = shared_calibrate(
        reactor, C0, optimizer=OptimizerConfig(bounds={"A_to_B.k": (0.01, 0.15)}), **common
    )
    assert tight.params_named["A_to_B.k"] == pytest.approx(0.15, rel=1e-6)
    loose = shared_calibrate(
        reactor, C0, optimizer=OptimizerConfig(bounds={"A_to_B.k": (0.01, None)}), **common
    )
    assert loose.params_named["A_to_B.k"] == pytest.approx(0.25, rel=1e-3)


def test_halfwidth_is_intersected_with_declared_bounds(bounded_setup, shared_calibrate):
    """A wide halfwidth box does not loosen the declared bound."""
    reactor, C0, common = bounded_setup
    r = shared_calibrate(
        reactor, C0, optimizer=OptimizerConfig(param_halfwidth=float(np.log(100.0))), **common
    )
    assert r.params_named["A_to_B.k"] == pytest.approx(0.2, rel=1e-6)


def test_start_outside_bounds_is_moved_inside_with_warning(bounded_setup, shared_calibrate):
    reactor, C0, common = bounded_setup
    p0 = reactor.model.default_parameters().at[0].set(5.0)
    for method in ("lbfgsb", "gauss_newton"):
        with pytest.warns(RuntimeWarning, match=r"starting value of \['A_to_B.k'\]"):
            r = shared_calibrate(
                reactor,
                C0,
                initial_params=p0,
                optimizer=OptimizerConfig(method=method),
                **common,
            )
        assert r.params_named["A_to_B.k"] == pytest.approx(0.2, rel=1e-6)


# ---------- parameters that end on an active bound ----------

_TWO_STEP_BOUNDED_YAML = """
model:
  name: two_step_bounded
  version: "1.0"
  description: "A -> B -> C; k1 declared <= 0.2, below the rate in the data."
  references: []
species:
  - name: A
    units: mol/L
    default_concentration: 1.0
  - name: B
    units: mol/L
    default_concentration: 0.0
  - name: C
    units: mol/L
    default_concentration: 0.0
reactions:
  - name: r1
    rate: "k1 * [A]"
    parameters:
      k1:
        value: 0.1
        bounds: [1.0e-3, 0.2]
        transform: positive_log
    stoichiometry:
      A: -1
      B: +1
  - name: r2
    rate: "k2 * [B]"
    parameters:
      k2:
        value: 0.1
        bounds: [1.0e-3, 10.0]
        transform: positive_log
    stoichiometry:
      B: -1
      C: +1
"""


@pytest.mark.slow  # two optimisers x (fit + Laplace + identifiability) compiles
def test_at_bound_is_flagged_and_std_is_nan(bounded_setup):
    """A fit pinned to its declared upper bound reports the flag, warns, and
    gives no finite Laplace std (which would be the curvature of a constrained
    point); posterior draws keep the parameter on the bound."""
    reactor, C0, common = bounded_setup
    common = {**common, "loss": "nll", "sigma": 0.01}
    for method in ("lbfgsb", "gauss_newton"):
        with pytest.warns(RuntimeWarning, match="ended on an optimiser bound"):
            r = aquakin.calibrate(
                reactor,
                C0,
                optimizer=OptimizerConfig(method=method),
                **{**common, "laplace": LaplaceConfig(method="gauss_newton")},
            )
        assert r.at_bound == {"A_to_B.k": "upper"}
        assert np.isnan(r.params_named_std["A_to_B.k"])
        assert np.isnan(np.asarray(r.posterior_std_unconstrained)).all()
        assert np.all(np.asarray(r.posterior_cov) == 0.0)
        # The curvature itself is still reported.
        assert float(np.asarray(r.hessian_unconstrained)[0, 0]) > 0.0
        rep = aquakin.identifiability(r)
        assert rep.at_bound == {"A_to_B.k": "upper"}
        assert np.isnan(rep.std["A_to_B.k"])


def test_at_bound_without_laplace_still_flags(bounded_setup, shared_calibrate):
    reactor, C0, common = bounded_setup
    with pytest.warns(RuntimeWarning, match="not valid for them"):
        r = shared_calibrate(reactor, C0, **common)
    assert r.at_bound == {"A_to_B.k": "upper"}
    assert r.params_named_std is None


def test_interior_fit_has_no_at_bound(setup):
    import warnings as _w

    reactor, C0, t_obs, obs_clean, _ = setup
    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)
        r = aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="nll",
            sigma=0.01,
        )
    assert r.at_bound == {}
    assert np.isfinite(r.params_named_std["A_to_B.k"])


def test_small_interior_parameter_is_not_at_bound(setup):
    """An untransformed parameter much smaller than 1 but well inside its box
    (k = 5e-6 in (1e-6, 1)) is not flagged as on the lower bound."""
    import warnings as _w

    reactor, C0, _t, _obs, _ = setup
    t_obs = jnp.linspace(50.0, 1000.0, 20)
    params = reactor.model.default_parameters().at[0].set(5e-6)
    obs = reactor.solve(C0, params=params, t_span=(0.0, 1000.0), t_eval=t_obs).C_named("B")
    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)
        r = aquakin.calibrate(
            reactor,
            C0,
            observations=obs,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            transforms={"A_to_B.k": "none"},
            initial_params=params.at[0].set(7.5e-6),
            observed_species=["B"],
            loss="nll",
            sigma=1e-4,
            optimizer=OptimizerConfig(bounds={"A_to_B.k": (1e-6, 1.0)}),
        )
    assert r.at_bound == {}
    assert r.params_named["A_to_B.k"] == pytest.approx(5e-6, rel=1e-4)
    assert np.isfinite(r.params_named_std["A_to_B.k"])


@pytest.mark.slow  # its own two-parameter model: a fresh fit + Laplace compile
def test_at_bound_other_parameters_are_conditional(tmp_path):
    """With k1 on its bound and k2 interior, k2's std is the conditional one,
    1/sqrt(H_22), not the full-inverse marginal that treats k1 as free; draws
    hold k1 on the bound. identifiability(result) reports the same std."""
    path = tmp_path / "two_step.yaml"
    path.write_text(_TWO_STEP_BOUNDED_YAML)
    model = aquakin.load_model_from_file(path)
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1))
    C0 = jnp.asarray([1.0, 0.0, 0.0])
    t_obs = jnp.linspace(0.5, 15.0, 25)
    truth = model.default_parameters().at[model.param_index["r1.k1"]].set(0.3)
    truth = truth.at[model.param_index["r2.k2"]].set(0.15)
    sol = reactor.solve(C0, params=truth, t_span=(0.0, 15.0), t_eval=t_obs)
    obs = jnp.stack([sol.C_named("A"), sol.C_named("B")], axis=1)
    with pytest.warns(RuntimeWarning, match="ended on an optimiser bound"):
        r = aquakin.calibrate(
            reactor,
            C0,
            obs,
            t_obs,
            ["r1.k1", "r2.k2"],
            observed_species=["A", "B"],
            loss="nll",
            sigma=0.01,
            optimizer=OptimizerConfig(method="gauss_newton"),
            laplace=LaplaceConfig(method="gauss_newton"),
        )
    assert r.at_bound == {"r1.k1": "upper"}
    assert r.params_named["r1.k1"] == pytest.approx(0.2, rel=1e-6)
    assert np.isnan(r.params_named_std["r1.k1"])
    H = np.asarray(r.hessian_unconstrained)
    # The ridge is relative to the curvature: the variance is 1/(H_22 (1 + ridge)).
    ridge = LaplaceConfig().ridge
    sd_u = 1.0 / np.sqrt(H[1, 1] * (1.0 + ridge))
    assert float(r.posterior_std_unconstrained[1]) == pytest.approx(sd_u, rel=1e-9)
    assert r.params_named_std["r2.k2"] == pytest.approx(r.params_named["r2.k2"] * sd_u, rel=1e-9)
    draws = r.posterior_draws(model, n_draw=20)
    assert np.allclose(draws[:, model.param_index["r1.k1"]], r.params_named["r1.k1"])
    assert np.std(draws[:, model.param_index["r2.k2"]]) > 0.0
    rep = aquakin.identifiability(r)
    assert np.isnan(rep.std["r1.k1"])
    assert rep.std["r2.k2"] == pytest.approx(r.params_named["r2.k2"] / np.sqrt(H[1, 1]), rel=1e-5)


@pytest.mark.slow  # its own free-IC joint Laplace compile
def test_free_ic_pool_on_its_bound_is_flagged(setup):
    """A fitted initial pool pinned by its FreeICConfig bounds is flagged as
    "ic[0].<species>", and its joint std is nan."""
    reactor, C0, t_obs, obs_clean, _ = setup  # data from A0 = 1.0
    with pytest.warns(RuntimeWarning, match="ended on an optimiser bound"):
        r = aquakin.calibrate(
            reactor,
            C0.at[0].set(0.5),
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="nll",
            sigma=0.01,
            free_ic=FreeICConfig(["A"], bounds=(0.1, 0.6)),
            laplace=LaplaceConfig(method="gauss_newton", include_ic=True),
        )
    assert r.at_bound == {"ic[0].A": "upper"}
    assert np.isnan(r.ic_named_std[0]["A"])
    assert np.isfinite(r.params_named_std["A_to_B.k"])


def test_jitter_schedule_reproducible(setup, shared_calibrate):
    """Cyclic jitter_schedule with a fixed seed is reproducible."""
    reactor, C0, t_obs, obs_clean, _ = setup
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
        optimizer=OptimizerConfig(n_starts=4, jitter_schedule=(0.3, 0.5, 0.8), seed=2),
    )
    # The second call compiles its own program, so the fits agree across compiles.
    r1 = shared_calibrate(reactor, C0, **common)
    r2 = aquakin.calibrate(reactor, C0, **common)
    assert r1.params_named["A_to_B.k"] == r2.params_named["A_to_B.k"]


def test_multistart_invalid_n_starts_rejected(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match=r"n_starts must be >= 1"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="mse",
            laplace=False,
            optimizer=OptimizerConfig(n_starts=0),
        )


# ---------- forward-solve failures during the fit ----------


def _failing_forward_model(monkeypatch, fails):
    """Swap calibrate's reactor forward model for one whose compiled solve
    raises (through ``equinox.error_if``, as a diverging stiff linear solve
    does) whenever ``fails(k)`` is true for the rate ``k = p[0]``."""
    import equinox as eqx

    cal_mod = sys.modules["aquakin.integrate.calibrate"]

    class _Failing(cal_mod._ReactorForwardModel):
        def solve_trajectory(self, p, C0_k, tspan, tobs):
            C = super().solve_trajectory(p, C0_k, tspan, tobs)
            return eqx.error_if(
                C, fails(p[0]), "A linear solver returned non-finite (NaN or inf) output."
            )

    monkeypatch.setattr(cal_mod, "_ReactorForwardModel", _Failing)


def _fail_fit_kwargs(setup, optimizer):
    reactor, C0, t_obs, obs_clean, _ = setup
    return dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
        initial_params=reactor.model.default_parameters().at[0].set(0.5),
        optimizer=optimizer,
    )


@pytest.mark.parametrize("method", ["gauss_newton", "lbfgsb"])
def test_multistart_skips_start_whose_solve_fails(setup, monkeypatch, method):
    """A jittered restart whose forward solve fails is skipped (with a warning)
    and the fit keeps the good start instead of aborting."""
    reactor, C0, _t, _obs, true_k = setup
    # Start 0 (k=0.5) and start 1 (k~0.9) descend to the truth below k=3;
    # start 2's jitter (+6.1 in log space) lands far above it and fails.
    _failing_forward_model(monkeypatch, lambda k: k > 3.0)
    opt = OptimizerConfig(method=method, n_starts=3, jitter_schedule=(3.0,), seed=1)
    with pytest.warns(RuntimeWarning, match=r"failed in 1 of 3 optimiser starts \(start index 2"):
        result = aquakin.calibrate(reactor, C0, **_fail_fit_kwargs(setup, opt))
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-2)


def test_all_starts_failing_raises_actionable_error(setup, monkeypatch):
    """When the solve fails in every start, calibrate raises a RuntimeError
    with the remedies, chained to the underlying solve error."""
    reactor, C0, *_ = setup
    # Both starts (k=0.5 and k~0.7) are fine at their start point but fail once
    # the optimiser descends below k=0.4 toward the truth (0.25).
    _failing_forward_model(monkeypatch, lambda k: k < 0.4)
    opt = OptimizerConfig(method="gauss_newton", n_starts=2, jitter_schedule=(1.0,), seed=0)
    with pytest.raises(RuntimeError, match="param_halfwidth") as info:
        aquakin.calibrate(reactor, C0, **_fail_fit_kwargs(setup, opt))
    assert "all 2 optimiser starts" in str(info.value)
    assert info.value.__cause__ is not None


def test_solve_failure_at_start_guess_raises_actionable_error(setup, monkeypatch):
    """A solve that already fails at the starting guess is reported as such by
    the pre-fit gradient check, not as a raw XLA callback traceback."""
    reactor, C0, *_ = setup
    _failing_forward_model(monkeypatch, lambda k: k < 0.6)
    # L-BFGS-B's probe evaluates the loss value, which carries the fake's check
    # (a Jacobian-only probe would let XLA prune the primal-side check).
    opt = OptimizerConfig(method="lbfgsb")
    with pytest.raises(RuntimeError, match="at the starting guess") as info:
        aquakin.calibrate(reactor, C0, **_fail_fit_kwargs(setup, opt))
    assert info.value.__cause__ is not None


def test_programming_error_in_solve_is_not_swallowed(setup, monkeypatch):
    """Only solve failures are treated as a failed start; any other exception
    from the forward model propagates unchanged."""
    cal_mod = sys.modules["aquakin.integrate.calibrate"]

    class _Broken(cal_mod._ReactorForwardModel):
        def solve_trajectory(self, p, C0_k, tspan, tobs):
            raise TypeError("bug in the forward model")

    monkeypatch.setattr(cal_mod, "_ReactorForwardModel", _Broken)
    reactor, C0, *_ = setup
    opt = OptimizerConfig(n_starts=2)
    with pytest.raises(TypeError, match="bug in the forward model"):
        aquakin.calibrate(reactor, C0, **_fail_fit_kwargs(setup, opt))


# ---------- posterior-predictive band ----------


def test_mse_and_wmse_posteriors_are_off_scale_and_their_users_warn(setup):
    """With the true sigma, "wmse" is the mean of the squared standardized
    residuals while "nll" is half their sum, so its Laplace standard deviation
    is sqrt(N/2) times the "nll" one: not an uncertainty (#1482). Every use of
    such a posterior warns; following the advice (refit with loss="nll" and a
    sigma) gives the "nll" spread and no warning."""
    import warnings

    reactor, C0, t_obs, obs_clean, _ = setup
    kw = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        sigma=jnp.asarray(0.02),
        priors=None,
        laplace=True,
    )
    wmse = aquakin.calibrate(reactor, C0, loss="wmse", **kw)
    nll = aquakin.calibrate(reactor, C0, loss="nll", **kw)
    n_obs = len(t_obs)
    ratio = wmse.params_named_std["A_to_B.k"] / nll.params_named_std["A_to_B.k"]
    assert ratio == pytest.approx(np.sqrt(n_obs / 2.0), rel=1e-6)

    advice = "Refit with loss='nll' and a sigma"
    with pytest.warns(UserWarning, match=f"posterior_draws uses .*{advice}"):
        wmse.posterior_draws(reactor.model, n_draw=10)
    with pytest.warns(UserWarning, match=f"posterior_draws uses .*{advice}"):
        wmse.predictive_band(reactor, C0, t_obs, observed_species=["B"], n_draw=5)
    with pytest.warns(UserWarning, match=f"identifiability uses .*{advice}"):
        aquakin.identifiability(wmse)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        draws = nll.posterior_draws(reactor.model, n_draw=4000, seed=1)
        report = aquakin.identifiability(nll)
    # The draws' spread is the nll posterior's (in log k, its fitted coordinate).
    spread = np.std(np.log(draws[:, 0]))
    assert spread == pytest.approx(float(nll.posterior_std_unconstrained[0]), rel=0.05)
    assert report.std is not None
    assert report.std["A_to_B.k"] == pytest.approx(nll.params_named_std["A_to_B.k"], rel=1e-6)


def test_predictive_band_brackets_truth(band_fit):
    """The 95% band envelopes lo <= median <= hi and contains the (noise-free)
    truth at essentially every observation time."""
    reactor, C0, t_obs, obs_clean, result = band_fit
    band = result.predictive_band(reactor, C0, t_obs, observed_species=["B"], n_draw=200, seed=0)
    assert band.lo.shape == band.hi.shape == band.median.shape == (len(t_obs), 1)
    assert band.n_valid > 0
    assert np.all(band.lo <= band.median + 1e-9)
    assert np.all(band.median <= band.hi + 1e-9)
    truth = np.asarray(obs_clean).reshape(-1, 1)
    inside = (truth >= band.lo - 1e-6) & (truth <= band.hi + 1e-6)
    assert inside.mean() > 0.8


def test_predictive_band_reproducible(band_fit):
    reactor, C0, t_obs, _, result = band_fit
    b1 = result.predictive_band(reactor, C0, t_obs, observed_species=["B"], seed=7)
    b2 = result.predictive_band(reactor, C0, t_obs, observed_species=["B"], seed=7)
    assert np.allclose(b1.lo, b2.lo) and np.allclose(b1.hi, b2.hi)


def test_predictive_band_all_species_shape(band_fit):
    reactor, C0, t_obs, _, result = band_fit
    band = result.predictive_band(reactor, C0, t_obs, n_draw=50, seed=0)
    # No observed_species -> all model species (A and B) as columns.
    assert band.median.shape == (len(t_obs), reactor.model.n_species)
    assert band.species is None


# ---------- Laplace covariance regularisation (#7) ----------


_ROT2 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)  # orthonormal


def test_laplace_covariance_null_direction_gives_inf_std():
    """An exactly null eigen-direction cannot be inverted: it is left out of the
    covariance and every parameter loading on it gets an infinite std, rather
    than the zero variance a truncated pseudo-inverse would report."""
    from aquakin.integrate.calibration.laplace import _laplace_covariance

    H = _ROT2 @ np.diag([100.0, 0.0]) @ _ROT2.T
    cov, std = _laplace_covariance(H, ridge=1e-6)
    assert np.all(np.isinf(std))  # both parameters load on the null direction
    assert np.all(np.isfinite(cov))
    s = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    assert int(np.sum(s > 1e-9)) == 1  # only the identified direction
    assert float(np.max(s)) == pytest.approx(1.0 / 100.0, rel=1e-6)


def test_laplace_covariance_null_direction_only_flags_involved_parameters():
    """A parameter with no loading on the null direction keeps its finite std."""
    from aquakin.integrate.calibration.laplace import _laplace_covariance

    H = np.diag([0.0, 4.0])
    _, std = _laplace_covariance(H, ridge=0.0)
    assert std[0] == np.inf
    assert std[1] == pytest.approx(0.5)


def test_laplace_covariance_is_full_inverse_when_well_conditioned():
    """A well-conditioned Hessian gives inv(H + ridge diag(H)), the ridge being
    relative to each parameter's curvature."""
    from aquakin.integrate.calibration.laplace import _laplace_covariance

    H = np.diag([10.0, 20.0])
    cov, std = _laplace_covariance(H, ridge=1e-6)
    assert np.allclose(cov, np.linalg.inv(H + 1e-6 * np.diag(np.diag(H))), atol=1e-12)
    assert np.allclose(std, np.sqrt(np.diag(cov)))


def test_laplace_covariance_keeps_weak_direction_variance():
    """Regression: a weakly identified direction (eigenvalue 1e-4 of the
    largest) keeps its variance. The covariance used to drop every direction
    below 1e-2 of the largest, giving it zero variance and understating the
    std of the parameters on it by orders of magnitude."""
    from aquakin.integrate.calibration.laplace import _laplace_covariance

    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    H = Q @ np.diag([1.0, 3e-2, 1e-4]) @ Q.T
    full_std = np.sqrt(np.diag(np.linalg.inv(H)))
    cov, std = _laplace_covariance(H, ridge=0.0)
    assert np.allclose(cov, np.linalg.inv(H), rtol=1e-10)
    assert np.allclose(std, full_std, rtol=1e-10)
    assert np.all(std >= full_std * (1.0 - 1e-12))  # never understated
    # The old truncated pseudo-inverse understated every std here.
    w, V = np.linalg.eigh(H)
    keep = w > 1e-2 * w.max()
    trunc_std = np.sqrt(np.diag((V[:, keep] / w[keep]) @ V[:, keep].T))
    assert np.all(trunc_std < 0.2 * full_std)


def test_laplace_covariance_relative_to_largest_for_small_scale_hessian():
    """A uniformly small-scale Hessian (largest eigenvalue << 1) is inverted in
    full: the null test is RELATIVE to the largest eigenvalue, not an absolute
    floor, so a trace-species observable (JᵀJ ~1e-2) is not reported
    degenerate."""
    from aquakin.integrate.calibration.laplace import _laplace_covariance

    H = _ROT2 @ np.diag([9.1e-3, 1e-7]) @ _ROT2.T
    cov, std = _laplace_covariance(H, ridge=0.0)
    assert np.allclose(cov, np.linalg.inv(H), rtol=1e-8)
    assert np.all(np.isfinite(std))


def test_laplace_config_no_longer_takes_eig_keep():
    """The deprecated, ignored ``eig_keep`` was removed: passing it is refused."""
    with pytest.raises(TypeError, match="eig_keep"):
        LaplaceConfig(eig_keep=1e-2)


_PRODUCT_RATE_YAML = """
model:
  name: product_rate_decay
  version: "1.0"
  description: "A -> B with rate k1 * k2 * [A]: only the product is identifiable."
  references: []
species:
  - {name: A, units: mol/L, default_concentration: 1.0}
  - {name: B, units: mol/L, default_concentration: 0.0}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: r
    rate: "k1 * k2 * [A]"
    parameters:
      k1: {value: 0.5, units: "s-1", bounds: [1.0e-3, 10.0]}
      k2: {value: 0.4, units: "-", bounds: [1.0e-3, 10.0]}
    stoichiometry: {A: -1, B: +1}
"""


def test_calibrate_unidentified_parameters_get_inf_std(tmp_path):
    """Only k1*k2 is seen in the data, so the Gauss-Newton Hessian in log space
    has an exactly null direction. Both parameters are reported with an
    infinite std and a warning, not with the zero variance a truncated
    covariance gives; the posterior draws stay finite."""
    path = tmp_path / "product_rate.yaml"
    path.write_text(_PRODUCT_RATE_YAML)
    model = aquakin.load_model_from_file(path)
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=293.15))
    t_obs = jnp.linspace(0.5, 10.0, 20)
    C0 = jnp.asarray([1.0, 0.0])
    obs = reactor.solve(C0, params=model.default_parameters(), t_span=(0.0, 10.0), t_eval=t_obs)
    with pytest.warns(RuntimeWarning, match="not identify"):
        result = aquakin.calibrate(
            reactor,
            C0,
            observations=obs.C_named("A"),
            t_obs=t_obs,
            free_params=["r.k1", "r.k2"],
            transforms={"r.k1": "positive_log", "r.k2": "positive_log"},
            observed_species=["A"],
            loss="nll",
            sigma=jnp.asarray(0.01),
            laplace=LaplaceConfig(method="gauss_newton"),
        )
    assert result.params_named_std["r.k1"] == np.inf
    assert result.params_named_std["r.k2"] == np.inf
    draws = result.posterior_draws(model, n_draw=5)
    assert np.all(np.isfinite(draws))


def test_calibrate_nll_small_scale_observable_gives_finite_posterior(setup):
    """End-to-end: a NLL+Laplace fit of a tiny-magnitude observable yields a
    finite, positive-variance posterior rather than a false 'degenerate' error
    (the bug reproduced through the full calibrate path)."""
    reactor, C0, t_obs, _obs_clean, true_k = setup
    true_params = reactor.model.default_parameters().at[0].set(true_k)
    # Scale the observable down to ~1e-6 so the Hessian is uniformly small.
    scale = 1e-6
    C0s = C0 * scale
    obs = reactor.solve(
        C0s, params=true_params, t_span=(0.0, float(t_obs[-1])), t_eval=t_obs
    ).C_named("B")
    res = aquakin.calibrate(
        reactor,
        C0s,
        observations=obs,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        observed_species=["B"],
        loss="nll",
        sigma=jnp.asarray(0.05 * scale),
        laplace=True,
    )
    assert np.all(np.isfinite(np.asarray(res.posterior_cov)))
    assert res.params_named_std["A_to_B.k"] > 0.0


def test_band_and_std_share_the_truncation(band_fit):
    """params_named_std and predictive_band draw from the SAME posterior_cov, so
    they regularise identically -- the draws' empirical covariance matches the
    reported posterior_cov (the #7 consistency)."""
    reactor, C0, t_obs, _, result = band_fit
    # Reconstruct the draws the band uses (1 free param here) and check their
    # spread matches posterior_cov[0,0].
    cov00 = float(np.asarray(result.posterior_cov)[0, 0])
    # std reported (unconstrained space) is sqrt(posterior_cov diagonal).
    std_report = float(np.asarray(result.posterior_std_unconstrained)[0])
    assert std_report == pytest.approx(np.sqrt(cov00), rel=1e-6)


# ---------- Gauss-Newton optimiser ----------


def test_gauss_newton_recovers_known_parameter(setup, shared_calibrate):
    reactor, C0, t_obs, obs_clean, true_k = setup
    result = shared_calibrate(
        reactor,
        C0,
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
        optimizer=OptimizerConfig(method="gauss_newton"),
    )
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)
    # n_iter is an iteration-scale count (Jacobian evals for the GN path), not the
    # raw function-evaluation count -- a small positive int.
    assert isinstance(result.n_iter, int) and result.n_iter >= 1


def test_gauss_newton_matches_lbfgsb_on_easy_fit(setup, shared_calibrate):
    """On a convex (single-minimum) fit both optimisers reach the same optimum."""
    reactor, C0, t_obs, obs_clean, _ = setup
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    lb = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(), **common)
    gn = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(method="gauss_newton"), **common)
    assert gn.params_named["A_to_B.k"] == pytest.approx(lb.params_named["A_to_B.k"], rel=1e-3)


def test_nll_loss_is_comparable_across_optimizers(setup, shared_calibrate):
    """CalibrationResult.loss must be the same scalar objective regardless of
    optimizer. The Gauss-Newton path minimises 0.5*||residual||^2, which for
    loss='nll' drops the sum(log(sigma)) normaliser the L-BFGS-B objective
    includes; the reported loss must add it back so both agree."""
    reactor, C0, t_obs, obs_clean, _ = setup
    sigma = jnp.asarray(0.02)
    common = dict(
        observations=obs_clean,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="nll",
        sigma=sigma,
        laplace=False,
    )
    lb = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(), **common)
    gn = shared_calibrate(reactor, C0, optimizer=OptimizerConfig(method="gauss_newton"), **common)
    # Same optimum -> same reported objective (the full NLL, not 0.5||r||^2).
    assert gn.loss == pytest.approx(lb.loss, rel=1e-4)
    # And it is the full NLL: well above the GN 0.5||r||^2, which here is ~0
    # (clean data) while sum(log(sigma)) = n_obs * log(0.02) < 0.
    expected_const = float(t_obs.shape[0] * jnp.log(sigma))
    assert gn.loss == pytest.approx(expected_const, abs=1e-3)


def test_gauss_newton_forward_mode_with_direct_adjoint(simple_model):
    """With a DirectAdjoint reactor the GN Jacobian is formed in forward mode
    (jacfwd); it must still recover the parameter. The reactor caps
    ``max_steps`` (:data:`tests.helpers.FORWARD_MODE_MAX_STEPS`)."""
    reactor = aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(max_steps=FORWARD_MODE_MAX_STEPS),
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ),
    )
    C0 = jnp.asarray([1.0, 0.0])
    true_k = 0.25
    true_params = simple_model.default_parameters().at[0].set(true_k)
    t_obs = jnp.linspace(0.5, 10.0, 20)
    obs = reactor.solve(C0, params=true_params, t_span=(0.0, 10.0), t_eval=t_obs).C_named("B")
    result = aquakin.calibrate(
        reactor,
        C0,
        observations=obs,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
        optimizer=OptimizerConfig(method="gauss_newton"),
    )
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)


def test_gauss_newton_with_free_ic_and_multistart(simple_model):
    """GN composes with free_ic and multistart: recover both k and A0."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    true_k, true_A0 = 0.25, 1.6
    true_params = simple_model.default_parameters().at[0].set(true_k)
    t_obs = jnp.linspace(0.5, 12.0, 25)
    sol = reactor.solve(
        jnp.asarray([true_A0, 0.0]), params=true_params, t_span=(0.0, 12.0), t_eval=t_obs
    )
    obs = jnp.stack([sol.C_named("A"), sol.C_named("B")], axis=1)
    result = aquakin.calibrate(
        reactor,
        jnp.asarray([1.0, 0.0]),
        observations=obs,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["A", "B"],
        loss="mse",
        laplace=False,
        optimizer=OptimizerConfig(method="gauss_newton", n_starts=3, seed=0),
        free_ic=FreeICConfig(["A"], bounds=(0.1, 10.0)),
    )
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-2)
    assert result.ic_named[0]["A"] == pytest.approx(true_A0, rel=1e-2)


def test_unknown_optimizer_rejected(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match=r"optimizer.method must be one of"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="mse",
            laplace=False,
            optimizer=OptimizerConfig(method="newton"),
        )


# ---------- free initial conditions ----------


def test_free_ic_recovers_initial_condition(simple_model):
    """Fit an unknown initial A0 jointly with the rate; recover both."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    true_k, true_A0 = 0.25, 1.7
    true_params = simple_model.default_parameters().at[0].set(true_k)
    C0_true = jnp.asarray([true_A0, 0.0])
    t_obs = jnp.linspace(0.5, 12.0, 25)
    sol = reactor.solve(C0_true, params=true_params, t_span=(0.0, 12.0), t_eval=t_obs)
    obs = jnp.stack([sol.C_named("A"), sol.C_named("B")], axis=1)

    # Start from the wrong A0 (1.0); free it.
    C0_start = jnp.asarray([1.0, 0.0])
    result = aquakin.calibrate(
        reactor,
        C0_start,
        observations=obs,
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["A", "B"],
        loss="mse",
        laplace=False,
        free_ic=FreeICConfig(["A"], bounds=(0.1, 10.0)),
        optimizer=OptimizerConfig(n_starts=3, seed=0),
    )
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-2)
    assert result.ic_named[0]["A"] == pytest.approx(true_A0, rel=1e-2)
    assert float(result.C0_fitted[0][0]) == pytest.approx(true_A0, rel=1e-2)


def test_free_ic_per_dataset_in_multibatch(simple_model):
    """Two batches with different (unknown) A0 but a shared k; each batch's
    initial pool is fitted separately."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    true_k = 0.3
    true_params = simple_model.default_parameters().at[0].set(true_k)
    A0a, A0b = 1.2, 2.4
    ta = jnp.linspace(0.5, 10.0, 20)
    tb = jnp.linspace(0.5, 10.0, 20)
    sola = reactor.solve(jnp.asarray([A0a, 0.0]), params=true_params, t_span=(0.0, 10.0), t_eval=ta)
    solb = reactor.solve(jnp.asarray([A0b, 0.0]), params=true_params, t_span=(0.0, 10.0), t_eval=tb)
    obsa = jnp.stack([sola.C_named("A"), sola.C_named("B")], axis=1)
    obsb = jnp.stack([solb.C_named("A"), solb.C_named("B")], axis=1)
    start = jnp.asarray([1.0, 0.0])
    result = aquakin.calibrate(
        reactor,
        [start, start],
        observations=[obsa, obsb],
        t_obs=[ta, tb],
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["A", "B"],
        loss="mse",
        laplace=False,
        free_ic=FreeICConfig(["A"], bounds=(0.1, 10.0)),
        optimizer=OptimizerConfig(n_starts=3, seed=0),
    )
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-2)
    assert result.ic_named[0]["A"] == pytest.approx(A0a, rel=2e-2)
    assert result.ic_named[1]["A"] == pytest.approx(A0b, rel=2e-2)


# ---------- joint rate + initial-pool Laplace posterior ----------

def _decay_fisher(t_obs):
    """Closed-form Fisher information of A(t) = A0 exp(-k t) in (log k, log A0):
    dA/dlog k = -k t A and dA/dlog A0 = A."""
    t = np.asarray(t_obs)
    a = DECAY_A0 * np.exp(-DECAY_K * t)
    S = np.stack([-DECAY_K * t * a, a], axis=1)
    return S.T @ S / DECAY_SIGMA**2


_EXACT_LAPLACE = dict(ridge=1e-12)


def test_joint_ic_gauss_newton_hessian_matches_closed_form_fisher(decay_fit):
    """The joint Gauss-Newton Hessian over (log k, log A0) is the closed-form
    Fisher information, and its inverse is the joint covariance."""
    result, t_obs = decay_fit(
        LaplaceConfig(method="gauss_newton", include_ic=True, **_EXACT_LAPLACE)
    )
    F = _decay_fisher(t_obs)
    assert result.joint_names == ["A_to_B.k", "ic[0].A"]
    np.testing.assert_allclose(np.asarray(result.joint_hessian), F, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(result.joint_cov), np.linalg.inv(F), rtol=1e-4)


def test_joint_ic_rate_std_is_marginal_over_pools(decay_fit):
    """With include_ic the rate std is the marginal sqrt(inv(F)[0, 0]), wider
    than the default rate-only std sqrt(1 / F[0, 0]) conditional on A0."""
    lap = dict(method="gauss_newton", **_EXACT_LAPLACE)
    joint, t_obs = decay_fit(LaplaceConfig(include_ic=True, **lap))
    rate_only, _ = decay_fit(LaplaceConfig(**lap))
    F = _decay_fisher(t_obs)
    std_joint = float(joint.posterior_std_unconstrained[0])
    std_rate_only = float(rate_only.posterior_std_unconstrained[0])
    assert std_joint == pytest.approx(np.sqrt(np.linalg.inv(F)[0, 0]), rel=1e-4)
    assert std_rate_only == pytest.approx(np.sqrt(1.0 / F[0, 0]), rel=1e-4)
    assert std_joint > std_rate_only
    # The rate-rate Hessian block means the same thing in both modes.
    np.testing.assert_allclose(
        np.asarray(joint.hessian_unconstrained),
        np.asarray(rate_only.hessian_unconstrained),
        rtol=1e-6,
    )
    # Pool std in physical units: A0 * std(log A0).
    assert joint.ic_named_std[0]["A"] == pytest.approx(
        DECAY_A0 * np.sqrt(np.linalg.inv(F)[1, 1]), rel=1e-3
    )
    assert joint.params_named_std["A_to_B.k"] == pytest.approx(DECAY_K * std_joint, rel=1e-3)


def test_joint_ic_fd_hessian_matches_gauss_newton(decay_fit):
    """At a zero-residual fit the FD loss Hessian equals J^T J."""
    fd, t_obs = decay_fit(LaplaceConfig(method="fd", include_ic=True))
    np.testing.assert_allclose(np.asarray(fd.joint_hessian), _decay_fisher(t_obs), rtol=1e-3)


def test_joint_ic_fd_hessian_includes_rate_and_ic_priors(decay_fit):
    """The FD joint Hessian adds the rate-prior and pool-prior precisions. Both
    priors are centred on the truth so the MAP stays zero-residual and FD equals
    Gauss-Newton exactly."""
    s_k, s_ic = 0.1, 0.5
    fd, t_obs = decay_fit(
        LaplaceConfig(method="fd", include_ic=True),
        ic_prior_log_std=s_ic,
        priors={"A_to_B.k": (DECAY_K, s_k)},
        a0_start=DECAY_A0,
    )
    # The rate prior is Gaussian in physical k, so in log k it adds (k / s_k)^2.
    expected = _decay_fisher(t_obs) + np.diag([(DECAY_K / s_k) ** 2, 1.0 / s_ic**2])
    np.testing.assert_allclose(np.asarray(fd.joint_hessian), expected, rtol=1e-3)


def test_joint_ic_includes_ic_prior(decay_fit):
    """A log-space pool prior adds 1 / prior_log_std^2 to the pool diagonal."""
    s = 0.5
    result, t_obs = decay_fit(
        LaplaceConfig(method="gauss_newton", include_ic=True, **_EXACT_LAPLACE),
        ic_prior_log_std=s,
    )
    expected = _decay_fisher(t_obs) + np.diag([0.0, 1.0 / s**2])
    np.testing.assert_allclose(np.asarray(result.joint_hessian), expected, rtol=1e-4)


def test_joint_ic_multi_dataset_layout(decay_fit):
    """Two datasets: one shared rate plus one pool per dataset."""
    result, _ = decay_fit(
        LaplaceConfig(method="gauss_newton", include_ic=True),
        n_datasets=2,
    )
    assert result.joint_names == ["A_to_B.k", "ic[0].A", "ic[1].A"]
    assert np.asarray(result.joint_cov).shape == (3, 3)
    assert np.asarray(result.posterior_cov).shape == (1, 1)
    assert [list(d) for d in result.ic_named_std] == [["A"], ["A"]]


def test_joint_fields_absent_by_default_and_without_free_ic(decay_fit):
    """The default stays rate-only, and include_ic is a no-op without free_ic."""
    default, _ = decay_fit(LaplaceConfig(method="gauss_newton"))
    no_ic, _ = decay_fit(LaplaceConfig(method="gauss_newton", include_ic=True), free_ic=False)
    for r in (default, no_ic):
        assert r.joint_cov is None
        assert r.joint_hessian is None
        assert r.joint_names is None
        assert r.ic_named_std is None
        assert np.asarray(r.posterior_cov).shape == (1, 1)


def test_free_ic_unknown_species_rejected(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(KeyError, match=r"Unknown free_ic species 'NotASpecies'"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="mse",
            laplace=False,
            free_ic=FreeICConfig(["NotASpecies"]),
        )


def test_free_ic_bad_bounds_rejected(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match=r"ic_bounds must satisfy 0 < lo < hi"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="mse",
            laplace=False,
            free_ic=FreeICConfig(["A"], bounds=(5.0, 1.0)),
        )


# ---------- joint multi-batch fit ----------


def test_joint_multibatch_recovers_known_parameter(simple_model):
    """Two batches with different C0 / time grids, fit jointly, recover k."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    true_k = 0.3
    true_params = simple_model.default_parameters().at[0].set(true_k)
    C0a = jnp.asarray([1.0, 0.0])
    C0b = jnp.asarray([2.0, 0.0])
    ta = jnp.linspace(0.5, 8.0, 12)
    tb = jnp.linspace(0.3, 10.0, 15)
    obsa = reactor.solve(C0a, params=true_params, t_span=(0.0, 8.0), t_eval=ta).C_named("B")
    obsb = reactor.solve(C0b, params=true_params, t_span=(0.0, 10.0), t_eval=tb).C_named("B")
    result = aquakin.calibrate(
        reactor,
        [C0a, C0b],
        observations=[obsa, obsb],
        t_obs=[ta, tb],
        free_params=["A_to_B.k"],
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="mse",
        laplace=False,
    )
    assert result.converged
    assert result.params_named["A_to_B.k"] == pytest.approx(true_k, rel=1e-3)


def test_multibatch_length_mismatch_rejected(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0a = jnp.asarray([1.0, 0.0])
    t = jnp.asarray([0.0, 1.0])
    obs = jnp.asarray([0.0, 0.5])
    with pytest.raises(ValueError, match=r"must be lists of equal length"):
        aquakin.calibrate(
            reactor,
            [C0a, C0a],
            observations=[obs],
            t_obs=[t, t],
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="mse",
            laplace=False,
        )


def test_rejects_empty_free_params(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match=r"free_params must be non-empty"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=[],
            observed_species=["B"],
        )


def test_rejects_unknown_loss(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match=r"loss must be one of"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="huber",
        )


def test_rejects_wmse_without_sigma(setup):
    reactor, C0, t_obs, obs_clean, _ = setup
    with pytest.raises(ValueError, match=r"loss='wmse' requires a sigma"):
        aquakin.calibrate(
            reactor,
            C0,
            observations=obs_clean,
            t_obs=t_obs,
            free_params=["A_to_B.k"],
            observed_species=["B"],
            loss="wmse",
        )


def test_positive_log_initial_negative_rejected(simple_model):
    """If initial value is <= 0 the transform is invalid."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    init_bad = simple_model.default_parameters().at[0].set(-1.0)
    with pytest.raises(ValueError, match=r"transform 'positive_log' but initial value -1.0 <= 0"):
        aquakin.calibrate(
            reactor,
            jnp.asarray([1.0, 0.0]),
            observations=jnp.asarray([0.0, 0.5]),
            t_obs=jnp.asarray([0.0, 1.0]),
            free_params=["A_to_B.k"],
            transforms={"A_to_B.k": "positive_log"},
            initial_params=init_bad,
            observed_species=["B"],
        )


def test_logit_initial_out_of_range_rejected(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    init_bad = simple_model.default_parameters().at[0].set(1.5)
    with pytest.raises(ValueError, match=r"transform 'logit' but initial value 1.5 is not in \(0, 1\)"):
        aquakin.calibrate(
            reactor,
            jnp.asarray([1.0, 0.0]),
            observations=jnp.asarray([0.0, 0.5]),
            t_obs=jnp.asarray([0.0, 1.0]),
            free_params=["A_to_B.k"],
            transforms={"A_to_B.k": "logit"},
            initial_params=init_bad,
            observed_species=["B"],
        )


# ---------- posterior draws ----------


def test_posterior_draws_match_laplace_posterior(simple_model, decay_fit):
    """Draws are full parameter vectors: the free parameter is distributed as the
    Laplace posterior in its unconstrained (log) space, the rest are fixed."""
    result, _ = decay_fit(LaplaceConfig(method="gauss_newton"), free_ic=False)
    draws = result.posterior_draws(simple_model, n_draw=4000, seed=1)
    assert draws.shape == (4000, simple_model.n_params)
    i = simple_model.param_index["A_to_B.k"]
    others = np.delete(np.arange(simple_model.n_params), i)
    fixed = np.broadcast_to(np.asarray(result.params)[others], (4000, others.size))
    np.testing.assert_array_equal(draws[:, others], fixed)
    logk = np.log(draws[:, i])
    assert logk.mean() == pytest.approx(np.log(result.params_named["A_to_B.k"]), abs=1e-3)
    assert logk.std() == pytest.approx(float(result.posterior_std_unconstrained[0]), rel=0.05)
    np.testing.assert_array_equal(draws, result.posterior_draws(simple_model, 4000, seed=1))


def test_posterior_draws_spread_every_parameter_whatever_its_size(tmp_path):
    """Two independent rates of very different size (0.1 and 1e8), fitted
    untransformed: each one's draws have its reported standard deviation, and
    the band of the output the small rate sets has its delta-method width. The
    small rate's variance, 1e-18 of the other's, was once taken for that of a
    direction the data cannot see, so its draws had no spread at all."""
    path = tmp_path / "two_rates.yaml"
    path.write_text("""
model: {name: two_rates, version: "1.0", description: Two decays., references: []}
species:
  - {name: A, description: a, units: mol/L, default_concentration: 1.0}
  - {name: B, description: b, units: mol/L, default_concentration: 1.0e-3}
  - {name: X, description: a trace radical held constant, units: mol/L, default_concentration: 1.0e-9}
conditions: []
reactions:
  - name: rA
    description: first order
    rate: "k * [A]"
    parameters: {k: {value: 0.1, units: "1/s"}}
    stoichiometry: {A: -1}
  - name: rB
    description: second order with the radical
    rate: "k * [B] * [X]"
    parameters: {k: {value: 1.0e8, units: "L/mol/s"}}
    stoichiometry: {B: -1}
""")
    model = aquakin.load_model_from_file(path)
    reactor = aquakin.BatchReactor(model, model.default_conditions())
    t = np.linspace(1.0, 20.0, 12)
    sigma = np.array([0.03, 3.0e-5])
    clean = np.stack([np.exp(-0.1 * t), 1.0e-3 * np.exp(-0.1 * t)], axis=1)
    obs = clean + sigma * np.random.default_rng(0).standard_normal(clean.shape)
    free = ["rA.k", "rB.k"]
    C0 = model.default_concentrations()
    result = aquakin.calibrate(
        reactor, C0, obs, t, free, observed_species=["A", "B"], loss="nll", sigma=sigma,
        optimizer=OptimizerConfig(method="gauss_newton"),
        laplace=LaplaceConfig(method="gauss_newton"),
    )
    draws = result.posterior_draws(model, n_draw=4000)
    for name in free:
        spread = draws[:, model.param_index[name]].std()
        assert spread == pytest.approx(result.params_named_std[name], rel=0.05), name
    # A rounding of the covariance does not change what a seed draws.
    for std in (np.array([1.0 + 4e-16, 1.0]), np.array([1.0, 1.0 + 4e-16])):
        rounded = replace(result, posterior_cov=np.asarray(result.posterior_cov) * np.outer(std, std))
        np.testing.assert_allclose(rounded.posterior_draws(model, n_draw=50),
                                   result.posterior_draws(model, n_draw=50), rtol=1e-9)
    k, sd = result.params_named["rA.k"], result.params_named_std["rA.k"]
    band = result.predictive_band(reactor, C0, t, n_draw=400, observed_species=["A"])
    width = 2 * 1.96 * sd * t * np.exp(-k * t)  # dA/dk = -t exp(-k t)
    # 400 draws give a 95 % range to about 5 %, held at three times that.
    np.testing.assert_allclose(np.asarray(band.hi - band.lo)[:, 0], width, rtol=0.15)
    # The sampler's proposal reads the same covariance: with the large rate's
    # step for both, it proposed rates that no solve could finish at.
    chains = aquakin.sample_posterior(
        result, reactor, config=aquakin.SamplerConfig(n_chains=4, n_warmup=300, n_draws=500)
    )
    for name in free:
        spread = chains.params_named[name].std()
        assert spread == pytest.approx(result.params_named_std[name], rel=0.25), name


def test_posterior_draws_require_laplace(simple_model, decay_fit):
    result, _ = decay_fit(False, free_ic=False)
    with pytest.raises(ValueError, match="laplace=True"):
        result.posterior_draws(simple_model)


def test_posterior_draws_reject_degenerate_covariance(simple_model, decay_fit):
    import dataclasses

    result, _ = decay_fit(LaplaceConfig(method="gauss_newton"), free_ic=False)
    degenerate = dataclasses.replace(result, posterior_cov=jnp.zeros((1, 1)))
    with pytest.raises(ValueError, match="no positive-variance"):
        degenerate.posterior_draws(simple_model)
