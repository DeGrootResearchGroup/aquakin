"""A finished fit is checked apart from the search that found it (#2136).

The faults of past searches are put back here (a stopping test in a parameter's own unit, a
gradient that is wrong) so that they return what they used to, and the check has to see it.
"""

import dataclasses
import importlib
import warnings
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
import aquakin.integrate.calibration.driver as driver
import aquakin.integrate.calibration.multistart as multistart
import aquakin.plant.calibrate as plant_calibrate
from aquakin import CheckWarning
from aquakin.integrate.calibration.search_scale import _Coordinates
from aquakin.plant import CSTRUnit, InfluentSeries, Plant

K = "A_to_B.k"
C0 = jnp.array([1.0, 0.0])
T_OBS = np.linspace(1.0, 20.0, 12)
SIGMA = 0.02
GAUSS_NEWTON = aquakin.OptimizerConfig(method="gauss_newton")


def _decay(k, seed=0, noise=SIGMA):
    return np.exp(-k * T_OBS) + noise * np.random.default_rng(seed).standard_normal(T_OBS.size)


def _fit(reactor, data, **kw):
    settings = dict(observed_species=["A"], priors=None, laplace=False, loss="nll", sigma=SIGMA)
    return aquakin.calibrate(reactor, C0, data, T_OBS, [K], **{**settings, **kw})


def _caught(call):
    """What ``call`` returned, and every warning of a check or of a run."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [w for w in caught if issubclass(w.category, (CheckWarning, RuntimeWarning))]


def _found(result):
    return {f.name: f.status for f in result.check.findings}


ALL_OK = {"at a minimum": "ok", "responds": "ok", "gradient": "ok"}


@pytest.mark.parametrize(
    "kw",
    [
        pytest.param({}, id="nll"),
        pytest.param({"loss": "mse", "sigma": None}, id="mse"),
        pytest.param({"loss": "wmse"}, id="wmse"),
        pytest.param({"sigma": "estimate"}, id="estimated-noise"),
    ],
)
@pytest.mark.parametrize("optimizer", [aquakin.OptimizerConfig(), GAUSS_NEWTON], ids=["lbfgsb", "gn"])
def test_a_right_fit_passes(shared_decay_reactor, kw, optimizer):
    fit, said = _caught(lambda: _fit(shared_decay_reactor, _decay(0.15), optimizer=optimizer, **kw))
    assert fit.converged and not said
    misfit = {} if kw else {"misfit": "ok"}
    assert fit.check.status == "ok" and _found(fit) == {**ALL_OK, **misfit}


def test_the_misfit_is_that_of_the_residuals(shared_decay_reactor):
    """The sum of the squared residuals over ``sigma`` is had from the loss, past a prior, a
    missing sample and a noise of each sample's own: 11 samples and one constant."""
    data = _decay(0.15)
    data[3] = np.nan
    sigma = 0.02 * (1.0 + np.arange(12.0))
    fit = _fit(shared_decay_reactor, data, sigma=sigma,
               priors=aquakin.PriorConfig(extra={K: (0.2, 0.01)}))
    k = fit.params_named[K]
    ratio = np.nansum(((np.exp(-k * T_OBS) - data) / sigma) ** 2) / 10
    misfit = next(f for f in fit.check.findings if f.name == "misfit")
    assert misfit.detail == f"{ratio:.2g} times what sigma allows"


def test_a_wrong_minimum_is_suspect(shared_decay_reactor):
    """#2333: ``a exp(-k t)`` started 100 times too high in both, ends where the curve passes
    only near the first sample, which is a minimum. No small move shows it; the misfit does."""
    t = np.linspace(0.1, 12.0, 12)
    data = 2.0 * np.exp(-0.25 * t) + 0.05 * np.random.default_rng(0).standard_normal(t.size)
    high = aquakin.OptimizerConfig(method="gauss_newton", use_model_bounds=False)
    fit, said = _caught(lambda: aquakin.calibrate(
        shared_decay_reactor, jnp.array([200.0, 0.0]), data, t, [K], observed_species=["A"],
        initial_params=jnp.array([25.0]), free_ic=aquakin.FreeICConfig(["A"], bounds=(1e-3, 1e9)),
        priors=None, laplace=False, loss="nll", sigma=0.05, optimizer=high))
    assert fit.converged and fit.params_named[K] > 1.0
    assert fit.check.status == "suspect" and _found(fit)["at a minimum"] == "ok"
    assert [w.category for w in said] == [CheckWarning]


def test_a_sigma_far_too_small_is_suspect_and_still_converged(shared_decay_reactor):
    fit, said = _caught(lambda: _fit(shared_decay_reactor, _decay(0.15), sigma=SIGMA / 10.0))
    assert fit.converged and fit.check.status == "suspect"
    (told,) = said
    assert told.category is CheckWarning and told.filename == __file__
    assert "times what the sigma given allows" in str(told.message)
    assert "the model or sigma may be wrong" in str(told.message)


@pytest.fixture
def in_its_own_unit(monkeypatch):
    """A search whose tests are in the parameter's own unit, which trusts what they say."""

    def searched(run, evaluate, untransformed, x_start, bounds, attempted, *, judge=True):
        ones = np.ones_like(np.asarray(x_start, dtype=float))
        return run(_Coordinates.within(ones, *bounds), x_start), ones

    monkeypatch.setattr(multistart, "searched", searched)


def _in_units_of(tmp_path, unit):
    """First-order decay whose constant is a number of ``1 / unit`` per day."""
    path = tmp_path / "decay.yaml"
    path.write_text(f"""
model: {{name: decay}}
species:
  - {{name: A, units: g/m3, default_concentration: 1.0}}
reactions:
  - name: r
    rate: "k/{unit!r}*[A]"
    parameters: {{k: {{value: {0.5 * unit!r}, units: 1/d}}}}
    stoichiometry: {{A: -1}}
""")
    model = aquakin.load_model_from_file(path)
    return aquakin.BatchReactor(model, model.default_conditions())


def test_a_fit_that_stayed_at_its_start_fails(tmp_path, in_its_own_unit):
    """#2026: the gradient to a constant near 1e10 is below any absolute tolerance, so the
    search stopped at once and said that it had converged."""
    reactor = _in_units_of(tmp_path, 1e10)

    def fit(**kw):
        return aquakin.calibrate(reactor, jnp.array([1.0]), np.exp(-0.29 * T_OBS), T_OBS, ["r.k"],
                                 observed_species=["A"], priors=None, laplace=False, **kw)

    unchecked = fit(check=False)
    assert unchecked.converged and unchecked.check is None
    assert unchecked.params_named["r.k"] == pytest.approx(0.5e10)
    checked, said = _caught(fit)
    assert not checked.converged and _found(checked)["at a minimum"] == "failed"
    assert checked.message.startswith("failed its check: moving r.k down a little lowers the loss")
    (told,) = said
    assert told.category is CheckWarning and told.filename == __file__


def _wrongly_differentiated(build, factor):
    """An objective builder whose gradients are ``factor`` times what they should be."""

    def built(problem, fm, cfg):
        bundle = build(problem, fm, cfg)
        right, jac = bundle.value_and_grad, bundle.jac_j

        def value_and_grad(theta):
            value, gradient = right(theta)
            return value, factor * gradient

        wrong_jac = None if jac is None else lambda theta: factor * jac(theta)
        return dataclasses.replace(bundle, value_and_grad=value_and_grad, jac_j=wrong_jac)

    return built


@pytest.mark.parametrize("optimizer", [aquakin.OptimizerConfig(), GAUSS_NEWTON], ids=["lbfgsb", "gn"])
def test_a_wrong_gradient_fails(shared_decay_reactor, monkeypatch, optimizer):
    """#2097's gradient was 1.2 times the slope of its loss. The answer may come out right all
    the same, and its uncertainty does not."""
    monkeypatch.setattr(driver, "_build_objective",
                        _wrongly_differentiated(driver._build_objective, 1.2))
    unchecked = _fit(shared_decay_reactor, _decay(0.15), optimizer=optimizer, check=False)
    assert unchecked.converged
    checked, said = _caught(lambda: _fit(shared_decay_reactor, _decay(0.15), optimizer=optimizer))
    assert not checked.converged and _found(checked)["gradient"] == "failed"
    (told,) = said
    assert "the gradient at the start says" in str(told.message)


def test_a_search_that_ran_out_is_not_checked(shared_decay_reactor):
    once = aquakin.OptimizerConfig(max_iter=1)
    fit = _fit(shared_decay_reactor, _decay(0.15), initial_params=jnp.array([0.9]), optimizer=once)
    assert not fit.converged and fit.check is None


def test_an_inert_observation_is_told_once(shared_decay_reactor):
    """What already said so still does, and the report has it too."""
    nothing = lambda C, p: 0.0 * C[0]
    fit, said = _caught(lambda: aquakin.calibrate(
        shared_decay_reactor, C0, _decay(0.15), T_OBS, [K], observation_fn=nothing, priors=None,
        laplace=False))
    assert not fit.converged and _found(fit) == {"responds": "failed"}
    assert [w.category for w in said] == [RuntimeWarning]


def test_the_best_of_several_starts_is_checked_once(shared_decay_reactor, monkeypatch):
    asked = []
    monkeypatch.setattr(driver, "check_fit",
                        lambda case, real=driver.check_fit: asked.append(case) or real(case))
    fit = _fit(shared_decay_reactor, _decay(0.15), optimizer=aquakin.OptimizerConfig(n_starts=3))
    assert len(asked) == 1 and fit.check.status == "ok"
    np.testing.assert_allclose(asked[0].answer, [fit.params_named[K]])


def test_the_fits_of_a_profile_are_not_checked(shared_decay_reactor):
    """Each holds the profiled constant away from its answer."""
    grid = np.array([0.05, 0.15, 0.6])
    args = (shared_decay_reactor, C0, _decay(0.15), T_OBS, [K])
    kw = dict(profile_param=K, grid=grid, observed_species=["A"], loss="nll", sigma=SIGMA,
              free_ic=aquakin.FreeICConfig(["A"], bounds=(0.5, 2.0)))
    profile, said = _caught(lambda: aquakin.profile_likelihood(*args, **kw))
    assert [f.check for f in profile.fits] == [None] * 3
    assert not [w for w in said if w.category is CheckWarning]
    with pytest.raises(TypeError, match="check"):
        aquakin.profile_likelihood(*args, **kw, check=True)


def test_a_fit_past_its_bound_is_not_a_failure(shared_decay_reactor):
    """The loss falls past the bound, where the fit may not go."""
    held = aquakin.OptimizerConfig(bounds={K: (0.16, 1.0)})
    fit, said = _caught(lambda: _fit(shared_decay_reactor, _decay(0.15, noise=0.0), optimizer=held))
    assert fit.at_bound == {K: "lower"} and fit.converged
    assert _found(fit)["at a minimum"] == "ok"
    assert not [w for w in said if w.category is CheckWarning]


def test_exact_data_with_an_estimated_noise_leave_the_minimum_open(shared_decay_reactor):
    fit = _fit(shared_decay_reactor, _decay(0.15, noise=0.0), sigma="estimate")
    assert fit.converged and _found(fit)["at a minimum"] == "could not tell"


@pytest.fixture(scope="module")
def tank(simple_model):
    """A tank fed 1 of A, which decays in it, with its effluent over four days."""
    plant = Plant("tank", time_unit="s")
    plant.add_unit(CSTRUnit("tank", simple_model, volume=100.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, Q=10.0, A=1.0), to="tank.in")
    t = np.linspace(2.0, 40.0, 8)
    return plant, t


def test_a_plant_is_checked_as_a_reactor_is(tank, monkeypatch):
    """By the same function: a right fit passes, and one led by a wrong gradient does not."""
    plant, t = tank
    name = f"simple_decay.{K}"
    params = plant.default_parameters().at[plant.parameter_index(name)].set(0.2)
    data = plant.solve((0.0, 40.0), t_eval=jnp.asarray(t), params=params)
    data = np.asarray(data.C_named("tank", "A"))

    def fit(**kw):
        return plant.calibrate(data, t, [name], target="tank.out", observed_channels=["A"],
                               loss="nll", sigma=0.01, **kw)

    right, said = _caught(fit)
    assert right.converged and not said
    assert right.params_named[name] == pytest.approx(0.2, rel=1e-3)
    assert _found(right) == {**ALL_OK, "misfit": "ok"}
    monkeypatch.setattr(plant_calibrate, "_build_objective",
                        _wrongly_differentiated(plant_calibrate._build_objective, 1.3))
    wrong, said = _caught(fit)
    assert not wrong.converged and _found(wrong)["gradient"] == "failed"
    assert [w.category for w in said] == [CheckWarning] and said[0].filename == __file__
    assert fit(check=False).converged


def _old_fit(reactor, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fit() is deprecated
        return aquakin.fit(reactor, C0, data, T_OBS, [K], observed_species=["A"], **kw)


def test_the_older_fit_is_checked_too(shared_decay_reactor, monkeypatch):
    fit = _old_fit(shared_decay_reactor, _decay(0.15))
    assert fit.converged and _found(fit) == ALL_OK
    assert _old_fit(shared_decay_reactor, _decay(0.15), check=False).check is None
    # An optimizer that says it is done where it started.
    stays = lambda fun, x0, **kw: SimpleNamespace(
        x=np.array([0.4]), fun=fun(np.array([0.4]))[0], success=True, message="done", nit=0)
    monkeypatch.setattr(importlib.import_module("aquakin.integrate.fit"), "minimize", stays)
    with pytest.warns(CheckWarning, match="moving A_to_B.k down a little lowers the loss"):
        fit = _old_fit(shared_decay_reactor, _decay(0.15))
    assert not fit.converged and fit.message.startswith("failed its check")
