"""A reactor fit refuses the inputs the plant fit already refuses (#1423, step 9).

- ``calibrate`` with the stable discrete adjoint refuses a reactor whose
  integrator carries a ``dtmax`` cap: the stable method controls its own steps,
  so the cap was silently ignored (the fit was bit-identical with and without
  it). ``Plant.calibrate`` already refuses the same combination.
- ``sample_posterior`` refuses a reactor other than the one the result was
  fitted on: it rebuilt the forward model from the reactor passed in, so a
  reactor with other solver settings sampled another density.
  ``Plant.sample_posterior`` already refuses a plant other than the fitted one.

Both refusals are the owner's decision.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

K = "A_to_B.k"
T_OBS = jnp.linspace(0.5, 4.0, 6)
STABLE = aquakin.DifferentiationConfig(method="stable")
CONFIG = aquakin.SamplerConfig(n_chains=2, n_draws=5, n_warmup=5, seed=0)


def _capped(model, dtmax):
    return aquakin.BatchReactor(
        model,
        model.default_conditions(),
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=dtmax)),
    )


def _data(reactor):
    C0 = reactor.model.default_concentrations()
    truth = reactor.solve(C0, t_span=(0.0, 4.0), t_eval=T_OBS).C_named("A")
    return C0, truth * (1.0 + 0.02 * np.cos(np.arange(len(T_OBS))))


def _fit(reactor, C0, obs, **kwargs):
    return aquakin.calibrate(reactor, C0, obs, T_OBS, [K], observed_species=["A"], **kwargs)


# --- calibrate(method="stable") and dtmax ---------------------------------------


def test_stable_calibrate_refuses_a_reactor_dtmax(simple_model, shared_decay_reactor):
    """The message names the reactor's cap and the through-solve method."""
    C0, obs = _data(shared_decay_reactor)
    with pytest.raises(ValueError, match="controls its own steps") as refused:
        _fit(_capped(simple_model, 0.5), C0, obs, diff=STABLE)
    message = str(refused.value)
    assert "settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=...))" in message
    assert 'method="through_solve"' in message


def test_profile_likelihood_refuses_a_stable_fit_with_a_reactor_dtmax(simple_model, shared_decay_reactor):
    """``profile_likelihood`` fits each grid point through ``calibrate``, so it
    refuses the same combination (profiling the initial ``A``, the model having
    one rate)."""
    C0, obs = _data(shared_decay_reactor)
    with pytest.raises(ValueError, match="controls its own steps"):
        aquakin.profile_likelihood(
            _capped(simple_model, 0.5),
            C0,
            obs,
            T_OBS,
            [K],
            grid=[0.9, 1.1],
            profile_ic="A",
            observed_species=["A"],
            diff=STABLE,
        )


def test_through_solve_calibrate_keeps_honouring_a_reactor_dtmax(simple_model, shared_decay_reactor):
    """The through-solve method the message points at takes the cap and fits."""
    C0, obs = _data(shared_decay_reactor)
    result = _fit(_capped(simple_model, 0.5), C0, obs, diff=aquakin.DifferentiationConfig(method="through_solve"))
    uncapped = _fit(shared_decay_reactor, C0, obs, diff=aquakin.DifferentiationConfig(method="through_solve"))
    assert result.params_named[K] == pytest.approx(uncapped.params_named[K], rel=1e-4)


def test_plant_and_reactor_share_the_stable_dtmax_refusal(cstr_plant):
    """The plant's refusal names the plant's own setting through the same text."""
    with pytest.raises(ValueError, match="controls its own steps") as refused:
        cstr_plant.solve(t_span=(0.0, 1.0), integrator=aquakin.IntegratorConfig(dtmax=0.5), diff=STABLE)
    message = str(refused.value)
    assert "integrator=aquakin.IntegratorConfig(dtmax=...)" in message
    assert 'method="through_solve"' in message


# --- sample_posterior and the fitted reactor -------------------------------------


@pytest.fixture(scope="module")
def nll_fit(shared_decay_reactor):
    C0, obs = _data(shared_decay_reactor)
    return _fit(shared_decay_reactor, C0, obs, loss="nll", sigma=0.01, laplace=True)


def test_sample_posterior_refuses_a_reactor_with_other_settings(simple_model, shared_decay_reactor, nll_fit):
    """A reactor on the fitted model but with another ``rtol`` would sample
    another density; it is refused before any solve."""
    loose = aquakin.BatchReactor(
        simple_model, simple_model.default_conditions(), settings=aquakin.SolverSettings(rtol=1e-1)
    )
    with pytest.raises(ValueError, match="the reactor the result was calibrated on"):
        aquakin.sample_posterior(nll_fit, loose, config=CONFIG)


def test_sample_posterior_refuses_an_equal_but_distinct_reactor(simple_model, nll_fit):
    """Like the plant, "the fitted reactor" is the object itself."""
    twin = aquakin.BatchReactor(simple_model, simple_model.default_conditions())
    with pytest.raises(ValueError, match="the reactor the result was calibrated on"):
        aquakin.sample_posterior(nll_fit, twin, config=CONFIG)


def test_sample_posterior_takes_the_reactor_of_a_forward_mode_fit(shared_decay_reactor):
    """A forward-mode fit solves through a copy of the reactor with a
    forward-capable adjoint; the reactor the user passed is still the fitted one."""
    C0, obs = _data(shared_decay_reactor)
    result = _fit(
        shared_decay_reactor,
        C0,
        obs,
        loss="nll",
        sigma=0.01,
        laplace=True,
        diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
    )
    samples = aquakin.sample_posterior(result, shared_decay_reactor, config=CONFIG)
    assert samples.draws.shape == (CONFIG.n_chains * CONFIG.n_draws, shared_decay_reactor.model.n_params)


def test_adjoint_trajectory_refuses_dtmax_without_advising_through_solve(cstr_plant):
    """``adjoint_trajectory`` is the stable adjoint alone, so the shared refusal
    names the plant's cap and leaves out the through-solve advice it cannot take."""
    with pytest.raises(ValueError, match="takes no dtmax cap") as refused:
        cstr_plant.adjoint_trajectory(
            ("tank", "A"), (0.0, 1.0), jnp.asarray([0.5, 1.0]), integrator=aquakin.IntegratorConfig(dtmax=1.0)
        )
    message = str(refused.value)
    assert "integrator=aquakin.IntegratorConfig(dtmax=...)" in message
    assert "through_solve" not in message
