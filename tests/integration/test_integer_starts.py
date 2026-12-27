"""Whole numbers are as good a start as any: an initial state or a parameter vector of
integers gives the fit, profile and information that the same floats give.

A fitted value written into an array of integers is cut to a whole number, so each case
fits a value that is not one, from data at a known constant.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import FreeICConfig, OptimizerConfig
from tests.helpers import single_cstr_plant

T_OBS = np.linspace(1.0, 8.0, 8)
K, POOL, NAME = 0.3, 7.6, "A_to_B.k"
DATA = POOL * np.exp(-K * T_OBS)
KINDS = {"int": int, "float": float}


@pytest.fixture(params=list(KINDS))
def dtype(request):
    return KINDS[request.param]


def test_calibrate_fits_a_pool_from_any_dtype(shared_decay_reactor, dtype):
    fit = aquakin.calibrate(
        shared_decay_reactor, np.array([5, 0], dtype=dtype), DATA, T_OBS, [NAME],
        initial_params=jnp.array([0.25]), observed_species=["A"],
        free_ic=FreeICConfig(["A"]), laplace=False,
    )
    assert fit.params_named[NAME] == pytest.approx(K, rel=1e-4)
    assert fit.ic_named[0]["A"] == pytest.approx(POOL, rel=1e-4)


@pytest.mark.parametrize("tool", ["calibrate", "fit"])
def test_a_rate_is_fitted_from_parameters_of_any_dtype(shared_decay_reactor, tool, dtype):
    start = dict(initial_params=np.array([1], dtype=dtype), observed_species=["A"])
    args = (shared_decay_reactor, np.array([POOL, 0.0]), DATA, T_OBS, [NAME])
    if tool == "calibrate":
        value = aquakin.calibrate(*args, laplace=False, **start).params_named[NAME]
    else:
        with pytest.warns(DeprecationWarning):
            value = float(aquakin.fit(*args, **start).params[0])
    assert value == pytest.approx(K, rel=1e-4)


def test_profiling_a_pool_from_any_dtype_holds_each_grid_value(shared_decay_reactor, dtype):
    """Cut to whole numbers, 7.2, 7.6 and 7.9 would all be 7."""
    grid = [7.2, 7.6, 7.9]
    profile = aquakin.profile_likelihood(
        shared_decay_reactor, np.array([5, 0], dtype=dtype), DATA, T_OBS, [NAME],
        grid=grid, profile_ic="A", sigma=0.05, observed_species=["A"],
        initial_params=np.array([1], dtype=dtype), optimizer=OptimizerConfig(),
    )
    assert profile.mle == 7.6
    assert profile.loss[1] < profile.loss[0] - 1.0 and profile.loss[1] < profile.loss[2] - 1.0


def test_the_information_is_the_same_from_any_dtype(shared_decay_reactor):
    def information(dtype):
        run = aquakin.Experiment(np.array([5, 0], dtype=dtype), T_OBS, 0.1, observed_species=["A"])
        one = np.array([1], dtype=dtype)
        return aquakin.fisher_information(shared_decay_reactor, [run], [NAME], params=one).matrix

    assert information(float)[0, 0] > 0.0
    np.testing.assert_array_equal(information(int), information(float))


def test_a_plant_fit_starts_from_any_dtype(simple_model, dtype):
    """A stirred tank at dilution rate 0.1 /s: its rate and its start of 2.6."""
    plant, rate = single_cstr_plant(simple_model), 0.17
    data = 0.1 / rate + (2.6 - 0.1 / rate) * np.exp(-rate * T_OBS)
    name = "simple_decay.A_to_B.k"
    fit = plant.calibrate(
        data, T_OBS, [name], target="tank", observed_channels=["A"],
        y0=np.array([2, 0], dtype=dtype), params=np.array([1], dtype=dtype),
        free_ic=FreeICConfig(["tank.A"]),
    )
    assert fit.params_named[name] == pytest.approx(0.07, rel=1e-3)
    assert fit.ic_named[0]["tank.A"] == pytest.approx(2.6, rel=1e-3)
