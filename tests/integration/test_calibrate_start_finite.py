"""Reactor ``calibrate`` / ``profile_likelihood`` refuse a non-finite ``C0`` or
``params`` up front, naming the entry, as ``reactor.solve`` and
``Plant.calibrate`` do (#1423, step 13)."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import BatchReactor, SpatialConditions, calibrate, profile_likelihood

T_OBS = jnp.linspace(1.0, 10.0, 5)


@pytest.fixture(scope="module")
def reactor(simple_model):
    return BatchReactor(simple_model, SpatialConditions.uniform(T=293.15))


@pytest.fixture(scope="module")
def data(reactor):
    """``A`` of the decay from ``A0 = 1`` at ``k = 0.1``: ``exp(-0.1 t)``."""
    return jnp.exp(-0.1 * T_OBS)[:, None]


def test_calibrate_refuses_a_non_finite_c0_naming_the_species(reactor, data):
    with pytest.raises(ValueError, match=r"C0 must be finite; got B=nan\."):
        calibrate(reactor, jnp.array([1.0, np.nan]), data, T_OBS, ["A_to_B.k"],
                  observed_species=["A"])


def test_calibrate_refuses_non_finite_params_naming_the_parameter(reactor, data):
    with pytest.raises(ValueError, match=r"params must be finite; got A_to_B\.k=inf\."):
        calibrate(reactor, jnp.array([1.0, 0.0]), data, T_OBS, ["A_to_B.k"],
                  observed_species=["A"], initial_params=jnp.array([np.inf]))


def test_calibrate_refuses_a_non_finite_c0_of_any_dataset(reactor, data):
    """With several datasets, each one's ``C0`` is checked."""
    with pytest.raises(ValueError, match=r"C0 must be finite; got A=inf\."):
        calibrate(reactor, [jnp.array([1.0, 0.0]), jnp.array([np.inf, 0.0])],
                  [data, data], [T_OBS, T_OBS], ["A_to_B.k"], observed_species=["A"])


def test_profile_likelihood_refuses_a_non_finite_c0(reactor, data):
    with pytest.raises(ValueError, match=r"C0 must be finite; got B=nan\."):
        profile_likelihood(reactor, jnp.array([1.0, np.nan]), data, T_OBS, ["A_to_B.k"],
                           grid=[0.9, 1.0], profile_ic="A", observed_species=["A"], sigma=0.01)


def test_a_finite_start_still_recovers_the_rate(reactor, data):
    """Following the advice (finite entries), the fit recovers the rate the
    data were made with."""
    fit = calibrate(reactor, jnp.array([1.0, 0.0]), data, T_OBS, ["A_to_B.k"],
                    observed_species=["A"], initial_params=jnp.array([0.05]), priors=None)
    assert fit.params_named["A_to_B.k"] == pytest.approx(0.1, rel=1e-4)
