"""Integration tests for :func:`aquakin.fisher_information`.

First-order decay ``A -> B`` observed through ``A(t) = A0 exp(-k t)`` has a
closed-form Fisher information, so the AD sensitivities can be checked exactly.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import Experiment, FreeICConfig
from tests.decay_fits import A0, SIGMA, K

T_OBS = jnp.linspace(0.5, 12.0, 25)


def _closed_form(t_obs, a0=A0):
    """Fisher information of A(t) in (log k, log A0)."""
    t = np.asarray(t_obs)
    a = a0 * np.exp(-K * t)
    S = np.stack([-K * t * a, a], axis=1)
    return S.T @ S / SIGMA**2


def _design(t_obs=T_OBS, a0=A0, **kw):
    return Experiment(jnp.asarray([a0, 0.0]), t_obs, sigma=SIGMA, observed_species=["A"], **kw)


def test_matches_closed_form_joint_rate_and_pool(decay_reactor, decay_params):
    fim = aquakin.fisher_information(
        decay_reactor,
        _design(),
        ["A_to_B.k"],
        params=decay_params,
        transforms={"A_to_B.k": "positive_log"},
        free_ic=FreeICConfig(["A"]),
    )
    assert fim.names == ["A_to_B.k", "ic[0].A"]
    assert fim.transforms == ["positive_log", "positive_log"]
    np.testing.assert_allclose(fim.matrix, _closed_form(T_OBS), rtol=1e-5)
    np.testing.assert_allclose(fim.jacobian.T @ fim.jacobian, fim.matrix, rtol=1e-12)
    assert fim.values == pytest.approx({"A_to_B.k": K, "ic[0].A": A0})


def test_rate_only_and_physical_space(decay_reactor, decay_params):
    """With no transform the matrix is already physical; ``physical()`` of the
    log-space matrix recovers it, and ``std`` is the Cramer-Rao bound."""
    kw = dict(params=decay_params)
    phys = aquakin.fisher_information(
        decay_reactor, _design(), ["A_to_B.k"], transforms={"A_to_B.k": "none"}, **kw
    )
    logk = aquakin.fisher_information(
        decay_reactor, _design(), ["A_to_B.k"], transforms={"A_to_B.k": "positive_log"}, **kw
    )
    t = np.asarray(T_OBS)
    expected = np.sum((-t * A0 * np.exp(-K * t)) ** 2) / SIGMA**2
    np.testing.assert_allclose(phys.matrix, [[expected]], rtol=1e-5)
    np.testing.assert_allclose(logk.physical(), phys.matrix, rtol=1e-10)
    assert logk.std()["A_to_B.k"] == pytest.approx(expected**-0.5, rel=1e-5)
    assert logk.relative_std()["A_to_B.k"] == pytest.approx(expected**-0.5 / K, rel=1e-5)


def test_experiments_add_and_pools_are_per_experiment(decay_reactor, decay_params):
    """Two experiments: the rate block sums, each pool couples only to its own
    experiment, and the pools are evaluated at each experiment's C0."""
    t2 = jnp.linspace(1.0, 6.0, 10)
    fim = aquakin.fisher_information(
        decay_reactor,
        [_design(), _design(t_obs=t2, a0=0.8)],
        ["A_to_B.k"],
        params=decay_params,
        transforms={"A_to_B.k": "positive_log"},
        free_ic=FreeICConfig(["A"]),
    )
    F1, F2 = _closed_form(T_OBS), _closed_form(t2, a0=0.8)
    expected = np.array(
        [
            [F1[0, 0] + F2[0, 0], F1[0, 1], F2[0, 1]],
            [F1[1, 0], F1[1, 1], 0.0],
            [F2[1, 0], 0.0, F2[1, 1]],
        ]
    )
    assert fim.names == ["A_to_B.k", "ic[0].A", "ic[1].A"]
    np.testing.assert_allclose(fim.matrix, expected, rtol=1e-5, atol=1e-8)
    assert fim.values["ic[1].A"] == pytest.approx(0.8)


def test_per_experiment_reactor_and_time_unit(decay_reactor, decay_params, simple_model):
    """An experiment can carry its own reactor, and t_obs in another unit is
    converted to the model's native unit."""
    other = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=300.0))
    native = aquakin.fisher_information(decay_reactor, _design(), ["A_to_B.k"], params=decay_params)
    unit = simple_model.time_unit
    scaled = aquakin.fisher_information(
        decay_reactor,
        _design(
            t_obs=T_OBS / aquakin.integrate._common.native_time_factor(unit, "min"),
            time_unit="min",
            reactor=other,
        ),
        ["A_to_B.k"],
        params=decay_params,
    )
    np.testing.assert_allclose(scaled.matrix, native.matrix, rtol=1e-6)


def test_priors_add_precision(decay_reactor, decay_params):
    data = aquakin.fisher_information(
        decay_reactor,
        _design(),
        ["A_to_B.k"],
        params=decay_params,
        transforms={"A_to_B.k": "positive_log"},
        free_ic=FreeICConfig(["A"], prior_log_std=0.5),
    )
    with_prior = aquakin.fisher_information(
        decay_reactor,
        _design(),
        ["A_to_B.k"],
        params=decay_params,
        transforms={"A_to_B.k": "positive_log"},
        free_ic=FreeICConfig(["A"], prior_log_std=0.5),
        priors=aquakin.PriorConfig(extra={"A_to_B.k": (0.3, 0.1)}),
    )
    # The rate prior is Gaussian in physical k, so in log k it adds (k/0.1)^2.
    added = np.diag([(K / 0.1) ** 2, 1.0 / 0.5**2])
    np.testing.assert_allclose(with_prior.matrix - data.matrix, added, rtol=1e-6, atol=1e-8)


def test_singular_design_raises_on_covariance(decay_reactor, decay_params):
    """A single sample cannot separate k from A0: F is rank one."""
    fim = aquakin.fisher_information(
        decay_reactor,
        _design(t_obs=jnp.asarray([2.0])),
        ["A_to_B.k"],
        params=decay_params,
        transforms={"A_to_B.k": "positive_log"},
        free_ic=FreeICConfig(["A"]),
    )
    assert np.linalg.matrix_rank(fim.matrix) == 1
    with pytest.raises(np.linalg.LinAlgError, match=r"Fisher information is singular"):
        fim.std()


def test_input_validation(decay_reactor, decay_params):
    with pytest.raises(KeyError, match="Unknown parameter"):
        aquakin.fisher_information(decay_reactor, _design(), ["nope.k"])
    with pytest.raises(KeyError, match="observed species"):
        aquakin.fisher_information(
            decay_reactor,
            Experiment(jnp.asarray([1.0, 0.0]), T_OBS, sigma=SIGMA, observed_species=["Z"]),
            ["A_to_B.k"],
        )
    with pytest.raises(ValueError, match=r"must be\s+positive"):
        aquakin.fisher_information(decay_reactor, _design(), ["A_to_B.k"], free_ic=FreeICConfig(["B"]))
    with pytest.raises(ValueError, match="strictly ascending"):
        aquakin.fisher_information(decay_reactor, _design(t_obs=jnp.asarray([2.0, 1.0])), ["A_to_B.k"])
    with pytest.raises(ValueError, match="at least one"):
        aquakin.fisher_information(decay_reactor, [], ["A_to_B.k"])
    with pytest.raises(KeyError, match="Unknown free_ic species"):
        aquakin.fisher_information(decay_reactor, _design(), ["A_to_B.k"], free_ic=FreeICConfig(["Z"]))
    with pytest.raises(ValueError, match="C0 has shape"):
        aquakin.fisher_information(
            decay_reactor, Experiment(jnp.asarray([1.0]), T_OBS, sigma=SIGMA), ["A_to_B.k"]
        )
    with pytest.raises(ValueError, match="non-empty 1-D"):
        aquakin.fisher_information(decay_reactor, _design(t_obs=jnp.zeros((0,))), ["A_to_B.k"])
    other = aquakin.BatchReactor(
        aquakin.load_model("uv_h2o2"), aquakin.load_model("uv_h2o2").default_conditions()
    )
    with pytest.raises(ValueError, match="different model"):
        aquakin.fisher_information(decay_reactor, _design(reactor=other), ["A_to_B.k"])


def test_a_prior_on_one_parameter_adds_nothing_to_another(zero_order_pair):
    """Of two estimated rates only ``k2`` has a prior, of standard deviation 2: it
    adds ``1 / 2^2`` there and nothing to ``k1``, which the data see
    ``sum t^2 / sigma^2`` of."""
    _model, reactor = zero_order_pair
    t_obs = np.linspace(1.0, 5.0, 9)
    ex = Experiment(jnp.zeros(2), t_obs, sigma=10.0, observed_species=["B", "D"])
    fim = aquakin.fisher_information(
        reactor,
        ex,
        ["r1.k1", "r2.k2"],
        params=jnp.asarray([1.3, 2.0]),
        transforms={"r1.k1": "none", "r2.k2": "none"},
        priors=aquakin.PriorConfig(extra={"r2.k2": (1.0, 2.0)}),
    )
    data = np.sum(t_obs**2) / 10.0**2
    np.testing.assert_allclose(fim.matrix, np.diag([data, data + 0.25]), rtol=1e-8, atol=1e-10)


def test_one_pool_that_is_not_positive_is_refused(zero_order_pair):
    """A pool of zero has no logarithm to estimate, whatever the others are."""
    _model, reactor = zero_order_pair
    ex = Experiment(jnp.asarray([1.0, 0.0]), T_OBS, sigma=1.0, observed_species=["B"])
    with pytest.raises(ValueError, match="must be positive in C0"):
        aquakin.fisher_information(reactor, ex, ["r1.k1"], free_ic=FreeICConfig(["B", "D"]))


def test_priors_on_fixed_parameters_are_ignored(zero_order_pair):
    """A prior on a parameter that is not estimated contributes nothing: the
    information about ``k1`` alone is the closed form ``sum t^2 / sigma^2``.
    (A prior naming no parameter of the model is refused:
    ``test_calibration_inputs_and_scaling``.)"""
    _model, reactor = zero_order_pair
    t_obs = np.linspace(1.0, 5.0, 9)
    ex = Experiment(jnp.zeros(2), t_obs, np.array([0.2, 1e7]), observed_species=["B", "D"])
    kw = dict(params=jnp.asarray([1.3, 1e9]), transforms={"r1.k1": "none"})
    data = aquakin.fisher_information(reactor, ex, ["r1.k1"], **kw)
    with_prior = aquakin.fisher_information(
        reactor,
        ex,
        ["r1.k1"],
        priors=aquakin.PriorConfig(extra={"r2.k2": (1.0, 0.1)}),
        **kw,
    )
    np.testing.assert_allclose(with_prior.matrix, data.matrix, rtol=1e-12)
    np.testing.assert_allclose(data.matrix, [[np.sum(t_obs**2) / 0.2**2]], rtol=1e-8)


def test_initial_pools_only(decay_reactor, decay_params):
    """With no rate parameters (free_params=[]) and only the initial pool
    estimated, the information is the pool block of the closed form, and the
    downstream identifiability and design tools accept it."""
    fim = aquakin.fisher_information(
        decay_reactor, _design(), [], params=decay_params, free_ic=FreeICConfig(["A"])
    )
    assert fim.names == ["ic[0].A"]
    np.testing.assert_allclose(fim.matrix, _closed_form(T_OBS)[1:, 1:], rtol=1e-5)
    rep = aquakin.identifiability(fim)
    assert np.isfinite(rep.std["ic[0].A"])
    ranked = aquakin.rank_experiments(
        decay_reactor,
        [_design(), _design(t_obs=T_OBS[:5])],
        [],
        params=decay_params,
        free_ic=FreeICConfig(["A"]),
    )
    assert ranked[0].index == 0


def test_sigma_in_another_unit_is_converted(decay_reactor, decay_params):
    """An experiment's sigma_units convert its sigma into the model's unit
    (mol/L): 10 mmol/L is SIGMA = 0.01 mol/L."""
    kw = dict(params=decay_params, transforms={"A_to_B.k": "none"})
    native = aquakin.fisher_information(decay_reactor, _design(), ["A_to_B.k"], **kw)
    milli = Experiment(jnp.asarray([A0, 0.0]), T_OBS, sigma=1e3 * SIGMA,
                       observed_species=["A"], sigma_units={"A": "mmol/L"})
    declared = aquakin.fisher_information(decay_reactor, milli, ["A_to_B.k"], **kw)
    np.testing.assert_allclose(declared.matrix, native.matrix, rtol=1e-12)


def test_sigma_units_are_checked(decay_reactor, decay_params):
    """A unit of another quantity, a species that is not observed, and units
    for an observation_fn's outputs are refused."""
    kw = dict(params=decay_params)

    def fim(**ex):
        args = dict(sigma=SIGMA, observed_species=["A"]) | ex
        experiment = Experiment(jnp.asarray([A0, 0.0]), T_OBS, **args)
        return aquakin.fisher_information(decay_reactor, experiment, ["A_to_B.k"], **kw)

    with pytest.raises(ValueError, match=r"experiment 0: sigma_units\['A'\]"):
        fim(sigma_units={"A": "1/s"})
    with pytest.raises(ValueError, match=r"sigma_units names \['B'\], which are not observed"):
        fim(sigma_units={"B": "mmol/L"})
    with pytest.raises(ValueError, match="an observation_fn's outputs have no declared unit"):
        fim(observed_species=None, observation_fn=lambda C, p: C[0], sigma_units={"A": "mmol/L"})
