"""A fit gives the same answer whatever unit an untransformed parameter is in.

The decay ``A -> B`` is fitted to the same data with the time axis rescaled, so that
only the unit of ``k`` changes: 0.25 per unit of time becomes 2.5e8, or 2.5e-10. The
right answer is the least-squares minimum of the closed form.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import aquakin
from aquakin import OptimizerConfig, PriorConfig
from aquakin.plant import CSTRUnit, Plant

K = "A_to_B.k"
T_OBS = np.linspace(0.5, 10.0, 12)
SIGMA = 0.02
NOISE = SIGMA * np.random.default_rng(1).standard_normal(T_OBS.size)
OBS = np.exp(-0.25 * T_OBS) + NOISE
A0 = jnp.asarray([1.0, 0.0])
SIZES = [1e-9, 7e8]
METHODS = ["lbfgsb", "gauss_newton"]
LOSSES = {
    "mse": {"loss": "mse", "sigma": None},
    "wmse": {"loss": "wmse", "sigma": SIGMA},
    "nll": {"loss": "nll", "sigma": SIGMA},
    "estimate": {"loss": "nll", "sigma": "estimate"},
}


def _closed_form(obs, bounds):
    """The rate constant whose exponential is nearest to ``obs``."""
    found = minimize_scalar(
        lambda k: np.sum((np.exp(-k * T_OBS) - obs) ** 2),
        bounds=bounds, method="bounded", options={"xatol": 1e-12},
    )  # fmt: skip
    return float(found.x)


RIGHT = _closed_form(OBS, (0.1, 0.6))


def _fit(reactor, size, start=0.7, bounds=(0.0, None), obs=OBS, optimizer=None, **kw):
    """The fit with ``k`` in a unit that makes it ``size`` times as large; ``start`` and
    ``bounds`` are in units of the right answer's size at 1."""
    options = {"loss": "nll", "sigma": SIGMA, "priors": None, "laplace": False, **kw}
    box = {K: tuple(None if edge is None else edge * size for edge in bounds)}
    config = OptimizerConfig(use_model_bounds=False, bounds=box, **(optimizer or {}))
    return aquakin.calibrate(
        reactor, A0, obs, T_OBS / size, [K], observed_species=["A"],
        initial_params=jnp.asarray([start * RIGHT * size]), optimizer=config, **options,
    )  # fmt: skip


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("loss", list(LOSSES))
def test_the_fit_is_right_in_any_unit(shared_decay_reactor, loss, method, size):
    fit = _fit(shared_decay_reactor, size, optimizer={"method": method}, **LOSSES[loss])
    assert fit.converged and fit.n_iter > 0
    assert fit.params_named[K] / size == pytest.approx(RIGHT, rel=1e-5)


@pytest.mark.parametrize("size", [1.0, 7e8])
@pytest.mark.parametrize("start", [0.0, 1e-7, 1e-2, 5.0])
@pytest.mark.parametrize("method", METHODS)
def test_a_start_far_from_the_answer(shared_decay_reactor, method, start, size):
    """At zero, where a parameter has no size, and far below or above the answer, where
    its size is not that of the answer."""
    fit = _fit(shared_decay_reactor, size, start=start, optimizer={"method": method})
    assert fit.converged
    assert fit.params_named[K] / size == pytest.approx(RIGHT, rel=1e-4)


@pytest.mark.parametrize("size", [1.0, 7e8])
def test_a_negative_parameter(shared_decay_reactor, size):
    """``A`` grows at a negative rate constant."""
    obs = np.exp(0.1 * T_OBS) + NOISE
    fit = _fit(shared_decay_reactor, size, start=-0.7, bounds=(None, None), obs=obs)
    assert fit.converged
    assert fit.params_named[K] / size == pytest.approx(_closed_form(obs, (-0.2, 0.0)), rel=1e-5)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "bounds, side", [((0.0, 0.2), "upper"), ((0.3, None), "lower")], ids=["upper", "lower"]
)
def test_an_answer_past_a_bound_ends_on_it_exactly(shared_decay_reactor, method, bounds, side):
    """The bound itself comes back, not a rounding of it, and the fit has converged."""
    size, start = 7e8, 0.1 / RIGHT if side == "upper" else 2.0
    with pytest.warns(RuntimeWarning, match="ended on an .* bound"):
        fit = _fit(
            shared_decay_reactor, size, start=start, bounds=bounds, optimizer={"method": method}
        )
    edge = (bounds[1] if side == "upper" else bounds[0]) * size
    assert fit.at_bound == {K: side}
    assert fit.params_named[K] == pytest.approx(edge, rel=0.0 if method == "lbfgsb" else 1e-6, abs=0)


def test_the_uncertainty_is_in_the_parameters_unit(shared_decay_reactor):
    """``sigma / |d exp(-k t) / dk|``: the curvature of the closed form."""
    size = 7e8
    fit = _fit(shared_decay_reactor, size, laplace=aquakin.LaplaceConfig(method="gauss_newton"))
    slope = T_OBS * np.exp(-RIGHT * T_OBS)
    right = SIGMA / np.sqrt(np.sum(slope**2))
    assert fit.params_named_std[K] / size == pytest.approx(right, rel=1e-4)


def test_a_prior_is_weighed_in_the_parameters_unit(shared_decay_reactor):
    """The minimum of the closed form with a prior twice as far off as it is wide."""
    size, mean, std = 7e8, 0.35, 0.01
    fit = _fit(shared_decay_reactor, size, priors=PriorConfig({K: (mean * size, std * size)}))
    right = minimize_scalar(
        lambda k: (
            np.sum((np.exp(-k * T_OBS) - OBS) ** 2) / SIGMA**2 + ((k - mean) / std) ** 2
        ),
        bounds=(0.1, 0.6), method="bounded", options={"xatol": 1e-12},
    ).x  # fmt: skip
    assert abs(right / RIGHT - 1.0) > 0.05  # the prior does pull
    assert fit.params_named[K] / size == pytest.approx(right, rel=1e-5)


@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("method", METHODS)
def test_a_wmse_fit_does_not_depend_on_the_unit_of_sigma(shared_decay_reactor, method, sigma):
    """Only the ratios of a ``wmse`` fit's sigmas matter."""
    fit = _fit(shared_decay_reactor, 1.0, loss="wmse", sigma=sigma, optimizer={"method": method})
    assert fit.converged and fit.n_iter > 0
    assert fit.params_named[K] == pytest.approx(RIGHT, rel=1e-5)


def test_restarts_leave_a_poor_start_in_any_unit(shared_decay_reactor):
    """From 400 times the answer nothing is left of ``A`` at any sample, and the loss is
    flat. Restarts as wide as the parameter's logarithm would give reach the slope."""
    for size in (1.0, 7e8):
        alone = _fit(shared_decay_reactor, size, start=400.0)
        assert not alone.converged
        several = _fit(
            shared_decay_reactor, size, start=400.0, bounds=(0.01, None),
            optimizer={"n_starts": 6, "jitter": 1.5, "seed": 0},
        )  # fmt: skip
        assert several.params_named[K] / size == pytest.approx(RIGHT, rel=1e-4)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("loss", list(LOSSES))
def test_a_fit_started_at_its_minimum_has_converged(shared_decay_reactor, loss, method):
    options = {"optimizer": {"method": method}, **LOSSES[loss]}
    first = _fit(shared_decay_reactor, 1.0, **options)
    again = _fit(shared_decay_reactor, 1.0, start=first.params_named[K] / RIGHT, **options)
    assert again.converged
    assert again.params_named[K] == pytest.approx(RIGHT, rel=1e-5)


CHAIN = """
model: {name: chain, version: "1.0", description: "A to B to C"}
species:
  - {name: A, default_concentration: 1.0}
  - {name: B, default_concentration: 0.0}
  - {name: C, default_concentration: 0.0}
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - {name: r1, rate: "k1 * [A]", parameters: {k1: {value: 0.3}}, stoichiometry: {A: -1, B: 1}}
  - {name: r2, rate: "k2 * [B]", parameters: {k2: {value: 0.1}}, stoichiometry: {B: -1, C: 1}}
"""


def test_a_fit_continued_from_its_minimum_has_converged(tmp_path):
    """The second rate constant starts more than ten times away, so the search is continued in
    its new size, from the minimum, where rounding stops its line search."""
    path = tmp_path / "chain.yaml"
    path.write_text(CHAIN)
    model = aquakin.load_model_from_file(path)
    t = np.linspace(1.5, 30.0, 20)
    middle = 0.3 / (0.1 - 0.3) * (np.exp(-0.3 * t) - np.exp(-0.1 * t))
    fit = aquakin.calibrate(
        aquakin.BatchReactor(model, model.default_conditions()), model.default_concentrations(),
        middle + 0.01 * np.random.default_rng(0).standard_normal(t.size), t, ["r1.k1", "r2.k2"],
        observed_species=["B"], loss="nll", sigma=0.01, laplace=False,
        initial_params=jnp.asarray([0.030996616602100433, 1.5812147768788138]),
        optimizer=OptimizerConfig(bounds={"r1.k1": (0.0, None), "r2.k2": (0.0, None)}),
    )  # fmt: skip
    assert list(fit.params_named.values()) == pytest.approx([0.30443, 0.10079], rel=1e-4)
    assert fit.converged


@pytest.mark.parametrize("transform", ["none", "positive_log"])
@pytest.mark.parametrize("method", METHODS)
def test_a_fit_that_gained_nothing_on_a_flat_start_has_not_converged(shared_decay_reactor, method, transform):
    """At 400 times the answer ``A`` is gone at every sample, whatever ``k`` is."""
    fit = _fit(
        shared_decay_reactor, 1.0, start=400.0,
        optimizer={"method": method}, transforms={K: transform},
    )  # fmt: skip
    assert not fit.converged
    assert fit.message == "the search did not lower the loss, and did not start at a minimum of it"


def test_a_grid_point_where_nothing_is_left_to_fit_has_converged(shared_decay_reactor):
    """With no ``A`` to begin with the rate constant does nothing, which is the best that
    can be done there."""
    profile = aquakin.profile_likelihood(
        shared_decay_reactor, A0, OBS, T_OBS, [K], profile_ic="A", grid=np.array([0.0, 0.9, 1.0, 1.1]),
        observed_species=["A"], loss="nll", sigma=SIGMA, priors=None,
        optimizer=OptimizerConfig(n_starts=1),
    )  # fmt: skip
    assert all(fit.converged for fit in profile.fits)


def test_a_constant_of_ordinary_size_beside_a_large_one(zero_order_pair):
    """``B = k1 t`` and ``D = k2 t``, with k1 near 1 and k2 near 1e9, are two
    independent lines through the origin, whose slopes have a closed form."""
    model, reactor = zero_order_pair
    t = np.linspace(1.0, 5.0, 9)
    rng = np.random.default_rng(3)
    sigma = np.array([0.2, 1e7])
    obs = np.outer(t, [1.3, 1e9]) + sigma * rng.standard_normal((9, 2))
    slopes = t @ obs / (t @ t)
    fit = aquakin.calibrate(
        reactor, model.default_concentrations(), obs, t, list(model.parameters),
        observed_species=["B", "D"], loss="nll", sigma=sigma, priors=None, laplace=False,
        initial_params=jnp.asarray([1.0, 6e8]),
    )  # fmt: skip
    np.testing.assert_allclose(list(fit.params_named.values()), slopes, rtol=1e-5)


@pytest.mark.parametrize("loss", ["wmse", "nll"])
def test_the_plants_fit_is_right_in_any_unit(simple_model, loss):
    """And for ``wmse`` with a sigma a million times the data."""
    size = 7e8
    plant = Plant("batch", time_unit="s")
    plant.add_unit(CSTRUnit("tank", simple_model, 1.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", simple_model.influent({"A": 0.0}, Q=0.0), to="tank.in")
    name = f"{simple_model.name}.{K}"
    fit = plant.calibrate(
        OBS[:, None], T_OBS / size, [name], target="tank", observed_channels=["A"],
        params=plant.parameter_values({name: 0.7 * RIGHT * size}), loss=loss,
        sigma=SIGMA if loss == "nll" else 1e6, priors=None,
        y0=plant.initial_state({"tank": simple_model.default_concentrations()}),
        optimizer=OptimizerConfig(use_model_bounds=False, bounds={name: (0.0, None)}),
    )  # fmt: skip
    assert fit.converged
    assert fit.params_named[name] / size == pytest.approx(RIGHT, rel=1e-4)
