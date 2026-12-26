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
from aquakin import OptimizerConfig
from aquakin.integrate.calibration import multistart
from aquakin.plant import Plant
from aquakin.plant.cstr import CSTRUnit

K = "A_to_B.k"
T_OBS = np.linspace(0.5, 10.0, 12)
SIGMA = 0.02
OBS = np.exp(-0.25 * T_OBS) + SIGMA * np.random.default_rng(1).standard_normal(T_OBS.size)
RIGHT = minimize_scalar(
    lambda k: np.sum((np.exp(-k * T_OBS) - OBS) ** 2),
    bounds=(0.1, 0.6), method="bounded", options={"xatol": 1e-12},
).x  # fmt: skip
RIGHT = float(RIGHT)
A0 = jnp.asarray([1.0, 0.0])
LOSSES = {
    "mse": {"loss": "mse", "sigma": None},
    "wmse": {"loss": "wmse", "sigma": SIGMA},
    "nll": {"loss": "nll", "sigma": SIGMA},
    "estimate": {"loss": "nll", "sigma": "estimate"},
}


def _fit(reactor, size, start=0.7, method="lbfgsb", **kw):
    """The fit with ``k`` in a unit that makes it ``size`` times as large."""
    options = {"loss": "nll", "sigma": SIGMA, "priors": None, "laplace": False, **kw}
    optimizer = OptimizerConfig(method=method, use_model_bounds=False, bounds={K: (0.0, None)})
    return aquakin.calibrate(
        reactor, A0, OBS, T_OBS / size, [K], observed_species=["A"],
        initial_params=jnp.asarray([start * RIGHT * size]), optimizer=optimizer, **options,
    )  # fmt: skip


@pytest.mark.parametrize("size", [1e-9, 1e9])
@pytest.mark.parametrize("method", ["lbfgsb", "gauss_newton"])
@pytest.mark.parametrize("loss", list(LOSSES))
def test_the_fit_is_right_in_any_unit(shared_decay_reactor, loss, method, size):
    fit = _fit(shared_decay_reactor, size, method=method, **LOSSES[loss])
    assert fit.converged
    assert fit.params_named[K] / size == pytest.approx(RIGHT, rel=1e-5)


@pytest.mark.parametrize("start", [1e-7, 1e-2, 5.0])
def test_a_start_far_from_the_answer(shared_decay_reactor, start):
    """5 times too large at 1e9; a hundred, and ten million, times too small at an
    ordinary size, where a step of the start's own size does not change the loss and
    the run in the parameter's own unit takes over."""
    size = 1e9 if start > 1.0 else 1.0
    fit = _fit(shared_decay_reactor, size, start=start)
    assert fit.converged
    assert fit.params_named[K] / size == pytest.approx(RIGHT, rel=1e-4)


def test_a_fit_started_at_its_optimum_stays_there(shared_decay_reactor):
    fit = _fit(shared_decay_reactor, 1e9, start=1.0)
    assert fit.converged
    assert fit.params_named[K] / 1e9 == pytest.approx(RIGHT, rel=1e-6)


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


def test_the_plants_fit_is_right_at_a_large_constant(simple_model):
    size = 1e9
    plant = Plant("batch", time_unit="s")
    plant.add_unit(
        CSTRUnit(name="tank", model=simple_model, volume=1.0, input_port_names=["in"], conditions={"T": 293.15})
    )
    plant.add_influent("feed", simple_model.influent({"A": 0.0}, Q=0.0), to="tank.in")
    name = f"{simple_model.name}.{K}"
    fit = plant.calibrate(
        OBS[:, None], T_OBS / size, [name], target="tank", observed_channels=["A"],
        params=plant.parameter_values({name: 0.7 * RIGHT * size}), loss="nll", sigma=SIGMA, priors=None,
        y0=plant.initial_state({"tank": simple_model.default_concentrations()}),
        optimizer=OptimizerConfig(use_model_bounds=False, bounds={name: (0.0, None)}),
    )  # fmt: skip
    assert fit.converged
    assert fit.params_named[name] / size == pytest.approx(RIGHT, rel=1e-4)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("size", [1e-9, 1e9])
def test_the_deprecated_fit_is_right_in_any_unit(tmp_path, size):
    path = tmp_path / "decay.yaml"
    path.write_text(f"""
model: {{name: decay, version: "1.0", description: d, references: []}}
species:
  - {{name: A, units: mol/L, default_concentration: 1.0}}
  - {{name: B, units: mol/L, default_concentration: 0.0}}
parameters:
  k: {{value: {0.7 * RIGHT * size!r}, units: "1/s", bounds: [0.0, {20.0 * size!r}]}}
reactions:
  - {{name: r, rate: "k * [A]", stoichiometry: {{A: -1, B: 1}}}}
""")
    model = aquakin.load_model_from_file(path)
    reactor = aquakin.BatchReactor(model, model.default_conditions())
    fit = aquakin.fit(reactor, A0, OBS, T_OBS / size, ["k"], observed_species=["A"])
    assert fit.params_named["k"] / size == pytest.approx(RIGHT, rel=1e-5)


def test_only_an_untransformed_coordinate_far_from_1_is_scaled():
    """By a power of 2, so that the start and the bounds come back exactly; a fit
    with none is run in the coordinates it has."""
    x = np.array([5e9, 5e9, 3e-7, 0.0, 1e-3, 1e3, -4e4])
    raw = np.array([True, False, True, True, True, True, True])
    scale = multistart._coordinate_scale(raw, x)
    np.testing.assert_array_equal(scale, [2.0**32, 1, 2.0**-22, 1, 1, 1, 2.0**15])
    np.testing.assert_array_equal(x / scale * scale, x)
    np.testing.assert_array_equal(multistart._coordinate_scale(None, x), np.ones(7))


def test_a_second_run_whose_solve_fails_keeps_the_first(shared_decay_reactor, monkeypatch):
    """From the optimum the scaled run gains nothing, so the parameter's own unit is
    tried too; a solve that fails there is not a failed fit, and another error is
    not hidden."""
    run = multistart._run_scaled

    def _fails(error):
        def _run(cfg, bundle, opt_bounds, tick, x_start, scale):
            if np.all(scale == 1.0):
                raise error
            return run(cfg, bundle, opt_bounds, tick, x_start, scale)

        return _run

    monkeypatch.setattr(multistart, "_run_scaled", _fails(RuntimeError("Callback error: no solve")))
    fit = _fit(shared_decay_reactor, 1e9, start=1.0)
    assert fit.params_named[K] / 1e9 == pytest.approx(RIGHT, rel=1e-6)
    monkeypatch.setattr(multistart, "_run_scaled", _fails(TypeError("a bug")))
    with pytest.raises(TypeError, match="a bug"):
        _fit(shared_decay_reactor, 1e9, start=1.0)
