"""A fit of two rate constants the data see only as a product (#2080): neither is
known, however different their sizes, in the fit, its intervals and the saved fit."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

_MODEL = """\
model: {name: product, version: "1.0", description: "A decays at p I.", references: []}
species:
  - {name: A, units: g/m3, default_concentration: 10.0}
  - {name: B, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: r
    rate: "p * I * [A]"
    parameters:
      p: {value: 0.001, units: "1/d"}
      I: {value: 100.0, units: "1/d"}
    stoichiometry: {A: -1, B: 1}
"""
FREE = ["r.p", "r.I"]
T_OBS = jnp.linspace(1.0, 10.0, 8)


@pytest.fixture(scope="module")
def reactor(tmp_path_factory):
    path = tmp_path_factory.mktemp("product") / "product.yaml"
    path.write_text(_MODEL)
    model = aquakin.load_model_from_file(path)
    return aquakin.BatchReactor(model, model.default_conditions())


@pytest.mark.parametrize("observed", [["A"], ["A", "B"]], ids=["one output", "two outputs"])
def test_neither_factor_of_a_product_is_known(reactor, observed, tmp_path):
    """p = 0.001 and I = 100 give the curve of 0.1 and 1. The product keeps its own
    uncertainty in the draws, and a saved fit has the same degrees of freedom."""
    a = 10.0 * np.exp(-0.1 * np.asarray(T_OBS))
    y = np.stack([a, 10.0 - a], axis=1)[:, : len(observed)]
    y = y + 0.1 * np.random.default_rng(2).standard_normal(y.shape)
    with pytest.warns(RuntimeWarning, match=r"\['r.p', 'r.I'\]"):
        fit = aquakin.calibrate(
            reactor,
            jnp.asarray([10.0, 0.0]),
            y,
            T_OBS,
            FREE,
            observed_species=observed,
            loss="nll",
            sigma="estimate",
            optimizer=aquakin.OptimizerConfig(
                method="gauss_newton", bounds={"r.p": (2e-4, 5e-3), "r.I": (20.0, 500.0)}
            ),
            laplace=aquakin.LaplaceConfig(method="gauss_newton"),
        )
    assert fit.params_named_std == {"r.p": np.inf, "r.I": np.inf}
    assert all(np.isinf(fit.intervals()[n]).all() for n in FREE)
    assert np.isnan(list(fit.degrees_of_freedom.values())).all()

    fit.save(tmp_path / "fit")
    loaded = aquakin.load_calibration(tmp_path / "fit")
    for before, after in (
        (fit._noise_information.variances()[1], loaded._noise_information.variances()[1]),
        (fit._noise_information.values, loaded._noise_information.values),
    ):
        np.testing.assert_allclose(after, before, rtol=1e-12)
    np.testing.assert_allclose(loaded.posterior_cov, fit.posterior_cov, rtol=1e-12)
    # Both factors move by the same fraction along what the data do determine.
    sd = np.sqrt(np.diag(np.asarray(fit.posterior_cov))) / list(fit.params_named.values())
    assert sd[0] == pytest.approx(sd[1], rel=1e-6)
