"""The null test on an information matrix is taken on the matrix scaled to unit
diagonal (#1319), in every consumer: the Laplace covariance, the Fisher
covariance, the design criteria and the identifiability report. Hand-built
matrices with closed-form inverses, no solves.

The case of the issue: two independent parameters whose standard deviations
differ by 1e9, so the raw information is ``diag(a, b)`` with ``b / a = 1e-18``.
Nothing about it is singular: rescaling the second parameter by 1e9 gives
``diag(a, b * 1e18)``. Before the fix every consumer called it null.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.calibration.laplace import _laplace_covariance
from aquakin.integrate.experiment_design import _criterion
from aquakin.integrate.fisher import FisherInformation

A, B = 2.5e3, 2.5e-15
F_DIAG = np.diag([A, B])
SD = np.array([A**-0.5, B**-0.5])  # the exact Cramer-Rao std
NAMES = ["k1", "k2"]


def _fim(F):
    return FisherInformation(
        matrix=F,
        names=NAMES,
        transforms=["none", "none"],
        values={"k1": 1.3, "k2": 1.0e9},
        jacobian=np.zeros((1, 2)),
    )


def test_laplace_covariance_of_badly_scaled_independent_parameters():
    """Both stds are the closed form ``1/sqrt(F_ii)``; neither is inf."""
    cov, std = _laplace_covariance(F_DIAG, 0.0)
    np.testing.assert_allclose(std, SD, rtol=1e-12)
    np.testing.assert_allclose(cov, np.diag(SD**2), rtol=1e-12, atol=0)


def test_laplace_ridge_is_relative_to_each_parameters_curvature():
    """The covariance is ``inv(H + ridge diag(H))``: the ridge shrinks every
    std by the same factor ``1/sqrt(1 + ridge)``, whatever its unit (#1327),
    instead of capping a large variance near ``1 / ridge``."""
    ridge = 1e-6
    _cov, std = _laplace_covariance(F_DIAG, ridge)
    np.testing.assert_allclose(std, SD / np.sqrt(1.0 + ridge), rtol=1e-12)
    H = np.array([[4.0, 1.5], [1.5, 1.0]]) * np.outer([1.0, 1e-8], [1.0, 1e-8])
    cov, _std = _laplace_covariance(H, 0.1)
    np.testing.assert_allclose(cov, np.linalg.inv(H + 0.1 * np.diag(np.diag(H))), rtol=1e-10)


def test_laplace_covariance_still_finds_a_null_direction_after_rescaling():
    """A genuinely dependent pair (sensitivity columns ``c`` and ``2c``) is
    null and both get an infinite std, while an independent third parameter
    keeps its closed-form std ``1/3``."""
    J = np.array([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 3.0]])
    _cov, std = _laplace_covariance(J.T @ J, 0.0)
    assert np.isinf(std[0]) and np.isinf(std[1])
    assert std[2] == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_null_direction_loadings_are_read_in_the_fitted_coordinates():
    """With the second column ``1e-9`` times the first, the null test (on the
    unit-diagonal matrix) still finds the dependence, and mapped back to the
    fitted coordinates the null direction is ``(1e-9, -1) / |.|``: it moves the
    second parameter alone. So only that one is involved (std inf); the first
    keeps its std with the null combination held fixed, ``1/|c| = 1/sqrt(5)``.
    On the unit-diagonal axes the same direction reads ``(1, -1) / sqrt(2)``,
    which would count a parameter moved by 1e-9 as fully involved."""
    J = np.array([[1.0, 1.0e-9, 0.0], [2.0, 2.0e-9, 0.0], [0.0, 0.0, 3.0]])
    _cov, std = _laplace_covariance(J.T @ J, 0.0)
    assert np.isinf(std[1])
    assert std[0] == pytest.approx(5.0**-0.5, rel=1e-8)
    assert std[2] == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_fisher_covariance_of_badly_scaled_independent_parameters():
    fim = _fim(F_DIAG)
    np.testing.assert_allclose(fim.covariance(), np.diag(SD**2), rtol=1e-12, atol=0)
    std = fim.std()
    assert std["k1"] == pytest.approx(SD[0], rel=1e-12)
    assert std["k2"] == pytest.approx(SD[1], rel=1e-12)


def test_fisher_covariance_raises_on_a_parameter_without_information():
    """A zero diagonal entry is no information at all: singular, whatever the
    scale of the rest."""
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        _fim(np.diag([A, 0.0])).covariance()


@pytest.mark.parametrize(
    "criterion, expected",
    [
        ("D", np.log(A) + np.log(B)),
        ("A", 1.0 / A + 1.0 / B),
        ("E", B),
        ("modified_E", A / B),
    ],
)
def test_design_criteria_of_badly_scaled_independent_parameters(criterion, expected):
    assert aquakin.design_criterion(F_DIAG, criterion) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_design_criterion_gradient_at_repeated_scaled_eigenvalues(criterion):
    """A diagonal information scales to the identity, whose eigenvalues all
    coincide; D and A are still differentiated correctly there (closed forms
    ``d log det F / dF = F^{-1}`` and ``d tr F^{-1} / dF = -F^{-2}`` along
    ``dF = diag(1, 2)``)."""
    F = jnp.diag(jnp.asarray([3.0, 5.0]))
    dF = jnp.diag(jnp.asarray([1.0, 2.0]))
    _v, dv = jax.jvp(lambda f: _criterion(f, criterion), (F,), (dF,))
    expected = 1 / 3 + 2 / 5 if criterion == "D" else -(1 / 9 + 2 / 25)
    assert float(dv) == pytest.approx(expected, rel=1e-12)


def test_design_criterion_singular_with_a_genuine_null_direction():
    J = np.array([[1.0, 1.0e-9], [2.0, 2.0e-9]])
    assert aquakin.design_criterion(J.T @ J, "D") == -np.inf
    assert aquakin.design_criterion(J.T @ J, "E") == 0.0


def test_identifiability_of_badly_scaled_independent_parameters():
    """Neither parameter is flagged, the stds are the closed form, and the
    eigen-directions are those of the unit-diagonal matrix (the identity here:
    eigenvalues 1)."""
    rep = aquakin.identifiability(F_DIAG, names=NAMES, values={"k1": 1.3, "k2": 1.0e9})
    assert rep.unidentifiable == []
    assert rep.std["k1"] == pytest.approx(SD[0], rel=1e-12)
    assert rep.std["k2"] == pytest.approx(SD[1], rel=1e-12)
    np.testing.assert_allclose(rep.eigenvalues, [1.0, 1.0], rtol=1e-12)
    np.testing.assert_allclose(rep.correlation, np.eye(2), atol=1e-12)


def test_identifiability_unit_free_relative_eigenvalue():
    """The relative eigenvalue of a correlated pair is ``(1 - |c|) / (1 + |c|)``
    for its correlation ``c``, unchanged when one parameter is rescaled."""
    F = np.array([[4.0, 1.5], [1.5, 1.0]])
    c = 1.5 / 2.0
    for scale in (1.0, 1e-9):
        D = np.diag([1.0, scale])
        rep = aquakin.identifiability(D @ F @ D, names=NAMES)
        rel = rep.directions[0].relative_eigenvalue
        assert rel == pytest.approx((1 - c) / (1 + c), rel=1e-10)
