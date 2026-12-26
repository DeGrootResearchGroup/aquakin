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
from aquakin.integrate.experiment_design import _criterion, _ranked_scores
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


# ---------- a subset beside nuisances the data do not determine (#2079) ----------

_TIMES = np.linspace(0.2, 3.0, 6)
_SCORED = np.stack([_TIMES * np.exp(-_TIMES), np.exp(-0.5 * _TIMES)], axis=1)
_NUISANCE = np.exp(-_TIMES)
_UNDETERMINED = {
    "one unseen": np.zeros((6, 1)),
    "one unseen beside one seen": np.stack([_NUISANCE, 0.0 * _TIMES], axis=1),
    "a confounded pair, ratio 1": np.stack([_NUISANCE, _NUISANCE], axis=1),
    "a confounded pair, ratio 0.1": np.stack([_NUISANCE, 0.1 * _NUISANCE], axis=1),
    "a confounded pair, ratio 1e9": np.stack([_NUISANCE, 1e9 * _NUISANCE], axis=1),
    "three confounded": np.stack([_NUISANCE, _TIMES, _NUISANCE - 3.0 * _TIMES], axis=1),
}


def _information_left(scored, nuisance):
    """The information on the scored columns once the nuisance ones are fitted
    too: what is left of them after projecting out the nuisances' span."""
    u, sv, _vt = np.linalg.svd(nuisance / (np.linalg.norm(nuisance, axis=0) + 1e-300))
    span = u[:, : int(np.sum(sv > 1e-8))]
    left = scored - span @ (span.T @ scored)
    return left.T @ left


@pytest.mark.parametrize("criterion", ["D", "A", "E", "modified_E"])
@pytest.mark.parametrize("nuisance", list(_UNDETERMINED.values()), ids=list(_UNDETERMINED))
def test_a_subset_is_scored_beside_nuisances_the_data_do_not_determine(nuisance, criterion):
    """A nuisance no observation sees takes nothing from the subset, and a
    confounded pair takes what one of the two does."""
    J = np.concatenate([_SCORED, nuisance], axis=1)
    names = [f"q{i}" for i in range(J.shape[1])]
    w = np.linalg.eigvalsh(_information_left(_SCORED, nuisance))
    expected = {
        "D": np.sum(np.log(w)),
        "A": np.sum(1.0 / w),
        "E": w[0],
        "modified_E": w[-1] / w[0],
    }[criterion]
    got = aquakin.design_criterion(J.T @ J, criterion, subset=["q0", "q1"], names=names)
    assert got == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("ratio", [2.0, 0.1, 0.3, 7.0])
def test_a_subset_confounded_with_a_nuisance_is_singular(ratio):
    """The scored quantity's column is a multiple of the nuisance's: nothing is
    left of it but the round-off of the subtraction, which is no information."""
    J = np.stack([ratio * _NUISANCE, _NUISANCE, 0.0 * _TIMES], axis=1)
    kw = dict(subset=["scored"], names=["scored", "seen", "unseen"])
    assert aquakin.design_criterion(J.T @ J, "D", **kw) == -np.inf
    assert aquakin.design_criterion(J.T @ J, "A", **kw) == np.inf
    assert aquakin.design_criterion(J.T @ J, "E", **kw) == 0.0


@pytest.mark.parametrize("unit", [1.0, 1e-9, 1e6])
@pytest.mark.parametrize("left, determined", [(1e-8, True), (1e-9, True), (1e-12, False)])
def test_a_weakly_separate_quantity_keeps_its_score_in_any_unit(left, determined, unit):
    """A scored column all but ``left`` of whose information is shared with the
    nuisance is scored on what is left down to 1e-10, whatever its unit."""
    shared, own = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    scored = unit * (np.sqrt(1.0 - left) * shared + np.sqrt(left) * own)
    J = np.stack([scored, shared], axis=1)
    got = aquakin.design_criterion(J.T @ J, "D", subset=["s"], names=["s", "n"])
    assert got == (pytest.approx(np.log(left * unit**2), rel=1e-6) if determined else -np.inf)


@pytest.mark.parametrize("ratio", [0.0, 1.0, 3.0])
def test_the_subset_criterion_is_differentiated_beside_an_undetermined_nuisance(ratio):
    """Along a change of the sampling times the confounded pair's undetermined
    combination turns; the derivative is that of the closed form."""

    def scored(x, xp):
        t = _TIMES * (1.0 + x)
        return xp.stack([t * xp.exp(-t)], axis=1)

    def nuisance(x, xp):
        t = _TIMES * (1.0 + x)
        return xp.stack([xp.exp(-t), ratio * (1.0 + x) * xp.exp(-t)], axis=1)

    def value(x):
        J = jnp.concatenate([scored(x, jnp), nuisance(x, jnp)], axis=1)
        return _criterion(J.T @ J, "D", jnp.asarray([0]), jnp.asarray([1, 2]))

    def closed(x):
        return np.log(_information_left(scored(x, np), nuisance(x, np))[0, 0])

    h = 1e-5
    expected = (closed(h) - closed(-h)) / (2.0 * h)
    assert float(jax.jacfwd(value)(0.0)) == pytest.approx(expected, rel=1e-7)
    assert float(jax.grad(value)(0.0)) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("criterion, order", [("D", [2, 0, 3, 1]), ("A", [3, 0, 2, 1])])
def test_a_nan_score_goes_last_and_misplaces_no_other(criterion, order):
    """NaN compares as neither better nor worse, so a plain sort holding one
    misplaces the scores that are right."""
    ranked = _ranked_scores([2.0, np.nan, 3.0, 1.0], 1.0, criterion)
    assert [c.index for c in ranked] == order
