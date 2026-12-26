"""Which quantities a combination the data do not determine makes infinite must not
depend on the units, or the sizes, of the untransformed ones (#2080).

Each case is a decay ``c exp(-r t)`` whose rate ``r`` is a product or a sum of two
parameters: only ``r`` and ``c`` are determined, so both parameters have an infinite
standard deviation and ``c`` keeps the one it has beside ``r`` alone."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.calibration.laplace import _laplace_covariance
from aquakin.integrate.calibration.noise import NoiseInformation

T = jnp.linspace(0.1, 3.0, 20)
SIGMA = 0.05
SIZES = [1.0, 1e-3, 1e-6, 1e4, 1e9]


def _information(rate, values, transforms):
    """The Fisher information of ``c`` and the two parameters of ``rate``."""
    return aquakin.fisher_information_from_fn(
        lambda p: p[0] * jnp.exp(-rate(p[1], p[2]) * T),
        jnp.asarray([2.0, *values]),
        names=["c", "a", "b"],
        sigma=SIGMA,
        transforms=["none", *transforms],
    )


def _std_beside_the_rate_alone(rate):
    J = np.stack([np.exp(-rate * T), -2.0 * T * np.exp(-rate * T)], axis=1) / SIGMA
    return float(np.sqrt(np.linalg.inv(J.T @ J)[0, 0]))


def _check(fim, rate, bound):
    rep = aquakin.identifiability(fim, bound=bound)
    assert np.isinf(rep.std["a"]) and np.isinf(rep.std["b"])
    assert rep.std["c"] == pytest.approx(_std_beside_the_rate_alone(rate), rel=1e-6)
    # Moving along the combination, the two are perfectly correlated, c with neither.
    assert abs(rep.correlation[1, 2]) == pytest.approx(1.0, abs=1e-2)
    np.testing.assert_allclose(rep.correlation[0, 1:], 0.0, atol=1e-2)


@pytest.mark.parametrize("bound", ["conditional", "full"])
@pytest.mark.parametrize(
    "transforms",
    [("none", "none"), ("positive_log", "none"), ("none", "positive_log"), ("positive_log",) * 2],
    ids="-".join,
)
@pytest.mark.parametrize("size", SIZES)
def test_a_product_whatever_the_sizes_and_transforms(size, transforms, bound):
    fim = _information(lambda a, b: a * b, (size, 0.5 / size), transforms)
    _check(fim, 0.5, bound)


@pytest.mark.parametrize("bound", ["conditional", "full"])
@pytest.mark.parametrize(
    "transforms", [("none", "none"), ("positive_log", "none"), ("none", "positive_log")], ids="-".join
)
@pytest.mark.parametrize("part", [0.5, 1e-2, 1e-4, 1e-7])
def test_a_sum_whatever_the_parts(part, transforms, bound):
    """Nothing keeps the small part small, so the large one is not known either."""
    fim = _information(lambda a, b: a + b, (part, 0.5), transforms)
    _check(fim, part + 0.5, bound)


@pytest.mark.parametrize("unit", SIZES)
def test_a_sum_of_parts_in_different_units(unit):
    """``a`` stated in a unit ``unit`` times smaller: the same model."""
    fim = _information(lambda a, b: a / unit + b, (1e-4 * unit, 0.5), ("none", "none"))
    _check(fim, 0.5001, "conditional")


def test_a_sum_in_log_coordinates_holds_the_part_the_other_cannot_move():
    """There ``b`` moves by 1e-4 of itself while ``a`` changes e-fold, so it is
    known unless ``a`` changes by orders of magnitude; ``a`` is not known at all."""
    fim = _information(lambda a, b: a + b, (1e-4, 0.5), ("positive_log",) * 2)
    rep = aquakin.identifiability(fim)
    assert np.isinf(rep.std["a"])
    J = np.stack([np.exp(-0.5001 * T), -2.0 * T * 0.5 * np.exp(-0.5001 * T)], axis=1) / SIGMA
    assert rep.relative_std["b"] == pytest.approx(np.sqrt(np.linalg.inv(J.T @ J)[1, 1]), rel=1e-3)


def test_a_value_of_zero_has_no_size():
    """A sum with a part of exactly 0 is as undetermined as any other."""
    fim = _information(lambda a, b: a + b, (0.0, 0.5), ("none", "none"))
    rep = aquakin.identifiability(fim)
    assert np.isinf(rep.std["a"]) and np.isinf(rep.std["b"])


@pytest.mark.parametrize("size", SIZES)
def test_the_laplace_covariance_and_the_noise_correction_agree(size):
    """The two inverses a fit with an estimated noise takes attribute the
    undetermined product to the same parameters."""
    fim = _information(lambda a, b: a * b, (size, 0.5 / size), ("none", "none"))
    values = np.array([2.0, size, 0.5 / size])
    _cov, std = _laplace_covariance(fim.matrix, 0.0, values)
    info = NoiseInformation(
        np.array([18.0]), fim.matrix[None], np.zeros((3, 3)), np.zeros(3, dtype=bool), values
    )
    np.testing.assert_allclose(np.sqrt(info.variances()[1]), std, rtol=1e-9)
    assert np.isinf(std).tolist() == [False, True, True]
    assert np.isnan(info.degrees_of_freedom()).tolist() == [False, True, True]
