"""Gaussian-input DGSM: transform-space sampling + the Poincare-constant bound.

A DGSM screen can use the parameter's actual (prior) input distribution, not only
a uniform box: the Sobol total-index bound generalizes to ``S_j^tot <=
poincare_j * nu_j / Var(g)`` with ``poincare_j`` the Poincare constant of the
input measure -- ``(b_j-a_j)^2/pi^2`` for a uniform input, ``sigma_j^2`` for a
normal one (Sobol & Kucherenko 2010, Sec. 8; Lamboni et al. 2013, Thm 3.1). For a
positive (rate) or bounded (fraction) parameter the "normal input" lives in the
calibration-transform space, so sampling and the chain rule are taken there.
"""
import numpy as np
import pytest

from aquakin.integrate._qmc import _sobol_normal_sample
from aquakin.integrate._transforms import from_unconstrained, to_unconstrained
from aquakin.integrate.screen_inputs import (
    InputDistribution,
    draw_screen_inputs,
    transform_space_factors,
)
from aquakin.plant.sensitivity import _dgsm_aggregate


def test_sobol_normal_sample_recovers_mean_std():
    m = np.array([np.log(5.0), 0.0])
    s = np.array([0.3, 1.0])
    Z, n = _sobol_normal_sample(m, s, 2, 4096, 0)
    assert n == 4096
    # Scrambled-Sobol QMC error at n = 4096: over seeds 0-3 the sample mean is
    # within 6.6e-5 and the sample std within 4.7e-4 (relative) of the target
    # (measured; plain Monte Carlo would be ~s/sqrt(n) = 1.6e-2 for the mean).
    assert np.allclose(Z.mean(axis=0), m, rtol=0.0, atol=5e-4)
    assert np.allclose(Z.std(axis=0), s, rtol=3e-3, atol=0.0)


@pytest.mark.parametrize("kind,theta",
                         [("positive_log", 1.7), ("logit", 0.3), ("none", 2.0)])
def test_transform_roundtrip(kind, theta):
    z = to_unconstrained(theta, kind, xp=np)
    assert from_unconstrained(z, kind, xp=np) == pytest.approx(theta, abs=1e-12)


def test_poincare_reproduces_uniform_when_constant_is_uniform():
    # _dgsm_aggregate with poincare = (b-a)^2/pi^2 is identical to the uniform
    # path -- the Poincare argument is a strict generalization, not a new formula.
    rng = np.random.default_rng(0)
    N, m, k = 200, 2, 3
    grad_sq = rng.random((N, m, k))
    outputs = rng.random((N, m))
    rng2 = np.array([1.0, 4.0, 0.25])
    b_unif, *_ = _dgsm_aggregate(grad_sq, outputs, rng2)
    b_poin, *_ = _dgsm_aggregate(grad_sq, outputs, rng2, poincare=rng2 / np.pi ** 2)
    assert np.allclose(b_unif, b_poin, equal_nan=True)


def test_gaussian_dgsm_single_lognormal_input_bound_near_one():
    # One log-normal input, g = c*theta: the total-index bound is
    # exp(s^2) s^2 / (exp(s^2)-1) ~ 1 (S_tot=1 for the sole input), validating the
    # transform-space chain rule and the sigma^2 Poincare constant together.
    s = 0.3
    Z, n = _sobol_normal_sample(np.array([np.log(5.0)]), np.array([s]), 1, 8192, 0)
    theta = from_unconstrained(Z[:, 0], "positive_log", xp=np)
    c = 2.0
    g = c * theta
    dg_dz = np.full(n, c) * transform_space_factors(theta[:, None], ["positive_log"])[:, 0]
    grad_sq = (dg_dz ** 2).reshape(n, 1, 1)
    bound, *_ = _dgsm_aggregate(grad_sq, g.reshape(n, 1), rng2=None,
                                poincare=np.array([s ** 2]))
    analytic = np.exp(s ** 2) * s ** 2 / (np.exp(s ** 2) - 1.0)
    # The bound is a ratio of two QMC estimates (mean squared gradient over the
    # output variance) from n = 8192 points; over seeds 0-3 it is within 3.6e-3
    # of the closed form (measured, the largest at seed 0), hence 1e-2.
    assert float(bound[0, 0]) == pytest.approx(analytic, rel=1e-2)
    assert float(bound[0, 0]) >= 1.0           # a valid Sobol total-index upper bound


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(kind="beta"), "kind must be 'uniform' or 'normal'"),
        (dict(kind="normal"), r"InputDistribution\(kind='normal'\) requires transforms="),
        (dict(kind="normal", transforms=["log"]), "Unknown transform 'log'"),
    ],
)
def test_input_distribution_refuses(kwargs, match):
    with pytest.raises(ValueError, match=match):
        InputDistribution(**kwargs)


def test_normal_draw_refuses_misaligned_transforms():
    inputs = InputDistribution("normal", transforms=["positive_log"])
    with pytest.raises(ValueError, match="has 1 transforms for 2 screened inputs"):
        draw_screen_inputs(inputs, [0.1, 0.1], [1.0, 1.0], 8, 0)


def test_normal_draw_centres_on_the_nominal_or_the_midpoint():
    """The Gaussian's mean is the transform of the nominal value when one is
    given and the transform-space midpoint otherwise; its variance is
    ``((t(hi) - t(lo)) / 4)^2`` either way."""
    inputs = InputDistribution("normal", transforms=["positive_log", "logit"])
    lo, hi = np.array([0.05, 0.2]), np.array([0.2, 0.6])
    Z, n, poincare = draw_screen_inputs(inputs, lo, hi, 1024, 0)
    t_lo = np.array([np.log(0.05), np.log(0.2 / 0.8)])
    t_hi = np.array([np.log(0.2), np.log(0.6 / 0.4)])
    np.testing.assert_allclose(poincare, ((t_hi - t_lo) / 4.0) ** 2, rtol=1e-14)
    z = np.column_stack([np.log(Z[:, 0]), np.log(Z[:, 1] / (1.0 - Z[:, 1]))])
    # Scrambled-Sobol QMC error of the sample mean at n = 1024 is far below 1e-3.
    np.testing.assert_allclose(z.mean(axis=0), (t_lo + t_hi) / 2.0, rtol=0, atol=1e-3)
    Zn, *_ = draw_screen_inputs(inputs, lo, hi, 1024, 0, nominal=[0.15, 0.3])
    zn = np.column_stack([np.log(Zn[:, 0]), np.log(Zn[:, 1] / (1.0 - Zn[:, 1]))])
    np.testing.assert_allclose(
        zn.mean(axis=0), [np.log(0.15), np.log(0.3 / 0.7)], rtol=0, atol=1e-3
    )
