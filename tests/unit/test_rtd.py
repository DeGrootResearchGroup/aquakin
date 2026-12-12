"""Unit tests for RTD analytics."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.utils import rtd


def test_cstr_moments():
    """For an ideal CSTR, E(t) = (1/tau) * exp(-t/tau).

    Mean should equal tau, variance tau^2, Morrill ~= 21.85. At 1000 samples
    per tau over 20 tau, the trapezoidal moments and the interpolated
    percentiles are within 1.1e-6 of the closed forms (measured), so ``rel=1e-5``.
    """
    tau = 100.0
    t = jnp.linspace(0.0, 20.0 * tau, 20_000)
    C = jnp.exp(-t / tau)  # un-normalised tracer; E_curve normalises

    mean = float(rtd.mean_residence_time(t, C))
    var = float(rtd.variance(t, C))
    morrill = float(rtd.morrill_index(t, C))

    assert mean == pytest.approx(tau, rel=1e-5)
    assert var == pytest.approx(tau**2, rel=1e-5)
    assert morrill == pytest.approx(np.log(0.1) / np.log(0.9), rel=1e-5)


def test_pfr_morrill_near_one():
    """A narrow Gaussian impulse approximates plug flow; Morrill -> 1.

    For a Gaussian E(t) the percentiles are exact, t_q = tau + z_q sigma with
    z_0.9 = 1.2815516, so Morrill = (tau + z sigma) / (tau - z sigma) = 1.02596.
    At 50 samples per sigma the interpolated value is within 2.1e-6 of it
    (measured), so ``rel=1e-5``.
    """
    tau = 100.0
    sigma = 1.0
    t = jnp.linspace(0.0, 200.0, 10_000)
    C = jnp.exp(-0.5 * ((t - tau) / sigma) ** 2)
    morrill = float(rtd.morrill_index(t, C))
    z90 = 1.2815515655446004  # standard normal 0.9 quantile
    assert morrill == pytest.approx((tau + z90 * sigma) / (tau - z90 * sigma), rel=1e-5)


def test_F_curve_bounds_and_monotonic():
    tau = 50.0
    t = jnp.linspace(0.0, 500.0, 1000)
    C = jnp.exp(-t / tau)
    F = rtd.F_curve(t, C)
    assert float(F[0]) == 0.0
    assert float(F[-1]) == pytest.approx(1.0, abs=1e-3)
    assert jnp.all(jnp.diff(F) >= -1e-12)


def test_E_curve_integrates_to_one():
    t = jnp.linspace(0.0, 200.0, 5000)
    C = jnp.exp(-(t - 50.0) ** 2 / (2 * 10.0**2))
    E = rtd.E_curve(t, C)
    integral = float(jnp.trapezoid(E, t))
    assert integral == pytest.approx(1.0, rel=1e-6)


def test_percentile_time_invalid_q():
    t = jnp.linspace(0.0, 10.0, 11)
    C = jnp.ones_like(t)
    with pytest.raises(ValueError, match=r"q must be in \[0, 1\]"):
        rtd.percentile_time(t, C, q=1.5)


def test_mismatched_lengths_rejected():
    t = jnp.linspace(0.0, 10.0, 11)
    C = jnp.ones(10)
    with pytest.raises(ValueError, match="same length"):
        rtd.E_curve(t, C)


def test_percentile_time_truncated_tail_warns():
    """A tracer impulse cut off before it washes out must warn: E_curve
    normalises the partial area to 1 and biases the percentile times (and
    Morrill) low, so the truncation is flagged rather than passing silently."""
    tau = 100.0
    # Window ends at t=120 (~1.2 tau): C[-1] = exp(-1.2) ~= 0.30 of the peak,
    # i.e. clearly not washed out.
    t = jnp.linspace(0.0, 120.0, 2000)
    C = jnp.exp(-t / tau)
    with pytest.warns(UserWarning, match="truncated"):
        rtd.percentile_time(t, C, q=0.9)
    # The Morrill index (which uses t90) therefore also warns.
    with pytest.warns(UserWarning, match="truncated"):
        rtd.morrill_index(t, C)


def test_morrill_index_warns_only_once():
    """morrill_index calls percentile_time twice (t90, t10); a truncated
    response must warn exactly once, not once per inner call."""
    t = jnp.linspace(0.0, 120.0, 2000)
    C = jnp.exp(-t / 100.0)  # not washed out at 1.2 tau
    import warnings as _w

    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        rtd.morrill_index(t, C)
    truncation = [w for w in caught if "truncated" in str(w.message)]
    assert len(truncation) == 1


def test_non_1d_inputs_rejected():
    # _ensure_1d rejects a 2-D t/C array before any analysis runs.
    t = jnp.zeros((3, 2))
    C = jnp.zeros((3, 2))
    with pytest.raises(ValueError, match="must be 1-D"):
        rtd.E_curve(t, C)


def test_non_positive_integral_rejected():
    # An all-zero tracer response integrates to 0, which E_curve cannot normalise.
    t = jnp.linspace(0.0, 10.0, 11)
    C = jnp.zeros_like(t)
    with pytest.raises(ValueError, match="positive integral"):
        rtd.E_curve(t, C)


def test_percentile_time_full_washout_no_warning():
    """A fully washed-out response (tail at baseline) resolves percentiles with
    no truncation warning."""
    tau = 50.0
    t = jnp.linspace(0.0, 1000.0, 5000)   # ~20 tau: C[-1] ~= exp(-20) ~ 0
    C = jnp.exp(-t / tau)
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")          # any warning fails the test
        assert float(rtd.percentile_time(t, C, q=0.9)) > 0.0
        assert float(rtd.percentile_time(t, C, q=1.0)) == pytest.approx(
            float(t[-1]), rel=1e-6
        )


def test_percentile_time_with_dead_time():
    """A discrete impulse arriving after a dead time is plug flow: t10 and t90
    sit at the arrival, not interpolated back across the leading F = 0 stretch."""
    t = np.linspace(0.0, 10.0, 101)
    C = np.zeros_like(t)
    C[50] = 1.0  # impulse at t = 5
    # F jumps 0 -> 0.5 -> 1 over t = 4.9, 5.0, 5.1 (trapezoidal integral).
    assert float(rtd.percentile_time(t, C, 0.1)) == pytest.approx(4.92, abs=1e-9)
    assert float(rtd.percentile_time(t, C, 0.9)) == pytest.approx(5.08, abs=1e-9)
    assert float(rtd.morrill_index(t, C)) == pytest.approx(5.08 / 4.92, rel=1e-9)


def test_percentile_time_dead_time_gaussian():
    """A narrow pulse after a long dead time: t10 is near tau - 1.28 sigma.

    The grid step (0.1) is half of sigma, so the trapezoidal F and its linear
    interpolation are coarse: the result is 0.0123 below the exact Gaussian
    percentile (measured). ``abs=0.015`` holds that discretization error and
    would still catch t10 being pulled back across the leading F = 0 stretch.
    """
    t = jnp.linspace(0.0, 10.0, 101)
    C = jnp.exp(-0.5 * ((t - 5.0) / 0.2) ** 2)
    z90 = 1.2815515655446004  # standard normal 0.9 quantile (t10 = tau - z sigma)
    assert float(rtd.percentile_time(t, C, 0.1)) == pytest.approx(5.0 - z90 * 0.2, abs=0.015)


def _plug_flow_pulse():
    """All of the tracer in one sample: zero spread at this sampling."""
    t = jnp.linspace(0.0, 10.0, 101)
    return t, jnp.zeros_like(t).at[50].set(1.0)


def test_fit_tanks_in_series_refuses_a_response_with_no_spread():
    """``1 / variance`` raised a bare ``ZeroDivisionError`` (#1344)."""
    t, C = _plug_flow_pulse()
    with pytest.raises(ValueError, match=r"has no spread .*no finite number of tanks"):
        rtd.fit_tanks_in_series(t, C)


def test_fit_dispersion_refuses_a_response_it_would_answer_with_its_search_bound():
    """It returned its lower search bound, 1e-8, without comment (#1344)."""
    t, C = _plug_flow_pulse()
    with pytest.raises(ValueError, match="has no spread"):
        rtd.fit_dispersion(t, C)
    # Spread, but narrower than the search covers: a two-sample pulse a hair
    # wide relative to its mean time.
    t = jnp.asarray([0.0, 1.0e5, 1.0e5 + 1.0e-3, 2.0e5])
    C = jnp.asarray([0.0, 1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="narrower than a dispersion number of 1e-8"):
        rtd.fit_dispersion(t, C)
