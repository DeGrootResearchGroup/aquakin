"""The uncertainty a calibration check reports for a fitted constant.

A check fits with a stated noise: the scatter of the measurements, or the reading of a
figure. Where the model misses by more than that noise, the likelihood's standard
deviations are too small, since the data do not agree with the model as closely as they
assume. They are then widened by the misfit, the usual ``sqrt(chi2 / (N - p))``. The
fitted values do not change.
"""

import numpy as np

from aquakin.integrate.calibration.laplace import _all_residuals


def misfit_factor(fit):
    """``sqrt(chi2 / (N - p))`` of a fit with a given noise: its residuals over the noise,
    ``N`` observations and ``p`` fitted constants, those on a bound left out."""
    record = fit._fit_record
    residuals = np.asarray(
        _all_residuals(record.problem, record.forward_model, None)(record.theta_map)
    )
    fitted = len(record.theta_map) - len(fit.at_bound)
    return float(np.sqrt(np.sum(residuals**2) / (fit.n_observations - fitted)))


def standard_deviations(fit):
    """Each fitted constant's standard deviation by its bare name, widened by
    :func:`misfit_factor` where that is above 1; ``nan`` for one on a bound. A fit that
    estimated its noise has the misfit in it already."""
    factor = 1.0 if fit.sigma_estimate is not None else max(1.0, misfit_factor(fit))
    return {name.split(".")[-1]: factor * float(std) for name, std in fit.params_named_std.items()}


def assert_recorded(fit, recorded):
    """``recorded`` (bare name -> ``(value, standard deviation)``) holds what the fit
    gives: the values within 2 % and the standard deviations within 25 %, which their
    rounding needs. Other keys and a deviation of ``None`` (on a bound) are skipped."""
    values = {name.split(".")[-1]: float(v) for name, v in fit.params_named.items()}
    deviations = standard_deviations(fit)
    for name in values.keys() & recorded.keys():
        value, deviation = recorded[name]
        assert abs(values[name] / value - 1.0) < 0.02, (name, values[name])
        if deviation is not None:
            assert abs(deviations[name] / deviation - 1.0) < 0.25, (name, deviations[name])
