"""Whether anything a fit observes responds to what it fits.

A fit of data that no fitted quantity can move (a growth rate to an inert
species, a digester's gas read from its liquid effluent) has a gradient of
exactly zero, so the optimizer stops at its start and reports success.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.integrate.calibration.loss import _data_term
from aquakin.integrate.calibration.objective import _add_prior_term
from aquakin.integrate.calibration.problem import _predict

if TYPE_CHECKING:
    from aquakin.integrate.calibration.problem import _CalibrationProblem

#: The rounding left, relative to a prior's gradient, once that gradient is
#: taken out of the objective's.
_PRIOR_ROUNDING = 1e-12


def _data_gradient_is_zero(problem: _CalibrationProblem, theta, gradient) -> bool:
    """Whether the data's part of the objective's ``gradient`` at ``theta`` is zero."""

    def prior(theta):
        rates, pools = theta[: problem.n_rate], theta[problem.n_rate :]
        physical = problem.physical_from_theta(rates)
        return jnp.asarray(
            _add_prior_term(problem, 0.0, physical, pools, problem.ic_center_full), dtype=float
        )

    pull = np.asarray(jax.grad(prior)(jnp.asarray(theta)))
    return bool(np.all(np.abs(np.asarray(gradient) - pull) <= _PRIOR_ROUNDING * np.abs(pull)))


def _misfit_pulls(problem: _CalibrationProblem, fm, theta) -> bool:
    """Whether the data term changes with the predictions at ``theta``. It does
    not where they pass through every observation, and is undefined where one of
    them is NaN: a zero gradient there says nothing about how they respond."""
    theta = jnp.asarray(theta)
    physical = problem.physical_from_theta(theta[: problem.n_rate])
    p = problem.p0_full.at[problem.free_indices].set(physical)
    preds = _predict(problem, fm, p, theta[problem.n_rate :], problem.C0_base)
    pulls = np.concatenate(
        [np.ravel(pull) for pull in jax.grad(lambda preds: _data_term(problem, preds))(preds)]
    )
    return bool(np.all(np.isfinite(pulls)) and np.any(pulls != 0.0))


def nothing_responds(
    problem: _CalibrationProblem, fm, bundle, theta0, theta_opt, gradient_opt
) -> bool:
    """Whether no observation responds to any fitted quantity, at the start or the end.

    Costs nothing for a fit whose gradient at the optimum is not exactly zero,
    which every fit that learned something from its data has.

    Parameters
    ----------
    problem : _CalibrationProblem
        The resolved problem.
    fm : forward model
        The forward-solve seam.
    bundle : _ObjectiveBundle
        The compiled objective.
    theta0, theta_opt : array-like
        The start and the optimum, in the optimizer's coordinates.
    gradient_opt : array-like
        ``bundle.value_and_grad``'s gradient at ``theta_opt``.

    Returns
    -------
    bool
        ``False`` where the predictions pass through the data at the optimum,
        since the gradient is then zero whatever they respond to.
    """
    if not _data_gradient_is_zero(problem, theta_opt, gradient_opt * bundle.loss_scale):
        return False
    gradient0 = bundle.value_and_grad(jnp.asarray(theta0))[1]
    return _data_gradient_is_zero(problem, theta0, gradient0 * bundle.loss_scale) and _misfit_pulls(
        problem, fm, theta_opt
    )
