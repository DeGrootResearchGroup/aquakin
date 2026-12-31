"""The Laplace posterior around the MAP, its covariance (with the null-direction
convention shared with :mod:`aquakin.integrate.identifiability`), and the
at-bound checks."""

from __future__ import annotations

import warnings
from collections import namedtuple
from dataclasses import replace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.model import CompiledModel
from aquakin.integrate._linalg import _null_inverse
from aquakin.integrate._transforms import (
    dphysical_dunconstrained,
    from_unconstrained,
    stack_scalars,
)
from aquakin.integrate.calibration import noise
from aquakin.integrate.calibration.config import LaplaceConfig
from aquakin.integrate.calibration.coords import (
    _joint_names,
    _simplex_fraction_cov,
)
from aquakin.integrate.calibration.objective import (
    _forward_jac,
    _objective_fn,
    _residual_parts,
)
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.integrate.calibration.objective import _FitConfig, _ObjectiveBundle
    from aquakin.integrate.calibration.problem import _CalibrationProblem, _ReactorForwardModel
    from aquakin.integrate.calibration.result import CalibrationResult


# --- Laplace covariance -----------------------------------------------


def _laplace_covariance(H, ridge: float):
    """Laplace covariance and marginal std devs from an unconstrained-space Hessian.

    Symmetrize ``H`` and invert it in full: every direction with information
    keeps its variance, however weakly identified. Only an exactly null
    direction cannot be inverted. It is left out of ``cov``, and every
    parameter that loads on it gets an infinite std, so a non-identifiable
    parameter is reported as such rather than as perfectly known. This is the
    convention of :func:`aquakin.identifiability`.

    The null test is taken on ``H`` scaled to unit diagonal (see
    :func:`aquakin.integrate._linalg._scaled_eigh`): a direction is null when
    its eigenvalue there is at most ``_NULL_RTOL`` (1e-10) of the largest,
    which includes a negative-curvature direction of a finite-difference
    Hessian. The scaled matrix does not change when a parameter is expressed in
    another unit, so two well-determined parameters of very different size
    (a rate constant of 1 and one of 1e9 under ``transform: none``) are not
    mistaken for a null direction, and the test does not depend on the
    Hessian's absolute scale either. Each null direction is then mapped back
    to the fitted coordinates, where a parameter's loading on it decides
    whether it is involved, and the covariance is the inverse on the
    complement of the null directions there (see
    :func:`aquakin.integrate._linalg._null_inverse`).

    This one covariance backs ``calibrate``'s ``posterior_cov`` /
    ``params_named_std`` and :meth:`CalibrationResult.posterior_draws`, so the
    reported std devs and the posterior draws agree.

    Parameters
    ----------
    H : array-like, shape (d, d)
        The (Gauss-Newton or finite-difference) Hessian of the loss.
    ridge : float
        Ridge relative to each parameter's own curvature: the inverse is of
        ``H + ridge * diag(H)`` (``LaplaceConfig.ridge``).

    Returns
    -------
    cov : np.ndarray, shape (d, d)
        The inverse over the non-null directions; ``inv(H + ridge diag(H))``
        when no direction is null.
    std : np.ndarray, shape (d,)
        ``sqrt(diag(cov))``, set to ``inf`` for each parameter that loads on a
        null direction.
    """
    H = np.asarray(H, dtype=float)
    # A non-finite Hessian is replaced by zeros, which have no positive
    # eigenvalue, so both failures take the one error below.
    cov, std, w = _null_inverse(np.where(np.all(np.isfinite(H)), H, 0.0), ridge)
    if not float(w[-1]) > 0.0:
        raise ValueError(
            "Laplace Hessian is not finite / positive-definite; cannot form a "
            "posterior covariance (check the fit converged and the model output "
            "is finite)."
        )
    return cov, std


class _LaplaceOut(
    namedtuple(
        "_LaplaceOut",
        [
            "posterior_cov",
            "posterior_std_unconstrained",
            "params_named_std",
            "hessian_unconstrained",
            "joint_cov",
            "joint_hessian",
            "joint_names",
            "ic_named_std",
            "ic_fractions_std",
            "degrees_of_freedom",
            "noise_information",
        ],
        defaults=(None,) * 7,
    )
):
    """What :func:`_laplace_posterior` returns. The ``joint_*`` / ``ic_named_std``
    fields are ``None`` unless the joint rate + initial-pool posterior was
    requested (``LaplaceConfig(include_ic=True)`` with fitted pools) or only
    pools were fitted."""


# A fitted coordinate within a tolerance of a finite optimiser bound (in
# unconstrained space) counts as on the bound. The tolerance depends on the
# coordinate's transform:
#
# - ``positive_log`` / ``logit`` (and the log-space initial pools): an absolute
#   ``_AT_BOUND_RTOL`` in the unconstrained coordinate, which is already a
#   relative tolerance on the physical value. It does not shrink when the bound
#   maps to zero (a physical bound of 1 under ``positive_log``, or 0.5 under
#   ``logit``).
# - ``none`` (the coordinate is the physical value): ``_AT_BOUND_RTOL *
#   max(|bound|, |theta|)`` plus a tiny floor, ``_AT_BOUND_ATOL`` times the box
#   width (or times 1 when the other side is open). It follows the parameter's
#   own size, so a small parameter well inside its box (k = 5e-6 in (1e-6, 1),
#   say) is not mistaken for one on the bound.
#
# L-BFGS-B ends exactly on an active bound; the trust-region least-squares
# solver stays strictly inside, within round-off of the bound.
_AT_BOUND_RTOL = 1e-5


_AT_BOUND_ATOL = 1e-12


def _at_bound_sides(theta_opt, opt_bounds, transforms=None) -> np.ndarray:
    """Per coordinate of ``theta_opt``: ``"lower"`` / ``"upper"`` if it ended on
    that finite optimiser bound, else ``""``. ``transforms`` names each
    coordinate's transform; ``None`` treats every coordinate as ``"none"``."""
    _bounds, lb, ub, _ls, has_bounds = opt_bounds
    th = np.asarray(theta_opt, dtype=float)
    sides = np.full(th.shape, "", dtype=object)
    if not has_bounds:
        return sides
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    physical = (
        np.ones(th.shape, dtype=bool)
        if transforms is None
        else np.asarray([t == "none" for t in transforms], dtype=bool)
    )
    both = np.isfinite(lb) & np.isfinite(ub)
    with np.errstate(invalid="ignore"):
        atol = _AT_BOUND_ATOL * np.where(both, ub - lb, 1.0)
        tol_lo = np.where(
            physical, _AT_BOUND_RTOL * np.maximum(np.abs(lb), np.abs(th)) + atol, _AT_BOUND_RTOL
        )
        tol_hi = np.where(
            physical, _AT_BOUND_RTOL * np.maximum(np.abs(ub), np.abs(th)) + atol, _AT_BOUND_RTOL
        )
        on_lo = np.isfinite(lb) & (np.abs(th - lb) <= tol_lo)
        on_hi = np.isfinite(ub) & (np.abs(ub - th) <= tol_hi)
    sides[on_lo] = "lower"
    sides[on_hi & ~on_lo] = "upper"
    return sides


def _at_bound_named(problem: _CalibrationProblem, sides) -> dict[str, str]:
    """``{name: side}`` for the coordinates on a bound, named as
    :func:`_joint_names` names them."""
    return {n: str(sd) for n, sd in zip(_joint_names(problem), sides, strict=True) if sd}


def _objective_gradient(problem: _CalibrationProblem, fm, fm_lap, bundle):
    """The compiled gradient of the calibration objective for the FD Laplace
    Hessian, as a function of the full unconstrained vector (rates, then pools).

    It is the gradient of :func:`_objective_fn`, the objective the fit
    minimized, at the problem's own data. When the Hessian uses the fit's
    forward model (``fm_lap is fm``) it is the fit's compiled program from
    ``bundle``; otherwise (a tighter ``laplace_dtmax``, or no bundle) it is
    compiled here for ``fm_lap``.

    Parameters
    ----------
    problem : _CalibrationProblem
        The resolved problem.
    fm, fm_lap : forward model
        The fit's forward model, and the one the Hessian is formed on.
    bundle : _ObjectiveBundle or None
        The fit's compiled objective.

    Returns
    -------
    callable
        ``grad(theta) -> jnp.ndarray``, the gradient of the unscaled objective
        over every coordinate of ``theta``.
    """
    data = problem.data
    if bundle is not None and fm_lap is fm:
        program = bundle.objective_value_and_grad
        return lambda theta: program(theta, *data)[1]
    program = jax.jit(jax.grad(_objective_fn(problem, fm_lap)))
    return lambda theta: program(theta, *data)


def _ic_posterior_std(problem: _CalibrationProblem, ic_opt, cov, std_unconstrained):
    """Posterior standard deviations of the fitted initial conditions.

    Returns ``(ic_named_std, ic_fractions_std)``: per dataset, ``{species: std}``
    of the fitted pools, and of the fractions when the pools share a fixed total
    (``None`` otherwise). The initial-condition coordinates follow the ``d`` rate
    coordinates in ``cov`` and ``std_unconstrained``.
    """
    d = problem.n_rate
    m = problem.m_ic
    ic_fractions_std = None
    if problem.ic_fixed_total:
        # Delta method from the log-ratio block of each dataset to the fractions
        # (and pools = total * fractions).
        mt = problem.m_ic_theta
        cov_np_full = np.asarray(cov)
        ic_named_std, ic_fractions_std = [], []
        for k in range(problem.n_datasets):
            sl = slice(d + k * mt, d + (k + 1) * mt)
            z_k = np.asarray(ic_opt)[k * mt : (k + 1) * mt]
            sd_f = np.sqrt(np.diag(_simplex_fraction_cov(z_k, cov_np_full[sl, sl])))
            total = float(
                np.sum(np.asarray(problem.C0_base[k])[np.asarray(problem.ic_species_idx)])
            )
            ic_fractions_std.append(
                {s: float(v) for s, v in zip(problem.free_ic, sd_f, strict=True)}
            )
            ic_named_std.append(
                {s: float(total * v) for s, v in zip(problem.free_ic, sd_f, strict=True)}
            )
    else:
        # Pools are fitted as log(value), so d(value)/d(theta) = value.
        ic_std = np.exp(np.asarray(ic_opt)) * np.asarray(std_unconstrained[d:])
        ic_named_std = [
            {s: float(v) for s, v in zip(problem.free_ic, ic_std[k * m : (k + 1) * m], strict=True)}
            for k in range(problem.n_datasets)
        ]
    return ic_named_std, ic_fractions_std


def _fd_steps(problem: _CalibrationProblem, rate_theta_opt, n_theta: int, fd_step: float):
    """The finite-difference Hessian's step in each fitted coordinate.

    ``fd_step`` is a relative step on each physical value. A coordinate already
    in log or log-odds space (a ``positive_log`` / ``logit`` rate, a log-space
    initial pool or a log-ratio of a split) is dimensionless, and a step of
    ``fd_step`` there changes the physical value by that fraction, so it is
    used as it is. An untransformed rate is in its own unit, so its step is
    ``fd_step * |value|``: a fixed absolute step would difference a rate
    constant of 1e-3 at 0 and at twice its value, and a smaller one at negative
    values.

    An untransformed rate whose fitted value is exactly 0 has no magnitude of
    its own. Its starting value (``initial_params`` or the model's declared
    value) states the size of the parameter in its unit, so the step is taken
    relative to that instead; only when that is 0 too does it fall back to
    ``fd_step`` itself.

    Parameters
    ----------
    problem : _CalibrationProblem
        The fit's problem (transforms and starting vector).
    rate_theta_opt : array-like
        The fitted rate coordinates.
    n_theta : int
        Number of differentiated coordinates (rates, then any pools).
    fd_step : float
        ``LaplaceConfig.fd_step``.

    Returns
    -------
    np.ndarray, shape (n_theta,)
    """
    steps = np.full(n_theta, float(fd_step))
    start = np.asarray(problem.p0_full, dtype=float)[np.asarray(problem.free_indices)]
    for i, transform in enumerate(problem.transforms):
        if transform != "none":
            continue
        scale = abs(float(rate_theta_opt[i])) or abs(float(start[i])) or 1.0
        steps[i] = fd_step * scale
    return steps


def _all_residuals(problem: _CalibrationProblem, fm, noise):
    """The stacked residuals as a function of every fitted coordinate (rates,
    then pools), the priors' included, at the noise levels ``noise``."""

    def residuals(theta):
        return _residual_parts(
            problem,
            fm,
            theta[: problem.n_rate],
            theta[problem.n_rate :],
            problem.p0_full,
            problem.C0_base,
            problem.ic_center_full,
            include_ic_prior=True,
            sigma_hat=noise,
        )

    return residuals


def _residual_jacobian(
    problem: _CalibrationProblem, fm, cfg: _FitConfig, theta, unseen: np.ndarray | None
) -> np.ndarray:
    """The Jacobian of the residuals over every fitted coordinate, the data
    residuals in the observations' own units.

    By AD for the Gauss-Newton Hessian. For the finite-difference one by central
    differences at the Hessian's own steps, so that a fit which avoided a
    Jacobian through the solve needs none here: only forward solves.
    """
    if cfg.laplace_method == "gauss_newton":
        residuals = _all_residuals(problem, fm, jnp.ones(problem.n_observed))
        jac = jax.jacfwd if _forward_jac(cfg, fm) else jax.jacrev
        return np.array(jac(residuals)(theta))
    assert unseen is not None, "the finite-difference Hessian comes first"
    return _fd_residual_jacobian(problem, fm, theta, cfg.laplace_fd_step, unseen)


#: A quantity is unseen when changing it by its own size changes the observed outputs by
#: less than this part of every one, and by less than the noise. The solver is not that
#: accurate, and a quantity that cancels in what is measured leaves round-off (about
#: 1e-17), not an exact zero.
_NO_EFFECT = 1e-7


def _unseen(problem: _CalibrationProblem, theta, sigma_hat, information) -> np.ndarray:
    """Which coordinates of ``theta`` the data do not see.

    One with a prior of its own is never among them: what the prior says of it is not
    to be dropped, and round-off beside that does no harm.

    Parameters
    ----------
    problem : _CalibrationProblem
        The fit.
    theta : jnp.ndarray
        Every fitted coordinate at the optimum.
    sigma_hat : np.ndarray
        The noise level of each output.
    information : np.ndarray
        The diagonal of the information (or Hessian) on the leading coordinates, of all
        outputs together.

    Returns
    -------
    np.ndarray of bool, shape as ``information``
    """
    observed = np.zeros(problem.n_observed)
    for times, _tspan, _loss, residual in problem.dataset_static:
        minus_y = np.asarray(residual(jnp.zeros((times.shape[0], problem.n_observed))))
        observed += np.sum(minus_y.reshape(-1, problem.n_observed) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.nan_to_num(observed / np.asarray(sigma_hat, dtype=float) ** 2)
    # The effect is known over all outputs only, so the limit is that of the output with
    # the most noise: a precise one beside it must not raise it. Data smaller than their
    # noise count as large as it, and data fitted exactly have next to no noise, so there
    # the noise is the smaller limit.
    limit = min(_NO_EFFECT**2 * max(float(np.min(relative)), 1.0), 1.0)
    size = _fd_steps(problem, theta[: problem.n_rate], int(theta.shape[0]), 1.0)
    effect = np.abs(information) * size[: len(information)] ** 2
    return (effect <= limit) & ~_has_own_prior(problem, len(information))


def _has_own_prior(problem: _CalibrationProblem, n: int) -> np.ndarray:
    """Which of the leading ``n`` fitted coordinates (rates, then pools) have a prior."""
    rates = np.asarray(problem.prior_mask) != 0 if problem.has_priors else False
    pools = bool(problem.m_ic and problem.ic_prior_log_std)
    held = np.full(max(n, problem.n_rate), pools)
    held[: problem.n_rate] = rates
    return held[:n]


def _fd_residual_jacobian(
    problem: _CalibrationProblem, fm, theta, fd_step: float, unseen: np.ndarray
) -> np.ndarray:
    """:func:`_residual_jacobian` by central differences at :func:`_fd_steps`.

    A quantity that the data do not see still changes the solver's steps, which
    differences of the solve take for an effect. The columns of the ``unseen`` ones
    (``NoiseInformation.unseen``, over the leading coordinates) are therefore zero.
    """
    solve = jax.jit(_all_residuals(problem, fm, jnp.ones(problem.n_observed)))
    n = int(theta.shape[0])
    steps = _fd_steps(problem, theta[: problem.n_rate], n, fd_step)
    columns = []
    for i, h in enumerate(steps):
        e_i = jnp.zeros(n).at[i].set(float(h))
        columns.append((np.asarray(solve(theta + e_i)) - np.asarray(solve(theta - e_i))) / (2 * h))
    J = np.stack(columns, axis=1)
    J[:, np.flatnonzero(unseen)] = 0.0
    return J


def _profiled_dof(fit: CalibrationResult, name: str) -> tuple[float, float]:
    """:func:`~aquakin.integrate.calibration.noise.profiled_dof` of the quantity
    ``name`` of a fit with ``sigma="estimate"`` and a joint finite-difference posterior.

    From the residual Jacobian, not that posterior's Hessian: with one output the
    Hessian says nothing about the rank once the fit passes through the data.
    """
    record, info = fit._fit_record, fit._noise_information
    assert record is not None and info is not None and info.unseen is not None
    problem = record.problem
    names = _joint_names(problem)
    J = _fd_residual_jacobian(
        problem, record.forward_model, record.theta_map, LaplaceConfig().fd_step, info.unseen
    )
    on_bound = np.array([n in fit.at_bound for n in names])
    n_observed = np.asarray(problem.n_obs_per_output, dtype=float)
    rows = noise.residual_outputs(problem, J.shape[0])
    sigma = np.asarray(fit.sigma_estimate)
    _, rms = noise.several_outputs(n_observed, J, rows, sigma, on_bound, len(names))
    return noise.profiled_dof(rms, names.index(name))


def _correct_for_estimated_noise(problem, fm, cfg, theta, H, sigma_hat, fixed_all, n_reported):
    """``(H, NoiseInformation)``: the Laplace Hessian at the noise levels
    corrected for the fitted quantities, and what the estimated noise
    contributes (:mod:`aquakin.integrate.calibration.noise`).

    Parameters
    ----------
    problem, fm, cfg
        The fit, the forward model the Hessian was formed on, its settings.
    theta : jnp.ndarray
        Every fitted coordinate at the optimum (rates, then pools).
    H : np.ndarray or None
        The Hessian over the reported coordinates; ``None`` to form the
        Gauss-Newton one here, from the Jacobian the correction needs anyway.
    sigma_hat : np.ndarray
        The RMS residual of each output.
    fixed_all : np.ndarray of bool
        Which of ``theta``'s coordinates are on a bound.
    n_reported : int
        How many leading coordinates the Hessian covers.
    """
    n_observed = np.asarray(problem.n_obs_per_output, dtype=float)
    unseen = None
    if H is not None:
        unseen = _unseen(problem, theta, sigma_hat, np.diagonal(H))
        H = np.where(unseen[:, None] | unseen[None, :], 0.0, H)
    if H is not None and _one_output_alone(problem):
        info = noise.one_output(float(n_observed[0]), H, fixed_all, n_reported)
        return info.total(), replace(info, unseen=unseen)
    J = _residual_jacobian(problem, fm, cfg, theta, unseen)
    rows = noise.residual_outputs(problem, J.shape[0])
    if unseen is None:
        scaled = J / np.append(np.asarray(sigma_hat, dtype=float), 1.0)[rows][:, None]
        J[:, _unseen(problem, theta, sigma_hat, np.sum(scaled**2, axis=0))] = 0.0
    info, before = noise.several_outputs(n_observed, J, rows, sigma_hat, fixed_all, n_reported)
    if cfg.laplace_method == "gauss_newton":
        return info.total(), info
    # The finite-difference Hessian has no part per output. Rescale each
    # coordinate by the ratio its standard deviation has in the Gauss-Newton
    # approximation (0 for one the corrected noise leaves undetermined).
    with np.errstate(divide="ignore", invalid="ignore"):
        shrink = np.sqrt(before.variances()[1] / info.variances()[1])
    shrink = np.where(info.fixed | np.isnan(shrink), 1.0, shrink)
    return H * np.outer(shrink, shrink), replace(info, unseen=unseen)


def _one_output_alone(problem: _CalibrationProblem) -> bool:
    """Whether the whole Hessian is one output's information (no prior), so that
    counting the fitted quantities is all the correction needs."""
    return problem.n_observed == 1 and not noise.has_any_prior(problem)


def _warn_undetermined(problem: _CalibrationProblem, info, unidentified) -> None:
    """Warn that ``unidentified`` have an infinite standard deviation, and why:
    an output whose noise cannot be estimated, or data that do not see them."""
    spent = [] if info is None else [int(j) for j in np.flatnonzero(info.output_dof == 0.0)]
    if spent:
        n = np.asarray(problem.n_obs_per_output, dtype=int)
        named = ", ".join(f"{_output_name(problem, j)} ({n[j]} observations)" for j in spent)
        why = (
            f"The fit passes through every observation of {named}: as many quantities were "
            "fitted as there are data, so the noise cannot be estimated (sigma='estimate') and "
            f"the uncertainty of {unidentified} is unknown; their standard deviation is inf. "
            "Give sigma, fit fewer quantities or add data."
        )
    else:
        why = (
            "The Laplace Hessian has an exactly null direction, so the data do "
            f"not identify {unidentified}; their standard deviation is inf."
        )
    warnings.warn(why, RuntimeWarning, skip_file_prefixes=USER_CALL_SKIP)


def _output_name(problem: _CalibrationProblem, j: int) -> str:
    """Observed output ``j`` as a message names it."""
    model = problem.model
    if problem.observation_fn is None and isinstance(model, CompiledModel):
        return f"'{model.species[int(np.asarray(problem.obs_species_indices)[j])]}'"
    return f"output {j}"


def _warn_pools_held(problem: _CalibrationProblem) -> None:
    """Warn that fitted pools are held at their fitted values in the rates'
    standard deviations."""
    warnings.warn(
        f"The initial pools {list(problem.free_ic)} were fitted, but the standard deviations of "
        "the rate parameters hold them at their fitted values, so they are too small if the "
        "two trade off. Use laplace=LaplaceConfig(include_ic=True) to include the pools' "
        "uncertainty.",
        UserWarning,
        skip_file_prefixes=USER_CALL_SKIP,
    )


def _named_dof(problem: _CalibrationProblem, names, info, std) -> dict[str, float] | None:
    """``CalibrationResult.degrees_of_freedom``: infinite with a given sigma,
    ``nan`` where there is no finite ``std``, ``None`` for a loss that is not a
    likelihood."""
    if info is not None:
        return {n: float(v) for n, v in zip(names, info.degrees_of_freedom(), strict=True)}
    if not problem.is_likelihood:
        return None
    return {
        n: float("inf") if np.isfinite(sd) else float("nan")
        for n, sd in zip(names, std, strict=True)
    }


def _fd_hessian(problem: _CalibrationProblem, cfg: _FitConfig, gradient, theta):
    """The central-difference Hessian of ``gradient`` over the coordinates of
    ``theta`` (:func:`_fd_steps`)."""
    n = int(theta.shape[0])
    steps = _fd_steps(problem, theta[: problem.n_rate], n, cfg.laplace_fd_step)
    rows = []
    for i in range(n):
        step = float(steps[i])
        e_i = jnp.zeros(n).at[i].set(step)
        rows.append((gradient(theta + e_i)[:n] - gradient(theta - e_i)[:n]) / (2.0 * step))
    return jnp.stack(rows)


def _gauss_newton_hessian(problem: _CalibrationProblem, fm, cfg, split, theta, joint, sigma_hat):
    """The Gauss-Newton / Fisher Hessian ``J^T J``, ``J`` the Jacobian of the
    scaled residuals over the coordinates ``theta``, which ``split`` divides into
    rates and pools.

    Only first-order AD through the solve; for ``loss="nll"`` it is the exact
    Fisher information (PSD by construction). The pools' prior residual depends
    on the pools only, so it enters the ``joint`` Hessian and is omitted (zero
    Jacobian) in the rate-only one.
    """

    def residuals(theta):
        rate_thetas, ic_thetas = split(theta)
        return _residual_parts(
            problem,
            fm,
            rate_thetas,
            ic_thetas,
            problem.p0_full,
            problem.C0_base,
            problem.ic_center_full,
            include_ic_prior=joint,
            sigma_hat=sigma_hat,
        )

    J = (jax.jacfwd if _forward_jac(cfg, fm) else jax.jacrev)(residuals)(theta)
    return J.T @ J


def _free_covariance(H: np.ndarray, fixed: np.ndarray, ridge: float, info):
    """``(cov, std)`` over every coordinate of ``H``: its inverse over the ones not
    ``fixed`` on a bound, whose std is ``nan`` and whose variance is zero. All are
    infinite when no output leaves an estimate of its noise (``info``)."""
    n = H.shape[0]
    cov, std = np.zeros((n, n)), np.full(n, np.nan)
    keep = ~fixed
    if not keep.any():
        return cov, std
    on = np.ix_(keep, keep)
    if info is not None and not info.output_dof.any() and not H[on].any():
        std[keep] = np.inf
    else:
        cov[on], std[keep] = _laplace_covariance(H[on], ridge)
    return cov, std


def _physical_std(problem: _CalibrationProblem, rate_theta_opt, std) -> dict[str, float]:
    """The rates' standard deviations in physical space, by the delta method."""
    jac = stack_scalars(
        [
            dphysical_dunconstrained(from_unconstrained(rate_theta_opt[i], tr), tr)
            for i, tr in enumerate(problem.transforms)
        ]
    )
    physical = jnp.abs(jac) * std[: problem.n_rate]
    return {name: float(physical[i]) for i, name in enumerate(problem.free_params)}


def _laplace_posterior(
    problem: _CalibrationProblem,
    fm: _ReactorForwardModel,
    cfg: _FitConfig,
    rate_theta_opt,
    ic_opt,
    sigma_hat_at_map=None,
    at_bound_mask=None,
    bundle: _ObjectiveBundle | None = None,
) -> _LaplaceOut:
    """Laplace covariance at the MAP.

    For the concentrated likelihood (``loss="nll", sigma="estimate"``) the
    Gauss-Newton Hessian is the Fisher information ``sum_j J_j^T J_j /
    sigma_j^2``, and the FD Hessian that of the concentrated objective itself,
    which also carries the (asymptotically small) curvature from estimating the
    noise. Either is then taken at noise levels corrected for the fitted
    quantities (:func:`_correct_for_estimated_noise`). Fitted pools count among
    those even where they are held at the MAP: they followed the noise too.

    By default the Hessian is over the rate parameters only, with the fitted
    initial pools held at their MAP. With ``cfg.laplace_include_ic`` (and fitted
    pools), and always when only pools were fitted, it is over the rates *and* the log-space pools jointly; the rate
    covariance is then the rate block of the joint covariance, i.e. the marginal
    over the pools. ``hessian_unconstrained`` is always the rate-rate block of
    the Hessian, so it means the same thing in both modes. The Hessian is more
    step-sensitive than the fit, so it can use a tighter integrator cap
    (``laplace_dtmax``) via the forward model's ``with_dtmax``.

    ``at_bound_mask`` (a boolean per fitted coordinate, rates then pools) marks
    coordinates that ended on an active optimiser bound. They are held fixed:
    the covariance is the inverse of the Hessian over the remaining
    coordinates, embedded with zero rows / columns for the fixed ones, whose
    std is reported as ``nan``.

    ``bundle`` is the fit's compiled objective: the finite-difference Hessian
    reuses its gradient program when the Hessian's forward model is the fit's
    (no tighter ``laplace_dtmax``), so the posterior compiles nothing more."""
    d = problem.n_rate
    # A fit of the pools alone has no other coordinates to take a posterior over.
    joint = bool(problem.m_ic and (cfg.laplace_include_ic or not d))
    fm_lap = fm.with_dtmax(cfg.laplace_dtmax)
    theta_at = jnp.concatenate([rate_theta_opt, ic_opt]) if joint else rate_theta_opt

    def _split(theta):
        # Joint mode differentiates the pools too; otherwise they stay at the MAP.
        return (theta[:d], theta[d:]) if joint else (theta, ic_opt)

    n_h = int(theta_at.shape[0])
    if cfg.laplace_method not in ("gauss_newton", "fd"):
        raise ValueError(
            f"laplace_method must be 'fd' or 'gauss_newton'; got {cfg.laplace_method!r}."
        )
    if problem.sigma_estimate and sigma_hat_at_map is None:
        raise ValueError("The concentrated-likelihood Laplace needs the noise estimate.")
    H = None
    if cfg.laplace_method == "fd":
        # FD Hessian of the loss (pools fixed at the MAP unless joint).
        grad_fn = _objective_gradient(problem, fm, fm_lap, bundle)
        H = _fd_hessian(problem, cfg, lambda th: grad_fn(jnp.concatenate(_split(th))), theta_at)
    elif not problem.sigma_estimate or _one_output_alone(problem):
        H = _gauss_newton_hessian(problem, fm_lap, cfg, _split, theta_at, joint, sigma_hat_at_map)

    n_all = d + int(np.size(ic_opt))
    fixed_all = np.zeros(n_all, dtype=bool)
    if at_bound_mask is not None:
        fixed_all = np.asarray(at_bound_mask, dtype=bool)[:n_all]
    info = None
    if problem.sigma_estimate:
        H, info = _correct_for_estimated_noise(
            problem,
            fm_lap,
            cfg,
            jnp.concatenate([rate_theta_opt, ic_opt]),
            None if H is None else np.asarray(0.5 * (H + H.T)),
            sigma_hat_at_map,
            fixed_all,
            n_h,
        )
        H = jnp.asarray(H)
    assert H is not None, "formed above, or by the noise correction"
    H = 0.5 * (H + H.T)  # symmetrise away asymmetry / FD noise

    fixed = fixed_all[:n_h]
    cov_np, std_np = _free_covariance(np.asarray(H), fixed, cfg.laplace_ridge, info)
    names = _joint_names(problem) if joint else list(problem.free_params)
    unidentified = [n for n, sd in zip(names, std_np, strict=True) if np.isposinf(sd)]
    if unidentified:
        _warn_undetermined(problem, info, unidentified)
    if problem.m_ic and not joint:
        _warn_pools_held(problem)
    dof = _named_dof(problem, names, info, std_np)
    cov = jnp.asarray(cov_np)
    std_unconstrained = jnp.asarray(std_np)

    params_named_std = _physical_std(problem, rate_theta_opt, std_unconstrained)

    if not joint:
        return _LaplaceOut(
            cov,
            std_unconstrained,
            params_named_std,
            H,
            degrees_of_freedom=dof,
            noise_information=info,
        )

    ic_named_std, ic_fractions_std = _ic_posterior_std(problem, ic_opt, cov, std_unconstrained)
    return _LaplaceOut(
        posterior_cov=cov[:d, :d],
        posterior_std_unconstrained=std_unconstrained[:d],
        params_named_std=params_named_std,
        hessian_unconstrained=H[:d, :d],
        joint_cov=cov,
        joint_hessian=H,
        joint_names=_joint_names(problem),
        ic_named_std=ic_named_std,
        ic_fractions_std=ic_fractions_std,
        degrees_of_freedom=dof,
        noise_information=info,
    )
