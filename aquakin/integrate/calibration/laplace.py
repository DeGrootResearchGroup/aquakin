"""The Laplace posterior around the MAP, its covariance (with the null-direction
convention shared with :mod:`aquakin.integrate.identifiability`), and the
at-bound checks."""

from __future__ import annotations

import warnings
from collections import namedtuple
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.integrate._linalg import _null_inverse
from aquakin.integrate._transforms import (
    dphysical_dunconstrained,
    from_unconstrained,
    stack_scalars,
)
from aquakin.integrate.calibration.coords import (
    _joint_names,
    _simplex_fraction_cov,
)
from aquakin.integrate.calibration.objective import (
    _forward_jac,
    _objective_fn,
    _residual_parts,
)

if TYPE_CHECKING:
    from aquakin.integrate.calibration.objective import _FitConfig, _ObjectiveBundle
    from aquakin.integrate.calibration.problem import _CalibrationProblem, _ReactorForwardModel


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
        ],
        defaults=(None,),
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
    Gauss-Newton Hessian is the Fisher information with the noise estimate
    ``sigma_hat_at_map`` plugged in, ``sum_j J_j^T J_j / sigma_j^2``; the FD
    Hessian is that of the concentrated objective itself, which also carries
    the (asymptotically small) curvature from estimating the noise.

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

    if cfg.laplace_method == "gauss_newton":
        # Gauss-Newton / Fisher Hessian H = J^T J, with J the Jacobian of the
        # scaled residuals. Only FIRST-order AD through the solve; for
        # loss='nll' this is the exact Fisher information (PSD by construction).
        # The ic-prior residual depends on the pools only, so it enters the
        # joint Hessian and is omitted (zero Jacobian) in the rate-only one.
        sigma_hat = sigma_hat_at_map
        if problem.sigma_estimate and sigma_hat is None:
            raise ValueError("The concentrated-likelihood Laplace needs the noise estimate.")

        def _residual_vec(theta):
            rate_thetas, ic_thetas = _split(theta)
            return _residual_parts(
                problem,
                fm_lap,
                rate_thetas,
                ic_thetas,
                problem.p0_full,
                problem.C0_base,
                problem.ic_center_full,
                include_ic_prior=joint,
                sigma_hat=sigma_hat,
            )

        use_fwd = _forward_jac(cfg, fm_lap)
        J = (jax.jacfwd if use_fwd else jax.jacrev)(_residual_vec)(theta_at)
        H = J.T @ J
    elif cfg.laplace_method == "fd":
        # FD Hessian of the loss (pools fixed at the MAP unless joint).
        grad_fn = _objective_gradient(problem, fm, fm_lap, bundle)
        n_theta = theta_at.shape[0]
        steps = _fd_steps(problem, rate_theta_opt, n_theta, cfg.laplace_fd_step)
        H_rows = []
        for i in range(n_theta):
            step = float(steps[i])
            e_i = jnp.zeros(n_theta).at[i].set(step)
            g_plus = grad_fn(jnp.concatenate(_split(theta_at + e_i)))[:n_theta]
            g_minus = grad_fn(jnp.concatenate(_split(theta_at - e_i)))[:n_theta]
            H_rows.append((g_plus - g_minus) / (2.0 * step))
        H = jnp.stack(H_rows)
    else:
        raise ValueError(
            f"laplace_method must be 'fd' or 'gauss_newton'; got {cfg.laplace_method!r}."
        )
    H = 0.5 * (H + H.T)  # symmetrise away asymmetry / FD noise

    n_h = int(H.shape[0])
    fixed = np.zeros(n_h, dtype=bool)
    if at_bound_mask is not None:
        fixed = np.asarray(at_bound_mask, dtype=bool)[:n_h]
    H_np = np.asarray(H)
    cov_np = np.zeros((n_h, n_h))
    std_np = np.full(n_h, np.nan)
    if not fixed.all():
        keep = ~fixed
        cov_k, std_k = _laplace_covariance(H_np[np.ix_(keep, keep)], cfg.laplace_ridge)
        cov_np[np.ix_(keep, keep)] = cov_k
        std_np[keep] = std_k
    names = _joint_names(problem) if joint else list(problem.free_params)
    unidentified = [
        n for n, sd, fx in zip(names, std_np, fixed, strict=True) if not fx and not np.isfinite(sd)
    ]
    if unidentified:
        warnings.warn(
            "The Laplace Hessian has an exactly null direction, so the data do "
            f"not identify {unidentified}; their standard deviation is inf.",
            RuntimeWarning,
            stacklevel=3,
        )
    cov = jnp.asarray(cov_np)
    std_unconstrained = jnp.asarray(std_np)

    # Delta-method projection to physical space.
    jac = stack_scalars(
        [
            dphysical_dunconstrained(
                from_unconstrained(rate_theta_opt[i], problem.transforms[i]), problem.transforms[i]
            )
            for i in range(d)
        ]
    )
    std_physical = jnp.abs(jac) * std_unconstrained[:d]
    params_named_std = {name: float(std_physical[i]) for i, name in enumerate(problem.free_params)}

    if not joint:
        return _LaplaceOut(
            cov, std_unconstrained, params_named_std, H, None, None, None, None, None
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
    )
