"""The compiled objective: the resolved fit settings (:class:`_FitConfig`), the
jit-cached value-and-gradient, residual and Jacobian, and the start-gradient check."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.integrate._common import check_finite_gradient
from aquakin.integrate._config import (
    FORWARD_THROUGH_SOLVE_DIFF,
    GAUSS_NEWTON_OPTIMIZER,
    STABLE_REVERSE_DIFF,
)
from aquakin.integrate.calibration.config import _resolve_laplace
from aquakin.integrate.calibration.loss import _data_term
from aquakin.integrate.calibration.multistart import _is_solve_failure
from aquakin.integrate.calibration.problem import _noise_at, _predict

if TYPE_CHECKING:
    from aquakin.integrate.calibration.config import OptimizerConfig
    from aquakin.integrate.calibration.problem import _CalibrationProblem, _ReactorForwardModel


@dataclass
class _FitConfig:
    """The AD / optimiser / Laplace knobs, resolved from the public arguments
    (and the :class:`DifferentiationConfig`), passed as one object to the build /
    optimise / posterior stages instead of a dozen scalars."""

    gradient: str
    ad_mode: str
    check_finite: bool
    stable_adjoint_max_steps: int
    stable_adjoint_low_memory: bool
    optimizer: str
    max_iter: int
    tol: float
    n_starts: int
    jitter: float
    jitter_schedule: tuple | None
    seed: int
    laplace: bool
    laplace_method: str
    laplace_ridge: float
    laplace_fd_step: float
    laplace_dtmax: float | None
    compiled_cache: dict | None
    laplace_include_ic: bool = False
    # Whether to check the finished fit (``calibration/fit_check.py``); the entry points set it.
    check: bool = True

    @classmethod
    def from_configs(
        cls,
        optimizer: OptimizerConfig,
        laplace,
        *,
        gradient: str,
        ad_mode: str,
        check_finite: bool,
        compiled_cache: dict | None,
        stable_adjoint_max_steps: int = 0,
        stable_adjoint_low_memory: bool = False,
    ) -> _FitConfig:
        """Build the fit configuration from the public config objects.

        Parameters
        ----------
        optimizer : OptimizerConfig
            Optimiser backend and multistart settings.
        laplace : bool or LaplaceConfig
            The ``laplace=`` argument, normalized by :func:`_resolve_laplace`.
        gradient : {"jax_adjoint", "stable_adjoint"}
            The gradient backend, from ``DifferentiationConfig.gradient_backend``.
        ad_mode : {"auto", "forward", "reverse"}
            The AD direction of the residual Jacobian.
        check_finite : bool
            Whether to check the start-point gradient for non-finite values.
        compiled_cache : dict, optional
            The shared compiled-objective cache (a profile sweep passes one).
        stable_adjoint_max_steps : int
            Saved-trajectory length of a reactor's stable adjoint. A plant
            manages its own adjoint through its forward model, so it leaves 0.
        stable_adjoint_low_memory : bool
            Whether a reactor's stable adjoint replays its forward steps for
            their stages instead of saving them.

        Returns
        -------
        _FitConfig
        """
        laplace_on, lap = _resolve_laplace(laplace)
        return cls(
            gradient=gradient,
            ad_mode=ad_mode,
            check_finite=check_finite,
            stable_adjoint_max_steps=int(stable_adjoint_max_steps),
            stable_adjoint_low_memory=bool(stable_adjoint_low_memory),
            optimizer=optimizer.method,
            max_iter=optimizer.max_iter,
            tol=optimizer.tol,
            n_starts=optimizer.n_starts,
            jitter=optimizer.jitter,
            jitter_schedule=optimizer.jitter_schedule,
            seed=optimizer.seed,
            laplace=laplace_on,
            laplace_method=lap.method,
            laplace_ridge=lap.ridge,
            laplace_fd_step=lap.fd_step,
            laplace_dtmax=lap.dtmax,
            compiled_cache=compiled_cache,
            laplace_include_ic=lap.include_ic,
        )


def _forward_jac(cfg: _FitConfig, fm: _ReactorForwardModel) -> bool:
    """Whether to form the residual Jacobian by forward-mode AD (jacfwd).

    ``forward`` / ``reverse`` force the direction; ``auto`` reproduces the legacy
    inference -- forward iff the reactor is forward-capable and we are not on the
    reverse-only stable-adjoint backend."""
    if cfg.ad_mode == "forward":
        return True
    if cfg.ad_mode == "reverse":
        return False
    return cfg.gradient != "stable_adjoint" and fm.forward_capable()


def _residual_parts(
    problem: _CalibrationProblem,
    fm: _ReactorForwardModel,
    rate_thetas,
    ic_thetas,
    p0_full_arg,
    C0s,
    ic_center,
    *,
    include_ic_prior: bool,
    sigma_hat=None,
):
    """The stacked residual vector whose ``0.5*||.||^2`` is the objective's
    theta-dependent part. For the concentrated likelihood
    (``problem.sigma_estimate``) the raw residuals are divided by
    ``sigma_hat`` (the current noise estimate per output), giving the
    ``"nll"`` residual at that noise level. Shared by the Gauss-Newton fit (full theta,
    ``include_ic_prior=True``) and the Gauss-Newton Laplace Hessian (rate thetas
    only, pools fixed at the MAP, ``include_ic_prior=False`` -- the ic-prior block
    has zero Jacobian w.r.t. the rates). One source of truth keeps the two in
    sync."""
    physical = problem.physical_from_theta(rate_thetas)
    p = p0_full_arg.at[problem.free_indices].set(physical)
    parts = []
    for (_t, _ts, _loss_i, resid_fn_i), pred in zip(
        problem.dataset_static, _predict(problem, fm, p, ic_thetas, C0s), strict=True
    ):
        r = resid_fn_i(pred)
        if problem.sigma_estimate:
            r = (r / sigma_hat).reshape(-1)
        parts.append(r)
    if problem.has_priors:
        parts.append(problem.prior_mask * (physical - problem.prior_mean) / problem.prior_std)
    if include_ic_prior and problem.m_ic and problem.ic_prior_log_std:
        parts.append((ic_thetas - ic_center) / problem.ic_prior_log_std)
    return jnp.concatenate(parts)


def _add_prior_term(problem: _CalibrationProblem, value, physical, ic_thetas, ic_center):
    """``value`` plus the prior penalty the objective adds to its data term.

    Parameters
    ----------
    problem : _CalibrationProblem
        The resolved problem (its priors and free-IC settings).
    value : jnp.ndarray or float
        What the penalty is added to: the data term in the objective, or 0 for
        the penalty alone.
    physical : jnp.ndarray
        Free rate parameters in physical space, shape ``(n_rate,)``.
    ic_thetas : jnp.ndarray
        Fitted initial-pool coordinates of every dataset.
    ic_center : jnp.ndarray
        The prior centre of ``ic_thetas``.

    Returns
    -------
    jnp.ndarray or float
        ``value``, plus ``0.5 * sum(((physical - mean) / std)**2)`` over the
        rates with a prior, plus ``0.5 * sum(((ic_thetas - ic_center) /
        prior_log_std)**2)`` when the pools have a prior; ``value`` unchanged
        when there is no prior.
    """
    if problem.has_priors:
        value = value + 0.5 * jnp.sum(
            problem.prior_mask * ((physical - problem.prior_mean) / problem.prior_std) ** 2
        )
    if problem.m_ic and problem.ic_prior_log_std:
        value = value + 0.5 * jnp.sum(((ic_thetas - ic_center) / problem.ic_prior_log_std) ** 2)
    return value


@dataclass
class _ObjectiveBundle:
    """The compiled callables the optimiser drives: the scalar
    value-and-gradient (L-BFGS-B) and the residual / Jacobian (Gauss-Newton).
    ``res_j`` / ``jac_j`` are ``None`` for the L-BFGS-B optimiser.

    All of them are of the objective divided by :attr:`loss_scale` (1 until
    the multistart runner sets it from each start's loss, see
    :func:`_scale_objective`),
    so SciPy's absolute tolerances act relative to the starting misfit;
    multiply a value by ``loss_scale`` to get the loss itself."""

    value_and_grad: Callable
    res_j: Callable | None
    jac_j: Callable | None
    use_forward_jac: bool
    # Concentrated likelihood only: ``sigma_hat_of(theta)`` is the noise
    # estimate per output at ``theta``, and ``set_sigma_hat`` sets the noise
    # level the Gauss-Newton residual / Jacobian are scaled by.
    sigma_hat_of: Callable | None = None
    set_sigma_hat: Callable | None = None
    # One-element holder of the scale, shared with the callables above.
    scale_box: list = field(default_factory=lambda: [1.0])
    # The problem's data mean square for "mse" and "wmse" (None: never scaled), from
    # which each start's scale is set (see :func:`_scale_objective`).
    data_mean_square: float | None = None
    # The compiled program of the *unscaled* objective,
    # ``objective_value_and_grad(theta, *problem.data) -> (loss, gradient)``,
    # which the finite-difference Laplace Hessian reuses rather than compiling
    # a second gradient of the same loss.
    objective_value_and_grad: Callable | None = None
    # Which coordinates are a parameter's own value, and so carry its unit; ``None``:
    # none does. The optimizer divides these by their size (``calibration/search_scale.py``).
    untransformed: np.ndarray | None = None

    @property
    def loss_scale(self) -> float:
        """The factor the optimiser's objective is divided by."""
        return self.scale_box[0]


def _objective_fn(problem: _CalibrationProblem, fm: _ReactorForwardModel):
    """The scalar calibration objective as a pure JAX function.

    Parameters
    ----------
    problem : _CalibrationProblem
        The resolved problem.
    fm : forward model
        The forward-solve seam (``_ReactorForwardModel`` or the plant's).

    Returns
    -------
    callable
        ``objective(theta, p0_full, C0s, ic_center) -> scalar``: the data term
        summed over every dataset plus the prior penalty of
        :func:`_add_prior_term`, at the unconstrained vector ``theta`` (the rate
        coordinates, then the fitted initial-pool coordinates). For
        ``loss="nll"`` it is the negative log posterior density of ``theta``
        less a constant, before the transforms' Jacobian. The optimizer and
        the posterior sampler both evaluate this one function.
    """

    def objective(theta, p0_full_arg, C0s, ic_center):
        rate_thetas = theta[: problem.n_rate]
        ic_thetas = theta[problem.n_rate :]
        physical = problem.physical_from_theta(rate_thetas)
        p = p0_full_arg.at[problem.free_indices].set(physical)
        # Sum the data terms over every dataset (the batches share ``p``).
        data_term = _data_term(problem, _predict(problem, fm, p, ic_thetas, C0s))
        return _add_prior_term(problem, data_term, physical, ic_thetas, ic_center)

    return objective


def _remembering(evaluate):
    """``evaluate(theta)``, solved once at the first point and at the latest.

    A fit asks for its start several times (is it finite, how large is the loss, what size
    are the parameters, is the gradient right) and for its answer after the search has just
    been there, and each is a solve with its gradient. A traced point is not remembered."""
    first: list[tuple] = []
    latest: list[tuple] = []

    def at(theta):
        if is_traced(theta):
            return evaluate(theta)
        key = np.asarray(theta, dtype=float).tobytes()
        for known, found in (*first, *latest):
            if known == key:
                return found
        found = evaluate(theta)
        (latest if first else first)[:] = [(key, found)]
        return found

    return at


def _build_objective(
    problem: _CalibrationProblem, fm: _ReactorForwardModel, cfg: _FitConfig
) -> _ObjectiveBundle:
    """Build the (optionally cache-shared) compiled objective / residual / Jacobian.

    The per-call-varying data (``p0_full`` / per-dataset initial states / ic-prior
    centre) is threaded into the compiled programs as *arguments* -- so a sequence
    of structurally-identical fits (a ``profile_likelihood`` sweep) reuses one
    compiled program via a shared ``cfg.compiled_cache``."""
    struct_key = problem.struct_key(cfg.gradient)

    def _cached_jit(key, build):
        if cfg.compiled_cache is None:
            return build()
        fn = cfg.compiled_cache.get(key)
        if fn is None:
            fn = build()
            cfg.compiled_cache[key] = fn
        return fn

    objective = _objective_fn(problem, fm)
    _obj_vg_jit = _cached_jit(
        ("obj_vg",) + struct_key, lambda: jax.jit(jax.value_and_grad(objective))
    )
    data = problem.data
    # The optimiser's scale of the objective (see _ObjectiveBundle): applied
    # outside the compiled programs, so it is not part of their cache key.
    scale_box = [1.0]

    solved_at = _remembering(lambda theta: _obj_vg_jit(theta, *data))

    def obj_value_and_grad(theta):
        value, grad = solved_at(theta)
        return value / scale_box[0], grad / scale_box[0]

    res_j = None
    jac_j = None
    use_forward = False
    sigma_hat_of = set_sigma_hat = None
    # The noise level the Gauss-Newton residual is scaled by under the
    # concentrated likelihood: a runtime argument, so re-estimating it does not
    # recompile. Unused (ones) otherwise.
    sigma_box = [jnp.ones(problem.n_observed)]
    if problem.sigma_estimate:

        def _sigma_hat(theta, p0_full_arg, C0s, ic_center):
            return _noise_at(problem, fm, theta, p0_full_arg, C0s)

        _sig_core = _cached_jit(("sigma_hat",) + struct_key, lambda: jax.jit(_sigma_hat))

        def _sigma_hat_at(theta):
            return _sig_core(jnp.asarray(theta), *data)

        def _set_sigma(value):
            sigma_box[0] = jnp.asarray(value)

        sigma_hat_of, set_sigma_hat = _sigma_hat_at, _set_sigma

    if cfg.optimizer == "gauss_newton":
        # Minimise the residual vector (0.5||r||^2 == the scalar objective) with
        # trust-region least-squares. The residual Jacobian is by forward-mode AD
        # if the reactor is forward-capable (DirectAdjoint), else reverse-mode.
        def _full_residual(theta, p0_full_arg, C0s, ic_center, sigma_hat):
            return _residual_parts(
                problem,
                fm,
                theta[: problem.n_rate],
                theta[problem.n_rate :],
                p0_full_arg,
                C0s,
                ic_center,
                include_ic_prior=True,
                sigma_hat=sigma_hat,
            )

        # The stable adjoint is a reverse-only custom_vjp, so its residual
        # Jacobian must be reverse-mode regardless of the reactor's adjoint.
        use_forward = _forward_jac(cfg, fm)
        _jac = (jax.jacfwd if use_forward else jax.jacrev)(_full_residual, argnums=0)
        _res_core = _cached_jit(("gn_res",) + struct_key, lambda: jax.jit(_full_residual))
        _jac_core = _cached_jit(("gn_jac", use_forward) + struct_key, lambda: jax.jit(_jac))

        def _res_call(theta):
            return _res_core(theta, *data, sigma_box[0]) / jnp.sqrt(scale_box[0])

        def _jac_call(theta):
            return _jac_core(theta, *data, sigma_box[0]) / jnp.sqrt(scale_box[0])

        res_j = _res_call
        jac_j = _jac_call

    return _ObjectiveBundle(
        obj_value_and_grad,
        res_j,
        jac_j,
        use_forward,
        sigma_hat_of,
        set_sigma_hat,
        scale_box,
        data_mean_square=problem.data_mean_square,
        objective_value_and_grad=_obj_vg_jit,
        untransformed=np.array(
            [t == "none" for t in problem.transforms]
            + [False] * (problem.m_ic_theta * problem.n_datasets)
        ),
    )


def _check_start_gradient(cfg: _FitConfig, bundle: _ObjectiveBundle, theta0, *, stable=True):
    """Evaluate the gradient / Jacobian once at the start point and fail loudly
    (with the remedy) if it is non-finite -- a stiff reverse-mode adjoint
    overflowing -- rather than letting the optimizer wander on NaNs. ``stable``
    says whether the fitted object takes the stable adjoint, which is then advised."""
    jac_j = bundle.jac_j
    assert cfg.optimizer != "gauss_newton" or jac_j is not None, "built for gauss_newton"
    try:
        if jac_j is not None and cfg.optimizer == "gauss_newton":
            probe = jac_j(jnp.asarray(theta0))
        else:
            _v0, probe = bundle.value_and_grad(jnp.asarray(theta0))
    except Exception as exc:
        if not _is_solve_failure(exc):
            raise
        raise RuntimeError(
            "Calibration failed: the forward solve failed at the starting guess, "
            "before the optimiser took a step. Check the initial parameters and "
            "initial state, or start from a better guess. The solve error is the "
            "direct cause above."
        ) from exc
    # Forward-mode only enters through the Gauss-Newton Jacobian; L-BFGS-B always
    # uses a reverse scalar gradient, so its cap-free fix is the stable adjoint.
    on_finite_path = cfg.gradient == "stable_adjoint" or (
        cfg.ad_mode == "forward" and cfg.optimizer == "gauss_newton"
    )
    if on_finite_path:
        method = "stable" if cfg.gradient == "stable_adjoint" else "through_solve"
        remedy = (
            "It was already on a finite-by-construction path "
            f"(diff=DifferentiationConfig(mode={cfg.ad_mode!r}, method={method!r}), "
            f"OptimizerConfig(method={cfg.optimizer!r})); check the model, data, "
            "and parameter ranges."
        )
    else:
        offer = f"{STABLE_REVERSE_DIFF} (cap-free reverse-mode, handled internally), or "
        remedy = (
            f"Pass {offer if stable else ''}{GAUSS_NEWTON_OPTIMIZER} with "
            f"{FORWARD_THROUGH_SOLVE_DIFF} (forward-mode, finite through a stiff "
            f"solve). {'Neither' if stable else 'It'} needs {'' if stable else 'no '}diffrax "
            "or a dtmax cap in your code."
        )
    check_finite_gradient(probe, what="calibration gradient", remedy=remedy)
