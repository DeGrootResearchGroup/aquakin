"""Starting points, optimizer bounds and the multistart loop."""

from __future__ import annotations

import warnings
from collections import namedtuple
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares, minimize

from aquakin.integrate._solver import StepBudgetError
from aquakin.integrate._transforms import stack_scalars, to_unconstrained
from aquakin.integrate.calibration.loss import _objective_scale

if TYPE_CHECKING:
    from aquakin.integrate.calibration.objective import _FitConfig, _ObjectiveBundle
    from aquakin.integrate.calibration.problem import _CalibrationProblem


# Uniform optimiser output so the multistart loop and downstream code are
# agnostic to which backend (L-BFGS-B or Gauss-Newton least-squares) ran.
_OptOut = namedtuple("_OptOut", "x fun success message nit")


def _scale_objective(bundle: _ObjectiveBundle, x_start) -> None:
    """Set the factor the optimiser's objective is divided by from its value
    at ``x_start`` (see :func:`_objective_scale`; only ``loss="mse"`` is
    scaled, which a bundle marks with a ``data_mean_square``).

    Each start of a multistart is scaled by its own starting loss, so a start
    runs exactly as it would as the only start of a fit, and an explicit start
    list returns what the best of separate fits from its starts would. A start
    whose solve fails is left unscaled: the multistart runner reports that
    failure."""
    if bundle.data_mean_square is None:
        return
    try:
        value = bundle.value_and_grad(jnp.asarray(x_start))[0]
    except Exception as exc:
        if not _is_solve_failure(exc):
            raise
        bundle.scale_box[0] = 1.0
        return
    start_loss = float(value) * bundle.loss_scale
    bundle.scale_box[0] = _objective_scale(bundle.data_mean_square, start_loss)


# A coordinate this far from 1 either way is scaled (see _coordinate_scale).
_ORDINARY_SIZE = (1e-3, 1e3)


def _coordinate_scale(untransformed, x_start) -> np.ndarray:
    """What each coordinate is divided by for the optimizer, from its size at the start.

    SciPy's gradient tests are absolute: L-BFGS-B and least squares stop when no
    entry of the gradient, in the loss per unit of the coordinate, is above a
    tolerance. That gradient falls as the parameter's size grows, so a rate constant
    near 1e9 1/(M s) with no transform passed at any start, which came back as
    converged; and the first step is one unit, which for a constant near 1e-6 is far
    out of range. In coordinates of order 1 both are relative to the parameter.

    Parameters
    ----------
    untransformed : np.ndarray or None
        Which coordinates are a parameter's own value, shape ``(n_theta,)``; the
        others (a logarithm, a log-odds) have no unit. ``None``: none is.
    x_start : np.ndarray
        The start, shape ``(n_theta,)``.

    Returns
    -------
    np.ndarray
        Shape ``(n_theta,)``: 1 for a coordinate with no unit, at zero, or of a size
        within ``_ORDINARY_SIZE``, where the tests work, and otherwise the power of 2
        nearest its size, so that scaling and unscaling are exact.
    """
    x = np.abs(np.asarray(x_start, dtype=float))
    scale = np.ones_like(x)
    if untransformed is not None:
        low, high = _ORDINARY_SIZE
        far = np.asarray(untransformed) & (x > 0.0) & ((x < low) | (x > high))
        scale[far] = 2.0 ** np.round(np.log2(x[far]))
    return scale


# Outer iterations of the Gauss-Newton noise re-estimation (``sigma="estimate"``);
# each is a warm-started least-squares solve, and the noise level typically
# settles in a handful.
_IRLS_MAX_ITER = 50


def _optimizer_bounds(problem: _CalibrationProblem, rate_theta0):
    """Box bounds in unconstrained space.

    Rate dims carry the absolute bounds ``problem.rate_bounds`` (model-declared
    and/or explicit, already mapped through each transform), intersected with
    ``theta0 +/- param_halfwidth`` when that is given; the halfwidth box is
    centred on the start moved inside the absolute bounds, so the intersection
    is never empty. Free-IC dims are log-bounded by ``ic_bounds`` (one pair, or
    one per pool), and unbounded for a ``fixed_total`` split.
    Returns ``(bounds, lb, ub, ls_bounds, has_bounds)`` -- ``bounds`` the
    L-BFGS-B list (``None`` if unbounded), ``ls_bounds`` the least-squares
    ``(lb, ub)`` pair."""
    rate_th0 = np.asarray(rate_theta0, dtype=float)
    if problem.rate_bounds is not None:
        rate_lb = np.asarray(problem.rate_bounds[0], dtype=float)
        rate_ub = np.asarray(problem.rate_bounds[1], dtype=float)
    else:
        rate_lb = np.full(problem.n_rate, -np.inf)
        rate_ub = np.full(problem.n_rate, np.inf)
    if problem.param_halfwidth is not None:
        centre = np.clip(rate_th0, rate_lb, rate_ub)
        rate_lb = np.maximum(rate_lb, centre - problem.param_halfwidth)
        rate_ub = np.minimum(rate_ub, centre + problem.param_halfwidth)
    if problem.ic_fixed_total:
        # The log-ratio coordinates of a split are unbounded (softmax keeps every
        # pool positive and the total fixed).
        n_ic = problem.m_ic_theta * problem.n_datasets
        ic_lb = np.full(n_ic, -np.inf)
        ic_ub = np.full(n_ic, np.inf)
    else:
        # ``ic_bounds`` is one (lo, hi) pair or per-pool (lo, hi) arrays.
        lo = np.broadcast_to(np.asarray(problem.ic_bounds[0], dtype=float), (problem.m_ic,))
        hi = np.broadcast_to(np.asarray(problem.ic_bounds[1], dtype=float), (problem.m_ic,))
        ic_lb = np.tile(np.log(lo), problem.n_datasets)
        ic_ub = np.tile(np.log(hi), problem.n_datasets)
    lb = np.concatenate([rate_lb, ic_lb])
    ub = np.concatenate([rate_ub, ic_ub])
    has_bounds = bool(np.isfinite(lb).any() or np.isfinite(ub).any())
    if has_bounds:
        bounds = [
            (None if not np.isfinite(lo) else float(lo), None if not np.isfinite(hi) else float(hi))
            for lo, hi in zip(lb, ub, strict=True)
        ]
    else:
        bounds = None
    return bounds, lb, ub, (lb, ub), has_bounds


def _clip_start(problem: _CalibrationProblem, theta0, opt_bounds):
    """Move the start inside the optimiser bounds, warning (by name) for any
    free rate parameter whose starting value lay outside its bounds."""
    _bounds, lb, ub, _ls, has_bounds = opt_bounds
    if not has_bounds:
        return theta0
    th = np.asarray(theta0, dtype=float)
    clipped = np.clip(th, lb, ub)
    outside = [problem.free_params[i] for i in range(problem.n_rate) if clipped[i] != th[i]]
    if outside:
        warnings.warn(
            f"calibrate: the starting value of {outside} lies outside its bounds; "
            "the optimiser starts from the nearest bound instead.",
            RuntimeWarning,
            stacklevel=4,  # past _initial_point and the calibrate entry point
        )
    return jnp.asarray(clipped)


_SOLVE_FAILURE_HINT = (
    "This usually means the optimiser stepped into a stiff or infeasible region "
    "of parameter space. Bound the rate constants with "
    "OptimizerConfig(bounds={name: (lo, hi)}) or "
    "OptimizerConfig(param_halfwidth=...) (e.g. np.log(100) for two decades "
    "either side of the start), start from a better initial guess, or tighten "
    "the free_ic bounds."
)


def _is_solve_failure(exc: BaseException) -> bool:
    """Whether ``exc`` is a runtime failure of the forward solve (as opposed to
    a programming error).

    A solve that goes bad inside compiled code (a non-finite linear solve, a
    step-count overrun) is reported through ``equinox.error_if``, which raises
    from a host callback. It reaches Python either as equinox's own runtime
    error or, under a plain ``jax.jit``, wrapped in a JAX runtime error (or a
    ``ValueError`` on older JAX) whose message carries the callback failure.
    A solve checked on the host that ran out of steps raises
    :class:`~aquakin.integrate.StepBudgetError`.
    """
    if isinstance(exc, StepBudgetError):
        return True
    if type(exc).__name__ in ("EquinoxRuntimeError", "_EquinoxRuntimeError"):
        return True
    return isinstance(exc, (RuntimeError, ValueError)) and "Callback error" in str(exc)


def _caused_by_solve_failure(exc: BaseException) -> bool:
    """Whether ``exc`` is a solve failure (:func:`_is_solve_failure`) or was
    raised from one: a fit whose every start failed, or whose starting guess
    did not solve, raises a ``RuntimeError`` with remedies, chained to the
    solve failure behind it."""
    seen = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        if _is_solve_failure(link):
            return True
        seen.add(id(link))
        link = link.__cause__
    return False


def _resolve_starts(problem: _CalibrationProblem, starts) -> list:
    """The explicit ``OptimizerConfig.starts`` as unconstrained rate-theta
    vectors. Each entry is a full physical parameter vector (only the free
    entries are read) or a ``{name: value}`` dict over free parameters overlaid
    on ``p0_full``."""
    if isinstance(starts, (np.ndarray, jnp.ndarray)) and np.ndim(starts) == 1:
        raise ValueError(
            "optimizer.starts must be a list of starts (vectors or dicts), not a "
            "single vector; pass initial_params for one start."
        )
    starts = list(starts)  # not empty: _check_start_args refused that
    model = problem.model
    n_params = int(problem.p0_full.shape[0])
    out = []
    for s_i, start in enumerate(starts):
        if isinstance(start, dict):
            p = problem.p0_full
            for name, value in start.items():
                if name not in problem.free_params:
                    raise ValueError(
                        f"optimizer.starts[{s_i}]: '{name}' is not a free parameter; "
                        f"a start sets free parameters only ({problem.free_params})."
                    )
                p = p.at[model.param_index[name]].set(float(value))
        else:
            p = jnp.asarray(start, dtype=float)
            if p.shape != (n_params,):
                raise ValueError(
                    f"optimizer.starts[{s_i}] has shape {p.shape}; a vector start must "
                    f"be a full parameter vector of shape ({n_params},), or pass a "
                    "{name: value} dict."
                )
        for name, t in zip(problem.free_params, problem.transforms, strict=True):
            v = float(p[model.param_index[name]])
            if (t == "positive_log" and v <= 0.0) or (t == "logit" and not 0.0 < v < 1.0):
                raise ValueError(
                    f"optimizer.starts[{s_i}]: '{name}' = {v} is outside the domain "
                    f"of its transform {t!r}."
                )
        out.append(
            stack_scalars(
                [
                    to_unconstrained(p[model.param_index[name]], t)
                    for name, t in zip(problem.free_params, problem.transforms, strict=True)
                ]
            )
        )
    return out


def _lbfgsb_from(
    cfg: _FitConfig, bundle: _ObjectiveBundle, bounds, tick, x_start, scale
) -> _OptOut:
    """One L-BFGS-B run from ``x_start``, in coordinates divided by ``scale``;
    ``tick`` is called per evaluation."""
    if bounds is not None:
        bounds = [
            tuple(None if edge is None else edge / s for edge in pair)
            for pair, s in zip(bounds, scale, strict=True)
        ]

    def _np_loss_and_grad(z):
        tick()
        val, grad = bundle.value_and_grad(jnp.asarray(z * scale))
        return float(val), np.asarray(grad) * scale

    r = minimize(
        _np_loss_and_grad,
        np.asarray(x_start) / scale,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": cfg.max_iter, "gtol": cfg.tol},
    )
    x = np.asarray(r.x) * scale
    return _OptOut(x, float(r.fun), bool(r.success), str(r.message), int(r.nit))


def _lsq_from(cfg: _FitConfig, bundle: _ObjectiveBundle, ls_bounds, tick, x0, scale):
    """One trust-region least-squares run from ``x0``, in coordinates divided by
    ``scale``; ``tick`` is called per residual evaluation.

    Returns
    -------
    tuple
        The solution, scipy's result (its ``x`` in the scaled coordinates) and the
        iteration count.
    """

    res_j, jac_j = bundle.res_j, bundle.jac_j
    assert res_j is not None and jac_j is not None, "built for the gauss_newton optimizer"

    def _residual(z):
        tick()
        return np.asarray(res_j(jnp.asarray(z * scale)), dtype=float)

    r = least_squares(
        _residual,
        np.asarray(x0) / scale,
        jac=lambda z: np.asarray(jac_j(jnp.asarray(z * scale)), dtype=float) * scale,  # pyright: ignore[reportArgumentType] -- the stubs list only the string choices; least_squares documents a callable jac too
        method="trf",
        bounds=tuple(np.asarray(edge) / scale for edge in ls_bounds),
        max_nfev=cfg.max_iter,
        xtol=cfg.tol,
        ftol=cfg.tol,
    )
    # ``n_iter`` reports optimiser ITERATIONS, consistent with L-BFGS-B's
    # ``nit``. scipy.least_squares exposes no iteration count, so use the
    # Jacobian-evaluation count ``njev`` (~one per trust-region iteration).
    n_iter = int(r.njev) if r.njev is not None else int(r.nfev)
    return np.asarray(r.x) * scale, r, n_iter


def _concentrated_from(
    cfg: _FitConfig, bundle: _ObjectiveBundle, ls_bounds, tick, x_start, scale
) -> _OptOut:
    """The concentrated-likelihood fit from ``x_start``, in coordinates divided by ``scale``.

    Alternates a least-squares solve at a fixed noise level with re-estimating
    it from the residuals. At the fixed point the weighted-least-squares
    gradient equals the gradient of the concentrated objective, so this is a
    stationary point of it.
    """
    sigma_hat_of, set_sigma_hat = bundle.sigma_hat_of, bundle.set_sigma_hat
    assert sigma_hat_of is not None and set_sigma_hat is not None, "built for sigma='estimate'"
    x = np.asarray(x_start, dtype=float)
    sig = np.asarray(sigma_hat_of(x))
    n_iter_total, converged = 0, False
    for _ in range(_IRLS_MAX_ITER):
        set_sigma_hat(sig)
        x, r, n_it = _lsq_from(cfg, bundle, ls_bounds, tick, x, scale)
        n_iter_total += n_it
        sig_new = np.asarray(sigma_hat_of(x))
        converged = bool(np.max(np.abs(sig_new / sig - 1.0)) <= max(cfg.tol, 1e-12))
        sig = sig_new
        if converged:
            break
    set_sigma_hat(sig)
    message = str(r.message) if converged else "noise re-estimation did not converge"
    fun = float(bundle.value_and_grad(jnp.asarray(x))[0])
    return _OptOut(x, fun, bool(r.success) and converged, message, n_iter_total)


def _run_scaled(cfg: _FitConfig, bundle: _ObjectiveBundle, opt_bounds, tick, x_start, scale):
    """One optimizer run from ``x_start`` in coordinates divided by ``scale``, by
    ``cfg.optimizer`` and, for least squares, by whether the noise level is estimated."""
    bounds, _lb, _ub, ls_bounds, _has = opt_bounds
    if cfg.optimizer == "lbfgsb":
        return _lbfgsb_from(cfg, bundle, bounds, tick, x_start, scale)
    if bundle.sigma_hat_of is None:
        x, r, n_iter_ls = _lsq_from(cfg, bundle, ls_bounds, tick, x_start, scale)
        return _OptOut(x, float(r.cost), bool(r.success), str(r.message), n_iter_ls)
    return _concentrated_from(cfg, bundle, ls_bounds, tick, x_start, scale)


# A scaled run that lowers the loss by less than this part of it has gone nowhere.
_NO_PROGRESS = 1e-3


def _unless_unsolved(run):
    """``(run(), None)``, or ``(None, error)`` when its forward solve failed
    (:func:`_is_solve_failure`); any other error propagates."""
    try:
        return run(), None
    except Exception as exc:
        if not _is_solve_failure(exc):
            raise
        return None, exc


def _optimize_from(cfg: _FitConfig, bundle: _ObjectiveBundle, opt_bounds, tick, x_start):
    """One optimizer run from ``x_start``, in the coordinates of :func:`_coordinate_scale`.

    From a start millions of times too small the loss hardly changes within a step of
    the parameter's own size, so a scaled run stops there. One that has gone nowhere
    is therefore repeated in the parameters' own units, whose first step is longer,
    and the lower loss of the two is kept. A fit that starts at its optimum pays for
    that second run with a few evaluations."""
    scale = _coordinate_scale(bundle.untransformed, x_start)
    out = _run_scaled(cfg, bundle, opt_bounds, tick, x_start, scale)
    if np.all(scale == 1.0):
        return out
    start_loss = float(bundle.value_and_grad(jnp.asarray(x_start))[0])
    if start_loss - out.fun > _NO_PROGRESS * max(abs(start_loss), 1.0):
        return out
    ones = np.ones_like(scale)
    own, _exc = _unless_unsolved(lambda: _run_scaled(cfg, bundle, opt_bounds, tick, x_start, ones))
    return own if own is not None and own.fun < out.fun else out


def _jittered_starts(cfg: _FitConfig, theta0, opt_bounds):
    """The restarts ``1 .. n_starts - 1`` around ``theta0``, as ``(index, theta)``.

    Default: a single Gaussian stream of scale ``jitter`` seeded once.
    ``jitter_schedule`` (a tuple of scales): start s uses scale
    schedule[(s-1) % len] with its own generator (seed + s). Each start is
    clipped to the bounds. The starts are drawn one at a time, as the caller
    asks for them.
    """
    bounds, lb, ub, _ls_bounds, _has = opt_bounds
    theta0_np = np.asarray(theta0)
    seq_rng = None if cfg.jitter_schedule else np.random.default_rng(cfg.seed)
    for s in range(1, cfg.n_starts):
        if cfg.jitter_schedule:
            jit = cfg.jitter_schedule[(s - 1) % len(cfg.jitter_schedule)]
            noise = np.random.default_rng(cfg.seed + s).normal(0.0, jit, size=theta0_np.shape)
        else:
            assert seq_rng is not None, "made above when there is no jitter schedule"
            noise = seq_rng.normal(0.0, cfg.jitter, size=theta0_np.shape)
        perturbed = theta0_np + noise
        if bounds is not None:
            perturbed = np.clip(perturbed, lb, ub)
        yield s, perturbed


def _report_failures(failures, n_run: int, result: _OptOut | None, *, explicit: bool) -> _OptOut:
    """Raise when every start's solve failed; warn when some did; return the
    best start's result, which is then there.

    ``failures`` holds ``(start index, exception)`` pairs; ``explicit`` says
    the starts were ``OptimizerConfig.starts``. The warning names the caller of
    :func:`calibrate` (as it did when this was inline in
    :func:`_run_multistart`, one frame shallower).
    """
    if result is None:
        what = "the optimiser run" if n_run == 1 else f"all {n_run} optimiser starts"
        raise RuntimeError(
            f"Calibration failed: the forward solve failed in {what}, at a parameter "
            f"point the optimiser reached. {_SOLVE_FAILURE_HINT} The first solve "
            "error is the direct cause above."
        ) from failures[0][1]
    if failures:
        idx = ", ".join(str(s) for s, _exc in failures)
        which = "indexing optimizer.starts" if explicit else "0 is the unperturbed start"
        warnings.warn(
            f"calibrate: the forward solve failed in {len(failures)} of {n_run} "
            f"optimiser starts (start index {idx}; {which}); "
            f"they were skipped and the best remaining start was kept. {_SOLVE_FAILURE_HINT}",
            RuntimeWarning,
            stacklevel=4,
        )
    return result


def _run_multistart(
    cfg: _FitConfig, bundle: _ObjectiveBundle, theta0, opt_bounds, starts=None, progress=None
) -> _OptOut:
    """Run the optimiser from the start point, then from ``n_starts - 1``
    deterministic jittered restarts, keeping the lowest finite loss. With an
    explicit ``starts`` list (full unconstrained theta vectors), run from each
    of those instead (``theta0`` is then unused).

    ``progress`` (see :mod:`aquakin.progress`) is told of every objective
    evaluation, so a caller can follow the fit and cancel it between two.

    A start whose forward solve fails part-way (see :func:`_is_solve_failure`)
    is skipped with a ``RuntimeWarning``; if every start fails, a
    ``RuntimeError`` with remedies is raised, chained to the first failure.
    """
    from aquakin.progress import report

    bounds, lb, ub, _ls_bounds, _has = opt_bounds
    n_planned = len(starts) if starts is not None else cfg.n_starts
    evaluations = [0]
    current = [0]

    def _tick():
        evaluations[0] += 1
        report(
            progress,
            "fit",
            evaluations[0],
            None,
            f"start {current[0] + 1} of {n_planned}, evaluation {evaluations[0]}",
        )

    failures = []  # (start index, exception) of starts whose solve failed

    def _try_from(s, x_start):
        current[0] = s

        def run():
            _scale_objective(bundle, x_start)
            return _optimize_from(cfg, bundle, opt_bounds, _tick, x_start)

        out, exc = _unless_unsolved(run)
        if out is None:
            failures.append((s, exc))
            return None
        # Starts may run at different scales: compare them on the loss itself.
        return out._replace(fun=out.fun * bundle.loss_scale)

    def _better(cand, best):
        # A finite loss beats a non-finite one, which a start ending at NaN
        # would otherwise keep, since nothing compares below NaN.
        if best is None or not np.isfinite(best.fun):
            return best is None or np.isfinite(cand.fun)
        return bool(np.isfinite(cand.fun) and cand.fun < best.fun)

    if starts is not None:
        result = None
        for s, x_start in enumerate(starts):
            x_np = np.asarray(x_start, dtype=float)
            if bounds is not None:
                x_np = np.clip(x_np, lb, ub)
            cand = _try_from(s, x_np)
            if cand is not None and _better(cand, result):
                result = cand
        n_run = len(starts)
    else:
        result = _try_from(0, theta0)
        n_run = cfg.n_starts
    if starts is None and cfg.n_starts > 1:
        for s, perturbed in _jittered_starts(cfg, theta0, opt_bounds):
            cand = _try_from(s, perturbed)
            if cand is None:
                continue
            if _better(cand, result):
                result = cand
    return _report_failures(failures, n_run, result, explicit=starts is not None)
