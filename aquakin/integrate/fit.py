"""Lightweight least-squares parameter fitting via JAX autodiff (deprecated).

:func:`fit` is deprecated in favour of :func:`aquakin.calibrate`, which gives the
same point estimate with ``priors=None, laplace=False``. A box-constrained sum-of-squares fitter (SciPy L-BFGS-B over a Diffrax adjoint
gradient) for a single batch. It is the quick point-estimate sibling of the full
:func:`aquakin.calibrate` path (which adds parameter transforms, priors, a
Laplace posterior, free initial conditions, and multi-batch support); prefer
``calibrate`` for anything beyond a point fit.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from aquakin.integrate._common import Reactor, native_time_factor
from aquakin.integrate._config import on_inlet_clock
from aquakin.integrate.calibration.fit_check import (
    FitCase,
    check_fit,
    failed_message,
    fit_remedy,
)
from aquakin.integrate.calibration.loss import _data_mean_square, _objective_scale
from aquakin.integrate.calibration.multistart import unless_unsolved
from aquakin.integrate.calibration.problem import _check_dataset
from aquakin.integrate.checks import CheckReport, warn_checked
from aquakin.integrate.reactor_parameters import parameter_model, parameter_vector

_DEPRECATED = (
    "fit() is deprecated and will be removed in a future release: call "
    "aquakin.calibrate(reactor, C0, observations, t_obs, free_params, "
    "priors=None, laplace=False) for the same point estimate. Its loss is "
    "the mean squared error rather than the sum, and it leaves NaN "
    "observations out of the fit rather than refusing them."
)
"""What :func:`fit` warns: it is deprecated, and the call that replaces it."""


@dataclass
class FitResult:
    """
    Result of :func:`fit`.

    Attributes
    ----------
    params : jnp.ndarray
        Full parameter vector after optimization (fixed params unchanged).
    params_named : dict[str, float]
        Convenience mapping ``namespaced_name -> value`` for the free params.
    loss : float
        Final loss (sum of squared residuals), in the square of the data's
        unit.
    converged : bool
        Whether scipy's optimizer reported success, and no check of its answer failed.
    message : str
        Optimizer status message, or the reasons a check failed.
    n_iter : int
        Number of iterations taken.
    check : CheckReport, optional
        What a check of the fit found, apart from the search, as
        :attr:`CalibrationResult.check` says it; ``None`` with ``check=False``, and for a
        search that did not finish.
    """

    params: jnp.ndarray
    params_named: dict[str, float]
    loss: float
    converged: bool
    message: str
    n_iter: int
    check: CheckReport | None = None


def fit(
    reactor: Reactor,
    C0: jnp.ndarray,
    observations: jnp.ndarray,
    t_obs: jnp.ndarray,
    free_params: list[str],
    *,
    method: str = "adjoint",
    initial_params: jnp.ndarray | None = None,
    observed_species: list[str] | None = None,
    time_unit: str | None = None,
    check: bool = True,
) -> FitResult:
    """
    Least-squares fit of selected parameters to time-series observations.

    .. deprecated::
       ``fit`` will be removed in a future release. Call
       ``aquakin.calibrate(reactor, C0, observations, t_obs, free_params,
       priors=None, laplace=False)`` instead, with the same ``initial_params``,
       ``observed_species`` and ``time_unit``: it reaches the same optimum.
       ``priors=None`` leaves out the priors a model declares, which ``fit``
       never applied.

    This is the lightweight fitter: box-constrained sum-of-squares least squares
    on a single batch, with no parameter transforms, priors, Laplace posterior,
    free initial conditions, or multi-batch support. For anything beyond a quick
    point estimate, prefer :func:`aquakin.calibrate` (use
    ``calibrate(..., laplace=False)`` for a bare point fit) --- it is a strict
    superset of this function.

    .. note::
       The reported losses are **not comparable** between the two. ``fit``
       reports :attr:`FitResult.loss` as the **sum** of squared residuals
       (SciPy ``least_squares`` cost), whereas ``calibrate`` with ``loss="mse"``
       reports the **mean** squared error. The optima coincide (a positive
       constant factor does not move the minimizer); only the absolute loss
       value differs in scale.

    Parameters
    ----------
    reactor : BatchReactor
        The reactor to integrate. (Only batch reactors are supported here; the
        PFR case can be wrapped analogously.)
    C0 : jnp.ndarray
        Initial concentration vector.
    observations : jnp.ndarray
        Observed values. Shape ``(n_t, n_observed)`` or ``(n_t,)``. A ``NaN``
        is refused: ``fit`` has no missing-data support, whereas
        :func:`aquakin.calibrate` masks ``NaN`` observations.
    t_obs : jnp.ndarray
        Observation times, shape ``(n_t,)``. ``C0`` is taken to be the state
        at ``t = 0``; integration runs from ``0`` to ``t_obs[-1]`` and the
        solution is sampled at ``t_obs``. In the model's native time unit
        unless ``time_unit`` is given.
    free_params : list[str]
        Namespaced parameter names to optimize. Other parameters are held at
        their default (or ``initial_params``) values.
    method : str
        Currently only ``"adjoint"`` is supported, which uses Diffrax's
        recursive-checkpoint adjoint via :func:`jax.grad` and SciPy L-BFGS-B.
    initial_params : jnp.ndarray, optional
        Starting parameter vector. Defaults to ``reactor.model.default_parameters()``.
    observed_species : list[str], optional
        Species names corresponding to columns of ``observations``. If
        ``None``, ``observations`` is assumed to be over all species in
        model order.
    time_unit : str, optional
        The time unit ``t_obs`` is expressed in (``"s"``, ``"min"``, ``"h"``,
        ``"d"``), matching :meth:`BatchReactor.solve`. ``t_obs`` is converted
        into the model's native (rate-constant) time unit before the solve, so
        a user who standardizes on e.g. hours can pass the same hour-valued
        ``t_obs`` here as to ``solve``. Default ``None`` interprets ``t_obs`` in
        the native unit. The fitted rate constants are always in native units.
    check : bool, optional
        Check the finished fit apart from the search (default ``True``), as
        :func:`aquakin.calibrate` does.

    Returns
    -------
    FitResult

    Warns
    -----
    DeprecationWarning
        Always: ``fit`` is deprecated in favour of :func:`aquakin.calibrate`.
    CheckWarning
        When the fit failed its check.

    Notes
    -----
    Box bounds are applied per parameter from each parameter's declared
    ``bounds``. A free parameter without declared bounds is left unbounded
    (``(-inf, +inf)``) while the others keep their boxes; a warning is emitted
    in that mixed case. If no free parameter has bounds, the solve is fully
    unconstrained.

    The optimizer minimizes the loss divided by its value at the start (when
    that is below 1), as :func:`aquakin.calibrate` does for ``loss="mse"``:
    SciPy's stopping tests are absolute below 1, so on data of order 1e-6
    (concentrations in mol/L) the unscaled loss would stop at the start. The
    scale does not move the minimum, and :attr:`FitResult.loss` is unscaled.
    """
    warnings.warn(_DEPRECATED, DeprecationWarning, stacklevel=2)
    if method != "adjoint":
        raise ValueError(f"Unknown fit method {method!r}; only 'adjoint' is supported.")
    if not free_params:
        raise ValueError("free_params must be non-empty.")

    model = parameter_model(reactor)
    p0_full = parameter_vector(model, initial_params)

    free_indices = []
    for name in free_params:
        if name not in model.param_index:
            raise KeyError(f"Unknown parameter '{name}'. Available: {model.parameters}")
        free_indices.append(model.param_index[name])
    free_indices_arr = jnp.asarray(free_indices)

    if observed_species is None:
        obs_species_indices = jnp.arange(model.n_species)
        n_observed = model.n_species
    else:
        obs_species_indices = jnp.asarray([model.species_index[s] for s in observed_species])
        n_observed = len(observed_species)
    t_obs, observations = _check_dataset(
        t_obs,
        observations,
        n_observed,
        what="species were specified",
        refuse_nan=(
            "fit() has no missing-data support: drop that observation's time, or "
            "use aquakin.calibrate, which masks NaN observations."
        ),
    )
    # Convert t_obs into the model's native (rate-constant) time unit, the same
    # way reactor.solve(time_unit=...) does, so the data axis and the rate
    # constants share a unit. native_time_factor raises if the model has no
    # declared native unit to convert to (no silent mismatch at this boundary).
    t_obs = t_obs * native_time_factor(model.time_unit, time_unit)

    t_span = (0.0, float(t_obs[-1]))
    solved = on_inlet_clock(reactor, time_unit)

    def loss_from_free(free_values):
        p = p0_full.at[free_indices_arr].set(free_values)
        sol = solved.solve(C0, params=p, t_span=t_span, t_eval=t_obs)
        pred = sol.C[:, obs_species_indices]
        return jnp.sum((pred - observations) ** 2)

    loss_value_and_grad = jax.jit(jax.value_and_grad(loss_from_free))

    # The optimizer sees the loss divided by its value at the start, so
    # L-BFGS-B's stopping tests, which are absolute below 1, are relative to
    # the starting misfit whatever the data's unit; the same scale calibrate()
    # applies (see _objective_scale). The floor is relative to the data's sum
    # of squares, matching this loss being a sum rather than a mean.
    x0_np = np.asarray(p0_full[free_indices_arr])
    start_loss = float(loss_value_and_grad(jnp.asarray(x0_np))[0])
    mean_square = _data_mean_square("mse", [observations])
    assert mean_square is not None, "the mse loss has a data mean square"
    data_sum_square = mean_square * observations.size
    loss_scale = _objective_scale(data_sum_square, start_loss)

    def _np_loss_and_grad(x_np):
        x = jnp.asarray(x_np)
        val, grad = loss_value_and_grad(x)
        return float(val) / loss_scale, np.asarray(grad) / loss_scale

    # Per-parameter bounds: each free parameter keeps its declared box bounds;
    # a parameter without declared bounds is left unbounded as (-inf, +inf)
    # rather than dropping every other parameter's bounds.
    bounds_list = []
    unbounded = []
    for name in free_params:
        b = model.parameter_bounds.get(name)
        if b is None:
            bounds_list.append((-np.inf, np.inf))
            unbounded.append(name)
        else:
            bounds_list.append((float(b[0]), float(b[1])))
    if unbounded and len(unbounded) < len(free_params):
        warnings.warn(
            "fit(): some free parameters have no declared bounds and are left "
            f"unbounded while the others stay bounded: {unbounded}. Declare "
            "bounds on these parameters to constrain them.",
            stacklevel=2,
        )
    # All free parameters unbounded => no box constraints at all.
    use_bounds = len(unbounded) < len(free_params)

    result = minimize(
        _np_loss_and_grad,
        x0_np,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds_list if use_bounds else None,
    )

    fitted = FitResult(
        params=p0_full.at[free_indices_arr].set(jnp.asarray(result.x)),
        params_named={name: float(v) for name, v in zip(free_params, result.x, strict=True)},
        loss=float(result.fun) * loss_scale,
        converged=bool(result.success),
        message=str(result.message),
        n_iter=int(result.nit),
    )
    if check and fitted.converged:
        size = data_sum_square / loss_scale
        _check(fitted, _np_loss_and_grad, (x0_np, result.x), bounds_list, size)
    return fitted


def _check(fitted: FitResult, loss_and_gradient, ends, bounds, data_loss: float) -> None:
    """Check a finished :func:`fit`: give ``fitted`` its ``check``, and, where that failed,
    take its ``converged`` back and warn.

    Takes the loss the optimizer saw, the start and the answer, the bounds as pairs, and the
    loss of a model that predicts zero."""
    lb, ub = np.array(bounds, dtype=float).T
    names = list(fitted.params_named)
    report = check_fit(
        FitCase(
            loss=lambda x: unless_unsolved(loss_and_gradient)(x)[0],
            gradient=lambda x: loss_and_gradient(x)[1],
            start=np.asarray(ends[0], dtype=float),
            answer=np.asarray(ends[1], dtype=float),
            own=np.ones(len(names), dtype=bool),
            lb=lb,
            ub=ub,
            names=names,
            data_loss=data_loss,
        )
    )
    fitted.check = report
    if report.status == "failed":
        fitted.converged, fitted.message = False, failed_message(report)
    warn_checked("The fit", report, fit_remedy(report))
