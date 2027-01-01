"""The loss and residual builders: missing-data masking, ``sigma`` handling and
observation-unit conversion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.tracing import is_traced
from aquakin.integrate.calibration.config import _VALID_LOSSES

# --- Loss factory ------------------------------------------------------


# Floor on a per-output sum of squared residuals in the concentrated likelihood,
# so an exact fit (SSE = 0, synthetic noise-free data) gives a finite objective.
_SSE_FLOOR = 1e-300


def _build_loss(
    loss_type: str,
    observations: jnp.ndarray,
    sigma: jnp.ndarray | Literal["estimate"] | None,
):
    """Return ``loss(pred) -> scalar``.

    ``pred`` and ``observations`` have shape ``(n_t, n_observed)``. ``NaN``
    entries of ``observations`` are missing: they are masked out of the loss
    (``mse`` / ``wmse`` average over the observed entries only). For the
    concentrated likelihood (``loss_type="nll"`` with ``sigma="estimate"``) it
    returns the per-output sum of squared residuals over the observed entries,
    shape ``(n_observed,)``, which :func:`_data_term` sums over the datasets
    before taking the log.
    """
    missing = _missing_mask(observations)
    if isinstance(sigma, str):  # "estimate", the one string _coerce_sigma passes
        if loss_type != "nll":
            raise ValueError('sigma="estimate" requires loss="nll".')
        _obs, gap = _fill_missing(observations, missing)

        def _sse(pred):
            return jnp.sum(gap(pred) ** 2, axis=0)

        return _sse
    if missing is not None:
        return _build_masked_loss(loss_type, observations, sigma, missing)
    if loss_type == "mse":

        def _loss(pred):
            return jnp.mean((pred - observations) ** 2)

        return _loss
    if loss_type == "wmse":
        if sigma is None:
            raise ValueError("loss='wmse' requires a sigma argument.")
        sig = sigma

        def _loss(pred):
            return jnp.mean(((pred - observations) / sig) ** 2)

        return _loss
    if loss_type == "nll":
        if sigma is None:
            raise ValueError("loss='nll' requires a sigma argument.")
        sig = sigma

        def _loss(pred):
            return jnp.sum(jnp.log(sig) + (pred - observations) ** 2 / (2.0 * sig**2))

        return _loss
    raise ValueError(f"Unknown loss {loss_type!r}; choose one of {_VALID_LOSSES}.")


def _build_residual(
    loss_type: str,
    observations: jnp.ndarray,
    sigma: jnp.ndarray | Literal["estimate"] | None,
):
    """Return ``residual(pred) -> 1-D array`` whose half-sum-of-squares equals
    the (theta-dependent part of the) scalar loss from :func:`_build_loss`.

    This lets the Laplace covariance use the Gauss-Newton / Fisher Hessian
    ``H = J^T J`` (``J`` the residual Jacobian), which needs only first-order
    AD through the solve --- unlike the full Hessian, whose forward-over-reverse
    pass hits the adjoint's ``custom_vjp`` and whose second-order solve is
    unreliable. For ``nll`` this ``H`` is exactly the Fisher information.
    """
    obs = observations
    missing = _missing_mask(observations)
    if isinstance(sigma, str):  # "estimate", the one string _coerce_sigma passes
        if loss_type != "nll":
            raise ValueError('sigma="estimate" requires loss="nll".')
        # Raw (n_t, n_observed) residuals, zero at missing entries: the caller
        # divides each column by the current noise estimate.
        _obs, gap = _fill_missing(observations, missing)
        return gap
    if missing is not None:
        return _build_masked_residual(loss_type, observations, sigma, missing)
    if loss_type == "mse":
        scale = jnp.sqrt(2.0 / obs.size)

        def _resid(pred):
            return (scale * (pred - obs)).reshape(-1)

        return _resid
    if loss_type == "wmse":
        if sigma is None:
            raise ValueError("loss='wmse' requires a sigma argument.")
        scale = jnp.sqrt(2.0 / obs.size)

        def _resid(pred):
            return (scale * (pred - obs) / sigma).reshape(-1)

        return _resid
    if loss_type == "nll":
        if sigma is None:
            raise ValueError("loss='nll' requires a sigma argument.")

        def _resid(pred):
            return ((pred - obs) / sigma).reshape(-1)

        return _resid
    raise ValueError(f"Unknown loss {loss_type!r}; choose one of {_VALID_LOSSES}.")


def _missing_mask(observations):
    """Boolean ``NaN`` mask of ``observations`` (missing entries), or ``None``
    when every entry is present (the unmasked loss is then used unchanged)."""
    obs = np.asarray(observations)
    if not np.issubdtype(obs.dtype, np.floating):
        return None
    nan = np.isnan(obs)
    return jnp.asarray(nan) if nan.any() else None


def _fill_missing(observations, missing):
    """``(obs_filled, gap)``: the observations with missing entries set to 0,
    and ``gap(pred)``, the difference ``pred - observations`` with exact zeros
    at the missing entries.

    A missing entry must add nothing to the loss *or* to its gradient, even
    when the prediction there is ``NaN`` or ``inf`` (an ``observation_fn`` such
    as ``log(C)`` evaluated where ``C = 0``). Multiplying by a 0/1 weight does
    not achieve that (``0 * NaN`` is ``NaN``), and neither does masking the
    output alone, since the derivative of the unselected branch of
    ``jnp.where`` still enters the gradient as ``0 * NaN``. So the prediction
    itself is replaced by the filled observation at a missing entry before the
    difference is formed: neither branch is then non-finite, and the
    derivative with respect to ``pred`` there is exactly 0. With no missing
    entries, the observations are returned unchanged and ``gap`` is the plain
    difference.
    """
    if missing is None:
        return observations, lambda pred: pred - observations
    obs_filled = jnp.where(missing, 0.0, observations)

    def _gap(pred):
        safe = jnp.where(missing, obs_filled, pred)
        return jnp.where(missing, 0.0, safe - obs_filled)

    return obs_filled, _gap


def _masked_parts(loss_type, observations, sigma, missing):
    """``(gap, sig, n_kept)`` for a loss with missing entries: the masked
    difference of :func:`_fill_missing`, ``sigma`` broadcast to the data shape
    with 1 at the missing entries (so a ``NaN``, zero or infinite noise level
    given for an entry that was not measured cannot reach the loss), and the
    number of observed entries."""
    if loss_type in ("wmse", "nll") and sigma is None:
        raise ValueError(f"loss={loss_type!r} requires a sigma argument.")
    if loss_type not in _VALID_LOSSES:
        raise ValueError(f"Unknown loss {loss_type!r}; choose one of {_VALID_LOSSES}.")
    _obs, gap = _fill_missing(observations, missing)
    sig = None
    if sigma is not None:
        sig = jnp.where(missing, 1.0, jnp.broadcast_to(sigma, observations.shape))
    return gap, sig, float(np.sum(~np.asarray(missing)))


def _build_masked_loss(loss_type, observations, sigma, missing):
    """:func:`_build_loss` with the ``NaN`` (missing) entries left out: each
    contributes exactly 0 to the value and to the gradient."""
    gap, sig, n_kept = _masked_parts(loss_type, observations, sigma, missing)
    if loss_type == "mse":
        return lambda pred: jnp.sum(gap(pred) ** 2) / n_kept
    assert sig is not None, "_masked_parts refuses wmse and nll without a sigma"
    if loss_type == "wmse":
        return lambda pred: jnp.sum((gap(pred) / sig) ** 2) / n_kept
    # sig is 1 at a missing entry, so its log-normalizer term is 0 there.
    return lambda pred: jnp.sum(jnp.log(sig) + gap(pred) ** 2 / (2.0 * sig**2))


def _build_masked_residual(loss_type, observations, sigma, missing):
    """:func:`_build_residual` with zero residuals at the missing entries (so
    they add nothing to the Gauss-Newton / Fisher Hessian)."""
    gap, sig, n_kept = _masked_parts(loss_type, observations, sigma, missing)
    if loss_type == "mse":
        scale = jnp.sqrt(2.0 / n_kept)
        return lambda pred: (scale * gap(pred)).reshape(-1)
    assert sig is not None, "_masked_parts refuses wmse and nll without a sigma"
    if loss_type == "wmse":
        scale = jnp.sqrt(2.0 / n_kept)
        return lambda pred: (scale * gap(pred) / sig).reshape(-1)
    return lambda pred: (gap(pred) / sig).reshape(-1)


# A start whose ``"mse"`` misfit is below this fraction of the data's mean
# square (an RMS misfit 1e-8 of the data's RMS, below any integrator tolerance)
# already fits the data to the solver's precision: the objective is not scaled
# up past it, so round-off is not mistaken for misfit.
_SCALE_FLOOR = 1e-16


def _data_mean_square(loss_type: str, observations, sigmas=None) -> float | None:
    """The mean square of the observed entries over every dataset, in the loss's
    units: of the data for ``"mse"``, of the data over their ``sigma`` for
    ``"wmse"``, and ``None`` for another loss; see :func:`_objective_scale`.

    Parameters
    ----------
    loss_type : str
        The loss.
    observations : list of array-like
        The observations of each dataset (``NaN`` marks a missing entry).
    sigmas : list of array-like, optional
        The noise level of each dataset, broadcastable to its observations. Read
        for ``"wmse"``, which has no scale without it.

    Returns
    -------
    float or None
    """
    arrays = [np.asarray(o, dtype=float) for o in observations]
    if loss_type == "wmse" and sigmas is not None:
        pairs = zip(arrays, sigmas, strict=True)
        # A missing entry may have been given any sigma, so it is not divided by it.
        arrays = [o / np.where(np.isnan(o), 1.0, np.asarray(sig)) for o, sig in pairs]
    elif loss_type != "mse":
        return None
    values = np.concatenate([o.reshape(-1) for o in arrays])
    values = values[~np.isnan(values)]
    return float(np.mean(values**2)) if values.size else 0.0


def _objective_scale(data_mean_square: float | None, start_loss: float) -> float:
    """The fixed factor the optimizer's objective is divided by.

    SciPy's stopping tests are absolute once the objective is below 1: L-BFGS-B
    stops when a step lowers it by less than ``ftol * max(|f|, 1)`` or when the
    largest projected gradient entry is below ``tol``, and least squares has an
    absolute gradient test too. The ``"mse"`` loss carries the square of the
    data's unit, so on data of order 1e-6 (concentrations in mol/L) the loss and
    its gradient are below those thresholds at any start, and the optimizer
    returns the start unchanged while reporting convergence. So are those of
    ``"wmse"`` with a ``sigma`` far larger than the data. Dividing the
    objective by its value at the start makes the tests relative to the
    starting misfit, whatever the unit. A loss of 1 or more is already in
    SciPy's relative regime and is left unscaled, and the scale is never below
    ``_SCALE_FLOOR`` times the data's mean square, so a start that already fits
    to round-off is not scaled up to it.

    A constant factor does not move the minimum. It is applied only to what the
    optimizer sees: the reported loss and the Laplace posterior use the
    unscaled objective. ``"nll"`` is not scaled: ``sigma`` is the data's noise
    there, against which a prior is weighed, not only a weight.

    Parameters
    ----------
    data_mean_square : float or None
        :func:`_data_mean_square` of the problem (``None``: do not scale).
        :func:`aquakin.fit`, whose loss is a sum of squares, passes the data's
        sum of squares instead, so the floor stays relative to its loss.
    start_loss : float
        The objective at the optimizer's (first) start.

    Returns
    -------
    float
        ``min(1, max(start_loss, _SCALE_FLOOR * data_mean_square))``, or 1 when
        the loss is not scaled or that is not positive and finite.
    """
    if data_mean_square is None:
        return 1.0
    scale = min(1.0, max(float(start_loss), _SCALE_FLOOR * data_mean_square))
    return scale if np.isfinite(scale) and scale > 0.0 else 1.0


def _is_sigma_estimate(sigma) -> bool:
    """Whether ``sigma`` asks for the concentrated likelihood."""
    return isinstance(sigma, str) and sigma == "estimate"


def _observation_unit_factors(columns, units, what: str = "observation_units") -> np.ndarray | None:
    """Per-column factors from declared observation units to the model's.

    Parameters
    ----------
    columns : list of (str, str)
        One ``(name, model unit)`` pair per observed column, in column order.
    units : dict[str, str] or None
        ``name -> declared unit`` for the columns given in another unit. A name
        covers every column of that name.
    what : str, optional
        How an error names ``units``: the argument or field it came from.

    Returns
    -------
    np.ndarray or None
        ``x_model = factor * x_declared`` per column, or ``None`` when nothing
        is declared or every factor is exactly 1.

    Raises
    ------
    ValueError
        For a name that is not an observed column, a unit that is not a
        string or cannot be read, or one that cannot be converted to the
        model's (another quantity, or a model unit that is blank or
        unreadable).
    """
    from aquakin.utils.unit_parse import refusal_hint
    from aquakin.utils.units import conversion_factor

    if not units:
        return None
    names = [name for name, _ in columns]
    unknown = sorted(set(units) - set(names))
    if unknown:
        raise ValueError(
            f"{what} names {unknown}, which are not observed columns; "
            f"the observed columns are {sorted(set(names))}."
        )
    factors = np.ones(len(columns))
    for i, (name, model_unit) in enumerate(columns):
        if name not in units:
            continue
        unit = units[name]
        if not isinstance(unit, str):
            raise ValueError(f"{what}['{name}'] must be a string; got {unit!r}.")
        try:
            factor = conversion_factor(unit, model_unit)
        except ValueError as exc:
            raise ValueError(f"{what}['{name}']: {exc}") from None
        if factor is None:
            raise ValueError(
                f"{what}['{name}'] is '{unit}', and the model declares "
                f"'{model_unit}'; one of the two cannot be read, so the "
                f"values cannot be converted.{refusal_hint(f'{unit} {model_unit}')}"
            )
        factors[i] = factor
    return None if np.all(factors == 1.0) else factors


# The forms a fit's ``sigma`` takes: one value or array for every dataset, one
# per dataset (``None`` for a dataset without one), ``"estimate"``, or ``None``.
SigmaArg = ArrayLike | Sequence[ArrayLike | None] | Literal["estimate"] | None


def _convert_observations(observations, sigma: SigmaArg, factors) -> tuple[Any, SigmaArg]:
    """Observations (and an absolute ``sigma``) multiplied into model units.

    ``factors`` is the per-column array of :func:`_observation_unit_factors`.
    Works on one dataset or a list of them; a 1-D dataset is a single observed
    column. ``sigma`` keeps its form: a scalar becomes per-column when the
    factors differ, an array or a per-dataset list is scaled along its last
    axis, and ``"estimate"`` / ``None`` are left alone (an estimated noise level
    is reported in model units).
    """
    if factors is None:
        return observations, sigma
    f = jnp.asarray(factors)

    def scale(arr):
        arr = jnp.asarray(arr)
        if arr.ndim == 1 and f.shape[0] == 1:
            return arr * f[0]
        return arr * f

    multi = isinstance(observations, (list, tuple))
    if multi:
        observations = [scale(o) for o in observations]
    else:
        observations = scale(observations)

    # A list of sigmas is one per dataset only in multi-batch mode; for a
    # single dataset it is a per-column (or per-entry) array.
    if multi and isinstance(sigma, (list, tuple)):
        sigma = [_sigma_in_model_units(s, factors) for s in sigma]
    else:
        sigma = _sigma_in_model_units(sigma, factors)
    return observations, sigma


def _sigma_in_model_units(sigma, factors):
    """One dataset's absolute noise level multiplied into model units.

    Parameters
    ----------
    sigma : float, array-like, ``"estimate"`` or None
        A scalar, one value per column ``(n_columns,)``, or one per observation
        ``(n_t, n_columns)``; ``"estimate"`` and ``None`` are returned as given.
    factors : np.ndarray or None
        The per-column factors of :func:`_observation_unit_factors`; ``None``
        leaves ``sigma`` as given.

    Returns
    -------
    float, jnp.ndarray, str or None
        ``sigma`` scaled along its last axis; a scalar becomes per-column when
        the factors differ.
    """
    if factors is None or sigma is None or _is_sigma_estimate(sigma):
        return sigma
    f = jnp.asarray(factors)
    arr = jnp.asarray(sigma)
    if arr.ndim == 0 or (arr.ndim == 1 and f.shape[0] == 1):
        return arr * f if f.shape[0] > 1 else arr * f[0]
    return arr * f


def _check_sigma_arg(sigma, loss) -> None:
    """Validate ``sigma`` against the loss: a string must be ``"estimate"``,
    which needs ``loss="nll"`` (the concentrated likelihood), and ``"mse"``
    takes no ``sigma``.

    ``"mse"`` is the unweighted mean square, so a ``sigma`` given with it would
    change nothing; it is refused rather than ignored, since a user who passes
    one expects the fit to be weighted (``"wmse"``) or to be a likelihood
    (``"nll"``)."""
    if isinstance(sigma, str):
        if not _is_sigma_estimate(sigma):
            raise ValueError(f'sigma must be an array, None or "estimate"; got {sigma!r}.')
        if loss != "nll":
            raise ValueError(
                'sigma="estimate" (the concentrated likelihood) requires loss="nll"; '
                f"got loss={loss!r}."
            )
    elif loss == "mse" and sigma is not None:
        raise ValueError(
            'loss="mse" is unweighted and does not use sigma; pass loss="wmse" '
            '(the sigma-weighted mean square) or loss="nll" (the likelihood) to '
            "use it, or leave sigma out."
        )


def _sigma_per_dataset(sigma, n_datasets: int, multi: bool) -> list:
    """One ``sigma`` entry per dataset.

    In a multi-dataset fit a list is one entry per dataset, checked against the
    dataset count, and anything else is broadcast. A single dataset's ``sigma``
    is its own, whatever its container: a list there is a per-output (or
    per-entry) array, as :func:`aquakin.fisher_information` reads it."""
    if not isinstance(sigma, (list, tuple)):
        return [sigma] * n_datasets
    if any(isinstance(s, str) for s in sigma):
        # The concentrated likelihood pools the residuals of every dataset,
        # so it cannot be switched on for some datasets only.
        raise ValueError(
            'sigma="estimate" applies to every dataset; pass it as sigma="estimate", '
            "not as an entry of a per-dataset sigma list."
        )
    if not multi:
        return [sigma]
    if len(sigma) != n_datasets:
        raise ValueError(
            f"sigma list has {len(sigma)} entries but there are {n_datasets} datasets."
        )
    return list(sigma)


def _broadcast_sigma(label: str, sigma, n_t: int, n_out: int) -> jnp.ndarray:
    """``sigma`` as an ``(n_t, n_out)`` array: one rule for the fits and the
    Fisher information.

    It may be a scalar, one value per output ``(n_out,)``, one per observation
    ``(n_t, n_out)``, or, for a single output, one per time ``(n_t,)`` (the
    shape of 1-D observations; it cannot mean one per output there).

    Raises
    ------
    ValueError
        If ``sigma`` is not numeric or does not broadcast.
    """
    try:
        arr = jnp.asarray(sigma, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{label}: sigma must be numeric; got {sigma!r}.") from err
    if n_out == 1 and arr.shape == (n_t,):
        arr = arr[:, None]
    try:
        return jnp.broadcast_to(arr, (n_t, n_out))
    except ValueError as err:
        raise ValueError(
            f"{label}: sigma of shape {np.shape(sigma)} does not broadcast to the "
            f"observations' ({n_t}, {n_out})."
        ) from err


def _check_sigma_values(label: str, sig, measured, *, allow_inf: bool) -> None:
    """Refuse a noise level that is not positive (zero, negative or ``NaN``),
    or not finite unless ``allow_inf``, at a measured entry. A traced ``sig``
    (inside a design optimization) is not checked."""
    if is_traced(sig):
        return
    vals = np.asarray(sig)[np.asarray(measured, dtype=bool)]
    bad = ~(vals > 0.0) if allow_inf else ~((vals > 0.0) & np.isfinite(vals))
    if bad.any():
        need = "positive" if allow_inf else "positive and finite"
        raise ValueError(
            f"{label}: sigma must be {need} at every measured entry; got {vals[bad][0]}."
        )


def _coerce_sigma(sig_i, obs_i, label: str) -> jnp.ndarray | Literal["estimate"] | None:
    """One dataset's ``sigma`` as the loss builders take it: ``"estimate"``,
    ``None``, or an ``(n_t, n_observed)`` array (:func:`_broadcast_sigma`)
    that is positive and finite wherever ``obs_i`` is observed (not ``NaN``).

    Parameters
    ----------
    sig_i : array-like, "estimate" or None
        The dataset's ``sigma``.
    obs_i : jnp.ndarray
        Its observations, ``(n_t, n_observed)``.
    label : str
        The dataset, for messages (``"dataset 0"``).
    """
    if _is_sigma_estimate(sig_i) or sig_i is None:
        return sig_i
    if isinstance(sig_i, str):
        raise ValueError(f'sigma must be an array, None or "estimate"; got {sig_i!r}.')
    n_t, n_out = obs_i.shape
    sig = _broadcast_sigma(label, sig_i, n_t, n_out)
    _check_sigma_values(label, sig, ~np.isnan(np.asarray(obs_i, dtype=float)), allow_inf=False)
    return sig


def _observed_counts(ds: int, obs_i) -> np.ndarray:
    """Observed (non-NaN) entries per output of one dataset's observations,
    shape ``(n_t, n_out)``. An ``inf`` or an all-missing dataset is rejected."""
    obs_np = np.asarray(obs_i, dtype=float)
    if np.isinf(obs_np).any():
        raise ValueError(f"dataset {ds}: observations contain inf; mark a missing value with NaN.")
    if np.isnan(obs_np).all():
        raise ValueError(f"dataset {ds}: every observation is missing (NaN).")
    return np.sum(~np.isnan(obs_np), axis=0)


def _n_obs_per_output(sigma_estimate: bool, n_seen_per_output):
    """The observation count of each output for the concentrated likelihood
    (``None`` when the noise is not estimated). Every output needs at least
    one observation to estimate its noise."""
    if not sigma_estimate:
        return None
    unseen = np.flatnonzero(np.asarray(n_seen_per_output) == 0)
    if unseen.size:
        raise ValueError(
            f'sigma="estimate" needs at least one observation of every output; '
            f"output(s) {unseen.tolist()} are missing (NaN) in every dataset."
        )
    return jnp.asarray(n_seen_per_output, dtype=float)


def _data_term(problem, preds):
    """The summed data term of the objective over the datasets.

    With a known (or no) ``sigma`` it is the sum of the per-dataset losses. For
    the concentrated likelihood (``sigma="estimate"``) the per-output sums of
    squares are pooled over the datasets and the noise level of output ``j`` is
    profiled out at its maximum-likelihood value ``sigma_j^2 = SSE_j / N_j``,
    which leaves ``sum_j (N_j / 2) log(SSE_j / N_j) + N / 2``: the ``"nll"``
    loss evaluated at the estimated noise.
    """
    if not problem.sigma_estimate:
        total = 0.0
        for (_t, _ts, loss_fn_i, _r), pred in zip(problem.dataset_static, preds, strict=True):
            total = total + loss_fn_i(pred)
        return total
    sse = _pooled_sse(problem, preds)
    n = problem.n_obs_per_output
    return 0.5 * jnp.sum(n * jnp.log(sse / n)) + 0.5 * jnp.sum(n)


def _pooled_sse(problem, preds):
    """Per-output sum of squared residuals over all datasets (floored)."""
    sse = 0.0
    for (_t, _ts, sse_fn_i, _r), pred in zip(problem.dataset_static, preds, strict=True):
        sse = sse + sse_fn_i(pred)
    return jnp.maximum(sse, _SSE_FLOOR)
