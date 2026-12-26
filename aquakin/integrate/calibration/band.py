"""A predictive band from draws of the rates, and of a fitted starting state with them.

Shared by :meth:`CalibrationResult.predictive_band` and the plant's band. The draws of
the rates and of the fitted pools must come from one joint posterior: they are
correlated (a higher start is fitted with a faster decay), so drawing one alone, or the
two apart, gives a band of the wrong width everywhere but by chance.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.integrate._linalg import _covariance_eigh, _symmetric_root
from aquakin.integrate._transforms import from_unconstrained, to_unconstrained
from aquakin.integrate.calibration.coords import _simplex_pools
from aquakin.integrate.calibration.multistart import _is_solve_failure

if TYPE_CHECKING:
    from aquakin.integrate.calibration.result import CalibrationResult

__all__ = [
    "FittedStart",
    "band_draws",
    "envelope",
    "laplace_draws",
    "warn_undetermined_posterior",
    "warn_unscaled_posterior",
]


@dataclass(frozen=True)
class FittedStart:
    """The start of a fitted batch, as the fit knows it: with its uncertainty.

    Given as the initial state of a predictive band, it draws the initial
    concentrations the fit estimated (``free_ic``) together with the rates. A plain
    array is a start that is known, such as a new batch's.

    Parameters
    ----------
    batch : int, optional
        Which data set of a joint fit. Default the first.
    """

    batch: int = 0


def warn_unscaled_posterior(result: CalibrationResult, use: str) -> None:
    """Warn that ``use`` reads the Laplace posterior of a fit whose loss is not
    a likelihood (``"mse"`` or ``"wmse"``), so its covariance has the right
    shape but not the right absolute scale.

    Such a fit carries no ``log_likelihood`` but does count its observations;
    a result built by hand counts none and is not warned about.

    Parameters
    ----------
    result : CalibrationResult
        The fit whose posterior is used.
    use : str
        What uses it, to start the message.
    """
    if result.log_likelihood is None and result.n_observations is not None:
        warnings.warn(
            f"{use} uses the Laplace posterior of a fit with loss='mse' or "
            "'wmse', which is not a likelihood: its covariance has the right "
            "shape but not the right scale, so the spread it gives is not an "
            "uncertainty. Refit with loss='nll' and a sigma (or "
            "sigma='estimate').",
            UserWarning,
            stacklevel=3,
        )


def warn_undetermined_posterior(
    result: CalibrationResult, use: str, *, pools: bool = False
) -> None:
    """Warn that ``use`` holds a parameter at its fitted value although its
    standard deviation is infinite: the Laplace covariance has no variance for a
    direction the data do not determine, so what is built on it is too narrow.

    Parameters
    ----------
    result : CalibrationResult
        The fit whose posterior is used.
    use : str
        What uses it, to start the message.
    pools : bool, optional
        Whether it uses the fitted initial concentrations too.
    """
    stds = dict(result.params_named_std or {})
    for k, named in enumerate((result.ic_named_std or []) if pools else []):
        stds |= {f"ic[{k}].{s}": sd for s, sd in named.items()}
    held = [n for n, sd in stds.items() if np.isposinf(sd)]
    if held:
        warnings.warn(
            f"{use} holds {held} at the fitted value, although the fit does not determine "
            "it (its standard deviation is inf), so the spread it gives is too small.",
            UserWarning,
            stacklevel=3,
        )


def laplace_draws(result: CalibrationResult, n: int, seed: int, *, pools: bool):
    """Draws from the Laplace posterior, in physical values.

    Parameters
    ----------
    result : CalibrationResult
    n, seed : int
        The number of draws and their seed.
    pools : bool
        Draw the fitted pools too, jointly (``joint_cov``); else the rates alone
        (``posterior_cov``).

    Returns
    -------
    rates : np.ndarray
        The free rates, shape ``(n, n_rates)``.
    pool_draws : list of dict of str to np.ndarray
        Each data set's pools, ``(n,)`` by species; empty without ``pools``.
    """
    names = result.parameter_names
    centre = [
        float(to_unconstrained(jnp.asarray(result.params_named[p]), t))
        for p, t in zip(names, result.transforms, strict=True)
    ]
    split = result.ic_fractions is not None
    if pools:
        assert result.ic_named is not None, "band_draws checks that pools were fitted"
        for named in result.ic_named:
            logs = np.log(list(named.values()))
            centre += list(logs[1:] - logs[0] if split else logs)
    cov = result.joint_cov if pools else result.posterior_cov
    # Eigen-decompose to sample; an exactly null Hessian direction has zero variance
    # and is not sampled. The test is on the correlation matrix, so it does not
    # compare units.
    d, w, V, null = _covariance_eigh(np.asarray(cov, dtype=float))
    if np.all(null):
        raise ValueError(
            "Posterior covariance has no positive-variance directions; the "
            "Laplace posterior is degenerate."
        )
    rng = np.random.default_rng(seed)
    steps = rng.standard_normal((n, len(d))) @ _symmetric_root(np.where(null, 0.0, w), V) * d
    if result._noise_information is not None:
        steps *= result._noise_information.spread_factors(n, rng)[:, : steps.shape[1]]
    thetas = np.asarray(centre)[None, :] + steps
    rates = np.stack(
        [
            np.asarray(from_unconstrained(jnp.asarray(thetas[:, i]), t))
            for i, t in enumerate(result.transforms)
        ],
        axis=1,
    )
    pool_draws = []
    at = len(names)
    for named in result.ic_named if pools and result.ic_named is not None else []:
        width = len(named) - split
        block = thetas[:, at : at + width]
        at += width
        if split:
            total = sum(named.values())
            values = np.stack([np.asarray(_simplex_pools(jnp.asarray(b), total)) for b in block])
        else:
            values = np.exp(block)
        pool_draws.append({s: values[:, j] for j, s in enumerate(named)})
    return rates, pool_draws


def band_draws(
    result: CalibrationResult,
    start,
    draws: np.ndarray | None,
    pool_draws: list | None,
    index,
    state_index,
    n_draw: int,
    seed: int,
):
    """The parameter vectors and the start of every solve of a band.

    Parameters
    ----------
    result : CalibrationResult
    start : array-like or FittedStart
        The band's initial state.
    draws : np.ndarray or None
        Parameter vectors given by the caller; ``None`` for the Laplace posterior's.
    pool_draws : list of dict of str to np.ndarray, or None
        The pools sampled with ``draws``, by data set and species.
    index, state_index : mapping of str to int
        Where a rate sits in the parameter vector and a pool in the state.
    n_draw, seed : int

    Returns
    -------
    params : np.ndarray
        ``(n, n_params)``.
    starts : np.ndarray
        ``(n, n_state)``.

    Raises
    ------
    ValueError
        If a :class:`FittedStart` cannot be drawn: no such batch, no fitted pools, or
        no joint posterior or draws of them.
    """
    if not isinstance(start, FittedStart):
        _warn_known_start(result, start, state_index)
        params = (
            result.posterior_draws(_Named(index), n_draw, seed=seed) if draws is None else draws
        )
        params = np.atleast_2d(np.asarray(params, dtype=float))
        return params, np.tile(np.asarray(start, dtype=float), (len(params), 1))

    if not result.C0_fitted or result.ic_named is None:
        raise ValueError(
            "FittedStart is for a fit that estimated initial concentrations (free_ic). This one "
            "took them as known: pass the initial state itself."
        )
    if not 0 <= start.batch < len(result.C0_fitted):
        raise ValueError(
            f"FittedStart({start.batch}): the fit has {len(result.C0_fitted)} batch(es), from 0."
        )
    if draws is not None and pool_draws is not None:
        params = np.asarray(draws, dtype=float)
    elif draws is not None:
        raise ValueError(
            "FittedStart needs draws of the initial concentrations with those of the rates: pass "
            "draws=samples, the PosteriorSamples itself, not samples.draws."
        )
    elif result.joint_cov is None:
        raise ValueError(
            "FittedStart needs the joint posterior of the rates and the initial concentrations: "
            "call calibrate(..., laplace=aquakin.LaplaceConfig(include_ic=True))."
        )
    else:
        warn_unscaled_posterior(result, "predictive_band")
        warn_undetermined_posterior(result, "predictive_band", pools=True)
        rates, pool_draws = laplace_draws(result, n_draw, seed, pools=True)
        params = np.tile(np.asarray(result.params, dtype=float), (n_draw, 1))
        params[:, [index[p] for p in result.parameter_names]] = rates
    starts = np.tile(np.asarray(result.C0_fitted[start.batch], dtype=float), (len(params), 1))
    for species, values in pool_draws[start.batch].items():
        starts[:, state_index[species]] = values
    return params, starts


@dataclass(frozen=True)
class _Named:
    """What ``posterior_draws`` reads of a model."""

    param_index: dict


def _warn_known_start(result: CalibrationResult, start, state_index) -> None:
    """Warn when a start given as known holds the values of a fitted one: the
    estimate itself, or the guess the fit began from."""
    if not result.ic_named:
        return
    slots = [state_index[s] for s in result.ic_named[0]]
    pools = np.asarray(start, dtype=float)[slots]
    record = result._fit_record
    begun = [] if record is None else [np.asarray(c)[slots] for c in record.problem.C0_base]
    fitted = [list(named.values()) for named in result.ic_named]
    for batch, (kind, known) in [
        *enumerate(("estimate", f) for f in fitted),
        *enumerate(("first guess", b) for b in begun),
    ]:
        if np.allclose(pools, known, rtol=1e-6, atol=0.0):
            names = ", ".join(result.ic_named[0])
            warnings.warn(
                f"predictive_band takes the initial {names} as known exactly, but the values "
                f"given are this fit's own {kind} of them (batch {batch}), so their uncertainty is "
                "left out: the band is too narrow at the start and can be too wide later. For the "
                f"fitted batch pass FittedStart({batch}) as the initial state. For a batch that "
                "really starts there, the warning does not apply: silence it with "
                "warnings.filterwarnings('ignore', message='predictive_band takes the initial').",
                RuntimeWarning,
                stacklevel=4,
            )
            return


def envelope(solve: Callable, params, starts, percentiles):
    """The pointwise percentiles over the draws' trajectories.

    Parameters
    ----------
    solve : callable
        ``solve(p, start) -> (n_t, n_columns)``.
    params, starts : np.ndarray
        One row per draw.
    percentiles : tuple of float
        ``(lo, hi)``.

    Returns
    -------
    median, lo, hi : np.ndarray
    n_valid : int

    Raises
    ------
    RuntimeError
        If no draw gives a finite trajectory. A failed solve is left out; any other
        error propagates.
    """
    curves = []
    first_error = None
    for p, start in zip(params, starts, strict=True):
        try:
            cc = np.asarray(solve(jnp.asarray(p), jnp.asarray(start)))
        except (RuntimeError, ValueError) as exc:
            if not _is_solve_failure(exc):
                raise
            if first_error is None:
                first_error = exc  # keep the first cause, to report if all fail
            continue
        if np.all(np.isfinite(cc)):
            curves.append(cc)
    if not curves:
        # Don't swallow the cause: surface the first solve failure (or note
        # that every draw merely went non-finite) instead of a bare message.
        if first_error is not None:
            raise RuntimeError(
                "All posterior draws failed to solve; the first error is the direct cause above."
            ) from first_error
        raise RuntimeError(
            "All posterior draws produced a non-finite trajectory (no "
            "exception raised) -- the Laplace draws may leave the feasible "
            "region; check the fit and params_named_std for poorly identified "
            "parameters."
        )
    lo, median, hi = np.percentile(np.array(curves), [percentiles[0], 50.0, percentiles[1]], axis=0)
    return median, lo, hi, len(curves)
