"""Profile-likelihood identifiability analysis.

The rigorous companion to the Laplace covariance from :func:`aquakin.calibrate`.
A profile likelihood fixes one quantity --- a rate parameter or an initial
concentration --- at each value on a grid, re-optimises *all the other* free
quantities, and traces the best attainable objective. The confidence interval is
the range over which that profile rises by less than a likelihood-ratio
threshold above its minimum.

Unlike the Laplace approximation (a local quadratic at the optimum), the profile
is exact for non-quadratic and non-identifiable parameters: a parameter the data
cannot pin shows up as a flat or one-sided profile that never crosses the
threshold, i.e. an open confidence interval --- precisely the diagnosis a
quadratic approximation cannot give.

Each grid point is a single :func:`aquakin.calibrate` call with the profiled
quantity pinned, so the calibrate options (multistart, the Gauss-Newton
optimiser, free initial conditions, priors) all flow through. A warm-started
continuation sweep keeps consecutive grid points in the same local minimum, so
the profile is smooth rather than jagged on multimodal landscapes; a polish pass
re-fits any point a better-fitting neighbour can improve.
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, fields, replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.integrate._common import ConditionedReactor
from aquakin.integrate._moved import names_moved_use_priors
from aquakin.integrate.calibrate import (
    FreeICConfig,
    OptimizerConfig,
    calibrate,
)
from aquakin.integrate.calibration import noise
from aquakin.integrate.calibration.config import LaplaceConfig, PriorConfig, _SweepPoint
from aquakin.integrate.calibration.coords import _resolve_ic_coords
from aquakin.integrate.calibration.driver import _check_start_args
from aquakin.integrate.calibration.laplace import _profiled_dof
from aquakin.integrate.calibration.loss import _is_sigma_estimate
from aquakin.integrate.calibration.multistart import _caused_by_solve_failure
from aquakin.integrate.calibration.problem import _active_priors
from aquakin.integrate.reactor_parameters import parameter_model, parameter_vector
from aquakin.utils.user_frames import USER_CALL_SKIP


@dataclass(frozen=True)
class SweepConfig:
    """How a profile likelihood sweeps its grid.

    Shared by :func:`aquakin.profile_likelihood` and
    :func:`aquakin.plant.plant_profile_likelihood` (their ``sweep=``).

    Parameters
    ----------
    warm_start : bool, optional
        If ``True`` (default), run a cold multistart only at the ``anchor`` grid
        point and warm-start each subsequent point from its neighbour's fit, so
        consecutive points stay in one local minimum (a continuation sweep): a
        second one that becomes the lower further out is missed, and the interval
        is then too narrow, unless ``OptimizerConfig(starts=...)`` reaches it. If
        ``False``, run an independent multistart at every grid point.
    polish : bool, optional
        If ``True`` (default), after the sweep re-fit any grid point whose loss
        exceeds a neighbour's (by more than ``polish_tol``), warm-started from
        that neighbour, for up to ``polish_passes`` passes. Removes points
        stranded in a worse local minimum than the continuation found nearby.
    polish_passes : int, optional
        Most polish passes. Default 2.
    polish_tol : float, optional
        How much lower a neighbour's loss must be for a point to be re-fitted.
        Default 0.05.
    anchor : float, optional
        Grid value to start the continuation sweep from. Defaults to the grid
        midpoint. Ignored when ``warm_start=False``.
    """

    warm_start: bool = True
    polish: bool = True
    polish_passes: int = 2
    polish_tol: float = 0.05
    anchor: float | None = None


@dataclass
class ProfileResult:
    """Result of :func:`profile_likelihood`.

    Attributes
    ----------
    profiled : str
        Name of the profiled quantity (a parameter or a species).
    grid : np.ndarray
        The fixed values, shape ``(n_grid,)``.
    loss : np.ndarray
        Best attainable objective at each grid value, the prior on the profiled
        quantity included (``nan`` where the inner fit failed).
    delta_loss : np.ndarray
        ``loss - min(loss)``: the profile relative to its minimum, which is what
        the likelihood-ratio threshold applies to.
    mle : float
        Grid value at the profile minimum (the maximum-likelihood estimate, to
        grid resolution).
    ci : tuple[float | None, float | None]
        ``(lo, hi)`` confidence bounds, the interpolated points where
        ``delta_loss`` crosses ``delta`` either side of the minimum. ``None`` on
        a side means the profile never crosses the threshold there (the bound is
        open / the parameter is not identified on that side). It covers one
        region: where the profile is below ``delta`` in another part of the grid
        too, a warning names the values there. Another names the fits that did not
        finish where they cut the region short.
    fits : list[CalibrationResult | None]
        The re-optimised fit at each grid point, for extracting RMSEs or the
        re-optimised parameters. ``None`` where the inner fit failed. The
        profiled quantity is held fixed in them, so a prior on it is in ``loss``
        but not in a fit's own ``loss``.
    delta : float
        The likelihood-ratio threshold used; ``inf`` when the data leave no
        estimate of the noise, and then ``ci`` is open.
    """

    profiled: str
    grid: np.ndarray
    loss: np.ndarray
    delta_loss: np.ndarray
    mle: float
    ci: tuple[float | None, float | None]
    fits: list
    delta: float


#: Fewest grid points below the threshold that place the interval's bounds.
_MIN_LOW_POINTS = 3
#: How many times the threshold the profile may reach at the grid point beyond a bound.
#: With three points below, one of ordinary shape stays under 4; past 10 the bound was off
#: by 10 to 40 % of the interval's width, up to one cell of the grid.
_MAX_STEP_OVER = 10.0


def _lin_cross(x0, y0, x1, y1, yt):
    """Linear interpolation: the ``x`` where the segment crosses level ``yt``."""
    if y1 == y0:
        return float(x0)
    return float(x0 + (yt - y0) * (x1 - x0) / (y1 - y0))


def _parabola(grid, delta_loss, idx):
    """The coefficients ``(a, b, c)`` of the parabola through the profile at the
    three grid indices ``idx``, or ``None`` if one is outside the grid or not
    finite."""
    if min(idx) < 0 or max(idx) >= len(grid):
        return None
    x, y = grid[list(idx)], delta_loss[list(idx)]
    if not np.all(np.isfinite(y)):
        return None
    return np.polyfit(x, y, 2)


def _line_at(grid, delta_loss, i, j, k):
    """The straight line through the grid points ``i`` and ``j``, at point ``k``; minus
    infinity where one of the two is outside the grid or not finite."""
    if min(i, j) < 0 or max(i, j) >= len(grid):
        return -np.inf
    slope = (delta_loss[j] - delta_loss[i]) / (grid[j] - grid[i])
    value = delta_loss[j] + slope * (grid[k] - grid[j])
    return value if np.isfinite(value) else -np.inf


def _profile_floor(grid, delta_loss, imin):
    """How far the profile's minimum lies below its lowest grid point: the
    depth of the vertex of the parabola through that point and its two
    neighbours (zero at the grid's edge, or where that parabola is not convex).

    The confidence threshold is measured from the profile's minimum, which a
    grid point reaches only when it lands on it, so measuring from the grid
    minimum would set the threshold too low.

    Beside a steep wall that parabola reaches far below the profile. A convex profile
    stays above the straight line through two of its points outside them, so a deeper
    parabola does not describe it, and the depth is taken as zero."""
    coef = _parabola(grid, delta_loss, (imin - 1, imin, imin + 1))
    if coef is None or coef[0] <= 0.0:
        return 0.0
    a, b, c = coef
    depth = delta_loss[imin] - (c - b * b / (4.0 * a))
    # In the cell left of the lowest point: the lines through the two points before
    # it and the two after it; in the cell right of it, the same mirrored.
    left = max(
        _line_at(grid, delta_loss, imin - 2, imin - 1, imin),
        _line_at(grid, delta_loss, imin + 1, imin, imin - 1),
    )
    right = max(
        _line_at(grid, delta_loss, imin + 2, imin + 1, imin),
        _line_at(grid, delta_loss, imin - 1, imin, imin + 1),
    )
    return max(0.0, depth) if depth <= delta_loss[imin] - min(left, right) else 0.0


def _quad_cross(grid, delta_loss, inner, outer, level):
    """Where the profile crosses ``level`` between the adjacent grid indices
    ``inner`` (below it) and ``outer`` (at or above it): on the parabola through
    those two points and the next one in towards the minimum (or, at the grid's
    edge, out beyond ``outer``), so a quadratic profile is exact on any grid,
    else on the straight line between them."""
    step = outer - inner
    coef = _parabola(grid, delta_loss, (inner - step, inner, outer))
    if coef is None:
        coef = _parabola(grid, delta_loss, (inner, outer, outer + step))
    x_in, x_out = grid[inner], grid[outer]
    if coef is None:
        return _lin_cross(x_out, delta_loss[outer], x_in, delta_loss[inner], level)
    # The parabola passes through both points, which straddle the level, so
    # one root lies between them; take the nearest, clipped against round-off.
    a, b, c = coef
    roots = np.real(np.roots([a, b, c - level]))
    lo, hi = min(x_in, x_out), max(x_in, x_out)
    x = roots[int(np.argmin(np.maximum(lo - roots, 0.0) + np.maximum(roots - hi, 0.0)))]
    return float(np.clip(x, lo, hi))


def _level(grid, delta_loss, delta) -> float:
    """The threshold above the lowest grid point: ``delta`` measured from the
    profile's minimum, which lies :func:`_profile_floor` below that point. A vertex
    a whole threshold below the grid means a grid too coarse to place the minimum at
    all; the threshold is then measured from the grid, as a straight line would."""
    floor = _profile_floor(grid, delta_loss, int(np.nanargmin(delta_loss)))
    return delta - floor if floor < delta else delta


def _interp_ci(grid, delta_loss, delta):
    """Confidence bounds = interpolated crossings of ``delta`` either side of the
    profile minimum.

    The threshold is measured from the profile's minimum, estimated between
    grid points (:func:`_level`), and each crossing is interpolated
    quadratically (:func:`_quad_cross`): a straight line between two points of
    a convex profile crosses inside it, which on a grid a standard error apart
    narrows the interval by several percent.

    A side that runs to the grid edge with every point below the threshold is
    genuinely open and returns ``None``. A side whose outward scan hits a NaN
    (a failed inner fit) *before* a crossing is **indeterminate** --- the
    crossing may be hidden in the failed region --- so it also returns ``None``
    but emits a warning, so a numerical failure is not silently reported as
    non-identifiability.
    """
    if not np.any(np.isfinite(delta_loss)):
        return (None, None)
    imin = int(np.nanargmin(delta_loss))
    level = _level(grid, delta_loss, delta)

    def _scan(indices):
        # Walk outward from the minimum over adjacent (inner, outer) pairs.
        # Stop at the first crossing, or at the first NaN (which blocks the
        # side). Returns (bound_or_None, blocked_by_nan).
        for inner, outer in indices:
            y_in, y_out = delta_loss[inner], delta_loss[outer]
            if not (np.isfinite(y_in) and np.isfinite(y_out)):
                return None, True
            if y_in < level <= y_out:
                return _quad_cross(grid, delta_loss, inner, outer, level), False
        return None, False

    lo, lo_blocked = _scan([(i, i - 1) for i in range(imin, 0, -1)])
    hi, hi_blocked = _scan([(i, i + 1) for i in range(imin, len(grid) - 1)])
    if lo is None and lo_blocked:
        warnings.warn(
            "profile lower confidence bound is indeterminate: a failed inner "
            "fit (NaN loss) lies between the minimum and the lower grid edge, "
            "so the open bound may reflect a solver failure rather than "
            "non-identifiability.",
            stacklevel=2,
        )
    if hi is None and hi_blocked:
        warnings.warn(
            "profile upper confidence bound is indeterminate: a failed inner "
            "fit (NaN loss) lies between the minimum and the upper grid edge, "
            "so the open bound may reflect a solver failure rather than "
            "non-identifiability.",
            stacklevel=2,
        )
    return (lo, hi)


@names_moved_use_priors("profile_likelihood")
def profile_likelihood(
    reactor: ConditionedReactor,
    C0: jnp.ndarray,
    observations: jnp.ndarray,
    t_obs: jnp.ndarray,
    free_params: list[str],
    *,
    grid,
    profile_param: str | None = None,
    profile_ic: str | None = None,
    delta: float | None = None,
    sweep: SweepConfig = SweepConfig(),
    transforms: dict[str, str] | None = None,
    initial_params: jnp.ndarray | None = None,
    observed_species: list[str] | None = None,
    observation_fn=None,
    observation_units: dict[str, str] | None = None,
    loss: str = "nll",
    sigma=None,
    priors: PriorConfig | None = None,
    free_ic: FreeICConfig | None = None,
    optimizer: OptimizerConfig = OptimizerConfig(n_starts=8),
    progress=None,
    **calibrate_kwargs,
) -> ProfileResult:
    """Profile-likelihood analysis of one parameter or initial condition.

    Fixes the profiled quantity at each value in ``grid``, re-optimises every
    other free quantity with :func:`aquakin.calibrate`, and returns the profile
    of best-attainable objective plus the likelihood-ratio confidence interval.
    The objective is the one a fit of every quantity minimizes, so a prior on the
    profiled quantity (from ``priors``, or ``free_ic.prior_log_std`` for a pool)
    counts at each grid value, whether or not ``free_params`` / ``free_ic`` lists it.

    Exactly one of ``profile_param`` or ``profile_ic`` must be given. The
    profiled quantity is removed from the corresponding free set automatically if
    present. Single batch only: ``C0`` / ``observations`` / ``t_obs`` are single
    arrays, not lists.

    Parameters
    ----------
    reactor, C0, observations, t_obs, free_params
        As for :func:`aquakin.calibrate` (single batch).
    grid : array-like
        Values at which to fix the profiled quantity.
    profile_param : str, optional
        Name of a rate parameter to profile.
    profile_ic : str, optional
        Name of a species whose initial concentration to profile. It cannot
        be a pool of a ``FreeICConfig(fixed_total=True)`` split.
    delta : float, optional
        Likelihood-ratio threshold for the confidence interval. ``None``
        (default) is the 95 % level of this fit; the value used is
        ``ProfileResult.delta``. Use with ``loss="nll"`` so the objective is a
        proper negative log-likelihood and the threshold is meaningful. With a
        given ``sigma`` it is ``1.92`` (``0.5 * chi2_{1, 0.95}``). With
        ``sigma="estimate"`` (the concentrated likelihood, see
        :func:`aquakin.calibrate`) it is larger for a small data set, by the
        degrees of freedom the noise estimate has: ``(N / 2) log(1 + t^2 / (N -
        p))`` with one output, the rise ``(N / 2) log(SSE / SSE_min)`` at which
        the interval is the exact one of a linear model. ``p`` leaves out a fitted
        quantity that the data do not see. The degrees of freedom come from one
        more fit, at the best grid point (not for a pool beside a ``fixed_total``
        split, which no fit can free as well: there every fitted quantity is
        counted).
    sweep : SweepConfig, optional
        How the grid is swept: by default a cold fit at the grid midpoint, a
        warm-started continuation outward from it, and up to two polish passes
        (see :class:`aquakin.SweepConfig`).
    initial_params, transforms, observed_species, observation_fn, observation_units, loss, sigma, priors, free_ic, optimizer
        Forwarded to each inner :func:`aquakin.calibrate` call (``free_ic`` is a
        :class:`~aquakin.FreeICConfig`, ``priors`` a
        :class:`~aquakin.PriorConfig`, ``optimizer`` an
        :class:`~aquakin.OptimizerConfig`; the profiled parameter/species is
        removed from ``free_ic`` for the inner fits). ``optimizer.n_starts``
        applies to the cold anchor only (and to every point when
        ``warm_start=False``); an explicit ``optimizer.starts`` list, with the
        profiled parameter dropped from dict starts, is tried at every point,
        beside the start from its neighbour. For a fit with a second minimum give
        a start for each, or use ``SweepConfig(warm_start=False)`` with starts
        scattered widely, such as ``OptimizerConfig(n_starts=8, jitter=1.5)``;
        the default sweep can miss it without a warning. The inner
        fits force ``laplace=False`` (the profile, not the Laplace posterior, is
        the identifiability estimate here).
    progress : callable, optional
        Called with a :class:`aquakin.Progress` (stage ``"profile"``, the
        points fitted so far of the grid) before each grid-point fit and at
        every objective evaluation within it; raise :class:`aquakin.Cancelled`
        from it to stop the sweep.
    **calibrate_kwargs
        Forwarded to every inner :func:`aquakin.calibrate` call: ``time_unit``
        and ``diff`` (whose ``check_finite`` is the start-gradient check), as
        :func:`aquakin.plant.plant_profile_likelihood` forwards them to
        :meth:`Plant.calibrate`.

    Returns
    -------
    ProfileResult
        A grid point whose inner fit failed to solve is a gap (``nan`` loss,
        ``None`` fit) with a ``UserWarning``; any other error in an inner fit
        propagates.

    Raises
    ------
    TypeError
        If ``calibrate_kwargs`` holds a keyword :func:`aquakin.calibrate` does
        not take, or ``laplace``; checked before any fit runs.
    """
    if (profile_param is None) == (profile_ic is None):
        raise ValueError("Pass exactly one of profile_param or profile_ic.")
    if isinstance(C0, (list, tuple)):
        raise NotImplementedError(
            "profile_likelihood supports a single batch; C0 must be one vector."
        )
    grid = _check_profile_args(grid, delta, optimizer, calibrate_kwargs, _REACTOR_FORWARDABLE)

    model = parameter_model(reactor)
    C0 = jnp.asarray(C0, dtype=float)
    base_params = parameter_vector(model, initial_params)

    profiled = profile_param if profile_param is not None else profile_ic
    assert profiled is not None, "exactly one is given, checked above"
    index, inner_free, inner_free_ic_cfg = _split_profiled(
        model, free_params, free_ic, profile_param, profile_ic
    )
    if profile_param is not None:
        prior = _rate_prior(model, profiled, priors)
    else:
        prior = _pool_prior(profiled, free_ic, float(C0[index]))

    # One compiled-objective cache shared across every grid point: the inner
    # fits are structurally identical (same reactor, observations, free set,
    # transforms, loss) and differ only in the pinned value / warm start, which
    # calibrate threads as runtime arguments -- so they reuse one compiled
    # program instead of recompiling the stiff objective + Jacobian per point.
    cache: dict = {}

    inner_kw: dict[str, Any] = dict(
        transforms=transforms,
        observed_species=observed_species,
        observation_fn=observation_fn,
        observation_units=observation_units,
        loss=loss,
        sigma=sigma,
        priors=priors,
        free_ic=inner_free_ic_cfg,
        laplace=False,
        **calibrate_kwargs,
    )

    cold_starts = _cold_starts(optimizer, profile_param)
    points = _PointProgress(progress, profiled, len(grid))

    def _fit_point(value, warm):
        inner = points.start(value)
        # A warm start moves only the optimiser's starting point: every inner
        # fit keeps the measured ``C0``, which centres the free-pool prior and
        # fixes any non-fitted pool.
        init_p = base_params if warm is None else warm.params
        ic_start = None if warm is None else warm.C0_fitted
        if profile_param is not None:
            init_p = init_p.at[index].set(value)
            C0_pt = C0
        else:
            C0_pt = C0.at[index].set(value)
        return calibrate(
            reactor,
            C0_pt,
            observations,
            t_obs,
            inner_free,
            initial_params=init_p,
            optimizer=_point_optimizer(optimizer, warm, cold_starts),
            progress=inner,
            _sweep_point=_SweepPoint(cache, ic_start),
            **inner_kw,
        )

    def _fit_all(best, value):
        # Every quantity free, the profiled one included, from the best point.
        full_ic, C0_full, start = inner_free_ic_cfg, C0, best.C0_fitted
        if profile_ic is not None:
            value = value if value > 0.0 else float(grid[grid > 0.0][0])  # fitted as a log
            full_ic, C0_full, start = _free_pool(
                full_ic, profile_ic, index, value, prior, C0, start
            )
        return calibrate(
            reactor,
            C0_full,
            observations,
            t_obs,
            inner_free if profile_param is None else [*inner_free, profile_param],
            initial_params=best.params,
            optimizer=replace(optimizer, n_starts=1, starts=None),
            _sweep_point=_SweepPoint({}, start),
            **{**inner_kw, "free_ic": full_ic, "laplace": _FULL_LAPLACE},
        )

    fits = _profile_sweep(grid, _guarded(_fit_point, profiled), sweep)
    name = profiled if profile_param is not None else f"ic[0].{profiled}"
    # A pool beside a fixed-total split cannot be freed: free_ic is one or the other.
    beside_split = profile_ic is not None and free_ic is not None and free_ic.fixed_total
    fit_all = None if beside_split else _fit_all
    threshold = _threshold(delta, sigma, grid, fits, fit_all, name, prior)
    return _profile_result(profiled, grid, fits, threshold, prior)


def _split_profiled(model, free_params, free_ic, profile_param, profile_ic):
    """``(index, inner_free, inner_free_ic)``: the profiled quantity's position in
    the parameter vector or the initial state, and what the inner fits still free,
    the rates and a :class:`FreeICConfig` or ``None``, with the caller's bounds and
    prior (a per-species bounds dict drops the profiled species too).

    Raises
    ------
    KeyError
        If the profiled quantity is not in the model.
    NotImplementedError
        If it is a pool of a fixed-total split.
    ValueError
        If nothing is left to refit.
    """
    inner_free = list(free_params)
    pools = list(free_ic.species) if free_ic is not None else []
    if profile_param is not None:
        if profile_param not in model.param_index:
            raise KeyError(
                f"Unknown profile_param '{profile_param}'. Available: {model.parameters}"
            )
        inner_free = [p for p in inner_free if p != profile_param]
        index = model.param_index[profile_param]
    else:
        if profile_ic not in model.species_index:
            raise KeyError(f"Unknown profile_ic '{profile_ic}'. Available: {model.species}")
        if free_ic is not None and free_ic.fixed_total and profile_ic in free_ic.species:
            raise NotImplementedError(
                "profile_ic cannot profile a pool of a FreeICConfig(fixed_total=True) "
                "split: pinning one pool would change the total the others share. "
                "Profile a rate parameter, or fit the pools with fixed_total=False."
            )
        pools = [s for s in pools if s != profile_ic]
        index = model.species_index[profile_ic]
    if not inner_free and not pools:
        raise ValueError(
            "After removing the profiled quantity, free_params is empty and no "
            "free_ic pool is left. Each grid point is a calibrate() fit, which "
            "needs something to re-optimise: free another rate parameter, or "
            "another initial pool with free_ic."
        )
    if free_ic is None or not pools:
        return index, inner_free, None
    bounds = free_ic.bounds
    if isinstance(bounds, dict):
        bounds = {s: b for s, b in bounds.items() if s in pools}
    return index, inner_free, replace(free_ic, species=pools, bounds=bounds)


# --- The prior on the profiled quantity ----------------------------------


@dataclass(frozen=True)
class _ProfiledPrior:
    """The Gaussian prior on the profiled quantity, which the inner fits hold fixed and
    so leave out of their loss: on its value, or with ``log`` (a pool) on its
    logarithm, ``center`` being the value the prior is centred on either way."""

    center: float
    std: float
    log: bool = False

    def penalty(self, values) -> np.ndarray:
        """What the prior adds to the objective at each of ``values``."""
        values = np.asarray(values, dtype=float)
        if not self.log:
            return 0.5 * ((values - self.center) / self.std) ** 2
        # A pool of zero has no logarithm: the smallest number stands for it, far
        # beyond any prior yet finite, so the interval still closes before it.
        values = np.maximum(values, np.finfo(float).tiny)
        return 0.5 * (np.log(values / self.center) / self.std) ** 2


def _rate_prior(model, name: str, priors: PriorConfig | None) -> _ProfiledPrior | None:
    """The prior a fit that frees the rate ``name`` would put on it, or ``None``."""
    active = _active_priors(model, [name], priors)
    return _ProfiledPrior(*active[name]) if name in active else None


def _pool_prior(name, free_ic: FreeICConfig | None, C0: float) -> _ProfiledPrior | None:
    """The prior a fit that frees the pool ``name`` would put on it, centred on its
    value ``C0`` in the initial state (moved inside the pool's bounds, as a fit
    does), or ``None``. The prior of a fixed-total split acts on the split alone."""
    if free_ic is None or not free_ic.prior_log_std or free_ic.fixed_total:
        return None
    bounds = free_ic.bounds
    if isinstance(bounds, dict):
        bounds = {s: b for s, b in bounds.items() if s == name}
    _bounds, center, _fixed = _resolve_ic_coords([name], bounds, False, [[C0]])
    return _ProfiledPrior(float(np.exp(center[0])), free_ic.prior_log_std, log=True)


def _grid_loss(fits, grid, prior: _ProfiledPrior | None) -> np.ndarray:
    """The profile: each fit's loss (``nan`` for a gap) plus the prior's penalty at
    the value it was pinned to."""
    loss = np.array([f.loss if f is not None else np.nan for f in fits])
    return loss if prior is None else loss + prior.penalty(grid)


# --- The threshold ------------------------------------------------------

# The posterior of the one fit _threshold makes with every quantity free: by
# finite differences, so that it needs no Jacobian through the solve.
_FULL_LAPLACE = LaplaceConfig(method="fd", include_ic=True)


def _free_pool(free_ic: FreeICConfig | None, species, index, value, prior, C0, start):
    """The initial state's side of a fit that frees the profiled pool too.

    Parameters
    ----------
    free_ic : FreeICConfig or None
        The other pools fitted.
    species : str
        The profiled pool.
    index : int
        Its position in the state.
    value : float
        Its value at the best grid point, positive, where the fit starts.
    prior : _ProfiledPrior or None
        Its prior.
    C0 : jnp.ndarray
        The initial state given, shape ``(n_species,)``.
    start : list or None
        The best grid point's fitted initial state, if it fitted any pool.

    Returns
    -------
    tuple
        ``(free_ic, C0, start)``: the configuration with the pool added, bounded
        within a factor of 1000 of its value and of its prior's centre; the
        initial state, holding that centre, since that is where a fit reads it;
        and the state to start from.
    """
    center = value if prior is None else prior.center
    around = {species: (1e-3 * min(value, center), 1e3 * max(value, center))}
    start = [(C0 if start is None else start[0]).at[index].set(value)]
    C0 = C0.at[index].set(center)
    if free_ic is None:
        std = None if prior is None else prior.std
        return FreeICConfig([species], bounds=around, prior_log_std=std), C0, start
    given = free_ic.bounds
    others = given if isinstance(given, dict) else dict.fromkeys(free_ic.species, given)
    pools = [*free_ic.species, species]
    return replace(free_ic, species=pools, bounds={**others, **around}), C0, start


def _threshold(delta: float | None, sigma, grid, fits, fit_all, name: str, prior=None) -> float:
    """The rise that bounds the interval: ``delta`` as given, else the 95 % one.

    Parameters
    ----------
    delta : float or None
        The caller's threshold.
    sigma
        The caller's noise level.
    grid, fits : sequence
        The grid points and their fits (``None`` for a gap).
    fit_all : callable or None
        ``fit_all(best, value) -> CalibrationResult``: the fit with the profiled
        quantity free as well, started from the best grid point's fit and value. It
        shows which fitted quantities use up degrees of freedom. ``None`` where no
        such fit can be made, and then every one is counted.
    name : str
        The profiled quantity as a fit names it.
    prior : _ProfiledPrior, optional
        The prior on it.

    Returns
    -------
    float
        Infinite when the fit leaves no degrees of freedom, so that no interval is
        bounded.
    """
    if delta is not None:
        return delta
    if not _is_sigma_estimate(sigma):
        return noise.PROFILE_RISE_95
    loss = _grid_loss(fits, grid, prior)
    if not np.any(np.isfinite(loss)):
        return noise.PROFILE_RISE_95
    lowest = int(np.nanargmin(loss))
    best, value = fits[lowest], grid[lowest]
    problem = best._fit_record.problem
    N = np.asarray(problem.n_obs_per_output, dtype=float)
    if fit_all is not None:
        with warnings.catch_warnings():
            # The profile reports no standard deviation, so none that is infinite.
            warnings.filterwarnings("ignore", "The Laplace Hessian has an exactly null")
            full = fit_all(best, float(value))
        return _rise_or_open(*_profiled_dof(full, name), name)
    # The profiled quantity was fitted too, on the grid.
    used = len(best._fit_record.theta_map) - len(best.at_bound) + 1
    dof = float(N.sum()) - used
    return _rise_or_open(dof, float(N.sum()) / dof if dof > 0 else np.nan, name)


def _rise_or_open(dof: float, ratio: float, name: str) -> float:
    """:func:`~aquakin.integrate.calibration.noise.profile_rise_95`, or infinity
    with a warning when there are no degrees of freedom."""
    if dof > 0.0 and np.isfinite(ratio):
        return noise.profile_rise_95(dof, ratio)
    warnings.warn(
        f"The profile of {name} has no 95 % threshold: as many quantities were fitted as there "
        "are data, so the noise cannot be estimated (sigma='estimate') and the interval is "
        "open on both sides. Give sigma, fit fewer quantities or add data.",
        RuntimeWarning,
        stacklevel=4,
    )
    return float("inf")


# --- The sweep shared by the reactor and plant profiles -----------------


def _check_profile_args(grid, delta, optimizer, calibrate_kwargs, forwardable) -> np.ndarray:
    """Validate the arguments every profile shares; return ``grid`` as a 1-D
    float array.

    The multistart settings are checked by the inner fits' own
    ``_check_start_args`` here, not left to the inner fits, where an invalid one
    would fail every grid point and come back as a profile of gaps. For the same
    reason a forwarded keyword that is not in ``forwardable`` (a
    :class:`_Forwardable`) is refused here with a ``TypeError``. The inner fits
    run without a Laplace posterior, so ``laplace`` among the forwarded
    ``calibrate_kwargs`` is refused too."""
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("grid must be a non-empty 1-D array.")
    # The confidence interval is read off the grid as (lo, hi) from its
    # crossings either side of the minimum, which holds only in ascending order.
    if grid.size > 1 and not np.all(np.diff(grid) > 0.0):
        raise ValueError("grid must be strictly ascending (sort it, and drop repeated values).")
    if delta is not None and delta <= 0:
        raise ValueError(f"delta must be > 0; got {delta}.")
    _check_start_args(optimizer)
    if "laplace" in calibrate_kwargs:
        raise TypeError("A profile likelihood runs its inner fits with laplace=False.")
    forwardable.check(calibrate_kwargs)
    return grid


@dataclass(frozen=True)
class _Forwardable:
    """The keywords a profile function forwards to its inner fit: the inner
    fit's public keywords that the profile does not declare itself, less ``laplace`` and
    ``check`` (the inner fits are not checked: each holds a parameter off its answer). Built once at import by :meth:`of`, from the real functions,
    so a test that stubs the inner fit still sees its keywords."""

    profile: str
    inner: str
    names: tuple[str, ...]

    @classmethod
    def of(cls, profile, inner, inner_name: str | None = None) -> _Forwardable:
        """The keywords ``profile`` forwards to ``inner``.

        Parameters
        ----------
        profile, inner : callable
            The profile function and the fit it runs at each grid point.
        inner_name : str, optional
            The inner fit's name in messages, where users know it by another
            (``"Plant.calibrate"``); default ``inner.__name__``.

        Returns
        -------
        _Forwardable
        """
        own = set(inspect.signature(profile).parameters)
        names = tuple(
            sorted(
                name
                for name in inspect.signature(inner).parameters
                if not name.startswith("_") and name not in own and name not in ("laplace", "check")
            )
        )
        return cls(profile.__name__, inner_name or inner.__name__, names)

    def check(self, calibrate_kwargs) -> None:
        """Raise ``TypeError`` naming each keyword in ``calibrate_kwargs`` the
        profile cannot forward."""
        unknown = [name for name in calibrate_kwargs if name not in self.names]
        if not unknown:
            return
        moved = [name for name in unknown if name in _SWEEP_FIELDS]
        if moved:
            settings = ", ".join(f"{name}=..." for name in moved)
            raise TypeError(
                f"{self.profile}() takes {', '.join(moved)} in sweep=SweepConfig(...): "
                f"pass sweep=aquakin.SweepConfig({settings})."
            )
        hints = "".join(did_you_mean(name, self.names) for name in unknown)
        raise TypeError(
            f"{self.profile}() got unexpected keyword argument(s) "
            f"{', '.join(repr(n) for n in unknown)}.{hints} The keywords it forwards "
            f"to each inner {self.inner}() fit are: {', '.join(self.names)}."
        )


_SWEEP_FIELDS = frozenset(f.name for f in fields(SweepConfig))
_REACTOR_FORWARDABLE = _Forwardable.of(profile_likelihood, calibrate)


def _cold_starts(optimizer: OptimizerConfig, profile_param: str | None):
    """The explicit start list that seeds the cold fits, or ``None``. The
    profiled parameter is pinned, so it is dropped from dict starts (a vector
    start's entry for it is not read: only the free entries are)."""
    if optimizer.starts is None:
        return None
    return [
        {k: v for k, v in st.items() if k != profile_param} if isinstance(st, dict) else st
        for st in optimizer.starts
    ]


def _point_optimizer(optimizer: OptimizerConfig, warm, cold_starts) -> OptimizerConfig:
    """The optimiser for one grid point. A cold (anchor) point uses the full
    multistart or the explicit start list. A warm-continued point starts from its
    neighbour's optimum (the empty start, which leaves every parameter there) and
    from each explicit start too, since another minimum than the neighbour's can be
    the lower one at this point."""
    if warm is None:
        return replace(optimizer, starts=cold_starts)
    starts = None if cold_starts is None else [{}, *cold_starts]
    return replace(optimizer, n_starts=1, starts=starts)


def _guarded(fit_point, profiled: str):
    """Wrap ``fit_point(value, warm)`` so an inner fit whose solve failed is a
    gap (``None``).

    Only a solve failure, or a fit error raised from one
    (:func:`~aquakin.integrate.calibration.multistart._caused_by_solve_failure`),
    is a gap, surfaced as a warning; any other exception (a bad parameter or
    species name, a shape mismatch, a bug) propagates, since it would fail
    identically at every grid point."""

    def _fit(value, warm):
        try:
            return fit_point(value, warm)
        except Exception as exc:
            if not _caused_by_solve_failure(exc):
                raise
            warnings.warn(
                f"profile inner fit failed at {profiled}={float(value):g} "
                f"({type(exc).__name__}: {exc}); recorded as a gap.",
                stacklevel=3,
            )
            return None

    return _fit


class _PointProgress:
    """A profile sweep's progress, told to ``progress`` (see
    :mod:`aquakin.progress`; ``None`` reports nothing).

    :meth:`start` reports, before each grid-point fit, stage ``"profile"`` with
    the points fitted so far of the grid and the point's label, and returns the
    callable the inner fit reports to: every objective evaluation of the fit is
    passed on under the same count with the point's label in front. Raising
    :class:`aquakin.Cancelled` from ``progress`` stops the sweep."""

    def __init__(self, progress, profiled: str, n_points: int):
        self.progress = progress
        self.profiled = profiled
        self.n_points = n_points
        self.fitted = 0

    def start(self, value):
        """Report the fit at grid value ``value``; return the inner fit's
        ``progress`` (``None`` when nothing is reported)."""
        from aquakin.progress import Progress, report

        label = f"{self.profiled} = {float(value):g}"
        done = self.fitted
        report(self.progress, "profile", done, self.n_points, label)
        self.fitted += 1
        if self.progress is None:
            return None
        outer = self.progress

        def inner(p):
            outer(Progress("profile", done, self.n_points, f"{label}: {p.message}"))

        return inner


def _profile_sweep(grid, fit_point, sweep: SweepConfig):
    """Fit every grid point; return the fits (``None`` for a gap).

    ``fit_point(value, warm)`` fits one point, warm-started from the fit
    ``warm`` (``None`` for a cold fit) and returns an object with ``.loss``, or
    ``None`` on failure. With ``sweep.warm_start`` a cold fit runs only at the
    anchor and each further point continues from its neighbour (up, then down);
    otherwise every point is fitted cold. ``sweep.polish`` then re-fits, for up
    to ``sweep.polish_passes`` passes, any point a neighbour beats by more than
    ``sweep.polish_tol``, warm-started from that neighbour."""
    warm_start, anchor, polish = sweep.warm_start, sweep.anchor, sweep.polish
    polish_passes, polish_tol = sweep.polish_passes, sweep.polish_tol
    n = len(grid)
    fits: list = [None] * n

    if warm_start:
        a_idx = n // 2 if anchor is None else int(np.argmin(np.abs(grid - float(anchor))))
        fits[a_idx] = fit_point(grid[a_idx], None)
        for step in (1, -1):  # sweep up, then down, from the anchor
            last_good = fits[a_idx]
            for i in range(a_idx + step, n if step == 1 else -1, step):
                fits[i] = fit_point(grid[i], last_good)
                if fits[i] is not None:
                    last_good = fits[i]
    else:
        for i in range(n):
            fits[i] = fit_point(grid[i], None)

    if polish:
        for _ in range(polish_passes):
            improved = False
            for i in range(n):
                cur = fits[i]
                for j in (i - 1, i + 1):
                    if not (0 <= j < n) or fits[j] is None:
                        continue
                    cur_loss = np.inf if cur is None else cur.loss
                    if fits[j].loss < cur_loss - polish_tol:
                        cand = fit_point(grid[i], fits[j])
                        if cand is not None and cand.loss < cur_loss - 1e-9:
                            fits[i] = cand
                            cur = cand
                            improved = True
            if not improved:
                break
    return fits


def _warn_coarse_grid(profiled: str, grid: np.ndarray, delta_loss, delta: float, ci) -> None:
    """Warn when an interval was found from too coarse a grid to be right.

    Each bound is interpolated on a parabola through grid points, which needs three of
    them where the profile is low. With three below the threshold a bound is off by at
    most about 2 % of the interval's width for profiles of ordinary shape; with one or
    two, by 10 to 60 % in the worst case. A profile that leaps far over the threshold
    between two points does not say where in between it crossed, however many points lie
    below (:data:`_MAX_STEP_OVER`).
    """
    if ci == (None, None):
        return
    low = np.flatnonzero(delta_loss < delta)
    first, last = low[0], low[-1]
    start, end = grid[max(first - 1, 0)], grid[min(last + 1, len(grid) - 1)]
    if len(low) < _MIN_LOW_POINTS:
        why = (
            f"only {len(low)} of its points lie below the threshold, and fewer than "
            f"{_MIN_LOW_POINTS} cannot place the bounds {ci} well"
        )
    else:
        # The grid point beyond each bound, and the one on its other side.
        beyond = []
        if ci[0] is not None:
            k = int(np.searchsorted(grid, ci[0], side="right")) - 1
            beyond.append((k, k, k + 1))
        if ci[1] is not None:
            k = int(np.searchsorted(grid, ci[1], side="left"))
            beyond.append((k, k - 1, k))
        leaps = [
            (grid[i], grid[j], delta_loss[k] / delta)
            for k, i, j in beyond
            if delta_loss[k] > _MAX_STEP_OVER * delta
        ]
        if not leaps:
            return
        why = "; ".join(
            f"between {a:.6g} and {b:.6g} the profile rises to {times:.3g} times the threshold, "
            "so the bound there is uncertain by that distance"
            for a, b, times in leaps
        )
        start, end = leaps[0][0], leaps[-1][1]
    warnings.warn(
        f"The grid is too coarse for the interval of {profiled}: {why}. Run the profile again "
        f"on a grid between {start:.6g} and {end:.6g}.",
        RuntimeWarning,
        stacklevel=4,
    )


def _beyond_interval(grid, delta_loss, delta: float, ci, fits):
    """What the profile holds below the threshold outside ``ci``: the ranges of another
    region, each as its first and last grid value, and the grid values of the unfinished
    fits that cut the interval's own region.

    An unfinished fit is too high, so one of them inside a region cuts it in two. Values
    count as another region only past a point above the threshold whose fit converged;
    those before one belong to the interval's region."""
    if ci == (None, None):
        return [], []
    level = _level(grid, delta_loss, delta)
    below, above = delta_loss < level, delta_loss >= level  # a failed fit (NaN) is neither
    apart = np.zeros(len(grid), dtype=bool)
    cuts = np.zeros(len(grid), dtype=bool)
    sides = []
    if ci[0] is not None:
        sides.append(np.flatnonzero(grid < ci[0])[::-1])
    if ci[1] is not None:
        sides.append(np.flatnonzero(grid > ci[1]))
    for outward in sides:
        for n, i in enumerate(outward):
            if below[i]:
                between = [j for j in outward[:n] if above[j]]
                apart[i] = any(fits[j].converged for j in between)
                if not apart[i]:
                    cuts[between] = True
    edges = np.flatnonzero(np.diff(np.concatenate([[False], apart, [False]]).astype(int)))
    regions = [
        (float(grid[i]), float(grid[j - 1])) for i, j in zip(edges[::2], edges[1::2], strict=True)
    ]
    return regions, [float(value) for value in grid[cuts]]


def _warn_beyond_interval(profiled: str, grid, delta_loss, delta: float, ci, fits) -> None:
    """Warn when values outside the interval fit the data as well by the same test
    (:func:`_beyond_interval`): in another region than the one around the lowest point,
    or in the same one, cut short by fits that did not finish."""
    regions, cuts = _beyond_interval(grid, delta_loss, delta, ci, fits)
    if regions:
        values = " and ".join(f"{a:.6g}" if a == b else f"{a:.6g} to {b:.6g}" for a, b in regions)
        warnings.warn(
            f"The interval of {profiled}, {ci}, leaves out other values that also fit: the "
            f"profile is below the threshold at the grid values {values} too, with higher "
            "values in between. The interval covers only the region around the lowest point, "
            "and another grid can put that point in another region. See delta_loss.",
            RuntimeWarning,
            skip_file_prefixes=USER_CALL_SKIP,
        )
    if cuts:
        values = ", ".join(f"{value:.6g}" for value in cuts)
        warnings.warn(
            f"The interval of {profiled}, {ci}, may be too narrow: it ends at fits that did not "
            f"finish, at the grid values {values}, and the profile is below the threshold again "
            "beyond them. An unfinished fit is usually too high. Run the profile again with a "
            "higher OptimizerConfig(max_iter=...), or with method='gauss_newton'.",
            RuntimeWarning,
            skip_file_prefixes=USER_CALL_SKIP,
        )


def _profile_result(
    profiled: str, grid: np.ndarray, fits: list, delta: float, prior: _ProfiledPrior | None = None
) -> ProfileResult:
    """Assemble the :class:`ProfileResult` from the per-point fits and the
    :class:`_ProfiledPrior`, if any."""
    loss = _grid_loss(fits, grid, prior)
    if not np.any(np.isfinite(loss)):
        # Every inner fit failed: there is no profile minimum to anchor on, so
        # report a clean 'unidentified' result rather than letting nanmin /
        # nanargmin raise on the all-NaN array.
        return ProfileResult(
            profiled=profiled,
            grid=grid,
            loss=loss,
            delta_loss=loss.copy(),
            mle=float("nan"),
            ci=(None, None),
            fits=fits,
            delta=delta,
        )
    delta_loss = loss - np.nanmin(loss)
    mle = float(grid[int(np.nanargmin(loss))])
    ci = _interp_ci(grid, delta_loss, delta)
    _warn_coarse_grid(profiled, grid, delta_loss, delta, ci)
    _warn_beyond_interval(profiled, grid, delta_loss, delta, ci, fits)
    return ProfileResult(
        profiled=profiled,
        grid=grid,
        loss=loss,
        delta_loss=delta_loss,
        mle=mle,
        ci=ci,
        fits=fits,
        delta=delta,
    )
