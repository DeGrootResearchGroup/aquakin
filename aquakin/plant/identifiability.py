"""Identifiability of plant parameters: Fisher information, sensor choice, profiles.

The plant analogues of :func:`aquakin.fisher_information` and
:func:`aquakin.profile_likelihood`. Both read a plant's outputs the way
:meth:`Plant.calibrate` does -- as channels of reconstructed streams, named by
:class:`~aquakin.plant.PlantObservable` -- and work in its coordinates: plant
parameters by ``"<model>.<param>"`` name, each through its transform.

:func:`plant_fisher_information` evaluates

    F = sum_r  S_r^T  Sigma_r^{-1}  S_r

over the runs ``r`` of a design, where ``S_r`` is the sensitivity of run
``r``'s observed channels to the unconstrained free parameters and
``Sigma_r = diag(sigma_r^2)`` its noise covariance. It needs assumed parameter
values and the design (initial state, sampling times, observed channels, noise),
never data. At a :meth:`Plant.calibrate` MAP with ``loss="nll"`` and the
Gauss-Newton Laplace Hessian it equals that Hessian.

The sensitivity comes from one of two solves:

- ``mode="forward"`` -- :meth:`Plant.solve_sensitivity`, the variational
  ``[y; S]`` solve, gives the state sensitivity ``dy/dtheta`` at every sampling
  time, and the observed channels' sensitivity is its image under the stream
  reconstruction (a Jacobian-vector product per parameter). Its memory does not
  grow with the number of observations, so it suits long horizons.
- ``mode="reverse"`` -- the stable discrete adjoint through ``plant.solve`` (the
  solve :meth:`Plant.calibrate` differentiates), one pullback per observation
  row. It suits a design with few observations and many parameters.

:func:`plant_rank_sensor_sets` chooses what to measure: it scores candidate
:class:`SensorSet` s by a design criterion of their information (plus a base set
already in place), from one sensitivity solve shared by every candidate.

:func:`plant_profile_likelihood` fixes one parameter at each value on a grid,
re-fits the others with :meth:`Plant.calibrate`, and reads the likelihood-ratio
interval off the profile -- the same warm-started continuation, polish pass and
interval interpolation as the reactor profile.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.hints import did_you_mean
from aquakin.integrate._common import (
    DifferentiationConfig,
    IntegratorConfig,
    check_finite_gradient,
    to_native_time,
)
from aquakin.integrate._moved import names_moved_use_priors
from aquakin.integrate._transforms import dphysical_dunconstrained
from aquakin.integrate.calibrate import FreeICConfig, OptimizerConfig
from aquakin.integrate.calibration.config import PriorConfig
from aquakin.integrate.calibration.problem import check_t_obs, default_t_span
from aquakin.integrate.experiment_design import CandidateScore
from aquakin.integrate.fisher import FisherInformation
from aquakin.integrate.profile import ProfileResult, SweepConfig
from aquakin.integrate.seam import (
    _FULL_LAPLACE,
    _check_criterion,
    _check_frees_something,
    _check_profile_args,
    _cold_starts,
    _criterion,
    _Forwardable,
    _guarded,
    _ic_coordinate_names,
    _information_priors,
    _observation_noise,
    _point_optimizer,
    _PointProgress,
    _profile_result,
    _profile_sweep,
    _ranked_scores,
    _rate_prior,
    _resolve_ic_coords,
    _resolve_transforms,
    _sigma_in_model_units,
    _sigma_per_dataset,
    _simplex_pools,
    _subset_indices,
    _SweepPoint,
    _threshold,
)
from aquakin.plant.calibrate import (
    _check_free_params,
    _free_ic_slots,
    _Measurement,
    _normalize_free_ic,
    _normalize_observables,
    _PlantForwardModel,
    _PlantParamNamespace,
    _resolve_observable_columns,
    calibrate_plant,
    measured,
    per_run,
    per_run_span,
    unit_factors,
)
from aquakin.plant.sensitivity import output_sensitivity
from aquakin.plant.sensitivity_settings import PlantSensitivitySettings
from aquakin.plant.shared_limits import held_within_shared_limits, settings_refused
from aquakin.plant.state_checks import check_solve_start
from aquakin.plant.switch_constants import refuse_switch_parameters, switch_parameters
from aquakin.plant.units import stream_model
from aquakin.progress import report

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.plant import Plant

_MODES = ("forward", "reverse")


# --- Fisher information --------------------------------------------------


def _is_run_list(t_obs) -> bool:
    """A list of sampling-time arrays (one per run) rather than one array."""
    return (
        isinstance(t_obs, (list, tuple))
        and len(t_obs) > 0
        and isinstance(t_obs[0], (list, tuple, np.ndarray, jnp.ndarray))
    )


def _observed_channels(plant: Plant, resolved_observables, ts_native, states, p):
    """The observed channels at each saved time, shape ``(n_t, n_observed)``:
    the plant's outputs reconstructed from ``states`` (``(n_t, ndof)``) at the
    native times ``ts_native`` and parameters ``p``, in observable order.
    Differentiable in ``states`` and ``p``."""
    keys = [plant._parse_endpoint(endpoint, role="source") for endpoint, *_ in resolved_observables]

    def _at(t, y):
        outputs = plant.outputs_at(t, y, p)
        return jnp.concatenate(
            [
                measured(outputs[key].C, outputs[key].Q, outputs[key].scalars.get("T"), m, p, y)
                for key, (_, m) in zip(keys, resolved_observables, strict=True)
            ]
        )

    return jax.vmap(_at)(ts_native, states)


def _forward_sensitivity(plant, run, resolved_observables, p, free_idx, wrt, wrt_initial, options):
    """``(y_obs, dy_obs/dphysical)`` of one run from the variational solve,
    shapes ``(n_t, n_obs)`` and ``(n_t, n_obs, k + m)``: the ``k`` parameters,
    then the ``m`` initial pools ``wrt_initial``.

    :meth:`Plant.solve_sensitivity` gives ``S = dy/dtheta`` (and ``dy/dy0``
    for the pools) at the sampling times; the channels' sensitivity is
    ``dg/dy . S + dg/dtheta`` for the reconstruction ``g``, one
    Jacobian-vector product per column. A pool enters only through the
    state, so its column has no ``dg/dtheta`` term."""
    span, t_eval, _ = to_native_time(plant.time_unit, run["time_unit"], run["t_span"], run["t_obs"])
    settings = PlantSensitivitySettings.from_keywords(options, what="sensitivity_options")
    ts, ys, S = plant.solve_sensitivity(
        p,
        wrt,
        wrt_initial=wrt_initial,
        t_span=span,
        t_eval=jnp.asarray(t_eval),
        y0=run["y0"],
        settings=settings,
    )

    def g(states, free_values):
        return _observed_channels(
            plant, resolved_observables, ts, states, p.at[free_idx].set(free_values)
        )

    return output_sensitivity(g, ys, S, p[free_idx])


def _reverse_sensitivity(plant, run, resolved_observables, p, free_idx, integrator, diff):
    """``(y_obs, dy_obs/dphysical)`` of one run from reverse-mode AD through
    ``plant.solve`` -- the forward model :meth:`Plant.calibrate` uses, so the
    two differentiate the same discrete solve. The columns are the parameters,
    then the initial pools at the run's flat state slots ``run["ic_idx"]``."""
    ic_idx = run["ic_idx"]
    fm = _PlantForwardModel(
        plant=plant,
        observables=resolved_observables,
        y0=run["y0"],
        integrator=integrator,
        diff=diff,
        time_unit=run["time_unit"],
        use_c0_as_y0=bool(ic_idx.size),
    )
    span = (float(run["t_span"][0]), float(run["t_span"][1]))
    t_obs = jnp.asarray(run["t_obs"])
    y0 = run["y0"]

    def h(free_values, pools):
        # With free pools ``C0`` is the run's state with its pools set, as a
        # free-IC fit passes it; otherwise a placeholder the model does not read.
        C0 = y0.at[ic_idx].set(pools) if ic_idx.size else None
        return fm.solve_trajectory(p.at[free_idx].set(free_values), C0, span, t_obs)

    pools = y0[ic_idx] if ic_idx.size else jnp.zeros(0)
    y_obs = h(p[free_idx], pools)
    # One pullback per observation entry.
    d_rates, d_pools = jax.jacrev(h, argnums=(0, 1))(p[free_idx], pools)
    return y_obs, jnp.concatenate([d_rates, d_pools], axis=-1)


@names_moved_use_priors("plant_fisher_information")
def plant_fisher_information(
    plant,
    observables,
    t_obs,
    free_params: list[str],
    *,
    sigma,
    relative_sigma: bool = False,
    sigma_floor: float = 0.0,
    mask=None,
    t_span=None,
    y0=None,
    params: jnp.ndarray | None = None,
    transforms: dict[str, str] | None = None,
    priors: PriorConfig | None = None,
    free_ic: FreeICConfig | None = None,
    mode: str = "forward",
    time_unit: str | None = None,
    integrator=None,
    diff: DifferentiationConfig = DifferentiationConfig(),
    sensitivity_options: dict | None = None,
    progress=None,
) -> FisherInformation:
    """Fisher information of a plant design at assumed parameter values.

    Parameters
    ----------
    plant : Plant or list of Plant
        The plant, with its influent(s) added. A list gives one plant per run,
        for runs that differ in their influent; they must share the parameter
        names.
    observables : list
        The measured channels, in the forms :meth:`Plant.calibrate` accepts: a
        :class:`PlantObservable`, a ``(stream_or_unit, channels)`` pair, a
        ``{"stream": ..., "channels": ...}`` dict, or a bare stream name. A unit
        name reads the unit's outlet, so a concentration unit's states are
        observed through it (``("digester", ["S_IN", "S_gas_ch4"])``). The
        columns run in observable order, channels within a stream first.
    t_obs : array-like or list of array-like
        Sampling times, strictly ascending, shape ``(n_t,)``, in the plant's
        time unit (or ``time_unit``). A list of arrays describes a multi-run
        design (one entry per run); the runs' information adds.
    free_params : list of str
        Plant parameters to estimate (``"<model>.<param>"``). The initial state
        is taken as known, except the pools ``free_ic`` names.
    sigma : float, array-like, list, or NoiseConfig
        Measurement standard deviation: a scalar, one value per observed
        channel ``(n_observed,)``, or one per observation ``(n_t, n_observed)``.
        In a multi-run design a list gives one such entry per run. A
        :class:`NoiseConfig` gives it together with its noise model and the
        units it is in; ``relative_sigma`` and ``sigma_floor`` are then left at
        their defaults.
    relative_sigma : bool, optional
        Read ``sigma`` as relative to the signal: the standard deviation of an
        observation is ``max(sigma * |y|, sigma_floor)``, with ``y`` the
        predicted channel at the assumed parameters. Default ``False``
        (``sigma`` is absolute).
    sigma_floor : float, optional
        Lower bound on a relative standard deviation, so a channel near zero
        does not carry unbounded information. Used only with
        ``relative_sigma``.
    mask : array-like of bool or list, optional
        Which observations are taken: ``True`` where a channel is measured at a
        sampling time, broadcasting to ``(n_t, n_observed)``. An unmeasured
        entry carries no information. One per run in a multi-run design.
        ``None`` measures everything.
    t_span : tuple or list of tuple, optional
        Integration window ``(t0, t1)``; defaults to ``(0, t_obs[-1])``, as in
        :meth:`Plant.calibrate`, so ``y0`` is the state at ``t = 0``. One per run, or one shared by every run.
    y0 : jnp.ndarray or list, optional
        Initial plant state (e.g. ``bsm2_warm_start(plant)``); defaults to the
        plant's initial state. One per run, or one shared by every run.
    params : jnp.ndarray, optional
        Full parameter vector the information is evaluated at. Defaults to
        :meth:`Plant.default_parameters`.
    transforms : dict, optional
        Per-parameter transform override (``"positive_log"``, ``"logit"``,
        ``"none"``); otherwise each parameter's model-declared transform.
    priors : PriorConfig, optional
        Add the prior precision of the rate priors ``priors`` selects to ``F``
        (see :class:`aquakin.PriorConfig`; ``PriorConfig()`` takes the
        model-declared ones). Default ``None``: the information from the data
        alone. With ``free_ic.prior_log_std`` it also adds that prior's
        precision on the pool coordinates, as :func:`aquakin.fisher_information`
        does.
    free_ic : FreeICConfig, optional
        Initial pools to estimate alongside ``free_params``, as
        ``"unit.species"`` slots of concentration units (the slots
        :meth:`Plant.calibrate` fits): a tank's starting biomass, say, which a
        campaign on a running plant does not know. Each run gets its own
        pools, in log space and named ``"ic[r].<unit>.<species>"``, evaluated
        at the run's ``y0``, where they must be positive; with
        ``fixed_total=True`` a run's coordinates are the log-ratios
        ``"ic[r].<pool_j>:<pool_0>"`` of a split whose total is known.
        ``bounds`` is not used. Default ``None``: the initial state is known.
    mode : {"forward", "reverse"}, optional
        ``"forward"`` (default) takes the sensitivity from
        :meth:`Plant.solve_sensitivity`, whose memory does not grow with the
        number of observations. ``"reverse"`` differentiates ``plant.solve``
        with ``diff`` (the stable discrete adjoint by default), one pullback per
        observation; it is the solve :meth:`Plant.calibrate` differentiates.
        It is a separate choice from ``diff``, which only shapes the reverse
        path: the plant sensitivity functions take ``mode=`` where the reactor
        ones (:func:`aquakin.sensitivity`, :func:`aquakin.dgsm`) take
        ``diff=DifferentiationConfig(mode=...)``. The two are kept as they are
        until the sensitivity interfaces are revised together.
    time_unit : str, optional
        Unit of ``t_obs`` and ``t_span``.
    integrator : IntegratorConfig, optional
        Plant integrator for ``mode="reverse"``.
    diff : DifferentiationConfig, optional
        How the gradient flows through ``plant.solve`` in ``mode="reverse"``.
    sensitivity_options : dict, optional
        The fields of :class:`~aquakin.plant.PlantSensitivitySettings` for
        :meth:`Plant.solve_sensitivity` in ``mode="forward"`` (``rtol``,
        ``atol``, ``sens_rtol``, ``factormax``, ``dtmax``, ``max_steps``, ...).
    progress : callable, optional
        Called with a :class:`aquakin.Progress` (stage ``"design"``) before each
        run's sensitivity solve; raise :class:`aquakin.Cancelled` from it to stop.

    Returns
    -------
    FisherInformation
        The matrix over ``free_params`` and then the ``free_ic`` pool
        coordinates (run by run), in unconstrained coordinates, with the
        physical-space matrix and the Cramer-Rao standard deviations as methods.
        ``jacobian`` stacks the noise-scaled sensitivity rows run by run, each
        ``(n_t, n_observed)`` block flattened time-major.

    Raises
    ------
    KeyError
        If a parameter, stream, channel or ``free_ic`` slot is unknown.
    ValueError
        If ``mode`` is unknown, the runs are inconsistent, a noise level is not
        positive, or a ``free_ic`` pool is not positive in its run's ``y0``.

    Notes
    -----
    In the forward mode a channel's sensitivity is ``dg/dy . S + dg/dtheta``:
    the state sensitivity carried through the stream reconstruction ``g``, plus
    the reconstruction's own dependence on the parameters (a translator that
    reads a model parameter). Both modes therefore differentiate the same
    observed quantity and agree to the solver tolerance.

    Examples
    --------
    >>> fim = plant_fisher_information(
    ...     plant, [("effluent", ["SNH", "SNO"])], jnp.linspace(1.0, 7.0, 25),
    ...     ["asm1.muH", "asm1.KS"], sigma=[0.2, 0.5], y0=bsm1_warm_start(plant))
    >>> aquakin.identifiability(fim.matrix, names=fim.names,
    ...                         values=fim.values, transforms=fim.transforms)
    """
    design = _PlantDesign(
        plant,
        t_obs,
        free_params,
        t_span=t_span,
        y0=y0,
        params=params,
        transforms=transforms,
        priors=priors,
        free_ic=free_ic,
        time_unit=time_unit,
        route=_SensitivityRoute(mode, integrator, diff, sensitivity_options),
    )
    noise = _noise_config(sigma, relative_sigma, sigma_floor)
    n_runs = design.n_runs
    sigma_list = _sigma_per_dataset(noise.sigma, n_runs, design.multi)
    mask_list = per_run(mask, n_runs, "mask") if design.multi else [mask]
    observable_specs = _normalize_observables(observables, None, None)

    p = design.p0
    dphys = design.dphysical(p)
    blocks = []
    for r in range(n_runs):
        report(progress, "design", r, n_runs, f"run {r + 1} of {n_runs}")
        resolved, _ = _resolve_observable_columns(design.plants[r], observable_specs)
        y_obs, dy = design.sensitivity(r, resolved, p)
        factors = unit_factors(design.plants[r], observable_specs, noise.units, "noise units")
        sig, floor = _in_plant_units(sigma_list[r], noise, factors)
        blocks.append(
            _scaled_rows(
                y_obs,
                design.coordinates(r, dy, dphys),
                sig,
                mask_list[r],
                noise.relative_sigma,
                floor,
                label=f"run {r}",
            )
        )
    prior = design.prior_rows(dphys)
    if prior is not None:
        blocks.append(prior)

    J = jnp.concatenate(blocks)
    _check_finite_sensitivity(J)
    J = np.asarray(J)
    F = J.T @ J
    return FisherInformation(
        matrix=0.5 * (F + F.T),
        names=list(design.names),
        transforms=design.transforms,
        values=design.values(p),
        jacobian=J,
    )


# --- The design shared by the Fisher information and sensor-set ranking ---


def _check_sigma_floor(relative_sigma: bool, sigma_floor: float) -> None:
    if relative_sigma and sigma_floor < 0.0:
        raise ValueError(f"sigma_floor must be >= 0; got {sigma_floor}.")


@dataclass(frozen=True)
class NoiseConfig:
    """A measurement noise level, its noise model, and the units it is in.

    Parameters
    ----------
    sigma : float, array-like, or list
        Measurement standard deviation, in the forms
        :func:`plant_fisher_information` takes for ``sigma``.
    relative_sigma : bool, optional
        Read ``sigma`` as relative to the signal: an observation's standard
        deviation is ``max(sigma * |y|, sigma_floor)``. Default ``False``.
    sigma_floor : float, optional
        Lower bound on a relative standard deviation. Used only with
        ``relative_sigma``.
    units : dict[str, str], optional
        ``channel -> unit`` for a channel whose noise is given in another unit
        than the plant's (``{"SNH": "mg/L"}``): an absolute ``sigma``, or with
        ``relative_sigma`` the ``sigma_floor`` (a relative ``sigma`` has no
        unit), is converted into the channel's unit. A unit of another
        quantity, or one that cannot be read, is refused. ``None`` (default)
        takes the noise in the plant's units.
    """

    sigma: ArrayLike | Sequence
    relative_sigma: bool = False
    sigma_floor: float = 0.0
    units: dict[str, str] | None = None


def _noise_config(sigma, relative_sigma: bool, sigma_floor: float) -> NoiseConfig:
    """``sigma`` and the noise keywords as one checked :class:`NoiseConfig`."""
    if isinstance(sigma, NoiseConfig):
        if relative_sigma or sigma_floor != 0.0:
            raise ValueError(
                "sigma is a NoiseConfig: give relative_sigma and sigma_floor in it, not beside it."
            )
        noise = sigma
    else:
        noise = NoiseConfig(sigma, relative_sigma, sigma_floor)
    _check_sigma_floor(noise.relative_sigma, noise.sigma_floor)
    return noise


def _in_plant_units(sigma, noise: NoiseConfig, factors):
    """One run's ``(sigma, sigma_floor)`` in the plant's units.

    ``factors`` are the per-column factors of :func:`unit_factors` for
    ``noise.units`` (``None`` when nothing is converted). A relative ``sigma``
    is a ratio, so only its floor is converted, becoming one value per column.
    """
    if factors is None:
        return sigma, noise.sigma_floor
    if noise.relative_sigma:
        return sigma, noise.sigma_floor * jnp.asarray(factors)
    return _sigma_in_model_units(sigma, factors), noise.sigma_floor


def _check_finite_sensitivity(J) -> None:
    check_finite_gradient(
        J,
        what="the plant Fisher-information sensitivity",
        remedy=(
            'try mode="reverse" (the stable discrete adjoint), or tighten the '
            "variational solve through sensitivity_options"
        ),
    )


@dataclass(frozen=True)
class _SensitivityRoute:
    """How a design's sensitivities are computed: the public functions'
    ``mode``, ``integrator``, ``diff`` and ``sensitivity_options``, as given."""

    mode: str
    integrator: IntegratorConfig | None
    diff: DifferentiationConfig
    sensitivity_options: dict | None


class _PlantDesign:
    """The resolved runs and parameter setup of a plant design.

    Validates the runs (plants, sampling times, windows, initial states), the
    free parameters, the free initial pools and their transforms once, and
    exposes what every information evaluation needs: :meth:`sensitivity` (one
    run's observed channels and their sensitivity to the physical free
    parameters and pools, from the forward or reverse solve),
    :meth:`dphysical` (the parameters' chain to the unconstrained coordinates
    at a parameter vector), :meth:`coordinates` (a run's sensitivity in the
    estimated coordinates) and :meth:`prior_rows`.
    Shared by :func:`plant_fisher_information` and
    :func:`plant_rank_sensor_sets`, so the two build the same matrix."""

    def __init__(
        self,
        plant,
        t_obs,
        free_params,
        *,
        t_span,
        y0,
        params,
        transforms,
        priors,
        free_ic,
        time_unit,
        route,
    ):
        if route.mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}; got {route.mode!r}.")
        _check_frees_something(free_params, free_ic)
        self.mode = route.mode
        self.integrator = IntegratorConfig() if route.integrator is None else route.integrator
        self.diff = route.diff
        self.options = dict(route.sensitivity_options or {})

        self.multi = _is_run_list(t_obs)
        tobs_list = list(t_obs) if self.multi else [t_obs]
        self.n_runs = len(tobs_list)
        if isinstance(plant, (list, tuple)):
            self.plants = list(plant)
            if len(self.plants) != self.n_runs:
                raise ValueError(
                    f"plant has {len(self.plants)} entries but there are {self.n_runs} runs."
                )
        else:
            self.plants = [plant] * self.n_runs
        y0_list = per_run(y0, self.n_runs, "y0") if self.multi else [y0]
        span_list = per_run_span(t_span, self.n_runs, self.multi)

        self.ns = _PlantParamNamespace(self.plants[0])
        _check_free_params(self.ns, free_params)
        names = list(self.ns.param_index)
        for r, pl in enumerate(self.plants[1:], start=1):
            if list(pl.parameter_names()) != names:
                raise ValueError(f"run {r}: its plant has different parameters from run 0's.")
            refuse_switch_parameters(pl, free_params, "free_params")
        self.free_params = list(free_params)
        self.rate_transforms = _resolve_transforms(self.ns, free_params, transforms)
        self.free_idx = jnp.asarray([self.ns.param_index[n] for n in free_params], dtype=int)
        # A kinetic-only vector is padded with the flow setpoints' defaults, as
        # every plant solve pads it, so a free setpoint indexes its value.
        plant0 = self.plants[0]
        self.p0 = plant0.default_parameters() if params is None else plant0._coerce_params(params)
        self.n_given = int(self.p0.shape[0] if params is None else jnp.shape(params)[0])
        self.active_priors = _information_priors(self.ns, free_params, priors)

        self.runs = []
        for r in range(self.n_runs):
            tobs = check_t_obs(jnp.asarray(tobs_list[r], dtype=float), where=f"run {r}: ")
            span = span_list[r]
            if span is None:
                span = default_t_span(tobs)
            self.runs.append(
                {
                    "t_obs": tobs,
                    "t_span": (float(span[0]), float(span[1])),
                    "y0": None if y0_list[r] is None else jnp.asarray(y0_list[r], dtype=float),
                    "time_unit": time_unit,
                }
            )
        self._resolve_free_ic(free_ic, priors)

    def _resolve_free_ic(self, free_ic, priors):
        """The free pools: their slots, coordinates, names and prior.

        Each run's pools are read from its ``y0`` (the plant's initial state
        when none is given), so that state is filled in here."""
        specs = _normalize_free_ic(free_ic.species if free_ic is not None else None)
        labels = _free_ic_slots(self.plants[0], specs)[0]
        self.ic_labels = labels
        m = len(labels)
        for run, pl in zip(self.runs, self.plants, strict=True):
            # Each run's slots in its own plant's state.
            run["ic_idx"] = np.asarray(_free_ic_slots(pl, specs)[1], dtype=int)
            if m and run["y0"] is None:
                run["y0"] = pl.initial_state()
        pools = (
            [np.asarray(run["y0"], dtype=float)[run["ic_idx"]] for run in self.runs] if m else []
        )
        _, _, self.ic_fixed_total = _resolve_ic_coords(
            labels,
            free_ic.bounds if free_ic is not None else (),
            bool(free_ic is not None and free_ic.fixed_total),
            pools,
        )
        for r, run_pools in enumerate(pools):
            if np.any(run_pools <= 0.0):
                raise ValueError(
                    f"run {r}: the free_ic pools {labels} must be positive in y0 "
                    f"(they are estimated in log space); got {run_pools.tolist()}."
                )
        self.m_theta = m - 1 if self.ic_fixed_total else m
        self.ic_prior = (
            free_ic.prior_log_std if (priors is not None and free_ic is not None and m) else None
        )
        ic_names = _ic_coordinate_names(labels, self.n_runs, self.ic_fixed_total) if m else []
        self.names = self.free_params + ic_names
        self.transforms = self.rate_transforms + ["positive_log"] * len(ic_names)

    def dphysical(self, p) -> np.ndarray:
        """``d physical / d unconstrained`` per free parameter at ``p``, after
        checking each value lies in its transform's domain."""
        values = np.asarray(p)[np.asarray(self.free_idx)]
        for name, tr, value in zip(self.free_params, self.rate_transforms, values, strict=True):
            if tr == "positive_log" and value <= 0.0:
                raise ValueError(
                    f"Parameter '{name}' has transform 'positive_log' but value {value}."
                )
            if tr == "logit" and not 0.0 < value < 1.0:
                raise ValueError(f"Parameter '{name}' has transform 'logit' but value {value}.")
        return np.asarray(
            [
                float(dphysical_dunconstrained(float(v), tr, xp=np))
                for v, tr in zip(values, self.rate_transforms, strict=True)
            ]
        )

    def values(self, p) -> dict[str, float]:
        """The estimated quantities' physical values at ``p``, by name: the
        parameters, then each run's pools (pool ratios ``c_j / c_0`` for a
        fixed-total split)."""
        rate = [float(p[i]) for i in np.asarray(self.free_idx)]
        pools = []
        for run in self.runs if self.ic_labels else []:
            c = np.asarray(run["y0"], dtype=float)[run["ic_idx"]]
            pools += list(c[1:] / c[0]) if self.ic_fixed_total else list(c)
        return dict(zip(self.names, [*rate, *(float(v) for v in pools)], strict=True))

    def _pool_chain(self, r: int) -> jnp.ndarray:
        """``d pools / d coordinates`` of run ``r``, shape ``(m, m_theta)``:
        ``diag(pools)`` for log pools, the softmax Jacobian for a split."""
        c = jnp.asarray(self.runs[r]["y0"])[self.runs[r]["ic_idx"]]
        if not self.ic_fixed_total:
            return jnp.diag(c)
        z = jnp.log(c[1:]) - jnp.log(c[0])
        return jax.jacfwd(_simplex_pools)(z, jnp.sum(c))

    def coordinates(self, r: int, dy, dphys):
        """Run ``r``'s sensitivity in the estimated coordinates.

        ``dy`` (``(n_t, n_obs, k + m)``, per physical parameter and pool, from
        :meth:`sensitivity`) is chained to the unconstrained coordinates: the
        parameters by ``dphys``, the pools to their own run's block of
        coordinates, which the other runs' rows leave at zero. Returns
        ``(n_t, n_obs, len(names))``."""
        k = len(self.free_params)
        rate = dy[..., :k] * dphys
        if not self.ic_labels:
            return rate
        pools = jnp.einsum("tom,mc->toc", dy[..., k:], self._pool_chain(r))
        zeros = jnp.zeros(dy.shape[:2] + (self.m_theta,), dy.dtype)
        blocks = [pools if q == r else zeros for q in range(self.n_runs)]
        return jnp.concatenate([rate, *blocks], axis=-1)

    def sensitivity(self, r: int, resolved_observables, p):
        """Run ``r``'s observed channels and their sensitivity to the physical
        free parameters and then the free pools at ``p``, shapes
        ``(n_t, n_obs)`` and ``(n_t, n_obs, k + m)``."""
        if self.mode == "forward":
            return _forward_sensitivity(
                self.plants[r],
                self.runs[r],
                resolved_observables,
                p,
                self.free_idx,
                self.free_params,
                self.ic_labels,
                self.options,
            )
        return _reverse_sensitivity(
            self.plants[r],
            self.runs[r],
            resolved_observables,
            p,
            self.free_idx,
            self.integrator,
            self.diff,
        )

    def prior_rows(self, dphys):
        """The prior's rows of the scaled Jacobian, or ``None`` without priors:
        ``diag(dphys / std)`` on the parameters with a prior, and
        ``1 / free_ic.prior_log_std`` on every pool coordinate when that prior
        is active."""
        n = len(self.names)
        k = len(self.free_params)
        rows = []
        if self.active_priors:
            std = np.asarray([self.active_priors.get(n, (0.0, 1.0))[1] for n in self.free_params])
            on = np.asarray([n in self.active_priors for n in self.free_params], dtype=float)
            rows.append(np.eye(k, n) * (on * dphys / std)[:, None])
        if self.ic_prior:
            rows.append(np.eye(n - k, n, k) / self.ic_prior)
        return jnp.asarray(np.concatenate(rows)) if rows else None


def _scaled_rows(y_obs, dy, sigma, mask, relative_sigma, sigma_floor, *, label):
    """Noise-scaled Jacobian rows of one run, ``(n_t * n_obs, k)``, time-major.

    ``dy`` (``(n_t, n_obs, k)``, in the estimated coordinates, from
    :meth:`_PlantDesign.coordinates`) is divided by the noise. A relative
    ``sigma`` is ``max(sigma * |y_obs|, sigma_floor)``, evaluated at the
    assumed parameters; an unmeasured (masked) entry gives an exactly zero
    row."""
    n_t, n_obs = int(y_obs.shape[0]), int(y_obs.shape[1])
    if relative_sigma:
        sigma = jnp.maximum(
            jnp.broadcast_to(jnp.asarray(sigma, dtype=float), (n_t, n_obs)) * jnp.abs(y_obs),
            sigma_floor,
        )
    _, keep, sigma_div = _observation_noise(label, sigma, mask, n_t, n_obs)
    scaled = dy / sigma_div[..., None]
    if keep is not None:
        scaled = jnp.where(keep[..., None], scaled, 0.0)
    return scaled.reshape(-1, dy.shape[-1])


# --- Ranking candidate sensor sets ------------------------------------------


@dataclass(frozen=True)
class SensorSet:
    """A candidate set of measurements on a plant, with their noise.

    Parameters
    ----------
    observables : list
        The measured channels, in the forms :meth:`Plant.calibrate` accepts (a
        :class:`PlantObservable`, a ``(stream_or_unit, channels)`` pair, a
        ``{"stream": ..., "channels": ...}`` dict, or a bare stream name).
    sigma : float or array-like
        Measurement standard deviation: a scalar, one value per channel
        (``(n_observed,)``, in observable order), or one per observation
        ``(n_t, n_observed)``.
    mask : array-like of bool, optional
        Which observations are taken, broadcasting to ``(n_t, n_observed)``;
        ``None`` measures everything.
    relative_sigma : bool, optional
        Read ``sigma`` as relative to the signal, as in
        :func:`plant_fisher_information`.
    sigma_floor : float, optional
        Lower bound on a relative standard deviation.
    name : str, optional
        A label carried for the caller's convenience.
    sigma_units : dict[str, str], optional
        ``channel -> unit`` for a channel whose noise is given in another unit
        than the plant's, converted as :class:`NoiseConfig` ``units`` are.

    Notes
    -----
    In a multi-run design ``sigma`` and ``mask`` apply to every run, so a
    per-observation array must suit each run's sampling times.
    """

    observables: list
    sigma: ArrayLike | Sequence[float]
    mask: jnp.ndarray | None = None
    relative_sigma: bool = False
    sigma_floor: float = 0.0
    name: str | None = None
    sigma_units: dict[str, str] | None = None


def _union_columns(plant: Plant, sensor_sets):
    """Every stream any of ``sensor_sets`` reads, observed whole, plus how each
    set's channels follow from it.

    Returns ``(union_observables, maps)``. The union observes each stream once:
    every species, then its flow, then its temperature when some set measures
    it. Per sensor set, a map is ``(M, idx, theta0, dM)``: the set's channels
    are ``union_values @ M(p)`` with ``M(p) = M + Σ_i (p[idx_i] - theta0_i)
    dM[i]`` (the weights of composition channels follow their parameters). The
    measurements are linear in the stream, so the same ``M(p)`` maps the
    sensitivities, and a free composition parameter adds ``union_values @ dM``.
    Two spellings of one port (a registered name and its ``"unit.port"``) share
    columns; a unit name that reads species from the unit's state (a digester's
    headspace, ``_Measurement.held``) has its own."""
    sets = []
    temperature: set = set()
    for ss in sensor_sets:
        specs = _normalize_observables(ss.observables, None, None)
        resolved, _ = _resolve_observable_columns(plant, specs)
        pieces = []
        for endpoint, m in resolved:
            # A unit name reading species from the unit's state (m.held) is
            # not the same columns as its port read as the outlet.
            key = (plant._parse_endpoint(endpoint, role="source"), m.held)
            if m.uses_temperature:
                temperature.add(key)
            pieces.append((key, endpoint, m))
        sets.append(pieces)

    offsets: dict = {}
    union: list = []
    width = 0
    for pieces in sets:
        for key, endpoint, m in pieces:
            if key in offsets:
                continue
            unit = key[0][0]
            n = stream_model(plant.units[unit], unit, "be a sensor").n_species
            extra = 2 if key in temperature else 1
            whole = np.concatenate([np.eye(n), np.zeros((n, extra))], axis=1)
            flow = np.zeros(n + extra)
            flow[n] = 1.0
            temp = np.zeros(n + extra)
            if extra == 2:
                temp[n + 1] = 1.0
            offsets[key] = width
            union.append(
                (
                    endpoint,
                    _Measurement(
                        stream=m.stream,
                        W=jnp.asarray(whole),
                        q=jnp.asarray(flow),
                        t=jnp.asarray(temp),
                        idx=np.zeros(0, int),
                        theta0=jnp.zeros(0),
                        dW=jnp.zeros((0, n, n + extra)),
                        uses_temperature=extra == 2,
                        held=m.held,
                    ),
                )
            )
            width += n + extra

    maps = []
    for pieces in sets:
        k = sum(m.width for _, _, m in pieces)
        names = sorted({int(i) for _, _, m in pieces for i in m.idx})
        where = {i: j for j, i in enumerate(names)}
        M = np.zeros((width, k))
        dM = np.zeros((len(names), width, k))
        theta0 = np.zeros(len(names))
        col = 0
        for key, _, m in pieces:
            offset, n, w = offsets[key], m.W.shape[0], m.width
            M[offset : offset + n, col : col + w] = np.asarray(m.W)
            M[offset + n, col : col + w] = np.asarray(m.q)
            if m.uses_temperature:
                M[offset + n + 1, col : col + w] = np.asarray(m.t)
            for i, flat in enumerate(m.idx):
                j = where[int(flat)]
                dM[j, offset : offset + n, col : col + w] = np.asarray(m.dW[i])
                theta0[j] = float(m.theta0[i])
            col += w
        maps.append((M, np.asarray(names, int), theta0, dM))
    return tuple(union), maps


def _set_noises(plants, sets):
    """Each sensor set's checked noise, and per run (``plants``) its unit
    factors: ``(noises, factors)`` with ``factors[run][set]``."""
    noises = [
        _noise_config(
            NoiseConfig(ss.sigma, ss.relative_sigma, ss.sigma_floor, ss.sigma_units), False, 0.0
        )
        for ss in sets
    ]
    factors = [
        [
            unit_factors(
                pl,
                _normalize_observables(ss.observables, None, None),
                ss.sigma_units,
                f"sensor set {i}: sigma_units",
            )
            for i, ss in enumerate(sets)
        ]
        for pl in plants
    ]
    return noises, factors


def _set_channels(y_all, dy_all, set_map, p, free_idx):
    """A sensor set's channels and their sensitivities from the union's.

    ``y_all`` is ``(n_t, width)`` and ``dy_all`` ``(n_t, width, k)``; the map is
    one of :func:`_union_columns`'. A free parameter that the set's weights
    depend on adds ``y_all @ dM`` to its sensitivity column."""
    M, idx, theta0, dM = set_map
    p = np.asarray(p)
    Mp = M + np.tensordot(p[idx] - theta0, dM, axes=1) if idx.size else M
    y = y_all @ Mp
    dy = jnp.einsum("tok,os->tsk", dy_all, Mp)
    free = [int(i) for i in np.asarray(free_idx)]
    for j, flat in enumerate(idx):
        if int(flat) in free:
            dy = dy.at[:, :, free.index(int(flat))].add(y_all @ dM[j])
    return y, dy


@names_moved_use_priors("plant_rank_sensor_sets")
def plant_rank_sensor_sets(
    plant,
    candidates: list[SensorSet],
    t_obs,
    free_params: list[str],
    *,
    base: SensorSet | None = None,
    criterion: str = "D",
    subset: list[str] | None = None,
    params: jnp.ndarray | None = None,
    param_draws: jnp.ndarray | None = None,
    t_span=None,
    y0=None,
    transforms: dict[str, str] | None = None,
    priors: PriorConfig | None = None,
    free_ic: FreeICConfig | None = None,
    mode: str = "forward",
    time_unit: str | None = None,
    integrator=None,
    diff: DifferentiationConfig = DifferentiationConfig(),
    sensitivity_options: dict | None = None,
    progress=None,
) -> list[CandidateScore]:
    """Rank candidate sensor sets by the information they give about a plant.

    The plant version of :func:`aquakin.rank_experiments`, for choosing what to
    measure. Each candidate is scored as ``criterion(F)``, with ``F`` the
    Fisher information of the base set plus the candidate (their noise is
    independent, so the information adds), plus the prior with
    ``priors``. The sensitivity is solved **once** per parameter vector:
    every stream any candidate reads is observed whole, and each candidate then
    costs only a column selection and a small matrix product.

    Parameters
    ----------
    plant : Plant or list of Plant
        As for :func:`plant_fisher_information`.
    candidates : list of SensorSet
        The sensor sets to choose between.
    t_obs : array-like or list of array-like
        Sampling times, shared by every sensor set; a list describes a
        multi-run design, as for :func:`plant_fisher_information`.
    free_params : list of str
        Plant parameters to estimate (``"<model>.<param>"``).
    base : SensorSet, optional
        Sensors already in place. With a base, each score also reports its
        improvement over the base alone.
    criterion : {"D", "A", "E", "modified_E"}
        See :func:`aquakin.design_criterion`.
    subset : list of str, optional
        Quantities to score (parameters, or ``free_ic`` pool coordinates by
        their ``"ic[r]...."`` names), treating the others as nuisance, as for
        :func:`aquakin.design_criterion`. With ``free_ic`` and no ``subset``,
        every parameter and pool is scored.
    params : jnp.ndarray, optional
        Parameter vector to evaluate at (default: the plant defaults).
    param_draws : jnp.ndarray, optional
        ``(n_draw, n_params)`` parameter vectors, e.g. from a prior or a
        calibration posterior. The criterion is averaged over them (robust
        design), one sensitivity solve per draw; ``params`` is then ignored.
    t_span, y0, transforms, priors, free_ic, mode, time_unit, integrator, diff, sensitivity_options
        As for :func:`plant_fisher_information`.
    progress : callable, optional
        Called with a :class:`aquakin.Progress` (stage ``"design"``) before each
        sensitivity solve, one per run and parameter draw; raise
        :class:`aquakin.Cancelled` from it to stop.

    Returns
    -------
    list of CandidateScore
        Best first. ``index`` is the candidate's position in ``candidates``.

    Raises
    ------
    KeyError
        If a parameter, stream, channel or subset name is unknown.
    ValueError
        If ``candidates`` is empty, ``criterion`` is unknown, a noise level is
        not positive, or ``param_draws`` has the wrong width.

    Examples
    --------
    >>> sets = [SensorSet([("effluent", ["SNH"])], sigma=0.2),
    ...         SensorSet([("effluent", ["SNO"])], sigma=0.5),
    ...         SensorSet([("tank3", ["SO"])], sigma=0.1)]
    >>> ranked = plant_rank_sensor_sets(plant, sets, t_obs,
    ...                                 ["asm1.muA", "asm1.KNH_A"], base=online)
    >>> ranked[0].index, ranked[0].improvement
    """
    _check_criterion(criterion)
    candidates = list(candidates)
    if not candidates:
        raise ValueError("candidates must contain at least one SensorSet.")
    design = _PlantDesign(
        plant,
        t_obs,
        free_params,
        t_span=t_span,
        y0=y0,
        params=params,
        transforms=transforms,
        priors=priors,
        free_ic=free_ic,
        time_unit=time_unit,
        route=_SensitivityRoute(mode, integrator, diff, sensitivity_options),
    )
    sets = candidates + ([base] if base is not None else [])
    noises, factors = _set_noises(design.plants, sets)
    sub, nui = _subset_indices(design.names, subset)
    if param_draws is None:
        draws = design.p0[None, :]
    else:
        draws = jnp.atleast_2d(jnp.asarray(param_draws, dtype=float))
        if draws.shape[1] != design.n_given:
            raise ValueError(
                f"param_draws has {draws.shape[1]} columns; the plant has "
                f"{design.n_given} parameters."
            )
        draws = jax.vmap(design.plants[0]._coerce_params)(draws)
    unions = [_union_columns(pl, sets) for pl in design.plants]

    k = len(design.names)
    values = np.zeros((len(draws), len(candidates)))
    base_values = np.zeros(len(draws))
    for d, p in enumerate(draws):
        dphys = design.dphysical(p)
        # Each set's information summed over the runs, from one solve per run.
        info = [np.zeros((k, k)) for _ in sets]
        for r in range(design.n_runs):
            report(
                progress,
                "design",
                d * design.n_runs + r,
                len(draws) * design.n_runs,
                f"parameter draw {d + 1} of {len(draws)}, run {r + 1} of {design.n_runs}",
            )
            union, maps = unions[r]
            y_all, dy_all = design.sensitivity(r, union, p)
            for i, (ss, set_map) in enumerate(zip(sets, maps, strict=True)):
                y_set, dy_set = _set_channels(y_all, dy_all, set_map, p, design.free_idx)
                sig, floor = _in_plant_units(ss.sigma, noises[i], factors[r][i])
                J = _scaled_rows(
                    y_set,
                    design.coordinates(r, dy_set, dphys),
                    sig,
                    ss.mask,
                    ss.relative_sigma,
                    floor,
                    label=f"sensor set {i}, run {r}",
                )
                _check_finite_sensitivity(J)
                J = np.asarray(J)
                info[i] += J.T @ J
        prior = design.prior_rows(dphys)
        F0 = np.zeros((k, k)) if prior is None else np.asarray(prior.T @ prior)
        if base is not None:
            F0 = F0 + info[-1]
            base_values[d] = float(_criterion(jnp.asarray(F0), criterion, sub, nui))
        for i in range(len(candidates)):
            values[d, i] = float(_criterion(jnp.asarray(F0 + info[i]), criterion, sub, nui))

    mean = values.mean(axis=0)
    base_value = float(base_values.mean()) if base is not None else None
    return _ranked_scores(mean, base_value, criterion)


# --- Profile likelihood --------------------------------------------------


def plant_profile_likelihood(
    plant: Plant,
    observations,
    t_obs,
    free_params: list[str],
    *,
    grid,
    profile_param: str,
    delta: float | None = None,
    sweep: SweepConfig = SweepConfig(),
    params: jnp.ndarray | None = None,
    loss: str = "nll",
    sigma=None,
    free_ic: FreeICConfig | None = None,
    optimizer: OptimizerConfig = OptimizerConfig(),
    progress=None,
    **calibrate_kwargs,
) -> ProfileResult:
    """Profile-likelihood analysis of one plant parameter.

    Fixes ``profile_param`` at each value in ``grid``, re-fits every other
    free parameter with :meth:`Plant.calibrate`, and returns the profile of the
    best attainable objective with its likelihood-ratio confidence interval. A
    prior on ``profile_param`` (in ``priors``) counts at each grid value.
    The sweep is the one :func:`aquakin.profile_likelihood` runs: a cold fit at
    the anchor, a warm-started continuation outward, and a polish pass that
    re-fits any point a neighbour beats. The inner fits share one compiled
    objective, so the plant's objective compiles once for the whole sweep.

    Parameters
    ----------
    plant, observations, t_obs, free_params
        As for :meth:`Plant.calibrate`. ``profile_param`` is removed from
        ``free_params`` if present; at least one other parameter, or a
        ``free_ic`` pool, must remain.
    grid : array-like
        Values at which to fix the profiled parameter.
    profile_param : str
        The plant parameter to profile (``"<model>.<param>"``). An initial
        condition cannot be profiled (there is no ``profile_ic``, unlike
        :func:`aquakin.profile_likelihood`); ``free_ic`` fits initial
        conditions at every grid point instead.
    delta : float, optional
        Likelihood-ratio threshold. Default the 95 % one of this fit, as
        :func:`aquakin.profile_likelihood` takes it: 1.92 with a given
        ``sigma``, larger with ``sigma="estimate"`` and few data, where finding
        it costs one more fit. A constant that sets when an expression switches
        (``t_on`` in ``step(t - t_on)``) cannot be fitted, so there the fitted
        quantities are counted over every channel, which is approximate; give
        ``sigma`` where the noise is known.
    sweep : SweepConfig, optional
        How the grid is swept, as for :func:`aquakin.profile_likelihood`.
    params : jnp.ndarray, optional
        Starting parameter vector of the cold fit (the profiled entry is
        overwritten at each grid point). Defaults to
        :meth:`Plant.default_parameters`.
    loss, sigma : optional
        The objective, as for :meth:`Plant.calibrate`. Default ``loss="nll"``.
    free_ic : FreeICConfig, optional
        Assembled-state initial conditions fitted alongside the rates at every
        grid point; a warm-continued point starts its pools from the
        neighbour's fit.
    optimizer : OptimizerConfig, optional
        For the cold anchor fit (and every fit with ``warm_start=False``); a
        warm-continued point starts from its neighbour, and from each of an
        explicit ``starts`` list, which drops the profiled parameter from dict
        starts. ``n_starts`` reaches a second minimum at the anchor alone (see
        :func:`aquakin.profile_likelihood`). Default
        one start, as for :meth:`Plant.calibrate`, where
        :func:`aquakin.profile_likelihood` defaults to eight: each start of a
        plant profile is a whole plant fit, so the default keeps the anchor fit's
        cost that of one :meth:`Plant.calibrate`. Pass
        ``OptimizerConfig(n_starts=...)`` for a multistart anchor where the
        objective has more than one minimum.
    **calibrate_kwargs
        Forwarded to every :meth:`Plant.calibrate` call: ``target``,
        ``observed_channels``, ``observables``, ``observation_units``,
        ``t_span``, ``y0``, ``transforms``, ``time_unit``, ``priors``,
        ``check_finite``, ``integrator``, ``diff``. The inner fits force
        ``laplace=False``.
    progress : callable, optional
        Called with a :class:`aquakin.Progress` (stage ``"profile"``, the
        points fitted so far of the grid) before each grid-point fit and at
        every objective evaluation within it; raise :class:`aquakin.Cancelled`
        from it to stop the sweep.

    Returns
    -------
    ProfileResult
        ``fits`` holds each grid point's :class:`~aquakin.CalibrationResult`.
        A grid point whose inner fit failed to solve, or ended on settings the
        plant cannot run at, is a gap (``nan`` loss, ``None`` fit) with a warning;
        any other error propagates.

    Raises
    ------
    KeyError
        If ``profile_param`` is not a plant parameter.
    ValueError
        If nothing is left to re-fit, or ``grid`` / ``delta`` / ``optimizer``
        is invalid.
    TypeError
        If ``calibrate_kwargs`` holds a keyword :meth:`Plant.calibrate` does
        not take, or ``laplace``; checked before any fit runs.
    """
    grid = _check_profile_args(grid, delta, optimizer, calibrate_kwargs, _PLANT_FORWARDABLE)
    ns = _PlantParamNamespace(plant)
    if profile_param not in ns.param_index:
        suffix = did_you_mean(profile_param, list(ns.param_index))
        raise KeyError(f"Unknown profile_param '{profile_param}'.{suffix}")
    inner_free = [n for n in free_params if n != profile_param]
    if not inner_free and not (free_ic is not None and free_ic.species):
        raise ValueError(
            "After removing the profiled parameter, free_params is empty and there is "
            "no free_ic pool. Each grid point is a Plant.calibrate fit, which needs "
            "something to re-optimise: another free parameter, or a free_ic pool."
        )
    p_idx = ns.param_index[profile_param]
    base_params = plant.default_parameters() if params is None else plant._coerce_params(params)
    check_solve_start(plant, base_params)
    prior = _rate_prior(ns, profile_param, calibrate_kwargs.get("priors"))
    cold_starts = _cold_starts(optimizer, profile_param)
    # One compiled objective for every grid point: the fits differ only in the
    # pinned value and the start, which reach it as runtime arguments.
    cache: dict = {}

    points = _PointProgress(progress, profile_param, len(grid))

    def _fit_point(value, warm):
        inner = points.start(value)
        init_p = base_params if warm is None else warm.params
        ic_start = None if warm is None or not free_ic else warm.C0_fitted
        point = _point_optimizer(optimizer, warm, cold_starts)
        start, bounds = held_within_shared_limits(
            plant, init_p.at[p_idx].set(value), inner_free, point.bounds
        )
        fit = calibrate_plant(
            plant,
            observations,
            t_obs,
            inner_free,
            params=start,
            loss=loss,
            sigma=sigma,
            free_ic=free_ic,
            optimizer=replace(point, bounds=bounds),
            laplace=False,
            progress=inner,
            _sweep_point=_SweepPoint(cache, ic_start),
            **calibrate_kwargs,
        )
        refused = settings_refused(plant, fit.params)
        if refused is None:
            return fit
        # The plant ran it at other settings, the profiled one among them.
        warnings.warn(
            f"profile inner fit at {profile_param}={float(value):g} ended on settings the plant "
            f"cannot run at ({refused}); recorded as a gap.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None

    def _fit_all(best, _value):
        # Every quantity free, the profiled one included, from the best point.
        return calibrate_plant(
            plant,
            observations,
            t_obs,
            [*inner_free, profile_param],
            params=best.params,
            loss=loss,
            sigma=sigma,
            free_ic=free_ic,
            optimizer=replace(optimizer, n_starts=1, starts=None),
            laplace=_FULL_LAPLACE,
            _sweep_point=_SweepPoint({}, best.C0_fitted if free_ic else None),
            **calibrate_kwargs,
        )

    fits = _profile_sweep(grid, _guarded(_fit_point, profile_param), sweep)
    # No fit can free a constant that sets when an expression switches, so the
    # threshold then counts the fitted quantities instead. The list is the one the
    # fit refuses by, so whatever is added to the refusal is exempted here.
    fit_all = None if profile_param in switch_parameters(plant) else _fit_all
    threshold = _threshold(delta, sigma, grid, fits, fit_all, profile_param, prior)
    return _profile_result(profile_param, grid, fits, threshold, prior)


_PLANT_FORWARDABLE = _Forwardable.of(plant_profile_likelihood, calibrate_plant, "Plant.calibrate")


__all__ = [
    "NoiseConfig",
    "SensorSet",
    "plant_fisher_information",
    "plant_profile_likelihood",
    "plant_rank_sensor_sets",
]
