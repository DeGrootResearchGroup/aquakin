"""Plant calibration through the reactor-calibration forward-model seam.

:func:`aquakin.calibrate` fits a *reactor* -- a single kinetic model with a
species-vector state. A :class:`~aquakin.plant.Plant` has a different forward
contract (a flat assembled state across units, ``plant.solve(t_span, ...)``,
parameters concatenated across the unit models, and observations read back as a
*reconstructed stream* rather than the raw state), so it cannot be passed to
``calibrate`` directly.

The calibration machinery, however, was factored (see
``aquakin/integrate/calibrate.py``) so that everything except the forward solve
-- transforms, priors, the objective / residual assembly, multistart, and the
Laplace posterior -- is generic over "a thing that turns a parameter vector into
an observed-quantity trajectory". This module supplies the *plant* end of that
contract:

- :class:`_PlantForwardModel` -- the plant analogue of ``_ReactorForwardModel``:
  ``solve_trajectory`` runs ``plant.solve`` (the cap-free stable adjoint by
  default, so a stiff-plant reverse gradient is finite) and reads back the target
  stream's concentrations.
- :class:`_PlantParamNamespace` -- adapts the plant's by-name parameter surface
  (``parameter_index`` / ``default_parameters`` and the per-model transforms /
  priors) to the small interface ``_CalibrationProblem`` expects of a ``model``.

The generic ``_build_objective`` / ``_run_multistart`` / ``_laplace_posterior``
are then reused unchanged, as are the shared pieces of the argument handling (the
rate bounds, the free-IC bounds and ``fixed_total`` split, the ``sigma`` checks
and the concentrated likelihood) and the result assembly (``_fit_result``: the
fitted pools, ``at_bound`` and the Laplace posterior). This version fits **kinetic parameters against one or
more output streams' channels** (via :class:`PlantObservable`), optionally
alongside **assembled-state initial conditions** (``free_ic``, naming
``(unit, species)`` slots -- the plant analogue of the reactor free-IC hook), and
over a **joint multi-batch fit** (several plant runs from different initial states
sharing the parameters). The reactor ``predictive_band`` is not yet wired for
plants.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.integrate._common import DifferentiationConfig, IntegratorConfig
from aquakin.integrate._moved import names_moved_use_priors
from aquakin.integrate.calibrate import (
    CalibrationResult,
    FreeICConfig,
    LaplaceConfig,
    OptimizerConfig,
)
from aquakin.integrate.calibration.config import PriorConfig
from aquakin.integrate.calibration.loss import SigmaArg
from aquakin.integrate.calibration.problem import default_t_span
from aquakin.integrate.seam import (
    _array_digest,
    _build_loss,
    _build_objective,
    _build_residual,
    _CalibrationProblem,
    _check_dataset,
    _check_frees_something,
    _check_sigma_arg,
    _check_start_args,
    _check_start_in_domain,
    _coerce_sigma,
    _convert_observations,
    _data_mean_square,
    _fit_ad_selectors,
    _FitConfig,
    _free_ic_fields,
    _is_multi_dataset,
    _is_sigma_estimate,
    _n_obs_per_output,
    _observation_record,
    _observation_unit_factors,
    _observed_counts,
    _resolve_ic_coords,
    _resolve_priors,
    _resolve_rate_bounds,
    _resolve_transforms,
    _run_fit,
    _run_multistart,
    _sigma_per_dataset,
    _SweepPoint,
)
from aquakin.plant.dynamic_solve import check_start_finite
from aquakin.plant.flow_setpoint import setting_limits
from aquakin.plant.measures import channel_name, channel_unit, measure_map, weights_at
from aquakin.plant.shared_limits import continued_within_shared_limits, settings_refused
from aquakin.plant.state_checks import check_solve_start
from aquakin.plant.switch_constants import refuse_switch_parameters
from aquakin.plant.unit_group import name_hint, stream_endpoint
from aquakin.plant.units import DeclaredStateUnit, stream_model
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.plant import Plant


# --- Public observable specification -----------------------------------


@dataclass(frozen=True)
class PlantObservable:
    """One calibration observable: some channels of a plant output stream.

    ``stream`` is a registered stream name (``"effluent"``, ``"ras"``, ...; see
    :meth:`Plant.list_streams`) or a ``"unit.port"`` / unit name. ``channels`` are
    what is measured on that stream, in order: species of the stream's model,
    the measurements ``"Q"`` (flow), ``"COD"``, ``"TN"``, ``"TP"`` and ``"TSS"``,
    or a :class:`~aquakin.plant.measures.Measure` (any weighted sum of species and
    flow); see :mod:`aquakin.plant.measures`. ``None`` observes every stream
    species. Pass a list of these as ``observables=`` to :meth:`Plant.calibrate`
    to fit against several streams at once (e.g. the effluent ammonia *and* total
    nitrogen); the observation columns then run in the order given, channels
    within a stream first."""

    stream: str
    channels: tuple | None = None

    def __post_init__(self):
        if self.channels is not None and not isinstance(self.channels, tuple):
            object.__setattr__(self, "channels", tuple(self.channels))


def _normalize_observables(observables, target, observed_channels) -> list[PlantObservable]:
    """Coerce the observable specification to a list of :class:`PlantObservable`.

    ``observables`` (when given) wins and accepts a :class:`PlantObservable`, a
    ``{"stream": ..., "channels": ...}`` dict, a ``(stream, channels)`` tuple, or
    a bare stream-name string. Otherwise the single-stream ``target`` /
    ``observed_channels`` form is used."""
    if observables is None:
        return [PlantObservable(target, observed_channels)]
    out: list[PlantObservable] = []
    for obs in observables:
        if isinstance(obs, PlantObservable):
            out.append(obs)
        elif isinstance(obs, str):
            out.append(PlantObservable(obs))
        elif isinstance(obs, dict):
            out.append(PlantObservable(obs["stream"], obs.get("channels")))
        elif isinstance(obs, (tuple, list)) and len(obs) == 2:
            out.append(PlantObservable(obs[0], obs[1]))
        else:
            raise TypeError(
                "each observable must be a PlantObservable, a stream name, a "
                "{'stream', 'channels'} dict, or a (stream, channels) pair; got "
                f"{obs!r}."
            )
    if not out:
        raise ValueError("observables must be non-empty.")
    return out


def _normalize_free_ic(free_ic) -> list[tuple]:
    """Coerce the free-initial-condition specification to ``(unit, species)``
    pairs. Accepts ``"unit.species"`` strings and ``(unit, species)`` tuples."""
    if not free_ic:
        return []
    out: list[tuple] = []
    for spec in free_ic:
        if isinstance(spec, str):
            unit, _, species = spec.partition(".")
            if not species:
                raise ValueError(
                    f"free_ic entry {spec!r} must be 'unit.species' or (unit, species)."
                )
            out.append((unit, species))
        elif isinstance(spec, (tuple, list)) and len(spec) == 2:
            out.append((spec[0], spec[1]))
        else:
            raise TypeError(
                f"free_ic entry must be 'unit.species' or (unit, species); got {spec!r}."
            )
    return out


# --- Forward-model seam (the plant end of the calibrate contract) ------


@dataclass
class _PlantForwardModel:
    """Plant forward solve for calibration.

    ``solve_trajectory`` integrates the plant once and reconstructs each
    observable's stream, slicing its observed channels and concatenating them into
    the ``(n_t, n_observed)`` matrix the loss compares against data. Owning the
    extraction here (rather than a single-stream slice in the generic layer) is
    what lets one fit target several streams at once. The reverse gradient flows
    from the streams, back through the reconstructed states, through
    ``plant.solve``'s discrete adjoint, to the parameters.
    """

    plant: Plant | CompiledPlant
    observables: tuple  # ((endpoint, _Measurement), ...)
    y0: jnp.ndarray | None
    integrator: IntegratorConfig
    diff: DifferentiationConfig
    time_unit: str | None
    use_c0_as_y0: bool = False

    def solve_trajectory(self, p, C0_k, tspan, tobs):
        # ``C0_k`` is the plant's assembled ``y0`` for this dataset -- a per-batch
        # state, or a base state with fitted free-IC slots set by the generic
        # layer -- when the fit carries one; otherwise it is a placeholder and the
        # plant is warm-started from the fixed ``self.y0``.
        y0 = C0_k if self.use_c0_as_y0 else self.y0
        sol = self.plant.solve(
            tspan,
            t_eval=tobs,
            params=p,
            y0=y0,
            integrator=self.integrator,
            diff=self.diff,
            time_unit=self.time_unit,
        )
        cols = []
        for endpoint, measurement in self.observables:
            stream = self.plant.stream(sol, endpoint, p)
            cols.append(measured(stream.C, stream.Q, stream.T, measurement, p, sol.state))
        return jnp.concatenate(cols, axis=1)  # (n_t, n_observed)

    #: ``Plant.solve`` differentiates every plant through the stable adjoint.
    takes_stable_adjoint = True

    def forward_capable(self) -> bool:
        # Forward-mode AD through the whole plant solve is not wired for the
        # Gauss-Newton Jacobian yet; the reverse stable adjoint is the finite path.
        return False

    def with_dtmax(self, dtmax) -> _PlantForwardModel:
        """A clone whose integrator caps the step at ``dtmax`` (the tighter solve
        the Laplace Hessian may want). ``None`` reuses ``self``."""
        if dtmax is None or dtmax == self.integrator.dtmax:
            return self
        return replace(self, integrator=replace(self.integrator, dtmax=dtmax))


# --- Parameter-namespace adapter ---------------------------------------


@dataclass
class _PlantParamNamespace:
    """Adapt a plant's by-name parameter surface to the small ``model`` interface
    ``_CalibrationProblem`` needs (``param_index`` for the free-index lookup, plus
    the per-model transforms / priors so a rate constant is fit in log space and a
    model-declared prior flows through, exactly as for a reactor's model)."""

    plant: Plant | CompiledPlant

    def __post_init__(self):
        self.param_index = self.plant._plant_param_index()
        # Pull each parameter's declared transform / prior / bounds from its
        # owning model. A plant parameter is addressed ``"<model>.<param>"``; the
        # per-model tables are keyed by the model's own (namespaced) ``<param>``.
        self.parameter_transforms: dict[str, str] = {}
        self.parameter_priors: dict[str, tuple[float, float]] = {}
        self.parameter_bounds: dict[str, tuple[float, float]] = {}
        for net in self.plant._ordered_models():
            for pname in net.param_index:
                key = f"{net.name}.{pname}"
                if pname in net.parameter_transforms:
                    self.parameter_transforms[key] = net.parameter_transforms[pname]
                if pname in net.parameter_priors:
                    self.parameter_priors[key] = net.parameter_priors[pname]
                if pname in net.parameter_bounds:
                    self.parameter_bounds[key] = net.parameter_bounds[pname]

    @property
    def parameters(self) -> list[str]:
        return list(self.param_index)

    @property
    def species_index(self) -> dict[str, int]:
        """The flat plant state by ``"<unit>.<state name>"``, as a reactor's
        model indexes its species, so a fitted initial state is saved by name."""
        return {
            f"{unit}.{name}": i
            for unit, entries in self.plant._named_positions().items()
            for name, i in entries.items()
        }

    @property
    def models(self) -> list:
        """The plant's models, each once, so a saved fit records their fingerprints."""
        return list(self.plant._ordered_models())

    def default_parameters(self) -> jnp.ndarray:
        return self.plant.default_parameters()


# --- Problem resolution ------------------------------------------------


def unit_factors(
    plant: Plant | CompiledPlant, observable_specs, units, what: str = "observation_units"
):
    """Per-column factors from the units ``units`` declares to the plant's.

    Parameters
    ----------
    plant : Plant
        The plant the observables are read from.
    observable_specs : list of PlantObservable
        The normalized observables, in column order.
    units : dict[str, str] or None
        ``channel -> declared unit`` for the channels given in another unit.
    what : str, optional
        How an error names ``units``.

    Returns
    -------
    np.ndarray or None
        ``x_plant = factor * x_declared`` per column, as
        ``_observation_unit_factors`` gives them.

    Raises
    ------
    ValueError
        For a channel that is not observed, or a unit that cannot be converted.
    """
    if not units:
        return None
    columns = []
    for spec in observable_specs:
        _, stream_model = _resolve_endpoint_species(plant, spec.stream)
        channels = spec.channels if spec.channels is not None else stream_model.species
        # Only a channel given a unit needs its own: a measure without one
        # single unit is refused only if a unit is declared for it.
        columns += [
            (
                channel_name(c),
                channel_unit(stream_model, c, plant.time_unit) if channel_name(c) in units else "",
            )
            for c in channels
        ]
    return _observation_unit_factors(columns, units, what)


def _resolve_endpoint_species(plant: Plant | CompiledPlant, target: str):
    """Resolve a stream ``target`` (semantic name or ``"unit.port"``, a unit
    group's own port included) to ``(endpoint, stream_model)`` -- the string ``plant.stream`` accepts and the
    model whose species label the reconstructed concentration columns."""
    resolved = plant.named_streams.get(target)
    if resolved is None and "." not in target and target not in plant.units:
        suffix = name_hint(plant, target, [*plant.named_streams, *plant.units])
        raise KeyError(
            f"Unknown calibration target '{target}'. Pass a registered stream "
            f"name (plant.list_streams()): {sorted(plant.named_streams)}, or a "
            f"'unit.port' / unit name (plant.list_units()).{suffix}"
        )
    endpoint = stream_endpoint(plant, target)
    unit = endpoint.partition(".")[0]
    if unit not in plant.units:
        suffix = did_you_mean(unit, [*plant.units, *plant._unit_groups])
        raise KeyError(f"Unknown unit '{unit}' in target '{target}'.{suffix}")
    return endpoint, stream_model(plant.units[unit], unit, "label a calibration target's species")


def _check_free_params(ns: _PlantParamNamespace, free_params) -> None:
    """Raise a hinted ``KeyError`` for a free parameter the plant does not have,
    and a ``ValueError`` for one a solve has no derivative by
    (:func:`~aquakin.plant.switch_constants.refuse_switch_parameters`)."""
    for name in free_params:
        if name not in ns.param_index:
            suffix = did_you_mean(name, list(ns.param_index))
            raise KeyError(
                f"Unknown plant parameter '{name}'. Keys are '<model>.<param>' "
                f"(plant.parameter_names()).{suffix}"
            )
    refuse_switch_parameters(ns.plant, free_params, "free_params")


@dataclass(frozen=True)
class _Measurement:
    """One observable's measured channels, resolved against a plant.

    A stream with concentrations ``C``, flow ``Q`` and temperature ``T`` reads
    ``C @ W(p) + Q * q + T * t``. The species weights follow the plant
    parameter vector ``p``: ``W(p) = W + Σ_i (p[idx_i] - theta0_i) dW[i]``
    over the composition parameters they depend on (an affine map, exact for
    the shipped compositions; see :class:`aquakin.plant.measures.MeasureMap`).
    """

    stream: str
    W: jnp.ndarray
    q: jnp.ndarray
    t: jnp.ndarray
    idx: np.ndarray
    theta0: jnp.ndarray
    dW: jnp.ndarray
    uses_temperature: bool
    #: ``(species column, flat state index)`` of each species an observable
    #: naming a unit reads from that unit's state rather than its outlet: one
    #: the unit holds only in its headspace (:func:`_held_in_headspace`).
    held: tuple[tuple[int, int], ...] = ()
    #: The ``"unit.port"`` the stream leaves, which reads the outlet alone.
    outlet: str = ""

    @property
    def width(self) -> int:
        """The number of measured channels."""
        return int(self.W.shape[1])

    def weights(self, p) -> jnp.ndarray:
        """The species weights ``W(p)``, ``(n_species, width)``."""
        return weights_at(self.W, self.idx, self.theta0, self.dW, p)


def _resolve_observable_columns(plant: Plant | CompiledPlant, observables) -> tuple[tuple, int]:
    """Resolve each :class:`PlantObservable` to ``(endpoint, measurement)``.

    The measurement (:class:`_Measurement`) is the linear map from the stream
    to its measured channels (:func:`aquakin.plant.measures.measure_map`), with
    its parameter-dependent weights addressed in the plant's flat parameter
    vector. Returns the resolved tuple and the total number of observed
    columns. The columns run in observable order, channels within a stream
    first; the consumers (the calibration forward model, the plant Fisher
    information, the sensor ranking) reconstruct and concatenate the streams in
    the same order."""
    resolved: list[tuple] = []
    n_observed = 0
    for observable in observables:
        endpoint, stream_model = _resolve_endpoint_species(plant, observable.stream)
        try:
            mm = measure_map(stream_model, observable.channels)
        except (KeyError, ValueError) as exc:
            # A ValueError here is an unreadable measure expression; both are
            # re-raised as themselves so a caller's existing handling still fits.
            message = exc.args[0] if exc.args else str(exc)
            raise type(exc)(f"{message} (stream '{observable.stream}')") from None
        idx = np.asarray(
            [plant.parameter_index(f"{stream_model.name}.{name}") for name in mm.params], int
        )
        measurement = _Measurement(
            stream=observable.stream,
            W=jnp.asarray(mm.W),
            q=jnp.asarray(mm.q),
            t=jnp.asarray(mm.t),
            idx=idx,
            theta0=jnp.asarray(mm.theta0),
            dW=jnp.asarray(mm.dW),
            uses_temperature=mm.uses_temperature,
            held=_read_from_state(
                mm, _held_in_headspace(plant, observable.stream, endpoint, stream_model)
            ),
            outlet=".".join(plant._parse_endpoint(endpoint, role="source")),
        )
        n_observed += measurement.width
        resolved.append((endpoint, measurement))
    return tuple(resolved), n_observed


def _read_from_state(measure, held: tuple) -> tuple:
    """Those of the species ``held`` that ``measure``'s channels weigh, so a
    channel of the liquid (``S_IN``) needs no state."""
    W, dW = np.asarray(measure.W), np.asarray(measure.dW)
    return tuple((c, i) for c, i in held if W[c].any() or dW[:, c].any())


def _held_in_headspace(plant: Plant | CompiledPlant, target: str, endpoint: str, model) -> tuple:
    """``(species column, flat state index)`` of each species an observable
    naming the unit ``target`` reads from the unit's state.

    A unit name reads the unit's outlet, except for a species the unit holds
    only in its headspace (a digester's ``S_gas_*``, which the liquid outlet
    carries none of): that is read from the state, so it can be measured
    (owner's decision, #1636). Which species those are is read from the unit's
    declared state layout: one entry, in the ``"gas"`` compartment, carrying
    the species alone. A registered stream name and a ``"unit.port"`` read
    the outlet as it is.
    """
    if endpoint != target or target not in plant.units:
        return ()
    unit = plant.units[target]
    if not isinstance(unit, DeclaredStateUnit):
        return ()
    entries = unit.state_layout().entries
    plant._build_state_layout()
    start = plant._state_layout[target][0]
    held = []
    for species, column in model.species_index.items():
        rows = [k for k, e in enumerate(entries) if any(sp == species for sp, _ in e.carries)]
        if (
            len(rows) == 1
            and entries[rows[0]].compartment == "gas"
            and entries[rows[0]].carries == ((species, 1.0),)
        ):
            held.append((column, start + rows[0]))
    return tuple(held)


def measured(C, Q, T, measurement: _Measurement, p, state=None):
    """The measured channels of a stream (any leading time axes).

    Parameters
    ----------
    C : jnp.ndarray
        Concentrations, ``(..., n_species)``.
    Q : jnp.ndarray
        Flow, ``(...)``.
    T : jnp.ndarray or None
        Temperature, ``(...)``, or ``None`` for a stream that carries none.
    measurement : _Measurement
        The resolved channels.
    p : jnp.ndarray
        The plant parameter vector of the run.
    state : jnp.ndarray, optional
        The plant's flat state at the same times, ``(..., n_states)``: what a
        measurement that reads species from a unit's state (``held``) reads.

    Returns
    -------
    jnp.ndarray
        ``(..., n_channels)``.

    Raises
    ------
    ValueError
        If a channel reads the temperature of a stream that carries none, or
        the measurement reads a unit's state and none is given.
    """
    if measurement.held:
        if state is None:
            raise ValueError(
                f"stream '{measurement.stream}' reads species from its unit's state, "
                f"which was not given: only the streams were. Name '{measurement.outlet}' "
                f"to read the outlet alone, or save every unit's state"
            )
        columns = np.asarray([c for c, _ in measurement.held])
        rows = np.asarray([i for _, i in measurement.held])
        C = jnp.asarray(C).at[..., columns].set(jnp.asarray(state)[..., rows])
    out = C @ measurement.weights(p) + jnp.asarray(Q)[..., None] * measurement.q
    if measurement.uses_temperature:
        if T is None:
            raise ValueError(
                f"stream '{measurement.stream}' carries no temperature to measure; give the "
                f"influents upstream of it a temperature"
            )
        out = out + jnp.asarray(T)[..., None] * measurement.t
    return out


def _free_parameter_start(plant: Plant | CompiledPlant, ns, free_params, transforms, params):
    """The free parameters' transforms, the full starting vector and their indices.

    Returns
    -------
    resolved_transforms : list of str
        Each free parameter's transform (an explicit override wins over the
        parameter's model-declared transform, else ``"none"``).
    p0_full : jnp.ndarray
        The plant parameter vector the fit starts from.
    free_indices : jnp.ndarray
        The free parameters' positions in it.
    """
    resolved_transforms = _resolve_transforms(ns, free_params, transforms)

    # A kinetic-only ``params`` is padded with the flow setpoints' defaults: a
    # free setpoint indexes past its end, where a write would be dropped.
    p0_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    free_indices = jnp.asarray([ns.param_index[n] for n in free_params], dtype=int)

    _check_start_in_domain(free_params, resolved_transforms, p0_full, ns.param_index)
    return resolved_transforms, p0_full, free_indices


def _is_open(end) -> bool:
    """Whether an end of a bound sets no limit (``None`` or infinite)."""
    return end is None or np.isinf(end)


def _is_reversed(pair) -> bool:
    """Whether a bound's ends are in the wrong order, which the fit itself refuses."""
    return not any(_is_open(end) for end in pair) and not pair[0] < pair[1]


def _within_unit_limits(name: str, pair, limits, value: float) -> tuple:
    """The part of a fit's bounds ``pair`` at which the unit can run.

    A range is often given wider than that: 0 for the least volume, 1 for each of
    two fractions of one flow. Its ends are moved to the unit's ``limits``
    (:func:`~aquakin.plant.flow_setpoint.setting_limits`), and an open end is there.
    It warns when that takes a part of the range away. A 0 given for a volume that must
    be above 0 loses none: the limit found is a millionth of the start ``value``.

    Raises
    ------
    ValueError
        If the unit can run at no value of the range.
    """
    low, high = pair
    least, most = limits
    if _is_open(low) or (least is not None and low < least):
        low = least
    if _is_open(high) or (most is not None and high > most):
        high = most
    if low is not None and high is not None and low > high:
        raise ValueError(
            f"bounds ({pair[0]}, {pair[1]}) of '{name}' hold no value its unit can run at: it "
            f"takes {'any' if least is None else f'{least:g}'} to "
            f"{'any' if most is None else f'{most:g}'}."
        )
    ends = [(e, held) for e, held in zip(pair, (low, high), strict=True) if not _is_open(e)]
    scale = max(abs(value), *(abs(e) for e, _ in ends), 0.0)
    if any(abs(e - held) > 1e-5 * scale for e, held in ends):
        warnings.warn(
            f"calibrate: bounds ({pair[0]}, {pair[1]}) of '{name}' are wider than its unit can "
            f"run at; the fit searches {'any' if low is None else f'{low:g}'} to "
            f"{'any' if high is None else f'{high:g}'}.",
            RuntimeWarning,
            skip_file_prefixes=USER_CALL_SKIP,
        )
    return low, high


def _hold_to_unit_limits(
    plant: Plant | CompiledPlant, ns, free_params, optimizer_bounds, p0_full
) -> dict | None:
    """Keep a fit where its units can run, and return the bounds it is given.

    A free setting with no bound gets its unit's limits as declared bounds, as a
    model's parameter has its ``bounds:``, and one with a bound the part of it the
    unit can run at (:func:`_within_unit_limits`). ``optimizer_bounds`` is
    ``(bounds, use_model_bounds)``; without the latter the search stays as the
    caller left it."""
    bounds, use_declared = optimizer_bounds
    if not use_declared:
        return bounds
    held = dict(bounds or {})
    for name in free_params:
        if name in ns.parameter_bounds:
            continue
        value = float(p0_full[ns.param_index[name]])
        limits = setting_limits(plant, name, value)
        if limits == (None, None):
            continue
        if name not in held:
            ns.parameter_bounds[name] = limits
        elif len(held[name]) == 2 and not _is_reversed(held[name]):
            held[name] = _within_unit_limits(name, held[name], limits, value)
    return held


def _warn_of_settings_refused(plant: Plant | CompiledPlant, params: jnp.ndarray) -> None:
    """Warn when a unit refuses the settings in the fit's final vector ``params``.

    A limit on several settings together is not a bound the optimizer can keep. A
    search that ends past one has been continued from within it by now
    (:mod:`aquakin.plant.shared_limits`), and still ended past it."""
    refused = settings_refused(plant, params)
    if refused is not None:
        warnings.warn(
            f"calibrate: the fit ended on settings the plant cannot run at: {refused} Start "
            "it from other values, or from several with OptimizerConfig(n_starts=...).",
            RuntimeWarning,
            stacklevel=3,
        )


def _split_datasets(observations, t_obs):
    """One plant run's observations, or several sharing the parameter vector.

    A multi-batch fit is the plant analogue of the reactor's joint multi-batch:
    the batches share the plant, parameters and prior and their data terms are
    summed, differing in the per-dataset initial state ``y0`` (and its
    observations / window). It is detected as a *list* of observation arrays.

    Returns
    -------
    multi : bool
        Whether the fit has several datasets.
    obs_list, tobs_list : list
        Each dataset's observations and their times.
    """
    multi = _is_multi_dataset(observations)
    obs_list = list(observations) if multi else [observations]
    tobs_list = list(t_obs) if multi else [t_obs]
    n_datasets = len(obs_list)
    if len(tobs_list) != n_datasets:
        raise ValueError(
            "In a multi-batch fit, observations and t_obs must be lists of equal "
            f"length; got {n_datasets} and {len(tobs_list)}."
        )
    return multi, obs_list, tobs_list


def _free_ic_slots(plant: Plant | CompiledPlant, free_ic_specs) -> tuple[list[str], list[int]]:
    """Each free-IC ``(unit, species)`` slot's label and flat index in ``y0``.

    A concentration unit's sub-state leads with its species vector, so the slot
    is the unit's state offset plus the species position.

    Returns
    -------
    labels : list of str
        ``"unit.species"`` for each slot.
    flat_idx : list of int
        Each slot's index in the plant's assembled state.
    """
    ic_labels: list[str] = []
    ic_flat_idx: list[int] = []
    if free_ic_specs:
        plant._build_state_layout()
        for unit, species in free_ic_specs:
            u = plant._unit_or_raise(unit)
            if not plant._is_concentration_unit(u):
                raise KeyError(
                    f"free_ic unit '{unit}' has no per-species state (only "
                    f"concentration units -- CSTRs, the digester, tanks whose state "
                    f"leads with concentrations -- support "
                    f"free ICs); read it as a stream instead."
                )
            model = stream_model(u, unit, "free an initial concentration")
            if species not in model.species_index:
                suffix = did_you_mean(species, list(model.species))
                raise KeyError(
                    f"Unknown free_ic species '{species}' in unit '{unit}' "
                    f"(model '{model.name}').{suffix}"
                )
            start = plant._state_layout[unit][0]
            ic_flat_idx.append(start + model.species_index[species])
            ic_labels.append(f"{unit}.{species}")
    return ic_labels, ic_flat_idx


def per_run(value, n_runs: int, name: str, *, of: str = "runs") -> list:
    """One entry per run of a multi-run fit or design.

    Shared by :meth:`Plant.calibrate` and the plant Fisher information, so the
    two split their per-run inputs alike.

    Parameters
    ----------
    value : object
        A list or tuple (one entry per run, checked against the run count), or
        anything else, which every run shares.
    n_runs : int
        The number of runs.
    name : str
        The argument's name, for the message.
    of : str, optional
        What a run is called in the message (``"runs"``, ``"datasets"``).

    Returns
    -------
    list
        ``n_runs`` entries.

    Raises
    ------
    ValueError
        If a list or tuple does not have one entry per run.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != n_runs:
            raise ValueError(f"{name} has {len(value)} entries but there are {n_runs} {of}.")
        return list(value)
    return [value] * n_runs


def per_run_span(t_span, n_runs: int, multi: bool, *, of: str = "runs") -> list:
    """One ``(t0, t1)`` window (or ``None``) per run.

    A multi-run call may give a list of windows, one per run (checked against
    the run count by :func:`per_run`); a single window, or ``None``, is shared.

    Parameters
    ----------
    t_span : tuple of float, sequence of tuple of float, or None
        One window, or one per run.
    n_runs : int
        The number of runs.
    multi : bool
        Whether this is a multi-run call (list-valued ``t_obs``).
    of : str, optional
        What a run is called in the message.

    Returns
    -------
    list
        ``n_runs`` windows (each ``None`` or a pair).

    Raises
    ------
    ValueError
        If a list of windows does not have one per run.
    """
    if t_span is not None and multi and isinstance(t_span[0], (list, tuple)):
        return per_run(list(t_span), n_runs, "t_span", of=of)
    return [t_span] * n_runs


def _per_dataset_inputs(y0, t_span, sigma, multi: bool, n_datasets: int):
    """Each dataset's initial state, time span and ``sigma``.

    A multi-batch fit differs in ``y0``, so it must pass a list of concrete
    states, one per dataset; a single fit takes one ``y0`` (or ``None`` -> the
    plant default / fixed warm start). A single span or ``sigma`` broadcasts to
    every dataset; a list of spans has one per dataset. The lists are split by
    :func:`per_run` / :func:`per_run_span`, which the plant Fisher information
    shares.

    Returns
    -------
    y0_list, span_list, sigma_list : list
        One entry per dataset.
    """
    if multi:
        if not isinstance(y0, (list, tuple)):
            raise ValueError(
                "A multi-batch plant fit needs y0 as a list of initial states, one "
                f"per dataset; got a single value for {n_datasets} datasets."
            )
        y0_list = [
            jnp.asarray(v, dtype=float) for v in per_run(y0, n_datasets, "y0", of="datasets")
        ]
    else:
        y0_list = [y0]

    span_list = per_run_span(t_span, n_datasets, multi, of="datasets")
    sigma_list = _sigma_per_dataset(sigma, n_datasets, multi)
    return y0_list, span_list, sigma_list


def _plant_ic_coords(
    plant: Plant | CompiledPlant, ic_labels, ic_flat_idx, ic_bounds, ic_fixed_total, y0
):
    """The free-IC bounds, starting values and ``fixed_total`` split.

    These share the reactor setup (:func:`_resolve_ic_coords`); a
    ``{label: (lo, hi)}`` bounds dict may name a pool either way.

    Returns
    -------
    y0_base : jnp.ndarray or None
        The base state whose free slots a free-IC fit overrides; ``None``
        without free ICs.
    ic_species_idx : jnp.ndarray
        The free slots' flat indices.
    ic_bounds, ic_center_full, ic_fixed_total
        As :func:`_resolve_ic_coords` returns them.
    """
    if isinstance(ic_bounds, dict):
        ic_bounds = {
            f"{unit}.{species}": pair
            for (unit, species), pair in zip(
                _normalize_free_ic(list(ic_bounds)), ic_bounds.values(), strict=True
            )
        }
    # ``C0_base`` carries a real assembled ``y0`` when the fit needs a per-dataset
    # or fitted state -- a multi-batch fit (each dataset's own ``y0``) or a free-IC
    # fit (the base ``y0`` whose slots are overridden). A plain single fit leaves
    # it an unused placeholder and the forward model uses its fixed ``y0``.
    m_ic = len(ic_labels)
    y0_base = None
    if m_ic:
        y0_base = plant.initial_state() if y0 is None else jnp.asarray(y0, dtype=float)
    # The pools' starting values (and, for a split, their total) come from it.
    ic_species_idx = jnp.asarray(ic_flat_idx, dtype=int)
    ic_bounds, ic_center_full, ic_fixed_total = _resolve_ic_coords(
        ic_labels,
        ic_bounds,
        ic_fixed_total,
        [np.asarray(y0_base, dtype=float)[ic_flat_idx]] if m_ic else [],
    )
    return y0_base, ic_species_idx, ic_bounds, ic_center_full, ic_fixed_total


def _plant_datasets(per_dataset, C0_list, n_observed: int, loss):
    """Check each dataset and build its ``(C0, t_obs, t_span, loss, residual)``.

    Parameters
    ----------
    per_dataset : tuple of list
        ``(obs_list, tobs_list, span_list, sigma_list)``, one entry per dataset.
    C0_list : list
        Each dataset's ``C0``.
    n_observed : int
        The number of observed columns.
    loss : str
        The loss type.

    Returns
    -------
    datasets : list of tuple
    digest_parts : list
        What the loss / residual closures bake in.
    obs_parts : list
        The observations and their times, for the criteria.
    data_mean_square : float or None
        What bounds the scale of the optimizer's objective.
    n_seen_per_output : np.ndarray
        Each output's observed (non-NaN) entries.
    """
    obs_list, tobs_list, span_list, sigma_list = per_dataset
    datasets = []
    digest_parts: list = []
    obs_parts: list = []
    obs_seen, sigmas = [], []
    n_seen_per_output = np.zeros(n_observed, dtype=int)
    for ds in range(len(obs_list)):
        tobs_i, obs_i = _check_dataset(
            tobs_list[ds],
            obs_list[ds],
            n_observed,
            what="channels were specified across the observable(s)",
            where=f"dataset {ds}: ",
        )
        obs_seen.append(obs_i)
        n_seen_per_output += _observed_counts(ds, obs_i)
        span_i = span_list[ds]
        if span_i is None:
            span_i = default_t_span(tobs_i)
        tspan_i = (float(span_i[0]), float(span_i[1]))
        sig_i = _coerce_sigma(sigma_list[ds], obs_i, f"dataset {ds}")
        sigmas.append(sig_i)
        digest_parts += [obs_i, sig_i, tobs_i]
        obs_parts += [obs_i, tobs_i]
        datasets.append(
            (
                C0_list[ds],
                tobs_i,
                tspan_i,
                _build_loss(loss, obs_i, sig_i),
                _build_residual(loss, obs_i, sig_i),
            )
        )
    mean_square = _data_mean_square(loss, obs_seen, sigmas)
    return datasets, digest_parts, obs_parts, mean_square, n_seen_per_output


def _resolve_plant_problem(
    plant: Plant | CompiledPlant,
    observations,
    t_obs,
    free_params,
    *,
    observables,
    t_span,
    params,
    transforms,
    priors,
    loss,
    sigma,
    free_ic,
    ic_bounds,
    ic_prior_log_std,
    y0,
    ic_fixed_total=False,
    param_halfwidth=None,
    bounds=None,
    use_model_bounds=True,
) -> tuple[_CalibrationProblem, tuple, bool]:
    """Validate + coerce the plant-calibration arguments into a
    ``_CalibrationProblem`` (one or several datasets). Returns the problem, the
    resolved observables ``((endpoint, measurement), ...)`` for the forward
    model, and ``use_c0_as_y0`` (whether the forward model reads the per-dataset
    ``C0`` as the plant ``y0``)."""
    ns = _PlantParamNamespace(plant)
    _check_free_params(ns, free_params)
    resolved_observables, n_observed = _resolve_observable_columns(plant, observables)
    # The forward model returns exactly the observed columns, so the generic
    # per-dataset slice is the identity.
    obs_species_indices = jnp.arange(n_observed)

    resolved_transforms, p0_full, free_indices = _free_parameter_start(
        plant, ns, free_params, transforms, params
    )

    bounds = _hold_to_unit_limits(plant, ns, free_params, (bounds, use_model_bounds), p0_full)

    # --- Datasets: one plant run, or several sharing the parameter vector ---
    multi, obs_list, tobs_list = _split_datasets(observations, t_obs)
    n_datasets = len(obs_list)

    # --- Free initial conditions (single-batch only for now) -----------
    # Each free-IC spec names a (unit, species) slot of the plant's assembled
    # state ``y0`` to fit (in log space, box-bounded).
    free_ic_specs = _normalize_free_ic(free_ic)
    m_ic = len(free_ic_specs)
    if multi and m_ic:
        raise ValueError("free_ic is not yet supported together with a multi-batch plant fit.")
    ic_labels, ic_flat_idx = _free_ic_slots(plant, free_ic_specs)

    y0_list, span_list, sigma_list = _per_dataset_inputs(y0, t_span, sigma, multi, n_datasets)
    # The fit differentiates the solve, whose traced start Plant.solve cannot
    # check, so a non-finite start is refused here, before the first solve.
    for y0_r in y0_list:
        check_start_finite(
            plant,
            p0_full,
            plant.initial_state() if y0_r is None else jnp.asarray(y0_r, dtype=float),
        )

    y0_base, ic_species_idx, ic_bounds, ic_center_full, ic_fixed_total = _plant_ic_coords(
        plant, ic_labels, ic_flat_idx, ic_bounds, ic_fixed_total, y0
    )

    # Each dataset's ``C0``: its own ``y0`` in a multi-batch fit, the base state
    # in a free-IC fit, otherwise a placeholder the forward model does not read.
    C0_list = y0_list if multi else [y0_base if m_ic else jnp.zeros(1)]
    datasets, digest_parts, obs_parts, data_mean_square, n_seen_per_output = _plant_datasets(
        (obs_list, tobs_list, span_list, sigma_list), C0_list, n_observed, loss
    )

    C0_base = tuple(d[0] for d in datasets)
    dataset_static = [(d[1], d[2], d[3], d[4]) for d in datasets]
    # The forward model reads ``C0`` as the plant ``y0`` when it carries a real
    # state (multi-batch or free-IC); otherwise it uses its fixed ``y0``.
    use_c0_as_y0 = multi or bool(m_ic)

    active_priors, prior_mean, prior_std, prior_mask = _resolve_priors(ns, free_params, priors)

    sigma_estimate = _is_sigma_estimate(sigma)
    # Each output's noise is estimated from its observed (non-NaN) entries.
    n_obs_per_output = _n_obs_per_output(sigma_estimate, n_seen_per_output)

    problem = _CalibrationProblem(
        model=ns,
        free_params=list(free_params),
        free_indices=free_indices,
        transforms=resolved_transforms,
        n_rate=len(free_params),
        p0_full=p0_full,
        param_halfwidth=param_halfwidth,
        datasets=datasets,
        dataset_static=dataset_static,
        C0_base=C0_base,
        n_datasets=n_datasets,
        obs_species_indices=obs_species_indices,
        n_observed=n_observed,
        active_priors=active_priors,
        prior_mean=prior_mean,
        prior_std=prior_std,
        prior_mask=prior_mask,
        has_priors=bool(active_priors),
        free_ic=ic_labels,
        m_ic=m_ic,
        ic_species_idx=ic_species_idx,
        ic_center_full=ic_center_full,
        ic_prior_log_std=ic_prior_log_std,
        ic_bounds=ic_bounds,
        sigma_estimate=sigma_estimate,
        n_obs_per_output=n_obs_per_output,
        ic_fixed_total=ic_fixed_total,
        # A compiled-objective cache shared across fits (a profile sweep) must not
        # reuse an objective built for other data.
        data_key=(loss, sigma_estimate, _array_digest(*digest_parts)),
        rate_bounds=_resolve_rate_bounds(
            ns, free_params, resolved_transforms, bounds, use_model_bounds
        ),
        data_mean_square=data_mean_square,
        **_observation_record(loss, n_seen_per_output, obs_parts),
    )
    return problem, resolved_observables, use_c0_as_y0


# --- Public entry point ------------------------------------------------


@names_moved_use_priors("Plant.calibrate")
def calibrate_plant(
    plant: Plant | CompiledPlant,
    observations,
    t_obs,
    free_params: list,
    *,
    target: str = "effluent",
    observed_channels: list | None = None,
    observables: list | None = None,
    observation_units: dict | None = None,
    t_span: tuple | None = None,
    y0: jnp.ndarray | None = None,
    params: jnp.ndarray | None = None,
    transforms: dict | None = None,
    free_ic: FreeICConfig | None = None,
    time_unit: str | None = None,
    loss: str = "mse",
    sigma: SigmaArg = None,
    priors: PriorConfig | None = None,
    optimizer: OptimizerConfig = OptimizerConfig(),
    laplace: bool | LaplaceConfig = False,
    check_finite: bool = True,
    integrator=None,
    diff: DifferentiationConfig = DifferentiationConfig(),
    progress=None,
    check: bool = True,
    _sweep_point: _SweepPoint | None = None,
) -> CalibrationResult:
    """MAP-calibrate a plant's parameters against an output stream.

    Bound onto :class:`~aquakin.plant.Plant` as ``plant.calibrate(...)``. The
    plant analogue of :func:`aquakin.calibrate`: it fits plant parameters (by
    ``"<model>.<param>"`` name -- see :meth:`Plant.parameter_names`) so a target
    stream's channels match ``observations``. The forward solve is the cap-free
    stable adjoint by default, so a reverse-mode gradient through a stiff plant is
    finite with no ``dtmax`` to tune.

    Parameters
    ----------
    plant : Plant
        The plant to calibrate. It must already have its influent(s) added.
    observations : array-like or list of array-like
        Observed values, shape ``(n_t,)`` for a single channel or
        ``(n_t, n_channels)``. Pass a **list** of such arrays for a joint
        multi-batch fit: each entry is one run of the plant, the batches share the
        parameter vector and prior and their data terms are summed. ``t_obs`` and
        ``y0`` must then be matching lists (one per batch).
    t_obs : array-like or list of array-like
        Observation times, shape ``(n_t,)``, in the plant's time unit (or
        ``time_unit`` if given). The solve integrates over ``t_span`` and reports
        at ``t_obs``. A list in multi-batch mode (the batches may differ in ``n_t``).
    free_params : list of str
        Plant parameter names to calibrate (``"<model>.<param>"``). Others
        fixed. May be empty with ``free_ic``, which then fits the initial pools
        alone.
    target : str, optional
        The single output stream to compare against -- a registered stream name
        (``"effluent"``, ``"ras"``, ...; see :meth:`Plant.list_streams`) or a
        ``"unit.port"`` / unit name. Default ``"effluent"``. Ignored when
        ``observables`` is given.
    observed_channels : list of str, optional
        Species of the ``target`` stream's model that ``observations`` columns
        correspond to. ``None`` observes every stream species. Ignored when
        ``observables`` is given.
    observables : list, optional
        Fit against **several streams at once**. Each entry is a
        :class:`PlantObservable` (``stream`` + ``channels``), a ``{"stream": ...,
        "channels": ...}`` dict, a ``(stream, channels)`` pair, or a bare stream
        name. The ``observations`` columns then run in observable order, channels
        within a stream first -- e.g.
        ``observables=[PlantObservable("effluent", ["SNH", "SNO"]),
        PlantObservable("wastage", ["XS"])]`` expects 3 columns. Overrides
        ``target`` / ``observed_channels``.
    observation_units : dict[str, str], optional
        The units of observed channels measured in a unit other than the one
        the channel is in, keyed by channel name, e.g. ``{"SNH": "mg/L", "XS":
        "kgCOD/m3", "Q": "m3/h"}``; a name applies to that channel in every
        observed stream. A species is in its model's declared unit, ``Q`` in m³
        per the plant's time unit, ``T`` in K, ``COD`` / ``TKN`` / ``NOx`` /
        ``TN`` / ``TP`` in g/m³, and a measure in the one unit its terms share
        (a measure adding terms in different units cannot be converted). The matching columns of ``observations``,
        and of an absolute ``sigma``, are converted to the model's units before
        the fit (see :func:`aquakin.calibrate`). ``None`` (default) takes the
        observations to be in the models' units.
    t_span : tuple or list of tuple, optional
        ``(t0, t1)`` integration window. Defaults to ``(0, t_obs[-1])``, as for
        :func:`aquakin.calibrate`, so ``y0`` is the state at ``t = 0``. A
        list of windows (one per batch) in multi-batch mode; a single window
        broadcasts to every batch.
    y0 : jnp.ndarray or list of jnp.ndarray, optional
        Warm-start plant state (e.g. ``bsm2_warm_start(plant)`` or a saved steady
        state). Strongly recommended for a stiff plant. In multi-batch mode this
        is **required** and must be a list of initial states, one per batch (the
        batches differ in their initial state).
    params : jnp.ndarray, optional
        Starting parameter vector. Defaults to :meth:`Plant.default_parameters`.
    transforms : dict, optional
        Per-parameter transform override (``"positive_log"`` / ``"logit"`` /
        ``"none"``). Unspecified free params fall back to the parameter's
        model-declared transform.
    free_ic : FreeICConfig, optional
        Assembled-state slots to fit alongside the parameters. ``species`` are
        ``"unit.species"`` strings (or ``(unit, species)`` pairs) naming an initial
        concentration of a concentration unit (a CSTR, the digester); they are fit
        in log space, box-bounded by ``FreeICConfig.bounds`` (one ``(lo, hi)``
        pair, or a dict keyed by ``"unit.species"`` or ``(unit, species)``), with
        an optional log-space prior via ``prior_log_std`` pulling each toward its
        starting value (read from ``y0`` or the plant's default initial state).
        With ``fixed_total=True`` their sum is held at its value in that state
        and only the split is fitted, as for :func:`aquakin.calibrate`. The fitted
        state is returned as ``result.C0_fitted[0]``, the pools as
        ``result.ic_named[0]`` (and a split as ``result.ic_fractions[0]``).
        Default ``None`` (no free ICs).
    time_unit : str, optional
        Unit ``t_obs`` / ``t_span`` are expressed in; passed to ``plant.solve``.
    loss, sigma, priors, optimizer, laplace, check_finite :
        As in :func:`aquakin.calibrate` (the shared machinery): ``optimizer`` is an
        :class:`~aquakin.OptimizerConfig`, ``priors`` a
        :class:`~aquakin.PriorConfig` (or ``None``) and ``laplace`` a ``bool`` or
        :class:`~aquakin.LaplaceConfig`. ``laplace`` defaults to ``False`` here (a
        plant Hessian is expensive). ``OptimizerConfig.starts`` runs an explicit
        list of starts through the one compiled objective, as for a reactor; a
        dict start names plant parameters (``"<model>.<param>"``), as do the keys
        of ``OptimizerConfig.bounds``. The free parameters stay inside the
        ``bounds:`` their models declare and, for a unit's setting, inside what the
        unit can run at (unless ``use_model_bounds=False``), and
        ``param_halfwidth`` adds a box around the start. A quantity that ends on a
        bound is listed in ``result.at_bound`` and gets a ``nan`` Laplace standard
        deviation. With ``loss="nll"``, ``sigma="estimate"`` estimates the noise
        level of each observed channel (``result.sigma_estimate``); it covers every
        batch, so pass it as ``sigma="estimate"``, not inside a per-batch list.
    integrator : IntegratorConfig, optional
        Plant integrator configuration passed to ``plant.solve``.
    diff : DifferentiationConfig, optional
        How the gradient flows through ``plant.solve``, as for
        :func:`aquakin.calibrate`. Default ``mode='reverse', method='stable'``
        -- the cap-free discrete adjoint. ``mode='forward',
        method='through_solve'`` with ``OptimizerConfig(method='gauss_newton')``
        forms the residual Jacobian by forward-mode AD through the solve;
        ``mode='forward', method='stable'`` is refused, the stable adjoint being
        reverse-only. ``diff.check_finite=False``, like ``check_finite=False``,
        turns off the check of the starting gradient.
    progress : callable, optional
        Called with a :class:`aquakin.Progress` at every objective evaluation;
        raise :class:`aquakin.Cancelled` from it to stop the fit (see
        :mod:`aquakin.progress`).
    check : bool, optional
        Check the finished fit apart from the search (default ``True``): at the cost of about two
        solves for each fitted quantity and four more, whether a small move lowers the loss,
        whether the gradient at the start is right, and whether the misfit is near what a
        ``sigma`` given with ``loss="nll"`` allows. What fails makes ``converged`` ``False``,
        and warns; a large misfit only warns. See :attr:`CalibrationResult.check`.

    Returns
    -------
    CalibrationResult
        Same result type as :func:`aquakin.calibrate`. ``predictive_band`` (which
        takes a reactor) does not apply to a plant fit.

    Raises
    ------
    ValueError
        If ``params`` or a ``y0`` holds a NaN or an infinity (each entry is
        named, as :meth:`solve` names it), among the other argument checks.

    Notes
    -----
    Fits kinetic parameters (and, optionally, assembled-state initial conditions
    via ``free_ic``) against one or more output streams, over one run of the plant
    or several joined in a multi-batch fit (pass list-valued ``observations`` /
    ``t_obs`` / ``y0``). ``free_ic`` and multi-batch are not yet combinable in one
    call.
    """
    if integrator is None:
        integrator = IntegratorConfig()

    ad_mode, gradient = _fit_ad_selectors(diff)
    _check_frees_something(free_params, free_ic)
    _check_sigma_arg(sigma, loss)
    _check_start_args(optimizer)

    # Unpack the config objects into the internal knobs, as calibrate does. The
    # plant forward model hands ``diff`` to ``plant.solve``, which manages the
    # adjoint itself, so the reactor stable-adjoint fields stay unset. Either
    # ``check_finite=False`` or ``diff.check_finite=False`` turns the check off.
    point = _SweepPoint() if _sweep_point is None else _sweep_point
    cfg = _FitConfig.from_configs(
        optimizer,
        laplace,
        gradient=gradient,
        ad_mode=ad_mode,
        check_finite=check_finite and diff.check_finite,
        compiled_cache=point.compiled_cache,
    )
    cfg = replace(cfg, check=check)
    ic_species, ic_bounds, ic_prior_log_std = _free_ic_fields(free_ic)

    plant = plant._solution_plant()  # the plant as it stands, compiled
    observable_specs = _normalize_observables(observables, target, observed_channels)
    if observation_units:
        observations, sigma = _convert_observations(
            observations, sigma, unit_factors(plant, observable_specs, observation_units)
        )
    problem, resolved_observables, use_c0_as_y0 = _resolve_plant_problem(
        plant,
        observations,
        t_obs,
        free_params,
        observables=observable_specs,
        t_span=t_span,
        params=params,
        transforms=transforms,
        priors=priors,
        loss=loss,
        sigma=sigma,
        free_ic=ic_species,
        ic_bounds=ic_bounds,
        ic_prior_log_std=ic_prior_log_std,
        y0=y0,
        ic_fixed_total=bool(free_ic is not None and free_ic.fixed_total),
        param_halfwidth=optimizer.param_halfwidth,
        bounds=optimizer.bounds,
        use_model_bounds=optimizer.use_model_bounds,
    )
    # The solves of a fit read traced parameters; a profile checks its own once.
    if _sweep_point is None:
        check_solve_start(plant, problem.p0_full)

    fm = _PlantForwardModel(
        plant=plant,
        observables=resolved_observables,
        # The fixed warm-start ``y0`` is only used when ``C0`` is not the state
        # (a plain single fit); multi-batch / free-IC thread the state via ``C0``.
        y0=None if (use_c0_as_y0 or y0 is None) else jnp.asarray(y0, dtype=float),
        integrator=integrator,
        diff=diff,
        time_unit=time_unit,
        use_c0_as_y0=use_c0_as_y0,
    )

    # The stages are passed by the names imported here, which is where the plant
    # tests stub the objective build and the optimiser out.
    result = _run_fit(
        problem,
        fm,
        cfg,
        optimizer,
        point.ic_start,
        progress,
        build_objective=_build_objective,
        run_multistart=continued_within_shared_limits(plant, problem, _run_multistart),
    )
    _warn_of_settings_refused(plant, result.params)
    return result
