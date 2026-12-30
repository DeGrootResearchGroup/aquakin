"""A plant evaluated at an instant: its right-hand side and what it is built from.

One evaluation resolves every stream from the units' states (:func:`_resolve_streams`,
the recycles closed exactly), computes the control signals, then each unit's
derivative (:func:`_rhs`). The public reads at an instant (:func:`derivative`,
:func:`outputs_at`, :func:`signals_at`) are the same evaluation. The functions take
the plant as ``self`` and are bound onto it as methods.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import jax.numpy as jnp

from aquakin.core.temperature import from_kelvin
from aquakin.core.tracing import is_traced
from aquakin.plant.flow_setpoint import (
    influent_stream,
)
from aquakin.plant.kinetic import model_temperature_scale
from aquakin.plant.layout import on_structure
from aquakin.plant.signal_bus import (
    producer_inputs,
)
from aquakin.plant.streams import Stream
from aquakin.plant.temperature import TEMPERATURE_KEY, with_own_temperature
from aquakin.plant.translators import (
    apply_translator,
    end_models,
    translated_scalars,
)
from aquakin.plant.unit_sweep import state_derivatives, unit_sweep
from aquakin.plant.units import (
    DestinationPHTranslator,
    FixedTemperatureTranslator,
    PHAtTemperature,
    PHOperating,
    SignalProducer,
    SourcePHTranslator,
    unit_as,
    unit_model,
)
from aquakin.plant.wiring import refuse_miswired


@on_structure
def _params_for_unit(self, unit_name: str, params_full: jnp.ndarray) -> jnp.ndarray:
    """Slice out one unit's parameters: its kinetic model block, then (for
    a flow-bearing unit) its appended flow-setpoint block.

    One RHS step calls this hundreds of times (the flow probe, the
    concentration probe, the output sweep, the signal bus and the dstate
    loop each re-request every unit's slice), always with the *same*
    ``params_full`` object and producing the *same* slice. So the per-unit
    concrete slices are built once per distinct ``params_full`` and memoized:
    the map is built once and every later request is a dict lookup. Keyed by
    object identity (``is``), with a strong reference held, so an identity
    can never be reused for a different array while the map is live.
    """
    # The memo must never be stored on the long-lived ``self`` when
    # ``params_full`` or its slices are JAX tracers: diffrax reuses a tracer's
    # object identity across its ``eqx.filter_eval_shape`` sub-trace and the real
    # trace, so a slice built in the sub-trace could be served in the outer
    # trace (a stale tracer), and the cached ``(params_full, built)`` tuple
    # outlives the trace -- ``jax.checking_leaks`` flags it as a leaked
    # tracer, the canonical UnexpectedTracerError antipattern. So only a
    # CONCRETE ``params_full`` and slices are memoized on ``self`` (the eager
    # forward solve, the results-level stream reconstruction); under a trace the
    # slices are static-index slices that XLA constant-folds and CSE-dedupes
    # anyway, so recomputing them costs nothing and nothing is cached.
    if is_traced(params_full):
        return self._slice_unit_params(unit_name, params_full)
    cache = self._params_unit_cache
    if cache is None or cache[0] is not params_full:
        # Slicing a concrete array closed over by jit still produces tracers.
        unit_params = self._slice_unit_params(unit_name, params_full)
        if is_traced(unit_params):
            return unit_params
        built = {
            name: unit_params if name == unit_name else self._slice_unit_params(name, params_full)
            for name in self._unit_order
        }
        cache = (params_full, built)
        self._params_unit_cache = cache
    return cache[1][unit_name]


@on_structure
def _slice_unit_params(self, unit_name: str, params_full: jnp.ndarray) -> jnp.ndarray:
    """Compute one unit's parameter slice (uncached; see
    :meth:`_params_for_unit`)."""
    unit = self.units[unit_name]
    net = unit_model(unit)
    if net is None:
        kinetic = jnp.zeros((0,))
    else:
        start, size = self._parameter_layout.model_param_blocks[net.name]
        # ``start``/``size`` are static Python ints, so a static slice lets
        # XLA constant-fold the index instead of emitting a dynamic_slice op.
        kinetic = params_full[start : start + size]
    flow_block = self._parameter_layout.unit_flow_blocks.get(unit_name)
    if flow_block is None:
        return kinetic
    fstart, fsize = flow_block
    # Read the unit's flow setpoints from its block -- unless the parameter
    # vector is the kinetic-only length (the pre-flow convention, or a
    # results-level reconstruction passing the same vector the run used): then
    # fall back to the unit's default setpoints (a slice would otherwise
    # silently clamp and read garbage). ``shape`` is static, so this branch
    # is resolved at trace time.
    if params_full.shape[0] >= fstart + fsize:
        flow = params_full[fstart : fstart + fsize]
    else:
        flow = jnp.asarray(self._unit_flow_defaults(self.units[unit_name]), dtype=params_full.dtype)
    return jnp.concatenate([kinetic, flow])


@on_structure
def _split_state(self, state_full: jnp.ndarray) -> dict[str, jnp.ndarray]:
    """Split the flat state vector into a per-unit ``{name: state}`` map.

    The appended temperature-state block (if any) is exposed under the
    reserved ``TEMPERATURE_KEY``, not a real unit name -- ``_unit_order``
    does not contain it, so it is never iterated as a unit.
    """
    states: dict[str, jnp.ndarray] = {}
    for name in self._unit_order:
        start, size = self._state_layout[name]
        # ``start``/``size`` are static Python ints; a static slice lets XLA
        # constant-fold the index rather than emit a dynamic_slice op.
        states[name] = state_full[start : start + size]
    tstart, tsize = self._temperature_block
    if tsize:
        states[TEMPERATURE_KEY] = state_full[tstart : tstart + tsize]
    return states


@on_structure
def _temperatures_by_unit(self, states: dict[str, jnp.ndarray]) -> dict:
    """Map each tracked unit to its current temperature state value.

    Empty for the default :class:`AlgebraicTemperature` (no tracked units)
    and when the influent carries no temperature (the channel is inactive,
    so overriding an outlet to a number would be inconsistent with the
    all-``None`` temperature field). When non-empty, it drives both the
    outlet-temperature override in :meth:`_sweep_outputs` and the operating
    temperature a reactor reads in its ``rhs``.
    """
    temp_state = states.get(TEMPERATURE_KEY)
    if temp_state is None or not self._temperature_units:
        return {}
    carries_T = any(s.T is not None for s in self.influents.values())
    if not carries_T:
        return {}
    return {name: temp_state[i] for i, name in enumerate(self._temperature_units)}


@on_structure
def _resolve_streams(
    self,
    t: jnp.ndarray,
    states: dict[str, jnp.ndarray],
    params_full: jnp.ndarray,
    signals: dict | None = None,
    design: dict | None = None,
    recycle_map: tuple | None = None,
    flow_map: jnp.ndarray | None = None,
) -> tuple[
    dict[tuple[str, str], Stream],
    dict[tuple[str | None, str], Stream],
]:
    """Resolve every unit's output streams at one instant.

    Builds the influent + recycle-seed registry, resolves the (exact,
    concentration-decoupled) recycle flow network, and runs the fixed-pass
    Gauss-Seidel output sweep. Returns ``(all_outputs, influent_streams)``;
    the second is needed by :meth:`_collect_inputs`.

    ``design["influent"]`` (optional) maps an influent port name to a
    ``{"Q": ..., "C": ..., "T": ...}`` dict of differentiable arrays, used
    instead of the recorded :class:`InfluentSeries` at ``t`` (``T`` optional)
    -- the hook that makes a steady-state / sweep differentiable w.r.t. the
    influent load. (Plain arrays, not a :class:`Stream`, because the Stream
    carries a non-JAX ``model`` field and so cannot be a differentiated
    leaf; the model is supplied here from the recorded influent.)
    """
    # The control-signal bus is computed from the states up front (controllers
    # sense reactor states), so it is available to every unit's
    # compute_outputs during the sweep -- a feedback-dosing unit reads its
    # dose flow there. Callers other than _rhs (outputs_at, the steady-state
    # solve) leave it None and it is computed here; _rhs passes the bus it
    # also reuses for the dstate pass.
    if signals is None:
        signals = self._compute_signals(t, states, params_full)
    influent_override = (design or {}).get("influent", {})
    streams: dict[tuple[str | None, str], Stream] = {
        (None, name): influent_stream(self, name, t, params_full, influent_override.get(name))
        for name in self.influents
    }
    resolved_flows = self._recycle._resolve_flows(
        t, params_full, states, design=design, flow_map=flow_map, signals=signals
    )
    # Seed the recycle back-edges with their exact (affine) fixed point, so
    # the Gauss-Seidel mop-up starts at the answer for any linear topology
    # (gain-independent); it then only refines a genuinely non-affine
    # in-cycle unit, if any. Falls back to the zero auto-seed when there are
    # no recycle edges.
    seeded = self._recycle._resolve_recycle_concentrations(
        t,
        states,
        params_full,
        resolved_flows,
        signals,
        recycle_map=recycle_map,
        influent=streams,
    )
    all_outputs = self._sweep_outputs(t, states, streams, seeded, params_full, signals=signals)
    all_outputs = self._recycle.close_feed_temperature(
        all_outputs, t, states, streams, seeded, params_full, signals
    )
    return all_outputs, streams


@on_structure
def outputs_at(
    self,
    t: jnp.ndarray,
    state_full: jnp.ndarray,
    params: jnp.ndarray | None = None,
) -> dict[tuple[str, str], Stream]:
    """Reconstruct every unit's output streams at one ``(t, state)``.

    The plant integrates unit *states*, not the inter-unit streams, so a
    stream such as the clarifier effluent is recomputed from the state on
    demand. This resolves the full output sweep (including recycle edges)
    and returns the ``{(unit, port): Stream}`` map. See :meth:`stream` for
    a named-stream trajectory over a whole solution.

    Parameters
    ----------
    t : float
        Time (plant units), used to interpolate the influents.
    state_full : jnp.ndarray
        Flat plant state at ``t`` (e.g. one row of ``PlantSolution.state``).
    params : jnp.ndarray, optional
        Plant parameters (defaults to :meth:`default_parameters`).

    Returns
    -------
    dict
        ``{(unit_name, port_name): Stream}`` for every unit output.
    """
    refuse_miswired(self)
    self._build_state_layout()
    self._build_parameter_layout()
    params_full = self.default_parameters() if params is None else self._coerce_params(params)
    states = self._split_state(jnp.asarray(state_full))
    recycle_map, flow_map = self._recycle.cached_maps(jnp.asarray(t), states, params_full)
    all_outputs, _ = self._resolve_streams(
        jnp.asarray(t), states, params_full, recycle_map=recycle_map, flow_map=flow_map
    )
    return all_outputs


@on_structure
def derivative(
    self,
    state: jnp.ndarray,
    params: jnp.ndarray | None = None,
    *,
    t: float = 0.0,
) -> jnp.ndarray:
    """Evaluate the assembled flowsheet RHS once: ``dstate/dt`` at ``state``.

    A public single evaluation of the same right-hand side :meth:`solve`
    integrates (recycles resolved by the fixed-pass sweep). Useful for
    inspecting the dynamics -- sign, magnitude, finiteness -- at a state
    without running a full solve. Split the result with
    :meth:`states_by_unit`::

        d = plant.derivative(y0, params)
        snh_rate = plant.states_by_unit(d)["tank5"][net.species_index["SNH"]]

    Parameters
    ----------
    state : jnp.ndarray
        Flat plant state, shape ``(total_state_size,)``.
    params : jnp.ndarray, optional
        Plant parameters (defaults to :meth:`default_parameters`).
    t : float, optional
        Time at which to evaluate, for time-varying influents (default 0).

    Returns
    -------
    jnp.ndarray
        ``dstate/dt``, shape ``(total_state_size,)`` -- the same layout as
        ``state``.
    """
    refuse_miswired(self)
    self._build_state_layout()
    self._build_parameter_layout()
    params_full = self.default_parameters() if params is None else self._coerce_params(params)
    return self._rhs(jnp.asarray(float(t)), jnp.asarray(state), params_full)


@on_structure
def _rhs(
    self,
    t: jnp.ndarray,
    state_full: jnp.ndarray,
    params_full: jnp.ndarray,
    design: dict | None = None,
    recycle_map: tuple | None = None,
    flow_map: jnp.ndarray | None = None,
) -> jnp.ndarray:
    states = self._split_state(state_full)
    sweep = unit_sweep(self, t, states, params_full, design, recycle_map, flow_map)
    return state_derivatives(self, t, states, sweep, params_full)


@on_structure
def _unit_inputs_and_signals(
    self, t, states, params_full, design=None, recycle_map=None, flow_map=None
) -> tuple[dict, dict, dict]:
    """What each unit's ``rhs`` reads at one instant, besides its own state.

    Computes the control-signal bus from the states (before the sweep, so a
    feedback-dosing unit reads its dose flow while its output is computed),
    resolves the influent + recycle streams and the output sweep, and
    collects each unit's converged input streams. Under a heat-balance
    temperature model a reactor's operating temperature (its lagged tank
    state) joins its signals under the reserved ``OPERATING_T_SIGNAL`` key.
    The RHS and the mass balance's reaction integral both read this, so the
    balance evaluates the kinetics at the conditions the solve used. It is
    :func:`~aquakin.plant.unit_sweep.unit_sweep` without the outputs.

    Returns
    -------
    inputs_by_unit : dict
        ``{unit: {port: Stream}}``.
    signals_by_unit : dict
        ``{unit: signals}`` -- the signal bus each unit's ``rhs`` receives.
    temp_by_unit : dict
        ``{unit: temperature}`` for the heat-balance-tracked units (empty
        otherwise; see :meth:`_temperatures_by_unit`).
    """
    sweep = unit_sweep(self, t, states, params_full, design, recycle_map, flow_map)
    return sweep.inputs, sweep.signals, sweep.temperatures


@on_structure
def _compute_signals(
    self,
    t: jnp.ndarray,
    states: dict[str, jnp.ndarray],
    params_full: jnp.ndarray,
) -> dict:
    """Gather the control-signal bus from every controller unit -- BEFORE the
    stream sweep.

    Units exposing ``signal_outputs`` (e.g. PI controllers) read a sensed
    reactor variable and their own state and write named scalar signals into
    a shared dict; that dict is threaded into every unit's ``compute_outputs``
    and ``rhs`` as ``signals``. The bus is computed *before* the sweep, which
    is what lets a feedback-dosing unit read its dose-flow signal in
    ``compute_outputs`` -- a dose changes the output stream, computed in the
    sweep, so the signal must already exist. So each controller's sensed
    ``inputs`` stream is the sensor's outlet evaluated from its state
    (:func:`~aquakin.plant.units.sensed_concentration`), right for the
    species the sensor declares (:class:`~aquakin.plant.units.SensedUnit`,
    checked by :func:`~aquakin.plant.signal_bus.check_sensed_inputs`).
    Producers run in ``_signal_order`` (each after those it reads) and each
    is given the bus built so far.
    """
    signals: dict = {}
    for name in self._signal_order:
        unit = unit_as(self.units, name, SignalProducer)
        inputs = producer_inputs(self, name, t, states, params_full, signals)
        params = self._params_for_unit(name, params_full)
        signals.update(unit.signal_outputs(t, states[name], inputs, params, dict(signals)))
    return signals


@on_structure
def signals_at(
    self,
    t: jnp.ndarray,
    state_full: jnp.ndarray,
    params: jnp.ndarray | None = None,
) -> dict:
    """Reconstruct the control-signal bus at one ``(t, state)``.

    The plant integrates unit states, not the control signals, so a signal
    such as a DO controller's manipulated ``kLa`` is recomputed from the
    state on demand -- the signal analogue of :meth:`outputs_at`. Returns
    ``{}`` for an open-loop plant (no controllers).

    Parameters
    ----------
    t : float
        Time (plant units), used to interpolate the influents.
    state_full : jnp.ndarray
        Flat plant state at ``t`` (e.g. one row of ``PlantSolution.state``).
    params : jnp.ndarray, optional
        Plant parameters (defaults to :meth:`default_parameters`).

    Returns
    -------
    dict
        ``{signal_name: scalar}`` for every published control signal.
    """
    refuse_miswired(self)
    self._build_state_layout()
    self._build_parameter_layout()
    params_full = self.default_parameters() if params is None else self._coerce_params(params)
    states = self._split_state(jnp.asarray(state_full))
    # The bus is computed from the reactor states alone (controllers sense
    # states), so no stream sweep is needed to reconstruct it.
    return self._compute_signals(jnp.asarray(t), states, params_full)


@on_structure
def _sweep_outputs(
    self,
    t: jnp.ndarray,
    states: dict[str, jnp.ndarray],
    streams: dict[tuple[str | None, str], Stream],
    seeded: dict[tuple[str, str], Stream],
    params_full: jnp.ndarray,
    passes: int | None = None,
    signals: dict | None = None,
) -> dict[tuple[str, str], Stream]:
    """Resolve unit outputs with the fixed-pass Gauss-Seidel recycle sweep.

    Recycle edges (downstream -> upstream) create cyclic data dependencies.
    We resolve them with a fixed number of passes (``recycle_passes``,
    default 3) over the unit-output computations: each pass refines the
    stream estimates on recycle edges. The count is fixed, not
    iterate-to-tolerance, because this RHS is jitted and differentiated --
    a data-dependent loop is not allowed. Convergence is fast because most
    recycle-stream concentrations are a source unit's *state* (read
    directly, e.g. a CSTR's output is its own tank concentration), so the
    only iterated chain is the short mixer/splitter/clarifier path. For
    BSM-family topologies the streams reach a fixed point in 2 passes
    (verified to machine precision in tests/integration/test_bsm1.py), so
    the default 3 is a safe margin. ``streams`` is updated in place; the
    returned ``all_outputs`` includes the recycle seeds.

    ``passes`` overrides ``self.recycle_passes`` for this call -- used by the
    one-time convergence diagnostic (:meth:`_check_recycle_convergence`),
    which sweeps to a deeper count to see whether the default has converged.
    """
    n_passes = self.recycle_passes if passes is None else passes
    # Under a HeatBalanceTemperature, a tracked unit's outlet leaves at its
    # *tank* temperature (a state, constant w.r.t. its inlets this RHS), not
    # the flow-weighted inlet T the unit self-computes. Override it here so the
    # lagged temperature propagates downstream and (since this method also runs
    # the affine recycle-temperature probe) through that exact solve. Empty for
    # the algebraic default -> a pure no-op.
    temp_by_unit = self._temperatures_by_unit(states)
    all_outputs: dict[tuple[str, str], Stream] = {}
    all_outputs.update(seeded)
    for _pass in range(n_passes):
        for name in self._unit_order:
            unit = self.units[name]
            inputs = self._collect_inputs(name, all_outputs, streams, states, params_full)
            params_unit = self._params_for_unit(name, params_full)
            outputs = unit.compute_outputs(t, states[name], inputs, params_unit, signals)
            outputs = with_own_temperature(
                unit, outputs, temp_by_unit.get(name), states[name], inputs, params_unit
            )
            for port, stream in outputs.items():
                all_outputs[(name, port)] = stream
                streams[(name, port)] = stream
    return all_outputs


@on_structure
def _warn_if_flow_nonaffine(self, recycled, x) -> None:
    """Warn if the recycle-flow solve is inconsistent (non-affine flow rule).

    ``recycled`` is the forward pass re-evaluated at the solved recycle flows
    ``x``; for an affine flow network they are equal. A meaningful residual
    means the affine ``(I - A) x = b`` solve does not actually solve the flow
    model -- see :meth:`_resolve_flows`.
    """
    resid = float(jnp.max(jnp.abs(jnp.asarray(recycled) - jnp.asarray(x))))
    scale = float(jnp.max(jnp.abs(jnp.asarray(x)))) + 1.0
    if resid > 1e-6 * scale:
        warnings.warn(
            f"Recycle-flow solve is inconsistent (residual {resid:.3g} on "
            f"flows of order {scale:.3g}): a unit's flow rule is non-affine "
            f"in the recycle flows -- typically a ThresholdSplitter "
            f"or a StorageTank bypass whose inlet varies with a recycle flow "
            f"and crosses its kink. Plant._resolve_flows assumes affine flow "
            f"rules, so the resolved recycle flows (and the steady state they "
            f"drive) may be inaccurate. Feed such a unit from a recycle-"
            f"independent source (e.g. an external influent).",
            stacklevel=2,
        )


@on_structure
def _collect_inputs(
    self,
    unit_name: str,
    all_outputs: dict[tuple[str, str], Stream],
    streams: dict[tuple[str | None, str], Stream],
    states: dict[str, jnp.ndarray] | None = None,
    params_full: jnp.ndarray | None = None,
) -> dict[str, Stream]:
    """Find the input stream for each port of ``unit_name``.

    A translator that declares ``needs_dest_pH`` (the ASM->ADM interface)
    has a pH-dependent inorganic-carbon charge balance, which BSM2
    evaluates at the digester pH. It is fed the destination (digester) unit's
    instantaneous, state-derived pH so the feed it produces is
    BSM2-consistent. One that declares ``needs_src_pH`` (the ADM->ASM
    interface) is fed the pH of the unit it draws from, or, behind a unit that
    has none (a mixer, a splitter, a storage tank), of the stream itself
    (:func:`_stream_pH`). This needs ``states``/``params_full``; when they are absent
    (e.g. the control-signal sweep) the translator falls back to its fixed
    ``pH_adm``. A translator whose mapping reads its models' parameters (the
    ASM<->ADM nitrogen contents) is given their blocks of ``params_full``.
    """
    inputs: dict[str, Stream] = {}
    for conn in self._inputs_by_unit.get(unit_name, ()):
        if conn.from_unit is None:
            src = streams[(None, conn.from_port)]
        else:
            key = (conn.from_unit, conn.from_port)
            if key in all_outputs:
                src = all_outputs[key]
            elif key in streams:
                src = streams[key]
            else:
                raise RuntimeError(
                    f"Stream {conn.from_unit}.{conn.from_port} not yet "
                    f"available for {conn.to_unit}.{conn.to_port}. "
                    f"Recycle edges must be seeded with initial_value."
                )
        C = src.C
        digester_pH = None
        if states is not None:
            if (
                isinstance(conn.translator, DestinationPHTranslator)
                and conn.translator.needs_dest_pH
            ):
                # ASM->ADM: the digester is the destination.
                digester_pH = self._unit_operating_pH(
                    unit_name, states, params_full, conn.translator
                )
            elif (
                isinstance(conn.translator, SourcePHTranslator)
                and conn.translator.needs_src_pH
                and conn.from_unit is not None
            ):
                # ADM->ASM: the digester is the source, or a unit its effluent passes.
                digester_pH = self._unit_operating_pH(
                    conn.from_unit, states, params_full, conn.translator
                )
                if digester_pH is None:
                    T = src.scalars.get("T")
                    if isinstance(conn.translator, FixedTemperatureTranslator):
                        T = conn.translator.T_op
                    digester_pH = _stream_pH(self, src.model, C, T, params_full)
        C = apply_translator(
            conn.translator,
            C,
            digester_pH,
            params_full,
            self._parameter_layout.model_param_blocks,
            end_models(self, conn),
        )
        inputs[conn.to_port] = replace(
            src, C=C, scalars=translated_scalars(conn.translator, src.scalars)
        )
    return inputs


@on_structure
def _unit_operating_pH(self, unit_name, states, params_full, translator):
    """The state-derived pH of ``unit_name`` for the pH-coupled ``translator``.

    A :class:`~aquakin.plant.units.FixedTemperatureTranslator` gets the pH the
    unit's liquid would have at the translator's ``T_op``, where its constants
    hold, from a unit that can give it (:class:`~aquakin.plant.units.PHAtTemperature`).

    Returns ``None`` (interface uses its fixed fallback) if the unit exposes
    no ``operating_pH`` -- so the feedback is opt-in per unit.
    """
    unit = self.units[unit_name]
    if not isinstance(unit, PHOperating):
        return None
    params = self._params_for_unit(unit_name, params_full)
    if isinstance(translator, FixedTemperatureTranslator) and isinstance(unit, PHAtTemperature):
        return unit.pH_at(states[unit_name], params, translator.T_op)
    return unit.operating_pH(states[unit_name], params)


def _stream_pH(self, model, C, T, params_full):
    """The pH of a stream, from its own model's charge balance.

    Parameters
    ----------
    self : Plant
        The plant, whose parameters the balance reads.
    model : CompiledModel
        The stream's model.
    C : jnp.ndarray
        Its concentrations, in that model's units.
    T : float or jnp.ndarray or None
        The temperature it is taken at (K); ``None`` for the model's default.
    params_full : jnp.ndarray
        The run's parameter vector.

    Returns
    -------
    jnp.ndarray or None
        ``None`` when the model computes no pH.
    """
    derive = model.derived_condition_fn
    if derive is None or "pH" not in model.derived_fields:
        return None
    conditions = dict(model.default_conditions().fields)
    if "T" in conditions and T is not None:
        T_model = from_kelvin(jnp.asarray(T, dtype=float), model_temperature_scale(model))
        conditions["T"] = jnp.reshape(T_model, (1,))
    start, size = self._parameter_layout.model_param_blocks[model.name]
    return derive(C, params_full[start : start + size], conditions, 0)["pH"]
