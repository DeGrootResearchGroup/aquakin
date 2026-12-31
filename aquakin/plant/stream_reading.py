"""What is read from a plant's solution: its streams, mass balance, sludge age and biogas.

The plant integrates its units' states, so a stream is reconstructed from the saved
states by one sweep over the saved times (:func:`_stream_sweep`), cached on the
solution. The functions take the plant as ``self`` and are bound onto it as methods.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aquakin.plant.dynamic_solve import _concrete_teval_key
from aquakin.plant.results import (
    PlantSolution,
)
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant
from aquakin.plant.streams import StreamSeries
from aquakin.plant.unit_group import group_ports, name_hint, stream_endpoint
from aquakin.plant.units import (
    stream_model,
)


def _stream_sweep(self, solution: PlantSolution, params_full):
    """Reconstruct **every** unit-output stream over a whole solution, once.

    The plant integrates unit *states*, not the inter-unit streams, so each
    stream is recomputed from the saved states. This does that for all
    ``(unit, port)`` outputs in a single pass over the saved times, and
    **caches** the result on the solution keyed by the parameter vector --
    so a sequence of ``plant.stream(sol, ...)`` calls (effluent, RAS,
    wastage, ...) costs one reconstruction, not one per stream.

    Returns ``({(unit, port): (Q (n_t,), C (n_t, n_species))},
    {(unit, port): T (n_t,)}, {(unit, port): org (n_t,)})``, the second
    and third holding only the streams that carry a temperature or an
    indicator-organism density. Under tracing
    (a differentiated/jitted solve) the parameter vector cannot be
    materialized into a cache key, so the pass runs uncached.
    """
    key, concrete = _concrete_teval_key(params_full)
    # A design carries traced influent scales, which the key does not hold.
    concrete = concrete and solution._design is None
    cache = solution.__dict__.setdefault("_stream_cache", {})
    if concrete and key in cache:
        return cache[key]
    self._build_state_layout()
    self._build_parameter_layout()
    # Native times: influents and control signals are defined against the
    # plant's native time unit, which differs from ``solution.t`` after a
    # ``solve(time_unit=...)``.
    ts = jnp.asarray(solution.t_native)
    states_flat = jnp.asarray(solution.state)

    # The recycle concentration map M is state-invariant for a fixed-pump
    # plant, so precompute it once (from the first saved state) and reuse it
    # across every reconstructed time -- skipping the per-time per-edge probe
    # sweeps, exactly as the forward RHS does. None when the map is
    # state-coupled (the resolver then probes per call). Built from
    # params_full so a differentiated reconstruction still flows the gradient
    # through M (the vmap below is traced when params_full is a tracer).
    # Under a design they are probed per call, at the overridden influent.
    recycle_map, flow_map = None, None
    if solution._design is None:
        recycle_map, flow_map = self._recycle.cached_maps(
            ts[0], self._split_state(states_flat[0]), params_full
        )

    # Reconstruct every (unit, port) output stream at one saved time, keeping
    # only the (Q, C) arrays (the Stream's `model` is a static, non-JAX
    # field). vmap then batches this over all saved times in a single XLA
    # program -- one vectorized sweep instead of a Python loop of per-step
    # sweeps (each a recycle-flow + concentration solve), which dominated
    # the cost of evaluating a long dynamic run.
    def _scalar(stream, name):
        value = stream.scalars.get(name)
        return None if value is None else jnp.asarray(value)

    def _one(t_i, state_row):
        states = self._split_state(state_row)
        outs, _ = self._resolve_streams(
            t_i,
            states,
            params_full,
            design=solution._design,
            recycle_map=recycle_map,
            flow_map=flow_map,
        )
        return {k: (s.Q, s.C, _scalar(s, "T"), _scalar(s, "org")) for k, s in outs.items()}

    swept = jax.vmap(_one)(ts, states_flat)
    result = {k: (Q, C) for k, (Q, C, _, _) in swept.items()}
    temperatures = {k: T for k, (_, _, T, _) in swept.items() if T is not None}
    organisms = {k: org for k, (_, _, _, org) in swept.items() if org is not None}
    if concrete:
        cache[key] = (result, temperatures, organisms)
    return result, temperatures, organisms


def stream_names(plant) -> list[str]:
    """Every name :meth:`Plant.stream` reads: the registered streams, every
    unit's ``"unit.port"`` output, then the unit groups' own ports."""
    return [*plant.list_streams(), *plant.list_ports(), *group_ports(plant)]


def stream(
    self,
    solution: PlantSolution,
    endpoint: str,
    params: jnp.ndarray | None = None,
) -> StreamSeries:
    """Reconstruct a named output stream's trajectory from a solution.

    **The plant integrates unit states, not the inter-unit streams**, so a
    stream such as the secondary-clarifier effluent is *not stored* -- it is
    recomputed (flow + concentration over time) from the saved states on
    demand. The whole output sweep is reconstructed once and **cached on the
    solution** (see :meth:`_stream_sweep`), so a sequence of ``stream``
    calls for different ports reuses one reconstruction.

    Parameters
    ----------
    solution : PlantSolution
        A solution returned by :meth:`solve` (carries ``t`` and ``state``).
    endpoint : str
        A registered **semantic name** (``"effluent"``, ``"ras"``,
        ``"internal_recycle"``, ``"primary_sludge"``, ``"reject"`` ... -- see
        :meth:`list_streams`) **or** a literal ``"unit.port"`` (e.g.
        ``"clarifier.overflow"``; the port may be omitted for a single-output
        unit). The semantic name is resolved to its port first, so an engineer
        asks for ``"effluent"`` without knowing the internal port. The port
        of a tank of zones (``"basin.out"``) is its member unit's.
    params : jnp.ndarray, optional
        The plant parameters the run was solved with: by default the ones
        the solution holds (``solution.params``). Flows set by an operating
        parameter (a pumped flow, a split) are read at them.

    Returns
    -------
    StreamSeries
        ``t``, ``Q``, ``C`` (shape ``(n_t, n_species)``), ``model`` and the
        temperature ``T`` (``None`` for a stream that carries none), with a
        ``C_named(species)`` accessor.

    Raises
    ------
    ValueError
        If ``params`` is not the vector the solution was solved with, or is
        omitted for a solution that holds none.
    """
    resolved = self.named_streams.get(endpoint)
    if resolved is None and "." not in endpoint and endpoint not in self.units:
        # An unregistered semantic name: list the registered ones, not "Unknown unit".
        suffix = name_hint(self, endpoint, self.named_streams)
        raise KeyError(
            f"Unknown stream '{endpoint}'. Semantic names "
            f"(plant.list_streams()): {sorted(self.named_streams)}; or pass "
            f"a 'unit.port' (plant.list_ports()).{suffix}"
        )
    endpoint = stream_endpoint(self, endpoint)
    solved = solved_plant(self, solution)
    if solved is not self:
        return solved.stream(solution, endpoint, params)
    unit, port = self._parse_endpoint(endpoint, role="source")
    params_full = solution_parameters(self, solution, params)
    streams, temperatures, organisms = self._stream_sweep(solution, params_full)
    Q, C = streams[(unit, port)]
    T = temperatures.get((unit, port))
    org = organisms.get((unit, port))
    model = stream_model(self.units[unit], unit, "label a stream")
    unit = solution.time_unit  # the unit of t, which may not be the plant's
    return StreamSeries(solution.t, Q, C, model, org, T, unit, self.time_unit)


def effluent_stream(
    self, solution: PlantSolution, params: jnp.ndarray | None = None
) -> StreamSeries:
    """The plant's final effluent stream (a shortcut for the most-read one).

    Reads the builder-recorded :attr:`effluent_endpoint` -- the right port
    even when an option moved it (a BSM2 influent bypass relocates the
    effluent to ``effluent_mix.out``). Equivalent to
    ``plant.stream(sol, plant.effluent_endpoint)``.
    """
    if self.effluent_endpoint is None:
        raise ValueError(
            "This plant has no recorded effluent_endpoint (its builder did "
            "not set one); pass an explicit endpoint to plant.stream(sol, ...)."
        )
    return self.stream(solution, self.effluent_endpoint, params)


def digester_gas(
    self, solution: PlantSolution, params: jnp.ndarray | None = None, *, digester: str | None = None
):
    """An anaerobic digester's biogas over a solution, a
    :class:`~aquakin.plant.biogas.DigesterGas`: its flow ``Q`` (m³/d), the
    CH₄/CO₂/H₂ partial pressures and the CH₄ mass flow ``ch4`` (kg/d), whose
    average is ``.methane_production()``, derived from its headspace state (not a
    :meth:`stream`). Name the ``digester`` on a plant with several.
    See :func:`aquakin.plant.biogas.digester_gas`.
    """
    from aquakin.plant.biogas import digester_gas

    return digester_gas(self, solution, params, digester=digester)


def mass_balance(
    self,
    solution: PlantSolution,
    *,
    components=("COD", "N", "P"),
    influent_ports: list | None = None,
    effluent_ports: list | None = None,
    params: jnp.ndarray | None = None,
):
    """Results-level mass-balance closure of this plant over a solved window.

    Accounts, per component (COD / N / P), the component that flowed **in**
    (influents), **out** (terminal material streams), left as **gas** (O₂
    transferred by aeration, digester biogas COD, denitrification N₂ + its
    oxidized COD) and **accumulated** (inventory change across every unit) --
    and reports the closure ``imbalance = in − out − gas − accumulation``,
    which is ~0 for a trustworthy result. The gas terms are computed
    independently of the in/out/accumulation bookkeeping (from the aeration
    term, the digester headspace and an activated-sludge reaction integral),
    so the imbalance is a genuine check rather than a definition.

    Everything is reported on one canonical gram basis (g COD / g N / g P),
    so inventories and fluxes sum across models of different units (the ASM
    water line in g/m³, the ADM digester in kg/m³ and kmol/m³) via the
    shipped :func:`aquakin.composition_table`.

    Parameters
    ----------
    solution : PlantSolution
        A solved trajectory (the closure is over ``solution.t[0]..t[-1]``).
        The gas integrals are exact at steady state and otherwise accurate to
        the ``t_eval`` sampling. A Takács settler with ``composition_mode=
        "lumped_tss"`` estimates its blanket's N and P, so off steady state
        those close only to ~1e-3 (2.2e-3 in N on BSM1, days 1-3 from the
        warm start), whatever the sampling; ``mb[q].notes`` then says so.
    components : tuple of str, optional
        Which components to balance (default ``("COD", "N", "P")``); a model
        that does not carry one contributes nothing to it.
    influent_ports, effluent_ports : list of str, optional
        Override the boundary streams. By default the influents are every
        registered influent and the effluents are the plant's terminal
        (dangling) output ports (final effluent, wasted sludge, disposal
        cake) -- the biogas is handled as a gas term, not a material port.
    params : jnp.ndarray, optional
        Plant parameters used for the run (default: the one the solution holds; another raises ``ValueError``).

    Returns
    -------
    MassBalance
        Per-component :class:`~aquakin.plant.balance.ComponentBalance`
        (index by name, e.g. ``mb["N"]``), with ``.closed(rtol)`` and
        ``.summary()``. A component's ``notes`` also name every reaction of
        the plant's models that does not conserve it (the gas term absorbs
        what such a reaction creates, so the imbalance cannot show it) and
        a negative gas term (the reactions created the component).

    Raises
    ------
    ValueError
        If ``solution`` spans no time (one saved point, such as a
        :meth:`run_to_steady_state` result), over which every term is zero.
    """
    from aquakin.plant.balance import mass_balance

    return mass_balance(
        self,
        solution,
        components=components,
        influent_ports=influent_ports,
        effluent_ports=effluent_ports,
        params=params,
    )


def sludge_age(self, solution: PlantSolution, params: jnp.ndarray | None = None, **kwargs):
    """Achieved SRT / HRT / F:M of this activated-sludge plant.

    Convenience wrapper for :func:`aquakin.plant.design.sludge_metrics` --
    the design loop's closing half: the solids retention time (sludge age)
    is an emergent property of the wastage flow, so this reports what the
    solved model actually achieved instead of requiring it be guessed.

    Parameters
    ----------
    solution : PlantSolution
        A solution from :meth:`solve` (ideally near steady state).
    params : jnp.ndarray, optional
        Plant parameters used for the run.
    **kwargs
        Forwarded to :func:`~aquakin.plant.design.sludge_metrics`
        (``reactor_units``, ``influent_name``, ``effluent_port``,
        ``waste_port``, ``substrate``).

    Returns
    -------
    SludgeMetrics
        SRT, HRT, F:M and the intermediate inventories / loads.
    """
    # Lazy import: the design layer depends on plant types, so importing it
    # at module load would be circular.
    from aquakin.plant.design import sludge_metrics

    return sludge_metrics(self, solution, params, **kwargs)
