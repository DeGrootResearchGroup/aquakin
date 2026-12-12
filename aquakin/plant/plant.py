"""Plant flowsheet assembly and monolithic Diffrax integration.

A :class:`Plant` owns a set of :class:`Unit`-Protocol-conforming components,
the directed connections between them, and time-varying influent sources.
Calling :meth:`Plant.solve` builds one flat state vector by concatenating
each unit's internal state, integrates the whole thing under Diffrax, and
returns a :class:`PlantSolution`.

The RHS uses a two-pass design per evaluation:

1. **Stream pass** — walk units in evaluation order, computing each unit's
   output streams from its current internal state and its input streams.
   Internal recycles work naturally because output streams are functions
   of *current* state, not future state.
2. **Derivative pass** — compute each unit's ``dstate`` from its current
   state and input streams (now all known from pass 1). Concatenate.

The evaluation order is the user-supplied unit ordering. Cycles in the
connection graph are allowed (recycles); the user marks edges that close
cycles by ordering downstream units before upstream consumers — see
:meth:`Plant.connect` documentation.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel
from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.core.tracing import is_traced
from aquakin.integrate._common import (
    default_atol,
)
from aquakin.plant import adjoint_trajectory as _adjoint_trajectory
from aquakin.plant import calibrate as _calibrate
from aquakin.plant import control_loops as _control_loops
from aquakin.plant import dynamic_solve as _dynamic
from aquakin.plant import performance as _performance
from aquakin.plant import posterior as _posterior
from aquakin.plant import sensitivity as _sensitivity
from aquakin.plant import spec as _spec
from aquakin.plant import steady_solve as _steady
from aquakin.plant import unit_group as _unit_group
from aquakin.plant.colored import ColoredJacobianManager
from aquakin.plant.cstr import AerationUnit
from aquakin.plant.dynamic_solve import _auto_colored, _concrete_teval_key
from aquakin.plant.errors import (
    UnitsError,
    UnknownPortError,
    UnknownUnitError,
    WiringError,
    check_name,
)
from aquakin.plant.flow_setpoint import FlowParameterized, influent_stream, parameter_owners
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.recycle import RecycleResolver
from aquakin.plant.results import (
    PlantCheck,
    PlantSolution,
)

# Re-exported, as ``aquakin.plant.plant.<name>`` is an import path for them.
from aquakin.plant.results import SteadyStateResult as SteadyStateResult
from aquakin.plant.signal_bus import (
    check_sensed_inputs,
    order_signal_producers,
    producer_inputs,
    validate_control_signals,
)
from aquakin.plant.solve_cache import (
    SolveCache,
    check_settings,
    settle_structure,
    structure_changed,
)
from aquakin.plant.steady_solve import NORM_RESIDUAL_WARN_FACTOR as NORM_RESIDUAL_WARN_FACTOR
from aquakin.plant.streams import Stream, StreamSeries
from aquakin.plant.temperature import (
    OPERATING_T_SIGNAL as _OPERATING_T_SIGNAL,
)
from aquakin.plant.temperature import AlgebraicTemperature, TemperatureModel
from aquakin.plant.translators import (
    IdentityTranslator,
    StateTranslator,
    UnitScalingTranslator,
)
from aquakin.plant.units import (
    FixedVolumeUnit,
    LiquidVolumeUnit,
    PHOperating,
    PlantTimeUnitAware,
    SignalProducer,
    TemperatureSettable,
    Unit,
    UnitGroup,
    stream_model,
    unit_as,
    unit_model,
)
from aquakin.plant.units_check import (
    PlantUnitsReport,
    check_plant_units,
    time_unit_errors,
)
from aquakin.plant.wiring import check_port_names, refuse_fan_out, refuse_second_feed, wiring_errors
from aquakin.utils.units import check_time_unit, units_match

# Reserved key under which :meth:`Plant._split_state` exposes the appended
# temperature-state block in the per-unit state map (not a real unit, so it is
# never iterated as one -- ``_unit_order`` does not contain it).
_TEMPERATURE_KEY = "__temperature__"


@dataclass(frozen=True)
class Connection:
    """A directed stream connection between two units (or from an influent
    source). ``from_unit=None`` indicates the source is an external
    influent named by ``from_port``; otherwise ``from_port`` is one of
    ``from_unit.output_ports``."""

    from_unit: str | None
    from_port: str
    to_unit: str
    to_port: str
    translator: StateTranslator
    initial_value: Stream | None = None  # used to seed recycle edges on the first pass


@dataclass
class ParameterLayout:
    """Maps named slices of the flat plant parameter vector to model /
    plant-level concerns.

    For BSM1 every CSTR uses the same ASM1 model so we have *one*
    kinetic-parameter block.

    The layout is generated by :meth:`Plant._build_parameter_layout` from
    the model references on each unit. Users typically don't construct
    it directly.
    """

    model_param_blocks: dict[str, tuple[int, int]] = field(default_factory=dict)
    # (start_index, length) per kinetic model, keyed by model.name.
    # All units sharing a model see the same block.
    # (start_index, length) per unit that carries differentiable flow setpoints
    # (RAS / recycle / wastage pumps, clarifier underflow, ...), keyed by unit
    # name. Appended after the kinetic blocks, so kinetic indices are unchanged.
    unit_flow_blocks: dict[str, tuple[int, int]] = field(default_factory=dict)
    total_size: int = 0


def _same_species_other_units(source_model, target_model) -> bool:
    """True when two models list the same species in the same order but
    declare at least one of them in a different unit string."""
    species = getattr(source_model, "species", None)
    if species is None or list(species) != list(getattr(target_model, "species", ())):
        return False
    src = getattr(source_model, "species_units", {})
    dst = getattr(target_model, "species_units", {})
    return any(src.get(sp, "").strip() != dst.get(sp, "").strip() for sp in species)


class Plant:
    """A plant flowsheet of :class:`Unit` components.

    Build a plant by:

    1. Constructing each unit (CSTRUnit, MixerUnit, etc.).
    2. Adding them via :meth:`add_unit` in the order you want their
       RHS evaluated (downstream-first if there's a recycle).
    3. Adding influent sources via :meth:`add_influent`.
    4. Connecting units via :meth:`connect`.
    5. Calling :meth:`solve`.

    Parameters
    ----------
    name : str
    time_unit : str, optional
        The plant's clock, e.g. ``"d"``, ``"h"`` or ``"s"``. ``t_span`` /
        ``t_eval`` passed to :meth:`solve`, every flow (m3 per this unit) and
        every unit parameter with a time in it (a ``kLa``, a filter time
        constant, an SBR phase length) are in this unit. A kinetic model whose
        rate constants use another time unit is converted to it, as are its
        influents' times and flows and the built-in constants of the UV
        reactor, the primary clarifier and the Takács settler's default
        settling velocities. Leaving it out is deprecated: the plant then takes
        its models' common time unit with a ``FutureWarning``, and raises
        :class:`UnitsError` when they disagree. It will be required in a future
        release.
    recycle_passes : int, optional
        Number of Gauss-Seidel *mop-up* passes per RHS evaluation (default 3).
        Both the recycle flows AND concentrations are first resolved **exactly**
        and gain-independently -- flows by :meth:`_resolve_flows`, concentrations
        by :meth:`_resolve_recycle_concentrations` (an affine probe + linear
        solve) -- so for any linear topology (every shipped plant) the recycle
        back-edges are seeded at their exact fixed point and these passes do no
        work. They only refine the residual of a genuinely *non-affine* in-cycle
        unit (an ASM↔ADM translator inside a pure-stateless loop, which the
        shipped units cannot form), so the default 3 is ample and rarely matters.
        It is a *fixed* count (not iterate-to-tolerance) because the RHS is jitted
        and differentiated. The first non-traced :meth:`solve` runs a one-time
        convergence diagnostic on the mop-up residual and warns only if even the
        exact pre-solve plus these passes has not converged (a non-affine loop);
        raise ``recycle_passes`` until it clears, or set ``recycle_tol``.
    recycle_tol : float, optional
        Relative tolerance for the **adaptive** recycle resolution, **on by
        default** (``1e-8``). The recycle back-edge *streams* (flow,
        concentration, temperature) are iterated to this tolerance -- correct for
        *any* topology, not just the low-gain BSM reject loop. The alternative
        fixed ``recycle_passes`` mop-up converges in ``log(tol)/log(rho)`` passes
        where ``rho`` is the nonlinear flow<->concentration coupling's spectral
        radius (~0.0066 for BSM, so 3 passes is ample), but ``rho`` is
        topology-dependent and not bounded below 1: a recycle-heavy plant with a
        strong concentration-dependent in-loop flow can leave the fixed count
        silently under-converged. The adaptive solve (warm-started from the exact
        affine seed, an adaptive :func:`jax.lax.while_loop` wrapped in
        :func:`jax.lax.custom_root`) iterates until the *actual* residual clears,
        so it converges for any ``rho < 1``, stops early on a low-gain plant, and
        -- via the implicit-function-theorem tangent -- gives a gradient that is
        exact and O(1) in the pass count. ``1e-8`` is well below the typical solver
        ``rtol`` and a strict improvement on the old fixed-3-pass default (~1e-6 for
        BSM) at ~neutral cost (~3 iterations from the affine seed). Set
        ``recycle_tol=None`` to fall back to the fixed ``recycle_passes`` path. See
        :meth:`_adaptive_recycle_refine`.
    recycle_max_passes : int, optional
        Cap on the adaptive ``recycle_tol`` iteration (default 100), the
        worst-case guard for a near-unit-gain loop.
    """

    def __init__(
        self,
        name: str,
        *,
        time_unit: str | None = None,
        recycle_passes: int = 3,
        recycle_tol: float | None = 1e-8,
        recycle_max_passes: int = 100,
    ) -> None:
        self.name = name
        if time_unit is not None:
            check_time_unit(time_unit)
        # The declared clock; ``None`` takes the models' common time unit
        # (deprecated, see _resolve_time_unit).
        self._declared_time_unit: str | None = time_unit
        if recycle_passes < 1:
            raise ValueError(f"recycle_passes must be >= 1; got {recycle_passes}")
        self.recycle_passes = int(recycle_passes)
        # Adaptive recycle-concentration resolution (on by default). The recycle
        # back-edge concentrations are iterated to this relative tolerance (an
        # adaptive ``lax.while_loop`` warm-started from the exact affine seed,
        # wrapped in ``jax.lax.custom_root`` for the IFT gradient); ``None`` falls
        # back to the fixed ``recycle_passes`` Gauss-Seidel mop-up, calibrated to the
        # BSM reject-loop gain (~2-3 passes). Passes-to-tolerance is
        # ``log(tol)/log(rho)``, ``rho`` the flow<->concentration coupling's spectral
        # radius, which is not bounded below 1 for an arbitrary recycle-heavy plant,
        # so a fixed count can silently under-converge; the adaptive solve iterates
        # until the residual clears (any ``rho < 1``, an O(1) IFT gradient). On by
        # default (``1e-8``); ``None`` is the bit-identical historic behaviour.
        if recycle_tol is not None and recycle_tol <= 0:
            raise ValueError(f"recycle_tol must be > 0 or None; got {recycle_tol}")
        self.recycle_tol = recycle_tol
        if recycle_max_passes < 1:
            raise ValueError(f"recycle_max_passes must be >= 1; got {recycle_max_passes}")
        self.recycle_max_passes = int(recycle_max_passes)
        self.units: dict[str, Unit] = {}
        # Units in the order they were added (the user's order; arbitrary).
        self._insertion_order: list[str] = []
        # The RHS *evaluation* order: a topological sort of the feed-forward
        # connection graph, computed by _finalize_topology() (recycles are the
        # graph back-edges, detected automatically, not by add order).
        self._unit_order: list[str] = []
        self.connections: list[Connection] = []
        # The influents as the plant uses them (on its clock), and as added.
        self.influents: dict[str, InfluentSeries] = {}
        self._influents_added: dict[str, InfluentSeries] = {}
        # Canonical entry / exit endpoints, set by the plant builders so callers
        # never hard-code a "unit.port". A builder whose front/effluent ports move
        # with its options (e.g. a BSM2 influent bypass relocating the entry to
        # ``bypass_split.in`` and the effluent to ``effluent_mix.out``) records the
        # right ones here, so ``plant.add_influent(series)`` and the metric
        # evaluators read them instead of a guessable literal. ``None`` on a plant
        # whose builder did not set them.
        self.influent_endpoint: str | None = None
        self.effluent_endpoint: str | None = None
        # "<model>.<param>" -> a builder's default in place of the model's (BSM1's set).
        self._parameter_defaults: dict[str, float] = {}
        # Semantic stream shortcuts: engineering names (``"effluent"``, ``"ras"``,
        # ``"internal_recycle"``, ``"primary_sludge"``, ``"reject"`` ...) -> the
        # internal ``"unit.port"`` they resolve to, registered by the builder
        # (see :meth:`register_stream`). ``plant.stream(sol, "effluent")`` then
        # reads the right port without the user knowing it is
        # ``"tank5_split.internal_recycle"``; :meth:`list_streams` lists them.
        self.named_streams: dict[str, str] = {}
        # Display labels by unit name (free text, e.g. "Aerobic zone 1"). The
        # unit name stays the stable identifier every parameter, stream and
        # result is keyed by; a label only changes how a front end shows it.
        self.labels: dict[str, str] = {}
        # How reactor temperature is handled (see aquakin.plant.temperature). The
        # default carries no state and reproduces the historic instantaneous
        # flow-weighted behaviour exactly; a HeatBalanceTemperature gives each
        # finite-volume unit a dynamic temperature state. Swappable on the built
        # plant (clears the compiled-solve cache).
        self.temperature_model: TemperatureModel = AlgebraicTemperature()
        # Filled in at solve() time:
        self._state_layout: dict[str, tuple[int, int]] = {}
        self._total_state_size: int = 0
        # Appended temperature-state block: the tracked unit names (in state
        # order) and the (start, size) slice of the flat state vector. Empty for
        # the default AlgebraicTemperature.
        self._temperature_units: list[str] = []
        self._temperature_block: tuple[int, int] = (0, 0)
        self._parameter_layout: ParameterLayout = ParameterLayout()
        self._model_param_index: dict[str, int] = {}
        # Static connection adjacency, rebuilt by _build_state_layout():
        self._inputs_by_unit: dict[str, list[Connection]] = {}
        self._recycle_keys: list[tuple[str, str]] = []
        # Model / unit / influent set last put on the plant's clock by
        # _resolve_time_unit, and whether the missing-time_unit warning was given.
        self._time_unit_key: tuple | None = None
        self._time_unit_warned = False
        # The recycle (back-edge) connections and, for any auto-detected one with
        # no explicit ``initial_value``, a zero-flow seed stream. Set by
        # _finalize_topology().
        self._recycle_conns: list[Connection] = []
        self._recycle_seeds: dict[tuple[str, str], Stream] = {}
        # One-time guards for the concrete recycle diagnostics (warnings, run
        # once per plant on the first non-traced solve): the flow-affinity check
        # and the concentration-sweep convergence check.
        self._flow_affinity_checked: bool = False
        self._recycle_convergence_checked: bool = False
        # Recycle-flow / recycle-concentration resolution, owning its own
        # tri-state map-constant caches (see aquakin.plant.recycle).
        self._recycle = RecycleResolver(self)
        # Colored-Jacobian sparsity subsystem, owning the forward / adjoint /
        # steady builder caches and the structural coupling pattern (see
        # aquakin.plant.colored).
        self._colored = ColoredJacobianManager(self)
        # Guard for materialising the PI controllers units' feedback loops need
        # (see aquakin.plant.control_loops); reset by a structure change.
        self._control_loops_materialized: bool = False
        self._structure_settled: bool = False  # see solve_cache.settle_structure
        # Units the plant derived itself (the PI controllers a closed-loop
        # Aeration or a feedback DosingUnit requires). They follow from other
        # units' settings, so a flowsheet spec leaves them out.
        self._derived_units: set[str] = set()
        self._unit_groups: dict[str, _unit_group.PlacedGroup] = {}  # unit_group.py
        # Compiled-solve / kernel memoization -- the jitted forward solves, the
        # PTC steady solves, and the continuation / arclength kernels -- owning
        # one invalidate() so a condition/topology mutator cannot clear one cache
        # and forget another (see aquakin.plant.solve_cache). A structure change
        # drops it with the other structure-derived state (_structure_changed).
        # The ``_jit_cache`` / ``_steady_jit_cache`` properties below are thin
        # views onto it.
        self._solve_cache = SolveCache()

    @property
    def _jit_cache(self) -> dict:
        """The compiled forward-solve cache (owned by :attr:`_solve_cache`)."""
        return self._solve_cache.jit

    @property
    def _steady_jit_cache(self) -> dict:
        """The compiled PTC steady-solve cache (owned by :attr:`_solve_cache`)."""
        return self._solve_cache.steady_jit

    # ----- assembly --------------------------------------------------------

    def add_unit(self, unit: Unit | UnitGroup) -> None:
        """Register a unit.

        Units may be added in any order: the plant computes the RHS evaluation
        order itself by topologically sorting the connection graph at solve time
        (recycles are the graph back-edges, detected automatically -- you do not
        have to add a downstream unit before its upstream consumer). The add
        order is used only as a deterministic tie-break for the sort and to order
        the per-model parameter blocks. A :class:`~aquakin.plant.units.UnitGroup`
        (an activated-sludge tank) adds its member units and their wiring.
        """
        if isinstance(unit, UnitGroup):
            return _unit_group.add_unit_group(self, unit)
        if unit.name in self.units:
            raise ValueError(f"Unit '{unit.name}' already added")
        self._check_unit_name(unit)
        self.units[unit.name] = unit
        self._insertion_order.append(unit.name)
        # Seed the evaluation order with the insertion order so it is non-empty
        # before the first solve (helpers that just enumerate units read it);
        # _finalize_topology() reorders it into a valid topological order.
        self._unit_order.append(unit.name)
        self._structure_changed()

    _structure_changed = structure_changed
    _settle_structure = settle_structure

    def _check_unit_name(self, unit) -> None:
        """Refuse a unit name or port name the plant's addressing cannot read.

        Endpoints are ``"unit.port"`` and parameters ``"<model>.<param>"`` /
        ``"<unit>.<setpoint>"``, so a dot (or whitespace, or ``->``) in a name
        makes an endpoint ambiguous, and a unit named like one of the plant's
        models would share its parameter keys (``"asm1.muH"`` could then name a
        splitter's flow setpoint instead of the kinetic rate).
        """
        check_name("unit", unit.name)
        for port in [*unit.input_ports, *unit.output_ports]:
            check_name(f"port of unit '{unit.name}': port", port)
        check_port_names(unit)
        model = unit_model(unit)
        if model is not None:
            check_name("model", model.name)
        if unit.name in self.influents or unit.name in self._unit_groups:
            raise WiringError(f"unit name '{unit.name}' is the name of an influent or a tank")
        if unit.name in self.named_streams:
            raise WiringError(f"unit name '{unit.name}' is already the name of a stream")
        models = {
            net.name for u in [*self.units.values(), unit] if (net := unit_model(u)) is not None
        }
        if unit.name in models:
            raise WiringError(
                f"unit name '{unit.name}' is the name of a model in this plant; parameter "
                f"names '<model>.<param>' and '<unit>.<setpoint>' would collide. Rename the unit."
            )
        if model is not None and model.name in self.units:
            raise WiringError(
                f"unit '{unit.name}' uses model '{model.name}', which is also a unit name in this "
                f"plant; parameter names would collide. Rename that unit."
            )

    def add_influent(
        self,
        name: str,
        series: InfluentSeries,
        to: str | None = None,
        *,
        translator: StateTranslator | None = None,
    ) -> None:
        """Register an external time-varying influent stream, optionally wiring it.

        Parameters
        ----------
        name : str
            Identifier for this influent (used in stream keys and error
            messages).
        series : InfluentSeries
            The time-varying influent data.
        to : str, optional
            Destination endpoint to feed this influent into, as ``"unit.port"``
            (or bare ``"unit"`` to use the unit's sole input port). When given,
            the connection is made here, so no separate :meth:`connect` call is
            needed. The destination unit must already be added. When omitted it
            defaults to the plant's :attr:`influent_endpoint` (set by the
            builders, so ``plant.add_influent("feed", series)`` wires to the
            canonical front without hard-coding a port); if that is also unset
            the influent is registered but inert -- influents are not valid
            :meth:`connect` sources, so wiring happens here.
        translator : StateTranslator, optional
            Translator for the influent -> unit connection. Defaults to identity
            when the influent and destination share a model.
        """
        check_name("influent", name)
        if name in self.units:
            raise WiringError(f"influent name '{name}' is already the name of a unit")
        if name in self.named_streams:
            raise WiringError(f"influent name '{name}' is already the name of a stream")
        if name in self.influents:
            raise ValueError(f"Influent '{name}' already added")
        to = self.influent_endpoint if to is None else to
        if to is not None:  # refused before anything is registered
            to_unit, to_port = self._parse_endpoint(to, role="destination")
            refuse_second_feed(self, to_unit, to_port)
        self._influents_added[name] = series
        self.influents[name] = series.in_time_unit(self._declared_time_unit)
        if to is not None:
            translator = self._default_translator(
                series.model,
                to_unit,
                translator,
                f"influent '{name}'",
                f"{to_unit}.{to_port}",
            )
            self.connections.append(
                Connection(
                    from_unit=None,
                    from_port=name,
                    to_unit=to_unit,
                    to_port=to_port,
                    translator=translator,
                    initial_value=None,
                )
            )
        self._structure_changed()

    def set_temperature(self, celsius: float, *, units: Iterable[str] | None = None) -> Plant:
        """Set the operating temperature of the reactors, in **degrees Celsius**.

        Converts to Kelvin and writes the static ``T`` condition of every
        temperature-bearing reactor. A reactor runs its kinetics -- including the
        Arrhenius ``temperature_corrections`` -- at the first of:

        1. its own temperature state, under
           :class:`~aquakin.plant.temperature.HeatBalanceTemperature` (the static
           ``T`` written here only seeds that state's initial value, and the
           state stays there while no inflow carries a temperature);
        2. the flow-weighted temperature of its inlets, when any inflow carries
           one (an influent built with ``T=``), under the default
           :class:`~aquakin.plant.temperature.AlgebraicTemperature`;
        3. the static ``T`` condition written here.

        So the new temperature reaches the kinetics of a re-solve only for a
        reactor whose inflow carries no temperature; where it does, the inlet
        temperature wins and this call changes nothing. An
        :class:`~aquakin.plant.sbr.SBRUnit` is the exception: it always runs at
        its static ``T``, so this call reaches it whatever its inflow carries.
        (For a model whose
        corrections are referenced to the temperature set, the correction is
        unity and the run reproduces the calibrated operating point.)

        By default it targets the activated-sludge reactors (the units exposing
        :meth:`CSTRUnit.set_temperature` with a ``T`` condition) and **leaves a
        fixed-temperature unit like the heated anaerobic digester untouched** --
        the digester is a separate ADM1 unit without that method. Pass ``units``
        to target a specific set by name.

        Parameters
        ----------
        celsius : float
            Operating temperature in °C (converted to Kelvin internally; the
            ASM/ADM condition fields are Kelvin).
        units : iterable of str, optional
            Unit names to set. Defaults to every reactor that supports it.

        Returns
        -------
        Plant
            ``self`` (so calls can be chained after ``build_*``).

        Raises
        ------
        UnknownUnitError
            If a name in ``units`` is not a unit of this plant.
        WiringError
            If a named unit does not support a temperature (e.g. a separator).
        """
        kelvin = float(celsius) + ZERO_CELSIUS
        targets: list[TemperatureSettable] = []
        if units is None:
            targets = [
                u
                for u in self.units.values()
                if isinstance(u, TemperatureSettable)
                and "T" in getattr(u.model, "conditions_required", ())
            ]
        else:
            for name in units:
                if name not in self.units:
                    raise UnknownUnitError(f"Unknown unit '{name}'.")
                unit = self.units[name]
                if not isinstance(unit, TemperatureSettable):
                    raise WiringError(f"Unit '{name}' does not support set_temperature.")
                targets.append(unit)
        for unit in targets:
            unit.set_temperature(kelvin)
        # The compiled solves bake in the (now-changed) condition values, so they
        # must be recompiled on the next solve. The colored-Jacobian pattern is a
        # structural property of the (unchanged) state layout, so it stays valid.
        self._solve_cache.invalidate()
        return self

    def set_temperature_model(self, model: TemperatureModel) -> Plant:
        """Select how reactor temperature is handled (see :mod:`aquakin.plant.temperature`).

        Pass :class:`~aquakin.plant.temperature.HeatBalanceTemperature` to give
        each finite-volume liquid unit a dynamic temperature state (a first-order
        heat balance), or the default
        :class:`~aquakin.plant.temperature.AlgebraicTemperature` for the
        instantaneous flow-weighted behaviour. Changes the flat state-vector
        length (an appended temperature block), so it clears the compiled-solve
        cache; rebuild ``y0`` (e.g. via ``bsm2_warm_start``) after calling it.
        Returns ``self`` for chaining.
        """
        self.temperature_model = model
        # The temperature model is part of the plant's structure: it changes the
        # flat state length (an appended temperature block), so the compiled
        # solves and the colored-Jacobian builders are stale, and whether the
        # recycle temperature map is state-invariant (heat balance: yes;
        # algebraic: not in general), so the recycle verdicts are stale too.
        self._structure_changed()
        return self

    def connect(
        self,
        source: str,
        dest: str,
        *,
        translator: StateTranslator | None = None,
        initial_value: Stream | None = None,
    ) -> None:
        """Wire a stream from one unit's output to another unit's input.

        Both endpoints are ``"unit.port"`` strings, read as ``source -> dest``.
        The port may be omitted (bare ``"unit"``) when the unit has exactly one
        port for that role -- a single output (source) or single input (dest) --
        so only multi-port units like mixers and splitters need an explicit
        port. To feed an external influent, use
        :meth:`add_influent` with ``to=...`` rather than :meth:`connect`.

        Parameters
        ----------
        source : str
            Source endpoint, ``"unit.port"`` or bare ``"unit"`` for the unit's
            sole output port.
        dest : str
            Destination endpoint, ``"unit.port"`` or bare ``"unit"`` for the
            unit's sole input port.
        translator : StateTranslator, optional
            State translator to apply as the stream crosses the connection.
            Defaults to :class:`IdentityTranslator` when source and destination
            share a model; required when they differ.
        initial_value : Stream, optional
            Seed for the stream's first RHS pass on a *recycle* edge. Recycles
            are detected automatically as the back-edges of the connection graph
            (you do not mark them, and the units may be added in any order); a
            recycle with no ``initial_value`` is auto-seeded with a zero-flow
            stream of the source model. Pass it only to override that with a
            non-zero warm start (e.g. a temperature-carrying seed to ignite
            temperature propagation around the loop on the first pass). Ignored
            for feed-forward edges. Both endpoints must already be added.

        Examples
        --------
        >>> plant.connect("tank1", "tank2")                 # sole ports inferred
        >>> plant.connect("tank5_split.to_clarifier", "clarifier")
        >>> plant.connect("split.recycle", "mix.recycle")   # recycle: auto-detected
        """
        src_unit, src_port = self._parse_endpoint(source, role="source")
        dst_unit, dst_port = self._parse_endpoint(dest, role="destination")
        translator = self._default_translator(
            self._unit_model(src_unit),
            dst_unit,
            translator,
            f"{src_unit}.{src_port}",
            f"{dst_unit}.{dst_port}",
        )
        refuse_second_feed(self, dst_unit, dst_port)
        refuse_fan_out(self, src_unit, src_port, dst_unit)
        self.connections.append(
            Connection(
                from_unit=src_unit,
                from_port=src_port,
                to_unit=dst_unit,
                to_port=dst_port,
                translator=translator,
                initial_value=initial_value,
            )
        )
        self._structure_changed()

    def check(self, *, raise_on_error: bool = False) -> PlantCheck:
        """Validate the plant before solving: wiring and declared units.

        Every unit input port must be fed by exactly one stream (an influent or
        another unit's output), and every outlet feeds at most one material inlet
        (:mod:`aquakin.plant.wiring`; :meth:`connect` refuses either); an **unfed** input port has no source, so the RHS
        sweep cannot resolve it and the solve fails. Output ports consumed by no
        connection are reported too, but as information -- a terminal stream that
        leaves the plant (final effluent, wasted sludge, disposal cake, biogas)
        is legitimately unconsumed. The findings of :meth:`check_units` are
        included as well: its errors count as errors here, its warnings do not.

        Parameters
        ----------
        raise_on_error : bool, optional
            If True, raise ``ValueError`` when any input port is unfed, or
            :class:`UnitsError` (a ``ValueError``) when the unit audit finds an
            error, instead of only reporting it. Default False.

        Returns
        -------
        PlantCheck
            ``unfed_ports`` (errors), ``dangling_outputs`` (info), ``recycles``
            (the detected back-edges), ``unit_issues`` (the unit audit), with
            ``.ok`` (no unfed port and no unit error) and ``.summary()``.
        """
        self._finalize_topology()
        fed = {(c.to_unit, c.to_port) for c in self.connections}
        consumed = {(c.from_unit, c.from_port) for c in self.connections if c.from_unit is not None}
        unfed, dangling = [], []
        for name in self._insertion_order:
            unit = self.units[name]
            for port in unit.input_ports:
                if (name, port) not in fed:
                    unfed.append(f"{name}.{port}")
            for port in unit.output_ports:
                if (name, port) not in consumed:
                    dangling.append(f"{name}.{port}")
        result = PlantCheck(
            unfed_ports=unfed,
            dangling_outputs=dangling,
            recycles=[f"{u}.{p}" for (u, p) in self._recycle_keys],
            unit_issues=self.check_units().issues,
            wiring_errors=wiring_errors(self),
        )
        if raise_on_error and unfed:
            raise ValueError(
                f"Plant '{self.name}' has unfed input ports (no stream wired "
                f"in): {unfed}. Wire them with connect()/add_influent() before "
                f"solving."
            )
        if raise_on_error and result.unit_errors:
            raise UnitsError(
                f"Plant '{self.name}' has inconsistent units:\n"
                + "\n".join(f"  {i}" for i in result.unit_errors)
            )
        return result

    def check_units(self, *, include_models: bool = True) -> PlantUnitsReport:
        """Audit the plant's declared units for consistency, before solving.

        The plant integrates every unit against one clock (:attr:`time_unit`),
        converting each model's rates, each influent's times and flows and the
        unit operations' built-in time constants to it, but it passes stream
        concentrations between units unconverted, so a concentration mismatch
        is silent. This compares the units the plant's parts *declare*:

        - on a plant created without ``time_unit`` (deprecated), every kinetic
          model's time unit (:attr:`CompiledModel.time_unit`), which must
          agree, and a warning for a model whose time unit cannot be inferred;
        - species whose concentration basis a unit's constants fix (e.g. a
          settler's ``g/m3`` settling parameters) against the model's units;
        - each model's own rate-expression check
          (:meth:`CompiledModel.check_units`), as warnings.

        Comparisons are scale-aware (``mg/L`` matches ``g/m3``; ``kg/m3`` does
        not). Blank or unparseable units are skipped. Models that disagree on a
        plant without ``time_unit`` also make :meth:`solve` raise
        :class:`UnitsError`; everything else here is reported, not raised.
        :meth:`check` includes this report.

        Parameters
        ----------
        include_models : bool, default True
            Also report each model's rate-expression findings as warnings.
            Each model gets the full check, at the defaults of
            :meth:`CompiledModel.check_units` (root and stoichiometry checks
            on, acknowledged findings left out): a plant audit runs every
            check, and a model's ``units_acknowledged:`` entries are how to
            silence a finding. For its other options, call
            ``model.check_units(...)`` on the model itself.

        Returns
        -------
        PlantUnitsReport
            ``errors`` / ``warnings`` lists of :class:`PlantUnitIssue`, ``ok``,
            the plant ``time_unit`` and a ``summary()``.

        Examples
        --------
        >>> plant = build_bsm2()
        >>> print(plant.check_units().summary())
        Plant units: OK (time unit: d)
        """
        return check_plant_units(self, include_models=include_models)

    def _parse_endpoint(self, spec: str, *, role: str) -> tuple[str, str]:
        """Resolve a ``"unit.port"`` / ``"unit"`` endpoint string to ``(unit, port)``.

        ``role`` is ``"source"`` (resolves against the unit's output ports) or
        ``"destination"`` (input ports). A bare unit infers its sole port for
        that role; an unknown unit, an unknown port, or an ambiguous bare unit
        (more than one port for the role) raises a clear error.
        """
        unit_name, _, port = _unit_group.member_endpoint(self, spec, role).partition(".")
        if unit_name not in self.units:
            if unit_name in self.influents:
                raise WiringError(
                    f"'{unit_name}' is an influent, not a unit; wire it with "
                    f"add_influent('{unit_name}', series, to=...), not connect()."
                )
            raise UnknownUnitError(f"Unknown unit '{unit_name}' in endpoint '{spec}'.")
        ports = (
            self.units[unit_name].output_ports
            if role == "source"
            else self.units[unit_name].input_ports
        )
        if port:
            if port not in ports:
                raise UnknownPortError(
                    f"Unit '{unit_name}' has no {role} port '{port}'; available: {list(ports)}."
                )
            return unit_name, port
        if len(ports) != 1:
            raise WiringError(
                f"Endpoint '{spec}' omits the port, but unit '{unit_name}' has "
                f"{len(ports)} {role} ports {list(ports)}; name one explicitly "
                f"as '{unit_name}.<port>'."
            )
        return unit_name, ports[0]

    def _default_translator(
        self, source_model, dest_unit, translator, src_label, dst_label
    ) -> StateTranslator:
        """Return ``translator`` if given, else the default for the endpoints.

        The default is :class:`IdentityTranslator` when the source and
        destination share a model, and a :class:`UnitScalingTranslator` when
        their models list the same species in the same order but declare some
        of them in different units. Any other cross-model connection with no
        explicit translator is an error.
        """
        if translator is not None:
            self._check_translator_endpoints(
                translator,
                source_model,
                unit_model(self.units[dest_unit]),
                src_label,
                dst_label,
            )
            return translator
        target_model = self._unit_model(dest_unit)
        if source_model is target_model:
            return IdentityTranslator(target_model)
        if _same_species_other_units(source_model, target_model):
            try:
                return UnitScalingTranslator(source_model, target_model)
            except ValueError as exc:
                raise WiringError(
                    f"Connection {src_label} -> {dst_label}: models "
                    f"'{getattr(source_model, 'name', '?')}' and "
                    f"'{getattr(target_model, 'name', '?')}' list the same species "
                    f"in different units that cannot be converted ({exc}); supply "
                    f"an explicit translator."
                ) from None
        # Two *different* model objects. Distinguish the common mistake -- two
        # separate instances of the same model (e.g. calling bsm2_asm1_model()
        # twice, so the plant and the influent carry different temperature
        # corrections / parameters) -- from a genuine cross-model connection.
        same_model = getattr(source_model, "name", object()) == getattr(
            target_model, "name", None
        ) and getattr(source_model, "species", object()) == getattr(target_model, "species", None)
        if same_model:
            raise ValueError(
                f"Connection {src_label} -> {dst_label}: the two endpoints use "
                f"different *instances* of the same model "
                f"('{getattr(source_model, 'name', '?')}'). Build the model "
                f"once and pass that same object to both the plant and the "
                f"influent, so their parameters and temperature corrections "
                f"match -- two instances are silently inconsistent. (If they are "
                f"genuinely different models, pass an explicit translator=.)"
            )
        raise ValueError(
            f"Connection {src_label} -> {dst_label} crosses models "
            f"('{getattr(source_model, 'name', '?')}' -> "
            f"'{getattr(target_model, 'name', '?')}'); supply an explicit "
            f"translator."
        )

    @staticmethod
    def _check_translator_endpoints(
        translator, source_model, target_model, src_label, dst_label
    ) -> None:
        """Reject an explicit translator built for different models than the
        ones it connects. A translator reads and writes species by index and
        converts from the units its models declare, so a source or target model
        with a different species list, or with a species declared in other
        units, silently scrambles or rescales the stream. A different *instance*
        with the same species and units is accepted."""
        for side, declared, actual in (
            ("source", getattr(translator, "source_model", None), source_model),
            ("target", getattr(translator, "target_model", None), target_model),
        ):
            if declared is None or actual is None or declared is actual:
                continue
            if list(declared.species) != list(actual.species):
                raise WiringError(
                    f"Connection {src_label} -> {dst_label}: the translator's "
                    f"{side} model is '{declared.name}', but the {side} of this "
                    f"connection uses model '{actual.name}' with a different "
                    f"species list. Build the translator with the models it "
                    f"connects."
                )
            for species in actual.species:
                built = declared.species_units.get(species, "")
                used = actual.species_units.get(species, "")
                if units_match(built, used) is False:
                    raise WiringError(
                        f"Connection {src_label} -> {dst_label}: the translator "
                        f"was built for a {side} model declaring '{species}' in "
                        f"'{built}', but the {side} of this connection declares "
                        f"it in '{used}'. Build the translator with the models it "
                        f"connects."
                    )

    def _finalize_topology(self) -> None:
        """Compute the RHS evaluation order and the recycle (back-edge) set.

        Topologically sorts the feed-forward connection graph so units can be
        added in any order. A connection carrying an explicit ``initial_value``
        is treated as a declared recycle and cut first (so its seed sits on the
        cut edge); any cycle remaining in the rest is broken deterministically --
        Kahn's algorithm with an insertion-order tie-break, and when it stalls
        the earliest-added remaining unit has its still-active incoming edges cut
        (those become auto-detected recycles, zero-flow seeded). Sets
        :attr:`_unit_order`, :attr:`_recycle_keys`, :attr:`_recycle_conns` and the
        zero-flow :attr:`_recycle_seeds`. Deterministic, so the state/parameter
        layouts are stable, and for a plant whose units were already added in a
        valid evaluation order it reproduces that order and recycle set exactly.
        """
        units = self._insertion_order
        pos = {u: i for i, u in enumerate(units)}
        # Each edge between units, with its source unit's name.
        unit_conns = [(c.from_unit, c) for c in self.connections if c.from_unit is not None]
        forced_ids = {id(c) for _src, c in unit_conns if c.initial_value is not None}

        incoming = {u: [] for u in units}
        succ = {u: [] for u in units}
        for src, c in unit_conns:
            if id(c) not in forced_ids:
                incoming[c.to_unit].append(c)
                succ[src].append(c)
        indeg = {u: len(incoming[u]) for u in units}

        remaining = set(units)
        cut_ids: set[int] = set()
        order: list[str] = []
        while remaining:
            ready = sorted((u for u in remaining if indeg[u] == 0), key=pos.__getitem__)
            if not ready:
                # Cycle: break it at the earliest-added remaining unit by cutting
                # its still-active incoming edges (sources not yet emitted).
                node = min(remaining, key=pos.__getitem__)
                for c in incoming[node]:
                    if c.from_unit in remaining and id(c) not in cut_ids:
                        cut_ids.add(id(c))
                        indeg[node] -= 1
                ready = [node]
            node = ready[0]
            order.append(node)
            remaining.discard(node)
            for c in succ[node]:
                if id(c) not in cut_ids and c.to_unit in remaining:
                    indeg[c.to_unit] -= 1

        self._unit_order = order
        forced = [(src, c) for src, c in unit_conns if id(c) in forced_ids]
        auto_cut = [(src, c) for src, c in unit_conns if id(c) in cut_ids]
        self._recycle_conns = [c for _src, c in forced + auto_cut]
        self._recycle_keys = [(src, c.from_port) for src, c in forced + auto_cut]
        self._recycle_seeds = {}
        for src, c in auto_cut:
            net = stream_model(self.units[src], src, "seed its recycle stream")
            self._recycle_seeds[(src, c.from_port)] = Stream(
                Q=jnp.asarray(0.0), C=net.default_concentrations(), model=net
            )

    def _unit_model(self, unit_name: str) -> CompiledModel:
        return stream_model(self.units[unit_name], unit_name, "infer a translator default")

    # ----- layout ----------------------------------------------------------

    def _build_state_layout(self) -> None:
        """Assign each unit a contiguous slice of the flat state vector.

        First topologically sorts the units (:meth:`_finalize_topology`, which
        also derives the recycle set), then assigns the state slices in that
        evaluation order and (re)builds the input-adjacency cache. All depend
        only on the wiring, fixed by the time the plant is solved -- the single
        topology-setup entry point that :meth:`solve` and every direct-RHS caller
        invoke first.
        """
        self._materialize_control_loops()
        self._finalize_topology()
        self._resolve_time_unit()
        check_settings(self)  # a unit or influent edited in place drops the programs
        layout: dict[str, tuple[int, int]] = {}
        cursor = 0
        for name in self._unit_order:
            size = self.units[name].state_size
            layout[name] = (cursor, size)
            cursor += size
        self._state_layout = layout
        # Append the temperature-state block at the tail (the FlowSetpoint
        # parameter-block pattern, but for state): every per-unit slice above
        # keeps its index, so warm-starts and states_by_unit are unaffected.
        self._temperature_units = self.temperature_model.tracked_units(self)
        # The heat balance reads each tracked unit's volume per call (it can be a
        # parameter); refuse a unit without one here, at layout, by name.
        for n in self._temperature_units:
            unit_as(self.units, n, FixedVolumeUnit)
        temp_size = self.temperature_model.state_size(self)
        self._temperature_block = (cursor, temp_size)
        cursor += temp_size
        self._total_state_size = cursor
        self._build_connection_index()
        validate_control_signals(self.units)
        check_sensed_inputs(self.units, self._inputs_by_unit)
        self._signal_order = order_signal_producers(self.units, self._unit_order)

    def _resolve_time_unit(self) -> None:
        """Put every part of the plant on its clock (:attr:`time_unit`).

        Tells each :class:`~aquakin.plant.units.PlantTimeUnitAware` unit the
        time unit (a kinetic unit scales its model's rates to it; the UV reactor,
        primary clarifier and Takács settler convert their built-in constants)
        and expresses each influent's times and flows in it. Without a declared
        ``time_unit`` the models' common unit is used, with a ``FutureWarning``;
        models that disagree then raise :class:`UnitsError`. The work depends
        only on the models, units and influents present, so it is redone only
        when they change.
        """
        key = (
            self._declared_time_unit,
            tuple(id(net) for net in self._ordered_models()),
            tuple(self._insertion_order),
            tuple((n, id(s)) for n, s in self._influents_added.items()),
        )
        if self._time_unit_key == key:
            return
        if self._declared_time_unit is None:
            errors = time_unit_errors(self)
            if errors:
                raise UnitsError(
                    f"Plant '{self.name}' cannot be solved: "
                    + " ".join(i.detail for i in errors)
                    + " See plant.check_units() for the full report."
                )
            if not self._time_unit_warned and self._ordered_models():
                inferred = self.time_unit
                hint = (
                    f"its models' time unit '{inferred}' is used"
                    if inferred is not None
                    else "no time unit could be inferred from its models"
                )
                warnings.warn(
                    f"Plant '{self.name}' was created without time_unit, so "
                    f"{hint}. Pass it explicitly, e.g. Plant('{self.name}', "
                    f"time_unit='{inferred or 'd'}'); time_unit will be required "
                    "in a future release.",
                    FutureWarning,
                    stacklevel=4,
                )
                self._time_unit_warned = True
        time_unit = self.time_unit
        for name in self._insertion_order:
            unit = self.units[name]
            if isinstance(unit, PlantTimeUnitAware):
                unit.set_time_unit(time_unit)
        for name, series in self._influents_added.items():
            self.influents[name] = series.in_time_unit(time_unit)
        self._solve_cache.invalidate(keep_shared=True)  # the same for every plant of a spec
        self._time_unit_key = key

    def _build_connection_index(self) -> None:
        """Group connections by destination unit for the RHS hot paths.

        ``_inputs_by_unit`` lets :meth:`_collect_inputs` and :meth:`_resolve_flows`
        look up a unit's incoming edges in O(in-degree) instead of re-scanning all
        connections (the scan ran ``recycle_passes x n_units`` times per stream
        sweep plus once per unit in the derivative pass). The recycle set is
        computed separately by :meth:`_finalize_topology`.
        """
        inputs_by_unit: dict[str, list[Connection]] = {name: [] for name in self._unit_order}
        for conn in self.connections:
            inputs_by_unit.setdefault(conn.to_unit, []).append(conn)
            # A pH-feedback translator on the source side (needs_src_pH, e.g.
            # ADM->ASM) reads the source unit's state-derived pH. An external
            # influent has no source unit (from_unit is None) and no state, so the
            # feedback would silently fall back to the fixed pH_adm. Not reachable
            # in shipped plants (the digester is always a real source unit); warn
            # if it is ever wired that way rather than failing silently.
            if conn.from_unit is None and getattr(conn.translator, "needs_src_pH", False):
                warnings.warn(
                    f"Translator on the influent edge into '{conn.to_unit}."
                    f"{conn.to_port}' declares needs_src_pH but has no source "
                    f"unit (it is fed by an external influent), so its pH "
                    f"feedback falls back to the fixed pH_adm. Feed it from the "
                    f"pH-bearing unit (e.g. the digester) for state-derived pH.",
                    stacklevel=2,
                )
        self._inputs_by_unit = inputs_by_unit

    def _ordered_models(self) -> list[CompiledModel]:
        """The distinct kinetic models, in first-appearance order.

        Deduplicated by object **identity** (two units sharing the same
        compiled model see one block). Parameter blocks are keyed by
        ``model.name``, so two *distinct* models sharing a name would
        collide; reject that here rather than silently mis-slice the
        parameter vector. This is the single source of truth for both
        :meth:`_build_parameter_layout` and :meth:`default_parameters`, so the
        layout and the default vector can never disagree.
        """
        seen: list[CompiledModel] = []
        for name in self._insertion_order:
            net = unit_model(self.units[name])
            if net is None:
                continue
            if any(s is net for s in seen):
                continue
            if any(s.name == net.name for s in seen):
                raise ValueError(
                    f"Two distinct models share the name '{net.name}'. "
                    f"Parameter blocks are keyed by model name, so names "
                    f"must be unique across the plant's models."
                )
            seen.append(net)
        return seen

    @property
    def time_unit(self) -> str | None:
        """The plant's clock, or ``None``.

        ``t_span`` / ``t_eval`` passed to :meth:`solve` are in this unit (unless
        a ``time_unit=`` override is given), and flows are in m3 per this unit.
        It is the ``time_unit`` the plant was created with -- ``"d"`` for the
        BSM-family builders. A plant created without one (deprecated) uses the
        unit shared by every kinetic model's rate constants
        (:attr:`CompiledModel.time_unit`), and is ``None`` when it has no
        kinetic model or its models disagree on (or do not declare) one -- in
        which case a ``time_unit=`` conversion in :meth:`solve` cannot be
        applied.
        """
        if self._declared_time_unit is not None:
            return self._declared_time_unit
        units = {net.time_unit for net in self._ordered_models()}
        if len(units) == 1:
            return next(iter(units))
        return None

    def _build_parameter_layout(self) -> ParameterLayout:
        """Concatenate kinetic-parameter vectors for every distinct model.

        Each model contributes one block, in the order models first
        appear via the unit-list iteration.
        """
        self._settle_structure()
        blocks: dict[str, tuple[int, int]] = {}
        cursor = 0
        net_index: dict[str, int] = {}
        for i, net in enumerate(self._ordered_models()):
            blocks[net.name] = (cursor, net.n_params)
            net_index[net.name] = i
            cursor += net.n_params

        # Operating-parameter blocks: one per unit (then influent) with
        # parameters, appended after the kinetic blocks (so kinetic indices are
        # unchanged). Each owner's defaults seed these slots; a unit reads the
        # live values from the tail of its ``params_unit`` slice.
        flow_blocks: dict[str, tuple[int, int]] = {}
        for name, owner in self._parameter_owners().items():
            defaults = self._unit_flow_defaults(owner)
            if defaults:
                flow_blocks[name] = (cursor, len(defaults))
                cursor += len(defaults)

        self._model_param_index = net_index
        self._parameter_layout = ParameterLayout(
            model_param_blocks=blocks,
            unit_flow_blocks=flow_blocks,
            total_size=cursor,
        )
        return self._parameter_layout

    _parameter_owners = parameter_owners

    @staticmethod
    def _unit_flow_defaults(unit) -> list[float]:
        """A flow-bearing unit's ordered setpoint defaults (``[]`` otherwise)."""
        return list(unit.flow_param_defaults()) if isinstance(unit, FlowParameterized) else []

    def _kinetic_param_size(self) -> int:
        """Total length of the kinetic (model) parameter blocks."""
        layout = self._parameter_layout
        return sum(size for _, size in layout.model_param_blocks.values())

    def _coerce_params(self, params: jnp.ndarray) -> jnp.ndarray:
        """Accept a full parameter vector, or a kinetic-only one (padded).

        The full vector is ``[kinetic models | flow setpoints]``. A vector of
        only the kinetic length -- e.g. one built by concatenating the model
        defaults, the convention before flow setpoints became parameters -- is
        padded with the default flow setpoints, so existing parameter vectors
        keep working unchanged.
        """
        self._build_parameter_layout()
        params = jnp.asarray(params)
        total = self._parameter_layout.total_size
        kinetic = self._kinetic_param_size()
        if params.shape == (total,):
            return params
        if params.shape == (kinetic,) and total > kinetic:
            flow_defaults = self.default_parameters()[kinetic:]
            return jnp.concatenate([params, flow_defaults])
        raise ValueError(
            f"params has shape {params.shape}, expected ({total},) "
            f"(or the kinetic-only ({kinetic},), padded with flow setpoints)."
        )

    def default_parameters(self) -> jnp.ndarray:
        """Default parameters: kinetic models (with a builder's overrides), flow setpoints.

        Evaluated eagerly, so it is a constant inside a ``jax.jit`` trace (a traced
        default would route a forward solve to the differentiated path).
        """
        self._settle_structure()
        blocks = [np.asarray(net.default_parameters()) for net in self._ordered_models()]
        blocks += [self._unit_flow_defaults(o) for o in self._parameter_owners().values()]
        vector = np.concatenate([np.zeros((0,)), *blocks]).astype(float)
        for name, value in self._parameter_defaults.items():
            vector[self._plant_param_index()[name]] = value
        with jax.ensure_compile_time_eval():
            return jnp.asarray(vector)

    def _plant_param_index(self) -> dict[str, int]:
        """Map ``"<model>.<param>"`` -> index in the flat plant parameter vector.

        Built from the per-model parameter blocks (:attr:`model_param_blocks`)
        and each model's own ``param_index``. The key prefixes a model's
        namespaced parameter name with the model name, so the same flat vector
        the integrator uses gets a friendly by-name address.
        """
        self._build_parameter_layout()
        blocks = self._parameter_layout.model_param_blocks
        index: dict[str, int] = {}
        for net in self._ordered_models():
            start, _ = blocks[net.name]
            for pname, local in net.param_index.items():
                index[f"{net.name}.{pname}"] = start + local
        # Flow setpoints are addressed ``"<unit>.<setpoint>"`` (e.g.
        # ``"underflow_split.ras"``), the differentiable design-variable knobs.
        owners = self._parameter_owners()
        for name, (fstart, _) in self._parameter_layout.unit_flow_blocks.items():
            local_names = owners[name].flow_param_local_names()
            for j, local_name in enumerate(local_names):
                key = f"{name}.{local_name}"
                if key in index:
                    raise WiringError(
                        f"plant parameter name '{key}' is both a model parameter and a flow "
                        f"setpoint; rename unit '{name}' so it differs from every model name"
                    )
                index[key] = fstart + j
        return index

    def parameter_names(self) -> list[str]:
        """The plant's calibratable parameter names, ``"<model>.<param>"``.

        Each kinetic model contributes its (namespaced) parameter names
        prefixed by the model name -- e.g. ``"asm1.muH"`` or
        ``"adm1.k_hyd_ch"`` -- which are the keys accepted by
        :meth:`parameter_values` / :meth:`parameter_index`.
        """
        return list(self._plant_param_index())

    def parameter_index(self, name: str) -> int:
        """Flat index of ``name`` (``"<model>.<param>"``) in the parameter vector.

        The companion to :meth:`parameter_values` for code that needs the
        *position* rather than a new vector -- e.g. ``jax.grad`` with respect to
        one parameter, which can't go through :meth:`parameter_values` (that
        materialises concrete values) -- without hand-computing the model
        block offset. Raises ``KeyError`` with a close-match hint for an unknown
        name.

        Examples
        --------
        >>> gidx = plant.parameter_index("adm1.k_m_ac")
        >>> grad = jax.grad(lambda th: f(params.at[gidx].set(th)))(theta0)
        """
        index = self._plant_param_index()
        if name not in index:
            suffix = did_you_mean(name, list(index))
            raise KeyError(
                f"Unknown plant parameter '{name}'. Keys are "
                f"'<model>.<param>' (see plant.parameter_names()).{suffix}"
            )
        return index[name]

    def parameter_values(self, overrides: dict | None = None, /) -> jnp.ndarray:
        """Plant parameter vector: the defaults with named entries overridden.

        The plant analogue of ``CompiledModel.parameter_values``. Keys are
        ``"<model>.<param>"`` -- the model name plus the model's own
        (namespaced) parameter name -- so you can bump one rate in a
        multi-model plant (e.g. BSM2's ASM1 water line + ADM1 digester)
        without hunting the block offset and index by hand.

        Parameters
        ----------
        overrides : dict[str, float], optional
            Map of ``"<model>.<param>"`` to a new value. Unknown names raise a
            ``KeyError`` with a close-match hint. ``None`` returns the defaults.

        Returns
        -------
        jnp.ndarray
            The flat parameter vector to pass to :meth:`solve`.

        Examples
        --------
        >>> params = plant.parameter_values({"asm1.muH": 4.0, "adm1.k_hyd": 10.0})
        >>> plant.solve(t_span=(0.0, 200.0), params=params)

        See Also
        --------
        parameter_names : the valid keys.
        """
        base = self.default_parameters()
        if overrides is None:
            return base
        if not isinstance(overrides, dict):
            raise TypeError(
                "overrides must be a dict of '<model>.<param>' -> value; got "
                f"{type(overrides).__name__}."
            )
        if not overrides:
            return base
        index = self._plant_param_index()
        idxs, vals = [], []
        for name, value in overrides.items():
            if name not in index:
                suffix = did_you_mean(name, list(index))
                raise KeyError(
                    f"Unknown plant parameter '{name}'. Keys are "
                    f"'<model>.<param>' (see plant.parameter_names()).{suffix}"
                )
            idxs.append(index[name])
            vals.append(float(value))
        return base.at[jnp.asarray(idxs)].set(jnp.asarray(vals, dtype=base.dtype))

    # ----- introspection: discover unit / port / species names ---------------

    def _unit_or_raise(self, name: str) -> Unit:
        """Return ``self.units[name]`` or a ``KeyError`` with a close-match hint."""
        if name not in self.units:
            suffix = did_you_mean(name, list(self.units))
            raise UnknownUnitError(
                f"Unknown unit '{name}'. Units (see plant.list_units()): "
                f"{self.list_units()}.{suffix}"
            )
        return self.units[name]

    def list_units(self) -> list[str]:
        """The plant's unit names, in the order added.

        Each name keys :attr:`units`, is the ``unit`` part of the ``"unit.port"``
        endpoints :meth:`stream` / :meth:`connect` accept, and is a key of
        :meth:`states_by_unit` / :meth:`PlantSolution.unit_state`. See
        :meth:`list_ports` for the ports and :meth:`list_species` for a kinetic
        unit's species. Available before solving (it is plant structure).
        """
        return list(self._insertion_order)

    def list_ports(self, unit: str | None = None, *, role: str = "output") -> list[str]:
        """The ``"unit.port"`` endpoint strings, for discovering stream args.

        ``role="output"`` (default) returns every unit-*output* endpoint -- the
        strings :meth:`stream` reconstructs and :meth:`connect` reads from as a
        source. ``role="input"`` returns the input endpoints (:meth:`connect`
        destinations). Pass ``unit`` to restrict to one unit. No reading the
        builder source to find a port string.
        """
        if role not in ("output", "input"):
            raise ValueError(f"role must be 'output' or 'input'; got {role!r}.")
        names = [unit] if unit is not None else list(self._insertion_order)
        out: list[str] = []
        for name in names:
            u = self._unit_or_raise(name)
            ports = u.output_ports if role == "output" else u.input_ports
            out.extend(f"{name}.{p}" for p in ports)
        return out

    def activated_sludge_reactors(self, *, require_volume: bool = True) -> list[str]:
        """The activated-sludge reactor units (CSTR / MBR), in plant order.

        Identified as an :class:`~aquakin.plant.cstr.AerationUnit` (a CSTR, MBR
        or IFAS tank) -- the digester and the other volumed units are not.
        ``require_volume`` (the default) additionally requires a fixed volume
        (:class:`~aquakin.plant.units.FixedVolumeUnit`): warm-starts and sizing need
        the volume, whereas the mixing-energy term wants every mechanically
        mixed reactor regardless. The single source of truth behind the
        warm-start / design / evaluation reactor heuristics.
        """
        names = []
        for name in self._unit_order:
            unit = self.units[name]
            if not isinstance(unit, AerationUnit):
                continue
            if require_volume and not isinstance(unit, FixedVolumeUnit):
                continue
            names.append(name)
        return names

    @staticmethod
    def _is_concentration_unit(unit) -> bool:
        """Whether a unit's state leads with its model's concentration vector (so
        it can be indexed by species).

        True for a state that *is* the concentration vector (a CSTR, the
        digester) and for a well-mixed liquid volume declaring
        ``liquid_volume`` (:class:`LiquidVolumeUnit`), whose state is
        ``[C..., one-or-more scalars]`` (the filtered primary clarifier, a
        storage tank, an MBR, an SBR). False for a stateless
        mixer/splitter/ideal-clarifier and for the layered Takacs settler.
        """
        net = unit_model(unit)
        if net is None:
            return False
        if isinstance(unit, LiquidVolumeUnit):
            return True
        return unit.state_size == net.n_species

    def list_species(self, unit: str) -> list[str]:
        """The species names of a concentration-vector unit's model.

        These are the valid names for :meth:`PlantSolution.C_named` and
        :meth:`PlantSolution.to_dataframe` on that unit. Raises ``KeyError`` for
        an unknown unit (with a hint), or for a unit whose state is not a
        concentration vector (a mixer/splitter/clarifier) -- use
        :meth:`stream` to read those as flow streams instead.
        """
        u = self._unit_or_raise(unit)
        if not self._is_concentration_unit(u):
            indexable = [
                n for n in self._insertion_order if self._is_concentration_unit(self.units[n])
            ]
            raise KeyError(
                f"Unit '{unit}' state is not a concentration vector, so it has "
                f"no per-species columns (read it as a stream with "
                f"plant.stream(sol, ...) instead). Concentration units: "
                f"{indexable}."
            )
        return list(stream_model(u, unit, "list its species").species)

    def _params_for_unit(self, unit_name: str, params_full: jnp.ndarray) -> jnp.ndarray:
        """Slice out one unit's parameters: its kinetic model block, then (for
        a flow-bearing unit) its appended flow-setpoint block.

        One RHS step calls this hundreds of times (the flow probe, the
        concentration probe, the output sweep, the signal bus and the dstate
        loop each re-request every unit's slice), always with the *same*
        ``params_full`` object and producing the *same* slice. So the per-unit
        concrete slices are built once per distinct ``params_full`` and memoised:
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
        # CONCRETE ``params_full`` and slices are memoised on ``self`` (the eager
        # forward solve, the results-level stream reconstruction); under a trace the
        # slices are static-index slices that XLA constant-folds and CSE-dedupes
        # anyway, so recomputing them costs nothing and nothing is cached.
        if is_traced(params_full):
            return self._slice_unit_params(unit_name, params_full)
        cache = self.__dict__.get("_params_unit_cache")
        if cache is None or cache[0] is not params_full:
            # Slicing a concrete array closed over by jit still produces tracers.
            unit_params = self._slice_unit_params(unit_name, params_full)
            if is_traced(unit_params):
                return unit_params
            built = {
                name: unit_params
                if name == unit_name
                else self._slice_unit_params(name, params_full)
                for name in self._unit_order
            }
            cache = (params_full, built)
            self._params_unit_cache = cache
        return cache[1][unit_name]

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
            flow = jnp.asarray(
                self._unit_flow_defaults(self.units[unit_name]), dtype=params_full.dtype
            )
        return jnp.concatenate([kinetic, flow])

    def _default_atol(self, y0: jnp.ndarray, atol_factor: float = 1e-6) -> jnp.ndarray:
        """The default per-component ``atol``, scaled off ``y0`` and the unit defaults.

        Shared by :meth:`solve` and :meth:`run_to_steady_state`. It is evaluated
        under ``jax.ensure_compile_time_eval`` so that, inside a ``jax.jit`` /
        ``jax.grad`` trace, a concrete ``y0`` gives a concrete tolerance (the same
        value as the eager call) rather than one staged into the trace; a traced
        ``y0`` still gives a traced tolerance.

        Parameters
        ----------
        y0 : jnp.ndarray
            Flat initial state, shape ``(total_state_size,)``.
        atol_factor : float
            Fraction of each component's typical magnitude used as its floor.

        Returns
        -------
        jnp.ndarray
            Per-component absolute tolerance, shape ``(total_state_size,)``.
        """
        with jax.ensure_compile_time_eval():
            return default_atol(y0, self.initial_state(), atol_factor=atol_factor)

    def initial_state(self, overrides: dict[str, jnp.ndarray] | None = None) -> jnp.ndarray:
        """Concatenated initial state from each unit's ``initial_state()``.

        Parameters
        ----------
        overrides : dict[str, array-like], optional
            Map of unit name to an initial-state vector that replaces that
            unit's own ``initial_state()``. Each vector must have length equal
            to the unit's ``state_size``. Use this to warm-start a plant --
            e.g. seed the activated-sludge reactors with a healthy biomass
            before settling a slow digester -- without reaching into the
            internal state layout::

                warm = asm1.concentrations(XB_H=2244.0, ...)   # (n_species,)
                y0 = plant.initial_state(overrides={t: warm for t in tanks})

        Returns
        -------
        jnp.ndarray
            The flat initial-state vector, shape ``(total_state_size,)``.

        Raises
        ------
        KeyError
            If an override names a unit not in the plant.
        ValueError
            If an override vector length does not match the unit's state size.
        """
        self._build_state_layout()
        if self._total_state_size == 0:
            return jnp.zeros((0,))
        overrides = overrides or {}
        unknown = set(overrides) - set(self.units)
        if unknown:
            raise UnknownUnitError(
                f"initial_state overrides name unknown units {sorted(unknown)}; "
                f"valid units are {sorted(self.units)}."
            )
        pieces: list[jnp.ndarray] = []
        for name in self._unit_order:
            if name in overrides:
                vec = jnp.asarray(overrides[name])
                expected = self.units[name].state_size
                if vec.shape != (expected,):
                    raise ValueError(
                        f"initial_state override for unit '{name}' has shape "
                        f"{vec.shape}, expected ({expected},)."
                    )
                pieces.append(vec)
            else:
                pieces.append(self.units[name].initial_state())
        if self._temperature_block[1]:
            pieces.append(self.temperature_model.initial_state(self))
        return jnp.concatenate(pieces)

    def state_names(self) -> dict[str, tuple[str, ...]]:
        """The name of every state entry, by unit, in the plant's state order.

        Each unit names its own entries (:meth:`Unit.state_names`): species for
        concentrations, short names for anything else. A unit whose temperature
        is a state (a :class:`HeatBalanceTemperature` model) has a ``"T"`` entry
        too, although it sits in the temperature block at the tail of the flat
        vector. Stored states are keyed by these names, so they survive a change
        of unit order or of the state layout.

        Returns
        -------
        dict
            ``{unit_name: (name, ...)}``; stateless units are left out.

        Raises
        ------
        WiringError
            If a unit's names do not match its state size or repeat.
        """
        self._build_state_layout()
        out: dict[str, tuple[str, ...]] = {}
        for name in self._unit_order:
            unit = self.units[name]
            if unit.state_size == 0:
                continue
            names = tuple(unit.state_names())
            if len(names) != unit.state_size or len(set(names)) != len(names):
                raise WiringError(
                    f"unit '{name}' names {len(names)} state entries "
                    f"({len(set(names))} distinct) for a state of size {unit.state_size}"
                )
            out[name] = names
        for name in self._temperature_units:
            out[name] = (*out.get(name, ()), "T")
        return out

    def _named_positions(self) -> dict[str, dict[str, int]]:
        """``{unit: {state name: flat index}}``."""
        names = self.state_names()
        positions: dict[str, dict[str, int]] = {}
        for unit, (start, size) in self._state_layout.items():
            if size:
                positions[unit] = {n: start + i for i, n in enumerate(names[unit][:size])}
        t_start, _ = self._temperature_block
        for i, unit in enumerate(self._temperature_units):
            positions.setdefault(unit, {})["T"] = t_start + i
        return positions

    def named_state(self, state_full) -> dict[str, dict[str, float]]:
        """A flat plant vector as ``{unit: {state name: value}}``.

        The by-name form of a state (an initial state, a solution's
        :attr:`~PlantSolution.final_state`, a fitted ``y0``) for storing it:
        :meth:`state_from_named` reads it back into this plant, or into one
        whose units sit in a different order.

        Parameters
        ----------
        state_full : array-like
            A flat plant vector, shape ``(total_state_size,)``.

        Returns
        -------
        dict
        """
        import numpy as np

        values = np.asarray(state_full, dtype=float)
        positions = self._named_positions()
        if values.shape != (self._total_state_size,):
            raise ValueError(
                f"a plant state has shape ({self._total_state_size},), got {values.shape}"
            )
        return {
            unit: {n: float(values[i]) for n, i in entries.items()}
            for unit, entries in positions.items()
        }

    def state_from_named(self, named: dict, *, base=None) -> jnp.ndarray:
        """A flat plant vector from ``{unit: {state name: value}}``.

        The inverse of :meth:`named_state`. Entries not given keep their value in
        ``base``.

        Parameters
        ----------
        named : dict
            ``{unit: {state name: value}}``; any subset of the plant's entries.
        base : array-like, optional
            The vector to start from (default :meth:`initial_state`).

        Returns
        -------
        jnp.ndarray
            Shape ``(total_state_size,)``.

        Raises
        ------
        UnknownUnitError
            If a unit is not in the plant or has no state.
        KeyError
            If a state name is not one of the unit's.
        """
        import numpy as np

        positions = self._named_positions()
        values = np.array(self.initial_state() if base is None else base, dtype=float)
        for unit, entries in named.items():
            if unit not in positions:
                hint = did_you_mean(unit, list(positions))
                raise UnknownUnitError(f"no unit with a state named '{unit}'.{hint}")
            for n, v in entries.items():
                if n not in positions[unit]:
                    hint = did_you_mean(n, list(positions[unit]))
                    raise KeyError(f"unit '{unit}' has no state entry '{n}'.{hint}")
                values[positions[unit][n]] = float(v)
        return jnp.asarray(values)

    def states_by_unit(self, state_full: jnp.ndarray) -> dict[str, jnp.ndarray]:
        """Split a flat plant vector into a ``{unit_name: sub-vector}`` map.

        The inverse of :meth:`initial_state` with ``overrides``: that assembles
        a flat vector from per-unit pieces, this splits one back apart. Works on
        any flat plant vector in the plant's state layout -- an initial state, a
        solution snapshot (:attr:`PlantSolution.final_state`), or a derivative
        from :meth:`derivative`::

            dig = plant.states_by_unit(sol.final_state)["digester"]
            rate = plant.states_by_unit(plant.derivative(y0))["tank5"]

        Parameters
        ----------
        state_full : jnp.ndarray
            A flat plant vector, shape ``(total_state_size,)``.

        Returns
        -------
        dict
            ``{unit_name: sub-vector}``, each of shape ``(unit.state_size,)`` in
            the unit-addition order.
        """
        self._build_state_layout()
        return self._split_state(jnp.asarray(state_full))

    # ----- RHS -------------------------------------------------------------

    def _split_state(self, state_full: jnp.ndarray) -> dict[str, jnp.ndarray]:
        """Split the flat state vector into a per-unit ``{name: state}`` map.

        The appended temperature-state block (if any) is exposed under the
        reserved :data:`_TEMPERATURE_KEY`, not a real unit name -- ``_unit_order``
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
            states[_TEMPERATURE_KEY] = state_full[tstart : tstart + tsize]
        return states

    def _temperatures_by_unit(self, states: dict[str, jnp.ndarray]) -> dict:
        """Map each tracked unit to its current temperature state value.

        Empty for the default :class:`AlgebraicTemperature` (no tracked units)
        and when the influent carries no temperature (the channel is inactive,
        so overriding an outlet to a number would be inconsistent with the
        all-``None`` temperature field). When non-empty, it drives both the
        outlet-temperature override in :meth:`_sweep_outputs` and the operating
        temperature a reactor reads in its ``rhs``.
        """
        temp_state = states.get(_TEMPERATURE_KEY)
        if temp_state is None or not self._temperature_units:
            return {}
        carries_T = any(getattr(s, "T", None) is not None for s in self.influents.values())
        if not carries_T:
            return {}
        return {name: temp_state[i] for i, name in enumerate(self._temperature_units)}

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
            t, states, params_full, resolved_flows, signals, recycle_map=recycle_map
        )
        all_outputs = self._sweep_outputs(t, states, streams, seeded, params_full, signals=signals)
        return all_outputs, streams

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
        self._build_state_layout()
        self._build_parameter_layout()
        params_full = self.default_parameters() if params is None else self._coerce_params(params)
        states = self._split_state(jnp.asarray(state_full))
        recycle_map, flow_map = self._recycle.cached_maps(jnp.asarray(t), states, params_full)
        all_outputs, _ = self._resolve_streams(
            jnp.asarray(t), states, params_full, recycle_map=recycle_map, flow_map=flow_map
        )
        return all_outputs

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
        materialised into a cache key, so the pass runs uncached.
        """
        key, concrete = _concrete_teval_key(params_full)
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
        recycle_map, flow_map = self._recycle.cached_maps(
            ts[0], self._split_state(states_flat[0]), params_full
        )

        # Reconstruct every (unit, port) output stream at one saved time, keeping
        # only the (Q, C) arrays (the Stream's `model` is a static, non-JAX
        # field). vmap then batches this over all saved times in a single XLA
        # program -- one vectorised sweep instead of a Python loop of per-step
        # sweeps (each a recycle-flow + concentration solve), which dominated
        # the cost of evaluating a long dynamic run.
        def _scalar(stream, name):
            value = stream.scalars.get(name)
            return None if value is None else jnp.asarray(value)

        def _one(t_i, state_row):
            states = self._split_state(state_row)
            outs, _ = self._resolve_streams(
                t_i, states, params_full, recycle_map=recycle_map, flow_map=flow_map
            )
            return {k: (s.Q, s.C, _scalar(s, "T"), _scalar(s, "org")) for k, s in outs.items()}

        swept = jax.vmap(_one)(ts, states_flat)
        result = {k: (Q, C) for k, (Q, C, _, _) in swept.items()}
        temperatures = {k: T for k, (_, _, T, _) in swept.items() if T is not None}
        organisms = {k: org for k, (_, _, _, org) in swept.items() if org is not None}
        if concrete:
            cache[key] = (result, temperatures, organisms)
        return result, temperatures, organisms

    def _cached_streams(self, solution: PlantSolution, params_full):
        """Every output stream's ``(Q, C)`` trajectory (see :meth:`_stream_sweep`)."""
        return self._stream_sweep(solution, params_full)[0]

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
        solution** (see :meth:`_cached_streams`), so a sequence of ``stream``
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
            asks for ``"effluent"`` without knowing the internal port.
        params : jnp.ndarray, optional
            The plant parameters used for the run (defaults to
            :meth:`default_parameters`). Output reconstruction is
            parameter-independent for the shipped units, so the default is
            usually fine.

        Returns
        -------
        StreamSeries
            ``t``, ``Q``, ``C`` (shape ``(n_t, n_species)``), ``model`` and the
            temperature ``T`` (``None`` for a stream that carries none), with a
            ``C_named(species)`` accessor.
        """
        resolved = self.named_streams.get(endpoint)
        if resolved is None and "." not in endpoint and endpoint not in self.units:
            # Looks like a semantic name (no port, not a unit) but isn't
            # registered -> hint at the available ones rather than the bare
            # "Unknown unit" that _parse_endpoint would give.
            suffix = did_you_mean(endpoint, list(self.named_streams))
            raise KeyError(
                f"Unknown stream '{endpoint}'. Semantic names "
                f"(plant.list_streams()): {sorted(self.named_streams)}; or pass "
                f"a 'unit.port' (plant.list_ports()).{suffix}"
            )
        endpoint = resolved if resolved is not None else endpoint
        unit, port = self._parse_endpoint(endpoint, role="source")
        params_full = self.default_parameters() if params is None else self._coerce_params(params)
        streams, temperatures, organisms = self._stream_sweep(solution, params_full)
        Q, C = streams[(unit, port)]
        T = temperatures.get((unit, port))
        org = organisms.get((unit, port))
        model = stream_model(self.units[unit], unit, "label a stream")
        return StreamSeries(t=solution.t, Q=Q, C=C, model=model, org=org, T=T)

    def register_stream(self, name: str, endpoint: str) -> Plant:
        """Register a **semantic name** for an output ``"unit.port"`` endpoint.

        After this, ``plant.stream(sol, name)`` reads that port -- so an engineer
        asks for ``"effluent"`` / ``"ras"`` / ``"digester_gas"`` instead of the
        internal port. Builders (``build_bsm1`` / ``build_bsm2``) register the
        plant's named streams; call this to add your own. Returns ``self`` for
        chaining.
        """
        check_name("stream", name)
        if name in self.units or name in self.influents:
            what = "a unit" if name in self.units else "an influent"
            raise WiringError(
                f"stream name '{name}' is the name of {what}; plant.stream('{name}') would be ambiguous"
            )
        self.named_streams[name] = endpoint
        return self

    def list_streams(self) -> dict[str, str]:
        """The registered semantic stream names ``{name: "unit.port"}``.

        The engineering shortcuts :meth:`stream` accepts (``"effluent"``,
        ``"ras"``, ...) and the internal port each resolves to -- the discoverable
        companion to :meth:`list_ports`, so you never read the builder source to
        find a port string. Empty on a plant whose builder registered none.
        """
        return dict(self.named_streams)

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

    def digester_gas(self, solution: PlantSolution, params: jnp.ndarray | None = None):
        """The anaerobic digester's biogas trajectory.

        A :class:`~aquakin.plant.biogas.DigesterGas` with the biogas flow
        ``Q`` (m³/d), the CH₄/CO₂/H₂ partial pressures and the CH₄ mass flow
        ``ch4`` (kg/d), plus ``.methane_production()`` (time-averaged kg CH₄/d).
        Unlike :meth:`stream`, derived from the headspace state of an ADM1 or a
        :class:`~aquakin.plant.headspace.HeadspaceDigesterUnit` digester; raises if none.
        """
        from aquakin.plant.biogas import digester_gas

        return digester_gas(self, solution, params)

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
        oxidised COD) and **accumulated** (inventory change across every unit) --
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
            Plant parameters used for the run (defaults to
            :meth:`default_parameters`).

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
        self._build_state_layout()
        self._build_parameter_layout()
        params_full = self.default_parameters() if params is None else self._coerce_params(params)
        return self._rhs(jnp.asarray(float(t)), jnp.asarray(state), params_full)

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
        inputs_by_unit, signals_by_unit, temp_by_unit = self._unit_inputs_and_signals(
            t, states, params_full, design=design, recycle_map=recycle_map, flow_map=flow_map
        )
        # Every unit's rhs has the same signature; an uncontrolled unit ignores
        # its signals. Under a heat-balance temperature model the flow-weighted
        # inlet (Q, T) of each tracked unit drives the temperature-state derivative.
        inlet_by_unit: dict = {}
        dstates: list[jnp.ndarray] = []
        for name in self._unit_order:
            inputs = inputs_by_unit[name]
            if name in temp_by_unit:
                inlet_by_unit[name] = self._inlet_flow_temperature(inputs)
            params_unit = self._params_for_unit(name, params_full)
            unit_signals = signals_by_unit[name]
            dstates.append(self.units[name].rhs(t, states[name], inputs, params_unit, unit_signals))
        if self._temperature_block[1]:
            dstates.append(
                self.temperature_model.state_rhs(
                    self, states[_TEMPERATURE_KEY], inlet_by_unit, params_full
                )
            )
        return jnp.concatenate(dstates) if dstates else jnp.zeros((0,))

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
        balance evaluates the kinetics at the conditions the solve used.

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
        signals = self._compute_signals(t, states, params_full)
        all_outputs, streams = self._resolve_streams(
            t,
            states,
            params_full,
            signals=signals,
            design=design,
            recycle_map=recycle_map,
            flow_map=flow_map,
        )
        inputs_by_unit = {
            name: self._collect_inputs(name, all_outputs, streams, states, params_full)
            for name in self._unit_order
        }
        temp_by_unit = self._temperatures_by_unit(states)
        signals_by_unit = {
            name: (
                {**signals, _OPERATING_T_SIGNAL: temp_by_unit.get(name)}
                if temp_by_unit
                else signals
            )
            for name in self._unit_order
        }
        return inputs_by_unit, signals_by_unit, temp_by_unit

    @staticmethod
    def _inlet_flow_temperature(inputs: dict[str, Stream]):
        """Total inlet flow and flow-weighted inlet temperature of a unit.

        Returns ``(Q_in, T_in)``; ``T_in`` is ``None`` if any inlet is
        temperature-agnostic (the same gate the unit mixers use). The heat
        balance ``V dT/dt = Q_in (T_in - T)`` reads both.
        """
        Q_total = jnp.zeros(())
        heat = jnp.zeros(())
        have_T = True
        for s in inputs.values():
            Q_total = Q_total + s.Q
            s_T = s.scalars.get("T")
            if s_T is None:
                have_T = False
            else:
                heat = heat + s.Q * s_T
        if not have_T:
            return (Q_total, None)
        return (Q_total, heat / (Q_total + 1e-12))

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
        self._build_state_layout()
        self._build_parameter_layout()
        params_full = self.default_parameters() if params is None else self._coerce_params(params)
        states = self._split_state(jnp.asarray(state_full))
        # The bus is computed from the reactor states alone (controllers sense
        # states), so no stream sweep is needed to reconstruct it.
        return self._compute_signals(jnp.asarray(t), states, params_full)

    # ``colored_jacobian="auto"`` colours the forward solve and the stable-adjoint
    # backward of a plant of at least this many states. Both are never slower
    # than dense per solve or gradient, and the recycle plants gain from ~50
    # states (BSM1 with its ideal clarifier, 65 states: forward ~2.2x, backward
    # ~1.5x); below that the gain is small and the one-time pattern build, guard
    # and larger compile dominate. Both give the dense result (the forward to
    # round-off), so a mis-set gate only costs speed. Measurements:
    # .claude/notes/plant-solve-log.md.
    _COLORED_MIN_STATES = 50

    def colored_jacobian_decision(self):
        """Report the auto coloured-Jacobian decision (the forward solve and the
        stable-adjoint backward):
        ``("colored" | "dense", n_states)``, or ``None`` while the state layout
        cannot be built (a wiring, name or units error, each a ``ValueError``
        or ``KeyError``; any other error propagates).

        Deterministic from the plant size (:attr:`_COLORED_MIN_STATES`):
        both are auto-enabled iff the plant has at least that many states. (With ``colored_jacobian=True``/``False`` the choice is forced and
        this size gate does not apply.)
        """
        try:
            n = int(self.initial_state().shape[0])
        except (ValueError, KeyError):
            return None
        return (_auto_colored(n, self._COLORED_MIN_STATES), n)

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
                override_T = temp_by_unit.get(name)
                for port, stream in outputs.items():
                    if override_T is not None:
                        stream = replace(stream, scalars={**stream.scalars, "T": override_T})
                    all_outputs[(name, port)] = stream
                    streams[(name, port)] = stream
        return all_outputs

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
        BSM2-consistent. This needs ``states``/``params_full``; when they are absent
        (e.g. the control-signal sweep) the translator falls back to its fixed
        ``pH_adm``.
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
            digester_pH = None
            if states is not None:
                if getattr(conn.translator, "needs_dest_pH", False):
                    # ASM->ADM: the digester is the destination.
                    digester_pH = self._unit_operating_pH(unit_name, states, params_full)
                elif getattr(conn.translator, "needs_src_pH", False) and conn.from_unit is not None:
                    # ADM->ASM: the digester is the source.
                    digester_pH = self._unit_operating_pH(conn.from_unit, states, params_full)
            inputs[conn.to_port] = src.with_C(
                conn.translator.translate(src.C, digester_pH=digester_pH)
            )
        return inputs

    def _unit_operating_pH(self, unit_name, states, params_full):
        """The state-derived pH of ``unit_name`` for a pH-coupled translator.

        Returns ``None`` (interface uses its fixed fallback) if the unit exposes
        no ``operating_pH`` -- so the feedback is opt-in per unit.
        """
        unit = self.units[unit_name]
        if not isinstance(unit, PHOperating):
            return None
        return unit.operating_pH(states[unit_name], self._params_for_unit(unit_name, params_full))

    # ----- solve -----------------------------------------------------------
    #
    # The dynamic solve -- the public ``solve`` router, its four paths and the
    # jit builders that compile them -- is implemented as free functions taking
    # the plant in :mod:`aquakin.plant.dynamic_solve`, bound here as methods so
    # ``plant.solve(...)`` is unchanged.

    solve = _dynamic.solve
    _resolve_diff_config = staticmethod(_dynamic._resolve_diff_config)
    _validate_solve_args = _dynamic._validate_solve_args
    _run_one_time_guards = _dynamic._run_one_time_guards
    _finalize_solution = _dynamic._finalize_solution
    _solve_stable_adjoint = _dynamic._solve_stable_adjoint
    _solve_forward_fast = _dynamic._solve_forward_fast
    _solve_jax_adjoint = _dynamic._solve_jax_adjoint
    _solve_with_events = _dynamic._solve_with_events
    _event_segment_solver = _dynamic._event_segment_solver
    _build_jitted_solve = _dynamic._build_jitted_solve
    _materialize_control_loops = _control_loops.materialize_control_loops
    _build_jitted_forward_fast = _dynamic._build_jitted_forward_fast
    _esdirk_stable_adjoint = _dynamic._esdirk_stable_adjoint

    # ----- steady state ----------------------------------------------------
    #
    # ``run_to_steady_state``, the PTC ``steady_state`` and its fallback ladder
    # are implemented as free functions taking the plant in
    # :mod:`aquakin.plant.steady_solve`, bound here as methods so
    # ``plant.steady_state(...)`` is unchanged.

    run_to_steady_state = _steady.run_to_steady_state
    _warn_if_norm_test_overstates = _steady._warn_if_norm_test_overstates
    _describe_state_index = _steady._describe_state_index
    _steady_forward_event = _steady._steady_forward_event
    _steady_forward_result = _steady._steady_forward_result
    _steady_scale_floor = _steady._steady_scale_floor
    _steady_continuation_fallback = _steady._steady_continuation_fallback
    _steady_arclength_fallback = _steady._steady_arclength_fallback
    _steady_fallback_ladder = _steady._steady_fallback_ladder
    _steady_forward_frozen = _steady._steady_forward_frozen
    steady_state = _steady.steady_state

    # -- Operating-condition sensitivity inputs (shared steady + dynamic) -------
    #
    # A single spec + helper so every sensitivity entry point -- the steady-state
    # implicit-function-theorem path and the dynamic augmented-variational path,
    # and their dgsm screens -- accepts an IDENTICAL operating-input description.
    # This is the unification point: a new operating kind is added here once and
    # both stacks gain it, and the parity guard test asserts they stay in step.
    def _parse_operating(self, operating):
        """Validate operating-condition sensitivity specs into ``op_meta``.

        Each spec is one of

        * ``{"kind": "influent_flow", "port": p}`` -- a differentiable
          multiplicative scale (nominal ``1.0``) on that influent's flow, or
        * ``{"kind": "influent_concentration", "port": p, "species": s}`` -- a
          scale on one species' influent load.

        Returns a list of ``(port, is_flow, species_idx, n_species)`` tuples, one
        per operating parameter, in the order given.
        """
        op_meta = []
        for spec in operating or []:
            port = spec["port"]
            if port not in self.influents:
                raise KeyError(
                    f"operating influent port {port!r} is not an influent of this "
                    f"plant; have {sorted(self.influents)}."
                )
            net = self.influents[port].model
            kind = spec.get("kind")
            if kind == "influent_flow":
                op_meta.append((port, True, -1, int(net.n_species)))
            elif kind == "influent_concentration":
                sp = spec["species"]
                if sp not in net.species_index:
                    raise KeyError(
                        f"operating species {sp!r} is not in the influent model for port {port!r}."
                    )
                op_meta.append((port, False, int(net.species_index[sp]), int(net.n_species)))
            else:
                raise ValueError(
                    f"operating spec 'kind' must be 'influent_flow' or "
                    f"'influent_concentration'; got {kind!r}."
                )
        return op_meta

    @staticmethod
    def _operating_design(op_meta, op_vals):
        """Build the influent ``design`` dict that applies the operating scales
        ``op_vals`` (one per ``op_meta`` entry, nominal ``1.0``).

        A flow spec sets ``Q_scale``; a concentration spec sets the species' entry
        of a per-species ``C_scale`` (ones elsewhere). The design threads through
        the same ``_resolve_streams`` / ``_flow_one_pass`` override the
        steady-state IFT uses, so the cached recycle/flow maps stay exact.
        """
        influent: dict = {}
        for k, (port, is_flow, sp_idx, nsp) in enumerate(op_meta):
            d = influent.setdefault(port, {})
            if is_flow:
                d["Q_scale"] = op_vals[k]
            else:
                cs = d.get("C_scale", jnp.ones(nsp))
                d["C_scale"] = cs.at[sp_idx].set(op_vals[k])
        return {"influent": influent}

    # ------------------------------------------------------------------
    # Sensitivity / uncertainty-quantification surface.
    #
    # Free functions taking the plant first, in :mod:`aquakin.plant.sensitivity`,
    # bound here as methods (``plant.steady_state_dgsm(...)``). They use only the
    # public solve API plus the parameter/state-layout helpers.
    # ------------------------------------------------------------------
    steady_state_sensitivity = _sensitivity.steady_state_sensitivity
    steady_state_dgsm = _sensitivity.steady_state_dgsm
    solve_sensitivity = _sensitivity.solve_sensitivity
    dynamic_sensitivity = _sensitivity.dynamic_sensitivity
    dynamic_dgsm = _sensitivity.dynamic_dgsm
    adjoint_trajectory = _adjoint_trajectory.adjoint_trajectory

    # Plant calibration (:mod:`aquakin.plant.calibrate`) and posterior sampling
    # (:mod:`aquakin.plant.posterior`), reusing the reactor machinery through the seam.
    calibrate = _calibrate.calibrate_plant
    sample_posterior = _posterior.sample_posterior_plant
    # The performance evaluation (:mod:`aquakin.plant.performance`).
    evaluate = _performance.evaluate_plant

    # The flowsheet spec (:mod:`aquakin.plant.spec`): a plant as plain data and
    # back, the file format a flowsheet editor saves.
    from_spec = classmethod(_spec.plant_from_spec)
    to_spec = _spec.plant_to_spec
