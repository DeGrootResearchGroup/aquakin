"""Unit Protocol: the contract every plant component must satisfy."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, TypeVar, runtime_checkable

import jax.numpy as jnp

from aquakin.plant.coupling import CouplingAware
from aquakin.plant.errors import NoModelError
from aquakin.plant.state_layout import StateLayout
from aquakin.plant.streams import Stream

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel
    from aquakin.plant.dosing import Reagent


@dataclass(frozen=True)
class FlowContext:
    """Side information passed to :meth:`Unit.flow_outputs`.

    The recycle-flow solve evaluates each unit's linear flow rule with the
    unit's own internal ``state`` and the current time ``t`` held fixed (only
    the recycle back-edge flows vary), so the map stays affine. A unit whose
    flow split depends on its state (a variable-volume storage tank) or on the
    time (a scheduled pump) reads it from here; units whose split depends on
    neither simply ignore the context. Carrying both in one object keeps
    :meth:`Unit.flow_outputs` a single fixed signature for every unit.

    Attributes
    ----------
    state : jnp.ndarray, optional
        The unit's own internal state vector, or ``None`` when the flow solve
        is run without states.
    t : jnp.ndarray, optional
        The current time.
    signals : dict, optional
        The control-signal bus at that state and time, for a unit whose pump
        flow follows a controller (:class:`SignalFlowUnit`); ``None`` when no
        unit's flow rule reads it.
    """

    state: jnp.ndarray | None = None
    t: jnp.ndarray | None = None
    signals: dict | None = None


def context_state(ctx: FlowContext | None, unit: str) -> jnp.ndarray:
    """The unit's own state from ``ctx``, for a flow split that depends on it.

    Parameters
    ----------
    ctx : FlowContext or None
        The flow context :meth:`Unit.flow_outputs` was given.
    unit : str
        The unit's name, for the error.

    Returns
    -------
    jnp.ndarray
        The unit's internal state vector.

    Raises
    ------
    ValueError
        If ``ctx`` carries no state: the split cannot be evaluated without it.
    """
    if ctx is None or ctx.state is None:
        raise ValueError(
            f"unit '{unit}' splits its flow by its own state, so its flow_outputs "
            "needs a FlowContext carrying that state."
        )
    return jnp.asarray(ctx.state)


_Kind = TypeVar("_Kind")


def unit_model(unit: object) -> CompiledModel | None:
    """The model of the streams ``unit`` handles, or ``None`` if it handles none.

    A unit that handles no stream (a controller sensing nothing, a clock) holds
    ``model = None`` or no ``model`` at all; reading it here makes the two mean
    the same everywhere the plant asks whether a unit carries a model.

    Parameters
    ----------
    unit : object
        A plant unit.

    Returns
    -------
    CompiledModel or None
        The unit's model, ``None`` when it has none.
    """
    return getattr(unit, "model", None)


def stream_model(unit: object, name: str, need: str) -> CompiledModel:
    """The model of the streams ``unit`` handles, for a reader that needs one.

    Every unit with a stream port carries a model; only a unit that handles no
    stream (a controller sensing nothing) has none, and asking it for one is an
    error that names the unit and what needed the model.

    Parameters
    ----------
    unit : object
        A plant unit.
    name : str
        Its name in the plant, for the message.
    need : str
        What the model is needed for, completing "so it cannot ..." in the
        message (``"seed its recycle stream"``).

    Returns
    -------
    CompiledModel

    Raises
    ------
    NoModelError
        If the unit has no model.
    """
    model = unit_model(unit)
    if model is None:
        raise NoModelError(
            f"Unit '{name}' handles no stream (it has no 'model' attribute, or it "
            f"is None), so it cannot {need}."
        )
    return model


def unit_as(units: Mapping[str, object], name: str, kind: type[_Kind]) -> _Kind:
    """The unit ``name``, checked to provide the capability ``kind``.

    The plant keeps lists of unit names filtered by a capability (the volumed
    units, the signal producers, the units with operating parameters); this
    reads one back with its capability's type, and names the unit when a list
    given from outside (a ``reactor_units`` argument, a custom temperature
    model) holds one without it.

    Parameters
    ----------
    units : Mapping[str, object]
        The plant's units by name.
    name : str
        The unit to read.
    kind : type
        The capability: a ``runtime_checkable`` Protocol or a class.

    Returns
    -------
    object
        The unit, typed as ``kind``.

    Raises
    ------
    TypeError
        If the unit does not provide ``kind``.
    """
    unit = units[name]
    if not isinstance(unit, kind):
        raise TypeError(
            f"unit '{name}' ({type(unit).__name__}) is not a {kind.__name__}, "
            "which this operation needs."
        )
    return unit


@runtime_checkable
class DestinationPHTranslator(Protocol):
    """A connection's translator that may read the pH of the unit it feeds.

    With ``needs_dest_pH`` true the plant gives it that unit's state-derived pH
    (the ASM to ADM interface, whose charge balance is taken at the digester's pH).
    """

    needs_dest_pH: bool


@runtime_checkable
class SourcePHTranslator(Protocol):
    """A connection's translator that may read the pH of the unit it draws from.

    With ``needs_src_pH`` true the plant gives it that unit's state-derived pH,
    or the stream's own behind a unit that has none (the ADM to ASM interface).
    """

    needs_src_pH: bool


@runtime_checkable
class FixedTemperatureTranslator(Protocol):
    """A connection's translator whose equilibrium constants are at one temperature
    ``T_op`` (K), whatever the stream's.

    A stream's pH is worked out for it at ``T_op``: cooling a liquid moves its pH, and
    a charge balance at that pH with warmer constants would find another alkalinity.
    """

    T_op: float


@runtime_checkable
class _DeclaresStateLayout(Protocol):
    """The two members of the :class:`Unit` contract that declare a state's
    layout, checked when a unit is added."""

    def state_layout(self) -> StateLayout: ...

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict: ...


def check_state_layout(unit) -> None:
    """Refuse a unit that does not declare its state layout, or whose layout
    disagrees with its ``state_size``.

    Raises
    ------
    TypeError
        If the unit has no ``state_layout()`` / ``compartment_volumes()``.
    ValueError
        If its layout has a different number of entries than its state.
    """
    name, state_size = unit.name, unit.state_size
    if not isinstance(unit, _DeclaresStateLayout):
        raise TypeError(
            f"unit '{name}' ({type(unit).__name__}) declares no state layout: "
            "give it state_layout() and compartment_volumes(state, params) -- inherit "
            "DeclaredStateUnit and list its entries with species_block / scalar "
            "(aquakin.plant.state_layout), or inherit StatelessUnit for a unit with no state."
        )
    size = unit.state_layout().size
    if size != state_size:
        raise ValueError(
            f"unit '{name}' has state_size {state_size} but its "
            f"state_layout() declares {size} entries: declare one entry per state."
        )


@runtime_checkable
class Unit(Protocol):
    """A plant unit operation.

    Units expose:

    - ``name``: a string identifier used for connections.
    - ``state_size``: the number of ODE state variables this unit owns
      (zero for stateless units like mixers / splitters). Exposed as a
      read-only ``@property`` on every shipped unit -- a constant ``0`` on
      stateless ones, derived from the unit's config on stateful ones.
    - ``input_ports`` / ``output_ports``: named stream ports.
    - ``model``: the :class:`~aquakin.core.model.CompiledModel` of the streams
      the unit handles, a mixer or splitter included (the plant reads it to seed
      a recycle stream, to resolve a calibration target, to index a unit's state
      by species). A unit that handles no stream (a controller sensing nothing)
      sets it to ``None`` or leaves it out; read it with :func:`unit_model`,
      which treats the two alike.

    And implement:

    - :meth:`initial_state` — the ``(state_size,)`` initial state vector.
    - :meth:`state_names` — a name for each state entry, in order (``state_size``
      of them, unique within the unit): the species name for a concentration,
      a short name such as ``V`` or ``integral`` for anything else, a dotted
      prefix for a repeated block (``layer3.XS``, ``film1.SNH``). Stored
      results key a unit's state by these names, never by position.
    - :meth:`state_layout` — the declared :class:`~aquakin.plant.state_layout.StateLayout`:
      for each state entry its name, phase, unit, and the compartment and
      species content it holds. Everything that reads what a state means (the
      mass balance's inventory, species indexing, the steady clamp) reads it
      here, never from the state's size. :class:`DeclaredStateUnit` derives
      ``state_size`` and ``state_names`` from it; :class:`StatelessUnit` gives
      the empty layout.
    - :meth:`compartment_volumes` — ``{compartment: volume}`` for each
      compartment the layout names, at a ``state`` and the unit's ``params``
      (traceable; an empty dict when no entry holds material).
    - :meth:`compute_outputs` — given the current ``t``, internal ``state``,
      input streams, and the control-signal bus, return the output streams.
      Called by the plant in topological order on every RHS evaluation. It
      receives the same ``signals`` bus threaded into :meth:`rhs`, so a unit
      whose *output* stream depends on a control signal (e.g. a feedback-dosing
      unit) can read it; an uncontrolled unit ignores it.
    - :meth:`rhs` — given the current ``t``, internal ``state``, input streams,
      and the control-signal bus, return ``dstate/dt`` of shape
      ``(state_size,)``. Called by the plant on every RHS evaluation after all
      output streams are known.
    - :meth:`flow_outputs` — the unit's *linear* flow rule (output-port flows
      as a function of input-port flows), used by the plant's exact recycle-flow
      solve. Receives a :class:`FlowContext` so a state- or time-dependent
      split has one fixed signature.

    Every method receives the same fixed arguments for every unit -- the plant
    never branches its call on a per-unit capability flag. A unit ignores the
    arguments it does not use (``signals`` for an uncontrolled unit, the
    :class:`FlowContext` for a fixed-split unit).

    ``compute_outputs``, ``rhs`` and ``flow_outputs`` must be AD-clean (no
    Python branching on traced values, no concretisation of ``t`` / ``state``).

    Optional capability hooks (a unit opts in by implementing the method; the
    plant detects it with ``isinstance``). Each has a named
    ``runtime_checkable`` Protocol below so the contract is explicit:

    - :class:`SignalProducer` (``signal_outputs``) -- produces control signals for
      the shared signal bus (e.g. a PI controller), given the bus built so far.
    - :class:`SensedModelReader` (``in_sensed_model``) -- a sensor or controller
      that weighs the stream it senses in the model that stream is in now.
    - :class:`StateSensor` (``reading``) -- a signal producer whose signals are
      read from its own state alone (an instrument's lagged reading), so it
      senses the swept stream in its ``rhs`` and can sense any stream.
    - :class:`SignalCheckedUnit` (``check_signals``) -- checks the names it reads
      against the signals the plant publishes, when the plant is built (an
      expression controller, whose bare names may be signals).
    - :class:`PHOperating` (``operating_pH``) -- exposes its state-derived pH to a
      pH-coupled interface translator.
    - :class:`FixedVolumeUnit` (``volume``) -- has a fixed liquid volume setting
      (m³), read by the reactor sizing and warm starts and by the heat-balance
      temperature model.
    - :class:`GasExportUnit` (``gas_export``) -- vents material through its own
      gas phase (a digester headspace), for the mass balance's gas term.
    - :class:`BiogasHeadspaceUnit` (``biogas``) -- its headspace vents biogas,
      which :meth:`Plant.digester_gas` reports.
    - :class:`CycleEventSource` (``cycle_events``) -- schedules located phase
      events (an SBR's fill/react/settle/decant boundaries).
    - :class:`InletFlowCheckedUnit` (``check_inlet_flows``) -- requires its
      inlet flows to follow a schedule it declares, checked before a solve (a
      batch-fed SBR).
    - :class:`VolumeScheduledUnit` (``check_volume_schedule``) -- has a
      liquid volume its schedule fills and draws down, checked before a solve
      to stay within the tank (an SBR).
    - :class:`ScheduledSetpointUnit` (``scheduled_setpoints``) -- names the
      flow setpoints that change during a solve (expressions of time, pumps and
      doses on a signal), which keep the plant from caching its recycle maps.
    - :class:`ConstantFlowGainUnit` (``constant_flow_gain``) -- its flow rule
      passes on fixed shares of its inflows, so a recycle flow map through it
      never changes during a solve.
    - :class:`SignalFlowUnit` (``flow_signal_names``) -- its flow rule reads the
      control-signal bus, so the recycle-flow solve supplies it.
    - :class:`SampledInputUnit` (``input_sample_times``) -- reads a record
      sampled at fixed times (a played-back signal, a sensor's noise), which
      every dynamic solve steps onto.
    - :class:`SwitchingSetpointUnit` (``setpoint_switch_times``) -- has
      setpoints written as expressions of time whose ``step`` calls switch,
      which every dynamic solve steps onto.
    - :class:`RepeatingSetpointUnit` (``setpoint_repeating_switches``) -- the
      same for switches that repeat with a fixed period.
    - :class:`UnlocatedSwitchUnit` (``unlocated_switches``) -- names its
      expressions of time whose switches a solve cannot find.
    - :class:`StaticTemperatureUnit` (``static_temperature_K``) -- has a static
      operating temperature (kelvin), which seeds its heat-balance state.
    - :class:`ReactionTemperatureUnit` (``reaction_temperature_K``) -- the
      temperature (kelvin) its ``rhs`` runs its kinetics at, which a report
      rebuilt from its state (the digester gas) reads.
    - :class:`StaticReactionTemperatureUnit` (``static_reaction_temperature_K``)
      -- its kinetics always run at its static temperature, whatever its inlets.
    - :class:`TemperatureSettable` (``set_temperature``) -- its operating
      temperature can be set by :meth:`Plant.set_temperature`.
    - :class:`ReactionBalanceUnit` (``reaction_term`` / ``reaction_volumes`` /
      ``reaction_gas_components``) -- has a reaction term the mass balance
      integrates for the gas its reactions export.
    - :class:`ProcessRateUnit` (``model`` / ``reaction_point``) -- its model's
      process rates rank in a collapsed solve's error.
    - :class:`OxygenTransferUnit` (``oxygen_transfer`` / ``required_signals``)
      -- has an aeration term the mass balance integrates for the oxygen it
      transfers and the gases it co-strips.
    - :class:`AssumedUnits` (``assumed_units``) -- declares the concentration
      basis its internal constants assume for some species, checked by
      :meth:`Plant.check_units`.
    - :class:`UnitsAdvisoryUnit` (``units_advisories``) -- names settings it
      reads unconverted, which :meth:`Plant.check_units` reports as warnings.
    - :class:`SettledSolidsUnit` (``solids_mass``) -- a settler that reports the
      settleable solids it holds, which the solids-retention time counts.
    - :class:`SolidsSeparatingUnit` (``separated_solids``) -- names the
      particulates it settles or holds back; :meth:`Plant.check` warns about
      one of its model's that it leaves out.
    - :class:`ReagentDosingUnit` (``reagent``) -- doses a reagent from outside
      the plant, which the mass balance and the BSM2 carbon cost count as input.
    - :class:`ControlLoopSource` (``control_loop``) -- reads a control signal
      from a feedback loop it does not supply (a DO setpoint, a feedback dose);
      the plant adds the PI controller the returned :class:`ControlLoop`
      describes.
    - :class:`PlantTimeUnitAware` (``set_time_unit``) -- told the plant's time
      unit before a solve, so it can convert rates or built-in constants that
      are in another time unit (a kinetic model's rates, a UV reactor's
      seconds). :class:`ModelTimeScaling` implements it for kinetic units.

    A unit whose operating settings are plant parameters inherits
    :class:`~aquakin.plant.flow_setpoint.FlowParameterized`; the plant gives a
    parameter block only to a unit of that class.

    A few further optional hooks are read as *values with a default* rather than
    checked for presence, so they stay plain attribute look-ups (not Protocols):
    ``signal_names`` / ``required_signals`` (the signals a unit publishes /
    consumes).

    See :mod:`aquakin.plant.control` and ``Plant._rhs``.
    """

    name: str

    # Read-only: the plant reads these, and a unit may derive them (a
    # ``@property``); declaring them as properties accepts a plain attribute too.
    @property
    def model(self) -> CompiledModel | None: ...

    @property
    def state_size(self) -> int: ...

    @property
    def input_ports(self) -> list[str]: ...

    @property
    def output_ports(self) -> list[str]: ...

    def initial_state(self) -> jnp.ndarray: ...

    def state_names(self) -> tuple[str, ...]: ...

    def state_layout(self) -> StateLayout: ...

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict: ...

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]: ...

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray: ...

    def flow_outputs(
        self,
        input_flows: dict[str, jnp.ndarray],
        params: jnp.ndarray,
        ctx: FlowContext,
    ) -> dict[str, jnp.ndarray]: ...


# --- Optional unit-capability protocols --------------------------------------
#
# Beyond the core Unit contract above, a unit may implement one or more of these
# OPTIONAL hooks. Each is a ``runtime_checkable`` Protocol so the plant detects
# the capability with ``isinstance(unit, SignalProducer)`` rather than
# ``hasattr(unit, "signal_outputs")`` -- giving the contract a name and a unit
# author (or reader) an importable, documented handle on it. A unit opts in
# simply by implementing the method (structural typing -- no base class, no
# registration). Note: these check method *presence* only, like ``hasattr`` --
# their value is the explicit, discoverable contract, not a signature guarantee.


@runtime_checkable
class SignalProducer(Protocol):
    """A unit that *produces* control signals for the shared signal bus (a PI
    controller). ``signal_outputs`` returns a ``{signal name: scalar}`` map the
    plant gathers into the bus each RHS call and threads into every unit's
    :meth:`Unit.rhs`. (A producer also lists the names it publishes via a
    ``signal_names`` property so consumers can be wired before the solve.)

    ``signals`` is the bus built so far. A producer that reads other producers'
    signals lists them in ``required_signals``, and the plant runs producers in
    an order that computes those first
    (:func:`aquakin.plant.signal_bus.order_signal_producers`); one that reads
    none ignores it."""

    def signal_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, jnp.ndarray]: ...


@runtime_checkable
class SensedUnit(Protocol):
    """A unit a control signal can be computed from: some of its outlet
    concentrations are fixed by its state and parameters alone.

    The plant computes the signal bus *before* its stream sweep (a dosing unit
    reads its dose signal while its outlet is computed), so a controller's
    measured stream cannot be a swept stream. It is the unit's own outlet,
    evaluated from its state by :func:`sensed_concentration`. That is only
    right for a species the unit's feed does not reach directly, so the unit
    declares those per outlet port: a reactor all of its species, a primary
    clarifier its solubles, a Takács settler the species its layers hold. A
    controller reading any other species (or any unit that is not a
    ``SensedUnit``) is refused when the plant is built
    (:func:`aquakin.plant.signal_bus.check_sensed_inputs`).
    """

    def sensed_species(self, port: str) -> frozenset[str]:
        """The species whose concentration on outlet ``port`` the unit's state
        and parameters determine without its feed; empty for a port that only
        passes its feed through."""
        ...


@runtime_checkable
class SpeciesReader(Protocol):
    """A signal producer that declares which species it reads from a sensed
    stream (a PI controller its measured species, an expression law the species
    and channels it names), so the plant checks only those against the sensor's
    :class:`SensedUnit` declaration. A producer that is not one is taken to
    read every species of the stream."""

    def species_read(self, port: str) -> frozenset[str]:
        """The species read from the stream on input ``port``."""
        ...


@runtime_checkable
class SensedModelReader(Protocol):
    """A unit that weighs a sensed stream with a model of its own: a sensor or a
    controller on a measurement channel, whose contents (``i_XB``) are a model's.

    The tank it senses can be given a changed copy of the model afterwards. The
    plant then evaluates the unit read in the model of the stream it is given
    (:func:`aquakin.plant.signal_bus.unit_as_run`)."""

    model: CompiledModel | None

    @property
    def weighs_contents(self) -> bool:
        """Whether what it measures depends on the species' contents."""
        ...

    def in_sensed_model(self, model: CompiledModel) -> Unit:
        """The unit reading in ``model``; the unit itself is left as it is.
        Raises :class:`~aquakin.plant.control_law.ControlLawError` when ``model``
        cannot give what it measures."""
        ...


@runtime_checkable
class StateSensor(Protocol):
    """A signal producer whose published signals are read from its own state
    alone: an instrument whose reading lags what it measures.

    It reads the measured stream in its :meth:`Unit.rhs`, where the plant gives
    the swept stream, and publishes ``reading(t, state)``. So the plant computes
    no pre-sweep sensed stream for it and does not check its reads against a
    :class:`SensedUnit` declaration
    (:func:`aquakin.plant.signal_bus.check_sensed_inputs`): it can sense any
    stream, a mixer's outlet or a settler's effluent included. ``signal_name``
    is the signal it publishes, and ``measured`` what it measures (a species or a
    measurement channel; ``None`` when it lags a signal), which a feedback loop
    whose ``sensor=`` names it checks against its own measured species.
    """

    signal_name: str
    measured: str | None

    def reading(self, t: jnp.ndarray, state: jnp.ndarray) -> jnp.ndarray:
        """The reading the unit publishes at time ``t``, from its state."""
        ...


class StateOutletsUnit:
    """Mixin for a :class:`SensedUnit` whose state sets every species on every
    outlet: a well-mixed reactor (its outlet is its contents, or a fixed multiple
    of them, such as an MBR permeate), or a unit holding its own outflow (a
    hydraulic delay)."""

    #: The unit's model, set by the consuming unit (declared here, not stored).
    model: CompiledModel

    def sensed_species(self, port: str) -> frozenset[str]:
        """Every species of the model, on any outlet."""
        return frozenset(self.model.species)


def sensed_concentration(
    unit: Unit, port: str, t, state: jnp.ndarray, params, signals: dict
) -> jnp.ndarray:
    """The concentrations on ``unit``'s outlet ``port`` computed from its state alone.

    Evaluates the unit's own :meth:`Unit.compute_outputs` with every inlet
    carrying unit flow and zero concentrations, so the result is the outlet
    the plant's sweep would give for every species the unit lists in
    :meth:`SensedUnit.sensed_species` (those do not depend on the feed); the
    other entries are meaningless and are never read
    (:func:`aquakin.plant.signal_bus.check_sensed_inputs` refuses a reader of
    one).

    Parameters
    ----------
    unit : Unit
        The sensed unit (a :class:`SensedUnit`).
    port : str
        Its outlet port.
    t : scalar
        The plant clock.
    state : jnp.ndarray
        The unit's state, ``(state_size,)``.
    params : jnp.ndarray
        The unit's parameter vector.
    signals : dict
        The signal bus computed so far.

    Returns
    -------
    jnp.ndarray
        ``(n_species,)``.
    """
    model = stream_model(unit, unit.name, "be sensed")
    feed = Stream(Q=jnp.ones(()), C=jnp.zeros((model.n_species,)), model=model)
    inputs = dict.fromkeys(unit.input_ports, feed)
    return unit.compute_outputs(t, state, inputs, params, signals)[port].C


@runtime_checkable
class SignalCheckedUnit(Protocol):
    """A unit that checks the names it reads against the published signals.

    ``check_signals(published)`` is given every signal of the plant mapped to the
    unit that publishes it, when the plant is built and before the generic check
    that every required signal is published, and raises ``ValueError`` with a
    message in its own terms (an expression controller suggests its constants
    and channels as well as the signals)."""

    def check_signals(self, published: dict[str, str]) -> None: ...


@runtime_checkable
class PHOperating(Protocol):
    """A unit exposing its state-derived operating pH, so a pH-coupled interface
    translator (the ASM->ADM digester feed) can read the pH the unit is at."""

    def operating_pH(self, state: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray: ...


@runtime_checkable
class PHAtTemperature(Protocol):
    """A unit that can give the pH its liquid would have at another temperature.

    An interface whose constants are at one temperature
    (:class:`FixedTemperatureTranslator`) reads the unit's pH there."""

    def pH_at(self, state: jnp.ndarray, params: jnp.ndarray, T) -> jnp.ndarray: ...


@runtime_checkable
class FixedVolumeUnit(Protocol):
    """A unit with a fixed liquid volume, its ``volume`` setting (m³): a CSTR,
    the digester, an MBR, a storage tank, the Takacs clarifier (area × height).

    It promises only the setting (a tank whose level varies declares its
    volume in ``compartment_volumes`` instead): :meth:`Plant.activated_sludge_reactors` requires
    it of a reactor by default (sizing and warm starts read it), and the
    heat-balance temperature model gives each unit with a positive one a
    temperature state. A reader that has the plant's parameters takes the
    volume from :meth:`volume_at`, since it is a parameter when the unit sizes
    itself (:class:`~aquakin.plant.sized.SizedUnit`)."""

    volume: float

    def volume_at(self, params_unit) -> float | jnp.ndarray: ...


@runtime_checkable
class SavedStateUnit(Protocol):
    """A unit whose state has gained entries since a release that wrote it.
    :meth:`Plant.state_from_named` adds what ``missing_state`` works out from the
    saved entries, with a warning, rather than leave those at the unit's initial
    state, which the rest of the saved state does not go with."""

    def missing_state(self, entries: Mapping[str, float]) -> dict[str, float]: ...


def completed_entries(plant, name: str, entries: Mapping[str, float], base=None):
    """A unit's saved state entries, with those an earlier release did not write.

    Parameters
    ----------
    plant : Plant
    name : str
        The unit whose state it is.
    entries : Mapping
        ``{state name: value}``, as saved.
    base : array-like, optional
        A plant state that gives the entries left out, so that none is added.

    Returns
    -------
    Mapping
        ``entries``, or a copy with what :class:`SavedStateUnit` works out.

    Warns
    -----
    UserWarning
        Naming the entries added and their values.
    """
    unit = plant.units.get(name)
    if base is not None or not isinstance(unit, SavedStateUnit):
        return entries
    added = unit.missing_state(entries)
    if not added:
        return entries
    values = ", ".join(f"{k!r} = {v:.4g}" for k, v in added.items())
    warnings.warn(
        f"the state given for unit {name!r} leaves out what an earlier aquakin did not save; "
        f"it is worked out from the rest: {values}. Give it in the state to set it yourself.",
        stacklevel=3,
    )
    return {**entries, **added}


@runtime_checkable
class BufferTankUnit(Protocol):
    """A tank whose liquid volume varies and which can send feed past itself (a
    storage tank with an overflow bypass). The heat-balance temperature model
    warms the water the tank holds with the feed it takes in, and gives each
    outlet the tank's temperature for the part of it the tank held and the feed's
    for the rest."""

    def held_water(
        self, state: jnp.ndarray, inputs: dict[str, Stream], params
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """The liquid volume held (m³) and the inflow that enters it."""
        ...

    def held_shares(
        self, state: jnp.ndarray, inputs: dict[str, Stream], params
    ) -> dict[str, jnp.ndarray]:
        """For each outlet that can carry feed past the tank, the part of its flow,
        0 to 1, that the tank held."""
        ...


@runtime_checkable
class GasExportUnit(Protocol):
    """A unit whose own gas phase carries material out of the plant (a digester
    headspace venting biogas), outside the model's reaction term. The mass
    balance integrates ``gas_export`` as gas leaving: per species, per plant
    time unit, in each species' units times m³, so a species' component
    content applies to its entry. The balance evaluates it over every saved
    state at once with :func:`jax.vmap`, so it must trace: no ``float()`` or
    NumPy conversion of the state or the parameters."""

    model: CompiledModel

    def gas_export(self, state: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray: ...


class Biogas(NamedTuple):
    """The gas a :class:`BiogasHeadspaceUnit` vents, at one instant.

    Attributes
    ----------
    flow : jnp.ndarray
        Gas leaving the headspace, m³ per plant time unit, at the headspace
        pressure (the overpressure outflow).
    pressure : jnp.ndarray
        Total headspace pressure, water vapour included (Pa).
    vent_pressure : float
        The pressure the gas vents to (Pa).
    temperature : jnp.ndarray
        Headspace temperature (K).
    partial_pressures : dict[str, jnp.ndarray]
        Partial pressure of each gas the headspace holds (Pa), keyed by gas
        name (``"CH4"``, ``"CO2"``, ...).
    """

    flow: jnp.ndarray
    pressure: jnp.ndarray
    vent_pressure: float
    temperature: jnp.ndarray
    partial_pressures: dict


@runtime_checkable
class BiogasHeadspaceUnit(Protocol):
    """A unit whose own gas headspace vents biogas (the headspace digester).
    :meth:`Plant.digester_gas` reports the biogas from ``biogas(state, params)``,
    the unit's :class:`Biogas` at its state ``state`` and its parameter vector
    ``params``, so it does not need to know how the unit holds its gas phase."""

    def biogas(self, state: jnp.ndarray, params=None) -> Biogas: ...


#: The decimals a :class:`CycleEventSource` may round its switch times to.
SWITCH_TIME_DECIMALS = 12


@runtime_checkable
class CycleEventSource(Protocol):
    """A unit that schedules located phase-transition events over a time span (an
    SBR's fill / react / settle / decant boundaries); the plant merges them into
    the integrator's event set so it lands exactly on every phase switch. Each
    time is within a rounding to :data:`SWITCH_TIME_DECIMALS` of the switch."""

    def cycle_events(self, t0: float, t1: float) -> list: ...


@runtime_checkable
class InletFlowCheckedUnit(Protocol):
    """A unit that only conserves mass when its inlet flows follow a schedule it
    declares (an SBR fed in batches: flow during its fill phases only), so the
    plant checks the inlets before a solve rather than assuming them.

    ``check_inlet_flows(inlets, t0, t1)`` is given, for each input port, the
    influent feeding it on the plant's clock, or ``None`` when another unit
    feeds it (its flow is not known before the solve), and the solve span on
    the plant's clock. It raises ``ValueError`` when the inlets do not, or
    cannot be shown to, follow the schedule. ``cycle_period`` is the length of
    one cycle of that schedule, on the plant's clock (the span
    :meth:`Plant.check` reads by default).
    """

    input_ports: list[str]
    cycle_period: float

    def check_inlet_flows(self, inlets: dict, t0: float, t1: float) -> None: ...


@runtime_checkable
class VolumeScheduledUnit(Protocol):
    """A unit whose liquid volume follows a flow schedule it declares (an SBR's
    fills and decants), so the plant checks before a solve that the schedule
    keeps the volume within the tank rather than letting it overfill or run dry.

    ``check_volume_schedule(state, params, inlets, t0, t1)`` is given the
    unit's state at the start of the solve, its parameter vector, for each input
    port the influent feeding it on the plant's clock (``None`` when another
    unit feeds it), and the solve span on the plant's clock. It raises
    ``ValueError`` when the schedule leaves the tank. ``cycle_period`` is the
    length of one cycle of the schedule on the plant's clock, the span
    :meth:`Plant.check` reads when it is given none.
    """

    cycle_period: float

    def check_volume_schedule(self, state, params, inlets: dict, t0: float, t1: float) -> None: ...


@runtime_checkable
class ScheduledSetpointUnit(Protocol):
    """A unit whose flow setpoints may change during a solve: expressions of
    time (:class:`~aquakin.plant.flow_setpoint.FlowParameterized`), or pump or
    dose flows that follow a control signal (:class:`SignalFlowUnit`).

    ``scheduled_setpoints()`` names the ones that do. The recycle resolver
    caches the recycle flow map ``A`` and concentration map ``M`` once per solve
    only when they cannot change during it, and a setpoint that varies in time
    can change either (a fraction scales ``A``; any flow sets the mixing weights
    in ``M``), so a plant with one re-probes both on every evaluation.
    """

    def scheduled_setpoints(self) -> tuple[str, ...]: ...


@runtime_checkable
class ConstantFlowGainUnit(Protocol):
    """A unit whose outlet flows change by a fixed amount per unit of inflow.

    ``constant_flow_gain`` is true when, at given parameters and setpoints that
    do not move, ``flow_outputs`` is ``gain @ inflows + offset`` with a ``gain``
    that is the same for every inflow, state and time. The offset may move: a
    delay's outlet follows its state and has a gain of zero. A split that
    switches on its inflow (:class:`~aquakin.plant.mixer.ThresholdSplitter`) or
    on its level (:class:`~aquakin.plant.storage.StorageTank`) has no constant
    gain and does not declare one.

    With ``recycle_tol=None`` nothing corrects a stale recycle flow map, so the
    recycle resolver keeps one for a solve only when every unit between the
    recycle edges declares this. Declare it in the class that defines
    ``flow_outputs``: a subclass that writes its own rule does not inherit it. One
    that changes the rule through a method ``flow_outputs`` calls (a clarifier's
    ``_split_flows``, a splitter's ``_ratios``) does, so it must set
    ``constant_flow_gain = False`` if its gain can move. A setpoint that moves
    during a solve is declared separately (:class:`ScheduledSetpointUnit`).
    """

    constant_flow_gain: bool


@runtime_checkable
class SampledInputUnit(Protocol):
    """A unit whose right-hand side reads a record sampled at fixed times on the
    plant's clock and interpolated between them (a played-back control signal,
    a sensor's noise record).

    ``input_sample_times()`` gives those times, ascending, or ``None`` when the
    unit reads no record. The step controller sees the record only at a step's
    stages, so once the plant is quiet one step could span a short feature of
    it with no stage inside; every dynamic solve therefore ends a step on each
    of these times, as it does on an influent record's samples.
    """

    def input_sample_times(self): ...


@runtime_checkable
class SwitchingSetpointUnit(Protocol):
    """A unit whose setpoints may be expressions of time with ``step`` calls
    (:class:`~aquakin.plant.flow_setpoint.FlowParameterized`).

    ``setpoint_switch_times(params_unit)`` gives the times they switch, read
    with the unit's parameter vector (possibly traced), unsorted. The step
    controller sees a setpoint only at a step's stages, so every dynamic solve
    ends a step on each of these times, as it does on a record's samples.
    """

    def setpoint_switch_times(self, params_unit) -> jnp.ndarray: ...


@runtime_checkable
class RepeatingSetpointUnit(Protocol):
    """A :class:`SwitchingSetpointUnit` whose switches may repeat for ever
    (``step(c - mod(t, P))``).

    ``setpoint_repeating_switches(params_unit)`` gives them as rows of a time and
    a period on the plant's clock, shape ``(n, 2)``: a solve ends a step at that
    time and at every whole number of periods from it.
    """

    def setpoint_repeating_switches(self, params_unit) -> jnp.ndarray: ...


@runtime_checkable
class UnlocatedSwitchUnit(Protocol):
    """A unit that takes expressions of time, some of which may switch at times a
    solve cannot find (``step(sin(t))``).

    ``unlocated_switches()`` gives those expressions, as written: the plant warns of
    them once (:mod:`aquakin.plant.unlocated_switches`).
    """

    def unlocated_switches(self) -> list[str]: ...


@runtime_checkable
class SharedLimitUnit(Protocol):
    """A unit that limits several of its settings together, and in a solve with traced
    settings, which cannot be refused, brings them within that limit.

    ``settings_within_shared_limit(values, free)`` takes every setting's value and the
    names of those being fitted, and gives the fitted ones values within the limit, the
    others staying as they are (:mod:`aquakin.plant.shared_limits`).
    """

    def flow_param_local_names(self) -> list[str]: ...

    def settings_within_shared_limit(
        self, values: dict[str, float], free: set[str]
    ) -> dict[str, float]: ...


@runtime_checkable
class SwitchConstantUnit(Protocol):
    """A unit with named constants that set when a ``step`` call switches, or
    where a ``floor`` or ``mod`` call makes a value jump.

    ``switch_constants()`` names them. The derivative of a solve by such a
    constant would need the jump that moves with the switch, which no
    sensitivity route carries, so a fit or a sensitivity refuses the parameter
    ``"<unit>.<constant>"`` (:mod:`aquakin.plant.switch_constants`).
    """

    def switch_constants(self) -> frozenset[str]: ...


@runtime_checkable
class SignalFlowUnit(Protocol):
    """A unit whose flow rule reads the control-signal bus: a pump whose flow
    follows a controller (a recycle pump on a nitrate loop), or a controlled
    reagent dose.

    ``flow_signal_names()`` names the signals its ``flow_outputs`` reads. When a
    plant has such a unit, the recycle-flow solve computes the bus from the
    states it is given and passes it in :class:`FlowContext`, so the flow rule
    and the material outputs read one value. A pumped or dosed flow does not
    depend on the unit's inflow, so the flow solve stays affine and exact.
    """

    def flow_signal_names(self) -> tuple[str, ...]: ...


@runtime_checkable
class StaticTemperatureUnit(Protocol):
    """A unit with a static operating temperature (the kinetic units), read in
    kelvin whatever scale its model's ``T`` condition is on, so a heat-balance
    temperature state is seeded from it."""

    def static_temperature_K(self, params=None): ...


@runtime_checkable
class ReactionTemperatureUnit(Protocol):
    """A unit that can say the temperature its ``rhs`` evaluated its kinetics
    at (the kinetic units): the inlet or heat-balance operating temperature,
    or its static one for a unit held there (the heated digester), in kelvin.
    A report rebuilt from the unit's state reads it, so the report is at the
    temperature the state evolved at, not the unit's configured ``T``."""

    def reaction_temperature_K(self, inputs, signals, params): ...


@runtime_checkable
class StaticReactionTemperatureUnit(Protocol):
    """A unit whose kinetics always run at its static temperature, whatever its
    inlets (the heated digesters, the SBR), so a report reads that temperature
    from the parameters alone, without rebuilding the plant's streams."""

    def static_reaction_temperature_K(self, params): ...


@runtime_checkable
class TemperatureSettable(Protocol):
    """A unit whose operating temperature can be set (the reactors), so
    :meth:`Plant.set_temperature` can update every temperature-bearing unit in
    one call (a heated fixed-``T`` unit like the digester does not implement it)."""

    def set_temperature(self, temperature_K: float) -> None: ...


@runtime_checkable
class ReactionBalanceUnit(Protocol):
    """A unit whose reaction term the results-level mass balance integrates (the
    kinetic units: CSTR, MBR, SBR, IFAS/MBBR tank, ADM1 digester).

    A component the unit's reactions do not conserve (nitrate reduced to N₂,
    organics leaving as biogas) left the plant as gas, so the balance integrates
    ``Σ_species reaction_term · content · reaction_volumes`` over the saved
    trajectory and counts the loss of each component in
    ``reaction_gas_components`` as gas.

    - ``reaction_gas_components``: the components (``"COD"``, ``"N"``) the
      unit's reactions can export to a gas phase or an untracked electron
      acceptor. A component left out (the digester's N: it has no nitrogen gas
      phase) is not counted as gas, so a reaction that fails to conserve it
      surfaces as an imbalance.
    - ``reaction_term(state, inputs, params, signals)``: the reaction ``dC/dt``
      over the model's species that the unit's ``rhs`` adds, at the conditions
      that ``rhs`` used, given the unit's state, the inputs and signals the plant
      hands it, and its parameter vector.
    - ``reaction_volumes(state, params)``: the volume each species' reaction
      term acts in, shape ``(n_species,)``, at that state (a variable-volume
      unit reads its volume from the state).

    The balance evaluates both over every saved time at once with
    :func:`jax.vmap`, so both must trace: no ``float()`` or NumPy conversion of
    the state or the parameters.
    """

    reaction_gas_components: frozenset

    def reaction_term(
        self,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None,
    ) -> jnp.ndarray: ...

    def reaction_volumes(self, state: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray: ...


@runtime_checkable
class ProcessRateUnit(Protocol):
    """A unit whose model's process rates a collapsed solve's error can rank
    (:func:`aquakin.integrate.collapse.diagnose_collapse`).

    - ``model``: the kinetic model the unit runs.
    - ``reaction_point(state, inputs, params, signals)``: ``(C, model_params,
      conditions)``, the concentrations, model parameter vector and condition
      arrays the unit's ``rhs`` evaluates ``model.dCdt`` at, given what ``rhs``
      is given.
    """

    model: CompiledModel

    def reaction_point(
        self,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, dict]: ...


@runtime_checkable
class OxygenTransferUnit(Protocol):
    """A unit with an aeration (gas-transfer) term the mass balance integrates:
    the oxygen it transfers into the liquid is COD removed from the plant, and a
    co-stripped gas carries its content out.

    - ``required_signals``: the control signals ``oxygen_transfer`` reads (the
      closed-loop kLa).
    - ``oxygen_transfer(t, state, inputs, params, signals)``: ``(oxygen,
      stripped)``, each a per-species transfer rate per unit volume, shape
      ``(n_species,)``: the aeration term the unit's ``rhs`` adds, on the
      aerated oxygen species only, and on the co-stripped gases only (zero when
      there are none). It is given what ``rhs`` is given, so it applies the same
      temperature correction and conditions; ``t`` is the plant time, which a
      time-phased unit (the SBR) reads to pick the active phase.
    """

    required_signals: tuple

    def oxygen_transfer(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]: ...


class DeclaredStateUnit(ABC):
    """Mixin giving a unit's ``state_size`` and ``state_names()`` from its
    declared ``state_layout()``, so the layout is the one statement of what
    the state holds."""

    @abstractmethod
    def state_layout(self) -> StateLayout:
        """The unit's declared state layout."""

    @property
    def state_size(self) -> int:
        return self.state_layout().size

    def state_names(self) -> tuple[str, ...]:
        return self.state_layout().names


class StatelessUnit(CouplingAware):
    """Mixin for units that own no ODE state (``state_size == 0``).

    A stateless unit transforms streams instantaneously -- a mixer, a splitter,
    an ideal separator -- so its only real work is :meth:`compute_outputs` and
    :meth:`flow_outputs`. This mixin supplies the three otherwise-identical state
    members (a zero state size, an empty initial state, and a no-op ``rhs``), so
    such a unit only writes the parts that actually differ and "stateless" is a
    named concept rather than three look-alike method bodies.

    It is a plain mixin, not part of the :class:`Unit` Protocol, so it composes
    with the ``@dataclass`` units: inherit it and the dataclass fields and the
    domain methods stay on the subclass. A unit author writing a new stateless
    unit inherits it the same way.
    """

    @property
    def state_size(self) -> int:
        return 0

    def state_names(self) -> tuple[str, ...]:
        return ()

    def initial_state(self) -> jnp.ndarray:
        return jnp.zeros((0,))

    def state_layout(self) -> StateLayout:
        return StateLayout()

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        return {}

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        # No state -> no derivative.
        return jnp.zeros((0,))

    def coupling_pattern(self):
        """No state -> no structural Jacobian contribution."""
        import numpy as np

        from aquakin.plant.coupling import CouplingPattern

        return CouplingPattern(self_pattern=np.zeros((0, 0), dtype=bool), inlet_pattern=None)


@runtime_checkable
class AssumedUnits(Protocol):
    """A unit whose internal constants fix the units of some of its inputs, so
    :meth:`Plant.check_units` can confirm the plant supplies them.

    ``assumed_units`` returns ``{species: unit string}``: the concentration
    basis a built-in constant assumes, e.g. a settler whose settling parameters
    are in ``g/m3`` of solids. A species unit with no chemical currency
    (``"g/m3"``) constrains the mass and volume scale only. Only *fixed*
    assumptions belong here: a parameter the user supplies in any consistent
    unit (a volume, a flow setpoint, a ``kLa``) is not listed. A built-in time
    unit is converted instead (:class:`PlantTimeUnitAware`).
    """

    def assumed_units(self) -> dict[str, str]: ...


@runtime_checkable
class UnitsAdvisoryUnit(Protocol):
    """A unit that reads some settings in the plant's units without converting
    them, by a rule a user can trip unawares, so :meth:`Plant.check_units`
    reports where that rule is in force (the Takács settler, whose own
    ``settling_params`` are taken unconverted; an aerated tank, whose
    ``do_sat`` is in its oxygen's unit, not the ``g/m3`` of its default).

    ``units_advisories(time_unit)`` is given the plant's time unit (``None``
    when it has none) and returns one message per finding, reported as
    warnings; an empty list when there is nothing to say.
    """

    def units_advisories(self, time_unit: str | None) -> list[str]: ...


@runtime_checkable
class SettledSolidsUnit(Protocol):
    """A settler that reports the settleable-solids mass its state holds (the
    Takacs clarifier's sludge blanket), so the solids-retention time counts the
    clarifier inventory with the reactors'. ``solids_mass(state, params)`` is in
    g, at the unit's parameter vector (its own sizes when ``None``)."""

    def solids_mass(self, state: jnp.ndarray, params=None) -> jnp.ndarray: ...


@runtime_checkable
class SolidsSeparatingUnit(Protocol):
    """A unit that holds back or settles the particulates it names (a clarifier,
    a thickener, a membrane, an SBR); every other species leaves as if
    dissolved, so :meth:`Plant.check` warns about a particulate of its model
    that it leaves out."""

    def separated_solids(self) -> tuple[str, Sequence[str]]:
        """The setting that names them, and the species it separates."""
        ...


@runtime_checkable
class SolidsCountingUnit(Protocol):
    """A unit whose separation depends on the suspended solids it sees (a layered
    clarifier's settling velocity, a thickener's target solids);
    :meth:`Plant.check` warns when it counts some of them twice."""

    def counted_solids(self) -> tuple[str, Mapping[str, float]]:
        """The setting that decides it, and the weight of each species it counts."""
        ...


@dataclass(frozen=True)
class PILoopSettings:
    """The settings units sharing one PI controller must agree on: everything
    but each unit's own ``gain``. Mirrors
    :class:`~aquakin.plant.control.PIController`'s arguments of the same names."""

    measured_species: str
    setpoint: float
    Kp: float
    Ti: float
    Tt: float
    offset: float
    out_min: float
    out_max: float


@dataclass(frozen=True)
class ControlLoop:
    """The PI controller a :class:`ControlLoopSource` needs the plant to add.

    Units returning loops with the same ``kind`` and ``controller_id`` share one
    controller, so they must agree on ``requested_sensor`` and ``settings``.

    Attributes
    ----------
    kind : {"aeration", "dosing"}
        Which messages an error uses, and the
        order controllers are added in (every aeration controller first), which
        fixes their place in the plant's parameter vector.
    controller_id : str
        Groups units onto one controller.
    controller_name : str
        Name of the controller unit the plant adds.
    requested_sensor : str or None
        The sensor as the unit's spec gives it, compared between units sharing
        the controller.
    sensor : str
        Where the controller reads (``requested_sensor`` or its default): a unit,
        or one of its outlets as ``"unit.port"``.
    settings : PILoopSettings
        The controller's setpoint, measured species, tuning and output range.
    signal_name : str
        The signal the controller publishes and the units read.
    model : CompiledModel or None
        The controller's model; ``None`` takes the sensor's.
    tap_first_port : bool
        Read a bare sensor at its first output port, rather than connecting the
        bare unit name (which a sensor with several outlets refuses as
        ambiguous). A sensor naming a port is read there either way.
    """

    kind: Literal["aeration", "dosing"]
    controller_id: str
    controller_name: str
    requested_sensor: str | None
    sensor: str
    settings: PILoopSettings
    signal_name: str
    model: CompiledModel | None
    tap_first_port: bool


@runtime_checkable
class ControlLoopSource(Protocol):
    """A unit that reads a control signal from a feedback loop the plant wires
    for it. ``control_loop()`` returns the :class:`ControlLoop` to add, or
    ``None`` when the unit runs open loop."""

    def control_loop(self) -> ControlLoop | None: ...


@dataclass(frozen=True)
class GroupLayout:
    """What a :class:`UnitGroup` adds to a plant.

    Attributes
    ----------
    units : tuple
        The member units, added in this order.
    connections : tuple of (str, str)
        The internal wiring, ``(source, destination)`` endpoints between members.
    inputs : Mapping[str, str]
        Each input port of the group to the member endpoint ``"unit.port"`` it feeds.
    outputs : Mapping[str, str]
        Each output port of the group to the member endpoint ``"unit.port"`` it is.
    """

    units: tuple
    connections: tuple[tuple[str, str], ...]
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]


@runtime_checkable
class UnitGroup(Protocol):
    """Several units added to a plant as one, with ports of its own.

    :meth:`Plant.add_unit` adds the :meth:`layout`'s units and wiring; the
    group's own endpoints (``"<group>.<port>"``) then stand for the member
    endpoints its layout names, and a flowsheet spec writes the group as one
    unit (an :class:`~aquakin.plant.activated_sludge.ActivatedSludgeTank`'s
    zones). Results, parameters and sensors address the member units by name.
    """

    name: str

    @property
    def input_ports(self) -> list[str]: ...

    @property
    def output_ports(self) -> list[str]: ...

    def layout(self) -> GroupLayout: ...


@runtime_checkable
class ReadBackUnitGroup(UnitGroup, Protocol):
    """A group that can be read back from its member units.

    The members are the plant's units, so an edit reaches them and not the group
    they came from (``Plant.set_temperature``, a zone's ``volume`` assigned). A
    flowsheet spec writes the group :meth:`read_back` gives, so the saved plant
    is the one that is solved.
    """

    def read_back(self, units: Mapping[str, object]) -> tuple[UnitGroup, list[str]]:
        """The group its members now are, and each ``"<member>.<setting>"`` it
        cannot say."""
        ...


@runtime_checkable
class ReagentDosingUnit(Protocol):
    """A unit that doses a reagent into its through-stream from outside the
    plant (:class:`~aquakin.plant.dosing.DosingUnit`). The mass balance counts
    the reagent's mass as an inflow, and the BSM2 evaluation the external-carbon
    cost; both read the neat composition ``reagent.composition``."""

    model: CompiledModel

    @property
    def reagent(self) -> Reagent: ...

    @property
    def required_signals(self) -> tuple[str, ...]:
        """The control signal the dose flow reads; empty for a fixed dose."""
        ...

    def dose_flow(self, signals: dict | None, params=None) -> jnp.ndarray:
        """The dose flow (m³/d) given the signal bus and the unit's parameter
        vector at one step."""
        ...


@runtime_checkable
class PlantTimeUnitAware(Protocol):
    """A unit with rates or built-in constants in a time unit of its own.

    The plant calls ``set_time_unit`` with its time unit (or ``None`` when it
    has none) before building a solve, and the unit converts what it needs to:
    a kinetic unit scales its model's reaction term, a UV reactor turns the
    residence time into seconds from that unit. Every parameter the user
    supplies to a unit (a ``kLa``, a filter time constant, a phase length) is
    already in the plant's time unit and is not converted.
    """

    def set_time_unit(self, time_unit: str | None) -> None: ...


class ModelTimeScaling:
    """Mixin for units whose ``rhs`` evaluates a kinetic model's rates.

    A model's rates are per its own time unit (:attr:`CompiledModel.time_unit`);
    the plant integrates in its own. :meth:`set_time_unit` stores the factor
    between the two and :meth:`_scale_rates` applies it to the reaction term
    (and anything else the model computes per its time unit, such as an ADM1
    digester's gas transfer). The factor is ``1.0`` when the units agree or
    either is unknown, and :meth:`_scale_rates` then returns its argument
    untouched, so a plant on its models' own time unit is unchanged.
    """

    #: The unit's kinetic model, set by the consuming unit (declared here, not stored).
    model: CompiledModel
    _rate_factor: float = 1.0

    def set_time_unit(self, time_unit: str | None) -> None:
        """Set the factor from the model's time unit to the plant's."""
        self._rate_factor = model_rate_factor(self.model, time_unit)

    def _scale_rates(self, term: jnp.ndarray) -> jnp.ndarray:
        """``term`` (per the model's time unit) per the plant's time unit."""
        if self._rate_factor == 1.0:
            return term
        return term * self._rate_factor


def model_rate_factor(model: CompiledModel, time_unit: str | None) -> float:
    """Factor turning ``model``'s rates (per its time unit) into rates per
    ``time_unit``; ``1.0`` when either is unknown or they agree."""
    from aquakin.utils.units import conversion_factor

    native = model.time_unit
    if native is None or time_unit is None or native == time_unit:
        return 1.0
    factor = conversion_factor(f"1/{native}", f"1/{time_unit}")
    return 1.0 if factor is None else float(factor)
