"""A compiled plant: a plant's structure, built once and never changed.

A :class:`~aquakin.plant.plant.Plant` is edited: units, connections, influents and
settings can change at any time, so whatever is derived from them can go stale.
:func:`compile_plant` (``Plant.compile``) builds a :class:`CompiledPlant` from it:
its own copy of the units and influents, on the plant's clock, with the controllers
they need, the evaluation order and the layouts worked out once. No edit of the
plant reaches it, and an edit of the compiled plant itself is refused.

``Plant.solve`` and the plant's other solves compile the plant and run on the
result, which the solution then holds, so a solution is read with the plant that
solved it.

What it holds besides its structure are caches, which cost a recomputation when
dropped and never change an answer: the compiled programs, the coloured-Jacobian
patterns and the recycle maps' verdicts, reached by its first solve. The plant
shares them until it is edited, when it gets new ones and the programs of the
compiled plant are dropped.

How a unit is copied
--------------------
A dataclass unit is built again from its settings, so everything it derives from
them is fresh. Where that would give another unit than the plant's own (a setting
that building again converts a second time, a public attribute that no longer has
the value the settings give), it is copied as it stands instead, and keeps what it
derived when it was built; a warning says so where an edit may be without effect
(:func:`_warn_of_kept_values`). A unit that is not a dataclass, or whose class
has an ``__init__`` of its own that takes other arguments, is copied deeply too
(:func:`~aquakin.plant.solved_plant.deep_copy_unit`), and refused when it cannot be
copied. An attribute a unit was given after it was built (``unit.note = "x"``) is copied
along. The models are shared.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import warnings
from typing import TYPE_CHECKING, NamedTuple

import jax

from aquakin.core.model import CompiledModel
from aquakin.core.tracing import is_traced
from aquakin.plant import addressing as _addressing
from aquakin.plant import adjoint_trajectory as _adjoint_trajectory
from aquakin.plant import calibrate as _calibrate
from aquakin.plant import dynamic_solve as _dynamic
from aquakin.plant import engine as _engine
from aquakin.plant import layout as _layout
from aquakin.plant import performance as _performance
from aquakin.plant import plant_check as _plant_check
from aquakin.plant import posterior as _posterior
from aquakin.plant import sensitivity as _sensitivity
from aquakin.plant import spec as _spec
from aquakin.plant import steady_solve as _steady
from aquakin.plant import stream_reading as _stream_reading
from aquakin.plant.clock_defaults import setting_record
from aquakin.plant.derived import (
    Same,
    builds_from_settings,
    detach,
    is_cached_property,
    public_attributes,
    same_value,
    settings,
    snapshot,
    unit_snapshot,
)
from aquakin.plant.errors import WiringError
from aquakin.plant.flow_setpoint import parameter_owners
from aquakin.plant.solve_cache import adopt_replaced_influents, plant_edited, plant_inputs
from aquakin.plant.solved_plant import copy_plant, deep_copy_unit
from aquakin.plant.unit_group import refuse_lost_group_edits
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from collections.abc import Mapping

    from aquakin.plant.plant import Plant
    from aquakin.plant.units import Unit

# What the library itself keeps on a unit besides its fields: the plant's clock,
# told by ``set_time_unit``, and the caches ``derived`` and the setpoints fill.
_CLOCK_STATE = frozenset({"_rate_factor", "_minutes_per_time", "_seconds_per_time", "_clock"})
_CACHES = frozenset({"_setpoint_cache"})
# The model's defaults for the conditions a digester's settings leave out.
_FILLS = frozenset({"_condition_fill"})
_DERIVED_SUFFIX = "_memo"


def compile_plant(self: Plant) -> CompiledPlant:
    """Build the plant's structure once, as a :class:`CompiledPlant`.

    The compiled plant solves, reads and calibrates as this plant does as it now
    stands, and no later edit of this plant changes it. Calling it again returns
    the same object until something it was built from is edited.

    An edit is seen in a setting assigned anew, and in one changed in place that is
    a list, dict, set, array, mutable dataclass or object with plain attributes. It
    is not seen inside a model, a function, a frozen dataclass, an object with
    ``__slots__``, a read-only array or an array of Python objects (assign a new one
    instead), nor in a private attribute (``unit._x``).

    ``Plant.solve`` and the other solves call it, so calling it yourself is only
    needed to keep a plant as it stands and go on editing the ``Plant``.

    Returns
    -------
    CompiledPlant

    Raises
    ------
    WiringError
        If a unit cannot be copied.

    Warns
    -----
    UserWarning
        When a unit that cannot be built again to itself holds a value that its
        settings do not give, or one of your own class was edited and keeps a value
        it worked out before.

    Examples
    --------
    >>> compiled = plant.compile()  # doctest: +SKIP
    >>> sol = compiled.solve(t_span=(0.0, 10.0))  # doctest: +SKIP
    """
    adopt_replaced_influents(self)
    refuse_lost_group_edits(self)  # its copy of a group has no tie to the caller's
    self._build_state_layout()  # settles the controllers and the clock's defaults
    inputs = plant_inputs(self)
    held = self._compiled
    if (
        held is None
        or held[0] != inputs
        or held[1]._solve_cache is not self._solve_cache
        or _was_added_to(self, held[1])
    ):
        if self._solve_cache.taken:
            plant_edited(self)  # another compiled plant holds its caches
        held = (inputs, CompiledPlant(self))
        for name, kept in held[1]._copied_units.items():
            _warn_of_kept_values(name, self.units[name], kept, self._units_as_built.get(name))
        self._units_as_built = {
            n: as_built(self.units[n]) for n, s in inputs.units if not _holds_tracer(s)
        }
        # A traced setting must not outlive its trace.
        self._compiled = None if _holds_tracer(inputs) else held
    compiled = held[1]
    self._parameter_layout = compiled._parameter_layout  # the plant's own reads take it
    compiled.influent_endpoint = self.influent_endpoint
    compiled.design_flow = self.design_flow
    compiled.effluent_endpoint = self.effluent_endpoint
    _name_own_methods(compiled, _own_methods(self))
    return compiled


def _own_methods(plant: Plant) -> dict:
    """``{name: method}`` of the caller's own methods that the compiled plant has too:
    those a subclass of ``Plant`` overrides, and those assigned on the plant."""
    package = __name__.partition(".")[0]
    held = dict(vars(plant))
    for cls in type(plant).__mro__:
        if cls.__module__.partition(".")[0] not in (package, "builtins"):
            held = {**vars(cls), **held}
    return {
        n: method
        for n, method in held.items()
        if n[:2] != "__" and callable(getattr(CompiledPlant, n, None))
    }


def _name_own_methods(compiled: CompiledPlant, own: dict) -> None:
    """Warn at the first call on ``compiled`` of each method in ``own``.

    It has the package's functions, so a method that a subclass of ``Plant``
    overrides, or that was assigned on the plant, is not the one a solve calls. Only
    a call shows that it mattered: a ``solve`` of the caller's own is used when they
    call it, and not when a fit does.
    """
    if own == compiled._own_methods:
        return
    for name in compiled._own_methods:
        del compiled.__dict__[name]
    compiled._own_methods = own
    for name in own:
        method = getattr(compiled, name)
        compiled.__dict__[name] = _named_when_called(compiled.name, name, method)


def _named_when_called(plant_name: str, name: str, method):
    """``method``, with a warning at its first call that the caller's own is not used."""
    told = False

    @functools.wraps(method)
    def called(*args, **kwargs):
        nonlocal told
        if not told:
            told = True
            warnings.warn(
                f"plant '{plant_name}' has its own '{name}', which is not used here: a solve or "
                f"a fit runs on a CompiledPlant, which has Plant's own. Give it what the method "
                f"changes as an argument instead, such as y0= or params=",
                UserWarning,
                skip_file_prefixes=USER_CALL_SKIP,
            )
        return method(*args, **kwargs)

    return called


class CompiledPlant:
    """A plant's structure, built once by ``Plant.compile`` and never changed.

    It has the solving, reading, calibrating and saving methods of
    :class:`~aquakin.plant.plant.Plant`, and none that edits: change the ``Plant``
    and compile it again. A setting changed on one of its units is refused at the
    next use. The stream names, the labels and the endpoints are the plant's own,
    since they say how it is read, not what it is.

    Attributes
    ----------
    name : str
    units : Mapping
        Its own units by name, derived controllers included.
    connections : tuple of Connection
    influents : Mapping
        The influents, on the plant's clock.
    """

    def __init__(self, plant: Plant) -> None:
        # The units that keep a value their settings do not give.
        self._copied_units: dict[str, _Kept] = {}
        work = copy_plant(plant, functools.partial(_rebuilt_unit, self._copied_units))
        # The structure, derived once on the private copy.
        work._structure_changed()
        work._build_state_layout()
        work._build_parameter_layout()
        self._copied_from = plant

        self.name = work.name
        self.units: Mapping[str, Unit] = _layout.ReadOnlyMapping(work.units)
        self.connections = tuple(work.connections)
        self.influents = _layout.ReadOnlyMapping(work.influents)
        self.temperature_model = work.temperature_model
        self.recycle_passes = work.recycle_passes
        self.recycle_tol = work.recycle_tol
        self.recycle_max_passes = work.recycle_max_passes
        self._declared_time_unit = work._declared_time_unit
        self._parameter_defaults = _layout.ReadOnlyMapping(work._parameter_defaults)
        self._misread_defaults = work._misread_defaults
        self._COLORED_MIN_STATES = work._COLORED_MIN_STATES

        self.named_streams = plant.named_streams
        self.labels = plant.labels
        self.influent_endpoint = plant.influent_endpoint
        self.design_flow = plant.design_flow
        self.effluent_endpoint = plant.effluent_endpoint

        self._insertion_order = tuple(work._insertion_order)
        self._unit_order = tuple(work._unit_order)
        self._unit_groups = _layout.ReadOnlyMapping(work._unit_groups)
        self._derived_units = frozenset(work._derived_units)
        self._derived_settings = _layout.ReadOnlyMapping(work._derived_settings)
        self._influents_added = _layout.ReadOnlyMapping(work._influents_added)
        self._influents_put = _layout.ReadOnlyMapping(work._influents_put)
        self._topology = work._topology
        self._state_map = work._state_map
        self._parameter_layout = work._parameter_layout
        self._inputs_by_unit = work._inputs_by_unit
        self._signal_order = work._signal_order

        # The plant's caches, which it shares until its next edit gives it new ones.
        self._recycle = plant._recycle
        self._recycle.plant = self
        self._colored = plant._colored
        self._colored.plant = self
        self._solve_cache = plant._solve_cache
        self._solve_cache.taken = True
        self._checked_once = plant._checked_once
        self._params_unit_cache = None
        self._own_methods: dict = {}
        self._built_from = plant_inputs(self)

    def __deepcopy__(self, memo: dict) -> CompiledPlant:
        """A copy with a record of its own: a copied array is another object, and one
        that could not be written to can be, so the record copied would not match."""
        self._refuse_edits()
        out = object.__new__(type(self))
        memo[id(self)] = out
        own = self._own_methods
        kept = {k: v for k, v in vars(self).items() if k not in own and k != "_own_methods"}
        out.__dict__.update({k: copy.deepcopy(v, memo) for k, v in kept.items()})
        out._built_from = plant_inputs(out)
        out._own_methods = {}
        _name_own_methods(out, own)
        return out

    def __getattr__(self, name: str):
        """Say where a plant is edited, for a method that only a ``Plant`` has."""
        plant = self.__dict__.get("_copied_from")
        if not name.startswith("_") and callable(getattr(type(plant), name, None)):
            raise AttributeError(
                f"a CompiledPlant has no '{name}', since it is never changed: call it on the "
                f"Plant it was compiled from, and solve or compile that again",
                name=name,
                obj=self,
            )
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'", name=name, obj=self
        )

    def _refuse_edits(self) -> None:
        """Refuse a compiled plant one of whose parts was changed in place.

        What each layout builder of a compiled plant does instead of building:
        the layouts are those it was compiled with, so nothing is derived again,
        and an edit that would need it is refused rather than half applied.
        """
        now = plant_inputs(self)
        if now == self._built_from:
            return
        changed = [
            name
            for name, unit in self.units.items()
            if unit_snapshot(unit) != dict(self._built_from.units).get(name)
        ]
        what = f"unit '{changed[0]}'" if changed else "the plant"
        raise WiringError(
            f"{what} was changed on a compiled plant, which is never changed: edit the Plant "
            f"it was compiled from, and compile it again (plant.compile())"
        )

    def _finalize_topology(self) -> None:
        """Check that nothing was edited; the evaluation order is worked out already."""
        self._refuse_edits()

    def _build_state_layout(self) -> None:
        """Check that nothing was edited; the state layout is built already."""
        self._refuse_edits()

    def _build_parameter_layout(self) -> _layout.ParameterLayout:
        """Check that nothing was edited; the parameter layout is built already."""
        self._refuse_edits()
        return self._parameter_layout

    def _settle_inputs(self) -> None:
        """Check that nothing was edited; the influents and clock defaults are settled already."""
        self._refuse_edits()

    def _solution_plant(self) -> CompiledPlant:
        """The plant its solves run on and its solutions hold: itself, since it never changes."""
        return self

    # ----- the plant's own functions, on this structure

    _recycle_conns = property(_layout._recycle_conns)
    _recycle_keys = property(_layout._recycle_keys)
    _recycle_seeds = property(_layout._recycle_seeds)
    _state_layout = property(_layout._state_layout)
    _temperature_units = property(_layout._temperature_units)
    _temperature_block = property(_layout._temperature_block)
    _total_state_size = property(_layout._total_state_size)
    _parameter_owners = parameter_owners
    _ordered_models = _addressing._ordered_models
    time_unit = property(_addressing.time_unit)
    _unit_flow_defaults = staticmethod(_addressing._unit_flow_defaults)
    _coerce_params = _addressing._coerce_params
    _parse_endpoint = _addressing._parse_endpoint
    default_parameters = _addressing.default_parameters
    _plant_param_index = _addressing._plant_param_index
    parameter_names = _addressing.parameter_names
    parameter_index = _addressing.parameter_index
    parameter_values = _addressing.parameter_values
    _unit_or_raise = _addressing._unit_or_raise
    list_units = _addressing.list_units
    list_ports = _addressing.list_ports
    activated_sludge_reactors = _addressing.activated_sludge_reactors
    _is_concentration_unit = staticmethod(_addressing._is_concentration_unit)
    list_species = _addressing.list_species
    _default_atol = _addressing._default_atol
    initial_state = _addressing.initial_state
    state_names = _addressing.state_names
    _named_positions = _addressing._named_positions
    named_state = _addressing.named_state
    state_from_named = _addressing.state_from_named
    states_by_unit = _addressing.states_by_unit
    list_streams = _addressing.list_streams
    _params_for_unit = _engine._params_for_unit
    _slice_unit_params = _engine._slice_unit_params
    _split_state = _engine._split_state
    _temperatures_by_unit = _engine._temperatures_by_unit
    _resolve_streams = _engine._resolve_streams
    outputs_at = _engine.outputs_at
    derivative = _engine.derivative
    _rhs = _engine._rhs
    _unit_inputs_and_signals = _engine._unit_inputs_and_signals
    _compute_signals = _engine._compute_signals
    signals_at = _engine.signals_at
    _sweep_outputs = _engine._sweep_outputs
    _warn_if_flow_nonaffine = _engine._warn_if_flow_nonaffine
    _collect_inputs = _engine._collect_inputs
    _unit_operating_pH = _engine._unit_operating_pH
    _stream_sweep = _stream_reading._stream_sweep
    stream = _stream_reading.stream
    effluent_stream = _stream_reading.effluent_stream
    digester_gas = _stream_reading.digester_gas
    mass_balance = _stream_reading.mass_balance
    sludge_age = _stream_reading.sludge_age
    colored_jacobian_decision = _dynamic.colored_jacobian_decision
    solve = _dynamic.solve
    check = _plant_check.check
    check_units = _plant_check.check_units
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
    _build_jitted_forward_fast = _dynamic._build_jitted_forward_fast
    _esdirk_stable_adjoint = _dynamic._esdirk_stable_adjoint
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
    _parse_operating = _sensitivity._parse_operating
    steady_state_sensitivity = _sensitivity.steady_state_sensitivity
    steady_state_dgsm = _sensitivity.steady_state_dgsm
    solve_sensitivity = _sensitivity.solve_sensitivity
    dynamic_sensitivity = _sensitivity.dynamic_sensitivity
    dynamic_dgsm = _sensitivity.dynamic_dgsm
    adjoint_trajectory = _adjoint_trajectory.adjoint_trajectory
    calibrate = _calibrate.calibrate_plant
    sample_posterior = _posterior.sample_posterior_plant
    evaluate = _performance.evaluate_plant
    to_spec = _spec.plant_to_spec


def _holds_tracer(record) -> bool:
    """Whether a snapshot was taken of a setting that is traced."""
    if isinstance(record, Same):
        return is_traced(record.obj)
    return isinstance(record, tuple) and any(_holds_tracer(item) for item in record)


class _Kept(NamedTuple):
    """What a compiled plant's copy of a unit holds that its settings do not give:
    ``{public attribute: what they give}``, and the attributes that cannot be told
    from them."""

    given: dict[str, object]
    names: list[str]


class AsBuilt(NamedTuple):
    """A record of a unit: the unit, and a snapshot of each of its settings and of each
    value it holds besides them."""

    unit: object
    given: dict[str, object]
    held: dict[str, object]


def _rebuilt_unit(copied: dict[str, _Kept], name: str, unit):
    """A compiled plant's own copy of a unit (see the module docstring), with
    what it keeps that its settings do not give in ``copied``.

    A plant first compiled inside ``jax.jit`` outlives that trace, so what the
    unit derives from its settings is computed at once, not traced. A unit with
    a traced setting is built within the trace, and not kept after it.
    """
    if _holds_tracer(unit_snapshot(unit)):
        return _build_again(copied, name, unit)
    with jax.ensure_compile_time_eval():
        return _build_again(copied, name, unit)


def _build_again(copied: dict[str, _Kept], name: str, unit):
    """The unit built from its own settings, or copied where that gives another unit.

    ``copied[name]`` is what the copy keeps. When a setting itself is converted again,
    what is built from it says nothing, so every other attribute is named there.
    """
    if not _is_built_from_its_settings(unit):
        copied[name] = _Kept({}, sorted(_held(unit)))
        return deep_copy_unit(name, unit)
    init = {f.name for f in dataclasses.fields(unit) if f.init}
    with warnings.catch_warnings():
        # Its warnings were given when the user built it.
        warnings.simplefilter("ignore")
        built = dataclasses.replace(unit, **{k: detach(getattr(unit, k)) for k in init})
    if not same_value(settings(unit), settings(built)):
        copied[name] = _Kept({}, sorted(_held(unit)))
        return deep_copy_unit(name, unit)
    fresh = public_attributes(built)
    other = {
        k: fresh[k]
        for k, v in public_attributes(unit).items()
        if k in fresh and not same_value(v, fresh[k])
    }
    if not other:
        added = _added_attributes(unit, built)
        vars(built).update(detach(added))
        copied[name] = _Kept({}, sorted(k for k in added if k.startswith("_")))
        return built
    copied[name] = _Kept(other, [])
    return deep_copy_unit(name, unit)


def _is_built_from_its_settings(unit) -> bool:
    """Whether ``unit``'s constructor takes its settings and nothing else.

    Stricter than :func:`~aquakin.plant.derived.builds_from_settings`, which allows a
    further argument with a default: the unit does not keep what it was given there,
    so one built again could differ from it.
    """
    if not builds_from_settings(unit):
        return False
    init = {f.name for f in dataclasses.fields(unit) if f.init}
    return inspect.signature(type(unit)).parameters.keys() <= init


def _warn_of_kept_values(name: str, unit, kept: _Kept, before: AsBuilt | None) -> None:
    """Say which value the solves use where an edit of a unit may do nothing.

    Parameters
    ----------
    name : str
        The unit's name.
    unit : object
        The plant's own unit.
    kept : _Kept
        What its compiled copy holds that its settings do not give.
    before : AsBuilt or None
        What :func:`as_built` gave when the unit was added or last compiled.
    """
    kind = type(unit).__name__
    now = as_built(unit)
    unchanged = [
        k
        for k in kept.names
        if before is None or before.held.get(k, now.held.get(k)) == now.held.get(k)
    ]
    if kept.given:
        key, value = next(iter(kept.given.items()))
        message = (
            f"'{key}' is {getattr(unit, key)!r}, but its settings now give {value!r}. The solve "
            f"uses the former: if you changed a setting it comes from, that change has no effect "
            f"on it. Set '{key}' too, or let {kind} work it out where it is used"
        )
    elif unchanged and before is not None and before.unit is unit and before.given != now.given:
        message = (
            f"a setting was changed, but '{unchanged[0]}', which it keeps from before, was not. "
            f"If that comes from the setting, the change has no effect on it: let {kind} work it "
            f"out where it is used"
        )
    else:
        return
    warnings.warn(
        f"unit '{name}' ({kind}): {message}", UserWarning, skip_file_prefixes=USER_CALL_SKIP
    )


def as_built(unit) -> AsBuilt:
    """What a unit holds now, to tell later which of its values an edit of its settings
    left as it was. A default a plant fills in on its clock is recorded as not set:
    filling it in is not an edit."""
    return AsBuilt(
        unit,
        {k: setting_record(v) for k, v in settings(unit).items()},
        {k: snapshot(v) for k, v in _held(unit).items()},
    )


def _held(unit) -> dict[str, object]:
    """What a unit holds besides its settings, its models and the library's own state."""
    given = settings(unit)
    return {
        k: v
        for k, v in vars(unit).items()
        if k not in given and not _is_library_state(k) and not isinstance(v, CompiledModel)
    }


def _was_added_to(plant: Plant, compiled: CompiledPlant) -> bool:
    """Whether a unit was given a private attribute, which no record holds, since."""
    return any(
        dataclasses.is_dataclass(u) and _added_attributes(u, compiled.units[n])
        for n, u in plant.units.items()
    )


def _added_attributes(unit, built) -> dict:
    """The attributes ``unit`` holds and ``built``, a copy built again, does not.

    One a unit was given after it was built (``unit.note = "x"``), or keeps from its
    first use. A private one worked out inside a trace is left out: it would outlive
    the trace, and is worked out again.
    """
    return {
        k: v
        for k, v in vars(unit).items()
        if k not in vars(built)
        and not _is_library_state(k)
        and not is_cached_property(unit, k)
        and not (k.startswith("_") and _holds_tracer(snapshot(v)))
    }


def _is_library_state(attribute: str) -> bool:
    return attribute in _CLOCK_STATE | _CACHES | _FILLS or attribute.endswith(_DERIVED_SUFFIX)
