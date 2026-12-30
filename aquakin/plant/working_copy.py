"""The private copy of a plant that everything derived from the plant is worked out on.

A :class:`~aquakin.plant.plant.Plant` is what its user edits, and is only ever read.
Its layouts, the controllers its units' loops need, its influents on its clock and
the per-day defaults of its units are worked out on a copy (:func:`working_copy`),
which its methods run on. The copy is made again when anything the plant is built
from was edited (:func:`~aquakin.plant.solve_cache.plant_inputs`), so nothing
derived can go stale and nothing derived reaches the user's own objects.
A :class:`~aquakin.plant.compiled.CompiledPlant` is the copy's finished structure.

The copy shares what cannot change (the models, read-only arrays), the plant's
caches and its names (the streams, the labels), and copies the rest.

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
import inspect
import warnings
from typing import TYPE_CHECKING, NamedTuple

import jax

from aquakin.core.model import CompiledModel
from aquakin.core.tracing import is_traced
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
from aquakin.plant.layout import Layouts
from aquakin.plant.solve_cache import (
    plant_edited,
    plant_inputs,
    refuse_impossible_settings,
)
from aquakin.plant.unit_group import refuse_lost_group_edits
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.plant.plant import Plant

# What the library itself keeps on a unit besides its fields: the plant's clock,
# told by ``set_time_unit``, and the caches ``derived`` and the setpoints fill.
_CLOCK_STATE = frozenset({"_rate_factor", "_minutes_per_time", "_seconds_per_time", "_clock"})
_CACHES = frozenset({"_setpoint_cache"})
# The model's defaults for the conditions a digester's settings leave out.
_FILLS = frozenset({"_condition_fill"})
_DERIVED_SUFFIX = "_memo"


def working_copy(self: Plant) -> Plant:
    """The copy of the plant its structure is worked out on, bound as ``Plant._structure``.

    The same one until something the plant is built from is edited; then the
    programs compiled for the plant are dropped too. The copy of a plant with a
    traced setting is not kept, since it must not outlive the trace.

    Raises
    ------
    WiringError
        If an influent was deleted from ``plant.influents`` while still wired, a
        tank's own object was edited after it was added, or a unit cannot be copied.
    ValueError
        If a unit's constructor refuses its settings.
    """
    if self._copied_from is not None:
        return self
    refuse_deleted_influents(self)
    refuse_lost_group_edits(self)  # its copy of a group has no tie to the caller's
    inputs = plant_inputs(self)
    held = self._working
    if (
        held is None
        or held[0] != inputs
        or held[1]._solve_cache is not self._solve_cache
        or _was_added_to(self, held[1])
    ):
        refuse_impossible_settings(self)
        cache = self._solve_cache
        if cache.taken or cache.shared_inputs not in (None, inputs):
            plant_edited(self)  # another copy holds its caches, or another plant's spec
        for series in self.influents.values():
            series.recheck()  # one edited since it was built is what the caller now gives
        held = (plant_inputs(self), _copy(self))
        self._working = None if _holds_tracer(inputs) else held
    work = held[1]
    work.influent_endpoint = self.influent_endpoint
    work.effluent_endpoint = self.effluent_endpoint
    work.design_flow = self.design_flow
    return work


def refuse_deleted_influents(plant: Plant) -> None:
    """Refuse an influent deleted from ``plant.influents`` while it is still wired.

    Raises
    ------
    WiringError
        Naming the influent and ``Plant.remove_influent``, which takes its wiring too.
    """
    for c in plant.connections:
        if c.from_unit is None and c.from_port not in plant.influents:
            raise WiringError(
                f"The influent {c.from_port!r} was deleted from plant.influents, but it is still "
                f"wired to the plant, so a solve or a saved spec would still feed it. "
                f"Remove a feed with plant.remove_influent({c.from_port!r}) instead."
            )


def _copy(plant: Plant) -> Plant:
    """A copy of ``plant`` that no edit of it reaches, with its caches and names."""
    out = copy.copy(plant)
    out._copied_from = plant
    kept: dict[str, _Kept] = {}
    out.units = {name: _rebuilt_unit(kept, name, unit) for name, unit in plant.units.items()}
    for name, held in kept.items():
        _warn_of_kept_values(name, plant.units[name], held, plant._units_as_built.get(name))
    plant._units_as_built = {
        n: as_built(u) for n, u in plant.units.items() if not _holds_tracer(unit_snapshot(u))
    }
    out.connections = [
        dataclasses.replace(c, translator=detach(c.translator)) for c in plant.connections
    ]
    out.temperature_model = detach(plant.temperature_model)
    out._influents_added = {n: detach(s) for n, s in plant.influents.items()}
    out.influents = dict(out._influents_added)
    out._insertion_order = list(plant._insertion_order)
    out._layouts = plant._layouts = Layouts(plant._insertion_order)
    out._unit_groups = {n: placed.on_its_own() for n, placed in plant._unit_groups.items()}
    out._parameter_defaults = dict(plant._parameter_defaults)
    out._structure_settled = False
    out._on_clock = False
    out._working = out._compiled = None
    out._solve_cache.taken = True
    out._recycle.plant = out
    out._colored.plant = out
    return out


def deep_copy_unit(name: str, unit):
    """A deep copy of a unit that is not a dataclass, its models shared.

    A unit that cannot be copied is refused, never shared instead: an edit of it
    would then reach the copy.

    Raises
    ------
    WiringError
        If the unit cannot be copied.
    """
    models = {id(v): v for v in vars(unit).values() if isinstance(v, CompiledModel)}
    try:
        return copy.deepcopy(unit, models)
    except Exception as exc:
        raise WiringError(
            f"unit '{name}' ({type(unit).__name__}) cannot be copied ({exc}), so its plant's "
            f"solutions could not be read once it is edited. Make the unit a dataclass, or "
            f"define its __deepcopy__."
        ) from exc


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


def _was_added_to(plant: Plant, work: Plant) -> bool:
    """Whether a unit was given a private attribute, which no record holds, since."""
    return any(
        dataclasses.is_dataclass(u) and _added_attributes(u, work.units[n])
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
