"""Defaults stated per day, given on the plant's clock.

Some unit settings default to a published number in day units: the BSM2 DO
loop's PI tuning and kLa bounds (``Aeration``), the dosing PI defaults
(``DosingUnit``), the headspace transfer and outflow coefficients
(``HeadspaceDigesterUnit``), the settling models' re-mixing rate. Every value a
user gives is on the plant's clock, so these defaults must be too: on an hour
clock ``kla_max`` is 360/d, which is 15/h, not 360/h.

Such a field is declared with :func:`day_default`: its default is ``None``,
meaning "the per-day value on the plant's clock", and the field's metadata
holds the per-day value and the power of time in its unit (``-1`` for a rate,
``+1`` for a time). The plant fills them in (:func:`fill_plant`) before it
reads a unit, and the spec writer writes the filled value, so a saved plant
holds the number it ran with. On a day clock the filled value is the per-day
default itself, bit for bit. A unit used outside a plant has no clock and
reads the per-day value (:func:`day_value`).

The plant holds the unit it was given, not a copy, so a setting changed after
``add_unit`` reaches the plant. A filled value is therefore marked
(:class:`FilledDefault`): a unit added to a second plant, on another clock, has
it filled again, while a number the user gave stays. The unit reads the clock of
the plant that used it last, for its defaults as for its model's rates, and each
plant puts its units back on its own clock before it reads them
(:func:`fill_plant`, :func:`tell_clock`).

A function's time argument whose default is stated in days has a :class:`Days` as its
default, which the function reads through :func:`time_on_clock`.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import numpy as np

from aquakin.plant._constants import per_day
from aquakin.plant.derived import settings, snapshot
from aquakin.plant.units import PlantTimeUnitAware

#: The field metadata key: ``(value per day, power of time in its unit)``.
PER_DAY = "per_day"


class FilledDefault(float):
    """A per-day default a plant filled in on its clock: the number, marked as not the user's.

    Arithmetic on it gives a plain ``float``, which is then a value the user gave.
    """

    __slots__ = ()


class Days(float):
    """The default of a function's time argument, in days whatever the plant's clock.

    Written as ``Days(1000)`` in the signature, so that ``help`` states the default with
    its unit. A number a caller passes is a plain number, on the plant's clock;
    :func:`time_on_clock` tells the two apart.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return f"Days({float(self):g})"


def _unset(value) -> bool:
    """Whether a per-day field holds no value of the user's: ``None``, or one a plant filled in."""
    return value is None or isinstance(value, FilledDefault)


def day_default(value: float, time_power: int) -> Any:
    """A dataclass field whose default is ``value``, stated per day, on the plant's clock.

    Parameters
    ----------
    value : float
        The default in day units.
    time_power : int
        The power of time in the setting's unit: ``-1`` for a rate (1/d,
        m³/d), ``+1`` for a time (d).

    Returns
    -------
    dataclasses.Field
        A field defaulting to ``None`` that carries the per-day default.
    """
    return dataclasses.field(default=None, metadata={PER_DAY: (float(value), int(time_power))})


def on_clock(value: float, time_power: int, time_unit: str | None) -> float:
    """A value stated in day units, expressed on ``time_unit``.

    Parameters
    ----------
    value : float
        The value in day units.
    time_power : int
        The power of time in its unit (``-1`` for a rate, ``+1`` for a time).
    time_unit : str or None
        The plant's clock; ``None`` or ``"d"`` returns ``value`` unchanged.

    Returns
    -------
    float
        ``value`` on ``time_unit``: a rate of 360/d is 15/h, a time of 0.002 d
        is 0.048 h.

    Raises
    ------
    ValueError
        If ``time_unit`` is not a unit of time.
    """
    # Concrete also inside a traced solve, which reads the units again.
    with jax.ensure_compile_time_eval():
        units_per_day = float(np.asarray(per_day(1.0, time_unit)))  # 1/time_unit in 1/d: 24 for h
    if units_per_day == 1.0:
        return value
    return value * units_per_day**time_power


def time_on_clock(time: float, time_unit: str | None) -> float:
    """``time`` on ``time_unit``: converted if it is a :class:`Days` default, else as given."""
    return on_clock(float(time), 1, time_unit) if isinstance(time, Days) else time


def _per_day_fields(obj) -> list[dataclasses.Field]:
    return [f for f in dataclasses.fields(obj) if PER_DAY in f.metadata]


def _field_on_clock(f: dataclasses.Field, time_unit: str | None) -> FilledDefault:
    """The per-day default of field ``f`` on ``time_unit``."""
    value, time_power = f.metadata[PER_DAY]
    return FilledDefault(on_clock(value, time_power, time_unit))


def _unfilled(obj, time_unit: str | None) -> dict[str, FilledDefault]:
    """Each per-day field of ``obj`` the user has not set that does not hold its
    default on ``time_unit``, with that default."""
    wanted = {
        f.name: _field_on_clock(f, time_unit)
        for f in _per_day_fields(obj)
        if _unset(getattr(obj, f.name))
    }
    return {name: value for name, value in wanted.items() if getattr(obj, name) != value}


def is_day_default(obj, name: str) -> bool:
    """Whether field ``name`` of the dataclass ``obj`` is declared with :func:`day_default`."""
    return dataclasses.is_dataclass(obj) and any(f.name == name for f in _per_day_fields(obj))


def day_value(obj, name: str) -> float:
    """Field ``name`` of ``obj``, or its per-day default when unset.

    What a unit used outside a plant (no clock) reads; inside a plant the
    field is already filled (:func:`fill_plant`).
    """
    value = getattr(obj, name)
    if value is not None:
        return value
    return next(f for f in dataclasses.fields(obj) if f.name == name).metadata[PER_DAY][0]


def with_clock_defaults(obj, time_unit: str | None):
    """``obj`` with each unset per-day field set to its default on ``time_unit``.

    Parameters
    ----------
    obj : dataclass instance
        A setting (an :class:`~aquakin.plant.cstr.Aeration`, a settling model).
    time_unit : str or None
        The plant's clock.

    Returns
    -------
    dataclass instance
        A copy with the defaults filled in, or ``obj`` itself when every one
        unset is on that clock already.
    """
    changes = _unfilled(obj, time_unit)
    return dataclasses.replace(obj, **changes) if changes else obj


def without_clock_defaults(obj):
    """``obj`` with each per-day default a plant filled in unset again: the
    setting as the user gave it, the same on every clock.

    Parameters
    ----------
    obj : dataclass instance
        A setting (:func:`with_clock_defaults`).

    Returns
    -------
    dataclass instance
        A copy with those fields ``None``, or ``obj`` itself when it has none.
    """
    filled = [
        f.name for f in _per_day_fields(obj) if isinstance(getattr(obj, f.name), FilledDefault)
    ]
    return dataclasses.replace(obj, **dict.fromkeys(filled)) if filled else obj


def setting_record(value) -> object:
    """The :func:`~aquakin.plant.derived.snapshot` of a setting, a per-day default a
    plant filled in counted as unset, so filling one in is not an edit."""
    if isinstance(value, FilledDefault):
        return snapshot(None)
    if dataclasses.is_dataclass(value) and not isinstance(value, type) and _per_day_fields(value):
        return type(value), snapshot(settings(without_clock_defaults(value)))
    return snapshot(value)


def fill_mapping(cls, mapping: dict, time_unit: str | None) -> dict:
    """A dataclass's plain arguments with each unset per-day one given on ``time_unit``.

    The plain-data counterpart of :func:`with_clock_defaults`, for a spec's
    settings: an argument of ``cls`` declared with :func:`day_default` that
    ``mapping`` holds as ``None`` becomes its default on the clock.

    Parameters
    ----------
    cls : type
        The dataclass the arguments are for.
    mapping : dict
        Its arguments, every one present (a filled form).
    time_unit : str or None
        The plant's clock.

    Returns
    -------
    dict
        A copy of ``mapping`` with those arguments set.
    """
    out = dict(mapping)
    for f in _per_day_fields(cls):
        if f.name in out and out[f.name] is None:
            out[f.name] = float(_field_on_clock(f, time_unit))
    return out


def fill_unit(unit, time_unit: str | None) -> None:
    """Fill a unit's unset per-day fields, and those of the settings it holds, in place.

    A field another plant filled on another clock is filled again.
    A field of the unit itself is set, and so is one of a setting it holds that is
    a dataclass with such fields (a settling model): the user may hold that object
    and edit it later, as they may the unit. A frozen setting (an aeration), which
    no one can edit, is replaced by its filled copy (:func:`with_clock_defaults`).
    A unit that is not a dataclass has none.
    """
    if not dataclasses.is_dataclass(unit):
        return
    _fill(unit, time_unit)
    for f in dataclasses.fields(unit):
        value = getattr(unit, f.name)
        if not dataclasses.is_dataclass(value) or isinstance(value, type):
            continue
        if not type(value).__dataclass_params__.frozen:  # pyright: ignore[reportAttributeAccessIssue]  # set by @dataclass, not declared
            _fill(value, time_unit)
        elif (filled := with_clock_defaults(value, time_unit)) is not value:
            setattr(unit, f.name, filled)


def _fill(obj, time_unit: str | None) -> None:
    """Set each unset per-day field of ``obj`` to its default on ``time_unit``."""
    for name, default in _unfilled(obj, time_unit).items():
        setattr(obj, name, default)


def fill_plant(plant) -> None:
    """Fill every unit's and unit group's unset per-day defaults on the plant's clock.

    Called before the plant reads its units (``materialize_control_loops``, the
    first step of every solve and layout read) and before ``to_spec`` writes
    them, so a run and a saved plant use the same numbers.
    """
    time_unit = plant.time_unit
    groups = [record.group for record in plant._unit_groups.values()]
    for unit in [*plant.units.values(), *groups]:
        fill_unit(unit, time_unit)


def tell_clock(plant) -> None:
    """Tell each unit whose own constants depend on the plant's clock what it is.

    Done before every read of the units, not once: a unit that is on another
    plant too was last told that plant's clock.
    """
    time_unit = plant.time_unit
    for unit in plant.units.values():
        if isinstance(unit, PlantTimeUnitAware):
            unit.set_time_unit(time_unit)
