"""Unit groups on a plant: adding one, reading its endpoints, writing it back.

A :class:`~aquakin.plant.units.UnitGroup` (an activated-sludge tank of zones)
is several ordinary units the plant adds and wires as one. The plant keeps each
group with the layout it added (``plant._unit_groups``), so the group's own
endpoints resolve to its members' (:func:`member_endpoint`, called by
``Plant._parse_endpoint`` and :func:`stream_endpoint`) and a flowsheet spec writes the group back as one
unit (:func:`spec_endpoint`, :func:`is_internal`).
"""

from __future__ import annotations

import weakref
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from aquakin.core.hints import did_you_mean
from aquakin.plant.clock_defaults import setting_record
from aquakin.plant.derived import detach, settings
from aquakin.plant.errors import UnknownPortError, WiringError, check_name
from aquakin.plant.units import GroupLayout, ReadBackUnitGroup, UnitGroup

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.plant import Connection, Plant


def _records(group: UnitGroup) -> dict[str, object]:
    """Each setting of ``group`` in the form edits are compared in."""
    return {name: setting_record(value) for name, value in settings(group).items()}


@dataclass(frozen=True, eq=False)
class PlacedGroup:
    """A group added to a plant, with the layout it added.

    ``group`` is a copy made when it was added: the plant runs the members, so
    what is done to the caller's own object (``given``) later is no part of it.
    A sweep changes that object, or a dict it was given, between plants, and the
    change is in the plant built next: ``taken`` holds what a later plant was
    built with, and ``values`` the setting objects to know a shared dict by.
    """

    group: UnitGroup
    layout: GroupLayout
    given: UnitGroup
    values: dict[str, object]
    taken: dict[str, object]

    @classmethod
    def of(cls, group: UnitGroup, layout: GroupLayout) -> PlacedGroup:
        """``group`` as it is now, told to the groups added earlier."""
        placed = cls(detach(group), layout, group, settings(group), {})
        records = _records(group)
        for earlier in list(_PLACED):
            earlier.taken.update({k: r for k, r in records.items() if earlier.shares(placed, k)})
        _PLACED.add(placed)
        return placed

    def shares(self, later: PlacedGroup, name: str) -> bool:
        """Whether ``later`` was added with this group's object, or with the dict or
        list this group still holds as its setting ``name``."""
        if self.given is later.given:
            return True
        value = self.values.get(name)
        return (
            isinstance(value, (dict, list))
            and value is later.values.get(name)
            and value is settings(self.given).get(name)
        )

    def on_its_own(self) -> PlacedGroup:
        """The same group with no tie to the caller's object, for a solution's plant."""
        return replace(self, given=self.group)

    def edited(self) -> list[str]:
        """The settings of the caller's object changed since it was added, but for
        those a plant built later has taken."""
        if self.given is self.group:
            return []
        here, now = _records(self.group), _records(self.given)
        return [k for k in here if now[k] != here[k] and now[k] != self.taken.get(k, here[k])]

    @property
    def members(self) -> tuple[str, ...]:
        """The names of the member units."""
        return tuple(u.name for u in self.layout.units)


#: The groups on the plants now alive (a solution's copy of its plant has none).
_PLACED: weakref.WeakSet[PlacedGroup] = weakref.WeakSet()


def add_unit_group(plant: Plant, group: UnitGroup) -> None:
    """Add a group's member units and internal wiring to ``plant``.

    Every name is checked before anything is added, so a refused group leaves
    the plant as it was.

    Raises
    ------
    ValueError
        If the group's name, or a member's, is already in the plant.
    WiringError
        If a name cannot be an endpoint (see :func:`~aquakin.plant.errors.check_name`).
    """
    check_name("unit", group.name)
    for port in [*group.input_ports, *group.output_ports]:
        check_name(f"port of unit '{group.name}': port", port)
    if group.name in plant.units or group.name in plant._unit_groups:
        raise ValueError(f"Unit '{group.name}' already added")
    if group.name in plant.influents or group.name in plant.named_streams:
        raise WiringError(f"unit name '{group.name}' is already the name of an influent or stream")
    layout = group.layout()
    for unit in layout.units:
        if unit.name in plant.units or unit.name in plant._unit_groups:
            raise ValueError(
                f"unit '{group.name}' adds the unit '{unit.name}', a name already in the plant"
            )
        plant._check_unit_name(unit)
    for unit in layout.units:
        plant.add_unit(unit)
    for source, dest in layout.connections:
        plant.connect(source, dest)
    plant._unit_groups[group.name] = PlacedGroup.of(group, layout)


def member_endpoint(plant: Plant | CompiledPlant, endpoint: str, role: str) -> str:
    """The member endpoint a group's endpoint stands for; any other endpoint unchanged.

    Parameters
    ----------
    plant : Plant
    endpoint : str
        ``"unit.port"`` or a bare ``"unit"``.
    role : str
        ``"source"`` (the group's output ports) or ``"destination"`` (its inputs).

    Raises
    ------
    UnknownPortError
        If the group has no such port.
    WiringError
        If the port is left out and the group has more than one for the role.
    """
    name, _, port = endpoint.partition(".")
    placed = plant._unit_groups.get(name)
    if placed is None:
        return endpoint
    ports = placed.layout.outputs if role == "source" else placed.layout.inputs
    if not port:
        if len(ports) != 1:
            raise WiringError(
                f"Endpoint '{endpoint}' omits the port, but unit '{name}' has {len(ports)} "
                f"{role} ports {list(ports)}; name one explicitly as '{name}.<port>'."
            )
        port = next(iter(ports))
    if port not in ports:
        raise UnknownPortError(
            f"Unit '{name}' has no {role} port '{port}'; available: {list(ports)}."
        )
    return ports[port]


def stream_endpoint(plant: Plant | CompiledPlant, stream: str) -> str:
    """The endpoint ``stream`` stands for, on a unit of the plant.

    Parameters
    ----------
    plant : Plant
    stream : str
        A registered stream name, a ``"unit.port"`` or a unit's name.

    Returns
    -------
    str
        What a registered name was given, or ``stream`` itself; a group's port
        as its member's. Whether the plant has such a unit or port is not
        checked, but for a group's.

    Raises
    ------
    UnknownPortError
        If a group has no such output port.
    WiringError
        If a group is named without a port and has several.
    """
    return member_endpoint(plant, plant.named_streams.get(stream, stream), "source")


def stream_unit(plant: Plant | CompiledPlant, stream: str) -> str:
    """The unit whose outlet ``stream`` is, so whose model labels its species
    (:func:`stream_endpoint`, which raises for a group)."""
    return stream_endpoint(plant, stream).partition(".")[0]


def group_ports(plant: Plant | CompiledPlant, name: str | None = None) -> list[str]:
    """The ``"group.port"`` output endpoints of every group, or of the group ``name``."""
    names = plant._unit_groups if name is None else [name]
    return [f"{n}.{port}" for n in names for port in plant._unit_groups[n].layout.outputs]


def name_hint(plant: Plant | CompiledPlant, name: str, choices: Iterable[str]) -> str:
    """The end of an unknown-stream message: the ports of the group ``name`` is,
    else the ``choices`` close to it (:func:`~aquakin.core.hints.did_you_mean`)."""
    if name in plant._unit_groups:
        return f" '{name}' is a group of units; name its output port: {group_ports(plant, name)}."
    return did_you_mean(name, choices)


def refuse_lost_group_edits(plant: Plant) -> None:
    """Refuse an edit of a group's own object made after it was added.

    The plant solves and saves the member units, which such an edit
    (``tank.internal_recycle = 20000.0``) does not reach. One that says what the
    members already hold is let through.

    Raises
    ------
    WiringError
        Naming the group, the settings edited and the units to edit instead.
    """
    for name, placed in plant._unit_groups.items():
        edited = placed.edited()
        if not edited:
            continue
        now, _ = group_as_solved(plant, name)
        if all(
            setting_record(getattr(now, k)) == setting_record(getattr(placed.given, k))
            for k in edited
        ):
            continue
        raise WiringError(
            f"'{name}' was changed after it was added to the plant ({', '.join(edited)}), which "
            f"solves and saves the units it was added as: {', '.join(placed.members)}. Change "
            f"those (plant.units['{placed.members[0]}']) and undo the change of '{name}', or build "
            "the plant with the changed tank. To prepare another plant, give it a tank (and a conditions dict) of its own."
        )


def group_as_solved(plant: Plant, name: str) -> tuple[UnitGroup, list[str]]:
    """The group ``name`` as the plant solves it, read back from its member
    units (:class:`~aquakin.plant.units.ReadBackUnitGroup`), and each
    ``"<member>.<setting>"`` it cannot say; a group of another kind as it was added."""
    group = plant._unit_groups[name].group
    if not isinstance(group, ReadBackUnitGroup):
        return group, []
    return group.read_back(plant.units)


def group_of(plant: Plant) -> dict[str, str]:
    """Each member unit's name to the name of its group."""
    return {m: name for name, placed in plant._unit_groups.items() for m in placed.members}


def is_internal(plant: Plant, connection: Connection) -> bool:
    """Whether ``connection`` is part of a group's own wiring."""
    group = group_of(plant).get(connection.from_unit or "")
    if group is None:
        return False
    pair = (
        f"{connection.from_unit}.{connection.from_port}",
        f"{connection.to_unit}.{connection.to_port}",
    )
    return pair in plant._unit_groups[group].layout.connections


def spec_endpoint(plant: Plant, unit: str, port: str, role: str) -> str:
    """The endpoint a spec writes for ``unit.port``: the group port it is, if any.

    Raises
    ------
    WiringError
        If ``unit`` is a group member and ``port`` is not one of the group's
        ports: a spec wires a group only through its own ports.
    """
    endpoint = f"{unit}.{port}"
    group = group_of(plant).get(unit)
    if group is None:
        return endpoint
    layout = plant._unit_groups[group].layout
    ports = layout.outputs if role == "source" else layout.inputs
    for outer, inner in ports.items():
        if inner == endpoint:
            return f"{group}.{outer}"
    raise WiringError(
        f"'{endpoint}' is inside unit '{group}' and none of its {role} ports; a spec can "
        f"only wire '{group}' through its ports {list(ports)}"
    )
