"""Wiring rules: each input port fed once, each material outlet consumed once.

The plant resolves a unit's inputs as ``{port: stream}``, so a second stream
wired into one input port would replace the first (its whole flow and load
lost), and an outlet wired to two material inlets would hand each of them the
outlet's full flow (mass made from nothing). :meth:`Plant.connect
<aquakin.plant.plant.Plant.connect>` and :meth:`~aquakin.plant.plant.Plant.add_influent`
refuse both (owner's decision on #1317), :meth:`~aquakin.plant.plant.Plant.add_unit`
refuses a unit that names one port twice, and :meth:`~aquakin.plant.plant.Plant.check`
reports any that reached the plant's connections another way.

A **tap** is exempt: a connection into a unit with no material outlet (a
:class:`~aquakin.plant.sensor.Sensor`, a controller) reads the stream and
carries none of it on, so an outlet may feed one material inlet and any
number of taps.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from aquakin.core.hints import did_you_mean
from aquakin.plant.errors import UnknownUnitError, WiringError, check_name

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.plant import Plant

__all__ = [
    "check_port_names",
    "feed_endpoint",
    "refuse_doubled",
    "remove_influent",
    "wiring_errors",
]


def check_port_names(unit) -> None:
    """Refuse a unit port name the plant's addressing cannot read
    (:func:`~aquakin.plant.errors.check_name`), or one named twice.

    Raises
    ------
    WiringError
        If a port name repeats among the unit's inputs or among its outputs.
    """
    for port in [*unit.input_ports, *unit.output_ports]:
        check_name(f"port of unit '{unit.name}': port", port)
    for side, ports in (("input", unit.input_ports), ("output", unit.output_ports)):
        repeated = sorted(p for p, n in Counter(ports).items() if n > 1)
        if repeated:
            raise WiringError(
                f"unit '{unit.name}' names its {side} port {', '.join(map(repr, repeated))} "
                f"more than once; give each port a name of its own"
            )


def _is_tap(plant: Plant, unit: str) -> bool:
    """Whether a connection into ``unit`` only reads the stream (no material outlet)."""
    return not plant.units[unit].output_ports


def _feeder(connection) -> str:
    if connection.from_unit is None:
        return f"influent '{connection.from_port}'"
    return f"{connection.from_unit}.{connection.from_port}"


def feed_endpoint(plant: Plant, endpoint: str) -> tuple[str, str]:
    """The ``(unit, port)`` an influent's ``to=`` names, refused when fed already
    (before the influent is registered, so a refusal leaves the plant as it was).

    Raises
    ------
    WiringError
        If another stream already feeds that port.
    """
    unit, port = plant._parse_endpoint(endpoint, role="destination")
    _refuse_second_feed(plant, unit, port)
    return unit, port


def refuse_doubled(
    plant: Plant, src_unit: str, src_port: str, dst_unit: str, dst_port: str
) -> None:
    """Refuse a connection into a fed port or out of an outlet a material inlet
    already takes (:func:`_refuse_second_feed`, :func:`_refuse_fan_out`)."""
    _refuse_second_feed(plant, dst_unit, dst_port)
    _refuse_fan_out(plant, src_unit, src_port, dst_unit)


def _refuse_second_feed(plant: Plant, unit: str, port: str) -> None:
    """Refuse a stream into an input port another stream already feeds.

    Raises
    ------
    WiringError
        Naming the stream that feeds it.
    """
    for c in plant.connections:
        if (c.to_unit, c.to_port) == (unit, port):
            raise WiringError(
                f"input port '{unit}.{port}' is already fed by {_feeder(c)}; a port takes "
                f"one stream, so join the two in a mixer first"
            )


def _refuse_fan_out(plant: Plant, unit: str, port: str, dest: str) -> None:
    """Refuse a second material consumer of an outlet (taps excepted).

    Raises
    ------
    WiringError
        Naming the unit that already takes the outlet's stream.
    """
    if _is_tap(plant, dest):
        return
    for c in plant.connections:
        if (c.from_unit, c.from_port) == (unit, port) and not _is_tap(plant, c.to_unit):
            raise WiringError(
                f"output port '{unit}.{port}' already feeds '{c.to_unit}.{c.to_port}'; an "
                f"outlet's stream goes to one unit, so divide it with a splitter first"
            )


def wiring_errors(plant: Plant) -> list[str]:
    """Every input port fed more than once and every outlet consumed by more
    than one material inlet among the plant's connections, as messages."""
    fed = Counter((c.to_unit, c.to_port) for c in plant.connections)
    consumed = Counter(
        (c.from_unit, c.from_port)
        for c in plant.connections
        if c.from_unit is not None and not _is_tap(plant, c.to_unit)
    )
    return [f"input port '{u}.{p}' is fed by {n} streams" for (u, p), n in fed.items() if n > 1] + [
        f"output port '{u}.{p}' feeds {n} units" for (u, p), n in consumed.items() if n > 1
    ]


def remove_influent(self: Plant, name: str) -> None:
    """Remove the influent ``name`` and its connection, so the plant has no feed there.

    Bound onto ``Plant`` as :meth:`~aquakin.plant.plant.Plant.remove_influent`.
    The influent, its wiring to the unit it fed and its display label go, and
    so do its plant parameters (a temperature offset, named constants): the
    next solve, :meth:`~aquakin.plant.plant.Plant.parameter_names` and
    ``to_spec`` see a plant built without it. The port it fed is then unfed,
    which a solve refuses like any other (``plant.check()`` lists it) until
    something else is wired there with ``connect`` or ``add_influent``.
    Deleting the entry from ``plant.influents`` instead is refused at the next
    solve, since it would leave the feed wired.

    Parameters
    ----------
    self : Plant
        The plant.
    name : str
        The influent, as given to ``add_influent``.

    Raises
    ------
    UnknownUnitError
        If the plant has no influent ``name`` (a ``KeyError``).

    Examples
    --------
    >>> plant.remove_influent("feed")
    >>> plant.add_influent("feed", other_series, to="tank.inlet")
    """
    if name not in self._influents_added:
        suffix = did_you_mean(name, list(self._influents_added))
        raise UnknownUnitError(
            f"Unknown influent '{name}'. Influents: {sorted(self._influents_added)}.{suffix}"
        )
    for held in (self._influents_added, self._influents_put, self.influents):
        held.pop(name, None)
    self.connections[:] = [
        c for c in self.connections if not (c.from_unit is None and c.from_port == name)
    ]
    self.labels.pop(name, None)
    self._structure_changed()
