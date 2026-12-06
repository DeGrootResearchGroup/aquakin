"""Auto-wiring the PI controllers that units' feedback loops need.

A closed-loop ``Aeration`` (a DO setpoint) and a feedback ``DosingUnit`` read a
control signal they do not produce. Each declares the controller it needs as a
:class:`~aquakin.plant.units.ControlLoop` (:class:`ControlLoopSource`), and
:func:`materialize_control_loops`, bound onto ``Plant``, adds one
:class:`~aquakin.plant.control.PIController` per group of units sharing a
controller and connects its sensor. One function serves both kinds, so the
grouping, the agreement check and the sensor checks cannot drift apart.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from aquakin.plant.control import PIController
from aquakin.plant.units import ControlLoop, ControlLoopSource

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.plant import Plant


class _LoopText(NamedTuple):
    """The words an error about one kind of loop uses."""

    label: str  # "<label> controller '<id>' senses unit ..."
    disagreement: str  # format string with cid, first, other


# Keyed by ControlLoop.kind, in the order the controllers are added: every
# aeration controller before any dosing one, which fixes their parameter blocks.
_LOOP_TEXT = {
    "aeration": _LoopText(
        label="Aeration",
        disagreement=(
            "CSTRUnits sharing aeration controller '{cid}' ('{first}', '{other}') "
            "must agree on its setpoint, sensor, species and PI tuning; only gain "
            "may differ."
        ),
    ),
    "dosing": _LoopText(
        label="Dosing",
        disagreement=(
            "DosingUnits sharing controller '{cid}' ('{first}', '{other}') must "
            "agree on setpoint, sensor, measured species and PI tuning; only gain "
            "may differ."
        ),
    ),
}


def _loop_groups(plant: Plant) -> list[list[tuple[str, ControlLoop]]]:
    """The units' loops grouped by controller: kinds in ``_LOOP_TEXT`` order,
    groups and their members in the order the units were added."""
    loops = []
    for name in plant._insertion_order:
        unit = plant.units[name]
        loop = unit.control_loop() if isinstance(unit, ControlLoopSource) else None
        if loop is not None:
            loops.append((name, loop))
    groups: dict[tuple[str, str], list[tuple[str, ControlLoop]]] = {}
    for kind in _LOOP_TEXT:
        for name, loop in loops:
            if loop.kind == kind:
                groups.setdefault((kind, loop.controller_id), []).append((name, loop))
    return list(groups.values())


def _check_group(plant: Plant, members: list[tuple[str, ControlLoop]]) -> None:
    """Refuse a group whose units disagree on the shared controller, or whose
    sensor is not in the plant. What the sensor can supply is checked with every
    other sensed input (:func:`~aquakin.plant.signal_bus.check_sensed_inputs`)."""
    first_name, loop = members[0]
    text = _LOOP_TEXT[loop.kind]
    cid = loop.controller_id
    for other_name, other in members[1:]:
        if (other.requested_sensor, other.settings) != (loop.requested_sensor, loop.settings):
            raise ValueError(text.disagreement.format(cid=cid, first=first_name, other=other_name))
    unit, _ = _sensor_location(loop)
    if unit not in plant.units:
        raise ValueError(
            f"{text.label} controller '{cid}' senses unit '{unit}', which is not in the plant."
        )


def _sensor_location(loop: ControlLoop) -> tuple[str, str]:
    """``(unit, port)`` of a loop's sensor: ``"unit.port"`` names an outlet,
    a bare ``"unit"`` leaves the port empty (as :meth:`Plant.connect` reads an
    endpoint)."""
    unit, _, port = loop.sensor.partition(".")
    return unit, port


def materialize_control_loops(self: Plant) -> None:
    """Auto-wire a PI controller for every group of units sharing a feedback loop.

    Units are grouped by their loop's controller id (a shared controller, or one
    per unit). For each group one :class:`~aquakin.plant.control.PIController`
    is added -- sensing the group's sensor unit and publishing the signal the
    units read -- and the sensor is connected to it. Runs at topology setup,
    before the state layout is assigned, so the controllers get state slices and
    the signal-bus validation sees them; once per structure, and a controller it
    derived before a structure change is kept rather than added again.

    Units sharing a controller must agree on its sensor, setpoint, measured
    species and PI tuning; only each unit's ``gain`` may differ.

    Raises
    ------
    ValueError
        If units sharing a controller disagree on its settings, or its sensor is
        not in the plant.
    """
    if self._control_loops_materialized:
        return
    self._control_loops_materialized = True

    for members in _loop_groups(self):
        _check_group(self, members)
        _, loop = members[0]
        if loop.controller_name in self._derived_units:
            continue
        s = loop.settings
        sensor_unit, port = _sensor_location(loop)
        self.add_unit(
            PIController(
                name=loop.controller_name,
                model=loop.model if loop.model is not None else self.units[sensor_unit].model,
                measured_species=s.measured_species,
                setpoint=s.setpoint,
                Kp=s.Kp,
                Ti=s.Ti,
                Tt=s.Tt,
                offset=s.offset,
                out_min=s.out_min,
                out_max=s.out_max,
                signal_name=loop.signal_name,
            )
        )
        # A sensor naming a port is read at that outlet. A bare one is read at
        # the unit's first outlet when the loop taps it (a tank's DO probe sits
        # in the tank, which its first outlet carries), else it must have one.
        source = loop.sensor
        if not port and loop.tap_first_port:
            source = f"{sensor_unit}.{self.units[sensor_unit].output_ports[0]}"
        self.connect(source, f"{loop.controller_name}.measured")
        self._derived_units.add(loop.controller_name)
