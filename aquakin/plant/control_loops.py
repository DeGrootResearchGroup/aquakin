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

from aquakin.plant.clock_defaults import fill_plant
from aquakin.plant.control import PIController
from aquakin.plant.derived import check_constructible, fields_snapshot, settings, snapshot
from aquakin.plant.errors import WiringError
from aquakin.plant.units import ControlLoop, ControlLoopSource, StateSensor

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


def _instrument(plant: Plant, loop: ControlLoop) -> StateSensor | None:
    """The :class:`~aquakin.plant.units.StateSensor` a loop's ``sensor=`` names,
    or ``None`` when it names a unit the controller senses directly.

    Raises
    ------
    WiringError
        If the instrument names a port (it has none), lags a signal, or measures
        something other than the loop's measured species.
    """
    unit, port = _sensor_location(loop)
    sensor = plant.units[unit]
    if not isinstance(sensor, StateSensor):
        return None
    text = _LOOP_TEXT[loop.kind]
    where = f"{text.label} controller '{loop.controller_id}'"
    if port:
        raise WiringError(
            f"{where} names sensor '{loop.sensor}', but '{unit}' is an instrument with no "
            f"outlets: name it bare, sensor='{unit}'."
        )
    measured = loop.settings.measured_species
    if sensor.measured != measured:
        what = (
            f"measures '{sensor.measured}'"
            if sensor.measured is not None
            else "lags a signal rather than measuring a stream"
        )
        raise WiringError(
            f"{where} holds '{measured}' at its setpoint, but its sensor '{unit}' {what}. "
            f"Measure '{measured}' with the sensor, or name another sensor."
        )
    return sensor


class _WantedController(NamedTuple):
    """A controller a group of loops needs, and the stream it senses."""

    controller: PIController
    source: str | None  # the endpoint connected to its ``measured`` port, if any


def _wanted_controller(plant: Plant, members: list[tuple[str, ControlLoop]]) -> _WantedController:
    """The :class:`~aquakin.plant.control.PIController` a checked group of loops
    needs, and the endpoint its ``measured`` port is connected to (``None`` when
    it reads an instrument's signal rather than a stream)."""
    _, loop = members[0]
    s = loop.settings
    sensor_unit, port = _sensor_location(loop)
    instrument = _instrument(plant, loop)
    if instrument is not None:
        model, species, signal = None, None, instrument.signal_name
    else:
        model = loop.model if loop.model is not None else plant.units[sensor_unit].model
        species, signal = s.measured_species, None
    try:
        controller = PIController(
            name=loop.controller_name,
            model=model,
            measured_species=species,
            setpoint=s.setpoint,
            Kp=s.Kp,
            Ti=s.Ti,
            Tt=s.Tt,
            offset=s.offset,
            out_min=s.out_min,
            out_max=s.out_max,
            signal_name=loop.signal_name,
            measured_signal=signal,
        )
    except ValueError:
        # A unit edited to an impossible setting: its own refusal names the setting.
        for name, _ in members:
            check_constructible(plant.units[name])
        raise
    if instrument is not None:
        return _WantedController(controller, None)  # it reads the instrument's signal
    # A sensor naming a port is read at that outlet. A bare one is read at
    # the unit's first outlet when the loop taps it (a tank's DO probe sits
    # in the tank, which its first outlet carries), else it must have one.
    source = loop.sensor
    if not port and loop.tap_first_port:
        source = f"{sensor_unit}.{plant.units[sensor_unit].output_ports[0]}"
    return _WantedController(controller, source)


def _is_current(plant: Plant, wanted: _WantedController) -> bool:
    """Whether the plant's derived controller of ``wanted``'s name is that
    controller, sensing that stream."""
    name = wanted.controller.name
    held = plant.units.get(name)
    if held is None or fields_snapshot(held) != fields_snapshot(wanted.controller):
        return False
    sensed = [(c.from_unit, c.from_port) for c in plant.connections if c.to_unit == name]
    if wanted.source is None:
        return not sensed
    return sensed == [plant._parse_endpoint(wanted.source, role="source")]


def _withdraw_derived(plant: Plant) -> None:
    """Remove every controller the plant derived, and its connections."""
    gone = plant._derived_units
    plant.connections[:] = [
        c for c in plant.connections if c.to_unit not in gone and c.from_unit not in gone
    ]
    for name in gone:
        del plant.units[name]
    plant._insertion_order[:] = [n for n in plant._insertion_order if n not in gone]
    plant._unit_order[:] = [n for n in plant._unit_order if n not in gone]
    gone.clear()
    plant._derived_settings.clear()
    plant._structure_changed()


def _wanted_controllers(plant: Plant) -> list[tuple[list[str], _WantedController]]:
    """Each controller the units' loops need now, with the units it serves."""
    fill_plant(plant)  # per-day defaults on the plant clock, before any loop reads them
    wanted = []
    for members in _loop_groups(plant):
        _check_group(plant, members)
        wanted.append(([name for name, _ in members], _wanted_controller(plant, members)))
    return wanted


def refuse_lost_controller_edits(plant: Plant, wanted=None) -> None:
    """Refuse an edit of a controller the plant derived from its units' loops.

    The plant makes that controller from the units, and a saved file holds only
    them, so an edit of the controller itself (``plant.units["tank_aeration"].setpoint
    = 1.0``) would be undone at the next solve. An edit of the loop on the unit
    withdraws the controller whatever was done to it, and is no edit of this kind.

    Parameters
    ----------
    plant : Plant
        The plant about to be solved or saved.
    wanted : list, optional
        The controllers its loops need (:func:`_wanted_controllers`).

    Raises
    ------
    WiringError
        Naming the controller, the settings edited and the unit to edit instead.
    """
    if not plant._derived_units:
        return
    made_with = plant._derived_settings
    for serves, w in _wanted_controllers(plant) if wanted is None else wanted:
        name = w.controller.name
        held, built = plant.units.get(name), made_with.get(name)
        if held is None or built is None or fields_snapshot(w.controller) != built:
            continue
        if fields_snapshot(held) == built:
            continue
        now = settings(w.controller)
        changed = [k for k, v in settings(held).items() if snapshot(v) != snapshot(now.get(k))]
        parameters = [k for k in changed if k in w.controller.flow_param_local_names()]
        by_parameter = (
            f", give plant.parameter_values({{'{name}.{parameters[0]}': ...}}) to the solve"
            if parameters
            else ""
        )
        raise WiringError(
            f"'{name}' is the controller the plant makes for "
            f"{', '.join(repr(n) for n in serves)}, so an edit of its "
            f"{', '.join(changed) or 'settings'} would be undone. Change the loop where it is "
            f"set, on plant.units['{serves[0]}'] (an aeration's do_setpoint, tuning and kLa "
            f"limits, a dosing unit's setpoint, tuning and flow limits){by_parameter}, or add a "
            f"PIController of your own."
        )


def materialize_control_loops(self: Plant) -> None:
    """Auto-wire a PI controller for every group of units sharing a feedback loop.

    Units are grouped by their loop's controller id (a shared controller, or one
    per unit). For each group one :class:`~aquakin.plant.control.PIController`
    is added -- sensing the group's sensor unit and publishing the signal the
    units read -- and the sensor is connected to it. Runs at topology setup,
    before the state layout is assigned, so the controllers get state slices and
    the signal-bus validation sees them.

    The controllers follow the loops the units declare now: while they are the
    ones the plant derived before, those are kept; when a unit's loop was edited
    (``tank.aeration = Aeration(do_setpoint=2.0)``, a loop opened or closed),
    every derived controller is withdrawn and the controllers are derived
    afresh, so the plant is solved as if it had been built that way.

    Units sharing a controller must agree on its sensor, setpoint, measured
    species and PI tuning; only each unit's ``gain`` may differ.

    Raises
    ------
    ValueError
        If units sharing a controller disagree on its settings, or its sensor is
        not in the plant.
    WiringError
        If a controller the plant derived was edited itself
        (:func:`refuse_lost_controller_edits`).
    """
    serving = _wanted_controllers(self)
    refuse_lost_controller_edits(self, serving)
    wanted = [w for _, w in serving]
    names = [w.controller.name for w in wanted]
    current = names == list(self._derived_settings) and all(_is_current(self, w) for w in wanted)
    if current:
        return
    if self._derived_units:
        _withdraw_derived(self)
    for w in wanted:
        self.add_unit(w.controller)
        self._derived_units.add(w.controller.name)
        self._derived_settings[w.controller.name] = fields_snapshot(w.controller)
        if w.source is not None:
            self.connect(w.source, f"{w.controller.name}.measured")
