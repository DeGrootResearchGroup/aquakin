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
from aquakin.plant.units import ControlLoop, ControlLoopSource, Unit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.plant import Plant


class _LoopText(NamedTuple):
    """The words an error about one kind of loop uses."""

    label: str  # "<label> controller '<id>' senses unit ..."
    disagreement: str  # format string with cid, first, other
    sensor_advice: str  # why the sensor must hold concentrations, and the fix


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
        sensor_advice=(
            "A DO sensor must read a reactor that carries the species "
            "concentrations in its state (e.g. a CSTRUnit), not a "
            "mixer/splitter/clarifier. Set sensor= to such a reactor."
        ),
    ),
    "dosing": _LoopText(
        label="Dosing",
        disagreement=(
            "DosingUnits sharing controller '{cid}' ('{first}', '{other}') must "
            "agree on setpoint, sensor, measured species and PI tuning; only gain "
            "may differ."
        ),
        sensor_advice=(
            "A feedback dose must measure a reactor that carries the species "
            "concentrations in its state (e.g. a CSTRUnit), not a "
            "mixer/splitter/clarifier. Set sensor= to such a reactor."
        ),
    ),
}


def _senses_concentration(unit: Unit) -> bool:
    """Whether a control loop can read a measured species from ``unit``'s state.

    The signal bus reconstructs the sensed value as ``state[sensor][meas_idx]``,
    so the sensor's state must carry the species concentrations as its leading
    entries -- true for a reactor (CSTR, MBR, SBR, digester, storage), false for a
    stateless mixer/splitter/ideal-clarifier. A unit whose state has the
    concentration vector as a prefix (``state_size >= n_species``) qualifies.
    Every unit carries ``model`` (``None`` for one that handles no stream) and
    ``state_size`` (:class:`~aquakin.plant.units.Unit`).
    """
    net = unit.model
    return net is not None and unit.state_size >= net.n_species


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
    sensor is missing or holds no concentration vector."""
    first_name, loop = members[0]
    text = _LOOP_TEXT[loop.kind]
    cid = loop.controller_id
    for other_name, other in members[1:]:
        if (other.requested_sensor, other.settings) != (loop.requested_sensor, loop.settings):
            raise ValueError(text.disagreement.format(cid=cid, first=first_name, other=other_name))
    if loop.sensor not in plant.units:
        raise ValueError(
            f"{text.label} controller '{cid}' senses unit '{loop.sensor}', which "
            f"is not in the plant."
        )
    if not _senses_concentration(plant.units[loop.sensor]):
        raise ValueError(
            f"{text.label} controller '{cid}' senses unit '{loop.sensor}', whose "
            f"state is not a concentration vector. {text.sensor_advice}"
        )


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
        not in the plant or does not carry a concentration vector in its state.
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
        self.add_unit(
            PIController(
                name=loop.controller_name,
                model=loop.model if loop.model is not None else self.units[loop.sensor].model,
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
        # The controller reads the sensed value from the sensor's state, so any
        # output port carries it; tapping the first explicitly avoids the
        # ambiguity of a bare endpoint on a multi-output sensor (an MBR's
        # permeate / waste).
        source = loop.sensor
        if loop.tap_first_port:
            source = f"{loop.sensor}.{self.units[loop.sensor].output_ports[0]}"
        self.connect(source, f"{loop.controller_name}.measured")
        self._derived_units.add(loop.controller_name)
