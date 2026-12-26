"""An activated-sludge tank of zones in series, placed as one unit.

A real basin is often one tank divided into zones: anoxic zones at the front,
aerated zones after them, and a pump returning nitrified mixed liquor from the
last zone to the first anoxic one. :class:`ActivatedSludgeTank` describes such a
basin in one place. Added to a plant, it becomes one :class:`CSTRUnit` per zone,
wired in series, and a :class:`SetpointSplitter` at the outlet when it has an
internal recycle (a :class:`~aquakin.plant.units.UnitGroup`). Every zone is an
ordinary tank of the plant, so its DO control, aeration energy, mass balance,
results and parameters are those of the CSTR it is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, cast

from aquakin.plant._constants import check_positive
from aquakin.plant.clock_defaults import without_clock_defaults
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.derived import settings, snapshot
from aquakin.plant.errors import check_name
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.units import GroupLayout

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

#: The input port of a zone that the internal recycle returns to.
RECYCLE_PORT = "internal_recycle"


@dataclass(frozen=True)
class TankZone:
    """One zone of an :class:`ActivatedSludgeTank`.

    Parameters
    ----------
    name : str
        Zone label (``"anox1"``, ``"aer2"``); the zone is the plant unit
        ``"<tank>_<name>"``.
    volume : float
        Zone liquid volume (m³).
    aerated : bool
        Whether the zone is aerated (default ``False``: an anoxic or anaerobic
        zone). An aerated zone takes the tank's ``aeration`` unless it gives its
        own ``kla`` or ``do_setpoint``.
    kla : float, optional
        This zone's open-loop clean-water kLa (1/d), in place of the tank's
        aeration mode. Only for an aerated zone.
    do_setpoint : float, optional
        This zone's dissolved-oxygen setpoint (g O2/m³), held by a PI controller
        on its kLa, in place of the tank's aeration mode. Only for an aerated zone.
    """

    name: str
    volume: float
    aerated: bool = False
    kla: float | None = None
    do_setpoint: float | None = None

    def __post_init__(self) -> None:
        check_positive(f"zone '{self.name}'", "volume", self.volume)
        if self.kla is not None and self.do_setpoint is not None:
            raise ValueError(f"zone '{self.name}': give kla or do_setpoint, not both")
        if not self.aerated and (self.kla is not None or self.do_setpoint is not None):
            raise ValueError(
                f"zone '{self.name}' is not aerated, so it takes no kla or do_setpoint; "
                f"set aerated to aerate it"
            )


@dataclass
class ActivatedSludgeTank:
    """An activated-sludge tank divided into zones in series.

    Each zone is a completely mixed tank (a :class:`CSTRUnit` named
    ``"<tank>_<zone>"``), aerated or not; the flow passes through them in
    order. Once the tank is on a plant, change a zone through the plant's unit
    (``plant.units["basin_aer2"].volume = 900.0``), not through this object: the
    zones are what the plant solves and saves.
    Wire the tank by its own ports (``"<tank>.in"``, ``"<tank>.out"``);
    read results, parameters and sensors by zone (``"basin_aer2"``,
    ``"basin_aer2.kla"``).

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel
        Kinetic model of every zone.
    zones : Sequence[TankZone]
        The zones, in flow order, each with its volume and whether it is aerated.
    input_port_names : list[str]
        Names of the incoming-stream ports, all into the first zone (default
        ``["in"]``). Several inflows are mixed there.
    conditions : dict[str, float]
        Spatially-uniform condition values of every zone (e.g. ``{"T": 293.15}``).
    aeration : Aeration, optional
        How an aerated zone is aerated when it does not give its own ``kla`` or
        ``do_setpoint``, and the settings every aerated zone shares (``alpha``,
        ``do_sat``, the PI tuning, stripped gases). ``Aeration(do_setpoint=2.0)``
        gives each aerated zone its own DO controller. ``None`` (default)
        requires each aerated zone to give its ``kla`` or ``do_setpoint``.
    internal_recycle : float or str, optional
        Internal (nitrate) recycle flow pumped from the last zone back to
        ``internal_recycle_to`` (m³/d); a number or an expression of time.
        ``None`` (default) has none. It is the plant parameter
        ``"<tank>_recycle.internal_recycle"``.
    internal_recycle_to : str, optional
        The zone the internal recycle returns to (default: the first zone).
    output_port : str
        Name of the output port: the last zone's outflow, less the internal
        recycle.

    Other Parameters
    ----------------
    size_parameters : bool
        Make each zone's volume the plant parameter ``"<tank>_<zone>.volume"``,
        for a design study that sizes the zones (default ``False``: fixed sizes).
    """

    name: str
    model: CompiledModel
    zones: Sequence[TankZone]
    input_port_names: list[str] = field(default_factory=lambda: ["in"])
    conditions: dict[str, float] = field(default_factory=dict)
    aeration: Aeration | None = None
    internal_recycle: float | str | None = None
    internal_recycle_to: str | None = None
    output_port: str = "out"
    size_parameters: bool = False

    def __post_init__(self) -> None:
        self.zones = tuple(self.zones)
        if not self.zones:
            raise ValueError(f"tank '{self.name}' needs at least one zone")
        names = [z.name for z in self.zones]
        for zone in names:
            check_name(f"zone of tank '{self.name}': zone", zone)
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"tank '{self.name}': zone '{repeated[0]}' is named twice")
        if f"{self.name}_recycle" in self._member_names() and self.internal_recycle is not None:
            raise ValueError(
                f"tank '{self.name}': a zone named 'recycle' would share its name with the "
                f"internal recycle pump; rename the zone"
            )
        if RECYCLE_PORT in self.input_port_names and self.internal_recycle is not None:
            raise ValueError(
                f"tank '{self.name}': the input port '{RECYCLE_PORT}' is the internal "
                f"recycle's; name the tank's inputs otherwise"
            )
        self._check_recycle()
        self._zone_aerations = tuple(self._zone_aeration(z) for z in self.zones)

    def _member_names(self) -> list[str]:
        return [f"{self.name}_{z.name}" for z in self.zones]

    def _check_recycle(self) -> None:
        """Refuse an internal recycle that cannot be placed."""
        if self.internal_recycle is None:
            if self.internal_recycle_to is not None:
                raise ValueError(
                    f"tank '{self.name}': internal_recycle_to is set but internal_recycle is not"
                )
            return
        if len(self.zones) < 2:
            raise ValueError(f"tank '{self.name}': an internal recycle needs two zones or more")
        target = self._recycle_target()
        earlier = [z.name for z in self.zones[:-1]]
        if target not in earlier:
            from aquakin.core.hints import did_you_mean

            raise ValueError(
                f"tank '{self.name}': internal_recycle_to '{target}' must be a zone before "
                f"the last, one of {earlier}.{did_you_mean(target, earlier)}"
            )

    def _recycle_target(self) -> str:
        return self.internal_recycle_to or self.zones[0].name

    def _zone_aeration(self, zone: TankZone) -> Aeration | None:
        """A zone's aeration: none, the tank's, or the tank's with the zone's own mode."""
        if not zone.aerated:
            return None
        if zone.kla is None and zone.do_setpoint is None:
            if self.aeration is None:
                raise ValueError(
                    f"tank '{self.name}': zone '{zone.name}' is aerated, so give it a kla or a "
                    f"do_setpoint, or give the tank an aeration"
                )
            return self.aeration
        if self.aeration is None:
            return Aeration(kla=zone.kla, do_setpoint=zone.do_setpoint)
        return replace(self.aeration, kla=zone.kla, do_setpoint=zone.do_setpoint, kla_signal=None)

    @property
    def input_ports(self) -> list[str]:
        return list(self.input_port_names)

    @property
    def output_ports(self) -> list[str]:
        return [self.output_port]

    def layout(self) -> GroupLayout:
        """The zones as CSTRs in series, and the internal recycle's splitter.

        Returns
        -------
        GroupLayout
        """
        members = self._member_names()
        recycle = self.internal_recycle is not None
        target = self._recycle_target() if recycle else None
        units: list = []
        for i, (zone, member, aeration) in enumerate(
            zip(self.zones, members, self._zone_aerations, strict=True)
        ):
            inputs = list(self.input_port_names) if i == 0 else ["in"]
            if zone.name == target:
                inputs.append(RECYCLE_PORT)
            units.append(
                CSTRUnit(
                    name=member,
                    model=self.model,
                    volume=zone.volume,
                    input_port_names=inputs,
                    conditions=dict(self.conditions),
                    aeration=aeration,
                    output_port="out",
                    size_parameters=self.size_parameters,
                )
            )
        connections = [(f"{a}.out", f"{b}.in") for a, b in pairwise(members)]
        outlet = f"{members[-1]}.out"
        if recycle:
            pump = f"{self.name}_recycle"
            assert self.internal_recycle is not None, "checked above"
            units.append(
                SetpointSplitter(
                    name=pump,
                    model=self.model,
                    output_port_flows={RECYCLE_PORT: self.internal_recycle},
                    remainder_port=self.output_port,
                )
            )
            connections.append((outlet, f"{pump}.in"))
            connections.append((f"{pump}.{RECYCLE_PORT}", f"{self.name}_{target}.{RECYCLE_PORT}"))
            outlet = f"{pump}.{self.output_port}"
        return GroupLayout(
            units=tuple(units),
            connections=tuple(connections),
            inputs={p: f"{members[0]}.{p}" for p in self.input_port_names},
            outputs={self.output_port: outlet},
        )

    def read_back(self, units: Mapping[str, object]) -> tuple[ActivatedSludgeTank, list[str]]:
        """The tank its zones and pump now are, and what a tank cannot say of them.

        The zones and the pump are units of the plant, and each may have been
        edited since the tank was added (:class:`~aquakin.plant.units.ReadBackUnitGroup`).

        Parameters
        ----------
        units : Mapping[str, object]
            The plant's units by name, the tank's members among them.

        Returns
        -------
        tank : ActivatedSludgeTank
            A tank with the members' volumes, aeration, conditions and recycle flow.
        lost : list of str
            ``"<member>.<setting>"`` of each setting the members hold and the
            tank does not give them, such as one zone's own temperature: empty
            when the tank describes its members exactly.
        """
        built = {u.name: u for u in self.layout().units}
        changed = [name for name, unit in built.items() if type(units[name]) is not type(unit)]
        if changed:
            return self, changed
        zones = [cast("CSTRUnit", units[name]) for name in self._member_names()]
        base, forms = self._aeration_forms([unit.aeration for unit in zones])
        recycle = self.internal_recycle
        if recycle is not None:
            pump = cast("SetpointSplitter", units[f"{self.name}_recycle"])
            recycle = pump.output_port_flows[RECYCLE_PORT]
        tank = replace(
            self,
            model=zones[0].model,
            zones=[
                TankZone(zone.name, unit.volume, **form)
                for zone, unit, form in zip(self.zones, zones, forms, strict=True)
            ],
            conditions=dict(zones[0].conditions),
            aeration=base,
            internal_recycle=recycle,
            size_parameters=zones[0].size_parameters,
        )
        return tank, [
            f"{unit.name}.{setting}"
            for unit in tank.layout().units
            for setting, value in settings(unit).items()
            if _record(value) != _record(getattr(units[unit.name], setting))
        ]

    def _aeration_forms(self, aerations) -> tuple[Aeration | None, list[dict]]:
        """How a tank says each zone's aeration: its own ``aeration`` and, per
        zone, the ``aerated`` / ``kla`` / ``do_setpoint`` of its :class:`TankZone`.

        The tank's own aeration is kept where the zones' can be said with it,
        else one of theirs is taken. Where none serves every zone, the forms are
        those of the first and differ from the zones' (:meth:`read_back` finds how).
        """
        aerated = [a for a in aerations if a is not None]
        best = None
        for base in [self.aeration, *aerated]:
            forms = [
                _zone_form(zone, a, base) for zone, a in zip(self.zones, aerations, strict=True)
            ]
            if all(exact for _, exact in forms):
                return base, [form for form, _ in forms]
            if best is None and (base is not None or not aerated):
                best = base, [form for form, _ in forms]
        assert best is not None, "a zone's own aeration is a base when there is one"
        return best


def _record(value) -> object:
    """A comparable record of a setting, a default filled in on the plant's clock
    counted as unset (:func:`~aquakin.plant.clock_defaults.without_clock_defaults`)."""
    return (
        snapshot(settings(without_clock_defaults(value)))
        if isinstance(value, Aeration)
        else snapshot(value)
    )


def _zone_form(zone: TankZone, aeration: Aeration | None, base: Aeration | None):
    """``(form, exact)``: the :class:`TankZone` arguments that say ``aeration``
    in a tank whose own is ``base``, and whether they say all of it."""
    if aeration is None:
        return {}, True
    own = {"aerated": True, "kla": aeration.kla, "do_setpoint": aeration.do_setpoint}
    if aeration.kla_signal is None:
        said = (
            Aeration(kla=aeration.kla, do_setpoint=aeration.do_setpoint)
            if base is None
            else replace(base, kla=aeration.kla, do_setpoint=aeration.do_setpoint, kla_signal=None)
        )
        own_exact = _record(said) == _record(aeration)
    else:
        own_exact = False
    if own_exact and (zone.kla is not None or zone.do_setpoint is not None):
        return own, True  # written as the zone was given
    if base is not None and _record(base) == _record(aeration):
        return {"aerated": True}, True
    return (own, own_exact) if aeration.kla_signal is None else ({"aerated": True}, False)
