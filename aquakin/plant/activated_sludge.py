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

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Annotated

from aquakin.plant._constants import check_positive
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.errors import check_name
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.units import GroupLayout
from aquakin.utils.quantity import Flow, OwnUnit, Rate, Volume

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
    volume: Volume
    aerated: bool = False
    kla: Rate | None = None
    do_setpoint: (
        Annotated[float, OwnUnit("the aerated oxygen species (aeration.species)")] | None
    ) = None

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
    order. Wire the tank by its own ports (``"<tank>.in"``, ``"<tank>.out"``);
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
    internal_recycle: Flow | str | None = None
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
