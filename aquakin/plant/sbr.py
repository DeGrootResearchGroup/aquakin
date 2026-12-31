"""Sequencing batch reactor (SBR): one tank cycling through timed phases.

An SBR treats wastewater in batches in a single tank, cycling fill -> react ->
settle -> decant -> idle. Volume rises during fill and falls during decant; the
biology reacts throughout; aeration is switched per phase (aerobic react vs
anoxic/settle); and the settle phase clarifies the supernatant that the decant
draws off as the treated effluent. SBRs dominate small / decentralized plants,
where the whole works is often a single SBR.

:class:`SBRUnit` is a plant unit with variable-volume state ``[C, V]`` plus the
internal state of a pluggable :class:`~aquakin.plant.settling.SettlingModel`. Its
phases are scheduled in time; the unit reports its phase-transition times as
located :class:`~aquakin.Event` boundaries (``cycle_events``), which the plant
collects so the integrator lands exactly on each switch -- so the discontinuous
flow/aeration changes are resolved, not stepped across. Within a phase the
behaviour is a smooth, differentiable ODE.

How the tank takes its feed is the required ``feed`` mode, since a feed the
tank does not take would leave the plant unaccounted for:

- ``"continuous"`` (a continuous-inflow SBR, ICEAS type): the tank takes the
  inlet flow whenever it arrives, in every phase, and its volume follows the
  inflow minus the decant.
- ``"storage"`` (an influent holding tank ahead of the SBR, held inside the
  unit): a holding volume, with its own volume and concentration states,
  receives the inlet flow continuously, and the reactor draws ``feed_flow``
  from it during fill phases. What the holding volume cannot hold leaves
  through the ``overflow`` port, and a draw it cannot supply (running empty) is
  cut back to the inflow; :func:`storage_report` reports both.
- ``"batch"`` (a reservoir-fed SBR): the inlet must deliver ``feed_flow`` during
  fill phases and nothing in any other phase. Each solve checks this against
  the influent feeding the unit and refuses one that does not; the tank then
  takes the inlet flow as it arrives, so even the tolerance of that check
  cannot lose mass.

The effluent leaves at ``decant_flow`` during the decant phase, at the clarified
concentration the settling model reports, and is zero in every other phase.

Sludge is wasted in ``waste`` phases: the tank draws ``waste_flow`` out of its
``waste`` port, at the concentration the settling model reports for the bottom
of the tank -- the mixed liquor when the tank is mixed, the thickened blanket
after a settle. Wasting is how an SBR sets its sludge age; without a waste phase
the solids the decant retains build up cycle after cycle.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.kernels import at_least
from aquakin.core.phases import particulate_species
from aquakin.core.temperature import T_REF_20C
from aquakin.integrate.events import Event
from aquakin.plant._constants import check_not_negative, check_positive
from aquakin.plant.balance import unit_terms
from aquakin.plant.coupling import CouplingAware
from aquakin.plant.cstr import Aeration, AerationUnit, check_transfer_corrections
from aquakin.plant.derived import derived, settings
from aquakin.plant.errors import WiringError
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.kinetic import (
    AdjustableTemperatureUnit,
    StaticReactionTemperature,
    held_temperature_scalars,
)
from aquakin.plant.phase_switches import split_at_switches
from aquakin.plant.settling import SettlingModel
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant
from aquakin.plant.state_layout import StateLayout, scalar, species_block
from aquakin.plant.storage import STORAGE_BAND, limited_release
from aquakin.plant.streams import Stream, mixed_scalars
from aquakin.plant.units import (
    SWITCH_TIME_DECIMALS,
    DeclaredStateUnit,
    StateOutletsUnit,
    context_state,
)

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

_EPS_V = 1e-9  # guard 1/V when the tank is near-empty

#: The feed modes, with what each models (the ``feed`` setting has no default).
FEED_MODES = {
    "continuous": "the tank takes the inlet flow whenever it arrives (ICEAS type)",
    "storage": (
        "a holding volume inside the unit receives the inlet flow and the tank "
        "draws feed_flow from it during fill phases"
    ),
    "batch": "the inlet delivers feed_flow during fill phases and nothing otherwise",
}

# The holding volume's draw pump cuts out over :data:`STORAGE_BAND` of
# ``storage_volume`` (from two bands down to one) and the overflow takes over
# over the band below full. Ramping both linearly keeps the right-hand side
# continuous, so the solve and its gradient need no event at either level; one
# band is the pump's dead volume.

#: A batch-fed SBR's inlet flow must equal ``feed_flow`` in a fill phase and zero
#: otherwise to within this fraction of ``feed_flow``.
BATCH_FLOW_RTOL = 1e-6

#: The inset from each phase boundary, as a fraction of the phase, of the first
#: and last times at which the batch check reads the inlet flow (a step in a
#: sampled influent needs two samples, so it ramps over their spacing).
_BATCH_CHECK_INSET = 1e-6

_DEFAULT_STORAGE_FRACTION = 0.5

#: The volume schedule may reach ``full_volume`` (a fill to the brim) or come
#: within this fraction of it of empty before it is refused as an overfill or
#: an over-decant.
VOLUME_BUDGET_RTOL = 1e-6

#: The points per phase at which a continuously fed tank's volume budget reads
#: its influent's flow (besides a sampled influent's own sample times).
VOLUME_CHECK_POINTS = 65


@dataclass(frozen=True)
class _PhaseSchedule:
    """What an :class:`SBRUnit` derives from its phases (:attr:`SBRUnit._schedule`).

    ``period`` is the cycle length, ``interior_breaks`` the phase boundaries
    within a cycle and ``phase_starts`` each phase's start offset; ``feed``,
    ``decant``, ``waste``, ``settle`` and ``mixed`` are per-phase 0/1 flags;
    ``spec`` is the aerated phases as one ``Aeration`` (``None`` when none is).
    """

    period: float
    interior_breaks: jnp.ndarray
    phase_starts: tuple[float, ...]
    feed: jnp.ndarray
    decant: jnp.ndarray
    waste: jnp.ndarray
    settle: jnp.ndarray
    mixed: jnp.ndarray
    spec: Aeration | None


def _mode_list() -> str:
    return "; ".join(f"'{m}' ({what})" for m, what in FEED_MODES.items())


@dataclass(frozen=True)
class SBRPhase:
    """One phase of an SBR cycle.

    Parameters
    ----------
    name : str
        Phase label (e.g. ``"fill"``, ``"react"``, ``"settle"``, ``"decant"``,
        ``"idle"``), used in the event log.
    duration : float
        Phase length (d), on the plant's clock.
    feed : bool
        A fill phase: the tank draws ``feed_flow`` from its holding volume
        (``feed="storage"``), or the inlet delivers it (``feed="batch"``). A
        continuously fed tank takes its inflow in every phase.
    decant : bool
        Draw clarified effluent out at ``decant_flow`` during this phase (decant).
    waste : bool
        Draw sludge out of the ``waste`` port at ``waste_flow`` during this
        phase, at the bottom-of-tank concentration the settling model reports.
    kla : float
        Oxygen mass-transfer coefficient (1/d) applied during this phase (aerobic
        react). 0 (default) = no aeration (anoxic / settle / fill). An aerated
        phase's kLa is the plant parameter ``"<sbr>.<phase name>.kla"``.
    settle : bool
        Let the contents settle this phase (the settling model's clarity grows).
    mixed : bool, optional
        Whether the tank is actively mixed this phase (re-suspending settled
        solids, so the settling model's clarity relaxes back toward fully mixed).
        Default ``None`` derives it as ``feed or kla > 0`` -- a fed or aerated
        phase is mixed; a quiescent decant/idle phase is not, so its clarity is
        held rather than washed out. A settle phase is never mixed (settling takes
        precedence). Set explicitly to mark an unaerated-but-mechanically-mixed
        phase (e.g. an anoxic mixed react).
    """

    name: str
    duration: float
    feed: bool = False
    decant: bool = False
    waste: bool = False
    kla: float = 0.0
    settle: bool = False
    mixed: bool | None = None


@dataclass(frozen=True)
class SBRAeration:
    """The oxygen-transfer corrections and co-stripped gases of an SBR's aerated
    phases.

    Each aerated phase's ``kla`` (:class:`SBRPhase`) is the clean-water kLa;
    these settings turn it into the process transfer exactly as they do a
    CSTR's (:class:`~aquakin.plant.cstr.Aeration`, whose settings of the same
    names they are): the kLa applied is ``alpha`` times it and, with the
    temperature correction on, ``kla_theta**(T - ref_T)``; the oxygen
    saturation is ``do_sat * beta * pressure_factor``, times
    ``C_s(T)/C_s(ref_T)`` with the temperature correction on. The SBR's
    temperature is its static ``T``, the one its kinetics run at. All default to
    off / 1, so ``SBRAeration()`` aerates as no corrections do.

    Parameters
    ----------
    alpha : float
        Process kLa-transfer factor (default 1.0). The plant parameter
        ``"<sbr>.alpha"``.
    beta : float
        Salinity factor on the oxygen saturation (default 1.0). The plant
        parameter ``"<sbr>.beta"``.
    pressure_factor : float
        Elevation / barometric factor on the oxygen saturation (default 1.0).
    temperature_correction : bool
        Correct the kLa and the oxygen saturation for the SBR's temperature
        (default ``False``).
    ref_T : float
        Temperature (K) at which ``do_sat`` and the phases' kLa are given
        (default 293.15).
    kla_theta : float
        Arrhenius base of the kLa temperature correction (default 1.024).
    saturation_model : str
        The clean-water saturation correlation of the temperature correction:
        ``"benson_krause"`` (default) or ``"bsm2"``.

    Other Parameters
    ----------------
    stripped : dict or str, optional
        Dissolved gases the aeration strips alongside oxygen, as
        :class:`~aquakin.plant.cstr.Aeration`'s ``stripped``: ``{species:
        ratio}`` or ``{species: (ratio, saturation)}``, or ``"model"`` for every
        gas the model declares. Set from Python only: a spec cannot hold it.
    air : dict, optional
        With ``stripped="model"``, the mole fractions of the gas the liquid
        meets, as :class:`~aquakin.plant.cstr.Aeration`'s ``air``. Set from
        Python only.
    """

    alpha: float = 1.0
    beta: float = 1.0
    pressure_factor: float = 1.0
    temperature_correction: bool = False
    ref_T: float = T_REF_20C
    kla_theta: float = 1.024
    saturation_model: str = "benson_krause"
    stripped: dict | str | None = None
    air: dict | None = None

    def __post_init__(self) -> None:
        check_transfer_corrections(self)


@dataclass
class SBRUnit(
    DeclaredStateUnit,
    StaticReactionTemperature,
    StateOutletsUnit,
    AdjustableTemperatureUnit,
    AerationUnit,
    CouplingAware,
):
    """A sequencing batch reactor: variable-volume, time-phased single tank.

    It is an :class:`~aquakin.plant.cstr.AerationUnit` whose kLa follows its
    phases: the aeration term and every kLa reader are the CSTR's, at the
    active phase's kLa and the SBR's static temperature, so the mass balance,
    the aeration and mixing energy and the stripped N₂O count its aeration.

    Parameters
    ----------
    name : str
    model : CompiledModel
    phases : sequence of SBRPhase
        One cycle, in order. The cycle repeats with period ``sum(durations)``.
    full_volume : float
        Maximum (full) liquid volume (m³).
    feed_flow : float or None
        Fill-pump flow (m³/d) during ``feed`` phases: drawn from the holding
        volume with ``feed="storage"``, and the flow the inlet must deliver with
        ``feed="batch"``. Leave it unset (``None``) with ``feed="continuous"``,
        where the tank takes the inlet flow as it comes. With
        ``feed="storage"`` it is the plant parameter ``"<unit>.feed_flow"``.
    decant_flow : float
        Effluent flow (m³/d) drawn during ``decant`` phases. The plant
        parameter ``"<unit>.decant_flow"``.
    settling : SettlingModel
        Pluggable settle/decant clarification strategy.
    conditions : dict
        Per-model condition values (e.g. ``{"T": 293.15}``), as for a CSTR. The
        kinetics always run at this static ``T`` (change it with
        :meth:`set_temperature` or ``Plant.set_temperature``): unlike a CSTR the
        SBR does not follow its inlet temperature, since its feed may arrive
        during fill phases only, and a heat-balance temperature model does not
        track it, since its liquid volume varies over the cycle.
    input_port : str
        Name of the feed port (default ``"feed"``).
    output_port : str
        Name of the effluent port (default ``"effluent"``).
    feed : {"continuous", "storage", "batch"}
        Required: how the tank takes the flow arriving on its feed port.
        ``"continuous"``: whenever it arrives, in every phase (a
        continuous-inflow SBR); the volume follows the inflow minus the decant.
        ``"storage"``: a holding volume inside the unit receives it and the tank
        draws ``feed_flow`` from it during fill phases; overflow leaves through
        ``overflow_port``. ``"batch"``: the inlet must deliver ``feed_flow``
        during fill phases and nothing otherwise, which each solve checks.
    storage_volume : float, optional
        Capacity of the holding volume (m³). Required with ``feed="storage"``,
        unset otherwise.
    overflow_port : str
        Name of the port the holding volume overflows through (default
        ``"overflow"``); the unit has it only with ``feed="storage"``.
    waste_flow : float, optional
        Sludge flow (m³/d) drawn during ``waste`` phases. Required when a phase
        wastes, unset otherwise. The plant parameter ``"<unit>.waste_flow"``.
    waste_port : str
        Name of the port the wasted sludge leaves through (default
        ``"waste"``); the unit has it only when a phase wastes.

    Other Parameters
    ----------------
    particulate_species : sequence of str
        Species that settle; the settling model clarifies these in the decant
        draw. Empty (the default): every species the model's ``phase`` marks
        particulate (:mod:`aquakin.core.phases`; the ASM ``X*``, a lumped TSS
        state included).
    initial_fraction : float
        Starting fill level ``V0 / full_volume`` (the heel left after the
        previous decant). Default 0.25.
    do_sat : float
        Oxygen saturation in the aeration term ``kLa*(do_sat - C_O2)``, in the
        unit of ``oxygen_species``, unconverted (the default 8.0 is gO2/m3; see
        :class:`~aquakin.plant.cstr.Aeration`). The plant parameter
        ``"<unit>.do_sat"``.
    oxygen_species : str
        The aerated species (default ``"SO"``; ``"SO2"`` in the ASM3-based
        models). A phase with ``kla > 0`` needs it in the model.
    aeration : SBRAeration, optional
        The oxygen-transfer corrections and co-stripped gases of the aerated
        phases. ``None`` (default) applies none: the aeration term is
        ``kLa*(do_sat - C_O2)``.
    initial_concentrations : jnp.ndarray, optional
        Initial bulk concentration vector (defaults to the model defaults).
    cycle_origin : float
        Time (d) at which phase 0 of a cycle begins (default 0).
    storage_initial_fraction : float
        Starting level of the holding volume, as a fraction of
        ``storage_volume`` (default 0.5). With ``feed="storage"`` only.
    storage_initial_concentrations : jnp.ndarray, optional
        Initial concentration vector of the holding volume (defaults to the
        model defaults). With ``feed="storage"`` only.
    """

    name: str
    model: CompiledModel
    phases: Sequence[SBRPhase]
    full_volume: float
    feed_flow: float | None
    decant_flow: float
    settling: SettlingModel
    particulate_species: Sequence[str] = ()
    initial_fraction: float = 0.25
    conditions: dict = field(default_factory=dict)
    do_sat: float = 8.0
    oxygen_species: str = "SO"
    initial_concentrations: jnp.ndarray | None = None
    cycle_origin: float = 0.0
    input_port: str = "feed"
    output_port: str = "effluent"
    feed: Literal["continuous", "storage", "batch"] | None = None
    storage_volume: float | None = None
    storage_initial_fraction: float = _DEFAULT_STORAGE_FRACTION
    storage_initial_concentrations: jnp.ndarray | None = None
    overflow_port: str = "overflow"
    waste_flow: float | None = None
    waste_port: str = "waste"
    # Added after plants with an SBR were first saved: written when set, and last, so
    # that a call by position written before it existed means the same.
    aeration: SBRAeration | None = field(  # pyright: ignore[reportIncompatibleVariableOverride]  the SBR's own setting; AerationUnit reads the spec it builds from it through _aeration_spec
        default=None, metadata={"written_when_set": True}
    )

    parameter_settings = ("feed_flow", "decant_flow", "waste_flow", "do_sat")
    # The tank's volume is its state, so the SBR has no fixed size to make a parameter.
    size_settings = ()

    def __post_init__(self) -> None:
        # Check the settings and build the phase schedule now, so a bad setting
        # is refused at construction; _schedule rebuilds both after an edit.
        _ = self._schedule
        self._init_conditions(self.conditions)
        self._setup_aeration()

    @property
    def _schedule(self) -> _PhaseSchedule:
        """The phase schedule and aeration spec of the live settings, rebuilt,
        checks included, when any setting is edited
        (:func:`~aquakin.plant.derived.derived`)."""
        return derived(self, "_schedule_memo", settings(self), self._build_schedule)

    def _build_schedule(self) -> _PhaseSchedule:
        """Check the settings and build :attr:`_schedule` from them.

        Raises
        ------
        ValueError
            If a setting is refused (no phase, a phase that does not last, an
            unknown feed mode, ...).
        """
        check_positive(self.name, "full_volume", self.full_volume)
        self._check_feed()
        if not self.phases:
            raise ValueError(f"SBRUnit '{self.name}' needs at least one phase.")
        self._check_waste()
        check_not_negative(
            f"SBRUnit '{self.name}'",
            decant_flow=self.decant_flow,
            do_sat=self.do_sat,
            **{f"{p.name}.kla": p.kla for p in self.phases},
        )
        if any(p.duration <= 0 for p in self.phases):
            raise ValueError(f"SBRUnit '{self.name}' phase durations must be > 0.")
        if not (0.0 < self.initial_fraction <= 1.0):
            raise ValueError(f"SBRUnit '{self.name}' initial_fraction must be in (0, 1].")
        for s in self.particulate_species:
            if s not in self.model.species_index:
                raise ValueError(
                    f"SBRUnit '{self.name}' particulate species '{s}' not in the model."
                )

        # Phase schedule (concrete floats; static).
        durations = [float(p.duration) for p in self.phases]
        period = float(sum(durations))
        cum = []
        acc = 0.0
        for d in durations:
            acc += d
            cum.append(acc)
        interior_breaks = jnp.asarray(cum[:-1])  # within-cycle boundaries
        phase_starts = [0.0] + cum[:-1]  # phase start offsets

        # Per-phase flag/value arrays, indexed by phase index.
        feed = jnp.asarray([1.0 if p.feed else 0.0 for p in self.phases])
        decant = jnp.asarray([1.0 if p.decant else 0.0 for p in self.phases])
        waste = jnp.asarray([1.0 if p.waste else 0.0 for p in self.phases])
        aerated = [p.name for p in self.phases if p.kla > 0]
        repeated = sorted({n for n in aerated if aerated.count(n) > 1})
        if repeated:
            raise ValueError(
                f"SBRUnit '{self.name}': aerated phases {repeated} share a name; each "
                "aerated phase's kLa is the plant parameter '<sbr>.<phase>.kla', so give "
                "them distinct names."
            )
        settle = jnp.asarray([1.0 if p.settle else 0.0 for p in self.phases])

        # Mixing flag: a settle phase is never mixed; otherwise use the explicit
        # `mixed` if given, else derive it as fed-or-aerated. Quiescent decant/idle
        # phases are thus not mixed, so the settling model holds clarity there.
        def _is_mixed(p: SBRPhase) -> bool:
            if p.settle:
                return False
            if p.mixed is not None:
                return bool(p.mixed)
            return bool(p.feed or p.kla > 0.0)

        mixed = jnp.asarray([1.0 if _is_mixed(p) else 0.0 for p in self.phases])

        # The Aeration the AerationUnit readers apply, built only when a phase
        # is aerated (which refuses a model without the oxygen species); each
        # phase sets its own kLa (``_kla``).
        spec = self._phase_aeration() if self._aerated else None

        # Bind the settling model's particulate mask; unnamed, the particulates
        # are the model's (as the MBR's are).
        self.settling.bind(self.model, list(self.separated_solids()[1]))
        return _PhaseSchedule(
            period=period,
            interior_breaks=interior_breaks,
            phase_starts=tuple(phase_starts),
            feed=feed,
            decant=decant,
            waste=waste,
            settle=settle,
            mixed=mixed,
            spec=spec,
        )

    @property
    def _period(self) -> float:
        return self._schedule.period

    @property
    def _interior_breaks(self) -> jnp.ndarray:
        return self._schedule.interior_breaks

    @property
    def _phase_starts(self) -> tuple[float, ...]:
        return self._schedule.phase_starts

    @property
    def _feed(self) -> jnp.ndarray:
        return self._schedule.feed

    @property
    def _decant(self) -> jnp.ndarray:
        return self._schedule.decant

    @property
    def _waste(self) -> jnp.ndarray:
        return self._schedule.waste

    @property
    def _settle(self) -> jnp.ndarray:
        return self._schedule.settle

    @property
    def _mixed(self) -> jnp.ndarray:
        return self._schedule.mixed

    @property
    def _aerated(self) -> bool:
        return any(p.kla > 0 for p in self.phases)

    @property
    def _aeration_spec(self) -> Aeration | None:
        """The aerated phases as one ``Aeration`` (:meth:`_phase_aeration`),
        ``None`` when no phase is aerated."""
        return self._schedule.spec

    def _aeration_setpoints(self) -> dict[str, float | str]:
        """None: the SBR lists its aeration parameters after its own, in
        :meth:`_setpoint_values`."""
        return {}

    @property
    def time_phased(self) -> bool:
        """True: the kLa and the mixing follow the phases."""
        return True

    def mechanically_mixed(self, t) -> jnp.ndarray:
        """1 in a phase the tank is mixed (:class:`SBRPhase`'s ``mixed``: by
        default a fed or aerated phase), 0 in a settle phase and a quiescent
        decant or idle phase.

        Parameters
        ----------
        t : float or jnp.ndarray
            Plant time, which selects the phase.

        Returns
        -------
        jnp.ndarray
            Scalar, 0 or 1.
        """
        return self._mixed[self._phase_index(jnp.asarray(t))]

    @property
    def _corrections(self) -> SBRAeration:
        """The aeration corrections, the defaults when none are given."""
        return self.aeration if self.aeration is not None else SBRAeration()

    def _phase_aeration(self) -> Aeration:
        """The aerated phases as an :class:`~aquakin.plant.cstr.Aeration`: the
        oxygen species, ``do_sat`` and the corrections, at a placeholder kLa of 0
        that :meth:`_kla` replaces with the phase's."""
        c = self._corrections
        return Aeration(
            kla=0.0,
            do_sat=self.do_sat,
            species=self.oxygen_species,
            temperature_correction=c.temperature_correction,
            ref_T=c.ref_T,
            alpha=c.alpha,
            beta=c.beta,
            pressure_factor=c.pressure_factor,
            kla_theta=c.kla_theta,
            saturation_model=c.saturation_model,
            stripped=c.stripped,
            air=c.air,
        )

    def _check_feed(self) -> None:
        """Refuse a missing or unknown ``feed`` mode, and settings it does not use."""
        if self.feed is None:
            raise ValueError(
                f"SBRUnit '{self.name}' needs a feed mode, feed=..., saying how the tank "
                f"takes the flow arriving on its feed port: {_mode_list()}."
            )
        if self.feed not in FEED_MODES:
            raise ValueError(
                f"SBRUnit '{self.name}' feed={self.feed!r} is not a feed mode; use one of "
                f"{_mode_list()}."
            )
        if self.feed == "continuous" and self.feed_flow is not None:
            raise ValueError(
                f"SBRUnit '{self.name}' takes the inlet flow as it arrives with "
                f"feed='continuous', so feed_flow does not apply; leave it unset "
                f"(feed_flow=None)."
            )
        if self.feed != "continuous":
            check_positive(self.name, "feed_flow", self.feed_flow)
        if self.feed == "storage":
            check_positive(self.name, "storage_volume", self.storage_volume)
            if not (0.0 < self.storage_initial_fraction <= 1.0):
                raise ValueError(
                    f"SBRUnit '{self.name}' storage_initial_fraction must be in (0, 1]."
                )
            return
        unset = {
            "storage_volume": self.storage_volume is None,
            "storage_initial_fraction": (
                self.storage_initial_fraction == _DEFAULT_STORAGE_FRACTION
            ),
            "storage_initial_concentrations": self.storage_initial_concentrations is None,
        }
        given = [name for name, is_unset in unset.items() if not is_unset]
        if given:
            raise ValueError(
                f"SBRUnit '{self.name}' has no holding volume with feed={self.feed!r}, so "
                f"{', '.join(given)} does not apply; leave it unset, or use feed='storage'."
            )

    def _check_waste(self) -> None:
        """Require a positive ``waste_flow`` when a phase wastes, and refuse one
        when none does."""
        if self._wastes:
            check_positive(self.name, "waste_flow", self.waste_flow)
        elif self.waste_flow is not None:
            raise ValueError(
                f"SBRUnit '{self.name}' has no waste phase, so waste_flow does not apply; "
                "leave it unset, or mark the phase that wastes with waste=True."
            )

    @property
    def _storage(self) -> bool:
        return self.feed == "storage"

    @property
    def _wastes(self) -> bool:
        return any(p.waste for p in self.phases)

    def _setpoint_values(self) -> dict[str, float | str]:
        """``decant_flow``, ``feed_flow`` where it sets a flow (the draw from the
        holding volume, ``feed="storage"``; a batch feed's only checks the inlet),
        and when a phase is aerated ``do_sat``, each aerated phase's kLa as
        ``"<phase>.kla"``, then the corrections ``alpha`` and ``beta``."""
        values = super()._setpoint_values()
        if not self._storage:
            values.pop("feed_flow", None)
        klas = {f"{p.name}.kla": p.kla for p in self.phases if p.kla > 0}
        if not klas:
            values.pop("do_sat")
            return values
        c = self._corrections
        return {**values, **klas, "alpha": c.alpha, "beta": c.beta}

    def settings_at(self, values: Mapping[str, float]) -> dict[str, object]:
        """The phases' kLa put in ``phases``, and ``alpha`` and ``beta`` in the
        ``aeration`` corrections, with the unit's own settings."""
        out = super().settings_at(values)
        if any(f"{p.name}.kla" in values for p in self.phases):
            out["phases"] = [
                replace(p, kla=values.get(f"{p.name}.kla", p.kla)) for p in self.phases
            ]
        corrections = {k: values[k] for k in ("alpha", "beta") if k in values}
        if corrections:
            out["aeration"] = replace(self._corrections, **corrections)
        return out

    @property
    def cycle_period(self) -> float:
        """The length of one cycle, the phases' durations summed (plant clock)."""
        return self._period

    @property
    def _feed_rate(self) -> float:
        """``feed_flow`` (m³/d) where it applies: ``__post_init__`` requires a
        positive one unless ``feed="continuous"``."""
        assert self.feed_flow is not None, "checked in __post_init__"
        return float(self.feed_flow)

    @property
    def _storage_capacity(self) -> float:
        """``storage_volume`` (m³) with ``feed="storage"``, where
        ``__post_init__`` requires a positive one."""
        assert self.storage_volume is not None, "checked in __post_init__"
        return float(self.storage_volume)

    # ----- protocol: identity / layout -----------------------------------
    def state_layout(self) -> StateLayout:
        """The declared state layout: the concentrations in the tank's liquid,
        its volume ``V`` (m³), the settling model's states (which hold no
        material), then, with ``feed="storage"``, the holding volume's
        concentrations (``storage.<species>``) and volume (``storage.V``)."""
        storage = (
            (
                *species_block(self.model, prefix="storage", compartment="storage"),
                scalar("storage.V", "m3"),
            )
            if self._storage
            else ()
        )
        return StateLayout.of(
            species_block(self.model),
            (scalar("V", "m3"),),
            self.settling.extra_state_layout(),
            storage,
        )

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """The tank's liquid volume and, with ``feed="storage"``, the holding
        volume's (m³), both states."""
        volumes = {"liquid": self._split(state)[1]}
        if self._storage:
            volumes["storage"] = self._split_storage(state)[1]
        return volumes

    def separated_solids(self) -> tuple[str, Sequence[str]]:
        """The particulates that settle: those named, else every one of the
        model's (:class:`~aquakin.plant.units.SolidsSeparatingUnit`)."""
        return "particulate_species", self.particulate_species or particulate_species(self.model)

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        ports = [self.output_port]
        if self._storage:
            ports.append(self.overflow_port)
        if self._wastes:
            ports.append(self.waste_port)
        return ports

    def _initial(self, given) -> jnp.ndarray:
        return self.model.default_concentrations() if given is None else jnp.asarray(given)

    def initial_state(self) -> jnp.ndarray:
        V0 = jnp.asarray([self.initial_fraction * float(self.full_volume)])
        parts = [
            self._initial(self.initial_concentrations),
            V0,
            self.settling.initial_extra_state(),
        ]
        if self._storage:
            V_s0 = self.storage_initial_fraction * self._storage_capacity
            parts += [self._initial(self.storage_initial_concentrations), jnp.asarray([V_s0])]
        return jnp.concatenate(parts)

    # ----- phase helpers --------------------------------------------------
    def _phase_index(self, t: jnp.ndarray) -> jnp.ndarray:
        """Index of the active phase at time ``t`` (cyclic, jit/AD-safe)."""
        tau = jnp.mod(t - self.cycle_origin, self._period)
        return jnp.searchsorted(self._interior_breaks, tau, side="right")

    def _split(self, state: jnp.ndarray):
        """``(C, V, settling state)`` of the tank."""
        n = self.model.n_species
        return state[:n], state[n], state[n + 1 : n + 1 + self.settling.extra_state_size()]

    def _split_storage(self, state: jnp.ndarray):
        """``(C, V)`` of the holding volume: the state's tail (``feed="storage"``)."""
        n = self.model.n_species
        return state[-(n + 1) : -1], state[-1]

    def missing_state(self, entries) -> dict[str, float]:
        """The settling states a saved state leaves out
        (:meth:`~aquakin.plant.settling.SettlingModel.missing_state`)."""
        return self.settling.missing_state(entries)

    def storage_flows(self, t, state: jnp.ndarray, inflow, params=None) -> dict:
        """The holding volume's flows at ``t`` (``feed="storage"``).

        The draw is ``feed_flow`` in a fill phase while the level is above two
        :data:`STORAGE_BAND` of ``storage_volume``; below that it ramps down to
        what arrives (at most the demand), reached at one band, so the holding
        volume never runs dry. The overflow is the surplus of inflow over the
        draw, ramping in over the band below full, so the level never exceeds
        ``storage_volume``. Both ramps are continuous in the level, so neither
        needs a located event and the gradient is that of the model.

        Parameters
        ----------
        t : float or jnp.ndarray
            Plant time, which selects the phase.
        state : jnp.ndarray
            The unit's state.
        inflow : float or jnp.ndarray
            Flow arriving on the feed port (m³/d).
        params : jnp.ndarray, optional
            The unit's parameter vector, whose ``feed_flow`` the draw uses.
            ``None`` (default) uses the unit's own ``feed_flow``.

        Returns
        -------
        dict
            ``draw`` (into the tank), ``overflow`` (out of ``overflow_port``)
            and ``shortfall`` (the demand the holding volume could not supply),
            each a flow (m³/d).
        """
        demand = self._feed[self._phase_index(jnp.asarray(t))] * self._setting("feed_flow", params)
        V_s = self._split_storage(state)[1]
        capacity = self._storage_capacity
        band = STORAGE_BAND * capacity
        draw = limited_release(V_s, band, band, demand, inflow)
        full = jnp.clip((V_s - (capacity - band)) / band, 0.0, 1.0)
        overflow = full * at_least(inflow - draw, 0.0)
        return {"draw": draw, "overflow": overflow, "shortfall": demand - draw}

    def _tank_feed(self, t, state: jnp.ndarray, inlet: Stream, params):
        """``(Q, C)`` of what enters the tank: the inlet itself, or the draw from
        the holding volume at its concentrations."""
        if not self._storage:
            return inlet.Q, inlet.C
        draw = self.storage_flows(t, state, inlet.Q, params)["draw"]
        return draw, self._split_storage(state)[0]

    # ----- the batch feed's inlet check -----------------------------------
    def check_inlet_flows(self, inlets: dict, t0: float, t1: float) -> None:
        """Refuse a ``feed="batch"`` inlet that does not deliver ``feed_flow``
        during fill phases and nothing otherwise over ``(t0, t1)``
        (:class:`~aquakin.plant.units.InletFlowCheckedUnit`).

        The inlet flow is read just inside both ends and at the middle of every
        phase in the span, and at every sample time of a sampled influent
        within it, and must match to :data:`BATCH_FLOW_RTOL` of ``feed_flow``.
        Other feed modes take whatever arrives and check nothing.

        Parameters
        ----------
        inlets : dict
            ``{port: influent or None}``: the influent feeding each input port
            on the plant's clock, ``None`` when another unit feeds it.
        t0, t1 : float
            The solve span, on the plant's clock.

        Raises
        ------
        WiringError
            If another unit feeds a batch-fed tank, so its flow cannot be checked.
        ValueError
            If the influent's flow departs from the fill schedule, naming the
            first time it does.
        """
        if self.feed != "batch":
            return
        source = inlets.get(self.input_port)
        if source is None:
            raise WiringError(
                f"SBRUnit '{self.name}' has feed='batch', which needs an influent on "
                f"'{self.input_port}' so its flow can be checked against the fill "
                f"schedule before the solve; another unit feeds it, or nothing does. Use "
                f"feed='continuous' (the tank takes the flow as it arrives) or "
                f"feed='storage' (a holding volume receives it)."
            )
        times, expected = self._batch_check_points(t0, t1, source)
        with jax.ensure_compile_time_eval():
            Q = np.asarray(jax.vmap(lambda t: source.at(t).Q)(jnp.asarray(times)))
        Q = np.broadcast_to(Q, times.shape)
        off = np.abs(Q - expected) > BATCH_FLOW_RTOL * self._feed_rate
        if off.any():
            i = int(np.argmax(off))
            where = "a fill phase" if expected[i] > 0.0 else "a phase that is not a fill"
            raise ValueError(
                f"SBRUnit '{self.name}' has feed='batch', but its inlet delivers "
                f"Q={Q[i]:.6g} at t={times[i]:.6g}, in {where}, where the schedule "
                f"wants {expected[i]:.6g} (feed_flow during fill phases, 0 otherwise). "
                f"Feed it only during fill phases at feed_flow, or use "
                f"feed='continuous' or feed='storage'."
            )

    def _phase_spans(self, t0: float, t1: float):
        """Each phase occurrence within ``(t0, t1)``, in time order.

        Yields
        ------
        tuple of (float, float, SBRPhase)
            The start and end of the occurrence, clipped to the span, and its
            phase.
        """
        k = int(np.floor((t0 - self.cycle_origin) / self._period))
        while self.cycle_origin + k * self._period < t1:
            base = self.cycle_origin + k * self._period
            for phase, start in zip(self.phases, self._phase_starts, strict=True):
                a = max(base + start, t0)
                b = min(base + start + float(phase.duration), t1)
                if b > a:
                    yield a, b, phase
            k += 1

    def _batch_check_points(self, t0: float, t1: float, source):
        """The times the batch check reads the inlet flow at, and the flow the
        schedule wants at each."""
        samples = np.asarray(source.t) if isinstance(source, InfluentSeries) else np.empty(0)
        times: list[float] = []
        expected: list[float] = []
        for a, b, phase in self._phase_spans(t0, t1):
            inset = _BATCH_CHECK_INSET * (b - a)
            lo, hi = np.searchsorted(samples, [a + inset, b - inset])
            points = [a + inset, 0.5 * (a + b), b - inset, *samples[lo:hi]]
            times += points
            expected += [self._feed_rate if phase.feed else 0.0] * len(points)
        return np.asarray(times), np.asarray(expected)

    # ----- the volume budget ------------------------------------------------
    def check_volume_schedule(self, state, params, inlets: dict, t0: float, t1: float) -> None:
        """Refuse a cycle schedule that overfills or empties the tank over
        ``(t0, t1)`` (:class:`~aquakin.plant.units.VolumeScheduledUnit`).

        Starting from the volume in ``state``, the tank loses ``decant_flow``
        in decant phases and ``waste_flow`` in waste phases, and takes its feed:

        - ``feed="batch"``: ``feed_flow`` in fill phases, the flow the solve
          follows (the inlet is checked against it), so the volume must stay
          within ``(0, full_volume]``;
        - ``feed="storage"``: at most ``feed_flow`` in fill phases (the draw
          falls short when the holding volume runs low), so only emptying is
          certain and only it is refused;
        - ``feed="continuous"`` with an influent on the feed port: that
          influent's flow, integrated over the span (exactly at a sampled
          influent's sample times, and on :data:`VOLUME_CHECK_POINTS` points
          per phase), refused like a batch feed. A tank fed by another unit is
          not checked, since its inflow is not known before the solve.

        Parameters
        ----------
        state : jnp.ndarray
            The unit's state at ``t0``.
        params : jnp.ndarray
            The unit's parameter vector (its ``feed_flow``, ``decant_flow`` and
            ``waste_flow``).
        inlets : dict
            ``{port: influent or None}``: the influent feeding each input port
            on the plant's clock, ``None`` when another unit feeds it.
        t0, t1 : float
            The solve span, on the plant's clock.

        Raises
        ------
        ValueError
            If the volume would pass ``full_volume`` (``feed="batch"`` or an
            influent-fed ``"continuous"``) or fall to empty, naming the phase
            and the time it does.
        """
        source = inlets.get(self.input_port)
        if self.feed == "continuous" and source is None:
            return
        volume = float(self._split(state)[1])
        rate = {
            # A batch feed's flow is the inlet's, checked against feed_flow; only
            # the holding volume's draw is a parameter.
            "feed": self._feed_rate if self.feed == "batch" else 0.0,
            "decant": float(self._setting("decant_flow", params)),
            "waste": float(self._setting("waste_flow", params)) if self._wastes else 0.0,
        }
        if self._storage:
            rate["feed"] = float(self._setting("feed_flow", params))
        full = float(self.full_volume)
        tol = VOLUME_BUDGET_RTOL * full
        for a, b, phase in self._phase_spans(t0, t1):
            times, inflow = self._phase_inflow(a, b, phase, rate, source)
            q_out = rate["decant"] * phase.decant + rate["waste"] * phase.waste
            net = inflow - q_out
            path = volume + np.concatenate(
                [[0.0], np.cumsum(0.5 * (net[1:] + net[:-1]) * np.diff(times))]
            )
            volume = float(path[-1])
            if self.feed != "storage" and path.max() > full + tol:
                i = int(np.argmax(path > full + tol))
                raise ValueError(
                    f"SBRUnit '{self.name}' overfills: its '{phase.name}' phase takes the "
                    f"tank to {path[i]:.6g} m³ at t={times[i]:.6g}, above full_volume="
                    f"{full:.6g} m³. {self._budget_advice('overfill', rate)}"
                )
            if path.min() < tol:
                i = int(np.argmax(path < tol))
                raise ValueError(
                    f"SBRUnit '{self.name}' runs dry: its '{phase.name}' phase draws the "
                    f"tank down to {path[i]:.6g} m³ at t={times[i]:.6g}, empty or below. "
                    f"{self._budget_advice('dry', rate)}"
                )

    def _phase_inflow(self, a: float, b: float, phase, rate: dict, source):
        """The times across one phase occurrence ``(a, b)`` and the flow into the
        tank at each: ``feed_flow`` (in a fill phase) for a batch or storage
        feed; for a continuous feed, the influent ``source`` at its sample
        times in the phase and on :data:`VOLUME_CHECK_POINTS` points."""
        if self.feed != "continuous":
            return np.asarray([a, b]), np.full(2, rate["feed"] * phase.feed)
        times = np.linspace(a, b, VOLUME_CHECK_POINTS)
        if isinstance(source, InfluentSeries):
            samples = np.asarray(source.t)
            times = np.union1d(times, samples[(samples > a) & (samples < b)])
        with jax.ensure_compile_time_eval():
            Q = np.asarray(jax.vmap(lambda t: source.at(t).Q)(jnp.asarray(times)))
        return times, np.broadcast_to(Q, times.shape)

    def _budget_advice(self, problem: str, rate: dict) -> str:
        """What to change for an ``"overfill"`` or a tank that runs ``"dry"``,
        with what one cycle fills and draws off where the feed is scheduled."""
        out = self._cycle_volume("out", rate)
        if self.feed == "continuous":
            what = f"The inflow outpaces the {out:.6g} m³ each cycle draws off"
            if problem == "dry":
                what = f"Each cycle draws off {out:.6g} m³, more than the inflow refills"
        else:
            most = "at most " if problem == "dry" else ""
            what = (
                f"Each cycle fills {most}{self._cycle_volume('feed', rate):.6g} m³ and draws "
                f"off {out:.6g} m³"
            )
        if problem == "overfill":
            return (
                f"{what}; balance the feed against decant_flow (and waste_flow), or start "
                "lower (initial_fraction)."
            )
        return (
            f"{what}; lower decant_flow (or waste_flow), shorten the decant, or start fuller "
            "(initial_fraction)."
        )

    def _cycle_volume(self, which: str, rate: dict) -> float:
        """The volume (m³) one cycle fills (``"feed"``) or draws off
        (``"out"``: decant and waste) at the flows ``rate``."""
        if which == "feed":
            return sum(rate["feed"] * float(p.duration) for p in self.phases if p.feed)
        return sum(
            (rate["decant"] * p.decant + rate["waste"] * p.waste) * float(p.duration)
            for p in self.phases
        )

    # ----- structural coupling (issue #388) ------------------------------
    def coupling_pattern(self):
        """Structural Jacobian sparsity, over phases.

        State is ``[C (n_species), V, <settling-model state>]``. The within-phase
        RHS is smooth, but the active phase is a constant per phase (it switches at
        the located cycle events, not with the state), so the structural superset
        is the **union over phases**. Two nonlinearities feed the ``self`` block:
        the reaction kinetics (a saturated Monod term is numerically invisible to
        a probe, so the model's syntactic AST pattern is unioned into the species
        sub-block) and the settling clarity dynamics + the ``1/V`` convection
        (smooth nonlinearities whose branches AD over diverse states exercises, as
        for the Takacs settler -- unioned via :func:`ad_union` at each phase's
        representative time). ``inlet``: the convective dilution diagonal on the
        species; the feed couples no other state. With ``feed="storage"`` the
        inlet feeds the holding volume (``[C_s, V_s]`` at the tail) instead and
        the tank draws from it: the tank's species couple to the holding
        volume's species and level, as do the tank volume and the holding
        volume's own rows.
        """
        import jax
        import numpy as np

        from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
        from aquakin.plant.coupling import CouplingPattern, ad_union

        net = self.model
        n = net.n_species
        m = self.state_size
        params = net.default_parameters()
        state0 = np.asarray(self.initial_state())
        base_C = jnp.asarray(np.maximum(np.abs(np.asarray(net.default_concentrations())), 1e-3))
        q = self.feed_flow if self.feed_flow is not None else self.full_volume / self._period
        inlet = {self.input_port: Stream(Q=jnp.asarray(q), C=base_C, model=net)}

        # AD over diverse states, unioned over a representative time in each phase
        # (so the fill/decant/settle couplings all appear). A Monod term is invisible
        # to this, so the rate AST is unioned in below.
        self_pat = np.zeros((m, m), dtype=bool)
        for p, start in enumerate(self._phase_starts):
            t_p = jnp.asarray(self.cycle_origin + start + 0.5 * float(self.phases[p].duration))

            def jac(s, _t=t_p):
                return jax.jacfwd(lambda x: self.rhs(_t, x, inlet, params))(s)

            self_pat |= ad_union(jac, state0)
        self_pat[:n, :n] |= structural_sparsity_pattern(net)  # saturated kinetics
        np.fill_diagonal(self_pat, True)

        # Feed enters only through ``q_in/V*(C_in - C)`` -- diagonal in species, no
        # coupling into V or the settling state -- into the tank, or into the
        # holding volume when there is one.
        eye = np.eye(n, dtype=bool)
        inlet_pat = np.zeros((m, n), dtype=bool)
        if not self._storage:
            inlet_pat[:n, :] = eye
            return CouplingPattern(self_pattern=self_pat, inlet_pattern=inlet_pat)
        s0 = m - n - 1  # the holding volume's block [C_s, V_s]
        inlet_pat[s0 : s0 + n, :] = eye
        self_pat[:n, s0 : s0 + n] |= eye  # the draw carries the held concentrations
        self_pat[s0 : s0 + n, s0 : s0 + n] |= eye
        self_pat[: n + 1, m - 1] = True  # the draw (tank species, V) follows the level
        self_pat[s0:, m - 1] = True
        return CouplingPattern(self_pattern=self_pat, inlet_pattern=inlet_pat)

    # ----- protocol: behaviour -------------------------------------------
    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        C, V, extra = self._split(state)
        idx = self._phase_index(t)
        q_out = self._decant[idx] * self._setting("decant_flow", params)
        c_decant = self.settling.decant_multiplier(C, V, extra) * C
        # The tank is at its static T (its kinetics run there); the held feed
        # overflows at the feed's.
        feed_T = mixed_scalars(inputs, [self.input_port], keys=("T",))
        tank_T = held_temperature_scalars(self, feed_T, params)
        out = {self.output_port: Stream(Q=q_out, C=c_decant, model=self.model, scalars=tank_T)}
        if self._wastes:
            q_w, c_waste = self._waste_draw(idx, C, V, extra, params)
            out[self.waste_port] = Stream(Q=q_w, C=c_waste, model=self.model, scalars=tank_T)
        if self._storage:
            overflow = self.storage_flows(t, state, inputs[self.input_port].Q, params)["overflow"]
            C_s = self._split_storage(state)[0]
            out[self.overflow_port] = Stream(Q=overflow, C=C_s, model=self.model, scalars=feed_T)
        return out

    def _waste_draw(self, idx, C, V, extra, params):
        """``(flow, concentrations)`` of the waste draw in phase ``idx``: the
        ``waste_flow`` in a waste phase (zero otherwise), at the bottom-of-tank
        concentration the settling model reports."""
        q_w = self._waste[idx] * self._setting("waste_flow", params)
        return q_w, self.settling.waste_multiplier(C, V, extra) * C

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Effluent flow = ``decant_flow`` during a decant phase, else 0; the
        waste flow likewise in a waste phase; with ``feed="storage"`` the
        overflow too, from the holding volume's level. Reads the time and the
        state from the flow context."""
        t = jnp.zeros(()) if (ctx is None or ctx.t is None) else ctx.t
        idx = self._phase_index(t)
        out = {self.output_port: self._decant[idx] * self._setting("decant_flow", params)}
        if self._wastes:
            out[self.waste_port] = self._waste[idx] * self._setting("waste_flow", params)
        if self._storage:
            flows = self.storage_flows(
                t, context_state(ctx, self.name), input_flows[self.input_port], params
            )
            out[self.overflow_port] = flows["overflow"]
        return out

    def _reaction_conditions(
        self, inputs: dict[str, Stream], signals: dict | None, params=None
    ) -> dict:
        """The static conditions: the SBR runs its kinetics at its static ``T``
        (see the class docstring), the temperature at its ``T`` parameter."""
        return self._static_conditions(params)

    def _kla(self, params, t=None):
        """The clean-water oxygen kLa of the phase active at plant time ``t`` (0
        in an unaerated phase), from each aerated phase's ``"<phase>.kla"``
        parameter in ``params`` (its own when ``None``).

        Raises
        ------
        ValueError
            When ``t`` is not given: the kLa depends on the phase.
        """
        if t is None:
            raise ValueError(
                f"SBRUnit '{self.name}' aerates by phase, so its kLa depends on the time; "
                "pass the plant time t."
            )
        kla = jnp.stack(
            [
                self._setting(f"{p.name}.kla", params) if p.kla > 0 else jnp.asarray(0.0)
                for p in self.phases
            ]
        )
        return kla[self._phase_index(jnp.asarray(t))]

    def _aeration_conditions(self, inputs: dict, signals: dict | None, params):
        """``(conditions, T)`` at the SBR's static conditions, where its kinetics
        run (see the class docstring): the temperature at its ``T``
        parameter, in kelvin (:meth:`static_temperature_K`)."""
        conditions = self._static_conditions(params)
        return conditions, self.static_temperature_K(params)

    def reaction_volumes(self, state: jnp.ndarray, params: jnp.ndarray):
        """The volume each species' reaction term acts in: the tank's current
        liquid volume ``V`` from the state, for every species (the holding
        volume does not react).

        Parameters
        ----------
        state : jnp.ndarray
            The unit's state ``[C, V, <settling state>, ...]``.
        params : jnp.ndarray
            The unit's parameter vector (unused).

        Returns
        -------
        jnp.ndarray
            Shape ``(n_species,)`` (m³).
        """
        return jnp.full(self.model.n_species, self._split(state)[1], dtype=float)

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        C, V, extra = self._split(state)
        idx = self._phase_index(t)
        inlet = inputs[self.input_port]
        q_in, C_in = self._tank_feed(t, state, inlet, params)
        q_out = self._decant[idx] * self._setting("decant_flow", params)
        settle_on = self._settle[idx]
        mix_on = self._mixed[idx]

        V_safe = jnp.maximum(V, _EPS_V)
        c_decant = self.settling.decant_multiplier(C, V, extra) * C

        # Variable-volume mass balance: d(VC)/dt = Q_in C_in - Q_out C_decant + V r,
        # with dV/dt = Q_in - Q_out, gives the concentration form below. Drawing a
        # clarified (low-particulate) decant therefore concentrates the retained
        # solids -- mass is conserved whatever the settling model reports. A waste
        # draw enters the same way, at the bottom-of-tank concentration.
        convection = q_in / V_safe * (C_in - C) - q_out / V_safe * (c_decant - C)
        q_w = jnp.zeros(())
        if self._wastes:
            q_w, c_waste = self._waste_draw(idx, C, V, extra, params)
            convection = convection - q_w / V_safe * (c_waste - C)

        chemistry = self._reaction(C, params, self._reaction_conditions(inputs, signals, params))

        aeration = self.aeration_term(C, inputs, params, signals, t)

        dC = convection + chemistry + aeration
        dV = jnp.reshape(q_in - q_out - q_w, (1,))
        # The settling zones evolve, and the draws move them: each draw changes
        # the bulk the settling state is a ratio to.
        d_extra = self.settling.extra_rhs(C, V, extra, settle_on, mix_on) + self.settling.draw_rhs(
            C, V, extra, q_out, q_w
        )
        if not self._storage:
            return jnp.concatenate([dC, dV, d_extra])
        # The holding volume is a non-reacting mixed tank: the inlet in, the draw
        # and the overflow out at its own concentrations.
        C_s, V_s = self._split_storage(state)
        flows = self.storage_flows(t, state, inlet.Q, params)
        dC_s = inlet.Q / jnp.maximum(V_s, _EPS_V) * (inlet.C - C_s)
        dV_s = jnp.reshape(inlet.Q - flows["draw"] - flows["overflow"], (1,))
        return jnp.concatenate([dC, dV, d_extra, dC_s, dV_s])

    # ----- located phase-transition events -------------------------------
    def cycle_events(self, t0: float, t1: float) -> list[Event]:
        """The phase-transition times in ``(t0, t1)`` as one located time event.

        The plant collects this so the integrator lands exactly on every phase
        switch -- the flow/aeration discontinuities are resolved at the boundary
        rather than stepped across. Returns ``[]`` when no switch falls inside
        the span (e.g. a sub-phase-length solve)."""
        t0 = float(t0)
        t1 = float(t1)
        times: list[float] = []
        # First whole-cycle index whose phase starts could fall at/after t0.
        k = int((t0 - self.cycle_origin) // self._period) - 1
        while True:
            base = self.cycle_origin + k * self._period
            if base - self._period > t1:
                break
            for off in self._phase_starts:
                tt = base + off
                if t0 < tt < t1:
                    times.append(tt)
            if base > t1:
                break
            k += 1
        times = sorted({round(t, SWITCH_TIME_DECIMALS) for t in times})
        if not times:
            return []
        return [Event(at_times=times, name=f"{self.name}_phase")]


@dataclass(frozen=True)
class StorageReport:
    """What a storage-fed SBR's holding volume did over a solve.

    Attributes
    ----------
    unit : str
        The SBR's name.
    t : numpy.ndarray
        The saved times, on the plant's clock, shape ``(n_t,)``.
    level : numpy.ndarray
        The holding volume's liquid volume (m³), shape ``(n_t,)``.
    inflow, draw, overflow, shortfall : numpy.ndarray
        Flows (m³ per plant time unit), shape ``(n_t,)``: arriving on the feed
        port, drawn into the tank, overflowing, and demanded but not drawn
        because the holding volume ran empty.
    capacity : float
        ``storage_volume`` (m³).
    overflow_volume, shortfall_volume : float
        The overflow and the shortfall over the solve (m³), from the volumes it
        integrated and not from the flows at the saved times: the shortfall is
        the fill demand less what the tank received, and the overflow the inflow
        less that and the holding volume's gain. So the shortfall does not depend
        on ``t_eval``, and the overflow only as far as an inflow that varies is
        integrated over it (trapezoids).
    notes : tuple of str
        An overflow the volumes gave although the level was never near full,
        reported as zero: it is the sampling of a varying inflow.
    """

    unit: str
    t: np.ndarray
    level: np.ndarray
    inflow: np.ndarray
    draw: np.ndarray
    overflow: np.ndarray
    shortfall: np.ndarray
    capacity: float
    overflow_volume: float
    shortfall_volume: float
    notes: tuple[str, ...] = ()

    def summary(self) -> str:
        """A short text report: the level range, and any overflow or shortfall."""
        lines = [
            f"SBR '{self.unit}' holding volume: level {self.level.min():.4g} to "
            f"{self.level.max():.4g} m³ of {self.capacity:.4g} m³",
            f"  overflowed: {self.overflow_volume:.4g} m³",
            f"  ran empty: {self.shortfall_volume:.4g} m³ of fill demand not drawn",
            *(f"  note: {note}" for note in self.notes),
        ]
        return "\n".join(lines)


def _storage_volumes(plant, solution, params, unit: str) -> tuple[float, float, tuple[str, ...]]:
    """``(overflow, shortfall, notes)`` of :class:`StorageReport`, m³.

    What the tank received is its gain in volume plus what left it. That and the
    demand are constant within each phase, so with a point either side of every
    phase switch their trapezoids are exact, however few times were saved.
    """
    sbr = plant.units[unit]
    split = split_at_switches(plant, solution)

    def term(u, t, state, inputs, signals, unit_params):
        idx = u._phase_index(t)
        out = u._decant[idx] * u._setting("decant_flow", unit_params)
        if u._wastes:
            out = out + u._waste[idx] * u._setting("waste_flow", unit_params)
        demand = u._feed[idx] * u._setting("feed_flow", unit_params)
        level = u._split_storage(state)[1]
        return u._split(state)[1], level, inputs[u.input_port].Q, demand, out

    tank, level, *flows = (
        np.asarray(a) for a in unit_terms(plant, split, params, [unit], term)[unit]
    )
    t = np.asarray(split.t_native)
    fed, demanded, left = (float(np.trapezoid(q, t)) for q in flows)
    received = float(tank[-1] - tank[0]) + left
    overflow = fed - received - float(level[-1] - level[0])
    shortfall = demanded - received
    # Each begins within two bands of its end of the volume (storage_flows).
    margin = 3.0 * STORAGE_BAND * sbr._storage_capacity
    notes = []
    if level.max() < sbr._storage_capacity - margin:
        if abs(overflow) > 1e-3 * fed:
            notes.append(
                f"overflow taken as zero: the level was not near full at any saved time or "
                f"phase switch, so the {overflow:.3g} m³ the volumes give is read as the "
                "sampling of a varying inflow; save more often to check"
            )
        overflow = 0.0
    if level.min() > margin:
        shortfall = 0.0
    return max(overflow, 0.0), max(shortfall, 0.0), tuple(notes)


def storage_report(plant, solution, unit: str, params=None) -> StorageReport:
    """Report what a ``feed="storage"`` SBR's holding volume did over a solve.

    The holding volume overflows through its own port, which the mass balance
    counts as an outflow, and running empty cuts the fill draw back to what
    arrives; this reports both as flows over the saved times, evaluated with the
    inputs the solve's right-hand side gave the unit.

    Parameters
    ----------
    plant : Plant
        The plant that was solved.
    solution : PlantSolution
        Its solution.
    unit : str
        The SBR's name.
    params : jnp.ndarray, optional
        The parameters the solve used (default: the one the solution holds; another raises ``ValueError``).

    Returns
    -------
    StorageReport

    Raises
    ------
    ValueError
        If ``unit`` is not an SBR with ``feed="storage"``.
    """
    sbr = plant.units[unit]
    if not (isinstance(sbr, SBRUnit) and sbr.feed == "storage"):
        raise ValueError(
            f"'{unit}' is not an SBRUnit with feed='storage'; it has no holding volume."
        )
    plant = solved_plant(plant, solution)
    sbr = plant.units[unit]  # as it was solved
    params = solution_parameters(plant, solution, params)

    def term(u, t, state, inputs, signals, unit_params):
        inflow = inputs[u.input_port].Q
        flows = u.storage_flows(t, state, inflow, unit_params)
        return (
            u._split_storage(state)[1],
            inflow,
            flows["draw"],
            flows["overflow"],
            flows["shortfall"],
        )

    level, inflow, draw, overflow, shortfall = (
        np.asarray(a) for a in unit_terms(plant, solution, params, [unit], term)[unit]
    )
    overflow_volume, shortfall_volume, notes = _storage_volumes(plant, solution, params, unit)
    return StorageReport(
        unit=unit,
        t=np.asarray(solution.t_native),
        level=level,
        inflow=inflow,
        draw=draw,
        overflow=overflow,
        shortfall=shortfall,
        capacity=sbr._storage_capacity,
        overflow_volume=overflow_volume,
        shortfall_volume=shortfall_volume,
        notes=notes,
    )
