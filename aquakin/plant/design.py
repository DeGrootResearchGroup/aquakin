"""Activated-sludge design layer: size from targets, report achieved metrics.

Plants are specified in the quantities a process model *integrates* -- tank
``volume``, fixed pump flows, per-species ``kLa``. But an engineer designs in
the quantities those are derived *from*: the solids retention time (SRT, sludge
age), the hydraulic retention time (HRT) and the food-to-microorganism ratio
(F:M). This module bridges the two directions:

- :func:`size_activated_sludge` -- **forward** design. Given an SRT/HRT target
  and the design flow, return the aeration volume and the wastage flow ``Qw``
  that realise them, plus the recycle pump flows.
- :func:`sludge_metrics` (also reachable as ``plant.sludge_age(solution)``) --
  the **closing** half. Given a *solved* plant, report the SRT/HRT/F:M the model
  actually achieved, by reconstructing the system solids inventory and the
  solids leaving via wastage and effluent. Because SRT is an emergent property
  of ``Qw``, this is what lets the engineer iterate ``Qw`` to a target SRT (see
  ``examples/bsm1_target_srt.py``).

The metrics are model-agnostic in mechanism but use the ASM1 TSS / BOD
aggregates (:mod:`aquakin.plant.metrics`), so they apply to the ASM activated-
sludge models; a model that tracks its suspended solids as a state (ASM2d,
ASM3) has its solids weighed by its own TSS factors instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from aquakin.plant._constants import (
    EPS_Q,
    model_tss,
    per_day,
    tss_weights,
)
from aquakin.plant.colored import _downstream
from aquakin.plant.flow_setpoint import plant_influent_over_times
from aquakin.plant.metrics import time_average
from aquakin.plant.mixer import MixerUnit
from aquakin.plant.phase_switches import split_if_resolved
from aquakin.plant.readings import BOD5_RAW_FACTOR, reading, shared_parameters
from aquakin.plant.sized import unit_volume
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant
from aquakin.plant.translators import feed_model
from aquakin.plant.units import SettledSolidsUnit, SolidsSeparatingUnit, unit_model

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.plant import Plant, PlantSolution


# ---------------------------------------------------------------------------
# Forward sizing
# ---------------------------------------------------------------------------


@dataclass
class ActivatedSludgeSizing:
    """The reactor volume and flows that realise an SRT/HRT design target.

    Attributes
    ----------
    SRT : float
        Target solids retention time (sludge age), days.
    HRT : float
        Hydraulic retention time, days.
    Q : float
        Design influent flow, m³/d.
    volume : float
        Total aeration volume, m³ (= ``Q × HRT``).
    wastage_flow : float
        Sludge-wastage flow ``Qw`` (m³/d) that hits the target SRT.
    tank_volumes : tuple of float
        Per-tank volumes when the basin is split into a cascade (else a
        single-element tuple equal to ``volume``).
    internal_recycle_flow : float or None
        Internal (mixed-liquor) recycle flow, if an ``internal_recycle_ratio``
        was supplied (= ratio × Q).
    ras_flow : float or None
        Return-activated-sludge flow, if a ``ras_ratio`` was supplied.
    wastage_from : str
        Where the wastage is drawn -- ``"mixed_liquor"`` (hydraulic SRT control,
        ``Qw = V/SRT``, concentration-independent) or ``"underflow"``
        (``Qw = V/(SRT × thickening_ratio)``).
    thickening_ratio : float
        Underflow-to-reactor TSS ratio used for underflow wasting (1 for
        mixed-liquor wasting).
    """

    SRT: float
    HRT: float
    Q: float
    volume: float
    wastage_flow: float
    tank_volumes: tuple = ()
    internal_recycle_flow: float | None = None
    ras_flow: float | None = None
    wastage_from: str = "mixed_liquor"
    thickening_ratio: float = 1.0

    def summary(self) -> str:
        """A human-readable one-block summary of the sizing."""
        lines = [
            "Activated-sludge sizing:",
            f"  design flow Q     = {self.Q:10.1f}  m3/d",
            f"  target SRT        = {self.SRT:10.2f}  d",
            f"  HRT               = {self.HRT * 24.0:10.2f}  h  ({self.HRT:.3f} d)",
            f"  aeration volume   = {self.volume:10.1f}  m3",
        ]
        if len(self.tank_volumes) > 1:
            vols = ", ".join(f"{v:.0f}" for v in self.tank_volumes)
            lines.append(f"  tank volumes      = [{vols}]  m3")
        lines.append(
            f"  wastage Qw        = {self.wastage_flow:10.2f}  m3/d (from {self.wastage_from})"
        )
        if self.internal_recycle_flow is not None:
            lines.append(f"  internal recycle  = {self.internal_recycle_flow:10.1f}  m3/d")
        if self.ras_flow is not None:
            lines.append(f"  RAS flow          = {self.ras_flow:10.1f}  m3/d")
        return "\n".join(lines)


def size_activated_sludge(
    *,
    SRT: float,
    Q: float,
    HRT: float | None = None,
    HRT_h: float | None = None,
    n_tanks: int = 1,
    volume_fractions: list | None = None,
    wastage_from: str = "mixed_liquor",
    thickening_ratio: float = 1.0,
    internal_recycle_ratio: float | None = None,
    ras_ratio: float | None = None,
) -> ActivatedSludgeSizing:
    """Size an activated-sludge basin from SRT / HRT design targets.

    The two standard sizing relations:

    - **Volume from HRT:** ``V = Q × HRT`` -- the aeration volume is the design
      flow times the chosen hydraulic retention time.
    - **Wastage from SRT:** the sludge age is the system solids mass over the
      rate solids are wasted. Two wasting strategies:

      * ``wastage_from="mixed_liquor"`` (default, "hydraulic"/Garrett SRT
        control): wasting mixed liquor straight from the aeration basin gives
        ``SRT = V·X / (Qw·X) = V/Qw`` independent of the (unknown, time-varying)
        solids concentration, so ``Qw = V/SRT`` exactly.
      * ``wastage_from="underflow"``: wasting from the thickened RAS line gives
        ``SRT = V·X / (Qw·X_r)``, so ``Qw = V / (SRT × thickening_ratio)`` with
        ``thickening_ratio = X_r/X`` (the underflow-to-reactor TSS ratio, > 1).

    This is the *nominal* design; the realised SRT also depends on the effluent
    solids loss and (for underflow wasting) the actual thickening, so confirm it
    on a solved plant with :func:`sludge_metrics`.

    Parameters
    ----------
    SRT : float
        Target solids retention time (days). Must be > 0.
    Q : float
        Design (average) influent flow (m³/d). Must be > 0.
    HRT : float, optional
        Hydraulic retention time in **days**. Supply exactly one of ``HRT`` /
        ``HRT_h``.
    HRT_h : float, optional
        Hydraulic retention time in **hours** (the usual engineering unit).
    n_tanks : int, optional
        Split the aeration volume into this many equal tanks (a CSTR cascade).
        Default 1. Ignored when ``volume_fractions`` is given.
    volume_fractions : list of float, optional
        Explicit per-tank volume fractions (must be positive and sum to 1); sets
        ``tank_volumes`` and overrides ``n_tanks``.
    wastage_from : str, optional
        ``"mixed_liquor"`` (default) or ``"underflow"`` -- see above.
    thickening_ratio : float, optional
        Underflow-to-reactor TSS ratio for ``wastage_from="underflow"`` (must be
        > 0; ignored for mixed-liquor wasting). Default 1.
    internal_recycle_ratio, ras_ratio : float, optional
        If given, also report the internal-recycle / RAS pump flows as
        ``ratio × Q``.

    Returns
    -------
    ActivatedSludgeSizing
        Volume, wastage flow, tank split and recycle flows.

    Raises
    ------
    ValueError
        On non-positive SRT/Q/HRT, an ambiguous or missing HRT, a bad
        ``wastage_from``, a non-positive ``thickening_ratio``, or
        ``volume_fractions`` that are non-positive / wrong length / do not sum
        to 1.

    Examples
    --------
    >>> s = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=18446.0, n_tanks=5)
    >>> round(s.volume), round(s.wastage_flow)
    (6149, 615)
    """
    if SRT <= 0:
        raise ValueError(f"SRT must be > 0; got {SRT}")
    if Q <= 0:
        raise ValueError(f"Q must be > 0; got {Q}")
    if (HRT is None) == (HRT_h is None):
        raise ValueError("Supply exactly one of HRT (days) or HRT_h (hours).")
    if HRT is not None:
        HRT_days = float(HRT)
    else:
        assert HRT_h is not None, "exactly one of HRT and HRT_h is given (checked above)"
        HRT_days = float(HRT_h) / 24.0
    if HRT_days <= 0:
        raise ValueError(f"HRT must be > 0; got {HRT_days} d")
    if wastage_from not in ("mixed_liquor", "underflow"):
        raise ValueError(
            f"wastage_from must be 'mixed_liquor' or 'underflow'; got {wastage_from!r}"
        )
    if thickening_ratio <= 0:
        raise ValueError(f"thickening_ratio must be > 0; got {thickening_ratio}")

    volume = float(Q) * HRT_days

    # Tank split.
    if volume_fractions is not None:
        fracs = [float(f) for f in volume_fractions]
        if any(f <= 0 for f in fracs):
            raise ValueError("volume_fractions must all be > 0.")
        if abs(sum(fracs) - 1.0) > 1e-6:
            raise ValueError(f"volume_fractions must sum to 1; got {sum(fracs)}")
        tank_volumes = tuple(volume * f for f in fracs)
    elif n_tanks > 1:
        tank_volumes = tuple(volume / n_tanks for _ in range(n_tanks))
    else:
        tank_volumes = (volume,)

    # Wastage to hit the SRT.
    ratio = 1.0 if wastage_from == "mixed_liquor" else float(thickening_ratio)
    wastage_flow = volume / (float(SRT) * ratio)

    return ActivatedSludgeSizing(
        SRT=float(SRT),
        HRT=HRT_days,
        Q=float(Q),
        volume=volume,
        wastage_flow=wastage_flow,
        tank_volumes=tank_volumes,
        internal_recycle_flow=(
            None if internal_recycle_ratio is None else float(internal_recycle_ratio) * float(Q)
        ),
        ras_flow=(None if ras_ratio is None else float(ras_ratio) * float(Q)),
        wastage_from=wastage_from,
        thickening_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# Achieved metrics from a solved plant
# ---------------------------------------------------------------------------


@dataclass
class SludgeMetrics:
    """Activated-sludge operating metrics achieved by a solved plant.

    All quantities are time-averaged over the solution window (so for a
    steady-state run they are the steady values), and per day whatever the
    plant's time unit: an hourly plant's flows are converted.

    Attributes
    ----------
    SRT : float
        Solids retention time / sludge age (days) = system solids inventory /
        rate of solids leaving (wastage + effluent).
    HRT : float
        Hydraulic retention time (days) = total reactor volume / influent flow
        (the recycle flows do not count toward HRT).
    FM : float
        Food-to-microorganism ratio (g BOD / g TSS / d) = influent BOD load /
        reactor solids mass (reported on a TSS basis).
    mlss : float
        Mixed-liquor suspended solids -- the mean reactor TSS (g/m³).
    reactor_volume : float
        Total aeration volume counted (m³).
    solids_inventory : float
        System solids mass (kg TSS) -- reactors plus any secondary-clarifier
        sludge blanket.
    solids_wasted : float
        Solids leaving via the wastage stream (kg TSS/d).
    solids_effluent : float
        Solids leaving via the effluent stream (kg TSS/d).
    influent_flow : float
        Influent flow used for HRT / F:M (m³/d).
    influent_bod_load : float
        Influent BOD load (kg BOD/d).
    reactor_units : list of str
        The reactor units whose volume and solids were counted.
    notes : str
        Notes on the computation.
    """

    SRT: float
    HRT: float
    FM: float
    mlss: float
    reactor_volume: float
    solids_inventory: float
    solids_wasted: float
    solids_effluent: float
    influent_flow: float
    influent_bod_load: float
    reactor_units: list = field(default_factory=list)
    notes: str = (
        "Time-averaged over the solution window. SRT counts reactor + secondary-"
        "clarifier solids over wastage + effluent loss; HRT = reactor volume / "
        "influent flow; F:M = influent BOD load / reactor TSS mass."
    )

    def summary(self) -> str:
        """A human-readable one-block summary of the achieved metrics."""
        return "\n".join(
            [
                "Achieved activated-sludge metrics:",
                f"  SRT (sludge age) = {self.SRT:10.2f}  d",
                f"  HRT              = {self.HRT * 24.0:10.2f}  h  ({self.HRT:.3f} d)",
                f"  F:M              = {self.FM:10.3f}  g BOD / g TSS / d",
                f"  MLSS             = {self.mlss:10.1f}  g/m3",
                f"  solids inventory = {self.solids_inventory:10.1f}  kg TSS",
                f"  solids wasted    = {self.solids_wasted:10.1f}  kg TSS/d",
                f"  solids effluent  = {self.solids_effluent:10.1f}  kg TSS/d",
                f"  reactors counted = {self.reactor_units}",
            ]
        )


# Effluent / wastage endpoint candidates for the SRT, in preference order. The
# solids loss that sets the sludge age is what leaves the activated-sludge
# system: the secondary-clarifier overflow (not a combined effluent that also
# carries untreated bypass flow) and the wastage split off the clarifier
# underflow (not a dewatering cake, which also holds primary and digested
# solids that never were part of the activated-sludge inventory).
_EFFLUENT_CANDIDATES = ("settler.overflow", "clarifier.overflow", "effluent_mix.out")
_WASTE_CANDIDATES = ("underflow_split.waste", "dewatering.underflow")
_VALID_SUBSTRATES = frozenset({"BOD", "COD"})


def _available_endpoints(plant) -> set:
    """The ``"unit.port"`` strings the plant can produce."""
    return {f"{name}.{port}" for name, unit in plant.units.items() for port in unit.output_ports}


def _pick_endpoint(plant, explicit, candidates, role):
    """Resolve a stream endpoint: an explicit one, else the first candidate the
    plant exposes."""
    available = _available_endpoints(plant)
    if explicit is not None:
        if explicit not in available:
            raise ValueError(
                f"{role} port {explicit!r} is not an output of this plant. "
                f"Available: {sorted(available)}"
            )
        return explicit
    for cand in candidates:
        if cand in available:
            return cand
    raise ValueError(
        f"Could not auto-detect the {role} port; pass it explicitly. "
        f"Tried {candidates}; available: {sorted(available)}"
    )


def _srt_ports(plant, effluent_port=None, waste_port=None):
    """Resolve the ``(effluent, wastage)`` endpoints whose solids set the SRT.

    Explicit ports are validated and returned. Otherwise the plant's own record
    comes first: the builder-recorded final effluent
    (:attr:`Plant.effluent_endpoint`) and the registered ``"wastage"`` stream.
    Unit-name matching (a ``settler`` / ``clarifier`` overflow, a clarifier
    underflow split, a dewatering cake) is only the fallback, so a custom plant
    whose primary clarifier happens to be named ``settler`` still resolves to
    its recorded effluent. The effluent found is then narrowed to the
    activated-sludge effluent (:func:`activated_sludge_effluent`), leaving out
    an influent bypass that rejoins it and the units after the clarifier.
    """
    recorded = getattr(plant, "effluent_endpoint", None)
    eff_candidates = (
        _EFFLUENT_CANDIDATES if recorded is None else (recorded,) + _EFFLUENT_CANDIDATES
    )
    named_waste = getattr(plant, "named_streams", {}).get("wastage")
    w_candidates = _WASTE_CANDIDATES if named_waste is None else (named_waste,) + _WASTE_CANDIDATES
    eff_port = _pick_endpoint(plant, effluent_port, eff_candidates, "effluent")
    w_port = _pick_endpoint(plant, waste_port, w_candidates, "wastage")
    if effluent_port is None:
        eff_port = activated_sludge_effluent(plant, eff_port, w_port)
    return eff_port, w_port


def activated_sludge_effluent(plant, effluent: str, wastage: str | None = None) -> str:
    """The stream by which activated sludge leaves in a plant's effluent.

    A final effluent is traced back through the units after the clarifier (a
    polishing tank, a delay pipe, a disinfection unit: :func:`_past_clarifier`)
    and through the mixers there. At a mixer (an influent bypass rejoining the
    clarified stream, or parallel trains joined), an inlet that reaches an
    activated-sludge reactor, or a clarifier fed from one, is treated; one that
    reaches an influent or any other unit with a state of its own (a primary
    clarifier) is not. The mixer's outlet is the answer when every inlet is
    treated (the joined trains), the one treated inlet when the others are not
    (the bypass's solids are untreated influent, not lost sludge).

    Parameters
    ----------
    plant : Plant
    effluent : str
        The final effluent, ``"unit.port"``.
    wastage : str, optional
        The wastage, ``"unit.port"``: a unit whose sludge reaches it is part of
        the system, so the effluent is not traced through it. Defaults to the
        plant's registered ``"wastage"`` stream, if it has one.

    Returns
    -------
    str
        The endpoint whose solids are the activated sludge the effluent
        carries: ``effluent`` itself when nothing after the clarifier changes
        them.

    Raises
    ------
    UntracedEffluentError
        A ``ValueError``, if the effluent mixes more than one treated stream
        with an untreated one, here or ahead of a unit after the clarifiers, or
        an untreated stream passes a settler after the clarifier whose sludge
        joins the wastage. No single endpoint separates either.
    """
    if wastage is None:
        wastage = plant.named_streams.get("wastage")
    reactors = set(plant.activated_sludge_reactors(require_volume=False))
    past, rejoining = _past_clarifier(plant, reactors, wastage)
    return _trace_effluent(plant, effluent, reactors, past, rejoining)


class UntracedEffluentError(ValueError):
    """No single port holds the activated sludge an effluent carries.

    Parameters
    ----------
    reason : str
        What the effluent mixes.
    remedy : str
        What to do, for :func:`sludge_metrics`.
    in_evaluate : str
        What to do, for ``plant.evaluate``, which takes no ports.
    """

    def __init__(self, reason: str, remedy: str, in_evaluate: str):
        super().__init__(f"{reason}; {remedy}")
        self.in_evaluate = f"{reason}; {in_evaluate}"


def _trace_effluent(plant, effluent: str, reactors, past, rejoining) -> str:
    """:func:`activated_sludge_effluent`, traced back through the units ``past``
    the clarifier and through mixers, and refused at one of the ``rejoining``
    (:func:`_past_clarifier`)."""
    unit_name = effluent.split(".", 1)[0]
    if unit_name in rejoining:
        ports = (
            "effluent_port= the clarified effluent and waste_port= the wastage, both ahead of "
            f"{unit_name!r} and the untreated stream"
        )
        raise UntracedEffluentError(
            f"the effluent {effluent!r} mixes activated sludge with untreated streams, and the "
            f"sludge {unit_name!r} takes from both joins the wastage",
            f"name both ports: {ports} (one alone is not enough)",
            f"for its age call plant.sludge_age with both ports: {ports}",
        )
    is_mixer = isinstance(plant.units.get(unit_name), MixerUnit)
    if not is_mixer and unit_name not in past:
        return effluent
    inlets = [c for c in plant.connections if c.to_unit == unit_name]
    treated = {c: _reaches_activated_sludge(plant, c, reactors, set(), past=past) for c in inlets}

    def ahead(c) -> str | None:
        source = f"{c.from_unit}.{c.from_port}"
        # An inlet that mixes both is separated by the mixer it comes from (the
        # bypass's, ahead of this one), or the one ahead of the units it comes from.
        mixed_here = treated[c] is None and isinstance(plant.units[c.from_unit], MixerUnit)
        if c.from_unit in past or c.from_unit in rejoining or mixed_here:
            return _trace_effluent(plant, source, reactors, past, rejoining)
        return source if treated[c] else None

    carrying = [c for c, t in treated.items() if t is not False]
    traced = [ahead(c) for c in carrying]
    sources = [f"{c.from_unit}.{c.from_port}" for c in carrying]
    joined = all(t is True for t in treated.values())
    if joined and ((is_mixer and traced == sources) or len(set(traced)) > 1):
        return effluent  # joined trains, a unit after the clarifier on one or none
    if len(set(traced)) == 1 and traced[0] is not None:
        return traced[0]
    join = "join the trains in a mixer of their own, ahead of the untreated stream"
    raise UntracedEffluentError(
        f"the effluent {effluent!r} mixes activated sludge with untreated streams in a way "
        "no single port separates",
        "name the clarified effluent as effluent_port= if one stream carries all of it; where "
        f"several trains join the untreated stream in one mixer, none does: {join}",
        f"to report its age, {join}",
    )


def _led_to(plant, name: str) -> set[str]:
    """The units the outlets of unit ``name`` lead to."""
    return set().union(
        *(_downstream(plant, c.to_unit) for c in plant.connections if c.from_unit == name)
    )


def _outside(plant, name: str, inside) -> bool:
    """Whether the outlets of unit ``name`` lead neither back to it nor to any of
    the units ``inside`` the activated-sludge system, and it is none of them."""
    return name not in inside and _led_to(plant, name).isdisjoint({name, *inside})


def _past_clarifier(plant, reactors, wastage: str | None) -> tuple[frozenset[str], frozenset[str]]:
    """The units the clarified effluent passes on its way out, which hold no
    activated sludge: fed with water a clarifier (or a membrane) has separated
    from mixed liquor and with no mixed liquor, and leading neither back to
    themselves (a recycle) nor to the ``wastage`` endpoint. Any other tank is
    part of the system, and so is a reactor that separates and wastes its own
    sludge (a second-stage MBR).

    Beside them, the settlers after the clarifier that also take untreated flow
    and whose sludge joins the wastage: what they waste is partly untreated
    solids, which no choice of effluent port alone leaves out.

    Both are empty when no reactor of fixed volume is left ahead of the first
    (an SBR's effluent), since the sludge age then has no inventory."""
    waste_unit = wastage.split(".", 1)[0] if wastage else None
    own_sludge = {n for n in reactors if isinstance(plant.units[n], SolidsSeparatingUnit)}
    once = {n for n in plant.units if _outside(plant, n, {waste_unit, *own_sludge})}

    def entering(name, seen) -> set[str]:
        """What feeds a unit: ``"raw"``, ``"clarified"`` or ``"liquor"``."""
        kinds = set()
        for c in plant.connections:
            if c.to_unit != name or c.from_unit in seen:
                continue
            source = c.from_unit
            if source is None or f"{source}.{c.from_port}" == wastage:
                kinds.add("raw")
                continue
            in_system = source in reactors and source not in once
            fed = {"liquor"} if in_system else entering(source, seen | {source})
            if source in reactors and not passes(fed):
                fed = {"liquor"}
            if "liquor" in fed and isinstance(plant.units[source], SolidsSeparatingUnit):
                fed = {"clarified"}
            kinds |= fed
        return kinds

    def passes(fed) -> bool:
        return "clarified" in fed and "liquor" not in fed

    past = frozenset(n for n in once if passes(entering(n, {n})))
    if not set(plant.activated_sludge_reactors(require_volume=True)) - past:
        return frozenset(), frozenset()
    rejoining = set()
    for name, unit in plant.units.items():
        if isinstance(unit, SolidsSeparatingUnit) and name not in reactors:
            led_to = _led_to(plant, name)
            if waste_unit in led_to and name not in led_to:
                fed = entering(name, {name})
                if passes(fed) and "raw" in fed:
                    rejoining.add(name)
    return past, frozenset(rejoining)


def _past_effluent(plant, effluent: str, wastage: str) -> set[str]:
    """The units the stream ``effluent`` leads to that lead neither back to it
    nor to the ``wastage``: what they hold has left the system."""
    unit, port = effluent.split(".", 1)
    inside = {unit, wastage.split(".", 1)[0]}
    led_to = set().union(
        *(
            _downstream(plant, c.to_unit)
            for c in plant.connections
            if (c.from_unit, c.from_port) == (unit, port)
        )
    )
    return {n for n in led_to if _outside(plant, n, inside)}


def _reaches_activated_sludge(
    plant, conn, reactors, seen, wastage=None, past=frozenset()
) -> bool | None:
    """Whether the stream on ``conn`` comes from an activated-sludge reactor
    (``True``), from untreated flow only (``False``), or from both (``None``):
    traced back through stateless units (mixers, splitters, an ideal
    clarifier) to the first unit with a state, or an influent. Sludge that
    has passed the ``wastage`` endpoint (``"unit.port"``) has left the
    system, so a stream drawn from it counts as untreated. The units ``past``
    the clarifier only pass their water on, whatever they hold."""
    source = conn.from_unit
    if source is None or f"{source}.{conn.from_port}" == wastage:
        return False
    if source in reactors and source not in past:
        return True
    unit = plant.units[source]
    if unit.state_size > 0 and source not in past and not isinstance(unit, SettledSolidsUnit):
        return False
    seen = seen | {source}
    # A feed from a unit already on this path closes a loop of stateless
    # units, which brings no flow of its own: it is left out.
    feeds = {
        _reaches_activated_sludge(plant, c, reactors, seen, wastage, past)
        for c in plant.connections
        if c.to_unit == source and c.from_unit not in seen
    }
    if feeds == {True}:
        return True
    if feeds <= {False}:
        return False
    return None


def _activated_sludge_settlers(plant, reactors, wastage: str) -> dict[str, SettledSolidsUnit]:
    """The settlers whose sludge blanket is part of the activated-sludge
    inventory: every stateful :class:`SettledSolidsUnit` save one whose feed
    reaches no activated-sludge reactor without first passing the ``wastage``
    endpoint (a thickener on the wasted sludge, whose solids have already
    left the system). A settler fed from both sides counts. Whether sludge
    drawn beyond the wastage comes back to the reactors (a reaeration loop)
    is not traced: a settler fed only from beyond it is left out."""
    reactors = set(reactors)
    return {
        name: unit
        for name, unit in plant.units.items()
        if unit.state_size > 0
        and isinstance(unit, SettledSolidsUnit)
        and any(
            _reaches_activated_sludge(plant, c, reactors, {name}, wastage) is not False
            for c in plant.connections
            if c.to_unit == name
        )
    }


def _reactor_units(plant, explicit):
    """Auto-detect the activated-sludge reactor CSTRs (volume + aeration), or
    validate an explicit list. The digester and other volumed units have no
    ``aeration`` field and are excluded."""
    if explicit is not None:
        for name in explicit:
            if name not in plant.units:
                raise ValueError(f"Unknown reactor unit {name!r}.")
        return list(explicit)
    reactors = plant.activated_sludge_reactors(require_volume=True)
    if not reactors:
        raise ValueError(
            "Could not auto-detect activated-sludge reactors; pass reactor_units=[...] explicitly."
        )
    return reactors


def main_influent(plant, influent_name=None):
    """The plant's main influent series: the one :func:`main_influent_name` picks."""
    return plant.influents[main_influent_name(plant, influent_name)]


def main_influent_name(plant, influent_name=None) -> str:
    """The name of the plant's main influent: the one named, the only one, or
    the one named ``feed``.

    Raises
    ------
    ValueError
        If the named influent is not one of the plant's, or it has several and
        none is named ``feed``.
    """
    influents = plant.influents
    if influent_name is not None:
        if influent_name not in influents:
            raise ValueError(f"Unknown influent {influent_name!r}; have {list(influents)}.")
        return influent_name
    if len(influents) == 1:
        return next(iter(influents))
    if "feed" in influents:
        return "feed"
    raise ValueError(
        f"Multiple influents {list(influents)}; pass influent_name= to pick the main feed."
    )


def tss_of(model):
    """The TSS of a concentration array of ``model``, in its ``tss_unit``.

    Read with the clarifiers' basis, :func:`~aquakin.plant._constants.tss_weights`:
    a model that tracks its suspended solids as a state (ASM2d, ASM3) weighs
    each particulate by its own TSS factor, any other weighs each particulate
    carrying COD by the ASM1 COD-to-TSS factor 0.75.

    Parameters
    ----------
    model : CompiledModel
        The model whose concentrations are read.

    Returns
    -------
    callable
        ``tss(C) -> TSS``, for ``C`` of shape ``(..., n_species)``.

    Raises
    ------
    ValueError
        If the model has no TSS species (no particulate carries COD).
    """
    tss_weights(model)
    return lambda C: model_tss(C, model)


def _solids_reactors(plant, reactor_units) -> dict:
    """The reactors whose solids make the inventory, with the model of each."""
    reactors = {}
    for name in _reactor_units(plant, reactor_units):
        model = unit_model(plant.units[name])
        if model is None:
            raise ValueError(f"Reactor unit {name!r} has no model to read its solids from.")
        tss_weights(model)  # refuses a model with no TSS species
        reactors[name] = model
    return reactors


def sludge_metrics(
    plant: Plant | CompiledPlant,
    solution: PlantSolution,
    params: jnp.ndarray | None = None,
    *,
    reactor_units: list | None = None,
    influent_name: str | None = None,
    effluent_port: str | None = None,
    waste_port: str | None = None,
    substrate: str = "BOD",
) -> SludgeMetrics:
    """Achieved SRT / HRT / F:M from a solved activated-sludge plant.

    Closes the design loop: SRT is an emergent property of the wastage flow, so
    rather than guessing ``Qw`` this reports the sludge age the model actually
    produced. Time-averaged over the solution window.

    Parameters
    ----------
    plant : Plant
        The solved plant (e.g. from :func:`aquakin.plant.bsm.build_bsm1`).
    solution : PlantSolution
        A solution from ``plant.solve``. For a representative steady SRT, solve
        to (near) steady state and save a few late points.
    params : jnp.ndarray, optional
        Plant parameters used for the run (default: the one the solution holds; another raises ``ValueError``).
    reactor_units : list of str, optional
        Aeration reactors to count. Defaults to the auto-detected ASM CSTRs,
        without a tank after the effluent port (a polishing tank).
    influent_name : str, optional
        Which external influent is the main feed (for HRT / F:M). Defaults to
        the sole influent, or the one named ``"feed"``.
    effluent_port, waste_port : str, optional
        ``"unit.port"`` of the activated-sludge effluent and wastage streams
        that carry solids out of the system. Auto-detected when omitted: the
        secondary-clarifier overflow (``settler.overflow`` /
        ``clarifier.overflow``, ahead of a bypass-combined final effluent) and
        the clarifier-underflow wastage ``underflow_split.waste`` (ahead of a
        BSM2 dewatering cake, which also holds primary and digested solids).
        The effluent is also traced back through the units after the clarifier
        (a polishing tank, a delay pipe); what those hold is not counted.
    substrate : str, optional
        Substrate measure for the F:M load -- ``"BOD"`` (default) or ``"COD"``,
        each read from the reactors' model (:func:`derived_BOD`,
        :func:`derived_COD`). The influent's BOD₅ is that of raw sewage, 0.65
        of its biodegradable COD (:data:`~aquakin.plant.readings.BOD5_RAW_FACTOR`),
        not an effluent's 0.25. A model whose stoichiometry does not determine
        its biodegradable COD raises with ``"BOD"``; use ``"COD"`` for it.

    Returns
    -------
    SludgeMetrics
        SRT, HRT, F:M and the intermediate inventories / loads.

    Raises
    ------
    ValueError
        If ``substrate`` is not recognized, a ``reactor_units`` name is not a
        unit, the first reactor carries no model, or no reactor can be
        auto-detected; or if no ``effluent_port`` is given and none can be
        traced (:class:`UntracedEffluentError`): the message says what to do.
    TypeError
        If a ``reactor_units`` entry has no fixed volume.

    Examples
    --------
    >>> m = aquakin.plant.design.sludge_metrics(plant, solution)  # doctest: +SKIP
    >>> print(m.summary())                                        # doctest: +SKIP
    """
    substrate_key = substrate.upper()
    if substrate_key not in _VALID_SUBSTRATES:
        raise ValueError(
            f"substrate must be one of {sorted(_VALID_SUBSTRATES)}; got {substrate!r}."
        )

    _solids_reactors(plant, reactor_units)  # refuse a bad request before reading the solution
    plant = solved_plant(plant, solution)
    reactors = _solids_reactors(plant, reactor_units)
    params_full = solution_parameters(plant, solution, params)
    eff_port, w_port = _srt_ports(plant, effluent_port, waste_port)
    left = _past_effluent(plant, eff_port, w_port)
    if reactor_units is None:  # a tank after the effluent port holds no activated sludge
        reactors = {n: m for n, m in reactors.items() if n not in left} or reactors
    solution, _ = split_if_resolved(plant, solution)
    t = solution.t

    # ----- System solids inventory (g): reactors + secondary clarifier. -----
    volumes = {n: float(unit_volume(plant, n, params_full)) for n in reactors}
    reactor_volume = sum(volumes.values())
    reactor_solids = jnp.zeros_like(t)  # (n_t,) g
    for name, model in reactors.items():
        # The liquid leads the state; a film's layers and a fouling resistance follow.
        X = solution.unit_state(name)[:, : model.n_species]
        reactor_solids = reactor_solids + reading(X, model, "TSS") * volumes[name]

    clarifier_solids = jnp.zeros_like(t)
    for name, unit in _activated_sludge_settlers(plant, reactors, w_port).items():
        if name in left:
            continue
        states = solution.unit_state(name)  # (n_t, state_size)
        params_unit = plant._params_for_unit(name, params_full)
        solids = jax.vmap(lambda s, u=unit, p=params_unit: u.solids_mass(s, p))(states)
        clarifier_solids = clarifier_solids + solids

    system_solids = reactor_solids + clarifier_solids  # (n_t,) g
    inventory_mean = float(time_average(system_solids, t))  # g
    reactor_solids_mean = float(time_average(reactor_solids, t))  # g

    # ----- Solids leaving via wastage + effluent (g/d). -----
    eff = plant.stream(solution, eff_port, params_full)
    waste = plant.stream(solution, w_port, params_full)
    # The flows are per the plant's clock; every rate below is per day.
    clock = plant.time_unit
    eff_solids_rate = per_day(eff.Q, clock) * eff.reading("TSS")  # (n_t,) g/d
    waste_solids_rate = per_day(waste.Q, clock) * waste.reading("TSS")
    loss_mean = float(time_average(eff_solids_rate + waste_solids_rate, t))  # g/d

    SRT = inventory_mean / (loss_mean + EPS_Q)  # days

    # ----- HRT and F:M from the external influent. -----
    influent_name = main_influent_name(plant, influent_name)

    # The influent is defined against native time (``solution.t`` may be in a
    # ``time_unit=`` override); the averages below are unit-independent. One
    # vmapped evaluation over the save times: a stack of one stream per save
    # time compiles a program with an operand per time, which on a 609-day
    # BSM2 run saved every 15 min (about 35,000 times) took tens of GB.
    inf_Q, inf_C, _ = plant_influent_over_times(
        plant, influent_name, solution.t_native, params_full, solution._design
    )
    inf_Q = per_day(inf_Q, clock)  # (n_t,) m3/d
    # inf_C: (n_t, n_species)
    Q_mean = float(time_average(inf_Q, t))
    HRT = reactor_volume / (Q_mean + EPS_Q)  # days

    fed = feed_model(plant, influent_name)
    # The run's parameters are the reactors': the feed is read at those of a
    # reactor of its own model, or at what it shares with the first one's.
    tank = next((n for n, model in reactors.items() if model is fed), next(iter(reactors)))
    load = reading(
        inf_C,
        fed,
        substrate_key,
        params=shared_parameters(fed, reactors[tank], plant._params_for_unit(tank, params_full)),
        bod_factor=BOD5_RAW_FACTOR,  # an influent is raw sewage
    )
    bod_load_rate = inf_Q * load  # (n_t,) g/d
    bod_load_mean = float(time_average(bod_load_rate, t))  # g/d
    # F:M is the substrate load over the reactor (aeration-basin) solids mass.
    FM = bod_load_mean / (reactor_solids_mean + EPS_Q)  # 1/d
    mlss = reactor_solids_mean / (reactor_volume + EPS_Q)  # g/m3

    return SludgeMetrics(
        SRT=SRT,
        HRT=HRT,
        FM=FM,
        mlss=mlss,
        reactor_volume=reactor_volume,
        solids_inventory=inventory_mean * 1e-3,  # kg
        solids_wasted=float(time_average(waste_solids_rate, t)) * 1e-3,
        solids_effluent=float(time_average(eff_solids_rate, t)) * 1e-3,
        influent_flow=Q_mean,
        influent_bod_load=bod_load_mean * 1e-3,
        reactor_units=list(reactors),
    )
